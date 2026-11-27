using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public sealed partial class BenSongFirstPersonView
{
    const float SmokeLifetime = 8f;
    const float WispEmissionSeconds = 3f;
    const int SmokeBurstShots = 5;
    const float BurstPause = .25f;
    int burstShots;
    float lastShot;
    [SerializeField] Material smokeMaterial;
    ParticleSystem muzzleSmoke;
    Light flashSpill;
    bool smokeShotPending;
    float smokeUntil, nextWisp;

    Light CreateFlashSpill()
    {
        var holder = new GameObject("Flash spill", typeof(Light), typeof(HDAdditionalLightData));
        holder.transform.SetParent(flash, false);
        var light = holder.GetComponent<Light>();
        light.type = LightType.Point;
        light.lightUnit = LightUnit.Lumen;
        light.color = new Color(1f, .65f, .35f);
        light.range = 2.15f;
        light.shadows = LightShadows.None;
        light.bounceIntensity = 0f;
        holder.GetComponent<HDAdditionalLightData>().volumetricDimmer = 0f;
        return light;
    }

    void UpdateMuzzleSmoke()
    {
        if (flash && flash.gameObject.activeSelf && flashProperties != null)
        {
            if (!flashSpill) flashSpill = CreateFlashSpill();
            flashSpill.intensity = 360f * flashProperties.GetFloat(FlashGain);
        }
        bool shot = smokeShotPending;
        smokeShotPending = false;
        float now = Time.time;
        if (shot)
        {
            burstShots = now - lastShot > Mathf.Max(BurstPause, Time.deltaTime) ? 1
                : Mathf.Min(burstShots + 1, SmokeBurstShots);
            lastShot = now;
            nextWisp = 0f;
            if (burstShots > 1 && smokeMaterial) EmitSmoke(0f, true);
            return;
        }
        if (burstShots > 0 && now - lastShot < BurstPause) return;
        bool finishedBurst = burstShots >= SmokeBurstShots;
        burstShots = 0;
        if (finishedBurst && smokeMaterial)
        {
            smokeUntil = now + SmokeLifetime;
            nextWisp = now;
        }
        if (nextWisp > 0f && now >= nextWisp)
        {
            float age = now - (smokeUntil - SmokeLifetime);
            if (age < WispEmissionSeconds)
            {
                EmitSmoke(age, false);
                nextWisp = now + Mathf.Lerp(.15f, .38f, age / WispEmissionSeconds);
            }
            else nextWisp = 0f;
        }
        if (muzzleSmoke && muzzleSmoke.isPlaying && now >= smokeUntil && muzzleSmoke.particleCount == 0)
            muzzleSmoke.Stop(false, ParticleSystemStopBehavior.StopEmitting);
    }

    void EmitSmoke(float age, bool veil)
    {
        Transform tip = UsesClips ? authoredClips.FlashAnchor : flash;
        if (!tip) return;
        if (!muzzleSmoke) muzzleSmoke = CreateMuzzleSmoke();
        if (!muzzleSmoke.isPlaying) muzzleSmoke.Play(false);
        Vector3 forward = presentation && presentationForward
            ? (presentationForward.position - presentation.position).normalized : transform.forward;
        var wind = new Vector3(.038f, 0f, .015f);
        var particle = new ParticleSystem.EmitParams
        {
            position = tip.position + forward * .045f + Vector3.up * .018f
        };
        if (veil)
        {
            // One broad, fleeting sheet during a volley, distinct from the vertical cooling wisps.
            particle.velocity = forward * .32f + wind + Vector3.up * .065f;
            particle.startSize3D = new Vector3(.109f, Random.Range(.16f, .21f), 1f);
            particle.startLifetime = Random.Range(.21f, .34f);
            particle.rotation = Random.Range(58f, 111f);
            particle.startColor = new Color(.61f, .64f, .65f, .16f);
        }
        else
        {
            float tail = Mathf.Clamp01(age / WispEmissionSeconds);
            particle.velocity = forward * Mathf.Lerp(.10f, .025f, tail) + wind
                + Vector3.up * Random.Range(.072f, .09f);
            particle.startSize3D = new Vector3(Random.Range(.054f, .075f), Random.Range(.105f, .145f), 1f);
            particle.startLifetime = Mathf.Min(SmokeLifetime - age, Mathf.Lerp(3.8f, 5.8f, tail));
            particle.rotation = Random.Range(-14f, 14f);
            particle.startColor = new Color(.58f, .62f, .65f, Mathf.Lerp(.23f, .14f, tail));
        }
        muzzleSmoke.Emit(particle, 1);
    }

    ParticleSystem CreateMuzzleSmoke()
    {
        var holder = new GameObject("MuzzleSmoke");
        holder.layer = gameObject.layer;
        holder.transform.SetParent(transform, false);
        var system = holder.AddComponent<ParticleSystem>();
        system.Stop(false, ParticleSystemStopBehavior.StopEmittingAndClear);
        var main = system.main;
        main.playOnAwake = false;
        main.simulationSpace = ParticleSystemSimulationSpace.World;
        main.scalingMode = ParticleSystemScalingMode.Shape;
        main.cullingMode = ParticleSystemCullingMode.AlwaysSimulate;
        main.maxParticles = 32;
        main.startSize3D = true;
        var emission = system.emission;
        emission.enabled = false;
        var shape = system.shape;
        shape.enabled = false;
        var size = system.sizeOverLifetime;
        size.enabled = true;
        size.size = new ParticleSystem.MinMaxCurve(2.65f, AnimationCurve.EaseInOut(0f, .38f, 1f, 1f));
        var noise = system.noise;
        noise.enabled = true;
        noise.quality = ParticleSystemNoiseQuality.Low;
        noise.strength = .013f;
        noise.frequency = 1.4f;
        noise.scrollSpeed = .12f;
        var fade = new Gradient();
        fade.SetKeys(new[] { new GradientColorKey(Color.white, 0f), new GradientColorKey(Color.white, 1f) },
            new[] { new GradientAlphaKey(.62f, 0f), new GradientAlphaKey(1f, .07f),
                new GradientAlphaKey(.65f, .40f), new GradientAlphaKey(.23f, .78f),
                new GradientAlphaKey(0f, 1f) });
        var color = system.colorOverLifetime;
        color.enabled = true;
        color.color = fade;
        var renderer = system.GetComponent<ParticleSystemRenderer>();
        renderer.sharedMaterial = smokeMaterial;
        renderer.shadowCastingMode = ShadowCastingMode.Off;
        renderer.receiveShadows = false;
        return system;
    }

    void ClearMuzzleSmoke()
    {
        if (muzzleSmoke) muzzleSmoke.Stop(false, ParticleSystemStopBehavior.StopEmittingAndClear);
        smokeShotPending = false;
        burstShots = 0;
        smokeUntil = nextWisp = 0f;
    }
}
