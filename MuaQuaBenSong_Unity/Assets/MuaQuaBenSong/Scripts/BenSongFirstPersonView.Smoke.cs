using UnityEngine;
using UnityEngine.Rendering;

public sealed partial class BenSongFirstPersonView
{
    const float SmokeLifetime = 8f;
    const int SmokeBurstShots = 5;
    const float BurstPause = .25f;
    int burstShots;
    float lastShot;
    [SerializeField] Material smokeMaterial;
    ParticleSystem muzzleSmoke;
    bool smokeShotPending;
    float smokeUntil, nextWisp;

    void UpdateMuzzleSmoke()
    {
        bool shot = smokeShotPending;
        smokeShotPending = false;
        float now = Time.time;
        if (shot)
        {
            burstShots = now - lastShot > Mathf.Max(BurstPause, Time.deltaTime) ? 1
                : Mathf.Min(burstShots + 1, SmokeBurstShots);
            lastShot = now;
            return;
        }
        if (burstShots > 0 && now - lastShot < BurstPause) return;
        bool finishedBurst = burstShots >= SmokeBurstShots;
        burstShots = 0;
        if (finishedBurst && smokeMaterial)
        {
            if (!muzzleSmoke) muzzleSmoke = CreateMuzzleSmoke();
            smokeUntil = now + SmokeLifetime;
            nextWisp = now;
            if (!muzzleSmoke.isPlaying) muzzleSmoke.Play(false);
        }
        if (smokeUntil == 0f) return;
        if (now >= smokeUntil)
        {
            ClearMuzzleSmoke();
            return;
        }

        float remaining = smokeUntil - now;
        bool wisp = now >= nextWisp && remaining > SmokeLifetime - 1.5f;
        if (!wisp) return;
        Transform tip = UsesClips ? authoredClips.FlashAnchor : flash;
        if (!tip) return;
        Vector3 forward = presentation && presentationForward
            ? (presentationForward.position - presentation.position).normalized : transform.forward;
        Vector3 origin = tip.position + forward * .035f;
        EmitSmoke(origin, forward, remaining);
        nextWisp = now + .17f;
    }

    void EmitSmoke(Vector3 origin, Vector3 forward, float lifetime)
    {
        var particle = new ParticleSystem.EmitParams
        {
            position = origin + Vector3.up * .018f,
            velocity = forward * .030f + Vector3.up * Random.Range(.056f, .067f)
                + new Vector3(.012f, 0f, .006f),
            startSize3D = new Vector3(Random.Range(.044f, .054f), .103f, 1f),
            startLifetime = lifetime,
            rotation = Random.Range(-6f, 6f),
            startColor = new Color(.63f, .65f, .67f, .19f)
        };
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
