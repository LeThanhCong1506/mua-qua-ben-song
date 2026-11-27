using UnityEngine;
using UnityEngine.Rendering;

public sealed partial class BenSongFirstPersonView
{
    const float SmokeLifetime = 8f;
    [SerializeField] Material smokeMaterial;
    ParticleSystem muzzleSmoke;
    bool smokeShotPending;
    float smokeUntil, nextWisp;

    void UpdateMuzzleSmoke()
    {
        bool shot = smokeShotPending;
        smokeShotPending = false;
        if (!shot && smokeUntil == 0f) return;

        float now = Time.time;
        if (shot && smokeMaterial)
        {
            if (!muzzleSmoke) muzzleSmoke = CreateMuzzleSmoke();
            smokeUntil = now + SmokeLifetime;
            if (!muzzleSmoke.isPlaying) muzzleSmoke.Play(false);
        }
        if (now >= smokeUntil)
        {
            ClearMuzzleSmoke();
            return;
        }

        float remaining = smokeUntil - now;
        bool wisp = now >= nextWisp && remaining > SmokeLifetime - 1.5f;
        if (!shot && !wisp) return;
        Transform tip = UsesClips ? authoredClips.FlashAnchor : flash;
        if (!tip) return;
        Vector3 forward = presentation && presentationForward
            ? (presentationForward.position - presentation.position).normalized : transform.forward;
        Vector3 origin = tip.position + forward * .035f;
        if (shot) EmitSmoke(origin, forward * .19f, .026f, .060f, .85f, .40f);
        if (wisp)
        {
            EmitSmoke(origin, forward * .035f, .056f, .088f, remaining, .46f);
            nextWisp = now + .55f;
        }
    }

    void EmitSmoke(Vector3 origin, Vector3 forwardVelocity, float rise, float width,
        float lifetime, float opacity)
    {
        var particle = new ParticleSystem.EmitParams
        {
            position = origin,
            velocity = forwardVelocity + Vector3.up * rise
                + transform.right * Random.Range(-.012f, .018f),
            startSize = width * Random.Range(.90f, 1.10f),
            startLifetime = lifetime,
            rotation = Random.Range(-60f, 60f),
            angularVelocity = Random.Range(-14f, 14f),
            startColor = new Color(.65f, .68f, .70f, opacity)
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
        var emission = system.emission;
        emission.enabled = false;
        var shape = system.shape;
        shape.enabled = false;
        var size = system.sizeOverLifetime;
        size.enabled = true;
        size.size = new ParticleSystem.MinMaxCurve(2.8f, AnimationCurve.EaseInOut(0f, .33f, 1f, 1f));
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
        smokeUntil = nextWisp = 0f;
    }
}
