using UnityEngine;
using UnityEngine.Rendering;

public sealed partial class BenSongFirstPersonView
{
    [SerializeField] Material shotGlintMaterial;
    ParticleSystem shotGlints;
    LineRenderer shotStreak;
    Vector3 queuedGlintEnd, streakStart, streakEnd;
    bool glintQueued, queuedOpenAir, streakOpenAir;
    float streakSince, streakPhase;
    const float StreakSeconds = .075f;

    void QueueShotStreak(Ray ray, float surfaceDistance)
    {
        if (!shotGlintMaterial) return;
        float distance = Mathf.Lerp(28f, 37f, shotPhase);
        queuedOpenAir = surfaceDistance > distance;
        queuedGlintEnd = ray.GetPoint(Mathf.Min(distance, surfaceDistance));
        if (queuedOpenAir)
        {
            // Small differences in screen position keep the sky flecks individually legible.
            var frame = playerCamera.transform;
            float angle = shotPhase * Cycle;
            queuedGlintEnd += .22f * (Mathf.Cos(angle) * frame.right + Mathf.Sin(angle) * frame.up);
        }
        glintQueued = true;
    }

    void UpdateShotGlints()
    {
        if (shotStreak && shotStreak.enabled && (glintQueued || Time.time - streakSince >= StreakSeconds))
        {
            if (streakOpenAir) EmitDistantGlint();
            shotStreak.enabled = false;
        }
        if (glintQueued)
        {
            glintQueued = false;
            Transform tip = UsesClips ? authoredClips.FlashAnchor : flash;
            if (!tip || Vector3.Dot(queuedGlintEnd - tip.position, playerCamera.transform.forward) <= .06f) return;
            if (!shotStreak) CreateShotGlints();
            streakSince = Time.time;
            streakStart = tip.position;
            streakEnd = queuedGlintEnd;
            streakOpenAir = queuedOpenAir;
            streakPhase = shotPhase;
            shotStreak.enabled = true;
        }
        if (!shotStreak || !shotStreak.enabled) return;

        float age = Mathf.Clamp01((Time.time - streakSince) / StreakSeconds);
        float head = Mathf.Lerp(.12f, 1f, age);
        float tail = Mathf.Max(.012f, head - Mathf.Lerp(.13f, .055f, age));
        shotStreak.SetPosition(0, Vector3.Lerp(streakStart, streakEnd, tail));
        shotStreak.SetPosition(1, Vector3.Lerp(streakStart, streakEnd, head));
        float strength = Mathf.Lerp(.58f, .16f, age) * Mathf.Lerp(.65f, 1f, streakPhase);
        shotStreak.startColor = new Color(1f, .50f, .27f, strength * .20f);
        shotStreak.endColor = new Color(1f, .83f, .61f, strength);
    }

    void EmitDistantGlint()
    {
        if (!shotGlints.isPlaying) shotGlints.Play(false);
        var particle = new ParticleSystem.EmitParams
        {
            position = streakEnd,
            velocity = new Vector3(.055f, -.13f, .02f),
            startLifetime = Mathf.Lerp(1.25f, 2.05f, streakPhase),
            startSize3D = new Vector3(.086f, Mathf.Lerp(.145f, .25f, streakPhase), 1f),
            rotation = Mathf.Lerp(-63f, 58f, streakPhase),
            startColor = new Color(.87f, .93f, 1f, Mathf.Lerp(.58f, .93f, streakPhase))
        };
        shotGlints.Emit(particle, 1);
    }

    void CreateShotGlints()
    {
        var lineObject = new GameObject("ShotStreak");
        lineObject.layer = gameObject.layer;
        lineObject.transform.SetParent(transform, false);
        shotStreak = lineObject.AddComponent<LineRenderer>();
        shotStreak.useWorldSpace = true;
        shotStreak.positionCount = 2;
        shotStreak.startWidth = .008f;
        shotStreak.endWidth = .021f;
        shotStreak.sharedMaterial = shotGlintMaterial;
        shotStreak.shadowCastingMode = ShadowCastingMode.Off;
        shotStreak.receiveShadows = false;
        shotStreak.enabled = false;

        var holder = new GameObject("ShotGlints");
        holder.layer = gameObject.layer;
        holder.transform.SetParent(transform, false);
        shotGlints = holder.AddComponent<ParticleSystem>();
        shotGlints.Stop(false, ParticleSystemStopBehavior.StopEmittingAndClear);
        var main = shotGlints.main;
        main.playOnAwake = false;
        main.simulationSpace = ParticleSystemSimulationSpace.World;
        main.scalingMode = ParticleSystemScalingMode.Shape;
        main.maxParticles = 24;
        main.startSize3D = true;
        var emission = shotGlints.emission;
        emission.enabled = false;
        var shape = shotGlints.shape;
        shape.enabled = false;
        var fade = new Gradient();
        fade.SetKeys(new[] { new GradientColorKey(Color.white, 0f), new GradientColorKey(Color.white, 1f) },
            new[] { new GradientAlphaKey(.75f, 0f), new GradientAlphaKey(1f, .07f),
                new GradientAlphaKey(.60f, .46f), new GradientAlphaKey(0f, 1f) });
        var color = shotGlints.colorOverLifetime;
        color.enabled = true;
        color.color = fade;
        var renderer = shotGlints.GetComponent<ParticleSystemRenderer>();
        renderer.renderMode = ParticleSystemRenderMode.Billboard;
        renderer.sharedMaterial = shotGlintMaterial;
        renderer.shadowCastingMode = ShadowCastingMode.Off;
        renderer.receiveShadows = false;
    }

    void ClearShotGlints()
    {
        glintQueued = false;
        if (shotStreak) shotStreak.enabled = false;
        if (shotGlints) shotGlints.Clear(false);
    }
}
