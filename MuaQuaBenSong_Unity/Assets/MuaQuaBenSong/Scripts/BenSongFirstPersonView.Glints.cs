using UnityEngine;
using UnityEngine.Rendering;

public sealed partial class BenSongFirstPersonView
{
    [SerializeField] Material shotGlintMaterial;
    ParticleSystem shotGlints;
    LineRenderer shotStreak;
    ParticleSystemRenderer glintRenderer;
    readonly System.Random glintVariation = new System.Random(317);
    MaterialPropertyBlock glintProperties;
    static readonly int MotionAt720 = Shader.PropertyToID("_MotionAt720");
    static readonly int Stroke = Shader.PropertyToID("_Stroke");
    Vector3 queuedGlintEnd, previousGlintFocus;
    bool glintQueued, queuedOpenAir;
    float streakSince;
    const float StreakSeconds = 1f / 60f;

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
        if (shotStreak && shotStreak.enabled && Time.time - streakSince >= StreakSeconds - .0001f)
            shotStreak.enabled = false;
        if (glintQueued)
        {
            glintQueued = false;
            Transform tip = UsesClips ? authoredClips.FlashAnchor : flash;
            if (!tip || Vector3.Dot(queuedGlintEnd - tip.position, playerCamera.transform.forward) <= .06f) return;
            if (!shotStreak) CreateShotGlints();
            if (queuedOpenAir) EmitDistantGlint(queuedGlintEnd);
            ShowExposureStreak(tip.position, queuedGlintEnd);
        }
        if (!shotGlints) return;
        // Measure the camera motion at the depth of the distant flecks. Express the
        // exposure in 720p pixels so a higher render resolution doesn't change its angle.
        var eye = playerCamera.transform;
        if (shotGlints.particleCount > 0)
        {
            var screen = playerCamera.WorldToViewportPoint(previousGlintFocus);
            Vector2 shift = new Vector2((screen.x - .5f) * playerCamera.aspect, screen.y - .5f);
            float dt = Mathf.Max(.001f, Time.deltaTime);
            Vector2 smear = screen.z > 0f ? Vector2.ClampMagnitude(shift * (720f / (60f * dt)), 7f) : Vector2.zero;
            glintProperties.SetVector(MotionAt720, new Vector4(smear.x, smear.y, 0f, 0f));
            glintRenderer.SetPropertyBlock(glintProperties);
        }
        previousGlintFocus = eye.position + eye.forward * 32f;
    }

    void ShowExposureStreak(Vector3 start, Vector3 end)
    {
        float variant = (float)glintVariation.NextDouble();
        shotStreak.enabled = variant < .60f;
        if (!shotStreak.enabled) return;
        streakSince = Time.time;
        // A bright exposure spans the flash and its new glint for one 60 Hz frame.
        // Shorter accents occupy only the far part of that same screen-space stroke.
        float tail = variant < .26f ? .001f : Mathf.Lerp(.018f, .09f, shotPhase);
        shotStreak.SetPosition(0, Vector3.Lerp(start, end, tail));
        shotStreak.SetPosition(1, end);
        float alpha = variant < .26f ? .94f : .45f;
        shotStreak.startColor = new Color(1f, .60f, .34f, alpha * .55f);
        shotStreak.endColor = new Color(1f, .88f, .68f, alpha);
    }

    void EmitDistantGlint(Vector3 position)
    {
        if (!shotGlints.isPlaying) shotGlints.Play(false);
        var particle = new ParticleSystem.EmitParams
        {
            position = position,
            startLifetime = Mathf.Lerp(1.55f, 2.5f, (float)glintVariation.NextDouble()),
            startSize = Mathf.Lerp(.115f, .165f, (float)glintVariation.NextDouble()),
            startColor = new Color(.89f, .95f, 1f, Mathf.Lerp(.68f, 1f, shotPhase))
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
        shotStreak.endWidth = .032f;
        shotStreak.sharedMaterial = shotGlintMaterial;
        var lineProperties = new MaterialPropertyBlock();
        lineProperties.SetFloat(Stroke, 1f);
        shotStreak.SetPropertyBlock(lineProperties);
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
        main.maxParticles = 28;
        var emission = shotGlints.emission;
        emission.enabled = false;
        var shape = shotGlints.shape;
        shape.enabled = false;
        var fade = new Gradient();
        fade.SetKeys(new[] { new GradientColorKey(Color.white, 0f), new GradientColorKey(Color.white, 1f) },
            new[] { new GradientAlphaKey(1f, 0f), new GradientAlphaKey(.84f, .38f),
                new GradientAlphaKey(.40f, .73f), new GradientAlphaKey(0f, 1f) });
        var color = shotGlints.colorOverLifetime;
        color.enabled = true;
        color.color = fade;
        glintRenderer = shotGlints.GetComponent<ParticleSystemRenderer>();
        glintRenderer.renderMode = ParticleSystemRenderMode.Billboard;
        glintRenderer.allowRoll = false;
        glintRenderer.sharedMaterial = shotGlintMaterial;
        glintRenderer.shadowCastingMode = ShadowCastingMode.Off;
        glintRenderer.receiveShadows = false;
        glintProperties = new MaterialPropertyBlock();
        previousGlintFocus = playerCamera.transform.position + playerCamera.transform.forward * 32f;
    }

    void ClearShotGlints()
    {
        glintQueued = false;
        if (shotStreak) shotStreak.enabled = false;
        if (shotGlints) shotGlints.Clear(false);
    }
}
