using UnityEngine;

public sealed partial class BenSongFirstPersonView
{
    const int MagazineSize = 30;
    const int MaxReserve = 120;
    internal const float RepeatDelay = .105f;

    [Header("Âm thanh góc nhìn thứ nhất")]
    [SerializeField] AudioClip[] reportVariations;
    [SerializeField] AudioClip releaseSound, seatSound, returnSound;
    [SerializeField] AudioClip magazineSeatFoley;
    [SerializeField, Range(0f, 1f)] float effectsVolume = .68f;

    public int Magazine { get; private set; } = MagazineSize;
    public int Reserve { get; private set; } = 90;
    public bool WantsPrecision { get; private set; }
    public int RefillReserve()
    {
        int gained = MaxReserve - Reserve;
        Reserve += gained;
        return gained;
    }

    Camera playerCamera;
    Transform presentation, presentationForward;
    AudioSource reports, foley;
    float aimWeight, restFov, cooldown;
    int variation;
    bool triggerHeld, requireRelease, haveAimSolution;
    Quaternion aimCorrection = Quaternion.identity;
    Vector3 aimTranslation;

    void InitializePlayer()
    {
        playerCamera = GetComponentInParent<Camera>();
        if (!playerCamera || !navigation) return;
        restFov = playerCamera.fieldOfView;
        if (!playerCamera.GetComponent<AudioListener>() && !FindAnyObjectByType<AudioListener>())
            playerCamera.gameObject.AddComponent<AudioListener>();
        if (!reports) reports = NewAudioSource();
        if (!foley) foley = NewAudioSource();
        if (!presentation && motion)
            foreach (Transform part in motion.GetComponentsInChildren<Transform>(true))
            {
                if (part.name == "PresentationAnchor") presentation = part;
                if (part.name == "PresentationForward") presentationForward = part;
            }
    }

    AudioSource NewAudioSource()
    {
        var source = gameObject.AddComponent<AudioSource>();
        source.playOnAwake = false;
        source.spatialBlend = 0f;
        source.volume = effectsVolume;
        return source;
    }

    void ResetAim()
    {
        WantsPrecision = false;
        aimWeight = cooldown = 0f;
        haveAimSolution = triggerHeld = false;
        if (playerCamera && restFov > 0f) playerCamera.fieldOfView = restFov;
    }

    void ReleasePlayer()
    {
        ResetAim();
        ClearMuzzleSmoke();
        if (casingParticles) casingParticles.Stop(false, ParticleSystemStopBehavior.StopEmittingAndClear);
        if (reports) reports.Stop();
        if (foley) foley.Stop();
    }

    void TickControls(bool active, bool aim, bool trigger, bool reload, float dt)
    {
        bool continuingInterval = triggerHeld && cooldown > 0f && dt <= RepeatDelay;
        cooldown -= dt;
        if (!active)
        {
            requireRelease = true;
            triggerHeld = false;
            aim = trigger = false;
        }
        else if (requireRelease)
        {
            requireRelease = trigger;
            trigger = false;
        }
        if (active && reload && current != Pose.Reload && Magazine < MagazineSize && Reserve > 0)
            StartAction(Pose.Reload);

        WantsPrecision = aim && current != Pose.Reload && !navigation.IsSliding;
        aimWeight = Mathf.MoveTowards(aimWeight, WantsPrecision ? 1f : 0f, dt * (WantsPrecision ? 5.5f : 7f));
        if (playerCamera && restFov > 0f)
            playerCamera.fieldOfView = Mathf.Lerp(restFov, restFov * .81f, Mathf.SmoothStep(0f, 1f, aimWeight));

        if (trigger && current != Pose.Reload && cooldown <= 0f)
        {
            if (Magazine > 0)
            {
                Magazine--;
                StartAction(Pose.Fire);
                EmitCasing();
                smokeShotPending = true;
                if (reports && reportVariations != null && reportVariations.Length > 0)
                {
                    AudioClip clip = reportVariations[variation++ % reportVariations.Length];
                    if (clip) reports.PlayOneShot(clip);
                }
                ShowSurfaceContact();
                navigation.AddShotClimb(aimWeight);
                // Carry ordinary frame overshoot. Start a fresh interval after a hitch or reload.
                cooldown = RepeatDelay + (continuingInterval ? cooldown : 0f);
            }
            else if (!triggerHeld && foley && seatSound) foley.PlayOneShot(seatSound, .22f);
        }
        if (!trigger && cooldown < 0f) cooldown = 0f;
        triggerHeld = trigger;
    }

    void StartAction(Pose pose)
    {
        if (pose == Pose.Fire) BeginShotPresentation();
        current = pose;
        elapsed = 0f;
    }

    void AdvanceReload(float from, float to)
    {
        if (!foley) return;
        void Cue(float phase, AudioClip sound)
        {
            if (sound && from < phase && to >= phase) foley.PlayOneShot(sound, .75f);
        }
        Cue(.13f, releaseSound);
        if (UsesClips && magazineSeatFoley) Cue(.28f, magazineSeatFoley);
        else Cue(.61f, seatSound);
        Cue(.69f, returnSound);
    }

    void FinishReload()
    {
        int transfer = Mathf.Min(MagazineSize - Magazine, Reserve);
        Magazine += transfer;
        Reserve -= transfer;
    }

    void FrameAim()
    {
        if (!playerCamera || !motion) return;
        var basis = motion.parent;
        if (!basis) return;
        // Solve off the current idle animation. Preserve the clip's movement during an action.
        if (current == Pose.Hold || !haveAimSolution)
        {
            if (!presentation || !UsesClips) return;
            Vector3 anchor = basis.InverseTransformPoint(presentation.position);
            var tip = presentationForward ? presentationForward : authoredClips.FlashAnchor;
            Vector3 direction = basis.InverseTransformDirection(tip.position - presentation.position);
            Vector3 forward = basis.InverseTransformDirection(playerCamera.transform.forward);
            if (direction.sqrMagnitude < .00001f) return;
            aimCorrection = Quaternion.FromToRotation(direction, forward);
            Vector3 target = basis.InverseTransformPoint(playerCamera.transform.position) + forward * .395f;
            aimTranslation = target - (motion.localPosition + aimCorrection * (anchor - motion.localPosition));
            haveAimSolution = true;
        }
        float weight = Mathf.SmoothStep(0f, 1f, aimWeight);
        motion.SetLocalPositionAndRotation(motion.localPosition + weight * aimTranslation,
            Quaternion.Slerp(Quaternion.identity, aimCorrection, weight) * motion.localRotation);
    }
}
