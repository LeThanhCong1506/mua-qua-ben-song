using UnityEngine;

public sealed partial class BenSongFirstPersonView
{
    const int MagazineSize = 30;
    const int MaxReserve = 120;
    internal const float RepeatDelay = .105f;
    const float StowSeconds = .24f;

    [Header("Âm thanh góc nhìn thứ nhất")]
    [SerializeField] AudioClip[] reportVariations;
    [SerializeField] AudioClip releaseSound, seatSound, returnSound;
    [SerializeField] AudioClip magazineSeatFoley;
    [SerializeField] AudioClip equipSound;
    const float EquipSoundStart = .736f;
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
    int activeWeaponSlot = 1, requestedWeaponSlot = 1;
    float stowElapsed;
    bool triggerHeld, requireRelease, haveAimSolution;
    bool equipHasControl;
    Quaternion aimCorrection = Quaternion.identity, shotAimCorrection = Quaternion.identity;
    Vector3 aimTranslation, shotAimTranslation;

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
        ClearShotGlints();
        if (casingParticles) casingParticles.Stop(false, ParticleSystemStopBehavior.StopEmittingAndClear);
        if (reports) reports.Stop();
        if (foley) foley.Stop();
    }

    void TickControls(bool active, bool aim, bool trigger, bool reload, float dt)
    {
        if (current == Pose.Equip)
        {
            if (equipHasControl != active && equipSound && foley && foley.clip == equipSound)
            {
                if (active) foley.UnPause();
                else foley.Pause();
            }
            equipHasControl = active;
            requireRelease = trigger || !active;
            return;
        }
        bool switching = requestedWeaponSlot != activeWeaponSlot && current != Pose.Reload;
        if (switching)
        {
            aim = trigger = reload = false;
            if (active)
            {
                stowElapsed += dt;
                if (stowElapsed >= StowSeconds)
                {
                    activeWeaponSlot = requestedWeaponSlot;
                    PlayEquip();
                    return;
                }
            }
        }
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
        if (aimWeight == 0f) haveAimSolution = false;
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

    void SelectWeaponSlot(int slot)
    {
        // Before the lowering animation starts, choosing the current slot cancels a queued switch.
        if (stowElapsed == 0f || slot != activeWeaponSlot)
            requestedWeaponSlot = slot;
    }

    // Called once on spawn, and again explicitly when a weapon is equipped.
    public void PlayEquip()
    {
        ResetAim();
        stowElapsed = 0f;
        if (foley)
        {
            foley.Stop();
            foley.clip = null;
        }
        shotOffset = shotVelocity = Vector3.zero;
        equipHasControl = false;
        StartAction(Pose.Equip);
    }

    void AdvanceEquip(float previous, float now)
    {
        if (!foley || !equipSound || previous >= EquipSoundStart || now < EquipSoundStart) return;
        float offset = now - EquipSoundStart;
        if (offset >= equipSound.length) return;
        foley.clip = equipSound;
        foley.time = offset;
        foley.Play();
    }

    void StartAction(Pose pose)
    {
        if (pose == Pose.Fire)
        {
            BeginShotPresentation();
            shotAimCorrection = aimCorrection;
            shotAimTranslation = aimTranslation;
        }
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
        if (equipSound)
        {
            // The second accent is 480 ms into this recording. Match it to the end of the visible movement.
            float returnPhase = UsesClips ? .73f : .85f;
            float startPhase = Mathf.Max(.001f, returnPhase - .48f / Duration(Pose.Reload));
            Cue(startPhase, equipSound);
        }
        else Cue(.69f, returnSound);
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
        // Keep the initial movement of the shot. Rejoin the moving idle pose before the clip ends.
        float follow = current == Pose.Hold ? 1f : 0f;
        if (current == Pose.Fire)
            follow = Ease(RepeatDelay, Duration(Pose.Fire) * .8f, elapsed);
        if (follow > 0f || !haveAimSolution)
        {
            if (!presentation || !UsesClips) return;
            Vector3 anchor = basis.InverseTransformPoint(presentation.position);
            var tip = presentationForward ? presentationForward : authoredClips.FlashAnchor;
            Vector3 direction = basis.InverseTransformDirection(tip.position - presentation.position);
            Vector3 forward = basis.InverseTransformDirection(playerCamera.transform.forward);
            if (direction.sqrMagnitude < .00001f) return;
            Quaternion liveCorrection = Quaternion.FromToRotation(direction, forward);
            Vector3 target = basis.InverseTransformPoint(playerCamera.transform.position) + forward * .395f;
            Vector3 liveTranslation = target - (motion.localPosition + liveCorrection * (anchor - motion.localPosition));
            if (!haveAimSolution)
            {
                shotAimCorrection = liveCorrection;
                shotAimTranslation = liveTranslation;
                haveAimSolution = true;
            }
            aimCorrection = Quaternion.Slerp(shotAimCorrection, liveCorrection, follow);
            aimTranslation = Vector3.Lerp(shotAimTranslation, liveTranslation, follow);
        }
        float weight = Mathf.SmoothStep(0f, 1f, aimWeight);
        motion.SetLocalPositionAndRotation(motion.localPosition + weight * aimTranslation,
            Quaternion.Slerp(Quaternion.identity, aimCorrection, weight) * motion.localRotation);
    }
}
