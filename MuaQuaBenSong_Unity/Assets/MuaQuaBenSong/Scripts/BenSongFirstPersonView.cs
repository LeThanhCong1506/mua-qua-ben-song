using UnityEngine;
using UnityEngine.EventSystems;

[DisallowMultipleComponent]
public sealed partial class BenSongFirstPersonView : MonoBehaviour
{
    public enum Pose { Hold, Reload, Fire, Equip }

    public const float ReloadSeconds = 1.22f;
    public const float FireSeconds = .31f;
    public const float EquipClipSeconds = 2.40f;
    public const float EquipPlaybackSpeed = 1.30f;
    public const float EquipSeconds = EquipClipSeconds / EquipPlaybackSpeed;
    const float Cycle = Mathf.PI * 2f;
    const float AimDriftScale = 1.82f;
    const float StandingSwayDegrees = .15890688f;
    const float WalkingSwayDegrees = .3240864f;

    [SerializeField] Transform motion;
    [SerializeField] Transform support;
    [SerializeField] Transform flash;
    [SerializeField] BenSongViewClips authoredClips;
    [SerializeField] Vector3 carryPivot = new Vector3(.241f, -.184f, .319f);
    [SerializeField] Vector3 supportPivot = new Vector3(.031f, -.161f, .438f);
    [Header("Sprint carry")]
    [SerializeField] Vector3 sprintAngles = new Vector3(12f, -25f, -15f);
    [SerializeField, Range(0f, .15f)] float sprintDrop = .065f;

    struct RestPose
    {
        public Vector3 position;
        public Quaternion rotation;

        public RestPose(Transform target)
        {
            position = target.localPosition;
            rotation = target.localRotation;
        }

        public void Apply(Transform target, Vector3 pivot, Vector3 offset, Vector3 angles)
        {
            var turn = Quaternion.Euler(angles);
            target.SetLocalPositionAndRotation(position + rotation * (offset + pivot - turn * pivot),
                rotation * turn);
        }
    }

    XemBenSong navigation;
    RestPose carryRest, supportRest;
    Vector3 flashSize, previousPosition;
    Quaternion previousRotation;
    Vector2 turn;
    Vector3 shotOffset, shotVelocity;
    float shotPhase;
    Renderer flashRenderer;
    MaterialPropertyBlock flashProperties;
    static readonly int FlashPhase = Shader.PropertyToID("_Phase");
    static readonly int FlashGain = Shader.PropertyToID("_Gain");
    Pose current;
    float elapsed, breath, stride, walkWeight, sprintWeight;
    float aimDriftPhase, aimDriftDegrees;
    bool ready, previewing;
    bool UsesClips => authoredClips && authoredClips.IsConfigured;

    public void ConfigureClips(BenSongViewClips clips)
    {
        RestoreRest();
        authoredClips = clips;
        CaptureRest();
        ResetMotion();
    }

    public void Configure(Transform motion, Transform support, Transform flash)
    {
        RestoreRest();
        this.motion = motion;
        this.support = support;
        this.flash = flash;
        CaptureRest();
    }

    void OnEnable()
    {
        navigation = GetComponentInParent<XemBenSong>();
        if (Application.isPlaying) InitializePlayer();
        CaptureRest();
        ResetMotion();
    }

    void OnDisable()
    {
        if (Application.isPlaying) ReleasePlayer();
        RestoreRest();
        if (authoredClips) authoredClips.Release();
        ready = previewing = false;
    }

    void CaptureRest()
    {
        ready = motion && (support || UsesClips);
        if (!ready) return;
        carryRest = new RestPose(motion);
        if (support) supportRest = new RestPose(support);
        if (flash)
        {
            flashSize = flash.localScale;
            flashRenderer = flash.GetComponent<Renderer>();
            flashProperties ??= new MaterialPropertyBlock();
            flash.gameObject.SetActive(false);
        }
    }

    void RestoreRest()
    {
        if (!ready) return;
        if (motion) motion.SetLocalPositionAndRotation(carryRest.position, carryRest.rotation);
        if (support) support.SetLocalPositionAndRotation(supportRest.position, supportRest.rotation);
        if (flash)
        {
            flash.localScale = flashSize;
            flash.gameObject.SetActive(false);
        }
    }

    void Update()
    {
        if (!ready || previewing) return;
        bool active = navigation && navigation.GameplayInputActive && Application.isFocused &&
            Time.timeScale > 0f && GUIUtility.hotControl == 0 &&
            (!EventSystem.current || !EventSystem.current.IsPointerOverGameObject());
        if (active && !Input.GetKey(KeyCode.LeftAlt) && !Input.GetKey(KeyCode.RightAlt))
        {
            if (Input.GetKeyDown(KeyCode.Alpha1) || Input.GetKeyDown(KeyCode.Keypad1)) SelectWeaponSlot(1);
            else if (Input.GetKeyDown(KeyCode.Alpha2) || Input.GetKeyDown(KeyCode.Keypad2)) SelectWeaponSlot(2);
        }
        TickControls(active, active && Input.GetMouseButton(1), active && Input.GetMouseButton(0),
            active && Input.GetKeyDown(KeyCode.R), Time.deltaTime);
    }

    void LateUpdate()
    {
        if (!ready || previewing) return;
        float dt = Time.deltaTime;
        DrawSurfaceMarks();
        TrackCamera(dt);
        if (dt <= 0f) return;
        float rate = UsesClips ? Cycle / authoredClips.HoldSeconds : 1.53f;
        // The imported hold rolls the whole model. Settle that cycle as the sights come up.
        float aim = UsesClips ? Mathf.SmoothStep(0f, 1f, aimWeight) : 0f;
        breath = Mathf.Repeat(breath + dt * rate * (1f - aim), Cycle);
        aimDriftPhase = Mathf.Repeat(aimDriftPhase + dt * (Cycle / 32f), Cycle);
        if (navigation)
        {
            float still = navigation.Posture == XemBenSong.Stance.Crouched ? .60f * StandingSwayDegrees : StandingSwayDegrees;
            float target = navigation.Posture == XemBenSong.Stance.Prone ? .30f * StandingSwayDegrees :
                Mathf.Lerp(still, WalkingSwayDegrees, walkWeight / .68f);
            bool carrying = (current == Pose.Hold || current == Pose.Fire) && stowElapsed == 0f;
            target *= carrying ? 1f - sprintWeight : 0f;
            aimDriftDegrees = Mathf.MoveTowards(aimDriftDegrees, target, .40f * dt);
        }
        else aimDriftDegrees = 0f;
        float duration = Duration(current);
        AdvanceShotMotion(ref shotOffset, ref shotVelocity, dt);
        Sample(current, Mathf.Clamp01(elapsed / duration), breath, stride, walkWeight, turn, sprintWeight);
        if (stowElapsed > 0f)
        {
            float lower = Ease(0f, StowSeconds, stowElapsed);
            new RestPose(motion).Apply(motion, carryPivot, lower * new Vector3(-.038f, -.455f, -.022f),
                lower * new Vector3(6f, -2.5f, -1.8f));
        }
        UpdateShotGlints();
        UpdateMuzzleSmoke();
        if (current == Pose.Hold || (current == Pose.Equip && !equipHasControl)) return;
        AdvanceAction(dt, duration);
    }

    void AdvanceAction(float dt, float duration)
    {
        float previous = elapsed;
        elapsed += dt;
        if (current == Pose.Reload) AdvanceReload(previous / duration, elapsed / duration);
        if (current == Pose.Equip) AdvanceEquip(previous, elapsed);
        if (elapsed >= duration)
        {
            if (current == Pose.Reload) FinishReload();
            current = Pose.Hold;
        }
    }

    float Duration(Pose pose) => pose == Pose.Equip ? EquipSeconds :
        UsesClips ? authoredClips.Duration(pose) : pose == Pose.Reload ? ReloadSeconds : FireSeconds;

    void TrackCamera(float dt)
    {
        transform.GetPositionAndRotation(out var position, out var rotation);
        Vector3 travel = position - previousPosition;
        Vector3 forward = Quaternion.Inverse(previousRotation) * (rotation * Vector3.forward);
        previousPosition = position;
        previousRotation = rotation;
        // The numbered viewpoint shortcuts can cut directly to another part of the river.
        float cutDistance = Mathf.Max(1.2f, 11f * dt);
        if (dt <= 0f || dt > .25f || travel.sqrMagnitude > cutDistance * cutDistance || forward.z < .69f)
        {
            turn = Vector2.zero;
            stride = walkWeight = sprintWeight = 0f;
            return;
        }

        float speed = Mathf.Sqrt(travel.x * travel.x + travel.z * travel.z) / dt;
        float baseSpeed = navigation ? Mathf.Max(.01f, navigation.speed) : 3.5f;
        float walking = Mathf.Clamp01(speed / baseSpeed);
        walkWeight = Mathf.Lerp(walkWeight, walking, 1f - Mathf.Exp(-8.5f * dt));
        bool wantsRun = current == Pose.Hold && navigation && navigation.IsSprinting && !WantsPrecision;
        float targetSprint = wantsRun ? Mathf.InverseLerp(.08f, 1.55f, speed / baseSpeed) : 0f;
        sprintWeight = Mathf.MoveTowards(sprintWeight, targetSprint,
            dt * (targetSprint > sprintWeight ? 3.8f : 6.5f));
        float cadence = Mathf.Lerp(Mathf.Min(speed, 5.4f) * 1.72f,
            Mathf.Min(speed / baseSpeed, 2.5f) * 4.35f, sprintWeight);
        stride = Mathf.Repeat(stride + cadence * dt, Cycle);
        var degrees = new Vector2(Mathf.Atan2(forward.x, forward.z),
            -Mathf.Asin(Mathf.Clamp(forward.y, -1f, 1f))) * Mathf.Rad2Deg;
        var turning = Vector2.ClampMagnitude(degrees / (115f * dt), 1f);
        turn = Vector2.Lerp(turn, turning, 1f - Mathf.Exp(-10f * dt));
    }

    // A fixed phase uses the same curves as Play, so each animation can be reviewed frame by frame.
    public void PreviewPose(Pose pose, float normalizedTime)
    {
        if (!BeginPreview()) return;
        float phase = Mathf.Clamp01(normalizedTime);
        Sample(pose, phase, pose == Pose.Hold ? phase * Cycle : 0f, 0f, 0f, Vector2.zero);
    }

    // Phases are fractions of a full cycle. Turn x is yaw right, y is pitch down.
    public void PreviewHold(float breathCycle, float strideCycle, float walking, Vector2 turning)
    {
        if (!BeginPreview()) return;
        Sample(Pose.Hold, 0f, breathCycle * Cycle, strideCycle * Cycle,
            Mathf.Clamp01(walking), Vector2.ClampMagnitude(turning, 1f));
    }

    public void PreviewSprint(float strideCycle, float running)
    {
        if (!BeginPreview()) return;
        Sample(Pose.Hold, 0f, 0f, strideCycle * Cycle, 1f, Vector2.zero, Mathf.Clamp01(running));
    }

    bool BeginPreview()
    {
        if (!ready) CaptureRest();
        previewing = ready;
        return ready;
    }

    public void ResumePlayback()
    {
        RestoreRest();
        previewing = false;
        ResetMotion();
    }

    void ResetMotion()
    {
        transform.GetPositionAndRotation(out previousPosition, out previousRotation);
        current = Pose.Hold;
        elapsed = breath = stride = walkWeight = sprintWeight = 0f;
        stowElapsed = 0f;
        requestedWeaponSlot = activeWeaponSlot;
        aimDriftPhase = aimDriftDegrees = 0f;
        turn = Vector2.zero;
        shotOffset = shotVelocity = Vector3.zero;
        shotPhase = 0f;
        ResetAim();
    }

    void BeginShotPresentation()
    {
        shotPhase = Mathf.Repeat(shotPhase + .618034f, 1f);
        float recoilScale = navigation ? navigation.ShotRecoilScale : XemBenSong.StandingShotRecoil;
        shotVelocity += ShotImpulse(shotPhase) * recoilScale;
    }

    static Vector3 ShotImpulse(float phase)
    {
        float variation = Mathf.Sin(phase * Cycle);
        return new Vector3(65f + 4f * variation, 46f - 3f * variation, 36f * variation);
    }

    static void AdvanceShotMotion(ref Vector3 position, ref Vector3 velocity, float dt)
    {
        if (position.sqrMagnitude + velocity.sqrMagnitude < .000001f)
        {
            position = velocity = Vector3.zero;
            return;
        }
        // Each accepted shot adds velocity. The two slower angular channels settle after the translation.
        DampedStep(ref position.x, ref velocity.x, 22f, 27f, dt);
        DampedStep(ref position.y, ref velocity.y, 15f, 19f, dt);
        DampedStep(ref position.z, ref velocity.z, 19f, 23f, dt);
    }

    static void DampedStep(ref float position, ref float velocity, float damping, float frequency, float dt)
    {
        float decay = Mathf.Exp(-damping * dt);
        float c = Mathf.Cos(frequency * dt), s = Mathf.Sin(frequency * dt) / frequency;
        float start = position;
        position = decay * (start * c + (velocity + damping * start) * s);
        velocity = decay * (velocity * c - (damping * velocity + (damping * damping + frequency * frequency) * start) * s);
    }

    static float Ease(float start, float end, float phase)
    {
        return Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(start, end, phase));
    }

    void Sample(Pose pose, float t, float breathing, float step, float walking, Vector2 turning,
        float running = 0f)
    {
        // Both hands and the prop ride this one transform throughout hold, walk and turn.
        float inhale = UsesClips ? 0f :
            (Mathf.Sin(breathing) + .18f * Mathf.Sin(2f * breathing)) * (1f - .45f * walking);
        float sway = Mathf.Sin(step) * walking;
        float lift = (Mathf.Sin(2f * step + .35f) + .22f * Mathf.Sin(4f * step - .2f))
            * (1f + .12f * Mathf.Sin(step)) * walking;
        var offset = new Vector3(.006f * sway - .010f * turning.x,
            .0032f * inhale + .0045f * lift + .006f * turning.y,
            .002f * inhale - .0025f * lift);
        var angles = new Vector3(.36f * inhale + .48f * lift - 1.35f * turning.y,
            .15f * inhale + .25f * sway - 1.65f * turning.x, -.75f * sway + .72f * turning.x);
        if (running > 0f)
        {
            float carry = Mathf.SmoothStep(0f, 1f, running);
            float rebound = Mathf.Cos(2f * step + .35f) * walking;
            offset += carry * new Vector3(.014f + .015f * sway, -sprintDrop + .01f * lift,
                -.025f - .008f * rebound);
            angles += carry * (sprintAngles + new Vector3(1.3f * lift, 1.5f * sway, 2.3f * sway));
        }
        if (pose == Pose.Equip)
        {
            float seconds = t * EquipClipSeconds;
            const float baseLiftRate = 1.135f;
            float liftTime = seconds * (baseLiftRate * 1.30f);
            float entering = 1f - Ease(-.045f, .88f, liftTime);
            float lifted = Ease(.12f, .91f, liftTime) * (1f - Ease(1.54f, 2.19f, seconds));
            float crest = Ease(.30f, .86f, liftTime) * (1f - Ease(.86f / baseLiftRate, 1.43f, seconds));
            // Lift the shared pivot as the baked rig rotates into view. Rejoin its
            // original path before the fingers arrive, on the original contact clock.
            float liftArc = Ease(.17f, .54f, seconds) * (1f - Ease(.54f, .80f, seconds));
            float settling = Ease(1.77f, 2.14f, seconds) * (1f - Ease(2.14f, 2.40f, seconds));
            offset += new Vector3(-.038f*entering - .009f*lifted + .005f*settling,
                -.455f*entering + .02258f*liftArc + .014f*lifted + .012f*crest - .008f*settling, -.022f*entering);
            angles += new Vector3(6f*entering - 1.8f*lifted + 1.1f*settling,
                -2.5f*entering - 1.5f*lifted + .55f*settling, -1.8f*lifted - 1.6f*crest + .7f*settling);

            // The load shifts across both arms together. Let the roll trail the lateral movement.
            float weight = Ease(.12f, .64f, seconds) * (1f - Ease(1.86f, EquipClipSeconds, seconds));
            float side = Mathf.Sin(3.7f * seconds - .55f) + .23f * Mathf.Sin(6.1f * seconds + .58f);
            float rise = Mathf.Sin(2.75f * seconds + .63f);
            float roll = Mathf.Sin(3.7f * seconds - .83f);
            offset += weight * new Vector3(.0017f * side, .00085f * rise, 0f);
            angles += weight * new Vector3(-.065f * rise, .11f * side, -.22f * roll);
        }
        var kick = shotOffset;
        if (previewing)
        {
            kick = Vector3.zero;
            var velocity = pose == Pose.Fire ? ShotImpulse(.618034f) * XemBenSong.StandingShotRecoil : Vector3.zero;
            AdvanceShotMotion(ref kick, ref velocity, t * Duration(pose));
        }
        if (UsesClips)
        {
            float aim = previewing ? 0f : Mathf.SmoothStep(0f, 1f, aimWeight);
            carryRest.Apply(motion, carryPivot, offset * (1f - aim), angles * (1f - aim));
            authoredClips.Sample(pose, t, breathing / Cycle, previewing ? 0f : Time.deltaTime);
            // Solve the rest framing first. Otherwise entering aim mid-shot can bake the
            // displaced pose into the optical alignment until the entire burst finishes.
            if (aim > 0f) FrameAim();
            if (!previewing) ApplyHandSway(aim, step, walking);
            ApplyShotMotion(kick);
            if (flash && pose == Pose.Fire) flash.position = authoredClips.FlashAnchor.position;
            // Flash is a visual accent only, synchronized to seconds from the action start.
            SampleFlash(pose, t * authoredClips.Duration(pose));
            return;
        }
        var handOffset = Vector3.zero;
        var handAngles = Vector3.zero;
        if (pose == Pose.Reload)
        {
            float lower = Ease(0f, .34f, t) * (1f - Ease(.61f, 1f, t));
            float hand = Ease(.12f, .46f, t) * (1f - Ease(.54f, .88f, t));
            float wrist = Ease(.15f, .49f, t) * (1f - Ease(.58f, .92f, t));
            float settle = Ease(.77f, .89f, t) * (1f - Ease(.89f, 1f, t));
            offset += new Vector3(.025f * lower, -.073f * lower + .006f * settle, -.035f * lower);
            angles += new Vector3(10f * lower - 1.2f * settle, -12f * lower, -19f * lower);
            handOffset = new Vector3(-.055f - .055f * (1f - hand), -.24f, -.056f) * hand;
            handAngles = new Vector3(17f, 3f, 12f) * wrist;
        }

        carryRest.Apply(motion, carryPivot, offset, angles);
        supportRest.Apply(support, supportPivot, handOffset, handAngles);
        if (!previewing) ApplyHandSway(Mathf.SmoothStep(0f, 1f, aimWeight), step, walking);
        ApplyShotMotion(kick);
        SampleFlash(pose, t * FireSeconds);
    }

    void ApplyHandSway(float aim, float step, float walking)
    {
        if (aimDriftDegrees <= 0f || !playerCamera) return;
        // A slow, smooth path with different phases on each axis; blend in the current step.
        float p = aimDriftPhase;
        float side = .72f * Mathf.Sin(5f*p) + .28f * Mathf.Sin(8f*p + .8f);
        float lift = .68f * Mathf.Sin(7f*p + 1.2f) + .32f * Mathf.Sin(4f*p - .6f);
        float footfall = .35f * Mathf.Clamp01(walking / .68f);
        lift = Mathf.Lerp(lift, Mathf.Cos(2f*step), footfall);
        side = Mathf.Lerp(side, Mathf.Sin(step), footfall);

        // Keep the fine motion running even at the ends of the slow arc.
        // All stationary poses share the standing timbre so their slow and fine motion scale together.
        float walkingBoost = Mathf.InverseLerp(StandingSwayDegrees, WalkingSwayDegrees, aimDriftDegrees);
        float tremor = .026f * Mathf.Lerp(1.3453543f, 1.42f, walkingBoost);
        float sideTremor = tremor * (1f - .5f*Mathf.Abs(side)) * Mathf.Sin(103f*p + .6f*Mathf.Sin(9f*p));
        float liftTremor = tremor * (1f - .5f*Mathf.Abs(lift)) * Mathf.Sin(87f*p + 1.1f + .4f*Mathf.Sin(7f*p));
        float strength = Mathf.Lerp(.85f, 1f, aim) * aimDriftDegrees * AimDriftScale;
        var angles = new Vector3(-1.08f*lift - liftTremor, 1.08f*side + sideTremor, 0f) * strength;
        // Rotate the model around the eye so the two sight marks continue to read as one.
        var eye = playerCamera.transform;
        var rotation = eye.rotation * Quaternion.Euler(angles) * Quaternion.Inverse(eye.rotation);
        motion.SetPositionAndRotation(eye.position + rotation * (motion.position - eye.position),
            rotation * motion.rotation);
    }

    void ApplyShotMotion(Vector3 kick)
    {
        if (kick == Vector3.zero) return;
        kick *= 1.44f;
        float aim = previewing ? 0f : Mathf.SmoothStep(0f, 1f, aimWeight);
        // Keep the hand contact points together. At eye level favor depth over roll so
        // the silhouette of the moving side detail stays readable against the scenery.
        float angularTravel = Mathf.Lerp(1f, .59f, aim);
        var offset = new Vector3(.0045f * kick.z, .004f * kick.y,
            -Mathf.Lerp(.053f, .041f, aim) * kick.x);
        var angles = new Vector3(-4.9f * kick.y, .85f * kick.z, 1.5f * kick.z) * angularTravel;
        new RestPose(motion).Apply(motion, carryPivot, offset, angles);
    }

    void SampleFlash(Pose pose, float seconds)
    {
        if (!flash) return;
        bool lit = pose == Pose.Fire && seconds < .05f;
        if (flash.gameObject.activeSelf != lit) flash.gameObject.SetActive(lit);
        if (!lit) return;
        float phase = previewing ? .618034f : shotPhase;
        float progress = seconds / .05f;
        flash.localScale = flashSize * (.83f + .25f * phase + .2f * progress);
        if (!flashRenderer) return;
        flashProperties.SetFloat(FlashPhase, Cycle * phase + .25f * progress);
        flashProperties.SetFloat(FlashGain, (1f - progress) * (1f - progress));
        flashRenderer.SetPropertyBlock(flashProperties);
    }
}
