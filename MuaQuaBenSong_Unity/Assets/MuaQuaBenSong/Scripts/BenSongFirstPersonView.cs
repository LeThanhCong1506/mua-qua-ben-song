using UnityEngine;
using UnityEngine.EventSystems;

[DisallowMultipleComponent]
public sealed partial class BenSongFirstPersonView : MonoBehaviour
{
    public enum Pose { Hold, Reload, Fire }

    public const float ReloadSeconds = 1.22f;
    public const float FireSeconds = .31f;
    const float Cycle = Mathf.PI * 2f;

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
    Vector2 turn, sampledKick, interruptedKick;
    Pose current;
    float elapsed, breath, stride, walkWeight, sprintWeight;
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
        breath = Mathf.Repeat(breath + dt * rate, Cycle);
        float duration = Duration(current);
        Sample(current, Mathf.Clamp01(elapsed / duration), breath, stride, walkWeight, turn, sprintWeight);
        if (aimWeight > 0f) FrameAim();
        UpdateMuzzleSmoke();
        if (current == Pose.Hold) return;
        AdvanceAction(dt, duration);
    }

    void AdvanceAction(float dt, float duration)
    {
        float previous = elapsed;
        elapsed += dt;
        if (current == Pose.Reload) AdvanceReload(previous / duration, elapsed / duration);
        if (elapsed >= duration)
        {
            if (current == Pose.Reload) FinishReload();
            current = Pose.Hold;
        }
    }

    float Duration(Pose pose) => UsesClips ? authoredClips.Duration(pose)
        : pose == Pose.Reload ? ReloadSeconds : FireSeconds;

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
        interruptedKick = Vector2.zero;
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
        turn = sampledKick = interruptedKick = Vector2.zero;
        ResetAim();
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
        if (UsesClips)
        {
            carryRest.Apply(motion, carryPivot, offset, angles);
            authoredClips.Sample(pose, t, breathing / Cycle);
            if (flash && pose == Pose.Fire) flash.position = authoredClips.FlashAnchor.position;
            // Flash is a visual accent only, synchronized to seconds from the action start.
            SampleFlash(pose, t * authoredClips.Duration(pose) / FireSeconds);
            return;
        }
        var handOffset = Vector3.zero;
        var handAngles = Vector3.zero;
        sampledKick = Vector2.zero;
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
        else if (pose == Pose.Fire)
        {
            sampledKick.x = Ease(0f, .105f, t) * (1f - Ease(.105f, .70f, t));
            sampledKick.y = Ease(.44f, .70f, t) * (1f - Ease(.70f, 1f, t));
        }
        if (pose != Pose.Hold)
        {
            float seconds = t * (pose == Pose.Fire ? FireSeconds : ReloadSeconds);
            sampledKick += interruptedKick * (1f - Ease(0f, .10f, seconds));
            float kick = sampledKick.x, rebound = sampledKick.y;
            offset += new Vector3(.003f * kick, .006f * kick, -.045f * kick + .005f * rebound);
            angles += new Vector3(-5.5f * kick + .9f * rebound, -.7f * kick, .9f * kick);
        }

        carryRest.Apply(motion, carryPivot, offset, angles);
        supportRest.Apply(support, supportPivot, handOffset, handAngles);
        SampleFlash(pose, t);
    }

    void SampleFlash(Pose pose, float t)
    {
        if (!flash) return;
        bool lit = pose == Pose.Fire && t < .19f;
        if (flash.gameObject.activeSelf != lit) flash.gameObject.SetActive(lit);
        if (lit) flash.localScale = flashSize * Mathf.Lerp(1f, .46f, Ease(.04f, .19f, t));
    }
}
