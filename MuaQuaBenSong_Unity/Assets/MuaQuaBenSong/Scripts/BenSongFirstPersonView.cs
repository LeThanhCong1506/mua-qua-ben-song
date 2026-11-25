using UnityEngine;
using UnityEngine.EventSystems;

[DisallowMultipleComponent]
public sealed class BenSongFirstPersonView : MonoBehaviour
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
    float elapsed, breath, stride, walkWeight;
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
        CaptureRest();
        ResetMotion();
    }

    void OnDisable()
    {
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
        if (!ready || previewing || !Application.isFocused || Time.timeScale <= 0f ||
            (navigation && !navigation.isActiveAndEnabled)) return;

        bool reload = Input.GetKeyDown(KeyCode.R);
        bool fire = Input.GetMouseButtonDown(0);
        if ((!reload && !fire) || current == Pose.Reload || GUIUtility.hotControl != 0 ||
            (EventSystem.current && EventSystem.current.IsPointerOverGameObject())) return;

        if (reload || current == Pose.Hold || elapsed > Duration(Pose.Fire) * .55f)
        {
            // Retain the previous frame's visible recoil when a new visual beat interrupts it.
            interruptedKick = current == Pose.Fire ? sampledKick : Vector2.zero;
            current = reload ? Pose.Reload : Pose.Fire;
            elapsed = 0f;
        }
    }

    void LateUpdate()
    {
        if (!ready || previewing) return;
        float dt = Time.deltaTime;
        TrackCamera(dt);
        if (dt <= 0f) return;
        float rate = UsesClips ? Cycle / authoredClips.HoldSeconds : 1.53f;
        breath = Mathf.Repeat(breath + dt * rate, Cycle);
        float duration = Duration(current);
        Sample(current, Mathf.Clamp01(elapsed / duration), breath, stride, walkWeight, turn);
        if (current == Pose.Hold) return;
        elapsed += dt;
        if (elapsed >= duration) current = Pose.Hold;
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
            stride = walkWeight = 0f;
            return;
        }

        float speed = Mathf.Sqrt(travel.x * travel.x + travel.z * travel.z) / dt;
        float walking = Mathf.Clamp01(speed / 3.5f);
        walkWeight = Mathf.Lerp(walkWeight, walking, 1f - Mathf.Exp(-8.5f * dt));
        stride = Mathf.Repeat(stride + Mathf.Min(speed, 5.4f) * 1.72f * dt, Cycle);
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
        elapsed = breath = stride = walkWeight = 0f;
        turn = sampledKick = interruptedKick = Vector2.zero;
    }

    static float Ease(float start, float end, float phase)
    {
        return Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(start, end, phase));
    }

    void Sample(Pose pose, float t, float breathing, float step, float walking, Vector2 turning)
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
