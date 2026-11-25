using UnityEngine;
using UnityEngine.EventSystems;

[DisallowMultipleComponent]
public sealed class BenSongFirstPersonView : MonoBehaviour
{
    public enum Pose { Hold, Reload, Fire }

    public const float ReloadSeconds = 1.22f;
    public const float FireSeconds = .31f;

    [SerializeField] Transform motion;
    [SerializeField] Transform support;
    [SerializeField] Transform flash;
    [SerializeField] Vector3 carryPivot = new Vector3(.282f, -.151f, .421f);
    [SerializeField] Vector3 supportPivot = new Vector3(.050f, -.126f, .663f);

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
    Pose current;
    float elapsed, breath, stride, walkWeight;
    bool ready, previewing;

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
        previousPosition = transform.position;
    }

    void OnDisable()
    {
        RestoreRest();
        ready = previewing = false;
        current = Pose.Hold;
        elapsed = breath = stride = walkWeight = 0f;
    }

    void CaptureRest()
    {
        ready = motion && support;
        if (!ready) return;
        carryRest = new RestPose(motion);
        supportRest = new RestPose(support);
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

        if (reload || current == Pose.Hold || elapsed > FireSeconds * .55f)
        {
            current = reload ? Pose.Reload : Pose.Fire;
            elapsed = 0f;
        }
    }

    void LateUpdate()
    {
        if (!ready || previewing) return;
        float dt = Time.deltaTime;
        var position = transform.position;
        float distance = Vector3.Distance(previousPosition, position);
        previousPosition = position;
        if (dt <= 0f) return;

        // Camera shortcuts jump across the set. Only continuous travel drives the gait.
        float speed = distance < 1.3f ? distance / dt : 0f;
        walkWeight = Mathf.MoveTowards(walkWeight, Mathf.Clamp01(speed / 3.5f), dt * 4f);
        stride = Mathf.Repeat(stride + Mathf.Min(speed, 7f) * dt * 3.7f, Mathf.PI * 2f);
        breath = Mathf.Repeat(breath + dt * 1.65f, Mathf.PI * 2f);
        float duration = current == Pose.Reload ? ReloadSeconds : FireSeconds;
        Sample(current, Mathf.Clamp01(elapsed / duration), breath, stride, walkWeight);
        if (current == Pose.Hold) return;
        elapsed += dt;
        if (elapsed >= duration) current = Pose.Hold;
    }

    // A fixed phase uses the same curves as Play, so each animation can be reviewed frame by frame.
    public void PreviewPose(Pose pose, float normalizedTime)
    {
        if (!ready) CaptureRest();
        if (!ready) return;
        previewing = true;
        float phase = Mathf.Clamp01(normalizedTime);
        Sample(pose, phase, pose == Pose.Hold ? phase * Mathf.PI * 2f : 0f, 0f, 0f);
    }

    public void ResumePlayback()
    {
        RestoreRest();
        previousPosition = transform.position;
        previewing = false;
        current = Pose.Hold;
        elapsed = breath = stride = walkWeight = 0f;
    }

    static float Ease(float start, float end, float phase)
    {
        return Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(start, end, phase));
    }

    void Sample(Pose pose, float t, float breathing, float step, float walking)
    {
        float inhale = Mathf.Sin(breathing);
        float sway = Mathf.Sin(step) * walking;
        float lift = Mathf.Sin(step * 2f) * walking;
        var offset = new Vector3(.006f * sway, .0035f * inhale + .004f * lift, 0f);
        var angles = new Vector3(.52f * inhale + .55f * lift, .2f * inhale, -.8f * sway);
        var handOffset = Vector3.zero;
        var handAngles = Vector3.zero;

        if (pose == Pose.Reload)
        {
            float lower = Ease(0f, .34f, t) * (1f - Ease(.61f, 1f, t));
            float hand = Ease(.12f, .47f, t) * (1f - Ease(.59f, .91f, t));
            float settle = Ease(.74f, .89f, t) * (1f - Ease(.89f, 1f, t));
            offset += new Vector3(.025f * lower, -.073f * lower + .006f * settle, -.035f * lower);
            angles += new Vector3(10f * lower - 1.2f * settle, -12f * lower, -19f * lower);
            handOffset = new Vector3(-.055f, -.24f, -.056f) * hand;
            handAngles = new Vector3(17f, 3f, 12f) * hand;
        }
        else if (pose == Pose.Fire)
        {
            float kick = Ease(0f, .105f, t) * (1f - Ease(.105f, .70f, t));
            float settle = Ease(.44f, .70f, t) * (1f - Ease(.70f, 1f, t));
            offset += new Vector3(.003f * kick, .006f * kick, -.045f * kick + .005f * settle);
            angles += new Vector3(-5.5f * kick + .9f * settle, -.7f * kick, .9f * kick);
        }

        carryRest.Apply(motion, carryPivot, offset, angles);
        supportRest.Apply(support, supportPivot, handOffset, handAngles);
        if (!flash) return;
        bool lit = pose == Pose.Fire && t < .19f;
        if (flash.gameObject.activeSelf != lit) flash.gameObject.SetActive(lit);
        if (lit) flash.localScale = flashSize * Mathf.Lerp(1f, .46f, Ease(.04f, .19f, t));
    }
}
