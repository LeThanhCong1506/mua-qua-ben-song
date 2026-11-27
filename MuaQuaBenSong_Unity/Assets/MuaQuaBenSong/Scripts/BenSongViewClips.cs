using UnityEngine;
using UnityEngine.Animations;
using UnityEngine.Playables;

// Evaluates the imported rig as one unit so the hand and prop bones share a clock.
[DisallowMultipleComponent, RequireComponent(typeof(Animator))]
public sealed class BenSongViewClips : MonoBehaviour
{
    [SerializeField] AnimationClip hold;
    [SerializeField] AnimationClip reload;
    [SerializeField] AnimationClip fire;
    [SerializeField] Transform flashAnchor;

    [Header("Căn tay theo model")]
    [SerializeField] Transform rightHand;
    [SerializeField] Transform leftHand;
    [SerializeField] Transform prop;
    [SerializeField] Transform movingAccessory;
    [SerializeField] Transform spareAccessory;
    [SerializeField, Tooltip("Dời model theo các trục của đạo cụ, tính bằng cm.")]
    Vector3 propCm;
    [SerializeField, Tooltip("Dời cổ tay phải theo các trục của đạo cụ, tính bằng cm.")]
    Vector3 rightHandCm;
    [SerializeField, Tooltip("Dời cổ tay trái lúc cầm theo các trục của đạo cụ, tính bằng cm.")]
    Vector3 leftHoldCm;
    [SerializeField, Tooltip("Dời tay trái theo các trục của băng đạn trong đoạn nạp, tính bằng cm.")]
    Vector3 leftReloadCm;
    [SerializeField, Tooltip("Dời băng đạn theo các trục của băng đạn, tính bằng cm.")]
    Vector3 accessoryCm;
    [SerializeField] Vector3 accessoryEuler;
    [SerializeField, Range(.75f, 1.25f)] float accessoryScale = 1f;

    PlayableGraph graph;
    AnimationMixerPlayable mixer;
    readonly AnimationClipPlayable[] tracks = new AnimationClipPlayable[3];
    Vector3 propRest, flashRest;
    Transform slider;
    Vector3 sliderRest;
    Transform upperArm, forearm;
    readonly Transform[] contactDigits = new Transform[6];
    bool hasContactPose;
    // Artist pose in the replacement mesh's local frame. The two fingertip pads
    // rest on different faces of the moving tab; the elbow point guides the bend.
    static readonly Vector3 ContactWrist = new Vector3(.140493f, .040018f, .013838f);
    static readonly Quaternion ContactRotation = new Quaternion(.822231f, -.555242f, -.101159f, .073542f);
    static readonly Vector3 ContactElbow = new Vector3(.249282f, .213057f, -.188736f);
    static readonly string[] ContactDigitNames = {
        "RightHandThumb1_024", "RightHandThumb2_025", "RightHandThumb3_026",
        "RightHandIndex1_027", "RightHandIndex2_028", "RightHandIndex3_029"
    };
    static readonly Quaternion[] ContactDigitRotations = {
        new Quaternion(.132184f, .203016f, .314717f, .917750f),
        new Quaternion(.110974f, -.125727f, -.207348f, .963787f),
        new Quaternion(.057701f, -.054506f, -.471852f, .878097f),
        new Quaternion(-.158734f, .015975f, -.147337f, .976135f),
        new Quaternion(.795343f, -.003407f, -.000413f, .606150f),
        new Quaternion(.805893f, .011166f, -.002368f, .591951f)
    };
    LocalPose accessoryRest, spareRest;
    bool restCaptured;

    readonly struct LocalPose
    {
        readonly Vector3 position, scale;
        readonly Quaternion rotation;

        public LocalPose(Transform target)
        {
            position = target.localPosition;
            rotation = target.localRotation;
            scale = target.localScale;
        }

        public void Apply(Transform target, Vector3 displacement, Vector3 euler, float size)
        {
            target.SetLocalPositionAndRotation(position + displacement, rotation * Quaternion.Euler(euler));
            target.localScale = scale * size;
        }
    }

    public bool IsConfigured => hold && reload && fire && flashAnchor;
    public Transform FlashAnchor => flashAnchor;
    public float HoldSeconds => hold.length;

    public void Configure(AnimationClip holdClip, AnimationClip reloadClip, AnimationClip fireClip,
        Transform anchor)
    {
        Release();
        hold = holdClip;
        reload = reloadClip;
        fire = fireClip;
        flashAnchor = anchor;
    }

    AnimationClip Clip(BenSongFirstPersonView.Pose pose)
    {
        if (pose == BenSongFirstPersonView.Pose.Reload) return reload;
        return pose == BenSongFirstPersonView.Pose.Fire ? fire : hold;
    }

    public float Duration(BenSongFirstPersonView.Pose pose) => Clip(pose).length;

    void Initialize()
    {
        var animator = GetComponent<Animator>();
        graph = PlayableGraph.Create("BenSong first-person clips");
        graph.SetTimeUpdateMode(DirectorUpdateMode.Manual);
        mixer = AnimationMixerPlayable.Create(graph, tracks.Length);
        for (int i = 0; i < tracks.Length; i++)
        {
            tracks[i] = AnimationClipPlayable.Create(graph, Clip((BenSongFirstPersonView.Pose)i));
            tracks[i].SetSpeed(0);
            mixer.ConnectInput(i, tracks[i], 0);
        }
        AnimationPlayableOutput.Create(graph, "View", animator).SetSourcePlayable(mixer);
        graph.Play();
    }

    public void Sample(BenSongFirstPersonView.Pose pose, float actionPhase, float idlePhase)
    {
        int active = (int)pose;
        float idleTime = Mathf.Repeat(idlePhase, 1f) * hold.length;
        float actionTime = Mathf.Clamp01(actionPhase) * Clip(pose).length;
        if (!Application.isPlaying)
        {
            Clip(pose).SampleAnimation(gameObject, active == 0 ? idleTime : actionTime);
            AlignHands(pose, actionPhase, active == 0 ? 0f : 1f);
            return;
        }
        if (!graph.IsValid()) Initialize();
        tracks[0].SetTime(idleTime);
        if (active != 0) tracks[active].SetTime(actionTime);

        // The source clips end on a nearby idle pose. Fade that handoff over two frames.
        float actionWeight = active == 0 ? 0f : Mathf.SmoothStep(0f, 1f,
            (Clip(pose).length - actionTime) / .065f);
        mixer.SetInputWeight(0, 1f - actionWeight);
        mixer.SetInputWeight(1, active == 1 ? actionWeight : 0f);
        mixer.SetInputWeight(2, active == 2 ? actionWeight : 0f);
        graph.Evaluate(0f);
        AlignHands(pose, actionPhase, actionWeight);
    }

    void AlignHands(BenSongFirstPersonView.Pose pose, float phase, float actionWeight)
    {
        if (!prop || !rightHand || !leftHand || !movingAccessory || !spareAccessory) return;
        if (!restCaptured)
        {
            propRest = prop.localPosition;
            flashRest = flashAnchor.localPosition;
            accessoryRest = new LocalPose(movingAccessory);
            spareRest = new LocalPose(spareAccessory);
            foreach (Transform child in prop.parent.GetComponentsInChildren<Transform>(true))
                if (child.name == "AnimatedSlider") { slider = child; sliderRest = child.localPosition; break; }
            BindContactPose();
            restCaptured = true;
        }

        prop.localPosition = propRest + propCm * .01f;
        flashAnchor.localPosition = flashRest + propCm * .01f;
        if (slider) slider.localPosition = sliderRest +
            slider.parent.InverseTransformVector(prop.parent.TransformVector(propCm * .01f));
        accessoryRest.Apply(movingAccessory, accessoryCm * .01f, accessoryEuler, accessoryScale);
        spareRest.Apply(spareAccessory, accessoryCm * .01f, accessoryEuler, accessoryScale);

        float contact = pose == BenSongFirstPersonView.Pose.Reload
            ? Ramp(.09f, .15f, phase) * (1f - Ramp(.71f, .79f, phase)) * actionWeight : 0f;
        float leaveGrip = pose == BenSongFirstPersonView.Pose.Reload
            ? Ramp(.02f, .11f, phase) * (1f - Ramp(.79f, .93f, phase)) * actionWeight : 0f;
        // Both wrists are evaluated from the authored pose on each sample.
        rightHand.position += prop.TransformDirection(rightHandCm * .01f);
        if (hasContactPose && pose == BenSongFirstPersonView.Pose.Reload)
            PoseSliderContact(Ramp(.545f, .616f, phase) * (1f - Ramp(.738f, .812f, phase)) * actionWeight);
        leftHand.position += prop.TransformDirection(leftHoldCm * (.01f * (1f - leaveGrip)))
            + movingAccessory.TransformDirection(leftReloadCm * (.01f * contact));
    }

    static float Ramp(float start, float end, float phase) =>
        Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(start, end, phase));

    void BindContactPose()
    {
        hasContactPose = false;
        if (!slider || !reload || reload.name != "RELOAD2") return;
        forearm = rightHand.parent;
        upperArm = forearm ? forearm.parent : null;
        if (!upperArm) return;
        System.Array.Clear(contactDigits, 0, contactDigits.Length);
        foreach (Transform child in rightHand.GetComponentsInChildren<Transform>(true))
        {
            string boneName = child.name;
            for (int i = 0; i < contactDigits.Length; i++)
                if (boneName.EndsWith(ContactDigitNames[i], System.StringComparison.Ordinal)) contactDigits[i] = child;
        }
        foreach (var digit in contactDigits) if (!digit) return;
        hasContactPose = true;
    }

    void PoseSliderContact(float weight)
    {
        if (weight <= 0f) return;
        Vector3 shoulder = upperArm.position, elbow = forearm.position, wrist = rightHand.position;
        Vector3 target = Vector3.Lerp(wrist, slider.TransformPoint(ContactWrist), weight);
        Quaternion rotation = Quaternion.Slerp(rightHand.rotation, slider.rotation * ContactRotation, weight);
        Vector3 reach = target - shoulder;
        float distance = reach.magnitude;
        if (distance < .00001f) return;
        Vector3 axis = reach / distance;
        float upper = Vector3.Distance(shoulder, elbow), lower = Vector3.Distance(elbow, wrist);
        distance = Mathf.Clamp(distance, Mathf.Abs(upper - lower) + .00001f, upper + lower - .00001f);
        Vector3 hint = Vector3.Lerp(elbow, slider.TransformPoint(ContactElbow), weight);
        Vector3 bend = Vector3.ProjectOnPlane(hint - shoulder, axis);
        if (bend.sqrMagnitude < 1e-10f) bend = Vector3.ProjectOnPlane(elbow - shoulder, axis);
        // Reconstruct the elbow triangle using the rig's own segment lengths, keeping
        // the forearm skin and rolled sleeve together as the source arm withdraws.
        float along = (upper * upper - lower * lower + distance * distance) / (2f * distance);
        float height = Mathf.Sqrt(Mathf.Max(0f, upper * upper - along * along));
        Vector3 elbowTarget = shoulder + axis * along + bend.normalized * height;
        upperArm.rotation = Quaternion.FromToRotation(elbow - shoulder, elbowTarget - shoulder) * upperArm.rotation;
        forearm.rotation = Quaternion.FromToRotation(rightHand.position - forearm.position,
            shoulder + axis * distance - forearm.position) * forearm.rotation;
        rightHand.rotation = rotation;
        for (int i = 0; i < contactDigits.Length; i++)
            contactDigits[i].localRotation = Quaternion.Slerp(contactDigits[i].localRotation, ContactDigitRotations[i], weight);
    }

    public void Release()
    {
        if (graph.IsValid()) graph.Destroy();
        if (!restCaptured) return;
        if (prop) prop.localPosition = propRest;
        if (flashAnchor) flashAnchor.localPosition = flashRest;
        if (slider) slider.localPosition = sliderRest;
        if (movingAccessory) accessoryRest.Apply(movingAccessory, Vector3.zero, Vector3.zero, 1f);
        if (spareAccessory) spareRest.Apply(spareAccessory, Vector3.zero, Vector3.zero, 1f);
        slider = null;
        hasContactPose = restCaptured = false;
    }

    void OnDisable() => Release();
}
