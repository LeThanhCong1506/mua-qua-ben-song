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
    [SerializeField] AnimationClip equip;
    [SerializeField] Transform flashAnchor;

    [Header("Căn tay theo model")]
    [SerializeField] Transform rightHand;
    [SerializeField] Transform leftHand;
    [SerializeField] Transform prop;
    [SerializeField] Transform movingAccessory;
    [SerializeField] Transform spareAccessory;
    [SerializeField, Range(0f, 11f), Tooltip("Biên độ hoạt ảnh của chi tiết trượt, tính bằng cm trên model.")]
    float sliderTravelCm = 7.9f;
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
    readonly AnimationClipPlayable[] tracks = new AnimationClipPlayable[4];
    // The source reload lasts 104 frames at 30 Hz. From frame 73 through 79 both
    // wrists and the sliding part follow that take at its native in-game speed.
    const float nativeReloadSlope = 30f / (104f * BenSongFirstPersonView.EquipPlaybackSpeed);
    static readonly AnimationCurve equipSourceTime = new AnimationCurve(
        Timing(0f,.515f,.040f), Timing(.35f,.529f,.052f), Timing(.64f,.551f,.090f),
        Timing(.81f,.570f,.136f), Timing(.96f,.596f,.163f), Timing(1.09f,.616f,.168f),
        Timing(1.23f,.642f,.229f), Timing(1.35f,.678f,.164f), Timing(1.38f,71f/104f,.162f),
        Timing(1.443f,73f/104f,nativeReloadSlope), Timing(1.703f,79f/104f,nativeReloadSlope),
        Timing(1.86f,.802f,.284f), Timing(2.055f,.857f,.286f), Timing(2.22f,.911f,.366f),
        Timing(BenSongFirstPersonView.EquipClipSeconds,1f,.52f));

    static Keyframe Timing(float seconds, float sourcePhase, float slope) =>
        new Keyframe(seconds, sourcePhase, slope, slope);

    public static float EquipSourcePhase(float elapsedSeconds) =>
        equipSourceTime.Evaluate(elapsedSeconds * BenSongFirstPersonView.EquipPlaybackSpeed);
    Vector3 propRest, flashRest;
    Transform slider;
    Vector3 sliderRest;
    LocalPose accessoryRest, spareRest;
    bool restCaptured;
    Transform[] thumbBones;
    Quaternion[] thumbGrip;

    void ReadSupportThumbPose()
    {
        // Sample the matching idle clip once. The action is sampled immediately afterwards.
        hold.SampleAnimation(gameObject, 0f);
        thumbBones = System.Array.FindAll(leftHand.GetComponentsInChildren<Transform>(true),
            bone => bone.name.Contains("LeftHandThumb"));
        thumbGrip = System.Array.ConvertAll(thumbBones, bone => bone.localRotation);
    }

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
        if (reload != reloadClip) equip = null;
        hold = holdClip;
        reload = reloadClip;
        fire = fireClip;
        flashAnchor = anchor;
    }

    AnimationClip Clip(BenSongFirstPersonView.Pose pose)
    {
        if (pose == BenSongFirstPersonView.Pose.Equip && equip) return equip;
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

    public void Sample(BenSongFirstPersonView.Pose pose, float actionPhase, float idlePhase, float frameSeconds = 0f)
    {
        if (thumbBones == null && leftHand && leftHoldCm != Vector3.zero && reload && reload.name == "RELOAD2")
            ReadSupportThumbPose();
        if (pose == BenSongFirstPersonView.Pose.Equip && !equip)
        {
            // The second half of this take animates the two wrists together with the moving model part.
            // The magazine exchange is already over when this entrance begins.
            pose = reload.name == "RELOAD2" ? BenSongFirstPersonView.Pose.Reload : BenSongFirstPersonView.Pose.Hold;
            actionPhase = EquipSourcePhase(Mathf.Clamp01(actionPhase) * BenSongFirstPersonView.EquipSeconds);
        }
        int active = (int)pose;
        float idleTime = Mathf.Repeat(idlePhase, 1f) * hold.length;
        float actionTime = Mathf.Clamp01(actionPhase) * Clip(pose).length;
        // The hand articulation and slider curves were authored for a 135 ms cycle.
        const float shotPlaybackSpeed = .135f / BenSongFirstPersonView.RepeatDelay;
        if (pose == BenSongFirstPersonView.Pose.Fire)
            actionTime = Mathf.Min(actionTime * shotPlaybackSpeed, fire.length);
        if (!Application.isPlaying && pose != BenSongFirstPersonView.Pose.Fire)
        {
            Clip(pose).SampleAnimation(gameObject, active == 0 ? idleTime : actionTime);
            AlignHands(pose, actionPhase, active == 0 ? 0f : 1f, 0f);
            return;
        }
        if (!graph.IsValid()) Initialize();
        tracks[0].SetTime(idleTime);
        if (active != 0) tracks[active].SetTime(actionTime);

        // Match the moving idle pose while the entrance finishes its small settling arc.
        float blendSeconds = pose == BenSongFirstPersonView.Pose.Equip ? .19f : .065f;
        float actionWeight = active == 0 ? 0f : Mathf.SmoothStep(0f, 1f,
            (Clip(pose).length - actionTime) / blendSeconds);
        float sliderWeight = 0f;
        if (pose == BenSongFirstPersonView.Pose.Fire)
        {
            // Only the early hand articulation rides the idle track. The main displacement is continuous across shots.
            actionWeight = .50f * Ramp(0f, .031f, actionTime) * (1f - Ramp(.05f, .125f, actionTime));
            // The imported shot clip leaves this mesh still. Use an independent curve,
            // sampled at the frame midpoint so the accent is also readable at low FPS.
            float sampleTime = actionTime + .5f * Mathf.Min(frameSeconds * shotPlaybackSpeed, .08f);
            sliderWeight = Ramp(0f, .032f, sampleTime) * (1f - Ramp(.043f, .121f, sampleTime));
        }
        mixer.SetInputWeight(0, 1f - actionWeight);
        mixer.SetInputWeight(1, active == 1 ? actionWeight : 0f);
        mixer.SetInputWeight(2, active == 2 ? actionWeight : 0f);
        mixer.SetInputWeight(3, active == 3 ? actionWeight : 0f);
        graph.Evaluate(0f);
        AlignHands(pose, actionPhase, actionWeight, sliderWeight);
    }

    void AlignHands(BenSongFirstPersonView.Pose pose, float phase, float actionWeight, float sliderWeight)
    {
        if (!prop || !rightHand || !leftHand || !movingAccessory || !spareAccessory) return;
        if (pose == BenSongFirstPersonView.Pose.Equip)
        {
            phase = EquipSourcePhase(phase * BenSongFirstPersonView.EquipSeconds);
            pose = BenSongFirstPersonView.Pose.Reload;
        }
        if (!restCaptured)
        {
            propRest = prop.localPosition;
            flashRest = flashAnchor.localPosition;
            accessoryRest = new LocalPose(movingAccessory);
            spareRest = new LocalPose(spareAccessory);
            foreach (Transform child in prop.parent.GetComponentsInChildren<Transform>(true))
                if (child.name == "AnimatedSlider") { slider = child; sliderRest = child.localPosition; break; }
            restCaptured = true;
        }

        prop.localPosition = propRest + propCm * .01f;
        flashAnchor.localPosition = flashRest + propCm * .01f;
        if (slider)
        {
            // Negative Y in the prop socket is the longitudinal axis in this artwork.
            var shift = (propCm + Vector3.down * (sliderTravelCm * sliderWeight)) * .01f;
            slider.localPosition = sliderRest + slider.parent.InverseTransformVector(prop.parent.TransformVector(shift));
        }
        accessoryRest.Apply(movingAccessory, accessoryCm * .01f, accessoryEuler, accessoryScale);
        spareRest.Apply(spareAccessory, accessoryCm * .01f, accessoryEuler, accessoryScale);

        float contact = pose == BenSongFirstPersonView.Pose.Reload
            ? Ramp(.09f, .15f, phase) * (1f - Ramp(.71f, .79f, phase)) * actionWeight : 0f;
        float leaveGrip = pose == BenSongFirstPersonView.Pose.Reload
            ? Ramp(.02f, .11f, phase) * (1f - Ramp(.79f, .93f, phase)) * actionWeight : 0f;
        if (pose == BenSongFirstPersonView.Pose.Reload && reload.name == "RELOAD2")
        {
            // The support hand leaves by frame 6 and closes on the wood again at frame 54.
            leaveGrip = Ramp(0f, 6f / 104f, phase) * (1f - Ramp(46f / 104f, 54f / 104f, phase)) * actionWeight;
            // The original action curls the thumb into the thicker, forward part of the handguard.
            float gripWeight = actionWeight * (1f - leaveGrip);
            if (thumbBones != null && gripWeight > 0f)
                for (int i = 0; i < thumbBones.Length; i++)
                    thumbBones[i].localRotation = Quaternion.Slerp(thumbBones[i].localRotation, thumbGrip[i], gripWeight);
        }
        // Both wrists are evaluated from the authored pose on each sample.
        rightHand.position += prop.TransformDirection(rightHandCm * .01f);
        if (slider && pose == BenSongFirstPersonView.Pose.Reload && reload.name == "RELOAD2")
        {
            // The prop is tilted here; this offset lifts the hand 7 mm in the player's view.
            float touch = Ramp(.56f, .605f, phase) * (1f - Ramp(.702f, .735f, phase));
            rightHand.position += prop.TransformVector(new Vector3(.001f, .0309f, -.0122f)) * (touch * actionWeight);
        }
        Vector3 gripOffset = prop.TransformDirection(leftHoldCm * (.01f * (1f - leaveGrip)));
        if (gripOffset.sqrMagnitude > 1e-12f)
            MoveSupportArm(leftHand, gripOffset);
        leftHand.position += movingAccessory.TransformDirection(leftReloadCm * (.01f * contact));
    }

    static void MoveSupportArm(Transform wrist, Vector3 offset)
    {
        var elbow = wrist.parent;
        var shoulder = elbow ? elbow.parent : null;
        if (!shoulder) return;

        // Preserve both bone lengths, the authored elbow bend and the finger pose.
        Vector3 upper = elbow.position - shoulder.position;
        Vector3 lower = wrist.position - elbow.position;
        Vector3 reach = wrist.position + offset - shoulder.position;
        float upperLength = upper.magnitude, lowerLength = lower.magnitude;
        Vector3 bendNormal = Vector3.Cross(upper, lower).normalized;
        if (upperLength < .0001f || lowerLength < .0001f || reach.sqrMagnitude < 1e-8f || bendNormal == Vector3.zero) return;

        Vector3 axis = reach.normalized;
        float length = Mathf.Clamp(reach.magnitude, Mathf.Abs(upperLength - lowerLength) + .00001f, upperLength + lowerLength - .00001f);
        float along = (upperLength * upperLength - lowerLength * lowerLength + length * length) / (2f * length);
        float across = Mathf.Sqrt(Mathf.Max(0f, upperLength * upperLength - along * along));
        Vector3 newUpper = axis * along + Vector3.Cross(axis, bendNormal).normalized * across;
        Vector3 goal = shoulder.position + axis * length;
        Quaternion handRotation = wrist.rotation;
        shoulder.rotation = Quaternion.FromToRotation(upper, newUpper) * shoulder.rotation;
        elbow.rotation = Quaternion.FromToRotation(wrist.position - elbow.position, goal - elbow.position) * elbow.rotation;
        wrist.rotation = handRotation;
    }

    static float Ramp(float start, float end, float phase) =>
        Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(start, end, phase));

    public void Release()
    {
        if (graph.IsValid()) graph.Destroy();
        thumbBones = null;
        thumbGrip = null;
        if (!restCaptured) return;
        if (prop) prop.localPosition = propRest;
        if (flashAnchor) flashAnchor.localPosition = flashRest;
        if (slider) slider.localPosition = sliderRest;
        if (movingAccessory) accessoryRest.Apply(movingAccessory, Vector3.zero, Vector3.zero, 1f);
        if (spareAccessory) spareRest.Apply(spareAccessory, Vector3.zero, Vector3.zero, 1f);
        restCaptured = false;
    }

    void OnDisable() => Release();
}
