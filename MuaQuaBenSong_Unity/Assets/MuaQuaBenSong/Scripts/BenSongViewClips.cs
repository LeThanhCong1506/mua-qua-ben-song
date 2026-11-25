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

    PlayableGraph graph;
    AnimationMixerPlayable mixer;
    readonly AnimationClipPlayable[] tracks = new AnimationClipPlayable[3];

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
    }

    public void Release()
    {
        if (graph.IsValid()) graph.Destroy();
    }

    void OnDisable() => Release();
}
