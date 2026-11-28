using System;
using System.Collections.Generic;
using System.Linq;
using UnityEditor;
using UnityEngine;

// Run in the Editor with the Unity CLI's script run command. Work on preview-scene objects only.
public static class BakeEquipEntrance
{
    const string Prefab = "Assets/MuaQuaBenSong/Prefabs/FirstPerson/GocNhinThuNhat.prefab";
    const string Output = "Assets/MuaQuaBenSong/Art/FirstPerson/EquipEntrance.anim";
    const int Rate = 80;
    const float Duration = BenSongFirstPersonView.EquipSeconds;

    // Seconds in the entrance and normalized time in the source take. The wrist has a
    // separate performance, with more time on its very short outward arc.
    static readonly Vector2[] Body = {
        new(0f,.515f), new(.24f,.55f), new(.43f,.603f), new(.62f,.642f),
        new(.765f,.68f), new(.925f,.73f), new(.985f,.77f), new(1.045f,.815f),
        new(1.15f,.861f), new(1.24f,.905f), new(Duration,1f)
    };
    static readonly Vector2[] Arm = {
        new(0f,.522f), new(.23f,.547f), new(.32f,.574f), new(.365f,.592f),
        new(.422f,.637f), new(.488f,.67f), new(.53f,.699f), new(.56f,.704f),
        new(.625f,.7135f), new(.692f,.723f), new(.756f,.734f), new(.83f,.757f),
        new(1.045f,.815f), new(1.15f,.861f), new(1.24f,.905f), new(Duration,1f)
    };

    static float Slope(float a, float b) => a * b > 0f ? 2f * a * b / (a + b) : 0f;

    static AnimationCurve TimeMap(Vector2[] points)
    {
        var keys = new Keyframe[points.Length];
        float RateAt(int i) => (points[i+1].y - points[i].y) / (points[i+1].x - points[i].x);
        for (int i=0; i<keys.Length; ++i)
        {
            float slope = i == 0 ? RateAt(0) : i == keys.Length-1 ? RateAt(i-1) : Slope(RateAt(i-1),RateAt(i));
            keys[i] = new Keyframe(points[i].x, points[i].y, slope, slope);
        }
        return new AnimationCurve(keys);
    }

    public static string Bake()
    {
        var root = PrefabUtility.LoadPrefabContents(Prefab);
        try
        {
            var rig = root.GetComponentInChildren<BenSongViewClips>();
            var settings = new SerializedObject(rig);
            var source = (AnimationClip)settings.FindProperty("reload").objectReferenceValue;
            var hand = (Transform)settings.FindProperty("rightHand").objectReferenceValue;
            var upperArm = hand.parent.parent;
            var shoulder = upperArm.parent;
            var bindings = AnimationUtility.GetCurveBindings(source);
            var values = new float[bindings.Length][];
            int count = Mathf.RoundToInt(Rate*Duration)+1;
            var paths = bindings.Select(b => b.path).Distinct().ToDictionary(p=>p, p=>p.Length==0 ? rig.transform : rig.transform.Find(p));
            if (paths.Values.Any(bone=>!bone)) throw new InvalidOperationException("The source take does not match the view rig.");
            var bodyMap = TimeMap(Body);
            var armMap = TimeMap(Arm);
            var previous = new Dictionary<Transform,Quaternion>();
            for (int k=0; k<bindings.Length; ++k) values[k] = new float[count];
            for (int i=0; i<count; ++i)
            {
                float time = (float)i/Rate;
                foreach (bool arm in new[]{false,true})
                {
                    source.SampleAnimation(rig.gameObject, source.length*(arm ? armMap : bodyMap).Evaluate(time));
                    if (arm)
                    {
                        float entering = 1f-Mathf.SmoothStep(0f,1f,Mathf.InverseLerp(.23f,.425f,time));
                        float exiting = Mathf.SmoothStep(0f,1f,Mathf.InverseLerp(.50f,.69f,time)) *
                            (1f-Mathf.SmoothStep(0f,1f,Mathf.InverseLerp(.74f,.98f,time)));
                        upperArm.rotation = Quaternion.AngleAxis(16f*entering+5f*exiting, root.transform.up) *
                            Quaternion.AngleAxis(-4f*entering+6f*exiting, root.transform.right) * upperArm.rotation;
                    }
                    var rotations = new Dictionary<Transform,Quaternion>();
                    foreach (var pair in paths)
                    {
                        var bone = pair.Value;
                        if (!bone || bone.IsChildOf(shoulder) != arm) continue;
                        var q = bone.localRotation;
                        if (previous.TryGetValue(bone,out var last) && Quaternion.Dot(last,q)<0)
                            q = new Quaternion(-q.x,-q.y,-q.z,-q.w);
                        rotations[bone] = previous[bone] = q;
                    }
                    for(int k=0;k<bindings.Length;k++)
                    {
                        var binding = bindings[k];
                        var bone = paths[binding.path];
                        if (!rotations.TryGetValue(bone,out var q)) continue;
                        string name = binding.propertyName;
                        int axis = "xyzw".IndexOf(name[name.Length-1]);
                        if (name.StartsWith("m_LocalRotation.")) values[k][i] = q[axis];
                        else if (name.StartsWith("m_LocalPosition.")) values[k][i] = bone.localPosition[axis];
                        else if (name.StartsWith("m_LocalScale.")) values[k][i] = bone.localScale[axis];
                        else throw new InvalidOperationException("Unexpected source curve: "+name);
                    }
                }
            }
            var clip = AssetDatabase.LoadAssetAtPath<AnimationClip>(Output);
            if (clip == null) { clip = new AnimationClip(); AssetDatabase.CreateAsset(clip,Output); }
            clip.ClearCurves();
            clip.frameRate = Rate;
            var curves = new AnimationCurve[bindings.Length];
            for (int k=0; k<bindings.Length; ++k)
            {
                var raw = values[k];
                var smooth = new float[count];
                for (int i=0;i<count;i++)
                {
                    float v(int j) => raw[Mathf.Clamp(j,0,count-1)];
                    smooth[i] = (v(i-2)+4*v(i-1)+6*v(i)+4*v(i+1)+v(i+2))/16f;
                }
                curves[k] = FitCurve(smooth);
            }
            AnimationUtility.SetEditorCurves(clip,bindings,curves);
            clip.EnsureQuaternionContinuity();
            EditorUtility.SetDirty(clip);
            AssetDatabase.SaveAssetIfDirty(clip);
            return $"{clip.name}: {count} samples at {Rate} fps, {bindings.Length} curves, {clip.length:F3}s";
        }
        finally { PrefabUtility.UnloadPrefabContents(root); }
    }

    // Keep only the keys needed to reproduce the filtered samples with smooth tangents.
    static AnimationCurve FitCurve(float[] samples)
    {
        int last = samples.Length-1;
        float tolerance = Mathf.Max(.00003f, (samples.Max()-samples.Min())*.0008f);
        var keys = new Keyframe[samples.Length];
        for (int i=0;i<=last;i++)
        {
            float slope = i>0 && i<last ? Rate*Slope(samples[i]-samples[i-1],samples[i+1]-samples[i]) : 0f;
            keys[i] = new Keyframe((float)i/Rate,samples[i],slope,slope);
        }
        var selected = new List<Keyframe>{keys[0]};
        void Fit(int first, int end)
        {
            var segment = new AnimationCurve(keys[first],keys[end]);
            int worst = first;
            float error = tolerance;
            for (int i=first+1;i<end;i++)
            {
                float delta = Mathf.Abs(segment.Evaluate(keys[i].time)-samples[i]);
                if (delta>error) { error=delta; worst=i; }
            }
            if (worst==first) selected.Add(keys[end]);
            else { Fit(first,worst); Fit(worst,end); }
        }
        Fit(0,last);
        return new AnimationCurve(selected.ToArray());
    }
}
