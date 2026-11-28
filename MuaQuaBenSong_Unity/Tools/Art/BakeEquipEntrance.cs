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
    const int Rate = 120;
    const float Duration = BenSongFirstPersonView.EquipClipSeconds;

    static float Slope(float a, float b) => a * b > 0f ? 2f * a * b / (a + b) : 0f;

    public static string Bake()
    {
        var root = PrefabUtility.LoadPrefabContents(Prefab);
        try
        {
            var rig = root.GetComponentInChildren<BenSongViewClips>();
            var settings = new SerializedObject(rig);
            var source = (AnimationClip)settings.FindProperty("reload").objectReferenceValue;
            var bindings = AnimationUtility.GetCurveBindings(source);
            var values = new float[bindings.Length][];
            int count = Mathf.RoundToInt(Rate*Duration)+1;
            var paths = bindings.Select(b => b.path).Distinct().ToDictionary(p=>p, p=>p.Length==0 ? rig.transform : rig.transform.Find(p));
            if (paths.Values.Any(bone=>!bone)) throw new InvalidOperationException("The source take does not match the view rig.");
            var rotations = new Dictionary<Transform,Quaternion>();
            for (int k=0; k<bindings.Length; ++k) values[k] = new float[count];
            for (int i=0; i<count; ++i)
            {
                float elapsed = (float)i / (Rate * BenSongFirstPersonView.EquipPlaybackSpeed);
                source.SampleAnimation(rig.gameObject, source.length * BenSongViewClips.EquipSourcePhase(elapsed));
                foreach (var bone in paths.Values)
                {
                    var q = bone.localRotation;
                    if (rotations.TryGetValue(bone, out var last) && Quaternion.Dot(last,q)<0)
                        q = new Quaternion(-q.x,-q.y,-q.z,-q.w);
                    rotations[bone] = q;
                }
                for(int k=0;k<bindings.Length;k++)
                {
                    var binding = bindings[k];
                    var bone = paths[binding.path];
                    string name = binding.propertyName;
                    int axis = "xyzw".IndexOf(name[name.Length-1]);
                    if (name.StartsWith("m_LocalRotation.")) values[k][i] = rotations[bone][axis];
                    else if (name.StartsWith("m_LocalPosition.")) values[k][i] = bone.localPosition[axis];
                    else if (name.StartsWith("m_LocalScale.")) values[k][i] = bone.localScale[axis];
                    else throw new InvalidOperationException("Unexpected source curve: "+name);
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
