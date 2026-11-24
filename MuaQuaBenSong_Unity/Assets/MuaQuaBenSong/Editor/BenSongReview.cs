using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public static class BenSongReview
{
    const string Art = "Assets/MuaQuaBenSong/Art/";
    static readonly string Review = Path.GetFullPath("Previews");

    static void Capture(Camera camera,string filename)
    {
        var target = new RenderTexture(1280,720,24,RenderTextureFormat.ARGB32);
        target.Create();
        var oldTarget = camera.targetTexture;
        var previous = RenderTexture.active;
        var image = new Texture2D(target.width,target.height,TextureFormat.RGB24,false);
        try
        {
            camera.targetTexture = target;
            var request = new RenderPipeline.StandardRequest { destination = target };
            for (int i=0;i<4;i++) RenderPipeline.SubmitRenderRequest(camera,request);
            RenderTexture.active = target;
            image.ReadPixels(new Rect(0,0,target.width,target.height),0,0);
            image.Apply();
            File.WriteAllBytes(Path.Combine(Review,filename),image.EncodeToJPG(94));
        }
        finally
        {
            camera.targetTexture = oldTarget;
            RenderTexture.active = previous;
            UnityEngine.Object.DestroyImmediate(image);
            target.Release();
            UnityEngine.Object.DestroyImmediate(target);
        }
    }

    public static void BuildAndCheck()
    {
        BenSongScenes.Build();
        Check();
    }

    public static void VerifyCharacterMotion()
    {
        var sandbox = EditorSceneManager.NewPreviewScene();
        try
        {
            foreach (string file in Directory.GetFiles("Assets/MuaQuaBenSong/Prefabs/Characters","*.prefab"))
            {
                var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(file.Replace('\\','/'));
                var sample = (GameObject)PrefabUtility.InstantiatePrefab(prefab,sandbox);
                var anim = sample.GetComponentInChildren<Animator>();
                var clips = anim.runtimeAnimatorController.animationClips;
                foreach (var clip in clips)
                {
                    var curves = AnimationUtility.GetCurveBindings(clip).Where(b=>b.type==typeof(Transform)).ToArray();
                    if (curves.Length==0 || curves.Any(b=>!AnimationUtility.GetAnimatedObject(anim.gameObject,b)))
                        throw new InvalidDataException("Unbound animation: "+prefab.name+" / "+clip.name);
                }
                var idle = clips.Single(c=>c.name=="Idle");
                var hips = anim.GetComponentsInChildren<Transform>(true).Single(t=>t.name=="Hips");
                idle.SampleAnimation(anim.gameObject,0);
                float start = hips.localPosition.y;
                idle.SampleAnimation(anim.gameObject,idle.length*.5f);
                float lift = hips.localPosition.y-start;
                if (lift<.0025f || lift>.0043f) throw new InvalidDataException("Idle pose: "+prefab.name+" / "+lift);
                Debug.Log($"BENSONG_MOTION_OK {prefab.name} {clips.Length} clips, hip delta {lift:F5} m");
            }
        }
        finally { EditorSceneManager.ClosePreviewScene(sandbox); }
    }

    public static void Check()
    {
        Directory.CreateDirectory(Review);
        var report = new System.Text.StringBuilder();
        foreach (string file in Directory.GetFiles(Art,"*.glb",SearchOption.AllDirectories))
        {
            string path = file.Replace('\\','/');
            var objects = AssetDatabase.LoadAllAssetsAtPath(path);
            var meshes = objects.OfType<Mesh>().ToArray();
            var mats = objects.OfType<Material>().ToArray();
            if (meshes.Length==0 || mats.Any(m=>!m.shader || !m.shader.isSupported || m.shader.name.Contains("Error")))
                throw new InvalidDataException("Invalid mesh or shader " + path);
            var clips = objects.OfType<AnimationClip>().ToArray();
            report.AppendLine($"{path} | {meshes.Length} mesh | {mats.Length} material | {string.Join(", ",clips.Select(c=>c.name))}");
        }
        EditorSceneManager.OpenScene(BenSongScenes.Cast);
        int skins = UnityEngine.Object.FindObjectsByType<SkinnedMeshRenderer>(FindObjectsSortMode.None).Length;
        if (skins<4) throw new InvalidDataException("Missing character skins");
        report.AppendLine("Character scene: skinned renderers = "+skins);
        foreach(var animator in UnityEngine.Object.FindObjectsByType<Animator>(FindObjectsSortMode.None))
            if (animator.runtimeAnimatorController)
                report.AppendLine(animator.gameObject.name + " | controller clips = "+animator.runtimeAnimatorController.animationClips.Length);
        Capture(Camera.main,"NhanVat.jpg");
        EditorSceneManager.OpenScene(BenSongScenes.Riverside);
        var cam = Camera.main;
        var viewpoints = cam.GetComponent<XemBenSong>().viewpoints;
        int renderers = UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsSortMode.None).Length;
        int lods = UnityEngine.Object.FindObjectsByType<LODGroup>(FindObjectsSortMode.None).Length;
        int colliders = UnityEngine.Object.FindObjectsByType<MeshCollider>(FindObjectsSortMode.None).Length;
        if (viewpoints.Length!=4 || renderers<7000 || lods<500 || colliders==0)
            throw new InvalidDataException($"Incomplete scene: {renderers} renderers, {lods} LOD, {colliders} colliders");
        report.AppendLine($"River scene: {renderers} renderers, {lods} LOD groups, {colliders} mesh colliders, {viewpoints.Length} viewpoints");
        for (int i=0;i<viewpoints.Length;i++)
        {
            var v = viewpoints[i];
            cam.transform.SetPositionAndRotation(v.position,v.rotation);
            Capture(cam,"BenSong_0"+(i+1)+".jpg");
        }
        File.WriteAllText(Path.Combine(Review,"Unity-import.txt"),report.ToString());
        Debug.Log("BENSONG_VALIDATED " + report.ToString().Split('\n').LastOrDefault(s=>s.StartsWith("River scene")));
    }
}
