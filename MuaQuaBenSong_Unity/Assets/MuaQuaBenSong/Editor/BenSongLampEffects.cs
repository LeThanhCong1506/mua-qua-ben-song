using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;

public static class BenSongLampEffects
{
    const string Art = "Assets/MuaQuaBenSong/Art/Props/";
    const string LampPrefab = "Assets/MuaQuaBenSong/Prefabs/Props/Oil_Lamp.prefab";
    const string VolumeName = "Oil wick flame";
    internal const float PorchLumens = 260f, JettyLumens = 145f;

    internal static void ConfigureLight(Light light, float lumens)
    {
        light.lightUnit = LightUnit.Lumen;
        // The inspector shows lumens. Unity stores a point light's intensity in candela.
        light.intensity = LightUnitUtils.ConvertIntensity(light, lumens, LightUnit.Lumen, LightUnit.Candela);
        // End the warm pool where the unattenuated lamp would contribute about two lux.
        light.range = Mathf.Sqrt(light.intensity / 2f);
        light.useColorTemperature = true;
        light.colorTemperature = 2100f;
    }

    static Material WickMaterial()
    {
        const string path = Art + "OilWickFlame.mat";
        var material = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (material) return material;
        var shader = AssetDatabase.LoadAssetAtPath<Shader>(Art + "OilWickFlame.shader");
        if (!shader) throw new FileNotFoundException("Missing oil wick shader.");
        material = new Material(shader) {name = "OilWickFlame"};
        AssetDatabase.CreateAsset(material, path);
        return material;
    }

    public static bool ConfigurePrefab(GameObject root)
    {
        var original = root.GetComponentsInChildren<Transform>(true).Single(t => t.name == "Flame");
        bool changed = false;
        foreach (var renderer in original.GetComponentsInChildren<Renderer>(true))
        {
            if (!renderer.enabled) continue;
            renderer.enabled = false;
            PrefabUtility.RecordPrefabInstancePropertyModifications(renderer);
            changed = true;
        }
        foreach (var animator in root.GetComponentsInChildren<Animator>(true))
        {
            if (!animator.enabled || !animator.runtimeAnimatorController || animator.runtimeAnimatorController.name != "Oil_Lamp") continue;
            animator.enabled = false;
            PrefabUtility.RecordPrefabInstancePropertyModifications(animator);
            changed = true;
        }
        var volume = root.transform.Find(VolumeName);
        if (!volume)
        {
            var proxy = GameObject.CreatePrimitive(PrimitiveType.Cube);
            Object.DestroyImmediate(proxy.GetComponent<BoxCollider>());
            proxy.name = VolumeName;
            volume = proxy.transform;
            volume.SetParent(root.transform, false);
            // The local 13 cm-high burner supports a wick ending 8 mm above its brass lip.
            volume.localPosition = root.transform.InverseTransformPoint(original.position) + Vector3.up * .043f;
            volume.localScale = new Vector3(.050f, .0775f, .050f);
            var mesh = proxy.GetComponent<MeshRenderer>();
            mesh.shadowCastingMode = ShadowCastingMode.Off;
            mesh.receiveShadows = false;
            mesh.lightProbeUsage = LightProbeUsage.Off;
            mesh.reflectionProbeUsage = ReflectionProbeUsage.Off;
            mesh.motionVectorGenerationMode = MotionVectorGenerationMode.ForceNoMotion;
            changed = true;
        }
        var effect = volume.GetComponent<MeshRenderer>();
        var wick = WickMaterial();
        if (effect.sharedMaterial != wick)
        {
            effect.sharedMaterial = wick;
            changed = true;
        }
        return changed;
    }

    public static void Apply(Scene scene)
    {
        var contents = PrefabUtility.LoadPrefabContents(LampPrefab);
        try
        {
            if (ConfigurePrefab(contents)) PrefabUtility.SaveAsPrefabAsset(contents, LampPrefab);
        }
        finally { PrefabUtility.UnloadPrefabContents(contents); }

        foreach (var light in scene.GetRootGameObjects().SelectMany(r => r.GetComponentsInChildren<Light>(true)))
        {
            if (light.type != LightType.Point || (light.name != "Đèn dưới hiên" && light.name != "Đèn đầu bến"))
                continue;
            ConfigureLight(light, light.name == "Đèn dưới hiên" ? PorchLumens : JettyLumens);
            if (!light.TryGetComponent<BenSongLampFlicker>(out _))
                light.gameObject.AddComponent<BenSongLampFlicker>();
            EditorUtility.SetDirty(light);
        }
    }
}
