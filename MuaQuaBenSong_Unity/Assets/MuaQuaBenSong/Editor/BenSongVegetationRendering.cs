using System;
using System.Linq;
using UnityEditor;
using UnityEditor.Rendering;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;
using UnityEngine.SceneManagement;

public static class BenSongVegetationRendering
{
    const string Prefabs = "Assets/MuaQuaBenSong/Prefabs/Vegetation/";
    const string FarMeshes = "Assets/MuaQuaBenSong/Art/Vegetation/LOD/Far/";
    const string DistanceChild = "Tán và lá ở xa";

    // Screen fractions scale with the actual plant, camera FOV and HDRP's LOD bias.
    // Tall canopies should persist on the horizon long after the grass beneath them.
    static readonly (string model, float close, float middle, float cull, bool lowShadow)[] Species =
    {
        ("grass_tuft", .13f, .053f, .017f, false),
        ("co_bo_thap", .23f, .088f, .024f, false),
        ("paddy_rice", .21f, .087f, .020f, false),
        ("riparian_sedge", .27f, .105f, .022f, false),
        ("luc_binh", .23f, .084f, .019f, false),
        ("coconut_palm", .67f, .30f, .021f, true),
        ("banana_clump", .55f, .22f, .026f, true),
        ("bamboo_clump", .65f, .27f, .020f, true),
        ("ban_chua", .71f, .32f, .022f, true),
        ("go_dat_bo", .17f, 0f, .022f, true),
        ("Chuoi_Tripo_LOD", .55f, 0f, .021f, true),
    };

    static bool Configure(GameObject prefab, string model, float close, float middle, float cull, bool lowShadow)
    {
        var group = prefab.GetComponent<LODGroup>();
        if (!group) throw new InvalidOperationException("Missing vegetation LOD group: " + model);
        var lods = group.GetLODs();
        bool changed = false;
        if (middle > 0f)
        {
            var distance = prefab.transform.Find(DistanceChild);
            if (!distance)
            {
                var shape = AssetDatabase.LoadAssetAtPath<GameObject>(FarMeshes + model + "_LOD2.glb");
                if (!shape) throw new InvalidOperationException("Missing far mesh: " + model);
                distance = ((GameObject)PrefabUtility.InstantiatePrefab(shape, prefab.transform)).transform;
                distance.name = DistanceChild;
                PrefabUtility.RecordPrefabInstancePropertyModifications(distance.gameObject);
                changed = true;
            }
            var farRenderers = distance.GetComponentsInChildren<MeshRenderer>();
            var originals = lods[1].renderers.SelectMany(r => r.sharedMaterials).Distinct()
                .ToDictionary(m => m.name, StringComparer.Ordinal);
            foreach (var renderer in farRenderers)
            {
                var assigned = renderer.sharedMaterials;
                var shared = assigned.Select(m => originals[m.name]).ToArray();
                if (assigned.SequenceEqual(shared)) continue;
                renderer.sharedMaterials = shared;
                PrefabUtility.RecordPrefabInstancePropertyModifications(renderer);
                changed = true;
            }
            if (lods.Length == 2)
            {
                lods = new[] { lods[0], lods[1], new LOD(cull, farRenderers) };
                changed = true;
            }
        }

        for (int level = 0; level < lods.Length; level++)
        {
            float threshold = level == 0 ? close : level == lods.Length - 1 ? cull : middle;
            if (!Mathf.Approximately(lods[level].screenRelativeTransitionHeight, threshold))
            {
                lods[level].screenRelativeTransitionHeight = threshold;
                changed = true;
            }
            if (level == 0 || lowShadow) continue;
            foreach (var renderer in lods[level].renderers)
            {
                if (renderer.shadowCastingMode == ShadowCastingMode.Off) continue;
                renderer.shadowCastingMode = ShadowCastingMode.Off;
                PrefabUtility.RecordPrefabInstancePropertyModifications(renderer);
                changed = true;
            }
        }
        if (changed) group.SetLODs(lods);
        return changed;
    }

    public static void Apply(Scene scene)
    {
        var high = AssetDatabase.LoadAssetAtPath<HDRenderPipelineAsset>("Assets/Settings/HDRP High Fidelity.asset");
        if (!high) throw new InvalidOperationException("Missing High Fidelity HDRP asset.");
        if (EditorGraphicsSettings.batchRendererGroupShaderStrippingMode != BatchRendererGroupStrippingMode.KeepAll)
        {
            var graphics = AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/GraphicsSettings.asset")[0];
            var settings = new SerializedObject(graphics);
            settings.FindProperty("m_BrgStripping").intValue = (int)BatchRendererGroupStrippingMode.KeepAll;
            settings.ApplyModifiedPropertiesWithoutUndo();
            AssetDatabase.SaveAssetIfDirty(graphics);
        }
        if (high.gpuResidentDrawerMode != GPUResidentDrawerMode.InstancedDrawing)
        {
            high.gpuResidentDrawerMode = GPUResidentDrawerMode.InstancedDrawing;
            EditorUtility.SetDirty(high);
            AssetDatabase.SaveAssetIfDirty(high);
        }
        foreach (var species in Species)
        {
            string path = Prefabs + species.model + ".prefab";
            var contents = PrefabUtility.LoadPrefabContents(path);
            try
            {
                if (Configure(contents, species.model, species.close, species.middle, species.cull, species.lowShadow))
                    PrefabUtility.SaveAsPrefabAsset(contents, path);
            }
            finally { PrefabUtility.UnloadPrefabContents(contents); }
        }

        // The extra riverside groves from older scenes override both original
        // LOD thresholds. Inherit the new prefab thresholds after upgrading them.
        var vegetation = scene.GetRootGameObjects().Single(o => o.name == "Cây, cỏ và ruộng lúa");
        var grove = vegetation.transform.Find(BenSongTreeCover.GroupName);
        if (!grove) return;
        foreach (var group in grove.GetComponentsInChildren<LODGroup>())
        {
            var original = PrefabUtility.GetCorrespondingObjectFromSource(group);
            if (!original) continue;
            var levels = group.GetLODs();
            var template = original.GetLODs();
            if (levels.Length != template.Length)
                throw new InvalidOperationException("Tree LOD prefab did not propagate: " + group.name);
            bool changed = false;
            for (int level = 0; level < levels.Length; level++)
            {
                if (Mathf.Approximately(levels[level].screenRelativeTransitionHeight,
                                        template[level].screenRelativeTransitionHeight)) continue;
                levels[level].screenRelativeTransitionHeight = template[level].screenRelativeTransitionHeight;
                changed = true;
            }
            if (changed)
            {
                group.SetLODs(levels);
                PrefabUtility.RecordPrefabInstancePropertyModifications(group);
            }
            if (levels.Length == 3 && levels[1].renderers.All(r => r.shadowCastingMode == ShadowCastingMode.Off))
            {
                foreach (var renderer in levels[2].renderers)
                {
                    if (renderer.shadowCastingMode == ShadowCastingMode.Off) continue;
                    renderer.shadowCastingMode = ShadowCastingMode.Off;
                    PrefabUtility.RecordPrefabInstancePropertyModifications(renderer);
                }
            }
        }
    }
}
