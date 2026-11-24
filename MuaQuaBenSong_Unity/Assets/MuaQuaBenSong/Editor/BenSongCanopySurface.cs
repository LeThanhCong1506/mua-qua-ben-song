using System;
using System.Collections.Generic;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.SceneManagement;

// The individual blades already have photographed UVs and per-blade vertex colours.
// Bake each blade's atlas column into the prefab mesh once; all trees share the result.
public static class BenSongCanopySurface
{
    const string Art = "Assets/MuaQuaBenSong/Art/Vegetation/";
    const string Surfaces = Art + "Canopy/";
    const string Prefabs = "Assets/MuaQuaBenSong/Prefabs/Vegetation/";

    static Texture2D Map(string file)
    {
        var map = AssetDatabase.LoadAssetAtPath<Texture2D>(Surfaces + file + ".png");
        if (!map) throw new InvalidOperationException("Missing canopy texture: " + file);
        return map;
    }

    static Material LeafMaterial(string model, string slot, string colour, float roughness)
    {
        var source = AssetDatabase.LoadAllAssetsAtPath(Art + model + ".glb")
            .OfType<Material>().Single(m => m.name == slot);
        var path = Surfaces + slot + ".mat";
        var material = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (!material)
        {
            material = new Material(source) { name = slot };
            AssetDatabase.CreateAsset(material, path);
        }
        if (!material.HasProperty("baseColorTexture"))
            throw new InvalidOperationException("Unexpected foliage shader: " + material.shader.name);
        var baseMap = Map(colour);
        bool changed = material.GetTexture("baseColorTexture") != baseMap
            || !Mathf.Approximately(material.GetFloat("roughnessFactor"), roughness)
            || !material.enableInstancing;
        material.SetTexture("baseColorTexture", baseMap);
        material.SetFloat("roughnessFactor", roughness);
        material.enableInstancing = true;
        if (slot == "banana_blade")
        {
            var normal = Map("Banana_Normal");
            var mask = Map("Banana_Roughness");
            var uvTransform = source.GetVector("baseColorTexture_ST");
            changed |= material.GetTexture("normalTexture") != normal
                || material.GetTexture("metallicRoughnessTexture") != mask
                || !Mathf.Approximately(material.GetFloat("normalTexture_scale"), .72f)
                || material.GetVector("normalTexture_ST") != uvTransform
                || material.GetVector("metallicRoughnessTexture_ST") != uvTransform;
            material.SetTexture("normalTexture", normal);
            material.SetTexture("metallicRoughnessTexture", mask);
            material.SetFloat("normalTexture_scale", .72f);
            material.SetVector("normalTexture_ST", uvTransform);
            material.SetVector("metallicRoughnessTexture_ST", uvTransform);
        }
        if (changed)
        {
            EditorUtility.SetDirty(material);
            AssetDatabase.SaveAssetIfDirty(material);
        }
        return material;
    }

    static Mesh BakeBananaMesh(MeshFilter filter, int leafSlot, int level)
    {
        var imported = PrefabUtility.GetCorrespondingObjectFromOriginalSource(filter);
        if (!imported) throw new InvalidOperationException("Cannot locate original banana mesh.");
        var source = imported.sharedMesh;
        var path = Surfaces + "Banana_LOD" + level + ".asset";
        var hash = "CanopyUV1_" + AssetDatabase.GetAssetDependencyHash(AssetDatabase.GetAssetPath(source));
        var saved = AssetDatabase.LoadAssetAtPath<Mesh>(path);
        if (saved && AssetDatabase.GetLabels(saved).Contains(hash)) return saved;

        var mesh = UnityEngine.Object.Instantiate(source);
        mesh.name = "Banana_LOD" + level;
        var uv = source.uv;
        var colours = source.colors;
        if (uv.Length != source.vertexCount || colours.Length != source.vertexCount)
            throw new InvalidOperationException("Banana atlas requires UV0 and per-blade vertex colours.");
        foreach (int index in new HashSet<int>(source.GetIndices(leafSlot)))
        {
            // Level 2 merges blades at subpixel distances. Use a single intact blade
            // there to keep triangles crossing two former leaves within the same tile.
            var tint = colours[index];
            int column = level < 2
                ? (Mathf.RoundToInt(tint.r * 255f) * 17 + Mathf.RoundToInt(tint.g * 255f) * 7
                    + Mathf.RoundToInt(tint.b * 255f) * 3) % 4
                : 0;
            uv[index].x = (column + Mathf.Clamp(uv[index].x, .002f, .998f)) * .25f;
        }
        mesh.uv = uv;
        if (mesh.tangents.Length != mesh.vertexCount) mesh.RecalculateTangents();
        if (saved)
        {
            EditorUtility.CopySerialized(mesh, saved);
            UnityEngine.Object.DestroyImmediate(mesh);
            EditorUtility.SetDirty(saved);
        }
        else
        {
            saved = mesh;
            AssetDatabase.CreateAsset(saved, path);
        }
        AssetDatabase.SetLabels(saved, new[] { hash });
        AssetDatabase.SaveAssetIfDirty(saved);
        return saved;
    }

    static void Bind(string model, params Material[] surfaces)
    {
        string path = Prefabs + model + ".prefab";
        var prefab = PrefabUtility.LoadPrefabContents(path);
        try
        {
            var lods = prefab.GetComponent<LODGroup>().GetLODs();
            bool changed = false;
            for (int level = 0; level < lods.Length; level++)
            foreach (var renderer in lods[level].renderers)
            {
                var materials = renderer.sharedMaterials;
                bool slotsChanged = false;
                for (int slot = 0; slot < materials.Length; slot++)
                {
                    var replacement = Array.Find(surfaces, m => m.name == materials[slot].name);
                    if (!replacement) continue;
                    if (replacement.name == "banana_blade")
                    {
                        var filter = renderer.GetComponent<MeshFilter>();
                        var mesh = BakeBananaMesh(filter, slot, level);
                        if (filter.sharedMesh != mesh)
                        {
                            filter.sharedMesh = mesh;
                            PrefabUtility.RecordPrefabInstancePropertyModifications(filter);
                            changed = true;
                        }
                    }
                    if (materials[slot] == replacement) continue;
                    materials[slot] = replacement;
                    slotsChanged = true;
                }
                if (!slotsChanged) continue;
                renderer.sharedMaterials = materials;
                PrefabUtility.RecordPrefabInstancePropertyModifications(renderer);
                changed = true;
            }
            if (changed) PrefabUtility.SaveAsPrefabAsset(prefab, path);
        }
        finally { PrefabUtility.UnloadPrefabContents(prefab); }
    }

    public static void Apply(Scene scene)
    {
        Bind("banana_clump", LeafMaterial("banana_clump", "banana_blade", "Banana_Colour", 1f));
        Bind("coconut_palm", LeafMaterial("coconut_palm", "palm_pinna", "Palm_Green", .53f),
            LeafMaterial("coconut_palm", "dry_pinna", "Palm_Dry", .80f));
    }
}
