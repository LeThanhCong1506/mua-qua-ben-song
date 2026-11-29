using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering.HighDefinition;
using UnityEngine.SceneManagement;

public static class BenSongWind
{
    const string Prefabs = "Assets/MuaQuaBenSong/Prefabs/Vegetation/";
    const string Folder = "Assets/MuaQuaBenSong/Art/Vegetation/Wind";
    static readonly int Wind = Shader.PropertyToID("_BenSongWind");
    static readonly int LeafMotion = Shader.PropertyToID("_BenSongLeafMotion");
    const float SharedTwigForm = 1.25f;

    // Height and two displacement amplitudes in mesh metres, then form (herb/tree/floating).
    // Trees use the amplitudes for two slow gusts acting on the whole canopy.
    // Every slot in a species shares these values so attached stems move with leaves.
    static readonly Dictionary<string, Vector4> Profiles = new()
    {
        { "grass_tuft", new Vector4(.39f, .069f, .019f, 0) },
        { "co_bo_thap", new Vector4(.13f, .018f, .007f, 0) },
        { "riparian_sedge", new Vector4(1.19f, .147f, .028f, 0) },
        { "paddy_rice", new Vector4(.84f, .104f, .020f, 0) },
        { "banana_clump", new Vector4(2.36f, .0185f, .004f, 1) },
        { "Chuoi_Tripo_LOD", new Vector4(.98f, .0064f, .0016f, 1) },
        { "coconut_palm", new Vector4(6.3f, .039f, .007f, 1) },
        { "bamboo_clump", new Vector4(5.26f, .042f, .008f, 1) },
        { "ban_chua", new Vector4(5.62f, .0076f, .0012f, 1) },
        { "luc_binh", new Vector4(.25f, 0, 0, 2) }
    };

    // Maximum bend and roll (radians), followed by spray and blade rates
    // (radians per second). Vertices without a baked petiole stay on the trunk.
    static Vector4 BladeProfile(string species, string surface)
    {
        return (species, surface) switch
        {
            ("ban_chua", "Bần · twigs and broad foliage") => new Vector4(.055f, .055f, 2.65f, 8.2f),
            ("bamboo_clump", "bamboo_spray") => new Vector4(.34f, .30f, 3.15f, 9.1f),
            ("banana_clump", "banana_blade") => new Vector4(.21f, .19f, 2.08f, 5.7f),
            ("Chuoi_Tripo_LOD", _) when surface.StartsWith("tripo_material_", StringComparison.Ordinal)
                => new Vector4(.21f, .19f, 2.08f, 5.7f),
            ("coconut_palm", "palm_pinna") => new Vector4(.26f, .24f, 2.50f, 7.4f),
            ("coconut_palm", "dry_pinna") => new Vector4(.20f, .13f, 2.34f, 6.3f),
            _ => Vector4.zero
        };
    }

    sealed class Bindings
    {
        readonly Shader shader;
        readonly Dictionary<(Material, string), Material> cache = new();

        public Bindings(Shader shader) { this.shader = shader; }

        Material Surface(Material source, string species)
        {
            var key = (source, species);
            if (cache.TryGetValue(key, out var cached)) return cached;
            // Rebuilding a prefab starts with embedded preview maps. The bần uses
            // one full-resolution bark material on its trunk and roots at every LOD.
            if (species == "ban_chua" && source.name == "Bark · tide and weather")
            {
                var bark = AssetDatabase.LoadAssetAtPath<Material>(Folder + "/ban_chua/" + source.name + ".mat");
                if (bark) source = bark;
            }
            var sourcePath = AssetDatabase.GetAssetPath(source);
            var profile = Profiles[species];
            var blade = BladeProfile(species, source.name);
            bool tree = profile.w == 1;
            bool crownNormals = species == "ban_chua" && source.name == "Bần · twigs and broad foliage";
            // Bần and bamboo carry multiple leaf blades on each moving twig.
            if (blade.x > 0 && (species == "ban_chua" || species == "bamboo_clump"))
                profile.w = SharedTwigForm;
            if (source.shader == shader && source.GetVector(Wind) == profile
                && source.GetVector(LeafMotion) == blade && source.enableInstancing
                && (!crownNormals || source.GetFloat("_DoubleSidedNormalMode") == 2f)
                && (!tree || source.GetShaderPassEnabled("MotionVectors")))
            {
                cache[key] = source;
                return source;
            }
            Material material = source;
            if (!sourcePath.EndsWith(".mat", StringComparison.OrdinalIgnoreCase))
            {
                // Embedded glTF materials are read-only. Keep their slot names intact
                // for canopy and grass mesh authoring, and share one copy per source.
                var assetFolder = Path.GetFileNameWithoutExtension(sourcePath);
                var folder = Folder + "/" + assetFolder;
                if (!AssetDatabase.IsValidFolder(folder)) AssetDatabase.CreateFolder(Folder, assetFolder);
                var path = folder + "/" + source.name + ".mat";
                material = AssetDatabase.LoadAssetAtPath<Material>(path);
                if (!material)
                {
                    material = new Material(source) { name = source.name };
                    AssetDatabase.CreateAsset(material, path);
                }
                else
                {
                    // Copying after switching shaders can discard the destination
                    // property sheet, including its wind profile on the first bake.
                    material.shader = source.shader;
                    material.CopyPropertiesFromMaterial(source);
                }
            }
            if (material.shader != shader) material.shader = shader;
            if (!material.HasProperty(Wind))
                throw new InvalidOperationException("Missing wind profile on " + material.name);
            material.SetVector(Wind, profile);
            material.SetVector(LeafMotion, blade);
            if (crownNormals)
            {
                // Both sides of an aggregate spray share the crown's outward shading normal.
                material.SetFloat("_DoubleSidedNormalMode", 2f); // HDRP None
                HDMaterial.ValidateMaterial(material);
            }
            material.enableInstancing = true;
            // Moving canopy silhouettes can span several pixels. HDRP evaluates
            // the same graph with its previous-frame time in the motion pass.
            if (tree) material.SetShaderPassEnabled("MotionVectors", true);
            EditorUtility.SetDirty(material);
            AssetDatabase.SaveAssetIfDirty(material);
            cache[key] = material;
            return material;
        }

        public bool Bind(Renderer renderer, string species)
        {
            var slots = renderer.sharedMaterials;
            bool changed = false;
            for (int i = 0; i < slots.Length; i++)
            {
                if (!slots[i]) continue;
                var replacement = Surface(slots[i], species);
                if (slots[i] == replacement) continue;
                slots[i] = replacement;
                changed = true;
            }
            if (!changed) return false;
            renderer.sharedMaterials = slots;
            PrefabUtility.RecordPrefabInstancePropertyModifications(renderer);
            return true;
        }
    }

    public static void Apply(Scene scene)
    {
        var shader = AssetDatabase.LoadAssetAtPath<Shader>(Folder + "/RiversideFoliage.shadergraph");
        if (!shader || ShaderUtil.ShaderHasError(shader))
            throw new InvalidOperationException("The riverside foliage Shader Graph failed to import.");
        var bindings = new Bindings(shader);
        foreach (var species in Profiles.Keys)
        {
            var path = Prefabs + species + ".prefab";
            var prefab = PrefabUtility.LoadPrefabContents(path);
            try
            {
                bool changed = false;
                foreach (var renderer in prefab.GetComponentsInChildren<MeshRenderer>(true))
                    changed |= bindings.Bind(renderer, species);
                if (changed) PrefabUtility.SaveAsPrefabAsset(prefab, path);
            }
            finally { PrefabUtility.UnloadPrefabContents(prefab); }
        }

        // Baked ground-cover brushes aren't prefab instances. Their meshes already
        // store soil-relative blade height, including on tilted riverbank tiles.
        var cover = scene.GetRootGameObjects().Single(o => o.name == "Thảm thực vật hai bờ");
        foreach (var filter in cover.GetComponentsInChildren<MeshFilter>(true))
        {
            var mesh = filter.sharedMesh;
            if (!mesh) continue;
            string species = mesh.name.StartsWith("grass_tuft_", StringComparison.Ordinal) ? "grass_tuft"
                : mesh.name.StartsWith("riparian_sedge_", StringComparison.Ordinal) ? "riparian_sedge"
                : mesh.name.StartsWith("co_bo_thap_", StringComparison.Ordinal) ? "co_bo_thap" : null;
            if (species != null) bindings.Bind(filter.GetComponent<MeshRenderer>(), species);
        }
    }
}
