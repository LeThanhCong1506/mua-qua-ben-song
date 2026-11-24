using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering.HighDefinition;
using UnityEngine.SceneManagement;

public static class BenSongGroundSurface
{
    const string Folder = "Assets/MuaQuaBenSong/Art/Landscape/";

    public static void Apply(Scene scene)
    {
        var landscape = scene.GetRootGameObjects().Single(o => o.name == "Bờ sông, ruộng và nền đất");
        var renderers = landscape.GetComponentsInChildren<MeshRenderer>(true);
        var ground = renderers.Single(renderer => renderer.name.StartsWith("Terrain_continu", StringComparison.Ordinal));
        var floodplain = renderers.Where(renderer => renderer.name.StartsWith("Floodplain_", StringComparison.Ordinal)).ToArray();
        if (floodplain.Length == 0) throw new InvalidOperationException("Missing floodplain surfaces.");
        var shader = Shader.Find("HDRP/Lit");
        if (!shader) throw new InvalidOperationException("The riverside ground requires the HDRP/Lit shader.");

        var detail = Import("Dat_Detail.png", 2048, false, true);
        Assign(ground, Configure(shader, detail, false));
        var outer = Configure(shader, detail, true);
        foreach (var renderer in floodplain) Assign(renderer, outer);
    }

    static Material Configure(Shader shader, Texture2D detail, bool outer)
    {
        string prefix = outer ? "DongBang" : "Dat";
        string name = outer ? "DongBangPhuSa" : "DatPhuSa";
        string path = Folder + name + ".mat";
        var albedo = Import(prefix + "_Albedo.jpg", 4096, true);
        var mask = Import(prefix + "_Mask.png", 1024, false);
        var material = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (!material)
        {
            material = new Material(shader) { name = name };
            AssetDatabase.CreateAsset(material, path);
        }
        material.shader = shader;
        material.SetTexture("_BaseColorMap", albedo);
        material.SetTexture("_MaskMap", mask);
        material.SetTexture("_DetailMap", detail);

        // Outer UV0 = (x/2, 1-z/2) after glTF import. The atlas spans glTF
        // X [-114,115], Z [-61,65]. All four meshes can share the same material.
        const float width = 229f, depth = 126f;
        material.SetTextureScale("_BaseColorMap", outer ? new Vector2(2f / width, 2f / depth) : Vector2.one);
        material.SetTextureOffset("_BaseColorMap", outer ? new Vector2(114f / width, 63f / depth) : Vector2.zero);
        material.SetFloat("_UVBase", 0f);
        material.SetVector("_UVMappingMask", new Vector4(1, 0, 0, 0));
        material.SetFloat("_UVDetail", outer ? 0f : 1f);
        material.SetVector("_UVDetailsMappingMask", outer ? new Vector4(1, 0, 0, 0) : new Vector4(0, 1, 0, 0));
        material.SetFloat("_LinkDetailsWithBase", 0f);
        // Center UV1 repeats every 1.3 m. Match its scale AND phase on outer UV0.
        material.SetTextureScale("_DetailMap", Vector2.one * ((outer ? 2f : 1.3f) / 2.15f));
        material.SetTextureOffset("_DetailMap", outer ? new Vector2(0, (1.3f - 2f) / 2.15f) : Vector2.zero);
        material.SetFloat("_DetailAlbedoScale", 1.05f);
        material.SetFloat("_DetailNormalScale", .92f);
        material.SetFloat("_DetailSmoothnessScale", .54f);
        material.SetFloat("_Metallic", 0f);
        material.SetFloat("_EnableGeometricSpecularAA", 1f);
        HDMaterial.ValidateMaterial(material);
        EditorUtility.SetDirty(material);
        AssetDatabase.SaveAssetIfDirty(material);
        return material;
    }

    static void Assign(MeshRenderer ground, Material material)
    {
        if (ground.sharedMaterial == material) return;
        ground.sharedMaterial = material;
        PrefabUtility.RecordPrefabInstancePropertyModifications(ground);
        EditorUtility.SetDirty(ground);
    }

    static Texture2D Import(string name, int size, bool isColor, bool tile = false)
    {
        string path = Folder + name;
        var importer = AssetImporter.GetAtPath(path) as TextureImporter;
        if (!importer) throw new FileNotFoundException("Missing authored ground map", path);
        var platform = importer.GetPlatformTextureSettings("Standalone");
        var compression = isColor ? TextureImporterFormat.DXT1 : TextureImporterFormat.BC7;
        var wrap = tile ? TextureWrapMode.Repeat : TextureWrapMode.Clamp;
        int anisotropy = tile ? 8 : 16;
        if (importer.sRGBTexture != isColor || importer.maxTextureSize != size ||
            importer.alphaIsTransparency || !importer.mipmapEnabled ||
            importer.filterMode != FilterMode.Trilinear || importer.anisoLevel != anisotropy ||
            importer.wrapMode != wrap || !platform.overridden || platform.format != compression ||
            platform.maxTextureSize != size)
        {
            importer.sRGBTexture = isColor;
            importer.alphaIsTransparency = false;
            importer.maxTextureSize = size;
            importer.mipmapEnabled = true;
            importer.filterMode = FilterMode.Trilinear;
            importer.anisoLevel = anisotropy;
            importer.wrapMode = wrap;
            platform.overridden = true;
            platform.maxTextureSize = size;
            platform.format = compression;
            importer.SetPlatformTextureSettings(platform);
            importer.SaveAndReimport();
        }
        return AssetDatabase.LoadAssetAtPath<Texture2D>(path);
    }
}
