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
    const string MaterialPath = Folder + "DatPhuSa.mat";

    public static void Apply(Scene scene)
    {
        var landscape = scene.GetRootGameObjects().Single(o => o.name == "Bờ sông, ruộng và nền đất");
        var ground = landscape.GetComponentsInChildren<MeshRenderer>(true)
            .Single(renderer => renderer.name.StartsWith("Terrain_continu", StringComparison.Ordinal));
        var shader = Shader.Find("HDRP/Lit");
        if (!shader) throw new InvalidOperationException("The riverside ground requires the HDRP/Lit shader.");

        var albedo = Import("Dat_Albedo.jpg", 4096, true);
        var mask = Import("Dat_Mask.png", 1024, false);
        var detail = Import("Dat_Detail.png", 2048, false, true);
        var material = AssetDatabase.LoadAssetAtPath<Material>(MaterialPath);
        if (!material)
        {
            material = new Material(shader) { name = "DatPhuSa" };
            AssetDatabase.CreateAsset(material, MaterialPath);
        }
        material.shader = shader;
        material.SetTexture("_BaseColorMap", albedo);
        material.SetTexture("_MaskMap", mask);
        material.SetTexture("_DetailMap", detail);

        // The mesh importer already converted glTF V to Unity (1 - V). These
        // authored images use Unity's regular TextureImporter and UV origin.
        material.SetTextureScale("_BaseColorMap", Vector2.one);
        material.SetTextureOffset("_BaseColorMap", Vector2.zero);
        material.SetFloat("_UVBase", 0f);
        material.SetVector("_UVMappingMask", new Vector4(1, 0, 0, 0));
        material.SetFloat("_UVDetail", 1f);
        material.SetVector("_UVDetailsMappingMask", new Vector4(0, 1, 0, 0));
        material.SetFloat("_LinkDetailsWithBase", 0f);
        // UV1 repeats every 1.3 metres; the photographic tile covers 2.15 m.
        material.SetTextureScale("_DetailMap", Vector2.one * (1.3f / 2.15f));
        material.SetTextureOffset("_DetailMap", Vector2.zero);
        material.SetFloat("_DetailAlbedoScale", 1.05f);
        material.SetFloat("_DetailNormalScale", .92f);
        material.SetFloat("_DetailSmoothnessScale", .54f);
        material.SetFloat("_Metallic", 0f);
        material.SetFloat("_EnableGeometricSpecularAA", 1f);
        HDMaterial.ValidateMaterial(material);
        EditorUtility.SetDirty(material);
        AssetDatabase.SaveAssetIfDirty(material);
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
