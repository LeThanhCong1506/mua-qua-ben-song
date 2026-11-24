using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

public static class BenSongWaterSurface
{
    const string Art = "Assets/MuaQuaBenSong/Art/Landscape/Water/";
    const string ProbeName = "Phản chiếu hai bờ";
    const uint WaterLayer = 1u << 7;

    static Texture2D Import(string filename, bool color, bool repeat)
    {
        string path = Art + filename;
        var importer = AssetImporter.GetAtPath(path) as TextureImporter;
        if (!importer) throw new FileNotFoundException(path);
        var wrap = repeat ? TextureWrapMode.Repeat : TextureWrapMode.Clamp;
        // The alpha channel of the slope maps contains data even at zero opacity.
        if (importer.sRGBTexture != color || importer.alphaIsTransparency || !importer.mipmapEnabled ||
            importer.wrapMode != wrap || importer.filterMode != FilterMode.Trilinear || importer.anisoLevel != 4 ||
            importer.textureCompression != TextureImporterCompression.CompressedHQ)
        {
            importer.sRGBTexture = color;
            importer.alphaIsTransparency = false;
            importer.mipmapEnabled = true;
            importer.wrapMode = wrap;
            importer.filterMode = FilterMode.Trilinear;
            importer.anisoLevel = 4;
            importer.textureCompression = TextureImporterCompression.CompressedHQ;
            importer.SaveAndReimport();
        }
        return AssetDatabase.LoadAssetAtPath<Texture2D>(path);
    }

    static Material Surface(string name, Texture bed, Texture mask, Texture slopes, bool puddle, float strength, float wavelength)
    {
        string path = Art + name + ".mat";
        var material = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (!material)
        {
            var shader = Shader.Find("HDRP/Lit");
            if (!shader) throw new InvalidOperationException("HDRP/Lit is required for the riverside.");
            material = new Material(shader) { name = name };
            AssetDatabase.CreateAsset(material, path);
        }
        material.SetTexture("_BaseColorMap", bed);
        material.SetTexture("_MaskMap", mask);
        material.SetTexture("_DetailMap", slopes);
        material.SetFloat("_ReceivesSSR", 1);
        material.SetFloat("_SpecularOcclusionMode", 1);
        material.SetFloat("_DetailAlbedoScale", 0);
        material.SetFloat("_DetailSmoothnessScale", 0);
        material.SetFloat("_DetailNormalScale", strength);
        material.SetFloat("_LinkDetailsWithBase", 0);
        material.SetFloat("_UVDetail", puddle ? 0 : 1);
        material.SetVector("_UVDetailsMappingMask", puddle ? new Vector4(1,0,0,0) : new Vector4(0,1,0,0));
        // Main river/fields use metric UV1. Puddles only have a georeferenced UV0.
        var metres = puddle ? new Vector2(59,52) : new Vector2(3.4f,3.4f);
        material.SetTextureScale("_DetailMap", metres / wavelength);
        HDMaterial.ValidateMaterial(material);
        EditorUtility.SetDirty(material);
        AssetDatabase.SaveAssetIfDirty(material);
        return material;
    }

    static Cubemap CaptureBanks(HDAdditionalReflectionData probe, MeshRenderer[] waters)
    {
        const string path = Art + "HaiBoSong.exr";
        var existing = AssetDatabase.LoadAssetAtPath<Cubemap>(path);
        if (existing) return existing;
        const int size = 256;
        var rt = HDRenderUtilities.CreateReflectionProbeRenderTarget(size, GraphicsFormat.R16G16B16A16_SFloat);
        var strip = new Texture2D(size * 6, size, TextureFormat.RGBAHalf, false, true);
        var oldTarget = RenderTexture.active;
        bool[] hidden = waters.Select(r => r.forceRenderingOff).ToArray();
        try
        {
            foreach (var renderer in waters) renderer.forceRenderingOff = true;
            var position = ProbeCapturePositionSettings.ComputeFrom(probe, null);
            HDRenderUtilities.Render(probe.settings, position, rt, out _, out _, true, true);
            for (int i = 0; i < 6; ++i)
            {
                Graphics.SetRenderTarget(rt, 0, (CubemapFace)i);
                strip.ReadPixels(new Rect(0,0,size,size), i*size, 0, false);
            }
            strip.Apply(false);
            File.WriteAllBytes(path, strip.EncodeToEXR(Texture2D.EXRFlags.CompressZIP));
        }
        finally
        {
            for (int i = 0; i < waters.Length; ++i) waters[i].forceRenderingOff = hidden[i];
            RenderTexture.active = oldTarget;
            rt.Release();
            Object.DestroyImmediate(rt);
            Object.DestroyImmediate(strip);
        }
        AssetDatabase.ImportAsset(path, ImportAssetOptions.ForceSynchronousImport);
        var importer = (TextureImporter)AssetImporter.GetAtPath(path);
        importer.textureShape = TextureImporterShape.TextureCube;
        importer.generateCubemap = TextureImporterGenerateCubemap.AutoCubemap;
        var textureSettings = new TextureImporterSettings();
        importer.ReadTextureSettings(textureSettings);
        textureSettings.cubemapConvolution = TextureImporterCubemapConvolution.None;
        importer.SetTextureSettings(textureSettings);
        importer.sRGBTexture = false;
        importer.mipmapEnabled = false; // HDRP convolves reflection probe cubemaps into its cache.
        importer.textureCompression = TextureImporterCompression.Uncompressed;
        importer.maxTextureSize = size;
        importer.SaveAndReimport();
        return AssetDatabase.LoadAssetAtPath<Cubemap>(path);
    }

    static void BankReflection(Scene scene, MeshRenderer[] waters)
    {
        var obj = scene.GetRootGameObjects().FirstOrDefault(o => o.name == ProbeName);
        if (!obj)
        {
            obj = new GameObject(ProbeName);
            SceneManager.MoveGameObjectToScene(obj, scene);
        }
        obj.transform.position = new Vector3(-1.4f, .53f, 12.2f);
        var probe = obj.GetComponent<ReflectionProbe>();
        if (!probe) probe = obj.AddComponent<ReflectionProbe>();
        var hd = obj.GetComponent<HDAdditionalReflectionData>();
        if (!hd) hd = obj.AddComponent<HDAdditionalReflectionData>();
        hd.mode = ProbeSettings.Mode.Custom;
        hd.lightLayers = (UnityEngine.Rendering.HighDefinition.RenderingLayerMask)WaterLayer;
        // The thin slab limits influence at water height. Using it for parallax
        // would squash the reflected treeline against its metre-high ceiling.
        hd.settingsRaw.proxySettings.useInfluenceVolumeAsProxyVolume = false;
        hd.influenceVolume.shape = InfluenceShape.Box;
        hd.influenceVolume.boxSize = new Vector3(64, 2.1f, 64);
        hd.influenceVolume.boxBlendDistancePositive = new Vector3(6, .26f, 5);
        hd.influenceVolume.boxBlendDistanceNegative = new Vector3(6, .26f, 5);
        hd.weight = .78f;
        var cube = CaptureBanks(hd, waters);
        if (!cube) throw new InvalidDataException("Missing river reflection capture.");
        hd.customTexture = cube;
        EditorUtility.SetDirty(hd);
    }

    public static void Apply(Scene scene)
    {
        var landscape = scene.GetRootGameObjects().Single(o => o.name == "Bờ sông, ruộng và nền đất");
        var waters = landscape.GetComponentsInChildren<MeshRenderer>(true)
            .Where(r => r.name.StartsWith("River_and_drain", StringComparison.Ordinal) ||
                        r.name.StartsWith("Water_meander_", StringComparison.Ordinal) ||
                        r.name.StartsWith("Rainwater_in_path_", StringComparison.Ordinal) ||
                        r.name.StartsWith("Flooded_rice_fields", StringComparison.Ordinal)).ToArray();
        if (waters.Length == 0) throw new InvalidDataException("No water surfaces in the riverside.");
        var bed = Import("WaterBed.jpg", true, false);
        var mask = Import("WaterMask.png", false, false);
        var slopes = Import("RippleStill.png", false, true);
        var river = Surface("NuocSong", bed, mask, slopes, false, 1.4f, 6.8f);
        var paddy = Surface("NuocRuong", bed, mask, slopes, false, .75f, 5.4f);
        var puddle = Surface("VungNuoc", bed, mask, slopes, true, .45f, 4.8f);
        foreach (var renderer in waters)
        {
            renderer.sharedMaterial = renderer.name.StartsWith("Rainwater", StringComparison.Ordinal) ? puddle :
                renderer.name.StartsWith("Flooded", StringComparison.Ordinal) ? paddy : river;
            renderer.shadowCastingMode = ShadowCastingMode.Off;
            renderer.receiveShadows = true;
            renderer.renderingLayerMask |= WaterLayer;
            PrefabUtility.RecordPrefabInstancePropertyModifications(renderer);
        }
        BankReflection(scene, waters);
        var motion = landscape.GetComponent<BenSongWaterMotion>();
        if (!motion) motion = landscape.AddComponent<BenSongWaterMotion>();
        motion.rippleShader = AssetDatabase.LoadAssetAtPath<Shader>(Art+"RiverRipple.shader");
        motion.currents = Import("RippleCurrents.png", false, true);
        motion.surfaces = new[] { river, paddy, puddle };
        EditorUtility.SetDirty(motion);
        PrefabUtility.RecordPrefabInstancePropertyModifications(motion);
    }
}
