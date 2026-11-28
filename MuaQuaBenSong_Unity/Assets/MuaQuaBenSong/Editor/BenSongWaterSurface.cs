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
    enum WaterUV { Site, Puddle, OuterReach }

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

    static Material Surface(string name, Texture bed, Texture mask, Texture slopes, WaterUV mapping, float strength, float wavelength, float opacity = 1f, Shader riverShader = null)
    {
        string path = Art + name + ".mat";
        var material = AssetDatabase.LoadAssetAtPath<Material>(path);
        var lit = Shader.Find("HDRP/Lit");
        if (!lit) throw new InvalidOperationException("HDRP/Lit is required for the riverside.");
        if (!material)
        {
            material = new Material(lit) { name = name };
            AssetDatabase.CreateAsset(material, path);
        }
        else if (riverShader) material.shader = lit;
        material.SetTexture("_BaseColorMap", bed);
        material.SetTexture("_MaskMap", mask);
        material.SetTexture("_DetailMap", slopes);
        // The colour map's alpha measures water depth. Blend the actual bed and
        // submerged objects beneath the separately lit, reflective surface.
        var tint = material.GetColor("_BaseColor");
        tint.a = opacity;
        material.SetColor("_BaseColor", tint);
        material.SetFloat("_BlendMode", 0);
        material.SetFloat("_EnableBlendModePreserveSpecularLighting", 1);
        // At water level, screen-space rays lose the bank outside the frame,
        // leaving a clipped strip of foliage. Use the baked bank and sky reflections.
        material.SetFloat("_ReceivesSSRTransparent", 0);
        material.SetFloat("_TransparentZWrite", 0);
        HDMaterial.SetSurfaceType(material, true);
        HDMaterial.SetRenderingPass(material, HDMaterial.RenderingPass.Default);
        bool outer = mapping == WaterUV.OuterReach;
        material.SetFloat("_UVBase", outer ? 1 : 0);
        var uv0 = new Vector4(1, 0, 0, 0);
        var uv1 = new Vector4(0, 1, 0, 0);
        material.SetVector("_UVMappingMask", outer ? uv1 : uv0);
        // Outer reaches retain metre-based UV1 beyond the central terrain atlas.
        // Their GLB UV1 becomes (x / 3.4, 1 - z / 3.4) after import.
        material.SetTextureScale("_BaseColorMap", outer ? new Vector2(3.4f / 229f, 3.4f / 126f) : Vector2.one);
        material.SetTextureOffset("_BaseColorMap", outer ? new Vector2(114f / 229f, (65f - 3.4f) / 126f) : Vector2.zero);
        if (outer) material.SetFloat("_Smoothness", .90f);
        material.SetFloat("_SpecularOcclusionMode", 1);
        material.SetFloat("_DetailAlbedoScale", 0);
        material.SetFloat("_DetailSmoothnessScale", 0);
        material.SetFloat("_DetailNormalScale", strength);
        material.SetFloat("_LinkDetailsWithBase", 0);
        bool puddle = mapping == WaterUV.Puddle;
        material.SetFloat("_UVDetail", puddle ? 0 : 1);
        material.SetVector("_UVDetailsMappingMask", puddle ? uv0 : uv1);
        // Main river/fields use metric UV1. Puddles only have a georeferenced UV0.
        var metres = puddle ? new Vector2(59,52) : new Vector2(3.4f,3.4f);
        material.SetTextureScale("_DetailMap", metres / wavelength);
        HDMaterial.ValidateMaterial(material);
        if (riverShader)
        {
            // HDRP's API validates built-in shader names. Transfer the validated
            // switches and queue to the matching river variant afterwards.
            var keywords = material.shaderKeywords;
            var queue = material.renderQueue;
            material.shader = riverShader;
            material.shaderKeywords = keywords;
            material.renderQueue = queue;
        }
        EditorUtility.SetDirty(material);
        AssetDatabase.SaveAssetIfDirty(material);
        return material;
    }

    internal static Cubemap CaptureEnvironment(string path, HDAdditionalReflectionData probe, MeshRenderer[] excluded, bool refresh = false)
    {
        var existing = AssetDatabase.LoadAssetAtPath<Cubemap>(path);
        if (existing && !refresh) return existing;
        const int size = 256;
        var rt = HDRenderUtilities.CreateReflectionProbeRenderTarget(size, GraphicsFormat.R16G16B16A16_SFloat);
        var strip = new Texture2D(size * 6, size, TextureFormat.RGBAHalf, false, true);
        var oldTarget = RenderTexture.active;
        bool[] hidden = excluded.Select(r => r.forceRenderingOff).ToArray();
        try
        {
            foreach (var renderer in excluded) renderer.forceRenderingOff = true;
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
            for (int i = 0; i < excluded.Length; ++i) excluded[i].forceRenderingOff = hidden[i];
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

    static void BankReflection(Scene scene, MeshRenderer[] waters, bool refresh)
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
        var cube = CaptureEnvironment(Art + "HaiBoSong.exr", hd, waters, refresh);
        if (!cube) throw new InvalidDataException("Missing river reflection capture.");
        hd.customTexture = cube;
        EditorUtility.SetDirty(hd);
    }

    public static void Apply(Scene scene, bool refreshBankReflection = false)
    {
        var landscape = scene.GetRootGameObjects().Single(o => o.name == "Bờ sông, ruộng và nền đất");
        var waters = landscape.GetComponentsInChildren<MeshRenderer>(true)
            .Where(r => r.name.StartsWith("River_and_drain", StringComparison.Ordinal) ||
                        r.name.StartsWith("Water_meander_", StringComparison.Ordinal) ||
                        r.name.StartsWith("Rainwater_in_path_", StringComparison.Ordinal) ||
                        r.name.StartsWith("Flooded_rice_fields", StringComparison.Ordinal)).ToArray();
        if (waters.Length == 0) throw new InvalidDataException("No water surfaces in the riverside.");
        var bed = Import("WaterBed.png", true, false);
        var outerBed = Import("WaterBedOuter.png", true, false);
        var mask = Import("WaterMask.png", false, false);
        var slopes = Import("RippleStill.png", false, true);
        var riverShader = AssetDatabase.LoadAssetAtPath<Shader>(Art + "BenSongRiver.riverlit");
        if (!riverShader) throw new InvalidDataException("The river lighting shader could not be imported.");
        const float riverOpacity = .93f;
        var river = Surface("NuocSong", bed, mask, slopes, WaterUV.Site, 1.4f, 6.8f, riverOpacity, riverShader);
        var outerRiver = Surface("NuocSongXa", outerBed, null, slopes, WaterUV.OuterReach, 1.4f, 6.8f, riverOpacity, riverShader);
        var paddy = Surface("NuocRuong", bed, mask, slopes, WaterUV.Site, .75f, 5.4f);
        var puddle = Surface("VungNuoc", bed, mask, slopes, WaterUV.Puddle, .45f, 4.8f);
        foreach (var renderer in waters)
        {
            renderer.sharedMaterial = renderer.name.StartsWith("Rainwater", StringComparison.Ordinal) ? puddle :
                renderer.name.StartsWith("Flooded", StringComparison.Ordinal) ? paddy :
                renderer.name.StartsWith("Water_meander_", StringComparison.Ordinal) ? outerRiver : river;
            renderer.shadowCastingMode = ShadowCastingMode.Off;
            renderer.receiveShadows = true;
            renderer.renderingLayerMask |= WaterLayer;
            PrefabUtility.RecordPrefabInstancePropertyModifications(renderer);
        }
        BankReflection(scene, waters, refreshBankReflection);
        var camera = scene.GetRootGameObjects().SelectMany(root => root.GetComponentsInChildren<HDAdditionalCameraData>(true))
            .Single(data => data.CompareTag("MainCamera"));
        camera.customRenderingSettings = true;
        camera.renderingPathCustomFrameSettings.SetEnabled(FrameSettingsField.TransparentSSR, true);
        camera.renderingPathCustomFrameSettingsOverrideMask.mask[(uint)FrameSettingsField.TransparentSSR] = true;
        EditorUtility.SetDirty(camera);
        PrefabUtility.RecordPrefabInstancePropertyModifications(camera);
        var motion = landscape.GetComponent<BenSongWaterMotion>();
        if (!motion) motion = landscape.AddComponent<BenSongWaterMotion>();
        motion.rippleShader = AssetDatabase.LoadAssetAtPath<Shader>(Art+"RiverRipple.shader");
        motion.currents = Import("RippleCurrents.png", false, true);
        motion.surfaces = new[] { river, paddy, puddle, outerRiver };
        EditorUtility.SetDirty(motion);
        PrefabUtility.RecordPrefabInstancePropertyModifications(motion);
    }
}
