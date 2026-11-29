using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;
using UnityEngine.SceneManagement;

public static class BenSongWeather
{
    const string SkyPath = "Assets/MuaQuaBenSong/Art/Lighting/Troi_truoc_con_mua.hdr";
    const string ProfilePath = "Assets/MuaQuaBenSong/Lighting/TruocConMua.asset";
    const string RigName = "Ánh sáng trước mưa";

    static T Component<T>(VolumeProfile profile) where T : VolumeComponent
    {
        if (profile.TryGet<T>(out var component)) return component;
        component = profile.Add<T>();
        AssetDatabase.AddObjectToAsset(component,profile);
        return component;
    }

    static VolumeProfile WeatherProfile(VolumeProfile baseline)
    {
        var importer = AssetImporter.GetAtPath(SkyPath) as TextureImporter;
        if (importer == null) throw new FileNotFoundException("Missing sky panorama", SkyPath);
        if (importer.textureShape != TextureImporterShape.TextureCube)
        {
            importer.textureShape = TextureImporterShape.TextureCube;
            importer.generateCubemap = TextureImporterGenerateCubemap.AutoCubemap;
            importer.maxTextureSize = 2048;
            importer.SaveAndReimport();
        }
        var clouds = AssetDatabase.LoadAssetAtPath<Cubemap>(SkyPath);
        if (!clouds) throw new InvalidDataException("Panorama did not import as a cubemap.");
        var profile = AssetDatabase.LoadAssetAtPath<VolumeProfile>(ProfilePath);
        if (!profile)
        {
            if (!AssetDatabase.CopyAsset(AssetDatabase.GetAssetPath(baseline),ProfilePath))
                throw new IOException(ProfilePath);
            profile = AssetDatabase.LoadAssetAtPath<VolumeProfile>(ProfilePath);
        }

        var environment = Component<VisualEnvironment>(profile);
        if (!environment.windOrientation.overrideState) environment.windOrientation.Override(24.515f);
        if (!environment.windSpeed.overrideState) environment.windSpeed.Override(20f);
        // Open-shade surfaces should receive the same storm panorama shown by the camera.
        environment.skyAmbientMode.Override(SkyAmbientMode.Dynamic);
        var sky = Component<HDRISky>(profile);
        sky.hdriSky.Override(clouds);
        sky.updateMode.Override(EnvironmentUpdateMode.OnChanged);
        sky.skyIntensityMode.Override(SkyIntensityMode.Multiplier);
        sky.multiplier.Override(36f);
        sky.rotation.Override(38f);

        // Height fog distinguishes the opposite bank from nearby leaves using
        // the existing analytic pass. The clear air overhead retains the cloud ceiling.
        var fog = Component<Fog>(profile);
        fog.enabled.Override(true);
        fog.enableVolumetricFog.Override(false);
        fog.colorMode.Override(FogColorMode.SkyColor);
        fog.tint.Override(new Color(.72f,.86f,1f));
        fog.baseHeight.Override(1f);
        fog.maximumHeight.Override(21f);
        fog.meanFreePath.Override(61f);
        fog.mipFogNear.Override(12f);
        fog.mipFogFar.Override(95f);
        fog.maxFogDistance.Override(160f);
        var exposure = Component<Exposure>(profile);
        exposure.mode.Override(ExposureMode.Fixed);
        exposure.fixedExposure.Override(6.75f);
        var grade = Component<ColorAdjustments>(profile);
        grade.saturation.Override(-14f);
        grade.colorFilter.Override(new Color(.90f,.96f,1f));
        // Reserve the near cascade for the porch and path, and cover the far bank with the second.
        var shadows = Component<HDShadowSettings>(profile);
        shadows.maxShadowDistance.Override(68f);
        shadows.cascadeShadowSplitCount.Override(2);
        shadows.cascadeShadowSplit0.Override(.20f);
        shadows.cascadeShadowBorder1.Override(.20f);
        // Return coloured light from the bank and porch to nearby surfaces.
        // Half-resolution diffuse rays are sufficient at the scale of this set.
        var bounce = Component<GlobalIllumination>(profile);
        bounce.enable.Override(true);
        bounce.tracing.Override(RayCastingMode.RayMarching);
        // The porch cubemap contains a hot oil wick. Use skylight for missing
        // diffuse rays so a few samples cannot paint red flecks across the wicker.
        bounce.rayMiss.Override(RayMarchingFallbackHierarchy.Sky);
        bounce.fullResolutionSS.Override(false);
        bounce.quality.Override(ScalableSettingLevelParameter.LevelCount);
        // The HDRP 17 public setters change values while the Volume stack also
        // requires each wrapped parameter's override flag.
        var bounceSettings = new SerializedObject(bounce);
        foreach (var field in new[]{"m_MaxRaySteps","m_HalfResolutionDenoiserSS","m_SecondDenoiserPassSS"})
            bounceSettings.FindProperty(field).FindPropertyRelative("m_OverrideState").boolValue = true;
        bounceSettings.ApplyModifiedPropertiesWithoutUndo();
        bounce.maxRaySteps = 12;
        // Filter at display resolution so the half-resolution rays don't leave a grid on skin.
        bounce.halfResolutionDenoiserSS = false;
        bounce.secondDenoiserPassSS = false;
        bounce.depthBufferThickness.Override(.10f);
        var indirect = Component<IndirectLightingController>(profile);
        indirect.indirectDiffuseLightingMultiplier.Override(1.15f);
        var occlusion = Component<ScreenSpaceAmbientOcclusion>(profile);
        occlusion.quality.Override((int)ScalableSettingLevelParameter.Level.Low);
        occlusion.intensity.Override(.54f);
        occlusion.radius.Override(.48f);
        occlusion.directLightingStrength.Override(.12f);
        var contact = Component<ContactShadows>(profile);
        contact.enable.Override(true);
        contact.length.Override(.12f);
        contact.opacity.Override(.58f);
        contact.quality.Override((int)ScalableSettingLevelParameter.Level.Low);
        contact.maxDistance.Override(13f);
        contact.fadeDistance.Override(4f);
        var reflection = Component<ScreenSpaceReflection>(profile);
        // The river and flooded fields sample baked banks. Only opaque surfaces use SSR here.
        reflection.enabledTransparent.Override(false);
        reflection.quality.Override((int)ScalableSettingLevelParameter.Level.Low);
        reflection.usedAlgorithm.Override(ScreenSpaceReflectionAlgorithm.PBRAccumulation);
        reflection.accumulationFactor.Override(.70f);
        // HDRP exposes the thresholds as floats. Enable their volume overrides too.
        var serializedReflection = new SerializedObject(reflection);
        void ReflectionThreshold(string property, float threshold)
        {
            var parameter = serializedReflection.FindProperty(property);
            parameter.FindPropertyRelative("m_OverrideState").boolValue = true;
            parameter.FindPropertyRelative("m_Value").floatValue = threshold;
        }
        ReflectionThreshold("m_MinSmoothness", .68f);
        ReflectionThreshold("m_SmoothnessFadeStart", .88f);
        serializedReflection.ApplyModifiedPropertiesWithoutUndo();
        var blur = Component<MotionBlur>(profile);
        blur.intensity.Override(0f);
        foreach (var component in new VolumeComponent[]{environment,sky,fog,exposure,grade,shadows,bounce,indirect,occlusion,contact,reflection,blur})
            EditorUtility.SetDirty(component);
        EditorUtility.SetDirty(profile);
        AssetDatabase.SaveAssetIfDirty(profile);
        return profile;
    }

    public static void Apply(Scene scene)
    {
        var rig = scene.GetRootGameObjects().Single(o=>o.name=="Ánh sáng sau mưa" || o.name==RigName);
        var volume = rig.GetComponentInChildren<Volume>();
        volume.sharedProfile = WeatherProfile(volume.sharedProfile);
        rig.name = RigName;
        var camera = scene.GetRootGameObjects().SelectMany(root => root.GetComponentsInChildren<HDAdditionalCameraData>(true))
            .Single(data => data.CompareTag("MainCamera"));
        camera.customRenderingSettings = true;
        foreach (var feature in new[]{FrameSettingsField.SSGI, FrameSettingsField.SSAO, FrameSettingsField.ContactShadows, FrameSettingsField.SSR})
        {
            camera.renderingPathCustomFrameSettings.SetEnabled(feature, true);
            camera.renderingPathCustomFrameSettingsOverrideMask.mask[(uint)feature] = true;
        }
        EditorUtility.SetDirty(camera);
        // Migrate the two artificial sources on older riverside scenes. The cast
        // preview uses its own studio rig and never enters this method.
        foreach (string name in new[] { "Ánh sân hắt dưới mái lá", "Ánh trời hắt vào hiên" })
        {
            var oldFill = rig.transform.Find(name);
            if (oldFill) Object.DestroyImmediate(oldFill.gameObject);
        }

        // From the path the break in the clouds is above the far side of the
        // roof. The broad key grazes foliage and wet ground; the HDR sky fills the eaves.
        var light = rig.GetComponentsInChildren<Light>().Single(l => l.type == LightType.Directional && l.shadows != LightShadows.None);
        light.name = "Ánh ngày qua tầng mây";
        light.transform.rotation = Quaternion.LookRotation(new Vector3(-.80f,-.53f,.33f));
        light.useColorTemperature = true;
        light.intensity = 245f;
        light.colorTemperature = 9500f;
        var hd = light.GetComponent<HDAdditionalLightData>();
        hd.affectSpecular = true;
        hd.angularDiameter = 10f;
        hd.shadowDimmer = .89f;
        hd.useContactShadow.useOverride = true;
        hd.useContactShadow.@override = true;
        BenSongScenes.ConfigureSun(hd, 2);
    }

    public static void CapturePorch(Scene scene, bool refresh = false)
    {
        const string name = "Phản chiếu dưới hiên";
        var rig = scene.GetRootGameObjects().Single(o => o.name == RigName);
        var holder = rig.transform.Find(name);
        if (!holder)
        {
            holder = new GameObject(name, typeof(ReflectionProbe), typeof(HDAdditionalReflectionData)).transform;
            holder.SetParent(rig.transform, false);
        }
        // Capture under the eaves, project the fallback into the volume of the building.
        holder.position = new Vector3(4f,2.86f,-3.15f);
        var probe = holder.GetComponent<HDAdditionalReflectionData>();
        probe.mode = ProbeSettings.Mode.Custom;
        probe.settingsRaw.proxySettings.useInfluenceVolumeAsProxyVolume = true;
        probe.settingsRaw.proxySettings.capturePositionProxySpace = new Vector3(-.75f,-.38f,2.22f);
        probe.influenceVolume.shape = InfluenceShape.Box;
        probe.influenceVolume.boxSize = new Vector3(9.6f,5.1f,8.3f);
        probe.influenceVolume.boxBlendDistancePositive = new Vector3(1.3f,.6f,1.4f);
        probe.influenceVolume.boxBlendDistanceNegative = new Vector3(1.3f,.6f,1.4f);
        probe.weight = .82f;
        probe.customTexture = BenSongWaterSurface.CaptureEnvironment("Assets/MuaQuaBenSong/Art/Lighting/HienNha.exr", probe,
            System.Array.Empty<MeshRenderer>(), refresh);
        if (!probe.customTexture) throw new InvalidDataException("Missing porch reflection capture.");
        EditorUtility.SetDirty(probe);
    }

    public static void UpdateRiverside()
    {
        var scene = SceneManager.GetActiveScene();
        if (scene.path != BenSongScenes.Riverside || EditorApplication.isPlaying)
            throw new System.InvalidOperationException("Open the riverside scene in Edit Mode.");
        BenSongLampEffects.Apply(scene);
        Apply(scene);
        (RenderPipelineManager.currentPipeline as HDRenderPipeline)?.RequestSkyEnvironmentUpdate();
        BenSongWaterSurface.Apply(scene, refreshBankReflection: true);
        CapturePorch(scene, true);
        EditorSceneManager.MarkSceneDirty(scene);
        if (!EditorSceneManager.SaveScene(scene)) throw new IOException(scene.path);
        SceneView.RepaintAll();
    }
}
