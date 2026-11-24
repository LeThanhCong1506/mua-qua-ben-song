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
    const uint PorchLayer = 1u << 6;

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

        var sky = Component<HDRISky>(profile);
        sky.hdriSky.Override(clouds);
        sky.skyIntensityMode.Override(SkyIntensityMode.Multiplier);
        sky.multiplier.Override(405f);
        sky.rotation.Override(38f);

        // A little humidity separates the far bank while retaining the cloud structure.
        var fog = Component<Fog>(profile);
        fog.enabled.Override(true);
        fog.enableVolumetricFog.Override(false);
        fog.colorMode.Override(FogColorMode.SkyColor);
        fog.baseHeight.Override(-2f);
        fog.maximumHeight.Override(16f);
        fog.meanFreePath.Override(210f);
        fog.maxFogDistance.Override(145f);
        var exposure = Component<Exposure>(profile);
        exposure.fixedExposure.Override(10.25f);
        var grade = Component<ColorAdjustments>(profile);
        grade.saturation.Override(-7f);
        grade.colorFilter.Override(new Color(.95f,.975f,1f));
        // The path, porch and opposite bank share the three shadow cascades.
        var shadows = Component<HDShadowSettings>(profile);
        shadows.maxShadowDistance.Override(68f);
        shadows.cascadeShadowSplitCount.Override(3);
        shadows.cascadeShadowSplit1.Override(.42f);
        shadows.cascadeShadowSplit0.Override(.13f);
        shadows.cascadeShadowBorder2.Override(.20f);
        // Return coloured light from the bank and porch to nearby surfaces.
        // Half-resolution diffuse rays are sufficient at the scale of this set.
        var bounce = Component<GlobalIllumination>(profile);
        bounce.enable.Override(true);
        bounce.tracing.Override(RayCastingMode.RayMarching);
        bounce.fullResolutionSS.Override(false);
        bounce.quality.Override(ScalableSettingLevelParameter.LevelCount);
        // The HDRP 17 public setters change values while the Volume stack also
        // requires each wrapped parameter's override flag.
        var bounceSettings = new SerializedObject(bounce);
        foreach (var field in new[]{"m_MaxRaySteps","m_HalfResolutionDenoiserSS","m_SecondDenoiserPassSS"})
            bounceSettings.FindProperty(field).FindPropertyRelative("m_OverrideState").boolValue = true;
        bounceSettings.ApplyModifiedPropertiesWithoutUndo();
        bounce.maxRaySteps = 16;
        bounce.halfResolutionDenoiserSS = true;
        bounce.secondDenoiserPassSS = false;
        bounce.depthBufferThickness.Override(.10f);
        var indirect = Component<IndirectLightingController>(profile);
        indirect.indirectDiffuseLightingMultiplier.Override(1.20f);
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
        foreach (var component in new VolumeComponent[]{sky,fog,exposure,grade,shadows,bounce,indirect,occlusion,contact,reflection,blur})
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
        foreach (var light in rig.GetComponentsInChildren<Light>())
        {
            if (light.type != LightType.Directional) continue;
            var hd = light.GetComponent<HDAdditionalLightData>();
            // A single broad highlight catches damp soil and leaf ridges under the clouds.
            hd.affectSpecular = light.shadows != LightShadows.None;
            light.useColorTemperature = true;
            if (light.shadows != LightShadows.None)
            {
                light.name = "Ánh ngày qua tầng mây";
                light.transform.rotation = Quaternion.LookRotation(new Vector3(-.54f,-.66f,-.53f));
                light.intensity = 3720f;
                light.colorTemperature = 6400f;
                hd.angularDiameter = 10f;
                hd.shadowDimmer = .84f;
                hd.useContactShadow.useOverride = true;
                hd.useContactShadow.@override = true;
                BenSongScenes.ConfigureSun(hd, 2);
            }
            else
            {
                light.intensity = 820f;
                light.colorTemperature = 8250f;
            }
        }
        // Broad, diffuse return from the damp courtyard reaches the porch beams
        // even when the camera faces away from the ground used by screen-space GI.
        const string porchFillName = "Ánh sân hắt dưới mái lá";
        var bounceSource = rig.transform.Find(porchFillName);
        if (!bounceSource)
        {
            bounceSource = new GameObject(porchFillName,typeof(Light),typeof(HDAdditionalLightData)).transform;
            bounceSource.SetParent(rig.transform,false);
        }
        bounceSource.SetPositionAndRotation(new Vector3(3.55f,1.37f,1.30f),
            Quaternion.LookRotation(new Vector3(.12f,.47f,-1f)));
        var porchLight = bounceSource.GetComponent<Light>();
        porchLight.type = LightType.Rectangle;
        porchLight.lightmapBakeType = LightmapBakeType.Realtime;
        porchLight.shadows = LightShadows.None;
        porchLight.lightUnit = LightUnit.Lumen;
        porchLight.intensity = 4600f;
        porchLight.range = 7.6f;
        porchLight.useColorTemperature = true;
        porchLight.colorTemperature = 5700f;
        porchLight.renderingLayerMask = (int)PorchLayer;
        var porchData = bounceSource.GetComponent<HDAdditionalLightData>();
        porchData.shapeWidth = 4.6f;
        porchData.shapeHeight = 1.3f;
        porchData.affectSpecular = false;
        porchData.affectsVolumetric = false;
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
        // The courtyard supplies this bounce. Only the receiving building and
        // furnishings are lit by the proxy; the grass outside remains sky-lit.
        var house = scene.GetRootGameObjects().Single(o => o.name == "Nhà lá và đồ dùng");
        foreach (var surface in house.GetComponentsInChildren<MeshRenderer>(true))
        {
            if ((surface.renderingLayerMask & PorchLayer) != 0 || surface.bounds.SqrDistance(holder.position) > 50f) continue;
            surface.renderingLayerMask |= PorchLayer;
            EditorUtility.SetDirty(surface);
            PrefabUtility.RecordPrefabInstancePropertyModifications(surface);
        }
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
        Apply(scene);
        CapturePorch(scene, true);
        EditorSceneManager.MarkSceneDirty(scene);
        if (!EditorSceneManager.SaveScene(scene)) throw new IOException(scene.path);
        (RenderPipelineManager.currentPipeline as HDRenderPipeline)?.RequestSkyEnvironmentUpdate();
        SceneView.RepaintAll();
    }
}
