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

        var sky = Component<HDRISky>(profile);
        sky.hdriSky.Override(clouds);
        sky.skyIntensityMode.Override(SkyIntensityMode.Multiplier);
        sky.multiplier.Override(340f);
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
        var grade = Component<ColorAdjustments>(profile);
        grade.saturation.Override(-9f);
        grade.colorFilter.Override(new Color(.95f,.975f,1f));
        foreach (var component in new VolumeComponent[]{sky,fog,grade}) EditorUtility.SetDirty(component);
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
        foreach (var light in rig.GetComponentsInChildren<Light>())
        {
            if (light.type != LightType.Directional) continue;
            var hd = light.GetComponent<HDAdditionalLightData>();
            hd.affectSpecular = false;
            light.useColorTemperature = true;
            if (light.shadows != LightShadows.None)
            {
                light.name = "Ánh ngày qua tầng mây";
                light.transform.rotation = Quaternion.LookRotation(new Vector3(-.52f,-.69f,-.31f));
                light.intensity = 2250f;
                light.colorTemperature = 7600f;
                hd.angularDiameter = 10f;
                hd.shadowDimmer = .58f;
            }
            else
            {
                light.intensity = 2050f;
                light.colorTemperature = 7300f;
            }
        }
    }

    public static void UpdateRiverside()
    {
        var scene = SceneManager.GetActiveScene();
        if (scene.path != BenSongScenes.Riverside || EditorApplication.isPlaying)
            throw new System.InvalidOperationException("Open the riverside scene in Edit Mode.");
        Apply(scene);
        EditorSceneManager.MarkSceneDirty(scene);
        if (!EditorSceneManager.SaveScene(scene)) throw new IOException(scene.path);
        (RenderPipelineManager.currentPipeline as HDRenderPipeline)?.RequestSkyEnvironmentUpdate();
        SceneView.RepaintAll();
    }
}
