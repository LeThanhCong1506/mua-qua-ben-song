using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

public static class BenSongScenes
{
    const string Root = "Assets/MuaQuaBenSong";
    public const string Riverside = Root + "/Scenes/BenSong.unity";
    public const string Cast = Root + "/Scenes/NhanVat.unity";
    public const string FirstPersonPrefab = Root + "/Prefabs/FirstPerson/GocNhinThuNhat.prefab";
    const string Profile = Root + "/Lighting/ChieuSauMua.asset";
    [Serializable] class Layout { public Group[] groups; public View[] cameras; }
    [Serializable] class Group { public string name, asset; public Pose[] poses; }
    [Serializable] class Pose { public Vector3 position, scale; public Quaternion rotation; }
    [Serializable] class View { public string name; public Vector3 eye, target; public float fov; }

    static GameObject GroupObject(string name, Transform parent = null)
    {
        var obj = new GameObject(name);
        obj.transform.SetParent(parent, false);
        return obj;
    }

    static GameObject Instance(string path, Transform parent = null)
    {
        var source = AssetDatabase.LoadAssetAtPath<GameObject>(path);
        if (!source) throw new InvalidDataException("Model not imported: " + path);
        return (GameObject)PrefabUtility.InstantiatePrefab(source, parent);
    }

    static string PrefabPath(string model) =>
        model.Replace("/Art/", "/Prefabs/").Replace(".glb", ".prefab");

    static void EnsureFolder(string path)
    {
        if (AssetDatabase.IsValidFolder(path)) return;
        var parent = path.Substring(0, path.LastIndexOf('/'));
        EnsureFolder(parent);
        AssetDatabase.CreateFolder(parent, Path.GetFileName(path));
    }

    static void BuildPrefab(string model)
    {
        var name = Path.GetFileNameWithoutExtension(model);
        string path = PrefabPath(model);
        EnsureFolder(Path.GetDirectoryName(path).Replace('\\','/'));
        var wrapper = GroupObject(name);
        var high = Instance(model, wrapper.transform);
        string lodPath = Root + "/Art/Vegetation/LOD/" + name + "_LOD1.glb";
        if (name == "Chuoi_Tripo_LOD") lodPath = Root + "/Art/Vegetation/LOD/Chuoi_Tripo_LOD1.glb";
        if (model.Contains("/Vegetation/") && File.Exists(lodPath))
        {
            var low = Instance(lodPath, wrapper.transform);
            var group = wrapper.AddComponent<LODGroup>();
            var lod0 = high.GetComponentsInChildren<Renderer>();
            var lod1 = low.GetComponentsInChildren<Renderer>();
            group.SetLODs(new[] { new LOD(.075f, lod0), new LOD(.001f, lod1) });
            group.RecalculateBounds();
            BenSongVegetationMaterials.Apply(wrapper);
        }
        var clips = AssetDatabase.LoadAllAssetsAtPath(model).OfType<AnimationClip>().Where(c => c.length > 0).ToList();
        if (clips.Count > 0)
        {
            EnsureFolder(Root + "/Animations");
            string controllerPath = Root + "/Animations/" + name + ".controller";
            var controller = AssetDatabase.LoadAssetAtPath<AnimatorController>(controllerPath);
            if (!controller) controller = AnimatorController.CreateAnimatorControllerAtPath(controllerPath);
            if (controller.layers.Length == 0) controller.AddLayer("Base Layer");
            var machine = controller.layers[0].stateMachine;
            foreach (var entry in machine.states) machine.RemoveState(entry.state);
            foreach (var clip in clips)
            {
                var state = machine.AddState(clip.name);
                state.motion = clip;
                if (clip.name == "Idle" || machine.states.Length == 1) machine.defaultState = state;
            }
            var animator = high.GetComponentInChildren<Animator>(true);
            if (!animator) animator = high.AddComponent<Animator>();
            animator.runtimeAnimatorController = controller;
            animator.applyRootMotion = false;
            PrefabUtility.RecordPrefabInstancePropertyModifications(animator);
            EditorUtility.SetDirty(controller);
            EditorUtility.SetDirty(machine);
            AssetDatabase.SaveAssetIfDirty(controller);
        }
        if (name == "Oil_Lamp") BenSongLampEffects.ConfigurePrefab(wrapper);
        if (model.Contains("/Landscape/") || new[] {"Jetty_Platform","Damaged_Bridge","Porch_Floor"}.Contains(name))
        {
            foreach (var filter in high.GetComponentsInChildren<MeshFilter>())
            {
                if (model.Contains("/Landscape/") && !filter.name.StartsWith("Terrain", StringComparison.OrdinalIgnoreCase)) continue;
                filter.gameObject.AddComponent<MeshCollider>().sharedMesh = filter.sharedMesh;
            }
        }
        PrefabUtility.SaveAsPrefabAsset(wrapper,path);
        Object.DestroyImmediate(wrapper);
    }

    static VolumeProfile LightingProfile()
    {
        EnsureFolder(Root + "/Lighting");
        VolumeProfile profile = AssetDatabase.LoadAssetAtPath<VolumeProfile>(Profile);
        if (profile) return profile;
        profile = ScriptableObject.CreateInstance<VolumeProfile>();
        AssetDatabase.CreateAsset(profile, Profile);
        var environment = profile.Add<VisualEnvironment>();
        environment.skyType.Override((int)SkyType.HDRI);
        var sky = profile.Add<HDRISky>();
        string hdr = Root + "/Art/Lighting/Chieu_sau_mua.hdr";
        var importer = (TextureImporter)AssetImporter.GetAtPath(hdr);
        if (importer.textureShape != TextureImporterShape.TextureCube)
        {
            importer.textureShape = TextureImporterShape.TextureCube;
            importer.generateCubemap = TextureImporterGenerateCubemap.AutoCubemap;
            importer.maxTextureSize = 2048;
            importer.SaveAndReimport();
        }
        sky.hdriSky.Override(AssetDatabase.LoadAssetAtPath<Cubemap>(hdr));
        sky.skyIntensityMode.Override(SkyIntensityMode.Multiplier);
        sky.multiplier.Override(1500f);
        var exposure = profile.Add<Exposure>();
        exposure.mode.Override(ExposureMode.Fixed);
        exposure.fixedExposure.Override(10.8f);
        var tone = profile.Add<Tonemapping>();
        tone.mode.Override(TonemappingMode.ACES);
        var reflection = profile.Add<ScreenSpaceReflection>();
        SetReflectionQuality(reflection);
        foreach (var component in profile.components) AssetDatabase.AddObjectToAsset(component,profile);
        EditorUtility.SetDirty(profile);
        AssetDatabase.SaveAssets();
        return profile;
    }

    static void SetReflectionQuality(ScreenSpaceReflection reflection)
    {
        reflection.enabled.Override(true);
        reflection.tracing.Override(RayCastingMode.RayMarching);
        reflection.usedAlgorithm.Override(ScreenSpaceReflectionAlgorithm.PBRAccumulation);
    }

    internal static void ConfigureSun(HDAdditionalLightData data, int resolutionLevel = 3)
    {
        data.SetShadowResolutionLevel(resolutionLevel);
        data.SetShadowResolutionOverride(false);
    }

    static void ConfigureCamera(HDAdditionalCameraData camera, bool firstPerson)
    {
        camera.allowDynamicResolution = false;
        camera.antialiasing = HDAdditionalCameraData.AntialiasingMode.TemporalAntialiasing;
        camera.TAAQuality = HDAdditionalCameraData.TAAQualityLevel.High;
        camera.taaAntiHistoryRinging = true;
        if (firstPerson)
        {
            // Favor the current frame as the hand crosses a contrasting background.
            camera.taaBaseBlendFactor = .78f;
            camera.taaAntiFlicker = .4f;
            camera.taaHistorySharpening = .15f;
            camera.taaSharpenMode = HDAdditionalCameraData.TAASharpenMode.PostSharpen;
            camera.taaSharpenStrength = .1f;
        }
        else
        {
            camera.taaSharpenMode = HDAdditionalCameraData.TAASharpenMode.ContrastAdaptiveSharpening;
            camera.taaSharpenStrength = .45f;
        }
    }

    public static void ApplyGraphicsQuality()
    {
        var profile = AssetDatabase.LoadAssetAtPath<VolumeProfile>(Profile);
        if (!profile.TryGet<ScreenSpaceReflection>(out var reflection))
        {
            reflection = profile.Add<ScreenSpaceReflection>();
            AssetDatabase.AddObjectToAsset(reflection,profile);
        }
        SetReflectionQuality(reflection);
        EditorUtility.SetDirty(reflection);
        EditorUtility.SetDirty(profile);
        AssetDatabase.SaveAssetIfDirty(profile);
        foreach (var path in new[]{Riverside,Cast})
        {
            var scene = SceneManager.GetSceneByPath(path);
            bool opened = !scene.IsValid() || !scene.isLoaded;
            if (opened) scene = EditorSceneManager.OpenScene(path,OpenSceneMode.Additive);
            foreach (var root in scene.GetRootGameObjects())
            {
                foreach (var cam in root.GetComponentsInChildren<HDAdditionalCameraData>(true))
                    if (cam.CompareTag("MainCamera")) ConfigureCamera(cam, path == Riverside);
                foreach (var light in root.GetComponentsInChildren<Light>(true))
                    if (light.type == LightType.Directional && light.shadows != LightShadows.None)
                        ConfigureSun(light.GetComponent<HDAdditionalLightData>(), path == Riverside ? 2 : 3);
            }
            EditorSceneManager.MarkSceneDirty(scene);
            if (!EditorSceneManager.SaveScene(scene)) throw new IOException(path);
            if (opened) EditorSceneManager.CloseScene(scene,true);
        }
        int high = Array.IndexOf(QualitySettings.names,"High Fidelity");
        if (high >= 0) QualitySettings.SetQualityLevel(high,true);
    }

    static Camera SetupLight(VolumeProfile profile, bool studioFill = false)
    {
        var rig = GroupObject("Ánh sáng sau mưa").transform;
        var volume = GroupObject("Bầu trời và phơi sáng",rig).AddComponent<Volume>();
        volume.isGlobal = true;
        volume.sharedProfile = profile;
        var sun = GroupObject("Nắng cuối ngày",rig).AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.transform.rotation = Quaternion.LookRotation(new Vector3(-.91f,-.28f,-.36f));
        ConfigureSun(sun.gameObject.AddComponent<HDAdditionalLightData>());
        sun.lightUnit = LightUnit.Lux;
        sun.intensity = 9800f;
        sun.useColorTemperature = true;
        sun.colorTemperature = 4700;
        sun.shadows = LightShadows.Soft;
        sun.shadowBias = .035f;
        RenderSettings.sun = sun;
        if (studioFill)
        {
            var fill = GroupObject("Ánh trời hắt vào hiên",rig).AddComponent<Light>();
            fill.type = LightType.Directional;
            fill.transform.rotation = Quaternion.LookRotation(new Vector3(.55f,-.76f,-.67f));
            fill.gameObject.AddComponent<HDAdditionalLightData>().affectSpecular = false;
            fill.lightUnit = LightUnit.Lux;
            fill.intensity = 4900f;
            fill.useColorTemperature = true;
            fill.colorTemperature = 7100;
            fill.shadows = LightShadows.None;
        }
        var camera = GroupObject("Main Camera").AddComponent<Camera>();
        camera.tag = "MainCamera";
        camera.nearClipPlane = .05f;
        camera.farClipPlane = 330;
        var settings = camera.gameObject.AddComponent<HDAdditionalCameraData>();
        ConfigureCamera(settings, firstPerson: !studioFill);
        return camera;
    }

    static void OilLight(string name, Vector3 position, float lumen, Transform parent)
    {
        var light = GroupObject(name, parent).AddComponent<Light>();
        light.transform.position = position;
        light.type = LightType.Point;
        light.gameObject.AddComponent<HDAdditionalLightData>();
        BenSongLampEffects.ConfigureLight(light, lumen);
        light.gameObject.AddComponent<BenSongLampFlicker>();
    }

    static void SaveRiverside(Layout layout, VolumeProfile profile)
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var camera = SetupLight(profile);
        BenSongWeather.Apply(scene);
        Instance(PrefabPath(Root + "/Art/Landscape/BoSong.glb")).name = "Bờ sông, ruộng và nền đất";
        var house = GroupObject("Nhà lá và đồ dùng").transform;
        var plants = GroupObject("Cây, cỏ và ruộng lúa").transform;
        var water = GroupObject("Bến xuồng và cầu").transform;
        foreach (var g in layout.groups)
        {
            bool isPlant = g.asset.Contains("/Vegetation/");
            var parent = isPlant ? plants : new[]{"Jetty_Platform","Damaged_Bridge","Mooring_Post","Sampan","Rope_Coil"}.Contains(g.name) ? water : house;
            var group = GroupObject(g.name,parent).transform;
            var tiles = new Dictionary<Vector2Int, Transform>();
            for (int i = 0; i < g.poses.Length; i++)
            {
                var pose = g.poses[i];
                Transform tile = group;
                if (g.poses.Length > 40)
                {
                    var key = new Vector2Int(Mathf.FloorToInt(pose.position.x/8),Mathf.FloorToInt(pose.position.z/8));
                    if (!tiles.TryGetValue(key, out tile))
                        tiles[key] = tile = GroupObject($"Ô {key.x}, {key.y}",group).transform;
                }
                var instance = Instance(PrefabPath(g.asset), tile).transform;
                instance.SetLocalPositionAndRotation(pose.position, pose.rotation);
                instance.localScale = pose.scale;
                PrefabUtility.RecordPrefabInstancePropertyModifications(instance);
            }
        }
        OilLight("Đèn dưới hiên",new Vector3(2.55f,2.291f,-.82f),BenSongLampEffects.PorchLumens,house);
        OilLight("Đèn đầu bến",new Vector3(-2.91f,1.227f,9.91f),BenSongLampEffects.JettyLumens,water);
        var views = GroupObject("Góc nhìn").transform;
        var navigation = camera.gameObject.AddComponent<XemBenSong>();
        Instance(FirstPersonPrefab, camera.transform);
        navigation.viewpoints = layout.cameras.Select(v => {
            var t = GroupObject(v.name, views).transform;
            t.position = v.eye;
            t.LookAt(v.target);
            return t;
        }).ToArray();
        var first = navigation.viewpoints[0];
        camera.transform.SetPositionAndRotation(first.position,first.rotation);
        camera.fieldOfView = layout.cameras[0].fov;
        ApplyRiversideCover(scene);
        if (!EditorSceneManager.SaveScene(scene,Riverside)) throw new IOException(Riverside);
    }

    static void ApplyRiversideCover(Scene scene)
    {
        Physics.SyncTransforms();
        BenSongTreeCover.Apply(scene);
        BenSongTreeCover.SeatTrunks(scene);
        BenSongRootLitter.Apply(scene);
        BenSongGroundCover.Apply(scene);
        BenSongVegetationRendering.Apply(scene);
        ApplyRiversideSurfaces(scene, plantFloodplain: true);
    }

    static void ApplyRiversideSurfaces(Scene scene, bool plantFloodplain = false)
    {
        BenSongGroundSurface.Apply(scene);
        BenSongCanopySurface.Apply(scene);
        BenSongWind.Apply(scene);
        if (plantFloodplain) BenSongFloodplainCover.Apply(scene);
        BenSongWaterSurface.Apply(scene, refreshBankReflection: plantFloodplain);
        BenSongWeather.CapturePorch(scene);
    }

    public static void UpdateRiversideSurfaces()
    {
        var scene = SceneManager.GetActiveScene();
        if (scene.path != Riverside || EditorApplication.isPlaying)
            throw new InvalidOperationException("Open the riverside scene in Edit Mode.");
        BenSongWeather.Apply(scene);
        BenSongGroundCover.RefreshGrass(scene);
        ApplyRiversideSurfaces(scene);
        EditorSceneManager.MarkSceneDirty(scene);
        if (!EditorSceneManager.SaveScene(scene)) throw new IOException(Riverside);
        SceneView.RepaintAll();
    }

    public static void UpdateRiversideCover()
    {
        var scene = SceneManager.GetActiveScene();
        if (scene.path != Riverside || EditorApplication.isPlaying)
            throw new InvalidOperationException("Open the riverside scene in Edit Mode.");
        BenSongWeather.Apply(scene);
        ApplyRiversideCover(scene);
        EditorSceneManager.MarkSceneDirty(scene);
        if (!EditorSceneManager.SaveScene(scene)) throw new IOException(Riverside);
        SceneView.RepaintAll();
    }

    static void SaveCast(VolumeProfile profile)
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var camera = SetupLight(profile, studioFill: true);
        var actors = GroupObject("Nhân vật").transform;
        var names = new[]{"civil_female","civil_male","teammate"};
        for(int i=0;i<names.Length;i++)
        {
            var actor = Instance(PrefabPath(Root+"/Art/Characters/"+names[i]+".glb"),actors).transform;
            actor.localPosition = new Vector3((i-1)*1.4f,0,0);
            PrefabUtility.RecordPrefabInstancePropertyModifications(actor);
        }
        var arms = Instance(PrefabPath(Root+"/Art/Characters/first_person_arms.glb"),actors);
        arms.transform.localPosition = new Vector3(3.5f,1,0);
        PrefabUtility.RecordPrefabInstancePropertyModifications(arms.transform);
        var wardrobe = GroupObject("Phục trang").transform;
        int accessory = 0;
        foreach (string path in Directory.GetFiles(Root+"/Art/Costume","*.glb").OrderBy(x=>x))
        {
            var accessoryTransform = Instance(PrefabPath(path.Replace('\\','/')),wardrobe).transform;
            accessoryTransform.localPosition = new Vector3(-4.0f-accessory++*.85f,.03f,.3f);
            PrefabUtility.RecordPrefabInstancePropertyModifications(accessoryTransform);
        }
        var floor = GameObject.CreatePrimitive(PrimitiveType.Cube);
        floor.name = "Sàn xem nhân vật";
        floor.transform.position = new Vector3(0,-.08f,0);
        floor.transform.localScale = new Vector3(15,.16f,10);
        camera.transform.position = new Vector3(.1f,1.45f,4.4f);
        camera.transform.LookAt(new Vector3(0,1f,0));
        camera.fieldOfView = 34;
        if (!EditorSceneManager.SaveScene(scene,Cast)) throw new IOException(Cast);
    }

    public static void Build()
    {
        var layout = JsonUtility.FromJson<Layout>(File.ReadAllText("Tools/RiversideLayout.json"));
        EnsureFolder(Root+"/Scenes");
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
        foreach (var p in Directory.GetFiles(Root+"/Art","*.glb",SearchOption.AllDirectories).OrderBy(x => x))
        {
            string path = p.Replace('\\','/');
            if (!path.Contains("/LOD/") && !path.Contains("/Art/FirstPerson/")) BuildPrefab(path);
        }
        var profile = LightingProfile();
        SaveCast(profile);
        SaveRiverside(layout,profile);
        EditorBuildSettings.scenes = new[]{new EditorBuildSettingsScene(Riverside,true),new EditorBuildSettingsScene(Cast,true)};
        AssetDatabase.SaveAssets();
        Debug.Log("BENSONG_BUILD_OK layout placements=" + layout.groups.Sum(g=>g.poses.Length));
    }

    [MenuItem("Mưa Qua Bến Sông/Mở cảnh bến sông")]
    public static void OpenRiver()
    {
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        EditorSceneManager.OpenScene(Riverside);
        var cam = Camera.main;
        var view = SceneView.lastActiveSceneView;
        if (cam && view)
            view.LookAt(cam.transform.position+cam.transform.forward*9,cam.transform.rotation,7,false,true);
        Debug.Log("BENSONG_EDITOR_OPEN " + SceneManager.GetActiveScene().path);
    }
    public static void OpenAndVerify()
    {
        OpenRiver();
        BenSongReview.VerifyCharacterMotion();
    }
}
