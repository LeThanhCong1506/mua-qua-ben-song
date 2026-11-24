using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;
using UnityEngine.SceneManagement;

// Opt-in standalone measurements: --mqbs-benchmark or --mqbs-benchmark-walk.
public sealed class BenSongPlayerBenchmark : MonoBehaviour
{
    [Serializable] class Run
    {
        public int width, height, screenWidth, screenHeight, scaledWidth, scaledHeight, frames;
        public string presentation;
        public double elapsedSeconds, meanFPS, medianFrameMs, p95FrameMs, p99FrameMs;
    }

    [Serializable] class Report
    {
        public string status, scene, view, gpu, graphicsApi, quality, unityVersion;
        public bool developmentBuild, dynamicResolution;
        public int graphicsMemoryMB, monitorWidth, monitorHeight, vSync;
        public Vector3 cameraPosition;
        public Quaternion cameraRotation;
        public float routeLengthMeters;
        public List<Run> runs = new List<Run>();
    }

    string output;
    Camera view;
    RenderTexture offscreen;
    Report report = new Report();
    int lastRenderedFrame = -1;
    bool walk;
    const float LapSeconds = 16f;
    Vector3[] routePositions;
    Quaternion[] routeRotations;
    float[] segmentLengths;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void EnableIfRequested()
    {
        if (Application.isEditor) return;
        string[] args = Environment.GetCommandLineArgs();
        bool walk = Array.IndexOf(args,"--mqbs-benchmark-walk") >= 0;
        if (!walk && Array.IndexOf(args,"--mqbs-benchmark") < 0) return;
        var probe = new GameObject("BenSong Release Benchmark").AddComponent<BenSongPlayerBenchmark>();
        probe.walk = walk;
        int ix = Array.IndexOf(args,"--mqbs-benchmark-output");
        probe.output = Path.GetFullPath(ix >= 0 && ix + 1 < args.Length ? args[ix + 1]
            : Path.Combine(Application.persistentDataPath,"BenSong-FPS.json"));
    }

    IEnumerator Start()
    {
        var scene = SceneManager.GetActiveScene();
        view = Camera.main;
        var navigation = view ? view.GetComponent<XemBenSong>() : null;
        if (scene.name != "BenSong" || !navigation || navigation.viewpoints.Length < (walk ? 3 : 1))
        {
            Save("Failed: benchmark requires the BenSong camera and its first viewpoint.");
            Application.Quit(1);
            yield break;
        }
        navigation.enabled = false;
        var origin = navigation.viewpoints[0];
        view.transform.SetPositionAndRotation(origin.position,origin.rotation);
        int high = Array.IndexOf(QualitySettings.names,"High Fidelity");
        if (!walk && high >= 0 && QualitySettings.GetQualityLevel() != high) QualitySettings.SetQualityLevel(high,true);
        QualitySettings.vSyncCount = 0;
        Application.targetFrameRate = -1;
        Application.runInBackground = true;
        var hd = view.GetComponent<HDAdditionalCameraData>();
        if (!walk) hd.allowDynamicResolution = false;
        report.scene = scene.name;
        report.view = origin.name;
        if (walk) PrepareWalk(navigation.viewpoints);
        report.cameraPosition = view.transform.position;
        report.cameraRotation = view.transform.rotation;
        report.graphicsApi = SystemInfo.graphicsDeviceType.ToString();
        report.gpu = SystemInfo.graphicsDeviceName;
        report.graphicsMemoryMB = SystemInfo.graphicsMemorySize;
        report.dynamicResolution = hd.allowDynamicResolution;
        report.developmentBuild = Debug.isDebugBuild;
        report.quality = QualitySettings.names[QualitySettings.GetQualityLevel()];
        report.unityVersion = Application.unityVersion;
        report.vSync = QualitySettings.vSyncCount;
        report.monitorWidth = Screen.currentResolution.width;
        report.monitorHeight = Screen.currentResolution.height;
        int initialWidth = Screen.width, initialHeight = Screen.height;
        var initialMode = Screen.fullScreenMode;
        RenderPipelineManager.endCameraRendering += OnCameraRendered;
        if (walk)
        {
            bool fourK = Array.IndexOf(Environment.GetCommandLineArgs(),"--mqbs-benchmark-4k") >= 0;
            yield return Measure(fourK ? 3840 : initialWidth, fourK ? 2160 : initialHeight);
        }
        else
        {
            yield return Measure(1920,1080);
            if (report.runs.Count == 1) yield return Measure(3840,2160);
        }
        RenderPipelineManager.endCameraRendering -= OnCameraRendered;
        bool succeeded = report.runs.Count == (walk ? 1 : 2);
        Screen.SetResolution(initialWidth,initialHeight,initialMode);
        if (succeeded) Save("Complete");
        yield return null;
        Application.Quit(succeeded ? 0 : 1);
    }

    void PrepareWalk(Transform[] views)
    {
        var approach = views[0];
        var bank = views[1];
        var jetty = views[2];
        var bankTurn = Vector3.Lerp(bank.position, jetty.position, .65f) + Vector3.forward * 1.8f;
        routePositions = new[] { approach.position, bank.position, bankTurn, jetty.position, approach.position };
        routeRotations = new[] { approach.rotation, bank.rotation, Quaternion.Slerp(bank.rotation,jetty.rotation,.65f),
            jetty.rotation, approach.rotation };
        segmentLengths = new float[routePositions.Length - 1];
        for (int i = 0; i < segmentLengths.Length; i++)
        {
            segmentLengths[i] = Vector3.Distance(routePositions[i], routePositions[i + 1]);
            report.routeLengthMeters += segmentLengths[i];
        }
        report.view = "Walk: approach, bank, jetty, approach";
    }

    void MoveAlongWalk(double seconds)
    {
        float distance = Mathf.Repeat((float)seconds / LapSeconds, 1f) * report.routeLengthMeters;
        for (int i = 0; i < segmentLengths.Length; i++)
        {
            if (distance <= segmentLengths[i] || i == segmentLengths.Length - 1)
            {
                float t = distance / Mathf.Max(segmentLengths[i], .001f);
                view.transform.SetPositionAndRotation(Vector3.Lerp(routePositions[i],routePositions[i+1],t),
                    Quaternion.Slerp(routeRotations[i],routeRotations[i+1],Mathf.SmoothStep(0,1,t)));
                return;
            }
            distance -= segmentLengths[i];
        }
    }

    void OnCameraRendered(ScriptableRenderContext context, Camera camera)
    {
        if (camera == view) lastRenderedFrame = Time.frameCount;
    }

    void OnGUI()
    {
        if (offscreen && Event.current.type == EventType.Repaint)
            GUI.DrawTexture(new Rect(0,0,Screen.width,Screen.height),offscreen,ScaleMode.ScaleToFit,false);
    }

    IEnumerator Measure(int width, int height)
    {
        Save($"Preparing {width}x{height}");
        Screen.SetResolution(width,height,FullScreenMode.FullScreenWindow);
        for (int i = 0; i < 12; i++) yield return null;
        if (view.pixelWidth != width || view.pixelHeight != height)
        {
            offscreen = new RenderTexture(width,height,24,RenderTextureFormat.ARGB32)
                {name = "Native resolution benchmark target", useDynamicScale = false};
            if (!offscreen.Create())
            {
                Save($"Failed: could not allocate {width}x{height} target");
                yield break;
            }
            view.targetTexture = offscreen;
        }
        var run = new Run {
            width = width, height = height, screenWidth = Screen.width, screenHeight = Screen.height,
            presentation = offscreen ? "Camera RenderTexture displayed in player window" : "Player backbuffer"
        };
        Save($"Warming up {width}x{height} ({run.presentation})");
        int warm = 0, seen = lastRenderedFrame;
        double start = Time.realtimeSinceStartupAsDouble;
        while (warm < 45 || Time.realtimeSinceStartupAsDouble - start < (walk ? LapSeconds : 8))
        {
            if (walk) MoveAlongWalk(Time.realtimeSinceStartupAsDouble - start);
            yield return null;
            if (seen != lastRenderedFrame) { warm++; seen = lastRenderedFrame; }
            if (Time.realtimeSinceStartupAsDouble - start > 180)
            {
                Save("Failed: camera warm-up timed out");
                ReleaseTarget();
                yield break;
            }
        }
        Save($"Sampling {width}x{height}");
        var frameMs = new List<double>(256);
        start = Time.realtimeSinceStartupAsDouble;
        double previous = start;
        while (walk ? previous - start < 2 * LapSeconds : frameMs.Count < 120 || previous - start < 12)
        {
            if (walk) MoveAlongWalk(Time.realtimeSinceStartupAsDouble - start);
            yield return null;
            double now = Time.realtimeSinceStartupAsDouble;
            if (now - start > 240)
            {
                Save("Failed: measurement timed out");
                ReleaseTarget();
                yield break;
            }
            if (seen == lastRenderedFrame) continue;
            seen = lastRenderedFrame;
            frameMs.Add((now - previous) * 1000);
            previous = now;
        }
        run.scaledWidth = view.scaledPixelWidth;
        run.scaledHeight = view.scaledPixelHeight;
        if ((!walk || !report.dynamicResolution) && (run.scaledWidth != width || run.scaledHeight != height))
        {
            Save($"Failed: requested {width}x{height} but camera rendered {run.scaledWidth}x{run.scaledHeight}");
            ReleaseTarget();
            yield break;
        }
        frameMs.Sort();
        run.frames = frameMs.Count;
        run.elapsedSeconds = previous - start;
        run.meanFPS = run.frames / run.elapsedSeconds;
        run.medianFrameMs = frameMs[(run.frames-1)/2];
        run.p95FrameMs = frameMs[(int)Math.Ceiling(run.frames*.95)-1];
        run.p99FrameMs = frameMs[(int)Math.Ceiling(run.frames*.99)-1];
        report.runs.Add(run);
        Save($"Finished {width}x{height}: {run.meanFPS:F2} FPS");
        ReleaseTarget();
    }

    void ReleaseTarget()
    {
        if (!offscreen) return;
        view.targetTexture = null;
        offscreen.Release();
        Destroy(offscreen);
        offscreen = null;
    }

    void Save(string status)
    {
        report.status = status;
        Directory.CreateDirectory(Path.GetDirectoryName(output));
        string pending = output + ".tmp";
        File.WriteAllText(pending,JsonUtility.ToJson(report,true));
        if (File.Exists(output)) File.Replace(pending,output,null);
        else File.Move(pending,output);
        Debug.Log("[BenSong benchmark] " + status);
    }
}
