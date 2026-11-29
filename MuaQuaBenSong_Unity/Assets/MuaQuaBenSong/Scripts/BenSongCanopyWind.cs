using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

// All vegetation instances share the wind from the active HDRP weather volume.
// The main camera also supplies the wind to shadows and reflection cameras.
internal static class BenSongCanopyWind
{
    const float ReferenceSpeedKmh = 20f;
    const float MinimumStrength = .10f;
    static readonly int Wind = Shader.PropertyToID("_BenSongCanopyWind");
    static readonly int PreviousWind = Shader.PropertyToID("_BenSongPreviousCanopyWind");
    static Vector4 current;
    static int lastFrame = -1;

#if UNITY_EDITOR
    [UnityEditor.InitializeOnLoadMethod]
#endif
    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
    static void Register()
    {
        lastFrame = -1;
        RenderPipelineManager.beginCameraRendering -= Publish;
        RenderPipelineManager.beginCameraRendering += Publish;
    }

    static void Publish(ScriptableRenderContext context, Camera camera)
    {
        if (Application.isPlaying ? !camera.CompareTag("MainCamera") : camera.cameraType != CameraType.SceneView)
            return;
        var environment = HDCamera.GetOrCreate(camera).volumeStack.GetComponent<VisualEnvironment>();
        float speed = environment.windSpeed.value;
        float direction = Mathf.Deg2Rad * environment.windOrientation.value + (speed < 0f ? Mathf.PI : 0f);
        float relative = Mathf.Max(MinimumStrength, Mathf.Abs(speed) / ReferenceSpeedKmh);
        // Preserve the authored motion at 20 km/h and progressively stiffen
        // branches above that load rather than letting an extreme wind fold them.
        float strength = relative <= 1f ? relative : 2f - 1f / relative;
        var next = new Vector4(Mathf.Cos(direction), Mathf.Sin(direction), strength, 1f);
        if (lastFrame != Time.frameCount)
        {
            Shader.SetGlobalVector(PreviousWind, lastFrame < 0 ? next : current);
            lastFrame = Time.frameCount;
        }
        current = next;
        Shader.SetGlobalVector(Wind, next);
    }
}
