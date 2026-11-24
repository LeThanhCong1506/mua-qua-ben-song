using System.Reflection;
using UnityEditor;
using UnityEngine;
using UnityEngine.SceneManagement;

[InitializeOnLoad]
public static class BenSongGameView
{
    const string Configured = "MuaQuaBenSong.GameViewResolutionChosen";
    const string Menu = "Mưa Qua Bến Sông/Game View/";

    static BenSongGameView()
    {
        EditorApplication.playModeStateChanged += OnPlayStateChanged;
    }

    static void OnPlayStateChanged(PlayModeStateChange state)
    {
        if (state != PlayModeStateChange.ExitingEditMode || Application.isBatchMode ||
            EditorUserSettings.GetConfigValue(Configured) == "1") return;

        string path = SceneManager.GetActiveScene().path;
        if (path == BenSongScenes.Riverside || path == BenSongScenes.Cast) Select4K();
    }

    [MenuItem(Menu + "4K UHD (3840 × 2160)")]
    public static void Select4K() => Select(3840, 2160, "4K UHD");

    [MenuItem(Menu + "Full HD (1920 × 1080)")]
    public static void SelectFullHD() => Select(1920, 1080, "Full HD");

    static void Select(uint width, uint height, string preset)
    {
        if (PlayModeWindow.GetViewType() != PlayModeWindow.PlayModeViewTypes.GameView)
            PlayModeWindow.SetViewType(PlayModeWindow.PlayModeViewTypes.GameView);

        // Unity's Standalone Game View ships both presets under these names.
        PlayModeWindow.SetCustomRenderingResolution(width, height, preset);
        FitPreview();
        PlayModeWindow.GetRenderingResolution(out uint actualWidth, out uint actualHeight);
        if (actualWidth == width && actualHeight == height)
            EditorUserSettings.SetConfigValue(Configured, "1");
        else
            Debug.LogWarning($"Game View yêu cầu {width} × {height}, Editor hiện báo {actualWidth} × {actualHeight}.");
    }

    static void FitPreview()
    {
        // Unity 6.0 exposes target resolution publicly. Its zoom slider and
        // Gizmos toggle are internal GameView controls for the active window.
        var getWindow = typeof(PlayModeWindow).GetMethod("GetOrCreateWindow",
            BindingFlags.Static | BindingFlags.NonPublic);
        var view = getWindow?.Invoke(null, null) as EditorWindow;
        if (!view) return;
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        var type = view.GetType();
        type.GetProperty("drawGizmos", flags)?.SetValue(view, false);
        if (type.GetProperty("minScale", flags)?.GetValue(view) is float fit && fit > 0)
        {
            type.GetMethod("SnapZoom", flags)?.Invoke(view, new object[] { fit });
            type.GetMethod("EnforceZoomAreaConstraints", flags)?.Invoke(view, null);
        }
        view.Repaint();
    }
}
