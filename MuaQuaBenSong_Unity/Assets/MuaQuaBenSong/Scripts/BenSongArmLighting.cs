using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

[DisallowMultipleComponent]
public sealed class BenSongArmLighting : MonoBehaviour
{
    const uint ArmLayer = 1u << 6;

    [SerializeField, Range(0f, 1f)] float skyBounce = .9f;

    Camera playerCamera;
    HDCamera hdCamera;
    SkinnedMeshRenderer[] arms;
    uint[] originalMasks;
    Light bounce;

    void OnEnable()
    {
        playerCamera = GetComponentInParent<Camera>();
        var clips = GetComponentInChildren<BenSongViewClips>();
        if (!playerCamera || !clips) return;
        hdCamera = HDCamera.GetOrCreate(playerCamera);
        arms = clips.GetComponentsInChildren<SkinnedMeshRenderer>();
    }

    void LateUpdate()
    {
        var sky = RenderSettings.sun;
        bool active = playerCamera && playerCamera.isActiveAndEnabled && arms != null && arms.Length > 0
            && sky && sky.isActiveAndEnabled && skyBounce > 0f
            && GraphicsSettings.currentRenderPipeline is HDRenderPipelineAsset asset
            && asset.currentPlatformRenderPipelineSettings.supportLightLayers
            && hdCamera.frameSettings.IsEnabled(FrameSettingsField.LightLayers);
        if (!active)
        {
            if (bounce) bounce.enabled = false;
            return;
        }

        if (!bounce) CreateBounce();
        var cameraTransform = playerCamera.transform;
        var skySide = Quaternion.AngleAxis(-75f, Vector3.up) * sky.transform.forward;
        skySide.y = 0f;
        bounce.transform.position = cameraTransform.position + cameraTransform.forward * .37f
            + Vector3.up * .41f - skySide.normalized * .31f;
        bounce.intensity = 82f * skyBounce * Mathf.Clamp01(sky.intensity / 245f);
        bounce.enabled = true;
    }

    void CreateBounce()
    {
        var source = new GameObject("Ánh trời hắt lên tay", typeof(Light), typeof(HDAdditionalLightData));
        source.transform.SetParent(transform, false);
        bounce = source.GetComponent<Light>();
        bounce.enabled = false;
        bounce.type = LightType.Point;
        bounce.lightUnit = LightUnit.Lumen;
        bounce.range = 1.02f;
        bounce.shadows = LightShadows.None;
        bounce.useColorTemperature = true;
        bounce.colorTemperature = 7100f;
        var data = source.GetComponent<HDAdditionalLightData>();
        data.SetLightLayer((UnityEngine.Rendering.HighDefinition.RenderingLayerMask)ArmLayer,
            (UnityEngine.Rendering.HighDefinition.RenderingLayerMask)0);
        data.volumetricDimmer = 0f;

        originalMasks = new uint[arms.Length];
        for (int index = 0; index < arms.Length; index++)
        {
            originalMasks[index] = arms[index].renderingLayerMask;
            arms[index].renderingLayerMask |= ArmLayer;
        }
    }

    void OnDisable()
    {
        if (bounce)
        {
            bounce.enabled = false;
            Destroy(bounce.gameObject);
            bounce = null;
        }
        if (originalMasks != null)
        {
            for (int index = 0; index < arms.Length; index++)
            {
                if (arms[index]) arms[index].renderingLayerMask = originalMasks[index];
            }
            originalMasks = null;
        }
    }
}
