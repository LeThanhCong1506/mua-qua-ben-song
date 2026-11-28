using System;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

[Serializable, VolumeComponentMenu("Post-processing/Custom/Ben Song Distant Sharpen")]
public sealed class BenSongDistantSharpen : CustomPostProcessVolumeComponent, IPostProcessComponent
{
    [Tooltip("Blend contrast-adaptive sharpening into scenery beyond the player's reach.")]
    public ClampedFloatParameter strength = new ClampedFloatParameter(0f, 0f, 1f);

    const string ShaderName = "Hidden/MuaQuaBenSong/DistantSharpen";
    static readonly int StrengthId = Shader.PropertyToID("_DistantSharpenStrength");
    static readonly int PaperWhiteId = Shader.PropertyToID("_DistantSharpenPaperWhite");
    Material material;
    MaterialPropertyBlock properties;

    public override CustomPostProcessInjectionPoint injectionPoint => CustomPostProcessInjectionPoint.AfterPostProcess;
    public bool IsActive() => material != null && strength.value > 0f;

    public override void Setup()
    {
        var shader = Shader.Find(ShaderName);
        if (!shader)
        {
            Debug.LogError($"Missing distant scenery sharpening shader '{ShaderName}'.");
            return;
        }
        material = CoreUtils.CreateEngineMaterial(shader);
        properties = new MaterialPropertyBlock();
    }

    public override void Render(CommandBuffer cmd, HDCamera camera, RTHandle source, RTHandle destination)
    {
        // HDRP binds this pass's source and depth as global textures. Use native
        // SDR values, or the same paper-white normalization as HDRP CAS on HDR displays.
        float paperWhite = 0f;
        if (camera.camera.cameraType == CameraType.Game && HDROutputSettings.main.active)
        {
            var tonemapping = camera.volumeStack.GetComponent<Tonemapping>();
            if (tonemapping.detectPaperWhite.value)
            {
                paperWhite = HDROutputSettings.main.paperWhiteNits;
                if (paperWhite <= 0f) paperWhite = 300f;
            }
            else paperWhite = Mathf.Max(1f, tonemapping.paperWhite.value);
        }
        properties.SetFloat(StrengthId, strength.value);
        properties.SetFloat(PaperWhiteId, paperWhite);
        HDUtils.DrawFullScreen(cmd, material, destination, properties, 0);
    }

    public override void Cleanup()
    {
        CoreUtils.Destroy(material);
        material = null;
        properties = null;
    }
}
