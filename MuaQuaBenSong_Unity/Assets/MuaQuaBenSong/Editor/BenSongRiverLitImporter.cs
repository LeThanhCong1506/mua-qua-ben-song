using System;
using System.IO;
using UnityEditor;
using UnityEditor.AssetImporters;
using PackageInfo = UnityEditor.PackageManager.PackageInfo;

// Build the river from this project's installed HDRP Lit so its material layout,
// light loop and reflection passes track the package used by the rest of the scene.
[ScriptedImporter(1, "riverlit")]
public sealed class BenSongRiverLitImporter : ScriptedImporter
{
    const string Package = "com.unity.render-pipelines.high-definition";
    const string LitPath = "Runtime/Material/Lit/Lit.shader";
    const string Forward = "#include \"Packages/" + Package + "/Runtime/RenderPipeline/ShaderPass/ShaderPassForward.hlsl\"";

    public override void OnImportAsset(AssetImportContext context)
    {
        string template = "Packages/" + Package + "/" + LitPath;
        context.DependsOnSourceAsset(template);
        var package = PackageInfo.FindForAssetPath(template);
        if (package == null) throw new FileNotFoundException("HDRP Lit is required for the river.", template);
        var source = File.ReadAllText(Path.Combine(package.resolvedPath, LitPath));
        const string declaration = "Shader \"HDRP/Lit\"";
        if (!source.Contains(declaration) || !source.Contains(Forward))
            throw new InvalidDataException("HDRP Lit's forward pass has changed. Check the river surface integration.");

        string riverSurface = File.ReadAllText(context.assetPath);
        source = source.Replace(declaration, "Shader \"MuaQuaBenSong/River Lit\"")
                       .Replace(Forward, riverSurface + Environment.NewLine + Forward);
        var shader = ShaderUtil.CreateShaderAsset(context, source, false);
        context.AddObjectToAsset("MainAsset", shader);
        context.SetMainObject(shader);
    }
}
