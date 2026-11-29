using GLTFast;
using GLTFast.Addons;
using UnityEditor;
using UnityEngine;

// Embedded glTF images bypass Unity's TextureImporter. Encode the large house
// and banana maps while they still belong to the import, preserving references,
// color space and authored mip levels in every material that shares them.
internal sealed class BenSongEmbeddedTextures : AssetPostprocessor
{
    const string Art = "Assets/MuaQuaBenSong/Art/";
    static bool registered;
    static bool compressNext;

    void OnPreprocessAsset()
    {
        compressNext = assetPath is Art + "Architecture/Nha_La_Tinh_Xao.glb"
            or Art + "Vegetation/Chuoi_Tripo_LOD.glb";
        if (!compressNext) return;
        compressNext = context.selectedBuildTarget is BuildTarget.StandaloneWindows or BuildTarget.StandaloneWindows64;
        if (!compressNext) return;
        context.DependsOnSourceAsset("Assets/MuaQuaBenSong/Editor/BenSongEmbeddedTextures.cs");
        if (registered) return;
        ImportAddonRegistry.RegisterImportAddon(new DesktopTextures());
        registered = true;
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    static void ResetRegistryFlag() => registered = false;

    sealed class DesktopTextures : ImportAddon
    {
        public override void CreateImportInstance(GltfImportBase import)
        {
            if (!compressNext) return;
            compressNext = false;
            new TexturePass().Inject(import);
        }
    }

    sealed class TexturePass : ImportAddonInstance
    {
        GltfImportBase source;

        public override bool SupportsGltfExtension(string extensionName) => false;
        public override void Inject(GltfImportBase import)
        {
            source = import;
            import.AddImportAddonInstance(this);
        }

        public override void Inject(IInstantiator instantiator)
        {
            if (source == null) return;
            for (int i = 0; i < source.TextureCount; i++)
            {
                var texture = source.GetTexture(i);
                if (!texture || texture.width != 4096 || texture.height != 4096
                    || texture.format is not (TextureFormat.RGB24 or TextureFormat.ARGB32 or TextureFormat.RGBA32))
                    continue;
                EditorUtility.CompressTexture(texture, TextureFormat.BC7, TextureCompressionQuality.Best);
            }
            source = null;
        }

        public override void Dispose() => source = null;
    }
}
