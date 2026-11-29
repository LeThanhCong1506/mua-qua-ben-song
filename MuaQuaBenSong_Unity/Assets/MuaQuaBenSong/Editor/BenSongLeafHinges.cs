using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Text;
using GLTFast;
using GLTFast.Addons;
using UnityEditor;
using UnityEngine;

// Write the attachment into the imported native mesh, before glTFast serializes it.
// Every instance and render pass then shares that mesh, including distant scene-only LODs.
internal sealed class BenSongLeafHinges : AssetPostprocessor
{
    internal const string Art = "Assets/MuaQuaBenSong/Art/Vegetation/";
    const string Table = "Assets/MuaQuaBenSong/Editor/CanopyLeafHinges.bytes";
    const string Baker = "Assets/MuaQuaBenSong/Editor/BenSongLeafHinges.cs";
    static readonly string[] Species = { "ban_chua", "banana_clump", "bamboo_clump", "coconut_palm", "Chuoi_Tripo" };
    static string nextImport;
    static bool detailedSprays;
    static bool registered;
    static DateTime tableTime;
    static Dictionary<string, Dictionary<Vector3Int, Vector4>> records;

    static string SpeciesAt(string path)
    {
        if (!path.StartsWith(Art, StringComparison.Ordinal) || !path.EndsWith(".glb", StringComparison.Ordinal)) return null;
        string name = Path.GetFileNameWithoutExtension(path);
        foreach (string species in Species)
            if (name == species || name.StartsWith(species + "_LOD", StringComparison.Ordinal))
                return species == "Chuoi_Tripo" ? "Chuoi_Tripo_LOD" : species;
        return null;
    }

    void OnPreprocessAsset()
    {
        nextImport = SpeciesAt(assetPath);
        if (nextImport == null) return;
        context.DependsOnSourceAsset(Table);
        context.DependsOnSourceAsset(Baker);
        // Bần shares a separate, tip-refined submesh asset only between its two close detail tiers.
        detailedSprays = assetPath == Art + "bamboo_clump.glb";
        if (detailedSprays)
        {
            context.DependsOnSourceAsset(BenSongPaintedLeafSprays.RecipePath);
            context.DependsOnSourceAsset(BenSongPaintedLeafSprays.SourcePath);
        }
        if (registered) return;
        ImportAddonRegistry.RegisterImportAddon(new CanopyAddon());
        registered = true;
    }

    // glTFast clears its static registry on Play, including when domain reload is disabled.
    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    static void ResetRegistryFlag() => registered = false;

    sealed class CanopyAddon : ImportAddon
    {
        public override void CreateImportInstance(GltfImportBase import)
        {
            if (nextImport == null) return;
            var instance = new CanopyImport(nextImport, detailedSprays);
            nextImport = null;
            instance.Inject(import);
        }
    }

    sealed class CanopyImport : ImportAddonInstance
    {
        readonly string species;
        readonly bool detailed;
        readonly HashSet<Mesh> processed = new();
        GltfImportBase source;
        public CanopyImport(string species, bool detailed) { this.species = species; this.detailed = detailed; }
        public override bool SupportsGltfExtension(string extensionName) => false;
        public override void Inject(GltfImportBase import)
        {
            source = import;
            import.AddImportAddonInstance(this);
        }
        public override void Inject(IInstantiator instantiator)
        {
            if (instantiator is GameObjectInstantiator gameObjects) gameObjects.MeshAdded += OnMesh;
        }
        public override void Dispose() { source = null; }

        void OnMesh(GameObject gameObject, uint node, string name, MeshResult result,
            uint[] joints, uint? rootJoint, float[] morphWeights, int meshIndex)
        {
            var leafSlots = new List<int>();
            for (int slot = 0; slot < result.materialIndices.Length; slot++)
            {
                int index = result.materialIndices[slot];
                if (index >= 0 && IsLeafMaterial(source.GetSourceMaterial(index)?.name)) leafSlots.Add(slot);
            }
            if (leafSlots.Count == 0 || !processed.Add(result.mesh)) return;
            Apply(result.mesh, species, leafSlots);
            if (detailed) BenSongPaintedLeafSprays.Refine(result.mesh, species, leafSlots);
        }
    }

    static bool IsLeafMaterial(string name) => name == "Bần · twigs and broad foliage" || name == "bamboo_spray"
        || name == "banana_blade" || name == "palm_pinna" || name == "dry_pinna"
        || name == "tripo_material_b69ba0e1-8393-4b50-aef5-affc89c84a39";

    static Vector3Int Key(Vector3 p) => Vector3Int.RoundToInt(p * 100000f);

    static Dictionary<Vector3Int, Vector4> ForSpecies(string species)
    {
        var stamp = File.GetLastWriteTimeUtc(Table);
        if (records != null && stamp == tableTime) return records[species];
        using var file = File.OpenRead(Table);
        using var zip = new GZipStream(file, CompressionMode.Decompress);
        using var reader = new BinaryReader(zip);
        if (reader.ReadUInt32() != 0x4641454c || reader.ReadInt32() != 1)
            throw new InvalidDataException("Unknown canopy attachment table format.");
        var loaded = new Dictionary<string, Dictionary<Vector3Int, Vector4>>();
        int count = reader.ReadInt32();
        for (int i = 0; i < count; i++)
        {
            string name = Encoding.ASCII.GetString(reader.ReadBytes(reader.ReadByte()));
            int vertices = reader.ReadInt32();
            var table = new Dictionary<Vector3Int, Vector4>(vertices);
            for (int j = 0; j < vertices; j++)
            {
                var key = Key(new Vector3(reader.ReadSingle(), reader.ReadSingle(), reader.ReadSingle()));
                table[key] = new Vector4(reader.ReadSingle(), reader.ReadSingle(), reader.ReadSingle(), reader.ReadSingle());
            }
            loaded.Add(name, table);
        }
        records = loaded;
        tableTime = stamp;
        return records[species];
    }

    public static void Apply(Mesh mesh, string species, List<int> leafSlots)
    {
        var table = ForSpecies(species);
        var positions = mesh.vertices;
        var data = new Vector4[positions.Length];
        foreach (int slot in leafSlots)
        foreach (int vertex in mesh.GetIndices(slot))
        {
            Vector3 p = positions[vertex];
            // The Tripo corm is sculpted after glTF import. Its roots and pseudostems are rigid.
            if (species == "Chuoi_Tripo_LOD" && p.y < .16f) continue;
            if (!table.TryGetValue(Key(p), out data[vertex]))
                throw new InvalidDataException($"Missing leaf attachment for {species} at {p:F5}. Rebuild with Tools/bake_leaf_hinges.py.");
        }
        mesh.SetUVs(2, data);
        // Expand from the rest geometry, including the existing basal sheaths. A
        // hanging blade can turn out past its original renderer bounds in a gust.
        var bounds = new Bounds(positions[0], Vector3.zero);
        for (int i = 0; i < positions.Length; i++)
        {
            var p = positions[i];
            var hinge = data[i];
            float weight = Mathf.Clamp01(hinge.w - 2f);
            float reach = weight * Vector3.Distance(p, (Vector3)hinge);
            Vector3 travel = Vector3.one * (.85f * reach);
            bounds.Encapsulate(p - travel);
            bounds.Encapsulate(p + travel);
        }
        mesh.bounds = bounds;
    }
}
