using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using UnityEngine;
using UnityEngine.Rendering;

// Refine only the two near photographic sprays, at import. New vertices stay
// on their original triangles; the material, cutout and card UVs are shared.
internal static class BenSongPaintedLeafSprays
{
    internal const string RecipePath = "Assets/MuaQuaBenSong/Editor/PaintedLeafSprays.bytes";
    internal const string SourcePath = "Assets/MuaQuaBenSong/Editor/BenSongPaintedLeafSprays.cs";
    static Dictionary<string, Dictionary<int, Recipe>> recipes;
    static DateTime loadedAt;

    struct Control
    {
        public Vector2 bary, offset;
        public float phase;
    }

    sealed class Recipe
    {
        public Control[] controls;
        public byte[] triangles;
    }

    static Dictionary<int, Recipe> ForSpecies(string species)
    {
        var stamp = File.GetLastWriteTimeUtc(RecipePath);
        if (recipes != null && stamp == loadedAt) return recipes[species];
        using var reader = new BinaryReader(File.OpenRead(RecipePath));
        if (reader.ReadUInt32() != 0x59525053 || reader.ReadInt32() != 1)
            throw new InvalidDataException("Unknown painted leaf subdivision format.");
        var tables = new Dictionary<string, Dictionary<int, Recipe>>();
        int speciesCount = reader.ReadInt32();
        for (int i = 0; i < speciesCount; i++)
        {
            string name = Encoding.ASCII.GetString(reader.ReadBytes(reader.ReadByte()));
            var table = new Dictionary<int, Recipe>();
            int count = reader.ReadUInt16();
            for (int j = 0; j < count; j++)
            {
                int key = reader.ReadInt32();
                var controls = new Control[reader.ReadByte()];
                int indices = 3 * reader.ReadByte();
                for (int k = 0; k < controls.Length; k++)
                    controls[k] = new Control {
                        bary = new Vector2(reader.ReadSingle(), reader.ReadSingle()),
                        offset = new Vector2(reader.ReadSingle(), reader.ReadSingle()),
                        phase = reader.ReadSingle()
                    };
                table.Add(key, new Recipe { controls = controls, triangles = reader.ReadBytes(indices) });
            }
            tables.Add(name, table);
        }
        recipes = tables;
        loadedAt = stamp;
        return tables[species];
    }

    // glTFast has flipped V for Unity; recover the original atlas-grid index.
    static int Corner(Vector2 uv) => Mathf.RoundToInt(12f * uv.x) + 13 * Mathf.RoundToInt(12f * (1f - uv.y));

    static void Order(ref int a, ref int b, List<Vector2> uv, ref bool reversed)
    {
        if (Corner(uv[a]) <= Corner(uv[b])) return;
        (a, b) = (b, a);
        reversed = !reversed;
    }

    internal static void Refine(Mesh mesh, string species, List<int> leafSlots)
    {
        // A shared mesh may be reported for more than one glTF node.
        if (mesh.HasVertexAttribute(VertexAttribute.TexCoord3)) return;
        var table = ForSpecies(species);
        var bounds = mesh.bounds;
        int original = mesh.vertexCount;
        var positions = new List<Vector3>(mesh.vertices);
        var normals = new List<Vector3>(mesh.normals);
        var tangents = new List<Vector4>(mesh.tangents);
        var colors = new List<Color>(mesh.colors);
        bool packedColor = colors.Count != 0 && mesh.GetVertexAttributeFormat(VertexAttribute.Color) == VertexAttributeFormat.UNorm8;
        var uv = new List<Vector2>(mesh.uv);
        var parents = new List<Vector4>(original);
        mesh.GetUVs(2, parents);
        var micro = new List<Vector4>(new Vector4[original]);
        var indices = new int[mesh.subMeshCount][];
        for (int slot = 0; slot < indices.Length; slot++) indices[slot] = mesh.GetIndices(slot);

        foreach (int slot in leafSlots)
        {
            int[] source = indices[slot];
            var result = new List<int>(source.Length * 3);
            for (int i = 0; i < source.Length; i += 3)
            {
                int a = source[i], b = source[i + 1], c = source[i + 2];
                bool reversed = false;
                Order(ref a, ref b, uv, ref reversed);
                Order(ref b, ref c, uv, ref reversed);
                Order(ref a, ref b, uv, ref reversed);
                int code = Corner(uv[a]) | Corner(uv[b]) << 8 | Corner(uv[c]) << 16;
                if (!table.TryGetValue(code, out var recipe))
                {
                    result.Add(source[i]); result.Add(source[i + 1]); result.Add(source[i + 2]);
                    continue;
                }

                int first = positions.Count;
                var ab = positions[b] - positions[a];
                var ac = positions[c] - positions[a];
                foreach (var control in recipe.controls)
                {
                    float y = control.bary.x, z = control.bary.y, x = 1f - y - z;
                    positions.Add(positions[a] + y * ab + z * ac);
                    Vector3 normal = x * normals[a] + y * normals[b] + z * normals[c];
                    normals.Add(normal);
                    uv.Add(x * uv[a] + y * uv[b] + z * uv[c]);
                    parents.Add(x * parents[a] + y * parents[b] + z * parents[c]);
                    if (tangents.Count != 0) tangents.Add(x * tangents[a] + y * tangents[b] + z * tangents[c]);
                    if (colors.Count != 0) colors.Add(x * colors[a] + y * colors[b] + z * colors[c]);
                    var shift = control.offset.x * ab + control.offset.y * ac;
                    shift += .35f * shift.magnitude * normal.normalized;
                    // Missing TEXCOORD3 can read as (0,0,0,1) on a shader pass.
                    // Only a painted blade carries the explicit phase marker.
                    float phase = shift.sqrMagnitude > 0f ? 16f + control.phase : 0f;
                    micro.Add(new Vector4(shift.x, shift.y, shift.z, phase));
                }
                int Index(int index) => index == 0 ? a : index == 1 ? b : index == 2 ? c : first + index - 3;
                var triangles = recipe.triangles;
                for (int j = 0; j < triangles.Length; j += 3)
                {
                    result.Add(Index(triangles[j]));
                    result.Add(Index(triangles[j + (reversed ? 2 : 1)]));
                    result.Add(Index(triangles[j + (reversed ? 1 : 2)]));
                }
            }
            indices[slot] = result.ToArray();
        }
        if (positions.Count == original) return;
        if (positions.Count > ushort.MaxValue && mesh.indexFormat != IndexFormat.UInt32)
            mesh.indexFormat = IndexFormat.UInt32;
        mesh.SetVertices(positions);
        mesh.SetNormals(normals);
        if (tangents.Count != 0) mesh.SetTangents(tangents);
        if (colors.Count != 0)
        {
            if (packedColor)
                mesh.SetColors(colors.ConvertAll(color => (Color32)color));
            else
                mesh.SetColors(colors);
        }
        mesh.SetUVs(0, uv);
        mesh.SetUVs(2, parents);
        mesh.SetUVs(3, micro);
        mesh.subMeshCount = indices.Length;
        for (int slot = 0; slot < indices.Length; slot++)
            mesh.SetIndices(indices[slot], MeshTopology.Triangles, slot, false);
        mesh.bounds = bounds;
    }
}
