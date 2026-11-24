using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

public static class BenSongGroundCover
{
    const string RootName = "Thảm thực vật hai bờ";
    const string Vegetation = "Assets/MuaQuaBenSong/Prefabs/Vegetation";
    const string Brushes = Vegetation + "/GroundCover";
    const float TileSize = 10f;

    sealed class Brush
    {
        public Mesh mesh;
        public Material[] materials;
        public int tufts;
    }

    static float Range(System.Random rng, float min, float max) =>
        Mathf.Lerp(min, max, (float)rng.NextDouble());

    // Imported meshes can discard their CPU copy in a Player. The Editor API
    // can still read the original buffers to build a shared patch for the scene.
    static Mesh ReadableMesh(Mesh source)
    {
        if (source.isReadable) return source;
        using var original = MeshUtility.AcquireReadOnlyMeshData(source);
        var data = original[0];
        var destination = Mesh.AllocateWritableMeshData(1);
        var copy = destination[0];
        copy.SetVertexBufferParams(data.vertexCount, source.GetVertexAttributes());
        for (int i = 0; i < data.vertexBufferCount; i++)
            data.GetVertexData<byte>(i).CopyTo(copy.GetVertexData<byte>(i));
        var indices = data.GetIndexData<byte>();
        int elementSize = data.indexFormat == IndexFormat.UInt16 ? 2 : 4;
        copy.SetIndexBufferParams(indices.Length / elementSize, data.indexFormat);
        indices.CopyTo(copy.GetIndexData<byte>());
        copy.subMeshCount = data.subMeshCount;
        for (int i = 0; i < data.subMeshCount; i++) copy.SetSubMesh(i, data.GetSubMesh(i));
        var result = new Mesh();
        Mesh.ApplyAndDisposeWritableMeshData(destination, result);
        result.bounds = source.bounds;
        return result;
    }

    static Brush MakeBrush(string name, int variant, int tuftCount, float radius, System.Random rng)
    {
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>($"{Vegetation}/{name}.prefab");
        var lods = prefab.GetComponent<LODGroup>().GetLODs();
        var renderers = lods[lods.Length - 1].renderers;
        var materials = renderers.SelectMany(r => r.sharedMaterials).Distinct().ToArray();
        var pieces = materials.ToDictionary(m => m, m => new List<CombineInstance>());
        var originals = renderers.Select(r => r.GetComponent<MeshFilter>().sharedMesh).Distinct();
        var readable = originals.ToDictionary(m => m, ReadableMesh);
        var merged = new List<CombineInstance>();
        try
        {
            for (int i = 0; i < tuftCount; i++)
            {
                float angle = Range(rng, 0, 2 * Mathf.PI);
                float distance = i == 0 ? 0f : radius * Mathf.Sqrt(Range(rng, 0, 1));
                var offset = distance * new Vector3(Mathf.Cos(angle), 0, .74f * Mathf.Sin(angle));
                float width = Range(rng, .68f, 1.20f);
                var pose = Matrix4x4.TRS(offset, Quaternion.Euler(0, Range(rng, 0, 360), 0),
                    new Vector3(width, Range(rng, .64f, 1.13f), width));
                foreach (var renderer in renderers)
                {
                    var mesh = readable[renderer.GetComponent<MeshFilter>().sharedMesh];
                    var local = prefab.transform.worldToLocalMatrix * renderer.localToWorldMatrix;
                    var slots = renderer.sharedMaterials;
                    for (int sub = 0; sub < mesh.subMeshCount; sub++)
                        pieces[slots[sub]].Add(new CombineInstance
                            { mesh = mesh, subMeshIndex = sub, transform = pose * local });
                }
            }
            foreach (var material in materials)
            {
                var mesh = new Mesh();
                mesh.CombineMeshes(pieces[material].ToArray(), true, true);
                merged.Add(new CombineInstance { mesh = mesh, transform = Matrix4x4.identity });
            }
            var patch = new Mesh { name = $"{name}_{variant}" };
            patch.CombineMeshes(merged.ToArray(), false, false);
            if (patch.vertexCount == 0) throw new InvalidDataException("Empty ground-cover mesh " + patch.name);
            string path = $"{Brushes}/{patch.name}.asset";
            var existing = AssetDatabase.LoadAssetAtPath<Mesh>(path);
            if (existing)
            {
                EditorUtility.CopySerialized(patch, existing);
                EditorUtility.SetDirty(existing);
                AssetDatabase.SaveAssetIfDirty(existing);
                Object.DestroyImmediate(patch);
                patch = existing;
            }
            else AssetDatabase.CreateAsset(patch, path);
            return new Brush { mesh = patch, materials = materials, tufts = tuftCount };
        }
        finally
        {
            foreach (var item in readable) if (item.Key != item.Value) Object.DestroyImmediate(item.Value);
            foreach (var item in merged) Object.DestroyImmediate(item.mesh);
        }
    }

    // The source terrain's east/west axis is mirrored on import from glTF.
    static bool IsClearance(float x, float z)
    {
        if (x > -.80f && x < 8.8f && z > -6.9f && z < 1.2f) return true;
        if (x > -4.7f && x < .30f && z > 6.0f && z < 12.4f) return true;
        if (Mathf.Abs(x + 9.6f) < 1.9f && Mathf.Abs(z - 3.1f) < 2.35f) return true;
        if (Mathf.Abs(x) > 32f) return false;
        float sourceX = -x;
        float track = 2.47f + .67f * Mathf.Sin(sourceX * .30f + 1.12f) +
                      .26f * Mathf.Sin(sourceX * .58f - .2f);
        if (Mathf.Abs(z - track) < 1.70f) return true;
        float dock = 1.7f + .47f * Mathf.Sin(Mathf.Clamp(z - 2.6f, 0, 5f) * .72f);
        if (Mathf.Abs(sourceX - dock) < 1.65f && z > 2f && z < 9.3f) return true;
        return Mathf.Abs(x - 3.55f) < 1.6f && z > -.3f && z < 3.9f;
    }

    public static void Apply(Scene scene)
    {
        if (!AssetDatabase.IsValidFolder(Brushes)) AssetDatabase.CreateFolder(Vegetation, "GroundCover");
        var brushRng = new System.Random(6181);
        var grass = new[] { MakeBrush("grass_tuft", 0, 10, .83f, brushRng),
                            MakeBrush("grass_tuft", 1, 14, .99f, brushRng) };
        var sedge = MakeBrush("riparian_sedge", 0, 8, .62f, brushRng);
        var margin = MakeBrush("co_bo_thap", 0, 6, .56f, brushRng);
        var previous = scene.GetRootGameObjects().SingleOrDefault(o => o.name == RootName);
        var root = new GameObject(RootName);
        SceneManager.MoveGameObjectToScene(root, scene);
        try
        {
            using var surface = new BenSongGroundSampler(scene);
            var rng = new System.Random(37691);
            var tiles = new Dictionary<Vector2Int, Transform>();
            int clumps = 0, patches = 0;
            var extent = new Bounds();
            void Plant(float x, float z, bool shore)
            {
                if (IsClearance(x, z) || !surface.TryGround(x, z, out var point, out var normal)) return;
                if (point.y < .16f || normal.y < .88f) return;
                // Flooded paddy beds retain their existing human-planted rows.
                if (z < -.7f && Mathf.Abs(x) < 30f && point.y < .62f) return;
                bool wet = point.y < .73f;
                float noise = Mathf.PerlinNoise(x * .129f + 92f, z * .186f + 71f);
                if (!shore && Range(rng, 0, 1) > Mathf.Lerp(.18f, .91f, Mathf.SmoothStep(0, 1, noise))) return;
                Brush brush;
                if (wet && rng.NextDouble() < .77) brush = sedge;
                else if (Mathf.Abs(x) < 24f && Mathf.Abs(z) < 20f && rng.NextDouble() < .25) brush = margin;
                else brush = grass[rng.Next(grass.Length)];
                float size = Range(rng, .65f, 1.12f);
                // The reed roots and grass islands follow a local ground plane.
                // A shorter patch on a bank keeps its outside clumps from floating.
                if (normal.y < .96f) size *= .70f;
                float yaw = Range(rng, 0, 360);
                var tileKey = new Vector2Int(Mathf.FloorToInt(x / TileSize), Mathf.FloorToInt(z / TileSize));
                if (!tiles.TryGetValue(tileKey, out var tile))
                {
                    tile = new GameObject($"Ô {tileKey.x}, {tileKey.y}").transform;
                    tile.SetParent(root.transform, false);
                    tile.position = new Vector3((tileKey.x + .5f) * TileSize, 0, (tileKey.y + .5f) * TileSize);
                    tiles.Add(tileKey, tile);
                }
                var patch = new GameObject(brush.mesh.name);
                patch.transform.SetParent(tile, false);
                patch.transform.SetPositionAndRotation(point - new Vector3(0, .025f, 0),
                    Quaternion.FromToRotation(Vector3.up, normal) * Quaternion.Euler(0, yaw, 0));
                patch.transform.localScale = new Vector3(size, size * Range(rng, .70f, 1.03f), size);
                patch.AddComponent<MeshFilter>().sharedMesh = brush.mesh;
                var renderer = patch.AddComponent<MeshRenderer>();
                renderer.sharedMaterials = brush.materials;
                renderer.shadowCastingMode = ShadowCastingMode.Off;
                renderer.motionVectorGenerationMode = MotionVectorGenerationMode.Camera;
                if (patches++ == 0) extent = new Bounds(point, Vector3.zero);
                else extent.Encapsulate(point);
                clumps += brush.tufts;
            }
            for (float x = -81; x < 81;)
            {
                float step = Mathf.Abs(x) > 36f ? 3.15f : 2.20f;
                for (float z = -32; z < 47; z += step)
                    Plant(x + Range(rng, -.43f, .43f) * step, z + Range(rng, -.43f, .43f) * step, false);
                x += step;
            }
            // Broken, low-growing ribbons flank the house path. Wider openings at the
            // porch, bridge and jetty are maintained by the same clearance mask.
            for (float x = -12.3f; x < 13f; x += .78f)
            {
                float track = 2.47f + .67f * Mathf.Sin(-x * .30f + 1.12f) +
                              .26f * Mathf.Sin(-x * .58f - .2f);
                foreach (int side in new[] { -1, 1 })
                {
                    if (rng.NextDouble() < .18) continue;
                    Plant(x + Range(rng, -.16f, .16f), track + side * Range(rng, 1.84f, 2.60f), true);
                }
            }
            // Plant shoreline edges more densely. Sampling the real mesh also follows
            // the bends and shelves of the river outside its central landscaped section.
            for (float x = -76; x <= 76; x += 1.15f)
            {
                bool water = false;
                for (float z = -3; z < 42; z += 1f)
                {
                    if (!surface.TryGround(x, z, out var p)) continue;
                    bool next = p.y < -.28f;
                    if (next != water)
                    {
                        float side = next ? -1f : 1f;
                        Plant(x + Range(rng, -.40f, .40f), z + side * Range(rng, 1.4f, 2.2f), true);
                    }
                    water = next;
                }
            }
            foreach (var tile in tiles.Values)
            {
                var group = tile.gameObject.AddComponent<LODGroup>();
                group.SetLODs(new[] { new LOD(.085f, tile.GetComponentsInChildren<MeshRenderer>()) });
                group.RecalculateBounds();
                group.size = Mathf.Max(group.size, TileSize * .8f);
            }
            if (patches < 1) throw new InvalidDataException("Ground cover did not intersect the river terrain.");
            if (previous) Object.DestroyImmediate(previous);
            Debug.Log($"BENSONG_GROUND_COVER patches={patches} tufts={clumps} tiles={tiles.Count} min={extent.min} max={extent.max}");
        }
        catch
        {
            Object.DestroyImmediate(root);
            throw;
        }
    }
}
