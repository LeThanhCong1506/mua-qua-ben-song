using System;
using System.Collections.Generic;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

// Bake windblown pockets of fallen leaves against the actual bank under each bần.
public static class BenSongRootLitter
{
    const string Tree = "Assets/MuaQuaBenSong/Prefabs/Vegetation/ban_chua.prefab";
    const string Leaves = "Assets/MuaQuaBenSong/Art/Props/La_rung_muc.glb";
    const string Bed = "Assets/MuaQuaBenSong/Prefabs/Vegetation/LaMucDuoiGocBan.prefab";

    public static void Apply(Scene scene)
    {
        var vegetation = scene.GetRootGameObjects().Single(o => o.name == "Cây, cỏ và ruộng lúa").transform;
        var trees = vegetation.GetComponentsInChildren<LODGroup>()
            .Where(g => PrefabUtility.GetPrefabAssetPathOfNearestInstanceRoot(g.gameObject) == Tree)
            .Select(g => g.transform).OrderBy(t => t.position.x).ThenBy(t => t.position.z).ToArray();
        if (trees.Length == 0) throw new InvalidOperationException("No planted bần trees in the riverside scene.");
        var leafModel = AssetDatabase.LoadAssetAtPath<GameObject>(Leaves);
        var leafFilter = leafModel.GetComponentsInChildren<MeshFilter>().Single();
        var leafBounds = leafFilter.sharedMesh.bounds;
        var material = leafFilter.GetComponent<MeshRenderer>().sharedMaterial;
        var existing = vegetation.Find("Lá mục dưới gốc bần");
        var bed = new GameObject("Lá mục dưới gốc bần");
        SceneManager.MoveGameObjectToScene(bed, scene);
        try
        {
            using var land = new BenSongGroundSampler(scene);
            var occupied = new List<Vector2>();
            foreach (var tree in trees)
            {
                var center = tree.position;
                int x = Mathf.RoundToInt(center.x * 100), z = Mathf.RoundToInt(center.z * 100);
                var random = new System.Random(unchecked(x * 73856093 ^ z * 19349663));
                float Range(float min, float max) => Mathf.Lerp(min, max, (float)random.NextDouble());
                var pockets = new GameObject($"Lá {x}, {z}");
                pockets.transform.SetParent(bed.transform, false);
                pockets.transform.position = center;
                float width = Mathf.Max(tree.lossyScale.x, tree.lossyScale.z);
                float drift = Range(-Mathf.PI, Mathf.PI);
                int count = random.Next(2, 5);
                var renderers = new List<Renderer>(count);
                for (int attempt = 0; attempt < 14 && renderers.Count < count; attempt++)
                {
                    float bearing = drift + Range(-1.5f, 1.5f) + (attempt % 4 == 3 ? Mathf.PI : 0f);
                    var direction = new Vector2(Mathf.Cos(bearing), Mathf.Sin(bearing));
                    var point = new Vector2(center.x, center.z) + direction * width * Range(.55f, 1.37f);
                    if (occupied.Any(p => (p - point).sqrMagnitude < .15f) ||
                        !land.TryGround(point.x, point.y, out var soil, out var normal) || soil.y < .07f) continue;
                    float size = Range(.64f, 1.03f);
                    var rotation = Quaternion.FromToRotation(Vector3.up, normal) * Quaternion.Euler(0, Range(0, 360f), 0);
                    // Reject a tuft spanning a sharp lip that would suspend its leaves above the mud.
                    bool Fits(float dx, float dz)
                    {
                        var edge = soil + rotation * new Vector3(size * dx, 0, size * dz);
                        return land.TryGround(edge.x, edge.z, out var hit) && Mathf.Abs(hit.y - edge.y) < .035f;
                    }
                    if (!Fits(leafBounds.min.x, leafBounds.min.z) || !Fits(leafBounds.max.x, leafBounds.min.z) ||
                        !Fits(leafBounds.min.x, leafBounds.max.z) || !Fits(leafBounds.max.x, leafBounds.max.z)) continue;
                    var patch = new GameObject("Lá " + renderers.Count);
                    patch.transform.SetParent(pockets.transform, false);
                    patch.transform.SetPositionAndRotation(soil, rotation);
                    patch.transform.localScale = new Vector3(size, size, size * Range(.82f, 1.12f));
                    patch.AddComponent<MeshFilter>().sharedMesh = leafFilter.sharedMesh;
                    var renderer = patch.AddComponent<MeshRenderer>();
                    renderer.sharedMaterial = material;
                    renderer.shadowCastingMode = ShadowCastingMode.Off;
                    renderers.Add(renderer);
                    occupied.Add(point);
                }
                if (renderers.Count == 0) { Object.DestroyImmediate(pockets); continue; }
                var lod = pockets.AddComponent<LODGroup>();
                lod.SetLODs(new[] { new LOD(.08f, renderers.ToArray()) });
                lod.RecalculateBounds();
            }
            if (occupied.Count == 0) throw new InvalidOperationException("No grounded leaf pockets to bake.");
            var prefab = PrefabUtility.SaveAsPrefabAsset(bed, Bed);
            if (!prefab) throw new InvalidOperationException("Could not save riverside root litter.");
            if (!existing)
            {
                var instance = (GameObject)PrefabUtility.InstantiatePrefab(prefab, vegetation);
                instance.name = "Lá mục dưới gốc bần";
                PrefabUtility.RecordPrefabInstancePropertyModifications(instance);
            }
        }
        finally { Object.DestroyImmediate(bed); }
    }
}
