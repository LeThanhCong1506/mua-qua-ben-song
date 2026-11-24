using System;
using System.Collections.Generic;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

public static class BenSongTreeCover
{
    public const string GroupName = "Rặng cây hai bờ";
    const string Folder = "Assets/MuaQuaBenSong/Prefabs/Vegetation/";
    static readonly string[] Species = { "banana_clump", "bamboo_clump", "coconut_palm", "ban_chua" };
    static readonly float[] RootSpacing = { .65f, 1.0f, 1.1f, 2.15f };
    enum Habitat { Garden, River, Grove }

    sealed class Planting
    {
        readonly System.Random random = new(903187);
        readonly BenSongGroundSampler ground;
        readonly GameObject[] prefabs;
        readonly List<(Vector2 center, float radius)> occupied = new();
        public readonly int[] counts = new int[Species.Length];

        public Planting(Transform existing, BenSongGroundSampler ground)
        {
            this.ground = ground;
            prefabs = Species.Select(name => AssetDatabase.LoadAssetAtPath<GameObject>(Folder + name + ".prefab")).ToArray();
            for (int i = 0; i < prefabs.Length; i++)
            {
                if (!prefabs[i]) throw new InvalidOperationException("Missing riverside tree prefab " + Species[i]);
                var group = existing.Find(Species[i]);
                if (!group) continue;
                foreach (var tree in group.GetComponentsInChildren<LODGroup>())
                {
                    var p = tree.transform.position;
                    occupied.Add((new Vector2(p.x, p.z), RootSpacing[i] * tree.transform.lossyScale.x));
                }
            }
        }

        float Range(float low, float high) => Mathf.Lerp(low, high, (float)random.NextDouble());

        static bool ClearOfLandmarks(float x, float z)
        {
            // The central opening includes the house, porch, approach and both jetty views.
            if (x > -7.6f && x < 9.3f && z > -7.2f && z < 11.8f) return false;
            if ((new Vector2(x + 9.6f, z - 3.1f)).sqrMagnitude < 12f) return false;
            if (Mathf.Abs(x) <= 30f)
            {
                // The source heightfield's east coordinate is mirrored on glTF import.
                float path = 2.47f + .67f * Mathf.Sin(-x * .30f + 1.12f) + .26f * Mathf.Sin(-x * .58f - .2f);
                if (Mathf.Abs(z - path) < 2.2f) return false;
            }
            return true;
        }

        int PickSpecies(Habitat habitat)
        {
            float pick = Range(0, 1);
            if (habitat == Habitat.River)
                return pick < .36f ? 3 : pick < .58f ? 1 : pick < .77f ? 2 : 0;
            if (habitat == Habitat.Garden)
                return pick < .52f ? 0 : pick < .75f ? 1 : 2;
            return pick < .35f ? 1 : pick < .62f ? 2 : pick < .84f ? 0 : 3;
        }

        public void Cluster(Transform parent, Vector2 center, Vector2 spread, int wanted, Habitat habitat)
        {
            int added = 0;
            float orientation = Range(-.55f, .55f);
            float cosine = Mathf.Cos(orientation), sine = Mathf.Sin(orientation);
            for (int attempt = 0; attempt < wanted * 9 && added < wanted; attempt++)
            {
                float bearing = Range(0, 2 * Mathf.PI), r = Mathf.Sqrt(Range(0, 1));
                float along = spread.x * r * Mathf.Cos(bearing), across = spread.y * r * Mathf.Sin(bearing);
                float x = center.x + along * cosine - across * sine;
                float z = center.y + along * sine + across * cosine;
                if (!ClearOfLandmarks(x, z) || !ground.TryGround(x, z, out var position, out var normal)
                    || position.y < .61f || normal.y < .76f) continue;

                int species = PickSpecies(habitat);
                bool young = random.Next(5) == 0;
                float height = young ? Range(.58f, .82f) : Range(.89f, 1.42f);
                float width = height * Range(.83f, 1.08f);
                float radius = RootSpacing[species] * width;
                var centerXZ = new Vector2(x, z);
                if (occupied.Exists(other => (other.center - centerXZ).sqrMagnitude <
                    (other.radius + radius) * (other.radius + radius))) continue;

                var tree = (GameObject)PrefabUtility.InstantiatePrefab(prefabs[species], parent);
                tree.transform.SetPositionAndRotation(position - Vector3.up * .025f, Quaternion.Euler(0, Range(0, 360), 0));
                tree.transform.localScale = new Vector3(width, height, width * Range(.94f, 1.06f));
                PrefabUtility.RecordPrefabInstancePropertyModifications(tree.transform);
                var group = tree.GetComponent<LODGroup>();
                var levels = group.GetLODs();
                if (levels.Length == 2)
                {
                    levels[0].screenRelativeTransitionHeight = .38f;
                    levels[1].screenRelativeTransitionHeight = species == 0 ? .035f : .023f;
                    group.SetLODs(levels);
                    PrefabUtility.RecordPrefabInstancePropertyModifications(group);
                }
                if (centerXZ.sqrMagnitude > 38f * 38f)
                    foreach (var renderer in levels[1].renderers)
                    {
                        renderer.shadowCastingMode = ShadowCastingMode.Off;
                        PrefabUtility.RecordPrefabInstancePropertyModifications(renderer);
                    }
                occupied.Add((centerXZ, radius));
                counts[species]++;
                added++;
            }
        }

        bool RiverBed(float x, out float near, out float far)
        {
            // A deep run distinguishes the river channel from flooded rice plots and drains.
            near = float.PositiveInfinity;
            far = float.NegativeInfinity;
            for (float z = -12f; z <= 46f; z += 1.2f)
            {
                if (!ground.TryGround(x, z, out var point) || point.y > -.67f) continue;
                near = Mathf.Min(near, z);
                far = Mathf.Max(far, z);
            }
            return near < far;
        }

        public void AlongRiver(Transform parent, bool farBank)
        {
            for (float x = -104f + Range(0, 5); x < 105f; x += Range(6.4f, 10.5f))
            {
                if (!RiverBed(x, out var near, out var far)) continue;
                float z = farBank ? far + Range(4.8f, 9.2f) : near - Range(4.4f, 8.3f);
                Cluster(parent, new Vector2(x, z), new Vector2(Range(3.3f, 6.2f), Range(2.3f, 4.1f)),
                    random.Next(3, 7), Habitat.River);
            }
        }

        public void BackGrove(Transform parent, bool north)
        {
            for (float x = -98f + Range(0, 8); x < 100f; x += Range(12f, 21f))
            {
                float z = north ? Range(39f, 56f) : Range(-50f, -26f);
                Cluster(parent, new Vector2(x, z), new Vector2(Range(5f, 8.5f), Range(3f, 5.2f)),
                    random.Next(5, 9), Habitat.Grove);
            }
        }
    }

    static Transform Group(string name, Transform parent)
    {
        var child = new GameObject(name).transform;
        child.SetParent(parent, false);
        return child;
    }

    public static void SeatTrunks(Scene scene)
    {
        var plants = scene.GetRootGameObjects().Single(o => o.name == "Cây, cỏ và ruộng lúa");
        using var ground = new BenSongGroundSampler(scene);
        foreach (var lod in plants.GetComponentsInChildren<LODGroup>())
        {
            var source = PrefabUtility.GetPrefabAssetPathOfNearestInstanceRoot(lod.gameObject);
            if (source != Folder + "coconut_palm.prefab" && source != Folder + "bamboo_clump.prefab" &&
                source != Folder + "banana_clump.prefab") continue;
            // These three meshes are authored with the stem collar at local y=0.
            // Older outer-bank plantings used the analytic height before triangulation.
            var trunk = lod.transform;
            var foot = trunk.position;
            if (!ground.TryGround(foot.x, foot.z, out var soil) || foot.y <= soil.y + .015f) continue;
            foot.y = soil.y - .015f;
            trunk.position = foot;
            PrefabUtility.RecordPrefabInstancePropertyModifications(trunk);
        }
    }

    public static void Apply(Scene scene)
    {
        var vegetation = scene.GetRootGameObjects().Single(o => o.name == "Cây, cỏ và ruộng lúa").transform;
        var previous = vegetation.Find(GroupName);
        using var ground = new BenSongGroundSampler(scene);
        var planting = new Planting(vegetation, ground);
        var updated = Group(GroupName, vegetation);
        try
        {
            var garden = Group("Vườn quanh nhà", updated);
            foreach (var center in new[] { new Vector2(-11f, -4f), new Vector2(-16f, -.7f),
                new Vector2(13f, -2.5f), new Vector2(10.8f, -9f), new Vector2(5f, -11f),
                new Vector2(-1.8f, -10f), new Vector2(15f, -16f), new Vector2(-10f, -20f) })
                planting.Cluster(garden, center, new Vector2(3.8f, 2.8f), 5, Habitat.Garden);
            planting.AlongRiver(Group("Lùm cây bờ nhà", updated), false);
            planting.AlongRiver(Group("Lùm cây bờ đối diện", updated), true);
            planting.BackGrove(Group("Vườn sau ruộng", updated), false);
            planting.BackGrove(Group("Rừng sau bờ xa", updated), true);
            if (planting.counts.Sum() == 0) throw new InvalidOperationException("No trees found suitable riverside ground.");
            if (previous) Object.DestroyImmediate(previous.gameObject);
            Debug.Log("BenSong tree cover: " + string.Join(", ", Species.Select((s, i) => s + "=" + planting.counts[i])));
        }
        catch
        {
            Object.DestroyImmediate(updated.gameObject);
            throw;
        }
    }
}
