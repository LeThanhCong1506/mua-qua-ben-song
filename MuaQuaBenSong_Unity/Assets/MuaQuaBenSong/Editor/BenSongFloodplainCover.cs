using System;
using System.Collections.Generic;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;
using Floor = BenSongForestFloor;

public static class BenSongFloodplainCover
{
    public const string RootName = "Rừng và thảm lá toàn đồng bằng";
    const string Prefabs = "Assets/MuaQuaBenSong/Prefabs/Vegetation/";
    static readonly string[] Trees = { "banana_clump", "bamboo_clump", "coconut_palm", "ban_chua" };
    const string FarArt = "Assets/MuaQuaBenSong/Art/Vegetation/LOD/Far/";
    const string HorizonName = "Tán cây đường chân trời";
    const float TileSize = 13f;

    sealed class Planting
    {
        readonly System.Random random = new(25011983);
        readonly BenSongGroundSampler ground;
        readonly Bounds land;
        readonly Floor floor;
        readonly GameObject[] trees;
        readonly List<Vector2> trunks = new();
        readonly Dictionary<Vector2Int, List<Floor.Plant>[]> tiles = new();
        readonly int[] leafCounts;
        readonly int[] treeCounts = new int[Trees.Length];
        // Same fixed world footprint for all counts, independent of sampling order.
        readonly int[] sectors = new int[32], corners = new int[4], cornerTrees = new int[4];

        public Planting(Scene scene, Bounds land, Floor floor, BenSongGroundSampler ground)
        {
            this.ground = ground;
            this.land = land;
            this.floor = floor;
            var forms = BenSongForestLeaves.Load().Select(f =>
                new Floor.Form { near = f.near, far = f.far, material = f.material }).ToList();
            string grass = Prefabs + "GroundCover/";
            forms.Add(new Floor.Form
            {
                near = AssetDatabase.LoadAssetAtPath<Mesh>(grass + "grass_tuft_0_Mid.asset"),
                far = AssetDatabase.LoadAssetAtPath<Mesh>(grass + "grass_tuft_0_Far.asset"),
                material = AssetDatabase.LoadAssetAtPath<Material>(grass + "GrassBlades.mat")
            });
            foreach (var form in forms)
            {
                if (!form.near || !form.far || !form.material || form.near.subMeshCount != 1 || form.far.subMeshCount != 1)
                    throw new InvalidOperationException("Incomplete floodplain foliage mesh or material.");
                if (!form.material.enableInstancing)
                {
                    form.material.enableInstancing = true;
                    EditorUtility.SetDirty(form.material);
                    AssetDatabase.SaveAssetIfDirty(form.material);
                }
            }
            floor.forms = forms.ToArray();
            leafCounts = new int[forms.Count];
            trees = Trees.Select(n => AssetDatabase.LoadAssetAtPath<GameObject>(Prefabs + n + ".prefab")).ToArray();
            if (trees.Any(t => !t)) throw new InvalidOperationException("Missing floodplain tree prefab.");
            var plants = scene.GetRootGameObjects().Single(o => o.name == "Cây, cỏ và ruộng lúa");
            var paths = new HashSet<string>(Trees.Append("Chuoi_Tripo_LOD").Select(n => Prefabs + n + ".prefab"));
            foreach (var lod in plants.GetComponentsInChildren<LODGroup>())
            {
                if (!paths.Contains(PrefabUtility.GetPrefabAssetPathOfNearestInstanceRoot(lod.gameObject))) continue;
                var foot = lod.transform.position;
                trunks.Add(new Vector2(foot.x, foot.z));
            }
        }

        float Range(float min, float max) => Mathf.Lerp(min, max, (float)random.NextDouble());

        static float Grove(float x, float z) => .64f * Mathf.PerlinNoise(x * .047f + 37.1f, z * .052f + 19.8f)
            + .36f * Mathf.PerlinNoise(x * .089f + 78.9f, z * .097f + 3.3f);

        void Audit(Vector3 foot, bool tree)
        {
            float u = Mathf.InverseLerp(land.min.x, land.max.x, foot.x);
            float v = Mathf.InverseLerp(land.min.z, land.max.z, foot.z);
            sectors[Mathf.Min((int)(u * 8), 7) + 8 * Mathf.Min((int)(v * 4), 3)]++;
            // Count only the outermost 20 m squares, rather than broad quadrants.
            if (Mathf.Min(foot.x - land.min.x, land.max.x - foot.x) < 20f &&
                Mathf.Min(foot.z - land.min.z, land.max.z - foot.z) < 20f)
            {
                int corner = (u > .5f ? 1 : 0) + (v > .5f ? 2 : 0);
                if (tree) cornerTrees[corner]++;
                else corners[corner]++;
            }
        }

        bool Foot(float x, float z, float minimumHeight, out Vector3 position)
        {
            position = default;
            if (BenSongGroundCover.IsClearance(x, z) || !ground.TryGround(x, z, out position, out var normal))
                return false;
            return position.y >= minimumHeight && normal.y >= .78f;
        }

        public void Canopy()
        {
            var parent = new GameObject("Tầng cây gỗ và bụi cao").transform;
            parent.SetParent(floor.transform, false);
            const float spacing = 4.6f;
            for (float row = land.min.z; row < land.max.z; row += spacing)
            for (float column = land.min.x; column < land.max.x; column += spacing)
            {
                float x = column + Range(.05f, .95f) * spacing;
                float z = row + Range(.05f, .95f) * spacing;
                if (x > land.max.x - .7f || z > land.max.z - .7f ||
                    (Mathf.Abs(x) < 26f && z > -21f && z < 25f)) continue;
                float grove = Grove(x, z);
                float density = Mathf.Lerp(.15f, .94f, Mathf.InverseLerp(.30f, .64f, grove));
                if (Range(0, 1) > density || !Foot(x, z, .62f, out var foot)) continue;
                var point = new Vector2(x, z);
                float spacingSq = Mathf.Lerp(9.8f, 5.8f, grove);
                if (trunks.Exists(t => (t - point).sqrMagnitude < spacingSq)) continue;
                float moisture = Mathf.PerlinNoise(4.7f + x * .035f, 64.9f + z * .041f);
                float pick = Range(0, 1);
                int species;
                if (foot.y < .85f || moisture > .62f)
                    species = pick < .44f ? 3 : pick < .71f ? 0 : pick < .89f ? 2 : 1;
                else
                    species = pick < .36f ? 1 : pick < .65f ? 2 : pick < .87f ? 0 : 3;
                var tree = (GameObject)PrefabUtility.InstantiatePrefab(trees[species], parent);
                float scale = Range(.76f, 1.38f);
                tree.transform.SetPositionAndRotation(foot - Vector3.up * .024f, Quaternion.Euler(0, Range(0, 360), 0));
                tree.transform.localScale = new Vector3(scale * Range(.91f, 1.09f), scale, scale * Range(.91f, 1.09f));
                PrefabUtility.RecordPrefabInstancePropertyModifications(tree.transform);
                CanopyLods(tree.GetComponent<LODGroup>());
                trunks.Add(point);
                treeCounts[species]++;
                Audit(foot, true);
            }
        }

        void AddPlant(int form, Vector3 foot, float scale)
        {
            var key = new Vector2Int(Mathf.FloorToInt(foot.x / TileSize), Mathf.FloorToInt(foot.z / TileSize));
            if (!tiles.TryGetValue(key, out var tile))
            {
                tile = new List<Floor.Plant>[floor.forms.Length];
                tiles.Add(key, tile);
            }
            tile[form] ??= new List<Floor.Plant>();
            tile[form].Add(new Floor.Plant { foot = foot - Vector3.up * .012f, scale = scale, yaw = Range(0, 360) });
            leafCounts[form]++;
            Audit(foot, false);
        }

        public void Understory()
        {
            const float spacing = 3.3f;
            for (float row = land.min.z; row < land.max.z; row += spacing)
            for (float column = land.min.x; column < land.max.x; column += spacing)
            {
                float x = column + Range(0, spacing), z = row + Range(0, spacing);
                float density = Mathf.InverseLerp(.27f, .70f, Grove(x, z));
                if (Range(0, 1) > .56f + .43f * density) continue;
                // Add new species beneath the original canopy as well as outside it.
                float wet = Mathf.PerlinNoise(x * .058f + 91f, z * .067f + 11f);
                int primary = wet < .39f ? 2 : wet < .59f ? 0 : 1;
                int count = Mathf.RoundToInt(Range(3f, 6f) + 5f * density);
                for (int i = 0; i < count; i++)
                {
                    float angle = Range(0, Mathf.PI * 2f);
                    float radius = Mathf.Sqrt(Range(0, 1)) * (1.3f + density * .95f);
                    float px = x + Mathf.Cos(angle) * radius, pz = z + Mathf.Sin(angle) * radius;
                    if (!Foot(px, pz, .56f, out var foot)) continue;
                    // Keep dry field dykes and the narrow space around the building walkable.
                    if (Mathf.Abs(px) < 28f && pz > -19f && pz < -.5f && foot.y < .74f) continue;
                    int form = Range(0, 1) < .73f ? primary : random.Next(3);
                    AddPlant(form, foot, Range(.60f, 1.30f) * Mathf.Lerp(.91f, 1.11f, density));
                }
                // Native blade clumps bridge the outer forest into the authored central grass.
                float outer = Mathf.Max(Mathf.Abs(x) / 79f, Mathf.Abs(z - 6f) / 40f);
                if (Range(0, 1) < Mathf.SmoothStep(0f, .97f, Mathf.InverseLerp(.65f, 1.08f, outer)) &&
                    Foot(x, z, .54f, out var soil)) AddPlant(3, soil, Range(.72f, 1.16f));
            }
            floor.tiles = tiles.Select(pair =>
            {
                var bounds = new Bounds();
                bool initial = true;
                var batches = new List<Floor.Batch>();
                for (int i = 0; i < pair.Value.Length; i++)
                {
                    var plants = pair.Value[i];
                    if (plants == null) continue;
                    foreach (var plant in plants)
                    {
                        if (initial) { bounds = new Bounds(plant.foot, Vector3.zero); initial = false; }
                        else bounds.Encapsulate(plant.foot);
                    }
                    batches.Add(new Floor.Batch { form = i, plants = plants.ToArray() });
                }
                bounds.Expand(4.4f);
                return new Floor.Tile { bounds = bounds, batches = batches.ToArray() };
            }).ToArray();
            EditorUtility.SetDirty(floor);
        }

        public string Report() =>
            $"Land X={land.min.x:F1}..{land.max.x:F1} Z={land.min.z:F1}..{land.max.z:F1}. " +
            $"New canopy [{string.Join(", ", treeCounts)}]; fern, aroid, strap, grass [{string.Join(", ", leafCounts)}]. " +
            $"Occupied sectors {sectors.Count(n => n > 0)}/{sectors.Length}; minimum sector {sectors.Min()}. " +
            $"Corner trees [{string.Join(", ", cornerTrees)}], corner forest floor [{string.Join(", ", corners)}] " +
            $"(SW, SE, NW, NE); {tiles.Count} instanced tiles.";
    }

    static MeshRenderer ImportedRenderer(MeshRenderer[] source, Renderer instance)
    {
        if (source.Length == 1) return source[0];
        var original = PrefabUtility.GetCorrespondingObjectFromOriginalSource(instance) as MeshRenderer;
        if (original && source.Contains(original)) return original;
        // The bần imports separate named wood and crown nodes. A planted mesh can
        // override its vertex buffers (notably the banana atlas) without renaming its node.
        return source.Single(r => r.name == instance.name);
    }

    static void CanopyLods(LODGroup group)
    {
        var levels = group.GetLODs();
        if (levels.Length != 3 && levels.Length != 4)
            throw new InvalidOperationException("Missing floodplain canopy levels on " + group.name);
        string path = PrefabUtility.GetPrefabAssetPathOfNearestInstanceRoot(group.gameObject);
        string species = Trees.Single(t => path == Prefabs + t + ".prefab");
        var oldShape = AssetDatabase.LoadAssetAtPath<GameObject>(FarArt + species + "_LOD2.glb");
        string horizonPath = FarArt + species + "_LOD3.glb";
        var horizonShape = AssetDatabase.LoadAssetAtPath<GameObject>(horizonPath);
        if (!oldShape || !horizonShape) throw new InvalidOperationException("Missing horizon mesh for " + species);

        // Wind/material overrides on the planted tree refer to game materials. Read the
        // imported LOD2 slot names to map the new mesh to those exact material assets.
        var original = oldShape.GetComponentsInChildren<MeshRenderer>();
        var surfaces = new Dictionary<string, Material>(StringComparer.Ordinal);
        foreach (var renderer in levels[2].renderers)
        {
            var source = ImportedRenderer(original, renderer);
            var names = source.sharedMaterials;
            var materials = renderer.sharedMaterials;
            for (int i = 0; i < names.Length; i++) surfaces[names[i].name] = materials[i];
        }
        var child = group.transform.Find(HorizonName);
        if (!child)
        {
            child = ((GameObject)PrefabUtility.InstantiatePrefab(horizonShape, group.transform)).transform;
            child.name = HorizonName;
            PrefabUtility.RecordPrefabInstancePropertyModifications(child.gameObject);
        }
        var renderers = child.GetComponentsInChildren<MeshRenderer>();
        var sources = horizonShape.GetComponentsInChildren<MeshRenderer>();
        if (renderers.Length == 0 || renderers.Length != sources.Length)
            throw new InvalidOperationException("Invalid horizon renderers for " + species);
        foreach (var renderer in renderers)
        {
            var source = ImportedRenderer(sources, renderer);
            var assigned = source.sharedMaterials.Select(m => surfaces[m.name]).ToArray();
            if (renderer.sharedMaterials.SequenceEqual(assigned)) continue;
            renderer.sharedMaterials = assigned;
            PrefabUtility.RecordPrefabInstancePropertyModifications(renderer);
        }
        if (levels.Length == 3) Array.Resize(ref levels, 4);
        levels[0].screenRelativeTransitionHeight = .89f;
        levels[1].screenRelativeTransitionHeight = .60f;
        // A 7 m palm at the scene's 54-degree FOV and LOD bias 2 enters
        // the horizon tier at about 65 m. Smaller understory trees switch sooner.
        levels[2].screenRelativeTransitionHeight = .21f;
        levels[3] = new LOD(.006f, renderers);
        group.SetLODs(levels);
        PrefabUtility.RecordPrefabInstancePropertyModifications(group);
        // Keep close contact shadows. Farther trees still receive shade without
        // submitting alpha-tested blades and fronds to the sun's shadow cascades.
        for (int level = 1; level < levels.Length; level++)
        foreach (var renderer in levels[level].renderers)
        {
            if (renderer.shadowCastingMode == ShadowCastingMode.Off) continue;
            renderer.shadowCastingMode = ShadowCastingMode.Off;
            PrefabUtility.RecordPrefabInstancePropertyModifications(renderer);
        }
    }

    public static int RefreshCanopyLods(Scene scene)
    {
        var forest = scene.GetRootGameObjects().Single(o => o.name == RootName);
        var trees = forest.GetComponentsInChildren<LODGroup>();
        foreach (var tree in trees) CanopyLods(tree);
        return trees.Length;
    }

    public static string Apply(Scene scene)
    {
        var roots = scene.GetRootGameObjects();
        var previous = roots.FirstOrDefault(o => o.name == RootName);
        var landscape = roots.Single(o => o.name == "Bờ sông, ruộng và nền đất");
        var surfaces = landscape.GetComponentsInChildren<MeshRenderer>().Where(r =>
            r.name.StartsWith("Terrain", StringComparison.OrdinalIgnoreCase) ||
            r.name.StartsWith("Floodplain_", StringComparison.OrdinalIgnoreCase)).ToArray();
        if (surfaces.Length == 0) throw new InvalidOperationException("Missing floodplain land surfaces.");
        var bounds = surfaces[0].bounds;
        foreach (var surface in surfaces) bounds.Encapsulate(surface.bounds);
        using var ground = new BenSongGroundSampler(scene);
        var root = new GameObject(RootName);
        SceneManager.MoveGameObjectToScene(root, scene);
        try
        {
            var planting = new Planting(scene, bounds, root.AddComponent<Floor>(), ground);
            planting.Canopy();
            planting.Understory();
            if (previous) Object.DestroyImmediate(previous);
            return planting.Report();
        }
        catch
        {
            Object.DestroyImmediate(root);
            throw;
        }
    }
}
