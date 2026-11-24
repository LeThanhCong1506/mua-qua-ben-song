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
    const string UnderstoryName = "Cỏ bò dưới tán";
    const float RunnerLodSize = 6.3f;
    const float RunnerNear = .91f, RunnerCull = .39f;
    enum BrushDetail { Original, Mixed, Far }

    sealed class Brush
    {
        public Mesh[] levels;
        public Material[] materials;
        public int tufts;
    }

    sealed class Tile
    {
        readonly Transform grass;
        readonly Transform herbs;
        readonly Transform runners;
        readonly List<Renderer>[] grassLevels = { new(), new(), new() };
        readonly List<Renderer> herbRenderers = new();
        readonly List<Renderer>[] runnerLevels = { new(), new() };

        public Tile(Transform parent, Vector2Int key)
        {
            var tile = new GameObject($"Ô {key.x}, {key.y}").transform;
            tile.SetParent(parent, false);
            tile.position = new Vector3((key.x + .5f) * TileSize, 0, (key.y + .5f) * TileSize);
            grass = new GameObject("Cỏ lá gấp").transform;
            grass.SetParent(tile, false);
            herbs = new GameObject("Cỏ bò và cói").transform;
            herbs.SetParent(tile, false);
            runners = new GameObject("Thảm cỏ bò").transform;
            runners.SetParent(tile, false);
        }

        public void Plant(Brush brush, Vector3 point, Quaternion rotation, Vector3 scale)
        {
            bool isGrass = brush.levels.Length == 3;
            bool isRunner = brush.levels.Length == 2;
            for (int i = 0; i < brush.levels.Length; i++)
            {
                var mesh = brush.levels[i];
                var patch = new GameObject(mesh.name);
                patch.transform.SetParent(isGrass ? grass : isRunner ? runners : herbs, false);
                patch.transform.SetPositionAndRotation(point, rotation);
                patch.transform.localScale = scale;
                patch.AddComponent<MeshFilter>().sharedMesh = mesh;
                var renderer = patch.AddComponent<MeshRenderer>();
                renderer.sharedMaterials = brush.materials;
                renderer.shadowCastingMode = ShadowCastingMode.Off;
                renderer.motionVectorGenerationMode = MotionVectorGenerationMode.Camera;
                (isGrass ? grassLevels[i] : isRunner ? runnerLevels[i] : herbRenderers).Add(renderer);
            }
        }

        static void SetLevels(Transform parent, LOD[] levels, float lodSize = TileSize)
        {
            var group = parent.gameObject.AddComponent<LODGroup>();
            group.SetLODs(levels);
            group.localReferencePoint = Vector3.up;
            group.size = lodSize;
        }

        public void Finish()
        {
            if (grassLevels[0].Count > 0)
                SetLevels(grass, new[] { new LOD(.88f, grassLevels[0].ToArray()),
                    new LOD(.38f, grassLevels[1].ToArray()), new LOD(.13f, grassLevels[2].ToArray()) });
            else Object.DestroyImmediate(grass.gameObject);
            if (herbRenderers.Count > 0)
                SetLevels(herbs, new[] { new LOD(.22f, herbRenderers.ToArray()) });
            else Object.DestroyImmediate(herbs.gameObject);
            if (runnerLevels[0].Count > 0)
                SetLevels(runners, new[] { new LOD(RunnerNear, runnerLevels[0].ToArray()),
                    new LOD(RunnerCull, runnerLevels[1].ToArray()) }, RunnerLodSize);
            else Object.DestroyImmediate(runners.gameObject);
        }
    }

    static float Range(System.Random rng, float min, float max) =>
        Mathf.Lerp(min, max, (float)rng.NextDouble());

    // Rebuild the native vertex/index buffers too. CopySerialized alone can leave
    // the old GPU geometry bound after a brush changes submeshes or vertex layout.
    internal static void CopyBuffers(Mesh source, Mesh target)
    {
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
        target.Clear(false);
        Mesh.ApplyAndDisposeWritableMeshData(destination, target);
        target.bounds = source.bounds;
    }

    static Mesh ReadableMesh(Mesh source)
    {
        if (source.isReadable) return source;
        var result = new Mesh();
        CopyBuffers(source, result);
        return result;
    }

    static Mesh SaveMesh(Mesh mesh)
    {
        string path = $"{Brushes}/{mesh.name}.asset";
        var existing = AssetDatabase.LoadAssetAtPath<Mesh>(path);
        if (!existing)
        {
            AssetDatabase.CreateAsset(mesh, path);
            return mesh;
        }
        CopyBuffers(mesh, existing);
        EditorUtility.SetDirty(existing);
        AssetDatabase.SaveAssetIfDirty(existing);
        Object.DestroyImmediate(mesh);
        return existing;
    }

    static Brush MakeGrass(int variant, int tuftCount, float radius, Material blade)
    {
        var levels = BenSongGrassBladeMesh.Build($"grass_tuft_{variant}", 6181 + variant * 461, tuftCount, radius);
        // The former grass_tuft_0/1 assets store two-material, alpha-cutout clumps.
        // Keep these one-material folded blades in their own native Mesh assets.
        levels[0].name += "_Close";
        return new Brush { levels = levels.Select(SaveMesh).ToArray(), materials = new[] { blade }, tufts = tuftCount };
    }

    static Brush MakeBrush(string name, int variant, int tuftCount, float radius, System.Random rng,
        BrushDetail detail = BrushDetail.Original)
    {
        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>($"{Vegetation}/{name}.prefab");
        var lods = prefab.GetComponent<LODGroup>().GetLODs();
        var renderers = lods[1].renderers;
        var materials = renderers.SelectMany(r => r.sharedMaterials).Distinct().ToArray();
        var pieces = materials.ToDictionary(m => m, m => new List<CombineInstance>());
        var readable = new Dictionary<Mesh,Mesh>();
        var merged = new List<CombineInstance>();
        try
        {
            List<(Material material, CombineInstance instance)> Parts(GameObject model, Renderer[] source, bool distance)
            {
                var result = new List<(Material,CombineInstance)>();
                foreach (var renderer in source)
                {
                    var original = renderer.GetComponent<MeshFilter>().sharedMesh;
                    if (!readable.TryGetValue(original, out var mesh))
                        readable[original] = mesh = ReadableMesh(original);
                    var local = model.transform.worldToLocalMatrix * renderer.localToWorldMatrix;
                    var slots = renderer.sharedMaterials;
                    for (int sub = 0; sub < mesh.subMeshCount; sub++)
                        result.Add((distance ? materials[0] : slots[sub],
                            new CombineInstance { mesh = mesh, subMeshIndex = sub, transform = local }));
                }
                return result;
            }

            var nearParts = Parts(prefab,renderers,false);
            var farParts = nearParts;
            if (detail != BrushDetail.Original)
            {
                // The distance GLB has no textures. Both shapes share the same living-leaf atlas.
                if (materials.Length != 1) throw new InvalidDataException("Expected one creeping-grass atlas.");
                var far = AssetDatabase.LoadAssetAtPath<GameObject>(
                    $"Assets/MuaQuaBenSong/Art/Vegetation/LOD/Far/{name}_LOD2.glb");
                farParts = Parts(far,far.GetComponentsInChildren<MeshRenderer>(true),true);
            }
            for (int i = 0; i < tuftCount; i++)
            {
                float angle = Range(rng, 0, 2 * Mathf.PI);
                float distance = i == 0 ? 0f : radius * Mathf.Sqrt(Range(rng, 0, 1));
                var offset = distance * new Vector3(Mathf.Cos(angle), 0, .74f * Mathf.Sin(angle));
                float width = Range(rng, .68f, 1.20f);
                var pose = Matrix4x4.TRS(offset, Quaternion.Euler(0, Range(rng, 0, 360), 0),
                    new Vector3(width, Range(rng, .64f, 1.13f), width));
                // Interleave finer leaves among cheaper runners even up close: both
                // source meshes follow the same stems, shape, size and texture.
                var parts = detail == BrushDetail.Far || (detail == BrushDetail.Mixed && i % 4 != 0)
                    ? farParts : nearParts;
                foreach (var part in parts)
                {
                    var instance = part.instance;
                    instance.transform = pose * instance.transform;
                    pieces[part.material].Add(instance);
                }
            }
            foreach (var material in materials)
            {
                var mesh = new Mesh();
                mesh.CombineMeshes(pieces[material].ToArray(), true, true);
                merged.Add(new CombineInstance { mesh = mesh, transform = Matrix4x4.identity });
            }
            var patch = new Mesh { name = $"{name}_{variant}" + (detail == BrushDetail.Far ? "_Far" : "") };
            patch.CombineMeshes(merged.ToArray(), false, false);
            if (patch.vertexCount == 0) throw new InvalidDataException("Empty ground-cover mesh " + patch.name);
            return new Brush { levels = new[] { SaveMesh(patch) }, materials = materials, tufts = tuftCount };
        }
        finally
        {
            foreach (var item in readable) if (item.Key != item.Value) Object.DestroyImmediate(item.Value);
            foreach (var item in merged) Object.DestroyImmediate(item.mesh);
        }
    }

    // The source terrain's east/west axis is mirrored on import from glTF.
    internal static bool IsClearance(float x, float z)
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

    static Brush[] GrassBrushes()
    {
        if (!AssetDatabase.IsValidFolder(Brushes)) AssetDatabase.CreateFolder(Vegetation, "GroundCover");
        var source = AssetDatabase.LoadAllAssetsAtPath("Assets/MuaQuaBenSong/Art/Vegetation/grass_tuft.glb")
            .OfType<Material>().Single(m => m.name == "narrow_blade");
        const string atlasPath = "Assets/MuaQuaBenSong/Art/Vegetation/GrassBladeAtlas.png";
        var atlas = AssetDatabase.LoadAssetAtPath<Texture2D>(atlasPath);
        if (!atlas || !source.HasProperty("baseColorTexture")) throw new InvalidDataException(atlasPath);
        var path = Brushes + "/GrassBlades.mat";
        var blade = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (!blade)
        {
            blade = new Material(source) { name = "GrassBlades" };
            AssetDatabase.CreateAsset(blade, path);
        }
        blade.SetTexture("baseColorTexture", atlas);
        blade.SetTextureScale("baseColorTexture", Vector2.one);
        blade.SetTextureOffset("baseColorTexture", Vector2.zero);
        blade.SetFloat("roughnessFactor", .62f);
        EditorUtility.SetDirty(blade);
        AssetDatabase.SaveAssetIfDirty(blade);
        return new[] { MakeGrass(0, 24, 1.07f, blade), MakeGrass(1, 30, 1.23f, blade) };
    }

    // Upgrade the existing native meshes in place so all planted roots and tile LODs persist.
    public static void RefreshGrass(Scene scene)
    {
        var cover = scene.GetRootGameObjects().Single(o => o.name == RootName);
        var brushes = GrassBrushes();
        var meshes = new HashSet<Mesh>(brushes.SelectMany(b => b.levels));
        foreach (var filter in cover.GetComponentsInChildren<MeshFilter>(true))
            if (meshes.Contains(filter.sharedMesh))
                filter.GetComponent<MeshRenderer>().sharedMaterial = brushes[0].materials[0];
    }

    static Brush MakeRunners(int variant, int count, float radius)
    {
        int seed = 12943 + variant * 478;
        var near = MakeBrush("co_bo_thap", variant, count, radius, new System.Random(seed), BrushDetail.Mixed);
        var far = MakeBrush("co_bo_thap", variant, count, radius, new System.Random(seed), BrushDetail.Far);
        near.levels = new[] { near.levels[0], far.levels[0] };
        return near;
    }

    static Brush[] RunnerBrushes() => new[] { MakeRunners(1, 10, .88f), MakeRunners(2, 14, 1.08f) };

    public static string RefreshRunnerLods(Scene scene)
    {
        var cover = scene.GetRootGameObjects().Single(o => o.name == RootName);
        var layer = cover.transform.Find(UnderstoryName);
        if (!layer) throw new InvalidDataException("No existing creeping-grass layer.");
        // SaveMesh updates existing native buffers in place: all scene references and
        // terrain-fitted placements survive a mesh quality or viewing-distance change.
        var brushes = RunnerBrushes();
        var allowed = new HashSet<Mesh>(brushes.SelectMany(brush => brush.levels));
        var groups = layer.GetComponentsInChildren<LODGroup>();
        int patches = 0;
        foreach (var group in groups)
        {
            var lods = group.GetLODs();
            if (lods.Length != 2 || lods[0].renderers.Length != lods[1].renderers.Length ||
                lods.SelectMany(l => l.renderers).Any(r => !allowed.Contains(r.GetComponent<MeshFilter>().sharedMesh)))
                throw new InvalidDataException("Unexpected creeping-grass brush bindings.");
            lods[0].screenRelativeTransitionHeight = RunnerNear;
            lods[1].screenRelativeTransitionHeight = RunnerCull;
            group.SetLODs(lods);
            group.size = RunnerLodSize;
            group.localReferencePoint = Vector3.up;
            patches += lods[0].renderers.Length;
        }
        return $"{patches} co_bo_thap patches updated in {groups.Length} tiles.";
    }

    static Vector2[] TreePositions(Scene scene)
    {
        var plants = scene.GetRootGameObjects().Single(o => o.name == "Cây, cỏ và ruộng lúa");
        var trees = new HashSet<string>(StringComparer.Ordinal) {
            "coconut_palm", "bamboo_clump", "banana_clump", "Chuoi_Tripo_LOD", "ban_chua"
        };
        return plants.GetComponentsInChildren<LODGroup>()
            .Where(lod => trees.Contains(Path.GetFileNameWithoutExtension(
                PrefabUtility.GetPrefabAssetPathOfNearestInstanceRoot(lod.gameObject))))
            .Select(lod => new Vector2(lod.transform.position.x, lod.transform.position.z)).ToArray();
    }

    static bool FitRunners(BenSongGroundSampler ground, Vector3 foot, float radius,
        out Vector3 normal, out float inset)
    {
        normal = Vector3.up;
        inset = .003f;
        if (!ground.TryGround(foot.x-radius, foot.z, out var left) ||
            !ground.TryGround(foot.x+radius, foot.z, out var right) ||
            !ground.TryGround(foot.x, foot.z-radius, out var back) ||
            !ground.TryGround(foot.x, foot.z+radius, out var front)) return false;
        float low = Mathf.Min(Mathf.Min(left.y,right.y), Mathf.Min(back.y,front.y));
        bool paddy = foot.z < -.7f && Mathf.Abs(foot.x) < 30f;
        if (low < (paddy ? .61f : .16f)) return false;
        // Fit across both ground axes. Shrink or reject patches
        // over ridges that would suspend the creeping stems above the mud.
        normal = Vector3.Cross(front-back, right-left).normalized;
        float alongX = foot.y - .5f*(left.y+right.y);
        float alongZ = foot.y - .5f*(back.y+front.y);
        if (normal.y < .92f || Mathf.Max(Mathf.Abs(alongX), Mathf.Abs(alongZ)) > .042f) return false;
        inset += Mathf.Clamp(Mathf.Max(alongX,alongZ),0,.017f);
        return true;
    }

    static string PlantUnderstory(Scene scene, Transform parent, BenSongGroundSampler ground)
    {
        var previous = parent.Find(UnderstoryName);
        var layer = new GameObject(UnderstoryName).transform;
        layer.SetParent(parent, false);
        try
        {
            var brushes = RunnerBrushes();
            var canopy = TreePositions(scene);
            if (canopy.Length == 0) throw new InvalidDataException("No trees for the forest floor.");
            var tiles = new Dictionary<Vector2Int, Tile>();
            var random = new System.Random(90257);
            int patches = 0, colonies = 0;
            for (float gx = -98f; gx < 98f;)
            {
                float step = Mathf.Abs(gx) < 35f ? 1.54f : 2.15f;
                for (float gz = -45f; gz < 55f; gz += step)
                {
                    float x = gx + Range(random, -.38f, .38f) * step;
                    float z = gz + Range(random, -.38f, .38f) * step;
                    if (IsClearance(x,z) || !ground.TryGround(x,z,out var foot,out var normal) ||
                        normal.y < .92f || foot.y < .24f ||
                        (z < -.7f && Mathf.Abs(x) < 30f && foot.y < .64f)) continue;
                    var center = new Vector2(x,z);
                    float nearestSquared = 25f;
                    foreach (var crown in canopy)
                        nearestSquared = Mathf.Min(nearestSquared, (center - crown).sqrMagnitude);
                    float shade = Mathf.InverseLerp(25f, 2f, nearestSquared);
                    float moisture = Mathf.PerlinNoise(x * .12f + 36f, z * .16f + 57f);
                    float cover = Mathf.Lerp(.08f, .96f, shade) * Mathf.Lerp(.65f, 1.2f, moisture);
                    if (random.NextDouble() > cover) continue;
                    var brush = brushes[shade + Range(random,-.38f,.38f) > .61f ? 1 : 0];
                    float width = Range(random,.87f,1.24f);
                    // Skirt the path/porch and break up the margins on steeper bank faces.
                    if (IsClearance(x+.78f,z) || IsClearance(x-.78f,z) ||
                        IsClearance(x,z+.78f) || IsClearance(x,z-.78f) || normal.y < .98f)
                        width *= .60f;
                    if (!FitRunners(ground,foot,.95f*width,out normal,out float inset))
                    {
                        width *= .56f;
                        if (!FitRunners(ground,foot,.95f*width,out normal,out inset)) continue;
                    }
                    var key = new Vector2Int(Mathf.FloorToInt(x/TileSize), Mathf.FloorToInt(z/TileSize));
                    if (!tiles.TryGetValue(key,out var tile)) tiles[key] = tile = new Tile(layer,key);
                    var rotation = Quaternion.FromToRotation(Vector3.up,normal) *
                                   Quaternion.Euler(0, Range(random,0,360), 0);
                    // The model's stolons are only a few millimetres above local zero.
                    tile.Plant(brush,foot - Vector3.up*inset,rotation,
                        new Vector3(width, Range(random,1.10f,1.62f), width * Range(random,.86f,1.10f)));
                    patches++;
                    colonies += brush.tufts;
                }
                gx += step;
            }
            if (patches == 0) throw new InvalidDataException("Empty creeping-grass understory.");
            foreach (var tile in tiles.Values) tile.Finish();
            if (previous) Object.DestroyImmediate(previous.gameObject);
            return $"co_bo_thap forest floor: {patches} patches, {colonies} colonies, {tiles.Count} tiles";
        }
        catch
        {
            Object.DestroyImmediate(layer.gameObject);
            throw;
        }
    }

    public static string UpdateForestFloor(Scene scene)
    {
        var cover = scene.GetRootGameObjects().Single(o => o.name == RootName);
        RefreshGrass(scene);
        using var ground = new BenSongGroundSampler(scene);
        return PlantUnderstory(scene, cover.transform, ground);
    }

    public static void Apply(Scene scene)
    {
        var grass = GrassBrushes();
        var brushRng = new System.Random(6181);
        var sedge = MakeBrush("riparian_sedge", 0, 8, .62f, brushRng);
        var margin = MakeBrush("co_bo_thap", 0, 6, .56f, brushRng);
        var previous = scene.GetRootGameObjects().SingleOrDefault(o => o.name == RootName);
        var root = new GameObject(RootName);
        SceneManager.MoveGameObjectToScene(root, scene);
        try
        {
            using var surface = new BenSongGroundSampler(scene);
            var rng = new System.Random(37691);
            var tiles = new Dictionary<Vector2Int, Tile>();
            int clumps = 0, grassTufts = 0, patches = 0;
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
                    tiles[tileKey] = tile = new Tile(root.transform, tileKey);
                tile.Plant(brush, point - new Vector3(0, .025f, 0),
                    Quaternion.FromToRotation(Vector3.up, normal) * Quaternion.Euler(0, yaw, 0),
                    new Vector3(size, size * Range(rng, .70f, 1.03f), size));
                if (patches++ == 0) extent = new Bounds(point, Vector3.zero);
                else extent.Encapsulate(point);
                clumps += brush.tufts;
                if (brush.levels.Length == 3) grassTufts += brush.tufts;
            }
            for (float x = -81; x < 81;)
            {
                float step = Mathf.Abs(x) > 36f ? 2.95f : 1.95f;
                for (float z = -32; z < 47; z += step)
                    Plant(x + Range(rng, -.43f, .43f) * step, z + Range(rng, -.43f, .43f) * step, false);
                x += step;
            }
            // Broken, low-growing ribbons flank the house path. Wider openings at the
            // porch, bridge and jetty are maintained by the same clearance mask.
            for (float x = -12.3f; x < 13f; x += .57f)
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
            foreach (var tile in tiles.Values) tile.Finish();
            if (patches < 1) throw new InvalidDataException("Ground cover did not intersect the river terrain.");
            Debug.Log(PlantUnderstory(scene, root.transform, surface));
            if (previous) Object.DestroyImmediate(previous);
            Debug.Log($"BENSONG_GROUND_COVER patches={patches} tufts={clumps} grassTufts={grassTufts} tiles={tiles.Count} min={extent.min} max={extent.max}");
        }
        catch
        {
            Object.DestroyImmediate(root);
            throw;
        }
    }
}
