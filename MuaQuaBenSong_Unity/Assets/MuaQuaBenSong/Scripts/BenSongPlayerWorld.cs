using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.SceneManagement;

// The environment was authored for a flying preview. Supply inexpensive physical
// shapes for its solid objects; the painted grass, water and tree crowns stay passable.
public sealed class BenSongPlayerWorld : MonoBehaviour
{
    Bounds land;
    bool hasLand;
    float riverLevel = float.NegativeInfinity;
    readonly List<SurfaceFootprint> pools = new();

    // Rasterize the authored, clipped paddy and puddle meshes once. Bounds alone
    // include dry dykes and stretches of ditch between disconnected rice plots.
    sealed class SurfaceFootprint
    {
        readonly Bounds bounds;
        readonly bool[] wet;
        readonly int columns, rows;
        readonly float sx, sz;
        public float Level => bounds.center.y;

        public SurfaceFootprint(MeshFilter filter)
        {
            bounds = filter.GetComponent<Renderer>().bounds;
            float resolution = bounds.size.x > 10f ? .12f : .035f;
            columns = Mathf.Max(1, Mathf.CeilToInt(bounds.size.x / resolution));
            rows = Mathf.Max(1, Mathf.CeilToInt(bounds.size.z / resolution));
            wet = new bool[columns * rows];
            sx = columns / Mathf.Max(.001f, bounds.size.x);
            sz = rows / Mathf.Max(.001f, bounds.size.z);
            var vertices = filter.sharedMesh.vertices;
            var triangles = filter.sharedMesh.triangles;
            for (int i = 0; i < vertices.Length; i++)
            {
                Vector3 local = filter.transform.TransformPoint(vertices[i]) - bounds.min;
                vertices[i] = new Vector3(local.x * sx, 0f, local.z * sz);
            }
            for (int i = 0; i < triangles.Length; i += 3)
                Fill(vertices[triangles[i]], vertices[triangles[i+1]], vertices[triangles[i+2]]);
        }

        void Fill(Vector3 a, Vector3 b, Vector3 c)
        {
            int x0 = Mathf.Max(0, Mathf.FloorToInt(Mathf.Min(a.x, Mathf.Min(b.x,c.x))));
            int x1 = Mathf.Min(columns-1, Mathf.FloorToInt(Mathf.Max(a.x, Mathf.Max(b.x,c.x))));
            int z0 = Mathf.Max(0, Mathf.FloorToInt(Mathf.Min(a.z, Mathf.Min(b.z,c.z))));
            int z1 = Mathf.Min(rows-1, Mathf.FloorToInt(Mathf.Max(a.z, Mathf.Max(b.z,c.z))));
            for (int z = z0; z <= z1; z++)
            for (int x = x0; x <= x1; x++)
            {
                float u = x + .5f, v = z + .5f;
                float ab = (b.x-a.x)*(v-a.z)-(b.z-a.z)*(u-a.x);
                float bc = (c.x-b.x)*(v-b.z)-(c.z-b.z)*(u-b.x);
                float ca = (a.x-c.x)*(v-c.z)-(a.z-c.z)*(u-c.x);
                if ((ab >= 0 && bc >= 0 && ca >= 0) || (ab <= 0 && bc <= 0 && ca <= 0))
                    wet[z*columns+x] = true;
            }
        }

        public bool Contains(Vector3 feet)
        {
            int x = Mathf.FloorToInt((feet.x-bounds.min.x)*sx);
            int z = Mathf.FloorToInt((feet.z-bounds.min.z)*sz);
            return x >= 0 && z >= 0 && x < columns && z < rows && wet[z*columns+x];
        }
    }
    Collider basket;

    public static BenSongPlayerWorld ForScene(Scene scene)
    {
        var roots = scene.GetRootGameObjects();
        Transform landscape = null, house = null, plants = null, outerForest = null, dock = null;
        foreach (var root in roots)
        {
            switch (root.name)
            {
                case "Bờ sông, ruộng và nền đất": landscape = root.transform; break;
                case "Nhà lá và đồ dùng": house = root.transform; break;
                case "Cây, cỏ và ruộng lúa": plants = root.transform; break;
                case "Rừng và thảm lá toàn đồng bằng": outerForest = root.transform; break;
                case "Bến xuồng và cầu": dock = root.transform; break;
            }
        }
        if (!landscape) return null;
        if (landscape.TryGetComponent<BenSongPlayerWorld>(out var existing)) return existing;
        var world = landscape.gameObject.AddComponent<BenSongPlayerWorld>();
        foreach (var filter in landscape.GetComponentsInChildren<MeshFilter>())
        {
            if (filter.name.StartsWith("River_and_drain", StringComparison.Ordinal))
                world.riverLevel = filter.GetComponent<Renderer>().bounds.center.y;
            if ((filter.name.StartsWith("Flooded_rice_fields", StringComparison.Ordinal) ||
                filter.name.StartsWith("Rainwater_in_path_", StringComparison.Ordinal)) &&
                filter.sharedMesh && filter.sharedMesh.isReadable)
                world.pools.Add(new SurfaceFootprint(filter));
            if (!filter.name.StartsWith("Terrain", StringComparison.Ordinal) &&
                !filter.name.StartsWith("Floodplain_", StringComparison.Ordinal)) continue;
            if (!filter.sharedMesh) continue;
            if (!filter.TryGetComponent<MeshCollider>(out var ground))
                ground = filter.gameObject.AddComponent<MeshCollider>();
            if (ground.sharedMesh != filter.sharedMesh) ground.sharedMesh = filter.sharedMesh;
        }
        if (house) world.AddHouseProps(house);
        if (plants) AddTrunks(plants);
        if (outerForest) AddTrunks(outerForest);
        if (dock) AddDockProps(dock);
        Physics.SyncTransforms();
        foreach (var ground in landscape.GetComponentsInChildren<MeshCollider>())
        {
            if (!world.hasLand) world.land = ground.bounds;
            else world.land.Encapsulate(ground.bounds);
            world.hasLand = true;
        }
        return world;
    }

    static BoxCollider Box(Transform owner, Vector3 center, Vector3 size)
    {
        var box = owner.gameObject.AddComponent<BoxCollider>();
        box.center = center;
        box.size = size;
        return box;
    }

    static CapsuleCollider Stem(Transform owner, float radius, float height)
    {
        var stem = owner.gameObject.AddComponent<CapsuleCollider>();
        stem.radius = radius;
        stem.height = Mathf.Max(2f * radius, height);
        stem.center = Vector3.up * (height * .5f);
        return stem;
    }

    void AddHouseProps(Transform house)
    {
        foreach (Transform group in house)
        foreach (Transform item in group)
        {
            switch (group.name)
            {
                case "Nha_la_Tripo":
                    // The enclosed core ends at the front wall. Keep the porch, its two
                    // existing step heights and the approach to the basket accessible.
                    Box(item, new Vector3(0, 1.25f, -.42f), new Vector3(6.45f, 2.50f, 4.40f));
                    Box(item, new Vector3(0, .34f, 2.34f), new Vector3(6.45f, .72f, 1.16f));
                    Box(item, new Vector3(-.14f, .20f, 3.06f), new Vector3(5.56f, .44f, .40f));
                    Box(item, new Vector3(-.14f, .09f, 3.35f), new Vector3(5.56f, .23f, .25f));
                    break;
                case "Woven_Basket":
                    basket = Box(item, new Vector3(0, .22f, 0), new Vector3(.43f, .44f, .43f));
                    break;
                case "Low_Table":
                    Box(item, new Vector3(0, .22f, 0), new Vector3(.85f, .45f, .48f));
                    break;
                case "Earthen_Jar": Stem(item, .21f, .47f); break;
                case "Root_Stump": Stem(item, .26f, .84f); break;
            }
        }
    }

    static void AddDockProps(Transform dock)
    {
        foreach (Transform group in dock)
        foreach (Transform item in group)
        {
            if (group.name == "Mooring_Post") Stem(item, .105f, 1.10f);
            if (group.name != "Sampan") continue;
            Box(item, new Vector3(0, .19f, 0), new Vector3(.58f, .16f, 3.50f));
            Box(item, new Vector3(-.46f, .46f, 0), new Vector3(.12f, .48f, 3.42f));
            Box(item, new Vector3(.46f, .46f, 0), new Vector3(.12f, .48f, 3.42f));
        }
    }

    static void AddTrunks(Transform plants)
    {
        foreach (var plant in plants.GetComponentsInChildren<LODGroup>())
        {
            switch (plant.name)
            {
                case "coconut_palm": Stem(plant.transform, .19f, 2.75f); break;
                case "ban_chua": Stem(plant.transform, .28f, 2.7f); break;
                case "bamboo_clump": Stem(plant.transform, .39f, 2.4f); break;
                case "banana_clump": Stem(plant.transform, .23f, 1.7f); break;
                case "Chuoi_Tripo_LOD": Stem(plant.transform, .09f, .61f); break;
            }
        }
    }

    public Vector3 LimitToLandscape(Vector3 point, float margin)
    {
        if (!hasLand) return point;
        point.x = Mathf.Clamp(point.x, land.min.x + margin, land.max.x - margin);
        point.z = Mathf.Clamp(point.z, land.min.z + margin, land.max.z - margin);
        return point;
    }

    // Only the riverbed extends this far below the river plane in this landscape.
    public bool InDeepWater(Vector3 feet) => feet.y < riverLevel - .40f;

    internal float WaterLevel(Vector3 feet)
    {
        float level = riverLevel;
        foreach (var pool in pools)
            if (pool.Level > level && feet.y < pool.Level + .07f && pool.Contains(feet)) level = pool.Level;
        return level;
    }

    internal float ContactDepth(Vector3 feet, float waterLevel, bool grounded)
    {
        float depth = waterLevel - feet.y;
        // The controller's skin clearance can exceed the depth of a path puddle.
        // Resolve that narrow band against the actual surface supporting the boot.
        if (grounded && Mathf.Abs(depth) < .065f &&
            Physics.Raycast(feet + Vector3.up * .085f, Vector3.down, out var hit, .16f,
                Physics.DefaultRaycastLayers, QueryTriggerInteraction.Ignore))
            depth = waterLevel - hit.point.y;
        return Mathf.Max(0f, depth);
    }

    internal BenSongFootsteps.Surface FootSurface(Vector3 feet)
    {
        // Sample only when a foot actually lands. Decks above water sound like timber.
        if (Physics.Raycast(feet + Vector3.up * .24f, Vector3.down, out var hit, .62f,
            Physics.DefaultRaycastLayers, QueryTriggerInteraction.Ignore) && !hit.transform.IsChildOf(transform))
        {
            for (var part = hit.transform; part; part = part.parent)
                if (part.name == "Nha_la_Tripo" || part.name == "Jetty_Platform" ||
                    part.name == "Damaged_Bridge" || part.name == "Sampan") return BenSongFootsteps.Surface.Wood;
        }
        float track = 2.47f + .67f * Mathf.Sin(-feet.x * .30f + 1.12f) + .26f * Mathf.Sin(-feet.x * .58f - .2f);
        return Mathf.Abs(feet.x) < 30f && Mathf.Abs(feet.z - track) < 1.3f
            ? BenSongFootsteps.Surface.Dirt : BenSongFootsteps.Surface.Grass;
    }

    public bool IsLookingAtBasket(Transform eye)
    {
        if (!basket) return false;
        var delta = basket.bounds.center - eye.position;
        if (delta.sqrMagnitude > 2.6f * 2.6f || Vector3.Dot(eye.forward, delta.normalized) < .93f) return false;
        return Physics.Linecast(eye.position, basket.bounds.center, out var hit, Physics.DefaultRaycastLayers,
            QueryTriggerInteraction.Ignore) && hit.collider == basket;
    }
}
