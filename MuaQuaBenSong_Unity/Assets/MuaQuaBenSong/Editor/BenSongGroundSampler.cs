using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

// Samples the rendered land mesh, including the four outer floodplain sections.
internal sealed class BenSongGroundSampler : IDisposable
{
    readonly List<GameObject> temporary = new();
    readonly List<MeshCollider> land = new();

    public BenSongGroundSampler(Scene scene)
    {
        var landscape = scene.GetRootGameObjects().Single(o => o.name == "Bờ sông, ruộng và nền đất");
        try
        {
            foreach (var filter in landscape.GetComponentsInChildren<MeshFilter>())
            {
                if (!filter.name.StartsWith("Terrain", StringComparison.OrdinalIgnoreCase)
                    && !filter.name.StartsWith("Floodplain_", StringComparison.OrdinalIgnoreCase)) continue;
                if (!filter.sharedMesh) continue;
                var collider = filter.GetComponent<MeshCollider>();
                if (!collider || !collider.enabled || collider.sharedMesh != filter.sharedMesh)
                {
                    var proxy = new GameObject("Ground sampling");
                    temporary.Add(proxy);
                    proxy.transform.SetParent(filter.transform, false);
                    collider = proxy.AddComponent<MeshCollider>();
                    collider.sharedMesh = filter.sharedMesh;
                }
                land.Add(collider);
            }
            if (land.Count == 0) throw new InvalidOperationException("No riverside land meshes found.");
            Physics.SyncTransforms();
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public bool TryGround(float x, float z, out Vector3 point)
    {
        return TryGround(x, z, out point, out _);
    }

    public bool TryGround(float x, float z, out Vector3 point, out Vector3 normal)
    {
        foreach (var collider in land)
        {
            var bounds = collider.bounds;
            if (x < bounds.min.x || x > bounds.max.x || z < bounds.min.z || z > bounds.max.z) continue;
            var ray = new Ray(new Vector3(x, bounds.max.y + 1f, z), Vector3.down);
            if (!collider.Raycast(ray, out var hit, bounds.size.y + 2f)) continue;
            point = hit.point;
            normal = hit.normal;
            return true;
        }
        point = normal = default;
        return false;
    }

    public void Dispose()
    {
        foreach (var proxy in temporary) if (proxy) Object.DestroyImmediate(proxy);
        temporary.Clear();
    }
}
