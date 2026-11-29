using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

// Swap only the crown mesh on the existing, instanced LOD0 renderer.
[DisallowMultipleComponent]
public sealed class BenSongCloseCanopy : MonoBehaviour
{
    enum Detail { Ordinary, Painted, Individual }
    [SerializeField] MeshFilter crown;
    [SerializeField] Mesh individualLeaves;
    [SerializeField] Mesh paintedSprays;
    [SerializeField] Material leafMaterial;
    [SerializeField] Vector3[] sprayCenters;

    static readonly List<BenSongCloseCanopy> trees = new();
    static readonly Plane[] planes = new Plane[6];
    static Camera lastCamera;
    static Vector3 lastPosition, lastForward;
    static float lastFov;
    static bool needsRefresh;
    MeshRenderer crownRenderer;
    Mesh ordinaryMesh;
    Material ordinaryMaterial;
    Bounds crownBounds;
    Detail detail;

    void OnEnable()
    {
        if (!crown || !individualLeaves || !leafMaterial || sprayCenters == null || sprayCenters.Length == 0) return;
        crownRenderer = crown.GetComponent<MeshRenderer>();
        ordinaryMesh = crown.sharedMesh;
        ordinaryMaterial = crownRenderer.sharedMaterial;
        crownBounds = crownRenderer.bounds;
        if (trees.Count == 0) RenderPipelineManager.beginCameraRendering += SelectNearCrowns;
        trees.Add(this);
        needsRefresh = true;
    }

    void OnDisable()
    {
        SetDetail(Detail.Ordinary);
        trees.Remove(this);
        needsRefresh = true;
        if (trees.Count == 0)
        {
            RenderPipelineManager.beginCameraRendering -= SelectNearCrowns;
            lastCamera = null;
        }
    }

    void SetDetail(Detail next)
    {
        if (detail == next) return;
        detail = next;
        if (!crown || !crownRenderer) return;
        crown.sharedMesh = next switch {
            Detail.Individual => individualLeaves,
            Detail.Painted => paintedSprays,
            _ => ordinaryMesh
        };
        crownRenderer.sharedMaterial = next == Detail.Individual ? leafMaterial : ordinaryMaterial;
    }

    static void SelectNearCrowns(ScriptableRenderContext context, Camera camera)
    {
        if (!camera.CompareTag("MainCamera")) return;
        Vector3 eye = camera.transform.position;
        Vector3 forward = camera.transform.forward;
        if (!needsRefresh && lastCamera == camera && (eye - lastPosition).sqrMagnitude < .04f
            && Vector3.Dot(forward, lastForward) > .998f && Mathf.Abs(camera.fieldOfView - lastFov) < 1f) return;
        needsRefresh = false;
        lastCamera = camera;
        lastPosition = eye;
        lastForward = forward;
        lastFov = camera.fieldOfView;
        GeometryUtility.CalculateFrustumPlanes(camera, planes);
        // Preserve blade detail when a narrower field of view magnifies the bank.
        float zoom = Mathf.Clamp(Mathf.Tan(27f * Mathf.Deg2Rad) / Mathf.Tan(.5f * camera.fieldOfView * Mathf.Deg2Rad), 1f, 2.5f);
        foreach (var tree in trees)
            tree.SetDetail(tree.VisibleDetail(eye, zoom));
    }

    Detail VisibleDetail(Vector3 eye, float zoom)
    {
        float paintedRange = (detail == Detail.Ordinary ? 8f : 10f) * zoom;
        float boundsDistance = crownBounds.SqrDistance(eye);
        if (boundsDistance > paintedRange * paintedRange || !GeometryUtility.TestPlanesAABB(planes, crownBounds))
            return Detail.Ordinary;
        // Three overlapping crown bounds can all contain the camera. Check
        // photographed branch positions so every visible foreground tree qualifies.
        float rangeSquared = detail == Detail.Individual ? 25f : 16f;
        if (boundsDistance <= rangeSquared && HasCloseSpray(eye, rangeSquared)) return Detail.Individual;
        return paintedSprays ? Detail.Painted : Detail.Ordinary;
    }

    bool HasCloseSpray(Vector3 eye, float rangeSquared)
    {
        var matrix = crown.transform.localToWorldMatrix;
        foreach (var center in sprayCenters)
        {
            Vector3 p = matrix.MultiplyPoint3x4(center);
            if ((p - eye).sqrMagnitude > rangeSquared) continue;
            bool visible = true;
            foreach (var plane in planes)
            {
                if (plane.GetDistanceToPoint(p) >= -.30f) continue;
                visible = false;
                break;
            }
            if (visible) return true;
        }
        return false;
    }

#if UNITY_EDITOR
    public bool Bind(MeshFilter target, Mesh leaves, Mesh painted, Material material, Vector3[] centers)
    {
        if (crown == target && individualLeaves == leaves && paintedSprays == painted && leafMaterial == material
            && System.Linq.Enumerable.SequenceEqual(sprayCenters ?? System.Array.Empty<Vector3>(), centers)) return false;
        crown = target;
        individualLeaves = leaves;
        paintedSprays = painted;
        leafMaterial = material;
        sprayCenters = centers;
        return true;
    }
#endif
}
