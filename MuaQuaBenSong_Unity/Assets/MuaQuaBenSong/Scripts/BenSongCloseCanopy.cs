using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

// Swap only the crown mesh on the existing, instanced LOD0 renderer.
[DisallowMultipleComponent]
public sealed class BenSongCloseCanopy : MonoBehaviour
{
    [SerializeField] MeshFilter crown;
    [SerializeField] Mesh individualLeaves;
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
    bool showingLeaves;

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
        SetLeaves(false);
        trees.Remove(this);
        needsRefresh = true;
        if (trees.Count == 0)
        {
            RenderPipelineManager.beginCameraRendering -= SelectNearCrowns;
            lastCamera = null;
        }
    }

    void SetLeaves(bool show)
    {
        if (showingLeaves == show) return;
        showingLeaves = show;
        if (!crown || !crownRenderer) return;
        crown.sharedMesh = show ? individualLeaves : ordinaryMesh;
        crownRenderer.sharedMaterial = show ? leafMaterial : ordinaryMaterial;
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
        foreach (var tree in trees)
            tree.SetLeaves(tree.HasCloseSpray(eye));
    }

    bool HasCloseSpray(Vector3 eye)
    {
        // Three overlapping crown bounds can all contain the camera. Check
        // photographed branch positions so every visible foreground tree qualifies.
        float rangeSquared = showingLeaves ? 25f : 16f;
        if (crownBounds.SqrDistance(eye) > rangeSquared || !GeometryUtility.TestPlanesAABB(planes, crownBounds))
            return false;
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
    public bool Bind(MeshFilter target, Mesh leaves, Material material, Vector3[] centers)
    {
        if (crown == target && individualLeaves == leaves && leafMaterial == material
            && System.Linq.Enumerable.SequenceEqual(sprayCenters ?? System.Array.Empty<Vector3>(), centers)) return false;
        crown = target;
        individualLeaves = leaves;
        leafMaterial = material;
        sprayCenters = centers;
        return true;
    }
#endif
}
