using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

[ExecuteAlways]
public sealed class BenSongForestFloor : MonoBehaviour
{
    [Serializable]
    public struct Form
    {
        public Mesh near, far;
        public Material material;
    }

    [Serializable]
    public struct Plant
    {
        public Vector3 foot;
        public float yaw, scale;
    }

    [Serializable]
    public sealed class Batch
    {
        public int form;
        public Plant[] plants;
        [NonSerialized] public Matrix4x4[] matrices;
        [NonSerialized] public Matrix4x4[] half, quarter;
    }

    [Serializable]
    public sealed class Tile
    {
        public Bounds bounds;
        public Batch[] batches;
        [NonSerialized] public Bounds worldBounds;
    }

    public Form[] forms;
    public Tile[] tiles;
    readonly Plane[] planes = new Plane[6];
    Matrix4x4 lastTransform;
    bool ready;

    void OnEnable()
    {
        ready = false;
        RenderPipelineManager.beginContextRendering += Render;
    }

    void OnDisable() => RenderPipelineManager.beginContextRendering -= Render;

    void OnValidate() => ready = false;

    void Prepare(Matrix4x4 localToWorld)
    {
        foreach (var tile in tiles)
        {
            tile.worldBounds = GeometryUtility.CalculateBounds(Corners(tile.bounds), localToWorld);
            foreach (var batch in tile.batches)
            {
                batch.matrices = new Matrix4x4[batch.plants.Length];
                batch.half = new Matrix4x4[(batch.plants.Length + 1) / 2];
                batch.quarter = new Matrix4x4[(batch.plants.Length + 3) / 4];
                for (int i = 0; i < batch.plants.Length; i++)
                {
                    var plant = batch.plants[i];
                    var matrix = localToWorld * Matrix4x4.TRS(plant.foot,
                        Quaternion.Euler(0, plant.yaw, 0), Vector3.one * plant.scale);
                    batch.matrices[i] = matrix;
                    // Plant order is randomized within each individual colony. These nested
                    // subsets retain the same feet when transitioning to a sparser tier.
                    if ((i & 1) == 0) batch.half[i / 2] = matrix;
                    if ((i & 3) == 0) batch.quarter[i / 4] = matrix;
                }
            }
        }
        lastTransform = localToWorld;
        ready = true;
    }

    void Render(ScriptableRenderContext context, List<Camera> cameras)
    {
        if (tiles == null || forms == null || !SystemInfo.supportsInstancing) return;
        var toWorld = transform.localToWorldMatrix;
        if (!ready || toWorld != lastTransform) Prepare(toWorld);
        foreach (var camera in cameras)
        {
            if (!camera || (camera.cameraType != CameraType.Game && camera.cameraType != CameraType.SceneView)
                || (camera.cullingMask & (1 << gameObject.layer)) == 0) continue;
            var eye = camera.transform.position;
            bool orthographic = camera.orthographic;
            if (orthographic && camera.orthographicSize > 110f) continue;
            GeometryUtility.CalculateFrustumPlanes(camera, planes);
            foreach (var tile in tiles)
            {
                var bounds = tile.worldBounds;
                if (!GeometryUtility.TestPlanesAABB(planes, bounds)) continue;
                float distanceSq = bounds.SqrDistance(eye);
                if (!orthographic && distanceSq > 45f * 45f) continue;
                bool near = orthographic ? camera.orthographicSize < 13f : distanceSq < 8f * 8f;
                // The closest edge keeps plants by the camera detailed. The centre governs
                // distant density so the far side of a 13 m tile cannot extend each tier.
                float centerSq = (bounds.center - eye).sqrMagnitude;
                foreach (var batch in tile.batches)
                {
                    var form = forms[batch.form];
                    var mesh = near ? form.near : form.far;
                    var instances = !orthographic && centerSq > 36f * 36f ? batch.quarter :
                        !orthographic && centerSq > 27f * 27f ? batch.half : batch.matrices;
                    var parameters = new RenderParams(form.material)
                    {
                        camera = camera,
                        layer = gameObject.layer,
                        worldBounds = bounds,
                        receiveShadows = true,
                        shadowCastingMode = ShadowCastingMode.Off,
                        lightProbeUsage = LightProbeUsage.Off,
                        motionVectorMode = MotionVectorGenerationMode.Camera
                    };
                    // Stay below the per-draw limit on devices using both transform matrices.
                    for (int i = 0; i < instances.Length; i += 256)
                        Graphics.RenderMeshInstanced(parameters, mesh, 0, instances,
                            Mathf.Min(256, instances.Length - i), i);
                }
            }
        }
    }

    readonly Vector3[] corners = new Vector3[8];

    Vector3[] Corners(Bounds bounds)
    {
        var low = bounds.min;
        var high = bounds.max;
        for (int i = 0; i < 8; i++)
            corners[i] = new Vector3((i & 1) == 0 ? low.x : high.x, (i & 2) == 0 ? low.y : high.y,
                (i & 4) == 0 ? low.z : high.z);
        return corners;
    }
}
