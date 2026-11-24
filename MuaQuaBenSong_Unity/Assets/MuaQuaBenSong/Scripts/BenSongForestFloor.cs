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
                for (int i = 0; i < batch.plants.Length; i++)
                {
                    var plant = batch.plants[i];
                    batch.matrices[i] = localToWorld * Matrix4x4.TRS(plant.foot,
                        Quaternion.Euler(0, plant.yaw, 0), Vector3.one * plant.scale);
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
            GeometryUtility.CalculateFrustumPlanes(camera, planes);
            foreach (var tile in tiles)
            {
                var bounds = tile.worldBounds;
                if (!GeometryUtility.TestPlanesAABB(planes, bounds)) continue;
                float distanceSq = bounds.SqrDistance(camera.transform.position);
                if (camera.orthographic ? camera.orthographicSize > 110f : distanceSq > 78f * 78f) continue;
                bool near = camera.orthographic ? camera.orthographicSize < 13f : distanceSq < 13f * 13f;
                foreach (var batch in tile.batches)
                {
                    var form = forms[batch.form];
                    var mesh = near ? form.near : form.far;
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
                    for (int i = 0; i < batch.matrices.Length; i += 256)
                        Graphics.RenderMeshInstanced(parameters, mesh, 0, batch.matrices,
                            Mathf.Min(256, batch.matrices.Length - i), i);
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
