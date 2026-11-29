using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Unity.Collections;
using UnityEditor;
using UnityEditor.AssetImporters;
using UnityEngine;
using UnityEngine.Rendering;

// The small source file describes one photographed spray. The importer lays
// its separate leaves along every existing twig of the high-quality bần mesh.
[ScriptedImporter(3, "banleaves")]
internal sealed class BenSongWoodyLeafImporter : ScriptedImporter
{
    const string Source = "Assets/MuaQuaBenSong/Art/Vegetation/ban_chua.glb";
    internal const string PaintedCrown = "Fine broadleaf sprays with blade tips";
    struct Mark
    {
        public Vector2 location, uv, petiole, tip;
        public float flex, lift;
    }

    static Vector2 ReadPair(BinaryReader reader) => new Vector2(reader.ReadSingle(), reader.ReadSingle());

    static void ReadTemplate(string path, out Mark[] marks, out ushort[] triangles)
    {
        using var reader = new BinaryReader(File.OpenRead(path));
        if (reader.ReadUInt32() != 0x44414c42 || reader.ReadInt32() != 1)
            throw new InvalidDataException("Unknown bần leaf template.");
        marks = new Mark[reader.ReadInt32()];
        triangles = new ushort[reader.ReadInt32() * 3];
        int blades = reader.ReadInt32();
        if (blades == 0) throw new InvalidDataException("The twig has no blades.");
        for (int i = 0; i < marks.Length; i++) marks[i] = new Mark {
            location = ReadPair(reader), uv = ReadPair(reader), petiole = ReadPair(reader), tip = ReadPair(reader),
            flex = reader.ReadSingle(), lift = reader.ReadSingle()
        };
        for (int i = 0; i < triangles.Length; i++) triangles[i] = reader.ReadUInt16();
    }

    // Barycentric samples on the original 2 × 3 triangle grid. The photo uses
    // downward Y, while glTFast imports Unity UV0 in bottom-up orientation.
    readonly struct Sample
    {
        readonly int a, b, c;
        readonly float u, v;
        public Sample(Vector2 point)
        {
            float x = point.x * 2f, y = (1f-point.y) * 3f;
            int column = Mathf.Clamp(Mathf.FloorToInt(x),0,1);
            int row = Mathf.Clamp(Mathf.FloorToInt(y),0,2);
            a = row * 3 + column;
            float dx = x-column, dy = y-row;
            if (dx+dy <= 1)
            {
                b = a+1; c = a+3; u = dx; v = dy;
            }
            else
            {
                a += 4;
                b = a-1; c = a-3; u = 1-dx; v = 1-dy;
            }
        }
        public Vector3 At(Vector3[] grid) => grid[a]+u*(grid[b]-grid[a])+v*(grid[c]-grid[a]);
    }

    sealed class Twig
    {
        public readonly Vector3[] points = new Vector3[12], normals = new Vector3[12];
        public int gridMask;
    }

    // Turn each blade about its own petiole. Its stem and neighbours keep their
    // original attachments even when a spray is seen directly from the side.
    static Quaternion RestRotation(Vector3 midrib, Vector3 baseNormal, Vector2 photoRoot, Vector3 twigRoot)
    {
        float phase = Vector2.Dot(photoRoot, new Vector2(31.7f, 19.3f))
            + Vector3.Dot(twigRoot, new Vector3(2.3f, 4.1f, 3.7f));
        Vector3 across = Vector3.Cross(midrib, baseNormal);
        float pitch = 30f * Mathf.Sin(phase);
        float roll = 38f * Mathf.Sin(1.61f * phase + 1.2f);
        return Quaternion.AngleAxis(pitch, across) * Quaternion.AngleAxis(roll, midrib);
    }

    // The ordinary LOD0 also has interpolated leaf controls. Its twelve exact
    // authored grid corners still identify the original curved surface.
    static Dictionary<Vector3,Twig> Twigs(Mesh mesh)
    {
        using var chunks = MeshUtility.AcquireReadOnlyMeshData(mesh);
        var data = chunks[0];
        int count = data.vertexCount;
        using var points = new NativeArray<Vector3>(count,Allocator.Temp);
        using var normals = new NativeArray<Vector3>(count,Allocator.Temp);
        using var uv = new NativeArray<Vector2>(count,Allocator.Temp);
        using var roots = new NativeArray<Vector4>(count,Allocator.Temp);
        data.GetVertices(points); data.GetNormals(normals);
        data.GetUVs(0,uv); data.GetUVs(2,roots);
        var twigs = new Dictionary<Vector3,Twig>();
        for (int i = 0; i < count; i++)
        {
            var gridPos = Vector2.Scale(uv[i],new Vector2(2,3));
            int x = Mathf.RoundToInt(gridPos.x), y = Mathf.RoundToInt(gridPos.y);
            if (Mathf.Abs(gridPos.x-x) > 1e-5f || Mathf.Abs(gridPos.y-y) > 1e-5f) continue;
            if (x<0 || x>2 || y<0 || y>3 || roots[i].w<2f) continue;
            Vector3 pivot = roots[i];
            if (!twigs.TryGetValue(pivot, out var twig))
                twigs.Add(pivot,twig = new Twig());
            int n = y*3+x;
            twig.points[n] = points[i]; twig.normals[n] = normals[i];
            twig.gridMask |= 1 << n;
        }
        if (twigs.Count == 0 || twigs.Values.Any(t => t.gridMask != (1 << 12)-1))
            throw new InvalidDataException("The bần spray source no longer has complete 2 × 3 photo grids.");
        return twigs;
    }

    public override void OnImportAsset(AssetImportContext context)
    {
        context.DependsOnArtifact(Source);
        context.DependsOnSourceAsset(BenSongPaintedLeafSprays.RecipePath);
        context.DependsOnSourceAsset(BenSongPaintedLeafSprays.SourcePath);
        var plant = AssetDatabase.LoadAssetAtPath<GameObject>(Source);
        var source = plant.GetComponentsInChildren<MeshRenderer>(true)
            .Single(renderer => renderer.sharedMaterials.Any(m => m && m.name == "Bần · twigs and broad foliage"))
            .GetComponent<MeshFilter>().sharedMesh;
        var twigs = Twigs(source);
        // All tiers use the same cupped sprays. Only the intermediate mesh
        // needs extra vertices for the flutter of individual tips in the photo.
        var painted = new Mesh { name = PaintedCrown };
        BenSongGroundCover.CopyBuffers(source, painted);
        BenSongPaintedLeafSprays.Refine(painted, "ban_chua", new List<int> { 0 });
        painted.UploadMeshData(true);
        context.AddObjectToAsset("painted-sprays", painted);
        ReadTemplate(context.assetPath, out var marks, out var faces);
        int size = marks.Length * twigs.Count;
        var points = new Vector3[size];
        var normals = new Vector3[size];
        var tangents = new Vector4[size];
        var uv = new Vector2[size];
        var sprayRoots = new Vector4[size];
        var bladeRoots = new Vector4[size];
        var triangles = new int[twigs.Count * faces.Length];
        var location = marks.Select(m => new Sample(m.location)).ToArray();
        var root = marks.Select(m => new Sample(m.petiole)).ToArray();
        var end = marks.Select(m => new Sample(m.tip)).ToArray();
        int first = 0, next = 0;
        float longestBlade = 0f;
        foreach (var entry in twigs)
        {
            var twig = entry.Value;
            var pivot = entry.Key;
            for (int i = 0; i < marks.Length; i++)
            {
                int n = first+i;
                var mark = marks[i];
                var normal = location[i].At(twig.normals).normalized;
                points[n] = location[i].At(twig.points);
                normals[n] = normal;
                uv[n] = new Vector2(mark.uv.x,1f-mark.uv.y);
                float parentFlex = 1f-mark.location.y;
                if (mark.flex >= 0)
                {
                    var petiole = root[i].At(twig.points);
                    var axis = end[i].At(twig.points)-petiole;
                    float length = axis.magnitude;
                    longestBlade = Mathf.Max(longestBlade,length);
                    var tangent = axis.normalized;
                    var rotation = RestRotation(tangent, root[i].At(twig.normals), mark.petiole, pivot);
                    points[n] = petiole + rotation * (points[n] - petiole + normal * (length*mark.lift));
                    normals[n] = rotation * normal;
                    tangent = rotation * tangent;
                    tangents[n] = new Vector4(tangent.x,tangent.y,tangent.z,1);
                    bladeRoots[n] = new Vector4(petiole.x,petiole.y,petiole.z,32f+mark.flex);
                    parentFlex = 1f-mark.petiole.y;
                }
                else
                {
                    var tangent = (twig.points[9]-twig.points[0]).normalized;
                    tangents[n] = new Vector4(tangent.x,tangent.y,tangent.z,1);
                }
                sprayRoots[n] = new Vector4(pivot.x,pivot.y,pivot.z,2f+Mathf.Clamp01(parentFlex));
            }
            // Source photo Y points down. Following UV winding of the imported
            // glTF (its X axis was reflected) keeps all front faces and normals.
            bool reverse = Vector3.Dot(Vector3.Cross(twig.points[1]-twig.points[0],
                twig.points[3]-twig.points[0]),twig.normals[0]) > 0;
            foreach (var triangle in faces) triangles[next++] = first+triangle;
            if (reverse)
                for (int j = next-faces.Length; j < next; j+=3)
                    (triangles[j+1], triangles[j+2]) = (triangles[j+2], triangles[j+1]);
            first += marks.Length;
        }
        // Let the cupped photographic blades catch light across their surface;
        // blend their true rest normals with the curved crown's smooth shading.
        var surfaceNormals = new Vector3[size];
        for (int i = 0; i < triangles.Length; i+=3)
        {
            int a = triangles[i], b = triangles[i+1], c = triangles[i+2];
            if (bladeRoots[a].w < 32) continue;
            var face = Vector3.Cross(points[b]-points[a],points[c]-points[a]);
            if (Vector3.Dot(face,normals[a]) < 0) face = -face;
            surfaceNormals[a] += face; surfaceNormals[b] += face; surfaceNormals[c] += face;
        }
        for (int i = 0; i < size; i++)
            if (surfaceNormals[i].sqrMagnitude > 1e-14f)
                normals[i] = (normals[i]+.8f*surfaceNormals[i].normalized).normalized;
        var mesh = new Mesh {name="Individual bần leaves", indexFormat=IndexFormat.UInt32};
        mesh.SetVertices(points); mesh.SetNormals(normals); mesh.SetTangents(tangents);
        mesh.SetUVs(0,uv); mesh.SetUVs(2,sprayRoots); mesh.SetUVs(3,bladeRoots);
        mesh.SetTriangles(triangles,0,false);
        var bounds = source.bounds; bounds.Expand(2f*longestBlade); mesh.bounds = bounds;
        mesh.UploadMeshData(false);
        context.AddObjectToAsset("canopy",mesh); context.SetMainObject(mesh);
    }
}
