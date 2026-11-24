using System.Collections.Generic;
using UnityEngine;

// One opaque draw per patch. All three LODs use the same roots, blade directions,
// atlas and pigments so the plant keeps its shape as the camera moves past it.
internal static class BenSongGrassBladeMesh
{
    sealed class Geometry
    {
        readonly List<Vector3> positions = new();
        readonly List<Vector2> uv = new();
        readonly List<Color32> colors = new();
        readonly List<int> triangles = new();

        int Vertex(Vector3 point, float u, float v, Color pigment)
        {
            positions.Add(point);
            uv.Add(new Vector2(u, v));
            colors.Add(pigment);
            return positions.Count - 1;
        }

        void Triangle(int a, int b, int c)
        {
            triangles.Add(a);
            triangles.Add(b);
            triangles.Add(c);
        }

        public void Blade(Vector3 root, Vector3 outward, float height, float spread,
            float width, float twist, float bend, Color pigment, int atlasStrip, int lod)
        {
            bool folded = lod == 0;
            int rows = folded ? 3 : lod == 1 ? 2 : 1;
            int columns = folded ? 3 : 2;
            width *= folded ? 1f : lod == 1 ? 1.29f : 1.72f;
            int first = positions.Count;
            var side = Vector3.Cross(Vector3.up, outward);
            Vector3 Spine(float t) => root + Vector3.up * (height * (t - bend * t * t)) +
                outward * (spread * t * (.24f + .76f * t)) + side * (twist * spread * t * t);
            var baseColor = new Color(pigment.r * .65f, pigment.g * .68f, pigment.b * .60f);
            for (int row = 0; row < rows; row++)
            {
                float t = row == 0 ? 0 : row == 1 ? .48f : .80f;
                var center = Spine(t);
                var across = (side + outward * (.48f * twist * t)).normalized;
                float half = width * (1f - .87f * t);
                Color color = Color.Lerp(baseColor, pigment, Mathf.Min(1f, t * 1.55f));
                for (int col = 0; col < columns; col++)
                {
                    float s = col / (float)(columns - 1);
                    var p = center + across * ((s * 2f - 1f) * half);
                    if (folded && col == 1) p -= outward * (.34f * half);
                    Vertex(p, (atlasStrip + Mathf.Lerp(.06f, .94f, s)) * .25f, t, color);
                }
                if (row == 0) continue;
                for (int col = 0; col < columns - 1; col++)
                {
                    int a = first + (row - 1) * columns + col;
                    Triangle(a, a + 1, a + columns);
                    Triangle(a + 1, a + columns + 1, a + columns);
                }
            }
            int tip = Vertex(Spine(1), (atlasStrip + .5f) * .25f, 1, pigment);
            int end = first + (rows - 1) * columns;
            for (int col = 0; col < columns - 1; col++) Triangle(end + col, end + col + 1, tip);
        }

        public void SeedHead(Vector3 root, Vector3 outward, float height)
        {
            var side = Vector3.Cross(Vector3.up, outward);
            var top = root + Vector3.up * height + outward * (.16f * height);
            var neck = root + (top - root) * .75f - outward * (.022f * height);
            var straw = new Color(.91f, .91f, .72f);
            int a = Vertex(root - side * .0019f, .078f, 0, straw);
            int b = Vertex(root + side * .0019f, .172f, 0, straw);
            int c = Vertex(neck + side * .0011f, .168f, .75f, straw);
            int d = Vertex(neck - side * .0011f, .082f, .75f, straw);
            int tip = Vertex(top, .125f, 1, straw);
            Triangle(a, b, c);
            Triangle(a, c, d);
            Triangle(d, c, tip);
            for (int k = 0; k < 7; k++)
            {
                float t = (k + .2f) / 8f;
                var foot = Vector3.Lerp(neck, top, t);
                var axis = (side * (k % 2 == 0 ? 1 : -1) + outward * .29f).normalized;
                var apex = foot + axis * Mathf.Lerp(.014f, .005f, t) + Vector3.up * .020f;
                var breadth = Vector3.Cross(Vector3.up, axis) * Mathf.Lerp(.0037f, .0020f, t);
                var belly = Vector3.Lerp(foot, apex, .56f);
                int i = Vertex(foot, .87f, 0, straw);
                int j = Vertex(belly - breadth, .78f, .56f, straw);
                int m = Vertex(belly + breadth, .96f, .56f, straw);
                int n = Vertex(apex, .87f, 1, straw);
                Triangle(i, j, m);
                Triangle(j, n, m);
            }
        }

        public Mesh Finish(string name)
        {
            var mesh = new Mesh { name = name };
            mesh.SetVertices(positions);
            mesh.SetUVs(0, uv);
            mesh.SetColors(colors);
            mesh.SetTriangles(triangles, 0);
            mesh.RecalculateNormals();
            // Bent blades receive some light from the hemisphere above the turf.
            var normals = mesh.normals;
            for (int i = 0; i < normals.Length; i++)
                normals[i] = (normals[i] + Vector3.up * .43f).normalized;
            mesh.normals = normals;
            mesh.RecalculateTangents();
            return mesh;
        }
    }

    static float Range(System.Random rng, float a, float b) => Mathf.Lerp(a, b, (float)rng.NextDouble());
    static Vector3 Direction(float a) => new(Mathf.Cos(a), 0, Mathf.Sin(a));

    public static Mesh[] Build(string name, int seed, int tuftCount, float radius)
    {
        var rng = new System.Random(seed);
        var levels = new[] { new Geometry(), new Geometry(), new Geometry() };
        for (int tuft = 0; tuft < tuftCount; tuft++)
        {
            float bearing = Range(rng, 0, 2 * Mathf.PI);
            float dist = tuft == 0 ? 0 : Mathf.Sqrt(Range(rng, 0, 1)) * radius;
            var crown = Vector3.Scale(Direction(bearing) * dist, new Vector3(1, 1, .82f));
            // Creeping grass at the margin opens the silhouette between tall clumps.
            bool creeping = tuft % 4 == 2;
            if (creeping) crown *= 1.18f;
            float stature = Range(rng, .63f, 1.19f) * (creeping ? .61f : 1f);
            float phase = Range(rng, 0, 2 * Mathf.PI);
            float pigmentShift = Range(rng, 0, 1);
            int bladeCount = rng.Next(17, 23);
            for (int i = 0; i < bladeCount; i++)
            {
                var ray = Direction(phase + i * 2.39996f + Range(rng, -.22f, .22f));
                var root = crown + ray * Range(rng, .006f, .063f);
                bool aging = i % 9 == 8;
                float height = stature * Range(rng, .24f, .45f) * (aging ? .74f : 1);
                float spread = stature * Range(rng, .088f, .22f) * (creeping ? 2.4f : 1f);
                float width = Range(rng, .0068f, .0148f);
                float twist = Range(rng, -.46f, .46f);
                float bend = Range(rng, .12f, aging ? .74f : .51f);
                var color = aging ? new Color(.95f, .89f, .79f) :
                    Color.Lerp(new Color(.82f, .90f, .77f), new Color(.99f, 1f, .92f), pigmentShift);
                color = Color.Lerp(color, Color.white, Range(rng, 0, .20f));
                int strip = aging ? 2 : (creeping || pigmentShift < .33f ? 1 : 0);
                levels[0].Blade(root, ray, height, spread, width, twist, bend, color, strip, 0);
                if (i < 10) levels[1].Blade(root, ray, height, spread, width, twist, bend, color, strip, 1);
                if (i < 4) levels[2].Blade(root, ray, height, spread, width, twist, bend, color, strip, 2);
            }
            if (tuft % 4 == 1) levels[0].SeedHead(crown, Direction(phase), stature * Range(rng, .43f, .51f));
        }
        return new[] { levels[0].Finish(name), levels[1].Finish(name + "_Mid"), levels[2].Finish(name + "_Far") };
    }
}
