using System;
using System.Collections.Generic;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering.HighDefinition;
using UnityEngine.SceneManagement;

// The individual blades already have photographed UVs and per-blade vertex colours.
// Bake each blade's atlas column into the prefab mesh once; all trees share the result.
public static class BenSongCanopySurface
{
    const string Art = "Assets/MuaQuaBenSong/Art/Vegetation/";
    const string Surfaces = Art + "Canopy/";
    const string Prefabs = "Assets/MuaQuaBenSong/Prefabs/Vegetation/";
    const string Sheaths = Surfaces + "Tripo_BasalSheaths.glb";

    static Texture2D Map(string file)
    {
        var map = AssetDatabase.LoadAssetAtPath<Texture2D>(Surfaces + file + ".png");
        if (!map) throw new InvalidOperationException("Missing canopy texture: " + file);
        return map;
    }

    static Material LeafMaterial(string model, string slot, string colour, float roughness)
    {
        var source = AssetDatabase.LoadAllAssetsAtPath(Art + model + ".glb")
            .OfType<Material>().Single(m => m.name == slot);
        var path = Surfaces + slot + ".mat";
        var material = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (!material)
        {
            material = new Material(source) { name = slot };
            AssetDatabase.CreateAsset(material, path);
        }
        if (!material.HasProperty("baseColorTexture"))
            throw new InvalidOperationException("Unexpected foliage shader: " + material.shader.name);
        var baseMap = Map(colour);
        bool changed = material.GetTexture("baseColorTexture") != baseMap
            || !Mathf.Approximately(material.GetFloat("roughnessFactor"), roughness)
            || !material.enableInstancing;
        material.SetTexture("baseColorTexture", baseMap);
        material.SetFloat("roughnessFactor", roughness);
        material.enableInstancing = true;
        if (slot == "banana_blade")
        {
            var normal = Map("Banana_Normal");
            var mask = Map("Banana_Roughness");
            var uvTransform = source.GetVector("baseColorTexture_ST");
            changed |= material.GetTexture("normalTexture") != normal
                || material.GetTexture("metallicRoughnessTexture") != mask
                || !Mathf.Approximately(material.GetFloat("normalTexture_scale"), .72f)
                || material.GetVector("normalTexture_ST") != uvTransform
                || material.GetVector("metallicRoughnessTexture_ST") != uvTransform;
            material.SetTexture("normalTexture", normal);
            material.SetTexture("metallicRoughnessTexture", mask);
            material.SetFloat("normalTexture_scale", .72f);
            material.SetVector("normalTexture_ST", uvTransform);
            material.SetVector("metallicRoughnessTexture_ST", uvTransform);
        }
        if (changed)
        {
            EditorUtility.SetDirty(material);
            AssetDatabase.SaveAssetIfDirty(material);
        }
        return material;
    }

    static void MapBananaBlades(Mesh mesh, int leafSlot, int level)
    {
        var uv = mesh.uv;
        var colours = mesh.colors;
        if (uv.Length != mesh.vertexCount || colours.Length != mesh.vertexCount)
            throw new InvalidOperationException("Banana atlas requires UV0 and per-blade vertex colours.");
        foreach (int index in new HashSet<int>(mesh.GetIndices(leafSlot)))
        {
            // Level 2 merges blades at subpixel distances. Use a single intact blade
            // there to keep triangles crossing two former leaves within the same tile.
            var tint = colours[index];
            int column = level < 2
                ? (Mathf.RoundToInt(tint.r * 255f) * 17 + Mathf.RoundToInt(tint.g * 255f) * 7
                    + Mathf.RoundToInt(tint.b * 255f) * 3) % 4
                : 0;
            uv[index].x = (column + Mathf.Clamp(uv[index].x, .002f, .998f)) * .25f;
        }
        mesh.uv = uv;
        if (mesh.tangents.Length != mesh.vertexCount) mesh.RecalculateTangents();
    }

    static Mesh BakeBananaMesh(MeshFilter filter, int? leafSlot, int level)
    {
        var imported = PrefabUtility.GetCorrespondingObjectFromOriginalSource(filter);
        if (!imported) throw new InvalidOperationException("Cannot locate original banana mesh.");
        var source = imported.sharedMesh;
        string name = (leafSlot.HasValue ? "Banana_LOD" : "TripoBanana_LOD") + level;
        var path = Surfaces + name + ".asset";
        var revision = leafSlot.HasValue ? "CanopyHinges2_" : "TripoHinges2_" + AssetDatabase.GetAssetDependencyHash(Sheaths);
        var hash = revision + AssetDatabase.GetAssetDependencyHash(AssetDatabase.GetAssetPath(source));
        var saved = AssetDatabase.LoadAssetAtPath<Mesh>(path);
        if (saved && AssetDatabase.GetLabels(saved).Contains(hash)) return saved;
        var mesh = UnityEngine.Object.Instantiate(source);
        mesh.name = name;
        if (leafSlot.HasValue) MapBananaBlades(mesh, leafSlot.Value, level);
        else
        {
            var folds = AssetDatabase.LoadAllAssetsAtPath(Sheaths).OfType<Mesh>()
                .Single(m => m.name == "TripoSheath_LOD" + level);
            BenSongBananaBase.Sculpt(mesh);
            BenSongBananaBase.AppendSheaths(mesh, folds);
        }
        if (saved)
        {
            EditorUtility.CopySerialized(mesh, saved);
            UnityEngine.Object.DestroyImmediate(mesh);
        }
        else
        {
            saved = mesh;
            AssetDatabase.CreateAsset(saved, path);
        }
        // Update the resident mesh itself: CopySerialized can leave its old GPU
        // vertex layout active even when the serialized UV data is correct.
        BenSongLeafHinges.Apply(saved, leafSlot.HasValue ? "banana_clump" : "Chuoi_Tripo_LOD",
            new List<int> { leafSlot ?? 0 });
        saved.UploadMeshData(false);
        EditorUtility.SetDirty(saved);
        AssetDatabase.SetLabels(saved, new[] { hash });
        AssetDatabase.SaveAssetIfDirty(saved);
        return saved;
    }

    static Material DrySheathMaterial(Material hero)
    {
        const string path = Surfaces + "Tripo_DrySheath.mat";
        var mat = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (!mat)
        {
            var source = AssetDatabase.LoadAssetAtPath<Material>(Art + "Wind/banana_clump/banana_stem.mat");
            if (!source) throw new InvalidOperationException("Banana sheath scan is missing.");
            mat = new Material(source) { name = "Tripo_DrySheath" };
            mat.SetColor("baseColorFactor", new Color(.98f, .78f, .62f, 1f));
            mat.SetFloat("roughnessFactor", .87f);
            AssetDatabase.CreateAsset(mat, path);
        }
        if (hero.HasProperty("_BenSongWind") && mat.GetVector("_BenSongWind") != hero.GetVector("_BenSongWind"))
        {
            mat.SetVector("_BenSongWind", hero.GetVector("_BenSongWind"));
            EditorUtility.SetDirty(mat);
            AssetDatabase.SaveAssetIfDirty(mat);
        }
        return mat;
    }

    static void Bind(string model, params Material[] surfaces)
    {
        string path = Prefabs + model + ".prefab";
        var prefab = PrefabUtility.LoadPrefabContents(path);
        try
        {
            var lods = prefab.GetComponent<LODGroup>().GetLODs();
            bool changed = false;
            for (int level = 0; level < lods.Length; level++)
            foreach (var renderer in lods[level].renderers)
            {
                var materials = renderer.sharedMaterials;
                int blade = Array.FindIndex(materials, mat => mat.name == "banana_blade");
                if (blade >= 0 || model == "Chuoi_Tripo_LOD")
                {
                    var filter = renderer.GetComponent<MeshFilter>();
                    var mesh = BakeBananaMesh(filter, blade >= 0 ? (int?)blade : null, level);
                    if (filter.sharedMesh != mesh)
                    {
                        filter.sharedMesh = mesh;
                        PrefabUtility.RecordPrefabInstancePropertyModifications(filter);
                        changed = true;
                    }
                }
                bool slotsChanged = false;
                if (model == "Chuoi_Tripo_LOD")
                {
                    var dry = DrySheathMaterial(materials[0]);
                    if (materials.Length != 2 || materials[1] != dry)
                    {
                        materials = new[] { materials[0], dry };
                        slotsChanged = true;
                    }
                }
                for (int slot = 0; slot < materials.Length; slot++)
                {
                    var replacement = Array.Find(surfaces, m => m.name == materials[slot].name);
                    if (!replacement) continue;
                    if (materials[slot] == replacement) continue;
                    materials[slot] = replacement;
                    slotsChanged = true;
                }
                if (!slotsChanged) continue;
                renderer.sharedMaterials = materials;
                PrefabUtility.RecordPrefabInstancePropertyModifications(renderer);
                changed = true;
            }
            if (changed) PrefabUtility.SaveAsPrefabAsset(prefab, path);
        }
        finally { PrefabUtility.UnloadPrefabContents(prefab); }
    }

    public static void BindIndividualLeaves()
    {
        const string materialName = "Bần · twigs and broad foliage";
        var mesh = AssetDatabase.LoadMainAssetAtPath(Surfaces + "BanIndividualSprays.banleaves") as Mesh;
        var painted = AssetDatabase.LoadAllAssetsAtPath(Surfaces + "BanIndividualSprays.banleaves").OfType<Mesh>()
            .Single(m => m.name == BenSongWoodyLeafImporter.PaintedCrown);
        var texture = Map("BanIndividualLeaves");
        if (!mesh || mesh.subMeshCount != 1) throw new InvalidOperationException("Missing individual bần crown.");
        var source = AssetDatabase.LoadAssetAtPath<Material>(Art + "Wind/ban_chua/" + materialName + ".mat");
        const string materialPath = Surfaces + "BanIndividualLeaves.mat";
        var material = AssetDatabase.LoadAssetAtPath<Material>(materialPath);
        if (!material)
        {
            material = new Material(source) { name = "BanIndividualLeaves" };
            AssetDatabase.CreateAsset(material, materialPath);
        }
        // Use the same lighting and wind profile on the two adjacent detail tiers.
        material.shader = source.shader;
        material.CopyPropertiesFromMaterial(source);
        material.SetTexture("baseColorTexture", texture);
        // An individual blade has distinct upper and lower surfaces.
        material.SetFloat("_DoubleSidedNormalMode", 0f); // HDRP Flip
        HDMaterial.ValidateMaterial(material);
        material.enableInstancing = true;
        material.SetShaderPassEnabled("MotionVectors", true);
        EditorUtility.SetDirty(material);
        AssetDatabase.SaveAssetIfDirty(material);

        string prefabPath = Prefabs + "ban_chua.prefab";
        var tree = PrefabUtility.LoadPrefabContents(prefabPath);
        try
        {
            var target = tree.GetComponent<LODGroup>().GetLODs()[0].renderers
                .Single(r => r.sharedMaterial && r.sharedMaterial.name == materialName).GetComponent<MeshFilter>();
            var close = tree.GetComponent<BenSongCloseCanopy>();
            if (!close) close = tree.AddComponent<BenSongCloseCanopy>();
            if (close.Bind(target, mesh, painted, material, SprayCenters(target.sharedMesh)))
                PrefabUtility.SaveAsPrefabAsset(tree, prefabPath);
        }
        finally { PrefabUtility.UnloadPrefabContents(tree); }
    }

    // Half the sprays cover the whole crown, even where several trees overlap.
    // Use the existing attachment channel to collect one point per curved spray.
    static Vector3[] SprayCenters(Mesh mesh)
    {
        using var source = MeshUtility.AcquireReadOnlyMeshData(mesh);
        var data = source[0];
        using var points = new Unity.Collections.NativeArray<Vector3>(data.vertexCount, Unity.Collections.Allocator.Temp);
        using var pivots = new Unity.Collections.NativeArray<Vector4>(data.vertexCount, Unity.Collections.Allocator.Temp);
        using var uv = new Unity.Collections.NativeArray<Vector2>(data.vertexCount, Unity.Collections.Allocator.Temp);
        data.GetVertices(points);
        data.GetUVs(2, pivots);
        data.GetUVs(0, uv);
        var sprays = new Dictionary<Vector3, Bounds>();
        for (int i = 0; i < points.Length; i++)
        {
            if (pivots[i].w < 2f) continue;
            // Ignore the interpolated near-detail vertices between the original
            // 2 x 3 card cells: their floating-point pivot is rounded differently.
            float u = uv[i].x * 2f, v = uv[i].y * 3f;
            if (Mathf.Abs(u - Mathf.Round(u)) > 1e-5f || Mathf.Abs(v - Mathf.Round(v)) > 1e-5f) continue;
            Vector3 key = pivots[i];
            if (!sprays.TryGetValue(key, out var bounds)) bounds = new Bounds(points[i], Vector3.zero);
            bounds.Encapsulate(points[i]);
            sprays[key] = bounds;
        }
        if (sprays.Count == 0) throw new InvalidOperationException("Missing bần spray positions.");
        return sprays.Values.Where((_, index) => index % 2 == 0).Select(bounds => bounds.center).ToArray();
    }

    public static void Apply(Scene scene)
    {
        Bind("banana_clump", LeafMaterial("banana_clump", "banana_blade", "Banana_Colour", 1f));
        Bind("Chuoi_Tripo_LOD");
        Bind("coconut_palm", LeafMaterial("coconut_palm", "palm_pinna", "Palm_Green", .53f),
            LeafMaterial("coconut_palm", "dry_pinna", "Palm_Dry", .80f));
        BindIndividualLeaves();
    }
}

// Sculpt the three pseudostems on a copy of the imported Tripo mesh. The original
// folds, painted fibres, UV seams and canopy remain shared with the source model.
internal static class BenSongBananaBase
{
    // Centres and radii measured on the imported cross section 3.5 cm above
    // the foot in its normalized model coordinates (Unity mirrors the GLB X).
    static readonly Vector3[] Stems = {
        new(.018f, .002f, .034f), new(.042f, .057f, .035f), new(-.016f, .082f, .019f)
    };
    const float Rim = .16f;

    public static void AppendSheaths(Mesh mesh, Mesh source)
    {
        var folds = UnityEngine.Object.Instantiate(source);
        try
        {
            Sculpt(folds);
            int offset = mesh.vertexCount;
            var originalTriangles = mesh.GetTriangles(0);
            var normals = mesh.normals.Concat(folds.normals).ToArray();
            var tangents = mesh.tangents.Concat(folds.tangents).ToArray();
            var uv = mesh.uv.Concat(folds.uv).ToArray();
            mesh.vertices = mesh.vertices.Concat(folds.vertices).ToArray();
            mesh.normals = normals;
            mesh.tangents = tangents;
            mesh.uv = uv;
            mesh.subMeshCount = 2;
            mesh.SetTriangles(originalTriangles, 0, false);
            mesh.SetTriangles(folds.triangles.Select(i => i + offset).ToArray(), 1);
            mesh.RecalculateBounds();
        }
        finally { UnityEngine.Object.DestroyImmediate(folds); }
    }

    static Vector3 Corm(Vector3 p)
    {
        float down = Mathf.Clamp01(1f - p.y / Rim);
        if (down == 0f) return p;
        Vector2 shift = Vector2.zero;
        float weight = 0f;
        for (int i = 0; i < Stems.Length; i++)
        {
            var stem = Stems[i];
            var radial = new Vector2(p.x - stem.x, p.z - stem.y);
            float distance = radial.sqrMagnitude / (stem.z * stem.z);
            // A soft assignment keeps the joined rim continuous between stems.
            float w = Mathf.Exp(-1.3f * distance);
            float a = Mathf.Atan2(radial.y, radial.x);
            float fold = .5f + .5f * Mathf.Cos(4f * a + 2.4f * i + .93f * down);
            float spread = .22f + .25f*fold*fold*fold + .05f*Mathf.Sin(3f*a + i);
            shift += w * spread * radial;
            weight += w;
        }
        // The stems sprout from a common corm. Its gentle expansion keeps the
        // surface between adjacent stalks from folding back on itself.
        var cluster = .35f * new Vector2(p.x - .019f, p.z - .048f);
        shift = down * down * (cluster + shift / Mathf.Max(weight, 1e-7f));
        return new Vector3(p.x + shift.x, p.y - .065f*down*down*down, p.z + shift.y);
    }

    public static void Sculpt(Mesh mesh)
    {
        var vertices = mesh.vertices;
        var normals = mesh.normals;
        var tangents = mesh.tangents;
        if (tangents.Length != vertices.Length)
        {
            mesh.RecalculateTangents();
            tangents = mesh.tangents;
        }
        const float step = .0001f;
        for (int i = 0; i < vertices.Length; i++)
        {
            var p = vertices[i];
            if (p.y >= Rim) continue;
            // Transform the original normal/tangent basis by the local deformation,
            // keeping split material/UV vertices continuous on the three stems.
            var dx = Corm(p + Vector3.right*step) - Corm(p - Vector3.right*step);
            var dy = Corm(p + Vector3.up*step) - Corm(p - Vector3.up*step);
            var dz = Corm(p + Vector3.forward*step) - Corm(p - Vector3.forward*step);
            dx /= 2f*step;
            dy /= 2f*step;
            dz /= 2f*step;
            var n = normals[i];
            n = (Vector3.Cross(dy,dz)*n.x + Vector3.Cross(dz,dx)*n.y + Vector3.Cross(dx,dy)*n.z).normalized;
            var t = tangents[i];
            Vector3 direction = dx*t.x + dy*t.y + dz*t.z;
            direction = Vector3.ProjectOnPlane(direction, n).normalized;
            vertices[i] = Corm(p);
            normals[i] = n;
            tangents[i] = new Vector4(direction.x, direction.y, direction.z, t.w);
        }
        mesh.vertices = vertices;
        mesh.normals = normals;
        mesh.tangents = tangents;
        mesh.RecalculateBounds();
    }
}
