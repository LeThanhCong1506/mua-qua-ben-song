using System;
using System.Linq;
using UnityEditor;
using UnityEngine;

public static class BenSongForestLeaves
{
    const string Folder = "Assets/MuaQuaBenSong/Art/Vegetation";
    const string Model = Folder + "/ForestLeafForms.glb";
    const string Wind = Folder + "/Wind/RiversideFoliage.shadergraph";
    const string SurfacePath = Folder + "/Wind/ForestLeafWind.mat";

    public struct Form
    {
        public string name;
        public Mesh near, far;
        public Material material;
    }

    public static Form[] Load()
    {
        var model = AssetDatabase.LoadAssetAtPath<GameObject>(Model);
        if (!model) throw new InvalidOperationException("Missing forest leaf model at " + Model);
        var meshes = model.GetComponentsInChildren<MeshFilter>(true);
        var renderer = model.GetComponentInChildren<MeshRenderer>(true);
        if (!renderer || !renderer.sharedMaterial)
            throw new InvalidOperationException("The forest leaf atlas material failed to import.");
        var surface = WindSurface(renderer.sharedMaterial);
        return new[] { "Fern", "Aroid", "Strap" }.Select(name => new Form {
            name = name,
            near = Readable(meshes, name + "_Near"),
            far = Readable(meshes, name + "_Far"),
            material = surface
        }).ToArray();
    }

    static Mesh Readable(MeshFilter[] filters, string name)
    {
        var filter = filters.FirstOrDefault(item => item.sharedMesh &&
            (item.name == name || item.sharedMesh.name == name));
        if (!filter) throw new InvalidOperationException("Missing forest leaf mesh " + name);
        var source = filter.sharedMesh;
        if (source.isReadable) return source;
        // Some importer configurations drop CPU buffers. Keep a persistent
        // readable copy for callers that bake mesh data into terrain patches.
        string path = Folder + "/ForestLeaf_" + name + ".asset";
        var result = AssetDatabase.LoadAssetAtPath<Mesh>(path);
        if (!result)
        {
            result = new Mesh { name = name };
            BenSongGroundCover.CopyBuffers(source, result);
            AssetDatabase.CreateAsset(result, path);
        }
        else
        {
            BenSongGroundCover.CopyBuffers(source, result);
            EditorUtility.SetDirty(result);
            AssetDatabase.SaveAssetIfDirty(result);
        }
        return result;
    }

    static Material WindSurface(Material source)
    {
        var shader = AssetDatabase.LoadAssetAtPath<Shader>(Wind);
        if (!shader || ShaderUtil.ShaderHasError(shader))
            throw new InvalidOperationException("Failed to import forest leaf wind shader at " + Wind);
        var material = AssetDatabase.LoadAssetAtPath<Material>(SurfacePath);
        if (!material)
        {
            material = new Material(source) { name = "ForestLeafWind" };
            AssetDatabase.CreateAsset(material, SurfacePath);
        }
        else
        {
            material.shader = source.shader;
            material.CopyPropertiesFromMaterial(source);
        }
        material.shader = shader;
        // Grazing sky light picks up the waxy leaf surface and its existing vein normals.
        material.SetFloat("roughnessFactor", .46f);
        material.SetVector("_BenSongWind", new Vector4(.56f, .061f, .016f, 0));
        material.enableInstancing = true;
        EditorUtility.SetDirty(material);
        AssetDatabase.SaveAssetIfDirty(material);
        return material;
    }
}
