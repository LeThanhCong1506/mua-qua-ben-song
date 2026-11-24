using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using UnityEditor;
using UnityEngine;

public static class BenSongVegetationMaterials
{
    const string Folder = "Assets/MuaQuaBenSong/Prefabs/Vegetation";
    const string Manifest = "Tools/VegetationMaterialPairs.json";
    [Serializable] class PairList { public Pair[] pairs; }
    [Serializable] class Pair { public string high, low, highHash, lowHash; }

    static string FileHash(string path)
    {
        using var stream = File.OpenRead(path);
        using var sha = SHA256.Create();
        return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-","").ToLowerInvariant();
    }

    // The staging tool compares every material, sampler and encoded image in each GLB.
    // Recheck the file hashes so a newer paint job can safely have its own material.
    public static int Apply(GameObject root)
    {
        var group = root.GetComponent<LODGroup>();
        if (!group || !File.Exists(Manifest)) return 0;
        var lods = group.GetLODs();
        if (lods.Length != 2) return 0;
        var highRenderers = lods[0].renderers.Where(r=>r).ToArray();
        var lowRenderers = lods[1].renderers.Where(r=>r).ToArray();
        if (highRenderers.Length == 0 || lowRenderers.Length == 0) return 0;
        var highPath = PrefabUtility.GetPrefabAssetPathOfNearestInstanceRoot(highRenderers[0]);
        var lowPath = PrefabUtility.GetPrefabAssetPathOfNearestInstanceRoot(lowRenderers[0]);
        var pair = JsonUtility.FromJson<PairList>(File.ReadAllText(Manifest)).pairs
            .FirstOrDefault(p=>p.high==highPath && p.low==lowPath);
        bool equivalent = pair != null && FileHash(highPath)==pair.highHash && FileHash(lowPath)==pair.lowHash;
        var highMaterials = highRenderers.SelectMany(r=>r.sharedMaterials)
            .Where(m=>m && AssetDatabase.GetAssetPath(m)==highPath).Distinct()
            .GroupBy(m=>m.name).Where(matches=>matches.Count()==1)
            .ToDictionary(matches=>matches.Key,matches=>matches.First());
        int changed = 0;
        foreach (var renderer in lowRenderers)
        {
            var original = PrefabUtility.GetCorrespondingObjectFromOriginalSource(renderer);
            if (!original) continue;
            var source = original.sharedMaterials;
            var assigned = renderer.sharedMaterials;
            bool dirty = false;
            if (assigned.Length != source.Length) continue;
            for (int i=0; i<source.Length; i++)
            {
                var low = source[i];
                if (!low || AssetDatabase.GetAssetPath(low)!=lowPath || !highMaterials.TryGetValue(low.name,out var high)) continue;
                if (assigned[i]!=low && assigned[i]!=high) continue; // An artist assigned a different material.
                var desired = equivalent && high.shader==low.shader && high.renderQueue==low.renderQueue ? high : low;
                if (assigned[i]==desired) continue;
                assigned[i] = desired;
                changed++;
                dirty = true;
            }
            if (!dirty) continue;
            renderer.sharedMaterials = assigned;
            PrefabUtility.RecordPrefabInstancePropertyModifications(renderer);
        }
        return changed;
    }

    [MenuItem("Mưa Qua Bến Sông/Đồng bộ vật liệu LOD thực vật")]
    public static void SyncExisting()
    {
        int changes = 0, shared = 0;
        foreach (var path in Directory.GetFiles(Folder,"*.prefab").OrderBy(p=>p))
        {
            var prefabPath = path.Replace('\\','/');
            var contents = PrefabUtility.LoadPrefabContents(prefabPath);
            try
            {
                int updated = Apply(contents);
                var lods = contents.GetComponent<LODGroup>()?.GetLODs();
                if (lods == null || lods.Length != 2) continue;
                var near = new HashSet<Material>(lods[0].renderers.SelectMany(r=>r.sharedMaterials));
                shared += lods[1].renderers.SelectMany(r=>r.sharedMaterials).Count(m=>m && near.Contains(m));
                if (updated==0) continue;
                PrefabUtility.SaveAsPrefabAsset(contents,prefabPath);
                changes += updated;
            }
            finally { PrefabUtility.UnloadPrefabContents(contents); }
        }
        Debug.Log($"BenSong LOD materials: {shared} far material slots share near materials, {changes} updated.");
    }
}
