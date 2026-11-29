"""Bake branch attachment points for the five canopy models and their existing LODs.

Run this file after editing a canopy model. The Unity importer reads the table at
edit time. Only a single vertex channel is included in the player.
"""
import gzip
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from tripo_leaf_hinges import tripo_hinges

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parent / 'MuaQuaBenSong_SinhCanh/Vegetation/Source'))
from finish_lods import array, read_model

ART = PROJECT / 'Assets/MuaQuaBenSong/Art/Vegetation'
OUTPUT = PROJECT / 'Assets/MuaQuaBenSong/Editor/CanopyLeafHinges.bytes'
LEAVES = {
    'ban_chua': {'Bần · twigs and broad foliage'},
    'bamboo_clump': {'bamboo_spray'},
    'coconut_palm': {'palm_pinna', 'dry_pinna'},
    'banana_clump': {'banana_blade'},
    'Chuoi_Tripo_LOD': {'tripo_material_b69ba0e1-8393-4b50-aef5-affc89c84a39'},
}


def primitives(path, species):
    doc, blob, _ = read_model(path)
    for mesh in doc['meshes']:
        for primitive in mesh['primitives']:
            name = doc['materials'][primitive['material']]['name']
            if name not in LEAVES[species]:
                continue
            attr = primitive['attributes']
            points = array(doc, blob, attr['POSITION']).astype('f4', copy=True)
            points[:, 0] *= -1  # Unity object space for glTFast.
            uv = array(doc, blob, attr['TEXCOORD_0'])
            faces = array(doc, blob, primitive['indices']).reshape(-1, 3)
            yield name, points, uv, faces


def card_hinges(points, uv, faces, midrib):
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    graph = coo_matrix((np.ones(len(edges), dtype='u1'), edges.T), shape=(len(points), len(points)))
    _, groups = connected_components(graph, directed=False)
    result = np.zeros((len(points), 4), dtype='f4')
    order = np.argsort(groups, kind='stable')
    for indices in np.split(order, np.flatnonzero(np.diff(groups[order])) + 1):
        base = indices[uv[indices, 1] > .999]
        if not len(base):
            continue  # Unreferenced vertices in a shared accessor.
        base = base[np.argsort(uv[base, 0])]
        # The bần photo has its petiole off-centre. Interpolate where it meets the twig.
        result[indices, :3] = [np.interp(midrib, uv[base, 0], points[base, axis]) for axis in range(3)]
        result[indices, 3] = 2 + np.clip(1 - uv[indices, 1], 0, 1)
    return result


def bake_species(species):
    path = ART / (species + '.glb')
    references = {}
    rows = []
    for material, points, uv, faces in primitives(path, species):
        hinges = (tripo_hinges(points, faces) if species == 'Chuoi_Tripo_LOD'
                  else card_hinges(points, uv, faces, .39 if species == 'ban_chua' else .5))
        references[material] = (cKDTree(points), hinges)
        rows.append(np.column_stack((points, hinges)))
    if not references:
        raise ValueError(f'No canopy material found in {path}')
    prefix = species.removesuffix('_LOD')
    for tier in (1, 2, 3):
        folder = ART / ('LOD' if tier == 1 else 'LOD/Far')
        lod = folder / f'{prefix}_LOD{tier}.glb'
        if not lod.exists():
            continue
        for material, points, uv, faces in primitives(lod, species):
            if species == 'ban_chua':
                # Each low-detail spray has its own complete UV rectangle and
                # petiole, even where occupied sheets on two branches overlap.
                rows.append(np.column_stack((points, card_hinges(points, uv, faces, .39))))
                continue
            # Reduced meshes include merged cards and detached triangles. Transfer
            # attachments from the full plant, not from these new triangle islands.
            tree, original = references[material]
            _, nearest = tree.query(points)
            rows.append(np.column_stack((points, original[nearest])))
    data = np.concatenate(rows)
    _, first = np.unique(data[:, :3], axis=0, return_index=True)
    return data[first].astype('<f4')


def main():
    content = bytearray(b'LEAF' + struct.pack('<II', 1, len(LEAVES)))
    for species in LEAVES:
        records = bake_species(species)
        name = species.encode('ascii')
        content.extend(struct.pack('<B', len(name)) + name)
        content.extend(struct.pack('<I', len(records)) + records.tobytes())
        print(f'{species}: {len(records)} rest positions')
    OUTPUT.write_bytes(gzip.compress(bytes(content), compresslevel=6, mtime=0))


if __name__ == '__main__':
    main()
