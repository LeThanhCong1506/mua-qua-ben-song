"""Build geometry-only distance LODs. The Unity prefabs reuse the LOD1 materials."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parent / 'MuaQuaBenSong_SinhCanh' / 'Vegetation' / 'Source'))
from finish_lods import pack_command, read_model

RATIOS = {
    'banana_clump': .24, 'bamboo_clump': .20, 'coconut_palm': .22, 'ban_chua': .21,
    'grass_tuft': .46, 'riparian_sedge': .42, 'paddy_rice': .42,
    'co_bo_thap': .25, 'luc_binh': .27,
}


def geometry_only(path):
    doc, data, _ = read_model(path)
    original = doc['bufferViews']
    used = sorted({accessor['bufferView'] for accessor in doc['accessors']})
    lookup = {view: index for index, view in enumerate(used)}
    binary = bytearray()
    doc['bufferViews'] = []
    for old in used:
        view = original[old].copy()
        start = view.get('byteOffset', 0)
        binary.extend(bytes(-len(binary) % 4))
        view['byteOffset'] = len(binary)
        binary.extend(data[start:start + view['byteLength']])
        doc['bufferViews'].append(view)
    for accessor in doc['accessors']:
        accessor['bufferView'] = lookup[accessor['bufferView']]
    for key in ('textures', 'images', 'samplers'):
        doc.pop(key, None)
    # These details are subpixel at the far transition. The textured shoots
    # retain the silhouette without a second draw for individual narrow blades.
    for mesh in doc['meshes']:
        mesh['primitives'] = [p for p in mesh['primitives']
                              if doc['materials'][p['material']]['name'] not in ('narrow_blade', 'palm_fruit')]
    doc['materials'] = [{'name': material['name']} for material in doc['materials']]
    binary.extend(bytes(-len(binary) % 4))
    doc['buffers'] = [{'byteLength': len(binary)}]
    encoded = json.dumps(doc, ensure_ascii=False, separators=(',', ':')).encode()
    encoded += b' ' * (-len(encoded) % 4)
    triangles = sum(doc['accessors'][p['indices']]['count'] // 3
                    for m in doc['meshes'] for p in m['primitives'])
    if not triangles:
        raise ValueError(f'Empty mesh: {path}')
    return (struct.pack('<4sIII4s', b'glTF', 2, 28 + len(encoded) + len(binary),
                        len(encoded), b'JSON') + encoded +
            struct.pack('<I4s', len(binary), b'BIN\0') + binary), triangles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gltfpack', help='Path to the gltfpack executable')
    args = parser.parse_args()
    pack = pack_command(args.gltfpack)
    lod = PROJECT / 'Assets/MuaQuaBenSong/Art/Vegetation/LOD'
    out = lod / 'Far'
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        for species, ratio in RATIOS.items():
            packed = Path(temporary) / f'{species}_LOD2.glb'
            if species == 'ban_chua':
                from build_ban_chua import build_distance
                build_distance(2, out / packed.name)
                continue
            source = lod / f'{species}_LOD1.glb'
            subprocess.run([*pack, '-i', str(source), '-o', str(packed), '-si', str(ratio),
                            '-sa', '-noq', '-kn', '-km', '-ke'], check=True)
            geometry, count = geometry_only(packed)
            (out / packed.name).write_bytes(geometry)
            print(f'{species}: {count} triangles')


if __name__ == '__main__':
    main()
