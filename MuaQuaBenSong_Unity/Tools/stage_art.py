"""Synchronize the individual artwork and export metric placements for the Unity scenes."""
import argparse
import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

PROJECT = Path(__file__).resolve().parents[1]
GAME = PROJECT.parent
HABITAT = GAME / 'MuaQuaBenSong_SinhCanh'
ART = PROJECT / 'Assets' / 'MuaQuaBenSong' / 'Art'
sys.path.insert(0, str(HABITAT / 'Source'))
import build_scene
from scene_glb import Scene


def sync(src, folder):
    dst = ART / folder / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or src.stat().st_mtime_ns != dst.stat().st_mtime_ns or src.stat().st_size != dst.stat().st_size:
        shutil.copy2(src, dst)
    return dst.relative_to(PROJECT).as_posix()


def stage_assets():
    preview = GAME / 'MuaQuaBenSong_ArtPreview'
    for category in ('Characters', 'Costume'):
        for src in (preview / category).glob('*.glb'):
            sync(src, category)
    sync(HABITAT / 'Models' / 'Nha_La_Tinh_Xao.glb', 'Architecture')
    for category, source in [('Vegetation', HABITAT / 'Vegetation'),
                             ('Vegetation/LOD', HABITAT / 'Vegetation/LOD'),
                             ('Props', HABITAT / 'Models/Props'), ('Modules', HABITAT / 'Models/Modules')]:
        for src in source.glob('*.glb'):
            if src.name != 'Chuoi_Tripo.glb':
                sync(src, category)
    sync(HABITAT / 'Lighting/Chieu_sau_mua.hdr', 'Lighting')
    record_matching_lod_materials()


def glb_appearance(path):
    data = path.read_bytes()
    size = struct.unpack_from('<I', data, 12)[0]
    gltf = json.loads(data[20:20 + size])
    binary = memoryview(data)[28 + size:]
    images = []
    for image in gltf.get('images', []):
        # Only embedded images have their contents covered by the file digest.
        if 'bufferView' not in image:
            return None, None
        view = gltf['bufferViews'][image['bufferView']]
        start = view.get('byteOffset', 0)
        images.append((image.get('mimeType'), hashlib.sha256(binary[start:start + view['byteLength']]).hexdigest()))
    # gltfpack serializes float32 material factors with more decimal digits.
    # Compare at the same precision the Unity importer actually reads.
    materials = json.loads(json.dumps(gltf['materials']), parse_float=lambda n: float(np.float32(n)))
    samplers = [dict({'wrapS': 10497, 'wrapT': 10497}, **s) for s in gltf.get('samplers', [])]
    appearance = (materials, gltf.get('textures', []), samplers, images)
    return appearance, hashlib.sha256(data).hexdigest()


def record_matching_lod_materials():
    pairs = []
    vegetation = ART / 'Vegetation'
    for low in sorted((vegetation / 'LOD').glob('*_LOD1.glb')):
        name = low.stem.removesuffix('_LOD1')
        high = vegetation / ('Chuoi_Tripo_LOD.glb' if name == 'Chuoi_Tripo' else name + '.glb')
        if not high.is_file():
            continue
        high_appearance, high_hash = glb_appearance(high)
        low_appearance, low_hash = glb_appearance(low)
        if high_appearance is not None and high_appearance == low_appearance:
            pairs.append(dict(high=high.relative_to(PROJECT).as_posix(), low=low.relative_to(PROJECT).as_posix(),
                              highHash=high_hash, lowHash=low_hash))
    manifest = PROJECT / 'Tools' / 'VegetationMaterialPairs.json'
    manifest.write_text(json.dumps({'pairs': pairs}, indent=2) + '\n', encoding='utf8')


class Layout(Scene):
    def __init__(self):
        super().__init__()
        self.groups = []
        self.cameras = []

    def source(self, path, label):
        return Path(path)

    def plants(self, obj, placements, name, gpu=True):
        folder = 'Vegetation' if obj.parent.name == 'Vegetation' else 'Architecture' if obj.name.startswith('Nha_') else 'Props'
        # glTFast mirrors X when converting glTF's right-handed space to Unity.
        mirror = np.diag([-1., 1., 1., 1.])
        rows = []
        for source in placements:
            m = mirror @ source @ mirror
            scales = np.linalg.norm(m[:3,:3], axis=0)
            rot = Rotation.from_matrix(m[:3,:3] / scales).as_quat()
            def vec(a): return dict(zip('xyzw', np.asarray(a).round(7).tolist()))
            rows.append(dict(position=vec(m[:3,3]), rotation=vec(rot), scale=vec(scales)))
        self.groups.append(dict(name=name, asset=sync(obj, folder), poses=rows))

    def camera(self, name, eye, target, fov):
        def point(p): return dict(x=-float(p[0]), y=float(p[1]), z=float(p[2]))
        self.cameras.append(dict(name=name, eye=point(eye), target=point(target), fov=fov))

    def save(self, path):
        super().save(path)
        layout = PROJECT / 'Tools' / 'RiversideLayout.json'
        layout.write_text(json.dumps(dict(groups=self.groups, cameras=self.cameras), separators=(',',':')), encoding='utf8')
        print('Layout:', [(g['name'], len(g['poses'])) for g in self.groups])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--layout', action='store_true')
    args = parser.parse_args()
    stage_assets()
    if args.layout:
        build_scene.Scene = Layout
        output = ART / 'Landscape' / 'BoSong.glb'
        build_scene.compose(SimpleNamespace(draft=False, output=output))
