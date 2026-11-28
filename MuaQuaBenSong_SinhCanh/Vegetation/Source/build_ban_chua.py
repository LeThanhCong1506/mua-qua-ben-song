"""Rebuild the bần chua tree's woody geometry at all four viewing distances."""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile

from finish_lods import VEG, read_model

sys.path.insert(0, str(VEG.parent / 'Source'))
from riverside_details import broadleaf
from scene_glb import Scene

ART = VEG.parents[1] / 'MuaQuaBenSong_Unity/Assets/MuaQuaBenSong/Art/Vegetation'
BARK = 'Bark · tide and weather'


def distance_template(tier):
    filename = f'ban_chua_LOD{tier}.glb'
    return (VEG / 'LOD' if tier == 1 else ART / 'LOD/Far') / filename


def build_distance(tier, destination):
    """Carry the authored leaf cards, textures and node IDs into a new bark bake."""
    template = distance_template(tier)
    original, leaf_blob, _ = read_model(template)
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / 'wood.glb'
        broadleaf(path, tier)
        baked, bark_blob, _ = read_model(path)
    bark = next(p for m in baked['meshes'] for p in m['primitives']
                if baked['materials'][p['material']]['name'] == BARK)
    scene = Scene()
    scene.d = {**original, 'accessors': [], 'bufferViews': []}
    copied = {}

    def copy_view(doc, data, index):
        key = id(doc), index
        if key not in copied:
            view = doc['bufferViews'][index].copy()
            start = view.get('byteOffset', 0)
            new = scene.view(data[start:start + view['byteLength']])
            view['byteOffset'] = scene.d['bufferViews'][new]['byteOffset']
            scene.d['bufferViews'][new] = view
            copied[key] = new
        return copied[key]

    def copy_accessor(doc, data, index):
        record = doc['accessors'][index].copy()
        record['bufferView'] = copy_view(doc, data, record['bufferView'])
        return scene.insert('accessors', record)

    for image in scene.d.get('images', []):
        image['bufferView'] = copy_view(original, leaf_blob, image['bufferView'])
    for mesh in scene.d['meshes']:
        for primitive in mesh['primitives']:
            name = original['materials'][primitive['material']]['name']
            doc, blob, source = (baked,bark_blob,bark) if name == BARK else (original,leaf_blob,primitive)
            primitive['indices'] = copy_accessor(doc, blob, source['indices'])
            primitive['attributes'] = {k:copy_accessor(doc,blob,i) for k,i in source['attributes'].items()}
    scene.save(destination)


def build_all(output=None):
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        broadleaf(work / 'ban_chua.glb')
        for tier in (1,2,3):
            build_distance(tier, work / distance_template(tier).name)
        for tier in (0,1,2,3):
            source = work / (distance_template(tier).name if tier else 'ban_chua.glb')
            if output is not None:
                targets = [output / source.name]
            elif tier >= 2:
                targets = [distance_template(tier)]
            elif tier == 1:
                targets = [distance_template(1), ART / 'LOD' / source.name]
            else:
                targets = [VEG / source.name, ART / source.name]
            for target in targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.building', delete=False) as handle:
                    staged = Path(handle.name)
                try:
                    shutil.copyfile(source, staged)
                    staged.replace(target)
                finally:
                    staged.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Write the four GLBs to a preview folder.')
    build_all(parser.parse_args().output)
