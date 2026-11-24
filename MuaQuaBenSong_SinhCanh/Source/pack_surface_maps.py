"""Keep full colour detail and reduce the GPU footprint of broad roughness maps."""
from io import BytesIO
import json
from pathlib import Path
import struct
import sys
from PIL import Image


def resize_surface_maps(doc, binary):
    images = doc['images']
    roughness = {}
    protected = set()
    def image_for(entry):
        return doc['textures'][entry['index']]['source']
    for material in doc['materials']:
        pbr = material.get('pbrMetallicRoughness',{})
        if 'metallicRoughnessTexture' in pbr:
            source = image_for(pbr['metallicRoughnessTexture'])
            limit = 1536 if material.get('name','').startswith('Ground ·') else 1024
            roughness[source] = max(limit,roughness.get(source,0))
        for maps,key in [(pbr,'baseColorTexture'),(material,'normalTexture'),(material,'emissiveTexture')]:
            if key in maps:
                protected.add(image_for(maps[key]))
    replacements = {}
    for image_id,limit in roughness.items():
        if image_id in protected:
            continue
        img = images[image_id]
        view_id = img['bufferView']
        view = doc['bufferViews'][view_id]
        start = view.get('byteOffset',0)
        with Image.open(BytesIO(binary[start:start+view['byteLength']])) as original:
            if max(original.size) <= limit:
                continue
            result = original.convert('RGB')
            result.thumbnail((limit,limit),Image.Resampling.LANCZOS)
            encoded = BytesIO()
            result.save(encoded,format='PNG',optimize=True)
            replacements[view_id] = encoded.getvalue()
            img['mimeType'] = 'image/png'
    if not replacements:
        return binary
    out = bytearray()
    src = memoryview(binary)
    for index,view in enumerate(doc['bufferViews']):
        out.extend(b'\0'*(-len(out)%4))
        start = view.get('byteOffset',0)
        data = replacements.get(index)
        if data is None:
            data = src[start:start+view['byteLength']]
        view['byteOffset'] = len(out)
        view['byteLength'] = len(data)
        out.extend(data)
    out.extend(b'\0'*(-len(out)%4))
    if doc.get('buffers'):
        doc['buffers'][0]['byteLength'] = len(out)
    return out


def pack_file(path):
    with path.open('rb') as f:
        length = struct.unpack_from('<I',f.read(20),12)[0]
        doc = json.loads(f.read(length))
        length, = struct.unpack('<I4x',f.read(8))
        source = f.read(length)
    optimized = resize_surface_maps(doc,source)
    if optimized is source:
        return
    h = json.dumps(doc,ensure_ascii=False,separators=(',',':')).encode()
    h += b' '*(-len(h)%4)
    temp = path.with_suffix('.packed.tmp')
    with temp.open('wb') as f:
        f.write(struct.pack('<4sIII4s',b'glTF',2,28+len(h)+len(optimized),len(h),b'JSON'))
        f.write(h)
        f.write(struct.pack('<I4s',len(optimized),b'BIN\0'))
        f.write(optimized)
    temp.replace(path)


if __name__ == '__main__':
    pack_file(Path(sys.argv[1]))
