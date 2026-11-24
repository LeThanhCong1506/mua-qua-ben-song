"""Bake the thatched house's ambient visibility into its existing UV atlas."""
import argparse
import io
import json
import struct
from pathlib import Path

from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
import moderngl as gl
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def accessor(doc, binary, index, width):
    a = doc['accessors'][index]
    view = doc['bufferViews'][a['bufferView']]
    dt = np.dtype({5126: '<f4', 5125: '<u4', 5123: '<u2'}[a['componentType']])
    return np.ndarray((a['count'], width), dt, binary, view.get('byteOffset',0) + a.get('byteOffset',0),
                      (view.get('byteStride', width*dt.itemsize), dt.itemsize))


def ambient_visibility(positions, normals, index, occluders=None):
    # Work in metres, matching the eightfold scale of this normalized Tripo export in the scene.
    positions = np.ascontiguousarray(positions * 8, dtype='f4')
    normals = normals / np.maximum(1e-5, np.linalg.norm(normals, axis=1, keepdims=True))
    basis = np.zeros_like(normals)
    basis[:, 1] = 1
    basis[np.abs(normals[:, 1]) > .93] = [1, 0, 0]
    tangent = np.cross(normals,basis)
    tangent /= np.maximum(1e-5, np.linalg.norm(tangent,axis=1,keepdims=True))
    bitangent = np.cross(normals,tangent)
    origin = np.ascontiguousarray(positions + .012*normals)
    scene = EmbreeScene()
    blockers=positions if occluders is None else np.ascontiguousarray(occluders*8,dtype='f4')
    mesh = TriangleMesh(scene,blockers,np.ascontiguousarray(index.reshape(-1,3),dtype='i4'))
    accum = np.zeros(len(positions),'f4')
    weight = np.zeros_like(accum)
    rays = 64
    for i in range(rays):
        q = (i+.5)/rays
        phase = 2.39996323*i
        direction = np.ascontiguousarray(np.sqrt(1.-q)*normals + np.sqrt(q)*(np.cos(phase)*tangent+np.sin(phase)*bitangent), dtype='f4')
        distance = scene.run(origin,direction,query='DISTANCE')
        # Nearby surfaces block contact light more strongly than distant walls.
        sky = .42 + .58*np.maximum(0.,direction[:,1])
        visibility = 1.-.51*np.exp(-np.minimum(50.,distance)/.38)-.49*np.exp(-np.minimum(50.,distance)/3.4)
        accum += sky*visibility
        weight += sky
    return np.clip(accum/weight,.055,1.)


def bake(path):
    with path.open('rb') as f:
        size = struct.unpack_from('<I',f.read(20),12)[0]
        doc = json.loads(f.read(size))
        material = doc['materials'][0]
        if material.get('extras',{}).get('skyVisibilityBake') == 1:
            return
        count, = struct.unpack('<I4x',f.read(8))
        binary = f.read(count)
    prim = doc['meshes'][0]['primitives'][0]
    data = prim['attributes']
    positions = accessor(doc,binary,data['POSITION'],3)
    normals = accessor(doc,binary,data['NORMAL'],3)
    uv = accessor(doc,binary,data['TEXCOORD_0'],2)
    index = accessor(doc,binary,prim['indices'],1)
    ao = ambient_visibility(positions,normals,index)
    ctx = gl.create_standalone_context()
    shader = ctx.program(vertex_shader="""#version 330
    in vec2 uv; in float amount; out float ambient;
    void main(){ambient=amount;gl_Position=vec4(uv*2.-1.,0.,1.);}""",fragment_shader="""#version 330
    in float ambient; out vec4 pixel;
    void main(){pixel=vec4(ambient,0.,0.,1.);}""")
    dims = (2048,2048)
    target = ctx.simple_framebuffer(dims)
    target.use()
    target.clear(0,0,0,0)
    packed = np.column_stack((uv,ao)).astype('f4')
    vao = ctx.vertex_array(shader,[(ctx.buffer(packed.tobytes()),'2f f','uv','amount')],
                           ctx.buffer(index.tobytes()),index_element_size=index.dtype.itemsize)
    vao.render()
    pixels = np.frombuffer(target.read(components=4,alignment=1),'u1').reshape((*dims,4))
    empty = pixels[:,:,3] == 0
    near = distance_transform_edt(empty,return_distances=False,return_indices=True)
    filled = pixels[:,:,0][tuple(near)]
    png = io.BytesIO()
    Image.fromarray(filled).save(png,format='PNG')
    image_data = png.getvalue()
    out = bytearray(binary)
    out.extend(b'\0'*(-len(out)%4))
    view_id = len(doc['bufferViews'])
    doc['bufferViews'].append({'buffer':0,'byteOffset':len(out),'byteLength':len(image_data)})
    out.extend(image_data)
    out.extend(b'\0'*(-len(out)%4))
    image_id = len(doc['images'])
    doc['images'].append({'name':'Diffuse sky visibility – porch, timber and thatch','mimeType':'image/png','bufferView':view_id})
    material['occlusionTexture'] = {'index':len(doc['textures']),'strength':.96}
    material.setdefault('extras',{})['skyVisibilityBake'] = 1
    doc['textures'].append({'source':image_id})
    doc['buffers'][0]['byteLength'] = len(out)
    header = json.dumps(doc,ensure_ascii=False,separators=(',',':')).encode()
    header += b' '*(-len(header)%4)
    temp = path.with_suffix('.ao.tmp')
    with temp.open('wb') as f:
        f.write(struct.pack('<4sIII4s',b'glTF',2,28+len(header)+len(out),len(header),b'JSON'))
        f.write(header)
        f.write(struct.pack('<I4s',len(out),b'BIN\0'))
        f.write(out)
    temp.replace(path)
    print('AO atlas 2048 px, percentiles',np.percentile(ao,[5,50,95]).round(3))


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('house',type=Path)
    bake(ap.parse_args().house)
