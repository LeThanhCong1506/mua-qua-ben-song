"""Assemble the refined Tripo house as a standalone, metre-scale glTF asset."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
from scene_glb import Scene

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'Models'/'Nha_La_LOD.glb'


def fit_latch_edge(scene):
    """Dress the old Tripo latch into the rebate behind the replacement door stile."""
    from bake_house_occlusion import accessor
    prim=scene.d['meshes'][0]['primitives'][0]
    positions=accessor(scene.d,scene.binary,prim['attributes']['POSITION'],3)
    world=positions*8+[-4.,.992,-3.]
    x,y,z=world.T
    mask=(x> -3.634)&(x< -3.39)&(y>1.748)&(y<3.392)&(z> -1.45)&(z< -1.05)
    # Keep the mesh closed. The former, fused handle lies within the new plank
    # edge, while the threshold, lintel and opening keep their original shape.
    positions[mask,0]=(-3.634+.025*(x[mask]+3.634)+4.)/8


def shade_joinery(scene):
    from bake_house_occlusion import accessor, ambient_visibility
    base=scene.d['meshes'][0]['primitives'][0]
    geometry=lambda a,width:accessor(scene.d,scene.binary,a,width).copy()
    base_pos=geometry(base['attributes']['POSITION'],3)
    base_index=geometry(base['indices'],1)
    parts=[]
    for mesh in scene.d['meshes'][1:]:
        for prim in mesh['primitives']:
            mat=scene.d['materials'][prim['material']]
            if 'occlusionTexture' in mat or mat.get('alphaMode')=='MASK':
                continue
            attr=prim['attributes']
            parts.append((attr,mat,geometry(attr['POSITION'],3),geometry(attr['NORMAL'],3)))
    positions=np.concatenate([p for a,m,p,n in parts])
    normals=np.concatenate([n for a,m,p,n in parts])
    ao=ambient_visibility(positions,normals,base_index,base_pos)
    # A 1D visibility ramp in a standard glTF occlusion texture interpolates the
    # per-vertex result without disrupting the artist's wood-grain UVs.
    img=BytesIO()
    Image.fromarray(np.arange(256,dtype='u1')[None,:]).save(img,'PNG')
    tex=scene.texture('Sky visibility · carpentry',img.getvalue(),'image/png')
    texture=scene.d['textures'][tex]
    texture['sampler']=scene.insert('samplers',{'wrapS':33071,'wrapT':33071,'minFilter':9729,'magFilter':9729})
    start=0
    for attr,mat,p,n in parts:
        end=start+len(p)
        coords=np.column_stack(((ao[start:end]*255+.5)/256,np.full(len(p),.5)))
        attr['TEXCOORD_1']=scene.accessor(coords,'VEC2')
        mat['occlusionTexture']={'index':tex,'texCoord':1,'strength':.9}
        start=end


def share_images(scene):
    # Preserve all accessor indices while giving repeated wood scans one image
    # and one byte range in the exported model.
    views=scene.d['bufferViews']; original=memoryview(scene.binary)
    seen={};images=[];mapping={};alias={}
    for i,img in enumerate(scene.d['images']):
        j=img['bufferView'];v=views[j];p=v.get('byteOffset',0)
        key=(img['mimeType'],sha256(original[p:p+v['byteLength']]).digest())
        if key not in seen:
            seen[key]=len(images)
            images.append(img)
        else:
            alias[j]=images[seen[key]]['bufferView']
        mapping[i]=seen[key]
    if not alias:return
    scene.d['images']=images
    for tex in scene.d['textures']:tex['source']=mapping[tex['source']]
    output=bytearray();new_offsets={}
    for j,v in enumerate(views):
        if j in alias:continue
        p=v.get('byteOffset',0)
        output.extend(b'\0'*(-len(output)%4))
        new_offsets[j]=len(output)
        output.extend(original[p:p+v['byteLength']])
    for j,v in enumerate(views):v['byteOffset']=new_offsets[alias.get(j,j)]
    scene.binary=output


def assemble(folder,out):
    scene=Scene()
    layers=[('Nhà lá Tripo',BASE),('Mái lá dừa nước',folder/'roof.glb'),
            ('Nan vách đan',folder/'wall.glb'),('Ván sàn và bậc hiên',folder/'porch.glb'),
            ('Cửa, chớp và mối nối',folder/'joinery.glb')]
    children=[]
    for label,path in layers:
        pieces=[]
        for mesh,matrix in scene.source(path,label):
            name=scene.d['meshes'][mesh].get('name') or label
            pieces.append(scene.insert('nodes',{'name':name,'mesh':mesh,'matrix':matrix.T.flatten().tolist()}))
        children.append(scene.insert('nodes',{'name':label,'children':pieces}))
    scene.node({'name':'Nhà lá miền Tây','scale':[8,8,8],'children':children})
    scene.d['scenes'][0]['name']='Nhà lá miền Tây'
    scene.d['asset']['extras']={'units':'metres','base':'Tripo H3.1','front':'+Z','up':'+Y'}
    fit_latch_edge(scene)
    shade_joinery(scene)
    from refine_house_timbers import finish
    finish(scene)
    share_images(scene)
    scene.save(out)


def build_modules(folder):
    from refine_roof import RoofSurface,build_overlay
    from refine_wall import create
    from refine_porch import build
    from refine_joinery import main
    roof,_=build_overlay(RoofSurface(BASE));roof.save(folder/'roof.glb')
    create(folder/'wall.glb',BASE)
    build(BASE,folder/'porch.glb')
    main(folder/'joinery.glb')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parts',type=Path,help='Reuse previously built modules.')
    parser.add_argument('--output',type=Path,default=ROOT/'Models'/'Nha_La_Tinh_Xao.glb')
    args=parser.parse_args()
    if args.parts:assemble(args.parts,args.output)
    else:
        with TemporaryDirectory() as temp:
            folder=Path(temp);build_modules(folder);assemble(folder,args.output)
