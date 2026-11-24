"""Tileable PBR surfaces, metre-scale box UVs and tangents for the original costumes."""
import io
import json
import math
import struct
from functools import lru_cache

import numpy as np
from PIL import Image


CHAR_MATERIALS = {
    **dict.fromkeys(('cloth','clothLight','seam','hem','pants','pFold','pDark','sash','hat','hatBrim','hatBand'), 'cotton'),
    **dict.fromkeys(('bag','bagTrim'), 'canvas'),
    'scarf':'checked', 'plaid':'cotton', 'shoe':'rubber','sole':'rubber','edge':'rubber',
    'skin':'skin','skinShade':'skin','hair':'hair','hairShine':'hair',
}
ACCESSORY_MATERIALS = {
    **dict.fromkeys(('Vải xanh','Nếp vải','Gấu vải','Chỉ','Vải chàm','Sợi nhạt','Sợi ghi','Viền khăn'),'cotton'),
    **dict.fromkeys(('Vải túi','Nắp túi','Viền túi','Dây da'),'canvas'),
    **dict.fromkeys(('Cao su','Mép đế','Đế dép'),'rubber')
}
TILE = {'cotton':.095,'checked':.105,'canvas':.102,'rubber':.070,'skin':.065,'hair':.095}
DTYPES = {5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}
ARITY = {'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}


def png(array):
    out=io.BytesIO()
    Image.fromarray(np.clip(array,0,255).astype(np.uint8)).save(out,format='PNG',compress_level=8)
    return out.getvalue()


@lru_cache
def maps(style):
    size=256
    y,x=np.mgrid[0:size,0:size]/size
    u,v=x*math.tau,y*math.tau
    coarse=(np.sin(3*u+2*v+.25)+np.cos(u-2*v)+.55*np.sin(5*v+u)+.48*np.cos(7*u-5*v))/3.03
    medium=.5*np.sin(13*u+7*v)*np.cos(9*v-u)+.5*np.sin(19*v+6*u)
    fibres=np.sin(u*48+.24*np.sin(2*v)) * np.cos(v*48+.20*np.cos(3*u))
    weft=np.cos(48*v+.32*np.sin(2*u)) * (.55+.45*np.cos(24*u))
    warp=np.cos(48*u+.18*np.sin(3*v)) * (.55-.45*np.cos(24*v))
    if style in ('cotton','checked','canvas'):
        height=(weft+warp)*(.44 if style=='canvas' else .32)+.13*medium
        diffuse=242+3.3*coarse+3.1*medium+7*height+1.3*fibres
        if style=='checked':
            # Woven warp and weft have dark broad stripes with a thin secondary line.
            su=np.mod(x*4,1);sv=np.mod(y*4,1)
            band=lambda q: np.where(q<.25,.30,np.where((q>.41)&(q<.46),.13,0))
            diffuse=diffuse*(1-band(su))*(1-band(sv))
        rough=220+10*coarse+10*height
    elif style=='skin':
        height=.060*(np.cos(37*u+8*v)*np.sin(31*v-7*u))+.025*medium
        diffuse=249+2.4*coarse+2*medium+3*height
        rough=193+12*coarse+9*medium
    elif style=='hair':
        height=.23*np.cos(47*u+1.3*np.sin(3*v))+.085*np.cos(74*u+.3*np.cos(5*v))
        diffuse=237+31*height+7*coarse
        rough=183+18*height+8*medium
    else:
        height=.12*np.sin(31*u+4*v)*np.cos(29*v-3*u)+.1*medium
        diffuse=242+4*coarse+8*height
        rough=209+9*medium+12*coarse
    dx=(np.roll(height,-1,1)-np.roll(height,1,1))*.5
    dy=(np.roll(height,-1,0)-np.roll(height,1,0))*.5
    normal=np.stack((-dx,-dy,np.ones_like(dx)),axis=2)
    normal/=np.linalg.norm(normal,axis=2,keepdims=True)
    return {'albedo':png(np.stack((diffuse,)*3,axis=2)),
            'normal':png((normal*.5+.5)*255),
            'roughness':png(np.stack((np.full_like(x,255),rough,np.full_like(x,255)),axis=2))}


def finish(path, material_styles):
    data=path.read_bytes();jl=struct.unpack_from('<I',data,12)[0]
    doc=json.loads(data[20:20+jl]);blob=bytearray(data[28+jl:])
    if doc.get('extras',{}).get('costumeSurfaces'):return
    views=doc['bufferViews'];accessors=doc['accessors']
    def add_view(raw,target=None):
        blob.extend(b'\0'*(-len(blob)%4));off=len(blob);blob.extend(raw)
        view={'buffer':0,'byteOffset':off,'byteLength':len(raw)}
        if target:view['target']=target
        views.append(view);return len(views)-1
    def read_acc(idx):
        a=accessors[idx];view=views[a['bufferView']];n=ARITY[a['type']];dtype=DTYPES[a['componentType']]
        start=view.get('byteOffset',0)+a.get('byteOffset',0)
        return np.frombuffer(blob,dtype=dtype,count=a['count']*n,offset=start).reshape(-1,n).copy()
    def add_acc(arr,typ,component,bounds=False,elements=False):
        arr=np.ascontiguousarray(arr,dtype=DTYPES[component])
        a={'bufferView':add_view(arr.tobytes(),34963 if elements else 34962),'componentType':component,
           'count':len(arr),'type':typ}
        if bounds:a.update(min=arr.min(axis=0).reshape(-1).tolist(),max=arr.max(axis=0).reshape(-1).tolist())
        accessors.append(a);return len(accessors)-1
    doc['samplers']=[{'magFilter':9729,'minFilter':9987,'wrapS':10497,'wrapT':10497}]
    doc['images']=[];doc['textures']=[];texset={}
    def textures(style):
        if style not in texset:
            ids={}
            for channel,raw in maps(style).items():
                name=style+'_'+channel;img={'name':name,'mimeType':'image/png','bufferView':add_view(raw)}
                doc['images'].append(img);ids[channel]=len(doc['textures'])
                doc['textures'].append({'name':name,'source':len(doc['images'])-1,'sampler':0})
            texset[style]=ids
        return texset[style]
    for mat in doc['materials']:
        style=material_styles.get(mat['name'])
        if not style:continue
        ids=textures(style);pbr=mat['pbrMetallicRoughness']
        pbr['baseColorTexture']={'index':ids['albedo']};pbr['metallicRoughnessTexture']={'index':ids['roughness']}
        mat['normalTexture']={'index':ids['normal'],'scale':.78 if style=='canvas' else .55}
    for mesh in doc['meshes']:
        for prim in mesh['primitives']:
            style=material_styles.get(doc['materials'][prim['material']]['name'])
            if not style:continue
            attrs=prim['attributes']
            points=read_acc(attrs['POSITION']);ns=read_acc(attrs['NORMAL'])
            idx=(read_acc(prim['indices']).reshape(-1) if 'indices' in prim else np.arange(len(points))).reshape(-1,3)
            n=np.cross(points[idx[:,1]]-points[idx[:,0]],points[idx[:,2]]-points[idx[:,0]])
            axis=np.argmax(np.abs(n),axis=1);projection=axis*2+(n[np.arange(len(axis)),axis]<0)
            pairs=np.column_stack((idx.flatten(),projection.repeat(3)))
            unique,remap=np.unique(pairs,axis=0,return_inverse=True);src,proj=unique[:,0],unique[:,1]
            uv=np.empty((len(unique),2),np.float32);tangent=np.empty((len(unique),4),np.float32)
            us=((0,0,-1),(0,0,1),(1,0,0),(1,0,0),(1,0,0),(-1,0,0))
            vs=((0,-1,0),(0,-1,0),(0,0,1),(0,0,-1),(0,-1,0),(0,-1,0))
            for face,(U,V) in enumerate(zip(us,vs)):
                m=proj==face
                if not m.any():continue
                p=points[src[m]];normals=ns[src[m]]
                uv[m]=np.column_stack((p@U,p@V))/TILE[style]
                tt=np.broadcast_to(U,normals.shape)-(normals@U)[:,None]*normals
                lengths=np.linalg.norm(tt,axis=1)
                bad=lengths<1e-6
                if bad.any():
                    alt=np.where((np.abs(normals[bad,0])<.8)[:,None],(1,0,0),(0,0,1))
                    tt[bad]=np.cross(normals[bad],alt)
                tt/=np.maximum(np.linalg.norm(tt,axis=1,keepdims=True),1e-12)
                tangent[m]=np.column_stack((tt,np.where(np.cross(normals,tt)@V<0,-1,1)))
            for name,old in list(attrs.items()):
                a=accessors[old];attrs[name]=add_acc(read_acc(old)[src],a['type'],a['componentType'],name=='POSITION')
            material=doc['materials'][prim['material']]['name']
            if material in ('cloth','pants','pFold','hem','clothLight'):
                # Damp fabric darkens first along the uneven hems after crossing the wet lane.
                p=points[src]
                edge=(.199 if max(p[:,1])<.98 and min(p[:,1])<.5 else .865)
                if material=='pants' and min(p[:,1])>.25:edge=.306
                wave=.009*np.sin(18*p[:,0]+25*p[:,2])+.004*np.cos(41*p[:,0]-16*p[:,2])
                damp=np.clip((edge+wave+.040-p[:,1])/.065,0,1)
                wet=np.stack((1-.31*damp,1-.27*damp,1-.24*damp),axis=1)
                attrs['COLOR_0']=add_acc(wet,'VEC3',5126)
            attrs['TEXCOORD_0']=add_acc(uv,'VEC2',5126);attrs['TANGENT']=add_acc(tangent,'VEC4',5126)
            prim['indices']=add_acc(remap.reshape(-1,1),'SCALAR',5123 if len(src)<=65535 else 5125,elements=True)
    # Repack only live accessors and views so splitting a UV seam never duplicates an entire mesh.
    refs=[]
    for mesh in doc['meshes']:
        for p in mesh['primitives']:
            refs.extend((p['attributes'],k) for k in p['attributes'])
            if 'indices' in p:refs.append((p,'indices'))
    for sk in doc.get('skins',[]):refs.append((sk,'inverseBindMatrices'))
    for anim in doc.get('animations',[]):
        for s in anim['samplers']:refs.extend(((s,'input'),(s,'output')))
    alive=sorted({d[k] for d,k in refs});amap={v:i for i,v in enumerate(alive)}
    for d,k in refs:d[k]=amap[d[k]]
    doc['accessors']=[accessors[i] for i in alive]
    viewrefs=doc['accessors']+doc['images']
    used=sorted({a['bufferView'] for a in viewrefs});vmap={v:i for i,v in enumerate(used)}
    newblob=bytearray();newviews=[]
    for old in used:
        a=views[old].copy();off=a.get('byteOffset',0);newblob.extend(b'\0'*(-len(newblob)%4))
        a['byteOffset']=len(newblob);newblob.extend(blob[off:off+a['byteLength']]);newviews.append(a)
    for a in viewrefs:a['bufferView']=vmap[a['bufferView']]
    doc['bufferViews']=newviews;doc['buffers']=[{'byteLength':len(newblob)}]
    doc.setdefault('extras',{})['costumeSurfaces']='original woven and worn material studies'
    raw=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();raw+=b' '*(-len(raw)%4)
    newblob.extend(b'\0'*(-len(newblob)%4))
    header=struct.pack('<4sII',b'glTF',2,28+len(raw)+len(newblob))
    temp=path.with_suffix('.glb.tmp')
    temp.write_bytes(header+struct.pack('<I4s',len(raw),b'JSON')+raw+struct.pack('<I4s',len(newblob),b'BIN\0')+newblob)
    temp.replace(path)
