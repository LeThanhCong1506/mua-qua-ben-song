"""Small binary glTF writer and static source importer for the riverside habitat."""
import io
import json
import math
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def matrix_of(node):
    if 'matrix' in node:
        return np.array(node['matrix']).reshape(4,4).T
    matrix = np.eye(4)
    matrix[:3,:3] = Rotation.from_quat(node.get('rotation',[0,0,0,1])).as_matrix() @ np.diag(node.get('scale',[1,1,1]))
    matrix[:3,3] = node.get('translation',[0,0,0])
    return matrix


def transform(x,y,z,yaw=0,scale=1):
    q=Rotation.from_euler('y',yaw,degrees=True).as_quat().tolist()
    return matrix_of({'translation':[x,y,z],'rotation':q,'scale':[scale]*3 if np.isscalar(scale) else scale})


class Scene:
    def __init__(self):
        self.d={'asset':{'version':'2.0','generator':'Mưa Qua Bến Sông · sinh cảnh'},'scene':0,'scenes':[{'name':'Mưa Qua Bến Sông','nodes':[]}],
                'nodes':[],'meshes':[],'materials':[],'buffers':[],'bufferViews':[],'accessors':[],'textures':[],'images':[],'samplers':[{'magFilter':9729,'minFilter':9987,'wrapS':10497,'wrapT':10497}]}
        self.binary=bytearray()
        self.sources={}

    def insert(self,key,data):
        i=len(self.d.setdefault(key,[])); self.d[key].append(data);return i

    def view(self,data,target=None):
        self.binary.extend(b'\0'*(-len(self.binary)%4))
        row={'buffer':0,'byteOffset':len(self.binary),'byteLength':len(data)}
        if target:row['target']=target
        self.binary.extend(data)
        return self.insert('bufferViews',row)

    def accessor(self,values,kind='VEC3',component=5126,bounds=False):
        dtype={5126:'<f4',5125:'<u4',5123:'<u2'}[component]
        v=np.asarray(values,dtype=dtype)
        a={'bufferView':self.view(v.tobytes(),34963 if kind=='SCALAR' else 34962),'componentType':component,'count':int(v.shape[0]),'type':kind}
        if bounds:
            a['min']=v.min(0).tolist();a['max']=v.max(0).tolist()
        return self.insert('accessors',a)

    def texture(self,name,data,mime='image/jpeg'):
        if isinstance(data,Path):data=data.read_bytes()
        im=self.insert('images',{'name':name,'mimeType':mime,'bufferView':self.view(data)})
        return self.insert('textures',{'source':im,'sampler':0})

    def node(self,node):
        i=self.insert('nodes',node);self.d['scenes'][0]['nodes'].append(i);return i

    def geometry(self,name,positions,normals,faces,mat,uv,detail=None,source='Original site model'):
        attrs={'POSITION':self.accessor(positions,bounds=True),'NORMAL':self.accessor(normals),'TEXCOORD_0':self.accessor(uv,'VEC2')}
        if detail is not None:attrs['TEXCOORD_1']=self.accessor(detail,'VEC2')
        ids=np.asarray(faces).reshape(-1)
        m=self.insert('meshes',{'name':name,'extras':{'provenance':source},'primitives':[{'attributes':attrs,'indices':self.accessor(ids,'SCALAR',5125 if len(positions)>65535 else 5123),'material':mat}]})
        return self.node({'name':name,'mesh':m})

    def camera(self,name,eye,target,fov):
        cam=self.insert('cameras',{'name':name,'type':'perspective','perspective':{'yfov':math.radians(fov),'znear':.035,'zfar':170}})
        back=np.asarray(eye)-target;back/=np.linalg.norm(back)
        right=np.cross([0,1,0],back);right/=np.linalg.norm(right)
        orient=np.column_stack((right,np.cross(back,right),back))
        return self.node({'name':name,'camera':cam,'translation':list(eye),'rotation':Rotation.from_matrix(orient).as_quat().tolist(),'extras':{'target':list(target)}})

    def source(self,path,label):
        path=Path(path)
        with path.open('rb') as handle:
            magic,version,tot,n,tag=struct.unpack('<4sIII4s',handle.read(20))
            if (magic,version,tag)!=(b'glTF',2,b'JSON'):raise ValueError(path)
            src=json.loads(handle.read(n));nb,tag=struct.unpack('<I4s',handle.read(8));binary=handle.read(nb)
        keys=['accessors','bufferViews','images','samplers','textures','materials','meshes']
        offsets={k:len(self.d[k]) for k in keys}
        self.binary.extend(b'\0'*(-len(self.binary)%4))
        base=len(self.binary);self.binary.extend(binary)
        for v in src.get('bufferViews',[]):v['byteOffset']=v.get('byteOffset',0)+base
        for a in src['accessors']:
            if 'bufferView' in a:a['bufferView']+=offsets['bufferViews']
            for key in ('indices','values'):
                if key in a.get('sparse',{}):a['sparse'][key]['bufferView']+=offsets['bufferViews']
        for i in src.get('images',[]):
            if 'bufferView' in i:i['bufferView']+=offsets['bufferViews']
            elif not i.get('uri','').startswith('data:'):raise ValueError(f'External texture: {path}')
        for t in src.get('textures',[]):
            for key,ref in [('source','images'),('sampler','samplers')]:
                if key in t:t[key]+=offsets[ref]
        def reindex_texture(obj):
            for key,v in obj.items():
                if isinstance(v,dict):
                    if 'index' in v and key.lower().endswith('texture'):v['index']+=offsets['textures']
                    reindex_texture(v)
        for m in src.get('materials',[]):reindex_texture(m)
        for i,mesh in enumerate(src['meshes']):
            mesh.setdefault('extras',{}).update({'sourceFile':path.name,'provenance':label})
            for p in mesh['primitives']:
                for attrib in (p['attributes'],*p.get('targets',[])):
                    for k in attrib:attrib[k]+=offsets['accessors']
                for k,ref in [('indices','accessors'),('material','materials')]:
                    if k in p:p[k]+=offsets[ref]
        for k in keys:self.d[k].extend(src.get(k,[]))
        for k in ('extensionsUsed','extensionsRequired'):
            self.d[k]=list(dict.fromkeys(self.d.get(k,[])+[e for e in src.get(k,[]) if e!='KHR_lights_punctual']))
        merged=[]
        def descend(i,world):
            n=src['nodes'][i];mat=world@matrix_of(n)
            if 'mesh' in n:merged.append((n['mesh']+offsets['meshes'],mat))
            for child in n.get('children',[]):descend(child,mat)
        for idx in src['scenes'][src.get('scene',0)]['nodes']:descend(idx,np.eye(4))
        return merged

    def plants(self,obj,placements,name,gpu=True):
        if not placements:return
        for mesh,local in obj:
            tr=np.stack([m@local for m in placements])
            if len(placements)<5 or not gpu:
                for i,m in enumerate(tr):
                    self.node({'name':f'{name}_{i+1:03d}','mesh':mesh,'matrix':m.T.reshape(-1).tolist()})
                continue
            scales=np.linalg.norm(tr[:,:3,:3],axis=1)
            if (np.linalg.det(tr[:,:3,:3])<0).any():raise ValueError('Mirrored instances require explicit handling')
            rot=Rotation.from_matrix(tr[:,:3,:3]/scales[:,None,:]).as_quat()
            attrs={'TRANSLATION':self.accessor(tr[:,:3,3],bounds=True),'ROTATION':self.accessor(rot,'VEC4'),'SCALE':self.accessor(scales)}
            self.node({'name':name,'mesh':mesh,'extensions':{'EXT_mesh_gpu_instancing':{'attributes':attrs}},'extras':{'count':len(placements)}})
            for k in ('extensionsUsed','extensionsRequired'):
                if 'EXT_mesh_gpu_instancing' not in self.d.setdefault(k,[]):self.d[k].append('EXT_mesh_gpu_instancing')

    def save(self,path):
        self.binary.extend(b'\0'*(-len(self.binary)%4))
        self.d['buffers']=[{'byteLength':len(self.binary)}]
        for k in ('extensionsUsed','extensionsRequired'):
            if not self.d.get(k):self.d.pop(k,None)
        js=json.dumps(self.d,ensure_ascii=False,separators=(',',':')).encode('utf8');js+=b' '*(-len(js)%4)
        path.parent.mkdir(parents=True,exist_ok=True)
        temp=path.with_suffix('.tmp')
        with temp.open('wb') as handle:
            handle.write(struct.pack('<4sIII4s',b'glTF',2,28+len(js)+len(self.binary),len(js),b'JSON'))
            handle.write(js);handle.write(struct.pack('<I4s',len(self.binary),b'BIN\0'));handle.write(self.binary)
        temp.replace(path)
