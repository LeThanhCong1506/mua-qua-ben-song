"""Fit scanned hardwood boards to the three existing porch levels of the Tripo house.

Run with Python 3, NumPy and SciPy. Output coordinates match Nha_La_LOD.glb.
The surveyed house is instanced in the scene at eight metres per local unit.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import struct

import numpy as np
from scipy.spatial import cKDTree
from scene_glb import Scene

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parent / '.mqbs-render-qa' / 'house-refinement' / 'porch.glb'
SCALE = 8.0
STRIPS = [(0.010,.125),(.148,.237),(.258,.358),(.382,.460),(.487,.560),
          (.587,.681),(.711,.784),(.810,.879),(.913,.983)]


def house_triangles(path):
    with path.open('rb') as source:
        magic,version,_,length,typ=struct.unpack('<4sIII4s',source.read(20))
        if (magic,version,typ)!=(b'glTF',2,b'JSON'):
            raise ValueError('Expected an embedded glTF 2.0 house.')
        document=json.loads(source.read(length))
        source.read(8)
        data=source.read()
    def accessor(idx):
        row=document['accessors'][idx]; view=document['bufferViews'][row['bufferView']]
        dtype={5126:'<f4',5123:'<u2',5125:'<u4'}[row['componentType']]
        width={'SCALAR':1,'VEC3':3}[row['type']]
        offset=view.get('byteOffset',0)+row.get('byteOffset',0)
        stride=view.get('byteStride',np.dtype(dtype).itemsize*width)
        return np.ndarray((row['count'],width),dtype=dtype,buffer=data,offset=offset,strides=(stride,np.dtype(dtype).itemsize))
    prim=document['meshes'][0]['primitives'][0]
    return accessor(prim['attributes']['POSITION'])[accessor(prim['indices']).reshape(-1,3)].astype('f8')


class WalkingSurface:
    """Raycast only top-facing triangles of the selected floor, excluding posts and furniture."""
    def __init__(self,triangles,limits,zrange):
        e1=triangles[:,1]-triangles[:,0];e2=triangles[:,2]-triangles[:,0]
        cross=np.cross(e1,e2); y=triangles[:,:,1];z=triangles[:,:,2]
        mask=(cross[:,1]>.54*np.linalg.norm(cross,axis=1))&(y.mean(1)>limits[0])&(y.mean(1)<limits[1])
        mask &= (z.max(1)>zrange[0]) & (z.min(1)<zrange[1])
        self.faces=triangles[mask]
        self.edge1=e1[mask];self.edge2=e2[mask]
        self.buckets=defaultdict(list)
        for i,t in enumerate(self.faces):
            lo=np.floor(t[:,[0,2]].min(axis=0)/.025).astype(int)
            hi=np.floor(t[:,[0,2]].max(axis=0)/.025).astype(int)
            for a in range(lo[0],hi[0]+1):
                for b in range(lo[1],hi[1]+1):self.buckets[(a,b)].append(i)
        self.buckets={k:np.asarray(v,dtype='i4') for k,v in self.buckets.items()}
        self.vertices=self.faces.reshape(-1,3)
        self.tree=cKDTree(self.vertices[:,[0,2]])
        self.cache={}

    def ray(self,x,z):
        key=(round(x,6),round(z,6))
        if key in self.cache:return self.cache[key]
        ids=self.buckets.get((math.floor(x/.025),math.floor(z/.025)))
        result=None
        if ids is not None:
            p=self.faces[ids,0];u=self.edge1[ids];v=self.edge2[ids]
            den=u[:,0]*v[:,2]-u[:,2]*v[:,0]
            dx=x-p[:,0];dz=z-p[:,2]
            b=(dx*v[:,2]-dz*v[:,0])/den
            c=(u[:,0]*dz-u[:,2]*dx)/den
            hit=(b>=-.00015)&(c>=-.00015)&(b+c<=1.00015)
            if hit.any():result=float(np.max((p[:,1]+b*u[:,1]+c*v[:,1])[hit]))
        self.cache[key]=result
        return result

    def height(self,x,z):
        hit=self.ray(x,z)
        if hit is not None:return hit
        _,nearest=self.tree.query((x,z),k=4)
        return float(np.median(self.vertices[nearest,1]))


class Timber:
    def __init__(self):
        self.positions=[];self.uv=[];self.colors=[];self.triangles=[];self.count=0

    def vertex(self,p,uv,color):
        i=len(self.positions);self.positions.append(p);self.uv.append(uv);self.colors.append(color)
        return i

    def board(self,surface,x0,x1,z0,z1,rng,zone):
        if x1-x0<.055:return
        self.count+=1
        width=z1-z0;length=x1-x0
        # A dry fitted board rises about 6 mm above the unmodified scanned slab.
        # Its bottom is buried into the slab so bevels never reveal a floating edge.
        lift=rng.uniform(.00063,.00082)
        bevel=rng.uniform(.00017,.00026)
        grainStart=rng.uniform(.02,.9);repeat=rng.uniform(1.35,1.95)
        grainDir=rng.choice([-1,1]);row=STRIPS[(self.count*5+rng.integers(0,4))%len(STRIPS)]
        if rng.random()<.45:row=row[::-1]
        variation=rng.uniform(.80,1.06)
        tone=np.array([rng.uniform(.91,.99),rng.uniform(.94,1.0),rng.uniform(.93,1.01)])*variation
        if zone=='step':tone*=.94
        wave=rng.uniform(0,math.tau);offset=rng.uniform(.001,.004)
        def top(x,z):
            across=np.clip((z-z0)/width,0,1)
            crown=.000105*math.sin(math.pi*across)
            irregular=.000055*math.sin((x-x0)*41+wave)*math.sin(across*math.pi)
            # The final porch plank is very slightly crowned where the old left
            # corner rolls upward against its post. Keep the lip/riser uncovered.
            leftCorner=.00062*math.exp(-((x+.369)/.012)**2-((z-.343)/.006)**2)
            return surface.height(x,z)+lift+crown+irregular+leftCorner
        def uv(x,z):
            return (grainStart+grainDir*(x-x0)*SCALE/repeat, row[0]+(row[1]-row[0])*(z-z0)/width)
        def stain(x,z):
            damp=.035*math.sin(x*18+z*38+wave)+.022*math.sin(x*43-z*21+wave)
            return np.clip(tone*(1+damp),.45,1.0)
        xs=np.r_[x0,np.linspace(x0+bevel,x1-bevel,max(4,math.ceil(length/.0108))),x1]
        # The scan has two short, worn ridges next to the original nosings.
        # Additional stations follow their curvature without lifting the whole board.
        for ridgeX,ridgeZ in [(-.369,.343),(.357,.408)]:
            if z0-.004<ridgeZ<z1+.004:
                fine=np.arange(ridgeX-.017,ridgeX+.017,.0017)
                xs=np.unique(np.r_[xs,fine[(fine>x0+bevel)&(fine<x1-bevel)]])
        rings=[]
        for station,x in enumerate(xs):
            zl=z0+.00010*math.sin(x*43+wave)
            zh=z1+.00011*math.sin(x*33+wave+.92)
            endCut=bevel if station in (0,len(xs)-1) else 0
            profile=[(zl,-.00113),(zl,-bevel-endCut),(zl+bevel,-endCut),
                     (zl+width*.34,-endCut),(zl+width*.66,-endCut),
                     (zh-bevel,-endCut),(zh,-bevel-endCut),(zh,-.00113)]
            ring=[]
            for z,cut in profile:
                ring.append(self.vertex((x,top(x,z)+cut,z),uv(x,z),stain(x,z)*(.72 if cut<-.001 else 1)))
            rings.append(ring)
        for a,b in zip(rings,rings[1:]):
            for k in range(8):
                j=(k+1)%8
                self.triangles.extend(((a[k],a[j],b[j]),(a[k],b[j],b[k])))
        for ring,reverse in [(rings[0],True),(rings[-1],False)]:
            for j in range(1,7):
                face=(ring[0],ring[j],ring[j+1])
                self.triangles.append(face[::-1] if reverse else face)
        if rng.random() < (.81 if zone=='step' else .60):
            for x in (x0+offset+.0026,x1-offset-.0026):
                z=(z0+z1)*.5+rng.uniform(-.2,.2)*width
                y=top(x,z)+.000045
                rad=rng.uniform(.00058,.00087)
                center=self.vertex((x,y+.00004,z),uv(x,z),stain(x,z)*.66)
                rim=[]
                for k in range(8):
                    a=math.tau*k/8;px=x+rad*math.cos(a);pz=z+rad*math.sin(a)
                    rim.append(self.vertex((px,top(px,pz)+.000032,pz),uv(px,pz),stain(px,pz)*rng.uniform(.63,.81)))
                self.triangles.extend((center,rim[(k+1)%8],rim[k]) for k in range(8))

    def save_mesh(self,scene,name,material):
        pos=np.asarray(self.positions);tri=np.asarray(self.triangles)
        corners=pos[tri];fn=np.cross(corners[:,1]-corners[:,0],corners[:,2]-corners[:,0])
        normals=np.zeros_like(pos)
        for k in range(3):np.add.at(normals,tri[:,k],fn)
        normals/=np.maximum(1e-12,np.linalg.norm(normals,axis=1))[:,None]
        node=scene.geometry(name,pos,normals,tri,material,self.uv,source='Measured Tripo house floor. Separate fitted boards with scanned Poly Haven Wood Planks.')
        primitive=scene.d['meshes'][scene.d['nodes'][node]['mesh']]['primitives'][0]
        primitive['attributes']['COLOR_0']=scene.accessor(self.colors)
        return len(tri)


def splitAtPosts(start,end,zHigh):
    intervals=[(start,end)]
    posts=[(-.405,-.376,.334),(-.062,-.033,.3435),(.380,.410,.334)]
    for a,b,z in posts:
        if zHigh<=z:continue
        kept=[]
        for lo,hi in intervals:
            if a>lo:kept.append((lo,min(a,hi)))
            if b<hi:kept.append((max(b,lo),hi))
        intervals=kept
    return intervals


def floor_rows(mesh,surface,rng,box,n,zone):
    xmin,xmax,zmin,zmax=box
    widths=rng.uniform(.90,1.11,n);bounds=np.r_[zmin,zmin+np.cumsum(widths)*(zmax-zmin)/widths.sum()]
    joists=np.linspace(xmin,xmax,max(4,round((xmax-xmin)/.107)+1))
    for row,(low,high) in enumerate(zip(bounds,bounds[1:])):
        gap=rng.uniform(.00045,.00062)
        z0=low+gap*.5;z1=high-gap*.5
        idx=1+row%3;seams=[xmin]
        while idx<len(joists)-1:
            if xmax-joists[idx]>.076:seams.append(joists[idx]+rng.uniform(-.00036,.00036))
            idx+=int(rng.integers(2,4))
        seams.append(xmax)
        for x0,x1 in zip(seams,seams[1:]):
            for lo,hi in splitAtPosts(x0,x1,z1) if zone=='porch' else [(x0,x1)]:
                # Retain only the original walkable surface; the raised interior
                # platform and door/wall threshold are deliberately outside these runs.
                sample=np.linspace(lo,hi,max(5,math.ceil((hi-lo)/.006)))
                valid=[all(surface.ray(x,z) is not None for z in (z0+.0003,(z0+z1)*.5,z1-.0003)) for x in sample]
                edges=np.flatnonzero(np.diff(np.r_[False,valid,False]))
                for i,j in edges.reshape(-1,2):
                    left=sample[i]+gap*.5;right=sample[j-1]-gap*.5
                    if right-left>.055:mesh.board(surface,left,right,z0,z1,rng,zone)


def build(source,output):
    rng=np.random.default_rng(180741)
    triangles=house_triangles(source)
    floor=WalkingSurface(triangles,(.074,.094),(-.32,.366))
    middle=WalkingSurface(triangles,(.036,.058),(.346,.407))
    lower=WalkingSurface(triangles,(.008,.027),(.392,.438))
    s=Scene();textures=ROOT/'Textures'/'Wood'
    albedo=s.texture('Wood Planks · colour',textures/'albedo.jpg')
    normal=s.texture('Wood Planks · OpenGL tangent normal',textures/'normal.jpg')
    rough=s.texture('Wood Planks · roughness',textures/'roughness.jpg')
    m=s.insert('materials',{'name':'Ván gỗ già · hiên và bậc',
        'pbrMetallicRoughness':{'baseColorTexture':{'index':albedo},'baseColorFactor':[.859,.929,.961,1.0],
                               'roughnessFactor':.90,'metallicFactor':0,'metallicRoughnessTexture':{'index':rough}},
        'normalTexture':{'index':normal,'scale':.70},
        'extras':{'scan':'Poly Haven · Wood Planks · Amal Kumar · CC0'}})
    deck=Timber();inside=Timber();steps=Timber()
    floor_rows(deck,floor,rng,(-.403,.404,.2301,.3466),7,'porch')
    floor_rows(inside,floor,rng,(-.120,.377,-.257,.204),21,'inside')
    floor_rows(steps,middle,rng,(-.331,.365,.3665,.3950),2,'step')
    floor_rows(steps,lower,rng,(-.322,.365,.4055,.4283),2,'step')
    counts=[]
    for geometry,name in [(deck,'Hiên · ván dài'),(steps,'Hai bậc · mặt ván giữ mũi bậc gốc'),(inside,'Gian trong · mặt sàn')]:
        if geometry.count:counts.append((name,geometry.count,geometry.save_mesh(s,name,m)))
    s.d['asset']['extras']={'sourceHouse':source.name,'coordinates':'Original Tripo house local; scene instance is scale 8, Y-up.',
                            'metresPerUnit':SCALE,'finish':'Measured relief, mild weathering, staggered butt joints and flush wood pegs.'}
    s.save(output)
    return counts


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--house',type=Path,default=ROOT/'Models'/'Nha_La_LOD.glb')
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args()
    for name,n,faces in build(args.house,args.output):
        print(f'{n:3d} boards, {faces:6d} triangles | {name}')
    print(args.output)
