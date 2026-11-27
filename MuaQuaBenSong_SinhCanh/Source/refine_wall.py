"""Inset split-bamboo woven panels. Output uses the measured Tripo house's local coordinates."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
import math
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from scene_glb import Scene


ROOT=Path(__file__).resolve().parents[1]
PITCH=.00465  # 37.2 mm centres once the source house has its in-scene eightfold scale.
COUNT=24
WIDTH=.469
AMP=.00032
# Coordinates measured in an exterior-facing, axis-clipped orthographic probe of the Tripo mesh.
# The horizontal coordinate of the right elevation is -Z. Every row and column sits inside its timber.
FRONT_ROWS=[(.098,.1588),(.1721,.2119),(.224,.3092)]
SIDE_ROWS=[(.0990,.1668),(.1815,.2156),(.2292,.3098)]
FRONT_COLS=[(-.3746,-.3351),(-.3303,-.1636),(-.1454,-.0644),
            (.1733,.2148),(.2170,.2652),(.2673,.3500),(.3520,.3833)]
SIDE_COLS=[(-.2065,-.1606),(-.1573,-.1109),(-.1075,-.0751),
           (-.0612,.0160),(.0194,.0917),(.1087,.1517),(.1558,.2079),(.2112,.2687),(.2718,.3120)]


def image_bytes(image,mode):
    file=BytesIO()
    image.save(file,format=mode,**({"quality":93,"subsampling":0} if mode=="JPEG" else {"compress_level":5}))
    return file.getvalue()


def twill(value):
    phase=np.mod(value,12.)
    return np.minimum(phase,12.-phase)


def relief(a,b,side):
    if side==0:
        return np.cos((b-.5+twill(np.floor(a))-.5)*(math.pi/2))
    return -np.cos((np.floor(b)+twill(a-.5)-.5)*(math.pi/2))


def make_materials(scene):
    # The same two-over/two-under source drives the micromesh and the mipmapped flat-panel map.
    with Image.open(ROOT/"References"/"Thot_nan_tre.png") as source:
        fibres=np.asarray(source.convert("RGB"),dtype="f4")/255.
    size=2048
    q=(np.arange(size,dtype="f4")+.5)*(COUNT/size)
    s,t=np.meshgrid(q,q)
    rng=np.random.default_rng(16394)
    grad=[]
    for side in (0,1):
        perp,along=(s,t) if side==0 else (t,s)
        lane=np.floor(perp).astype(int)%COUNT
        fringe=perp%1-.5
        widthj=.467+.007*np.sin(2*math.pi*(along/COUNT+lane*.3))
        width=np.abs(fringe)/widthj
        edge=np.clip((1.-width)*11.,0.,1.)
        roll=.70+.30*edge
        palette=rng.uniform(.84,1.12,COUNT)[lane]
        shift=rng.uniform(0,1,COUNT)[lane]
        # Each strip retains continuous real fibres from the split-bamboo scan.
        # Integer harmonics keep the slight variation at the edge of the tile seamless.
        u=(shift+.049*(fringe+.5)+.0018*np.sin(2*math.pi*along*3/COUNT+shift))%1.
        v=(along/COUNT+shift)%1.
        H,W=fibres.shape[:2]
        pigment=fibres[(v*H).astype(int),(u*W).astype(int)]
        # The cream and umber strips differ in fibre density and sun exposure.
        lum=pigment@[.25,.62,.13]
        pigment=np.clip(.76*pigment+.24*lum[:,:,None],0,1)
        pigment*=np.array([.81,.795,.77] if side==0 else [.79,.77,.74])
        pigment*=palette[:,:,None]
        bark=relief(s,t,side)
        h=.56*bark+.17*edge+.075*(1-width**2)+.08*(lum-.5)
        pore=lum-gaussian_filter(lum,(1.2,4.) if side==0 else (4.,1.2),mode='wrap')
        grad.append((width<1,roll,pigment,h,pore))
    has0,e0,c0,h0,p0=grad[0];has1,e1,c1,h1,p1=grad[1]
    is_top=has0 & (~has1|(h0>=h1))
    visible=has0|has1
    color=np.where(is_top[:,:,None],c0,c1)
    height=np.where(is_top,h0,h1)
    edges=np.where(is_top,e0,e1)
    grain=np.where(is_top,p0,p1)*visible
    color*=np.clip(1.+grain*.82,.80,1.16)[:,:,None]
    # Gentle self-shadow remains shallow so local lamplight can describe the relief.
    color*=np.clip(.945+.055*height+.04*(edges-1.),.82,1.04)[:,:,None]
    color[~visible]=[.245,.175,.10]
    height=np.where(visible,height,-.62)
    tex=scene.texture("Split bamboo · longitudinal fibres and woven strands",
                      image_bytes(Image.fromarray(np.uint8(np.clip(color*255,0,255))),"JPEG"))
    filtered=gaussian_filter(height,.72,mode="wrap")+.56*grain
    dy=(np.roll(filtered,-1,axis=0)-np.roll(filtered,1,axis=0))*.5
    dx=(np.roll(filtered,-1,axis=1)-np.roll(filtered,1,axis=1))*.5
    n=np.stack((-dx*6.4,-dy*6.4,np.ones_like(dx)),axis=-1)
    n/=np.linalg.norm(n,axis=2,keepdims=True)
    nt=scene.texture("Split bamboo · bevels, fibres and crossing normals",
                     image_bytes(Image.fromarray(np.uint8((n*.5+.5)*255)),"PNG"),"image/png")
    orm=np.zeros((size,size,3),"u1")
    orm[:,:,0]=np.uint8(np.where(visible,np.clip(.83+.13*height+.06*edges,.61,1.),.66)*255)
    orm[:,:,1]=np.uint8(np.clip(.65+.16*(1.-edges)+.12*(.5-height)-.42*grain,.45,.96)*255)
    orm_tex=scene.texture("Split bamboo · ambient exposure and fibre roughness",
                          image_bytes(Image.fromarray(orm),"PNG"),"image/png")
    ids=[]
    for label,normal_scale in [("Woven wall · near interlaced splints",.34),("Woven wall · inset panels",.85)]:
        ids.append(scene.insert("materials",{"name":label,"doubleSided":False,
                      "pbrMetallicRoughness":{"baseColorTexture":{"index":tex},"metallicFactor":0,
                                               "roughnessFactor":1,"metallicRoughnessTexture":{"index":orm_tex}},
                      "normalTexture":{"index":nt,"scale":normal_scale},
                      "occlusionTexture":{"index":orm_tex,"strength":.46}}))
    return ids


def house_mesh(path):
    b=path.read_bytes(); n=struct.unpack_from("<I",b,12)[0]; doc=json.loads(b[20:20+n]);blob=memoryview(b)[28+n:]
    def accessor(i,w):
        a=doc["accessors"][i];v=doc["bufferViews"][a["bufferView"]];d=np.dtype({5126:"<f4",5125:"<u4",5123:"<u2"}[a["componentType"]])
        return np.ndarray((a["count"],w),d,buffer=blob,offset=v.get("byteOffset",0)+a.get("byteOffset",0),
                          strides=(v.get("byteStride",w*d.itemsize),d.itemsize))
    prim=doc["meshes"][0]["primitives"][0]
    p=accessor(prim["attributes"]["POSITION"],3);idx=accessor(prim["indices"],1).reshape(-1,3)
    tri=p[idx];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    n/=np.maximum(1e-10,np.linalg.norm(n,axis=1)[:,None])
    return tri.mean(axis=1),n


def fit_panel(points,normals,side,rect):
    u=points[:,0] if side=="front" else -points[:,2]
    v=points[:,1];axis=2 if side=="front" else 0;d=points[:,axis]
    estimate=.2213 if side=="front" else .4064
    a,b,c,e=rect
    # Outward triangle samples constrain the layer to the actual planar infill.
    include=(u>=a)&(u<=b)&(v>=c)&(v<=e)&(normals[:,axis]>.42)&(abs(d-estimate)<.0020)
    sel=np.flatnonzero(include)
    if len(sel)<4:
        raise ValueError(f"Cannot fit {side} panel {rect} to its measured substrate")
    center=np.array([(a+b)/2,(c+e)/2])
    m=np.stack((u[sel]-center[0],v[sel]-center[1],np.ones(len(sel))),axis=-1)
    median=np.median(d[sel]); good=np.abs(d[sel]-median)<.00095
    weights=np.linalg.lstsq(m[good],d[sel][good],rcond=None)[0] if good.sum()>=4 else (0.,0.,median)
    # A constrained slope avoids extrapolation near the edge of an existing frame post.
    sx,sy=np.clip(weights[:2],-.014,.014)
    return float(sx),float(sy),float(weights[2]-sx*center[0]-sy*center[1])


class Patch:
    def __init__(self):
        self.vertices=[];self.normals=[];self.uv=[];self.tris=[]
    def polygon(self,coords,mapping):
        if len(coords)<3:return
        coords=np.array(coords)
        area=np.sum(coords[:,0]*np.roll(coords[:,1],-1)-coords[:,1]*np.roll(coords[:,0],-1))
        if abs(area)<1.e-13:return
        if area<0:coords=coords[::-1]
        base=len(self.vertices)
        for u,v in coords:
            pos,n,uv=mapping(u,v);self.vertices.append(pos);self.normals.append(n);self.uv.append(uv)
        self.tris.extend((base,base+j,base+j+1) for j in range(1,len(coords)-1))


def clipped(points,rect):
    for axis,value,sign in [(0,rect[0],1),(0,rect[1],-1),(1,rect[2],1),(1,rect[3],-1)]:
        if not points:break
        out=[];a=points[-1];da=(a[axis]-value)*sign
        for b in points:
            db=(b[axis]-value)*sign
            if (da>0)!=(db>0):
                f=da/(da-db)
                out.append((a[0]+f*(b[0]-a[0]),a[1]+f*(b[1]-a[1])))
            if db>=0:out.append(b)
            a,da=b,db
        points=out
    return points


def weave_face(side,rect,plane,formed,output,phase,strip_offset=(0,0)):
    u0,u1,v0,v1=rect;sx,sy,base=plane
    angle=math.radians(46 if side=="front" else 43)
    co,si=math.cos(angle),math.sin(angle)
    def phasepos(u,v):
        return ((u*co+v*si)/PITCH+phase,(-u*si+v*co)/PITCH+phase*.37)
    def inverse(s,t):
        a=(s-phase)*PITCH;b=(t-phase*.37)*PITCH
        return a*co-b*si,a*si+b*co
    def point(u,v,h,du,dv):
        depth=sx*u+sy*v+base+h
        x,y,z=(-sx-du,-sy-dv,1.) if side=="front" else (1.,-sy-dv,sx+du)
        length=math.sqrt(x*x+y*y+z*z)
        pos=(u,v,depth) if side=="front" else (depth,v,-u)
        s,t=phasepos(u,v)
        return pos,(x/length,y/length,z/length),((s+strip_offset[0])/COUNT,(t+strip_offset[1])/COUNT)
    corners=[(u0,v0),(u1,v0),(u1,v1),(u0,v1)]
    if not formed:
        output.polygon(corners,lambda u,v:point(u,v,.00093,0,0))
        return
    space=[phasepos(u,v) for u,v in corners]
    for axis in (0,1):
        perp=[v[axis] for v in space];along=[v[1-axis] for v in space]
        for lane in range(math.floor(min(perp)),math.floor(max(perp))+1):
            # Each real strip crests at two crossings and passes beneath the next two.
            def geom(u,v):
                s,t=phasepos(u,v)
                a,b=(s,t) if axis==0 else (t,s)
                across=a-(lane+.5)
                if axis==0:
                    twist=math.cos((t-.5+float(twill(lane))-.5)*math.pi/2)
                    db=-math.sin((t+float(twill(lane))-1.)*math.pi/2)*math.pi/2
                else:
                    ph=(lane+float(twill(s-.5))-.5)*math.pi/2
                    twist=-math.cos(ph); db=math.sin(ph)*math.pi/2*(1 if (s-.5)%12<6 else -1)
                h=.00106+AMP*twist+.000083*(1-(across/WIDTH)**2)
                da=-.000166*across/WIDTH**2/PITCH;db=db*AMP/PITCH
                hs,ht=(da,db) if axis==0 else (db,da)
                return point(u,v,h,hs*co-ht*si,hs*si+ht*co)
            for j in range(math.floor(min(along)),math.ceil(max(along))):
                # One vertex row per crossing, with a smooth integrally bevelled transverse ridge.
                for ca,cb in [(-WIDTH,0.),(0.,WIDTH)]:
                    aa=lane+.5+ca;ab=lane+.5+cb
                    verts=[(aa,j),(ab,j),(ab,j+1),(aa,j+1)]
                    poly=[inverse(a,b) if axis==0 else inverse(b,a) for a,b in verts]
                    output.polygon(clipped(poly,rect),geom)


def create(path,house):
    scene=Scene();materials=make_materials(scene)
    points,normals=house_mesh(house);batches=defaultdict(Patch);npanels=0
    for side,cols,rows in [("front",FRONT_COLS,FRONT_ROWS),("right",SIDE_COLS,SIDE_ROWS)]:
        for i,(a,b) in enumerate(cols):
            for j,(c,d) in enumerate(rows):
                if j>0 and ((side=="front" and i==1) or (side=="right" and i in (3,4))):continue
                rect=(a,b,c,d);plane=fit_panel(points,normals,side,rect)
                formed=(side=="front" and i>=3) or (side=="right" and i<=2)
                # Twelve strips across and four along repeat the twill geometry.
                # Shift only by whole repeats so adjacent panels sample different
                # fibres while colour and physical crossings still coincide.
                strip_offset=(12*((i+j)%2),4*((2*i+j)%6))
                weave_face(side,rect,plane,formed,batches[(side,formed)],1.23 if side=="front" else .71,strip_offset)
                npanels+=1
    # Front transom above the door, behind the protected full-width header. The upper
    # gable and the roof stay on the source model.
    for a,b in [(-.3795,-.065),(-.031,.138),(.175,.381)]:
        rect=(a,b,.3318,.383)
        weave_face("front",rect,fit_panel(points,normals,"front",rect),False,batches[("front",False)],1.23)
        npanels+=1
    total=0
    for (side,formed),p in batches.items():
        label=side+(" · handwoven split-bamboo splints" if formed else " · fitted twill panels")
        scene.geometry(label,p.vertices,p.normals,p.tris,materials[0 if formed else 1],p.uv,
                       source="Original bamboo weave and measured Tripo house panel placement")
        total+=len(p.tris)
    if total>80000:raise ValueError(f"Wall refinement exceeds face budget: {total}")
    path.parent.mkdir(exist_ok=True,parents=True);scene.save(path)
    print(f"{path}: {npanels} measured panel fields, {total} triangles, {len(batches)} mesh batches.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--house",type=Path,default=ROOT/"Models"/"Nha_La_LOD.glb")
    parser.add_argument("--output",type=Path,default=ROOT.parent/".mqbs-render-qa"/"house-refinement"/"wall.glb")
    args=parser.parse_args();create(args.output,args.house)
