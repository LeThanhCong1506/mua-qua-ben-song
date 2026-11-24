"""Bake linear sky visibility from a finished riverside GLB to the ground's actual UV0.

Run with Python, numpy, Pillow, scipy and embreex:
    python bake_ground_occlusion.py ../Models/Sinh_canh_ven_song.glb
"""
import argparse
import io
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh


class GLB:
    def __init__(self,path):
        with path.open("rb") as f:
            tag,version,size,jlen,jtag=struct.unpack("<4sIII4s",f.read(20))
            if (tag,version,size,jtag)!=(b"glTF",2,path.stat().st_size,b"JSON"):
                raise ValueError("Expected a glTF 2.0 binary scene")
            self.doc=json.loads(f.read(jlen))
            n,tag=struct.unpack("<I4s",f.read(8))
            if tag!=b"BIN\0":raise ValueError("Missing binary buffer")
            self.bin=f.read(n)

    def data(self,i):
        a=self.doc["accessors"][i];v=self.doc["bufferViews"][a["bufferView"]]
        dt=np.dtype({5126:"<f4",5125:"<u4",5123:"<u2",5121:"u1"}[a["componentType"]])
        w={"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4}[a["type"]]
        return np.ndarray((a["count"],w),dtype=dt,buffer=self.bin,
                          offset=v.get("byteOffset",0)+a.get("byteOffset",0),
                          strides=(v.get("byteStride",w*dt.itemsize),dt.itemsize))

    def image(self,index):
        image=self.doc["images"][self.doc["textures"][index]["source"]]
        view=self.doc["bufferViews"][image["bufferView"]]
        b=view.get("byteOffset",0)
        return Image.open(io.BytesIO(self.bin[b:b+view["byteLength"]]))

    def nodes(self):
        def walk(idx,parent):
            n=self.doc["nodes"][idx]
            if "matrix" in n:
                mat=np.asarray(n["matrix"],"f4").reshape(4,4).T
            else:
                mat=np.eye(4,dtype="f4")
                mat[:3,:3]=Rotation.from_quat(n.get("rotation",[0,0,0,1])).as_matrix() @ np.diag(n.get("scale",[1,1,1]))
                mat[:3,3]=n.get("translation",[0,0,0])
            world=parent@mat
            if "mesh" in n:
                ext=n.get("extensions",{}).get("EXT_mesh_gpu_instancing",{}).get("attributes",{})
                if ext:
                    count=self.doc["accessors"][next(iter(ext.values()))]["count"]
                    transforms=np.tile(np.eye(4,dtype="f4"),(count,1,1))
                    if "ROTATION" in ext:transforms[:,:3,:3]=Rotation.from_quat(self.data(ext["ROTATION"])).as_matrix()
                    if "SCALE" in ext:transforms[:,:3,:3]*=self.data(ext["SCALE"])[:,None,:]
                    if "TRANSLATION" in ext:transforms[:,:3,3]=self.data(ext["TRANSLATION"])
                    transforms=world@transforms
                else:
                    transforms=world[None,:,:]
                yield n,self.doc["meshes"][n["mesh"]],transforms
            for child in n.get("children",[]):yield from walk(child,world)
        for root in self.doc["scenes"][self.doc.get("scene",0)]["nodes"]:
            yield from walk(root,np.eye(4,dtype="f4"))


def ground_points(scene,ground,transform,size):
    attr=ground["attributes"]
    p=scene.data(attr["POSITION"])@transform[:3,:3].T+transform[:3,3]
    uv=scene.data(attr["TEXCOORD_0"])
    us,iu=np.unique(uv[:,0],return_inverse=True);vs,iv=np.unique(uv[:,1],return_inverse=True)
    if len(us)*len(vs)!=len(p):raise ValueError("Ground UV0 must be a rectangular grid")
    lattice=np.empty((len(vs),len(us),3),dtype="f4");lattice[iv,iu]=p
    u=(np.arange(size)+.5)/size
    iu=np.searchsorted(us,u).clip(1,len(us)-1)-1
    iv=np.searchsorted(vs,u).clip(1,len(vs)-1)-1
    fx=((u-us[iu])/(us[iu+1]-us[iu]))[None,:,None]
    fy=((u-vs[iv])/(vs[iv+1]-vs[iv]))[:,None,None]
    # The builder's triangles divide each cell along its upper-right/lower-left diagonal.
    a=lattice[iv[:,None],iu];b=lattice[iv[:,None],iu+1]
    d=lattice[iv[:,None]+1,iu];c=lattice[iv[:,None]+1,iu+1]
    position=np.where(fx+fy<=1.,a+fx*(b-a)+fy*(d-a),c+(1.-fy)*(b-c)+(1.-fx)*(d-c))
    return np.ascontiguousarray(position.reshape(-1,3),dtype="f4")


def cutout_geometry(scene,prim,positions,tri,material):
    tex=material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    alpha=np.asarray(scene.image(tex).convert("RGBA"))[:,:,3]
    h,w=alpha.shape
    uv=scene.data(prim["attributes"]["TEXCOORD_0"])[tri]
    # Subdivide mask cards, then retain coverage from the real embedded alpha, including holes.
    # Small geometrically folded palm leaflets already have closely spaced edges.
    if "pinna" in material["name"]:
        template=np.eye(3,dtype="f4")[None,:,:]
    else:
        A,B,C=np.eye(3,dtype="f4");D,E,F=(A+B)*.5,(B+C)*.5,(C+A)*.5
        template=np.asarray([[A,D,F],[D,B,E],[F,E,C],[D,E,F]],dtype="f4")
    pieces=[]
    for bary in template:
        probe=np.einsum("i,nij->nj",bary.mean(0),uv)
        keep=alpha[(probe[:,1]*h).astype(int).clip(0,h-1),(probe[:,0]*w).astype(int).clip(0,w-1)] >= 255*material.get("alphaCutoff",.5)
        if keep.any():
            pieces.append(np.einsum("ij,njk->nik",bary,positions[tri[keep]]))
    if not pieces:return np.empty((0,3),"f4"),np.empty((0,3),"i4")
    vertices=np.concatenate(pieces).reshape(-1,3)
    return vertices,np.arange(len(vertices),dtype="i4").reshape(-1,3)


def make_bvh(scene,nodes,bounds):
    hard,soft=EmbreeScene(),EmbreeScene()
    handles=[];counts=[0,0]
    for node,mesh,matrices in nodes:
        name=node.get("name","").lower()
        if (name.startswith(("rainwater","river_and_drain","flooded_rice","water_meander","floodplain"))
            or "flame" in name):
            continue
        for prim in mesh["primitives"]:
            mat=scene.doc["materials"][prim["material"]]
            if mat.get("alphaMode")=="BLEND" or mat.get("extras",{}).get("water"):continue
            pos=scene.data(prim["attributes"]["POSITION"])
            tri=scene.data(prim["indices"]).reshape(-1,3).astype("i4")
            is_leaf=(mat.get("alphaMode")=="MASK")
            if is_leaf:pos,tri=cutout_geometry(scene,prim,pos,tri,mat)
            if not len(tri):continue
            porous=is_leaf or any(tag in name for tag in ("grass","co_bo_thap","sedge","rice","luc_binh","chuoi_tripo"))
            if "terrain_continu" in name:porous=False
            group=int(porous)
            origin,ext=pos.mean(0),np.max(np.ptp(pos,axis=0))
            centers=matrices[:,:3,:3]@origin+matrices[:,:3,3]
            radii=np.linalg.norm(matrices[:,:3,:3],axis=1).max(1)*ext
            good=(centers[:,0]>=bounds[0]-radii)&(centers[:,0]<=bounds[1]+radii)&(centers[:,2]>=bounds[2]-radii)&(centers[:,2]<=bounds[3]+radii)
            mats=matrices[good]
            stride=max(1,150000//len(tri))
            for start in range(0,len(mats),stride):
                batch=mats[start:start+stride]
                verts=pos[None,:,:]@batch[:,:3,:3].transpose(0,2,1)+batch[:,None,:3,3].reshape(-1,1,3)
                fs=tri[None,:,:]+np.arange(len(batch),dtype="i4")[:,None,None]*len(pos)
                handles.append(TriangleMesh((hard,soft)[group],np.ascontiguousarray(verts.reshape(-1,3),dtype="f4"),
                                           np.ascontiguousarray(fs.reshape(-1,3),dtype="i4")))
                counts[group]+=fs.size//3
    print("Traced opaque triangles and alpha-tested vegetation triangles:",*counts,flush=True)
    return hard,soft,handles


def sky_visibility(points,size,hard,soft,rays):
    out=np.empty(len(points),dtype="f4")
    # AO multiplies indirect lighting. A hit on cutout vegetation only partially attenuates the sky.
    rng=np.random.default_rng(72471)
    for first in range(0,len(points),size*60):
        pts=points[first:first+size*60].copy()
        pts[:,1]+=.032
        rot=rng.uniform(0,2*math.pi,len(pts)).astype("f4")
        total=np.zeros(len(pts),dtype="f4");weight=0.
        for i in range(rays):
            q=(i+.5)/rays;phase=rot+i*2.39996323;cos_el=math.sqrt(q)
            d=np.empty_like(pts);d[:,0]=cos_el*np.cos(phase);d[:,2]=cos_el*np.sin(phase);d[:,1]=math.sqrt(1.-q)
            solid=np.minimum(hard.run(pts,d,query="DISTANCE"),25.)
            leaves=np.minimum(soft.run(pts,d,query="DISTANCE"),25.)
            blocked=.50*np.exp(-solid/.72)+.50*np.exp(-solid/3.70)
            leaf_block=.40*(.60*np.exp(-leaves/.63)+.40*np.exp(-leaves/4.25))
            blocked+=np.where(leaves<solid,(1-blocked)*leaf_block,0.)
            w=.65+.35*math.sqrt(1-q);total+=w*blocked;weight+=w
        out[first:first+len(pts)]=1.-total/weight
    density=gaussian_filter(1-out.reshape(size,size),.78)
    return np.uint8(np.clip(1-density,0,1)*255+.5)


def attach(path,scene,ground,image_bytes,since):
    doc=scene.doc;material=doc["materials"][ground["material"]]
    if path.stat().st_mtime_ns!=since:raise RuntimeError("The scene changed during baking; keep the newer scene and rebake.")
    out=bytearray(scene.bin[:doc["buffers"][0]["byteLength"]]);out+=b"\0"*(-len(out)%4)
    offset=len(out);out.extend(image_bytes)
    name="Ground ambient visibility"
    old=material.get("occlusionTexture",{}).get("index")
    if old is not None and doc["images"][doc["textures"][old]["source"]].get("name")==name:
        image_id=doc["textures"][old]["source"]
        view_id=doc["images"][image_id]["bufferView"]
        old_view=doc["bufferViews"][view_id]
        # Replace the final embedded image in place on repeated bakes.
        if old_view.get("byteOffset",0)+old_view["byteLength"]>=offset-3:
            offset=old_view["byteOffset"];del out[offset:];out.extend(image_bytes)
        doc["bufferViews"][view_id]={"buffer":0,"byteOffset":offset,"byteLength":len(image_bytes)}
        texture_id=old
    else:
        view_id=len(doc["bufferViews"]);doc["bufferViews"].append({"buffer":0,"byteOffset":offset,"byteLength":len(image_bytes)})
        image_id=len(doc["images"]);doc["images"].append({"name":name,"mimeType":"image/png","bufferView":view_id})
        texture_id=len(doc["textures"]);doc["textures"].append({"source":image_id})
    material["occlusionTexture"]={"index":texture_id,"texCoord":0,"strength":.82}
    doc["buffers"][0]["byteLength"]=len(out);out+=b"\0"*(-len(out)%4)
    header=json.dumps(doc,ensure_ascii=False,separators=(",",":")).encode();header+=b" "*(-len(header)%4)
    tmp=path.with_suffix(".ground-ao.tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<4sIII4s",b"glTF",2,28+len(header)+len(out),len(header),b"JSON"));f.write(header)
        f.write(struct.pack("<I4s",len(out),b"BIN\0"));f.write(out)
    if path.stat().st_mtime_ns!=since:raise RuntimeError("Concurrent scene update before writing the bake.")
    tmp.replace(path)


def bake(path,output_png,size=1024,rays=32):
    path=Path(path);since=path.stat().st_mtime_ns
    scene=GLB(path);nodes=list(scene.nodes())
    node,mesh,mats=next(x for x in nodes if x[0].get("name","").startswith("Terrain_continu"))
    ground=mesh["primitives"][0]
    points=ground_points(scene,ground,mats[0],size)
    x,z=points[:,0],points[:,2]
    hard,soft,handles=make_bvh(scene,nodes,(x.min()-9,x.max()+9,z.min()-9,z.max()+9))
    im=Image.fromarray(sky_visibility(points,size,hard,soft,rays))
    data=io.BytesIO();im.save(data,format="PNG",optimize=True);payload=data.getvalue()
    attach(path,scene,ground,payload,since)
    dest=Path(output_png);dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".ao.tmp");tmp.write_bytes(payload);tmp.replace(dest)
    print("Ground visibility (0-255) percentiles 0/5/50/95/100:",np.percentile(np.asarray(im),[0,5,50,95,100]).round(1),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene",type=Path);ap.add_argument("--output",type=Path)
    ap.add_argument("--size",type=int,default=1024);ap.add_argument("--rays",type=int,default=32)
    args=ap.parse_args()
    bake(args.scene,args.output or args.scene.resolve().parents[1]/"Textures"/"Ground"/"Che_khuat.png",args.size,args.rays)
