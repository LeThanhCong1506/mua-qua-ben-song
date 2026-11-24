"""Inspect glTF buffers and render an orthographic geometry proof (numpy, Pillow)."""
from pathlib import Path
import json
import math
import struct
import subprocess
import numpy as np
from PIL import Image, ImageDraw


DIR=Path(__file__).resolve().parents[1]
TYPES={"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4}
LAYOUT={5126:"<f4",5123:"<u2",5125:"<u4"}


def decode(path):
    data=path.read_bytes()
    tag,version,length,jlen,jtype=struct.unpack_from("<4s4I",data)
    assert (tag,version,length,jtype)==(b"glTF",2,len(data),0x4E4F534A)
    d=json.loads(data[20:20+jlen]); bo=20+jlen
    blen,bt=struct.unpack_from("<II",data,bo)
    assert bt==0x004E4942 and bo+8+blen==len(data)
    payload=data[bo+8:]; assert d["buffers"][0]["byteLength"]<=blen
    def get(i):
        a=d["accessors"][i]; v=d["bufferViews"][a["bufferView"]]; dt=np.dtype(LAYOUT[a["componentType"]])
        n=TYPES[a["type"]]; count=a["count"]
        o=v.get("byteOffset",0)+a.get("byteOffset",0)
        assert o%dt.itemsize==0 and dt.itemsize*n*count<=v["byteLength"] and o+dt.itemsize*n*count<=blen
        return np.frombuffer(payload,dt,count*n,offset=o).reshape((-1,n))
    return d,get


def geometry(path):
    d,get=decode(path)
    positions=[]; normals=[]; colors=[]
    for node in d.get("animations",[]):
        for s in node["samplers"]:
            ts=get(s["input"]).flatten(); out=get(s["output"])
            assert np.all(np.diff(ts)>0) and len(ts)==len(out) and np.isfinite(out).all()
    def walk(i,parent):
        n=d["nodes"][i]; x,y,z,w=n.get("rotation",[0,0,0,1]); M=np.eye(4)
        M[:3,:3]=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                           [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                           [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])@np.diag(n.get("scale",[1.]*3))
        M[:3,3]=n.get("translation",[0.,0.,0.]); M=parent@M
        if "mesh" in n:
            for prim in d["meshes"][n["mesh"]]["primitives"]:
                inds=get(prim["indices"]).reshape(-1,3)
                pos=get(prim["attributes"]["POSITION"]); norm=get(prim["attributes"]["NORMAL"])
                assert inds.size and inds.max()<len(pos) and np.isfinite(pos).all() and np.isfinite(norm).all()
                p=(pos@M[:3,:3].T+M[:3,3])[inds]
                no=norm[inds[:,0]]@np.linalg.inv(M[:3,:3])
                no/=np.maximum(1e-9,np.linalg.norm(no,axis=1)[:,None])
                m=d["materials"][prim["material"]]
                if m.get("alphaMode")=="BLEND":continue
                c=m["pbrMetallicRoughness"]["baseColorFactor"][:3]
                positions.append(p);normals.append(no);colors.append(np.broadcast_to(c,(len(p),3)))
        for j in n.get("children",[]):walk(j,M)
    for i in d["scenes"][0]["nodes"]:walk(i,np.eye(4))
    return np.concatenate(positions),np.concatenate(normals),np.concatenate(colors)


def main():
    for path in sorted((DIR/"Models").glob("*.glb")):
        p,n,c=geometry(path);print(path.stem,len(p),"triangles")
    p,n,c=geometry(DIR/"Riverside_Diorama.glb")
    p=p.astype("float32"); n=n.astype("float32"); c=c.astype("float32")
    eye=np.array([9.4,7.8,14.6]); eye/=np.linalg.norm(eye)
    right=np.cross((0.,1.,0.),eye);right/=np.linalg.norm(right); up=np.cross(eye,right)
    lit=np.array([-.59,.82,.37]);lit/=np.linalg.norm(lit)
    projected=np.stack([p@right,-(p@up)],axis=-1)
    full_w,full_h=1680,920; ss=2
    ext=projected.reshape((-1,2)); lo=ext.min(axis=0); hi=ext.max(axis=0)
    s=min((full_w-130)/(hi[0]-lo[0]),(full_h-96)/(hi[1]-lo[1]))
    screen=((projected-(hi+lo)*.5)*s+(full_w*.5,full_h*.5))*ss
    centers=p.mean(axis=1)
    # Ambient skylight + angled overcast daylight. Edge-on triangles are culled after projection.
    ndl=np.clip(n@lit,0,1);sky=.80+.17*np.clip(n[:,1],-.4,1)
    il=(sky[:,None]*np.array([.70,.78,.82]) + ndl[:,None]*np.array([.87,.75,.57]))
    ao=np.clip((centers[:,1]-.08)/.50,0,1)
    il*=.91+.09*ao[:,None]
    linear=np.clip(c*il*1.06,0,1)
    srgb=np.where(linear<.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)
    rgb=np.uint8(np.clip(srgb*255,0,255))
    front=np.dstack([screen,p@eye])
    lr=np.cross([0,1,0],lit);lr/=np.linalg.norm(lr);lu=np.cross(lit,lr)
    sh=np.stack([p@lr,-(p@lu)],axis=-1); sh_ext=sh.reshape((-1,2)); sh0=sh_ext.min(axis=0);sh1=sh_ext.max(axis=0)
    sv=(sh-(sh0+sh1)*.5)*(1980/max(sh1-sh0))+1024
    light=np.dstack([sv,p@lit])
    buf=struct.pack("<III",len(p),full_w*ss,full_h*ss)+front.astype("<f4").tobytes()+light.astype("<f4").tobytes()+rgb.tobytes()
    raw=subprocess.run(["node",str(Path(__file__).with_name("rasterize.cjs"))],input=buf,stdout=subprocess.PIPE,check=True).stdout
    out=Image.frombytes("RGB",(full_w*ss,full_h*ss),raw)
    out.resize((full_w,full_h),Image.Resampling.LANCZOS).save(DIR/"Riverside_Diorama.png",optimize=True)
    print("Rendered",len(p),"instanced triangles.")


if __name__=="__main__":main()
