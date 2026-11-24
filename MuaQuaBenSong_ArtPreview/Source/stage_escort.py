"""Assemble a three-actor motion study from the authored character GLBs."""
import json
import math
import struct
from copy import deepcopy
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]


def read(path):
    raw=path.read_bytes()
    length=struct.unpack_from("<I",raw,12)[0]
    return json.loads(raw[20:20+length]), raw[28+length:]


def values(doc, buf, index):
    a=doc["accessors"][index]
    view=doc["bufferViews"][a["bufferView"]]
    assert a["componentType"]==5126
    width={"SCALAR":1,"VEC3":3,"VEC4":4}[a["type"]]
    return np.ndarray((a["count"],width),dtype="<f4",buffer=buf,
                      offset=view.get("byteOffset",0)+a.get("byteOffset",0),
                      strides=(view.get("byteStride",4*width),4))


def curve(keyframes, t, rotation):
    times,keys=keyframes
    i=max(0,min(len(times)-2,int(np.searchsorted(times,t,side="right"))-1))
    if len(times)==1: return keys[0]
    f=np.clip((t-times[i])/(times[i+1]-times[i]),0,1)
    a,b=keys[i],keys[i+1]
    if rotation and np.dot(a,b)<0: b=-b
    value=a+(b-a)*f
    return value/np.linalg.norm(value) if rotation else value


def clips_of(d,b):
    results={}
    for anim in d.get("animations",[]):
        curves={}
        for ch in anim["channels"]:
            samp=anim["samplers"][ch["sampler"]]
            curves[(ch["target"]["node"],ch["target"]["path"])]=(values(d,b,samp["input"])[:,0],values(d,b,samp["output"]))
        results[anim["name"]]=curves
    return results


def smooth(x):
    x=min(1,max(0,x))
    return x*x*(3-2*x)


def build(assistance=False):
    d={"asset":{"version":"2.0","generator":"Mưa Qua Bến Sông · multi-actor motion study"},
       "scene":0,"scenes":[{"name":"Đồng đội đưa hai người dân ra bến","nodes":[]}],
       "nodes":[],"meshes":[],"materials":[],"skins":[],"bufferViews":[],"accessors":[],
       "textures":[],"images":[],"samplers":[],
       "animations":[{"name":"Escort_To_Landing","channels":[],"samplers":[]}]}
    out=bytearray()
    anim=d["animations"][0]
    def add(values_,type_):
        data=np.asarray(values_,dtype="<f4")
        while len(out)%4: out.append(0)
        vi=len(d["bufferViews"])
        d["bufferViews"].append({"buffer":0,"byteOffset":len(out),"byteLength":data.nbytes})
        out.extend(data.tobytes())
        a={"bufferView":vi,"componentType":5126,"type":type_,"count":len(data)}
        if type_=="SCALAR": a.update(min=[float(data.min())],max=[float(data.max())])
        d["accessors"].append(a)
        return len(d["accessors"])-1
    timeline=np.linspace(0,3.4,69) if assistance else np.linspace(0,8,97)
    if assistance:
        anim["name"]="Help_Civilian_Stand"
        d["scenes"][0]["name"]="Đỡ người dân đứng dậy"
    input_id=add(timeline,"SCALAR")
    def track(node,path,array):
        a=add(array,"VEC4" if path=="rotation" else "VEC3")
        s=len(anim["samplers"])
        anim["samplers"].append({"input":input_id,"output":a,"interpolation":"LINEAR"})
        anim["channels"].append({"sampler":s,"target":{"node":node,"path":path}})
    roles=[
        ("DongDoi","teammate.glb",-.36,.70,.15,.05),
        ("NguoiDanNu","civil_female.glb",.34,-.05,.45,.52),
        ("NguoiDanNam","civil_male.glb",-.22,-1.0,.83,.25)]
    if assistance: roles=[("DongDoi","teammate.glb",0,-.35,0,0),("NguoiDanNu","civil_female.glb",0,.35,0,0)]
    for role,file,x,z,start,phase in roles:
        source,buf=read(BASE/"Characters"/file)
        orig=deepcopy(source)
        off={k:len(d[k]) for k in ("nodes","materials","meshes","skins","accessors","bufferViews",
                                    "textures","images","samplers")}
        while len(out)%4: out.append(0)
        offset=len(out); out.extend(buf)
        for v in source["bufferViews"]: v["byteOffset"]=offset+v.get("byteOffset",0)
        for a in source["accessors"]: a["bufferView"]+=off["bufferViews"]
        for m in source["meshes"]:
            for p in m["primitives"]:
                p["attributes"]={k:v+off["accessors"] for k,v in p["attributes"].items()}
                if "indices" in p: p["indices"]+=off["accessors"]
                if "material" in p: p["material"]+=off["materials"]
        for n in source["nodes"]:
            n["name"]=role+"_"+n.get("name","Node")
            if "children" in n: n["children"]=[i+off["nodes"] for i in n["children"]]
            if "skin" in n: n["skin"]+=off["skins"]
            if "mesh" in n: n["mesh"]+=off["meshes"]
        for skin in source.get("skins",[]):
            skin["joints"]=[j+off["nodes"] for j in skin["joints"]]
            if "skeleton" in skin: skin["skeleton"]+=off["nodes"]
            if "inverseBindMatrices" in skin: skin["inverseBindMatrices"]+=off["accessors"]
        for img in source.get("images",[]):
            if "bufferView" in img: img["bufferView"]+=off["bufferViews"]
        for tex in source.get("textures",[]):
            if "source" in tex: tex["source"]+=off["images"]
            if "sampler" in tex: tex["sampler"]+=off["samplers"]
        for material in source["materials"]:
            pbr=material.get("pbrMetallicRoughness",{})
            for name,fields in (("baseColorTexture",pbr),("metallicRoughnessTexture",pbr),
                                ("normalTexture",material),("occlusionTexture",material),("emissiveTexture",material)):
                if name in fields: fields[name]["index"]+=off["textures"]
        for k in off: d[k].extend(source.get(k,[]))
        wrapper=len(d["nodes"])
        d["nodes"].append({"name":role,"children":[j+off["nodes"] for j in source["scenes"][source.get("scene",0)]["nodes"]],"translation":[x,0,z-2.1]})
        d["scenes"][0]["nodes"].append(wrapper)
        clips=clips_of(orig,buf)
        if assistance:
            d["nodes"][wrapper]["translation"]=[0,0,z]
            if role=="NguoiDanNu":d["nodes"][wrapper]["rotation"]=[0,1,0,0]
            motion=clips["HelpUp" if role=="DongDoi" else "AssistedRise"]
            for (node,path),keys in motion.items():
                track(node+off["nodes"],path,[curve(keys,t,path=="rotation") for t in timeline])
            continue
        gait=clips.get("Escort",clips["Walk"])
        idle=clips["Idle"]
        period=max(float(a[-1]) for a,b in gait.values())
        ip=max(float(a[-1]) for a,b in idle.values())
        for node,path in sorted(set(idle)|set(gait)):
            rot=path=="rotation"
            base=np.array(orig["nodes"][node].get(path,{"rotation":[0,0,0,1],"translation":[0,0,0],"scale":[1,1,1]}[path]))
            series=[]
            for t in timeline:
                idleval=curve(idle[node,path],(t+phase)%ip,rot) if (node,path) in idle else base
                gaitval=curve(gait[node,path],(max(0,t-start)+phase)%period,rot) if (node,path) in gait else base
                w=smooth((t-start)/.32)*smooth((7.35+start*.25-t)/.45)
                if rot and np.dot(idleval,gaitval)<0: gaitval=-gaitval
                v=idleval+(gaitval-idleval)*w
                series.append(v/np.linalg.norm(v) if rot else v)
            if any(np.linalg.norm(a-base)>1e-5 for a in series): track(node+off["nodes"],path,series)
        # Integrate the gait envelope so the group eases into and out of motion.
        positions=[]; distance=0.; prev=0.
        for t in timeline:
            speed=.66*smooth((t-start)/.32)*smooth((7.35+start*.25-t)/.45)
            distance+=(prev+speed)*.5*(timeline[1]-timeline[0]) if positions else 0.
            positions.append([x+.065*math.sin(distance*1.4+phase),0,z-2.1+distance])
            prev=speed
        track(wrapper,"translation",positions)
    while len(out)%4: out.append(0)
    d["buffers"]=[{"byteLength":len(out)}]
    raw=json.dumps(d,separators=(",",":"),ensure_ascii=False).encode()
    raw+=b" "*(-len(raw)%4)
    path=BASE/"Scenes"/("Assistance.glb" if assistance else "Escort.glb"); path.parent.mkdir(exist_ok=True)
    path.write_bytes(struct.pack("<4sII",b"glTF",2,28+len(raw)+len(out))+struct.pack("<I4s",len(raw),b"JSON")+raw+struct.pack("<I4s",len(out),b"BIN\0")+out)
    print(path.name,len(anim["channels"]),"animated channels")


if __name__=="__main__":
    build()
    build(assistance=True)
