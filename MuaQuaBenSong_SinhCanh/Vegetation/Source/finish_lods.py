"""Build portable standalone LOD1 meshes, then inspect the actual GLB buffers and material maps."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import time

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from build_botany import ground_plant


VEG=Path(__file__).resolve().parents[1]
GROUND={"grass_tuft":4211,"paddy_rice":3591,"riparian_sedge":6812}
RATIOS={"banana_clump":.32,"bamboo_clump":.22,"coconut_palm":.23,"ban_chua":.25,
        "luc_binh":.23,"co_bo_thap":.24,"go_dat_bo":.33,"Chuoi_Tripo_LOD":.22}
ORIGINAL_HASH={"Chuoi_Tripo":"4fb4a4b18883ad86c1212d5de8f8fc660c454d121bcd707354ecea0c3d1983f9",
               "Chuoi_Tripo_LOD":"b63811e7ebcddba9041748dd3dac06c5de9b56812ebfb08a1413ffb8b3f6de30"}


def read_model(path):
    raw=path.read_bytes()
    magic,ver,total,n,tag=struct.unpack_from("<4sIII4s",raw)
    assert (magic,ver,total,tag)==(b"glTF",2,len(raw),b"JSON"),path
    doc=json.loads(raw[20:20+n]);size,tag=struct.unpack_from("<I4s",raw,20+n)
    assert tag==b"BIN\0" and len(raw)==28+n+size
    return doc,memoryview(raw)[28+n:],hashlib.sha256(raw).hexdigest()


def array(doc,data,idx):
    desc=doc["accessors"][idx];view=doc["bufferViews"][desc["bufferView"]]
    dtype={5120:"i1",5121:"u1",5122:"<i2",5123:"<u2",5125:"<u4",5126:"<f4"}[desc["componentType"]]
    size=np.dtype(dtype).itemsize;cols={"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4}[desc["type"]]
    arr=np.ndarray((desc["count"],cols),dtype,buffer=data,offset=view.get("byteOffset",0)+desc.get("byteOffset",0),
                   strides=(view.get("byteStride",cols*size),size))
    if desc.get("normalized"):
        arr=arr.astype(np.float32)/np.iinfo(dtype).max
        if np.issubdtype(np.dtype(dtype),np.signedinteger):arr=np.maximum(arr,-1.)
    return arr


def inspect(path):
    doc,data,sha=read_model(path)
    assert not doc.get("extensionsRequired"), (path,doc.get("extensionsRequired"))
    assert all("uri" not in b for b in doc["buffers"])
    alpha={};image_sizes=[];image_hashes=[]
    for i,image in enumerate(doc.get("images",[])):
        view=doc["bufferViews"][image["bufferView"]];start=view.get("byteOffset",0)
        payload=data[start:start+view["byteLength"]];image_hashes.append(hashlib.sha256(payload).hexdigest())
        with Image.open(io.BytesIO(payload)) as im:
            im.load();image_sizes.append(im.size)
            if "A" in im.getbands():alpha[i]=im.getchannel("A").getextrema()
    mask=0
    for mat in doc["materials"]:
        if mat.get("alphaMode")=="MASK":
            tex=mat["pbrMetallicRoughness"]["baseColorTexture"]
            assert mat.get("doubleSided") and alpha[doc["textures"][tex["index"]]["source"]]==(0,255)
            mask+=1
    count=0;prims=0;corners=[];positive_normals=[]
    def walk(idx,world):
        nonlocal count,prims
        node=doc["nodes"][idx]
        if "matrix" in node:local=np.array(node["matrix"]).reshape(4,4).T
        else:
            local=np.eye(4);local[:3,:3]=Rotation.from_quat(node.get("rotation",[0,0,0,1])).as_matrix()@np.diag(node.get("scale",[1,1,1]))
            local[:3,3]=node.get("translation",[0,0,0])
        m=world@local
        if "mesh" in node:
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                attrs=prim["attributes"];p=array(doc,data,attrs["POSITION"]);ix=array(doc,data,prim["indices"]).ravel()
                assert np.isfinite(p).all() and ix.size%3==0 and ix.max()<len(p) and prim.get("mode",4)==4
                for k in ("NORMAL","TEXCOORD_0"):
                    a=array(doc,data,attrs[k]);assert len(a)==len(p) and np.isfinite(a).all()
                normal_len=np.linalg.norm(array(doc,data,attrs["NORMAL"]),axis=1)
                positive_normals.append(float(np.mean(abs(normal_len-1)<.04)))
                lo=p.min(0);hi=p.max(0)
                corners.extend((m@np.array([x,y,z,1.]))[:3] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2]))
                count+=len(ix)//3;prims+=1
        for child in node.get("children",[]):walk(child,m)
    for node in doc["scenes"][doc.get("scene",0)]["nodes"]:walk(node,np.eye(4))
    c=np.array(corners);bounds=np.round([c.min(0),c.max(0)],5)
    assert min(positive_normals)>.995,(path,min(positive_normals))
    return {"file":path.relative_to(VEG).as_posix(),"triangles":count,"primitives":prims,"materials":len(doc["materials"]),
            "embedded_images":len(image_sizes),"alpha_mask_materials":mask,"bytes":path.stat().st_size,
            "bounds":bounds.tolist(),"sha256":sha},Counter(image_hashes)


def lod_path(name):
    stem="Chuoi_Tripo" if name=="Chuoi_Tripo_LOD" else name
    return VEG/"LOD"/(stem+"_LOD1.glb")


def pack_command(executable):
    if executable:return [executable]
    direct=shutil.which("gltfpack")
    if direct:return [direct]
    js=VEG.parents[1]/".mqbs-render-qa"/"tools"/"node_modules"/"gltfpack"/"library.js"
    if js.is_file():
        # Let Node close its WASM worker handles naturally on Windows.
        adapter="""import fs from 'node:fs'; import {pathToFileURL} from 'node:url';
        const [module, ...args]=process.argv.slice(1);
        const {pack}=await import(pathToFileURL(module));
        const log=await pack(args,{read:p=>fs.readFileSync(p),write:(p,b)=>fs.writeFileSync(p,b)});
        if(log)process.stdout.write(log);"""
        return ["node","--input-type=module","-e",adapter,str(js)]
    raise RuntimeError("Install gltfpack or supply the binary with --gltfpack")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true");parser.add_argument("--gltfpack",help="Path to gltfpack executable")
    options=parser.parse_args();start=time.perf_counter();results=[]
    if not options.check:
        out=VEG/"LOD";out.mkdir(exist_ok=True)
        for name,seed in GROUND.items():
            plant=ground_plant(name,seed,True)
            # Preserve the full tier's envelope and soil contact when the silhouettes cross-fade.
            base=inspect(VEG/(name+".glb"))[0]["bounds"]
            allpos=np.vstack([sub[0] for sub in plant.data.values()]);lo=allpos.min(0);hi=allpos.max(0)
            neg=np.ones(3);np.divide(base[0],lo,out=neg,where=lo<-.001)
            pos=np.ones(3);np.divide(base[1],hi,out=pos,where=hi>.001)
            for geom in plant.data.values():
                vertices=np.array(geom[0]);geom[0]=list(vertices*np.where(vertices<0,neg,pos))
            plant.export(lod_path(name))
        cmd=pack_command(options.gltfpack)
        for name,ratio in RATIOS.items():
            dest=lod_path(name);temp=dest.with_suffix(".building.glb")
            if name == 'ban_chua':
                from build_ban_chua import build_distance
                build_distance(1, dest)
                continue
            result=subprocess.run([*cmd,"-i",str(VEG/(name+".glb")),"-o",str(temp),"-si",str(ratio),
                                   "-sa","-noq","-kn","-km","-ke"],capture_output=True,text=True)
            if result.returncode:raise RuntimeError(result.stderr or result.stdout or f"gltfpack failed for {name}")
            temp.replace(dest)
    for name in [*GROUND,*RATIOS,"Chuoi_Tripo"]:
        base,base_images=inspect(VEG/(name+".glb"))
        if name in ORIGINAL_HASH:assert base["sha256"]==ORIGINAL_HASH[name],name
        row={"asset":base}
        if name!="Chuoi_Tripo":
            low,low_images=inspect(lod_path(name))
            assert low["triangles"]<base["triangles"] and low_images==base_images,(name,low["triangles"])
            delta=np.array(low["bounds"])-base["bounds"];span=np.ptp(base["bounds"],axis=0)
            assert (np.abs(delta)/np.maximum(span,.015)).max()<.24,(name,delta,span)
            row["lod1"]=low;row["triangle_reduction_pct"]=round(100*(1-low["triangles"]/base["triangles"]),1)
        results.append(row)
        print(name,base["triangles"],row.get("lod1",{}).get("triangles","source"),flush=True)
    report={"utc":datetime.now(timezone.utc).isoformat(timespec="seconds"),"elapsed_seconds":round(time.perf_counter()-start,2),
        "unit":"metre; both Tripo source meshes and their derivative retain their original normalized import coordinates",
        "checks":"GLB 2 containers, active scene bounds, indices, finite geometry and UVs, unit normals, PBR material alpha, embedded images; LODs share identical image payloads and bounds tolerance; source Tripo hashes match",
        "assets":results}
    (VEG/"Kiem_tra_LOD.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":main()
