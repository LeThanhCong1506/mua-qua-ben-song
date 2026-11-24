"""Finish reusable metre-scale house modules from the riverside kit and refined house."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import argparse
import json
import math
import random
import struct
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "MuaQuaBenSong_ArtPreview/Environment/Source"))
import build_environment as kit

BOARD_ROWS = [(.032,.117),(.154,.232),(.279,.349),(.405,.452),(.494,.55),(.602,.672),(.719,.773),(.826,.878),(.923,.970)]


class TimberGeometry(kit.Geometry):
    """Each board samples one oriented strip of the scanned wood atlas."""
    def plank(self, center, dims, mat, seed=0, grain=False):
        start = len(self.parts[mat])
        super().plank(center, dims, mat, seed, grain)
        major, width, thin = sorted(range(3), key=lambda i: -dims[i])
        key = sum(round(1000*v)*k for v,k in zip(center, (777,407,31))) + seed
        lo, hi = BOARD_ROWS[key % len(BOARD_ROWS)]
        offset = (key % 791)/791
        for i in range(start, len(self.parts[mat])):
            p,n,_ = self.parts[mat][i]
            u = (p[major]-center[major])/1.54+offset
            if abs(n[major])>.7:
                u += (p[thin]-center[thin])*.45
            v = (p[width]-center[width])/dims[width]+.5
            self.parts[mat][i] = p,n,(u,lo + (hi-lo)*v)


class HouseSource:
    def __init__(self):
        raw = (ROOT/"Models/Nha_La_Tinh_Xao.glb").read_bytes()
        n = struct.unpack_from("<I",raw,12)[0]
        self.doc = json.loads(raw[20:20+n])
        self.blob = raw[28+n:]
        self.bitmaps = {}

    def bytes_for(self, index):
        v = self.doc["bufferViews"][index]
        o = v.get("byteOffset",0)
        return self.blob[o:o+v["byteLength"]]

    def bitmap(self, source):
        if source not in self.bitmaps:
            item = self.doc["images"][source]
            b = self.bytes_for(item["bufferView"])
            if source in (10,11,12,13):
                im = Image.open(BytesIO(b)).convert("RGB")
                im.thumbnail((1024,1024),Image.Resampling.LANCZOS)
                stream = BytesIO()
                im.save(stream,"JPEG",quality=92,subsampling=0)
                b = stream.getvalue()
                mime = "image/jpeg"
            else:
                mime = item["mimeType"]
            self.bitmaps[source] = (b,mime)
        return self.bitmaps[source]


class Export(kit.Export):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.imported = {}

    def thatch_surfaces(self):
        if hasattr(self,"straw_maps"): return self.straw_maps
        rng=np.random.default_rng(8421)
        n=512; y,x=np.mgrid[0:n,0:n]/n
        drift=.008*np.sin(2*np.pi*(y+2*x))+.005*np.sin(2*np.pi*(2*y+4*x))
        along=x+drift
        broad=.5*np.sin(2*np.pi*(12*along))+ .5*np.sin(2*np.pi*(29*along+.21*np.cos(2*np.pi*y)))
        split=np.sin(2*np.pi*87*along)*.20+np.sin(2*np.pi*169*along)*.13
        noise=rng.normal(0,.11,(n,n))
        relief=broad*.37+split+noise
        c=np.clip(np.array([128,105,69])+relief[:,:,None]*[39,32,23]+(.5*np.sin(2*np.pi*(y+2*x)))[:,:,None]*[7,7,6],0,255)
        dx=np.roll(relief,1,1)-np.roll(relief,-1,1);dy=np.roll(relief,1,0)-np.roll(relief,-1,0)
        normal=np.dstack((dx*.42,dy*.24,np.ones((n,n))))
        normal=127.5*(1+normal/np.linalg.norm(normal,axis=2,keepdims=True))
        ids=[]
        for key,data in [("Nipa underlay / dry lengthwise fibre",c),("Nipa underlay / fibre relief",normal)]:
            out=BytesIO();Image.fromarray(np.uint8(data)).save(out,"JPEG",quality=92,subsampling=0)
            imgs=self.d.setdefault("images",[]);tex=self.d.setdefault("textures",[])
            ids.append(len(tex));tex.append({"source":len(imgs)})
            imgs.append({"name":key,"mimeType":"image/jpeg","bufferView":self.view(out.getvalue())})
        self.straw_maps=ids
        return ids

    def house_texture(self, index):
        if index not in self.imported:
            t = self.source.doc["textures"][index]
            source = t["source"]
            raw,mime = self.source.bitmap(source)
            images = self.d.setdefault("images",[])
            textures = self.d.setdefault("textures",[])
            ii = len(images)
            images.append({"name":self.source.doc["images"][source]["name"],"bufferView":self.view(raw),"mimeType":mime})
            entry = {"source":ii}
            if "sampler" in t:
                samplers = self.d.setdefault("samplers",[])
                s = self.source.doc["samplers"][t["sampler"]]
                if s not in samplers: samplers.append(s)
                entry["sampler"] = samplers.index(s)
            self.imported[index] = len(textures)
            textures.append(entry)
        return self.imported[index]

    def copy_material(self, number):
        item = deepcopy(self.source.doc["materials"][number])
        item.pop("occlusionTexture",None)  # The house-space AO has a unique unwrap.
        for obj in (item,item["pbrMetallicRoughness"]):
            for k,t in obj.items():
                if k.endswith("Texture"): t["index"] = self.house_texture(t["index"])
        return item

    def mat(self,key):
        if key in self.materials: return self.materials[key]
        if key.startswith("thatch"):
            color,normal=self.thatch_surfaces()
            f=[.86,1,.74,.93,.69,.9][int(key[-1])]
            item={"name":"Nipa underlay","doubleSided":True,"pbrMetallicRoughness":{"baseColorTexture":{"index":color},
                  "baseColorFactor":[f,f*.98,f*.92,1],"metallicFactor":0,"roughnessFactor":.97},"normalTexture":{"index":normal,"scale":.62}}
        elif key.startswith(("timber","wet","edge")):
            item = self.copy_material(5)
            tones = {"timber":[.88,.83,.77],"wet":[.47,.48,.46],"edge":[1.,.94,.83]}
            group = key.rstrip("0123456789")
            factor = [1,.87,.75,.95,.82][int(key[-1])]
            p = item["pbrMetallicRoughness"]
            p["baseColorFactor"] = [v*factor for v in tones[group]]+[1]
            p["roughnessFactor"] = .58 if group=="wet" else .92
        elif key in ("iron","iron_worn"):
            item = self.copy_material(6)
            if key=="iron_worn":
                p = item["pbrMetallicRoughness"]
                p["baseColorFactor"] = [1,.97,.89,1]
                p["roughnessFactor"] = .39
        elif key in ("rope","rope_shadow"):
            item = self.copy_material(7)
            item["pbrMetallicRoughness"]["baseColorFactor"] = ([1,.85,.58,1] if key=="rope" else [.57,.48,.36,1])
        else:
            return super().mat(key)
        item["name"] = item["name"]+" / "+key
        i = len(self.d["materials"])
        self.d["materials"].append(item)
        self.materials[key] = i
        return i

    def add_refined_roof(self):
        material = len(self.d["materials"])
        self.d["materials"].append(self.copy_material(1))
        src = self.source.doc
        views = {}
        accessors = {}
        def acc(i):
            if i not in accessors:
                a = deepcopy(src["accessors"][i]); vi = a["bufferView"]
                if vi not in views:
                    v = deepcopy(src["bufferViews"][vi])
                    vi2 = self.view(self.source.bytes_for(vi),v.get("target"))
                    if "byteStride" in v: self.d["bufferViews"][vi2]["byteStride"]=v["byteStride"]
                    views[vi] = vi2
                a["bufferView"] = views[vi]
                accessors[i] = len(self.d["accessors"]); self.d["accessors"].append(a)
            return accessors[i]
        # House roof is floor-centred and normalized; kit roof origin sits between the eaves.
        root = len(self.d["nodes"])
        self.d["nodes"].append({"name":"Mái lá dừa nước","scale":[5.36,4.12,4.41],"translation":[0,-1.25,.018],"children":[]})
        self.d["nodes"][0]["children"].append(root)
        for mi in range(1,5):
            m = deepcopy(src["meshes"][mi])
            for p in m["primitives"]:
                p["attributes"] = {k:acc(v) for k,v in p["attributes"].items()}
                p["indices"] = acc(p["indices"]); p["material"] = material
            node = len(self.d["nodes"])
            self.d["nodes"].append({"name":m["name"],"mesh":len(self.d["meshes"])})
            self.d["nodes"][root]["children"].append(node); self.d["meshes"].append(m)


def peg(g,x,y,z,direction=(0,0,1),r=.007,mat="iron_worn"):
    tip=kit.add((x,y,z),kit.mul(direction,.003))
    g.rod((x,y,z),tip,r,r*.76,mat,9)


def dress_door(asset):
    f = asset.nodes[0]["geometry"]; g = asset.nodes[1]["geometry"]
    for x in (-.58,.58):
        for y in (1.95,2.06):
            peg(f,x,y,.081,r=.013,mat="edge1")
    # The wrap of each hinge is pinned to the leaf. The outside contact position is retained.
    for h in (.30,1.57):
        for lo in (-.055,-.018,.020):
            g.rod((.007,h+lo,.049),(.007,h+lo+.027,.049),.016,.015,"iron",12)
        g.rod((.007,h-.064,.049),(.007,h+.060,.049),.006,.006,"iron_worn",12)
        g.rod((.007,h+.057,.049),(.007,h+.066,.049),.013,.009,"iron_worn",12)
    for h in (.887,1.012): peg(g,.88,h,.051,r=.008)
    for i in (1,2,4,5):
        x=.073+i*.148
        for y in (.30,1.57): peg(g,x,y,.0315,mat="iron")


def dress_shutter(a):
    g=a.nodes[0]["geometry"]
    g.plank((0,.79,.091),(1.14,.04,.13),"wet1")
    for s in (-1,1):
        for y in (.974,1.51):
            x=s*.548
            g.plank((x+s*.04,y,.128),(.095,.018,.008),"iron")
            g.rod((x,y-.033,.128),(x,y+.034,.128),.009,.009,"iron_worn",10)
            peg(g,x+s*.058,y,.133,r=.005)
        for y in (.862,1.626):
            for x in (.58,.773): peg(g,s*x,y,.109,r=.005,mat="edge2")
    for x in (-.26,0,.26):
        for y in (.858,1.646): g.rod((x,y,-.02),(x,y+.013,-.02),.014,.014,"bamboo_ring",9)


def dress_wall(a):
    g=a.nodes[0]["geometry"]; rng=random.Random(392)
    for i in range(14):
        x=-1.135+i*.174+rng.uniform(-.025,.024)
        for y in (.24,1.25,1.9):
            peg(g,x+rng.uniform(-.012,.012),y,.040,r=.006,mat="iron")
        if i%3==1:
            y=rng.uniform(.28,1.51)
            p=[(x,y,.0404),(x+.006,y+.023,.0405),(x+.003,y+.075,.0405),(x,y+.12,.0404)]
            g.face(p,"knot",(0,0,1))


def dress_floor(a):
    g=a.nodes[0]["geometry"]
    for i in range(12):
        x=-1.09+i*.198
        for z in (-.48,.48):
            for side in (-1,1):
                peg(g,x+side*.048,.127,z,(0,1,0),.0049,"iron")
    for z in (-.57,.57):
        g.plank((0,.017,z),(2.30,.029,.067),"wet2")


def dress_post(a):
    g=a.nodes[0]["geometry"]
    for y in (.17,.28,1.89,2.31):
        peg(g,0,y,.076,r=.011,mat="edge2")
    # Flat sides keep the bindings tight against a squared post.
    for k in range(3):
        yy=2.105+k*.026
        p=[(-.077,yy+.046,-.066),(-.078,yy+.042,.065),(-.066,yy+.036,.080),
           (.064,yy-.017,.080),(.080,yy-.015,.063),(.080,yy-.014,-.064),(.064,yy,-.081),(-.065,yy+.044,-.081),(-.077,yy+.046,-.066)]
        g.line(p,.0044,"rope",7)
    g.line([(.012,2.147,.081),(.023,2.124,.087),(.044,2.134,.09),(.052,2.093,.092),(.063,2.059,.086)],.0049,"rope",7)


def dress_fence(a):
    g=a.nodes[0]["geometry"]
    for i,x in enumerate((-1.,-.33,.33,1.)):
        h=.89+.075*math.sin(i*3+1); dx=.055*math.sin(i*.91)
        g.rod((x+dx,h+.0003,0),(x+dx,h+.0027,0),.025,.023,"knot",12)
        for k,y in enumerate((.32,.67)):
            cy=y-.035*(x+1.13)/2.26
            cx=x+dx*cy/h
            for n in (-1,1):
                p=[(cx-.044,cy+n*.026,-.026),(cx-.046,cy+n*.028,.047),(cx-.033,cy+n*.025,.079),
                   (cx+.033,cy-n*.025,.081),(cx+.046,cy-n*.023,.047),(cx+.041,cy-n*.024,-.028),
                   (cx,cy-.030,-.038),(cx-.044,cy+n*.026,-.026)]
                g.line(p,.0057,"rope",6)
            g.line([(cx+.018,cy-.012,.082),(cx+.026,cy-.025,.084),(cx+.031,cy-.067,.079)],.0044,"rope_shadow",5)
    for y in (.32,.67):
        for x in (-.87,-.52,-.16,.23,.57,.88):
            cy=y-.035*(x+1.13)/2.26
            g.rod((x,cy,.047),(x+.009,cy-.0002,.047),.031,.032,"bamboo_ring",10)
        for x,sg in ((-1.13,-1),(1.13,1)):
            cy=y if sg<0 else y-.035
            g.rod((x+.0001*sg,cy,.047),(x+.0012*sg,cy,.047),.021,.020,"knot",10)


def dress_roof(a):
    g=a.nodes[0]["geometry"]
    # The four photo-projected groups describe the visible individual leaf tips.
    # Continuous overlapping bundles form the weatherproof body under that outer layer.
    for key,rows in g.parts.items():
        if key.startswith("thatch"):
            for i,(p,n,uv) in enumerate(rows): rows[i]=((p[0],p[1]-.049,p[2]),n,uv)
    for s in (-1,1):
        for t in (.23,.49,.76,.96):
            y=1.18*(1-t)-.074;z=s*1.95*t
            g.rod((-2.65,y,z),(2.65,y,z),.026,.022,"bamboo2",9)


def main(only=None):
    kit.Geometry=TimberGeometry
    source = HouseSource()
    dest = ROOT/"Models/Modules"; dest.mkdir(exist_ok=True,parents=True)
    for name,base,finish in [
        ("Door_Assembly",kit.door,dress_door),("Shutter_Wall",kit.shutter_wall,dress_shutter),
        ("Timber_Wall",kit.wall,dress_wall),("Porch_Floor",kit.floor,dress_floor),("House_Post",kit.post,dress_post),
        ("Bamboo_Fence",kit.fence,dress_fence),("Thatched_Roof",kit.roof,dress_roof)]:
        if only and name not in only: continue
        a=base(); finish(a)
        e=Export(source); e.instance(a,name)
        if name=="Thatched_Roof": e.add_refined_roof()
        e.d["asset"]["generator"]="Mua Qua Ben Song / finished modular carpentry"
        e.write(dest/(name+".glb"))
        print(name,len(e.buf))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--only",nargs="+")
    main(parser.parse_args().only)
