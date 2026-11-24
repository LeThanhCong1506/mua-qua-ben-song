"""Original procedural riverside miniature. Python 3 stdlib. Metres, Y-up."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import binascii
import json
import math
import random
import struct
import zlib

OUT = Path(__file__).resolve().parents[1]
PI = math.pi
TAU = 2 * PI
sin, cos = math.sin, math.cos


def sub(a, b): return tuple(x-y for x,y in zip(a,b))
def add(a, b): return tuple(x+y for x,y in zip(a,b))
def mul(a, v): return tuple(x*v for x in a)
def dot(a, b): return sum(x*y for x,y in zip(a,b))
def cross(a,b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def unit(a): return mul(a, 1/(math.sqrt(dot(a,a)) or 1))
def lerp(a,b,t): return add(a,mul(sub(b,a),t))
def yaw(a): return [0, sin(a/2), 0, cos(a/2)]
def roll(a): return [0, 0, sin(a/2), cos(a/2)]


# Swatches use sRGB for art direction, then convert to the linear glTF factors.
SWATCHES = {}
def swatch(key, rgb, rough=.8, metal=0, texture=None, alpha=1):
    vals = [int(rgb[i:i+2],16)/255 for i in (0,2,4)]
    def linear(v): return v/12.92 if v<.04045 else ((v+.055)/1.055)**2.4
    SWATCHES[key] = ([linear(v) for v in vals] + [alpha], rough, metal, texture)


for name, group, colors, rough in [
    ("timber","wood",["897051","755B45","665245","987A5A","614E40"],.65),
    ("wet","wood",["564B40","665747","4C4640","776651"],.36),
    ("edge","wood",["AC906B","977D60","86705C"],.64),
    ("thatch","straw",["88764C","A08A58","756A48","B19A62","6B6247","998858"],.93),
    ("bamboo","fiber",["8C9456","7D884F","9FA063","6E7D4A","8F9560"],.7),
    ("weave","fiber",["AE8550","C3A068","987746","D3AA6F"],.85),
    ("leaf",None,["536F49","6D8651","88A363","48684A","81985B","61784A","536C55"],.82),
    ("reeds",None,["8E9953","ABAC65","667944","7B8D53","74834C"],.83),
    ("soil","earth",["685A49","74644E","534C42","7A6952","665341"],.61),
    ("turf","earth",["72805B","7C885F","676E51","86906A"],.89),
    ("clay","earth",["976B54","88604C","A47959","805A48"],.5),
]:
    for i, rgb in enumerate(colors):
        swatch(f"{name}{i}",rgb,rough,texture=group)
swatch("knot","3E352E",.84)
swatch("iron","514E47",.43,.65)
swatch("iron_worn","988B70",.36,.65)
swatch("rope","B59468",.92,texture="fiber")
swatch("rope_shadow","715944",.85)
swatch("bamboo_ring","B2B184",.69)
swatch("lamp_brass","8E7450",.40,.72)
swatch("lamp_tarnish","5E5747",.49,.66)
swatch("glass","CFDFCB",.12,0,None,.23)
swatch("wick","44392B")
swatch("flame","FFC76C",.35)
swatch("flame_heart","FFF4B8",.33)
swatch("water","648C86",.22)
swatch("shallow","789D90",.28)
swatch("water_dark","507974",.26)
swatch("glint","91AFA1",.22)
swatch("foam","B4C2A7",.25)
swatch("pebble","858071",.78)
swatch("ink","6B6656")
swatch("wrapped","977A54",.8)


def dotnoise(x,y,seed):
    n=(x*374761393 + y*668265263 + seed*2246822519) & 0xffffffff
    n=((n^(n>>13))*1274126177) & 0xffffffff
    return ((n^(n>>16)) & 65535)/65535


@lru_cache
def texture_image(kind,normal=False):
    w=h=128
    heights=[]
    for y in range(h):
        for x in range(w):
            X,Y=x/w,y/h
            jitter=dotnoise(x,y,9)
            warp=.4*sin(TAU*Y)+.24*sin(TAU*(2*Y+X))
            if kind=="wood":
                v=.44+.23*sin(TAU*(10*X+.44*warp))+.12*cos(TAU*(23*X+warp))+.12*jitter
            elif kind=="straw":
                v=.50+.28*cos(TAU*(19*X+.4*warp))+.12*jitter
            elif kind=="fiber":
                v=.46+.20*cos(TAU*(17*X+warp*.2))+.14*sin(TAU*(13*Y))+.11*jitter
            else:
                v=.40+.18*sin(TAU*(3*X-2*Y))+.10*cos(TAU*(7*X+5*Y))+.27*jitter
            heights.append(v)
    raw=bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            i=y*w+x
            if normal:
                dx=heights[y*w+((x+1)%w)]-heights[y*w+((x-1)%w)]
                dy=heights[((y+1)%h)*w+x]-heights[((y-1)%h)*w+x]
                n=unit((-dx*.6,-dy*.6,1))
                raw.extend(round(127.5*(v+1)) for v in n)
            else:
                c=round(193+min(1,max(0,heights[i]))*62)
                raw.extend((c,c,c))
    def chunk(tag,b):
        return struct.pack(">I",len(b))+tag+b+struct.pack(">I",binascii.crc32(tag+b)&0xffffffff)
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(raw))+chunk(b"IEND",b"")


class Geometry:
    def __init__(self): self.parts=defaultdict(list)

    def face(self, pts, mat, outward=None):
        v=pts
        n=unit(cross(sub(v[1],v[0]),sub(v[2],v[0])))
        if dot(n,n)<.1: return
        if outward is not None and dot(n,outward)<0:
            v=list(reversed(v)); n=mul(n,-1)
        ax=max(range(3),key=lambda i:abs(n[i]))
        for j in range(1,len(v)-1):
            for p in (v[0],v[j],v[j+1]):
                h,k=(p[2],p[1]) if ax==0 else (p[0],p[2]) if ax==1 else (p[0],p[1])
                self.parts[mat].append((p,n,(h*.92,k*.92)))

    def box(self, center, dim, mat):
        x,y,z=center; X,Y,Z=[v/2 for v in dim]
        sides=[
            [(X,-Y,-Z),(X,Y,-Z),(X,Y,Z),(X,-Y,Z)],
            [(-X,-Y,-Z),(-X,-Y,Z),(-X,Y,Z),(-X,Y,-Z)],
            [(-X,Y,-Z),(-X,Y,Z),(X,Y,Z),(X,Y,-Z)],
            [(-X,-Y,-Z),(X,-Y,-Z),(X,-Y,Z),(-X,-Y,Z)],
            [(-X,-Y,Z),(X,-Y,Z),(X,Y,Z),(-X,Y,Z)],
            [(-X,-Y,-Z),(-X,Y,-Z),(X,Y,-Z),(X,-Y,-Z)]
        ]
        for s in sides: self.face([add(center,p) for p in s],mat)

    def ring(self, center, axis, radius, sides):
        a=unit(axis)
        b=unit(cross(a,(0,0,1) if abs(a[2])<.82 else (1,0,0))); c=cross(a,b)
        return [add(center,add(mul(b,cos(TAU*i/sides)*radius),mul(c,sin(TAU*i/sides)*radius))) for i in range(sides)]

    def rod(self, a, b, r, end, mat, sides=7):
        axis=sub(b,a)
        if dot(axis,axis)<1e-10: return
        ra=self.ring(a,axis,r,sides); rb=self.ring(b,axis,max(.0001,end),sides)
        for i in range(sides):
            j=(i+1)%sides
            self.face([ra[i],ra[j],rb[j],rb[i]],mat,sub(ra[i],a))
        self.face(ra,mat,mul(axis,-1)); self.face(rb,mat,axis)

    def line(self, pts, radius, material, sides=5):
        for a,b in zip(pts,pts[1:]): self.rod(a,b,radius,radius,material,sides)

    def lathe(self, rings, mat, sides=20, center=(0,0,0), top=None):
        profile=[]
        for y,r in rings:
            profile.append([add(center,(cos(TAU*i/sides)*r,y,sin(TAU*i/sides)*r)) for i in range(sides)])
        # Ring order follows cross-section, including top turning inward.
        for k,(lo,hi) in enumerate(zip(profile,profile[1:])):
            for i in range(sides):
                j=(i+1)%sides
                self.face([lo[i],hi[i],hi[j],lo[j]],mat[k%len(mat)] if isinstance(mat,list) else mat)
        self.face(list(reversed(profile[-1])),top or (mat[0] if isinstance(mat,list) else mat),(0,1,0))
        self.face(profile[0],mat[0] if isinstance(mat,list) else mat,(0,-1,0))

    def hoop(self, center, radius, y, mat, thickness=.006, sides=18):
        a=[add(center,(cos(TAU*i/sides)*radius,y,sin(TAU*i/sides)*radius)) for i in range(sides+1)]
        self.line(a,thickness,mat)

    def plank(self, center, dims, mat, seed=0, grain=False):
        """Clipped corners and edge bevels catch highlights under moving light."""
        x,y,z=center; w,h,d=dims; a,b=w/2,d/2
        bevel=min(.012,h*.17,w*.07,d*.07)
        S=bevel; pts=[(-a+S,-b),(a-S,-b),(a,-b+S),(a,b-S),(a-S,b),(-a+S,b),(-a,b-S),(-a,-b+S)]
        rims=[]
        for H,t in [(-h/2,.97),(-h/2+S,1),(h/2-S,1),(h/2,.97)]:
            rims.append([(x+X*t,y+H,z+Z*t) for X,Z in pts])
        for lo,hi in zip(rims,rims[1:]):
            for i in range(8):
                j=(i+1)%8; self.face([lo[i],hi[i],hi[j],lo[j]],mat,sub(lo[i],center))
        self.face(rims[-1],mat,(0,1,0)); self.face(rims[0],mat,(0,-1,0))
        if grain:
            rng=random.Random(seed)
            for _ in range(3):
                u,v=rng.uniform(-.32,.32),rng.uniform(-.30,.30)
                X=x+u*w; Z=z+v*d
                ex=(rng.uniform(.10,.24)*w if w>d else .002)
                ez=(rng.uniform(.10,.24)*d if d>w else .002)
                self.face([(X-ex,y+h/2+.0006,Z-ez),(X+ex,y+h/2+.0006,Z+ez),(X+.002,y+h/2+.0006,Z+.003)],"knot",(0,1,0))


class Asset:
    def __init__(self): self.nodes=[]; self.clips=defaultdict(list)

    def node(self,name,geom=None,parent=None,**t):
        i=len(self.nodes); n={"name":name,**t}
        if geom and geom.parts: n["geometry"]=geom
        if parent is not None: n["parent"]=parent
        self.nodes.append(n); return i

    def animation(self,name,idx,channel,times,samples):
        self.clips[name].append((idx,channel,times,samples))


class Export:
    def __init__(self):
        self.d={"asset":{"version":"2.0","generator":"Mua Qua Ben Song / original riverside workshop"},"scene":0,
                "scenes":[{"nodes":[]}],"nodes":[],"meshes":[],"materials":[],"bufferViews":[],"accessors":[]}
        self.buf=bytearray(); self.meshes={}; self.materials={}; self.textures={}

    def view(self, data,target=None):
        self.buf.extend(bytes((-len(self.buf))%4)); start=len(self.buf); self.buf.extend(data)
        v={"buffer":0,"byteOffset":start,"byteLength":len(data)}
        if target: v["target"]=target
        i=len(self.d["bufferViews"]); self.d["bufferViews"].append(v); return i

    def accessor(self, rows, typ, limits=False, target=None):
        n={"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4}[typ]
        data=b"".join(struct.pack("<"+"f"*n,*r) for r in rows)
        a={"bufferView":self.view(data,target),"componentType":5126,"count":len(rows),"type":typ}
        if limits:
            a.update(min=[min(r[i] for r in rows) for i in range(n)],max=[max(r[i] for r in rows) for i in range(n)])
        i=len(self.d["accessors"]); self.d["accessors"].append(a); return i

    def texture(self,k,n):
        key=(k,n)
        if key not in self.textures:
            im=self.d.setdefault("images",[]); ts=self.d.setdefault("textures",[])
            im.append({"name":k+("_normal" if n else "_grain"),"bufferView":self.view(texture_image(k,n)),"mimeType":"image/png"})
            self.textures[key]=len(ts); ts.append({"source":len(im)-1})
        return self.textures[key]

    def mat(self,key):
        if key not in self.materials:
            color,r,m,tex=SWATCHES[key]; p={"baseColorFactor":color,"roughnessFactor":r,"metallicFactor":m}
            item={"name":key,"pbrMetallicRoughness":p,"doubleSided":True}
            if color[3]<1: item["alphaMode"]="BLEND"
            if key.startswith("flame"): item["emissiveFactor"]=[1,.53,.10] if key=="flame" else [1,.83,.36]
            if tex:
                p["baseColorTexture"]={"index":self.texture(tex,False)}
                item["normalTexture"]={"index":self.texture(tex,True),"scale":.36}
            self.materials[key]=len(self.d["materials"]); self.d["materials"].append(item)
        return self.materials[key]

    def mesh(self,g,name):
        k=id(g)
        if k in self.meshes: return self.meshes[k]
        primitives=[]
        for key,vertices in g.parts.items():
            # Reuse face vertices within each primitive.
            unique={}; indices=[]
            for v in vertices:
                if v not in unique: unique[v]=len(unique)
                indices.append(unique[v])
            rows=list(unique)
            attrs={t:self.accessor([v[i] for v in rows],typ,t=="POSITION",34962) for i,(t,typ) in enumerate([("POSITION","VEC3"),("NORMAL","VEC3"),("TEXCOORD_0","VEC2")])}
            width=2 if len(rows)<=65535 else 4
            self.d["accessors"].append({"bufferView":self.view(struct.pack("<"+("H" if width==2 else "I")*len(indices),*indices),34963),"componentType":5123 if width==2 else 5125,"count":len(indices),"type":"SCALAR"})
            primitives.append({"attributes":attrs,"indices":len(self.d["accessors"])-1,"material":self.mat(key)})
        i=len(self.d["meshes"]); self.meshes[k]=i; self.d["meshes"].append({"name":name,"primitives":primitives}); return i

    def instance(self,asset,name,pos=(0,0,0),rotation=0,scale=(1,1,1),animate=True):
        nodes=self.d["nodes"]; root=len(nodes)
        nodes.append({"name":name,"translation":pos,"rotation":yaw(rotation),"scale":scale,"children":[]})
        self.d["scenes"][0]["nodes"].append(root)
        for n in asset.nodes:
            new={k:v for k,v in n.items() if k not in ("geometry","parent")}
            if "geometry" in n: new["mesh"]=self.mesh(n["geometry"],n["name"])
            i=len(nodes); nodes.append(new)
            parent=root+1+n["parent"] if "parent" in n else root
            nodes[parent].setdefault("children",[]).append(i)
        if animate:
            for label,channels in asset.clips.items():
                samplers=[]; paths=[]
                for idx,ch,times,values in channels:
                    a=self.accessor([(v,) for v in times],"SCALAR",True)
                    b=self.accessor(values,"VEC4" if ch=="rotation" else "VEC3")
                    paths.append({"sampler":len(samplers),"target":{"node":root+1+idx,"path":ch}})
                    samplers.append({"input":a,"output":b,"interpolation":"LINEAR"})
                self.d.setdefault("animations",[]).append({"name":label,"samplers":samplers,"channels":paths})
        return root

    def write(self,path):
        self.d["buffers"]=[{"byteLength":len(self.buf)}]
        j=json.dumps(self.d,separators=(",",":"),ensure_ascii=False).encode(); j+=b" "*((-len(j))%4)
        self.buf.extend(bytes((-len(self.buf))%4))
        with path.open("wb") as f:
            f.write(struct.pack("<4s4I",b"glTF",2,28+len(j)+len(self.buf),len(j),0x4e4f534a)); f.write(j)
            f.write(struct.pack("<II",len(self.buf),0x004e4942)); f.write(self.buf)


def single(g,n):
    a=Asset(); a.node(n,g); return a


def door():
    a=Asset(); g=Geometry()
    for side in (-1,1):
        g.plank((side*.58,1.08,0),(.105,2.16,.16),"timber1")
        g.plank((side*.58,.17,0),(.119,.34,.174),"wet1")
    g.plank((0,2.11,0),(1.29,.13,.19),"timber2")
    g.plank((0,.045,0),(1.25,.09,.20),"wet0")
    a.node("Frame_And_Sill",g)
    g=Geometry()
    for i in range(7):
        x=.073+i*.148
        g.plank((x,.962,0),(.146,1.925,.062),f"timber{[2,1,3,0,4,1,2][i]}")
        g.rod((x-.035,.23+.08*((i+2)%3),.032),(x-.031,.33+.13*((i+1)%3),.032),.003,.0005,"knot")
    for h in (.30,1.57):
        g.plank((.516,h,-.046),(1.026,.098,.045),"timber3")
        g.plank((.11,h,.042),(.215,.031,.014),"iron")
        for x in (.035,.18): g.rod((x,h,.045),(x,h,.061),.012,.010,"iron_worn",9)
        g.rod((0,h-.055,.042),(0,h+.055,.042),.017,.017,"iron_worn",9)
    g.rod((.06,.38,-.082),(.98,1.50,-.082),.037,.035,"timber1",4)
    g.plank((.88,.95,.04),(.058,.17,.012),"iron")
    g.line([(.88,.885,.047),(.88,.89,.087),(.88,.91,.098),(.88,.995,.098),(.88,1.018,.086),(.88,1.018,.047)],.009,"iron_worn",8)
    h=a.node("Door_Hinge",g,translation=[-.53,.1,0])
    a.node("Handle_Contact",parent=h,translation=[.88,.95,.093])
    t=[0,.27,.46,.8,1.2,1.65,2.,2.4]
    angles=[0,0,1,-9,-39,-71,-87,-90]
    a.animation("Open",h,"rotation",t,[yaw(math.radians(v)) for v in angles])
    a.animation("Close",h,"rotation",t,[yaw(math.radians(v)) for v in reversed(angles)])
    return a


def lamp():
    a=Asset(); g=Geometry()
    g.lathe([(0,.063),(.008,.079),(.019,.082),(.032,.076),(.040,.083),(.066,.081),(.084,.064),(.094,.043),(.103,.041),(.11,.028)],["lamp_tarnish","lamp_brass"],28)
    g.lathe([(.10,.037),(.113,.046),(.12,.04),(.124,.029)],"lamp_tarnish",24)
    g.lathe([(.115,.032),(.13,.037),(.15,.045),(.168,.050),(.198,.045),(.23,.033),(.27,.028),(.286,.034),(.291,.031)],"glass",28)
    g.lathe([(.115,.015),(.13,.013),(.138,.007)],"wick",12)
    for s in (-1,1):
        g.line([(s*.073,.042,0),(s*.087,.084,0),(s*.081,.21,0),(s*.054,.278,0),(s*.035,.293,0)],.008,"lamp_tarnish",8)
    g.hoop((0,0,0),.034,.288,"lamp_brass",.0025,16)
    g.rod((.024,.108,.017),(.057,.108,.042),.005,.005,"lamp_brass",8)
    g.rod((.055,.108,.041),(.061,.108,.046),.012,.012,"lamp_tarnish",10)
    a.node("Kerosene_Reservoir_Glass_And_Trim",g)
    f=Geometry()
    f.lathe([(0,.003),(.014,.010),(.029,.012),(.044,.007),(.060,.0002)],"flame",10)
    f.lathe([(.001,.002),(.012,.006),(.024,.004),(.032,.0002)],"flame_heart",8,(0,0,.007))
    n=a.node("Flame",f,translation=[0,.130,0])
    a.animation("Flame_Flicker",n,"scale",[0,.13,.30,.46,.70,.87,1.09,1.24],[ (1,v,1) for v in (1,1.12,.91,1.15,.94,1.07,.96,1)])
    return a


def wall():
    g=Geometry(); rng=random.Random(10)
    for i in range(14):
        x=-1.135+i*.174
        g.plank((x,1.025+rng.uniform(-.012,.012),0),(.171,2.05,.080),f"timber{rng.randrange(5)}")
        if i%3==0: g.rod((x+.045,.045,.040),(x+.043,.19,.042),.003,.0002,"wet0",3)
    for h in (.24,1.25,1.90): g.plank((0,h,-.057),(2.42,.074,.068),"timber2")
    for i in (0,3,7,10,13):
        x=-1.135+i*.174
        for y in (.24,1.9): g.rod((x,y,.04),(x,y,.045),.008,.007,"iron",7)
    return single(g,"Rough_Sawn_Vertical_Planks")


def post():
    g=Geometry()
    g.plank((0,1.25,0),(.15,2.5,.15),"timber1")
    g.plank((0,.23,0),(.154,.46,.154),"wet0")
    for h in (2.12,2.144,2.17): g.hoop((0,0,0),.102,h,"rope",.009,8)
    return single(g,"Square_Timber_With_Lashing")


def roof():
    g=Geometry(); rng=random.Random(172)
    # Full roof module with 2 sloping eaves and overlapping staggered bundles.
    W=5.35; D=1.95; H=1.18
    for side in (-1,1):
        def roofpoint(x,t,rise=0): return (x,H*(1-t)+rise,side*D*t)
        g.face([roofpoint(-W/2,0),roofpoint(W/2,0),roofpoint(W/2,1),roofpoint(-W/2,1)],"thatch2",(0,1,side))
        for band in range(4):
            n=24; dx=W/n
            top=band*.225; end=min(1.03,top+.34)
            for i in range(n):
                x=-W/2+i*dx; u=dx*.99; t=end+rng.uniform(-.015,.012); h=.116-band*.018+rng.uniform(-.007,.007)
                points=[roofpoint(x,top,h),roofpoint(x+u,top,h),
                        roofpoint(x+u,t-.015,h),roofpoint(x+u*.60,t,h-.008),roofpoint(x,t-.010,h)]
                g.face(points,f"thatch{rng.choice([0,0,1,2,5])}",(0,1,side))
                for j in range(4):
                    X=x+u*(j+.35)/4; target=t+rng.uniform(.002,.025)
                    g.face([roofpoint(X,top+.028,h+.004),roofpoint(X+u*.095,top+.031,h+.004),roofpoint(X+.003,target,h+.004)],
                           f"thatch{rng.choice([1,2,3,4,5])}",(0,1,side))
        for i in range(8):
            x=-2.58+i*.735; g.rod(roofpoint(x,0,-.06),roofpoint(x,1,-.06),.039,.035,"bamboo2")
    g.rod((-2.78,H+.09,0),(2.78,H+.09,0),.055,.065,"bamboo3",10)
    for i in range(13):
        x=-2.56+i*.417
        g.line([(x,H-.04,-.26),(x,H+.16,-.045),(x,H+.16,.045),(x,H-.04,.26)],.014,"rope_shadow",5)
    return single(g,"Hand_Layered_Thatch_And_Rafters")


def floor():
    g=Geometry()
    for i in range(12):
        x=-1.09+i*.198
        g.plank((x,.078,0),(.189,.098,1.3),f"timber{(i*3+1)%5}",i,True)
    for z in (-.48,.48): g.plank((0,.027,z),(2.47,.053,.15),"wet0")
    return single(g,"Porch_Planks_And_Supports")


def table():
    g=Geometry()
    for i in range(4): g.plank((0,.425,-.185+i*.126),(.84,.046,.122),f"timber{i}",i+23,True)
    for x in (-.31,.31):
        for z in (-.166,.166): g.plank((x,.203,z),(.055,.406,.061),"timber2")
        g.plank((x,.111,0),(.033,.039,.33),"timber1")
    for z in (-.175,.175): g.plank((0,.365,z),(.65,.076,.033),"timber1")
    return single(g,"Low_Village_Table")


def jar():
    g=Geometry()
    rings=[(0,.10),(.02,.14),(.065,.145),(.11,.175),(.19,.212),(.28,.221),(.34,.202),(.39,.159),(.425,.121),(.439,.114),(.45,.128),(.462,.127),(.468,.108),(.446,.101),(.405,.099)]
    g.lathe(rings,["clay1","clay0","clay0","clay2","clay0","clay0","clay1","clay0","clay0","clay2","clay0","clay2","clay1","clay3"],32,top="knot")
    for y,r in ((.389,.16),(.398,.152),(.10,.166)): g.hoop((0,0,0),r,y,"clay1",.004,28)
    return single(g,"Glazed_Earthenware_Crock")


def basket():
    g=Geometry(); R=.216
    def rr(y): return .134+(.216-.134)*sin(max(0,y/.27)*PI/2)
    for k in range(13):
        y=.012+k*.02
        path=[]
        for i in range(61):
            t=i*TAU/60; r=rr(y)+.0032*cos(15*t+(k%2)*PI)
            path.append((r*cos(t),y,r*sin(t)))
        # ribbon rather than rope, to keep weave visible at medium distance
        for i,(p,q) in enumerate(zip(path,path[1:])):
            g.face([p,q,add(q,(0,.013,0)),add(p,(0,.013,0))],f"weave{(k+i//16)%4}",(p[0],0,p[2]))
    for i in range(30):
        t=TAU*i/30; pts=[]
        for k in range(14):
            y=.008+.019*k; r=rr(y)+.004*cos((k+i)*PI)
            pts.append((r*cos(t),y,r*sin(t)))
        g.line(pts,.0035,"weave2",4)
    g.hoop((0,0,0),R,.264,"weave1",.010,32)
    g.lathe([(0,.129),(.013,.136)],"weave2",20)
    for z in (-.032,.032):
        g.line([(.211*cos(PI*i/22),.257+.223*sin(PI*i/22),z) for i in range(23)],.007,"weave2",6)
    return single(g,"Open_Plaited_Basket")


def stump():
    rng=random.Random(26); g=Geometry()
    n=12; rings=[]
    for level,(y,r) in enumerate([(0,.49),(.12,.37),(.33,.254),(.74,.22),(.82,.20)]):
        rings.append([(r*(.82+.28*((i*13+1)%9)/8)*cos(TAU*i/n)+y*.07,y+(rng.uniform(-.08,.065) if level==4 else 0),r*(.86+.24*((i*11+3)%7)/6)*sin(TAU*i/n)) for i in range(n)])
    for li,(lo,hi) in enumerate(zip(rings,rings[1:])):
        for i in range(n): g.face([lo[i],hi[i],hi[(i+1)%n],lo[(i+1)%n]],f"wet{(i+(li==0))%4}",(lo[i][0],0,lo[i][2]))
    for i in range(n):
        g.face([rings[-1][i],rings[-1][(i+1)%n],(.064,.79,.03)],f"edge{i%3}",(0,1,0))
    for i in range(9):
        t=i*TAU/9+rng.uniform(-.13,.13); length=rng.uniform(.55,.93)
        p=(.15*cos(t),.28,.15*sin(t)); q=(length*.60*cos(t-.1),.12,length*.60*sin(t-.1)); e=(length*cos(t+.13),.01,length*sin(t+.13))
        g.rod(p,q,.12,.075,"wet1"); g.rod(q,e,.075,.015,"wet0")
        q2=(length*.82*cos(t-.31),.018,length*.82*sin(t-.31)); g.rod(q,q2,.04,.009,"wet1")
    return single(g,"Broken_Stump_And_Exposed_Roots")


def leaf(g,start,end,width,mat):
    vec=sub(end,start); side=unit(cross(vec,(0,1,0)))
    mid=add(lerp(start,end,.44),(0,width*.49,0)); ridge=add(mid,(0,width*.32,0))
    l=add(mid,mul(side,width)); r=add(mid,mul(side,-width))
    for tri in [[start,l,ridge],[ridge,l,end],[start,ridge,r],[ridge,end,r]]:
        g.face(tri,mat,(0,1,0))


def bamboo():
    g=Geometry(); rng=random.Random(163)
    for j in range(6):
        ang=j*TAU/6; width=rng.uniform(.13,.48); height=rng.uniform(3.5,5.3)
        base=(cos(ang)*width,0,sin(ang)*width); drift=rng.uniform(.45,.95)
        steps=11
        def P(t): return add(base,(drift*cos(ang)*t*t,height*t,drift*sin(ang)*t*t))
        for i in range(steps):
            t=i/steps; r=(.057*(1-t)+.014)
            p=P(t); q=P((i+1)/steps)
            g.rod(p,q,r,r-.004,f"bamboo{j%5}",8)
            mid=lerp(p,q,.935); end=lerp(p,q,.985)
            g.rod(mid,end,r+.003,r+.004,"bamboo_ring",8)
            if i<3 or i%2==0: continue
            for side in (-1,1):
                a=ang+side*(1.15+rng.random()*.85)
                size=(1.15-i/steps*.55)*rng.uniform(.7,1.05)
                b=add(q,(size*.54*cos(a),size*.28,size*.54*sin(a)))
                c=add(q,(size*cos(a),size*.31,size*sin(a)))
                g.rod(q,b,.017,.009,"bamboo3",5); g.rod(b,c,.009,.0025,"bamboo0",5)
                for k in range(7):
                    t2=.08+k*.13; birth=lerp(b,c,t2)
                    l=size*rng.uniform(.35,.72)
                    aa=a+(1 if k%2 else -1)*rng.uniform(.3,1.35)
                    tip=add(birth,(cos(aa)*l,-.16*k/7-l*.28,sin(aa)*l))
                    leaf(g,birth,tip,.036+rng.random()*.019,f"leaf{rng.randrange(7)}")
    return single(g,"Bamboo_Stand")


def reeds():
    g=Geometry(); rng=random.Random(81)
    for i in range(52):
        a=rng.random()*TAU; r=rng.random()**.5*.36; base=(r*cos(a),0,r*sin(a))
        h=rng.uniform(.22,.67); v=rng.uniform(.06,.31)
        knee=add(base,(.39*v*cos(a),.64*h,.39*v*sin(a)))
        tip=add(base,(v*cos(a),h,v*sin(a)))
        w=rng.uniform(.008,.019); side=(sin(a)*w,0,-cos(a)*w)
        g.face([sub(base,side),add(base,side),add(knee,mul(side,.72)),sub(knee,mul(side,.72))],f"reeds{i%5}",(cos(a),.2,sin(a)))
        g.face([sub(knee,mul(side,.72)),add(knee,mul(side,.72)),tip],f"reeds{(i+1)%5}",(cos(a),.4,sin(a)))
        if i%10==0:
            p=add(tip,(.055*cos(a),-.018,.055*sin(a))); g.rod(tip,p,.006,.003,"thatch1",5)
            for k in range(3):
                s=lerp(tip,p,k/3)
                g.rod(s,add(s,(.02*cos(a),-.052,.02*sin(a))),.007,.002,"thatch3",5)
    return single(g,"Water_Grass_Rice_Heads")


def fence():
    g=Geometry()
    for i,x in enumerate((-1.,-.33,.33,1.)):
        height=.89+.075*sin(i*3+1); dx=.055*sin(i*.91)
        g.rod((x,0,0),(x+dx,height,0),.043,.032,f"bamboo{i}")
        for y in (.21,.51,.72):g.rod((x+dx*y,y,0),(x+dx*y,y+.014,0),.042,.042,"bamboo_ring")
    for i,y in enumerate((.32,.67)):
        g.rod((-1.13,y,.047),(1.13,y-.035,.047),.030,.028,"bamboo1",8)
        for x in (-1.,-.33,.33,1.):
            for k in (-.012,.01):g.line([(x-.043,y+k,-.032),(x-.041,y+k+.020,.085),(x+.039,y+k-.018,.084),(x+.040,y+k-.027,-.033)],.007,"rope_shadow",5)
    g.rod((-.98,.21,.08),(.29,.72,.08),.018,.015,"bamboo3",7)
    return single(g,"Bamboo_Lashed_Fence")


def ground_tile(seed=22):
    g=Geometry(); rng=random.Random(seed)
    poly=[(-1.4,-.64),(-.68,-.8),(.22,-.76),(1.12,-.70),(1.42,-.36),(1.34,.42),(.59,.66),(-.31,.73),(-1.27,.51)]
    lo=[(x*.94,0,z*.94) for x,z in poly]; hi=[(x,.20+rng.uniform(-.022,.026),z) for x,z in poly]
    for i,p in enumerate(hi):
        j=(i+1)%len(hi); g.face([lo[i],p,hi[j],lo[j]],f"soil{i%5}",(p[0],0,p[2]))
        g.face([p,hi[j],(0,.219,0)],f"soil{(0,1,0,3,1)[i%5]}",(0,1,0))
    for i in range(12):
        x=rng.uniform(-1.1,1.1); z=rng.uniform(-.45,.42); r=rng.uniform(.019,.059)
        g.lathe([(0,r),(.013,r*.8),(.021,r*.3)],"pebble",6,(x,.226,z))
    return single(g,"Low_Earthen_Bank")


def puddle():
    g=Geometry(); n=23; rng=random.Random(52)
    pts=[]
    for i in range(n):
        t=i*TAU/n; q=rng.uniform(.81,1.)
        pts.append((.83*q*cos(t),.004,.43*q*sin(t)))
    for i,p in enumerate(pts):g.face([p,pts[(i+1)%n],(.017,.005,0)],"shallow",(0,1,0))
    for X,Z,r in ((.18,.13,.13),(-.26,-.06,.076)):
        for k in range(2):
            rad=r+k*.044
            p=[(X+rad*cos(i*.14),.008,Z+rad*.43*sin(i*.14)) for i in range(6,28)]
            for i,(l,h) in enumerate(zip(p,p[1:])):
                g.face([l,h,add(h,(0,.0001,.003)),add(l,(0,.0001,.003))],"glint",(0,1,0))
    return single(g,"Rain_Puddle_Ripples")


def jetty(damaged=False):
    g=Geometry(); rng=random.Random(91 if damaged else 22)
    L=2.8 if damaged else 2.15; W=1.06 if damaged else 1.7; count=17 if damaged else 13
    for i in range(count):
        z=(i+.5)*L/count-L/2; d=L/count-.0105-rng.uniform(0,.012)
        if damaged and i in (8,9):
            x0=-W*.26; ww=W*.45 if i==8 else W*.51
            g.plank((x0,.63,z),(ww,.074,d),"wet3",i,True)
            g.plank((W*.42,.61,z+.019),(W*.11,.066,d*.79),"wet1",i,True)
            for j in range(4):
                x=x0+ww/2; zz=z+(j-1.5)*d*.20
                g.face([(x,.667,zz-.015),(x+rng.uniform(.035,.125),.65,zz+.005),(x,.667,zz+.018)],"edge0",(0,1,0))
            continue
        x=rng.uniform(-.024,.024); y=.632+rng.uniform(-.009,.009)
        g.plank((x,y,z),(W+rng.uniform(-.04,.04),.075,d),f"wet{rng.randrange(4)}",7+i,True)
        for s in (-1,1):
            xx=s*W*.35; g.rod((xx,y+.037,z),(xx,y+.04,z),.009,.008,"iron",7)
    for s in (-1,1):
        x=s*W*.35; g.plank((x,.54,0),(.085,.125,L+.065),"wet0")
        for z in (-L*.39,L*.39):
            g.rod((x+.011,.00,z),(x,.637,z),.065,.061,"wet1",8)
            g.rod((x+.009,.15,z),(x+.007,.18,z),.064,.064,"ink",8)
    if damaged:
        for z in (-1.07,1.06): g.rod((-.55,.56,z),(-.57,1.29,z),.040,.031,"wet2")
        g.line([(-.57,1.21,-1.07),(-.58,1.13,-.46),(-.58,1.10,.05),(-.57,1.13,.56),(-.57,1.21,1.06)],.013,"rope",6)
    return single(g,"Splintered_Footbridge" if damaged else "Weathered_Landing")


def mooring():
    g=Geometry(); g.rod((0,0,0),(.025,1.10,-.015),.107,.089,"wet0",11)
    for y,r,m in [(.24,.104,"ink"),(.257,.104,"ink"),(.747,.103,"rope_shadow"),(.773,.105,"rope"),(.799,.105,"rope")]:
        g.hoop((.014,0,-.008),r,y,m,.009,16)
    g.line([(.11,.78,0),(.18,.62,.021),(.15,.53,.03),(.085,.55,.035)],.012,"rope",6)
    return single(g,"Tide_Marked_Mooring_Post")


def coil():
    g=Geometry()
    pts=[]
    for i in range(183):
        t=TAU*i/40; r=.112+.00095*i
        pts.append((r*cos(t)*1.1,.012+.001*i/182,r*sin(t)*.80))
    g.line(pts,.012,"rope",6)
    g.line([pts[-1],(-.31,.012,-.092),(-.40,.013,-.13),(-.47,.013,-.255)],.012,"rope",6)
    return single(g,"Coiled_Mooring_Rope")


def boat():
    a=Asset(); g=Geometry(); N=25
    def section(t):
        # Side planks taper and rise together at bow and stern.
        u=(t+1)/2
        return .032+.535*max(0,sin(PI*u))**.69, .095+.34*abs(t)**2.45, 2.23*t
    profile=[(.02,0),(.40,.046),(.66,.116),(.82,.208),(.93,.296),(1,.38)]
    for side in (-1,1):
        for k in range(5):
            a0,h0=profile[k];a1,h1=profile[k+1]
            for i in range(N):
                t0=-1+2*i/N;t1=-1+2*(i+1)/N
                w0,b0,z0=section(t0);w1,b1,z1=section(t1)
                poly=[(side*a0*w0,b0+h0,z0),(side*a0*w1,b1+h0,z1),(side*a1*w1,b1+h1,z1),(side*a1*w0,b0+h1,z0)]
                g.face(poly,f"timber{(k+2)%5}",(side,.18,0))
                g.line([(side*a1*w0,b0+h1,z0),(side*a1*w1,b1+h1,z1)],.004 if k<4 else .018,"knot" if k<4 else "edge1",5)
        for t in (-1,1):
            w,b,z=section(t)
            g.rod((0,b,z),(0,b+.42,z+.074*t),.032,.022,"timber2",7)
    # Inside floorboards and ribs visible to a player looking down from pier.
    for x in (-.15,-.05,.05,.15):
        g.plank((x,.195,0),(.093,.025,2.64-.8*abs(x)),f"wet{1+int(x>0)}",int(100*x),True)
    for t in (-.68,-.43,-.16,.15,.40,.67):
        w,b,z=section(t)
        pts=[(-w*.92,b+.32,z),(-w*.59,b+.125,z),(0,b+.05,z),(w*.59,b+.125,z),(w*.92,b+.32,z)]
        g.line(pts,.019,"wet0",6)
    for i,t in enumerate((-.52,.02,.54)):
        w,b,z=section(t)
        g.plank((0,b+.295,z),(w*1.84,.041,.174),f"edge{i}",i+93,True)
    # A paddle laid lengthwise in the hull.
    g.rod((-.27,.48,-.96),(.31,.67,.82),.019,.013,"edge1",7)
    paddle=[(.28,.67,.77),(.43,.70,.89),(.56,.73,1.26),(.51,.74,1.43),(.40,.71,1.33),(.29,.67,.99)]
    g.face(paddle,"edge0",(0,1,0))
    g.line([(.021,.70,-2.20),(.13,.56,-2.23),(.108,.43,-2.18),(.04,.49,-2.13)],.011,"rope",6)
    n=a.node("Carvel_Hull_Seats_And_Paddle",g)
    a.animation("Idle_On_Water",n,"rotation",[0,.75,1.5,2.25,3.0],[roll(math.radians(v)) for v in (0,1.8,0,-1.8,0)])
    a.animation("Idle_On_Water",n,"translation",[0,.75,1.5,2.25,3.0],[(0,v,0) for v in (0,.032,0,-.022,0)])
    return a


def shutter_wall():
    g=Geometry()
    width=1.71; n=14; offset=(-width+width/n)/2
    for i in range(n):
        x=offset+i*width/n; windows=3<=i<=10; y0=.81 if windows else 2.05
        g.plank((x,y0/2,0),(.120,y0,.08),f"timber{(i*3)%5}")
        if windows:
            g.plank((x,1.87,0),(.12,.36,.08),f"timber{i%5}")
    for x in (-.529,.529):g.plank((x,1.255,.055),(.054,.99,.048),"edge1")
    for y in (.811,1.684):g.plank((0,y,.055),(1.10,.058,.081),"edge1")
    # Half-open wooden shutter panels. Sills and slats read at village scale.
    for s in (-1,1):
        nx=s*.68
        g.plank((nx,1.245,.084),(.30,.813,.041),"wet1")
        for j in range(9):g.plank((nx,.896+j*.086,.112),(.257,.052,.03),f"timber{j%3}")
    for x in (-.26,0,.26): g.rod((x,.847,-.02),(x,1.66,-.02),.012,.012,"bamboo1",6)
    return single(g,"Vented_Window_And_Sawn_Shutters")


def tree():
    g=Geometry(); rng=random.Random(84)
    trunk=[(0,0,0),(.06,1.38,.05),(-.11,2.1,-.087),(.10,3.14,-.02)]
    for i in range(3): g.rod(trunk[i],trunk[i+1],.165-i*.041,.126-i*.041,"wet2",9)
    for i in range(12):
        ang=i*2.4; r=rng.uniform(.38,1.11)
        p=lerp(trunk[1],trunk[3],rng.random()*.84)
        center=(r*cos(ang),p[1]+rng.uniform(.48,1.02),r*sin(ang))
        joint=lerp(p,center,.53); g.rod(p,joint,.069,.041,"wet2",6)
        g.rod(joint,center,.042,.018,"timber2",6)
        # Overlapping asymmetric leafy crowns with jagged outer foliage.
        rad=rng.uniform(.54,.89); m=10
        perturb=[rng.uniform(.86,1.13) for _ in range(m)]
        rings=[]
        for level,(h,k) in enumerate([(-.32,.23),(-.17,.77),(0,1),(.23,.81),(.37,.25)]):
            rings.append([add(center,(rad*k*perturb[j]*cos(TAU*j/m+.07*level),rad*h+.05*sin(j*3.2),rad*k*perturb[j]*sin(TAU*j/m+.07*level))) for j in range(m)])
        for k,(lo,hi) in enumerate(zip(rings,rings[1:])):
            for j in range(m):
                q=(j+1)%m; color=rng.choice([0,3,6]) if k<1 else rng.choice([0,1,4,5])
                g.face([lo[j],hi[j],hi[q],lo[q]],f"leaf{color}",sub(lo[j],center))
        g.face(rings[-1],"leaf4",(0,1,0))
        for j in range(14):
            t=rng.random()*TAU; start=add(center,(rad*.87*cos(t),rng.uniform(-.17,0),rad*.87*sin(t)))
            leaf(g,start,add(start,(cos(t)*.17,-.18,sin(t)*.17)),.058,f"leaf{rng.randrange(7)}")
    return single(g,"Broadleaf_Riparian_Tree")


def stage_terrain():
    g=Geometry(); rng=random.Random(145); Z0=-5.05; Z1=4.90
    def curve(z):return 2.75+.62*sin(z*.67)+.18*cos(z*1.5)
    west=-8.20; east=8.08; N=35
    land=[]; water=[]
    for j in range(N):
        z=Z0+(Z1-Z0)*j/(N-1)
        bank=curve(z)
        land.append([(west,.22,z),((west+bank)/2,.22,z),(bank-.38,.22,z),(bank+.01,.105,z),(bank+.185,-.042,z)])
        water.append([(bank+.075,.02,z),(bank+.67,.020,z),(east,.020,z)])
    for i in range(N-1):
        a,b=land[i:i+2]
        for k in range(4):
            g.face([a[k],b[k],b[k+1],a[k+1]],"turf0" if k<2 else f"soil{(1 if k==2 else (i//3)%3)}",(0,1,0))
        A,B=water[i:i+2]
        for k in range(2):g.face([A[k],B[k],B[k+1],A[k+1]],"shallow" if k==0 else "water",(0,1,0))
    # Earth and water profiles make the illustration self-contained in orbit view.
    for pts,out,m in [([r[0] for r in land],(-1,0,0),"soil2"),([r[-1] for r in water],(1,0,0),"water_dark"),
                      (land[0],(0,0,-1),"soil2"),(land[-1],(0,0,1),"soil2"),(water[0],(0,0,-1),"water_dark"),(water[-1],(0,0,1),"water_dark")]:
        for a,b in zip(pts,pts[1:]):g.face([a,b,(b[0],-.42,b[2]),(a[0],-.42,a[2])],m,out)
    g.face([(west,-.42,Z0),(east,-.42,Z0),(east,-.42,Z1),(west,-.42,Z1)],"soil2",(0,-1,0))
    # Continuous winding dirt path from west to veranda, then east to the ferry.
    centers=[(-8.2,2.46),(-7.30,2.61),(-6.27,2.83),(-5.25,2.84),(-4.05,2.55),(-3.03,2.30),(-2.0,2.21),(-.82,2.35),(.28,2.59),(1.35,2.49),(2.32,2.24),(3.04,2.19)]
    rows=[]
    for i,(x,z) in enumerate(centers):
        w=.43+.11*sin(i*.74)
        rows.append([(x,.232,z-w),(x,.234,z-.64*w),(x,.234,z+.63*w),(x,.232,z+w)])
    for a,b in zip(rows,rows[1:]):
        for k in range(3):g.face([a[k],a[k+1],b[k+1],b[k]],"soil3" if k==1 else "soil1",(0,1,0))
    for _ in range(150):
        z=rng.uniform(Z0+.15,Z1-.15); x=rng.uniform(curve(z)+.25,east-.31); l=rng.uniform(.055,.39); w=rng.uniform(.004,.015)
        g.face([(x-l,.025,z),(x-.13*l,.026,z+w),(x+l,.026,z+.011),(x+.22*l,.026,z-w)],rng.choice(["glint","glint","shallow","water_dark"]),(0,1,0))
    for _ in range(50):
        z=rng.uniform(-4.9,4.84); x=curve(z)-rng.uniform(.1,.32)
        g.lathe([(0,.025),(.022,.032),(.04,.019)],rng.choice(["soil0","soil2","pebble"]),6,(x,.20,z))
    # Backwater rice bed sits behind low earthen berms.
    for i in range(3):
        x0=-7.75+i*1.37; z0=-4.60
        g.plank((x0+.62,.233,z0+2.47),(1.15,.018,4.93),"shallow")
        for x in (x0+.02,x0+1.21):g.plank((x,.293,z0+2.48),(.105,.136,5.08),"soil3")
    # The path is slightly higher than the flooded paddy immediately in front.
    for i in range(2):
        x=-6.67+2.13*i
        g.plank((x,.232,4.01),(1.98,.014,1.36),"shallow")
        for z in (3.32,4.71):g.plank((x,.274,z),(2.14,.117,.105),"soil0")
        g.plank((x-1.04,.275,4.01),(.104,.12,1.45),"soil3")
        for j in range(7):
            xx=x-.80+.23*j
            zz=3.81+.19*sin(j*5.4+i)
            g.face([(xx-.073,.243,zz),(xx+.058,.243,zz+.010),(xx+.065,.243,zz+.017)],"glint",(0,1,0))
    g.plank((-3.48,.275,4.01),(.11,.12,1.45),"soil1")
    # Distant wedge of bank gives trees on the opposite shore an actual footing.
    left=[(7.09,.16,-5.05),(7.15,.17,-4.30),(7.26,.16,-3.52),(7.49,.15,-2.93),(7.68,.13,-2.45),(7.60,.13,-1.30),(7.72,.115,-.30),(7.84,.09,.70),(7.88,.08,1.7),(7.98,.055,2.8),(8.08,.05,3.6)]
    for l,r in zip(left,left[1:]):
        g.face([l,r,(8.08,r[1],r[2]),(8.08,l[1],l[2])],"turf2",(0,1,0))
        g.face([l,(l[0]-.12,.026,l[2]),(r[0]-.12,.026,r[2]),r],"soil2",(-1,.2,0))
    return single(g,"Riverbank_Trail_River_And_Paddies")


def supports():
    g=Geometry()
    for x in (-2.05,-1.02,0,1.03,2.06):
        for z in (-1.41,0,1.55):
            g.plank((x,.18,z),(.13,.36,.136),"wet1")
    for j in range(3):
        y=.048+j*.091; z=2.38-j*.22
        g.plank((.04,y,z),(1.48,.081,.24),"timber3",62+j,True)
    for x in (-2.12,2.12):
        g.plank((x,1.52,1.70),(.09,2.36,.09),"timber3")
        g.rod((x,1.86,1.68),(x,2.45,1.14),.039,.04,"bamboo3")
    for z in (-1.41,1.01):
        g.plank((0,2.49,z),(4.65,.11,.12),"timber0")
    for i in range(5):
        x=-1.96+.062*i
        g.rod((x,.42,.77),(x+.18,1.65,.80),.023,.018,f"bamboo{i}")
    # Darker back layer under the roof for silhouette against lit windows.
    for side in (-1,1):
        plane=[(side*2.26,2.50,-1.57),(side*2.26,2.50,1.49),(side*2.26,3.55,-.04)]
        g.face(plane,"thatch2",(side,0,0))
    return single(g,"House_Stilts_And_Front_Steps")


ASSETS={"Door_Assembly":door,"Oil_Lamp":lamp,"Timber_Wall":wall,"House_Post":post,"Thatched_Roof":roof,
    "Porch_Floor":floor,"Low_Table":table,"Earthen_Jar":jar,"Woven_Basket":basket,"Root_Stump":stump,
    "Bamboo_Clump":bamboo,"Rice_Reeds":reeds,"Bamboo_Fence":fence,"Wet_Bank":ground_tile,"Puddle":puddle,
    "Jetty_Platform":jetty,"Damaged_Bridge":lambda:jetty(True),"Mooring_Post":mooring,"Rope_Coil":coil,
    "Sampan":boat,"Shutter_Wall":shutter_wall,"Broadleaf_Tree":tree}


def build_diorama(lib):
    e=Export(); rng=random.Random(6731); extras=[]
    def add_extra(k,asset):
        extras.append(asset); e.instance(asset,k)
    add_extra("Riverbank",stage_terrain())
    def put(key,x,y,z,angle=0,size=(1,1,1),tag=None,animate=False):
        e.instance(lib[key],tag or key,(x,y,z),math.radians(angle),size,animate)
    X=-1.28; Z=-.66
    extras.append(supports());e.instance(extras[-1],"House_Foundation",(X,.22,Z))
    for x in (-1.20,1.20):
        for z in (-.97,.31,1.39):
            put("Porch_Floor",X+x,.55,Z+z,0,(1,1,1))
    for x in (-2.27,2.27):
        for z in (-1.53,1.03):put("House_Post",X+x,.52,Z+z,0,(1,.96,1))
        put("Timber_Wall",X+x,.68,Z-.23,90,(1.06,1,1))
    for x in (-1.14,1.14):put("Timber_Wall",X+x,.68,Z-1.53,0,(.95,1,1))
    put("Door_Assembly",X,.675,Z+1.03,tag="Hero_Door",animate=True)
    for x in (-1.46,1.46):put("Shutter_Wall",X+x,.68,Z+1.03,0,(1,1,1))
    put("Thatched_Roof",X,2.73,Z+.23,0,(1,1,1.04))
    # Lamp at the threshold makes the main interactive area readable.
    put("Low_Table",X+1.55,.679,Z+1.48)
    put("Oil_Lamp",X+1.48,1.128,Z+1.49,15,(1.20,1.20,1.20),"Doorway_Lamp",True)
    put("Earthen_Jar",X-1.95,.675,Z+1.52,48,(1.22,1.22,1.22))
    put("Earthen_Jar",X-1.64,.675,Z+1.49,55,(.76,.76,.76))
    put("Woven_Basket",X+.87,.673,Z+1.67,22,(1.05,1.05,1.05))
    # East crossing runs with X toward the river, joined at a shared deck height.
    put("Wet_Bank",2.48,.22,2.22,0,(.50,.95,.85))
    put("Damaged_Bridge",3.80,-.18,2.22,90,(1,1,.96))
    put("Jetty_Platform",5.96,-.18,2.22,90,(1,1,.94))
    for x,z in [(5.46,1.33),(6.64,1.33),(6.64,3.09)]:
        put("Mooring_Post",x,-.25,z,rng.uniform(-25,25))
    put("Rope_Coil",6.32,.496,1.77,25)
    put("Sampan",6.08,-.085,.50,76,(1,1,1),"Moored_Sampan",True)
    put("Oil_Lamp",6.655,.851,1.319,-40,(1.10,1.1,1.10),"Ferry_Landing_Lamp")
    # No trees in the central approach sightline.
    for x,z,s,ang in [(-5.91,.38,.94,23),(-6.71,-3.91,.93,24),(-3.89,-3.48,1.06,36),(.85,-3.78,.91,-79),(1.71,-3.28,.68,68),(-7.37,4.05,.64,113)]:
        put("Bamboo_Clump",x,.22,z,ang,(s,s,s))
    for x,z,s,ang in [(-4.95,-4.57,1.12,81),(-2.24,-4.29,1.15,4),(1.06,-4.63,.98,126),(-7.60,-.70,.94,52)]:
        put("Broadleaf_Tree",x,.22,z,ang,(s,s,s))
    for x,z,s in [(7.67,-4.54,.85),(7.90,-4.04,.82),(7.77,-3.61,.59)]:
        put("Broadleaf_Tree",x,.16,z,83*x,(s,s,s),"Far_Shore_Treeline")
    for x,z,s in [(7.81,-2.53,.52),(7.87,-1.87,.43),(7.85,-1.16,.50),(7.97,-.30,.47),(7.98,.38,.36),(7.99,1.12,.29),(8.01,1.70,.25)]:
        put("Broadleaf_Tree",x,.125,z,z*74,(s,s*1.04,s),"Far_Shore_Treeline")
    for x,z,y in [(-6.98,3.63,.64),(-6.60,4.50,.61),(-5.77,4.21,.57),(-5.11,3.63,.66),(-4.48,4.53,.51),(-3.91,4.02,.57)]:
        put("Rice_Reeds",x,.238,z,rng.uniform(0,360),(y,y,y),"Near_Field_Paddy_Tuft")
    for x,z in [(7.41,-4.77),(7.36,-4.41),(7.59,-3.44),(7.89,-2.85)]:
        put("Rice_Reeds",x,.165,z,42,(.80,.79,.80))
    for x,z,ang in [(-7.24,1.41,2),(-5.08,1.42,0),(-3.95,.51,90),(.60,1.44,3),(1.73,.39,90)]:
        put("Bamboo_Fence",x,.22,z,ang,(.91,.88,1))
    for x,z in [(-4.85,3.77),(.8,-2.20)]:
        put("Root_Stump",x,.21,z,24,(.72,.72,.72))
    for x,z,w in [(-5.83,2.91,.64),(-2.55,2.47,.48),(.73,2.73,.44)]:
        put("Puddle",x,.235,z,5,(w,1,w))
    for i in range(86):
        z=rng.uniform(-4.9,4.8); x=2.75+.62*sin(z*.67)+.18*cos(z*1.5)-rng.uniform(.10,.60)
        if 1.60<z<2.88:continue
        s=rng.uniform(.61,1.24); put("Rice_Reeds",x,.214,z,rng.uniform(0,360),(s,s,s))
    for i in range(3):
        for j in range(7):
            for k in range(2):
                x=-7.55+i*1.37+k*.49+rng.uniform(-.04,.04); z=-4.28+j*.63+rng.uniform(-.07,.07)
                s=rng.uniform(.61,.84);put("Rice_Reeds",x,.25,z,rng.uniform(0,360),(s,s,s))
    for x,z in [(-7.3,3.48),(-6.39,3.82),(-3.6,3.86),(-3.25,3.66),(-1.09,3.47),(-.77,3.85),(1.5,3.57)]:
        put("Rice_Reeds",x,.223,z,rng.uniform(0,360),(.77,.77,.77))
    # One warm practical source embedded as optional native glTF light.
    e.d["extensionsUsed"]=["KHR_lights_punctual"]
    e.d["extensions"]={"KHR_lights_punctual":{"lights":[{"name":"Lantern amber","type":"point","color":[1,.60,.22],"intensity":6,"range":2.7},{"name":"Ferry lantern","type":"point","color":[1,.48,.14],"intensity":4.4,"range":2.3}]}}
    i=len(e.d["nodes"]);e.d["nodes"].append({"name":"Lantern practical","translation":[X+1.48,1.36,Z+1.49],"extensions":{"KHR_lights_punctual":{"light":0}}});e.d["scenes"][0]["nodes"].append(i)
    i=len(e.d["nodes"]);e.d["nodes"].append({"name":"Landing practical","translation":[6.66,1.042,1.32],"extensions":{"KHR_lights_punctual":{"light":1}}});e.d["scenes"][0]["nodes"].append(i)
    e.d["cameras"]=[]
    def camera(name,eye,target,yfov):
        direction=unit(sub(target,eye))
        az=math.atan2(-direction[0],-direction[2]); el=math.asin(direction[1])
        cy,sy=cos(az/2),sin(az/2);cx,sx=cos(el/2),sin(el/2)
        index=len(e.d["cameras"])
        e.d["cameras"].append({"name":name,"type":"perspective","perspective":{"yfov":yfov,"znear":.10,"zfar":160}})
        n={"name":name,"camera":index,"translation":eye,"rotation":[cy*sx,sy*cx,-sy*sx,cy*cx]}
        e.d["scenes"][0]["nodes"].append(len(e.d["nodes"]));e.d["nodes"].append(n)
    camera("Riverside overview camera",(11.6,9.1,15.8),(0,1.05,0),.63)
    camera("Gameplay_01_Paddy_Path",(-7.89,1.77,3.31),(-1.11,1.42,.26),.85)
    camera("Gameplay_02_Doorway",(-1.61,1.89,2.89),(-.98,1.64,.37),.81)
    camera("Gameplay_03_Landing",(1.33,1.86,2.86),(6.38,.79,1.84),.85)
    e.write(OUT/"Riverside_Diorama.glb")


if __name__=="__main__":
    (OUT/"Models").mkdir(parents=True,exist_ok=True)
    assets={}
    for name,builder in ASSETS.items():
        a=builder(); assets[name]=a; e=Export();e.instance(a,name);e.write(OUT/"Models"/(name+".glb"))
    build_diorama(assets)
    print(f"Exported {len(assets)} modules and the riverside diorama.")
