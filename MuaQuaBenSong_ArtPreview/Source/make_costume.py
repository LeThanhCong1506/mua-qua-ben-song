"""Build four detachable costume studies. Geometry coordinates are metres, Y up."""
import json
import math
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
from costume_surfaces import finish, ACCESSORY_MATERIALS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Costume"
OUT.mkdir(exist_ok=True)
TAU = 2 * math.pi
sin, cos, pi = math.sin, math.cos, math.pi
mesh = defaultdict(list)


def tri(mat, a, b, c):
    mesh[mat].append((a, b, c))


def quad(mat, a, b, c, d):
    tri(mat, a, b, c)
    tri(mat, a, c, d)


def grid(mat, n, m, func):
    for i in range(n):
        for j in range(m):
            shade = mat(i, j) if callable(mat) else mat
            quad(shade, func(i/n, j/m), func((i+1)/n, j/m),
                 func((i+1)/n, (j+1)/m), func(i/n, (j+1)/m))


def tube(mat, path, rad, sides=6):
    pts = np.asarray(path, dtype=float)
    axis = np.gradient(pts, axis=0)
    axis /= np.maximum(1e-9, np.linalg.norm(axis, axis=1)[:,None])
    ref = np.array([0., 0., 1.]) if np.max(abs(axis[:,2])) < .92 else np.array([0., 1., 0.])
    v = np.cross(axis, ref)
    v /= np.maximum(1e-9, np.linalg.norm(v, axis=1)[:,None])
    w = np.cross(axis, v)
    rings = [p + rad * (v * cos(TAU*k/sides) + w * sin(TAU*k/sides)) for k in range(sides) for p in [pts]]
    for k, ring in enumerate(rings):
        nxt = rings[(k+1)%sides]
        for i in range(len(pts)-1):
            quad(mat, ring[i], nxt[i], nxt[i+1], ring[i+1])


palette = {
    "Cao su": "#25282a", "Mép đế": "#45423c", "Đế dép": "#353631",
    "Vải xanh": "#647053", "Nếp vải": "#505b45", "Gấu vải": "#757e5c", "Chỉ": "#b3a47a",
    "Dây da": "#594030", "Đồng xỉn": "#9b7948", "Vải túi": "#96805a",
    "Viền túi": "#65543e", "Nắp túi": "#aa916a", "Vải chàm": "#393d46",
    "Sợi nhạt": "#beb9a6", "Sợi ghi": "#85847c", "Viền khăn": "#62504c"}


def export(filename, title):
    doc = {"asset":{"version":"2.0","generator":"Mưa Qua Bến Sông · costume study"},
           "scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":title,"mesh":0}],
           "meshes":[{"name":title,"primitives":[]}],"materials":[],
           "bufferViews":[],"accessors":[]}
    buf=bytearray()
    def accessor(data):
        arr=np.asarray(data,dtype="<f4").reshape(-1,3)
        idx=len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer":0,"byteOffset":len(buf),"byteLength":arr.nbytes,"target":34962})
        buf.extend(arr.tobytes())
        doc["accessors"].append({"bufferView":idx,"componentType":5126,"count":len(arr),"type":"VEC3",
                                 "min":arr.min(axis=0).tolist(),"max":arr.max(axis=0).tolist()})
        return idx
    for name, verts in mesh.items():
        pos=np.array(verts)
        normals=np.cross(pos[:,1]-pos[:,0],pos[:,2]-pos[:,0])
        keep=np.linalg.norm(normals,axis=1)>1e-12
        pos,normals=pos[keep], normals[keep]
        if not len(pos): continue
        normals/=np.linalg.norm(normals,axis=1)[:,None]
        rgb=np.array(list(bytes.fromhex(palette[name][1:])))/255.
        lin=np.where(rgb<.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
        mi=len(doc["materials"])
        doc["materials"].append({"name":name,"doubleSided":True,"pbrMetallicRoughness":{
            "baseColorFactor":[*lin.tolist(),1.],"metallicFactor":.5 if name=="Đồng xỉn" else 0.,"roughnessFactor":.7 if name in ("Đồng xỉn","Cao su") else .93}})
        doc["meshes"][0]["primitives"].append({"material":mi,"attributes":{
            "POSITION":accessor(pos),"NORMAL":accessor(np.repeat(normals,3,axis=0))}})
    doc["buffers"]=[{"byteLength":len(buf)}]
    raw=json.dumps(doc,ensure_ascii=False,separators=(",",":")).encode()
    raw+=b" "*(-len(raw)%4)
    glb=struct.pack("<4sII",b"glTF",2,28+len(raw)+len(buf))+struct.pack("<I4s",len(raw),b"JSON")+raw+struct.pack("<I4s",len(buf),b"BIN\0")+buf
    (OUT/filename).write_bytes(glb)
    finish(OUT/filename,ACCESSORY_MATERIALS)
    mesh.clear()


def hat():
    rings=[(.002,.132),(.064,.132),(.09,.121),(.105,.096),(.108,.063),(.112,.054),(.134,.043),(.155,.033),(.164,.031),(.163,.028),(.150,.028),(.117,.046),(.107,.051)]
    def point(i,a):
        r,h=rings[i]; t=TAU*a
        return (r*cos(t),h+max(0,r-.105)*(.17*sin(t*3+.4)+.12*sin(t-.5)),r*1.09*sin(t))
    for i in range(len(rings)-1):
        mat="Nếp vải" if i in (4,5,9,10,11) else "Gấu vải" if i in (7,8) else "Vải xanh"
        for k in range(64):
            quad(mat,point(i,k/64),point(i,(k+1)/64),point(i+1,(k+1)/64),point(i+1,k/64))
    for idx in (3,5,7):
        for k in range(72):
            tube("Chỉ",[point(idx,k/72),point(idx,(k+.55)/72)],.00065,4)
    for a in (.1,.35,.6,.85):
        tube("Nếp vải",[point(i,a) for i in range(1,5)],.0012)
    export("Soft_Brim_Hat.glb","Mũ vải vành mềm")


def scarf():
    def pattern(i,j):
        a,b=i%10,j%10
        if a in (0,1,5) and b in (0,1,5): return "Sợi nhạt"
        if a in (0,1,5) or b in (0,1,5): return "Sợi ghi"
        return "Vải chàm"
    for side in (-1,1):
        def shape(u,v):
            return (side*(.062+.042*v)+(.083-.025*v)*(u-.5), .34-(.296+.024*side)*v+.011*sin(pi*u)*v,
                    .002 + .036*v + .015*cos(TAU*u+.45*v)+.012*sin(2*pi*v+.55*side))
        grid(pattern,24,58,shape)
        for i in range(26):
            x,y,z=shape((i+.2)/26,1)
            tube("Sợi ghi" if i%2 else "Vải chàm",[(x,y,z),(x+.0015*sin(i),y-.012,z+.003),(x+.003*cos(i),y-.023-.005*sin(i),z+.004)],.0009,4)
    def collar(u,v):
        t=TAU*u
        return ((.082+.015*cos(pi*v))*cos(t),.335+.037*v+.009*sin(t),(.048+.015*cos(pi*v))*sin(t)-.04)
    grid(pattern,64,10,collar)
    export("Check_Scarf.glb","Khăn rằn dệt ô")


def satchel():
    def pouch(u,v):
        t=-TAU*u
        def sq(s): return math.copysign(abs(s)**.42,s)
        return ((.143+.016*sin(pi*v))*sq(cos(t)),.019+.231*v,
                (.036+.024*sin(pi*v))*sq(sin(t))+.004*sin(3*t)*sin(pi*v))
    grid("Vải túi",48,8,pouch)
    for v in (0,1):
        for k in range(48): tri("Viền túi",pouch(k/48,v),pouch((k+1)/48,v),(0,.019+.231*v,0))
        tube("Viền túi",[pouch(k/48,v) for k in range(49)],.003,6)
    def flap(u,v):
        x=(u-.5)*(.307-.018*v**3)
        return (x,.254+.009*sin(pi*u)-.147*v+.014*abs(2*u-1)**4*v,.034+.031*sin(pi*v*.74)+.007*sin(pi*u))
    grid("Nắp túi",18,13,flap)
    tube("Viền túi",[flap(k/32,1) for k in range(33)],.0028)
    for u in (.22,.78):
        x=(u-.5)*.30
        grid("Dây da",3,9,lambda a,b:(x+(a-.5)*.019,.054+.121*b,.057+.011*sin(pi*b)))
        tube("Đồng xỉn",[(x-.012,.119,.071),(x+.012,.119,.071),(x+.012,.137,.072),(x-.012,.137,.072),(x-.012,.119,.071)],.002)
    def strap(u,v):
        t=pi*(1-v)
        return (.148*cos(t)+.012*(2*u-1)*cos(t),.231+.348*sin(t)+.010*(2*u-1)*sin(t),-.007+.012*sin(2*t))
    grid("Viền túi",5,62,strap)
    for u in (.12,.88): tube("Chỉ",[strap(u,k/66) for k in range(67)],.00075)
    export("Canvas_Satchel.glb","Túi vải đeo chéo")


def sandals():
    for side in (-1,1):
        ox=side*.071
        def sole(a,h):
            t=-TAU*a
            return (ox+.053*cos(t)*(1+.26*sin(t))+.006*side*sin(t),h,.129*sin(t))
        for k in range(48):
            a,b=k/48,(k+1)/48
            for lo,hi,mat in ((.001,.014,"Đế dép"),(.014,.018,"Mép đế")):
                quad(mat,sole(a,lo),sole(b,lo),sole(b,hi),sole(a,hi))
            tri("Cao su",sole(a,.018),sole(b,.018),(ox,.018,0))
            tri("Đế dép",sole(b,.001),sole(a,.001),(ox,.001,0))
        for z,skew,h in ((.052,.046,.054),(.034,-.047,.057)):
            def band(u,v):
                return (ox-.049+u*.098,.016+h*(sin(pi*u)**.77),z+skew*(u-.5)+(v-.5)*.014)
            grid("Cao su",20,4,band)
            tube("Mép đế",[band(i/20,.96) for i in range(21)],.00095,4)
        def heel(u,v):
            t=pi*u
            return (ox+.044*cos(t), .019+.058*sin(t)+(v-.5)*.016,
                    -.052-.062*sin(t))
        grid("Cao su",28,4,heel)
        tube("Mép đế",[heel(i/28,.97) for i in range(29)],.00092,4)
    export("Rubber_Sandals.glb","Dép quai cao su")


if __name__=="__main__":
    hat(); scarf(); satchel(); sandals()
