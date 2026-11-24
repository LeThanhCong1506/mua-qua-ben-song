"""Build six metre-scale riverside plants. Textures of living plants are original cutouts."""
from collections import defaultdict
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import json
import math
import random
import struct

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter


OUT = Path(__file__).resolve().parents[1]
REF = OUT.parent / "References"
TAU = math.tau
Y = np.array([0., 1., 0.])
ZERO = np.zeros(3)


def direction(angle):
    return np.array([math.cos(angle), 0., math.sin(angle)])


def unit(v):
    return v / max(1e-12, np.linalg.norm(v))


@lru_cache()
def texture(name):
    stem_scans = {"coconut_bark": "palm_bark_scan", "banana_stem": "banana_sheath_scan"}
    if name in stem_scans:
        photo = Image.open(REF / (stem_scans[name]+".png")).convert("RGB")
        photo.thumbnail((1024,1024),Image.Resampling.LANCZOS)
        return photo,.5
    if name=="dry_pinna":
        living,_=texture("palm_pinna")
        pixels=np.array(living)
        value=(pixels[:,:,:3]@[.26,.57,.17])/127.5
        pixels[:,:,:3]=np.uint8(np.clip((.72+.43*value[:,:,None])*[133,107,64],0,255))
        return Image.fromarray(pixels),.5
    if (REF / (name + ".png")).exists():
        photo = Image.open(REF / (name + ".png")).convert("RGBA")
        alpha = np.asarray(photo)[:, :, 3]
        valid = alpha > 96
        yy, xx = np.where(valid)
        box = (max(0, int(xx.min())-3), max(0, int(yy.min())-3),
               min(photo.width, int(xx.max())+4), min(photo.height, int(yy.max())+4))
        photo = photo.crop(box)
        # Transparent texels are edge-dilated for sampled mip levels. The source files stay intact.
        photo.thumbnail((1200, 1500), Image.Resampling.LANCZOS)
        pixels = np.array(photo)
        a = pixels[:, :, 3]
        outside = a < 80
        _, near = distance_transform_edt(outside, return_indices=True)
        pixels[:, :, :3][outside] = pixels[:, :, :3][near[0][outside], near[1][outside]]
        pixels[:, :, 3] = np.clip((a.astype(float) - 17.) * (255./212.), 0, 255).astype("u1")
        photo = Image.fromarray(pixels)
        foot = np.where(pixels[int(photo.height*.955):, :, 3] > 100)[1]
        anchor = np.median(foot)/max(1,photo.width-1) if len(foot) else .50
        return photo, float(anchor)
    rng = np.random.default_rng(742 + sum(map(ord, name)))
    h,w = 1024,512
    y,x = np.mgrid[0:h, 0:w]
    X=x/w; T=y/h
    noise=gaussian_filter(rng.normal(size=(h,w)),(3.0,1.0),mode="wrap")
    fine=rng.normal(size=(h,w))
    warp=.10*np.sin(T*TAU)+.055*np.sin(T*TAU*3.0)
    if name=="coconut_bark":
        base=np.array([127,114,88])
        phase=(T*12 + .13*np.sin(TAU*(2*X+T))+.045*np.sin(TAU*(7*X-T)))%1
        scar=np.exp(-((phase-.25)/.045)**2)
        lip=np.exp(-((phase-.34)/.12)**2)
        grain=7*np.sin(TAU*(37*X+warp))+3*np.cos(TAU*83*X)
        value=grain - 46*scar + 20*lip + 14*noise + 3*fine + 4*np.sin(3*TAU*X)
    elif name=="banana_stem":
        base=np.array([133,139,73]); slides=(X + .17*np.sin(TAU*(.65*T+.1))+.12*T)%1
        sheaths=(slides*4)%1
        grain=3*np.sin(TAU*(48*X+.8*T))+3*np.sin(TAU*(80*X+warp))
        value=17*np.cos(TAU*sheaths)-42*np.exp(-((sheaths-.06)/.12)**2)+grain+19*noise+3*fine
    elif name=="bamboo_stem":
        base=np.array([113,126,70])
        value=6*np.sin(TAU*(47*X+warp))+4*np.sin(TAU*(9*X+.2*T))+21*noise+2*fine
    elif name=="narrow_blade":
        base=np.array([96,121,61])
        u=np.minimum(1.,X/.735)
        value=6*np.sin(TAU*(14*u+.18*T)) + 19*np.exp(-((u-.50)/.028)**2) + 5*np.sin(TAU*4*u)+8*noise+2*fine
    elif name=="palm_fruit":
        base=np.array([132,137,62])
        value=6*np.sin(TAU*(35*X+.1*np.cos(T*TAU)))+20*noise+3*fine+9*np.sin(TAU*T)
    else:
        raise KeyError(name)
    rgb=base+value[:,:,None]
    if name=="narrow_blade":
        grain=X>.75
        rib=4*np.cos(TAU*(21*X+.45*np.sin(T*TAU)))+3*fine+14*noise
        rgb[grain]=np.stack([168+rib,145+rib,82+rib],axis=-1)[grain]
    if name=="banana_stem":
        brown=np.clip((.15-sheaths)/.13,0,1)*np.clip(noise+1,0,1)
        rgb+=brown[:,:,None]*[14,-27,-12]
    if name=="bamboo_stem":
        # One atlas couples living culm green with old sheath fibres and the
        # wet rhizome epidermis. The crown and the foot share one material slot.
        fibre=Image.open(REF/"Thot_nan_tre.png").convert("RGB")
        straw=np.asarray(fibre.resize((384,h),Image.Resampling.LANCZOS),dtype=float)
        faded=straw*.69+[46.,42.,37.]
        stripe=.44+.30*np.sin(np.arange(384)*.038)[None,:,None]
        straw=straw*(1-stripe)+faded*stripe
        rhizome=np.asarray(fibre.resize((128,h),Image.Resampling.LANCZOS),dtype=float)
        rhizome=rhizome*np.array([.60,.59,.54])+[10,9,7]
        rgb=np.concatenate((rgb,straw,rhizome),axis=1)
    return Image.fromarray(np.uint8(np.clip(rgb,0,255)),"RGB"),.5


class Plant:
    def __init__(self, label):
        self.label=label
        self.data=defaultdict(lambda: [[],[],[],[]])

    def surface(self, mat, positions, uvs, triangles, tint):
        bamboo_regions={"bamboo_stem":(.004,.492),"bamboo_sheath":(.504,.367),"bamboo_rhizome":(.880,.115)}
        if mat in bamboo_regions:
            start,span=bamboo_regions[mat]
            mat="bamboo_stem"
            uvs=[(start+span*u,v) for u,v in uvs]
        if mat in ("grain_husk","narrow_blade"):
            start,span=(.77,.21) if mat=="grain_husk" else (.005,.72)
            mat="narrow_blade"
            uvs=[(start+span*u,v) for u,v in uvs]
        pos,tex,idx,col=self.data[mat]
        offset=len(pos)
        pos.extend(positions);tex.extend(uvs)
        idx.extend([tuple(offset+i for i in face) for face in triangles])
        col.extend([tint]*len(positions))

    def tube(self, mat, points, radii, tint, sides=9, repeat=1):
        ps=[];uv=[];faces=[]
        path=np.asarray(points)
        for i,(center, radius) in enumerate(zip(path,radii)):
            axis=unit(path[min(i+1,len(path)-1)]-path[max(i-1,0)])
            right=unit(np.cross(axis,[0,0,1] if abs(axis[2])<.9 else [1,0,0]))
            other=unit(np.cross(axis,right))
            for j in range(sides+1):
                a=TAU*j/sides
                ps.append(center+radius*(math.cos(a)*right+math.sin(a)*other))
                uv.append((j/sides,repeat*(1-i/(len(path)-1))))
            if i:
                for j in range(sides):
                    k=(i-1)*(sides+1)+j
                    faces.extend([(k,k+1,k+sides+2),(k,k+sides+2,k+sides+1)])
        self.surface(mat,ps,uv,faces,tint)

    def sheet(self, name, warp, tint, across=5, along=8, mirror=False):
        photo,anchor=texture(name)
        alpha=photo.getchannel("A") if photo.mode=="RGBA" else None
        uv=[];ps=[];idx=[]
        for j in range(along+1):
            t=j/along
            for i in range(across+1):
                u=i/across
                us=1-u if mirror else u
                s=u-(1-anchor if mirror else anchor)
                ps.append(warp(s,t))
                uv.append((us,1-t))
        for j in range(along):
            for i in range(across):
                if alpha is not None:
                    u=i if not mirror else across-1-i
                    bounds=(int(photo.width*u/across),int(photo.height*(1-(j+1)/along)),
                            min(photo.width,math.ceil(photo.width*(u+1)/across)),
                            min(photo.height,math.ceil(photo.height*(1-j/along))))
                    if alpha.crop(bounds).getextrema()[1]<55:
                        continue
                k=j*(across+1)+i
                idx.extend([(k,k+1,k+across+2),(k,k+across+2,k+across+1)])
        self.surface(name,ps,uv,idx,tint)

    def export(self, path):
        doc={"asset":{"version":"2.0","generator":"Mua Qua Ben Song botanical kit"},"scene":0,
             "scenes":[{"nodes":[0]}],"nodes":[{"name":self.label,"mesh":0}],
             "meshes":[{"name":self.label,"primitives":[]}],"materials":[],"textures":[],"images":[],
             "samplers":[{"magFilter":9729,"minFilter":9987,"wrapS":10497,"wrapT":10497}],
             "accessors":[],"bufferViews":[],"buffers":[]}
        buffer=bytearray()
        def block(data,target=None):
            buffer.extend(b"\0"*(-len(buffer)%4))
            item={"buffer":0,"byteOffset":len(buffer),"byteLength":len(data)}
            if target: item["target"]=target
            doc["bufferViews"].append(item);buffer.extend(data)
            return len(doc["bufferViews"])-1
        def add_map(photo,name):
            fil=BytesIO()
            if photo.mode=="RGBA":
                photo.save(fil,format="PNG",compress_level=4);mime="image/png"
            else:
                photo.save(fil,format="JPEG",quality=91);mime="image/jpeg"
            source=len(doc["images"]);ti=len(doc["textures"])
            doc["images"].append({"name":name,"mimeType":mime,"bufferView":block(fil.getvalue())})
            doc["textures"].append({"sampler":0,"source":source})
            return ti
        def accessor(a,kind,dtype,component,target,limits=False,normalized=False):
            a=np.asarray(a,dtype=dtype)
            ac={"bufferView":block(a.tobytes(),target),"componentType":component,"count":len(a),"type":kind}
            if limits: ac.update(min=a.min(0).tolist(),max=a.max(0).tolist())
            if normalized:ac["normalized"]=True
            doc["accessors"].append(ac);return len(doc["accessors"])-1
        allpos=[];tri_count=0
        for mat,(ps,uv,fs,tints) in self.data.items():
            photo,anchor=texture(mat)
            mi=len(doc["materials"]); ti=add_map(photo,mat+"_albedo")
            material={"name":mat,"doubleSided":True,"pbrMetallicRoughness":{"baseColorTexture":{"index":ti},
                      "metallicFactor":0.,"roughnessFactor":.78 if "bark" in mat else .68}}
            if mat in ("coconut_bark","banana_stem"):
                # Convert fine bark/sheath contrast to a restrained tangent-space relief map.
                gray=np.asarray(photo.convert("L"),dtype=float)/255
                relief=gaussian_filter(gray, .9)-gaussian_filter(gray, 18.)
                dy,dx=np.gradient(relief)
                n=np.stack([-4.5*dx,4.5*dy,np.ones_like(dx)],axis=-1)
                n/=np.linalg.norm(n,axis=-1,keepdims=True)
                normal=Image.fromarray(np.uint8(np.clip((n*.5+.5)*255,0,255)),"RGB")
                material["normalTexture"]={"index":add_map(normal,mat+"_normal"),"scale":.48}
            if photo.mode=="RGBA":material.update(alphaMode="MASK",alphaCutoff=.31)
            doc["materials"].append(material)
            p=np.array(ps);tri=np.array(fs)
            used,flat=np.unique(tri.reshape(-1),return_inverse=True);p=p[used]
            tri=flat.reshape(-1,3);norm=np.zeros_like(p)
            n=np.cross(p[tri[:,1]]-p[tri[:,0]],p[tri[:,2]]-p[tri[:,0]])
            for j in range(3):np.add.at(norm,tri[:,j],n)
            norm/=np.maximum(np.linalg.norm(norm,axis=1,keepdims=True),1e-10)
            norm[np.linalg.norm(norm,axis=1)<.5]=[0,1,0]
            attrs={"POSITION":accessor(p,"VEC3","<f4",5126,34962,True),
                   "NORMAL":accessor(norm,"VEC3","<f4",5126,34962),
                   "TEXCOORD_0":accessor(np.asarray(uv)[used],"VEC2","<f4",5126,34962),
                   "COLOR_0":accessor(np.asarray(tints)[used],"VEC3","<f4",5126,34962)}
            dt,ct=("<u2",5123) if len(p)<65536 else ("<u4",5125)
            indices=accessor(tri.reshape(-1),"SCALAR",dt,ct,34963)
            doc["meshes"][0]["primitives"].append({"attributes":attrs,"mode":4,"indices":indices,"material":mi})
            allpos.append(p);tri_count+=len(tri)
        allpos=np.concatenate(allpos)
        doc["buffers"].append({"byteLength":len(buffer)})
        body=json.dumps(doc,ensure_ascii=False,separators=(",",":")).encode("utf8");body+=b" "*(-len(body)%4)
        buffer+=b"\0"*(-len(buffer)%4)
        data=struct.pack("<4sII",b"glTF",2,28+len(body)+len(buffer))
        data+=struct.pack("<I4s",len(body),b"JSON")+body+struct.pack("<I4s",len(buffer),b"BIN\0")+buffer
        path.write_bytes(data)
        return {"asset":path.name,"triangles":tri_count,"primitives":len(self.data),"height_m":round(float(allpos[:,1].max()),3),
                "radius_m":round(float(np.max(np.linalg.norm(allpos[:,[0,2]],axis=1))),3),
                "bounds_m":np.round([allpos.min(0),allpos.max(0)],3).tolist()}


def shade(rng, amount=1.):
    b=rng.uniform(.74,1.)*amount
    return np.clip([b*rng.uniform(.94,1.03),b,b*rng.uniform(.87,1.04)],.1,1).tolist()


def sprig(plant,tex,start,height,width,a,lean,tint,rng,low=False):
    facing=direction(a);right=direction(a+math.pi/2)
    twist=rng.uniform(-.42,.42)
    def shape(s,t):
        radial=direction(a+twist*t)
        lateral=direction(a+twist*t+math.pi/2)
        return start + Y*(height*t) + facing*(lean*t**1.45) + lateral*(s*width) + radial*(width*.22*s*s*math.sin(t*math.pi))
    plant.sheet(tex,shape,tint,across=2 if low else 4,along=3 if low else 6,mirror=rng.random()<.5)


def blade(plant,base,height,span,width,a,rng,low=False,aging=False):
    side=direction(a+math.pi/2);front=direction(a)
    fall=rng.uniform(.26,.63);skew=rng.uniform(-.32,.32)
    def shape(s,t):
        taper=(1-t)**.82
        return (base + Y*(height*(t-fall*t*t)+width*(1-abs(2*s))*.19*taper)
                + front*span*(.4*t+.6*t*t) + side*(span*skew*t*t+s*width*taper))
    tint=shade(rng) if not aging else (rng.uniform(.81,.99),rng.uniform(.54,.75),.35)
    plant.sheet("narrow_blade",shape,tint,across=1 if low else 2,along=3 if low else 5)


def seed_hull(plant,base,vector,width,tint):
    # The keel of the lemma projects between its two margins, visible in silhouette.
    axis=unit(vector); side=unit(np.cross(axis,[0,0,1] if abs(axis[2])<.82 else [1,0,0]))
    cross=unit(np.cross(axis,side));center=base+vector*.54
    pts=[base,center+side*width,center+cross*width*.55,center-side*width,
         center-cross*width*.55,base+vector]
    uv=[(.5,0),(.04,.54),(.36,.54),(.96,.54),(.66,.54),(.5,1)]
    plant.surface("grain_husk",pts,uv,[(0,2,1),(0,3,2),(0,4,3),(0,1,4),
                                    (1,2,5),(2,3,5),(3,4,5),(4,1,5)],tint)


def flowering_culm(plant,name,root,h,angle,rng):
    out=direction(angle);side=direction(angle+math.pi/2)
    neck=root+Y*h*.85+out*h*rng.uniform(.055,.105)
    plant.tube("narrow_blade",[root,root+Y*h*.38+out*h*.018,neck],
               [h*.006,h*.004,h*.0018],(.89,.91,.71),sides=4)
    if name=="riparian_sedge":
        for i in range(5):
            ray=direction(angle+i*2.40)*rng.uniform(.026,.10)+Y*rng.uniform(.035,.095)
            end=neck+ray
            plant.tube("narrow_blade",[neck,end],[.0018,.0009],(.80,.82,.57),sides=3)
            for k in range(3):
                axis=direction(angle+k*2.39)*rng.uniform(.006,.013)+Y*rng.uniform(.009,.023)
                seed_hull(plant,end-axis*.07,axis,rng.uniform(.0020,.0037),(.53,.46,.34))
        return
    if name=="grass_tuft":
        tip=neck+Y*h*.14+out*h*.14
        plant.tube("grain_husk",[neck,tip],[.0012,.00045],(.81,.77,.65),sides=3)
        for i in range(7):
            axis=side*(1 if i%2 else -1)*.006+Y*rng.uniform(.009,.018)+out*.005
            seed_hull(plant,neck+(tip-neck)*i/8,axis,.0017,(.83,.79,.61))
        return
    # A loaded rice panicle curves down after the flag leaf. Secondary racemes
    # carry alternate grains attached to a fine pedicel instead of a straight spike.
    def rachis(t):
        return neck+out*(.12*t)+Y*(.069*t-.115*t*t)+side*.019*t*t
    plant.tube("grain_husk",[rachis(t) for t in (0,.30,.65,1.)],
               [.0022,.0019,.0013,.0006],(.81,.86,.65),sides=3)
    for i in range(6):
        joint=rachis(.12+.14*i)
        twig=out*rng.uniform(.025,.045)+side*((1 if i%2 else -1)*rng.uniform(.019,.043))-Y*rng.uniform(.022,.065)
        plant.tube("grain_husk",[joint,joint+twig],[.00115,.00045],(.89,.84,.64),sides=3)
        for k in range(4):
            axis=out*rng.uniform(.001,.007)+side*(.003 if k%2 else -.003)-Y*rng.uniform(.008,.012)
            seed_hull(plant,joint+twig*(.29+.22*k),axis,rng.uniform(.0018,.0024),(.99,.93,.73))


def ground_plant(name,seed,low=False):
    rng=random.Random(seed); p=Plant(name)
    tex,number,ext,high,fan,rim={
        "grass_tuft":("grass_sprig",8,.07,.40,.74,.09),
        "paddy_rice":("rice_shoot",11,.052,.91,.43,.095),
        "riparian_sedge":("sedge_sprig",10,.093,1.27,.55,.15)}[name]
    if low:number={"grass_tuft":4,"paddy_rice":5,"riparian_sedge":5}[name]
    for i in range(number):
        a=i*2.399963+rng.uniform(-.3,.3); rr=ext*math.sqrt(rng.random())
        root=direction(a)*rr
        h=high*rng.uniform(.67,1.04)
        pigment=np.array(shade(rng)) * ([.68,.78,.64] if name=="grass_tuft" and i%3 else [.91,.92,.76])
        sprig(p,tex,root,h,h*fan*rng.uniform(.64,1.05),a+rng.uniform(-1.,1.),rim*rng.uniform(.3,1.5),pigment,rng,low)
    blade_count={"grass_tuft":15,"paddy_rice":22,"riparian_sedge":28}[name]
    if low:blade_count={"grass_tuft":7,"paddy_rice":9,"riparian_sedge":10}[name]
    for i in range(blade_count):
        a=i*2.399963+rng.uniform(-.22,.22); root=direction(a)*rng.uniform(0,ext)
        blade(p,root,high*rng.uniform(.5,1.05),high*rng.uniform(.22,.58),
              rng.uniform(.008,.017) if name!="riparian_sedge" else rng.uniform(.012,.024),a,rng,low)
    # Low fans and sheaths tie photographic shoots to the crown at the waterline.
    for i in range(3 if low else 7):
        a=i*2.40+rng.uniform(-.22,.22);root=direction(a)*ext*.55
        blade(p,root,high*rng.uniform(.14,.27),ext*rng.uniform(1.3,2.15),
              rng.uniform(.007,.015),a,rng,low,aging=i%3==1)
    if not low:
        for i in range(2 if name!="riparian_sedge" else 3):
            a=i*2.4+rng.uniform(-.4,.4)
            flowering_culm(p,name,direction(a)*ext*.61,high*rng.uniform(.80,.98),a,rng)
    return p


def broad_sheet(p,tex,start,a,spread,rise,dip,width,tint,rng):
    f=direction(a);side=direction(a+math.pi/2);skew=rng.uniform(-.16,.16)
    spin=rng.uniform(-.24,.24)
    def shape(s,t):
        curved=start+f*spread*t+Y*(rise*t-dip*t*t)+side*(skew*spread*t*t)
        lateral=direction(a+math.pi/2+spin*t)
        return curved + lateral*(s*width) - Y*(abs(s)*width*(.19+.40*t)) + f*(s*width*.1)
    p.sheet(tex,shape,tint,across=6,along=13,mirror=rng.random()<.5)


def banana_foot(plant, start, stem, height, radius, plant_index, tint):
    """Build the lower pseudostem and its overlapping outer leaf bases as one material."""
    rng = random.Random(8243 + plant_index)
    phase = plant_index * 2.4 + .27

    def girth(y, angle):
        t = max(0., y / height)
        core = radius * (1.13 - .57*t + .12*(1-min(t, 1.))**5)
        flare = math.exp(-max(y, 0.) / (1.12*radius))
        ribs = .10*math.cos(3*angle + phase + t*3) + .05*math.sin(5*angle-phase)
        # Three folded leaf bases meet the corm; its buried side stays rounded on slopes.
        return (core + radius * flare * (.59 + ribs)) * max(.22, 1. - .033*(min(0.,y)/radius)**2)

    def point(y, angle, lift=0.):
        return stem(max(0., y/height)) + Y*min(0., y) + direction(angle)*(girth(y,angle)+lift)

    levels = np.r_[radius*np.array([-5.4,-3.2,-1.6,-.55,0,.39,.92,1.6]),
                   np.linspace(.23,1.,8)*height]
    sides = 24
    verts, uv, faces = [], [], []
    for row,y in enumerate(levels):
        for i in range(sides+1):
            a = TAU*i/sides
            verts.append(point(y,a))
            uv.append((i/sides + .055*plant_index, 1-y/height))
            k=row*(sides+1)+i
            if row and i: faces.extend([(k-sides-2,k-1,k),(k-sides-2,k,k-sides-1)])
    faces.extend((0, i, i+1) for i in range(1,sides-1))
    plant.surface("banana_stem",verts,uv,faces,tint)

    # Some old sheaths clasp the stem while others curl out and lie along the soil.
    # Place the longest folds on the outside of the colony where they have room.
    outer = math.atan2(start[2]+.015,start[0]-.06)
    for i in range(5):
        heading = outer + i*2.399963 + rng.uniform(-.13,.13)
        outside = .5 + .5*math.cos(heading-outer)
        top = radius*rng.uniform(2.7,4.4)
        span = rng.uniform(.51,.79)
        reach = radius*(.18 + outside*rng.uniform(.58,1.20))
        # The left edge of the scan is a split, weathered outer sheath. Keep an
        # occasional green fold at the foot where a living layer is emerging.
        old_sheath = (i + plant_index) % 5 != 1
        u0 = rng.uniform(.006,.028) if old_sheath else rng.uniform(.32,.56)
        uv_width = .065 if old_sheath else .24
        verts,uv,faces = [],[],[]
        for row,t in enumerate(np.linspace(0,1,9)):
            for col,s in enumerate(np.linspace(-1,1,7)):
                # A torn sloping rim and rolled margins give the sheath a papery cross section.
                rim = top*(1-.26*s*s+.14*s + .05*math.sin(4.3*s+i))
                y = (1-t)*rim - t*radius*(.85+.44*s) + radius*.23*math.sin(t*math.pi)
                angle = heading + .19*(1-t) + s*span*(.80+.31*math.sin(math.pi*t)-.62*t*t)
                lift = radius*(.07+.08*abs(s)**3 + .06*math.sin(math.pi*t)) + reach*t*t
                lift -= radius*.12*(1-t)**5
                verts.append(point(y,angle,lift))
                uv.append((u0 + (s+1)*.5*uv_width, .12 + .76*t))
                k=row*7+col
                if row and col: faces.extend([(k-8,k-7,k),(k-8,k,k-1)])
        shade = rng.uniform(.82,.99)
        plant.surface("banana_stem",verts,uv,faces,(.91*shade,.68*shade,.44*shade))
    for i in range(4 if plant_index < 2 else 2):
        angle = outer + rng.uniform(-1.7,1.7)
        radial,side = direction(angle), direction(angle+math.pi/2)
        origin = point(radius*.32,angle)
        length = rng.uniform(1.05,1.95)*radius
        knots = np.linspace(0,1,6)
        centers = [origin + radial*length*t + side*(.36*radius*math.sin(t*4+i)*t)
                   - Y*radius*(.10*t+1.74*t*t) for t in knots]
        plant.tube("banana_stem",centers,radius*(.055*(1-knots)+.014),(.66,.51,.34),sides=5)


def banana():
    rng=random.Random(55271);p=Plant("banana_clump")
    for n,(cx,cz,h,r,slant) in enumerate([(-.10,-.08,1.47,.135,-.09),(.12,.10,1.23,.119,.12),(.22,-.16,.67,.068,.06)]):
        start=np.array([cx,0.,cz]);d=direction(0.13+n*1.3)
        stem=lambda t:start+d*(slant*t**1.4)+Y*(h*t)
        banana_foot(p,start,stem,h,r,n,shade(rng,.96))
        # Loose, weathered lengths of the lowest pseudostem sheaths curl out toward the soil.
        for sleeve in range(5):
            phi=sleeve*2.399963+.46*n
            u=direction(phi); tangent=direction(phi+math.pi/2)
            base_y=rng.uniform(.08,.26); attachment=rng.uniform(.40,.82)
            tip_bend=rng.uniform(.040,.115); w=rng.uniform(.055,.11)
            vertices=[];uv=[]
            for row,t in enumerate(np.linspace(0,1,6)):
                ht=attachment+(base_y-attachment)*t
                center=stem(ht)+u*(r*(1.03-.5*ht)+tip_bend*t*t)
                ws=w*(.26+.74*math.sin(math.pi*(.06+.80*t)))*(1-.62*t)
                for col,s in enumerate((-.5,0,.5)):
                    vertices.append(center+tangent*(s*ws)+u*(ws*.22*(1-abs(2*s))))
                    uv.append((.03+.20*col/2,.61+.37*t))
            f=[]
            for row in range(5):
                for col in range(2):
                    k=3*row+col;f.extend([(k,k+1,k+4),(k,k+4,k+3)])
            p.surface("banana_stem",vertices,uv,f,(.74,.58,.44))
        for i in range(6 if n<2 else 4):
            a=i*2.39996+n*1.1+rng.uniform(-.19,.19)
            f=direction(a);scale=h/1.45
            y=rng.uniform(.73,.99); foot=stem(y)
            stalk=rng.uniform(.32,.58)*scale;dy=rng.uniform(.20,.50)*scale
            end=foot+f*stalk+Y*dy
            p.tube("banana_stem",[foot,foot+f*(stalk*.35)+Y*(dy*.62),end],
                   [r*.33,r*.21,r*.10],shade(rng),sides=8)
            span=rng.uniform(.90,1.43)*scale
            rise=rng.uniform(.52,1.65)*scale
            dip=rng.uniform(.48,1.12)*scale
            if i==0:rise=.49*scale;dip=1.05*scale
            width=rng.uniform(.42,.66)*scale
            # Blade edges turn down independently of the central rib; one half twists into the wind.
            sweep=rng.uniform(-.24,.24); twist=rng.uniform(-.75,.75); phase=rng.uniform(0,TAU)
            f=direction(a);side=direction(a+math.pi/2)
            def banana_lamina(s,t):
                center=end+f*span*t+Y*(rise*t-dip*t*t)+side*(sweep*span*t*t)
                wing=width*s
                sag=abs(wing)*(.20+.88*t)+.085*math.sin(t*TAU*2+phase)*s
                return center + direction(a+math.pi/2+twist*t)*wing + Y*(wing*twist*t-sag)
            p.sheet("banana_blade",banana_lamina,shade(rng),across=7,along=15,mirror=i%2==0)
        broad_sheet(p,"banana_blade",stem(.98),n+1,.22*scale,1.06*scale,.14*scale,.13*scale,shade(rng,1.05),rng)
    return p


def palm_leaflet(plant, root, side, tangent, length, width, sag, roll, mat, tint):
    """A pinnately attached blade bends toward gravity and folds around its own midrib."""
    vertices=[];uv=[];triangles=[]
    transverse=unit(np.cross(Y,side+.52*tangent))
    for j,t in enumerate((0.,.29,.62,1.)):
        bow=length*(.30*math.sin(math.pi*t)-sag*t*t)
        axis=root + side*length*(.78*t-.15*t*t) + tangent*length*(.36*t+.26*t*t) + Y*bow
        # Leaflets have a V section at the root, then rotate and soften toward their tip.
        width_axis=unit(transverse+Y*(roll*(.32+t)))
        for k,s in enumerate((-.5,0.,.5)):
            point=axis+width_axis*width*s+Y*(1.-abs(2*s))*width*(.20+.15*(1-t))
            vertices.append(point)
            uv.append((s+.5,1-t))
        if j>0:
            for k in range(2):
                q=(j-1)*3+k;triangles.extend([(q,q+1,q+4),(q,q+4,q+3)])
    plant.surface(mat,vertices,uv,triangles,tint)


def palm_foot(plant, trunk, radius, height):
    # Each root ridge grows out of the bole itself. Its angular path curls into
    # a small fan at soil level; there are no separately intersecting root rods.
    rng=random.Random(30944)
    fibres=[]
    for i in range(16):
        fan=TAU*i/16+rng.uniform(-.09,.09)
        swing=rng.uniform(-.16,.16)
        count=rng.randrange(3,7)
        for j in range(count):
            lane=(j-(count-1)/2)*rng.uniform(.037,.054)
            fibres.append((fan,lane,swing,rng.uniform(.11,.24),rng.uniform(.017,.036),
                           rng.uniform(.018,.044),rng.uniform(0,TAU)))
    fan,lane,swing,birth,breadth,relief,phase=np.array(fibres).T
    samples=np.r_[[-.52,-.31,-.17,-.093,-.048,-.014,.018,.049,.081,.116,.155,.199,.247,.30,.36],
                  np.linspace(0,height,89)[7:]]
    ps=[];uv=[];faces=[];colors=[]
    previous=0;previous_sides=0
    for y in samples:
        t=y/height
        # Dense rings stop above the initiation zone, where the stem is smooth.
        sides=208 if -.32<y<.31 else 26
        a=-np.linspace(0,TAU,sides+1)
        c=trunk(t) if y>=0 else np.array([.066*t,y,-.02*t])
        r=(radius(t)+.079*math.exp(-y*5.9) if y>=0 else
           np.interp(y,[-.52,-.31,-.17,-.093,0],[.14,.26,.295,.32,.373]))
        zone=max(0.,1-abs(y+.015)/.59)**1.15
        r=r+zone*(.028*np.sin(3*a+.7)+.018*np.cos(5*a-y*1.4)+.012*np.cos(9*a+.3))
        journey=np.clip((birth-y)/.34,0,1.85)
        emerge=np.clip((birth-y)/.095,0,1)
        emerge=emerge**2*(3-2*emerge)
        retreat=np.clip((y+.48)/.27,0,1)
        path=fan+lane*(.36+1.80*journey)+swing*journey+(.032*np.sin(5*journey+phase))*journey
        delta=(a[:,None]-path+np.pi)%TAU-np.pi
        bead=np.exp(-.5*(delta/(breadth*(.84+.30*journey)))**2)*emerge*retreat
        # Adjacent fibres keep their own shallow furrows while the common root
        # pad swells out asymmetrically around the largest groups.
        crests=bead @ (relief*(.58+.87*journey))
        broad=(np.exp(-.5*(delta/.103)**2)*emerge) @ (relief*.12*journey*retreat)
        radial=r+crests+broad
        start=len(ps)
        ps.extend(c+np.column_stack((radial*np.cos(a),np.zeros(len(a)),radial*np.sin(a))))
        # Redirect the bottom of the photo tile between growth scars. This
        # leaves actual longitudinal bark fibres in the damp root band.
        base_v=6.7*(1-.236/height)
        v=6.7*(1-t) if y>.236 else base_v+.23*(.236-y)
        uv.extend(np.column_stack((-a/TAU,np.full_like(a,v))))
        damp=np.clip((.235-y+.024*np.sin(4*a+.4)+.014*np.cos(7*a))/.21,0,1)
        strands=np.clip(crests/.059,0,1)
        dry=np.array([.83,.85,.81])
        soil=np.array([.61,.49,.35])+strands[:,None]*np.array([.11,.095,.07])
        colors.extend((1-damp[:,None])*dry+damp[:,None]*soil)
        if previous_sides:
            # Stitch unlike ring resolutions without cracks at the shoulder.
            i=j=0
            while i<previous_sides or j<sides:
                if j==sides or (i<previous_sides and (i+1)*sides<=(j+1)*previous_sides):
                    faces.append((previous+i,previous+i+1,start+j))
                    i+=1
                else:
                    faces.append((previous+i,start+j+1,start+j))
                    j+=1
        previous=start;previous_sides=sides
    plant.surface("coconut_bark",ps,uv,faces,(1,1,1))
    plant.data["coconut_bark"][3][-len(colors):]=colors


def coconut():
    rng=random.Random(88613);p=Plant("coconut_palm")
    h=5.00
    def trunk(t): return np.array([.93*t-0.38*math.sin(TAU*.83*t),h*t,-.32*t+.13*math.sin(math.pi*t)])
    radius=lambda t:.154-.048*t+.14*math.exp(-t*17)+.0029*math.sin(TAU*(t*30+.20*math.sin(8*t)))
    palm_foot(p,trunk,radius,h)
    crown=trunk(1)
    for i in range(17):
        a=i*2.399963+rng.uniform(-.20,.20)
        dry=i==2
        if i<6:
            spread=rng.uniform(2.13,2.66);arch=rng.uniform(.67,1.13);tip=rng.uniform(-1.44,-.49)
        elif i<12:
            spread=rng.uniform(1.94,2.63);arch=rng.uniform(.86,1.34);tip=rng.uniform(-.38,.46)
        else:
            spread=rng.uniform(.96,1.84);arch=rng.uniform(.40,.74);tip=rng.uniform(.78,1.74)
        if dry:spread,arch,tip=1.35,.24,-1.81
        f=direction(a);side=direction(a+math.pi/2)
        start=crown+f*.058+Y*(-.18+i*.019);bend=rng.uniform(-.34,.34)
        def rachis(t):
            return start+f*spread*(t+.085*math.sin(math.pi*t))+side*bend*math.sin(.5*math.pi*t)**2+Y*(arch*math.sin(math.pi*t)+tip*t)
        rt=np.linspace(0,1,14)
        p.tube("palm_fruit",[rachis(t) for t in rt],[.047*(1-.93*t)**.88 for t in rt],
               (.60,.50,.36) if dry else (.64,.75,.53),sides=6)
        leafmat="dry_pinna" if dry else "palm_pinna"
        pair_count=rng.randint(29,36)
        for k in range(pair_count):
            for sign in (-1,1):
                if dry and rng.random()<.36:continue
                t=.092+.89*(k+rng.uniform(-.20,.20)+(sign==1)*.26)/pair_count
                tangent=unit(rachis(t+.001)-rachis(t-.001))
                blade_len=(.25+.53*math.sin(math.pi*t)**.75)*(1.-.55*t**3)*rng.uniform(.87,1.09)
                if i>=12:blade_len*=.70
                if dry:blade_len*=rng.uniform(.47,.91)
                leaf_dir=unit(side*sign + f*rng.uniform(-.10,.31) + Y*rng.uniform(-.17,.12))
                tint=shade(rng,.74+rng.uniform(-.07,.12) if i<6 else .98)
                palm_leaflet(p,rachis(t),leaf_dir,tangent,blade_len,rng.uniform(.037,.056)*(1-.36*t),
                             rng.uniform(.48,.91) if i<12 else rng.uniform(.28,.53),rng.uniform(-.78,.78),
                             leafmat,tint)
    for i in range(6):
        a=i*2.399963;r=rng.uniform(.12,.16);center=crown+direction(a)*rng.uniform(.13,.22)-Y*rng.uniform(.12,.30)
        ts=np.linspace(-math.pi/2,math.pi/2,11)
        p.tube("palm_fruit",[center+Y*(r*1.27*math.sin(t)) for t in ts],
               [max(.004,r*math.cos(t)) for t in ts],shade(rng),sides=12)
    return p


def culm_sheath(plant, center, stem_radius, base_y, tall, bearing, tint, peel):
    # A clasping sheet with a ragged shoulder and a narrow curling blade.
    # Sample the real culm profile at each vertex so the sheath follows its nodes.
    angles=np.linspace(-2.25,2.35,15);ps=[];uv=[];faces=[]
    for i,h in enumerate((0.,.21,.51,.74,.89,1.)):
        for j,delta in enumerate(angles):
            tip=max(0.,1-abs(delta)/2.4)**2.1
            profile=.28+.65*tip+.046*math.sin(delta*5.8+bearing)
            y=base_y+h*tall*profile
            twist=.24*h+.14*math.sin(delta+.3)*h*h
            angle=bearing+delta+twist
            lip=(.009+.030*tip)*peel*h**3+.003*(.5+.5*math.cos(delta*8+h))
            r=stem_radius(y)+.0015+lip
            ps.append(center(y)+direction(angle)*r)
            uv.append((.14+.72*j/(len(angles)-1),.11+.78*h*profile))
            if i and j:
                k=i*len(angles)+j
                faces.extend([(k-len(angles)-1,k-1,k),(k-len(angles)-1,k,k-len(angles))])
    plant.surface("bamboo_sheath",ps,uv,faces,tint)


def bamboo_foot(plant, base, radius, bearing, center, stem_radius, culm_number, rng):
    out=direction(bearing);side=direction(bearing+math.pi/2)
    # Ragged sheath remnants occur at different nodes. Some old culms retain
    # a papery collar higher up, while the adjacent green culm is almost bare.
    culm_sheath(plant,center,stem_radius,-.032,rng.uniform(.16,.33),bearing+rng.uniform(-1.3,1.3),
                np.array([.92,.80,.63])*rng.uniform(.72,.94),.48)
    if culm_number in (0,2,3,6):
        culm_sheath(plant,center,stem_radius,rng.uniform(.07,.16),rng.uniform(.15,.32),bearing+2.48,
                    (.96,.88,.72),1.)
    bend=rng.uniform(-.10,.10);reach=rng.uniform(.29,.45);depth=rng.uniform(.56,.74)
    nodes=np.array([0.,.10,.19,.22,.26,.43,.47,.51,.69,.73,.78,1.])
    paths=[base+out*(u*reach)+side*(bend*math.sin(u*math.pi*.92))+
           Y*(-.024+.112*math.sin(u*math.pi*.93)-depth*u**3.8) for u in nodes]
    radii=radius*(1-.77*nodes)*np.array([1.01,1.08,1.04,1.22,1.02,1.,1.21,.98,.90,1.13,.91,.76])
    plant.tube("bamboo_rhizome",paths,radii,(.86,.78,.64),sides=9,repeat=.7)
    for j in range(7):
        angle=bearing+rng.uniform(-2.7,2.7);run=direction(angle)
        root=base+run*radius*.77+Y*rng.uniform(.025,.095)
        length=rng.uniform(.09,.24);r=rng.uniform(.004,.009);drop=rng.uniform(.14,.27)
        ts=np.array([0.,.23,.52,.83,1.])
        paths=[root+run*(length*t)+direction(angle+1.57)*(.019*math.sin(t*4+j))-
               Y*(.027*t+drop*t*t) for t in ts]
        plant.tube("bamboo_rhizome",paths,r*(1-.79*ts),(.83,.76,.66),sides=5,repeat=.6)


def bamboo():
    rng=random.Random(39676);p=Plant("bamboo_clump")
    roots_rng=random.Random(80285)
    for i in range(8):
        a=i*2.399963+rng.uniform(-.15,.15);f=direction(a)
        root=f*rng.uniform(.1,.32);h=rng.uniform(4.45,5.52);sway=rng.uniform(.39,1.06)
        rad=rng.uniform(.032,.054);joints=rng.randint(14,18)
        slender=direction(a+1.57)*rng.uniform(-.20,.20)
        def stalk(t):return root+Y*(h*t-.16*t**5)+f*(sway*(.10*t+.90*t**2.4))+slender*math.sin(t*math.pi)
        tt=[-.72/h,-.36/h,-.17/h,-.077/h,-.019/h,.025/h,.055/h,.075/h,.096/h,.14/h]
        rr=[rad*.22,rad*.84,rad*1.20,rad*1.52,rad*1.66,rad*1.42,rad*1.31,rad*1.44,rad*1.22,rad*1.08]
        for j in range(1,joints+1):
            t=j/joints;r=rad*(1-.77*t)
            tt.extend([t-.010,t-.005,t]);rr.extend([r,1.23*r,r])
        culm_tint=np.array(shade(rng)) * np.array([.70,.82,.58] if i%3 else [.88,.84,.57])
        p.tube("bamboo_stem",[stalk(t) if t>=0 else root+Y*h*t for t in tt],rr,culm_tint,sides=8,repeat=2)
        def axis(y):return stalk(y/h) if y>=0 else root+Y*y
        def stalk_radius(y):return np.interp(y/h,tt,rr)
        bamboo_foot(p,root,rad,a,axis,stalk_radius,i,roots_rng)
        if i in (1,4,6):
            # New spears form beyond the mature culms, bearing dry clasping
            # sheaths that peel back as the green shoot emerges.
            shoot_dir=direction(a+roots_rng.uniform(-.33,.33));shoot=root+shoot_dir*roots_rng.uniform(.16,.37)
            sh=roots_rng.uniform(.22,.46); r=roots_rng.uniform(.035,.053)
            heights=np.array([-.63/sh,-.16/sh,-.06,0,.16,.43,.66,.87,1.])
            def shoot_axis(y):return shoot+Y*y+shoot_dir*max(y/sh,0)**1.3*.061
            shoot_radii=r*np.array([.23,.95,1.16,1.21,1.15,.90,.63,.30,.03])
            def shoot_radius(y):return np.interp(y/sh,heights,shoot_radii)
            ps=[shoot_axis(t*sh) for t in heights]
            p.tube("bamboo_stem",ps,shoot_radii,
                   [.72,.80,.56],sides=8,repeat=.51)
            for layer in range(3):
                t=layer*.22
                culm_sheath(p,shoot_axis,shoot_radius,t*sh-.019,sh*(.77-.08*layer),
                            a+2.4*layer,(.81+.07*layer,.67+.05*layer,.51),.58)
        for j in range(8):
            t=.37+.084*j+rng.uniform(-.020,.020)
            b=a+rng.uniform(-1.24,1.24);along=direction(b);start=stalk(t)
            length=rng.uniform(.28,.70)*(1.15-.42*t)
            branch_end=start+along*length+Y*(length*rng.uniform(.24,.75))
            mid=start*.48+branch_end*.52-Y*.04
            p.tube("bamboo_stem",[start,mid,branch_end],[rad*.30,rad*.139,.003],shade(rng,.84),sides=5)
            for k in range(3):
                angle=b+[-.68,.52,.03][k]+rng.uniform(-.35,.35)
                pos=mid+(branch_end-mid)*(.25+.35*k)
                length2=rng.uniform(.44,.73)
                # Sleeves of lanceolate leaves change their hanging plane along every branchlet.
                tilt=rng.uniform(-.7,.7); skew=rng.uniform(-.18,.18)
                front=direction(angle);cross=direction(angle+math.pi*.5)
                width=length2*rng.uniform(.48,.74);rise=rng.uniform(.29,.83);fall=rng.uniform(.32,.93)
                def spray(s,u):
                    return (pos+front*(length2*u)+cross*(skew*u*u+width*s)+
                            Y*(rise*u-fall*u*u+tilt*width*s-.32*abs(s)*width))
                p.sheet("bamboo_spray",spray,np.array(shade(rng))*[.77,.85,.68],across=4,along=6,mirror=rng.random()<.5)
    return p


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    for name,build in [("grass_tuft",lambda:ground_plant("grass_tuft",4211)),
                       ("paddy_rice",lambda:ground_plant("paddy_rice",3591)),
                       ("riparian_sedge",lambda:ground_plant("riparian_sedge",6812)),
                       ("banana_clump",banana),("coconut_palm",coconut),("bamboo_clump",bamboo)]:
        plant=build()
        print(json.dumps(plant.export(OUT/(name+".glb"))),flush=True)
