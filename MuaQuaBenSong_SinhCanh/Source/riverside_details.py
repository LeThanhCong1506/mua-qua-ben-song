"""Author loose estuarine broadleaf, water hyacinth and washed-up branch modules."""
from pathlib import Path
from io import BytesIO
import math
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from scene_glb import Scene


class Mesh:
    def __init__(self):
        self.p=[];self.n=[];self.uv=[];self.faces=[]
    def push(self,points,uv,tri):
        p=np.array(points);n=np.zeros(p.shape);tri=np.array(tri)
        normals=np.cross(p[tri[:,1]]-p[tri[:,0]],p[tri[:,2]]-p[tri[:,0]])
        for i in range(3):np.add.at(n,tri[:,i],normals)
        n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-8)
        self.faces.extend(tri+len(self.p));self.p.extend(p);self.n.extend(n);self.uv.extend(uv)
    def tube(self,points,radii,sides=8):
        p=np.array(points);vs=[];uv=[];tri=[]
        for j,(point,r) in enumerate(zip(p,radii)):
            axis=p[min(j+1,len(p)-1)]-p[max(j-1,0)];axis/=np.linalg.norm(axis)
            ref=np.array([1.,0.,.23]) if abs(axis[0])<.84 else np.array([0.,0.,1.])
            left=np.cross(axis,ref);left/=np.linalg.norm(left);right=np.cross(axis,left)
            for i,t in enumerate(np.linspace(0,2*np.pi,sides+1)):
                vs.append(point+r*(np.cos(t)*left+np.sin(t)*right));uv.append([i/sides,j*.48])
                a=j*(sides+1)+i
                if j and i:tri.extend([(a-sides-2,a-sides-1,a),(a-sides-2,a,a-1)])
        self.push(vs,uv,tri)
    def save(self,scene,name,mat):
        if self.p:scene.geometry(name,self.p,self.n,self.faces,mat,self.uv,source='Original botanical mesh and texture · Mưa Qua Bến Sông')


def pixels(im,fmt):
    buf=BytesIO();im.save(buf,format=fmt);return buf.getvalue()


def foliage_card():
    source=Path(__file__).resolve().parents[1]/"References"/"ban_choi_la.png"
    with Image.open(source) as raw:
        im=raw.convert("RGBA")
    alpha=np.array(im.getchannel("A"))
    ys,xs=np.where(alpha>96)
    im=im.crop((max(0,xs.min()-3),max(0,ys.min()-3),min(im.width,xs.max()+4),min(im.height,ys.max()+4)))
    im.thumbnail((720,720),Image.Resampling.LANCZOS)
    pixels=np.asarray(im).copy()
    from scipy.ndimage import distance_transform_edt
    outside=pixels[:,:,3]<75
    _,near=distance_transform_edt(outside,return_indices=True)
    pixels[:,:,:3][outside]=pixels[:,:,:3][near[0][outside],near[1][outside]]
    pixels[:,:,3]=np.clip((pixels[:,:,3].astype(float)-19)*1.20,0,255).astype("u1")
    return Image.fromarray(pixels)



def woody_material(scene):
    rng=np.random.default_rng(741)
    z,x=np.mgrid[0:512,0:256];a=x/256*2*np.pi;b=z/512*2*np.pi
    knots=np.sin(a*21+.67*np.sin(b*2.0+a*3))+.44*np.sin(a*43+b*2)+.22*np.sin(a*94+2.3*np.sin(b))
    detail=.44*np.sin(a*6.+.83*np.sin(b))+rng.normal(0,.31,x.shape)
    shade=knots*.55+detail
    col=np.uint8(np.clip(np.array([84,77,62])[None,None,:]+shade[:,:,None]*np.array([11,11,10])[None,None,:],0,255))
    tex=scene.texture('Weathered estuarine bark',pixels(Image.fromarray(col),'JPEG'))
    return scene.insert('materials',{'name':'Bark · tide and weather','pbrMetallicRoughness':{'metallicFactor':0,'roughnessFactor':.84,'baseColorTexture':{'index':tex}}})


def broadleaf(path):
    s=Scene();bark=woody_material(s);skin=s.texture('Broadleaf branch spray',pixels(foliage_card(),'PNG'),'image/png')
    leaf=s.insert('materials',{'name':'Bần · twigs and broad foliage','alphaMode':'MASK','alphaCutoff':.36,'doubleSided':True,
        'pbrMetallicRoughness':{'baseColorTexture':{'index':skin},'roughnessFactor':.68,'metallicFactor':0}})
    wood=Mesh();sprays=Mesh();rng=np.random.default_rng(7182)
    base=np.array([0.,-.025,0.]);fork=np.array([.11,1.30,-.08])
    leader=np.array([-.23,2.30,.16]); upper=np.array([-.46,3.06,.29])
    wood.tube([base,base+[.08,.23,.03],fork,leader,upper],[.37,.26,.196,.136,.051],14)
    for i in range(8):
        a=i*.792+rng.normal(0,.18);u=np.array([np.cos(a),0,np.sin(a)]);rr=rng.uniform(.62,1.22)
        wood.tube([base+[0,.28,0],base+u*.34+[0,.10,0],base+u*rr],[.16,.11,.011],6)
    for j in range(9):
        a=j*2.395+rng.uniform(-.32,.32);u=np.array([np.cos(a),0,np.sin(a)])
        # Branch collars leave the crooked bole at different elevations and angles.
        collar=fork*(1-(j%4)*.21)+leader*((j%4)*.21)
        if j in (3,7):collar=.55*leader+.45*upper
        lateral=rng.uniform(.84,1.92);mid=collar+u*rng.uniform(.30,.65)+[0,rng.uniform(.35,.81),0]
        shoulder=mid+u*rng.uniform(.18,.54)+np.array([.15*math.sin(a),rng.uniform(.15,.42),.10*math.cos(a)])
        top=shoulder+u*lateral+[0,rng.uniform(.42,1.01),0]
        wood.tube([collar,mid,shoulder,top],[rng.uniform(.074,.12),.060,.045,.019],10)
        for k in range(4):
            a2=a+rng.uniform(-1.2,1.16);u2=np.array([np.cos(a2),0,np.sin(a2)])
            origin=mid*(1-k*.23)+top*(k*.23)
            kn=origin+u2*rng.uniform(.46,1.26)+[0,rng.uniform(.35,1.1),0]
            end=kn+u2*rng.uniform(.46,1.1)+[0,rng.uniform(.12,.69),0]
            wood.tube([origin,kn,end],[.047,.031,.012],6)
            for k2 in range(13):
                theta=a2+rng.uniform(-1.9,1.9);u3=np.array([np.cos(theta),0,np.sin(theta)])
                t=rng.uniform(.12,1.);twig=kn*(1-t)+end*t;p=twig+u3*rng.uniform(.04,.32)
                direction=u3*rng.uniform(.40,.80)+np.array([0,rng.uniform(-.21,.63),0])
                wood.tube([twig,p,p+direction*.27],[.010,.007,.002],4)
                lateral=np.cross(direction,[0,1,0]);lateral/=max(.001,np.linalg.norm(lateral))
                lateral*=rng.uniform(.23,.40);lateral[1]=rng.uniform(-.36,.36)
                direction[1]+=rng.uniform(-.24,.24)
                across=np.cross(direction,lateral);across/=max(.001,np.linalg.norm(across))
                bend=rng.uniform(-.105,.105)
                points=[];uv=[];faces=[]
                for jj in range(4):
                    v=jj/3;center=p+direction*v+across*bend*math.sin(math.pi*v)
                    for ii in range(3):
                        h=ii*.5; cor=lateral*((h-.39)*2)+across*(.04*abs(h-.5)*v)
                        points.append(center+cor);uv.append([h,1-v])
                    if jj:
                        for ii in range(2):
                            q=(jj-1)*3+ii;faces.extend([(q,q+3,q+1),(q+1,q+3,q+4)])
                sprays.push(points,uv,faces)
    wood.save(s,'Forked woody trunk, branches and tidal roots',bark);sprays.save(s,'Fine broadleaf sprays',leaf);s.save(path)


def ensure_modules(root):
    import sys
    veg=root/'Vegetation';veg.mkdir(exist_ok=True)
    sys.path.insert(0,str(veg/'Source'))
    from river_groundcover import floating, creeping, litter
    plant_source=veg/'Source'/'river_groundcover.py'
    for name,func in [('ban_chua',broadleaf),('luc_binh',floating),('go_dat_bo',litter),('co_bo_thap',creeping)]:
        p=veg/(name+'.glb')
        source=Path(__file__) if name=='ban_chua' else plant_source
        if not p.exists() or p.stat().st_mtime<source.stat().st_mtime:func(p)
