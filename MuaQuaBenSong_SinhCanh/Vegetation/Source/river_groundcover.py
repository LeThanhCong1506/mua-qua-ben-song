"""Short riverside vegetation and stranded wood. Origin is the soil or water surface."""
from io import BytesIO
from pathlib import Path
import math
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'Source'))
from scene_glb import Scene

Y=np.array([0.,1.,0.])
TAU=math.tau


def unit(v):
    return v/max(1e-10,np.linalg.norm(v))


def radial(a):
    return np.array([math.cos(a),0.,math.sin(a)])


class Batch:
    def __init__(self):
        self.p=[];self.uv=[];self.c=[];self.f=[]

    def surface(self,p,uv,f,tint):
        self.f.extend(np.asarray(f)+len(self.p))
        self.p.extend(p);self.uv.extend(uv);self.c.extend([tint]*len(p))

    def stem(self,path,radii,tint,sides=6,uv_region=(.526,.715),cap=False,ellipticity=1.0):
        path=np.asarray(path);pts=[];uv=[];faces=[]
        tangent=unit(path[1]-path[0]);normal=unit(np.cross(tangent,Y if abs(tangent[1])<.8 else radial(.43)))
        start,length=uv_region[0],uv_region[1]-uv_region[0]
        for j,(c,r) in enumerate(zip(path,radii)):
            t=unit(path[min(j+1,len(path)-1)]-path[max(0,j-1)])
            normal=unit(normal-t*np.dot(normal,t)); other=np.cross(t,normal)
            for i in range(sides+1):
                a=TAU*i/sides
                pts.append(c+r*(math.cos(a)*normal+ellipticity*math.sin(a)*other))
                uv.append([start+length*i/sides,1-j/(len(path)-1)])
            if j:
                for i in range(sides):
                    k=(j-1)*(sides+1)+i;faces.extend([(k,k+1,k+sides+2),(k,k+sides+2,k+sides+1)])
        if cap:
            for j,sign in [(0,-1),(len(path)-1,1)]:
                k=len(pts);pts.append(path[j]);uv.append([.875,.50]);off=j*(sides+1)
                for i in range(sides):
                    faces.append((k,off+i+1,off+i) if sign<0 else (k,off+i,off+i+1))
                    # Separate UVs keep growth rings off the bark.
                ring=pts[off:off+sides+1];first=len(pts)
                pts.extend(ring);uv.extend([(.875+.106*math.cos(TAU*i/sides),.50+.45*math.sin(TAU*i/sides)) for i in range(sides+1)])
                for fi in range(len(faces)-sides,len(faces)):
                    faces[fi]=tuple(v if v==k else first+v-off for v in faces[fi])
        self.surface(pts,uv,faces,tint)

    def save(self,path,label,atlas,roughness):
        scene=Scene();buf=BytesIO();atlas.save(buf,'JPEG',quality=91,subsampling=0)
        tex=scene.texture(label+' albedo',buf.getvalue())
        mat=scene.insert('materials',{'name':label,'doubleSided':True,
             'pbrMetallicRoughness':{'baseColorTexture':{'index':tex},'roughnessFactor':roughness,'metallicFactor':0}})
        p=np.asarray(self.p);f=np.asarray(self.f);n=np.zeros_like(p)
        normals=np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])
        for i in range(3):np.add.at(n,f[:,i],normals)
        n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-10);n[np.linalg.norm(n,axis=1)<.8]=Y
        node=scene.geometry(label,p,n,f,mat,self.uv,source='Original botanical mesh and texture')
        prim=scene.d['meshes'][scene.d['nodes'][node]['mesh']]['primitives'][0]
        prim['attributes']['COLOR_0']=scene.accessor(self.c)
        scene.save(path)


def plant_atlas(low):
    h,w=512,768;y,x=np.mgrid[:h,:w];u=x/(w-1);v=y/(h-1)
    rng=np.random.default_rng(307);noise=rng.normal(size=(h,w));mottle=gaussian_filter(noise,10)*34
    leafx=(u/.49-.5)*2
    # Veins curve outward from the blade base. Secondary striae brighten slightly at the margins.
    vv=1-v
    vein=np.abs(leafx)*(.63+.44*vv)/(np.maximum(.09,vv)**.48)
    val=5*np.cos(35*vein)+2.9*np.cos(99*vein)+1.5*np.sin(212*vein)+mottle*3+noise*1.6
    val+=12*np.exp(-(leafx/.022)**2)-8*np.exp(-((np.abs(leafx)-.047)/.025)**2)
    base=np.array([98,124,60]) if low else np.array([94,139,73])
    col=base+val[:,:,None]*[.79,.98,.65]+(vv-.5)[:,:,None]*[11,14,4]
    stalk=(u>.503)&(u<.744);vst=5*np.cos(125*u)+4.5*np.sin(292*u+1.4*vv)+noise+mottle
    col[stalk]=(np.array([132,153,75])+vst[:,:,None])[stalk]
    flower=u>=.744;petal=(u-.747)/.253
    blue=np.array([172.,153.,209.])+np.cos(petal*39+vv*3)[:,:,None]*[8,6,13]
    gold=np.exp(-((petal-.50)/.14)**2-((vv-.69)/.15)**2)
    blue+=gold[:,:,None]*[60,41,-101]
    col[flower]=blue[flower]
    return Image.fromarray(np.uint8(np.clip(col,0,255)))


def lamina(g,root,forward,side,rise,length,width,tint,hyacinth):
    points=[];uv=[];faces=[];rows=9 if hyacinth else 4
    columns=(-1.,-.43,0.,.43,1.) if hyacinth else (-1.,0.,1.)
    for j in range(rows):
        t=j/(rows-1)
        contour=max(.014,math.sin(math.pi*t))**(.65 if hyacinth else .91)
        w=width*contour*(.71+.45*t if hyacinth else 1.)
        center=root+forward*length*t+Y*(rise*t+width*.20*math.sin(math.pi*t))
        for i,s in enumerate(columns):
            cup=width*((.23 if hyacinth else -.13)*s*s-.07*abs(s))*contour
            points.append(center+side*s*w+Y*cup-forward*(.11 if hyacinth else .04)*width*s*s*contour)
            uv.append((.007+.474*(s*.5+.5),.99-.98*t))
            if i and j:
                stride=len(columns);k=(j-1)*stride+i-1
                faces.extend([(k,k+stride,k+1),(k+1,k+stride,k+stride+1)])
    g.surface(points,uv,faces,tint)


def floating(path):
    g=Batch();rng=np.random.default_rng(4192)
    centers=[(0.,0.),(.21,.07),(-.22,.025),(.07,-.21),(-.13,-.16),(-.015,.215)]
    for n,(x,z) in enumerate(centers):
        root=np.array([x,-.008,z]);size=rng.uniform(.78,1.13)
        for i in range(6 if n%2 else 7):
            a=i*2.40+n*.66+rng.uniform(-.21,.21);f=radial(a);s=radial(a+math.pi/2)
            span=rng.uniform(.072,.128)*size;rise=rng.uniform(.056,.093)*size
            end=root+f*span+Y*rise
            points=[root,root+f*span*.27+Y*rise*.32,root+f*span*.53+Y*rise*.59,
                    root+f*span*.77+Y*rise*.78,end]
            belly=rng.uniform(.016,.023)*size
            g.stem(points,[.004,belly*.70,belly,belly*.83,.004],(.61,.71,.50),sides=8,ellipticity=.91)
            tip=radial(a+rng.uniform(-.14,.14));w=rng.uniform(.039,.057)*size
            lamina(g,end,tip,s,rng.uniform(.035,.082)*size,rng.uniform(.075,.116)*size,w,
                   (rng.uniform(.66,.90),rng.uniform(.66,.89),rng.uniform(.64,.91)),True)
        # Plumose root tassels sit below the floating petioles. Adjacent rosettes share stolons.
        for i in range(5):
            f=radial(i*2.4+n);end=root+f*.022-Y*rng.uniform(.033,.065)
            g.stem([root,root+f*.017-Y*.022,end],[.0023,.0014,.00045],(.32,.23,.23),sides=3)
        if n:
            parent=np.array([0.,-.010,0.])
            g.stem([parent,(parent+root)*.5-Y*.009,root],[.005,.004,.004],(.70,.78,.49),sides=4)
    # A single flowering spike among six green rosettes.
    foot=np.array([.045,.011,-.18]);top=foot+np.array([.025,.23,.018])
    g.stem([foot,foot+Y*.09,top],[.006,.004,.002],(.67,.80,.57),sides=6)
    for j in range(4):
        c=top+Y*(-.053+j*.015)+radial(j*2.40)*.008;along=radial(j*2.4+.4)
        axis=unit(along+Y*.58);side=unit(np.cross(axis,Y));up=unit(np.cross(side,axis))
        for k in range(6):
            a=k*TAU/6;ray=math.cos(a)*up+math.sin(a)*side;edge=unit(np.cross(axis,ray))
            length=.016*(1.13 if k==0 else 1.)
            p=[c,c+ray*length*.52+edge*.006+axis*.003,c+ray*length*.64+axis*.005,
               c+ray*length*.52-edge*.006+axis*.003,c+ray*length+axis*.006]
            u=.86 if k==0 else .775
            g.surface(p,[(u,1),(u-.021,.48),(u,.38),(u+.025,.48),(u,.035)],[(0,1,2),(0,2,3),(1,4,2),(2,4,3)],(.98,.94,1.))
    g.save(path,'Lục bình · cuống phao, lá gân và ngồng hoa',plant_atlas(False),.47)


def creeping(path):
    rng=np.random.default_rng(508);g=Batch()
    for i in range(7):
        angle=i*2.4+rng.uniform(-.32,.32);f=radial(angle);side=radial(angle+math.pi/2)
        root=radial(rng.uniform(0,TAU))*rng.uniform(.009,.085);root[1]=.003
        run=[]
        for j in range(rng.integers(5,9)):
            base=root+f*(j*.059)+side*.032*math.sin(j*.83+angle)+Y*(.005+abs(math.sin(j*1.9))*.007)
            run.append(base)
            for k in (-1,1):
                direction=unit(f*rng.uniform(.20,.65)+side*k*rng.uniform(.60,1.))
                petiole=base+direction*rng.uniform(.009,.019)+Y*.009
                g.stem([base,petiole],[.0020,.0015],(.65,.67,.47),sides=3)
                tint=(rng.uniform(.75,.94),rng.uniform(.66,.92),rng.uniform(.47,.81))
                lamina(g,petiole,direction,unit(np.cross(Y,direction)),rng.uniform(.022,.075),
                       rng.uniform(.052,.091),rng.uniform(.007,.015),tint,False)
        g.stem(run,np.linspace(.0033,.0014,len(run)),(.77,.58,.40),sides=4)
    g.save(path,'Cỏ bò ven đất · thân bò và phiến lá gấp',plant_atlas(True),.76)


def drift_atlas():
    h,w=768,512;y,x=np.mgrid[:h,:w];u=x/(w-1);v=y/(h-1);rng=np.random.default_rng(15734)
    grain=rng.normal(size=(h,w));broad=gaussian_filter(grain,(20,4))*36
    warp=u+.004*np.sin(TAU*(2*v+u))+.012*np.cos(TAU*(v+.27*u))
    narrow=gaussian_filter(grain,(8,.65))*5.3
    fiber=4*np.sin(276*warp+4*np.sin(28*warp)) + 3*np.cos(1123*warp)+4*grain+14*narrow
    split=np.maximum(0,np.cos(165*warp+.38*np.cos(11*v)))**9
    shade=fiber+12*broad-11*split
    col=np.array([120,105,79])+shade[:,:,None]*[.96,.90,.83]
    r=np.sqrt(((u-.875)/.115)**2+((v-.5)/.48)**2)
    rings=4*np.cos(r*97+1.25*np.sin(v*12))+7*np.sin(r*37+np.cos(u*37))+2*grain
    face=np.array([155,133,99])+rings[:,:,None]*[1.,.90,.66]
    col[u>.745]=face[u>.745];return Image.fromarray(np.uint8(np.clip(col,0,255)))


def litter(path):
    g=Batch();axes=np.array([[0.,.052,0.],[.105,.073,.043],[.21,.073,.11],
          [.376,.054,.158],[.47,.058,.19],[.64,.082,.18],[.78,.083,.212],[.91,.065,.257],[.99,.072,.27]])
    radii=[.053,.049,.049,.042,.039,.032,.024,.018,.011]
    from scipy.interpolate import PchipInterpolator
    distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(axes,axis=0),axis=1))]
    along=np.linspace(0,distance[-1],27)
    g.stem(PchipInterpolator(distance,axes,axis=0)(along),PchipInterpolator(distance,radii)(along),
           (.84,.83,.81),sides=13,uv_region=(.012,.73),cap=True,ellipticity=.86)
    arms=[(4,[[.055,.033,-.069],[.102,.065,-.142],[.15,.095,-.242]],[.028,.021,.014,.006]),
          (2,[[-.05,.040,.085],[-.079,.062,.13],[-.13,.052,.203]],[.023,.015,.010,.005]),
          (6,[[.026,.045,-.017],[.047,.063,-.024],[.06,.071,-.044]],[.019,.013,.010,.008])]
    for j,offset,sizes in arms:
        g.stem([axes[j]]+[axes[j]+v for v in offset],sizes,(.89,.86,.79),sides=7,uv_region=(.02,.71),cap=True,ellipticity=.89)
    # Long weather-opened splinters lift at the butt; a thin patch of sapwood follows the upper flank.
    for j in range(5):
        a=.3+j*1.25;offset=np.array([0,math.sin(a),math.cos(a)])
        pt=axes[0]+offset*.041
        g.stem([pt,pt+[-.014,0,-.001]+offset*.003,pt+[-.030-.012*j,.002,0]],
               [.008,.005,.0004],(.97,.93,.82),sides=3,uv_region=(.17,.41))
    g.save(path,'Gỗ dạt bờ · thớ dọc và mặt gãy',drift_atlas(),.86)
