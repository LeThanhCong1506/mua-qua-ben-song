"""Author metric waterfront GLBs in place, retaining their agreed names, anchors and clips.

The original small household meshes come from the first local art kit. The wooden
objects use the project's existing Poly Haven wood scan. No network access required.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
from io import BytesIO
import json
import math
from pathlib import Path
import shutil
import struct
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation
from scene_glb import Scene

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'Models'/'Props'
ORIG=ROOT.parent/'MuaQuaBenSong_ArtPreview'/'Environment'/'Models'
QA=ROOT.parent/'.mqbs-render-qa'/'waterfront'
TAU=2*np.pi
LANES=np.array([[.018,.115],[.149,.228],[.26,.351],[.392,.45],[.491,.55],[.608,.673],[.711,.781],[.824,.886],[.923,.971]])
VERSION='river-craft-2'


def unit(x):
    x=np.asarray(x,'f8');return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def jpg(im,quality=92):
    b=BytesIO();Image.fromarray(np.uint8(im)).save(b,'JPEG',quality=quality,subsampling=0);return b.getvalue()


@lru_cache(None)
def wood_pixels():
    folder=ROOT/'Textures'/'Wood';size=(1152,1152)
    col=np.asarray(Image.open(folder/'albedo.jpg').convert('RGB').resize(size,Image.Resampling.LANCZOS),dtype='f4')
    norm=np.asarray(Image.open(folder/'normal.jpg').convert('RGB').resize(size,Image.Resampling.LANCZOS))
    r=np.asarray(Image.open(folder/'roughness.jpg').convert('L').resize(size,Image.Resampling.LANCZOS),dtype='f4')
    # Desaturate high-chroma soil/oxide stains slightly in the old rain-worn timber.
    lum=col@np.float32([.30,.55,.15]);col=.86*col+.14*lum[:,:,None]
    orm=np.zeros((*r.shape,3),'u1');orm[:,:,0]=255;orm[:,:,1]=np.uint8(np.clip(61+.66*r,56,230))
    return jpg(col),jpg(norm,94),jpg(orm,89)


def patina(key):
    rng=np.random.default_rng(991);v,u=np.mgrid[0:256,0:384]/np.array([256,384])[:,None,None]
    raw=rng.normal(size=u.shape);large=gaussian_filter(raw,13,mode='wrap');large/=max(.001,large.std())
    fine=gaussian_filter(raw,1.2,mode='wrap');fine/=fine.std()
    if key=='rope':
        rib=np.cos(TAU*(u*8+v*10+.064*np.sin(v*TAU*2)))+.32*np.cos(TAU*(u*27+v*32))
        al=np.array([134,108,70])+(rib*9+fine*4+large*7)[:,:,None];relief=.22*rib+.025*fine
    elif key=='clay':
        glaze=np.clip(.55*large+.30*np.cos(v*TAU*14+.55*np.sin(u*TAU*4)),0,1)
        al=np.array([84,57,36])+glaze[:,:,None]*[38,28,16]+fine[:,:,None]*3;relief=.065*glaze+.035*fine
    elif key=='brass':
        verd=np.clip((large-1.03)*.58+.07*fine,0,1)
        al=np.array([121,96,55])+large[:,:,None]*[7,5,3]+verd[:,:,None]*[-48,-26,2]+fine[:,:,None]*2;relief=.034*fine
    elif key=='bark':
        channels=np.cos(TAU*(v*16+.34*np.sin(TAU*(u+v*2))+.14*np.sin(TAU*(3*u-v))))
        seam=np.clip((channels-.48)*1.85,0,1);plates=np.cos(TAU*(v*4+.29*np.sin(TAU*u)))
        al=np.array([95,87,70])+large[:,:,None]*[10,10,8]+fine[:,:,None]*3.3+plates[:,:,None]*5.1-seam[:,:,None]*[29,26,21]
        relief=.074*fine+.24*plates-.72*seam
    else:
        al=np.array([67,60,49])+large[:,:,None]*[14,10,7]+fine[:,:,None]*[5,4,3];relief=.044*fine
    dz,dx=np.gradient(relief);n=unit(np.stack((-dx,-dz,np.ones_like(dx)),axis=-1))
    return jpg(np.clip(al,0,254)),jpg((n*.5+.5)*255)


def material(scene,name,key,scale=(1,1,1),rough=1.,metal=0.):
    cache=getattr(scene,'_prop_textures',None)
    if cache is None:cache=scene._prop_textures={}
    if key not in cache:
        ims=wood_pixels() if key=='wood' else patina(key)
        cache[key]=[scene.texture(key+' · '+channel,data) for channel,data in zip(['albedo','normal','roughness'],ims)]
    ids=cache[key];desc={'name':name,'doubleSided':True,'pbrMetallicRoughness':{'baseColorTexture':{'index':ids[0]},'baseColorFactor':[*scale,1.],'roughnessFactor':rough,'metallicFactor':metal},
        'normalTexture':{'index':ids[1],'scale':.48 if key=='wood' else .66}}
    if len(ids)>2:desc['pbrMetallicRoughness']['metallicRoughnessTexture']={'index':ids[2]}
    return scene.insert('materials',desc)


class Geo:
    def __init__(self):self.p=[];self.uv=[];self.t=[];self.color=[]
    def patch(self,p,uv,idx,hint=None):
        p=np.asarray(p);idx=np.asarray(idx,dtype=int)
        if hint is not None:
            fn=np.cross(p[idx[:,1]]-p[idx[:,0]],p[idx[:,2]]-p[idx[:,0]])
            if np.dot(fn.mean(0),hint)<0:idx=idx[:,[0,2,1]]
        self.t.extend(idx+len(self.p));self.p.extend(p);self.uv.extend(uv);self.color.extend([[1.,1.,1.]]*len(p))
    def rings(self,points,uv,closed=False,caps=False,hint=None):
        p=np.asarray(points);nr,ns=p.shape[:2];inds=[]
        for j in range(nr-1):
            for k in range(ns if closed else ns-1):
                n=(k+1)%ns;a=j*ns+k;b=j*ns+n;c=b+ns;d=a+ns
                inds.extend([(a,b,c),(a,c,d)])
        self.patch(p.reshape(-1,3),np.asarray(uv).reshape(-1,2),inds,hint)
        if caps and closed:
            for row,vec in [(p[0],p[0].mean(0)-p[1].mean(0)),(p[-1],p[-1].mean(0)-p[-2].mean(0))]:
                poly=np.vstack((row,row.mean(0)));a=np.linspace(0,TAU,ns,endpoint=False)
                self.patch(poly,np.vstack([np.column_stack((.50+.04*np.cos(a),.53+.038*np.sin(a))),[.5,.53]]),[(ns,i,(i+1)%ns) for i in range(ns)],vec)
    def tube(self,points,radius,sides=8,flat=1,lane=2):
        p=np.array(points,dtype=float);r=np.broadcast_to(radius,(len(p),));t,b,a=transport(p);angs=np.arange(sides)*TAU/sides
        rings=p[:,None,:]+r[:,None,None]*(np.cos(angs)[None,:,None]*a[:,None,:]+flat*np.sin(angs)[None,:,None]*b[:,None,:])
        d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];lo,hi=LANES[lane%len(LANES)]
        uv=np.stack(np.broadcast_arrays(d[:,None]/1.25+.1*lane,lo+(hi-lo)*(angs[None,:]/TAU)),axis=-1)
        self.rings(rings,uv,True,True)
    def board(self,center,long,across,length,width,thickness,lane,seed=0,damage=0.):
        # Closed sawn board with worn arrises, cupped upper face and an optional
        # truly notched broken end. Grain runs axially along the measured board.
        c=np.array(center);f=unit(long);u=unit(across-np.dot(across,f)*f);up=unit(np.cross(f,u))
        if up[1]<0:up*=-1
        rng=np.random.default_rng(seed+517);bevel=min(.006,thickness*.12,width*.073)
        cols=np.array([-.5,-.34,-.13,.045,.22,.39,.5]);rows=np.array([-.5,-.31,-.08,.17,.36,.50])
        lo,hi=LANES[lane%len(LANES)];ofs=.10*(lane%8)+rng.random()*.33
        end_jitter=rng.normal(0,min(.009,length*.011),len(cols))
        cut=np.array([.005,.118,.021,.158,.031,.073,.009])*damage
        def plank(t,k,top):
            fraction=max(0,2*t)**4;xx=t*length+fraction*(end_jitter[k]-cut[k])
            yy=(thickness*.5 if top else -thickness*.5)+( .003*np.cos(cols[k]*np.pi)+.0013*np.sin(3*t+seed) if top else 0.)
            return c+xx*f+cols[k]*width*u+yy*up
        top=np.array([[plank(t,k,True) for k in range(len(cols))] for t in rows])
        bottom=np.array([[plank(t,k,False) for k in range(len(cols))] for t in rows])
        uv=np.stack(np.broadcast_arrays(ofs+(rows[:,None]+.5)*length/1.55,lo+(cols[None,:]+.5)*(hi-lo)),axis=-1)
        self.rings(top,uv,hint=up);self.rings(bottom,uv,hint=-up)
        for edge,edge2,n,auto in [(top[:,0],bottom[:,0],-u,True),(top[:,-1],bottom[:,-1],u,True),(top[0],bottom[0],-f,False),(top[-1],bottom[-1],f,False)]:
            tt=np.linspace(0,1,len(edge))
            inward=-bevel*n
            rings=np.stack([edge+inward,edge-up*bevel,edge2+up*bevel,edge2+inward],1)
            a=np.stack(np.broadcast_arrays(ofs+tt[:,None]*(length if auto else width)/1.55,np.linspace(lo,lo+.01,4)[None,:]),axis=-1)
            self.rings(rings,a,hint=n)
    def send(self,scene,name,material):
        if not self.t:return
        p=np.array(self.p);t=np.array(self.t);n=np.zeros_like(p)
        fn=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
        for i in range(3):np.add.at(n,t[:,i],fn)
        invalid=np.linalg.norm(n,axis=1)<1e-11;n[invalid]=[0,1,0]
        node=scene.geometry(name,p,unit(n),t,material,self.uv,source='Original metric river craft and village props; Poly Haven wood scan on timber')
        if not np.allclose(self.color,1.):
            mesh=scene.d['meshes'][scene.d['nodes'][node]['mesh']]
            mesh['primitives'][0]['attributes']['COLOR_0']=scene.accessor(self.color)


def transport(p):
    t=unit(np.gradient(p,axis=0));b=[];v=np.array([0,1.,0]) if abs(t[0,1])<.8 else np.array([0,0,1.])
    for x in t:
        v=unit(v-x*np.dot(v,x));b.append(v.copy())
    b=np.array(b);return t,b,unit(np.cross(b,t))


def rope(g,p,r,quality=7):
    p=np.array(p);length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    d=np.linspace(0,length[-1],max(12,math.ceil(length[-1]/(r*5.1)*quality)))
    path=np.column_stack([np.interp(d,length,p[:,j]) for j in range(3)]);_,b,a=transport(path)
    for strand in range(3):
        theta=d*TAU/(r*5.12)+strand*TAU/3
        q=path+r*.47*(np.cos(theta)[:,None]*a+np.sin(theta)[:,None]*b)
        g.tube(q,r*.51,5,lane=3)


def screw(g,pos,n,r=.008):
    n=unit(n);g.tube([np.array(pos)-n*.002,np.array(pos),np.array(pos)+n*.0015],[r*.80,r,r*.62],8)


def palettes(s):
    return dict(wood=material(s,'Split and dressed hardwood','wood',(.78,.72,.63),1.),
        wet=material(s,'Tide-darkened wood and damp floors','wood',(.45,.47,.43),.87),
        dry=material(s,'Burnished upper timber','wood',(1.,.90,.72),1.),
        iron=material(s,'Oxidised square nails','iron',(.80,.79,.76),.63,.65),
        rope=material(s,'Three-strand plant fibre cord','rope',(.85,.79,.68),.84))


def finish(s,parts,mat):
    for (key,label),g in parts.items():g.send(s,label,mat[key])


def hull(t):
    return .032+.535*np.maximum(0,np.sin(np.pi*(t+1)/2))**.69,.095+.34*np.abs(t)**2.45,2.23*t


def boat():
    s=Scene();mat=palettes(s);g=defaultdict(Geo);us=np.linspace(-1,1,43);w,b,z=hull(us)
    mat['pitch']=material(s,'Caulking · dark resin and fibre in plank seams','wood',(.075,.084,.077),.85)
    # Each strake is a closed individual plank with a rolled bilge, wood fibre
    # along its length and a distinct narrow caulking reveal at its neighbour.
    prof=[(.025,.002),(.36,.036),(.59,.092),(.747,.149),(.856,.214),(.939,.287),(.986,.343),(1.,.383)]
    for side in (-1,1):
        for i,((a,lo),(d,hi)) in enumerate(zip(prof,prof[1:])):
            shade='wet' if i<2 else 'wood' if i<6 else 'dry';geo=g[shade,'Carvel boards with recessed pitch seams']
            rings=[];uv=[];v0,v1=LANES[(i+(1 if side>0 else 0))%9]
            # Outer and inner plank surfaces are separated by ~15–20 mm.
            for j,t in enumerate(us):
                r0=a*w[j]+.0012;r1=d*w[j]-.0007
                o0=np.array([side*r0,b[j]+lo+.0018,z[j]]);o1=np.array([side*r1,b[j]+hi-.0012,z[j]])
                inward=np.array([-side*.014*(1-.7*abs(t)**3),.008,0.])
                rings.append([o0,o0*.55+o1*.45+[side*.0024,0,0],o1,o1+inward,o0*.48+o1*.52+inward,o0+inward])
                vv=[v0,v0+(v1-v0)*.45,v1,v1-.004,v0+(v1-v0)*.5,v0+.004]
                uv.append(np.column_stack((np.full(6,z[j]/1.85+i*.205+(0.29 if side<0 else 0)),vv)))
            geo.rings(rings,uv,True,True)
            if i:
                seam=g['pitch','Recessed caulk backing the open plank joints'];xx=side*(a*w-.0045)
                seam.rings(np.stack((np.column_stack((xx-side*.004,b+lo-.007,z)),np.column_stack((xx+side*.004,b+lo+.007,z))),axis=1),
                           np.stack((np.column_stack((z/1.3,np.full(len(z),.49))),np.column_stack((z/1.3,np.full(len(z),.51)))),axis=1))
        gun=g['dry','Rounded gunwales, risers and end posts']
        gun.tube(np.column_stack((side*w,b+.388,z)),.017*(1-.25*abs(us)**3),10,.94,side+3)
        gun.tube(np.column_stack((side*(w*.89-.006),b+.266,z)),.012,7,.73,5)
    keel=g['wet','Keel batten and shaped stem shoes']
    keel.rings(np.stack((np.column_stack((-.030*w-.008,b+.007,z)),np.column_stack((.030*w+.008,b+.007,z))),axis=1),
               np.stack((np.column_stack((z/1.55,np.full(len(z),.203))),np.column_stack((z/1.55,np.full(len(z),.253)))),axis=1),hint=[0,-1,0])
    keel.tube(np.column_stack((us*0,b+.020,z)),.025-.008*abs(us)**2,9,.56,4)
    for end in (-1,1):
        p=[[0,.43,2.205*end],[0,.51,2.25*end],[0,.64,2.28*end],[0,.77,2.304*end],[0,.852,2.309*end]]
        keel.tube(p,[.043,.042,.036,.028,.014],10)
    ribs=g['wood','Tapered bent frames and mast step']
    nails=g['iron','Rosehead nails and thwart pins']
    for i,t in enumerate([-.79,-.61,-.39,-.16,.08,.30,.51,.70,.83]):
        ww,bb,zz=hull(t);shape=[]
        for side,rev in [(-1,True),(1,False)]:
            sl=prof[1:] if not rev else prof[1:][::-1]
            shape.extend([[side*(a*ww-.023),bb+h+.014,zz+.006*np.cos(7*h+i)] for a,h in sl])
            if rev:shape.append([0,bb+.022,zz])
        ribs.tube(shape,.017 if i%3 else .021,7,.82,i)
        for side in (-1,1):
            for lev in (2,4,6):
                rr,hh=prof[lev];screw(nails,[side*(rr*ww+.002),bb+hh-.010,zz],[side,-.23,0],.0045)
    floors=g['wet','Individually fitted bilge floorboards'];seats=g['dry','Three thwart boards and cleats']
    for i,x in enumerate([-.198,-.099,0,.099,.198]):
        floors.board([x,.182+.016*(abs(x)/.2),0],np.array([0,0,1.]),np.array([1.,0,0]),2.53-.64*abs(x)/.20,.091,.028,i+1,7+i)
    for i,t in enumerate([-.52,.02,.54]):
        ww,bb,zz=hull(t);length=ww*1.87
        seats.board([0,bb+.300,zz],np.array([1.,0,0]),np.array([0,0,1.]),length,.158 if i!=1 else .182,.043,i+4,22+i)
        for side in (-1,1):
            x=side*(length*.5-.055)
            for az in [-.048,.048]:screw(nails,[x,bb+.324,zz+az],[0,1,0],.006)
            ribs.board([side*(ww*.81),bb+.265,zz],np.array([0,0,1.]),np.array([1.,0,0]),.258,.035,.034,i,44+i)
    paddle=g['dry','Hand-shaped paddle, crowned blade and palm grip']
    grip=np.array([-.307,.474,-1.18]);shoulder=np.array([.216,.481,.71]);tip=np.array([.423,.518,1.46]);axis=unit(shoulder-grip);across=unit(np.cross(axis,[0,1,0]))
    shaft=[grip+u*(shoulder-grip) for u in [0,.024,.043,.085,.73,.95,1]]
    paddle.tube(shaft,[.030,.031,.021,.018,.017,.018,.023],12,.78,7)
    along=np.array([0,.10,.24,.52,.79,.94,1.0]);width=[.022,.042,.080,.095,.096,.068,.004]
    cross=np.array([-1,-.59,0,.59,1]);upper=[];lower=[];tex=[]
    for j,t in enumerate(along):
        c=shoulder*(1-t)+tip*t
        upper.append([c+across*width[j]*k+[0,.005+.011*(1-abs(k))*(1-.35*t),0] for k in cross])
        lower.append([c+across*width[j]*k-[0,.004+.004*(1-abs(k)),0] for k in cross])
        tex.append(np.column_stack((np.full(5,t*.47+.42),.921+(cross+1)*.023)))
    paddle.rings(upper,tex,hint=[0,1,0]);paddle.rings(lower,tex,hint=[0,-1,0])
    for k in (0,-1):paddle.rings(np.stack([np.array(upper)[:,k],np.array(lower)[:,k]],1),np.stack([np.array(tex)[:,k],np.array(tex)[:,k]+[0,.003]],1))
    cord=g['rope','Bow painter and secured eye']
    rope(cord,[[.013,.76,-2.24],[.077,.73,-2.236],[.101,.654,-2.232],[.096,.60,-2.219],[.072,.56,-2.20],[.04,.58,-2.19],[.054,.645,-2.213],[.023,.743,-2.23]],.009)
    finish(s,g,mat);children=s.d['scenes'][0]['nodes'];s.d['scenes'][0]['nodes']=[]
    root=s.node({'name':'Carvel_Hull_Seats_And_Paddle','children':children})
    clock=s.accessor([0,.75,1.5,2.25,3],'SCALAR',bounds=True);s.d['accessors'][clock]['min']=[0.];s.d['accessors'][clock]['max']=[3.]
    s.d['bufferViews'][s.d['accessors'][clock]['bufferView']].pop('target',None)
    quat=Rotation.from_euler('z',[0,1.8,0,-1.8,0],degrees=True).as_quat()
    rv=s.accessor(quat,'VEC4');tv=s.accessor([[0,y,0] for y in [0,.032,0,-.022,0]])
    s.d['animations']=[{'name':'Idle_On_Water','samplers':[{'input':clock,'output':rv,'interpolation':'LINEAR'},{'input':clock,'output':tv,'interpolation':'LINEAR'}],
        'channels':[{'sampler':0,'target':{'node':root,'path':'rotation'}},{'sampler':1,'target':{'node':root,'path':'translation'}}]}]
    return s


def pile(g,wet,dry,x,z,y,top,radius,seed):
    rng=np.random.default_rng(seed);ang=np.linspace(0,TAU,17)[:-1]
    shape=radius*(.94+.10*rng.random(len(ang)));tilt=rng.uniform(-.018,.018,2)
    levels=np.array([y,y+(top-y)*.22,y+(top-y)*.29,y+(top-y)*.58,top-.015,top])
    rings=[];uv=[];lo,hi=LANES[seed%9]
    for i,yy in enumerate(levels):
        f=(yy-y)/(top-y);rr=shape*(1.-.075*f)*(.94 if i==len(levels)-1 else 1.)
        rings.append(np.column_stack((x+rr*np.cos(ang)+tilt[0]*f,yy+np.sin(ang*2.1+seed)*.0016*f,z+rr*np.sin(ang)+tilt[1]*f)))
        uv.append(np.column_stack((np.full(len(ang),f*(top-y)/1.6+(seed%4)*.2),lo+(hi-lo)*ang/TAU)))
    post=g[dry,'Hand-hewn timber and gradual tidal staining'];start=len(post.p);post.rings(rings,uv,True,True)
    pp=np.asarray(post.p[start:]);fraction=(pp[:,1]-y)/(top-y)
    loc=np.arctan2(pp[:,2]-z,pp[:,0]-x);t=np.clip((fraction-.14-.032*np.sin(3*loc+seed))/.29,0,1);t=t*t*(3-2*t)
    post.color[start:]=np.column_stack((.38+.62*t,.45+.55*t,.43+.57*t)).tolist()
    return [x+tilt[0],top,z+tilt[1]]


def deck(broken):
    s=Scene();mat=palettes(s);g=defaultdict(Geo);rng=np.random.default_rng(111 if broken else 127)
    for name,scale in [('wood',[.65,.70,.69]),('wet',[.40,.47,.48]),('dry',[.79,.84,.80])]:
        s.d['materials'][mat[name]]['pbrMetallicRoughness']['baseColorFactor']=[*scale,1.]
    W,L,num=(1.06,2.8,17) if broken else (1.7,2.15,13)
    for j in range(num):
        z=(j+.5)*L/num-L/2;y=.635+rng.normal(0,.005);w=W+rng.uniform(-.025,.031)
        d=L/num-rng.uniform(.010,.020);f=np.array([1.,rng.uniform(-.006,.006),rng.uniform(-.004,.004)]);u=np.array([0.,0,1.])
        if broken and j in (8,9):
            pieces=[(-.254,.53,1.22),(.459,.12,0.)] if j==8 else [(-.276,.47,1.0),(.414,.20,.48)]
        else:pieces=[(rng.normal(0,.010),w,(.14 if j in (2,6,num-2) else 0.))]
        for k,(x,span,damage) in enumerate(pieces):
            shade='wet' if j%7==4 else 'wood' if j%6!=0 else 'dry'
            geo=g[shade,'Split boards, open joints and worn plank edges']
            geo.board([x,y,z],f,u,span,d,.071+(j%3)*.003,j+1,(152+j)*2+k,damage)
            for ax in (-W*.348,W*.348):
                if x-span*.49+.02<ax<x+span*.49-.045:
                    for b in ([-d*.28,d*.23] if j%3!=1 else [.016]):
                        screw(g['iron','Set square spikes and dark rosehead nails'],[ax,y+.040+(ax-x)*f[1],z+b],[0,1,0],rng.uniform(.006,.009))
    for side in (-1,1):
        x=W*.344*side
        g['wet','Axial stringers and half-lapped headers'].board([x,.533,0],np.array([0.,0,1.]),np.array([1.,0,0]),L+.057,.096,.128,1+(side>0),177+side)
        for zz in (-L*.385,L*.385):pile(g,'wet','wood',x,zz,.0,.632,.064 if broken else .080,int((x+2.7)*300+(zz+3)*170))
    for j,zz in enumerate((-.37*L,.37*L)):
        g['wet','Axial stringers and half-lapped headers'].board([0,.453,zz],np.array([1.,0,0]),np.array([0.,0,1.]),W*.80,.090,.075,5+j,196+j)
        for side in (-1,1):
            # Diagonal knee braces transfer the projecting board load back into the pile.
            xx=W*.343*side
            p=np.array([xx,.265,zz]);q=np.array([xx,.511,zz-np.sign(zz)*.323])
            g['wood','Piled frame knee braces'].board((p+q)/2,unit(q-p),np.array([1.,0,0]),np.linalg.norm(q-p),.065,.044,7,210+j+side)
    if broken:
        ropegeo=g['rope','Sagging handline and pole lashings']
        for j,z in enumerate((-1.07,1.06)):
            up=pile(g,'wet','wood',-.555,z,.56,1.281,.036,751+j)
            a=np.linspace(0,TAU*2.75,52);p=np.column_stack((-.555+.041*np.cos(a),1.201+np.linspace(-.016,.018,len(a)),z+.041*np.sin(a)))
            rope(ropegeo,p,.0054,5)
        z=np.linspace(-1.07,1.06,19);p=np.column_stack((-.56-.013*np.cos(z*2.),1.199-.105*(1-(z/1.07)**2),z))
        rope(ropegeo,p,.012,6)
    finish(s,g,mat);return s


def bollard():
    s=Scene();m=palettes(s);g=defaultdict(Geo);r=.106
    tip=pile(g,'wet','wood',.002,-.004,-.001,1.1,r,5073)
    # Separate growth rings sit within the end, safely below the existing lamp support.
    top=g['wet','Weather checks at the sawn top'];rng=np.random.default_rng(442)
    for j in range(6):
        a=rng.uniform(0,TAU);rr=rng.uniform(.034,.069);rad=np.array([np.cos(a),0,np.sin(a)])
        p=np.array(tip)+[0,.0009,0]
        top.tube([p+rad*.094,p+rad*(rr+.012)+[0,.0005,0],p+rad*rr],[.0017,.001,.00035],5)
    # A figure-eight around the wet bollard with a half-hitch and short tail.
    cord=g['rope','Two wraps, crossing half hitch, short frayed end'];a=np.linspace(-.48,TAU*2.69,126)
    p=np.column_stack((.012+.101*np.cos(a),.756+.0043*a+.0051*np.sin(a),-.011+.099*np.sin(a)))
    tail=np.array([[.118,.801,-.043],[.140,.766,-.019],[.136,.726,.003],[.101,.704,.049],[.098,.743,.056],[.136,.753,.029],[.157,.718,.017],[.166,.632,.015],[.186,.559,.038]])
    rope(cord,np.vstack((p,tail)),.0115,7)
    for j in range(5):
        shift=rng.normal(0,.003,3);end=tail[-1]+rng.normal(0,.007,3)+[0,-.025,0]
        cord.tube([tail[-2]*.08+tail[-1]*.92,tail[-1]+shift,end],[.0027,.0024,.00065],5)
    finish(s,g,m);return s


def coil():
    s=Scene();m=material(s,'Hand-laid coir · natural helical ply','rope',(.84,.78,.69),.83);g=Geo()
    theta=np.linspace(0,TAU*4.25,216);r=.110+np.linspace(0,.166,len(theta))
    p=np.column_stack((r*1.10*np.cos(theta)+.007*np.sin(3*theta),.0125+.0012*np.sin(2*theta),r*.79*np.sin(theta)+.004*np.cos(3*theta)))
    # Outside bight continues in a curved tail, preserving the placement footprint.
    q=np.array([[-.043,.014,.214],[-.168,.014,.182],[-.254,.014,.102],[-.313,.013,.018],[-.365,.013,-.092],[-.407,.013,-.16],[-.461,.013,-.238]])
    rope(g,np.vstack((p,q)),.012,7)
    rng=np.random.default_rng(21)
    for j in range(7):
        t=q[-1]+rng.normal(0,.002,3);v=t+[-.012+rng.uniform(-.004,.002),0.,-.012+rng.uniform(-.006,.005)]
        g.tube([q[-1]*.94+q[-2]*.06,t,v],[.0023,.002,.0006],5)
    g.send(s,'Four turns of separable laid rope strands',m);return s


def table():
    s=Scene();m=palettes(s);g=defaultdict(Geo)
    edge=g['dry','Four hand-planed tabletop boards'];base=g['wood','Mortised apron and tapered legs'];fix=g['wet','End-grain dowels and pegged lower cross rails']
    for i,z in enumerate((-.184,-.062,.063,.187)):
        edge.board([0,.423,z],np.array([1.,0,0]),np.array([0.,0,1.]),.842+.006*np.sin(i),.12,.045,3+i,870+i)
    for x in [-.31,.31]:
        for z in [-.166,.166]:
            levels=[(.001,.021),(.025,.024),(.32,.027),(.398,.029)]
            rings=[];uv=[]
            for y,r in levels:
                a=np.array([[-.77,-1],[.77,-1],[1,-.77],[1,.77],[.77,1],[-.77,1],[-1,.77],[-1,-.77]])
                rings.append(np.column_stack((x+a[:,0]*r,y+np.zeros(8),z+a[:,1]*r*1.08)))
                uv.append(np.column_stack((np.full(8,.18+y/1.35),.157+np.arange(8)*.009)))
            base.rings(rings,uv,True,True)
        base.board([x,.113,0],np.array([0,0,1.]),np.array([1.,0,0]),.344,.034,.036,1,127)
    for z in [-.173,.173]:
        base.board([0,.366,z],np.array([1.,0,0]),np.array([0.,0,1.]),.651,.036,.064,5,380)
        for x in [-.31,.31]:fix.tube([[x,.369,z+np.sign(z)*.024],[x,.369,z+np.sign(z)*.028]],[.0059,.0045],9)
    for x in [-.305,.305]:
        for z in [-.178,.179]:fix.tube([[x,.448,z],[x,.449,z]],[.006,.0054],9)
    finish(s,g,m);return s


def jar():
    from scipy.interpolate import PchipInterpolator
    s=Scene();clay=material(s,'Glaze · amber iron ash over fired clay','clay',(.98,.87,.72),.32);bare=material(s,'Unglazed foot and coarse interior','clay',(.87,.74,.60),.88)
    gs=[Geo(),Geo()];angle=np.linspace(0,TAU,73)
    profile=np.array([[0,.097],[.009,.118],[.017,.141],[.029,.145],[.048,.143],[.088,.163],[.135,.190],[.203,.216],[.256,.220],
                      [.297,.215],[.33,.204],[.36,.189],[.392,.158],[.422,.120],[.437,.112],[.446,.116],[.452,.128],[.459,.130],[.465,.124],[.468,.116]])
    interp=PchipInterpolator(profile[:,0],profile[:,1]);ys=np.sort(np.unique(np.r_[np.linspace(0,.468,60),profile[:,0]]))
    def ring(y,r):
        uneven=1+.008*np.cos(2*angle-.5)+.0034*np.sin(3*angle+6*y)+.0027*np.sin(17*angle+9*y)
        return np.stack((r*uneven*np.cos(angle),y+(.00065+ .00045*y)*np.sin(3*angle+y*4),r*uneven*np.sin(angle)),axis=1)
    for seg,g in [(ys[ys<=.048],gs[1]),(ys[ys>=.048],gs[0])]:
        rows=[];uv=[]
        for y in seg:
            rim=interp(y)+.0011*np.sin(61*y+1.3)*np.exp(-((y-.324)/.073)**2)
            rows.append(ring(y,rim));uv.append(np.stack((angle/TAU,np.full(len(angle),1-y/.468)),axis=1))
        g.rings(rows,uv)
    chain=[(.468,.116),(.466,.108),(.457,.103),(.440,.101),(.408,.108),(.36,.141),(.26,.165),(.13,.125),(.055,.025),(.053,.001)]
    gs[1].rings([ring(y,r) for y,r in chain],[np.column_stack((angle/TAU,np.full(len(angle),1-y/.468))) for y,r in chain])
    # Applied retaining lugs with a real space beneath each bar.
    for a in [-.19,np.pi-.19]:
        axis=np.array([np.cos(a),0,np.sin(a)]);side=np.array([-np.sin(a),0,np.cos(a)])
        pts=[axis*r+side*k+[0,y,0] for k,r,y in [(-.032,.155,.394),(-.024,.167,.405),(-.003,.174,.412),(.020,.169,.408),(.031,.156,.394)]]
        gs[0].tube(pts,[.010,.009,.009,.009,.011],10,.8)
    gs[0].send(s,'Asymmetrical wheel-thrown belly, rolled lip and lifting lugs',clay)
    gs[1].send(s,'Recessed earthen interior and unglazed foot ring',bare);return s


def basket():
    s=Scene();m=[material(s,'Rattan · golden warp','rope',(.90,.81,.67),.77),material(s,'Rattan · darker weft','rope',(.75,.68,.54),.80)]
    warp,weft,rim=Geo(),Geo(),Geo();n=32
    def radius(y):return .133+.0795*np.sin(np.clip(y/.265,0,1)*np.pi/2)+.0010*np.sin(y*66)
    # Uprights and courses move to opposite sides at each crossing; the basket
    # remains genuinely open and casts the corresponding woven shadow.
    for i in range(n):
        a=TAU*i/n
        ys=np.linspace(.003,.265,66);rows=[];coords=[]
        for y in ys:
            rr=radius(y)+.0027*np.cos(np.pi*((y-.012)/.016+i))
            da=.0065/rr
            ts=a+np.array([-da,-da*.45,da*.43,da]);row=np.column_stack((rr*np.cos(ts),np.full(4,y),rr*np.sin(ts)))
            row[1:3,[0,2]]*=1.002
            rows.append(row);coords.append(np.column_stack((np.full(4,y*5+i*.061),[.20,.30,.45,.59])))
        warp.rings(rows,coords,hint=[np.cos(a),0,np.sin(a)])
    for row in range(16):
        a=np.linspace(0,TAU,193);y=.012+row*.016;rs=radius(y)-.0035*np.cos(n*a/2+row*np.pi)
        rings=[];uv=[]
        for j,t in enumerate(a):
            yy=y+.0016*np.sin(3*t+row*.44);rr=rs[j];d=np.array([-.0062,-.0034,.0029,.0061])
            rings.append(np.column_stack(((rr+[0,.0009,.0009,0])*np.cos(t),yy+d,(rr+[0,.0009,.0009,0])*np.sin(t))))
            uv.append(np.column_stack((np.full(4,t*1.8+row*.13),.28+(d+.0062)*30)))
        weft.rings(rings,uv)
    for axis in (0,1):
        for j in range(-8,9):
            off=j*.015;half=np.sqrt(max(0,.132**2-off**2));t=np.linspace(-half,half,17)
            if half<.02:continue
            rows=[];uv=[]
            for k,v in enumerate(t):
                y=.006+.0024*np.cos(v/.015*np.pi+j*np.pi+axis*np.pi)
                a=np.array([[v,y,off-.0058],[v,y+.001,off],[v,y,off+.0058]])
                rows.append(a if not axis else a[:,[2,1,0]]);uv.append([[v*4,.12],[v*4,.34],[v*4,.53]])
            warp.rings(rows,uv,hint=[0,1,0])
    a=np.linspace(0,TAU,120);rim.tube(np.column_stack((.213*np.cos(a),.264+np.zeros(len(a)),.213*np.sin(a))),.0086,8,lane=4)
    for i in range(32):
        a=TAU*i/32;theta=np.linspace(0,TAU*1.15,11);rd=.213+.0095*np.cos(theta)
        rim.tube(np.column_stack((rd*np.cos(a+theta*.006),.264+.0090*np.sin(theta),rd*np.sin(a+theta*.006))),.0018,5)
    t=np.linspace(0,np.pi,49);w=Geo()
    for z in [-.0065,.0065]:w.tube(np.column_stack((.211*np.cos(t),.257+.222*np.sin(t),z+.004*np.sin(2*t))),.006,7,.87)
    for i in range(14):
        tt=np.pi*(.33+.34*i/13);p=np.array([.211*np.cos(tt),.257+.222*np.sin(tt),.004*np.sin(2*tt)])
        a=np.linspace(0,TAU,10);u=unit([np.cos(tt),np.sin(tt),0])
        q=p+.008*np.cos(a)[:,None]*u+.0125*np.sin(a)[:,None]*[0,0,1]+np.linspace(-.002,.002,len(a))[:,None]*[-np.sin(tt),np.cos(tt),0]
        w.tube(q,.0017,5)
    warp.send(s,'Split-cane uprights and plaited base',m[0]);weft.send(s,'Over-under weft courses',m[1]);rim.send(s,'Whip-bound doubled rim',m[1]);w.send(s,'Laminated bail and wrapped handhold',m[0]);return s


def stump():
    s=Scene();m=palettes(s);g=defaultdict(Geo);rng=np.random.default_rng(81)
    # Distinct end-grain image and open central split below the splintered crown.
    h,w=320,320;yy,xx=np.mgrid[-1:1:complex(h),-1:1:complex(w)]
    dist=np.sqrt((xx+.11)**2+(yy-.14)**2)+.014*np.sin(xx*19)*np.sin(yy*16)+.018*np.cos(xx*8+yy*7)
    mark=np.maximum(0,np.cos(dist*149+2*np.sin(dist*17)))**7
    col=np.clip(np.array([117,91,63])-mark[:,:,None]*[24,19,12]+rng.normal(0,3,(h,w,1)),20,180)
    end=s.insert('materials',{'name':'Weather-cracked heartwood endgrain','doubleSided':True,'pbrMetallicRoughness':{'baseColorTexture':{'index':s.texture('Growth rings on broken stump',jpg(col))},'metallicFactor':0,'roughnessFactor':.84}})
    m['wet']=material(s,'Wet fissured bark and riverbank root wood','bark',(.81,.84,.78),.84)
    m['wood']=material(s,'Exposed rootlets','bark',(.93,.92,.77),.89)
    a=np.linspace(0,TAU,45);lobe=1+.13*np.sin(7*a+.78)+.09*np.cos(4*a-1.3)+.041*np.cos(14*a)
    knots=np.array([.811,.793,.804,.759,.718,.765,.805,.874,.817,.789,.744,.797,.845,.812,.807,.811])
    crest=np.interp(a,np.linspace(0,TAU,len(knots)),knots)+.009*np.sin(14*a)
    ys=[np.zeros_like(a)-.002,.070+.024*np.sin(a*5),.17+.023*np.cos(a*3),.32+.013*np.sin(5*a),.52+.009*np.sin(a*6),.66+.011*np.sin(a*4),crest]
    rs=[.435,.379,.296,.235,.216,.211,.203];rings=[];uv=[]
    for i,(y,r) in enumerate(zip(ys,rs)):
        radius=r*(1+(lobe-1)*(1-.092*i));theta=a+.028*i*np.sin(a*2+.43)
        rings.append(np.column_stack((radius*np.cos(theta)+.067*y,y,radius*np.sin(theta)+.009*np.sin(y*5))))
        uv.append(np.column_stack((y*1.46,a/TAU)))
    g['wet','Alluvial buttresses and weather-ribbed trunk'].rings(rings,uv)
    splint=Geo();top=np.array(rings[-1]);center=np.array([.066,.752,.018]);inside=(top-center)*[.29,.51,.30]+center;inside[:,1]-=.019
    e0=np.vstack([top,inside]);uv0=np.column_stack((.5+(e0[:,0]-.055)*2.24,.5+e0[:,2]*2.19))
    nn=len(a);idx=[]
    for j in range(nn-1):idx.extend([(j,j+1,nn+j),(j+1,nn+j+1,nn+j)])
    splint.patch(e0,uv0,idx,[0,1,0])
    core=inside.copy();core[:,1]-=.055
    g['wet','Hollow heart, wet inner checks'].rings([inside,core],[uv0[nn:],uv0[nn:]])
    centerlow=core.mean(0);g['wet','Hollow heart, wet inner checks'].patch(np.vstack((core,centerlow)),np.vstack((uv0[nn:], [.5,.5])),[(nn,j,j+1) for j in range(nn-1)],[0,1,0])
    tips=[(-.78,-.12),(-.51,-.68),(-.13,-.895),(.43,-.56),(.678,-.12),(.49,.44),(.14,.674),(-.42,.52),(-.69,.25)]
    for i,(tx,tz) in enumerate(tips):
        d=unit([tx,0,tz]);side=np.cross(d,[0,1,0]);target=np.array([tx,.006,tz]);tr=[]
        for u in np.linspace(0,1,13):
            p=d*.15*(1-u)+target*u+side*.06*np.sin(u*np.pi*(1.35+.1*(i%3)));p[1]=.004+.27*(1-u)**2.34
            tr.append(p)
        g['wet','Alluvial buttresses and weather-ribbed trunk'].tube(tr,.008+.104*(1-np.linspace(0,1,13))**1.3,8,.61,i)
        f0=np.array(tr[6]);f1=np.array(tr[9])+side*.094;f2=target*.85+side*.14
        g['wood','Thin forked rootlets'].tube([f0,f1,f2],[.031,.017,.004],7,.75,i)
    splint.send(s,'Torn end ring with recessed pitch-dark heart',end);finish(s,g,m);return s


def read_glb(path):
    f=path.read_bytes();n=struct.unpack_from('<I',f,12)[0]
    return json.loads(f[20:20+n]),bytearray(f[28+n:])


def lamp():
    src=ORIG/'Oil_Lamp.glb'
    if not src.exists():src=DEST/'Oil_Lamp.glb'
    old,binary=read_glb(src);s=Scene()
    # The original lamp has no textures. New images added by Scene.texture()
    # explicitly use sampler 0, so supply its standard sampler on adoption.
    if not old.get('samplers'):
        old['samplers']=s.d['samplers']
    s.d=old;s.binary=binary
    if old['asset'].get('extras',{}).get('waterfrontRevision')==VERSION:return s
    brass=material(s,'Chimney keeper and oxidised brass burner','brass',(.97,.90,.76),.54,.68)
    soot=material(s,'Blackened wick cage and chimney soot','iron',(.42,.37,.33),.75,.54)
    # Keep the emitter names and the animated Flame node untouched for existing
    # scene lighting. The new burner perforations are open negative space.
    tuning=s.d['materials'][brass]
    for m in s.d['materials'][:brass]:
        if m.get('name') in ['lamp_brass','lamp_tarnish']:
            grade=(1.,.97,.84) if m['name']=='lamp_brass' else (.66,.64,.59)
            p=m['pbrMetallicRoughness'];p.update(tuning['pbrMetallicRoughness']);p['baseColorFactor']=[*grade,1.]
            m['normalTexture']=tuning['normalTexture']
        if m.get('name')=='glass':
            p=m['pbrMetallicRoughness'];p.update({'baseColorFactor':[.76,.89,.84,.14],'roughnessFactor':.145,'metallicFactor':0})
            m['alphaMode']='BLEND';m['doubleSided']=True
    k=Geo();c=Geo();a=np.linspace(0,TAU,43)
    def hoop(b,y,r,thick):
        b.tube(np.column_stack((r*np.cos(a),np.full(len(a),y),r*np.sin(a))),thick,6)
    hoop(k,.116,.039,.0024);hoop(c,.131,.025,.0022);hoop(k,.121,.033,.0019)
    for j,t in enumerate(np.linspace(0,TAU,24,endpoint=False)):
        r=np.array([np.cos(t),0,np.sin(t)])
        c.tube([r*.037+[0,.115,0],r*.033+[0,.124,0],r*.025+[0,.131,0]],[.00115,.0012,.0010],5)
    # Threaded filler neck and knurling on the tank cap.
    cc=np.array([-.045,.086,.034]);k.tube([cc,cc+[0,.004,0],cc+[0,.008,0],cc+[0,.009,0]],[.014,.0155,.0155,.013],18)
    for t in np.linspace(0,TAU,19,endpoint=False):
        v=np.array([np.cos(t),0,np.sin(t)]);p=cc+v*.015
        k.tube([p+[0,.003,0],p+[0,.0075,0]],[.0010,.0010],4)
    # Side leaf springs physically retain the chimney. A low wire cradle protects
    # the bowl without obscuring the flame at gameplay distance.
    for side in [-1,1]:
        c.tube([[side*.059,.111,0],[side*.068,.131,.004],[side*.055,.159,.006],[side*.049,.172,.004]],[.0028,.0027,.0022,.0016],6)
    for mesh in old['meshes']:
        for primitive in mesh['primitives']:
            name=old['materials'][primitive['material']]['name']
            if name not in ['lamp_brass','lamp_tarnish','glass']:continue
            attrs=primitive['attributes']
            def data(idx):
                ac=old['accessors'][idx];bv=old['bufferViews'][ac['bufferView']]
                return np.ndarray((ac['count'],3),'<f4',s.binary,bv.get('byteOffset',0)+ac.get('byteOffset',0),strides=(bv.get('byteStride',12),4)).copy()
            pos=data(attrs['POSITION']);normal=data(attrs['NORMAL']);sm=normal.copy()
            groups=defaultdict(list)
            for i,xyz in enumerate(pos):groups[tuple(np.rint(xyz*100000).astype('i4'))].append(i)
            for vs in groups.values():
                if len(vs)<2:continue
                ns=normal[vs];adj=(ns@ns.T)>.81
                sm[vs]=unit(adj.astype('f4')@ns)
            attrs['NORMAL']=s.accessor(sm)
    k.send(s,'Brass filler cap, threads and raised retaining rims',brass);c.send(s,'Slotted burner cage and chimney spring clips',soot)
    return s


def broadleaf_tree():
    # A smaller, upright landward tree keeps the first kit's exact metric extent.
    # Warp branches and sprays together so their attachment points stay coincident.
    # The taller, splaying bần in the habitat remains an independent unchanged asset.
    p=ROOT/'Vegetation'/'ban_chua.glb';d,b=read_glb(p);s=Scene();s.d=d;s.binary=b
    positions=[];records=[]
    def read(idx):
        a=d['accessors'][idx];v=d['bufferViews'][a['bufferView']]
        return np.ndarray((a['count'],3),'<f4',b,v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',12),4)).copy()
    def bend(pt):
        x,y,z=pt.T;f=np.clip(y/5.8,0,1);smooth=f*f*(3.-2.*f);angle=-.23+.58*smooth+.072*np.sin(y*1.43)
        return np.column_stack(((x*np.cos(angle)-z*np.sin(angle))*(1-.19*smooth)+.23*smooth,y,
                                (x*np.sin(angle)+z*np.cos(angle))*(1-.32*smooth)-.36*smooth))
    for mesh in d['meshes']:
        mesh['name']='Landward tree · '+mesh['name'];mesh.setdefault('extras',{})['provenance']='Original compact shore-tree variant derived from the locally authored bần, using its existing branch and leaf photography'
        for pr in mesh['primitives']:
            a=pr['attributes'];orig=read(a['POSITION']);norm=read(a['NORMAL'])
            records.append((a,orig,norm));positions.append(bend(orig))
    full=np.concatenate(positions)
    lo=np.array([-1.81674445,-.00932334,-1.563141]);hi=np.array([1.52591892,3.9615671,1.30568611])
    def warped(v):
        q=bend(v);return q*np.where(q<0,lo/fullmin,hi/fullmax)
    fullmin=full.min(0);fullmax=full.max(0)
    for a,orig,norm in records:
        new=warped(orig);eps=1e-4;axes=np.eye(3)*eps
        jac=np.stack([(warped(orig+axis)-warped(orig-axis))/(2*eps) for axis in axes],axis=2)
        corrected=unit(np.linalg.solve(np.swapaxes(jac,1,2),norm[:,:,None])[:,:,0])
        a['POSITION']=s.accessor(new,bounds=True);a['NORMAL']=s.accessor(corrected)
    for m in d['materials']:
        if 'alphaMode' in m:m['pbrMetallicRoughness']['baseColorFactor']=[.91,.94,.83,1.]
    d['scenes'][0]['name']='Cây tán rộng ven bờ';return s


BUILDERS={'Sampan':boat,'Jetty_Platform':lambda:deck(False),'Damaged_Bridge':lambda:deck(True),'Mooring_Post':bollard,
          'Rope_Coil':coil,'Earthen_Jar':jar,'Woven_Basket':basket,'Low_Table':table,'Root_Stump':stump,'Oil_Lamp':lamp,'Broadleaf_Tree':broadleaf_tree}
LEAVES=['La_chuoi_rung','Tau_dua_kho','La_rung_muc']


def validate(path):
    d,b=read_glb(path);size=path.stat().st_size
    def index_ok(ref,table,label):
        if type(ref) is not int or not 0<=ref<len(d.get(table,[])):
            raise ValueError(f'{path}: {label} refers to invalid {table}[{ref}]')
    for i,texture in enumerate(d.get('textures',[])):
        if 'sampler' in texture:index_ok(texture['sampler'],'samplers',f'textures[{i}].sampler')
        if 'source' in texture:index_ok(texture['source'],'images',f'textures[{i}].source')
        for ext,info in texture.get('extensions',{}).items():
            if 'source' in info:index_ok(info['source'],'images',f'textures[{i}].{ext}.source')
    def material_refs(value,label):
        for key,child in value.items():
            if not isinstance(child,dict):continue
            if key.lower().endswith('texture') and 'index' in child:
                index_ok(child['index'],'textures',f'{label}.{key}')
            material_refs(child,f'{label}.{key}')
    for i,mat in enumerate(d.get('materials',[])):material_refs(mat,f'materials[{i}]')
    if not all(v.get('byteOffset',0)+v['byteLength']<=len(b) for v in d['bufferViews']):raise ValueError(f'Buffer range: {path}')
    if not all('bufferView' in i for i in d['images']):raise ValueError(f'External image: {path}')
    if len(b)!=d['buffers'][0]['byteLength']:raise ValueError('Binary chunk size')
    for m in d['meshes']:
        for p in m['primitives']:
            pa=d['accessors'][p['attributes']['POSITION']];indices=d['accessors'][p['indices']]
            base=d['bufferViews'][indices['bufferView']].get('byteOffset',0)+indices.get('byteOffset',0)
            idx=np.frombuffer(b,{5123:'<u2',5125:'<u4'}[indices['componentType']],indices['count'],base)
            if idx.size%3 or idx.max()>=pa['count']:raise ValueError(f'Invalid triangles: {path}')
    bounds=[d['accessors'][p['attributes']['POSITION']] for m in d['meshes'] for p in m['primitives']]
    return {'file':path.name,'bytes':size,'triangles':int(sum(d['accessors'][p['indices']]['count']//3 for m in d['meshes'] for p in m['primitives'])),
            'bounds':[np.round(np.min([a['min'] for a in bounds],axis=0),5).tolist(),np.round(np.max([a['max'] for a in bounds],axis=0),5).tolist()],
            'clips':[a.get('name') for a in d.get('animations',[])],'images':len(d['images'])}


def main(names):
    from fallen_foliage import dressing
    QA.mkdir(parents=True,exist_ok=True);before=QA/'Before';before.mkdir(exist_ok=True)
    for name in names:
        p=DEST/(name+'.glb')
        if p.exists() and not (before/p.name).exists():shutil.copyfile(p,before/p.name)
    if any(n in LEAVES for n in names):dressing(ROOT)
    for n in names:
        if n in BUILDERS:
            s=BUILDERS[n]();s.d['asset'].setdefault('extras',{}).update({'waterfrontRevision':VERSION,'units':'metres','source':'Original local prop artwork; Poly Haven wood scan already supplied with this project.'})
            s.save(DEST/(n+'.glb'))
        print(n,validate(DEST/(n+'.glb'))['triangles'],flush=True)
    report=[validate(DEST/(name+'.glb')) for name in [*BUILDERS,*LEAVES]]
    (QA/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='*')
    names=p.parse_args().names or [*BUILDERS,*LEAVES]
    if set(names)-set(BUILDERS)-set(LEAVES):p.error('Unknown prop name')
    main(names)
