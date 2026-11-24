"""Bake metre-scaled Poly Haven scans with soft land-cover and moisture masks."""
from pathlib import Path
import numpy as np
from PIL import Image
from site_ground import X0,X1,Z0,Z1,cover,near_bank,far_bank,smooth


def bake(root,cache):
    cache.mkdir(parents=True,exist_ok=True)
    color,orm=cache/'ground_color.jpg',cache/'ground_orm.jpg'
    src=root/'Textures'/'Ground'
    inputs=[Path(__file__),Path(__file__).with_name('site_ground.py'),*src.glob('*/*.jpg')]
    if color.exists() and orm.exists() and min(color.stat().st_mtime,orm.stat().st_mtime)>=max(p.stat().st_mtime for p in inputs):
        return color,orm
    # The colour atlas is unique over the complete site. An independent UV1 carries
    # original-resolution ground normals, keeping fine relief at eye-level distances.
    w,h=5632,4608
    soil_scale={'soil':1.30,'grass':2.,'mud':2.30}
    grades={'soil':[1.02,.94,.83],'grass':[.81,.79,.68],'mud':[1.22,1.19,1.12]}
    scans={}
    for kind,metres in soil_scale.items():
        pixels=round(metres*w/(X1-X0)*1.55)
        def read(name,mode):
            im=Image.open(src/kind/(name+'.jpg')).convert(mode).resize((pixels,pixels),Image.Resampling.LANCZOS)
            return np.asarray(im,dtype=np.float32)
        relief=Image.open(src/kind/'height.png').resize((pixels,pixels),Image.Resampling.BILINEAR)
        relief=np.asarray(relief,dtype=np.float32)
        if relief.ndim==3:relief=relief[:,:,:3].mean(axis=2)
        relief=np.clip((relief-np.percentile(relief,6))/max(1,np.percentile(relief,94)-np.percentile(relief,6)),0,1)
        scans[kind]=(read('albedo','RGB')*np.array(grades[kind],np.float32),read('roughness','L'),relief)
    mx,mz=np.meshgrid(np.linspace(X0,X1,1130,dtype='f4'),np.linspace(Z0,Z1,995,dtype='f4'))
    # Low-frequency surface cover and saturation vary continuously. Preserve the
    # much higher frequency stone/leaf relief of each individual material below.
    masks=[Image.fromarray(np.uint8(np.clip(v,0,1)*255)).resize((w,h),Image.Resampling.BICUBIC) for v in cover(mx,mz)]
    col=np.empty((h,w,3),np.uint8); rough=np.full_like(col,255);rough[:,:,2]=0
    x=(X0+(np.arange(w,dtype='f4')[None,:]+.5)/w*(X1-X0))
    for start in range(0,h,48):
        stop=min(h,start+48); z=Z0+(np.arange(start,stop,dtype='f4')[:,None]+.5)/h*(Z1-Z0)
        grassy,wet,road=[np.asarray(m.crop((0,start,w,stop)),dtype=np.float32)/255 for m in masks]
        weights={'grass':grassy,'mud':wet*(1-grassy),'soil':(1-wet)*(1-grassy)}
        acc=np.zeros((*grassy.shape,3),np.float32);sr=np.zeros(grassy.shape,np.float32)
        weight_sum=np.zeros(grassy.shape,np.float32)
        for k,(c,r,relief) in scans.items():
            m=soil_scale[k];pixels=c.shape[0]
            # The low-frequency distortion breaks the grid without stretching individual leaves.
            u=(x+.11*np.sin(z*.43+x*.22)+.07*np.sin(z*1.0-x*.37))/m
            v=(z+.14*np.sin(x*.52-z*.24)+.06*np.cos(.89*z+.76*x))/m
            ix=np.floor((u%1)*pixels).astype('int32')%pixels;iz=np.floor((v%1)*pixels).astype('int32')%pixels
            grain=relief[iz,ix]
            wt=weights[k]*np.exp((grain-.5)*2.5)
            weight_sum+=wt
            acc+=c[iz,ix]*wt[:,:,None]*(.92+.14*grain[:,:,None]);sr+=r[iz,ix]*wt
        acc/=weight_sum[:,:,None];sr/=weight_sum
        macro=1+.063*np.sin(.76*x+.44*z+.7*np.sin(.24*z))+.039*np.sin(1.63*z-.34*x)+.022*np.cos(3.06*x-.68*z)
        worn=wet*road
        col[start:stop]=np.uint8(np.clip(acc*macro[:,:,None]*(1-.12*wet[:,:,None]),0,255))
        rough[start:stop,:,1]=np.uint8(np.clip(sr*(.93-.39*wet)+21*(1-wet)-6*worn,47,230))
    Image.fromarray(col).save(color,quality=94,subsampling=0)
    Image.fromarray(rough).save(orm,quality=91)
    return color,orm


def water_maps(cache):
    normal,color=cache/'water_normal.jpg',cache/'water_color.jpg'
    if normal.exists() and color.exists() and min(normal.stat().st_mtime,color.stat().st_mtime)>=Path(__file__).stat().st_mtime:
        return normal,color
    rng=np.random.default_rng(471)
    v,u=np.mgrid[0:768,0:768]/768.
    gx=np.zeros_like(u); gz=np.zeros_like(v)
    for j,(kx,kz) in enumerate([(2,7),(3,12),(-5,17),(3,21),(6,29),(-4,40),(7,48),(-13,57),(17,67),(-9,83)]):
        phase=rng.uniform(0,2*np.pi); k=2*np.pi
        wave=k*(kx*u+kz*v)+phase+.8*np.sin(k*(2*u+v))+.28*np.cos(k*(u-3*v))
        amp=.040/(1+.28*j)
        gx+=amp*np.cos(wave)*kx/np.hypot(kx,kz)
        gz+=amp*np.cos(wave)*kz/np.hypot(kx,kz)
    vec=np.stack((-gx,-gz,np.ones_like(gx)),axis=-1)
    vec/=np.linalg.norm(vec,axis=-1)[:,:,None]
    Image.fromarray(((vec+1)*127.5).astype('uint8')).save(normal,quality=96,subsampling=0)
    z,x=np.mgrid[Z0:Z1:384j,X0:X1:512j]
    depth=smooth(0.0,4.4,np.minimum(z-near_bank(x),far_bank(x)-z))
    s=.5+.20*np.sin(.31*x+.81*z)+.16*np.cos(.61*z-.19*x)+.05*np.sin(1.12*x+.3*z)
    a=np.array([76,71,50]);b=np.array([58,69,61])
    value=a+(b-a)*depth[:,:,None]+(s[:,:,None]-.5)*8.
    Image.fromarray(value.astype('uint8')).save(color,quality=95)
    return normal,color
