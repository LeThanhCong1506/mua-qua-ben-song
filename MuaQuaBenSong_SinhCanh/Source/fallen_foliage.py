"""Original fallen coconut rachis, split banana leaf and broadleaf litter."""
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scene_glb import Scene,transform
from riverside_details import Mesh
from site_ground import height


def leaf_texture():
    rng=np.random.default_rng(565)
    h,w=768,384;y,x=np.mgrid[0:h,0:w];u=(x/(w-1)-.5)*2;v=y/(h-1)
    noise=rng.normal(size=(h,w))
    large=gaussian_filter(noise,19);large/=np.std(large)
    small=gaussian_filter(noise,3);small/=np.std(small)
    veins=np.maximum(0,np.cos((v+.24*np.abs(u)**.85)*2*np.pi*38.+.50*np.sin(u*8+v*33)))**8
    fibers=np.cos(x*.63+2.6*np.sin(v*23+u*17))*.64+.36*np.cos(x*1.74+v*47)
    drying=np.clip(large*.26+.35*np.abs(u)+.07*small,0,1)
    spot=np.clip((small+.47*large-1.45)*.86,0,1)
    col=np.array([74,68,42])+drying[:,:,None]*[47,27,13]+(5.6*veins+2.4*fibers+small*2.8-spot*24+noise*1.7)[:,:,None]
    im=Image.fromarray(np.uint8(np.clip(col,0,255)));b=BytesIO();im.save(b,'JPEG',quality=94);return b.getvalue()


def blade_material(s):
    m=s.texture('Weathered ochre and olive blade with secondary venation',leaf_texture())
    # Fine longitudinal fibres and softer, damp decay patches are portable PBR
    # detail in the loose modules as well as in the assembled scene.
    with Image.open(BytesIO(leaf_texture())) as source:al=np.asarray(source.convert('L'),dtype=np.float32)/255
    gy,gx=np.gradient(gaussian_filter(al,.7));n=np.stack((-gx*2.25,gy*2.0,np.ones_like(gx)),axis=-1)
    n/=np.linalg.norm(n,axis=-1)[:,:,None]
    stream=BytesIO();Image.fromarray(np.uint8((n*.5+.5)*255)).save(stream,'JPEG',quality=92,subsampling=0)
    normal=s.texture('Fine ridges along a weathered leaf',stream.getvalue())
    orm=np.zeros((*al.shape,3),'u1');orm[:,:,0]=255
    orm[:,:,1]=np.uint8(np.clip(182+88*(gaussian_filter(al,3.2)-.28),125,222))
    stream=BytesIO();Image.fromarray(orm).save(stream,'JPEG',quality=90)
    rough=s.texture('Rough dry margins and damp creases',stream.getvalue())
    return s.insert('materials',{'name':'Lá mục · ẩm ở gân, khô ở rìa','doubleSided':True,
        'normalTexture':{'index':normal,'scale':.67},
        'pbrMetallicRoughness':{'baseColorTexture':{'index':m},'metallicRoughnessTexture':{'index':rough},'metallicFactor':0,'roughnessFactor':1.}})


def stem_material(s):
    return s.insert('materials',{'name':'Petiole fibres','pbrMetallicRoughness':{'baseColorFactor':[.159,.105,.050,1.],'roughnessFactor':.83,'metallicFactor':0}})


def banana(p):
    rng=np.random.default_rng(335);s=Scene();mat=blade_material(s);bmat=stem_material(s)
    blades=Mesh();rib=Mesh()
    def line(t):
        return np.array([.26*t*t-.12*t,.020+.065*np.sin(4.5*t-.1)**2+.033*t*t,1.23*(t-.08)])
    knots=np.linspace(0,1.,19);rib.tube([line(t) for t in knots],np.linspace(.014,.0025,len(knots)),6)
    for side in (-1,1):
        breaks=[0,.14,.24,.38,.57,.64,.80,.91,1.] if side<0 else [0,.11,.32,.44,.50,.71,.83,.96,1.]
        for a,b in zip(breaks[:-1],breaks[1:]):
            edge=rng.uniform(.65,1.06);twist=rng.uniform(-.10,.16);v=[];uv=[];inds=[]
            for j,t in enumerate(np.linspace(a,b,5)):
                rc=line(t);width=.245*max(.006,np.sin(np.pi*t)**.80)
                for k,d in enumerate((0,.38,.69,1.)):
                    # Separate tears stop at the midrib, with a curled tip on each flap.
                    forward=d*(.105+.030*np.sin(t*17))+d*d*(j/4-.45)*.085
                    if j in (0,4):forward+=(-1 if j==4 else 1)*(.017*d*d)
                    xx=side*width*d*edge*(1+.05*np.sin(t*69+side))
                    yy=.024*np.sin(d*np.pi)+d*twist*(j/4-.50)+d*d*.037*np.sin(t*21+side)
                    v.append(rc+[xx,yy,forward]);uv.append([.5+.5*side*d,t])
                    n=j*4+k
                    if j and k:inds.extend([(n-5,n-1,n),(n-5,n,n-4)])
            blades.push(v,uv,inds)
    rib.save(s,'Split brown banana midrib',bmat);blades.save(s,'Rain-flattened and torn lamina',mat);s.save(p)


def palm(p):
    rng=np.random.default_rng(776);s=Scene();mat=blade_material(s);bmat=stem_material(s)
    leaves=Mesh();stem=Mesh()
    def line(t):return np.array([-.11*t+.29*t*t,.018+.104*np.sin(t*3.95)**2,1.65*t])
    ts=np.linspace(0,1,20);stem.tube([line(t) for t in ts],.003+.026*(1-ts)**1.35,6)
    for sign in (-1,1):
        for t in np.linspace(.13,1,26):
            if rng.random()<.17:continue
            start=line(t+rng.normal(0,.006));length=(.16+.36*np.sin(np.pi*t)**.7)*rng.uniform(.60,1.12)
            angle=rng.uniform(.38,.86);d=np.array([sign*np.cos(angle),0,np.sin(angle)])
            side=np.array([d[2],0,-d[0]]);v=[];uv=[];inds=[]
            for j,u in enumerate(np.linspace(0,1,6)):
                pos=start+d*length*u+np.array([sign*.012*np.sin(u*5+t*17),
                    (-.07*np.sin(u*np.pi)+.038*u*u*np.sin(4.1*t+j*.13)),.073*u*u])
                pos[1]=max(.010,pos[1]);w=.0122*max(.035,np.sin((u*.87+.06)*np.pi)**.7)
                for k in range(3):
                    v.append(pos+side*w*(k-1)+[0,.006*(k==1),0]);uv.append([k*.5,u])
                    n=3*j+k
                    if j and k:inds.extend([(n-4,n-1,n),(n-4,n,n-3)])
            leaves.push(v,uv,inds)
    stem.save(s,'Fallen coconut rachis',bmat);leaves.save(s,'Separated folded and curled leaflets',mat);s.save(p)


def small_litter(p):
    s=Scene();mat=blade_material(s);g=Mesh();rng=np.random.default_rng(823)
    for i in range(13):
        x,z=rng.normal(0,.24),rng.normal(0,.16);a=rng.uniform(0,np.pi*2);u=np.array([np.cos(a),0,np.sin(a)])
        side=np.cross(u,[0,1,0]);L=rng.uniform(.083,.19);W=L*rng.uniform(.19,.28)
        root=np.array([x,.010,z]);v=[];uv=[];idx=[]
        for j,t in enumerate(np.linspace(0,1,6)):
            mid=root+u*L*t+[0,.014*np.sin(t*np.pi)+.011*t*t,0]
            width=W*max(.01,np.sin(t*np.pi))**.77
            for k in range(3):
                v.append(mid+(k-1)*side*width+[0,(k-1)*.007*np.sin(t*6.1+a),0]);uv.append([k*.5,t])
                n=3*j+k
                if j and k:idx.extend([(n-4,n-1,n),(n-4,n,n-3)])
        g.push(v,uv,idx)
    g.save(s,'Small group of fallen dry and damp leaves',mat);s.save(p)


def lay(x,z,azimuth,scale):
    m=transform(x,float(height(x,z))+.004,z,azimuth,scale)
    dx=float(height(x+.06,z)-height(x-.06,z))/.12
    dz=float(height(x,z+.06)-height(x,z-.06))/.12
    # Rotate the horizontal axes onto the local tangent plane. Petioles touch
    # the soil while naturally curled leaf margins can lift a few centimetres.
    m[1,:3]+=dx*m[0,:3]+dz*m[2,:3]
    return m


def dressing(root):
    folder=root/'Models'/'Props';folder.mkdir(parents=True,exist_ok=True)
    specs=[
        ('La_chuoi_rung',banana,[(1.06,-2.80,119,.85),(.42,-.87,42,.61),(-9.01,.18,57,.78),(-8.41,-1.89,207,.65)]),
        ('Tau_dua_kho',palm,[(-8.41,-.80,44,.76),(-9.84,-2.0,289,.90),(.87,-4.9,122,.78),
              (3.78,3.78,117,.70),(-6.0,5.75,62,.57),(14.04,1.13,222,.88)]),
        ('La_rung_muc',small_litter,[])]
    rng=np.random.default_rng(9324)
    for cx,cz,r,density in [(.77,-2.11,1.18,11),(-8.53,-.62,1.05,9),(-.42,.40,.75,8),
                             (-5.64,.86,.74,6),(3.63,3.92,.94,6),(-5.28,6.12,.55,6)]:
        for _ in range(density):
            x=cx+rng.normal(0,r*.50);z=cz+rng.normal(0,r*.39)
            specs[2][2].append((x,z,rng.uniform(0,360),rng.uniform(.55,1.15)))
    results=[]
    for name,gen,poses in specs:
        path=folder/(name+'.glb')
        if not path.exists() or path.stat().st_mtime<Path(__file__).stat().st_mtime:gen(path)
        results.append((name,path,[lay(*pose) for pose in poses]))
    return results
