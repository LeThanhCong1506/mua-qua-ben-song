"""Build the metric riverside scene, with an editable landform and reusable plant models."""
import argparse
import json
import math
from pathlib import Path
from shutil import copyfile

import numpy as np
from site_ground import X0,X1,Z0,Z1,HOUSE_X,HOUSE_Z,HOUSE_HEIGHT,RIVER_WATER,PADDY_WATER,PUDDLES,POOL_LEVELS,pool_radius,height,cover,near_bank,far_bank,ditch_center,paddy_distance,path_distance
from ground_material import bake,water_maps
from pack_surface_maps import resize_surface_maps
from scene_glb import Scene,transform
from riverside_details import ensure_modules
from fallen_foliage import dressing

ROOT=Path(__file__).resolve().parents[1]
KIT=ROOT/'Models'/'Props'
ORIGINAL_KIT=ROOT.parent/'MuaQuaBenSong_ArtPreview'/'Environment'/'Models'
HOUSE=ROOT.parent/'MuaQuaBenSong_Tripo'/'Models'/'Nha_La_Mien_Tay_Tripo.glb'
CACHE=(ROOT.parent/'.mqbs-render-qa'/'sinhcanh-ground' if (ROOT.parent/'.mqbs-render-qa').exists() else ROOT/'.build-cache')


def positions(x,y,z):
    return np.column_stack(tuple(np.broadcast_arrays(x,y,z)[i].reshape(-1) for i in range(3)))


def land_and_water(scene):
    color,orm=bake(ROOT,CACHE); wn,wc=water_maps(CACHE)
    terrainmat=scene.insert('materials',{'name':'Ground · soil, forest litter and wet alluvium',
        'pbrMetallicRoughness':{'baseColorTexture':{'index':scene.texture('Continuous soil cover',color)},'metallicFactor':0,
        'roughnessFactor':1.,'metallicRoughnessTexture':{'index':scene.texture('Ground moisture roughness',orm)}},
        'normalTexture':{'index':scene.texture('Brown Mud · Poly Haven · original 2K normal',ROOT/'Textures'/'Ground'/'soil'/'normal.jpg'),'texCoord':1,'scale':.52}})
    ground_ao=ROOT/'Textures'/'Ground'/'Che_khuat.png'
    if ground_ao.exists():
        tex=scene.texture('Ground ambient visibility',ground_ao,'image/png')
        scene.d['materials'][terrainmat]['occlusionTexture']={'index':tex,'texCoord':0,'strength':.82}
    watermat=scene.insert('materials',{'name':'Nước phù sa · fine wind ripple','pbrMetallicRoughness':{
        'baseColorTexture':{'index':scene.texture('Alluvial water depth',wc)},'metallicFactor':.06,'roughnessFactor':.20},
        'normalTexture':{'index':scene.texture('Wind capillary wave normal',wn),'texCoord':1,'scale':.72},
        'extras':{'water':True,'type':'river and flooded field','ripples':'procedural physical wavelength'}})
    # A denser mesh in the accessible yard resolves centimetre-deep water and low
    # ruts while the distant fields need fewer samples.
    xs=np.unique(np.r_[np.linspace(X0,-11,85),np.linspace(-11,9,257),np.linspace(9,X1,92)])
    zs=np.unique(np.r_[np.linspace(Z0,-7,65),np.linspace(-7,11,237),np.linspace(11,Z1,80)])
    x,z=np.meshgrid(xs,zs);y=height(x,z)
    dyz,dyx=np.gradient(y,zs,xs)
    normals=positions(-dyx,np.ones_like(y),-dyz);normals/=np.linalg.norm(normals,axis=1)[:,None]
    p=positions(x,y,z)
    uv=np.column_stack(((p[:,0]-X0)/(X1-X0),(p[:,2]-Z0)/(Z1-Z0)))
    detail=np.column_stack((p[:,0]/1.3,p[:,2]/1.3))
    nz,nx=x.shape
    def grid_indices(nx,nz):
        f=np.arange(nx*nz).reshape(nz,nx);a=f[:-1,:-1];b=f[:-1,1:];c=f[1:,1:];d=f[1:,:-1]
        return np.stack((a,d,b,b,d,c),axis=-1)
    grid=grid_indices(nx,nz)
    ground_node=scene.geometry('Terrain_continu · bờ sông, đường đất và ruộng',p,normals,grid,terrainmat,uv,detail,
        'Original continuous parametric landform; Poly Haven CC0 Brown Mud, Forest Ground 01, Mud Forest')
    shade=np.zeros_like(x)
    for cx,cz,rx,rz in [(-10.8,-3.3,4.8,5.1),(-1.3,-9.0,4.9,3.4),(15.,.53,5.1,4.1),
                        (-15.2,5.3,4.2,2.9),(-5.5,22.,8.,3.7),(11.2,22.,8.,3.3)]:
        shade=np.maximum(shade,np.exp(-((x-cx)/rx)**2-((z-cz)/rz)**2))
    shade*=.81+.19*np.sin(x*1.11+.31*z)*np.cos(z*.87)
    factors=np.stack((1.-.39*shade,1.-.37*shade,1.-.41*shade),axis=-1).reshape(-1,3)
    # Ambient contact under the raised floor and on the compacted earth at post feet.
    from site_ground import smooth
    xfoot=np.abs(x-HOUSE_X)-3.20;zfoot=np.abs(z-HOUSE_Z)-2.74
    contact=1.-smooth(-.44,.93,np.maximum(xfoot,zfoot))
    posts=[(-7.14,-.28),(-.88,-.28),(-7.16,-5.69),(-.80,-5.69),(-6.16,.19),(-3.95,.20),(-1.72,.19)]
    for cx,cz in posts:
        contact=np.maximum(contact,.82*np.exp(-((x-cx)/.39)**2-((z-cz)/.34)**2))
    factors*=np.stack((1-.66*contact,1-.69*contact,1-.72*contact),axis=-1).reshape(-1,3)
    prim=scene.d['meshes'][scene.d['nodes'][ground_node]['mesh']]['primitives'][0]
    prim['attributes']['COLOR_0']=scene.accessor(factors)
    ground_pbr=scene.d['materials'][terrainmat]['pbrMetallicRoughness']
    puddlemat=scene.insert('materials',{'name':'Nước mưa trong vệt đường',
        'pbrMetallicRoughness':{'baseColorTexture':ground_pbr['baseColorTexture'],'baseColorFactor':[.78,.74,.65,1.],
                               'roughnessFactor':.27,'metallicFactor':.0},'extras':{'water':True,'type':'rain puddle'}})
    surfaces=[(RIVER_WATER,np.ones_like(x,dtype=bool),'River_and_drain',watermat),
              (PADDY_WATER,paddy_distance(x,z)>-.40,'Flooded_rice_fields',watermat)]
    for k,(pool,level) in enumerate(zip(PUDDLES,POOL_LEVELS)):
        radius=pool_radius(x,z,pool)
        inside=(radius<1.24)&(y<level)
        if not inside.any():continue
        near=inside[:-1,:-1]|inside[1:,:-1]|inside[:-1,1:]|inside[1:,1:]
        verts=[];faces=[]
        for tri in grid[near].reshape(-1,3):
            candidates=[np.array([p[n,0],p[n,2],p[n,1]-level,radius.flat[n]-1.18]) for n in tri]
            for clipping in (2,3):
                if not candidates:break
                old=candidates;candidates=[]
                for a,b in zip(old[-1:]+old[:-1],old):
                    if (a[clipping]<=0)!=(b[clipping]<=0):
                        t=a[clipping]/(a[clipping]-b[clipping]);candidates.append(a+t*(b-a))
                    if b[clipping]<=0:candidates.append(b)
            if len(candidates)<3:continue
            start=len(verts);verts.extend([a[0],level+.0005,a[1]] for a in candidates)
            faces.extend((start,start+i,start+i+1) for i in range(1,len(candidates)-1))
        if verts:
            vv=np.array(verts);uvs=np.column_stack(((vv[:,0]-X0)/(X1-X0),(vv[:,2]-Z0)/(Z1-Z0)))
            scene.geometry(f'Rainwater_in_path_{k+1}',vv,np.tile([0,1,0],(len(vv),1)),faces,puddlemat,uvs,
                           source='Original puddle surface · clipped to the actual clay depression')
    for level,mask,name,material in surfaces:
        # Restrict submitted triangles to submerged terrain and an edge overlap.
        below=(y < level+.075)&mask
        wet=below[:-1,:-1]|below[1:,:-1]|below[:-1,1:]|below[1:,1:]
        faces=grid[wet].reshape(-1,3)
        used,remap=np.unique(faces,return_inverse=True)
        wp=p[used].copy();wp[:,1]=level
        verts=np.tile([0,1,0],(len(used),1))
        scene.geometry(name,wp,verts,remap,material,uv[used],np.column_stack((wp[:,0]/3.4,wp[:,2]/3.4)),'Original hydrology, clipped against continuous terrain')
    distant=scene.insert('materials',{'name':'Distant alluvial grass and litter','pbrMetallicRoughness':{
        'baseColorTexture':{'index':scene.texture('Far site · Forest Ground 01',ROOT/'Textures'/'Ground'/'grass'/'albedo.jpg')},
        'baseColorFactor':[.65,.72,.62,1.],'roughnessFactor':.86,'metallicFactor':0.},
        # glTFast generates the tangent frame used by Unity's photo-detail layer
        # when the source material declares a normal texture on the metric UVs.
        'normalTexture':dict(scene.d['materials'][terrainmat]['normalTexture'],texCoord=0)})
    for key,xx,zz in [('West',np.linspace(-114.,X0,103),zs),('East',np.linspace(X1,115.,103),zs),
                      ('South',np.linspace(-114.,115.,230),np.linspace(-61.,Z0,43)),
                      ('North',np.linspace(-114.,115.,230),np.linspace(Z1,65.,42))]:
        a,b=np.meshgrid(xx,zz);c=height(a,b)
        dz,dx=np.gradient(c,zz,xx);q=positions(a,c,b);n=positions(-dx,np.ones_like(a),-dz)
        n/=np.linalg.norm(n,axis=1)[:,None]
        triangles=grid_indices(len(xx),len(zz))
        scene.geometry('Floodplain_'+key,q,n,triangles,distant,q[:,[0,2]]/2.,source='Continuous outer landform · Poly Haven Forest Ground 01')
        below=c<RIVER_WATER+.25
        keep=below[:-1,:-1]|below[1:,:-1]|below[:-1,1:]|below[1:,1:]
        if keep.any():
            inds,mapping=np.unique(triangles[keep],return_inverse=True);pos=q[inds].copy();pos[:,1]=RIVER_WATER
            cols=np.column_stack((np.clip((pos[:,0]-X0)/(X1-X0),.002,.998),np.clip((pos[:,2]-Z0)/(Z1-Z0),.002,.998)))
            scene.geometry('Water_meander_'+key,pos,np.tile([0,1,0],(len(pos),1)),mapping,watermat,cols,pos[:,[0,2]]/3.4,source='Original meandering river extension')


def scatter_layout():
    rng=np.random.default_rng(18852)
    layout={k:[] for k in ['grass_tuft','riparian_sedge','paddy_rice','banana_clump','bamboo_clump','coconut_palm','ban_chua','luc_binh','go_dat_bo','co_bo_thap']}
    def put(kind,x,z,s,yaw=None,off=.012):
        y=float(height(x,z))-off
        layout[kind].append(transform(x,y,z,rng.uniform(0,360) if yaw is None else yaw,s))
    def test_ground(x,z):
        return (X0+.35<x<X1-.35 and Z0+.35<z<Z1-.35 and not (abs(x-HOUSE_X)<3.95 and abs(z-HOUSE_Z)<3.40))
    # Tree groupings form the depth layers behind the house and along the far bank.
    for kind,pts in {
        'coconut_palm':[(-10,-5,1.45),(-11.8,-4.4,.98),(-9.0,-9,1.39),(-.35,-7.2,1.34),(1,-8.7,.98),
                       (-14.2,4.2,1.12),(14.7,1.25,1.38),(18.2,-1.5,1.1),(-20.6,-11.3,1.39)],
        'banana_clump':[(-9.6,-.1,1.12),(-10.7,-1.5,.80),(-8.9,-7.8,1.02),(-.25,-7,1.1),(1.8,-6.6,.78),
                        (13.0,2,.97),(-14.5,3.8,.83),(17,1.2,.79)],
        'bamboo_clump':[(-9.9,-4.1,1.33),(-12.4,-6.8,1.15),(-8.2,-9.8,1.33),(-1,-10.4,1.28),
                       (1.3,-10.9,1.15),(-15.2,4.97,1.10),(15.8,1.7,1.12),(17.6,-1.9,.94)]}.items():
        for x,z,s in pts:put(kind,x,z,s)
    for x,z,spread in [(-26,24,3),(-21,24.8,1.9),(-15.5,23.5,2.4),(-9.3,24.7,2.9),(-5.8,23.4,1.4),
                       (2.3,23.7,2.),(8.4,23,2.1),(16.1,23.2,2.2),(24.7,24.2,2.9),
                       (-26,-14,2.8),(-18,-18.4,2.6),(-10,-16.1,3.),(-3,-18.2,2.),(5,-19,2),(10,-20,2.2),(21,-19.8,3.3)]:
        for _ in range(rng.integers(7,13)):
            px=x+rng.normal(0,spread);pz=z+rng.normal(0,1.15)
            if z>0:pz=max(pz,float(far_bank(px))+1.15)
            if not test_ground(px,pz) or paddy_distance(px,pz)>.1:continue
            kind=rng.choice(['bamboo_clump','banana_clump','coconut_palm'],p=[.36,.45,.19])
            put(kind,px,pz,rng.uniform(.73,1.48))
    for sign in [-1.,1.]:
        for a in np.arange(29.5,105.,4.4):
            xx=sign*(a+rng.uniform(-1.4,1.4))
            for bank,side in [(near_bank,-1.),(far_bank,1.)]:
                for j in range(rng.integers(1,5)):
                    x=xx+rng.uniform(-1.65,1.65);z=float(bank(x))+side*rng.uniform(1.2,7.4)
                    kind=rng.choice(['bamboo_clump','banana_clump','coconut_palm'],p=[.51,.34,.15])
                    put(kind,x,z,rng.uniform(.79,1.34))
    # Small groundcovers form mixed overlapping colonies, with narrow bare feeding gaps
    # along the waterline. Each colony has a centre and a long and short growth axis.
    centers=[]
    for _ in range(600):
        x=rng.uniform(X0,X1); zone=rng.choice(['bank','path','ditch','open','far'],p=[.29,.23,.11,.25,.12])
        if zone=='bank':z=float(near_bank(x))-rng.uniform(-.12,2.2)
        elif zone=='far':z=float(far_bank(x))+rng.uniform(.2,2.9)
        elif zone=='path':z=2.47+.67*np.sin(x*.3+1.12)+.26*np.sin(x*.58-.2)+rng.choice([-1,1])*rng.uniform(.80,2.6)
        elif zone=='ditch':z=rng.uniform(-8,6.3);x=float(ditch_center(z))+rng.choice([-1,1])*rng.uniform(.4,1.45)
        else:z=rng.uniform(Z0,Z1)
        centers.append((x,z,zone))
    for x,z,zone in centers:
        dense=zone in ('bank','far','ditch')
        for j in range(rng.integers(6,16) if dense else rng.integers(4,12)):
            xx=x+rng.normal(0,.74 if dense else .9);zz=z+rng.normal(0,.34 if dense else .61)
            if not test_ground(xx,zz) or paddy_distance(xx,zz)>.08 or abs(xx-2.05)<1.15 and 6.5<zz<10:continue
            h=float(height(xx,zz));pd=float(path_distance(xx,zz))
            if h<-.068 or pd<.68 or h<.19 and not dense:continue
            sedge=dense and h<.83 and rng.random()<(.69 if h<.28 else .36)
            factor=rng.uniform(.44,1.18)*(min(1,.48+pd*.31) if not sedge else 1)
            put('riparian_sedge' if sedge else 'grass_tuft',xx,zz,factor,off=.028)
    # Deliberate edge framing and high/low layers near the principal ground-level views.
    for x,z,n,spread in [(3.7,3.54,26,.52),(3.83,5.40,42,.71),(1.9,4.26,24,.68),
                         (-7.7,.59,20,.37),(-.61,.72,17,.28),(-8.12,-.92,17,.37),
                         (-5.1,6.39,34,.62),(-3.65,5.96,32,.55),(-3.76,6.25,18,.58),(-2.13,6.21,17,.49)]:
        for _ in range(n):
            px=x+rng.normal(0,spread);pz=z+rng.normal(0,spread*.48);h=float(height(px,pz))
            if h<.03 or path_distance(px,pz)<.56 or not test_ground(px,pz):continue
            put('grass_tuft' if h>.45 or rng.random()<.66 else 'riparian_sedge',px,pz,rng.uniform(.56,1.17),off=.03)
    for x,z,scale in [(-14.6,-11.5,.95),(15.,-3.25,1.07),(-16.0,5.12,1.14),(-22.2,2.6,1.26),(19.9,5.81,1.2)]:
        put('ban_chua',x,z,scale)
    put('banana_clump',-1.77,5.53,.72,133)
    put('bamboo_clump',4.43,-2.27,.68,57)
    for x in np.arange(-99.,107.,3.6):
        xx=x+rng.uniform(-1.25,1.25)
        if rng.random()<.66:
            span=rng.uniform(.73,1.48);put('ban_chua',xx,float(far_bank(xx))+rng.uniform(.84,4.4),(span,rng.uniform(.72,1.29),span*rng.uniform(.81,1.13)))
        if abs(xx)>18 and rng.random()<.58:put('ban_chua',xx,float(near_bank(xx))-rng.uniform(1.,5.),rng.uniform(.74,1.35))
    for cx,cz,sx,sz,number in [(4.33,4.53,4.1,.64,490),(-4.26,1.31,4.2,.45,415),(-3.46,5.34,4.0,.69,410)]:
        for _ in range(number):
            along=np.clip(rng.normal(0,.50),-.98,.98);px=cx+sx*along
            pz=cz+.37*np.sin(along*3.1+cx)+rng.normal(0,sz*.66)
            if not test_ground(px,pz) or path_distance(px,pz)<.70 or height(px,pz)<.16:continue
            span=rng.uniform(.52,1.37)
            put('co_bo_thap',px,pz,(span,rng.uniform(.41,1.27),span*rng.uniform(.58,1.08)),off=.010)
    for cx,side in [(-22,1),(-14,1),(-8.6,1),(-4.6,1),(5.4,1),(11.5,1),(16,1),(23,1),
                    (-16,-1),(-6,-1),(2.8,-1),(13.0,-1),(23,-1)]:
        for _ in range(rng.integers(4,15)):
            x=cx+rng.normal(0,.88);z=float(near_bank(x))+.48+rng.uniform(0,.95) if side==1 else float(far_bank(x))-.40-rng.uniform(0,.85)
            if height(x,z)>-.035 or 1.0<x<4.9 and z<13:continue
            layout['luc_binh'].append(transform(x,.012,z,rng.uniform(0,360),rng.uniform(.72,1.38)))
    for _ in range(69):
        x=rng.uniform(-26,27);z=float(near_bank(x))-rng.uniform(.03,.78)
        if height(x,z)>.04 and not(1.0<x<4.9):put('go_dat_bo',x,z,rng.uniform(.29,1.18),off=.041)
    # Higher grass concentrates on undisturbed edges, leaving a more legible yard.
    # The remaining plants along those margins overlap as mixed-height vegetation.
    retained=[]
    for mat in layout['grass_tuft']:
        x,z=mat[0,3],mat[2,3]
        if -.3<x<7.3 and -2.3<z<5.9:
            patch=np.sin(2.31*x+.61*z)+.65*np.cos(2.68*z-.51*x)
            if patch<.44 and rng.random()<.72:continue
            mat=mat.copy();mat[:3,1]*=rng.uniform(.46,.92)
        retained.append(mat)
    layout['grass_tuft']=retained
    for x,z,sx,sz,total in [(1.18,-1.86,1.45,.67,78),(3.79,3.77,.85,.31,60),(-1.73,5.62,1.56,.45,86),
                            (-5.87,6.4,1.43,.37,69),(4.35,6.46,1.11,.36,79)]:
        for _ in range(total):
            px=x+rng.normal(0,sx*.56);pz=z+rng.normal(0,sz*.57)
            if path_distance(px,pz)<.84 or not test_ground(px,pz) or height(px,pz)<.08:continue
            kind=rng.choice(['co_bo_thap','grass_tuft'],p=[.72,.28])
            l=rng.uniform(.53,1.09);put(kind,px,pz,(l,rng.uniform(.24,.68) if kind=='grass_tuft' else rng.uniform(.48,1.),l*rng.uniform(.80,1.22)),off=.013)
    # Rice hills follow human-planted rows exclusively within the flooded plots.
    for x in np.arange(-23,26.5,.47):
        for z in np.arange(-20.5,.5,.49):
            xx=x+.032*np.sin(z*.9)+rng.uniform(-.037,.037);zz=z+.032*np.cos(x*.76)+rng.uniform(-.048,.048)
            if paddy_distance(xx,zz)<.79 or rng.random()<.045:continue
            put('paddy_rice',xx,zz,rng.uniform(.66,1.0),off=.018)
    return layout


def compose(args):
    ensure_modules(ROOT)
    s=Scene();land_and_water(s)
    def put_asset(path,label,name,places):
        obj=s.source(path,label);s.plants(obj,places,name)
    refined=ROOT/'Models'/'Nha_La_Tinh_Xao.glb'
    house_lod=ROOT/'Models'/'Nha_La_LOD.glb'
    house=refined if refined.exists() else house_lod if house_lod.exists() else HOUSE
    put_asset(house,'Tripo Studio · original project house and fitted architectural details','Nha_la_Tripo',
              [transform(HOUSE_X,HOUSE_HEIGHT-.028,HOUSE_Z,0,1. if house==refined else 8.)])
    def on_ground(x,z,yaw=0,sc=1,off=0):
        return transform(x,float(height(x,z))+off,z,yaw,sc)
    props={
        'Jetty_Platform': [transform(2.03,.099,8.47,0,(.83,1.10,1.48))],
        'Sampan':[transform(3.53,-.16,9.93,-19,.93)],
        'Mooring_Post':[transform(2.91,-.12,9.91,9,1.08),transform(1.24,-.09,9.91,13,1.04)],
        'Rope_Coil':[transform(2.36,.843,9.31,18,.85)],
        'Root_Stump':[on_ground(-4.6,7.69,124,.84,-.12)],
        'Earthen_Jar':[on_ground(.31,-1.45,79,.95),on_ground(-6.21,.87,161,.67)],
        'Woven_Basket':[on_ground(-.38,.77,82,.86)],
        'Low_Table':[transform(-2.55,1.65,-.84,0,.90)],
        'Oil_Lamp':[transform(-2.55,2.053,-.82,0,1.48),transform(2.91,1.075,9.91,0,.93)],
    }
    # Service crossing physically spans the lowered channel; long axis points east.
    px=float(ditch_center(3.1));bd=float(max(height(px-1.53,3.1),height(px+1.53,3.1)))
    props['Damaged_Bridge']=[transform(px,bd-.63,3.10,87,(.94,1.,1.36))]
    KIT.mkdir(exist_ok=True,parents=True)
    for key,val in props.items():
        local=KIT/(key+'.glb')
        if not local.exists():copyfile(ORIGINAL_KIT/local.name,local)
        put_asset(local,'Original modular asset · Mưa Qua Bến Sông',key,val)
    for name,path,places in dressing(ROOT):
        put_asset(path,'Original fallen-leaf study · Mưa Qua Bến Sông',name,places)
    layout=scatter_layout()
    fallback={'bamboo_clump':'River_Bamboo','banana_clump':'Broadleaf_Banana','paddy_rice':'Paddy_Rice','coconut_palm':'Coconut_Palm'}
    for name,places in layout.items():
        path=ROOT/'Vegetation'/(name+'.glb')
        label='Original botanical model · Mưa Qua Bến Sông'
        if not path.exists() and args.draft:
            if name not in fallback:continue
            path=ROOT.parent/'.mqbs-render-qa'/'local_landscape'/(fallback[name]+'.glb')
            label+=' · draft stand-in'
        if not path.exists():raise FileNotFoundError(path)
        put_asset(path,label,name,places)
    hero=ROOT/'Vegetation'/'Chuoi_Tripo_LOD.glb'
    if not hero.exists():hero=ROOT/'Vegetation'/'Chuoi_Tripo.glb'
    if hero.exists():
        # The Tripo export is normalized; place its root at ground level & size in metres.
        from hero_banana import plant_transform
        m=plant_transform(hero,.81,-4.15,float(height(.81,-4.15)),3.58)
        put_asset(hero,'Tripo Studio · individually generated banana plant','Chuoi_Tripo_hero',[m])
    elif not args.draft:
        print('Tripo banana has not been exported yet; original botanical models are included.',flush=True)
    for name,(x,z),target,fov in [
        ('Gameplay_01_Approach',(5.45,5.75),(-4.1,2.42,-2.4),54),
        ('Gameplay_02_Bank',(-4.38,6.78),(1.15,.82,8.24),54),
        ('Gameplay_03_Jetty',(6.10,5.40),(2.80,.97,9.47),52)]:
        y={'Gameplay_01_Approach':2.80,'Gameplay_02_Bank':1.4715372377840588,'Gameplay_03_Jetty':2.55}[name]
        s.camera(name,np.array([x,y,z]),np.array(target),fov)
    s.camera('Site_Overview',np.array([17.,16.,18.]),np.array([-2.,1.,1.5]),49)
    s.d['asset']['extras']={'units':'metres','orientation':'+Y up, river runs along X. Façade faces +Z.',
                           'source':'Terrain, hydrology, vegetation placement and modular assets authored for Mưa Qua Bến Sông. House and tagged hero banana from Tripo Studio. Poly Haven scan licences CC0.'}
    out=args.output or ROOT/'Models'/'Sinh_canh_ven_song.glb'
    s.binary=resize_surface_maps(s.d,s.binary)
    s.save(out)
    print(out, out.stat().st_size, {k:len(v) for k,v in layout.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--draft',action='store_true');p.add_argument('--output',type=Path)
    compose(p.parse_args())
