"""Build local-space, textured nipa-thatch detailing on the actual normalized Tripo house.

Requires Python, numpy, scipy, Pillow and embreex. The optional QA preview uses moderngl.
"""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, median_filter, distance_transform_edt

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
QA=ROOT.parent/'.mqbs-render-qa'
if (QA/'gl-tools').exists():sys.path.insert(0,str(QA/'gl-tools'))
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
from scene_glb import Scene
from bake_house_occlusion import accessor


def read_source(path):
    with path.open('rb') as f:
        f.seek(12);n=struct.unpack('<I4x',f.read(8))[0];d=json.loads(f.read(n));n=struct.unpack('<I4x',f.read(8))[0];binary=f.read(n)
    pr=d['meshes'][0]['primitives'][0];attrs=pr['attributes']
    p=accessor(d,binary,attrs['POSITION'],3).copy()
    ix=accessor(d,binary,pr['indices'],1).reshape(-1,3).astype('i4')
    uv=accessor(d,binary,attrs['TEXCOORD_0'],2).copy()
    m=d['materials'][pr['material']]['pbrMetallicRoughness']['baseColorTexture']['index']
    im=d['images'][d['textures'][m]['source']]
    info=d['bufferViews'][im['bufferView']];off=info.get('byteOffset',0)
    rgb=np.asarray(Image.open(BytesIO(binary[off:off+info['byteLength']])).convert('RGB'))
    return p,ix,uv,rgb


class RoofSurface:
    def __init__(self,path):
        self.p,self.ix,self.uv,self.rgb=read_source(path)
        self.scene=EmbreeScene();self.mesh=TriangleMesh(self.scene,np.ascontiguousarray(self.p,'f4'),self.ix)
        xs=np.linspace(-.515,.515,551);zs=np.linspace(-.455,.450,492)
        x,z=np.meshgrid(xs,zs);sample,color,valid=self.shot(x,z)
        safe=np.where(valid,sample,-1.)
        roof=valid&(safe>.295)
        extend=distance_transform_edt(~roof,return_distances=False,return_indices=True)
        self.filled=safe[tuple(extend)]
        self.rgbmap=color[tuple(extend)]
        self.field=RegularGridInterpolator((zs,xs),self.filled,bounds_error=False,fill_value=None)
        self.colorfield=RegularGridInterpolator((zs,xs),self.rgbmap,bounds_error=False,fill_value=None)
        self.xs,self.zs,self.roof=xs,zs,roof
        self.validx=xs[np.where(roof.any(0))[0]]
        self.validz=zs[np.where(roof.any(1))[0]]
        north=np.argmax(roof,axis=0);south=len(zs)-1-np.argmax(roof[::-1],axis=0)
        west=np.argmax(roof,axis=1);east=len(xs)-1-np.argmax(roof[:,::-1],axis=1)
        hasx=roof.any(0);hasz=roof.any(1)
        self.edges=[(xs[hasx],median_filter(zs[a[hasx]],size=5)) for a in (north,south)]
        self.gables=[(zs[hasz],median_filter(xs[a[hasz]],size=5)) for a in (west,east)]
        peak=median_filter(np.argmax(self.filled,axis=0),size=27)
        self.peak=gaussian_filter(zs[peak],sigma=7)
        mid=median_filter(np.median(self.filled[:,abs(xs)<.28],axis=1),size=7)
        main=roof&(self.filled>mid[:,None]-.022)
        first=np.argmax(main,axis=1);last=len(xs)-1-np.argmax(main[:,::-1],axis=1);valid=main.any(1)
        self.main_edges=[(zs[valid],gaussian_filter(median_filter(xs[a[valid]],size=7),sigma=1.6)) for a in (first,last)]
        lower,_,lowvalid=self.shot(x,z,.395)
        pent=lowvalid&(lower>.315)&(abs(x)>.432)
        fill=distance_transform_edt(~pent,return_distances=False,return_indices=True)
        self.pent=RegularGridInterpolator((zs,xs),lower[tuple(fill)],bounds_error=False,fill_value=None)
        a=np.argmax(pent,axis=1);b=len(xs)-1-np.argmax(pent[:,::-1],axis=1);v=pent.any(1)
        self.pent_edges=[(zs[v],median_filter(xs[k[v]],size=7)) for k in (a,b)]
    def shot(self,x,z,start_y=1.):
        x,z=np.broadcast_arrays(x,z);shape=x.shape
        orig=np.column_stack((x.reshape(-1),np.full(x.size,start_y),z.reshape(-1))).astype('f4')
        ray=np.tile(np.float32([0,-1,0]),(len(orig),1));hit=self.scene.run(orig,ray,query='INTERSECT',output=1)
        valid=hit['primID']>=0;tri=self.ix[np.maximum(hit['primID'],0)]
        u=hit['u'][:,None];v=hit['v'][:,None];uv=(1-u-v)*self.uv[tri[:,0]]+u*self.uv[tri[:,1]]+v*self.uv[tri[:,2]]
        uv=np.clip(uv,0,.999999)
        rgb=self.rgb[(uv[:,1]*self.rgb.shape[0]).astype(int),(uv[:,0]*self.rgb.shape[1]).astype(int)]
        return (start_y-hit['tfar']).reshape(shape),rgb.reshape((*shape,3)),valid.reshape(shape)
    def y(self,x,z):
        return self.field(np.stack(np.broadcast_arrays(z,x),axis=-1))
    def rgb_at(self,x,z):
        return self.colorfield(np.stack(np.broadcast_arrays(z,x),axis=-1))
    def edge(self,x,side):
        axis,edge=self.edges[int(side>0)];return np.interp(x,axis,edge)
    def gable(self,z,side):
        axis,edge=self.gables[int(side>0)];return np.interp(z,axis,edge)
    def ridge(self,x):return np.interp(x,self.xs,self.peak)

    def rake(self,z,side):
        # At the jagged front/back eave extremum only one or two source triangles
        # may remain in a scanline. The rake ends where its last full course ends.
        a,b=self.main_edges[int(side>0)];return np.interp(np.clip(z,-.405,.390),a,b)
    def lower_edge(self,z,side):
        a,b=self.pent_edges[int(side>0)];return np.interp(z,a,b)


def encoded(im,fmt,**opts):
    b=BytesIO();Image.fromarray(im).save(b,fmt,**opts);return b.getvalue()


def thatch_material(scene,s):
    rng=np.random.default_rng(2431)
    h,w=640,320; atlas=np.empty((h,4*w,4),np.uint8);norm=np.empty((h,4*w,3),np.uint8)
    rough=np.zeros((h,4*w,3),np.uint8);rough[:,:,0]=255
    v,u=np.mgrid[0:h,0:w]/np.array([h-1,w-1])[:,None,None]
    for cell,(cx,cz,dz,span) in enumerate([(-.18,.16,.15,.061),(.18,-.18,-.17,.082),(-.26,-.12,-.16,.074),(.20,.19,.16,.071)]):
        # Orthographic resampling from the actual Tripo atlas retains the weathering
        # and chroma of its nipa. A narrow source patch supplies each overlapping leaf.
        _,base,_=s.shot(cx+(u-.5)*span,cz+(v-.5)*dz)
        base=base.astype('f4'); luminance=base@np.array([.30,.55,.15],dtype='f4')
        mean=gaussian_filter(luminance,(10,5));grain=luminance-mean
        hair=u*9+.19*np.sin(2*np.pi*(.63*v+u))+.13*np.sin(5.2*v+3.5*u)+.05*np.sin(41*v+u*23)
        rib=.54*np.cos(2*np.pi*hair)+.36*np.cos(2*np.pi*(hair*2.71+v*.5))
        tooth=.040*np.cos(2*np.pi*(u*4.8+.24*np.sin(11*u)))+.055*np.sin(2*np.pi*(u*2.3+cell*.2))+.028*np.sin(u*147)
        bottom=.965+tooth
        slit=np.ones((h,w),bool)
        for k in range(5):
            seam=(k+.8)/6.2+.021*np.sin(v*8.2+cell*1.1+k)
            length=rng.uniform(.26,.66);wid=.0023+rng.uniform(.003,.012)*np.clip((v-length)/(1-length),0,1)**1.5
            slit &= ~((np.abs(u-seam)<wid)&(v>length))
        a=np.uint8((v<bottom)&slit)*255
        dark=.88+.12*np.sin(u*np.pi)**.55
        warm=np.array([1.05,1.07,1.10]) if cell in (0,2) else np.array([1.02,1.04,1.07])
        local=gaussian_filter(base,(13,8,0))
        body=.38*local+.62*np.median(base.reshape(-1,3),axis=0)
        veins=(rib*2.0+.035*gaussian_filter(grain,1.4)+2.7*np.sin(u*22.5+.24*np.sin(v*10.1)))
        albedo=np.clip((body+veins[:,:,None])*warm*dark[:,:,None]*(1-.055*u[:,:,None]),8,238)
        region=slice(cell*w,(cell+1)*w)
        atlas[:,region,:3]=albedo.astype('u1');atlas[:,region,3]=a
        # The central ribs stand proud of the interleaved leaflets. Keep the
        # longitudinal component softer than the cross-grain creases.
        relief=gaussian_filter(grain,1.1)*.013+rib*.245
        dv,du=np.gradient(relief);n=np.stack((-du*1.13,dv*.64,np.ones_like(du)),axis=-1)
        n/=np.linalg.norm(n,axis=-1)[:,:,None]
        norm[:,region]=np.uint8((n*.5+.5)*255)
        rough[:,region,1]=np.uint8(np.clip(197+.17*(mean-112)+rib*4,166,226))
    nt=scene.texture('Lengthwise veins of dry nipa',encoded(norm,'JPEG',quality=94,subsampling=0))
    orm=scene.texture('Dry overlapping leaves · roughness',encoded(rough,'JPEG',quality=90))
    mat=scene.insert('materials',{'name':'Nipa thatch · layered split leaves','doubleSided':True,'alphaMode':'MASK','alphaCutoff':.48,
        'pbrMetallicRoughness':{'roughnessFactor':1,'metallicFactor':0,'metallicRoughnessTexture':{'index':orm,'texCoord':1}},
        'normalTexture':{'index':nt,'texCoord':1,'scale':.84}})
    return mat,atlas


class Part:
    def __init__(self):
        self.positions=[];self.uv=[];self.indices=[];self.shade=[];self.patches=[];self.world_uv=[]
    def patch(self,pos,uv,tris,color):
        ii=np.array(tris)
        n=np.cross(pos[ii[:,1]]-pos[ii[:,0]],pos[ii[:,2]]-pos[ii[:,0]])
        if n[:,1].mean()<0:ii=ii[:,[0,2,1]]
        self.patches.append((len(self.positions),9 if len(pos)==45 else 5,5 if len(pos)==45 else 4))
        self.indices.extend(ii+len(self.positions));self.positions.extend(pos);self.uv.extend(uv)
        self.shade.extend(np.broadcast_to(color,(len(pos),3)))
    def export(self,scene,mat,name):
        pos=np.array(self.positions);tri=np.array(self.indices);norm=np.zeros_like(pos)
        extent=np.ptp(pos[tri],axis=1).max(axis=0)
        if (extent>np.array([.085,.065,.07])).any():raise ValueError(f'Unexpected leaf stretched across a roof transition: {name}: {extent}')
        face=np.cross(pos[tri[:,1]]-pos[tri[:,0]],pos[tri[:,2]]-pos[tri[:,0]])
        for j in range(3):np.add.at(norm,tri[:,j],face)
        norm/=np.maximum(np.linalg.norm(norm,axis=1)[:,None],1e-13)
        node=scene.geometry(name,pos,norm,self.indices,mat,self.world_uv,self.uv,source='Original roof overlay following Embree hits on Nha_La_LOD.glb; leaf colour from existing Tripo house')
        mesh=scene.d['meshes'][scene.d['nodes'][node]['mesh']]
        mesh['primitives'][0]['attributes']['COLOR_0']=scene.accessor(self.shade)
        return len(tri)


def grid_tris(rows,cols):
    result=[]
    for j in range(1,rows):
        for k in range(1,cols):
            a=j*cols+k;result.extend([(a-cols-1,a-cols,a),(a-cols-1,a,a-1)])
    return result


def roof_color(s,x,z,rng):
    # Actual local colour informs the tint without imprinting a second shadow map.
    samples=s.rgb_at(np.array([x-.006,x+.009,x,x+.005]),np.array([z,z+.005,z-.007,z-.003]))
    rgb=np.median(samples,axis=0)
    shade=np.clip(.95+.0009*(np.mean(rgb)-94)+rng.uniform(-.064,.034),.81,1.)
    return np.minimum(1.,shade*np.array([1.0,rng.uniform(.97,1.035),rng.uniform(.94,1.075)]))


def sheet(part,s,rng,x,z,dx,dz,width,axis,side,lift=.0025,droop=.006):
    t=np.array([0.,.24,.54,.78,1.])
    t,lat=np.meshgrid(t,np.array([-1.,-.30,.21,1.]),indexing='ij')
    length=np.hypot(dx,dz);ux,uz=dx/length,dz/length
    bent=rng.uniform(-.30,.30)*width*np.sin(t*np.pi)+rng.uniform(-.22,.22)*width*t*t
    profile=(.71+.36*np.sin(t*np.pi))*(1.-rng.uniform(.12,.61)*t**2.7)
    flutter=rng.uniform(.024,.118)*np.sin(t*7.7+rng.uniform(0,6))*lat
    across=lat*width*profile*(1+flutter)+bent
    xx=x+dx*t+uz*across;zz=z+dz*t-ux*across
    if axis=='x':
        boundary=s.lower_edge(zz,side);over=np.maximum(0,side*(xx-boundary)+.0013)
        yy=s.pent(np.stack((zz,xx-side*over),axis=-1))-over*(.65+.36*t)
    else:
        xx=np.clip(xx,s.rake(zz,-1)+.0018,s.rake(zz,1)-.0018)
        boundary=s.edge(xx,side);over=np.maximum(0,side*(zz-boundary)+.0013)
        yy=s.y(xx,zz-side*over)-over*(.38+.52*t)
        # A rake lip can be nearly vertical on the imported low-poly surface.
        # Continue from an inboard ray hit instead of stretching a leaf down the wall.
        inner=s.y(xx*.91,zz-side*over)
        yy=np.maximum(yy,inner-.021-over*(.38+.52*t))
    yy+=lift+.0026*np.sin(t*np.pi*.88)+(1-np.abs(lat-.10))*width*rng.uniform(.13,.38)
    yy+=rng.uniform(-1.,1.)*.27*width*lat*t*t - droop*np.clip(over/.018,0,1)**1.4
    # An asymmetrically torn end, with a folded tip still visible from beneath.
    torn=rng.uniform(-.13,.13)*length*t**5*(lat+.20)
    xx+=ux*torn;zz+=uz*torn;yy-=.27*np.abs(torn)
    pts=np.column_stack((xx.ravel(),yy.ravel(),zz.ravel()))
    cell=rng.integers(4);u=(cell+.012+.976*(lat.ravel()+1)/2)/4
    uv=np.column_stack((u,.008+.983*t.ravel()))
    part.patch(pts,uv,grid_tris(5,4),roof_color(s,x+dx*.46,z+dz*.46,rng))


def project_albedo(s,parts,atlas):
    # Every physical sheet receives its own chart sampled at *its actual location*.
    # This preserves the scale and orientation of the original hand-woven roof
    # texture; repeating a little photograph across every blade makes bad moiré.
    total=sum(len(part.patches) for part in parts);cols=48;cw,ch=38,62
    th=((total+cols-1)//cols)*ch;tw=cols*cw;out=np.zeros((th,tw,4),'u1')
    py,px=np.mgrid[0:ch,0:cw];uu=np.clip((px-1)/(cw-3),0,1);vv=np.clip((py-1)/(ch-3),0,1);count=0
    for part in parts:
        ps=np.asarray(part.positions);old_uv=np.asarray(part.uv);part.world_uv=np.zeros_like(old_uv)
        for first,ny,nx in part.patches:
            chosen=slice(first,first+nx*ny);pos=ps[chosen].reshape(ny,nx,3);tex=old_uv[chosen].reshape(ny,nx,2)
            sy=vv*(ny-1);sx=uu*(nx-1)
            j=np.minimum(sy.astype(int),ny-2);i=np.minimum(sx.astype(int),nx-2)
            fy=(sy-j)[:,:,None];fx=(sx-i)[:,:,None]
            def interp(arr):
                return (arr[j,i]*(1-fx)+arr[j,i+1]*fx)*(1-fy)+(arr[j+1,i]*(1-fx)+arr[j+1,i+1]*fx)*fy
            coords=interp(pos);grain_uv=interp(tex)
            photo=atlas[np.uint32(np.clip(grain_uv[:,:,1],0,.999999)*atlas.shape[0]),np.uint32(np.clip(grain_uv[:,:,0],0,.999999)*atlas.shape[1])]
            xx,zz=coords[:,:,0],coords[:,:,2]
            pent=abs(xx.mean())>.44 and coords[:,:,1].mean()<.395 and abs(zz.mean())<.34
            measured,rgb,ok=s.shot(xx,zz,.395 if pent else 1.)
            valid=ok&(np.abs(measured-coords[:,:,1])<.05)
            if not valid.all():
                if valid.any():rgb=rgb[tuple(distance_transform_edt(~valid,return_distances=False,return_indices=True))]
                else:rgb=s.rgb_at(xx,zz)
            # Robbed fibre tips expose slightly paler undersides along the rain edge.
            toned=.78*rgb.astype('f4')+.22*photo[:,:,:3].astype('f4')
            tile=np.concatenate((np.uint8(np.clip(toned*(.99+.032*vv[:,:,None]),0,255)),photo[:,:,3:4]),axis=2)
            col=count%cols;row=count//cols;out[row*ch:(row+1)*ch,col*cw:(col+1)*cw]=tile
            vtxu,vtxv=np.meshgrid(np.linspace(0,1,nx),np.linspace(0,1,ny))
            part.world_uv[chosen]=np.column_stack(((col*cw+1.5+vtxu.ravel()*(cw-3))/tw,(row*ch+1.5+vtxv.ravel()*(ch-3))/th))
            count+=1
    return encoded(out,'PNG')


def split_hanging_ends(eaves):
    """Continue some exposed lower leaflets into irregular, folded ribbon tips."""
    rng = np.random.default_rng(60819)
    pos = np.asarray(eaves.positions)
    detail = np.asarray(eaves.uv)
    atlas = np.asarray(eaves.world_uv)
    new_uv = []
    for first, rows, columns in eaves.patches:
        if rng.random() > .72:
            continue
        end = first + (rows-1)*columns
        # Each group stays attached to the last course. The fold follows the
        # actual fall line and inherits the colour of that particular patch.
        for s in rng.choice([.19,.47,.76],size=rng.integers(1,4),replace=False):
            col = min(int(s*(columns-1)), columns-2)
            a = end + col
            f = s*(columns-1)-col
            axis = pos[a+1] - pos[a]
            axis /= max(np.linalg.norm(axis), 1.e-8)
            anchor = pos[a]*(1-f) + pos[a+1]*f
            prev = pos[a-columns]*(1-f) + pos[a+1-columns]*f
            forward = anchor - prev
            forward[1] = 0.
            forward /= max(np.linalg.norm(forward), 1.e-8)
            length = rng.uniform(.009,.026)
            width = min(np.linalg.norm(pos[end+columns-1]-pos[end])*.09, rng.uniform(.00065,.00155))
            hook = rng.uniform(-.28,.28)*length
            uv0 = atlas[a]*(1-f)+atlas[a+1]*f
            uv1 = detail[a]*(1-f)+detail[a+1]*f
            # Sample further up the same leaf so the frayed end stays opaque.
            uv0 += .32*(atlas[a-columns]-atlas[a])
            uv1[1] = .43
            base = len(eaves.positions)
            for t in (0., .28, .62, 1.):
                center = (anchor-forward*.00075 + forward*length*(.52*t+.16*np.sin(np.pi*t)) +
                          axis*hook*t*t + [0, -.0004-length*(.31*t+.69*t*t), 0])
                envelope = width*(1.-.96*t*t)
                for lateral in (-1., 0., 1.):
                    curl = envelope*(1.-abs(lateral))*(.4+.3*t)
                    eaves.positions.append(center + axis*(envelope*lateral) + [0,curl,0])
                    new_uv.append(uv0 + (atlas[a+1]-atlas[a])*.09*lateral -
                                  (atlas[a-columns]-atlas[a])*.16*t)
                    eaves.uv.append(uv1 + [.003*lateral,.22*t])
                    eaves.shade.append(eaves.shade[a])
            faces = np.asarray(grid_tris(4,3), dtype=int) + base
            pp = np.asarray(eaves.positions[base:])
            if np.cross(pp[1]-pp[0],pp[3]-pp[0])[1] < 0:
                faces = faces[:,[0,2,1]]
            eaves.indices.extend(faces)
    eaves.world_uv = np.concatenate((atlas, np.asarray(new_uv)))


def build_overlay(s):
    rng=np.random.default_rng(18792);scene=Scene();mat,fibres=thatch_material(scene,s)
    planes=Part();eaves=Part();rakes=Part();caps=Part()
    for side,rows in [(-1,7),(1,6)]:
        for row in range(rows):
            fraction=(row+.81)/rows
            # Each tied bundle fans from its own centre. Drift along the course and
            # missing patches reveal the old underlying roof between repaired leaves.
            x=-.442+rng.uniform(0,.015)
            while x<.443:
                gap=rng.uniform(.035,.076);xc=x+gap*.47
                drift=.012*np.sin(xc*12+row*.86)+.005*np.cos(31*xc-row)
                end=s.ridge(xc)+(s.edge(xc,side)-s.ridge(xc))*fraction+drift
                if rng.random()>.26 and abs(xc)<abs(s.rake(end,1 if xc>0 else -1))-.008:
                    count=rng.integers(4,8);lean=rng.uniform(-.014,.014)
                    for k in range(count):
                        local=(k/(count-1)-.5)*gap*rng.uniform(.81,1.02)
                        tip=end+side*rng.uniform(-.009,.009)
                        length=rng.uniform(.051,.091)
                        start=tip-side*length
                        if (start-s.ridge(xc))*side<.009:start=s.ridge(xc)+side*.009
                        if abs(tip-start)>.022:
                            sheet(planes,s,rng,xc+local*.65,start,lean+local*.42,tip-start,rng.uniform(.0031,.0057),'z',side,rng.uniform(.0014,.0038),.001)
                x+=gap
        # Terminal eave bundles: alternate short compressed areas, broken gaps and
        # occasional longer weather-beaten ends rather than a uniform straw curtain.
        x=-.438
        while x<.439:
            gap=rng.uniform(.021,.054);xc=x+gap*.42;lean=rng.uniform(-.015,.015)
            tail=rng.uniform(.004,.016)+.004*np.sin(18*xc+.9)
            if rng.random()<.16:tail*=.36
            n=rng.integers(4,7)
            for k in range(n):
                loc=(k/(n-1)-.5)*gap
                px=xc+loc;edge=s.edge(px,side);length=rng.uniform(.043,.076)
                end=edge+side*(tail+rng.uniform(-.004,.008))
                sheet(eaves,s,rng,px-loc*.28,end-side*length,lean+loc*.24,side*length,rng.uniform(.0028,.0061),'z',side,rng.uniform(.0016,.0039),rng.uniform(.003,.009))
            x+=gap*rng.uniform(.93,1.28)
    for side in [-1,1]:
        # Rake-edge weather cap: overlapping bundles curve on the real gable
        # break, so no strips fall down the near-vertical gable face.
        for slope in [-1,1]:
            z=.034+slope*.014
            while (z-s.edge(0,slope))*slope<-.025:
                width=rng.uniform(.008,.015);length=rng.uniform(.027,.055)
                end=slope*min(slope*z+length,slope*s.edge(0,slope)-.004)
                ts=np.linspace(z,end,5);xedge=s.rake(ts,side)
                lat=np.array([-.95,-.32,.28,.82]);x=xedge[:,None]+side*(lat[None,:]*width-.0085)
                zz=np.broadcast_to(ts[:,None],x.shape)
                height=s.y(x,zz)
                # Extrapolate the 1–3cm lip outwards from the last roof hit.
                inner=np.maximum(s.y(xedge-side*.0085,ts),s.y(xedge*.87,ts)-.017)
                height=np.maximum(height,inner[:,None]-(lat[None,:]+1)*width*.58)
                height+=.0028+width*.29*(1.-abs(lat))[None,:]
                cell=rng.integers(4);uu=np.tile((cell+.5+.46*lat)/4,(len(ts),1))
                vv=np.broadcast_to(np.linspace(.028,.96,len(ts))[:,None],x.shape)
                rakes.patch(np.stack((x,height,zz),axis=-1).reshape(-1,3),np.column_stack((uu.ravel(),vv.ravel())),grid_tris(5,4),roof_color(s,float(xedge[2]-.011*side),ts[2],rng))
                z+=slope*rng.uniform(.017,.029)
        # The shallow pent roof beneath each gable also sheds rain laterally.
        z=-.323
        while z<.227:
            gap=rng.uniform(.024,.049);n=rng.integers(3,6)
            for k in range(n):
                zz=z+gap*k/n;ex=s.lower_edge(zz,side);end=ex+side*rng.uniform(.004,.012)
                length=rng.uniform(.023,.041)
                sheet(eaves,s,rng,end-side*length,zz,side*length,rng.uniform(-.009,.009),rng.uniform(.0026,.0051),'x',side,rng.uniform(.001,.0028),.005)
            z+=gap*rng.uniform(.90,1.3)
    # Folded saddles laid crosswise over the existing crest. Asymmetric flaps follow
    # both slopes and overlap in X to break the former single machine-straight ridge.
    x=-.435
    while x<.433:
        width=min(rng.uniform(.020,.032),.436-x)
        if width<.006:break
        xx,rows=np.meshgrid(x+np.array([0,.26,.57,.82,1.])*width,np.linspace(-1,1,9))
        spread=np.where(rows<0,rng.uniform(.017,.025),rng.uniform(.017,.026))
        zz=s.ridge(xx)+rows*spread+.0014*np.sin(11*rows+xx*31)
        yy=np.maximum(s.y(xx,zz),s.y(np.clip(xx,-.414,.414),zz)-.015)+.003+.0032*(1-rows**2)+.0011*np.sin((xx-x)/width*np.pi)
        xx+=.0034*rows+.0012*np.sin(rows*5.7)*((xx-x)/width-.5)
        cell=rng.integers(4);u=(cell+np.tile(np.linspace(.014,.986,5),(9,1)))/4.;v=.018+.960*(rows+1)/2
        caps.patch(np.stack((xx,yy,zz),axis=-1).reshape(-1,3),np.column_stack((u.ravel(),v.ravel())),grid_tris(9,5),roof_color(s,x+width*.5,s.ridge(x),rng))
        x+=width*rng.uniform(.67,.86)
        if rng.random()<.22:x+=rng.uniform(.009,.018)
    color=project_albedo(s,[planes,eaves,rakes,caps],fibres)
    split_hanging_ends(eaves)
    tex=scene.texture('Individual nipa sheets · projected Tripo albedo and torn fibres',color,'image/png')
    scene.d['materials'][mat]['pbrMetallicRoughness']['baseColorTexture']={'index':tex}
    counts={}
    for name,part in [('Nipa · overlapping roof courses',planes),('Nipa · folded and torn eave tips',eaves),('Nipa · gable rake caps',rakes),('Nipa · overlapping ridge saddles',caps)]:
        counts[name]=part.export(scene,mat,name)
    scene.d['asset']['extras']={'source':'Original architectural detail fitted to normalized Tripo house; based on measured roof surface and roof albedo. Overlay uses house-local coordinates.','fittedTo':'Nha_La_LOD.glb','worldTransform':{'translation':[-4,.992,-3],'scale':[8,8,8]}}
    return scene,counts


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--house',type=Path,default=ROOT/'Models'/'Nha_La_LOD.glb')
    parser.add_argument('--out',type=Path,default=QA/'house-refinement'/'roof.glb')
    args=parser.parse_args()
    surface=RoofSurface(args.house);out,counts=build_overlay(surface);out.save(args.out)
    print(args.out, args.out.stat().st_size, sum(counts.values()), counts,flush=True)
