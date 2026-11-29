"""Trace and articulate the individual photographed leaves of the bần LOD0 spray.

Coordinates below are measured on the 720 x 715 embedded photograph. Clean
blades supply the texture for portions obscured by a neighbouring leaf. The
close material uses one isolated cutout atlas and the same shader and draw
slots as the outer canopy.
"""
import argparse
from pathlib import Path
import struct
import sys
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, map_coordinates
from scipy.interpolate import CubicSpline
from woody_leaf_petioles import pin_stems


SIZE = np.array([720., 715.])
# Visible petiole and tip of each complete photographic donor.
SAMPLES = {
    'warm': ((401,529),(475,608)), 'olive': ((396,520),(462,407)),
    'dark': ((185,406),(60,464)), 'silver': ((586,484),(683,538)),
    'small': ((250,465),(271,390)), 'stripe': ((416,155),(512,91)),
    'young': ((142,181),(164,140)), 'turned': ((613,260),(684,348)),
}
# The fork paths include the attachment of every visible blade. Each tuple is
# x, y, local photographed twig half-width. Each fork begins on its parent.
PATHS = [
 [(280,712,8),(284,649,7),(302,566,6),(304,524,5),(323,441,4),(333,405,4),(351,358,4),(374,309,3.4),(394,225,3),(399,219,2.7),(412,157,2.5),(403,110,2),(392,80,1.5),(386,58,1),(376,45,.7)],
 [(302,566,5),(396,526,4),(463,515,3),(500,514,3),(580,483,2.8),(597,467,2),(632,448,2),(646,425,1.2)],
 [(304,524,4.5),(250,474,3.4),(247,464,2.8),(187,406,3),(149,344,2.4),(139,306,2),(120,290,1.5),(132,250,1.7),(140,222,1.5),(143,192,1.1),(144,181,.8)],
 [(333,405,3.7),(314,392,2.9),(284,368,2.5),(251,338,2.4),(210,283,1.8),(197,259,1)],
 [(333,405,3.1),(429,358,2.5),(487,338,2),(528,315,1.8),(568,291,1.6),(576,281,1.4),(606,254,1.2),(617,239,.8)],
 [(394,225,2.7),(364,202,2.1),(326,165,1.8),(310,150,1.2)],
]
# base, visible tip, photographic appearance, width relative to the donor.
# Some points use short petioles to reach their parent fork.
LEAVES = [
 (396,526,459,408,'olive',1.00),(401,529,476,610,'warm',1.00),
 (463,515,479,415,'small',.66),(501,511,484,398,'silver',.50),
 (500,514,570,610,'turned',.70),(510,510,585,437,'stripe',.65),
 (500,514,599,449,'dark',.76),(580,483,685,538,'silver',1.00),
 (580,482,570,398,'olive',.91),(580,479,615,436,'small',.70),
 (632,448,717,461,'young',1.12),(630,449,686,422,'small',1.21),
 (636,442,689,396,'young',1.23),(632,446,599,386,'young',.87),
 (618,457,610,404,'olive',.68),
 (249,474,141,509,'silver',.79),(250,465,271,390,'small',1.00),
 (185,405,62,466,'dark',1.0),(181,408,55,411,'olive',.53),
 (149,344,39,382,'turned',.60),(149,344,87,338,'silver',.82),
 (151,345,126,401,'dark',.92),(161,350,220,327,'silver',1.05),
 (137,309,176,308,'dark',.81),(123,290,5,225,'dark',1.08),
 (128,284,163,243,'warm',.78),(140,221,96,164,'stripe',1.04),
 (141,222,194,184,'olive',1.13),(144,182,165,140,'young',1.00),
 (144,177,115,120,'young',.95),
 (251,339,182,377,'olive',1.16),(253,337,289,230,'olive',1.11),
 (255,343,286,365,'silver',.9),(281,366,320,338,'silver',.81),
 (287,371,244,379,'dark',.85),(313,392,324,346,'small',.65),
 (210,282,134,219,'silver',.90),(209,281,240,179,'silver',1.04),
 (207,280,169,289,'dark',.78),
 (429,358,448,304,'small',1.04),(487,338,559,398,'silver',1.16),
 (487,338,474,258,'silver',.94),(528,315,507,257,'olive',1.20),
 (569,289,556,165,'olive',.98),(568,292,651,329,'dark',.78),
 (572,291,648,300,'olive',.62),(611,260,686,350,'turned',1.00),
 (611,253,685,228,'young',1.10),(611,248,656,202,'olive',.72),
 (609,248,603,198,'young',.90),(618,235,648,184,'young',.95),
 (374,308,315,216,'silver',.92),(374,306,461,301,'dark',1.12),
 (371,304,338,250,'dark',.91),(389,257,454,254,'turned',.36),
 (397,225,481,183,'olive',.83),(395,224,325,191,'silver',.74),
 (326,165,266,135,'olive',1.05),(327,164,329,79,'small',1.25),
 (310,149,229,130,'stripe',.87),(326,161,301,123,'young',.61),
 (410,156,359,108,'olive',.68),(416,155,512,90,'stripe',1.00),
 (403,110,459,39,'olive',.88),(395,80,439,42,'young',.66),
 (386,58,415,3,'young',.81),(385,56,363,8,'young',.93),
 (379,59,326,27,'young',1.25),
]


def vec(a):
    return np.asarray(a, dtype=float)


def perpendicular(a):
    return np.array([-a[1], a[0]])


def triangles_ccw(p, faces):
    result = []
    for i,j,k in faces:
        a, b = p[j]-p[i], p[k]-p[i]
        det = a[0]*b[1]-a[1]*b[0]
        if abs(det) < 1e-7:
            continue
        result.append((i,j,k) if det>0 else (i,k,j))
    return result


ATLAS = 1024
TILE = 112
# The mask follows the donor's border and excludes adjacent leaves and stems.
BORDERS = {
 'warm': [(402,530),(414,531),(437,533),(458,543),(475,563),(483,586),(482,605),(472,616),(455,621),(436,616),(421,603),(411,583),(408,551)],
 'olive': [(396,523),(391,503),(391,473),(397,450),(410,429),(428,415),(444,411),(464,407),(474,415),(478,438),(475,460),(464,484),(448,499),(431,507),(410,515)],
 'dark': [(184,406),(167,420),(160,433),(143,444),(123,455),(99,469),(76,477),(60,476),(55,466),(56,437),(66,416),(83,400),(102,391),(124,386),(150,388),(168,398)],
 'silver': [(587,484),(611,477),(630,473),(651,478),(673,493),(685,509),(691,526),(688,543),(676,548),(659,544),(641,535),(620,517),(607,501)],
 'small': [(249,462),(236,450),(230,437),(229,419),(233,401),(244,389),(257,386),(272,389),(281,400),(281,416),(275,434),(260,450)],
 'stripe': [(417,155),(427,139),(433,120),(445,105),(465,95),(488,90),(505,86),(518,91),(523,103),(519,121),(509,138),(499,153),(482,161),(463,162),(438,159)],
 'young': [(144,181),(146,165),(151,152),(159,143),(169,139),(173,142),(173,154),(168,165),(158,174)],
 'turned': [(613,260),(629,260),(648,272),(664,289),(679,312),(691,332),(694,349),(690,359),(680,356),(667,345),(651,329),(635,310),(626,289)]
}


def reference(project):
    sys.path.insert(0,str(project.parent/'MuaQuaBenSong_SinhCanh/Vegetation/Source'))
    from finish_lods import read_model
    doc,blob,_=read_model(project/'Assets/MuaQuaBenSong/Art/Vegetation/ban_chua.glb')
    mat=next(m for m in doc['materials'] if m['name']=='Bần · twigs and broad foliage')
    idx=mat['pbrMetallicRoughness']['baseColorTexture']['index']
    view=doc['bufferViews'][doc['images'][doc['textures'][idx]['source']]['bufferView']]
    start=view.get('byteOffset',0)
    return np.asarray(Image.open(BytesIO(blob[start:start+view['byteLength']])).convert('RGBA'))


def clean_samples(raw):
    result={}
    for key,outline in BORDERS.items():
        p=vec(outline+[outline[0]])
        spline=CubicSpline(np.arange(len(p)),p,bc_type='periodic')
        path=spline(np.arange(0,len(outline),.10))
        mask=Image.new('L',tuple(SIZE.astype(int)*2))
        ImageDraw.Draw(mask).polygon([tuple(v) for v in path*2],fill=255)
        mask=np.asarray(mask.resize(tuple(SIZE.astype(int)),Image.Resampling.LANCZOS))/255.
        result[key]=np.minimum(raw[:,:,3]/255.,mask)
    return result


def pixels(channel, xy):
    return map_coordinates(channel.astype(float), [xy[...,1],xy[...,0]],order=1,mode='nearest')


def connected_blade(alpha, longitudinal, lateral):
    """Keep one blade silhouette and extend its petiole to the mesh hinge."""
    components,count=label(alpha>.36,np.ones((3,3),dtype='u1'))
    if not count: raise ValueError('A source blade has no visible surface.')
    area=np.bincount(components.ravel());area[0]=0
    main=components==np.argmax(area)
    root=np.unravel_index(np.argmin(longitudinal**2+lateral**2),alpha.shape)
    if not main[root]:
        ys,xs=np.where(main)
        closest=np.argmin((xs-root[1])**2+(ys-root[0])**2)
        link=Image.new('L',alpha.shape[::-1])
        ImageDraw.Draw(link).line([root[::-1],(xs[closest],ys[closest])],fill=255,width=3)
        stalk=gaussian_filter(np.asarray(link)/255.,.45)
        alpha=np.maximum(alpha,stalk)
        main|=stalk>.36
    # Preserve alpha antialiasing within a texel of the retained outline.
    return alpha * np.clip(1.7-distance_transform_edt(~main),0,1)


def photographed_regions(raw, samples):
    """Recover the visible parts of each traced blade from the original composite."""
    labels=np.full(raw.shape[:2],-1,dtype=np.int16)
    best=np.full(raw.shape[:2],np.inf)
    for k,(x,y,tx,ty,key,width) in enumerate(LEAVES):
        base,tip=vec((x,y)),vec((tx,ty))
        span=tip-base;length2=span@span
        margin=.65*np.sqrt(length2)+6
        lo=np.maximum(0,np.floor(np.minimum(base,tip)-margin)).astype(int)
        hi=np.minimum(SIZE,np.ceil(np.maximum(base,tip)+margin)).astype(int)
        xx,yy=np.meshgrid(np.arange(lo[0],hi[0]),np.arange(lo[1],hi[1]))
        delta=np.stack([xx-x,yy-y],axis=-1)
        lon=delta@span/length2;lat=delta@perpendicular(span)/length2
        first,last=SAMPLES[key]; axis=vec(last)-vec(first)
        donor=vec(first)+lon[...,None]*axis+lat[...,None]*perpendicular(axis)/width
        silhouette=pixels(samples[key],donor)>.45
        outside,near=distance_transform_edt(~silhouette,return_indices=True)
        inside=distance_transform_edt(silhouette)
        colour=np.stack([pixels(raw[:,:,c],donor) for c in range(3)],axis=-1)
        colour=colour[near[0],near[1]]
        y0,y1=lo[1],hi[1];x0,x1=lo[0],hi[0]
        observed=raw[y0:y1,x0:x1,:3].astype(float)
        score=outside-.22*inside+.034*np.linalg.norm(colour-observed,axis=-1)
        score+=1.2*np.abs(lon-.52)
        local=best[y0:y1,x0:x1]
        use=score<local
        local[use]=score[use];labels[y0:y1,x0:x1][use]=k
    green=raw[:,:,1].astype(float)-raw[:,:,0]>.022*raw[:,:,1]
    labels[(raw[:,:,3]<80)|(~green)|(best>27.)]=-1
    return labels


def template(raw):
    vertices, triangles = [], []
    atlas=np.zeros((ATLAS,ATLAS,4),dtype='u1')
    samples=clean_samples(raw)
    labels=photographed_regions(raw,samples)
    branch_points = []
    def append(coords, texture, base, tip, flex, depth, faces):
        first = len(vertices)
        for p, uv, w, lift in zip(coords,texture,flex,depth):
            vertices.append([*(p/SIZE),*uv,*(base/SIZE),*(tip/SIZE),w,lift])
        triangles.extend((first+i,first+j,first+k) for i,j,k in triangles_ccw(coords,faces))

    # Textured ribbons follow the actual fork in the photograph; inactive
    # articulation leaves the small woody anatomy on its original spray.
    def ribbon(path):
        pos = np.asarray(path)[:,:2]
        verts=[]
        for i,(x,y,r) in enumerate(path):
            axis = pos[min(i+1,len(pos)-1)]-pos[max(0,i-1)]
            side = perpendicular(axis)/np.linalg.norm(axis)
            verts.extend([pos[i]-r*side,pos[i]+r*side])
        verts=vec(verts)
        faces=[f for i in range(len(pos)-1) for f in ((2*i,2*i+1,2*i+2),(2*i+1,2*i+3,2*i+2))]
        return verts,faces

    # Texture the woody ribbons from a clean strip on the photographed twig.
    xx,yy=np.meshgrid(np.arange(192),np.arange(128))
    y=702.-yy/127*43.
    x=280.5+(702.-y)*.073+(xx/191-.5)*8.
    source=np.stack([x,y],axis=-1)
    rgb=np.stack([pixels(raw[:,:,c],source) for c in range(3)],axis=-1)
    atlas[896:1024,768:960,:3]=rgb.astype('u1')
    atlas[896:1024,768:960,3]=255

    def twig_uv(count):
        return vec([((775 if i%2==0 else 952)/ATLAS,(916+((i//2)%4)*29)/ATLAS) for i in range(count)])

    for fork,path in enumerate(PATHS):
        pos=np.asarray(path)[:,:2]
        branch_points.extend(zip(pos[:-1],pos[1:]))
        verts,faces=ribbon(path)
        # Unwrap each curved twig from its actual source pixels. The six
        # narrow strips occupy spare space below the blade tiles.
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pos,axis=0),axis=1))]
        distances=np.linspace(0,arc[-1],720)
        left=np.stack([np.interp(distances,arc,verts[::2,c]) for c in (0,1)],axis=-1)
        right=np.stack([np.interp(distances,arc,verts[1::2,c]) for c in (0,1)],axis=-1)
        strip=left+np.linspace(0,1,16)[:,None,None]*(right-left)
        rgb=np.stack([pixels(raw[:,:,c],strip) for c in range(3)],axis=-1)
        row=898+fork*20
        atlas[row:row+16,2:722,:3]=np.uint8(np.clip(rgb,0,255))
        atlas[row:row+16,2:722,3]=255
        uvs=np.column_stack((np.repeat(2.5+719*arc/arc[-1],2),
                             np.tile((row+.5,row+15.5),len(pos))))/ATLAS
        append(verts,uvs,vec((0,0)),vec((0,0)),[-1]*len(verts),[0]*len(verts),faces)

    for index,(x,y,tx,ty,sample,width) in enumerate(LEAVES):
        base, tip=vec((x,y)),vec((tx,ty))
        closest=None
        for a,b in branch_points:
            p=a+np.clip(np.dot(base-a,b-a)/np.dot(b-a,b-a),0,1)*(b-a)
            if closest is None or np.linalg.norm(base-p)<np.linalg.norm(base-closest):
                closest=p
        if np.linalg.norm(closest-base)>.6:
            # Map small stalks onto a continuous, clean strip from the basal twig.
            verts,faces=ribbon([(*closest,1.2),(*base,.9)])
            append(verts,twig_uv(4),vec((0,0)),vec((0,0)),[-1]*4,[0]*4,faces)

        ref,end=SAMPLES[sample];ref,end=vec(ref),vec(end)
        axis=end-ref;length2=np.dot(axis,axis)
        photo=vec(BORDERS[sample])
        along=(photo-ref)@axis/length2
        across=(photo-ref)@perpendicular(axis)/length2
        lo=min(-.025,along.min()-.045);hi=max(1.025,along.max()+.045)
        left,right=across.min()-.055,across.max()+.055
        span=tip-base; span2=span@span
        y,x=np.where(labels==index)
        if len(x):
            rel=np.column_stack((x,y))-base
            observed_l=rel@span/span2
            observed_s=rel@perpendicular(span)/(width*span2)
            hi=max(hi,min(1.48,np.percentile(observed_l,99.8)+.035))
            left=min(left,max(-.85,np.percentile(observed_s,.2)-.03))
            right=max(right,min(.85,np.percentile(observed_s,99.8)+.03))
        pad=4
        tile_origin=vec((index%9*TILE,index//9*TILE))
        ix,iy=np.meshgrid(np.arange(TILE),np.arange(TILE))
        u=(ix-pad)/(TILE-1-2*pad)
        v=(iy-pad)/(TILE-1-2*pad)
        l=lo+u*(hi-lo);s=left+v*(right-left)
        donor=ref+l[...,None]*axis+s[...,None]*perpendicular(axis)
        world=base+l[...,None]*span+width*s[...,None]*perpendicular(span)
        a=pixels(samples[sample],donor)
        # Keep the leaf's own pigmentation where visible. The intact donor
        # restores what the original camera could not see behind another blade.
        rea=pixels(raw[:,:,3],world)/255.
        old=np.stack([pixels(raw[:,:,c],world) for c in range(3)],axis=-1)
        dye=np.stack([pixels(raw[:,:,c],donor) for c in range(3)],axis=-1)
        chroma=np.linalg.norm(old-dye,axis=-1)
        own=pixels((labels==index).astype(float),world)
        confidence=gaussian_filter(rea*np.clip(1-(chroma/110.)**2,0,1),1.5)
        confidence=np.maximum(confidence*.55,gaussian_filter(own,1.1))
        dye+=confidence[...,None]*(old-dye)
        # Feed the visible mask into the blade and reconstruct the hidden
        # section underneath adjacent leaves. Keep a narrow midrib corridor at
        # its base so an oblique/pale blade stays joined to its petiole.
        soft_own=gaussian_filter(own,.85)
        corridor=np.clip(1-np.abs(s)/.026,0,1)*((l>=-.008)&(l<.40))
        a=np.maximum.reduce([a*np.clip(np.maximum(rea,gaussian_filter(rea,2.5))*1.65,0,1),
                             np.minimum(rea,np.clip(soft_own*1.65,0,1)),corridor])
        a=connected_blade(a,l,s)
        inside=a>.35
        if not inside.any(): raise ValueError(f'Empty blade tile {index}')
        _,nearest=distance_transform_edt(~inside,return_indices=True)
        build=np.clip(dye,0,255).astype('u1')
        build[~inside]=build[nearest[0][~inside],nearest[1][~inside]]
        tx,ty=tile_origin.astype(int)
        atlas[ty:ty+TILE,tx:tx+TILE,:3]=build
        atlas[ty:ty+TILE,tx:tx+TILE,3]=np.uint8(np.clip(a,0,1)*255)
        # The five-vertex card shares its root with the petiole. The alpha
        # outline and asymmetric camber give the blade its curved shape.
        edge=.025
        coords=vec([[0.,0.],[edge,left],[hi,left],[hi,right],[edge,right]])
        uvs=np.column_stack(((coords[:,0]-lo)/(hi-lo),(coords[:,1]-left)/(right-left)))
        uvs=(tile_origin+pad+.5+uvs*(TILE-1-2*pad))/ATLAS
        flex=np.clip(coords[:,0],0,1)
        depth=.085*np.sin(index*2.39996+.52)*flex+.055*np.abs(coords[:,1])*np.minimum(1,flex*4)
        points=base+coords[:,:1]*span+width*coords[:,1:]*perpendicular(span)
        append(points,uvs,base,tip,flex,depth,[(0,1,4),(1,2,4),(2,3,4)])
    vertices,triangles=pin_stems(np.asarray(vertices,dtype='<f4'),
                                 np.asarray(triangles,dtype='<u2'),SIZE)
    return vertices,triangles,atlas


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/
                        'Assets/MuaQuaBenSong/Art/Vegetation/Canopy/BanIndividualSprays.banleaves')
    args=parser.parse_args()
    v,t,atlas=template(reference(Path(__file__).resolve().parents[1]))
    args.output.write_bytes(b'BLAD'+struct.pack('<IIII',1,len(v),len(t),len(LEAVES))+v.tobytes()+t.tobytes())
    Image.fromarray(atlas).save(args.output.with_name('BanIndividualLeaves.png'),optimize=True)
    print(f'{len(LEAVES)} independent leaves, {len(v)} vertices, {len(t)} triangles per spray')


if __name__=='__main__':
    main()
