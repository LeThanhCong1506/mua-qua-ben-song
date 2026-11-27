"""Unwrap the exposed woodwork at walking scale, retaining the Tripo model and its baked shadows."""
from copy import deepcopy
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from bake_house_occlusion import accessor


# The post axes were surveyed on the original Tripo model (metres).
POSTS = [(-7.12,-.21,.17),(-4.378,-.133,.16),(-.837,-.22,.17),
         (-7.15,-1.26,.13),(-4.38,-1.27,.13),(-2.77,-1.27,.115),(-.80,-1.26,.15),
         (-.80,-5.66,.19),(-7.15,-5.66,.19)]
BOARD_STRIPS = [(.029,.112),(.153,.228),(.276,.348),(.401,.452),(.502,.551),
                (.607,.667),(.715,.772),(.833,.875),(.926,.970)]
# Axis of the grain, centre of the exterior face, longitudinal extent, height range.
# Rails run between the measured wall panels. The lower fascia continues around the floor.
RAILS = [
    ('x',-1.21,-7.24,-.70,1.65,1.779), ('x',-1.21,-7.24,-.70,2.265,2.362),
    ('x',-1.21,-7.24,-.70,2.695,2.778), ('x',-1.21,-7.24,-.70,3.466,3.654),
    ('z',-.72,-5.77,-.11,1.416,1.784), ('z',-.72,-5.65,-1.27,2.327,2.437),
    ('z',-.72,-5.65,-1.27,2.719,2.818), ('z',-.72,-5.65,-1.27,3.472,3.64),
    ('z',-7.24,-5.77,-.11,1.416,1.775), ('x',-5.77,-7.25,-.69,1.416,1.775),
]
SIDE_STILES = [(-3.795,.090),(-3.151,.069),(-2.463,.072)]
SIDE_LOUVERS = np.array([2.42,2.523,2.603,2.684,2.756,2.833,2.908,2.977,
                         3.056,3.132,3.214,3.293,3.365,3.486])


def classify(center,face):
    x,y,z = center.T
    nx,ny,nz = face.T
    member = np.full(len(x),-1)
    side = np.zeros(len(x),dtype=int)
    for index,(cx,cz,radius) in enumerate(POSTS):
        post = ((x-cx)**2+(z-cz)**2 < radius**2)&(y>1.)&(y<3.56)&(abs(ny)<.73)
        member[post] = index
        # Project on each hewn face along the grain. The source wrap lies on
        # the arrises, where the geometry and grain direction already turn.
        side[post] = np.where(abs(nz[post])>=abs(nx[post]),np.where(nz[post]>0,0,2),
                              np.where(nx[post]>0,1,3))
    stair = (member<0)&(x>-7.25)&(x<-.69)&(z>-.43)&(z<.55)&(y<1.74)&(y>1.005)&(abs(nz)>.48)&(abs(ny)<.75)
    member[stair] = len(POSTS)+np.argmin(abs(y[stair,None]-[1.106,1.37,1.62]),axis=1)
    lintel = (member<0)&(z>-.42)&(z<-.065)&(y>3.46)&(y<3.66)&(x>-7.24)&(x<-.71)&(abs(nz)>.49)
    member[lintel] = len(POSTS)+3
    for index,(axis,depth,lo,hi,bottom,top) in enumerate(RAILS):
        along,across,across_normal=(x,z,nz) if axis=='x' else (z,x,nx)
        rail=(member<0)&(abs(across-depth)<.10)&(along>lo)&(along<hi)&(y>bottom)&(y<top)
        member[rail]=len(POSTS)+4+index
        side[rail]=(abs(ny[rail])>abs(across_normal[rail])).astype(int)
    # The side shutter is original Tripo geometry. Its inclined blades and rebate
    # occupy the same depth band as the wall rails, so unwrap the entire casement.
    window=(abs(x+.755)<.13)&(z> -3.90)&(z< -2.38)&(y>2.34)&(y<3.53)
    window_start=len(POSTS)+4+len(RAILS)
    member[window]=window_start+np.argmin(abs(y[window,None]-SIDE_LOUVERS),axis=1)
    side[window]=0
    for index,(center_z,half_width) in enumerate(SIDE_STILES):
        lower=2.34 if index==1 else 1.68
        stile=(abs(x+.75)<.135)&(abs(z-center_z)<half_width)&(y>lower)&(y<3.56)
        member[stile]=window_start+len(SIDE_LOUVERS)+index
        side[stile]=0
    return member,side


def soften_tool_marks(pos,normal,tri):
    # Blend only between nearby, similarly directed normals. A carved joint or
    # hard arris keeps a different normal than its neighbouring broad face.
    vertex=np.unique(tri)
    points=pos[vertex]
    distances,near=cKDTree(points).query(points,k=min(28,len(vertex)))
    direction=normal[vertex]
    neighbours=direction[near]
    cosine=(direction[:,None,:]*neighbours).sum(axis=2)
    weight=np.exp(-(distances/.05)**2)*np.maximum(cosine,0.)**4*(cosine>.63)
    adjusted=.32*direction+.68*(neighbours*weight[:,:,None]).sum(axis=1)/np.maximum(1.e-9,weight.sum(axis=1)[:,None])
    normal[vertex]=adjusted/np.maximum(np.linalg.norm(adjusted,axis=1,keepdims=True),1.e-9)


def map_faces(pos, member, side):
    result=np.zeros((len(pos),2))
    for index in np.unique(member):
        for chart in np.unique(side[member==index]):
            which=(member==index)&(side==chart)
            x,y,z=pos[which].T
            if index<len(POSTS):
                cx,cz,r=POSTS[index]
                cross=(x-cx,cz-z,cx-x,z-cz)[chart]
                span=cross/(r*1.83)+.5
                # The scan's U axis follows fibres. Exposed post faces use
                # distinct sections, avoiding duplicated knots on opposite sides.
                along = y/1.78
            elif index<len(POSTS)+4:
                height=[1.106,1.37,1.62,3.56][index-len(POSTS)]
                span=(y-height)/.27+.5
                along=x/1.94
            elif index<len(POSTS)+4+len(RAILS):
                axis,depth,lo,hi,bottom,top=RAILS[index-len(POSTS)-4]
                along,across=(x,z) if axis=='x' else (z,x)
                along=along/1.25
                span=(across-depth)/.22+.5 if chart else (y-bottom)/(top-bottom)
            elif index<len(POSTS)+4+len(RAILS)+len(SIDE_LOUVERS):
                center_y=SIDE_LOUVERS[index-len(POSTS)-4-len(RAILS)]
                along=z/1.18
                span=(y-center_y)/.105+.5
            else:
                center_z,r=SIDE_STILES[index-len(POSTS)-4-len(RAILS)-len(SIDE_LOUVERS)]
                along=y/1.18
                span=(z-center_z)/(2*r)+.5
            lower,upper=BOARD_STRIPS[(index*3+chart*2)%len(BOARD_STRIPS)]
            result[which,0]=along+index*.317+chart*.217
            result[which,1]=lower+np.clip(span,.002,.998)*(upper-lower)
    return result


def finish(scene):
    mesh=scene.d['meshes'][0]
    base=mesh['primitives'][0]
    src=scene.d['materials'][base['material']]
    attr=base['attributes']
    p=accessor(scene.d,scene.binary,attr['POSITION'],3).copy()
    normal=accessor(scene.d,scene.binary,attr['NORMAL'],3).copy()
    source_uv=accessor(scene.d,scene.binary,attr['TEXCOORD_0'],2).copy()
    old_indices=accessor(scene.d,scene.binary,base['indices'],1)
    tri=old_indices.reshape(-1,3).copy()
    pos=p*8+[-4.,.992,-3.]
    xyz=pos[tri]
    direction=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
    direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1.e-10)
    member,side=classify(xyz.mean(axis=1),direction)
    selected=member>=0
    soften_tool_marks(pos,normal,tri[selected])
    # Partition, never overlay. Each original triangle is rendered once.
    rest=tri[~selected].ravel()
    old_indices[:len(rest),0]=rest
    del old_indices
    scene.d['accessors'][base['indices']]['count']=len(rest)
    groups,index=np.unique(np.column_stack((tri[selected].ravel(),np.repeat(member[selected],3),
                                           np.repeat(side[selected],3))),axis=0,return_inverse=True)
    vertex,members,sides=groups.T
    detail_uv=map_faces(pos[vertex],members,sides)
    wood=next(m for m in scene.d['materials'] if m['name'].startswith('Timber · hand-planed'))
    material=deepcopy(wood)
    material['name']='Cột gỗ và cổ bậc · weathered structural timber'
    material['occlusionTexture']={**src['occlusionTexture'],'texCoord':1}
    material['pbrMetallicRoughness']['baseColorFactor']=[1.,.72,.54,1.]
    material['normalTexture']['scale']=.85
    material['extras']={'source':'Poly Haven Wood Planks, existing house scan. Metre-scale timber UV; original Tripo occlusion atlas.'}
    # Neutralise the coarse original atlas while preserving broad differences
    # between sheltered wood, lighter sapwood and damp steps as vertex colour.
    img_id=scene.d['textures'][src['pbrMetallicRoughness']['baseColorTexture']['index']]['source']
    view=scene.d['bufferViews'][scene.d['images'][img_id]['bufferView']]
    start=view.get('byteOffset',0)
    tex=np.asarray(Image.open(BytesIO(scene.binary[start:start+view['byteLength']])).convert('RGB'))
    uv0=source_uv[vertex]
    sample=tex[(uv0[:,1]*len(tex)).astype(int)%tex.shape[0],(uv0[:,0]*tex.shape[1]).astype(int)%tex.shape[1]]
    luminance=sample@np.array([.25,.59,.16])
    exposure=np.clip(.80+.005*(luminance-np.median(luminance)),.36,1.)
    colours=np.repeat(exposure[:,None],3,axis=1)
    material_index=scene.insert('materials',material)
    attributes={'POSITION':scene.accessor(p[vertex],bounds=True),'NORMAL':scene.accessor(normal[vertex]),
                'TEXCOORD_0':scene.accessor(detail_uv,'VEC2'),'TEXCOORD_1':scene.accessor(uv0,'VEC2'),
                'COLOR_0':scene.accessor(colours)}
    mesh['primitives'].append({'attributes':attributes,'indices':scene.accessor(index,'SCALAR',5125 if len(vertex)>65535 else 5123),
                               'material':material_index})
