"""Author loose estuarine broadleaf, water hyacinth and washed-up branch modules."""
from pathlib import Path
from io import BytesIO
import math
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from scene_glb import Scene
from growth_forks import Limb, merge_junction_normals, emit_twig, emit_petiole_support
from broadleaf_sprays import spray_grid, emit_sprays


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

    def rings(self, rings, uv, normals=None):
        stride = rings.shape[1]
        row, col = np.indices((len(rings)-1, stride-1))
        k = (row*stride+col).ravel()
        triangles = np.vstack((np.column_stack((k, k+1, k+stride+1)),
                               np.column_stack((k, k+stride+1, k+stride))))
        start = len(self.p)
        self.push(rings.reshape(-1, 3), uv.reshape(-1, 2), triangles)
        if normals is not None:
            self.n[start:] = normals.reshape(-1, 3)
            return
        # The charts split at one full revolution but the wood is continuous.
        for row in range(len(rings)):
            first = start + row*stride
            last = first + stride-1
            normal = self.n[first] + self.n[last]
            self.n[first] = self.n[last] = normal / np.linalg.norm(normal)

    def save(self,scene,name,mat):
        if not self.p:
            return
        node = scene.geometry(name,self.p,self.n,self.faces,mat,self.uv,source='Original botanical mesh and texture · Mưa Qua Bến Sông')
        if 'normalTexture' in scene.d['materials'][mat]:
            # Store the bark tangent basis in the geometry. The far GLB deliberately
            # strips material textures and gets the same normal map from the prefab.
            faces = np.asarray(self.faces)
            positions = np.asarray(self.p)[faces]
            uv = np.asarray(self.uv)[faces]
            edge1, edge2 = positions[:,1]-positions[:,0], positions[:,2]-positions[:,0]
            du, dv = uv[:,1]-uv[:,0], uv[:,2]-uv[:,0]
            determinant = du[:,0]*dv[:,1]-du[:,1]*dv[:,0]
            inv = np.divide(1., determinant, out=np.zeros_like(determinant), where=np.abs(determinant)>1e-12)
            tangent = (edge1*dv[:,1,None]-edge2*du[:,1,None])*inv[:,None]
            bitangent = (edge2*du[:,0,None]-edge1*dv[:,0,None])*inv[:,None]
            normals = np.asarray(self.n)
            along_u, along_v = np.zeros_like(normals), np.zeros_like(normals)
            for index in faces.T:
                np.add.at(along_u, index, tangent)
                np.add.at(along_v, index, bitangent)
            along_u -= normals*np.sum(normals*along_u, axis=1)[:,None]
            along_u /= np.maximum(np.linalg.norm(along_u, axis=1)[:,None], 1e-12)
            sign = np.where(np.sum(np.cross(normals, along_u)*along_v, axis=1) < 0, -1., 1.)
            mesh = scene.d['meshes'][scene.d['nodes'][node]['mesh']]
            mesh['primitives'][0]['attributes']['TANGENT'] = scene.accessor(np.column_stack((along_u, sign)), 'VEC4')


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
    # The standalone habitat embeds small maps. Unity shares the full scan across LODs.
    folder = (Path(__file__).resolve().parents[2] / 'MuaQuaBenSong_Unity' /
              'Assets/MuaQuaBenSong/Art/Vegetation/Wind/ban_chua')

    def embed(filename, label):
        with Image.open(folder / filename) as source:
            image = source.convert('RGB')
            image.thumbnail((512, 512), Image.Resampling.LANCZOS)
            return scene.texture(label, pixels(image, 'JPEG'))

    colour = embed('Bark_Colour.jpg', 'Weathered estuarine bark')
    normal = embed('Bark_NormalGL.jpg', 'Bark surface normal')
    orm = embed('Bark_ORM.jpg', 'Bark occlusion and roughness')
    return scene.insert('materials', {
        'name': 'Bark · tide and weather',
        'pbrMetallicRoughness': {'baseColorTexture': {'index': colour},
                                 'metallicRoughnessTexture': {'index': orm},
                                 'metallicFactor': 0, 'roughnessFactor': .90},
        'normalTexture': {'index': normal, 'scale': .76},
        'occlusionTexture': {'index': orm, 'strength': .55},
    })


def unwrap_buttress(points, ridge, anchor):
    """Relax one bark chart to a metric scale on the actual sloping triangle faces."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import factorized
    rows, cols = points.shape[:2]
    row, col = np.indices((rows-1, cols-1))
    k = (row*cols+col).ravel()
    faces = np.vstack((np.column_stack((k, k+1, k+cols+1)),
                       np.column_stack((k, k+cols+1, k+cols))))
    triangles = points.reshape(-1, 3)[faces]
    a, b = triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]
    cross = np.cross(a, b)
    areas = np.linalg.norm(cross, axis=1)
    normal = cross / areas[:,None]
    # The crease at either side of a buttress is a seam. Its ridge tangent gives
    # grain a single direction across both cheeks, including outward-facing toes.
    down = np.diff(points[:,ridge], axis=0)[np.tile(row.ravel(), 2)]
    u = np.cross(down, normal)
    u /= np.linalg.norm(u, axis=1)[:,None]
    v = np.cross(normal, u)
    edges = np.stack((a, b), axis=1)
    basis = np.stack((u, v), axis=2)
    local = np.linalg.inv(edges @ basis)
    # Area-weighted surface gradients. Hold the chart's top row exactly on the
    # trunk UVs, and leave the soil-facing edge free to unwrap independently.
    grad = np.concatenate((-local.sum(axis=2, keepdims=True), local), axis=2)
    weights = np.sqrt(areas)
    gradient = coo_matrix(((grad*weights[:,None,None]).ravel(),
                           (np.repeat(np.arange(2*len(faces)), 3),
                            np.repeat(faces[:,None,:], 2, axis=1).ravel())),
                          shape=(2*len(faces), rows*cols)).tocsr()
    free = gradient[:,cols:]
    boundary = gradient[:,:cols] @ anchor
    solve = factorized((free.T @ free).tocsc())
    identity = np.broadcast_to(np.eye(2), (len(faces),2,2))
    rotation = identity
    # Alternating planar rotation and Poisson steps reduce shear without letting
    # the scan turn sideways around the transition from vertical to horizontal.
    for _ in range(6):
        target = (weights[:,None,None]*(.80*rotation+.20*identity)/.76).reshape(-1, 2)
        chart = np.vstack((anchor, solve(free.T @ (target-boundary))))
        transform = (gradient @ chart).reshape(-1,2,2)/weights[:,None,None]
        angle = np.arctan2(transform[:,1,0]-transform[:,0,1], transform[:,0,0]+transform[:,1,1])
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = np.stack((cosine,-sine,sine,cosine), axis=1).reshape(-1,2,2)
    return chart.reshape(rows, cols, 2)


def tidal_bole(wood, roots, tier=0):
    # Cross-sections follow each buttress from the stem down to its buried toe.
    # The trunk and primary roots share vertices at every junction.
    theta = np.linspace(0, math.tau, 97)
    root_angle, root_reach = np.asarray(roots).T
    spread = np.array([1.04, .85, 1.08, 1.02, .82, .92, .95, 1.12])
    # height, x/z centre, central stem radius, fraction of the buttress reach
    sections = [
        (3.06, -.46, .29, .051, 0), (2.70, -.34, .22, .095, 0),
        (2.30, -.23, .16, .136, 0), (1.74, -.018, .031, .170, 0),
        (1.30, .11, -.08, .196, 0), (.90, .105, -.046, .211, .012),
        (.64, .092, -.011, .217, .037), (.44, .076, .014, .227, .089),
        (.29, .062, .020, .241, .18), (.19, .047, .022, .249, .31),
        (.12, .039, .020, .256, .47), (.07, .026, .017, .263, .63),
        (.027, .018, .011, .272, .80), (-.015, .009, .005, .279, .92),
        (-.075, 0, 0, .277, 1), (-.165, -.006, 0, .263, 1.045),
        (-.31, -.009, 0, .238, 1.005), (-.48, -.012, 0, .182, .81),
        (-.68, -.014, .005, .123, .54),
    ]
    def turn(angle, dist):
        return (.068*np.sin(angle*2+.39)*np.sin(dist*3.7) +
                .11*np.sin(angle*3-.71)*dist**1.5)

    rings = []
    for height, cx, cz, stem_radius, reach in sections:
        delta = (theta[:, None] - root_angle + np.pi) % math.tau - np.pi
        width = spread*(.113+.125*(1-min(reach, 1)))
        lobe = np.exp(-.5*(delta/width)**2)
        stem = stem_radius*(1+.052*np.cos(3*theta+.52*height) +
                            .034*np.sin(7*theta-.75*height)+.016*np.sin(14*theta+height))
        radius = stem + reach*(lobe @ (root_reach-.24))
        angle = theta + turn(theta, reach)
        # Individual ridges rise to different heights above the substrate.
        rise = .049*np.sin(theta*3+.45)*math.sin(min(reach, 1)*math.pi)
        rings.append(np.column_stack((cx+radius*np.cos(angle), height+rise, cz+radius*np.sin(angle))))
    rings = np.stack(rings)
    along = np.zeros(rings.shape[:2])
    along[1:] = np.cumsum(np.linalg.norm(np.diff(rings, axis=0), axis=2), axis=0)
    # V runs continuously along each growth line, even as it turns horizontal.
    uvs = np.stack((np.broadcast_to(2*theta/math.tau, along.shape), along/.9), axis=2)
    if tier:
        # Sample the same buttresses and soil contact at the projected pixel scale.
        rows = {1:[5,7,9,11,14,16,18],2:[5,8,12,18],3:[5,12,18]}[tier]
        stride = {1:3,2:8,3:16}[tier]
        root_rings = rings[rows,::stride]
        root_uv = uvs[rows,::stride]
        wood.rings(root_rings,root_uv)
        perimeter=root_rings[-1,:-1]
        base=np.vstack((perimeter,perimeter.mean(axis=0)))
        k=np.arange(len(perimeter))
        wood.push(base,base[:,[0,2]]/.76,np.column_stack((k,(k+1)%len(k),np.full_like(k,len(k)))))
        return root_rings[0,:-1],root_uv[0,:-1]
    complete = Mesh()
    complete.rings(rings, uvs)
    smooth = np.asarray(complete.n).reshape(rings.shape)
    collar = 6
    splice = 5
    wood.rings(rings[splice:collar+1], uvs[splice:collar+1], smooth[splice:collar+1])
    sides = len(theta)-1
    peaks = np.sort(root_angle % math.tau)*sides/math.tau
    cuts = np.rint(.5*(peaks+np.r_[peaks[1:],peaks[0]+sides])).astype(int)
    for peak, lo, hi in zip(peaks, np.r_[cuts[-1]-sides,cuts[:-1]], cuts):
        indices = np.arange(lo,hi+1)
        part = rings[collar:, indices%sides]
        # Continue U across the periodic chart edge at zero degrees.
        anchor = uvs[collar, indices%sides].copy()
        anchor[:,0] = 2*indices/sides
        chart = unwrap_buttress(part, round(peak)-lo, anchor)
        wood.rings(part, chart, smooth[collar:,indices%sides])

    # Bury and close the lowest face for exposed banks with a steep local grade.
    perimeter = rings[-1,:-1]
    base = np.vstack((perimeter, perimeter.mean(axis=0)))
    j = np.arange(sides)
    wood.push(base, base[:,[0,2]]/.76, np.column_stack((j, (j+1)%sides, np.full(sides,sides))))

    # Flattened lateral roots leave individual flares, bend across the bank
    # and disappear back into the soil. Rootlets share the bark draw call.
    for i in (0, 2, 3, 5, 7):
        sign = -1 if i % 2 else 1
        takeoff = .30 if i in (0, 7) else .37
        angle = root_angle[i] + turn(root_angle[i], takeoff)
        outward = np.array([np.cos(angle), 0., np.sin(angle)])
        cross = np.array([-outward[2], 0., outward[0]])
        t = np.linspace(0, 1, 11)
        length = root_reach[i]
        run = .18+(length-.18)*(takeoff+.76*t)
        side = sign * ((.14+.036*(i%3))*t + .075*np.sin(t*5.1))
        y = .039 + (.038+.009*(i%3))*np.sin(t*np.pi) + .014*t*np.cos(t*6+i) - .72*t**3
        centers = np.outer(run, outward) + np.outer(side, cross)
        centers[:,1] = y
        width = (.052+.009*(i%3))*(1-t)**.85+.005
        axis = np.gradient(centers, axis=0)
        axis /= np.linalg.norm(axis, axis=1)[:,None]
        lateral = np.cross(axis, [0, 1, 0])
        lateral /= np.linalg.norm(lateral, axis=1)[:,None]
        up = np.cross(axis, lateral)
        circle = np.linspace(0, math.tau, 11)
        sleeve = (centers[:,None,:] + width[:,None,None] *
                  (lateral[:,None,:]*np.cos(circle)[None,:,None] +
                   .67*up[:,None,:]*np.sin(circle)[None,:,None]))
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
        uv = np.stack(np.broadcast_arrays(.31*circle[None,:]/math.tau+i*.18,
                                          distance[:,None]/.9+i*.27), axis=2)
        wood.rings(sleeve, uv)
    return rings[splice,:-1], uvs[splice,:-1]


def inner_crown(bole, tier, grids, shoots, variation):
    """Five ascending forks share the bole, with open sky between their terminal sprays."""
    rng = np.random.default_rng(5043)
    def add_shoots(branchlet, angle):
        for bud in range(5):
            t = (bud+rng.uniform(.2,.8))/5
            onset = branchlet.stations[1]+t*(branchlet.stations[-1]-branchlet.stations[1])
            phi = angle + (-1 if bud%2 else 1)*rng.uniform(.30,1.55)
            radial = np.array([np.cos(phi),0.,np.sin(phi)])
            root = branchlet.curve(onset) + radial*rng.uniform(.07,.16) + [0,rng.uniform(0,.09),0]
            direction = radial*rng.uniform(.36,.63) + [0,rng.uniform(-.15,.38),0]
            lateral = np.cross(radial,[0,1,0])*rng.uniform(.20,.31)
            lateral[1] = rng.uniform(-.21,.21)
            normal = np.cross(direction,lateral)
            grid = spray_grid(root,direction,lateral,normal/np.linalg.norm(normal),rng.uniform(-.07,.07),variation)
            grids.append(grid)
            shoots.append((branchlet,onset,root,root+.22*direction))
    for i, height in enumerate((3.01, 3.32, 3.63, 3.95, 4.31)):
        station = np.interp(height, bole.curve(bole.stations)[:,1], bole.stations)
        base = bole.curve(station)
        angle = -.46 + i*2.40 + rng.uniform(-.23,.23)
        outward = np.array([np.cos(angle), 0., np.sin(angle)])
        cross = np.array([-outward[2], 0., outward[0]])
        reach = 1.23-.12*i
        rise = 1.11-.14*i
        mid = base + outward*.38*reach + [0,.58*rise,0]
        tip = base + outward*reach + cross*rng.uniform(-.18,.18) + [0,rise,0]
        limb = bole.attach(station, [base,mid,tip], [.041,.026,.009], [9,5,4,3][tier])
        for k, along in enumerate((.47,.76)):
            at = along*limb.stations[-1]
            start = limb.curve(at)
            side = (-1 if k==0 else 1)*cross
            elbow = start + outward*rng.uniform(.05,.20) + side*rng.uniform(.16,.30) + [0,.25,0]
            end = elbow + side*rng.uniform(.18,.38) + [0,rng.uniform(.18,.37),0]
            branchlet = limb.attach(at,[start,elbow,end],[.014,.009,.004],[6,4,3,3][tier])
            add_shoots(branchlet,angle)
    # Upper laterals have a few live forks on their inner flanks before the
    # heavy outer fans. Alternate the return direction to leave gaps between tiers.
    for i in (2,3,7):
        limb = bole.grafts[i][-1]
        at = limb.stations[1]+.58*(limb.stations[-1]-limb.stations[1])
        start = limb.curve(at)
        outward = np.array([start[0],0.,start[2]])
        outward /= np.linalg.norm(outward)
        side = np.cross(outward,[0,1,0])*(1 if i==3 else -1)
        elbow = start + .19*side - .12*outward + [0,.37,0]
        end = elbow + .31*side - .30*outward + [0,.41,0]
        shoot = limb.attach(at,[start,elbow,end],[.016,.011,.004],[6,4,3,3][tier])
        add_shoots(shoot,np.arctan2(end[2]-elbow[2],end[0]-elbow[0]))


def connect_sprays(wood, bole, shoots, visible, tier):
    # A distant spray keeps the same photographed root. Draw its woody path
    # back to the bole even where the full cylindrical fork is subpixel.
    coarse_axes = {}
    if tier >= 2:
        used = {shoots[i][0] for i in visible}
        for *_, primary in bole.grafts:
            forks, primary.grafts = primary.grafts, []
            for start,_,_,_,child in forks:
                if child not in used:
                    continue
                foot = primary.rendered_axis(start,tier)
                elbow,tip = child.curve(child.stations[1:])
                emit_twig(wood, foot, elbow, tip, (child.radii[0],child.radii[1]))
                coarse_axes[child] = (elbow,tip)
    for i in visible:
        limb,station,root,tip = shoots[i]
        if tier >= 2:
            elbow,end = coarse_axes[limb]
            t = (station-limb.stations[1])/(limb.stations[-1]-limb.stations[1])
            start = elbow+t*(end-elbow)
        else:
            start = limb.rendered_axis(station,tier)
        if tier:
            emit_petiole_support(wood,start,root)
        else:
            emit_twig(wood,start,root,tip)


def broadleaf(path,tier=0):
    s=Scene();bark=woody_material(s);skin=s.texture('Broadleaf branch spray',pixels(foliage_card(),'PNG'),'image/png')
    leaf=s.insert('materials',{'name':'Bần · twigs and broad foliage','alphaMode':'MASK','alphaCutoff':.36,'doubleSided':True,
        'pbrMetallicRoughness':{'baseColorTexture':{'index':skin},'roughnessFactor':.68,'metallicFactor':0}})
    wood=Mesh();sprays=Mesh();rng=np.random.default_rng(7182)
    grids, shoots = [], []
    leaf_variation = np.random.default_rng(3471)
    fork=np.array([.11,1.30,-.08])
    leader=np.array([-.23,2.30,.16]); upper=np.array([-.46,3.06,.29])
    roots = [(i*.792+rng.normal(0,.18), rng.uniform(.62,1.22)) for i in range(8)]
    foot, foot_uv = tidal_bole(wood, roots, tier)
    bole = Limb([(.105,.90,-.046), fork, (-.018,1.74,.031), leader, (-.34,2.70,.22), upper,
                 (-.49,3.45,.30),(-.34,3.94,.21),(-.32,4.33,.15),(-.15,4.70,.12)],
                [.211,.196,.170,.136,.095,.059,.044,.034,.021,.0065], [1.,0.,0.], [24,12,7,5][tier])
    bole.base = foot
    bole.base_uv = foot_uv
    bole.wrap = 2.
    bole.uv_origin[1] = foot_uv[:,1].mean()
    # A separate station for each primary limb gives neighboring shoulders room to grow.
    heights = [1.224,1.720,1.968,2.500,1.352,1.534,2.168,2.680,1.749]
    for j in range(9):
        a=j*2.395+rng.uniform(-.32,.32);u=np.array([np.cos(a),0,np.sin(a)])
        # Branch collars leave the crooked bole at different elevations and angles.
        collar=fork*(1-(j%4)*.21)+leader*((j%4)*.21)
        if j in (3,7):collar=.55*leader+.45*upper
        lateral=rng.uniform(.84,1.92);mid=collar+u*rng.uniform(.30,.65)+[0,rng.uniform(.35,.81),0]
        shoulder=mid+u*rng.uniform(.18,.54)+np.array([.15*math.sin(a),rng.uniform(.15,.42),.10*math.cos(a)])
        top=shoulder+u*lateral+[0,rng.uniform(.42,1.01),0]
        start = np.interp(heights[j], [pt[1] for pt in bole.curve(bole.stations)], bole.stations)
        primary = bole.attach(start, [collar,mid,shoulder,top],
                              [rng.uniform(.074,.12),.060,.045,.014], [12,7,4,3][tier])
        for k in range(4):
            a2=a+rng.uniform(-1.2,1.16);u2=np.array([np.cos(a2),0,np.sin(a2)])
            origin=mid*(1-k*.23)+top*(k*.23)
            kn=origin+u2*rng.uniform(.46,1.26)+[0,rng.uniform(.35,1.1),0]
            end=kn+u2*rng.uniform(.46,1.1)+[0,rng.uniform(.12,.69),0]
            start = primary.stations[1]+k*.23*(primary.stations[-1]-primary.stations[1])
            secondary = primary.attach(start, [origin,kn,end], [.042-.003*k,.026,.009], [7,4,3,3][tier])
            for k2 in range(13):
                theta=a2+rng.uniform(-1.9,1.9);u3=np.array([np.cos(theta),0,np.sin(theta)])
                t=rng.uniform(.12,1.);twig=kn*(1-t)+end*t;p=twig+u3*rng.uniform(.04,.32)
                direction=u3*rng.uniform(.40,.80)+np.array([0,rng.uniform(-.21,.63),0])
                onset = secondary.stations[1]*(1-t)+secondary.stations[-1]*t
                shoots.append((secondary,onset,p,p+direction*.27))
                lateral=np.cross(direction,[0,1,0]);lateral/=max(.001,np.linalg.norm(lateral))
                lateral*=rng.uniform(.23,.40);lateral[1]=rng.uniform(-.36,.36)
                direction[1]+=rng.uniform(-.24,.24)
                across=np.cross(direction,lateral);across/=max(.001,np.linalg.norm(across))
                bend=rng.uniform(-.105,.105)
                grids.append(spray_grid(p, direction, lateral, across, bend, leaf_variation))
    outer_count = len(grids)
    inner_crown(bole,tier,grids,shoots,leaf_variation)
    visible = emit_sprays(sprays, grids, tier, outer_count)
    connect_sprays(wood,bole,shoots,visible,tier)
    first = len(wood.p)
    bole.emit(wood,tier)
    merge_junction_normals(wood, first, tier)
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
        sources = [source, source.with_name('growth_forks.py'), source.with_name('broadleaf_sprays.py')] if name=='ban_chua' else [source]
        if not p.exists() or any(p.stat().st_mtime<s.stat().st_mtime for s in sources):func(p)
