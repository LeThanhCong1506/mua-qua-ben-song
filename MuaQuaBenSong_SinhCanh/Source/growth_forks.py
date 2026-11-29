"""Build bark sleeves with open graft sockets. All distance parameters are in metres."""
import math

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial import Delaunay

TAU = math.tau


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def emit_twig(wood, start, elbow, tip, radii=(.010,.007)):
    # These sub-centimetre shoots disappear behind the alpha-cutout leaf sprays.
    # Transport just two triangular sections around the bend; finish at a single tip.
    first = unit(elbow-start)
    last = unit(tip-elbow)
    side = np.cross(first,last)
    if np.linalg.norm(side)<.001:
        side=np.cross(first, [0.,1.,0.] if abs(first[1])<.9 else [1.,0.,0.])
    across = unit(side)
    angles = np.arange(4)*TAU/3
    stations = ((start,first,radii[0]),(elbow,unit(first+last),radii[1]))
    points = []
    for center,direction,radius in stations:
        points.extend(center+radius*(np.cos(angles)[:,None]*across+np.sin(angles)[:,None]*np.cross(direction,across)))
    points.extend([tip]*3)
    uv = [(k/3,v) for v in (0.,.48) for k in range(4)]+[((j+.5)/3,.96) for j in range(3)]
    triangles = [(j,j+1,j+5) for j in range(3)]+[(j,j+5,j+4) for j in range(3)]+[(j+4,j+5,j+8) for j in range(3)]
    wood.push(points,uv,triangles)


def emit_petiole_support(wood, start, root):
    """A three-face woody shoot: the leaf stem begins just inside its taper."""
    axis = unit(root-start)
    across = unit(np.cross(axis, [0.,1.,0.] if abs(axis[1])<.9 else [1.,0.,0.]))
    angles = np.arange(4)*TAU/3
    ring = start+.010*(np.cos(angles)[:,None]*across + np.sin(angles)[:,None]*np.cross(axis,across))
    tip = root+.016*axis
    wood.push(np.vstack((ring,tip)), [(0,0),(1/3,0),(2/3,0),(1,0),(.5,.5)],
              [(0,1,4),(1,2,4),(2,3,4)])


def rim_triangulation(sites, rims):
    """Recover each socket polygon edge before cutting its interior out of a Delaunay mesh."""
    xy = sites*[.40,1.]
    faces = Delaunay(xy).simplices.copy()
    edges = {}
    def key(a,b):
        return (a,b) if a<b else (b,a)
    def register(f, remove):
        a,b,c = faces[f]
        for edge in (key(a,b),key(b,c),key(c,a)):
            if remove:
                edges[edge].remove(f)
                if not edges[edge]: del edges[edge]
            else:
                edges.setdefault(edge,[]).append(f)
    def side(a,b,c):
        return (b[0]-a[0])*(c[...,1]-a[1])-(b[1]-a[1])*(c[...,0]-a[0])
    def crosses(a,b,c,d):
        return side(a,b,c)*side(a,b,d)<0 and side(c,d,a)*side(c,d,b)<0
    def oriented(a,b,c):
        return (a,b,c) if side(xy[a],xy[b],xy[c])>0 else (b,a,c)
    for i in range(len(faces)):
        register(i,False)
    for ring in rims:
        for a,b in zip(ring,np.roll(ring,-1)):
            target=key(a,b)
            if target in edges: continue
            # The constrained edge lies in a strip of triangles. Flip crossing
            # diagonals inward from either end until the rim is an actual edge.
            keys=np.array(list(edges))
            C,D=xy[keys[:,0]],xy[keys[:,1]]
            A,B=xy[a],xy[b]
            ab=side(A,B,C)*side(A,B,D)
            dc=D-C
            cd=(dc[:,0]*(A[1]-C[:,1])-dc[:,1]*(A[0]-C[:,0]))*(dc[:,0]*(B[1]-C[:,1])-dc[:,1]*(B[0]-C[:,0]))
            pending=[tuple(e) for e in keys[(ab<0)&(cd<0)] if a not in e and b not in e]
            for attempt in range(len(pending)*3+1):
                if target in edges:break
                if not pending:break
                p,q=pending.pop(0)
                f,g=edges[(p,q)]
                u=next(k for k in faces[f] if k!=p and k!=q)
                v=next(k for k in faces[g] if k!=p and k!=q)
                if not crosses(xy[p],xy[q],xy[u],xy[v]):
                    pending.append((p,q))
                    continue
                register(f,True);register(g,True)
                faces[f]=oriented(u,v,p);faces[g]=oriented(v,u,q)
                register(f,False);register(g,False)
                if u not in target and v not in target and crosses(A,B,xy[u],xy[v]):
                    pending.append(key(u,v))
            if target not in edges: raise ValueError(f'Could not close graft rim between {A} and {B}')
    return faces


class Limb:
    def __init__(self, points, radii, across, sides):
        points = np.asarray(points)
        self.stations = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        tangent = unit(np.gradient(points, self.stations, axis=0))
        self.curve = CubicHermiteSpline(self.stations, points, tangent, axis=0)
        self.radii = radii
        self.base_tangent = tangent[0]
        self.across = unit(across - self.base_tangent*np.dot(across,self.base_tangent))
        self.sides = sides
        self.start = 0.
        self.uv_origin = np.array([0., 0.])
        self.wrap = 1.
        self.base = None
        self.base_uv = None
        self.grafts = []

    def frame(self, station):
        tangent = unit(self.curve(station, 1))
        turn = np.cross(self.base_tangent, tangent)
        bend = np.cross(turn, self.across)
        across = self.across + bend + np.cross(turn,bend)/(1.+np.sum(tangent*self.base_tangent,axis=-1,keepdims=True))
        return across, np.cross(across, tangent)

    def radius(self, station):
        return np.interp(station, self.stations, self.radii)

    def points(self, angle, station):
        left, up = self.frame(station)
        direction = left*np.cos(angle)[..., None] + up*np.sin(angle)[..., None]
        radius = self.radius(station) * (1 + .045*np.cos(3*angle+.55*station) + .022*np.sin(7*angle-.8*station))
        return self.curve(station) + direction*radius[..., None]

    def uv(self, angle, station):
        return self.uv_origin + np.stack((self.wrap*angle/TAU, -station/.9), axis=-1)

    def attach(self, station, points, radii, sides):
        left, up = self.frame(station)
        heading = unit(points[1]-self.curve(station))
        angle = np.arctan2(heading@up, heading@left) % TAU
        tangent = unit(self.curve(station, 1))
        # Start the cylindrical UV seam on the upper, sheltered side of the crotch.
        across = unit(tangent - heading*(heading@tangent))
        points = [self.curve(station), *points[1:]]
        parent_radius = self.radius(station)
        radii = list(radii)
        radii[0] = min(radii[0], .62*parent_radius)
        radii[1] = min(radii[1], .86*radii[0])
        child = Limb(points, radii, across, sides)
        transverse = max(.32, np.linalg.norm(np.cross(heading, tangent)))
        radius = radii[0]
        # The shoulder broadens down the grain where the sloping branch loads the bole.
        width = np.arcsin(radius/parent_radius) + .145
        height = radius*(1.10/transverse + .16)
        child.start = min(.82*child.stations[1], (parent_radius+.76*radius)/transverse)
        child.wrap = min(1., TAU*radius/.53)
        # The grain advances over the width of the shoulder even at its two
        # horizontal poles, where the parent ring has a constant V coordinate.
        child.uv_origin = self.uv(angle, station) + [-.5*child.wrap,(child.start-height-radius)/.9]
        self.grafts.append((station, angle, width, height, child))
        return child

    def rows(self, tier):
        s0, s1 = self.start, self.stations[-1]
        rows = np.unique(np.r_[np.linspace(s0, s1, max(3, math.ceil((s1-s0)/.53)+1)),
                               self.stations[(self.stations>s0+.035)&(self.stations<s1-.035)]])
        if tier:
            knots=self.stations[(self.stations>s0+.05)&(self.stations<s1-.05)]
            if tier>=2: knots=knots[::2] if self.grafts else knots[-1:]
            if tier==3: knots=knots[:0]
            rows=np.r_[s0,knots,s1]
        if self.grafts:
            shoulders = [s for s,a,w,h,c in self.grafts]
            rows = np.unique(np.r_[rows,shoulders])
        return rows

    def rendered_axis(self, station, tier):
        # Wood interpolates linearly between visible rings, including the coarse LODs.
        rows = self.rows(tier)
        pos = self.curve(rows)
        return np.array([np.interp(station, rows, coord) for coord in pos.T])

    def emit(self, wood, tier=0):
        """Triangulate the periodic parent surface with elliptical openings, then loft each collar."""
        s0, s1 = self.start, self.stations[-1]
        angles = np.arange(self.sides)*TAU/self.sides
        rows = self.rows(tier)
        s, a = np.meshgrid(rows[1:-1], angles)
        points = np.column_stack((a.ravel(), s.ravel()))
        rims = []
        for station, angle, width, height, child in self.grafts:
            # Leave an empty rim all around the opening so the Delaunay chart must retain its edges.
            delta = (points[:,0]-angle+math.pi) % TAU - math.pi
            keep = (delta/width)**2 + ((points[:,1]-station)/height)**2 > 1.30**2
            points = points[keep]
            t = np.arange(child.sides)*TAU/child.sides
            hole = np.column_stack((angle - width*np.sin(t), station+height*np.cos(t)))
            rims.append((hole,t,child))
        base_angle = np.arange(len(self.base))*TAU/len(self.base) if self.base is not None else angles
        charts = [np.column_stack((base_angle,np.full(len(base_angle),s0))),
                  np.column_stack((angles,np.full(len(angles),s1))), points]
        charts.extend(hole for hole,t,child in rims)
        sites = np.concatenate(charts)
        # A small, repeatable offset inside each strip avoids choosing different
        # diagonals in periodic copies of a rectangular grid of bark samples.
        grid_start = len(charts[0])+len(charts[1])
        sites[grid_start:grid_start+len(points),0] += np.random.default_rng(17).uniform(-.00003,.00003,len(points))
        # Tile circumference to give faces crossing the chart seam the same neighbors as the centre.
        periodic = np.concatenate([sites+[shift*TAU,0] for shift in (-1,0,1)])
        rim_indices = []
        idx = grid_start+len(points)
        for hole,t,child in rims:
            ring = idx+np.arange(len(hole))
            rim_indices.extend(ring+tile*len(sites) for tile in (0,1,2))
            idx += len(hole)
        triangles = rim_triangulation(periodic,rim_indices)
        center = periodic[triangles].mean(axis=1)
        keep = (center[:,0]>=0)&(center[:,0]<TAU)
        triangles = triangles[keep];center = center[keep]
        for station, angle, width, height, child in self.grafts:
            delta = (center[:,0]-angle+math.pi) % TAU - math.pi
            u, v = -delta/width, (center[:,1]-station)/height
            step = TAU/child.sides
            deviation = np.arctan2(u,v)%step - step*.5
            keep = np.hypot(u,v)*np.cos(deviation) > np.cos(step*.5)
            triangles = triangles[keep];center = center[keep]
        ids, remap = np.unique(triangles, return_inverse=True)
        a,s = periodic[ids].T
        xyz = self.points(a,s)
        uv = self.uv(a,s)
        if self.base is not None:
            on_base = ids%len(sites)<len(self.base)
            xyz[on_base] = self.base[ids[on_base]%len(sites)]
            uv[on_base,1] = self.base_uv[ids[on_base]%len(sites),1]
        wood.push(xyz,uv,remap.reshape(-1,3)[:,::-1])
        # Close the tapered end inside the crown; there is no end cap through a graft.
        tip = self.points(angles, np.full_like(angles,s1))
        k = np.arange(len(angles))
        wood.push(np.vstack((tip,self.curve(s1))), np.column_stack((np.r_[np.cos(angles),0],np.r_[np.sin(angles),0])),
                  np.column_stack((k, np.full_like(k,len(k)),(k+1)%len(k))))
        for (station,angle,width,height,child),(hole,t,_) in zip(self.grafts,rims):
            t = np.r_[t,TAU]
            ha = angle-width*np.sin(t); hs=station+height*np.cos(t)
            rim=self.points(ha,hs)
            # Inner control points travel along the parent surface, then follow the child axis.
            inside=self.points(angle-.12*width*np.sin(t), station+.12*height*np.cos(t))
            st=np.full_like(t,child.start)
            mouth=child.points(t,st)
            before=mouth-unit(child.curve(child.start,1))*min(.7*child.radii[0],child.start*.33)
            weights=np.asarray(([0.,.34,.72,1.],[0.,.40,1.],[0.,1.],[0.,1.])[tier])[:,None,None]
            rings=(1-weights)**3*rim+3*(1-weights)**2*weights*inside+3*(1-weights)*weights**2*before+weights**3*mouth
            # Run the bark grain down each physical growth line on the collar.
            # Interpolating between two differently oriented cylindrical charts
            # pinches the underside into a wedge of horizontal texture stripes.
            uv=np.broadcast_to(child.uv(t,st),(*rings.shape[:2],2)).copy()
            lengths=np.linalg.norm(np.diff(rings,axis=0),axis=2)
            uv[:-1,:,1]+=np.cumsum(lengths[::-1],axis=0)[::-1]/.9
            wood.rings(rings[:,::-1],uv[:,::-1])
            child.emit(wood,tier)


def merge_junction_normals(wood, first, tier=0):
    """Angle-average normals across UV rims, including the splice onto the tidal root flare."""
    faces=np.asarray(wood.faces);xyz=np.asarray(wood.p)
    _,group=np.unique(np.round(xyz,6),axis=0,return_inverse=True)
    tri=xyz[faces]
    area=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    total=np.zeros((group.max()+1,3))
    size=np.linalg.norm(area,axis=1)
    normal=unit(area)
    for j in range(3):
        ab,ac=tri[:,(j+1)%3]-tri[:,j],tri[:,(j+2)%3]-tri[:,j]
        angle=np.arctan2(size,np.sum(ab*ac,axis=1))
        np.add.at(total,group[faces[:,j]],normal*angle[:,None])
    shared = unit(total)
    if tier:
        # On polygonal distant crotches a narrow face can lie just past the
        # averaged tangent plane. Relax only incident normals on these faces.
        for _ in range(16):
            cosines = np.sum(shared[group[faces]].mean(axis=1)*normal,axis=1)
            bad = cosines < .025
            if not np.any(bad): break
            correction = normal[bad]*(.03-cosines[bad,None])
            for ids in group[faces[bad]].T: np.add.at(shared,ids,correction)
            shared=unit(shared)
    use=np.flatnonzero(np.isin(group,group[first:]))
    wood.n=np.asarray(wood.n)
    wood.n[use]=shared[group[use]]
