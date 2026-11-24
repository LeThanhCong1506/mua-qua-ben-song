"""Fit peeling basal sheaths to the three stalks of the Tripo banana without editing its atlas."""
from pathlib import Path
import math
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
SITE = PROJECT.parent / "MuaQuaBenSong_SinhCanh"
sys.path[:0] = [str(SITE / "Vegetation/Source"), str(SITE / "Source")]
from finish_lods import array, read_model
from riverside_details import Mesh
from scene_glb import Scene

ART = PROJECT / "Assets/MuaQuaBenSong/Art/Vegetation"
# Cross-section centres, radii and lean vectors in the original normalized GLB.
STALKS = [(-.018,.002,.034,.10,.04), (-.042,.057,.035,-.17,-.08), (.016,.082,.019,.19,.15)]


def unit(angle):
    return np.array([math.cos(angle), 0., math.sin(angle)])


def outer_skin(triangles, stalk, y, angle):
    """Intersect a horizontal ray with the nearest side of the actual folded stalk."""
    x,z,r,sx,sz = STALKS[stalk]
    center = np.array([x + sx*(y-.035), y, z + sz*(y-.035)])
    ray = unit(angle)
    cross = np.array([-ray[2], 0, ray[0]])
    ray_plane = (triangles-center) @ cross
    candidate = triangles[(triangles[:,:,1].min(1)<y) & (triangles[:,:,1].max(1)>y)
                          & (ray_plane.min(1)<=0) & (ray_plane.max(1)>=0)]
    hits = []
    for tri in candidate:
        cuts = []
        for a,b in zip(tri,np.roll(tri,1,axis=0)):
            if (a[1]<y) != (b[1]<y):
                cuts.append(a+(b-a)*(y-a[1])/(b[1]-a[1]))
        if len(cuts) != 2: continue
        a,b = cuts
        aa,bb = (a-center)@cross, (b-center)@cross
        if aa*bb > 0 or abs(bb-aa) < 1e-9: continue
        dist = ((a+(b-a)*(-aa/(bb-aa)))-center)@ray
        if .30*r < dist < 1.80*r: hits.append(dist)
    return center + ray*(min(hits) if hits else r)


def dress(triangles, low):
    mesh = Mesh()
    # Each stalk has an attached cuff and an outward fold. Their torn ends fall
    # in different directions instead of radiating at equal intervals.
    # stalk, heading, attachment height, extra radial reach, half width, bottom height.
    pieces = [(0,-1.48,.145,.092,.013,.018), (0,2.81,.101,.052,.012,.036),
              (1,2.35,.164,.105,.015,.017), (1,1.17,.105,.054,.013,.029),
              (2,.44,.106,.074,.010,.018), (2,1.77,.080,.037,.008,.033)]
    for i,(stalk,angle,high,reach,width,finish) in enumerate(pieces):
        nr,nc = (7,5) if low else (13,7)
        sign = (-1 if i % 2 else 1)
        verts,uv,faces=[],[],[]
        # Use brown, fibrous longitudinal strips of the local banana sheath scan.
        u0 = [.012,.705,.040,.676,.023,.712][i]
        for j,t in enumerate(np.linspace(0,1,nr)):
            turn = angle + sign*(.31*t-.43*t*t)
            forward,side = unit(turn),unit(turn+math.pi/2)
            for k,s in enumerate(np.linspace(-1,1,nc)):
                y = high*(1-t)**1.48 + finish*t + .014*math.sin(math.pi*t)
                y += .014*(sign*s-.45*s*s)*(1-t)**3 + .010*math.cos(2.2*s+i)*t**3
                offset_angle = s*width/STALKS[stalk][2]*(1-.52*t)
                # At the attachment, all columns lie just inside the original stalk.
                skin = outer_skin(triangles,stalk,y,turn+offset_angle)
                lift = -.0023*(1-t)**5 + reach*t**1.63
                lift += width*(.15+.40*t)*s*s*math.sin(math.pi*t)
                split = s*width*(.18*math.sin(t*math.pi)+.48*t*t)
                p = skin+forward*lift + side*(split+sign*.012*t*math.sin(5*t))
                p[1] += width*s*(.25+.76*t)*math.sin(4*t+i)
                verts.append(p); uv.append((u0+.053*(.5+.5*s), .10+.75*t))
                idx=j*nc+k
                if j and k: faces.extend(((idx-nc-1,idx-nc,idx),(idx-nc-1,idx,idx-1)))
        mesh.push(verts,uv,faces)
        if i in (0,2,4):
            # Unravel the torn edge into slender strands; each has a separate,
            # irregular exit into the earth instead of a shared straight end.
            for strand in range(2 if low else 4):
                edge = verts[-nc+1+strand%max(1,nc-2)]
                tw = turn + sign*(strand-1.5)*.13
                knots = np.linspace(0,1,4 if low else 7)
                path = [edge + unit(tw)*(.036+.007*strand)*u +
                        unit(tw+math.pi/2)*(.002*np.sin(6*u+strand)*u)
                        + [0,.004*math.sin(math.pi*u)-(.030+.004*strand)*u,0] for u in knots]
                start = len(mesh.uv)
                mesh.tube(path,.00145*(1-knots)+.00035,sides=4)
                mesh.uv[start:] = [(.027+.019*u,.23+.38*v) for u,v in mesh.uv[start:]]
    # Thin exposed roots partly emerge from the corm where rain has washed the
    # soil away. They curve back underground well inside the draped leaf tips.
    for i,(stalk,angle) in enumerate([(0,-2.1),(1,2.98),(2,.12),(0,-.89),(1,1.48),(2,.78)]):
        if low and i >= 3: break
        high = .071-.004*(i%3)
        origin = outer_skin(triangles,stalk,high,angle)-unit(angle)*.002
        knots = np.linspace(0,1,4 if low else 7)
        path = [origin + unit(angle)*(.050+.005*(i%3))*t
                + unit(angle+math.pi/2)*.008*math.sin(4.4*t+i)*t
                + [0,-.064*t+.009*math.sin(1.6*math.pi*t),0] for t in knots]
        start = len(mesh.uv)
        mesh.tube(path,.00225*(1-knots)+.0005,sides=4)
        mesh.uv[start:] = [(.038+.012*u,.31+.40*v) for u,v in mesh.uv[start:]]
    return mesh


def main():
    doc,data,_ = read_model(ART/"Chuoi_Tripo_LOD.glb")
    part = doc["meshes"][0]["primitives"][0]
    triangles = array(doc,data,part["attributes"]["POSITION"])[array(doc,data,part["indices"]).reshape(-1,3)]
    triangles = triangles[triangles[:,:,1].min(1)<.21]
    result = Scene()
    mat = result.insert("materials",{"name":"Dry basal sheath","doubleSided":True})
    for level in (0,1):
        mesh = dress(triangles,level==1)
        result.geometry(f"TripoSheath_LOD{level}",mesh.p,mesh.n,mesh.faces,mat,mesh.uv,
                        source="Original sheaths fitted to the three existing Tripo pseudostems")
    result.d["scenes"][0]["nodes"] = list(range(len(result.d["nodes"])))
    result.save(ART/"Canopy/Tripo_BasalSheaths.glb")


if __name__ == "__main__":
    main()
