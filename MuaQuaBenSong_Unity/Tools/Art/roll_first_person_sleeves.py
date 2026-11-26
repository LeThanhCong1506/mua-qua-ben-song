"""Rebuild the two BURNER wrist openings and roll the original uniform sleeves."""

import numpy as np
from scipy.spatial import cKDTree

# Longitudinal positions are fractions of elbow-to-wrist length.
ROLL_SHIFT = .38


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def streams(source, mesh):
    prim = source.doc["meshes"][mesh]["primitives"][0]
    data = {name: source.values(index).copy() for name, index in prim["attributes"].items()
            if name != "TEXCOORD_1"}
    return data, source.values(prim["indices"]).reshape(-1, 3).astype(int)


def frame_data(source):
    skin = source.doc["skins"][0]
    item = source.doc["accessors"][skin["inverseBindMatrices"]]
    matrices = np.frombuffer(source.view(item["bufferView"]), dtype="<f4", count=item["count"] * 16,
                             offset=item.get("byteOffset", 0)).reshape(-1, 4, 4).transpose(0, 2, 1)
    origins = np.linalg.inv(matrices)[:, :3, 3]
    return skin["joints"], origins


def ring_data(source):
    data, faces = streams(source, 0)
    points = data["POSITION"]
    welded, representative, remap = np.unique(np.round(points, 6), axis=0, return_index=True, return_inverse=True)
    original_edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges, first, counts = np.unique(np.sort(remap[original_edges], axis=1), axis=0,
                                    return_index=True, return_counts=True)
    boundary = original_edges[first[counts == 1]]
    joints, origins = frame_data(source)
    sides = {}
    for side, elbow_node, wrist_node in (("left", 10, 11), ("right", 29, 30)):
        elbow_joint = joints.index(elbow_node)
        wrist_joint = joints.index(wrist_node)
        elbow, wrist = origins[[elbow_joint, wrist_joint]].astype(float)
        direction = unit(wrist-elbow)
        upper = unit(np.array([0., 1., 0.]) - direction[1]*direction)
        lateral = unit(np.cross(direction, upper))
        chosen = boundary[points[boundary[:, 0], 0]*wrist[0] > 0]
        vertex_ids = np.unique(remap[chosen])
        xyz = points[representative[vertex_ids]].astype(float)
        middle = xyz.mean(0)
        rel = xyz - middle
        angles = np.mod(np.arctan2(rel @ lateral, -rel @ upper), 2*np.pi)
        start_angle = angles[np.argmin(np.minimum(angles, 2*np.pi-angles))]
        angles = np.mod(angles-start_angle, 2*np.pi)
        order = np.argsort(angles)
        verts = vertex_ids[order]
        angles = angles[order]
        edge_lookup = {tuple(sorted(remap[e])): e for e in chosen}
        segment_ids = []
        for i, v in enumerate(verts):
            next_v = verts[(i+1) % len(verts)]
            ids = edge_lookup[tuple(sorted((v, next_v)))]
            segment_ids.append(ids if remap[ids[0]] == v else ids[::-1])
        sides[side] = dict(elbow=elbow, wrist=wrist, direction=direction, up=upper, side=lateral,
                           elbow_joint=elbow_joint, wrist_joint=wrist_joint,
                           segments=np.asarray(segment_ids), angles=np.r_[angles, 2*np.pi],
                           start_angle=start_angle, length=np.linalg.norm(wrist-elbow))
    return data, faces, sides


def forearm_wrist_rings(source):
    """For atlas encoding, return segment endpoints (band U, original hand U/V)."""
    data, _, sides = ring_data(source)
    result = {}
    for side, rig in sides.items():
        u = .08 + .84 * rig["angles"] / (2*np.pi)
        pairs = np.column_stack((u[:-1], u[1:])).ravel()
        uv = data["TEXCOORD_0"][rig["segments"].ravel()]
        result[side] = np.column_stack((pairs, uv))
    return result


def packed_weights(joints, weights, fractions):
    dense = np.bincount(joints.ravel().astype(int), weights=(weights*fractions[:, None]).ravel())
    order = np.argsort(-dense)[:4]
    chosen = np.zeros(4, dtype=int)
    blend = np.zeros(4)
    chosen[:len(order)] = order
    blend[:len(order)] = dense[order] / np.sum(dense[order])
    return chosen, blend


class Geometry:
    def __init__(self, data, faces):
        self.data = {k: list(np.asarray(v)) for k, v in data.items()}
        self.faces = list(np.asarray(faces))

    def vertex(self, point, normal, tangent, uv, joints, weights):
        index = len(self.data["POSITION"])
        for key, value in zip(("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0", "JOINTS_0", "WEIGHTS_0"),
                              (point, normal, tangent, uv, joints, weights)):
            self.data[key].append(value)
        return index

    def save(self, out, prim, compact=False):
        kinds = dict(POSITION="VEC3", NORMAL="VEC3", TANGENT="VEC4", TEXCOORD_0="VEC2",
                     JOINTS_0="VEC4", WEIGHTS_0="VEC4")
        faces = np.asarray(self.faces).ravel()
        rows = self.data
        if compact:
            used, faces = np.unique(faces, return_inverse=True)
            rows = {k: np.asarray(v)[used] for k, v in self.data.items()}
        prim["attributes"] = {key: out.accessor(data, kinds[key], 5123 if key == "JOINTS_0" else 5126,
                                                bounds=(key == "POSITION"))
                              for key, data in rows.items()}
        prim["indices"] = out.accessor(faces, "SCALAR", 5123)


def trim_sleeve(data, faces, sides):
    """Clip crossing triangles precisely; the rolled band overlaps this edge."""
    points = data["POSITION"]
    cuts = np.zeros(len(points))
    for rig in sides.values():
        side = points[:, 0]*rig["wrist"][0] > 0
        cuts[side] = (points[side]-rig["elbow"]) @ rig["direction"] / rig["length"] - (.21 + ROLL_SHIFT)
    result = Geometry(data, [])
    edge_cache = {}

    def split(a, b):
        key = (min(a, b), max(a, b))
        if key not in edge_cache:
            u = cuts[a] / (cuts[a]-cuts[b])
            interp = lambda name: (1-u)*data[name][a] + u*data[name][b]
            joints, weights = packed_weights(data["JOINTS_0"][[a,b]], data["WEIGHTS_0"][[a,b]], np.array([1-u,u]))
            tangent = interp("TANGENT")
            edge_cache[key] = result.vertex(interp("POSITION"), unit(interp("NORMAL")),
                                            np.r_[unit(tangent[:3]), np.sign(tangent[3])], interp("TEXCOORD_0"),
                                            joints, weights)
        return edge_cache[key]

    for tri in faces:
        poly = []
        for i, a in enumerate(tri):
            b = tri[(i+1) % 3]
            if cuts[a] <= 0:
                poly.append(a)
            if (cuts[a] <= 0) != (cuts[b] <= 0):
                poly.append(split(a,b))
        result.faces.extend((poly[0], poly[i], poly[i+1]) for i in range(1,len(poly)-1))
    return result


def add_loft(mesh, rows, weights, texcoords, centers, skip=(), wrist_normals=None):
    points = np.asarray(rows)
    angular = np.roll(points, -1, axis=1) - np.roll(points, 1, axis=1)
    lengthwise = np.gradient(points, axis=0)
    for i in skip:
        lengthwise[i] = points[i] - points[i-1]
        lengthwise[i+1] = points[i+2] - points[i+1]
    normals = unit(np.cross(angular, lengthwise))
    outside = points - np.array(centers)[:, None, :]
    sign = 1 if np.sum(normals[2]*outside[2]) > 0 else -1
    normals *= sign
    if wrist_normals is not None:
        normals[0] = wrist_normals
        normals[1] = normals[2] = unit(.35*wrist_normals + .65*normals[1])
    tangents = unit(angular - normals*np.sum(normals*angular, axis=2, keepdims=True))
    hands = np.where(np.sum(np.cross(normals,tangents)*lengthwise, axis=2)>=0, 1., -1.)
    indices = []
    steps = points.shape[1]
    for i, ring in enumerate(points):
        ids = []
        for j in range(steps+1):
            k = j % steps
            joints, blend = weights[i][k]
            ids.append(mesh.vertex(ring[k], normals[i,k], np.r_[tangents[i,k], hands[i,k]],
                                   texcoords[i][j], joints, blend))
        indices.append(ids)
    for i in range(len(points)-1):
        if i in skip:
            continue
        if i == 0 and wrist_normals is not None:
            # Keep the actual opening at the same 16 edges as the hand. Extra
            # circumference subdivisions begin on the first forearm ring.
            for j in range(0,steps,2):
                a,b = indices[i][j],indices[i][j+2]
                l,m,r = indices[i+1][j:j+3]
                for tri in ([a,b,m], [b,r,m], [a,m,l]):
                    mesh.faces.append(tri if sign > 0 else tri[::-1])
            continue
        for j in range(steps):
            quad = [indices[i][j],indices[i][j+1],indices[i+1][j+1],indices[i+1][j]]
            if sign < 0:
                quad.reverse()
            mesh.faces.extend(([quad[0],quad[1],quad[2]], [quad[0],quad[2],quad[3]]))
    return sign


def build_side(body, cloth, hands, garment, garment_faces, rig, left):
    e, D, up, across, length = (rig[k] for k in ("elbow","direction","up","side","length"))
    cloth_p = garment["POSITION"].astype(float)
    mask = cloth_p[:,0] * rig["wrist"][0] > 0
    cloth_ids = np.flatnonzero(mask)
    tree = cKDTree(cloth_p[mask])

    def sample_weights(point):
        dist, near = tree.query(point, k=5)
        factors = 1 / np.maximum(dist, .0001)**2
        ids = cloth_ids[near]
        return packed_weights(garment["JOINTS_0"][ids], garment["WEIGHTS_0"][ids], factors/factors.sum())

    # Sample the authored open hand boundary, preserving each original endpoint
    # plus edge midpoints. Every new boundary position and skin weight agrees
    # with the corresponding point on the source triangle edge.
    segments = rig["segments"]
    angles = rig["angles"]
    a = np.stack((angles[:-1], (angles[:-1]+angles[1:])/2), axis=1).ravel()
    u = np.r_[a, 2*np.pi] / (2*np.pi)
    wrist, boundary_weights, boundary_normals = [], [], []
    for left_id, right_id in segments:
        ids = np.array([left_id, right_id])
        for blend in (np.array([1.,0.]), np.array([.5,.5])):
            wrist.append(blend @ hands["POSITION"][ids])
            boundary_normals.append(unit(blend @ hands["NORMAL"][ids]))
            boundary_weights.append(packed_weights(hands["JOINTS_0"][ids], hands["WEIGHTS_0"][ids], blend))
    wrist = np.asarray(wrist)
    base = wrist.mean(axis=0)
    ang = a + rig["start_angle"]
    cv, sv = -np.cos(ang), np.sin(ang)
    circumference = a / (2*np.pi)
    outward = np.outer(cv,up) + np.outer(sv,across)
    rows, skin_weights, uvs, centers = [], [], [], []
    stations = [0.,.065,.065,.13,.22,.34,.46,.59,.72,.84,.94,1.]
    for i, t in enumerate(stations):
        center = (1-t)*base + t*(e + (.235 + ROLL_SHIFT)*length*D)
        centers.append(center)
        broad = 1-(1-t)**1.8
        taper = 1 + .065*np.cos(2*ang-.3) + .034*np.sin(3*ang+.8)
        # The extensor side of the forearm is slightly fuller than its inside.
        side_axis = .0390 * taper * (1+.055*np.maximum(sv,0))
        top_axis = .0330 * taper * (1+.07*np.maximum(cv,0))
        target = np.outer(cv*top_axis,up)+np.outer(sv*side_axis,across)
        radial = (1-broad)*(wrist-base) + broad*target
        radial += np.outer(sv,across)*(.0016*np.sin(np.pi*t))
        # Keep the authored wrist opening exact and bring the exposed muscle
        # bellies closer to the relatively narrow bony section of the wrist.
        radial *= 1 - .216*(1-np.exp(-4*t))
        # Two extensor ridges diverge proximally. The smaller flexor on the
        # inside faces the camera in a relaxed pose. Relief fades into both ends.
        envelope = (1-np.exp(-(t/.11)**2))*np.exp(-((t-.32)/.31)**2)
        ridges = np.zeros_like(circumference)
        for path,width,height in ((.41-.05*t,.042,.00115), (.59+.07*t,.048,.00095),
                                  (.10+.025*t,.055,.00105)):
            offset = (circumference-path+.5) % 1 - .5
            ridges += height*np.exp(-(offset/width)**2)
        radial += outward*(envelope*ridges)[:,None]
        # The covered end disappears inside the rolled fabric. Taper there
        # so a sharply flexing elbow cannot push bare skin through the fold.
        underfold = np.clip((t-.795)/.205,0.,1.)
        radial *= 1 - .37*underfold*underfold*(3-2*underfold)
        ring = center + radial
        rows.append(ring)
        row_weights = []
        mix = min(1.,t/.32)
        mix = mix*mix*(3-2*mix)
        for j,point in enumerate(ring):
            joint, blend = sample_weights(point)
            prev_j, prev_w = boundary_weights[j]
            row_weights.append(packed_weights(np.stack([prev_j,joint]), np.stack([prev_w,blend]),
                                              np.array([1-mix,mix])))
        skin_weights.append(row_weights)
        start_v = .505 if left else .524
        v = start_v + .012*t/.065 if i<2 else .075 + (.49-.075)*(t-.065)/.935
        uvs.append(np.column_stack((.08+.84*u, np.full_like(u,v))))
    arm_winding = add_loft(body, rows, skin_weights, uvs, centers, skip=(1,), wrist_normals=np.array(boundary_normals))
    arm_rows = np.asarray(rows)
    arm_centers = np.asarray(centers)
    arm_weights = np.asarray(skin_weights)

    # Cross-sections of the authored garment produce a contour following the
    # existing elbow and its asymmetry instead of an ideal cylinder.
    edges = np.sort(np.vstack([garment_faces[:,[0,1]],garment_faces[:,[1,2]],garment_faces[:,[2,0]]]),axis=1)
    edges = np.unique(edges[mask[edges[:,0]]],axis=0)
    ta = (cloth_p-e) @ D / length
    count = 64
    angles = np.arange(count)*2*np.pi/count
    radial_dirs = np.outer(-np.cos(angles),up) + np.outer(np.sin(angles),across)
    angles_in_arm = (angles - rig["start_angle"]) % (2*np.pi)
    lower_angle = np.searchsorted(np.r_[a, 2*np.pi], angles_in_arm, side="right") - 1
    upper_angle = (lower_angle + 1) % len(a)
    along = (angles_in_arm - a[lower_angle]) / np.diff(np.r_[a, 2*np.pi])[lower_angle]

    def arm_contact(station, clearance):
        lower = np.searchsorted(stations, station) - 1
        upper = lower + 1
        fraction = (station-stations[lower]) / (stations[upper]-stations[lower])
        # Use the same diagonal as the arm loft. The cloth follows the local
        # interpolated skin weights so the contact stays seated as it flexes.
        cells = (np.array([lower, lower, upper, upper])[:,None],
                 np.stack((lower_angle, upper_angle, upper_angle, lower_angle)))
        if arm_winding > 0:
            blend = np.stack((1 - np.maximum(along, fraction), np.maximum(along-fraction, 0),
                              np.minimum(along, fraction), np.maximum(fraction-along, 0)))
        else:
            blend = np.stack((np.maximum(1-along-fraction, 0), np.minimum(along, 1-fraction),
                              np.maximum(along+fraction-1, 0), np.minimum(fraction, 1-along)))
        contact = np.einsum("ij,ijk->jk", blend, arm_rows[cells])
        center = (1-fraction)*arm_centers[lower] + fraction*arm_centers[upper]
        radial = contact-center
        radial -= np.outer(radial @ D, D)
        contact += clearance*unit(radial)
        weights = arm_weights[cells]
        pair = [packed_weights(v[:, 0].astype(int), v[:, 1], mix)
                for v,mix in zip(weights.transpose(1,0,2,3), blend.T)]
        return contact, center, pair

    def cross_section(t):
        a, b = edges.T
        crosses = (ta[a]<t) != (ta[b]<t)
        a,b = a[crosses],b[crosses]
        f = (t-ta[a])/(ta[b]-ta[a])
        q = cloth_p[a] + f[:,None]*(cloth_p[b]-cloth_p[a]) - e - t*length*D
        angles0 = np.mod(np.arctan2(q@across,-q@up),2*np.pi)
        order = np.argsort(angles0)
        return np.interp(angles, angles0[order], np.linalg.norm(q[order],axis=1), period=2*np.pi)

    profile = [(.103,-.004,0),(.095,0,.035),(.111,.0038,.09),(.133,.005,.16),
               (.149,.0043,.23),(.161,.0018,.29),(.174,.0041,.36),(.189,.0063,.44),
               (.209,.0056,.52),(.228,.0049,.61),(.246,.0064,.70),(.267,.0077,.80),
               (.282,.0064,.88),(.291,.003,.94),(.292,-.002,.976),(.280,-.009,1.),
               (.252,-.018,.93),(.230,-.019,.88)]
    rows, cuff_weights, uvs, centers = [], [], [], []
    for i,(t,radius,v) in enumerate(profile):
        t += ROLL_SHIFT
        raise_lip = np.clip((v-.78)/.14, 0., 1.)
        center = e + (t*length + .0026*raise_lip**2*(3 - 2*raise_lip))*D
        uneven = .0019*np.sin(angles+v*1.2) + .00115*np.sin(2*angles-.8+v*.5)
        r = cross_section(t) + radius + .00065*np.sin(3*angles+v*2)
        ring = center + radial_dirs*r[:,None]+np.outer(uneven,D)
        if i < len(profile)-2:
            weights = [sample_weights(point) for point in ring]
        if i == len(profile)-3:
            contact, inner_center, inner_weights = arm_contact(.819, .0022)
            ring = .73*ring + .27*contact
            center = .73*center + .27*inner_center
            weights = [packed_weights(np.stack((j0,j1)), np.stack((w0,w1)), np.array([.73,.27]))
                       for (j0,w0),(j1,w1) in zip(weights, inner_weights)]
        elif i >= len(profile)-2:
            station, clearance = ((.854, -.0007), (.922, -.0016))[i-(len(profile)-2)]
            ring, center, weights = arm_contact(station, clearance)
        centers.append(center)
        rows.append(ring)
        cuff_weights.append(weights)
        u = np.linspace(.0625,.9375,count+1)
        uvs.append(np.column_stack((u,np.full_like(u,.0625+v*(.25-.0625)))))
    add_loft(cloth, rows, cuff_weights, uvs, centers)


def roll_sleeves(source, out):
    """Replace the long garment below the elbows with two continuous rigged arms."""
    skin, skin_faces, rigs = ring_data(source)
    sleeve, garment_faces = streams(source, 1)
    body = Geometry(skin,skin_faces)
    cloth = trim_sleeve(sleeve,garment_faces,rigs)
    for side, rig in rigs.items():
        build_side(body,cloth,skin,sleeve,garment_faces,rig,side=="left")
    body.save(out,out.d["meshes"][0]["primitives"][0])
    cloth.save(out,out.d["meshes"][1]["primitives"][0],compact=True)
