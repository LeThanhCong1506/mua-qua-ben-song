"""Refine the wrist and dorsal hand shape without changing the BURNER rig."""

import numpy as np
from scipy.interpolate import CubicSpline

from first_person_palm_routes import THUMB_RADIAL_CUT, WRIST_CHART_CONNECTOR, WRIST_CHART_RING
from first_person_thumb_web import INDEX_WRAP_CUT, THUMB_WEB_CUT
from roll_first_person_sleeves import frame_data, ring_data, unit
from tripo_left_hand_fit import bending_samples, face_normals, smooth_surface


def assembled_stream(out, index):
    """Read a writable accessor view of the assembled skin or clothing mesh."""
    accessor = out.d["accessors"][index]
    view = out.d["bufferViews"][accessor["bufferView"]]
    dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[accessor["componentType"]])
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[accessor["type"]]
    return np.ndarray((accessor["count"], width), dtype=dtype, buffer=out.binary,
                      offset=view.get("byteOffset", 0) + accessor.get("byteOffset", 0),
                      strides=(view.get("byteStride", dtype.itemsize * width), dtype.itemsize))


def _ease(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3 - 2*t)


def _digit_centers(points, joints, weights, names, origins, side):
    """Trace each digit in the wrist frame, using the skin for its last station."""
    for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        labels = [side.title() + "Hand" + digit + str(i) + "_" for i in range(1, 4)]
        chain = [next(i for i, name in enumerate(names) if label in name) for label in labels]
        bases = origins[chain]
        last_weight = np.sum(weights*(joints == chain[-1]), axis=1)
        pad = points[last_weight > .56]
        end = pad[pad[:, 0] > pad[:, 0].max() - .003].mean(axis=0)
        stations = np.vstack((bases, end))
        path = CubicSpline(stations[:, 0], stations[:, 1:], bc_type="natural")
        yield path, stations[:, 0], .019 if digit == "Thumb" else .015


def _digit_slimming(points, fingers):
    length = points[:, 0]
    delta = np.zeros_like(points)
    influence = np.zeros_like(length)
    for path, stations, radius in fingers:
        root, _, distal, tip = stations
        station = np.clip(length, root, tip)
        center = np.column_stack((length, path(station)))
        axis = unit(np.column_stack((np.ones_like(length), path(station, 1))))
        across = unit(np.cross(np.array((0., 0., 1.)), axis))
        upper = np.cross(axis, across)
        local = points - center
        u = np.sum(local*across, axis=1)
        v = np.sum(local*upper, axis=1)
        strength = (_ease((length-root+.003)/.021)
                    * (1 - _ease((np.hypot(u, v)-radius)/.012)))
        # The pads facing the palm keep their contact. Trim the surrounding
        # sidewalls and recede only the dorsal part of the distal cap.
        exposed = _ease((v + .009)/.0085)
        end = _ease((length-distal)/(.82*(tip-distal)))
        correction = (-.078*u[:,None]*across
                      - .078*np.maximum(v+.007, 0)[:,None]*upper
                      - .0018*end[:,None]*axis)
        delta += (strength*exposed)[:,None]*correction
        influence += strength
    return delta / np.maximum(1., influence)[:,None]


def _base_shape(points, knuckles):
    length, width, depth = points.T
    # Preserve the source taper from the forearm into the wrist. A slight
    # width adjustment spans the rim without forming a second bulge behind it.
    wrist = _ease((length + .050) / .044) * (1 - _ease((length + .006) / .025))
    # Pull the convex dorsal pad down between the extensor tracks.
    near_hand = _ease((length - .027) / .030) * (1 - _ease((length - .078) / .034))
    dorsal = _ease((depth - .002) / .018)
    pad = near_hand * dorsal
    center = knuckles[0] * _ease(length / .117)
    outer = .79 + .21*np.exp(-((width - center) / .043)**2)
    tendon = np.zeros_like(pad)
    stretch = _ease((length - .028) / .092)
    for span in knuckles:
        track = span * (.26 + .74*stretch)
        tendon += .00063*np.exp(-.5*((width - track) / .0047)**2)
    width_delta = .018*wrist*width - .029*pad*(width - center)
    depth_delta = -.015*wrist*depth - pad*(.0056*outer - tendon)
    return np.column_stack((np.zeros_like(length), width_delta, depth_delta))


def _size_delta(points, palm_center, fingers):
    length, width, depth = points.T
    # Keep the established wrist and end the reduction as the finger-specific
    # contours take over. Preserve the deeper load-bearing palm pads.
    palm = (_ease((length-.035)/.030) * (1 - _ease((length-.111)/.038))
            * _ease((depth+.027)/.013))
    width_delta = -.068*palm*(width-palm_center)
    depth_delta = -.070*palm*np.maximum(depth+.024, 0)
    return np.column_stack((np.zeros_like(length), width_delta, depth_delta)) + _digit_slimming(points, fingers)


def _stable_size(rig, skin, ids, positions, faces, offset):
    # Weld split UV vertices for the solver and keep changes bounded by the
    # artist's field. Use the same bend constraints as the fitted left hand.
    _, representatives, inverse = np.unique(positions.round(6), axis=0, return_index=True, return_inverse=True)
    vertices = positions[representatives]
    offset = offset[representatives]
    capacity = np.linalg.norm(offset, axis=1)
    frames = np.array([np.broadcast_to(np.eye(4), (len(vertices), 4, 4)),
                       *bending_samples(rig, skin, ids[representatives])])
    result = smooth_surface(vertices, inverse[faces], offset, capacity, capacity < 1e-8, frames)
    return result[inverse]


def _smooth_left_palm_edge(source, positions, faces, normals, tangents):
    """Restore smooth shading from the index web down to the wrist."""
    # Atlas islands have separate vertex records. Deforming the hand can give
    # the two records different shading although they still occupy one point.
    # Follow the original cut from the thumb around the index fingertip and
    # back to the index/middle web. The next point belongs to the middle finger.
    edge = [946, 1671, 969, *THUMB_WEB_CUT[:-1], *INDEX_WRAP_CUT,
            *THUMB_RADIAL_CUT, *WRIST_CHART_RING, *WRIST_CHART_CONNECTOR]
    # Use the source's own smoothing groups and skin binding to distinguish
    # a UV split from an intentionally sharp edge or independently moving skin.
    identity = np.column_stack((source["POSITION"].round(6), source["NORMAL"].round(5),
                                source["JOINTS_0"], source["WEIGHTS_0"]))
    _, inverse = np.unique(identity, axis=0, return_inverse=True)
    triangles = positions[faces].astype(float)
    first = unit(np.roll(triangles, 1, axis=1) - triangles)
    second = unit(np.roll(triangles, -1, axis=1) - triangles)
    angles = np.arccos(np.clip(np.sum(first * second, axis=2), -1., 1.))
    weights = np.bincount(faces.ravel(), weights=angles.ravel(), minlength=len(positions))
    for group in np.unique(inverse[edge]):
        indices = np.flatnonzero(inverse == group)
        if np.ptp(source["TEXCOORD_0"][indices], axis=0).max() < 1.e-5:
            continue
        if np.all(normals[indices] == normals[indices[0]]):
            continue
        shared = unit(np.sum(normals[indices] * weights[indices, None], axis=0))
        normals[indices] = shared
        # The two islands retain their distinct UV directions and handedness.
        tangent = tangents[indices, :3]
        tangents[indices, :3] = unit(tangent - np.outer(tangent @ shared, shared))


def reshape_hands(rig, out):
    """Adjust both assembled hands in place after building sleeves and donor fit."""
    src, _, sides = ring_data(rig)
    joint_ids, origins = frame_data(rig)
    joint_names = [rig.doc["nodes"][index].get("name", "") for index in joint_ids]
    primitive = out.d["meshes"][0]["primitives"][0]
    attributes = primitive["attributes"]
    pos, normals, tangents = (assembled_stream(out, attributes[name])
                              for name in ("POSITION", "NORMAL", "TANGENT"))
    skin = {name: assembled_stream(out, attributes[name]) for name in ("JOINTS_0", "WEIGHTS_0")}
    faces = assembled_stream(out, primitive["indices"]).reshape(-1, 3)
    for side, frame in sides.items():
        rim = src["POSITION"][np.unique(frame["segments"])].astype(float)
        wrist = np.unique(rim.round(6), axis=0).mean(axis=0)
        axes = np.column_stack([frame["direction"], frame["side"], frame["up"]])
        knuckles = []
        for digit in ("Middle", "Ring"):
            prefix = side.title() + "Hand" + digit + "1_"
            index = next(i for i, name in enumerate(joint_names) if prefix in name)
            knuckles.append((origins[index] - wrist) @ axes[:, 1])
        on_side = pos[:, 0] * wrist[0] > 0
        ids = np.flatnonzero(on_side)
        local_faces = np.searchsorted(ids, faces[on_side[faces].all(axis=1)])
        local = (pos[ids] - wrist) @ axes
        joint_positions = (origins - wrist) @ axes
        fingers = tuple(_digit_centers(local, skin["JOINTS_0"][ids], skin["WEIGHTS_0"][ids],
                                       joint_names, joint_positions, side))
        palm_center = np.mean([finger[0](finger[1][0])[0] for finger in fingers[1:]])
        base = pos[ids] + _base_shape(local, knuckles) @ axes.T
        size = _size_delta(local, palm_center, fingers) @ axes.T
        stable = base + _stable_size(rig, skin, ids, base, local_faces, size)
        desired = base + size
        moved = np.any(stable.astype("f4") != pos[ids], axis=1)
        # Apply the field analytically, then adjust normals in the small areas
        # where animation safety changes the final contour.
        def total(points):
            return _base_shape(points, knuckles) + _size_delta(points, palm_center, fingers)

        correction = face_normals(stable, local_faces) - face_normals(desired, local_faces)
        ids, local = ids[moved], local[moved]
        # Map the authored normals and tangents through the same smooth
        # deformation as the vertices, rather than blurring across UV seams.
        step = np.eye(3)*.00004
        gradients = [(total(local + direction)-total(local - direction)) / .00008 for direction in step]
        jacobian = np.eye(3) + np.stack(gradients, axis=2)
        original_normal = normals[ids] @ axes
        normal = np.linalg.solve(jacobian.transpose(0, 2, 1), original_normal[..., None])[..., 0]
        normal = unit(unit(normal) + correction[moved] @ axes)
        tangent = np.einsum("nij,nj->ni", jacobian, tangents[ids, :3] @ axes)
        tangent -= normal * np.sum(tangent * normal, axis=1, keepdims=True)
        pos[ids] = stable[moved]
        normals[ids] = normal @ axes.T
        tangents[ids, :3] = unit(tangent) @ axes.T

    _smooth_left_palm_edge(src, pos, faces, normals, tangents)
    accessor = out.d["accessors"][attributes["POSITION"]]
    accessor["min"], accessor["max"] = pos.min(axis=0).tolist(), pos.max(axis=0).tolist()
