"""Refine the wrist and dorsal hand shape without changing the BURNER rig."""

import numpy as np

from roll_first_person_sleeves import frame_data, ring_data, unit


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


def _shape_delta(points, knuckles, side):
    length, width, depth = points.T
    # Round out the pinched opening on both sides of the existing weld. Fade
    # completely before the sleeve at the proximal end and the digit roots.
    wrist = _ease((length + .047) / .034) * (1 - _ease((length + .001) / .020))
    if side == "left":
        # The authored left wrist tightly folds over the ulnar rim at full
        # flexion. Relax expansion in that small patch on both sides of the
        # weld so the original fold can compress without reversing a face.
        scale = (points - np.array([.003, -.032, .005])) / np.array([.012, .0048, .0048])
        wrist *= 1 - .82*np.exp(-.5*np.sum(scale*scale, axis=1))
    # Leave the palmar grip, thumb pad and fingers on their authored surfaces.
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
    width_delta = .116*wrist*width - .029*pad*(width - center)
    depth_delta = .052*wrist*depth - pad*(.0056*outer - tendon)
    return np.column_stack((np.zeros_like(length), width_delta, depth_delta))


def reshape_hands(rig, out):
    """Adjust both assembled hands in place after building sleeves and donor fit."""
    src, _, sides = ring_data(rig)
    joint_ids, origins = frame_data(rig)
    joint_names = [rig.doc["nodes"][index].get("name", "") for index in joint_ids]
    attributes = out.d["meshes"][0]["primitives"][0]["attributes"]
    pos, normals, tangents = (assembled_stream(out, attributes[name])
                              for name in ("POSITION", "NORMAL", "TANGENT"))
    for side, frame in sides.items():
        rim = src["POSITION"][np.unique(frame["segments"])].astype(float)
        wrist = np.unique(rim.round(6), axis=0).mean(axis=0)
        axes = np.column_stack([frame["direction"], frame["side"], frame["up"]])
        knuckles = []
        for digit in ("Middle", "Ring"):
            prefix = side.title() + "Hand" + digit + "1_"
            index = next(i for i, name in enumerate(joint_names) if prefix in name)
            knuckles.append((origins[index] - wrist) @ axes[:, 1])
        ids = np.flatnonzero(pos[:, 0] * wrist[0] > 0)
        local = (pos[ids] - wrist) @ axes
        delta = _shape_delta(local, knuckles, side)
        moved = np.any(delta != 0., axis=1)
        ids, local, delta = ids[moved], local[moved], delta[moved]
        # Map the authored normals and tangents through the same smooth
        # deformation as the vertices, rather than blurring across UV seams.
        step = np.eye(3)*.00004
        gradients = [(_shape_delta(local + direction, knuckles, side) - _shape_delta(local - direction, knuckles, side))
                     / .00008 for direction in step]
        jacobian = np.eye(3) + np.stack(gradients, axis=2)
        original_normal = normals[ids] @ axes
        normal = np.linalg.solve(jacobian.transpose(0, 2, 1), original_normal[..., None])[..., 0]
        normal = unit(normal)
        tangent = np.einsum("nij,nj->ni", jacobian, tangents[ids, :3] @ axes)
        tangent -= normal * np.sum(tangent * normal, axis=1, keepdims=True)
        pos[ids] += delta @ axes.T
        normals[ids] = normal @ axes.T
        tangents[ids, :3] = unit(tangent) @ axes.T

    accessor = out.d["accessors"][attributes["POSITION"]]
    accessor["min"], accessor["max"] = pos.min(axis=0).tolist(), pos.max(axis=0).tolist()
