"""Fit the selected Tripo left hand to the animated BURNER hand topology."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from roll_first_person_sleeves import frame_data, ring_data, unit


# The Tripo source is normalized to a height of one. Each row marks the
# metacarpal/phalange centers and tip of a single digit, proximal to distal.
# The hand points toward -Y and its palm faces +Z.
DONOR_CHAINS = {
    "Thumb": ((.081, .406, .092), (.116, .348, .121), (.147, .309, .153), (.175, .257, .173)),
    "Index": ((.062, .277, .080), (.067, .190, .111), (.068, .109, .141), (.064, .043, .160)),
    "Middle": ((-.003, .271, .065), (-.002, .175, .086), (-.003, .079, .119), (-.005, .002, .147)),
    "Ring": ((-.062, .274, .062), (-.059, .191, .081), (-.063, .099, .101), (-.062, .030, .118)),
    "Pinky": ((-.120, .276, .070), (-.121, .218, .081), (-.126, .151, .094), (-.126, .097, .105)),
}
DONOR_WRIST = np.array([-.023, .507, .047])
PALM_FRAME = np.array([[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]])
SOURCE_PER_METRE = 2.4


def smoothstep(value):
    weight = np.clip(value, 0., 1.)
    return weight * weight * (3 - 2 * weight)


def make_axes(tangent, span):
    tangent = unit(tangent)
    span = unit(span - np.sum(tangent * span, axis=1, keepdims=True) * tangent)
    return np.stack((tangent, span, np.cross(tangent, span)), axis=2)


def chain_parameter(centers):
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
    return lengths / lengths[-1]


def match_digit_curves(rig, skin):
    joint_ids, origins = frame_data(rig)
    names = [rig.doc["nodes"][node_id].get("name", "") for node_id in joint_ids]
    for digit, donor in DONOR_CHAINS.items():
        chain = [next(i for i, name in enumerate(names) if "LeftHand" + digit + str(part) + "_" in name)
                 for part in range(1, 4)]
        centers = origins[chain].astype(float)
        end_weight = np.sum(skin["WEIGHTS_0"] * (skin["JOINTS_0"] == chain[-1]), axis=1)
        distal = skin["POSITION"][end_weight > .32]
        axis = unit(centers[-1] - centers[-2])
        projection = (distal - centers[-1]) @ axis
        tip = distal[projection > projection.max() - .003].mean(axis=0)
        centers = np.vstack((centers, tip))
        parameter = chain_parameter(centers)
        yield CubicSpline(parameter, centers), CubicSpline(parameter, donor)


class Correspondence:
    def __init__(self, rig, skin, wrist, donor):
        self.wrist = wrist
        self.warp_offset = np.zeros(3)
        self.curves = tuple(match_digit_curves(rig, skin))
        parameters = np.linspace(0., 1., 49)
        curve_samples = np.concatenate([curve(parameters) for curve, _ in self.curves], axis=0)
        self.curve_tree = cKDTree(curve_samples)
        self.parameters = parameters

        mesh = donor.doc["meshes"][0]["primitives"][0]
        attributes = mesh["attributes"]
        positions = donor.values(attributes["POSITION"])
        # The black Tripo sleeve starts well above this cutoff. Only skin may
        # contribute geometry or color to the separate cloth sleeve in Unity.
        bare_hand = positions[:, 1] < .565
        self.donor_indices = np.flatnonzero(bare_hand)
        self.donor_points = positions[bare_hand]
        self.donor_normals = donor.values(attributes["NORMAL"])[bare_hand]
        self.donor_uv = donor.values(attributes["TEXCOORD_0"])[bare_hand]
        self.donor_tree = cKDTree(self.donor_points, leafsize=20)

        # Anchor the hand's palm at its authored wrist and center knuckle.
        # The proximal correction fades out at the wrist instead of twisting it.
        middle, donor_middle = self.curves[2]
        self.warp_offset = donor_middle(0.) - self.palm(middle(0.))

    def palm(self, points):
        local = (points - self.wrist) @ PALM_FRAME
        travel = smoothstep(-local[..., 1] / .122)
        return DONOR_WRIST + SOURCE_PER_METRE * local + travel[..., None] * self.warp_offset

    def project(self, points, normals, digit=None):
        mapped = self.palm(points)
        mapped_normals = normals @ PALM_FRAME
        _, nearest = self.curve_tree.query(points)
        selected, station = np.divmod(nearest, len(self.parameters))
        if digit is not None:
            selected = np.where(digit >= 0, digit, selected)
        for index, (curve, donor) in enumerate(self.curves):
            mask = selected == index
            if not mask.any():
                continue
            points_on_digit = points[mask]
            t = self.parameters[station[mask]].copy()
            if digit is not None:
                samples = curve(self.parameters)
                t = self.parameters[cKDTree(samples).query(points_on_digit)[1]]
            for _ in range(3):
                after = points_on_digit - curve(t)
                direction = curve(t, 1)
                delta = np.sum(after * direction, axis=1) / np.maximum(np.sum(direction ** 2, axis=1), 1e-8)
                t = np.clip(t + delta, 0., 1.)
            target_axes = make_axes(curve(t, 1), np.array([0., 0., -1.]))
            donor_axes = make_axes(donor(t, 1), np.array([1., 0., 0.]))
            section = np.einsum("ni,nij->nj", points_on_digit - curve(t), target_axes)
            sought = donor(t) + np.einsum("ni,nji->nj", section * SOURCE_PER_METRE, donor_axes)
            direction = np.einsum("ni,nij->nj", normals[mask], target_axes)
            new_normals = np.einsum("ni,nji->nj", direction, donor_axes)
            blend = smoothstep((t - .012) / .16)[:, None]
            mapped[mask] += blend * (sought - mapped[mask])
            mapped_normals[mask] += blend * (new_normals - mapped_normals[mask])

        mapped_normals = unit(mapped_normals)
        distance, candidates = self.donor_tree.query(mapped, k=16)
        facing = np.einsum("nki,ni->nk", self.donor_normals[candidates], mapped_normals)
        score = distance + .018 * (1 - facing)
        choice = np.argmin(score, axis=1)
        chosen = candidates[np.arange(len(points)), choice]
        gap = distance[np.arange(len(points)), choice]
        dot = facing[np.arange(len(points)), choice]
        confidence = (1 - smoothstep((gap - .024) / .045)) * smoothstep((dot + .30) / .72)
        return chosen, mapped, mapped_normals, confidence

    def query(self, points, normals, digit=None):
        """Sample the donor atlas in target bind space, with confidence per sample."""
        chosen, _, _, confidence = self.project(np.asarray(points), np.asarray(normals), digit)
        return self.donor_uv[chosen], confidence


@dataclass
class HandFit:
    vertex_ids: np.ndarray
    positions: np.ndarray
    normals: np.ndarray
    tangents: np.ndarray
    donor_uv: np.ndarray
    influence: np.ndarray
    correspondence: Correspondence

    def query(self, points, normals, digit=None):
        return self.correspondence.query(points, normals, digit)


def face_normals(positions, faces):
    triangles = positions[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    result = np.zeros_like(positions)
    for corner in range(3):
        np.add.at(result, faces[:, corner], normals)
    return unit(result)


def bending_samples(rig, skin, vertices):
    definition = rig.doc["skins"][0]
    accessor = rig.doc["accessors"][definition["inverseBindMatrices"]]
    inverse_bind = np.frombuffer(rig.view(accessor["bufferView"]), dtype="<f4", count=accessor["count"] * 16,
                                 offset=accessor.get("byteOffset", 0)).reshape(-1, 4, 4).transpose(0, 2, 1)
    joints = skin["JOINTS_0"][vertices]
    weights = skin["WEIGHTS_0"][vertices, :, None, None]
    roots = rig.doc["scenes"][rig.doc["scene"]]["nodes"]

    def local(node):
        if "matrix" in node:
            return np.array(node["matrix"]).reshape(4, 4).T
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(node.get("rotation", (0, 0, 0, 1))).as_matrix()
        matrix[:3, :3] *= node.get("scale", (1, 1, 1))
        matrix[:3, 3] = node.get("translation", (0, 0, 0))
        return matrix

    for animation in rig.doc["animations"]:
        channels = [(channel["target"], animation["samplers"][channel["sampler"]])
                    for channel in animation["channels"]]
        sampled = [(target, rig.values(pair["input"]).ravel(), rig.values(pair["output"]))
                   for target, pair in channels]
        end = max(times[-1] for _, times, _ in sampled)
        for time in np.linspace(0, end, min(33, max(5, round(12 * end) + 1))):
            nodes = [node.copy() for node in rig.doc["nodes"]]
            for target, times, values in sampled:
                nodes[target["node"]][target["path"]] = values[np.abs(times - time).argmin()]
            transforms = {}

            def walk(index, parent):
                world = parent @ local(nodes[index])
                transforms[index] = world
                for child in nodes[index].get("children", ()):
                    walk(child, world)

            for index in roots:
                walk(index, np.eye(4))
            matrices = np.array([transforms[joint] for joint in definition["joints"]]) @ inverse_bind
            yield (matrices[joints] * weights).sum(axis=1)


def smooth_surface(positions, faces, offset, limit, fixed, bends):
    # Average displacements across true edges of each digit, never across an
    # open gap. The fit is bounded again after averaging.
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    x, y = np.concatenate((edges, edges[:, ::-1]), axis=0).T
    strength = 1 / np.maximum(.002, np.linalg.norm(positions[x] - positions[y], axis=1))
    totals = np.bincount(x, strength, minlength=len(positions))
    for _ in range(3):
        accumulated = np.zeros_like(offset)
        np.add.at(accumulated, x, offset[y] * strength[:, None])
        offset = .53 * offset + .47 * accumulated / np.maximum(totals[:, None], 1e-6)
        length = np.linalg.norm(offset, axis=1)
        offset *= np.minimum(1., limit / np.maximum(length, 1e-12))[:, None]
        offset[fixed] = 0.

    def oriented_area(points):
        tri = points[:, faces]
        return np.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0])

    linear = bends[:, :, :3, :3]
    translation = bends[:, :, :3, 3]
    orig = np.einsum("pvij,vj->pvi", linear, positions) + translation
    baseline = oriented_area(orig)
    area = np.linalg.norm(baseline, axis=2)
    valid = area > 1e-9
    for _ in range(12):
        posed = orig + np.einsum("pvij,vj->pvi", linear, offset)
        edited = oriented_area(posed)
        new_area = np.linalg.norm(edited, axis=2)
        cosine = np.sum(baseline * edited, axis=2) / np.maximum(area * new_area, 1e-20)
        unsafe = np.any(valid & ((cosine < .48) | (new_area < .44 * area) | (new_area > 2.30 * area)), axis=0)
        if not unsafe.any():
            break
        offset[np.unique(faces[unsafe])] *= .58
    return offset


def fit_left_hand(rig, donor):
    """Transfer donor surface proportions with the left wrist rim fixed."""
    skin, faces, arms = ring_data(rig)
    source_positions = skin["POSITION"].astype(float)
    left = source_positions[:, 0] < 0
    ids = np.flatnonzero(left)
    wrist_ids = np.unique(arms["left"]["segments"])
    wrist = source_positions[wrist_ids].mean(axis=0)
    mapping = Correspondence(rig, skin, wrist, donor)

    # Weld positional duplicates for the displacement calculation. The layout,
    # original UVs, separate vertex normals and rig weights remain intact.
    _, index, vertex_map = np.unique(source_positions[ids].round(6), axis=0,
                                    return_index=True, return_inverse=True)
    vertices = ids[index]
    positions = source_positions[vertices]
    summed = np.zeros_like(positions)
    np.add.at(summed, vertex_map, skin["NORMAL"][ids])
    normals = unit(summed)
    chosen, samples, sample_normals, confidence = mapping.project(positions, normals)
    height = np.sum((mapping.donor_points[chosen] - samples) * sample_normals, axis=1) / SOURCE_PER_METRE
    away_from_wrist = smoothstep((wrist[0] - positions[:, 0] - .011) / .036)
    seam_vertices = np.isin(np.arange(len(positions)), vertex_map[np.isin(ids, wrist_ids)])
    gain = confidence * np.where(seam_vertices, 0., away_from_wrist)
    # The hand silhouette follows the scan. Keep the palmar corrections small
    # so previously animated visual contacts are stable at full flexion.
    palmar = smoothstep((-normals[:, 1] - .05) / .85)
    limit = .004 - .0024 * palmar
    height = np.clip(height, -limit, limit) * gain
    left_faces = vertex_map[np.searchsorted(ids, faces[np.all(left[faces], axis=1)])]
    identity = np.broadcast_to(np.eye(4), (len(positions), 4, 4))
    bends = np.array([identity, *bending_samples(rig, skin, vertices)])
    offset = smooth_surface(positions, left_faces, normals * height[:, None], limit * gain, seam_vertices, bends)
    edited = source_positions.copy()
    edited[ids] = (positions + offset)[vertex_map]

    old_shape = face_normals(source_positions, faces)
    new_shape = face_normals(edited, faces)
    blended_normals = unit(skin["NORMAL"][ids] + (new_shape - old_shape)[ids] * .8)
    unchanged = np.linalg.norm(edited[ids] - source_positions[ids], axis=1) < 1e-7
    blended_normals[unchanged] = skin["NORMAL"][ids][unchanged]
    tangents = skin["TANGENT"][ids].copy()
    new_span = tangents[:, :3] - np.sum(tangents[:, :3] * blended_normals, axis=1, keepdims=True) * blended_normals
    tangents[~unchanged, :3] = unit(new_span)[~unchanged]
    uv, influence = mapping.query(source_positions[ids], skin["NORMAL"][ids])
    return HandFit(ids, edited[ids].astype("f4"), blended_normals.astype("f4"), tangents,
                   uv, influence, mapping)
