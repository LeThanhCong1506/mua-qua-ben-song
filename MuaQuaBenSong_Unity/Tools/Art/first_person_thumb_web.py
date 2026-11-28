"""Blend the left hand's skin across UV cuts from the index to the wrist."""

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial import cKDTree

from first_person_nails import _plate_mask, _stock_map
from first_person_palm_routes import THUMB_PAD_CUT, WRIST_CHART_CONNECTOR, WRIST_CHART_RING
from roll_first_person_sleeves import frame_data, streams, unit
from tripo_left_hand_texture import _rasterize, _sample, _smoothstep


# Vertices along the BURNER rig's cut. Its two UV borders share these bind
# locations. The first and last segments fade back into the surrounding skin.
THUMB_WEB_CUT = (1012, 988, 850, 848, 849, 738, 739, 564, 563, 1402, 1403, 254)
# Continue along the radial side, around the distal pad, and back along the
# ulnar side to the index/middle web. The next vertex belongs to the middle finger.
INDEX_WRAP_CUT = (254, 257, 270, 1422, 1425, 214, 215, 1449, 190, 191, 1475, 1757,
                  159, 156, 1742, 1749, 1465, 183, 180, 1459, 231, 230, 1791, 1790,
                  1784, 1783, 1586, 1386, 1389, 1127)


def _border_frames(sides, t, normals, tangents):
    """Interpolate the skinned mesh's tangent basis on each side of a UV cut."""
    a, b = sides[:, 0], sides[:, 1]
    blend = t[None, :, None]
    n = unit((1.-blend)*normals[a, None] + blend*normals[b, None])
    tan = (1.-blend)*tangents[a, None] + blend*tangents[b, None]
    tangent = unit(tan[:, :, :3] - n*np.sum(n*tan[:, :, :3], axis=-1, keepdims=True))
    bitangent = np.sign(tan[:, :, 3:4])*np.cross(n, tangent)
    return np.stack((tangent, bitangent, n), axis=-1)


def thumb_web_samples(rig, hands, size, *, fitted_basis=None):
    return _cut_samples(rig, hands, size, THUMB_WEB_CUT + INDEX_WRAP_CUT[1:], fitted_basis, finger=True)


def wrist_cut_samples(rig, hands, size, fitted_basis):
    """Pair the wrist chart, its short connector and the root of the thumb."""
    cuts = (WRIST_CHART_RING + (WRIST_CHART_RING[0],), THUMB_PAD_CUT, WRIST_CHART_CONNECTOR)
    return [_cut_samples(rig, hands, size, cut, fitted_basis, finger=False) for cut in cuts]


def _cut_samples(rig, hands, size, cut, fitted_basis, *, finger):
    data, faces = streams(rig, 0)
    pos, uv = data["POSITION"], data["TEXCOORD_0"]
    faces = faces[(pos[faces, 0] < 0).all(axis=1)]
    _, welded = np.unique(pos.round(6), axis=0, return_inverse=True)
    route = welded[list(cut)]
    keys = {tuple(sorted(edge)): [] for edge in zip(route[:-1], route[1:])}
    for face in faces:
        for i in range(3):
            a, b, third = np.roll(face, -i)
            key = tuple(sorted((welded[a], welded[b])))
            if key in keys:
                keys[key].append((a, b, third))

    borders, inward, points, fades, frames = [], [], [], [], []
    previous = None
    for index, (start, stop) in enumerate(zip(route[:-1], route[1:])):
        sides = keys[tuple(sorted((start, stop)))]
        if len(sides) != 2:
            raise ValueError("The hand cut must have two matching border faces")
        sides = np.array([(a, b, c) if welded[a] == start else (b, a, c)
                          for a, b, c in sides])
        corners = uv[sides] * size
        if previous is not None and np.linalg.norm(corners[1, 0] - previous) < np.linalg.norm(corners[0, 0] - previous):
            corners = corners[::-1]
            sides = sides[::-1]
        previous = corners[0, 1]
        direction = corners[:, 1] - corners[:, 0]
        length = np.linalg.norm(direction, axis=1)
        if np.any(length < 1.e-4):
            raise ValueError("Degenerate UV on the left hand cut")
        perpendicular = direction[:, ::-1] * [-1., 1.] / length[:, None]
        perpendicular *= np.sign(np.sum(perpendicular*(corners[:, 2] - corners[:, 0]), axis=1))[:, None]
        steps = int(np.ceil(2.*length.max()))
        t = (np.arange(steps) + .5) / steps
        if fitted_basis is not None:
            frames.append(_border_frames(sides, t, *fitted_basis))
        borders.append(corners[:, None, 0] + direction[:, None]*t[None, :, None])
        inward.append(np.repeat(perpendicular[:, None], steps, axis=1))
        a, b = pos[list(cut[index:index+2])]
        points.append(a + t[:, None]*(b-a))
        fade = np.ones(steps)
        if finger and index == 0:
            fade = _smoothstep(t)
        elif index == len(route)-2 and cut[0] != cut[-1]:
            fade = _smoothstep(1.-t)
        fades.append(fade)

    border = np.concatenate(borders, axis=1)
    direction = np.concatenate(inward, axis=1)
    anchors = np.concatenate(points)
    taper = np.concatenate(fades)
    row, col, vertices, bary = _rasterize(uv, faces, size)
    left, right = hands["left"], hands["right"]
    physical = np.einsum("ij,ijk->ik", bary, pos[vertices])
    centers = np.column_stack((col+.5, row+.5))
    distance, closest = cKDTree(border.reshape(-1, 2)).query(centers)
    side, station = np.divmod(closest, len(anchors))
    # Select the compared skin, even where an unrelated UV island happens
    # to pass nearby in the atlas or an opposing finger is close in 3D.
    radius = np.linalg.norm(physical-anchors[station], axis=1)
    scale = size[0]/2048.
    valid = _smoothstep(1. - radius/.0065) * _smoothstep(1. - distance/(25.*scale)) * taper[station]
    if finger:
        valid *= left.distance > .025
        index_start, nail_fold = _index_protection(rig, data, hands, size, row, col, bary, vertices, station, fades, valid)
    else:
        # Retain the matched join across the physical wrist and separate arm
        # strip. The inner wrist chart is 9–17 mm farther along the hand.
        valid *= _smoothstep((left.distance-.003)/.004)
        index_start, nail_fold = None, None
    active = valid > 0.

    guard = max(2, round(8*scale))
    x0 = max(0, col[active].min()-guard)
    x1 = min(size[0], col[active].max()+guard+1)
    y0 = max(0, row[active].min()-guard)
    y1 = min(size[1], row[active].max()+guard+1)
    roi = np.s_[y0:y1,x0:x1]
    support = np.zeros((y1-y0, x1-x0), dtype=bool)
    inside = (row >= y0) & (row < y1) & (col >= x0) & (col < x1)
    support[row[inside]-y0, col[inside]-x0] = True
    reserve = np.zeros_like(support)
    ry, rx = right.rows-y0, right.columns-x0
    inside = (ry >= 0) & (ry < reserve.shape[0]) & (rx >= 0) & (rx < reserve.shape[1])
    reserve[ry[inside], rx[inside]] = True
    valid[active] *= ~reserve[row[active]-y0, col[active]-x0]
    outside, nearest = distance_transform_edt(~support, return_indices=True)
    eligible = (outside > 0.) & (outside <= guard)
    if reserve.any():
        eligible &= distance_transform_edt(~reserve) > outside+1.
    strength = np.zeros(support.shape, dtype=np.float32)
    strength[row[active]-y0, col[active]-x0] = valid[active]
    padding = np.nonzero(eligible & (strength[tuple(nearest)] > 0.))
    neighbors = tuple(axis[padding] for axis in nearest)
    edge_lock = valid[active]*_smoothstep(1. - distance[active]/(3.*scale))
    samples = (border, direction, (row[active], col[active]), side[active],
               station[active], valid[active], edge_lock, roi, padding, neighbors, strength[neighbors], nail_fold)
    if frames:
        return samples, np.concatenate(frames, axis=1), index_start
    return samples


def _index_protection(rig, data, hands, size, row, col, bary, vertices, station, fades, valid):
    """Protect the authored nail and stop the radial cut at the middle-finger web."""
    left = hands["left"]
    scale = size[0]/2048.
    joints, _ = frame_data(rig)
    index_joints = [i for i,j in enumerate(joints) if "LeftHandIndex" in rig.doc["nodes"][j]["name"]]
    index_weights = (np.isin(data["JOINTS_0"], index_joints)*data["WEIGHTS_0"]).sum(axis=1)
    index_influence = np.einsum("ij,ij->i", bary, index_weights[vertices])
    index_start = sum(len(fade) for fade in fades[:len(THUMB_WEB_CUT)-1])
    extension = station >= index_start
    valid *= np.where(extension, _smoothstep((index_influence-.4)/.45), left.distal_influence < .40)
    # Preserve the authored glossy nail plate and its rim. The fingertip pad
    # has the same bone influence as the nail, but needs continuous skin.
    stock_roughness = _stock_map(rig, "Surface", size)[row,col,1]
    nail = _plate_mask(row, col, stock_roughness, left.distal_influence*(index_influence > .75), size)
    plate_mask = np.zeros(size[::-1], dtype=bool)
    plate_mask[row[nail],col[nail]] = True
    nail_distance = distance_transform_edt(~plate_mask)[row,col]/scale
    valid *= _smoothstep((nail_distance-2.)/4.)
    # The projected Tripo nail is wider than the rig's original plate. Its
    # pale rim lies in index skin, several texels outside the actual plate.
    # Keep the authored nail untouched and register the surrounding fold to
    # the matching skin in the original UVs.
    fold = (nail_distance > 0.) & (nail_distance < 28.) & (index_influence > .95) & (left.distal_influence > .40)
    fold_uv = row[fold], col[fold]
    fold_guide = _stock_map(rig, "Color", size)[fold_uv].astype(float)
    nail_fold = (fold_uv, nail_distance[fold], fold_guide)
    return index_start, nail_fold


def match_thumb_web(atlas, samples, semantic):
    """Feather a paired skin border to the same edge color or roughness."""
    border, inward, interior, side, station, strength, edge_lock, roi, pad, nearest, pad_strength, nail_fold = samples
    image = np.array(atlas)
    # The packed surface contains occlusion and metallic data in R and B.
    channels = image if semantic == "Color" else image[:, :, 1:2]
    if semantic == "Color" and nail_fold is not None:
        fold, distance, guide = nail_fold
        current = channels[fold].astype(float)
        ring = distance >= 20.
        tint = np.median(current[ring] - guide[ring], axis=0)
        weight = 1.-_smoothstep((distance-11.)/10.)
        channels[fold] = np.rint(np.clip(current + weight[:, None]*(guide+tint-current), 0, 255))
    scale = atlas.width/2048.
    reading = []
    for edge, direction in zip(border, inward):
        values = [_sample(channels, (edge+direction*d*scale)/atlas.size) for d in (.75, 1.5, 2.5)]
        reading.append(gaussian_filter1d(np.mean(values, axis=0), 1.6*scale, axis=0, mode="nearest"))
    half_difference = (reading[1] - reading[0])*.5
    correction = (1.-2.*side)[:, None] * strength[:, None] * half_difference[station]
    corrected = channels[interior].astype(float) + correction
    # Use one border color at the cut itself, where texture filtering may
    # read different mixtures of interior texels and padding on each chart.
    shared = .5*(reading[0][station] + reading[1][station])
    corrected += edge_lock[:, None]*(shared - corrected)
    channels[interior] = np.clip(np.rint(corrected), 0, 255)
    # Bilinear and mipmap filtering sample beyond each island. Carry the
    # corrected interior shade out on both sides of this specific cut.
    region = channels[roi]
    previous = region[pad].astype(float)
    region[pad] = np.rint(previous + pad_strength[:, None]*(region[nearest]-previous))
    return Image.fromarray(image)


def match_index_normals(atlas, samples, frames, index_start):
    """Match fine surface slopes across the skin cut in the fitted mesh frame."""
    border, inward, texels, side, station, weights, _, roi, pad, nearest, _, _ = samples
    image = np.array(atlas)
    scale = atlas.width/2048.
    # Compare the normals in mesh space. Opposite UV islands can encode
    # the same surface slope with entirely different red and green values.
    reads = [_sample(image, (border + inward*d*scale).reshape(-1, 2)/atlas.size).reshape(*border.shape[:2], 3)
             for d in (.9, 1.6)]
    observed = unit(np.mean(reads, axis=0)/127.5 - 1.)
    world = np.einsum("stij,stj->sti", frames, observed)
    shared = unit(gaussian_filter1d(world.mean(axis=0), .8*scale, axis=0, mode="nearest"))
    local = unit(np.einsum("stij,ti->stj", frames, shared))

    row, col = texels
    centers = np.column_stack((col+.5, row+.5))
    distance = np.linalg.norm(centers - border[side, station], axis=-1)
    weight = weights*_smoothstep(1. - distance/(4.*scale))
    if index_start is not None:
        weight *= _smoothstep((station-index_start)/(10.*scale))
    valid = weight > 0.
    current = unit(image[texels]/127.5 - 1.)
    moved = unit(current + weight[:, None]*(local[side, station] - current))
    image[row[valid], col[valid]] = np.rint(np.clip((moved[valid]+1.)*127.5, 0, 255))

    # Carry the adjusted slopes into the same island's filter padding.
    region = image[roi]
    influence = np.zeros(region.shape[:2], dtype=np.float32)
    influence[row-roi[0].start, col-roi[1].start] = weight
    pad_weight = influence[nearest]
    used = pad_weight > 0.
    pad = tuple(axis[used] for axis in pad)
    neighbors = tuple(axis[used] for axis in nearest)
    previous = unit(region[pad]/127.5 - 1.)
    target = unit(region[neighbors]/127.5 - 1.)
    result = unit(previous + pad_weight[used, None]*(target - previous))
    region[pad] = np.rint(np.clip((result+1.)*127.5, 0, 255))
    return Image.fromarray(image)
