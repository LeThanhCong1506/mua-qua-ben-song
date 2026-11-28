"""Match the two UV borders from the left thumb web onto the index finger."""

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial import cKDTree

from roll_first_person_sleeves import streams
from tripo_left_hand_texture import _rasterize, _sample, _smoothstep


# Vertices along the BURNER rig's cut. Its two UV borders share these bind
# locations. The first and last segments fade back into the surrounding skin.
THUMB_WEB_CUT = (1012, 988, 850, 848, 849, 738, 739, 564, 563, 1402, 1403, 254)


def thumb_web_samples(rig, hands, size):
    data, faces = streams(rig, 0)
    pos, uv = data["POSITION"], data["TEXCOORD_0"]
    faces = faces[(pos[faces, 0] < 0).all(axis=1)]
    _, welded = np.unique(pos.round(6), axis=0, return_inverse=True)
    route = welded[list(THUMB_WEB_CUT)]
    keys = {tuple(sorted(edge)): [] for edge in zip(route[:-1], route[1:])}
    for face in faces:
        for i in range(3):
            a, b, third = np.roll(face, -i)
            key = tuple(sorted((welded[a], welded[b])))
            if key in keys:
                keys[key].append((a, b, third))

    borders, inward, points, fades = [], [], [], []
    previous = None
    for index, (start, stop) in enumerate(zip(route[:-1], route[1:])):
        sides = keys[tuple(sorted((start, stop)))]
        if len(sides) != 2:
            raise ValueError("The left thumb web must have two matching border faces")
        sides = np.array([(a, b, c) if welded[a] == start else (b, a, c)
                          for a, b, c in sides])
        corners = uv[sides] * size
        if previous is not None and np.linalg.norm(corners[1, 0] - previous) < np.linalg.norm(corners[0, 0] - previous):
            corners = corners[::-1]
        previous = corners[0, 1]
        direction = corners[:, 1] - corners[:, 0]
        length = np.linalg.norm(direction, axis=1)
        if np.any(length < 1.e-4):
            raise ValueError("Degenerate UV on the left thumb web")
        perpendicular = direction[:, ::-1] * [-1., 1.] / length[:, None]
        perpendicular *= np.sign(np.sum(perpendicular*(corners[:, 2] - corners[:, 0]), axis=1))[:, None]
        steps = int(np.ceil(2.*length.max()))
        t = (np.arange(steps) + .5) / steps
        borders.append(corners[:, None, 0] + direction[:, None]*t[None, :, None])
        inward.append(np.repeat(perpendicular[:, None], steps, axis=1))
        a, b = pos[list(THUMB_WEB_CUT[index:index+2])]
        points.append(a + t[:, None]*(b-a))
        fade = _smoothstep(t) if index == 0 else _smoothstep(1.-t) if index == len(route)-2 else np.ones(steps)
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
    valid = (_smoothstep(1. - radius/.0065) * _smoothstep(1. - distance/(25.*scale))
             * taper[station] * (left.distal_influence < .40) * (left.distance > .025))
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
    return (border, direction, (row[active], col[active]), side[active],
            station[active], valid[active], edge_lock, roi, padding, neighbors, strength[neighbors])


def match_thumb_web(atlas, samples, semantic):
    """Keep skin detail and feather the two sides towards the same edge tone."""
    border, inward, interior, side, station, strength, edge_lock, roi, pad, nearest, pad_strength = samples
    image = np.array(atlas)
    # The packed surface contains occlusion and metallic data in R and B.
    channels = image if semantic == "Color" else image[:, :, 1:2]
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
