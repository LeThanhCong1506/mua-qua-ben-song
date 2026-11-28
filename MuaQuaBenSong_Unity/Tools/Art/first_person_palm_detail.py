"""Bake localized palm flexion folds over the existing authored hand material."""

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

from first_person_wrist_detail import (
    CREASE_COLOR, CREASE_ROUGHNESS, LENGTH_MM, _smoothstep, wrist_folds,
)


def _palm_folds(distance, thumbward):
    """Evaluate the thenar arc and proximal transverse fold in millimetres."""
    arch_position = (distance - 22) / 73
    thumb_arc = 13.8 + 12.8*arch_position - 13.0*np.sin(np.pi*arch_position)
    thumb_arc += .72*np.sin(.31*distance + .06*thumbward)
    arch_width = .51 + .15*np.cos(.19*distance)
    arch_strength = _smoothstep((distance - 22)/12) * _smoothstep((95 - distance)/17)
    arch_strength *= .61 + .39*_smoothstep(.56 + .39*np.sin(.25*distance))
    thenar = arch_strength*np.exp(-.5*((thumbward - thumb_arc)/arch_width)**2)

    traverse = 76.2 + .29*thumbward + 2.3*np.sin(.102*thumbward + .56)
    width = .46 + .12*np.sin(.27*thumbward + 1.)
    arc = _smoothstep((thumbward + 31)/8) * _smoothstep((13 - thumbward)/7)
    interruptions = .56 + .44*_smoothstep(.50 + .48*np.sin(.68*thumbward + 1.6))
    transverse = .63*arc*interruptions*np.exp(-.5*((distance - traverse)/width)**2)
    return np.maximum(thenar, transverse)


# Landmarks on the fitted left hand's actual thenar, proximal transverse and
# distal transverse folds, traced in the open-hand pose. Coordinates are mm
# from the wrist and towards the thumb; the last column tapers the relief.
_LEFT_FLEXION_PATHS = (
    ((33, -3.4, 0), (44, -2.4, .34), (57, 1.7, .59), (68, 5.3, .86),
     (78.3, 10, .69), (90.6, 17, .98), (99, 23.9, 1), (102, 28.6, .75),
     (103.3, 32.7, .67), (101.2, 36.2, .53), (95.2, 42.3, .23), (93, 43.7, 0)),
    ((58.3, -22.5, 0), (63.4, -18.8, .28), (73, -10.6, .47), (79.7, -6.2, .65),
     (87.5, 1.3, .90), (93.2, 8.8, .79), (95.2, 12.9, .97), (100.9, 21.8, .64),
     (103.5, 25.7, .25), (105.9, 30.1, 0)),
    ((82.4, -27.8, 0), (87.2, -24.2, .23), (92.6, -17, .57), (96.2, -12.5, .65),
     (100.4, -2.3, .86), (103, 3.1, .94), (109.6, 12.3, .65), (113.2, 16.4, .53),
     (118.5, 23.3, .31), (121, 26, 0)),
)


def _fitted_fold_relief(points, landmarks):
    """Recess a soft fold with a narrow core wherever the donor skin bends."""
    nodes = np.asarray(landmarks, dtype=float)
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(nodes[:, :2], axis=0), axis=1))]
    spline = PchipInterpolator(length, nodes)
    steps = np.linspace(0., length[-1], int(np.ceil(length[-1] / .22)) + 1)
    curve = spline(steps)
    _, nearest = cKDTree(curve[:, :2]).query(points)
    tangent = spline.derivative()(steps)[:, :2]
    tangent /= np.maximum(1e-8, np.linalg.norm(tangent, axis=1, keepdims=True))
    across = np.column_stack((-tangent[:, 1], tangent[:, 0]))[nearest]
    offset = np.sum((points - curve[nearest, :2]) * across, axis=1)
    strength = curve[nearest, 2]
    width = .51 + .41 * strength
    # The broad shoulder carries through texture filtering, while the
    # narrower trough gives the fold a readable response to sidelight.
    core = .71 * np.exp(-.5 * (offset / width)**2)
    shoulder = .29 * np.exp(-.5 * (offset / (2.25 * width))**2)
    shade = strength * (core + shoulder)
    slope = strength * offset * (core / width**2 + shoulder / (2.25 * width)**2)
    return shade, slope[:, None] * across


def accent_left_palm_folds(bitmap, semantic, left):
    """Finish the three donor palm creases inside the existing skin maps."""
    if semantic not in ("Color", "Surface", "Normal"):
        raise ValueError(f"Unknown hand texture semantic {semantic!r}")
    is_palm = ((left.dorsal < -.50) & (left.distance > .025) & (left.distance < .128)
               & (left.thumbward > -.034) & (left.thumbward < .050))
    keys = left.rows[is_palm], left.columns[is_palm]
    points = 1000 * np.column_stack((left.distance[is_palm], left.thumbward[is_palm]))
    weight = _smoothstep((-left.dorsal[is_palm] - .50) / .33)
    height = np.zeros(len(points))
    gradient = np.zeros_like(points)
    for path in _LEFT_FLEXION_PATHS:
        fold, slope = _fitted_fold_relief(points, path)
        # Where two paths meet, share a single recess rather than adding two.
        gradient = gradient * (1 - fold[:, None]) + slope * (1 - height[:, None])
        height += (1 - height) * fold
    height *= weight
    gradient *= weight[:, None]

    pixels = np.array(bitmap)
    base = pixels[keys].astype(float)
    if semantic == "Color":
        result = base - height[:, None] * np.array([19., 17., 15.])
    elif semantic == "Surface":
        result = base.copy()
        result[:, 1] += 12. * height
    else:
        # Convert millimetres of recessed skin into the authored tangent frame.
        slopes = .33 * np.einsum("ij,ijk->ik", gradient, left.chart_gradients[is_palm, 1:])
        normal = base / 127.5 - 1
        normal[:, :2] -= slopes * normal[:, 2:]
        normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=1, keepdims=True))
        result = np.where(np.max(abs(slopes), axis=1, keepdims=True) > .001,
                          127.5 * (1 + normal), base)
    pixels[keys] = np.clip(np.rint(result), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


def _authored_palm_contrast(original, occupied):
    """Isolate the stock albedo's fine flexion lines at game atlas density."""
    luma = np.einsum("ijk,k->ij", original, np.array([.21, .72, .07], dtype=np.float32))
    mask = occupied.astype(np.float32)
    scale = original.shape[1] / 2048.

    def local_mean(sigma):
        sigma *= scale
        return gaussian_filter(luma*mask, sigma) / np.maximum(1e-5, gaussian_filter(mask, sigma))

    return np.clip((local_mean(5.25) - local_mean(1.15) - 1.05)*1.16, 0, 6.4)


def _skin_relief(around, distance, thumbward, palm):
    wrist = wrist_folds(around, -distance/LENGTH_MM)[1]
    return wrist - .092*palm*_palm_folds(distance, thumbward)


def _hand_delta(original, semantic, samples, contrast):
    active = samples.distance < .108
    row, col = samples.rows[active], samples.columns[active]
    around = samples.around[active]
    distance = 1000*samples.distance[active]
    thumbward = 1000*samples.thumbward[active]
    palm = _smoothstep((-samples.dorsal[active] - .06)/.56)
    if semantic == "Color":
        wrist, _ = wrist_folds(around, -distance/LENGTH_MM)
        major = palm*_palm_folds(distance, thumbward)
        authored_zone = (palm * _smoothstep((distance - 15)/13)
                         * _smoothstep((108 - distance)/17) * _smoothstep((41 - abs(thumbward))/10))
        enhanced = contrast[row, col]*authored_zone
        offsets = -wrist[:, None]*CREASE_COLOR
        offsets -= (7.2*major + enhanced)[:, None]*np.array([1., .94, .80])
    elif semantic == "Surface":
        wrist, _ = wrist_folds(around, -distance/LENGTH_MM)
        offsets = np.zeros((len(row), 3), dtype=np.float32)
        offsets[:, 1] = CREASE_ROUGHNESS*wrist + 7.2*palm*_palm_folds(distance, thumbward)
    else:
        # Transform the palm's physical relief into the hand's UV tangent frame.
        e, mm = .00072, .055
        along = (_skin_relief(around, distance + mm, thumbward, palm)
                 - _skin_relief(around, distance - mm, thumbward, palm))/(2*mm)
        angular = (_skin_relief(around + e, distance, thumbward, palm)
                   - _skin_relief(around - e, distance, thumbward, palm))/(2*e)
        lateral = (_skin_relief(around, distance, thumbward + mm, palm)
                   - _skin_relief(around, distance, thumbward - mm, palm))/(2*mm)
        gradients = np.einsum("ij,ijk->ik", np.stack((angular, along, lateral), axis=1),
                              samples.chart_gradients[active])
        slopes = np.clip(gradients, -.115, .115)
        base = original[row, col].astype(np.float32)
        normal = (base - 127.5)/127.5
        normal[:, :2] -= slopes
        length = np.linalg.norm(normal, axis=1, keepdims=True)
        encoded = 127.5*(1 + normal/np.maximum(1e-3, length))
        offsets = encoded - base
        offsets[np.max(abs(slopes), axis=1) < .001] = 0
    return row, col, offsets


def hand_skin_detail(bitmap, semantic, hands):
    """Extend wrist tone-neutral details and add flexion folds on both palms."""
    if semantic not in ("Color", "Surface", "Normal"):
        raise ValueError(f"Unknown hand texture semantic {semantic!r}")
    original = np.asarray(bitmap)
    occupied = np.zeros(original.shape[:2], dtype=bool)
    for sample in hands.values():
        occupied[sample.rows, sample.columns] = True
    contrast = _authored_palm_contrast(original, occupied) if semantic == "Color" else None
    output = original.copy()
    guard = max(2, round(bitmap.width/512))
    for sample in hands.values():
        y, x, offsets = _hand_delta(original, semantic, sample, contrast)
        if len(y) == 0:
            continue
        top, left = max(0, y.min() - guard), max(0, x.min() - guard)
        patch = np.s_[top:y.max() + guard + 1, left:x.max() + guard + 1]
        source = original[patch]
        inside = np.zeros(source.shape[:2], dtype=bool)
        local = (y - top, x - left)
        inside[local] = True
        field = np.zeros(source.shape, dtype=np.float32)
        field[local] = offsets
        distance, nearest = distance_transform_edt(~inside, return_indices=True)
        margin = (~occupied[patch]) & (distance <= guard)
        field[margin] = field[tuple(axis[margin] for axis in nearest)]
        use = inside | margin
        output[patch][use] = np.clip(np.rint(source[use] + field[use]), 0, 255).astype(np.uint8)
    return Image.fromarray(output)
