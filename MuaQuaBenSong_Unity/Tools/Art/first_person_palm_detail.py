"""Bake localized palm flexion folds over the existing authored hand material."""

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

from first_person_wrist_detail import (
    CREASE_COLOR, CREASE_ROUGHNESS, LENGTH_MM, VEIN_COLOR, _skin_forms, _smoothstep,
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
    wrist = _skin_forms(around, -distance/LENGTH_MM)[2]
    return wrist - .092*palm*_palm_folds(distance, thumbward)


def _hand_delta(original, semantic, samples, contrast):
    active = samples.distance < .108
    row, col = samples.rows[active], samples.columns[active]
    around = samples.around[active]
    distance = 1000*samples.distance[active]
    thumbward = 1000*samples.thumbward[active]
    palm = _smoothstep((-samples.dorsal[active] - .06)/.56)
    if semantic == "Color":
        veins, wrist_folds, _ = _skin_forms(around, -distance/LENGTH_MM)
        major = palm*_palm_folds(distance, thumbward)
        authored_zone = (palm * _smoothstep((distance - 15)/13)
                         * _smoothstep((108 - distance)/17) * _smoothstep((41 - abs(thumbward))/10))
        enhanced = contrast[row, col]*authored_zone
        offsets = -veins[:, None]*VEIN_COLOR - wrist_folds[:, None]*CREASE_COLOR
        offsets -= (7.2*major + enhanced)[:, None]*np.array([1., .94, .80])
    elif semantic == "Surface":
        _, wrist_folds, _ = _skin_forms(around, -distance/LENGTH_MM)
        offsets = np.zeros((len(row), 3), dtype=np.float32)
        offsets[:, 1] = CREASE_ROUGHNESS*wrist_folds + 7.2*palm*_palm_folds(distance, thumbward)
    else:
        # We differentiate the same physical relief as the forearm and
        # transform derivatives into the hand's existing UV tangent frame.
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
