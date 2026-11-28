"""Recover the original hand's pigment and fold detail on the Tripo projection."""

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

from tripo_left_hand_texture import _smoothstep


def refine_left_skin(atlas, guide, hands, semantic):
    """Blend UV-aligned native detail into the exposed left hand at bake time."""
    hand = hands["left"]
    row, col = hand.rows, hand.columns
    scale = atlas.width / 2048.
    guard = max(2, round(7*scale))
    y0, x0 = max(0, row.min() - guard), max(0, col.min() - guard)
    y1, x1 = min(atlas.height, row.max() + guard + 1), min(atlas.width, col.max() + guard + 1)
    uv = row - y0, col - x0
    support = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    support[uv] = True
    # A small number of pixels can be shared by adjoining islands in an atlas.
    other = hands["right"]
    oy, ox = other.rows - y0, other.columns - x0
    in_crop = (oy >= 0) & (oy < support.shape[0]) & (ox >= 0) & (ox < support.shape[1])
    right_pixels = np.zeros_like(support)
    right_pixels[oy[in_crop], ox[in_crop]] = True
    support &= ~right_pixels
    density = support.astype(np.float32)
    edge = distance_transform_edt(support)[uv] / scale
    # Allow tone and roughness to cross UV cuts. Only the higher-contrast
    # source pattern eases off near cuts, gradually over a 25-texel band.
    pattern_weight = _smoothstep((edge - 3.) / 25.).astype(np.float32)
    # Leave the full wrist joint and polished tips intact. The nail baker
    # identifies plates only where distal joint influence exceeds .40.
    dorsal = _smoothstep((hand.dorsal + .30) / .94).astype(np.float32)
    palm = 1. - dorsal
    back_weight = _smoothstep((hand.distance - .047) / .046)
    pad_weight = _smoothstep((hand.distance - .085) / .045)
    weight = ((back_weight*dorsal + pad_weight*palm)
              * (1. - _smoothstep((hand.distal_influence - .08) / .32))
              * support[uv]).astype(np.float32)
    key = row, col
    current = np.asarray(atlas)[key].astype(np.float32)
    native = np.asarray(guide)[key].astype(np.float32)

    def blur_samples(values, sigma):
        # A normalized blur samples only hand texels, even beside the face
        # and mouth islands in the source character atlas.
        patch = np.zeros((*support.shape, values.shape[1]), dtype=np.float32)
        patch[uv] = values * density[uv][:, None]
        radius = sigma * scale
        filtered = gaussian_filter(patch, (radius, radius, 0))
        coverage = gaussian_filter(density, radius)[uv]
        return filtered[uv] / np.maximum(1.e-6, coverage[:, None])

    if semantic == "Color":
        # Retain the donor complexion and recover pigment variation on the
        # scale of a joint. Fine data comes from the original registered skin.
        native_mid = blur_samples(native, 2.)
        native_broad = blur_samples(native, 11.)
        back_median = np.median(native[(dorsal > .9) & (weight > .9)], axis=0)
        detail = (.46*np.clip(native - native_mid, -13., 13.)
                  + .79*np.clip(native_mid - native_broad, -15., 15.)
                  + .56*dorsal[:, None]*np.clip(native_broad - back_median, -22., 22.))
        tone = dorsal[:, None]*[7., 4., 2.] - palm[:, None]*[7., 7., 9.]
        delta = pattern_weight[:, None]*detail + tone
    elif semantic == "Surface":
        rough = native[:, 1:2]
        medium = blur_samples(rough, 2.)
        broad = blur_samples(rough, 11.)
        # Palmar pads read more softly than the glossy donated scan. Small
        # changes in roughness at actual folds break up the moving highlights.
        variation = np.clip(.39*(rough - medium) + .54*(medium - broad), -10., 10.)
        delta = np.zeros_like(current)
        # Lift the glossier original ridges most; preserve fold-to-pad variation.
        glossy = np.clip((177. - current[:, 1])/40., 0., 1.)
        delta[:, 1] = dorsal*(16. + 13.*glossy) + palm*8. + pattern_weight*variation[:, 0]
    elif semantic == "Normal":
        # Resolve native tangent-space folds in raking light. Suppress the
        # finest isotropic grain locally rather than sharpening every pore.
        native_xy = native[:, :2]
        small = blur_samples(native_xy, 1.35)
        broad = blur_samples(native_xy, 6.5)
        large_fold = small - broad
        grain = native_xy - small
        blend = (.18 + .14*dorsal)[:, None]
        extra = pattern_weight[:, None]*np.clip(blend*large_fold - .16*grain, -5., 5.)
        xy = (current[:, :2] + weight[:, None]*extra - 127.5) / 127.5
        z = np.sqrt(np.maximum(0., 1. - np.sum(xy*xy, axis=1)))
        updated = current.copy()
        updated[:, :2] += weight[:, None]*extra
        updated[:, 2] += weight*(127.5*(z + 1.) - current[:, 2])
        delta = None
    else:
        raise ValueError(f"Unknown skin texture semantic: {semantic}")

    if delta is not None:
        updated = current + weight[:, None]*delta
    pixels = np.array(atlas)
    rounded = np.rint(np.clip(updated, 0., 255.)).astype(np.uint8)
    pixels[key] = rounded
    # Texture filtering crosses UV borders. Carry changes over empty padding
    # near the left hand while reserving equal padding for the right hand.
    # The exposed forearm and wrist strips lie above this cropped UV region.
    outside, nearest = distance_transform_edt(~support, return_indices=True)
    reserved = distance_transform_edt(~right_pixels)
    margin = (outside > 0.) & (outside <= guard) & (reserved > outside + 1.)
    offset = np.zeros((*support.shape, 3), dtype=np.int16)
    offset[uv] = rounded.astype(np.int16) - current.astype(np.int16)
    region = pixels[y0:y1, x0:x1]
    carried = offset[nearest[0][margin], nearest[1][margin]]
    region[margin] = np.clip(region[margin].astype(np.int16) + carried, 0, 255)
    return Image.fromarray(pixels)
