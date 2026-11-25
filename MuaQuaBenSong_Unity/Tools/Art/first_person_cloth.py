"""Cotton twill and a UV strip for the rolled olive sleeves in the first-person rig."""

import numpy as np
from PIL import Image


# Existing sleeve islands start at V=.309786. U wraps around the new cuff,
# V increases from the elbow side toward the exposed forearm.
CUFF_UV = (.0625, .0625, .9375, .25)
CUFF_CIRCUMFERENCE = 1152
TAU = np.float32(2 * np.pi)


def _noise(x, y, spacing, seed, circumference):
    """Continuous dye and fibre variation. The cuff repeats across its UV join."""
    x, y = x / spacing, y / spacing
    ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    fx, fy = x - np.floor(x), y - np.floor(y)
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)

    def corner(i, j):
        if circumference:
            i = i % (circumference // spacing)
        n = (i.astype(np.uint32) * np.uint32(2246822519)) ^ (
            j.astype(np.uint32) * np.uint32(3266489917) + np.uint32(seed))
        n ^= n >> 15
        n *= np.uint32(2246822519)
        return (n >> 16).astype(np.float32) / 32767.5 - 1

    top = corner(ix, iy) * (1 - fx) + corner(ix + 1, iy) * fx
    low = corner(ix, iy + 1) * (1 - fx) + corner(ix + 1, iy + 1) * fx
    return top * (1 - fy) + low * fy


def _cotton(x, y, circumference=0):
    dye = _noise(x, y, 96, 18317, circumference)
    slub = _noise(x, y, 12, 7831, circumference)
    # Small groups of yarns take dye unevenly. Their longer marks survive
    # texture filtering after the individual yarns disappear at game distance.
    bundle = _noise(x, 2.4 * y + 7 * dye, 24, 29761, circumference)
    blot = _noise(x, 1.35 * y - 8 * dye, 64, 41221, circumference)
    fade = np.clip((.57 * dye + .43 * bundle + .16) * 1.4, 0, 1)
    stain = np.clip((blot + .25 * bundle - .42) * 2.1, 0, 1)
    # A 3/1 twill shifts the crossing by one yarn per row.
    warp = (x + .39 * slub) / 3.2
    weft = (y + .27 * dye) / 3.2
    crossing = np.cos(TAU * (warp - weft) * .25)
    top_yarn = np.clip(.8 + 1.2 * crossing, 0, 1)
    fibres = top_yarn * np.cos(TAU * warp) + (1 - top_yarn) * np.cos(TAU * weft)
    weave = (.077 * fibres + .060 * crossing) * (1 + .24 * slub)
    # Long uneven bundles ride over one another. Their orientation is biased by
    # the twill, but their widths, spacing and heights vary along the garment.
    drift = _noise(x + .76*y + 5*dye, 1.9*y - 6*dye, 32, 7631, circumference)
    height = weave + 1.28*bundle + 1.06*drift + .46*blot
    return weave, height, .68*dye + .20*bundle + .12*drift, slub, fade, stain


def _shade(pixels, semantic, weave, height, dye, slub, fade, stain, dx, dy, cuff, seam=0, occlusion=1.):
    if semantic == "Normal":
        if cuff:
            normal = np.zeros_like(pixels)
            normal[..., 2] = 1
        else:
            normal = pixels / 127.5 - 1
        sy, sx = np.gradient(height, dy, dx)
        normal[..., 0] -= sx * normal[..., 2]
        normal[..., 1] -= sy * normal[..., 2]
        length = np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-6)
        return (normal / length * .5 + .5) * 255
    if semantic == "Surface":
        roughness = 215 + 8 * dye if cuff else 178 + .20 * pixels[..., 1]
        result = np.zeros_like(pixels)
        result[..., 0] = 255 * occlusion if cuff else pixels[..., 0]
        result[..., 1] = np.clip(roughness + 4*slub + 21*weave + 9*fade - 7*stain - 9*seam,
                                 179, 238)
        return result
    if cuff:
        # A fold exposes slightly lighter, less weathered olive drill.
        pixels = np.broadcast_to(np.array([100, 105, 78], dtype=np.float32), pixels.shape)
    gain = 1 + .068*dye + .024*slub + .27*weave + .085*seam
    color = pixels * gain[..., None]
    # Washing reveals the warm, less saturated undyed fibre. Sparse earth
    # discoloration affects green/blue most. Leave the source's deep folds dark.
    exposure = np.clip((pixels[..., 1] - 18) / 70, 0, 1)
    color += (exposure * fade)[..., None] * np.array([17, 14, 15], dtype=np.float32)
    color -= (exposure * stain)[..., None] * np.array([8, 13, 13], dtype=np.float32)
    return color


def detail_cloth(bitmap, semantic):
    """Return an RGB PIL image for Color (already olive), glTF Surface, or Normal."""
    if semantic not in ("Color", "Surface", "Normal"):
        raise ValueError(f"Unknown cloth texture semantic: {semantic}")
    pixels = np.asarray(bitmap.convert("RGB"))
    h, w = pixels.shape[:2]
    result = np.empty_like(pixels)
    u = ((np.arange(-1, w + 1, dtype=np.float32) + .5) / w)[None, :]
    u0, v0, u1, v1 = CUFF_UV
    # Halos keep relief derivatives continuous between working rows.
    for top in range(0, h, 96):
        bottom = min(h, top + 96)
        rows = np.arange(top - 1, bottom + 1)
        v = ((rows.astype(np.float32) + .5) / h)[:, None]
        raw = np.pad(pixels[rows.clip(0, h - 1)], ((0, 0), (1, 1), (0, 0)), mode="edge").astype(np.float32)
        fields = _cotton(u * 1536, v * 1536)
        output = _shade(raw, semantic, *fields, 1536 / w, 1536 / h, False)
        gutter = .005
        if v.min() <= v1 + gutter and v.max() >= v0 - gutter:
            around = np.remainder(u - u0, u1 - u0) / (u1 - u0)
            across = (v - v0) / (v1 - v0)
            weave, height, dye, slub, fade, stain = _cotton(around * CUFF_CIRCUMFERENCE, across * 192,
                                                            CUFF_CIRCUMFERENCE)
            # The visible lips in the rolled mesh peak at .16, .44 and .80.
            # Polish follows these raised edges in broken patches along the fold.
            shift = .013 * np.sin(TAU * 3 * around) + .013 * dye
            fold = (.50 * np.exp(-((across - .16 - shift) / .060) ** 2)
                    + .60 * np.exp(-((across - .44 - shift) / .087) ** 2)
                    + np.exp(-((across - .80 - shift) / .082) ** 2))
            fade = np.clip(.66 * fade + fold * (.26 + .94 * fade), 0, 1.25)
            # A washed hem has visible thread spans with occasional tighter, recessed stitches.
            hem = across - (.854 + .006*np.sin(TAU*3*around) + .004*dye)
            stitch_phase = TAU*78*around + .60*np.sin(TAU*5*around) + .65*dye
            stitch = np.exp(-((hem / .011)**2)) * (.5 + .5*np.cos(stitch_phase))**.85
            stitch *= np.clip(.89 + .17*dye, .64, 1.04)
            crease = np.exp(-(((hem + .017) / .011)**2))
            # These are the measured low points between the rolled layers in the cuff mesh.
            # Ambient occlusion lives in red and leaves the outward roll tops unoccluded.
            shift *= .67
            inset = (.32*np.exp(-((across-.29-shift)/.043)**2)
                     + .24*np.exp(-((across-.61-shift)/.058)**2)
                     + .29*np.exp(-((across-.991-shift)/.025)**2)
                     + .12*np.exp(-((across-.012-shift)/.029)**2))
            occlusion = 1 - np.clip(inset*(.88+.15*dye) + .085*crease, 0, .38)
            gathers = _noise(around*CUFF_CIRCUMFERENCE + 22*across, across*91 + 5*dye,
                             48, 7151, CUFF_CIRCUMFERENCE)
            height += .97*stitch - .54*crease + 1.18*fold*gathers + .90*fold - 3.0*inset
            cloth = _shade(raw, semantic, weave, height, dye, slub, fade, stain,
                           CUFF_CIRCUMFERENCE / ((u1-u0)*w), 192 / ((v1-v0)*h), True, stitch, occlusion)
            mask = (u >= u0 - gutter) & (u <= u1 + gutter) & (v >= v0 - gutter) & (v <= v1 + gutter)
            output[mask] = cloth[mask]
        result[top:bottom] = np.clip(np.rint(output[1:-1, 1:-1]), 0, 255).astype(np.uint8)
    return Image.fromarray(result)
