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
    # A 3/1 twill shifts the crossing by one yarn per row.
    warp = (x + .39 * slub) / 3.2
    weft = (y + .27 * dye) / 3.2
    crossing = np.cos(TAU * (warp - weft) * .25)
    top_yarn = np.clip(.8 + 1.2 * crossing, 0, 1)
    fibres = top_yarn * np.cos(TAU * warp) + (1 - top_yarn) * np.cos(TAU * weft)
    relief = (.061 * fibres + .046 * crossing) * (1 + .22 * slub)
    return relief, dye, slub


def _shade(pixels, semantic, relief, dye, slub, dx, dy, cuff, seam=0):
    if semantic == "Normal":
        if cuff:
            normal = np.zeros_like(pixels)
            normal[..., 2] = 1
        else:
            normal = pixels / 127.5 - 1
        sy, sx = np.gradient(relief, dy, dx)
        normal[..., 0] -= sx * normal[..., 2]
        normal[..., 1] -= sy * normal[..., 2]
        length = np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-6)
        return (normal / length * .5 + .5) * 255
    if semantic == "Surface":
        roughness = 219 + 5 * dye if cuff else 182 + .20 * pixels[..., 1]
        result = np.zeros_like(pixels)
        result[..., 0] = 255 if cuff else pixels[..., 0]
        result[..., 1] = np.clip(roughness + 3 * slub + 21 * relief - 4 * seam, 175, 238)
        return result
    if cuff:
        # A fold exposes slightly lighter, less weathered olive drill.
        pixels = np.broadcast_to(np.array([103, 108, 80], dtype=np.float32), pixels.shape)
    gain = 1 + .028 * dye + .014 * slub + .24 * relief + .037 * seam
    return pixels * gain[..., None]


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
        relief, dye, slub = _cotton(u * 1536, v * 1536)
        output = _shade(raw, semantic, relief, dye, slub, 1536 / w, 1536 / h, False)
        gutter = .005
        if v.min() <= v1 + gutter and v.max() >= v0 - gutter:
            around, across = (u - u0) / (u1 - u0), (v - v0) / (v1 - v0)
            relief, dye, slub = _cotton(around * CUFF_CIRCUMFERENCE, across * 192, CUFF_CIRCUMFERENCE)
            # One hem line on the mapped distal fold. Its original join wraps cleanly.
            hem = across - (.855 + .0035 * np.sin(TAU * 3 * around))
            stitch = np.exp(-((hem / .008) ** 2)) * (.5 + .5 * np.cos(TAU * 144 * around)) ** .7
            crease = np.exp(-(((hem + .014) / .009) ** 2))
            relief += .22 * stitch - .11 * crease
            cloth = _shade(raw, semantic, relief, dye, slub, CUFF_CIRCUMFERENCE / ((u1 - u0) * w),
                           192 / ((v1 - v0) * h), True, stitch)
            mask = (u >= u0 - gutter) & (u <= u1 + gutter) & (v >= v0 - gutter) & (v <= v1 + gutter)
            output[mask] = cloth[mask]
        result[top:bottom] = np.clip(np.rint(output[1:-1, 1:-1]), 0, 255).astype(np.uint8)
    return Image.fromarray(result)
