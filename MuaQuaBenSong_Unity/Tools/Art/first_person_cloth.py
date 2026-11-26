"""Photographed cotton and a UV strip for the rolled olive sleeves."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


# Existing sleeve islands start at V=.309786. U wraps around the new cuff,
# V increases from the elbow side toward the exposed forearm.
CUFF_UV = (.0625, .0625, .9375, .25)
CUFF_CIRCUMFERENCE = 1152
BODY_SWATCH_WIDTH = 264
TAU = np.float32(2 * np.pi)


@lru_cache(maxsize=8)
def _poplin_tile(level):
    # Stretch Poplin (colormass photography, Rico Cilliers processing, CC0).
    # https://polyhaven.com/a/stretch_poplin
    # The 30 cm scan packs dye variation, displacement, and roughness into RGB.
    with Image.open(Path(__file__).with_name("cotton_poplin.png")) as image:
        tile = np.asarray(image)
    if level:
        w, h = max(2, tile.shape[1] >> level), max(2, tile.shape[0] >> level)
        tiles = Image.fromarray(np.tile(tile, (3, 3, 1)))
        tile = np.asarray(tiles.resize((3*w, 3*h), Image.Resampling.LANCZOS).crop((w, h, 2*w, 2*h)))
    return tile.astype(np.float32) * (1 / 255)


def _sample_poplin_tile(tile, x, y, width, aspect):
    h, w = tile.shape[:2]
    sx, sy = x * (w / width) - .5, y * (h / (width*aspect)) - .5
    bx, by = np.floor(sx), np.floor(sy)
    ix, iy = bx.astype(np.int32) % w, by.astype(np.int32) % h
    nx, ny = (ix + 1) % w, (iy + 1) % h
    fx, fy = (sx - bx)[..., None], (sy - by)[..., None]
    top = tile[iy, ix]*(1 - fx) + tile[iy, nx]*fx
    bottom = tile[ny, ix]*(1 - fx) + tile[ny, nx]*fx
    return top*(1 - fy) + bottom*fy


def _sample_poplin(x, y, dx, dy, width):
    h, w = _poplin_tile(0).shape[:2]
    # Keep the photographed aspect and interpolate between texel footprints.
    # Rounding up a whole level softens the sleeve body disproportionately.
    lod = np.clip(np.log2(w * max(dx, dy) / width), 0., 8.)
    level = int(lod)
    fine = _sample_poplin_tile(_poplin_tile(level), x, y, width, h / w)
    soft = _sample_poplin_tile(_poplin_tile(level + 1), x, y, width, h / w)
    filtered = fine + (soft - fine) * (lod - level)
    return (*np.moveaxis(filtered, -1, 0), soft[..., 0])


def _noise(x, y, spacing, seed, circumference):
    """Continuous dye and fibre variation. The cuff repeats across its UV join."""
    sx, sy = spacing
    x, y = x / sx, y / sy
    ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    fx, fy = x - np.floor(x), y - np.floor(y)
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)

    def corner(i, j):
        if circumference:
            i = i % (circumference // sx)
        n = (i.astype(np.uint32) * np.uint32(2246822519)) ^ (
            j.astype(np.uint32) * np.uint32(3266489917) + np.uint32(seed))
        n ^= n >> 15
        n *= np.uint32(2246822519)
        return (n >> 16).astype(np.float32) / 32767.5 - 1

    top = corner(ix, iy) * (1 - fx) + corner(ix + 1, iy) * fx
    low = corner(ix, iy + 1) * (1 - fx) + corner(ix + 1, iy + 1) * fx
    return top * (1 - fy) + low * fy


def _cotton(x, y, dx, dy, circumference=0):
    dye = _noise(x, y, (96, 86), 18317, circumference)
    blot = _noise(x + 7*dye, y, (48, 56), 41221, circumference)
    slub_x = _noise(x, y, (6, 28), 7831, circumference)
    slub_y = _noise(x, y, (24, 6), 29761, circumference)
    nap = _noise(x + 2*slub_x, y + 2*slub_y, (8, 10), 7631, circumference)
    fibre, relief, photo_roughness, groups = _sample_poplin(
        x + .9*dye, y + 1.10*blot, dx, dy, circumference or BODY_SWATCH_WIDTH)
    # The coarser band is the same scan. Its yarn-group contrast survives when
    # individual fibres occupy less than a pixel at normal gameplay distance.
    weave = .36*(fibre - .5) + .46*(groups - .5)
    relief_scale = .96 if circumference else .68
    height = relief_scale * (relief - .5) + .10*nap + .13*slub_x + .11*slub_y + .24*blot
    fade = np.clip((.48*dye + .32*blot + .20*nap - .05) * 1.6, 0, 1)
    stain = np.clip((blot + .3*dye - .36) * 1.8, 0, 1)
    return weave, height, .72*dye + .28*blot, nap, fade, stain, photo_roughness


def _shade(pixels, semantic, weave, height, dye, nap, fade, stain, photo_roughness, dx, dy, cuff,
           stitch=0., compression=0., occlusion=1.):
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
        roughness = 217 + 5*dye if cuff else 173 + .25*pixels[..., 1]
        result = np.zeros_like(pixels)
        result[..., 0] = 255 * occlusion if cuff else pixels[..., 0]
        # Fuzzy cotton scatters a broad highlight. Tight, worn folds expose
        # smoother yarns while the raised stitches remain slightly rougher.
        roughness = .68*roughness + .32*206 + .58*(255*photo_roughness - 206)
        result[..., 1] = np.clip(roughness + 4*nap + 7*fade - 9*stain
                                  - 21*compression + 5*stitch, 176, 238)
        return result
    if cuff:
        pixels = np.broadcast_to(np.array([100, 105, 78], dtype=np.float32), pixels.shape)
    gain = 1 + .062*dye + .019*nap + weave + .18*stitch
    if cuff:
        gain *= .96 + .04*occlusion
    color = pixels * gain[..., None]
    # Washing reveals the warm, less saturated undyed fibre. Sparse earth
    # discoloration affects green/blue most. Leave the source's deep folds dark.
    exposure = np.clip((pixels[..., 1] - 18) / 70, 0, 1)
    color += (exposure * fade)[..., None] * np.array([12, 11, 12], dtype=np.float32)
    color -= (exposure * stain)[..., None] * np.array([7, 9, 10], dtype=np.float32)
    return color


def _rolled_cuff(around, across, raw, semantic, dx, dy):
    x, y = around * CUFF_CIRCUMFERENCE, across * 192
    weave, height, dye, nap, fade, stain, photo_roughness = _cotton(x, y, dx, dy, CUFF_CIRCUMFERENCE)
    wear = _noise(x, y, (72, 28), 7151, CUFF_CIRCUMFERENCE)
    gather = _noise(x, y, (48, 84), 8751, CUFF_CIRCUMFERENCE)
    shift = .016 * gather + .011 * wear
    # The rolled geometry carries the silhouette. Local wear follows the
    # visible lips, with compressed patches interspersed with softer gathers.
    crest = (.47*np.exp(-((across - .16 - shift) / .073) ** 2)
             + .58*np.exp(-((across - .44 - shift) / .086) ** 2)
             + np.exp(-((across - .80 - shift) / .090) ** 2))
    compression = crest * np.clip(.48 + .47*wear + .21*dye, .18, 1.)
    fade = np.clip(.72*fade + .62*compression, 0, 1)

    # Short chain stitches sink into dimples. Noise changes the stitch spacing,
    # tension and visibility without breaking the circumferential UV wrap.
    line = across - (.854 + .013*gather + .009*wear)
    stitch_phase = TAU*77*around + 2.3*gather + .65*dye
    run = (.5 + .5*np.cos(stitch_phase)) ** .77
    tightness = np.clip(.74 + .55*wear + .19*nap, .16, 1.)
    stitch = np.exp(-(line / .0074) ** 2) * run * tightness
    dimple = np.exp(-((line + .006) / .013) ** 2) * (1 - run) ** 3 * tightness
    # Retain contact shadows only where fabric actually overlaps in the mesh.
    pockets = (.18*np.exp(-((across - .29 - shift) / .031) ** 2)
               + .19*np.exp(-((across - .61 - shift) / .042) ** 2)
               + .31*np.exp(-((across - .991 - shift*.35) / .033) ** 2))
    pockets *= np.clip(.71 + .52*wear + .32*gather, .35, 1.14)
    occlusion = 1 - np.clip(pockets + .082*dimple, 0, .39)
    height += .80*stitch - .50*dimple + .43*crest*wear - .76*pockets
    return _shade(raw, semantic, weave, height, dye, nap, fade, stain, photo_roughness, dx, dy, True,
                  stitch, compression, occlusion)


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
        dx, dy = 1536 / w, 1536 / h
        fields = _cotton(u * 1536, v * 1536, dx, dy)
        output = _shade(raw, semantic, *fields, dx, dy, False)
        gutter = .005
        if v.min() <= v1 + gutter and v.max() >= v0 - gutter:
            around = np.remainder(u - u0, u1 - u0) / (u1 - u0)
            across = (v - v0) / (v1 - v0)
            cloth = _rolled_cuff(around, across, raw, semantic,
                                CUFF_CIRCUMFERENCE / ((u1-u0)*w), 192 / ((v1-v0)*h))
            mask = (u >= u0 - gutter) & (u <= u1 + gutter) & (v >= v0 - gutter) & (v <= v1 + gutter)
            output[mask] = cloth[mask]
        result[top:bottom] = np.clip(np.rint(output[1:-1, 1:-1]), 0, 255).astype(np.uint8)
    return Image.fromarray(result)
