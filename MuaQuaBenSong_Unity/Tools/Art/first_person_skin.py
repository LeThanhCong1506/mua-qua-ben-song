"""Detail the BURNER skin atlas in glTF texture space, preserving its hand UVs."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


U_MIN, U_MAX = .08, .92
V_MIN, V_MAX = .05, .49
WRIST_STRIPS = {"left": (.505, .517), "right": (.524, .536)}


def _rgb(values):
    return Image.fromarray(np.clip(np.rint(values), 0, 255).astype(np.uint8))


def _noise(width, height, nx, ny, seed):
    """Band-limited noise periodic around the arm, continuous across its UV seam."""
    rng = np.random.default_rng(seed)
    coarse = rng.uniform(-1, 1, (ny, nx)).astype("f4")
    wrapped = Image.fromarray(np.pad(coarse, ((0, 0), (2, 2)), mode="wrap"))
    field = wrapped.resize((width, height), Image.Resampling.BICUBIC, box=(2, 0, nx + 2, ny))
    return np.asarray(field)


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _hair(width, height):
    rng = np.random.default_rng(19137)
    coat = Image.new("L", (width, height))
    draw = ImageDraw.Draw(coat)
    for _ in range(1500):
        u, v = rng.uniform(0, 1, 2)
        dorsal = np.sin(np.pi * u) ** 2
        if rng.random() > (.15 + .85 * dorsal) * (.20 + .80 * v):
            continue
        length = rng.uniform(.006, .025)
        drift = (.30 * np.sin(2 * np.pi * u) + rng.normal(0, .27)) * length
        x, y = u * width, v * height
        points = [(x, y), (x + (.65 * drift + .08 * length) * width, y + .43 * length * height),
                  (x + drift * width, y + length * height)]
        draw.line(points, fill=int(rng.uniform(45, 155)), width=max(1, round(width / 1750)))
    return np.asarray(coat.filter(ImageFilter.GaussianBlur(max(.35, width / 3200))), dtype="f4") / 255.


@lru_cache(maxsize=1)
def _forearm(width, height):
    """Generate matched albedo, roughness and tangent-space normal fields for one wrap."""
    u = np.arange(width, dtype="f4")[None, :] / width
    v = np.linspace(0, 1, height, dtype="f4")[:, None]
    dorsal = np.sin(np.pi * u) ** 2
    blotch = _noise(width, height, 15, 12, 1933)
    mids = _noise(width, height, 65, 45, 1967)
    skin = _noise(width, height, 289, 205, 1961)
    grain = _noise(width, height, 525, 420, 1969)
    pores = np.clip((-skin - .27) * 1.7, 0, 1) ** 2
    follicles = _noise(width, height, 179, 137, 1949)
    freckles = np.clip((-follicles - .71) * 4.2, 0, 1) ** 2 * (.3 + dorsal * .7)

    vessels = np.zeros((height, width), dtype="f4")
    for center, phase, width_uv, lower, upper in [
        (.31, 1.2, .009, -.14, .76), (.64, 3.2, .006, .08, 1.20),
        (.36, 2.1, .004, .33, .83),
    ]:
        branch = center + .032 * np.sin(5.1 * v + phase) + .011 * np.sin(13.2 * v + phase)
        end_fade = _smooth((v - lower) / .19) * _smooth((upper - v) / .23)
        vessels += np.exp(-((u - branch) / width_uv) ** 2) * end_fade

    # Broken transverse folds are confined to the inner wrist.
    folds = np.zeros_like(vessels)
    inner = (1 - dorsal) ** 2
    for center, width_uv, phase in [(.092, .0022, .3), (.158, .0018, 2.5), (.235, .0014, 3.6)]:
        line = center + .026 * np.cos(2 * np.pi * u + phase) + .006 * np.sin(6 * np.pi * u)
        folds += inner * np.exp(-((v - line) / width_uv) ** 2) * (.60 + .40 * mids)

    hair = _hair(width, height)
    shade = 5 * blotch + 2.5 * mids + 1.25 * grain - 3.4 * pores - 6.3 * freckles - 7.5 * folds
    # Bare skin continues from the palm. Sleeve occlusion belongs to scene lighting.
    wrist = 1 - _smooth(v / .30)
    base = np.array([145, 111, 91], dtype="f4")
    color = (base + wrist[..., None] * [1.5, 1.0, 1.0] + shade[..., None] * (1 - .32 * wrist[..., None])
             + dorsal[..., None] * [3, 1, .5] + blotch[..., None] * [1.4, -.7, -1.2]
             + vessels[..., None] * [-6.2, -2.0, .8] - hair[..., None] * [36, 29, 23])
    rough = 172 + 4.5 * blotch + 4 * skin + 10 * pores + 5 * folds - 4 * hair
    surface = np.full((height, width, 3), 255, dtype="uint8")
    surface[:, :, 1] = np.rint(rough).astype("uint8")

    relief = -.82 * pores + .19 * grain - 1.25 * folds + 1.7 * vessels - .18 * freckles
    # Match slopes at different output resolutions. The transverse slope wraps around the tube.
    dx = (np.roll(relief, -1, axis=1) - np.roll(relief, 1, axis=1)) * (.5 * width / 1720)
    dy = np.gradient(relief, axis=0) * (height / 900)
    normal = _encode_normals(-dx, -dy)
    return {"Color": _rgb(color), "Surface": Image.fromarray(surface), "Normal": normal}


def _encode_normals(x, y):
    unit = 1 / np.sqrt(1 + x * x + y * y)
    return _rgb(np.stack((x * unit, y * unit, unit), axis=-1) * 127.5 + 127.5)


@lru_cache(maxsize=1)
def skin_tone_mask(source, size):
    """Project the old cuff's influence onto both UV islands of each original hand."""
    from roll_first_person_sleeves import ring_data

    attributes, faces, sides = ring_data(source)
    xyz = attributes["POSITION"]
    w, h = size
    uv = attributes["TEXCOORD_0"] * np.array([w - 1, h - 1])
    mask = np.zeros((h, w), dtype="f4")
    for rig in sides.values():
        wrist = rig["wrist"]
        depth = ((xyz - wrist) @ rig["direction"]) / rig["length"]
        weights = 1 - _smooth((depth - .025) / .26)
        for face in faces[(xyz[faces[:, 0], 0] * wrist[0] > 0) & (weights[faces].max(axis=1) > .001)]:
            pts = uv[face]
            x0, y0 = np.maximum(0, np.floor(pts.min(axis=0)).astype(int))
            x1, y1 = np.minimum([w - 1, h - 1], np.ceil(pts.max(axis=0)).astype(int))
            a, b, c = pts
            ab, ac = b - a, c - a
            det = ab[0] * ac[1] - ab[1] * ac[0]
            if abs(det) < 1e-7:
                continue
            yy, xx = np.ogrid[y0:y1 + 1, x0:x1 + 1]
            bx = ((xx - a[0]) * ac[1] - (yy - a[1]) * ac[0]) / det
            cx = (ab[0] * (yy - a[1]) - ab[1] * (xx - a[0])) / det
            inside = (bx >= -.001) & (cx >= -.001) & (bx + cx <= 1.001)
            t = weights[face]
            field = t[0] + bx * (t[1] - t[0]) + cx * (t[2] - t[0])
            tile = mask[y0:y1 + 1, x0:x1 + 1]
            np.maximum(tile, np.where(inside, field, 0.), out=tile)
    # Dilation gives the retouched UVs the same color in their bilinear and mip gutters.
    guard = max(1, round(w / 500))
    raster = Image.fromarray(np.uint8(np.rint(mask.clip(0, 1) * 255)))
    return raster.filter(ImageFilter.MaxFilter(2 * guard + 1)).filter(ImageFilter.GaussianBlur(guard / 3))


def _existing_hands(bitmap, semantic, wrist_mask):
    """Apply fine relief over the original scan, including its existing nail and crease detail."""
    width, height = bitmap.size
    y0, y1 = round(.55 * height), round(.875 * height)
    original = bitmap.crop((0, y0, width, y1))
    pixels = np.asarray(original, dtype="f4")
    weight = (np.asarray(wrist_mask.crop((0, y0, width, y1)), dtype="f4") / 255.
              if wrist_mask is not None else np.zeros((y1 - y0, width), dtype="f4"))
    fine = _noise(width, y1 - y0, 530, 165, 812)
    pores = np.clip((-fine - .36) * 1.8, 0, 1) ** 2
    if semantic == "Color":
        # Skin relief is a luminance change. Existing pigmentation and nail color are retained.
        grey = np.asarray(original.convert("L"), dtype="f4")
        broad = np.asarray(original.convert("L").filter(ImageFilter.GaussianBlur(max(1., width / 390))), dtype="f4")
        delta = .105 * np.clip(grey - broad, -38, 38) + .85 * fine - 2.1 * pores
        # Remove the old sleeve's baked shadow in low frequencies. Soften the abrupt baked
        # line on its UV border without desaturating fingers, nails or the rest of the palm.
        broad_rgb = np.asarray(original.filter(ImageFilter.GaussianBlur(max(1., width / 620))), dtype="f4")
        residual = np.clip(pixels - broad_rgb, -7, 7)
        uncovered = np.array([149, 114, 94], dtype="f4") + .12 * (broad_rgb - [149, 114, 94]) + .70 * residual
        edited = _rgb(pixels + weight[..., None] * (uncovered - pixels) + delta[..., None])
    elif semantic == "Surface":
        pixels[..., 1] += weight * .78 * (172 - pixels[..., 1]) + 3 * fine + 7 * pores
        edited = _rgb(pixels)
    else:
        nx, ny, nz = (pixels / 127.5 - 1).transpose(2, 0, 1)
        relief = -.48 * pores + .13 * fine
        dy, dx = np.gradient(relief)
        slope = max(.125, width / 2048)
        nz = np.maximum(.18, nz)
        # Low-frequency shading from the former cuff faces no longer corresponds to this wrist.
        retention = 1 - .73 * weight
        edited = _encode_normals(retention * nx / nz - slope * dx, retention * ny / nz - slope * dy)
    bitmap.paste(edited, (0, y0))


def detail_skin(bitmap, semantic, wrist_mask=None):
    """Return a detailed RGB atlas for the Color, Surface or Normal slot of the skin material."""
    if semantic not in ("Color", "Surface", "Normal"):
        raise ValueError(f"Unknown skin texture semantic {semantic!r}")
    result = bitmap.convert("RGB")
    width, height = result.size
    x0, x1 = (round(u * (width - 1)) for u in (U_MIN, U_MAX))
    y0, y1 = (round(v * (height - 1)) for v in (V_MIN, V_MAX))
    tile = np.asarray(_forearm(x1 - x0, y1 - y0 + 1)[semantic])
    margin = max(1, round(width / 340))
    # Pad all boundaries for bilinear/mipmap filtering. The right endpoint repeats the left UV.
    guarded = np.pad(tile, ((0, 0), (margin, margin + 1), (0, 0)), mode="wrap")
    guarded = np.pad(guarded, ((margin, margin), (0, 0), (0, 0)), mode="edge")
    result.paste(Image.fromarray(guarded), (x0 - margin, y0 - margin))
    _existing_hands(result, semantic, wrist_mask)
    return result


def bridge_wrists(bitmap, wrist_rings):
    """Blend each original cut edge to the shared wrap, respecting discontinuous hand UV islands."""
    result = bitmap.copy()
    pixels = np.asarray(bitmap)
    h, w = pixels.shape[:2]
    x0, x1 = (round(u * (w - 1)) for u in (U_MIN, U_MAX))
    us = np.linspace(U_MIN, U_MAX, x1 - x0 + 1)
    arm = pixels[round(.075 * (h - 1)), x0:x1 + 1].astype("f4")
    for side, vs in WRIST_STRIPS.items():
        segments = np.asarray(wrist_rings[side]).reshape(-1, 2, 3)
        index = np.searchsorted(segments[:, 1, 0], us, side="left").clip(0, len(segments) - 1)
        a, b = segments[index, 0], segments[index, 1]
        t = np.clip((us - a[:, 0]) / np.maximum(1e-8, b[:, 0] - a[:, 0]), 0, 1)
        uv = (a[:, 1:] * (1 - t[:, None]) + b[:, 1:] * t[:, None]) * [w - 1, h - 1]
        ix, iy = uv.astype(int).T
        fx, fy = (uv % 1).T[:, :, None]
        edge = ((pixels[iy, ix] * (1 - fx) + pixels[iy, ix + 1] * fx) * (1 - fy)
                + (pixels[iy + 1, ix] * (1 - fx) + pixels[iy + 1, ix + 1] * fx) * fy)
        y0, y1 = (round(v * (h - 1)) for v in vs)
        blend = _smooth(np.linspace(0, 1, y1 - y0 + 1))[:, None, None]
        strip = _rgb(edge * (1 - blend) + arm * blend)
        margin = max(1, round(h / 720))
        padded = np.pad(np.asarray(strip), ((margin, margin), (0, 0), (0, 0)), mode="edge")
        padded = np.pad(padded, ((0, 0), (margin, margin), (0, 0)), mode="edge")
        result.paste(Image.fromarray(padded), (x0 - margin, y0 - margin))
    return result
