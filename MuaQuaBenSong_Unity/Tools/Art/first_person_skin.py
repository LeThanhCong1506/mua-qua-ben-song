"""Preserve the BURNER skin maps and fill the added forearm UVs."""

import numpy as np
from PIL import Image


U_MIN, U_MAX = .08, .92
V_MIN, V_MAX = .05, .49
WRIST_STRIPS = {"left": (.505, .517), "right": (.524, .536)}


def _wrist_edge(pixels, u, segments):
    """Sample the source hand UV at each point around the seam."""
    h, w = pixels.shape[:2]
    segments = np.asarray(segments).reshape(-1, 2, 3)
    indices = np.searchsorted(segments[:, 1, 0], u, side="left").clip(0, len(segments) - 1)
    a, b = segments[indices, 0], segments[indices, 1]
    t = np.clip((u - a[:, 0]) / np.maximum(1e-8, b[:, 0] - a[:, 0]), 0, 1)
    uv = (a[:, 1:] + t[:, None] * (b[:, 1:] - a[:, 1:])) * [w, h] - .5
    uv = uv.clip([0, 0], [w - 2, h - 2])
    x, y = uv.astype(int).T
    dx, dy = (uv % 1).T[:, :, None]
    above = pixels[y, x] * (1 - dx) + pixels[y, x + 1] * dx
    below = pixels[y + 1, x] * (1 - dx) + pixels[y + 1, x + 1] * dx
    return above * (1 - dy) + below * dy


def _paste_band(atlas, band, x, y, width, height, guard):
    rgb = np.broadcast_to(band, (height, width, 3))
    pixels = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    pixels = np.pad(pixels, ((0, 0), (guard, guard), (0, 0)), mode="wrap")
    pixels = np.pad(pixels, ((guard, guard), (0, 0), (0, 0)), mode="edge")
    atlas.paste(Image.fromarray(pixels), (x - guard, y - guard))


def stock_skin_atlas(bitmap, semantic, wrist_rings):
    """Keep the source hand texels and extend their skin tone over the new arms."""
    atlas = bitmap.copy()
    w, h = atlas.size
    x0, x1 = (round(u * (w - 1)) for u in (U_MIN, U_MAX))
    y0, y1 = (round(v * (h - 1)) for v in (V_MIN, V_MAX))
    width = x1 - x0 + 1
    u = np.linspace(U_MIN, U_MAX, width)
    original = np.asarray(bitmap)
    edges = {side: _wrist_edge(original, u, ring) for side, ring in wrist_rings.items()}
    wrist_tone = np.median(np.concatenate(list(edges.values())), axis=0)
    if semantic == "Color":
        # The donor's original sleeve shades the cut edge. Ease out of that
        # darker band along the new forearm while preserving its skin tone.
        t = np.clip((np.linspace(V_MIN, V_MAX, y1 - y0 + 1) - .075) / .13, 0, 1)
        t = (t * t * (3 - 2 * t))[:, None, None]
        bare = wrist_tone + (0.40 + 0.60 * t) * np.array([24, 18, 14])
    elif semantic == "Surface":
        bare = np.array([255, wrist_tone[1], wrist_tone[2]])
    elif semantic == "Normal":
        bare = np.array([128, 128, 255])
    else:
        raise ValueError(f"Unknown skin texture semantic {semantic!r}")

    guard = max(2, round(w / 340))
    _paste_band(atlas, bare, x0, y0, width, y1 - y0 + 1, guard)
    arm_edge = bare[round(.075 * (h - 1)) - y0, 0] if semantic == "Color" else bare
    for side, (start, end) in WRIST_STRIPS.items():
        first, last = (round(v * (h - 1)) for v in (start, end))
        t = np.linspace(0, 1, last - first + 1)[:, None, None]
        mix = t * t * (3 - 2 * t)
        band = edges[side] * (1 - mix) + arm_edge * mix
        _paste_band(atlas, band, x0, first, width, len(band), max(2, round(w / 720)))
    return atlas
