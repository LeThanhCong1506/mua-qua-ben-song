"""Preserve the BURNER hands and bake skin onto the exposed forearms."""

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter

from tripo_left_hand_texture import _read_texture, _sample


U_MIN, U_MAX = .08, .92
V_MIN, V_MAX = .05, .49
ARM_JOIN_V = .075
WRIST_STRIPS = {"left": (.505, .517), "right": (.524, .536)}
HAND_SURFACE_V = (.548, .872)


def _smoothstep(values):
    t = np.clip(values, 0, 1)
    return t * t * (3 - 2 * t)


def _arm_uv_row(points, uv, y, center, rays):
    """Intersect one horizontal source slice, then find its outer UVs."""
    # A slicing plane crosses two triangle edges. Interpolate the position
    # and UV on each edge before shooting rays from the arm's center.
    next_vertex = [1, 2, 0]
    vertex_y = points[:, :, 1]
    below = vertex_y <= y
    tri, edge = np.nonzero(below != below[:, next_vertex])
    end = (edge + 1) % 3
    t = (y - vertex_y[tri, edge]) / (vertex_y[tri, end] - vertex_y[tri, edge])
    start_p = points[tri, edge][:, (0, 2)]
    end_p = points[tri, end][:, (0, 2)]
    start_uv = uv[tri, edge]
    end_uv = uv[tri, end]
    p = (start_p + t[:, None] * (end_p - start_p) - center).reshape(-1, 2, 2)
    coords = (start_uv + t[:, None] * (end_uv - start_uv)).reshape(-1, 2, 2)

    # Each slice segment can cover several adjacent rays. Unwrap just that
    # segment so crossing 0/2pi follows the same rule as any other angle.
    a, b = np.arctan2(p[:, :, 0], p[:, :, 1]).T
    b = a + (b - a + np.pi) % (2 * np.pi) - np.pi
    scale = len(rays) / (2 * np.pi)
    first = np.ceil(np.minimum(a, b) * scale - 1e-7).astype(int)
    last = np.floor(np.maximum(a, b) * scale + 1e-7).astype(int)
    count = np.maximum(0, last - first + 1)
    segment = np.repeat(np.arange(len(first)), count)
    offset = np.arange(len(segment)) - np.repeat(np.cumsum(count) - count, count)
    column = (first[segment] + offset) % len(rays)

    ray = rays[column]
    origin = p[segment, 0]
    direction = p[segment, 1] - origin
    determinant = direction[:, 0] * ray[:, 1] - direction[:, 1] * ray[:, 0]
    usable = np.abs(determinant) > 1e-10
    t = np.zeros_like(determinant)
    t[usable] = (ray[usable, 0] * origin[usable, 1]
                 - ray[usable, 1] * origin[usable, 0]) / determinant[usable]
    distance = np.sum((origin + t[:, None] * direction) * ray, axis=1)
    valid = np.flatnonzero(usable & (t >= -1e-5) & (t <= 1 + 1e-5) & (distance > 0))
    if not len(valid):
        raise ValueError(f"The Tripo forearm has no surface at Y={y:.4f}")
    hits = valid[np.lexsort((distance[valid], column[valid]))]
    outer = hits[np.diff(column[hits], append=-1) != 0]
    if len(outer) != len(rays):
        raise ValueError(f"The Tripo forearm slice at Y={y:.4f} has open surface rays")
    t = np.clip(t[outer], 0, 1)[:, None]
    uv0, uv1 = np.moveaxis(coords[segment[outer]], 1, 0)
    return uv0 + t * (uv1 - uv0)


def prepare_tripo_forearm(donor):
    """Unwrap the exposed skin of the original selected Tripo left arm."""
    primitive = donor.doc["meshes"][0]["primitives"][0]
    mesh = primitive["attributes"]
    positions = donor.values(mesh["POSITION"])
    uv = donor.values(mesh["TEXCOORD_0"])
    triangles = donor.values(primitive["indices"]).reshape(-1, 3)
    # This GLB is upright, with the palm facing +Z. Its rolled sleeve
    # begins unevenly along the arm, above the fully bare .510-.648 span.
    stations = np.linspace(.510, .648, 33)
    center = []
    for y in stations:
        local = positions[np.abs(positions[:, 1] - y) < .004][:, (0, 2)]
        if not len(local):
            raise ValueError("The Tripo donor has no surface at the expected forearm height")
        bounds = np.percentile(local, (1, 99), axis=0)
        center.append(bounds.mean(axis=0))
    center = np.asarray(center)
    lower = positions[triangles, 1].min(axis=1)
    upper = positions[triangles, 1].max(axis=1)
    band = (lower <= stations[-1]) & (upper > stations[0])
    points, coords = positions[triangles[band]], uv[triangles[band]]
    lower, upper = lower[band], upper[band]
    # The two animated forearms share an island whose U=0 edge is palm-side.
    width, height = 1536, 512
    angular = np.linspace(0, 2 * np.pi, width, endpoint=False)
    rays = np.column_stack((np.sin(angular), np.cos(angular)))
    uv_rows = np.empty((height, width, 2), dtype=np.float32)
    for i, y in enumerate(np.linspace(stations[0], stations[-1], height)):
        active = (lower <= y) & (upper > y)
        middle = np.array([np.interp(y, stations, values) for values in center.T])
        uv_rows[i] = _arm_uv_row(points[active], coords[active], y, middle, rays)
    samples = uv_rows.reshape(-1, 2)
    result = {}
    for semantic in ("Color", "Surface"):
        source = _read_texture(donor, semantic)
        if source is None:
            continue
        grid = _sample(source, samples).astype(np.float32).reshape(height, width, 3)
        if semantic == "Color":
            # Render lighting in Unity. Reduce large value shifts already baked
            # into the donor while retaining its natural color variation.
            broad = gaussian_filter(grid, (32, 76, 0), mode=("nearest", "wrap", "nearest"), truncate=3)
            grid = .87 * (grid - broad) + .20 * (broad - np.median(broad, axis=(0, 1)))
            grid = np.clip(grid, -18, 18)
        else:
            # glTF has roughness in green. Keep the stock response and add only
            # small measured variations from the donor.
            green = grid[:, :, 1]
            grid = np.clip(.65 * (green - np.median(green)), -9, 9)[:, :, None]
        result[semantic] = np.concatenate((grid, grid[:, :1]), axis=1).astype(np.float32)
    return result


def _resize_detail(detail, width, rows):
    """Expand the unwrapped donor to the arm island, holding its wrist row."""
    row_coords = np.clip(rows, 0, 1) * (detail.shape[0] - 1)
    before = row_coords.astype(int)
    after = np.minimum(before + 1, detail.shape[0] - 1)
    mix = (row_coords - before)[:, None, None]
    bands = []
    for channel in range(detail.shape[2]):
        image = Image.fromarray(detail[:, :, channel])
        bands.append(np.asarray(image.resize((width, detail.shape[0]), Image.Resampling.BILINEAR)))
    source = np.stack(bands, axis=2)
    return source[before] * (1 - mix) + source[after] * mix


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


def _tune_hand_surface(bitmap):
    """Give the existing nail and skin regions slightly clearer highlights."""
    pixels = np.array(bitmap)
    height = pixels.shape[0]
    first, last = (round(v * height) for v in HAND_SURFACE_V)
    reference = bitmap.getchannel("G").filter(ImageFilter.GaussianBlur(height / 720))
    roughness = np.asarray(reference, dtype=np.float32)[first:last]
    # The authored nails and exposed skin are smoother than creases and palm
    # pads. Preserve that distribution and accent it with a broad adjustment.
    # Read a softened reference so pixel-level texture doesn't gain contrast.
    reduction = 16 * _smoothstep((181 - roughness) / 50) * _smoothstep((roughness - 49) / 40)
    green = pixels[first:last, :, 1]
    green[:] = np.rint(np.clip(green - reduction, 0, 255)).astype(np.uint8)
    return Image.fromarray(pixels)


def stock_skin_atlas(bitmap, semantic, wrist_rings, forearm=None):
    """Extend stock skin across the wrists, adding authored donor detail if given."""
    if semantic == "Surface":
        bitmap = _tune_hand_surface(bitmap)
    atlas = bitmap.copy()
    w, h = atlas.size
    x0, x1 = (round(u * (w - 1)) for u in (U_MIN, U_MAX))
    y0, y1 = (round(v * (h - 1)) for v in (V_MIN, V_MAX))
    width = x1 - x0 + 1
    u = np.linspace(U_MIN, U_MAX, width)
    original = np.asarray(bitmap)
    edges = {side: _wrist_edge(original, u, ring) for side, ring in wrist_rings.items()}
    wrist_tone = np.median(np.concatenate(list(edges.values())), axis=0)
    height = y1 - y0 + 1
    arm_start = round(ARM_JOIN_V * (h - 1)) - y0
    length = np.linspace(V_MIN, V_MAX, height)
    # At the wrist, ease from the darker, authored cuff shade into exposed skin.
    t = _smoothstep((length - ARM_JOIN_V) / .16)[:, None, None]
    if semantic == "Color":
        bare = wrist_tone + (.33 + .67 * t) * np.array([27, 19, 15])
    elif semantic == "Surface":
        bare = np.array([255, wrist_tone[1], wrist_tone[2]])
    elif semantic == "Normal":
        bare = np.array([128, 128, 255])
    else:
        raise ValueError(f"Unknown skin texture semantic {semantic!r}")

    bare = np.broadcast_to(bare, (height, width, 3)).copy()
    if forearm is not None and semantic in forearm:
        rows = (length - ARM_JOIN_V) / (V_MAX - ARM_JOIN_V)
        detail = t * _resize_detail(forearm[semantic], width, rows)
        if semantic == "Color":
            bare += detail
        else:
            bare[:, :, 1:2] += detail
    guard = max(2, round(w / 340))
    _paste_band(atlas, bare, x0, y0, width, height, guard)
    arm_edge = bare[arm_start]
    for side, (start, end) in WRIST_STRIPS.items():
        first, last = (round(v * (h - 1)) for v in (start, end))
        mix = _smoothstep(np.linspace(0, 1, last - first + 1))[:, None, None]
        band = edges[side] * (1 - mix) + arm_edge * mix
        _paste_band(atlas, band, x0, first, width, len(band), max(2, round(w / 720)))
    return atlas
