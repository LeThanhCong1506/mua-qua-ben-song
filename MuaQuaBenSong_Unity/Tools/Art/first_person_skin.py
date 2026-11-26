"""Preserve the BURNER hands and bake skin onto the exposed forearms."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from first_person_palm_detail import hand_skin_detail
from first_person_wrist_detail import wrist_detail
from roll_first_person_sleeves import frame_data, ring_data, unit
from tripo_left_hand_texture import _rasterize, _read_texture, _sample


U_MIN, U_MAX = .08, .92
V_MIN, V_MAX = .05, .49
ARM_JOIN_V = .075
WRIST_STRIPS = {"left": (.505, .517), "right": (.524, .536)}
HAND_SURFACE_V = (.548, .872)
WRIST_BLEND_LENGTH = .034


@dataclass(frozen=True)
class HandSurfaceSamples:
    rows: np.ndarray
    columns: np.ndarray
    distance: np.ndarray
    around: np.ndarray
    dorsal: np.ndarray
    thumbward: np.ndarray
    chart_gradients: np.ndarray
    knuckle_landmarks: np.ndarray
    distal_influence: np.ndarray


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


def hand_surface_samples(rig, size):
    """Locate hand atlas texels relative to each authored wrist opening."""
    data, faces, wrists = ring_data(rig)
    positions, normals, uv = (data[key] for key in ("POSITION", "NORMAL", "TEXCOORD_0"))
    tangents = data["TANGENT"]
    joints, origins = frame_data(rig)
    joint_names = {rig.doc["nodes"][index]["name"]: i for i, index in enumerate(joints)}
    result = {}
    for side, wrist in wrists.items():
        side_faces = faces[(positions[faces, 0] * wrist["wrist"][0] > 0).all(axis=1)]
        row, col, vertices, weights = _rasterize(uv, side_faces, size)
        boundary = positions[wrist["segments"][:, 0]]
        origin = boundary.mean(axis=0)
        points = np.einsum("ij,ijk->ik", weights, positions[vertices]) - origin
        direction = wrist["direction"]
        up = wrist["up"]
        across = wrist["side"]
        sideways, downwards = points @ across, -points @ up
        angles = (np.arctan2(sideways, downwards) - wrist["start_angle"]) % (2 * np.pi)
        boundary_depth = (boundary - origin) @ direction
        ring_heights = np.r_[boundary_depth, boundary_depth[0]]
        ring_angles = wrist["angles"]
        ring_depth = np.interp(angles, ring_angles, ring_heights)
        section = np.searchsorted(ring_angles, angles, side="right") - 1
        slope = (np.diff(ring_heights) / np.diff(ring_angles))[section]

        surface_normals = unit(np.einsum("ij,ijk->ik", weights, normals[vertices]))
        a = np.einsum("ij,ijk->ik", weights, tangents[vertices])
        tangent = unit(a[:, :3] - np.sum(a[:, :3] * surface_normals, axis=1)[:, None] * surface_normals)
        bitangent = np.cross(surface_normals, tangent) * np.sign(a[:, 3, None])
        basis = np.stack((tangent, bitangent), axis=-1)
        # Map derivatives from our wrist chart into the authored UV tangent
        # frame, where the glTF normal texture is defined.
        radius2 = np.maximum(downwards**2 + sideways**2, .002**2)
        angle_grad = (downwards[:, None]*across + sideways[:, None]*up) / radius2[:, None]
        depth_grad = direction - slope[:, None]*angle_grad
        thumb_sign = 1 if side == "left" else -1
        gradients = np.stack((
            np.einsum("ij,ijk->ik", angle_grad / (2000*np.pi), basis),
            np.einsum("ij,ijk->ik", depth_grad, basis),
            np.einsum("j,ijk->ik", thumb_sign*across, basis),
        ), axis=1)

        digit_joints = {}
        for digit in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            prefix = f"{side.title()}Hand{digit}"
            digit_joints[digit] = [next(index for name, index in joint_names.items()
                                        if f"{prefix}{part}_" in name) for part in (1, 2, 3)]
        distal_joints = [chain[-1] for chain in digit_joints.values()]
        distal_per_vertex = np.sum(
            np.isin(data["JOINTS_0"], distal_joints)*data["WEIGHTS_0"], axis=1)
        distal = np.einsum("ij,ij->i", weights, distal_per_vertex[vertices])
        knuckles = []
        for digit, width in (("Index", 9.5), ("Middle", 10.4), ("Ring", 9.0), ("Pinky", 7.5)):
            coordinates = origins[digit_joints[digit]] - origin
            lateral = coordinates @ across
            joint_angles = (np.arctan2(lateral, -coordinates @ up) - wrist["start_angle"]) % (2*np.pi)
            chart = 1000*np.column_stack((coordinates @ direction - np.interp(joint_angles, ring_angles, ring_heights),
                                          lateral*thumb_sign))
            axes = unit(np.diff(chart, axis=0))
            for joint in (0, 1):
                axis = axes[0] if joint == 0 else unit(axes[0] + axes[1])
                knuckles.append(np.r_[chart[joint], axis, width, joint])
        result[side] = HandSurfaceSamples(
            row, col, points @ direction - ring_depth, angles / (2 * np.pi),
            surface_normals @ up, sideways*thumb_sign, gradients.astype(np.float32),
            np.asarray(knuckles, dtype=np.float32), distal.astype(np.float32))
    return result


def _wrist_shadow_lift(original, samples, target):
    """Measure axial and angular shading at the wrist, independent of creases."""
    # Bin by geometry, not UV proximity, to handle the original wrist islands.
    rings, sectors = 29, 32
    ring = (samples.distance + .006) / .002
    sector = samples.around * sectors
    sampled = (ring >= 0) & (ring < rings - 1)
    index = (np.rint(ring[sampled]).astype(int) * sectors
             + np.rint(sector[sampled]).astype(int) % sectors)
    area = rings * sectors
    rgb = original[samples.rows[sampled], samples.columns[sampled]]

    def filtered(weights):
        histogram = np.bincount(index, weights=weights, minlength=area).astype(float).reshape(rings, sectors)
        return gaussian_filter(histogram, (1.35, 1.45), mode=("nearest", "wrap"))

    counts = filtered(None)
    channels = np.stack([filtered(rgb[:, channel]) for channel in range(3)], axis=-1)
    mean = channels / np.maximum(1, counts[:, :, None])
    reference = channels[18:26].sum(axis=0) / np.maximum(1, counts[18:26].sum(axis=0)[:, None])
    local_target = .73 * target + .27 * reference
    lift = np.clip(local_target - mean, 0, [43, 34, 29])
    lift *= (counts[:, :, None] > 2)

    active = samples.distance < WRIST_BLEND_LENGTH
    location = np.stack((np.clip(ring[active], 0, rings - 1), sector[active]))
    amount = np.stack([
        map_coordinates(lift[:, :, channel], location, order=1, mode="grid-wrap")
        for channel in range(3)
    ], axis=1)
    fade = 1 - _smoothstep((samples.distance[active] - .012) / (WRIST_BLEND_LENGTH - .012))
    return active, amount * fade[:, None]


def _repair_wrist_color(bitmap, hands):
    """Remove the former cuff's baked shadow without repainting skin detail."""
    original = np.asarray(bitmap)
    target = []
    occupied = np.zeros(original.shape[:2], dtype=bool)
    for samples in hands.values():
        occupied[samples.rows, samples.columns] = True
        nearby = (samples.distance > .031) & (samples.distance < .049)
        target.append(original[samples.rows[nearby], samples.columns[nearby]])
    tone = np.median(np.concatenate(target), axis=0)
    corrected = original.copy()
    guard = max(2, round(bitmap.width / 512))
    for samples in hands.values():
        active, lift = _wrist_shadow_lift(original, samples, tone)
        row, col = samples.rows[active], samples.columns[active]
        y0, y1 = max(0, row.min() - guard), row.max() + guard + 1
        x0, x1 = max(0, col.min() - guard), col.max() + guard + 1
        crop = np.s_[y0:y1, x0:x1]
        region = original[crop]
        delta = np.zeros(region.shape, dtype=np.float32)
        inside = np.zeros(region.shape[:2], dtype=bool)
        key = (row - y0, col - x0)
        delta[key] = lift
        inside[key] = True
        # Extend the same offset over nearby UV padding for filtered samples
        # at the actual wrist seam. Never use this to alter other skin texels.
        distance, nearest = distance_transform_edt(~inside, return_indices=True)
        margin = ~occupied[crop] & (distance <= guard)
        delta[margin] = delta[tuple(axis[margin] for axis in nearest)]
        use = inside | margin
        corrected[crop][use] = np.rint(np.clip(region[use] + delta[use], 0, 255)).astype(np.uint8)
    return Image.fromarray(corrected)


def _arm_sun_exposure(around):
    dorsal = .5 - .5*np.cos(2*np.pi*around)
    return .13 + .87*_smoothstep((dorsal - .07)/.86)


def _sun_tone(rgb, exposure):
    # Attenuate the cooler channels a little more. Working on the original
    # texels retains the scan's local pigment differences and fine lines.
    reduction = np.array([.124, .198, .249], dtype=np.float32)
    return rgb * (1 - exposure[..., None]*reduction)


def _tan_hands(bitmap, hands):
    pixels = np.array(bitmap)
    inside = np.zeros(pixels.shape[:2], dtype=bool)
    exposure = np.zeros(inside.shape, dtype=np.float32)
    for sample in hands.values():
        along = _smoothstep((sample.distance - .006)/.022)
        dorsal = .06 + .94*_smoothstep((sample.dorsal + .18)/.98)
        weight = (1-along)*_arm_sun_exposure(sample.around) + along*dorsal
        # Fingers receive colour up to the last joint. Taper it off over
        # the distal phalanx so the nail and the fingertip keep their tone.
        weight *= 1 - _smoothstep(sample.distal_influence/.50)
        address = (sample.rows, sample.columns)
        inside[address] = True
        exposure[address] = weight

    # Carry the exposure across the UV island padding for mip filtering.
    guard = max(2, round(bitmap.width/340))
    y,x = np.nonzero(inside)
    crop = np.s_[max(0,y.min()-guard):y.max()+guard+1, max(0,x.min()-guard):x.max()+guard+1]
    distance, nearest = distance_transform_edt(~inside[crop], return_indices=True)
    field = exposure[crop]
    margin = (distance > 0) & (distance <= guard)
    field[margin] = field[tuple(axis[margin] for axis in nearest)]
    pixels[crop] = np.rint(_sun_tone(pixels[crop], field)).astype(np.uint8)
    return Image.fromarray(pixels)


def stock_skin_atlas(bitmap, semantic, wrist_rings, forearm=None, *, wrist_samples=None):
    """Extend stock skin across the wrists, adding authored donor detail if given."""
    if semantic == "Surface":
        bitmap = _tune_hand_surface(bitmap)
    w, h = bitmap.size
    x0, x1 = (round(u * (w - 1)) for u in (U_MIN, U_MAX))
    y0, y1 = (round(v * (h - 1)) for v in (V_MIN, V_MAX))
    width = x1 - x0 + 1
    u = np.linspace(U_MIN, U_MAX, width)
    original = np.asarray(bitmap)
    edges = {side: _wrist_edge(original, u, ring) for side, ring in wrist_rings.items()}
    wrist_tone = np.median(np.concatenate(list(edges.values())), axis=0)
    repair_wrist = semantic == "Color" and wrist_samples is not None
    if repair_wrist:
        bitmap = _repair_wrist_color(bitmap, wrist_samples)
    corrected = np.asarray(bitmap)
    repaired_edges = {side: _wrist_edge(corrected, u, ring) for side, ring in wrist_rings.items()}
    if wrist_samples is not None:
        bitmap = hand_skin_detail(bitmap, semantic, wrist_samples)
        if semantic == "Color":
            bitmap = _tan_hands(bitmap, wrist_samples)
    edges = {side: _wrist_edge(np.asarray(bitmap), u, ring) for side, ring in wrist_rings.items()}
    atlas = bitmap.copy()
    height = y1 - y0 + 1
    arm_start = round(ARM_JOIN_V * (h - 1)) - y0
    length = np.linspace(V_MIN, V_MAX, height)
    t = _smoothstep((length - ARM_JOIN_V) / .16)[:, None, None]
    if semantic == "Color":
        mature_tone = wrist_tone + np.array([27, 19, 15])
        if repair_wrist:
            # Begin beside the corrected join and retain the exposed forearm's
            # established tone close to the presently rolled cuff.
            join_tone = np.median(np.concatenate(list(repaired_edges.values())), axis=0)
        else:
            join_tone = wrist_tone + .33 * np.array([27, 19, 15])
        bare = join_tone + t * (mature_tone - join_tone)
    elif semantic == "Surface":
        bare = np.array([255, wrist_tone[1], wrist_tone[2]])
    elif semantic == "Normal":
        bare = np.array([128, 128, 255])
    else:
        raise ValueError(f"Unknown skin texture semantic {semantic!r}")

    bare = np.broadcast_to(bare, (height, width, 3)).astype(float, copy=True)
    if forearm is not None and semantic in forearm:
        rows = (length - ARM_JOIN_V) / (V_MAX - ARM_JOIN_V)
        detail = t * _resize_detail(forearm[semantic], width, rows)
        if semantic == "Color":
            bare += detail
        else:
            bare[:, :, 1:2] += detail
    if semantic == "Color" and wrist_samples is not None:
        around = (u - U_MIN)/(U_MAX - U_MIN)
        bare = _sun_tone(bare, _arm_sun_exposure(around))
    guard = max(2, round(w / 340))
    arm_edge = bare[arm_start].copy()
    # The separate wrist strips cover the first 6.5% of the exposed arm.
    # Sample the same physical station on each side of their UV boundary.
    join_station = .065
    row_fraction = np.clip((np.arange(height) - arm_start) / (height - 1 - arm_start), 0, 1)
    arm_stations = join_station + (1 - join_station) * row_fraction
    bare += wrist_detail(semantic, width, arm_stations)
    _paste_band(atlas, bare, x0, y0, width, height, guard)
    # Fill the gutter up to the midpoint between wrist islands. Smaller
    # mip levels would otherwise blend unrelated atlas colours into the seam.
    left_end = round(WRIST_STRIPS["left"][1] * (h - 1))
    right_start = round(WRIST_STRIPS["right"][0] * (h - 1))
    strip_guard = max(0, (right_start - left_end - 1) // 2)
    for side, (start, end) in WRIST_STRIPS.items():
        first, last = (round(v * (h - 1)) for v in (start, end))
        mix = _smoothstep(np.linspace(0, 1, last - first + 1))[:, None, None]
        band = edges[side] * (1 - mix) + arm_edge * mix
        wrist_offsets = wrist_detail(semantic, width, np.linspace(0, join_station, len(band)))
        # The new hand bake already supplies the station-zero detail in the
        # sampled wrist edge. Carry it across once, including at the UV cut.
        band += wrist_offsets - (1 - mix)*wrist_offsets[:1]
        _paste_band(atlas, band, x0, first, width, len(band), strip_guard)
    return atlas
