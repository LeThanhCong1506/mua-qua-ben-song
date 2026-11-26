"""Bake fine dorsal skin lines and joint folds into the existing hand maps."""

from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from tripo_left_hand_texture import _smoothstep


MIN_AXIS_MM, MAX_AXIS_MM = 19., 170.
MIN_SIDE_MM, MAX_SIDE_MM = -55., 61.
PITCH_MM = .18


def _crease_cells(points, size, width, random):
    """Build irregular lines at a physical scale, with no repeating tiles."""
    lower = np.floor(points.min(axis=0) / size).astype(int) - 1
    upper = np.ceil(points.max(axis=0) / size).astype(int) + 1
    x, y = np.meshgrid(np.arange(lower[0], upper[0]), np.arange(lower[1], upper[1]))
    seeds = size*(np.column_stack((x.ravel(), y.ravel())) + random.uniform(-.40, .40, (x.size, 2)))
    distance, nearby = cKDTree(seeds).query(points, k=2)
    spread = np.linalg.norm(seeds[nearby[:, 1]] - seeds[nearby[:, 0]], axis=1)
    border = (distance[:, 1]**2 - distance[:, 0]**2) / np.maximum(1e-6, 2*spread)
    values = random.uniform(.07, 1., len(seeds))
    # Break up weak borders, with individual cells fading at differing lengths.
    strength = np.sqrt(values[nearby[:, 0]]*values[nearby[:, 1]])
    return np.exp(-.5*(border/width)**2) * strength


def _fragmented_folds(points, random):
    """Follow sparse curved folds whose ends taper into the surrounding skin."""
    pitch = 3.2
    lower = np.floor(points.min(axis=0)/pitch).astype(int) - 1
    upper = np.ceil(points.max(axis=0)/pitch).astype(int) + 1
    x, y = np.meshgrid(np.arange(lower[0], upper[0]), np.arange(lower[1], upper[1]))
    seed = pitch*(np.column_stack((x.ravel(), y.ravel())) + random.uniform(-.44, .44, (x.size, 2)))
    _, nearest = cKDTree(seed).query(points, k=3)
    # The longest creases are oblique/transverse, with room for winding,
    # shorter stretches. Uneven strength stops the pattern from tiling.
    angles = random.uniform(.32, 2.84, len(seed))
    axes = np.column_stack((np.cos(angles), np.sin(angles)))
    normal = np.column_stack((-axes[:, 1], axes[:, 0]))
    half_length = random.uniform(1.15, 1.84, len(seed))
    width = random.uniform(.16, .29, len(seed))
    bend = random.uniform(-.38, .38, len(seed))
    strength = random.uniform(.22, 1., len(seed))
    fields = np.zeros(len(points), dtype=np.float32)
    for index in nearest.T:
        relative = points - seed[index]
        advance = np.einsum("ij,ij->i", relative, axes[index])/half_length[index]
        across = np.einsum("ij,ij->i", relative, normal[index])
        curve = across - bend[index]*(advance**2 - .36)
        taper = _smoothstep((1. - abs(advance))/.55)
        line = strength[index]*taper*np.exp(-.5*(curve/width[index])**2)
        fields = np.maximum(fields, line.astype(np.float32))
    return fields


@lru_cache(maxsize=3)
def _micro_folds(region):
    random = np.random.default_rng({"left": 7529, "right": 4187, "forearm": 16283}[region])
    d, x = np.meshgrid(
        np.arange(MIN_AXIS_MM, MAX_AXIS_MM + PITCH_MM, PITCH_MM),
        np.arange(MIN_SIDE_MM, MAX_SIDE_MM + PITCH_MM, PITCH_MM), indexing="ij")
    # Folds become oblique as they cross the back of the hand. Change angle
    # and density gradually so the small lines don't resemble a stamp.
    warped_d = d + .24*x + 1.31*np.sin(.089*d + .082*x) + .28*np.sin(.34*d - .48*x)
    warped_x = .79*x + 1.53*np.sin(.043*d - .122*x)
    large = _crease_cells(np.column_stack((warped_d.ravel(), warped_x.ravel())), 1.41, .124, random)
    warped_x = 1.17*x - .21*d + 1.28*np.sin(.071*d + .11*x)
    fine = _crease_cells(np.column_stack((d.ravel(), warped_x.ravel())), .82, .085, random)
    fragment = _fragmented_folds(np.column_stack((d.ravel(), x.ravel())), random).reshape(d.shape)
    lines = (.67*large + .27*fine).reshape(d.shape).astype(np.float32)
    # The sparse wider lengths survive the atlas's mip filters, while each
    # groove stays shallow and mostly shows up in the reflected highlight.
    relief = -gaussian_filter(.052*lines + .112*fragment, .49)
    gradient = np.gradient(relief, PITCH_MM)
    return lines, fragment, *gradient


def forearm_skin_detail(semantic, width, stations, length_mm, circumference_mm):
    """Evaluate shallow skin relief on the outer surface of the forearm."""
    rows = (stations > .029) & (stations < 1.)
    circumference = np.arange(width - 1, dtype=np.float32) / (width - 1)
    columns = abs(circumference - .5) < .201
    offsets = np.zeros((len(stations), width - 1, 3), dtype=np.float32)
    if not rows.any() or not columns.any():
        return offsets
    t = stations[rows, None]
    turn = circumference[None, columns]
    dorsal = np.cos(2*np.pi*(turn - .5))
    fade = (_smoothstep((t - .029)/.124) * _smoothstep((1. - t)/.096)
            * _smoothstep((dorsal - .31)/.59))
    distance, widthwise = np.broadcast_arrays(79. + length_mm*t, circumference_mm*(turn - .5))
    coordinates = np.stack(((distance - MIN_AXIS_MM)/PITCH_MM, (widthwise - MIN_SIDE_MM)/PITCH_MM))
    pattern, fragments, length_slope, width_slope = _micro_folds("forearm")
    key = np.ix_(rows, columns)
    if semantic == "Normal":
        across = .76*fade*map_coordinates(width_slope, coordinates, order=1)
        axial = .76*fade*map_coordinates(length_slope, coordinates, order=1)
        length = np.sqrt(1 + across**2 + axial**2)
        offsets[key] = 127.5*np.stack((-across/length, -axial/length, 1/length - 1), axis=-1)
    else:
        lines = fade*map_coordinates(pattern, coordinates, order=1)
        folds = fade*map_coordinates(fragments, coordinates, order=1)
        if semantic == "Color":
            shade = 1.95*lines + 3.45*folds
            offsets[key] = -shade[..., None]*np.array([1., .90, .79], dtype=np.float32)
        else:
            offsets[key + (1,)] = 4.5*lines + 8.6*folds - 1.25*fade
    return offsets


def _knuckle_folds(d, x, landmarks):
    """Follow the actual finger joint axes instead of using horizontal bands."""
    form = np.zeros_like(d)
    for i, (d0, x0, along, lateral, width, proximal) in enumerate(landmarks):
        travel = (d - d0)*along + (x - x0)*lateral
        span = (x - x0)*along - (d - d0)*lateral
        active = (abs(travel) < 9) & (abs(span) < width)
        z, cross = travel[active], span[active]
        across = _smoothstep((width - abs(cross)) / (width*.65))
        phase = 1.88*i
        center = .024*cross**2 + .31*np.sin(.46*cross + phase)
        breakup = .60 + .40*_smoothstep(.56 + .39*np.sin(.66*cross - phase))
        main = np.exp(-.5*((z - center)/.54)**2)
        fine_up = np.exp(-.5*((z - center - (1.86 + .16*np.sin(phase)))/.32)**2)
        fine_down = np.exp(-.5*((z - center + (2.31 + .25*np.cos(phase)))/.39)**2)
        fold = (.55 + .45*proximal)*across*breakup*(main + .33*fine_up + .42*fine_down)
        form[active] = np.maximum(form[active], fold)
    return form


def _crease_contrast(pixels, occupied):
    luminance = np.einsum("ijk,k->ij", pixels, np.array([.21, .72, .07], dtype=np.float32))
    mask = occupied.astype(np.float32)
    scale = pixels.shape[1] / 2048.

    def local(sigma):
        radius = sigma*scale
        return gaussian_filter(luminance*mask, radius)/np.maximum(1e-5, gaussian_filter(mask, radius))

    return np.clip((local(5.) - local(1.1) - 1.0)*.83, 0, 5.)


def _authored_normal_relief(pixels, occupied):
    """Strengthen elongated authored folds and quiet isotropic stock noise."""
    values = pixels[:, :, :2].astype(np.float32)
    mask = occupied.astype(np.float32)
    scale = pixels.shape[1]/2048.

    def local(sigma):
        radius = sigma*scale
        amount = gaussian_filter(mask, radius)
        blurred = gaussian_filter(values*mask[:, :, None], (radius, radius, 0))
        return blurred/np.maximum(amount[:, :, None], 1.e-5)

    small = local(1.35)
    mid = small - local(5.8)
    gy, gx = np.gradient(mid, axis=(0, 1))
    radius = 3.35*scale
    yy = gaussian_filter(np.sum(gy*gy, axis=2), radius)
    xx = gaussian_filter(np.sum(gx*gx, axis=2), radius)
    xy = gaussian_filter(np.sum(gx*gy, axis=2), radius)
    coherent = np.sqrt((xx - yy)**2 + 4*xy**2)/np.maximum(1.e-5, xx + yy)
    directional = _smoothstep((coherent - .24)/.46)[:, :, None]
    adjustment = .69*directional*mid - .59*(1 - directional)*(values - small + .22*mid)
    return np.clip(adjustment, -9., 9.)


def _dorsal_delta(pixels, samples, side, semantic, native):
    distance = 1000*samples.distance
    thumbward = 1000*samples.thumbward
    cover = (_smoothstep((samples.dorsal - .17)/.51)
             * _smoothstep((distance - MIN_AXIS_MM)/22.)
             * _smoothstep((MAX_AXIS_MM - distance)/11.)
             * _smoothstep((thumbward - MIN_SIDE_MM)/11.)
             * _smoothstep((MAX_SIDE_MM - thumbward)/11.)
             * (1 - _smoothstep((samples.distal_influence - .035)/.285)))
    show = cover > 1.e-5
    row, col = samples.rows[show], samples.columns[show]
    if not len(row):
        return row, col, np.empty((0, 3), dtype=np.float32)
    d, x, weight = distance[show], thumbward[show], cover[show]
    uv = np.stack(((d - MIN_AXIS_MM)/PITCH_MM, (x - MIN_SIDE_MM)/PITCH_MM))
    pattern, fragments, d_height, x_height = _micro_folds(side)
    micro = map_coordinates(pattern, uv, order=1)
    folds = _knuckle_folds(d, x, samples.knuckle_landmarks)

    if semantic == "Color":
        # Most visibility comes from the normals. Strengthen existing real
        # creases a little, with no stamp-like dark outline or painted shine.
        visible_fragments = map_coordinates(fragments, uv, order=1)
        lines = weight*(2.15*micro + 3.75*visible_fragments + 5.60*folds + native[row, col])
        offset = -lines[:, None]*np.array([1.0, .91, .80], dtype=np.float32)
    elif semantic == "Surface":
        offset = np.zeros((len(row), 3), dtype=np.float32)
        visible_fragments = map_coordinates(fragments, uv, order=1)
        offset[:, 1] = weight*(8.1*folds + 5.8*micro + 10.*visible_fragments - 1.8)
    else:
        step = .086
        along = (_knuckle_folds(d + step, x, samples.knuckle_landmarks)
                 - _knuckle_folds(d - step, x, samples.knuckle_landmarks)) / (2*step)
        lateral = (_knuckle_folds(d, x + step, samples.knuckle_landmarks)
                   - _knuckle_folds(d, x - step, samples.knuckle_landmarks)) / (2*step)
        derivative = np.column_stack((
            map_coordinates(d_height, uv, order=1) - .102*along,
            map_coordinates(x_height, uv, order=1) - .102*lateral))
        slopes = np.einsum("ij,ijk->ik", derivative, samples.chart_gradients[show, 1:])
        slopes = np.clip(slopes*weight[:, None], -.177, .177)
        base = pixels[row, col].astype(np.float32)
        normal = (base - 127.5)/127.5
        change = weight[:, None]*native[row, col]/127.5 - slopes
        normal[:, :2] += change
        length = np.linalg.norm(normal, axis=1, keepdims=True)
        offset = 127.5*(1 + normal/np.maximum(1e-3, length)) - base
        offset[np.max(abs(change), axis=1) < .002] = 0
    return row, col, offset


def dorsal_skin_detail(bitmap, samples, semantic):
    """Bake dorsal skin grain and joint folds over the existing hand material."""
    if semantic not in ("Color", "Surface", "Normal"):
        raise ValueError(f"Unknown dorsal texture semantic {semantic!r}")
    original = np.asarray(bitmap)
    occupied = np.zeros(original.shape[:2], dtype=bool)
    for hand in samples.values():
        occupied[hand.rows, hand.columns] = True
    if semantic == "Color":
        native = _crease_contrast(original, occupied)
    elif semantic == "Normal":
        native = _authored_normal_relief(original, occupied)
    else:
        native = None
    output = original.copy()
    guard = max(2, round(bitmap.width / 512))
    for side, hand in samples.items():
        y, x, offsets = _dorsal_delta(original, hand, side, semantic, native)
        if not len(y):
            continue
        top = max(0, y.min() - guard)
        left = max(0, x.min() - guard)
        patch = np.s_[top:y.max() + guard + 1, left:x.max() + guard + 1]
        source = original[patch]
        inside = np.zeros(source.shape[:2], dtype=bool)
        field = np.zeros(source.shape, dtype=np.float32)
        local = (y - top, x - left)
        inside[local] = True
        field[local] = offsets
        distance, nearest = distance_transform_edt(~inside, return_indices=True)
        margin = (~occupied[patch]) & (distance <= guard)
        field[margin] = field[tuple(axis[margin] for axis in nearest)]
        edited = inside | margin
        output[patch][edited] = np.clip(np.rint(source[edited] + field[edited]), 0, 255).astype(np.uint8)
    return Image.fromarray(output)
