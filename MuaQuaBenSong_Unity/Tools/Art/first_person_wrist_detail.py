"""Bake fine skin detail for the cylindrical first-person forearm islands."""

from functools import lru_cache

import numpy as np
from PIL import Image


# Measurements of the two exposed BURNER forearms in their bind pose.
# U=0 crosses the palm side. U=.5 faces the back of the hand. Physical
# station t=0 is the existing wrist rim, .065 is the shared strip boundary.
LENGTH_MM = 70.
CIRCUMFERENCE_MM = 173.
VEIN_COLOR = np.array((16.5, 6.35, 2.5), dtype=np.float32)
CREASE_COLOR = np.array((8.0, 7.45, 6.15), dtype=np.float32)
CREASE_ROUGHNESS = 9.2


def _smoothstep(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3 - 2*t)


def _turn(u, center):
    return (u - center + .5) % 1 - .5


def _skin_forms(u, t):
    """Skin forms in a common chart crossing the wrist at t=0."""
    # The superficial branch runs along the back of the wrist to split over
    # the metacarpals. A shorter median path sits below the volar wrist.
    main = .568 - .102*t + .014*np.sin(7.8*t + .61) + .005*np.sin(21*t + .93)
    paths = (
        (main, -.86, .65, 1.),
        (main - .128*_smoothstep((-t-.10)/.59) + .007*np.sin(16*t), -1.03, -.13, .68),
        (.094 - .144*t + .012*np.sin(12*t + .8), -.14, .49, .36),
    )
    veins, relief = 0., 0.
    for center, start, end, strength in paths:
        axis = _turn(u, center)
        taper = _smoothstep((t-start)/.26) * _smoothstep((end-t)/.28)
        width = .0076 + .0018*np.sin(15*t + start*11.)
        edge = strength*taper
        veins = np.maximum(veins, edge*np.exp(-.5*(axis/width)**2))
        # The vein lifts the surrounding skin very slightly. A wide shoulder
        # softens the relief without widening the subdermal pigmentation.
        core = np.exp(-.5*(axis/(width*.85))**2)
        shoulder = np.exp(-.5*(axis/(width*1.42))**2)
        relief = np.maximum(relief, .15*edge*(.74*core + .26*shoulder))

    angle = _turn(u, 0.)
    wrap = 2*np.pi*angle
    folds = 0.
    for center, width, strength, phase in ((.039, .0056, .92, .42), (-.071, .0068, 1., 2.4)):
        shift = .022*np.sin(wrap+phase) + .008*np.sin(3*wrap-phase)
        arc = _smoothstep((.255 - np.abs(angle + .018*np.sin(phase))) / .17)
        breaks = .52 + .48*_smoothstep(.57 + .47*np.sin(8*wrap+phase) + .12*np.sin(17*wrap-phase))
        local_width = width*(1 + .26*np.cos(7*wrap+phase))
        fold = strength*arc*breaks*np.exp(-.5*((t-center-shift)/local_width)**2)
        folds += fold
        relief -= .065*fold
    # At the exact boundary the two tangent bases differ. Die away only the
    # shallow relief at the edge so diffuse and roughness remain continuous.
    return veins, folds, relief*_smoothstep(np.abs(t)/.027)


def _vellus(width, stations, length_mm, seed, count, max_length):
    """Rasterize micron-width strands with subpixel coverage and tapered ends."""
    rng = np.random.default_rng(seed)
    coordinates = stations * length_mm
    columns = width - 1
    pitch = CIRCUMFERENCE_MM / columns
    output = np.zeros((len(stations), columns), dtype=np.float32)
    for u, axial, allow, size, curve, sweep, tint, gauge in rng.random((count, 8)):
        dorsal = .5 - .5*np.cos(2*np.pi*u)
        density = _smoothstep((dorsal - .18) / .72) * (.68 + .28*np.sin(np.pi*axial))
        if allow > density:
            continue
        start_y = length_mm * (.07 + .88*axial)
        length = .48 + (max_length - .48)*size**1.28
        end_y = start_y - length
        # A minority of longer, pigmented fibres carries the pattern through the
        # game's mip filters. Most strands stay faint and narrower than a pixel.
        pigment = .36*gauge + .64*size
        spread = .025 + .057*pigment**1.6
        sigma = np.hypot(spread, pitch*.42)
        pad = 3*sigma
        first, last = np.searchsorted(coordinates, (end_y-pad, start_y+pad))
        if first == last:
            continue
        origin_x = u*CIRCUMFERENCE_MM
        flow = .39*np.sin(2*np.pi*(u + .21*axial)) + .27*np.sin(4*np.pi*u - 1.5*axial)
        tilt = length*(flow + .72*(sweep - .5))
        bend = length*(.12*flow + .34*(curve - .5))
        extent = abs(tilt) + abs(bend) + pad
        indices = np.arange(int(np.floor((origin_x-extent)/pitch)), int(np.ceil((origin_x+extent)/pitch))+1)
        down = start_y - coordinates[first:last, None]
        progress = np.clip(down / length, 0., 1.)
        lateral = pitch*indices - origin_x - tilt*progress - bend*np.sin(np.pi*progress)
        endcap = down - length*progress
        thread = np.exp(-.5*((lateral/sigma)**2 + (endcap/np.hypot(.033, pitch*.45))**2))
        thread *= (spread/sigma) * (.48 + .52*_smoothstep(progress/.085)) * (1 - .86*progress**2)
        opacity = (12 + 18*pigment) if tint > .885 else -(12 + 44*pigment**1.55)
        output[first:last, indices % columns] += (opacity*thread).astype(np.float32)
    return output


def _hair_color(hairs):
    bright = np.maximum(hairs, 0)[..., None] * np.array((1., .80, .42), dtype=np.float32)
    dark = np.minimum(hairs, 0)[..., None] * np.array((.75, .94, 1.), dtype=np.float32)
    return bright + dark


def wrist_detail(semantic, width, stations):
    """Return RGB offsets on U=0..1 for sorted physical forearm stations t."""
    if semantic not in ("Color", "Surface", "Normal"):
        raise ValueError(f"Unknown wrist texture semantic: {semantic}")
    stations = np.asarray(stations, dtype=np.float32)
    if width < 2 or stations.ndim != 1 or np.any(np.diff(stations) < 0):
        raise ValueError("Wrist detail requires at least two columns and a sorted station vector")
    t = stations[:, None]
    u = (np.arange(width - 1, dtype=np.float32) / (width - 1))[None, :]
    if semantic == "Normal":
        # Fixed physical derivatives agree on both atlas islands, even when
        # the wrist strip and the rest of the arm have different texel density.
        e = .00072
        du = (_skin_forms(u+e, t)[2] - _skin_forms(u-e, t)[2]) / (2*e*CIRCUMFERENCE_MM)
        dt = (_skin_forms(u, t+e)[2] - _skin_forms(u, t-e)[2]) / (2*e*LENGTH_MM)
        length = np.sqrt(1 + du*du + dt*dt)
        offsets = 127.5*np.stack((-du/length, -dt/length, 1/length - 1), axis=-1)
    else:
        veins, folds, _ = _skin_forms(u, t)
        hairs = _vellus(width, stations, LENGTH_MM, 519105, 2330, 3.55)
        offsets = np.zeros((len(stations), width-1, 3), dtype=np.float32)
        if semantic == "Color":
            offsets -= veins[..., None] * VEIN_COLOR
            offsets -= folds[..., None] * CREASE_COLOR
            offsets += _hair_color(hairs)
        else:
            # Reserve gloss variation for the shallow creases and tiny fibres.
            offsets[..., 1] = CREASE_ROUGHNESS*folds - .43*np.abs(hairs)
    offsets[(stations < 0) | (stations >= 1)] = 0.
    return np.concatenate((offsets, offsets[:, :1]), axis=1).astype(np.float32)


@lru_cache(maxsize=2)
def _hand_fibres(side):
    seed = {"left": 760067, "right": 496321}[side]
    return _vellus(1801, np.linspace(0, 1, 961, dtype=np.float32), 94., seed, 2060, 3.1)


def dorsal_hand_hairs(bitmap, samples, semantic="Color"):
    """Apply the same tapered fibres to dorsal skin color and roughness."""
    if semantic not in ("Color", "Surface"):
        return bitmap
    pixels = np.array(bitmap.convert("RGB"))
    for side, sample in samples.items():
        distance, angle, dorsal = sample.distance, sample.around, sample.dorsal
        mask = (distance > .003) & (distance < .092) & (dorsal > .08)
        if not np.any(mask):
            continue
        fields = _hand_fibres(side)
        h, w = fields.shape
        distance, dorsal = distance[mask], dorsal[mask]
        u = (angle[mask] % 1.) * w
        # The hand station runs toward the fingertips, opposite the forearm.
        v = (1 - distance/.094) * (h - 1)
        x, y = u.astype(int) % w, v.astype(int)
        fx, fy = u % 1., v - y
        following = (x + 1) % w
        above = fields[y, x]*(1 - fx) + fields[y, following]*fx
        below = fields[y + 1, x]*(1 - fx) + fields[y + 1, following]*fx
        weight = (_smoothstep((distance-.003)/.008) * (1 - _smoothstep((distance-.066)/.026))
                  * _smoothstep((dorsal-.08)/.52))
        tone = (above*(1 - fy) + below*fy)*weight
        target = (sample.rows[mask], sample.columns[mask])
        if semantic == "Color":
            pixels[target] = np.clip(np.rint(pixels[target] + _hair_color(tone)), 0, 255).astype(np.uint8)
        else:
            rows, columns = target
            roughness = pixels[rows, columns, 1] - .43*np.abs(tone)
            pixels[rows, columns, 1] = np.rint(np.clip(roughness, 0, 255)).astype(np.uint8)
    return Image.fromarray(pixels)
