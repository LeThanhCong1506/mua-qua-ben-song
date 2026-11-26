"""Bake fine skin detail for the cylindrical first-person forearm islands."""

from functools import lru_cache

import numpy as np
from PIL import Image


# Measurements of the two exposed BURNER forearms in their bind pose.
# U=0 crosses the palm side. U=.5 faces the back of the hand. Physical
# station t=0 is the existing wrist rim, .065 is the shared strip boundary.
LENGTH_MM = 70.
CIRCUMFERENCE_MM = 173.


def _smoothstep(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3 - 2*t)


def _turn(u, center):
    return (u - center + .5) % 1 - .5


def _skin_forms(u, t):
    join = _smoothstep(t / .026)
    # A longer superficial vein and a quieter branch follow the dorsal and
    # radial side of the distal forearm. The dye and relief have different widths.
    paths = (
        (.604 - .105*t + .017*np.sin(9.3*t + .43), .219, .214, 1.),
        (.555 - .43*t + .024*np.sin(8.1*t + 1.8), .211, .136, .61),
    )
    veins, relief = 0., 0.
    for center, middle, radius, strength in paths:
        axis = _turn(u, center)
        taper = _smoothstep(1 - np.abs(t-middle) / radius)
        width = .008 + .0022*np.sin(17*t + middle*17.)
        veins += strength*taper*np.exp(-.5*(axis/width)**2)
        relief += .024*strength*taper*np.exp(-.5*(axis/(width*.72))**2)

    angle = _turn(u, 0.)
    wrap = 2*np.pi*angle
    folds = 0.
    for center, width, strength, phase in ((.034, .0022, 1., .42), (.073, .0031, .66, 2.4)):
        shift = .011*np.sin(wrap*1.0+phase) + .0045*np.sin(3*wrap-phase)
        arc = _smoothstep((.23 - np.abs(angle + .021*np.sin(phase))) / .112)
        breaks = .38 + .62*_smoothstep(.59 + .49*np.sin(11*wrap+phase) + .19*np.sin(19*wrap-phase))
        local_width = width*(1 + .26*np.cos(7*wrap+phase))
        fold = strength*arc*breaks*np.exp(-.5*((t-center-shift)/local_width)**2)
        folds += fold
        relief -= .026*fold
    return veins*join, folds*join, relief*join


def _vellus(width, stations, length_mm, seed, count, max_length):
    """Rasterize micron-width strands with subpixel coverage and tapered ends."""
    rng = np.random.default_rng(seed)
    coordinates = stations * length_mm
    columns = width - 1
    pitch = CIRCUMFERENCE_MM / columns
    output = np.zeros((len(stations), columns), dtype=np.float32)
    for u, axial, allow, size, curve, sweep, tint, gauge in rng.random((count, 8)):
        dorsal = .5 - .5*np.cos(2*np.pi*u)
        density = _smoothstep((dorsal - .30) / .63) * (.62 + .29*np.sin(np.pi*axial))
        if allow > density:
            continue
        start_y = length_mm * (.12 + .79*axial)
        length = .24 + (max_length - .24)*size**1.9
        end_y = start_y - length
        spread = .016 + .016*gauge
        sigma = np.hypot(spread, pitch*.42)
        pad = 3*sigma
        first, last = np.searchsorted(coordinates, (end_y-pad, start_y+pad))
        if first == last:
            continue
        origin_x = u*CIRCUMFERENCE_MM
        tilt = length*(.50*(sweep - .5) + .12*np.sin(2*np.pi*u))
        bend = length*.34*(curve - .5)
        extent = abs(tilt) + abs(bend) + pad
        indices = np.arange(int(np.floor((origin_x-extent)/pitch)), int(np.ceil((origin_x+extent)/pitch))+1)
        down = start_y - coordinates[first:last, None]
        progress = np.clip(down / length, 0., 1.)
        lateral = pitch*indices - origin_x - tilt*progress - bend*np.sin(np.pi*progress)
        endcap = down - length*progress
        thread = np.exp(-.5*((lateral/sigma)**2 + (endcap/np.hypot(.033, pitch*.45))**2))
        thread *= (spread/sigma) * (.27 + .73*_smoothstep(progress/.18)) * (1 - .72*progress**2)
        # Most are softly shadowed; a few fine, warm hairs catch the light.
        opacity = (7. + 4.25*tint) if tint > .78 else -(5.0 + 4.1*tint)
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
        hairs = _vellus(width, stations, LENGTH_MM, 519105, 1840, 1.66)
        offsets = np.zeros((len(stations), width-1, 3), dtype=np.float32)
        if semantic == "Color":
            offsets -= veins[..., None] * np.array((5.5, 1.50, .75), dtype=np.float32)
            offsets -= folds[..., None] * np.array((4.2, 4.55, 4.0), dtype=np.float32)
            offsets += _hair_color(hairs)
        else:
            # Reserve gloss variation for the shallow creases and tiny fibres.
            offsets[..., 1] = 3.05*folds - .43*np.abs(hairs)
    offsets[(stations <= 0) | (stations >= 1)] = 0.
    return np.concatenate((offsets, offsets[:, :1]), axis=1).astype(np.float32)


@lru_cache(maxsize=2)
def _hand_fibres(side):
    seed = {"left": 760067, "right": 496321}[side]
    return _vellus(1801, np.linspace(0, 1, 721, dtype=np.float32), 73., seed, 1460, 1.23)


def dorsal_hand_hairs(bitmap, samples):
    """Add short vellus shading to the proximal dorsal skin of each hand."""
    pixels = np.array(bitmap.convert("RGB"))
    for side, sample in samples.items():
        distance, angle, dorsal = sample.distance, sample.around, sample.dorsal
        mask = (distance > .004) & (distance < .071) & (dorsal > .4)
        if not np.any(mask):
            continue
        fields = _hand_fibres(side)
        h, w = fields.shape
        distance, dorsal = distance[mask], dorsal[mask]
        u = (angle[mask] % 1.) * w
        # The hand station runs toward the fingertips, opposite the forearm.
        v = (1 - distance/.073) * (h - 1)
        x, y = u.astype(int) % w, v.astype(int)
        fx, fy = u % 1., v - y
        following = (x + 1) % w
        above = fields[y, x]*(1 - fx) + fields[y, following]*fx
        below = fields[y + 1, x]*(1 - fx) + fields[y + 1, following]*fx
        weight = (_smoothstep((distance-.004)/.009) * (1 - _smoothstep((distance-.047)/.024))
                  * _smoothstep((dorsal-.40)/.40))
        tone = (above*(1 - fy) + below*fy)*weight
        target = (sample.rows[mask], sample.columns[mask])
        pixels[target] = np.clip(np.rint(pixels[target] + _hair_color(tone)), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels)
