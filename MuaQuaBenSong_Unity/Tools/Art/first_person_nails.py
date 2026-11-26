"""Match the natural appearance of the ten authored fingernail plates."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, label

from roll_first_person_sleeves import frame_data, streams, unit
from tripo_left_hand_texture import _rasterize, _read_texture, _smoothstep


DIGITS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
BED_COLOR = np.array((172., 127., 117.), dtype=np.float32)
FREE_EDGE_COLOR = np.array((199., 172., 151.), dtype=np.float32)


@dataclass(frozen=True)
class PlateFringe:
    rows: np.ndarray
    columns: np.ndarray
    distance: np.ndarray
    stock_color: np.ndarray


@dataclass(frozen=True)
class NailPlate:
    rows: np.ndarray
    columns: np.ndarray
    alpha: np.ndarray
    along: np.ndarray
    pigment: np.ndarray
    roughness: np.ndarray
    fringe: PlateFringe | None


def _stock_map(rig, semantic, size):
    source = Image.fromarray(_read_texture(rig, semantic))
    return np.asarray(source.resize(size, Image.Resampling.LANCZOS))


def _plate_mask(row, col, roughness, influence, size):
    """Find the authored polished plate and only its immediate mapped edge."""
    eligible = (influence > .40) & (roughness < 117)
    low = eligible & (roughness < 106)
    if not low.any():
        raise ValueError("No authored fingernail patch found in the expected digit")
    y, x = row[eligible], col[eligible]
    top, left = y.min(), x.min()
    mask = np.zeros((y.max() - top + 1, x.max() - left + 1), dtype=bool)
    mask[row[low] - top, col[low] - left] = True
    components, count = label(mask)
    coverage = np.bincount(components[mask], minlength=count + 1)
    plate = components == (1 + coverage[1:].argmax())
    edge_distance = distance_transform_edt(~plate)
    allowance = max(1, round(size[0]/900))
    near = edge_distance[y - top, x - left] <= allowance
    return np.flatnonzero(eligible)[near]


def _plate_fringe(rows, columns, influence, colors, plate, confidence, size):
    """Collect nearby native fingertip only to correct the donor's color spill."""
    scale = size[0]/2048.
    guard = max(5, round(19*scale))
    y, x = rows[plate], columns[plate]
    top, left = y.min() - guard, x.min() - guard
    bottom, right = y.max() + guard + 1, x.max() + guard + 1
    window = np.zeros((bottom - top, right - left), dtype=bool)
    edge = window.copy()
    window[y - top, x - left] = True
    rim = confidence < .91
    edge[y[rim] - top, x[rim] - left] = True
    candidates = ((rows >= top) & (rows < bottom) & (columns >= left)
                  & (columns < right) & (influence > .40))
    sample = np.flatnonzero(candidates)
    local = (rows[sample] - top, columns[sample] - left)
    distance = distance_transform_edt(~window)[local]/scale
    outside = ((distance > 0) | edge[local]) & (distance <= 18.)
    sample = sample[outside]
    return PlateFringe(rows[sample], columns[sample], distance[outside], colors[sample].astype(np.float32))


def _repair_pale_spill(pixels, fringe, old_bed):
    # By itself the warm nail correction would leave a cream outline where
    # the left donor painted past the original plate. Only restore nearby
    # pixels still matching that donor pigment, using the native skin detail.
    if fringe is None or old_bed[1] < 141 or old_bed[0] - old_bed[1] > 33:
        return
    key = (fringe.rows, fringe.columns)
    current = pixels[key].astype(np.float32)
    mismatch = np.max(abs(current - old_bed), axis=1)
    real_skin = (fringe.distance > 8.0) & (mismatch > 26.)
    if np.count_nonzero(real_skin) < 24:
        return
    tint = np.median(current[real_skin] - fringe.stock_color[real_skin], axis=0)
    restored = fringe.stock_color + tint
    pale = 1 - _smoothstep((mismatch - 11.)/19.)
    bright = _smoothstep((current[:, 1] - restored[:, 1] - 6.)/15.)
    weight = pale*bright*_smoothstep((12.5 - fringe.distance)/4.8)
    pixels[key] = np.clip(np.rint(current + weight[:, None]*(restored - current)), 0, 255).astype(np.uint8)


def _nail_plates(rig, size):
    data, triangles = streams(rig, 0)
    rows, columns, vertices, weights = _rasterize(data["TEXCOORD_0"], triangles, size)
    surface = _stock_map(rig, "Surface", size)[rows, columns, 1]
    colors = _stock_map(rig, "Color", size)[rows, columns]
    joint_nodes, centers = frame_data(rig)
    joint_name = [rig.doc["nodes"][j].get("name", "") for j in joint_nodes]
    joints = data["JOINTS_0"]
    joint_weights = data["WEIGHTS_0"]
    plates = []
    for side in ("Left", "Right"):
        for digit in DIGITS:
            middle, tip = (next(index for index, name in enumerate(joint_name)
                                if f"{side}Hand{digit}{n}_" in name) for n in (2, 3))
            axial = unit(centers[tip] - centers[middle])
            vertex_weight = np.sum(joint_weights*(joints == tip), axis=1)
            influence = np.einsum("ij,ij->i", weights, vertex_weight[vertices])
            support = _plate_mask(rows, columns, surface, influence, size)
            y, x = rows[support], columns[support]
            plate_roughness = surface[support].astype(np.float32)
            confidence = 1 - _smoothstep((plate_roughness - 98.)/19.)
            sample_points = np.einsum("ij,ijk->ik", weights[support], data["POSITION"][vertices[support]])
            length = sample_points @ axial
            core = confidence > .85
            begin, end = np.quantile(length[core], (.035, .97))
            if end - begin < .002:
                raise ValueError(f"Degenerate fingernail plate for {side} {digit}")
            along = np.clip((length - begin)/(end - begin), 0, 1)
            plate_colors = colors[support].astype(np.float32)
            pigment = plate_colors - np.median(plate_colors[core], axis=0)
            roughness = plate_roughness - np.median(plate_roughness[core])
            fringe = _plate_fringe(rows, columns, influence, colors, support, confidence, size) if side == "Left" else None
            plates.append(NailPlate(y, x, .92*confidence, along, pigment, roughness, fringe))
    return tuple(plates)


def prepare_nail_finish(rig, size):
    """Reuse one UV mask derived from the stock PBR and digit joints per map."""
    plates = _nail_plates(rig, size)

    def apply(bitmap, semantic):
        if semantic not in ("Color", "Surface"):
            return bitmap
        if bitmap.size != size:
            raise ValueError("Nail atlas dimensions differ from the prepared masks")
        pixels = np.array(bitmap)
        for plate in plates:
            key = (plate.rows, plate.columns)
            free_edge = .61*_smoothstep((plate.along - .84)/.16)
            if semantic == "Color":
                existing = pixels[key].astype(np.float32)
                old_bed = np.median(existing[plate.alpha > .78], axis=0)
                _repair_pale_spill(pixels, plate.fringe, old_bed)
                existing = pixels[key].astype(np.float32)
                variation = existing - old_bed
                bed = BED_COLOR + np.clip(.48*plate.pigment + .16*variation, -10., 10.)
                bed -= (1 - _smoothstep(plate.along/.20))[:, None]*np.array((1., 4., 2.))
                target = bed + free_edge[:, None]*(FREE_EDGE_COLOR - bed)
                rgb = existing + plate.alpha[:, None]*(target - existing)
                pixels[key] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
            else:
                old = pixels[key + (1,)]
                target = 101.5 + 10.*free_edge + .34*np.clip(plate.roughness, -9., 9.)
                pixels[key + (1,)] = np.clip(np.rint(old + plate.alpha*(target - old)), 0, 255).astype(np.uint8)
        return Image.fromarray(pixels)

    return apply
