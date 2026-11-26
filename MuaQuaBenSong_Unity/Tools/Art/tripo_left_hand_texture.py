"""Reproject the Tripo left hand onto the existing animated skin atlas."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import distance_transform_edt, gaussian_filter

from roll_first_person_sleeves import ring_data


def _normalize(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)


def _smoothstep(values):
    ratio = np.clip(values, 0, 1)
    return ratio * ratio * (3 - 2 * ratio)


def _rasterize(uv, triangles, size):
    """Sample the bind surface at the centers of covered atlas pixels."""
    width, height = size
    triangles_uv = uv[triangles] * [width, height] - .5
    origins = np.maximum(np.ceil(triangles_uv.min(axis=(0, 1))).astype(int), 0)
    corner = np.minimum(np.floor(triangles_uv.max(axis=(0, 1))).astype(int), [width - 1, height - 1])
    rows = corner[1] - origins[1] + 1
    columns = corner[0] - origins[0] + 1
    face_ids = np.full((rows, columns), -1, dtype=np.int32)
    first_weight = np.zeros((rows, columns), dtype=np.float32)
    second_weight = np.zeros_like(first_weight)
    for face, triangle in enumerate(triangles_uv - origins):
        lo = np.maximum(np.ceil(triangle.min(axis=0)).astype(int), 0)
        hi = np.minimum(np.floor(triangle.max(axis=0)).astype(int), [columns - 1, rows - 1])
        if np.any(hi < lo):
            continue
        p0, p1, p2 = triangle
        d1, d2 = p1 - p0, p2 - p0
        determinant = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(determinant) < 1e-9:
            continue
        xs = np.arange(lo[0], hi[0] + 1)[None, :] - p0[0]
        ys = np.arange(lo[1], hi[1] + 1)[:, None] - p0[1]
        s = (xs * d2[1] - ys * d2[0]) / determinant
        t = (d1[0] * ys - d1[1] * xs) / determinant
        inside = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1 + 1e-6)
        patch = np.s_[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
        face_ids[patch][inside] = face
        first_weight[patch][inside] = s[inside]
        second_weight[patch][inside] = t[inside]

    row, col = np.nonzero(face_ids >= 0)
    s, t = first_weight[row, col], second_weight[row, col]
    vertices = triangles[face_ids[row, col]]
    weights = np.column_stack((1 - s - t, s, t))
    return row + origins[1], col + origins[0], vertices, weights


def _read_texture(donor, semantic):
    material = donor.doc["materials"][0]["pbrMetallicRoughness"]
    slot = "baseColorTexture" if semantic == "Color" else "metallicRoughnessTexture"
    if slot not in material:
        return None
    source = donor.doc["textures"][material[slot]["index"]]["source"]
    image = donor.doc["images"][source]
    return np.asarray(Image.open(BytesIO(donor.view(image["bufferView"]))).convert("RGB"))


def _sample(image, coordinates):
    height, width = image.shape[:2]
    x, y = (coordinates * [width, height] - .5).T
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)
    ix, iy = x.astype(int), y.astype(int)
    nx, ny = np.minimum(ix + 1, width - 1), np.minimum(iy + 1, height - 1)
    dx, dy = (x - ix)[:, None], (y - iy)[:, None]
    top = image[iy, ix] * (1 - dx) + image[iy, nx] * dx
    bottom = image[ny, ix] * (1 - dx) + image[ny, nx] * dx
    return top * (1 - dy) + bottom * dy


class LeftHandAtlas:
    def __init__(self, rig, donor, fit, size):
        data, faces, wrists = ring_data(rig)
        positions, normals, uv = (data[key] for key in ("POSITION", "NORMAL", "TEXCOORD_0"))
        selected = np.zeros(len(positions), dtype=bool)
        selected[fit.vertex_ids] = True
        left_by_face = selected[faces].all(axis=1)
        triangles = faces[left_by_face]
        if not triangles.size:
            raise ValueError("Tripo fit did not select the left hand")
        row, col, vertices, weights = _rasterize(uv, triangles, size)
        points = np.einsum("ni,nij->nj", weights, positions[vertices])
        directions = _normalize(np.einsum("ni,nij->nj", weights, normals[vertices]))
        mapped, confidence = fit.query(points, directions)
        confidence = np.asarray(confidence, dtype=np.float32).reshape(-1)
        mapped = np.asarray(mapped, dtype=np.float32)
        valid = np.isfinite(mapped).all(axis=1) & np.isfinite(confidence)
        valid &= ((mapped >= -.001) & (mapped <= 1.001)).all(axis=1)
        if np.mean(valid) < .70:
            raise ValueError("Too few textured samples match the Tripo left hand")
        row, col, points, mapped, confidence = (
            value[valid] for value in (row, col, points, mapped, confidence))
        wrist = wrists["left"]
        seam = positions[wrist["segments"].ravel()].mean(axis=0)
        distance = (points - seam) @ wrist["direction"]
        # Keep the authored wrist join. Blend the Tripo surface in across the hand.
        alpha = _smoothstep((distance - .0015) / .029) * np.clip(confidence, 0, 1)
        keep = alpha > 1e-4
        self.rows, self.cols, self.coordinates, self.distance, self.alpha = (
            value[keep] for value in (row, col, mapped, distance, alpha))
        expected = .60 * len(row[distance > .022])
        if len(self.rows) < expected:
            raise ValueError("Tripo detail does not cover the main part of the hand")

        self.donor = donor
        self.size = size
        self._prepare_gutter(uv, faces[~left_by_face])

    def _prepare_gutter(self, uv, protected_faces):
        width, height = self.size
        protected = Image.new("L", self.size)
        draw = ImageDraw.Draw(protected)
        for polygon in np.rint(uv[protected_faces] * [width - 1, height - 1]).astype(int):
            draw.polygon([tuple(point) for point in polygon], fill=255)
        guarded = np.asarray(protected.filter(ImageFilter.MaxFilter(5))) > 0
        touched = np.zeros((height, width), dtype=bool)
        touched[self.rows, self.cols] = True
        self.protected = guarded[self.rows, self.cols]
        distance, nearest = distance_transform_edt(~touched, return_indices=True)
        gutter_width = max(2, round(width / 400))
        self.margin = np.nonzero((distance > 0) & (distance <= gutter_width) & ~guarded)
        self.nearest = tuple(axis[self.margin] for axis in nearest)
        self.margin_weight = 1 - .55 * _smoothstep(distance[self.margin] / (gutter_width + 1))

    def _soften_palm_projection(self, field):
        # Nearest surface choices can change over one atlas texel in a thumb
        # fold. Feather the projected color over the palm, excluding fingertips.
        proximal = (self.distance < .134) & ~self.protected
        if not proximal.any():
            return
        row, col, distances = (array[proximal] for array in (self.rows, self.cols, self.distance))
        top, left = row.min(), col.min()
        local_row, local_col = row - top, col - left
        window = np.s_[top:row.max() + 1, left:col.max() + 1]
        pixels = field[window]
        inside = np.zeros(pixels.shape[:2], dtype=np.float32)
        inside[local_row, local_col] = 1
        width = 2.2 * self.size[0] / 2048
        weight = gaussian_filter(inside, width)[local_row, local_col]
        blurred = gaussian_filter(pixels * inside[:, :, None], (width, width, 0))
        blur = blurred[local_row, local_col] / np.maximum(weight[:, None], 1e-4)
        amount = (_smoothstep((distances - .003) / .015)
                  * (1 - _smoothstep((distances - .088) / .046)))
        field[row, col] += .82 * amount[:, None] * (blur - field[row, col])

    def __call__(self, bitmap, semantic):
        if semantic not in ("Color", "Surface"):
            return bitmap
        source = _read_texture(self.donor, semantic)
        if source is None:
            return bitmap
        if bitmap.size != self.size:
            raise ValueError("Tripo reprojection must match the hand atlas size")
        pixels = np.asarray(bitmap.convert("RGB")).copy()
        key = (self.rows, self.cols)
        original = pixels[key].astype(np.float32)
        sample = _sample(source, self.coordinates)
        alpha = np.where(self.protected, 0, self.alpha)
        if semantic == "Color":
            # Match the skin already used on the visible forearm without removing
            # the scan's creases and pigment variation across the fingers.
            wrist = (self.distance > .014) & (self.distance < .040) & (alpha > .28)
            if np.count_nonzero(wrist) > 20:
                base = np.median(original[wrist], axis=0)
                tint = np.median(sample[wrist], axis=0)
                sample += np.clip(base - tint, -45, 45)
            mismatch = sample - original
            cap = 34 + 38 * _smoothstep((self.distance - .064) / .069)
            delta = alpha[:, None] * np.clip(mismatch, -cap[:, None], cap[:, None])
        else:
            # glTF packs roughness in green. Keep the existing occlusion in red,
            # and match the donor's response to the existing dielectric skin.
            visible = alpha > .35
            roughness = sample[:, 1]
            if visible.any():
                center = max(157, np.median(original[visible, 1]))
                roughness = center + .85 * (roughness - np.median(roughness[visible]))
            delta = np.zeros_like(original)
            delta[:, 1] = .67 * alpha * (np.clip(roughness, 116, 229) - original[:, 1])

        field = np.zeros_like(pixels, dtype=np.float32)
        field[key] = delta
        if semantic == "Color":
            self._soften_palm_projection(field)
        field[self.margin] = field[self.nearest] * self.margin_weight[:, None]
        return Image.fromarray(np.rint(np.clip(pixels + field, 0, 255)).astype(np.uint8))


def bake_left_hand(rig, donor, fit, size=(2048, 2048)):
    """Build a material callback using one reusable set of atlas projections."""
    return LeftHandAtlas(rig, donor, fit, size)
