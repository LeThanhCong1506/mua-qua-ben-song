"""Feather the exposed thumb and palm pigment in physical space across their UV border."""

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

from first_person_nails import _nail_plates
from first_person_palm_routes import THUMB_RADIAL_CUT
from roll_first_person_sleeves import streams, unit
from tripo_left_hand_texture import _rasterize, _smoothstep


class ThumbSurface:
    def __init__(self, rig, hands, size):
        data, faces = streams(rig, 0)
        positions, normals = data["POSITION"], data["NORMAL"]
        left_faces = faces[(positions[faces, 0] < 0).all(axis=1)]
        row, col, vertex, bary = _rasterize(data["TEXCOORD_0"], left_faces, size)
        xyz = np.einsum("ij,ijk->ik", bary, positions[vertex])
        normal = unit(np.einsum("ij,ijk->ik", bary, normals[vertex]))
        a, b = np.array(THUMB_RADIAL_CUT[:-1]), np.array(THUMB_RADIAL_CUT[1:])
        t = np.linspace(0., 1., 33)[None, :, None]
        line = ((1.-t)*positions[a, None] + t*positions[b, None]).reshape(-1, 3)
        facing = unit(((1.-t)*normals[a, None] + t*normals[b, None]).reshape(-1, 3))
        radius, station = cKDTree(line).query(xyz)
        alignment = np.sum(normal*facing[station], axis=1)
        scale = size[0]/2048.
        nail = np.zeros(size[::-1], dtype=bool)
        for plate in _nail_plates(rig, size):
            nail[plate.rows, plate.columns] = True
        nail_distance = distance_transform_edt(~nail)[row, col]/scale
        used = np.zeros(size[::-1], dtype=bool)
        used[hands["right"].rows, hands["right"].columns] = True
        free = ~used[row, col]
        # Never mix nearby folded surfaces, the physical wrist join, or nail plates.
        weight = (_smoothstep((.014-radius)/.011) * _smoothstep((alignment-.24)/.54)
                  * _smoothstep((hands["left"].distance-.003)/.007)
                  * _smoothstep((nail_distance-2.)/5.) * free)
        active = weight > 0.
        self.weight = weight[active, None].astype(np.float32)
        select = (radius < .026) & (nail_distance > 2.) & free
        self.read = row[select], col[select]
        # Average into 0.9 mm cells first so unequal UV densities on the two
        # sides cannot bias the reconstructed pigment. Compare only nearby
        # skin with compatible surface orientations.
        _, cells = np.unique(np.rint(xyz[select]/.0009).astype(np.int32), axis=0, return_inverse=True)
        self.cells = cells.ravel()
        self.count = np.bincount(self.cells)
        centers = self._cell_mean(xyz[select])
        directions = unit(self._cell_mean(normal[select]))
        dist, near = cKDTree(centers).query(xyz[active], k=min(96, len(centers)))
        agreement = np.einsum("ijk,ik->ij", directions[near], normal[active])
        influence = np.exp(-.5*(dist/.0039)**2)*_smoothstep((agreement-.32)/.55)
        self.near = near.astype(np.int32)
        self.influence = (influence / np.maximum(influence.sum(axis=1, keepdims=True), 1.e-12)).astype(np.float32)
        guard = max(2, round(8*scale))
        top, bottom = max(0, row.min()-guard), min(size[1], row.max()+guard+1)
        left, right = max(0, col.min()-guard), min(size[0], col.max()+guard+1)
        self.roi = np.s_[top:bottom, left:right]
        self.uv = row[active]-top, col[active]-left
        support = np.zeros((bottom-top, right-left), dtype=bool)
        support[row-top, col-left] = free
        self.support = support.astype(np.float32)
        self.sigma = 1.55*scale
        self.coverage = gaussian_filter(self.support, self.sigma)[self.uv][:, None]
        distance, nearest = distance_transform_edt(~support, return_indices=True)
        margin = (distance > 0.) & (distance <= guard) & (distance_transform_edt(~used[self.roi]) > distance+1.)
        gain = np.zeros(support.shape, dtype=np.float32)
        gain[self.uv] = self.weight[:, 0]
        self.pad = np.nonzero(margin & (gain[tuple(nearest)] > 0.))
        self.padding_source = tuple(axis[self.pad] for axis in nearest)
        self.padding_weight = gain[self.padding_source][:, None]

    def _cell_mean(self, samples):
        return np.column_stack([np.bincount(self.cells, weights=channel)/self.count for channel in samples.T])

    def __call__(self, atlas, semantic):
        output = np.array(atlas)
        channels = output[..., 1:2] if semantic == "Surface" else output
        patch = channels[self.roi]
        values = patch[self.uv].astype(np.float32)
        local = gaussian_filter(patch.astype(np.float32)*self.support[..., None], (self.sigma, self.sigma, 0))
        fine = values - local[self.uv] / np.maximum(self.coverage, 1.e-5)
        if semantic == "Normal":
            # The source atlas encodes a broad slope along this island border.
            # Let the smooth geometric normals carry the thumb's curvature and
            # retain fine normal variation from the skin on its two flanks.
            xy = np.clip(fine[:, :2], -9., 9.)/127.5
            target = np.column_stack((xy, np.sqrt(1.-np.sum(xy*xy, axis=1))))*127.5+127.5
            moved = unit((values+self.weight*(target-values))/127.5-1.)*127.5+127.5
        else:
            mean = self._cell_mean(channels[self.read])
            broad = np.einsum("ij,ijk->ik", self.influence, mean[self.near])
            target = broad + np.clip(fine, -7., 7.)*.68
            moved = values + self.weight*(target-values)
        patch[self.uv] = np.uint8(np.clip(np.rint(moved), 0, 255))
        padding = patch[self.pad].astype(np.float32)
        patch[self.pad] = np.uint8(np.rint(padding+self.padding_weight*(patch[self.padding_source]-padding)))
        return Image.fromarray(output)
