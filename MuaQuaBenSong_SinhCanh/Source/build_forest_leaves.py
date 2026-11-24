"""Author three low-growing floodplain plants, two mesh LODs, and one PBR atlas."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates, distance_transform_edt

from scene_glb import Scene


ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "MuaQuaBenSong_Unity/Assets/MuaQuaBenSong/Art/Vegetation"
N = 512
yy, xx = np.mgrid[:N, :N]
X, T = 2 * (xx + 0.5) / N - 1, 1 - (yy + 0.5) / N


def smooth(x):
    v = np.clip(x, 0, 1)
    return v * v * (3 - 2 * v)


def scan_detail():
    image = np.asarray(
        Image.open(ROOT / "MuaQuaBenSong_SinhCanh/References/banana_blade.png").convert("RGBA")
    )
    mask = image[:, :, 3] > 220
    luma = image[:, :, :3] @ np.array([0.22, 0.68, 0.10])
    rows = np.flatnonzero(mask.sum(axis=1) > image.shape[1] * 0.30)
    y = rows[0] + (1 - T) * 0.79 * (rows[-1] - rows[0])
    row = y.astype(int)
    left = mask.argmax(axis=1)[row]
    right = image.shape[1] - 1 - mask[:, ::-1].argmax(axis=1)[row]
    x = left + (0.52 + 0.39 * X) * (right - left)
    value = map_coordinates(luma, [y, x], order=1, mode="nearest")
    return np.clip(value / np.maximum(gaussian_filter(value, 15), 1) - 1, -0.52, 0.52)


def cubic(a, b, c, d, n=35):
    t = np.linspace(0, 1, n)[:, None]
    return (
        (1 - t) ** 3 * np.array(a)
        + 3 * t * (1 - t) ** 2 * np.array(b)
        + 3 * t * t * (1 - t) * np.array(c)
        + t**3 * np.array(d)
    )


def pixels(curve):
    return [((x + 1) * 0.5 * (N - 1), (1 - y) * (N - 1)) for x, y in curve]


def leaf_cell(kind, grain):
    veins = Image.new("L", (N, N))
    pen = ImageDraw.Draw(veins)
    pigment = np.ones_like(T)
    if kind == 0:
        # Pinnate frond. Each asymmetric pinna has its own midrib, narrowing
        # attachment, alternating position and crenate edge.
        axis = 0.026 * np.sin(T * 5.3)
        width = 0.015 * (1 - T) + 0.0035
        mask = (np.abs(X - axis) < width) & (T > 0.016) & (T < 0.982)
        relief = 0.5 * mask
        pigment[mask] = 1.23
        for side in [-1, 1]:
            for j, h in enumerate(np.linspace(0.13, 0.93, 16)):
                h += 0.009 * side + 0.003 * np.sin(j * 2)
                length = (0.10 + 0.81 * np.sin(np.pi * (0.12 + 0.79 * (h - 0.13) / 0.80)) ** 0.85) * (
                    1 - 0.68 * (h - 0.13)
                )
                length *= 1 + 0.045 * np.sin(j * 3.23 + side)
                u = (X - 0.026 * np.sin(h * 5.3)) * side / length
                cu = np.clip(u, 0, 1)
                rise = 0.025 + 0.095 * (1 - 0.58 * h)
                dy = T - (h + rise * (0.37 * cu + 0.63 * cu**1.7))
                radius = (0.023 + 0.009 * (1 - h)) * np.sin(np.pi * cu) ** 0.61 * (1 - 0.23 * cu)
                radius *= 1 + 0.11 * np.sin(cu * 61 + j + side)
                inside = (u >= 0) & (u <= 1) & (np.abs(dy) < radius)
                rib = np.exp(-((dy / 0.0023) ** 2))
                relief[inside] = (0.16 + 0.5 * rib + 0.11 * np.cos((cu - abs(dy) * 3) * 76))[inside]
                pigment[inside] = (
                    1
                    + 0.15 * rib
                    + 0.12 * np.sin(8 * cu + j * 1.12 + side)
                    + 0.08 * dy / np.maximum(radius, 0.0004)
                )[inside]
                mask |= inside
        color = [72, 103, 45]
    elif kind == 1:
        # Shield-shaped peltate blade with two basal lobes and an off-centre
        # petiole attachment. The lateral veins arch away from the attachment.
        edges = [
            ((0.025, 0.98), (0.12, 0.83), (0.56, 0.79), (0.79, 0.57)),
            ((0.79, 0.57), (0.94, 0.40), (0.77, 0.12), (0.48, 0.060)),
            ((0.48, 0.060), (0.27, -0.009), (0.17, 0.19), (0, 0.243)),
            ((0, 0.243), (-0.19, 0.16), (-0.29, -0.008), (-0.57, 0.074)),
            ((-0.57, 0.074), (-0.87, 0.17), (-0.92, 0.46), (-0.73, 0.61)),
            ((-0.73, 0.61), (-0.50, 0.78), (-0.14, 0.81), (0.025, 0.98)),
        ]
        silhouette = Image.new("L", (N, N))
        ImageDraw.Draw(silhouette).polygon(pixels(np.vstack([cubic(*e) for e in edges])), fill=255)
        mask = np.asarray(silhouette) > 0

        def rib(points, width, shade):
            pen.line(pixels(cubic(*points)), fill=shade, width=width)

        rib([(0, 0.32), (-0.06, 0.54), (-0.02, 0.75), (0.025, 0.965)], 5, 232)
        for side in [-1, 1]:
            for j, (z, xend, yend) in enumerate(
                [
                    (0.32, 0.54, 0.078),
                    (0.33, 0.79, 0.20),
                    (0.34, 0.86, 0.40),
                    (0.36, 0.77, 0.59),
                    (0.46, 0.59, 0.72),
                    (0.56, 0.42, 0.79),
                    (0.66, 0.23, 0.84),
                ]
            ):
                end = (side * xend, yend)
                start = (-0.025 * (z - 0.32) / 0.34, z)
                controls = (start, (side * 0.24, z + 0.07), (side * xend * 0.83, yend + 0.018), end)
                line = cubic(*controls)
                rib(controls, max(2, 4 - j // 3), 203 - j * 9)
                for k in range(3, 9):
                    a = line[k * 3]
                    end2 = a + np.array([side * (0.13 - 0.009 * k), 0.055 + 0.002 * k])
                    pen.line(pixels([a, (a + end2) * 0.5 + [0, 0.008], end2]), fill=72, width=1)
        painted = gaussian_filter(np.asarray(veins) / 255, 0.8)
        relief = 0.22 + painted * 0.59
        pigment += painted * 0.39 - 0.065 * np.sin(X * 8 - T * 7) ** 2
        color = [57, 96, 55]
    else:
        # A flexible strap blade with a wavy margin and one pronounced midrib.
        axis = 0.08 * np.sin(T * 5.9)
        radial = X - axis
        width = (0.14 + 0.63 * np.sin(np.pi * np.clip(T, 0, 1)) ** 0.68) * (1 - 0.21 * T)
        width *= 0.96 + 0.033 * np.sin(35 * T) + 0.02 * np.sin(73 * T + 1.1)
        width *= smooth((1 - T) / 0.11) + 0.006
        mask = (abs(radial) < width) & (T > 0.025) & (T < 0.978)
        rib = np.exp(-((radial / 0.043) ** 2))
        fine = 0.5 + 0.5 * np.cos(87 * T - 2.6 * np.abs(radial))
        pigment += 0.32 * rib + 0.08 * fine - 0.11 * (radial < -0.046)
        relief = 0.22 + 0.48 * rib + 0.075 * fine
        color = [79, 108, 48]
    pigment += 0.51 * grain
    distance = distance_transform_edt(mask)
    edge = np.clip(1 - distance / 3, 0, 1)
    albedo = np.clip(np.array(color) * pigment[:, :, None] + edge[:, :, None] * [11.0, 4.0, -1.0], 0, 255)
    # Dilated edge colours keep the mip chain free of gray fringes.
    nearest = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    albedo = albedo[nearest[0], nearest[1]]
    alpha = np.uint8(255 * mask)
    height = (relief + grain * 0.20)[nearest[0], nearest[1]]
    dv, du = np.gradient(gaussian_filter(height, 0.73))
    normal = np.dstack((-du * 4.2, dv * 4.2, np.ones_like(T)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    return Image.fromarray(np.dstack((albedo.astype("uint8"), alpha))), Image.fromarray(
        np.uint8((0.5 + 0.5 * normal) * 255)
    )


def atlas():
    scan = scan_detail()
    color = Image.new("RGBA", (2 * N, 2 * N), (109, 124, 56, 255))
    normal = Image.new("RGB", color.size, (128, 128, 255))
    for kind in range(3):
        a, n = leaf_cell(kind, scan)
        point = (kind % 2 * N, kind // 2 * N)
        color.paste(a, point)
        normal.paste(n, point)
    return color, normal


def uv(cell, s, v):
    inset = 2 / N
    return [
        (cell % 2 + inset + (1 - 2 * inset) * (s + 1) * 0.5) / 2,
        (cell // 2 + inset + (1 - 2 * inset) * (1 - v)) / 2,
    ]


class Plant:
    def __init__(self):
        self.p, self.uv, self.f = [], [], []

    def grid(self, rows, coords):
        start = len(self.p)
        count = len(rows[0])
        self.p.extend(np.vstack(rows))
        self.uv.extend(np.vstack(coords))
        for j in range(len(rows) - 1):
            for k in range(count - 1):
                i = start + j * count + k
                self.f.extend([(i, i + 1, i + count), (i + 1, i + count + 1, i + count)])

    def stem(self, start, end, radius):
        tangent = end - start
        tangent = tangent / np.linalg.norm(tangent)
        a = np.cross(tangent, [1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(tangent, a)
        ring = np.array([np.cos(v) * a + np.sin(v) * b for v in np.linspace(0, 2 * np.pi, 5)])
        self.grid(
            [start + radius * ring, end + 0.61 * radius * ring], [[uv(3, 0, 0.2)] * 5, [uv(3, 0, 0.8)] * 5]
        )

    def save(self, scene, name, mat):
        p = np.array(self.p)
        f = np.array(self.f)
        normal = np.zeros_like(p)
        face = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        for i in range(3):
            np.add.at(normal, f[:, i], face)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        scene.geometry(
            name, p, normal, f, mat, self.uv, source="Authored floodplain understory, local leaf scan"
        )


def build(kind, far):
    plant = Plant()
    rng = np.random.default_rng([3043, 9121, 7362][kind])
    count = [9, 6, 12][kind]
    for j in range(count):
        angle = j * 2.39996 + rng.uniform(-0.19, 0.19)
        f = np.array([np.cos(angle), 0, np.sin(angle)])
        side = np.array([-f[2], 0, f[0]])
        up = np.array([0.0, 1, 0])
        length = rng.uniform(0.70, 1.09)
        whorl = j / count
        rise = length * (0.40 + 0.32 * whorl)
        run = length * (0.62 - 0.31 * whorl)
        twist = rng.uniform(-0.31, 0.31)
        root = f * rng.uniform(0.015, 0.057) - up * 0.012
        if far and j % 4 == 3:
            continue
        rows = []
        coords = []
        sections = ([4, 6, 4] if far else [9, 12, 9])[kind]
        sides = 3 if (far or kind != 1) else 5
        if kind == 1:
            joint = root + f * (0.20 + 0.19 * (1 - whorl)) * length + up * rise
            plant.stem(root, joint, 0.0084 * length)
        for t in np.linspace(0, 1, sections):
            if kind == 1:
                # The attachment is under the blade at t=.32. The two lobes
                # curl down behind it; the tip projects forward and down.
                center = (
                    joint
                    + f * (t - 0.32) * length * 0.46
                    + up * (0.09 * np.sin(t * np.pi) - 0.17 * (t - 0.32) - 0.076)
                )
                breadth = 0.225 * length
                roll = 0.10 * np.sin(t * 4 + j) * length
            else:
                center = root + f * (run * t**1.36) + up * rise * (1.55 * t - 0.99 * t**2)
                center += side * (0.11 * twist * np.sin(np.pi * t) + 0.10 * twist * t * t)
                breadth = (0.135 if kind == 0 else 0.080) * length
                roll = 0.25 * np.sin(4 * t + j * 0.8) * t
            row = []
            tex = []
            for s in np.linspace(-1, 1, sides):
                # Tighten the card around its alpha silhouette, retaining a few
                # mip texels outside every leaflet at both mesh detail levels.
                if kind == 0:
                    edge = min(1.0, 0.21 + 1.4 * np.sin(np.pi * (0.09 + 0.87 * t)) * (1 - 0.45 * t))
                    if t < 0.13:
                        edge = 0.19 + t * 6.1
                elif kind == 2:
                    edge = min(1.0, 0.37 + 0.58 * np.sin(np.pi * t) ** 0.65)
                else:
                    edge = 1.0
                lateral = s * edge
                p = center + side * (lateral * breadth) + up * (lateral * breadth * roll)
                fold = (-0.049 if kind == 1 else 0.020) * abs(lateral) * np.sin(np.pi * t)
                p = p + up * fold + f * (0.02 * lateral**2 * np.sin(t * np.pi))
                row.append(p)
                tex.append(uv(kind, lateral, t))
            rows.append(row)
            coords.append(tex)
        plant.grid(rows, coords)
    return plant


def png(im):
    data = BytesIO()
    im.save(data, "PNG", optimize=True)
    return data.getvalue()


def main():
    color, normal = atlas()
    scene = Scene()
    albedo = scene.texture("Leaf surface and cutout", png(color), "image/png")
    nrm = scene.texture("Leaf veins", png(normal), "image/png")
    mat = scene.insert(
        "materials",
        {
            "name": "Riverbank understory atlas",
            "alphaMode": "MASK",
            "alphaCutoff": 0.34,
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": albedo},
                "roughnessFactor": 0.69,
                "metallicFactor": 0,
            },
            "normalTexture": {"index": nrm, "scale": 0.78},
        },
    )
    for kind, name in enumerate(["Fern", "Aroid", "Strap"]):
        for far in [False, True]:
            build(kind, far).save(scene, name + ("_Far" if far else "_Near"), mat)
    scene.save(ART / "ForestLeafForms.glb")


if __name__ == "__main__":
    main()
