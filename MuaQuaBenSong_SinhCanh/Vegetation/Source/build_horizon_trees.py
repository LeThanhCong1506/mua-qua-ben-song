"""Build distant tree meshes from the working LOD2 surfaces without new material maps.

Simplify solid bark with meshoptimizer. For the thin photographed foliage preserve
its alpha silhouette across several elevations and azimuths, including straight
down. Each selected facet keeps its source UVs, shading normals and vertex tint.
"""

import argparse
from io import BytesIO
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix

from finish_lods import array, pack_command, read_model


BASE = Path(__file__).resolve().parents[3]
ART = BASE / "MuaQuaBenSong_Unity/Assets/MuaQuaBenSong/Art/Vegetation"
FAR = ART / "LOD/Far"
MATERIAL_MAPS = {"palm_pinna": "Palm_Green", "dry_pinna": "Palm_Dry", "banana_blade": "Banana_Colour"}
LEAF_BUDGETS = {
    "banana_blade": 147,
    "bamboo_spray": 225,
    "palm_pinna": 273,
    "dry_pinna": 13,
    "Bần · twigs and broad foliage": 252,
}
WOODY_RATIOS = {"banana_clump": 0.32, "bamboo_clump": 0.26, "coconut_palm": 0.40, "ban_chua": 0.31}
SIZE = 64
ANGLES = [(0, 5), (43, 5), (89, 5), (137, 5), (26, 24), (104, 32), (159, 50), (0, 90)]


def unit(vec):
    return vec / np.linalg.norm(vec)


def read_primitives(path):
    doc, blob, _ = read_model(path)
    result = {}
    for mesh in doc["meshes"]:
        for primitive in mesh["primitives"]:
            name = doc["materials"][primitive["material"]]["name"]
            attrs = {key: array(doc, blob, idx).copy() for key, idx in primitive["attributes"].items()}
            indices = array(doc, blob, primitive["indices"]).reshape(-1, 3).copy()
            result[name] = (attrs, indices)
    return doc, result


def coverage_map(doc, blob, material):
    name = material["name"]
    if name in MATERIAL_MAPS:
        image = Image.open(ART / "Canopy" / (MATERIAL_MAPS[name] + ".png"))
    else:
        tex = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        view = doc["bufferViews"][doc["images"][doc["textures"][tex]["source"]]["bufferView"]]
        start = view.get("byteOffset", 0)
        image = Image.open(BytesIO(blob[start : start + view["byteLength"]]))
    return np.asarray(image.convert("RGBA").getchannel("A"))


def projections(points):
    low, high = points.min(0), points.max(0)
    low[1] = 0
    center = (low + high) * 0.5
    matrices = []
    for azimuth, elevation in ANGLES:
        azimuth, elevation = np.deg2rad([azimuth, elevation])
        eye = np.array(
            [np.cos(elevation) * np.cos(azimuth), np.sin(elevation), np.cos(elevation) * np.sin(azimuth)]
        )
        right = unit(np.cross([0, 1, 0], eye))
        plane = np.array([right, -unit(np.cross(eye, right))]).T
        projected = (points - center) @ plane
        matrices.append(plane * (0.45 * SIZE / abs(projected).max()))
    return center, matrices


def samples(projected, texcoords, alpha):
    low = np.maximum(np.floor(projected.min(0)).astype(int), 0)
    high = np.minimum(np.ceil(projected.max(0)).astype(int), SIZE - 1)
    if np.any(high < low):
        return np.empty(0, dtype=int)
    x0, y0 = low
    x1, y1 = high
    y, x = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    a, b, c = projected
    det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(det) < 1e-8:
        return np.empty(0, dtype=int)
    u = ((b[1] - c[1]) * (x + 0.5 - c[0]) + (c[0] - b[0]) * (y + 0.5 - c[1])) / det
    v = ((c[1] - a[1]) * (x + 0.5 - c[0]) + (a[0] - c[0]) * (y + 0.5 - c[1])) / det
    weights = np.stack([u, v, 1 - u - v], axis=-1)
    uv = weights @ texcoords
    h, w = alpha.shape
    alpha_values = alpha[(uv[..., 1] * h).astype(int) % h, (uv[..., 0] * w).astype(int) % w]
    mask = (weights.min(-1) >= 0) & (alpha_values >= 79)
    return y[mask] * SIZE + x[mask]


def preserve_leaf(attrs, faces, alpha, projection, target, palm):
    center, matrices = projection
    xyz = attrs["POSITION"][faces]
    uv = attrs["TEXCOORD_0"][faces]
    centroids = xyz.mean(1, keepdims=True)
    directions = xyz - centroids
    low = xyz.reshape(-1, 3).min(0)
    high = xyz.reshape(-1, 3).max(0)
    silhouette = np.zeros((len(matrices), SIZE, SIZE), dtype=np.bool_)
    indices, offsets = [], [0]
    variants = [1.0, 1.20, 1.48, 1.85] if palm else [1.0, 1.20, 1.48]
    for scale_index, scale in enumerate(variants):
        expanded = np.clip(centroids + scale * directions, low, high)
        for triangle, texcoords in zip(expanded, uv):
            for j, matrix in enumerate(matrices):
                pixels = samples((triangle - center) @ matrix + SIZE / 2, texcoords, alpha)
                if scale_index == 0:
                    silhouette[j].ravel()[pixels] = True
                indices.extend(j * SIZE * SIZE + pixels)
            offsets.append(len(indices))
    weights = []
    for mask, (_, elevation) in zip(silhouette, ANGLES):
        soft = gaussian_filter(mask.astype(float), 0.85)
        # Keep isolated leaves, interior perforations and the boundary of each
        # frond. Oversized alternatives extending into visible sky cost points.
        view_weight = 3 if palm and elevation == 90 else 1
        weights.append(view_weight * np.where(mask, 1.2 + 0.7 * (1 - soft), -0.66 + soft * 0.65))
    weights = np.ravel(weights)
    footprint = csr_matrix(
        (np.ones(len(indices), np.float32), indices, offsets),
        shape=(len(faces) * len(variants), len(weights)),
    )
    candidates = np.asarray(footprint @ weights).ravel()
    available = np.ones(len(candidates), dtype=bool)
    cost = footprint.transpose().tocsr()
    chosen, scales = [], []
    for _ in range(min(target, len(faces))):
        pick = int(np.argmax(np.where(available, candidates, -np.inf)))
        fi = pick % len(faces)
        chosen.append(fi)
        scales.append(variants[pick // len(faces)])
        available[fi :: len(faces)] = False
        pixels = footprint.indices[footprint.indptr[pick] : footprint.indptr[pick + 1]]
        positive = pixels[weights[pixels] > 0]
        if len(positive):
            attenuation = 0.87 * weights[positive]
            candidates -= np.asarray(cost[positive].T @ attenuation).ravel()
            weights[positive] -= attenuation
    chosen = np.array(chosen)
    use = faces[chosen].ravel()
    selected = {name: values[use] for name, values in attrs.items()}
    # Individual palm leaflets are narrower than a sample at this range. Keep
    # their aggregate plan-view opacity when fewer of them span each frond.
    width = np.array([1.15, 1.0, 1.15]) if palm else 1.0
    selected["POSITION"] = np.clip(
        centroids[chosen] + np.array(scales)[:, None, None] * directions[chosen] * width, low, high
    ).reshape(-1, 3)
    return selected, np.arange(len(use), dtype=np.uint16).reshape(-1, 3)


def save(doc, surfaces, path):
    data = bytearray()
    doc["bufferViews"], doc["accessors"] = [], []

    def store(values, elements, index=False):
        values = np.asarray(values, dtype="<u2" if index else "<f4").reshape(-1, elements)
        while len(data) % 4:
            data.append(0)
        start = len(data)
        data.extend(values.tobytes())
        view = len(doc["bufferViews"])
        doc["bufferViews"].append(
            {
                "buffer": 0,
                "byteOffset": start,
                "byteLength": len(data) - start,
                "target": 34963 if index else 34962,
            }
        )
        record = {
            "bufferView": view,
            "componentType": 5123 if index else 5126,
            "count": len(values),
            "type": {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}[elements],
        }
        record.update(min=values.min(0).tolist(), max=values.max(0).tolist())
        doc["accessors"].append(record)
        return len(doc["accessors"]) - 1

    for mesh in doc["meshes"]:
        for pr in mesh["primitives"]:
            attrs, indices = surfaces[doc["materials"][pr["material"]]["name"]]
            pr["attributes"] = {k: store(v, v.shape[1]) for k, v in attrs.items()}
            pr["indices"] = store(indices, 1, True)
    while len(data) % 4:
        data.append(0)
    doc["buffers"] = [{"byteLength": len(data)}]
    header = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode()
    header += b" " * (-len(header) % 4)
    raw = struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(data), len(header), b"JSON") + header
    path.write_bytes(raw + struct.pack("<I4s", len(data), b"BIN\0") + data)


def build(species, output, executable):
    if species == 'ban_chua':
        from build_ban_chua import build_distance
        build_distance(3, output)
        return
    source = FAR / (species + "_LOD2.glb")
    src, parts = read_primitives(source)
    full, blob, _ = read_model(ART / (species + ".glb"))
    with tempfile.TemporaryDirectory() as tmp:
        coarse = Path(tmp) / (species + ".glb")
        subprocess.run(
            [
                *pack_command(executable),
                "-i",
                str(source),
                "-o",
                str(coarse),
                "-si",
                str(WOODY_RATIOS[species]),
                "-sa",
                "-sp",
                "-se",
                "0.40",
                "-kv",
                "-noq",
                "-kn",
                "-km",
                "-ke",
            ],
            check=True,
        )
        _, simplified = read_primitives(coarse)
    projection = projections(np.vstack([a["POSITION"] for a, f in parts.values()]))
    materials = {mat["name"]: mat for mat in full["materials"]}
    for name, (attributes, indices) in parts.items():
        if name not in LEAF_BUDGETS:
            continue
        if name == "banana_blade":
            # Match the fourth-distance mesh to Canopy/Banana_LOD2.asset.
            attributes["TEXCOORD_0"][:, 0] = np.clip(attributes["TEXCOORD_0"][:, 0], 0.002, 0.998) * 0.25
        alpha = coverage_map(full, blob, materials[name])
        simplified[name] = preserve_leaf(
            attributes, indices, alpha, projection, LEAF_BUDGETS[name], species == "coconut_palm"
        )
    save(src, simplified, output)
    print(species, sum(len(f) for a, f in simplified.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FAR)
    parser.add_argument("--gltfpack")
    parser.add_argument("--species", nargs="+", choices=WOODY_RATIOS, default=list(WOODY_RATIOS))
    args = parser.parse_args()
    for species in args.species:
        build(species, args.output / (species + "_LOD3.glb"), args.gltfpack)
