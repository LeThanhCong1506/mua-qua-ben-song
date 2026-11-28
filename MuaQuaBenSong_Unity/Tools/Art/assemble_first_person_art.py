"""Combine two licensed, user-provided game-art GLBs.

Run from any directory with Python, numpy, scipy and Pillow. Positional
arguments are the BURNER rig, user-selected exterior, and output GLB. The
Woliński source is optimized with gltfpack (PATH or --gltfpack path/to/cli.js).
Pass --left-hand with the original Tripo left hand GLB to fit its shape
and skin texture to the animated left hand.
"""

import argparse
import copy
from functools import lru_cache
import io
import json
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from first_person_cloth import detail_cloth
from first_person_dorsal_detail import dorsal_skin_detail
from first_person_exterior import SOURCE_ID, attach_optimized_parts, merge_group, optimized_parts
from first_person_hand_shape import assembled_stream, reshape_hands
from first_person_left_skin import refine_left_skin
from first_person_nails import prepare_nail_finish
from first_person_palm_detail import accent_left_palm_folds
from first_person_skin import hand_surface_samples, stock_skin_atlas
from first_person_thumb_web import match_index_normals, match_thumb_web, thumb_web_samples, wrist_cut_samples
from first_person_thumb_surface import ThumbSurface
import first_person_wrist_detail
from roll_first_person_sleeves import forearm_wrist_rings, roll_sleeves

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "MuaQuaBenSong_SinhCanh/Source"))
from scene_glb import Scene, matrix_of


class Source:
    def __init__(self, path):
        with path.open("rb") as file:
            magic, version, _, size, tag = struct.unpack("<4sIII4s", file.read(20))
            if (magic, version, tag) != (b"glTF", 2, b"JSON"):
                raise ValueError(f"Expected a binary glTF 2 file: {path}")
            self.doc = json.loads(file.read(size))
            size, tag = struct.unpack("<I4s", file.read(8))
            if tag != b"BIN\0":
                raise ValueError("Embedded glTF buffer required")
            self.data = file.read(size)

    def view(self, index):
        view = self.doc["bufferViews"][index]
        start = view.get("byteOffset", 0)
        return self.data[start:start + view["byteLength"]]

    def values(self, index):
        accessor = self.doc["accessors"][index]
        view = self.doc["bufferViews"][accessor["bufferView"]]
        dtype = np.dtype({5126: "<f4", 5123: "<u2", 5125: "<u4"}[accessor["componentType"]])
        width = {"VEC3": 3, "VEC4": 4, "VEC2": 2, "SCALAR": 1}[accessor["type"]]
        return np.ndarray(
            (accessor["count"], width), dtype=dtype, buffer=self.data,
            offset=view.get("byteOffset", 0) + accessor.get("byteOffset", 0),
            strides=(view.get("byteStride", dtype.itemsize * width), dtype.itemsize),
        )


def load_rig(rig, out):
    src = rig.doc
    doc = out.d
    for key in ("nodes", "scenes", "scene", "skins", "animations", "samplers"):
        doc[key] = copy.deepcopy(src[key])
    doc["meshes"] = copy.deepcopy(src["meshes"][:2])
    for node in doc["nodes"]:
        if node.get("mesh", 0) >= len(doc["meshes"]):
            del node["mesh"]
            node.pop("skin", None)

    views = {}
    accessors = {}

    def copy_accessor(index):
        if index in accessors:
            return accessors[index]
        item = dict(src["accessors"][index])
        old_view = item["bufferView"]
        if old_view not in views:
            source_view = src["bufferViews"][old_view]
            views[old_view] = out.view(rig.view(old_view), source_view.get("target"))
            if "byteStride" in source_view:
                doc["bufferViews"][views[old_view]]["byteStride"] = source_view["byteStride"]
        item["bufferView"] = views[old_view]
        accessors[index] = out.insert("accessors", item)
        return accessors[index]

    for mesh in doc["meshes"]:
        for primitive in mesh["primitives"]:
            attrs = primitive["attributes"]
            attrs.pop("TEXCOORD_1", None)
            primitive["attributes"] = {k: copy_accessor(v) for k, v in attrs.items()}
            primitive["indices"] = copy_accessor(primitive["indices"])
    for skin in doc["skins"]:
        skin["inverseBindMatrices"] = copy_accessor(skin["inverseBindMatrices"])
    for clip in doc["animations"]:
        for sampler in clip["samplers"]:
            for attr in ("input", "output"):
                sampler[attr] = copy_accessor(sampler[attr])


def replace_left_hand_geometry(rig, out, fit):
    source = rig.doc["meshes"][0]["primitives"][0]
    attributes = out.d["meshes"][0]["primitives"][0]["attributes"]
    original = rig.values(source["attributes"]["POSITION"])
    ids = fit.vertex_ids
    if np.any(original[ids, 0] >= 0):
        raise ValueError("A Tripo left fit selected a vertex from the right hand.")

    fields = (("POSITION", fit.positions), ("NORMAL", fit.normals), ("TANGENT", fit.tangents))
    for name, values in fields:
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite {name} in the Tripo left fit.")
        accessor = out.d["accessors"][attributes[name]]
        view = out.d["bufferViews"][accessor["bufferView"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        stream = np.ndarray((accessor["count"], values.shape[1]), dtype="<f4", buffer=out.binary, offset=start)
        stream[ids] = values
        if name == "POSITION":
            accessor["min"], accessor["max"] = stream.min(axis=0).tolist(), stream.max(axis=0).tolist()


def olive_sleeve(source, index):
    material = source.doc["materials"][index]["pbrMetallicRoughness"]
    texture = source.doc["textures"][material["baseColorTexture"]["index"]]
    image_view = source.doc["images"][texture["source"]]["bufferView"]
    image = Image.open(io.BytesIO(source.view(image_view))).convert("RGB")
    image = image.resize((2048, 2048), Image.Resampling.LANCZOS)
    mask = Image.new("L", image.size)
    draw = ImageDraw.Draw(mask)
    for mesh in source.doc["meshes"]:
        for prim in mesh["primitives"]:
            if prim.get("material") != index:
                continue
            uv = source.values(prim["attributes"]["TEXCOORD_0"])
            triangles = source.values(prim["indices"]).reshape(-1, 3)
            for face in np.rint(uv[triangles] * 2047).astype(int):
                draw.polygon([tuple(corner) for corner in face], fill=255)
    # Fill the seam gutters so bilinear filtering cannot leak the old hue.
    mask = mask.filter(ImageFilter.MaxFilter(13)).filter(ImageFilter.GaussianBlur(1.5))
    keys = [0, 12, 30, 50, 75, 100, 150, 200, 255]
    palette = np.array([[0, 0, 0], [12, 13, 9], [33, 36, 26], [55, 61, 41], [84, 91, 65],
                        [109, 115, 86], [157, 162, 135], [207, 210, 184], [251, 252, 233]])
    gray = image.convert("L")
    channels = []
    for swatches in palette.T:
        lut = np.interp(np.arange(256), keys, swatches).round().astype(int)
        channels.append(gray.point(lut.tolist()))
    image.paste(Image.merge("RGB", channels), mask=mask)
    return image


def copy_material(out, source, index, name, color=None, detail=None, packed_occlusion=None):
    material = copy.deepcopy(source.doc["materials"][index])
    material["name"] = name
    slots = [
        (material["pbrMetallicRoughness"], "baseColorTexture", "Color"),
        (material["pbrMetallicRoughness"], "metallicRoughnessTexture", "Surface"),
        (material, "normalTexture", "Normal"),
    ]
    for owner, key, semantic in slots:
        texture = source.doc["textures"][owner[key]["index"]]
        image = source.doc["images"][texture["source"]]
        if color is not None and semantic == "Color":
            bitmap = color
        else:
            bitmap = Image.open(io.BytesIO(source.view(image["bufferView"]))).convert("RGB")
            bitmap.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        if detail is not None:
            bitmap = detail(bitmap, semantic)
        encoded = io.BytesIO()
        # Preserve low-contrast skin pigmentation and fine photographed yarns.
        if semantic == "Normal" or detail is not None:
            bitmap.save(encoded, "PNG", compress_level=5)
            mime = "image/png"
        else:
            bitmap.save(encoded, "JPEG", quality=94, subsampling=0)
            mime = "image/jpeg"
        owner[key]["index"] = out.texture(f"{name}_{semantic}", encoded.getvalue(), mime)
        if semantic == "Surface" and packed_occlusion is not None:
            material["occlusionTexture"] = {"index": owner[key]["index"], "strength": packed_occlusion}
    return out.insert("materials", material)


def attach_exterior(out, exterior, material_index):
    doc = out.d
    source = exterior.doc
    # Fixed artist-space placement matched against the source silhouette.
    basis = np.array([[0., 0., -1.], [1., 0., 0.], [0., -1., 0.]])
    mount = np.eye(4)
    mount[:3, :3] = 0.46 * basis
    mount[:3, 3] = np.array([0., -0.035, -0.026]) - mount[:3, :3] @ [4.39, 0.224, 0.38]
    socket = next(n for n in doc["nodes"] if n.get("name") == "Bone_043")
    accessory = next(n for n in doc["nodes"] if n.get("name") == "carg_044")
    alternate = next(n for n in doc["nodes"] if n.get("name") == "carg2_048")
    socket_to_accessory = np.linalg.inv(matrix_of(accessory))
    shell, movable = [], []
    stack = [(i, mount) for i in source["scenes"][source["scene"]]["nodes"]]
    while stack:
        index, parent = stack.pop()
        node = source["nodes"][index]
        world = parent @ matrix_of(node)
        stack.extend((child, world) for child in node.get("children", []))
        if "mesh" not in node:
            continue
        mesh = source["meshes"][node["mesh"]]
        if mesh["name"].startswith("bm_magazine"):
            movable.append((mesh, socket_to_accessory @ world))
        else:
            shell.append((mesh, world))
    shell_id = merge_group(out, exterior, material_index, "LokeigExterior", shell)
    moving_id = merge_group(out, exterior, material_index, "LokeigAccessory", movable)
    socket["children"].append(out.insert("nodes", {"name": "LokeigExterior", "mesh": shell_id}))
    socket["children"].append(out.insert("nodes", {"name": "FlashAnchor", "translation": [0, .539, -.0283]}))
    # The donor has two identical skinned instances with identical bind-local
    # geometry. Their original animated bones handle visibility and placement.
    for parent, name in ((accessory, "LokeigAccessory"), (alternate, "LokeigAccessoryAlternate")):
        parent.setdefault("children", []).append(out.insert("nodes", {"name": name, "mesh": moving_id}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("rig", "exterior", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--left-hand", type=Path, help="Original Tripo Studio GLB of the left hand.")
    parser.add_argument("--gltfpack", type=Path, help="gltfpack executable or npm cli.js for the Woliński asset.")
    args = parser.parse_args()
    rig, exterior = Source(args.rig), Source(args.exterior)
    wolinski = exterior.doc["asset"].get("extras", {}).get("source", "").rstrip("/").endswith(SOURCE_ID)
    if rig.doc["meshes"][1]["name"] != "Ch08_Hoodie_Ch08_body1_0" or not (wolinski or len(exterior.doc["meshes"]) == 65):
        raise ValueError("Unexpected source models for this art assembly")
    pieces = optimized_parts(exterior, args.gltfpack) if wolinski else None
    out = Scene()
    load_rig(rig, out)
    roll_sleeves(rig, out)
    wrists = forearm_wrist_rings(rig)
    left_atlas = None
    forearm = None
    if args.left_hand:
        from first_person_skin import prepare_tripo_forearm
        from tripo_left_hand_fit import fit_left_hand
        from tripo_left_hand_texture import bake_left_hand

        donor = Source(args.left_hand)
        fit = fit_left_hand(rig, donor)
        replace_left_hand_geometry(rig, out, fit)
        left_atlas = bake_left_hand(rig, donor, fit)
        forearm = prepare_tripo_forearm(donor)

    reshape_hands(rig, out)

    @lru_cache(maxsize=1)
    def samples_for(size):
        return hand_surface_samples(rig, size)

    @lru_cache(maxsize=1)
    def nails_for(size):
        return prepare_nail_finish(rig, size)

    @lru_cache(maxsize=1)
    def left_skin_cuts_for(size):
        attrs = out.d["meshes"][0]["primitives"][0]["attributes"]
        basis = tuple(assembled_stream(out, attrs[key]) for key in ("NORMAL", "TANGENT"))
        hands = samples_for(size)
        return (thumb_web_samples(rig, hands, size, fitted_basis=basis),
                *wrist_cut_samples(rig, hands, size, basis))

    @lru_cache(maxsize=1)
    def thumb_surface_for(size):
        return ThumbSurface(rig, samples_for(size), size)

    def skin_atlas(bitmap, semantic):
        samples = samples_for(bitmap.size)
        native = bitmap
        # Match the wrists to the projected skin color and preserve the
        # original roughness calibration underneath the donor surface detail.
        if semantic == "Color" and left_atlas is not None:
            bitmap = left_atlas(bitmap, semantic)
        atlas = stock_skin_atlas(bitmap, semantic, wrists, forearm, wrist_samples=samples)
        if semantic == "Surface" and left_atlas is not None:
            atlas = left_atlas(atlas, semantic)
        atlas = dorsal_skin_detail(atlas, samples, semantic)
        atlas = first_person_wrist_detail.dorsal_hand_hairs(atlas, samples, semantic)
        if semantic in ("Color", "Surface"):
            atlas = nails_for(atlas.size)(atlas, semantic)
        if left_atlas is not None:
            atlas = refine_left_skin(atlas, native, samples, semantic)
            for cut, frames, index_start in left_skin_cuts_for(atlas.size):
                if semantic == "Normal":
                    atlas = match_index_normals(atlas, cut, frames, index_start)
                else:
                    atlas = match_thumb_web(atlas, cut, semantic)
            atlas = accent_left_palm_folds(atlas, semantic, samples["left"])
            atlas = thumb_surface_for(atlas.size)(atlas, semantic)
        return atlas

    copy_material(out, rig, 0, "BurnerSkin", detail=skin_atlas)
    copy_material(out, rig, 1, "BurnerOliveSleeve", color=olive_sleeve(rig, 1), detail=detail_cloth,
                  packed_occlusion=.90)
    if wolinski:
        material = copy_material(out, exterior, 0, "WolinskiSurface", packed_occlusion=1.0)
        attach_optimized_parts(out, pieces, material)
    else:
        material = copy_material(out, exterior, 0, "LokeigSurface")
        attach_exterior(out, exterior, material)
    out.d["asset"] = copy.deepcopy(rig.doc["asset"])
    out.d["asset"]["extras"] = {"credits": [
        rig.doc["asset"].get("extras", {}), exterior.doc["asset"].get("extras", {})],
        "changes": "Raised rolled olive cuffs with photographed Stretch Poplin cotton (colormass and Rico Cilliers, Poly Haven CC0), tapered wrists, smaller hands, sun-bronzed forearms and hand backs, fine hair, dorsal skin grain and knuckle folds, palmar creases, natural rose-beige nails, calibrated skin roughness and replaced visual exterior."}
    if args.left_hand:
        credits = out.d["asset"]["extras"]
        credits["credits"].append({"title": args.left_hand.name, "source": "User-selected Tripo Studio left hand"})
        credits["changes"] += " Tripo left hand fitted to the original animated mesh."
    extensions = sorted({key for material in out.d["materials"] for key in material.get("extensions", {})})
    if extensions:
        out.d["extensionsUsed"] = extensions
    out.save(args.output)


if __name__ == "__main__":
    main()
