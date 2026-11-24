"""Append a static GLB to another GLB, keeping their original binary resources intact."""
import argparse
import json
import math
import struct
from pathlib import Path


def read_glb(path):
    with Path(path).open("rb") as source:
        magic, version, total, size, label = struct.unpack("<4sIII4s", source.read(20))
        if (magic, version, label) != (b"glTF", 2, b"JSON") or total != Path(path).stat().st_size:
            raise ValueError(f"Invalid GLB header: {path}")
        document = json.loads(source.read(size))
        length, tag = struct.unpack("<I4s", source.read(8))
        blob = source.read(length)
        if tag != b"BIN\0" or len(blob) != length or len(document["buffers"]) != 1:
            raise ValueError(f"Expected a single embedded binary buffer: {path}")
        return document, blob


def write_glb(path, document, binary):
    binary += b"\0" * (-len(binary) % 4)
    document["buffers"] = [{"byteLength": len(binary)}]
    js = json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf8")
    js += b" " * (-len(js) % 4)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(js) + len(binary), len(js), b"JSON"))
        handle.write(js)
        handle.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        handle.write(binary)
    tmp.replace(path)


def merge(base, house, output, translation, scale, yaw, name="Nha_la_Tripo_Studio", provenance=None):
    out, first = read_glb(base)
    src, second = read_glb(house)
    arrays = ["accessors", "bufferViews", "images", "samplers", "textures", "materials", "meshes", "nodes"]
    offsets = {key: len(out.get(key, [])) for key in arrays}
    if src.get("skins") or src.get("animations") or src.get("cameras"):
        raise ValueError("The appended model must be static and camera-free.")
    required = set(src.get("extensionsRequired", []))
    if required - {"KHR_materials_volume", "KHR_texture_transform", "KHR_texture_basisu", "EXT_texture_webp"}:
        raise ValueError(f"Unsupported required extension: {required}")
    first += b"\0" * (-len(first) % 4)
    for view in src["bufferViews"]:
        if view.get("extensions", {}).get("EXT_meshopt_compression"):
            raise ValueError("An appended EXT_meshopt_compression buffer requires recomposition.")
        view["byteOffset"] = view.get("byteOffset", 0) + len(first)
    for accessor in src["accessors"]:
        if "bufferView" in accessor:
            accessor["bufferView"] += offsets["bufferViews"]
        for ref in accessor.get("sparse", {}).values():
            if isinstance(ref, dict) and "bufferView" in ref:
                ref["bufferView"] += offsets["bufferViews"]
    for image in src.get("images", []):
        if "bufferView" in image:
            image["bufferView"] += offsets["bufferViews"]
        elif not image.get("uri", "").startswith("data:"):
            raise ValueError("An appended image is external.")
    for texture in src.get("textures", []):
        if "sampler" in texture:
            texture["sampler"] += offsets["samplers"]
        if "source" in texture:
            texture["source"] += offsets["images"]
        for extension in texture.get("extensions", {}).values():
            if "source" in extension:
                extension["source"] += offsets["images"]

    def remap_textures(value):
        for key, child in value.items():
            if isinstance(child, dict):
                if key.lower().endswith("texture") and "index" in child:
                    child["index"] += offsets["textures"]
                remap_textures(child)

    for material in src.get("materials", []):
        remap_textures(material)
    for mesh in src.get("meshes", []):
        for prim in mesh["primitives"]:
            for attribute in [prim["attributes"], *prim.get("targets", [])]:
                for key in attribute:
                    attribute[key] += offsets["accessors"]
            if "indices" in prim:
                prim["indices"] += offsets["accessors"]
            if "material" in prim:
                prim["material"] += offsets["materials"]
            draco = prim.get("extensions", {}).get("KHR_draco_mesh_compression")
            if draco:
                draco["bufferView"] += offsets["bufferViews"]
    for node in src["nodes"]:
        if "mesh" in node:
            node["mesh"] += offsets["meshes"]
        if "children" in node:
            node["children"] = [idx + offsets["nodes"] for idx in node["children"]]
        if "extensions" in node:
            raise ValueError("The appended model has an unsupported node extension.")
    for key in arrays:
        if key in src:
            out.setdefault(key, []).extend(src[key])
    for key in ("extensionsUsed", "extensionsRequired"):
        if key in src:
            out[key] = list(dict.fromkeys([*out.get(key, []), *src[key]]))
    half = math.radians(yaw) / 2
    group = {"name": name, "children": [i + offsets["nodes"] for i in src["scenes"][src.get("scene", 0)]["nodes"]],
             "translation": list(translation), "scale": [scale] * 3, "rotation": [0, math.sin(half), 0, math.cos(half)],
             "extras": {"source": Path(house).name}}
    out["scenes"][out.get("scene", 0)].setdefault("nodes", []).append(len(out["nodes"]))
    out["nodes"].append(group)
    if provenance:
        out["asset"].setdefault("extras", {})["provenance"] = provenance
    write_glb(output, out, first + second)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("house", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--translate", nargs=3, type=float, default=(0, 0, 0), metavar=("X", "Y", "Z"))
    parser.add_argument("--scale", type=float, default=1)
    parser.add_argument("--yaw", type=float, default=0, help="Rotation in degrees around the Y-up axis.")
    parser.add_argument("--name", default="Nha_la_Tripo_Studio")
    parser.add_argument("--provenance")
    args = parser.parse_args()
    merge(args.base, args.house, args.output, args.translate, args.scale, args.yaw, args.name, args.provenance)
