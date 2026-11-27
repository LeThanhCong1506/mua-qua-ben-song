"""Prepare the user-supplied Mateusz Woliński artwork for the first-person rig."""

from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


SOURCE_ID = "ak-47-c73d1429d16e4a02b48025046e20db50"
STREAMS = {"POSITION": "VEC3", "NORMAL": "VEC3", "TANGENT": "VEC4", "TEXCOORD_0": "VEC2"}


def optimized_parts(art, packer):
    """Split loose geometry across the artist's five index chunks before simplifying."""
    from scene_glb import Scene

    path = Path(packer) if packer else None
    executable = str(path.resolve()) if path else shutil.which("gltfpack")
    if not executable:
        raise ValueError("Install gltfpack or pass --gltfpack with its executable or npm cli.js.")
    command = ["node", executable] if executable.endswith(".js") else [executable]
    data = {key: [] for key in STREAMS}
    faces = []
    offset = 0
    for mesh in art.doc["meshes"]:
        primitive, = mesh["primitives"]
        for key in data:
            data[key].append(art.values(primitive["attributes"][key]))
        faces.append(art.values(primitive["indices"]).reshape(-1, 3).astype("i4") + offset)
        offset += len(data["POSITION"][-1])
    data = {key: np.concatenate(values) for key, values in data.items()}
    faces = np.concatenate(faces)
    points, weld = np.unique(data["POSITION"].round(5), axis=0, return_inverse=True)
    a = weld[faces].ravel()
    b = weld[faces[:, [1, 2, 0]]].ravel()
    adjacency = coo_matrix((np.ones(len(a), dtype="u1"), (a, b)), shape=(len(points), len(points)))
    count, labels = connected_components(adjacency, directed=False)
    if count != 93 or len(faces) != 501648:
        raise ValueError("Unexpected revision of the Woliński source mesh.")
    group = labels[weld[faces[:, 0]]]
    # Component IDs are stable for this export: the welded vertices are sorted by position.
    accessory = np.isin(group, (29, 31, 43, 45, 46, 59, 65, 73))
    slider = group == 72
    split = Scene()
    for name, mask in (("Body", ~(accessory | slider)), ("Accessory", accessory), ("Slider", slider)):
        used, indices = np.unique(faces[mask].ravel(), return_inverse=True)
        attrs = {key: split.accessor(values[used], STREAMS[key], bounds=key == "POSITION")
                 for key, values in data.items()}
        idx = split.accessor(indices, "SCALAR", 5125 if len(used) >= 65536 else 5123)
        mesh = split.insert("meshes", {"name": name, "primitives": [{"attributes": attrs, "indices": idx}]})
        split.node({"name": name, "mesh": mesh})
    with TemporaryDirectory() as tmp:
        source, output = Path(tmp) / "pieces.glb", Path(tmp) / "optimized.glb"
        split.save(source)
        subprocess.run(command + ["-i", str(source), "-o", str(output), "-si", "0.09", "-se", "0.0015",
                                   "-noq", "-kv", "-kn"], check=True)
        return type(art)(output)


def shape_rear_notch(positions, normals, tangents):
    """Open the existing rear plate in the authored model's coordinates, retaining its UV seams."""
    x, y, z = positions.T
    edited = (abs(x) < .23) & (y > .745) & (z > -1.89) & (z < -1.00)
    points = positions[edited].astype(float)

    def ramp(low, high, value):
        t = np.clip((value - low) / (high - low), 0., 1.)
        return t * t * (3. - 2. * t)

    def shape(points):
        x, y, z = points.T
        result = points.copy()
        # Ease the adjoining surfaces below the opening so they do not fill it
        # when the camera looks across the plate.
        rear = ramp(-1.89, -1.78, z) * (1. - ramp(-1.05, -1.00, z))
        lowering = .033 + .030 * (1. - ramp(-1.37, -1.073, z))
        result[:, 1] -= ramp(.745, .853, y) * rear * lowering
        # The source has a small lateral offset. Centre the two inside edges
        # about the same centreline; beyond the plate shoulders the width stays fixed.
        offset = x - .0004
        radius = abs(offset)
        widened = np.interp(radius, [0., .0075, .0105, .115], [0., .033, .040, .115])
        widened = np.maximum(widened, radius)
        lip = ramp(-1.125, -1.083, z) * (1. - ramp(-1.051, -1.015, z))
        result[:, 0] += np.sign(offset) * (widened - radius) * lip * ramp(.76, .806, y)
        return result

    vertices, normal, tangent = positions.copy(), normals.copy(), tangents.copy()
    vertices[edited] = shape(points)
    # Transform the artist's normals/tangents along with the bevels, including both
    # sides of every UV seam. Recomputing them from welded faces loses the hard edges.
    step = .00001
    jacobian = np.stack([(shape(points + axis) - shape(points - axis)) / (2. * step)
                         for axis in np.eye(3) * step], axis=-1)
    n = np.linalg.solve(jacobian.transpose(0, 2, 1), normals[edited, :, None])[:, :, 0]
    normal[edited] = n / np.linalg.norm(n, axis=1, keepdims=True)
    t = (jacobian @ tangents[edited, :3, None])[:, :, 0]
    tangent[edited, :3] = t / np.linalg.norm(t, axis=1, keepdims=True)
    return vertices, normal, tangent


def merge_group(out, exterior, material_index, name, items):
    streams = {key: [] for key in STREAMS}
    triangles = []
    count = 0
    for mesh, local in items:
        linear = local[:3, :3]
        winding = np.sign(np.linalg.det(linear))
        for primitive in mesh["primitives"]:
            attr = primitive["attributes"]
            pos, normal, tangent = [exterior.values(attr[key]) for key in ("POSITION", "NORMAL", "TANGENT")]
            if name == "WolinskiExterior":
                pos, normal, tangent = shape_rear_notch(pos, normal, tangent)
            pos = pos @ linear.T + local[:3, 3]
            normal = normal @ np.linalg.inv(linear)
            normal /= np.maximum(1e-12, np.linalg.norm(normal, axis=1, keepdims=True))
            tangent_xyz = tangent[:, :3] @ linear.T
            tangent_xyz -= normal * (tangent_xyz * normal).sum(1, keepdims=True)
            tangent_xyz /= np.maximum(1e-12, np.linalg.norm(tangent_xyz, axis=1, keepdims=True))
            streams["POSITION"].append(pos)
            streams["NORMAL"].append(normal)
            streams["TANGENT"].append(np.column_stack((tangent_xyz, tangent[:, 3] * winding)))
            streams["TEXCOORD_0"].append(exterior.values(attr["TEXCOORD_0"]))
            faces = exterior.values(primitive["indices"]).astype("uint32").reshape(-1, 3)
            if winding < 0:
                faces = faces[:, [0, 2, 1]]
            triangles.append(faces + count)
            count += len(pos)
    attrs = {k: out.accessor(np.concatenate(v), STREAMS[k], bounds=(k == "POSITION"))
             for k, v in streams.items()}
    indices = out.accessor(np.concatenate(triangles).ravel(), "SCALAR", 5123 if count < 65536 else 5125)
    return out.insert("meshes", {"name": name, "primitives": [
        {"attributes": attrs, "indices": indices, "material": material_index}]})


def attach_optimized_parts(out, art, material):
    from scene_glb import matrix_of

    nodes = {node["name"]: node for node in out.d["nodes"] if "name" in node}
    socket = nodes["Bone_043"]
    primary = nodes["carg_044"]
    secondary = nodes["carg2_048"]
    slider = nodes["recam_045"]
    basis = np.array([[-1., 0., 0.], [0., 0., -1.], [0., -1., 0.]])
    mount = np.eye(4)
    mount[:3, :3] = .099 * basis
    mount[:3, 3] = (0., .043, .006)
    meshes = {node["name"]: art.doc["meshes"][node["mesh"]] for node in art.doc["nodes"] if "mesh" in node}
    body_id = merge_group(out, art, material, "WolinskiExterior", [(meshes["Body"], mount)])
    # The held accessory has a distinct silhouette; register it to the existing animated hand pose.
    moving_mount = mount.copy()
    moving_mount[:3, 3] = (0., .030, .005)
    accessory_id = merge_group(out, art, material, "WolinskiAccessory", [
        (meshes["Accessory"], np.linalg.inv(matrix_of(primary)) @ moving_mount)])
    slider_id = merge_group(out, art, material, "WolinskiSlider", [
        (meshes["Slider"], np.linalg.inv(matrix_of(slider)) @ mount)])

    # Keep the imported transform names and order that the existing Unity prefab references.
    shell = {"name": "LokeigExterior", "mesh": body_id}
    socket["children"].append(out.insert("nodes", shell))
    tip = mount @ [0., .372, -5.175, 1.]
    socket["children"].append(out.insert("nodes", {"name": "FlashAnchor", "translation": tip[:3].tolist()}))
    for parent, name in ((primary, "LokeigAccessory"), (secondary, "LokeigAccessoryAlternate")):
        parent.setdefault("children", []).append(out.insert("nodes", {"name": name, "mesh": accessory_id}))
    slider.setdefault("children", []).append(out.insert("nodes", {"name": "AnimatedSlider", "mesh": slider_id}))
    shell["children"] = []
    for name, point in (("PresentationAnchor", [0., .841, -1.055, 1.]),
                        ("PresentationForward", [0., .836, -4.94, 1.])):
        shell["children"].append(out.insert("nodes", {"name": name, "translation": (mount @ point)[:3].tolist()}))
