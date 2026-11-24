"""Bake the site's Poly Haven ground scans into three native HDRP/Lit inputs."""
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

PROJECT = Path(__file__).resolve().parents[1]
SITE = PROJECT.parent / "MuaQuaBenSong_SinhCanh"
SCANS = SITE / "Textures" / "Ground"
ART = PROJECT / "Assets" / "MuaQuaBenSong" / "Art" / "Landscape"
sys.path.insert(0, str(SITE / "Source"))
from site_ground import X0, X1, Z0, Z1, cover, path_distance, smooth


def luminance(rgb):
    return .2126 * rgb[..., 0] + .7152 * rgb[..., 1] + .0722 * rgb[..., 2]


def damp_smoothness(dry, wet, grass):
    # A thin water film follows the mapped puddle rims, ruts and low banks.
    # Keep dry leaf litter rough and retain the variation in the scanned soil.
    film = smooth(.23, .79, wet) * (1 - .85 * grass)
    return dry + film * (.65 + .17 * dry - dry)


def packed_detail():
    # Strip the large-scale lighting/color from each scan. HDRP blends this
    # relief into the location-specific color already painted on the terrain.
    size = 2048
    v, u = np.mgrid[:size, :size].astype("f4") * (2 * np.pi / size)
    patches = smooth(-.6, 1., np.sin(u + .65 * np.sin(v)) +
                     .65 * np.cos(2 * v - u) + .31 * np.sin(3 * u + 2 * v))
    material = np.zeros((size, size, 4), "f4")
    for name, weight in (("soil", 1 - patches), ("mud", patches)):
        color = np.asarray(Image.open(SCANS / name / "albedo.jpg"), "f4") / 255
        normal = np.asarray(Image.open(SCANS / name / "normal.jpg"), "f4") / 127.5 - 1
        rough = np.asarray(Image.open(SCANS / name / "roughness.jpg").convert("L"), "f4") / 255
        log_luma = np.log(np.maximum(luminance(color), .025))
        relative = np.exp(np.clip(log_luma - gaussian_filter(log_luma, 29, mode="wrap"), -.83, .97))
        # Lit squares its overlay strength in perceptual color space. Encode
        # the inverse response around the approximate luminance of the soil.
        overlay = np.where(relative >= 1, (relative - 1) * .34, relative - 1)
        material[..., 0] += weight * np.sign(overlay) * np.sqrt(np.abs(overlay))
        material[..., 1] += weight * normal[..., 1]
        material[..., 2] += weight * (gaussian_filter(rough, 21, mode="wrap") - rough) * 1.5
        material[..., 3] += weight * normal[..., 0]
    # HDRP steers positive detail toward white. Preserve the soil's midtones
    # and grooves, and roll off only the high-contrast edges of leaves/stones.
    albedo_detail = material[..., 0]
    highlight = np.maximum(albedo_detail - .31, 0)
    albedo_detail -= highlight - highlight / (1 + 1.8 * highlight)
    pixels = np.clip(np.rint(127.5 + material * 127.5), 0, 255).astype("u1")
    Image.fromarray(pixels).save(ART / "Dat_Detail.png", compress_level=6)


def read_landscape():
    data = (ART / "BoSong.glb").read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + size])
    start = size + 28

    def buffer(view_index):
        view = gltf["bufferViews"][view_index]
        offset = start + view.get("byteOffset", 0)
        return memoryview(data)[offset:offset + view["byteLength"]]

    def get_image(texture):
        source = gltf["textures"][texture["index"]]["source"]
        return Image.open(io.BytesIO(buffer(gltf["images"][source]["bufferView"])))

    ground = next(m for m in gltf["meshes"] if m["name"].startswith("Terrain_continu"))
    primitive = ground["primitives"][0]
    material = gltf["materials"][primitive["material"]]
    pbr = material["pbrMetallicRoughness"]

    def attribute(semantic, dimensions):
        accessor = gltf["accessors"][primitive["attributes"][semantic]]
        return np.frombuffer(buffer(accessor["bufferView"]), "<f4").reshape(-1, dimensions)

    uv = attribute("TEXCOORD_0", 2)
    u, v = np.unique(uv[:, 0]), np.unique(uv[:, 1])
    shade = attribute("COLOR_0", 3).reshape(len(v), len(u), 3)
    return (get_image(pbr["baseColorTexture"]), get_image(pbr["metallicRoughnessTexture"]),
            get_image(material["occlusionTexture"]), (u, v, shade))


def world_maps():
    atlas, orm, occlusion, (vertices_u, vertices_v, shade) = read_landscape()
    size = 4096
    color = np.asarray(atlas.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)).copy()
    mask_size = 1024
    mask = np.zeros((mask_size, mask_size, 4), "u1")
    rough = np.asarray(orm.getchannel("G").resize((mask_size, mask_size), Image.Resampling.LANCZOS), "f4") / 255
    visibility = np.asarray(occlusion.convert("L").resize((mask_size, mask_size)), "f4") / 255
    # Evaluate expensive hydrology once on a site-scale grid. Narrow footfalls
    # and leaf edges retain full output resolution below.
    region = 512
    mx, mz = np.meshgrid(X0 + (np.arange(region) + .5) / region * (X1-X0),
                         Z0 + (np.arange(region) + .5) / region * (Z1-Z0))
    grass, wet, road = cover(mx, mz)
    shoulder = smooth(.27, .92, path_distance(mx, mz)) * (1 - smooth(1.6, 3.6, path_distance(mx, mz)))
    leaf_density = (.19 + .67 * shoulder + .2 * grass) * (1 - .42 * wet)
    litter = np.asarray(Image.open(SCANS / "mud" / "albedo.jpg"), "f4")
    leaf_luma = np.log(np.maximum(luminance(litter), 4))
    leaf_silhouettes = smooth(.22, .82, leaf_luma - gaussian_filter(leaf_luma, 18, mode="wrap"))

    def field(source, width):
        image = Image.fromarray(source.astype("f4"))
        return np.asarray(image.resize((width, width), Image.Resampling.BILINEAR))

    def contact(u, v):
        ui = np.interp(u, vertices_u, np.arange(len(vertices_u)))
        vi = np.interp(v, vertices_v, np.arange(len(vertices_v)))
        uu, vv = np.meshgrid(ui, vi)
        return np.stack([map_coordinates(shade[..., i], [vv, uu], order=1, mode="nearest")
                         for i in range(3)], axis=-1)

    density = field(leaf_density, size)
    for row in range(0, size, 64):
        u = (np.arange(size) + .5) / size
        v = (np.arange(row, row + 64) + .5) / size
        x, z = np.meshgrid(X0 + u * (X1-X0), Z0 + v * (Z1-Z0))
        # A second orientation and warped coordinates break registration with the
        # original 2.3 m scan repetition. Leaf color comes from the same scan.
        su = (x*.82 - z*.57 + .18*np.sin(z*.69)) / 3.15
        sv = (z*.82 + x*.57 + .15*np.sin(x*.47)) / 3.15
        coords = [sv * litter.shape[0], su * litter.shape[1]]
        leaves = map_coordinates(leaf_silhouettes, coords, order=1, mode="grid-wrap")
        cluster = smooth(-.82, .56, np.sin(.91*x+.44*z) + .61*np.cos(1.27*z-.57*x))
        weight = (leaves * density[row:row+64] * (.36 + .64*cluster))[..., None]
        scanned = np.stack([map_coordinates(litter[..., c], coords, order=1, mode="grid-wrap")
                            for c in range(3)], axis=-1)
        base = color[row:row+64] * (1-weight) + scanned * weight
        # Preserve glTF vertex color contact beneath the house and tree canopies.
        # The other half of this attenuation is applied as ambient visibility.
        color[row:row+64] = np.clip(base * contact(u, v) ** .23, 0, 255).astype("u1")

    mt = (np.arange(mask_size) + .5) / mask_size
    contact_ao = luminance(contact(mt, mt))
    grass, wet, road = (field(f, mask_size) for f in (grass, wet, road))
    mask[..., 1] = 255 * (.18 + .82 * visibility) * np.sqrt(contact_ao)
    mask[..., 2] = 255 * np.clip(.94 - .44*wet + .08*grass, 0, 1)
    dry = np.clip((1 - rough) * .81 + .12 * wet * road, .11, .67)
    mask[..., 3] = 255 * damp_smoothness(dry, wet, grass)
    Image.fromarray(mask).save(ART / "Dat_Mask.png")
    return Image.fromarray(color)


if __name__ == "__main__":
    packed_detail()
    from build_floodplain_surface import bake
    bake()
