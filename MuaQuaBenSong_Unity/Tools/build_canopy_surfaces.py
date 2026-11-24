"""Bake UV-matched riverside foliage from the project's embedded botanical photos."""
from io import BytesIO
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d


VEGETATION = Path(__file__).resolve().parents[1] / "Assets/MuaQuaBenSong/Art/Vegetation"
OUT = VEGETATION / "Canopy"


def read_leaf(species, name, size):
    data = (VEGETATION / (species + ".glb")).read_bytes()
    json_size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + json_size])
    image = next(item for item in doc["images"] if item["name"] == name + "_albedo")
    view = doc["bufferViews"][image["bufferView"]]
    start = 28 + json_size + view.get("byteOffset", 0)
    photo = Image.open(BytesIO(data[start:start + view["byteLength"]])).convert("RGBA")
    return np.array(photo.resize(size, Image.Resampling.LANCZOS), dtype=np.float32)


def to_image(pixels):
    return Image.fromarray(np.clip(np.rint(pixels), 0, 255).astype(np.uint8))


def banana_tile(photo, variant):
    # Keep the original photographed venation and align wind splits with its lateral veins.
    rgb = photo[:, :, :3].copy()
    opacity = photo[:, :, 3].copy()
    height, width = opacity.shape
    y, x = np.mgrid[:height, :width]
    x = (x + .5) / width
    y = (y + .5) / height
    luma = rgb @ [.24, .64, .12]
    central = luma[:, int(width*.40):int(width*.60)]
    center = (central.argmax(axis=1) + int(width*.40)) / width
    center = gaussian_filter1d(center, 14)[:, None]
    across = (x - center) * 2
    side = abs(across)
    rng = np.random.default_rng(8200 + variant)
    smooth_noise = gaussian_filter(rng.standard_normal(opacity.shape), (29, 13))
    smooth_noise /= smooth_noise.std()
    core = np.exp(-(across / .034)**2) * np.sin(np.pi*y)**.25
    fine = luma - gaussian_filter(luma, (5.2, 2.2))
    fold = np.sin((y + side * (.078 + .015*np.sin(y*8))) * np.pi*24)
    rib = np.maximum(0., fold)**4 * np.minimum(1., side*6)
    tones = ((.90, 1.08, 1.10), (1.03, 1.06, .98), (1.10, 1.05, .91), (.97, .99, 1.10))
    rgb *= tones[variant]
    rgb += (5.5 * rib + .40 * fine + smooth_noise*1.8)[:, :, None]
    rgb += core[:, :, None] * [7., 9., 4.]

    # A mature blade opens from the margin towards its midrib. Keep broad sections
    # intact between splits and preserve the photographed silhouette at the base.
    cut = np.zeros_like(y)
    scar = np.zeros_like(y)
    for sign in (-1, 1):
        count = (2, 5, 7, 4)[variant]
        starts = np.linspace(.13, .77, count) + rng.uniform(-.035, .035, count)
        for start in starts:
            tip = rng.uniform(.17,.61)
            flank = across * sign
            extent = np.clip((flank - tip) / (1 - tip), 0, 1)
            center_line = start - (.042 + rng.uniform(.01,.083))*flank - .025*flank**2
            half_width = extent * rng.uniform(.011,.030)
            distance = np.abs(y - center_line) - half_width
            cut = np.maximum(cut, np.clip(.5-distance*height*.75, 0, 1) * (flank>tip))
            scar = np.maximum(scar, np.exp(-((distance-.0012)/.0024)**2) * extent)
    opacity *= 1-cut
    # Chlorophyll retreats first from a damaged margin and from the older leaf tip.
    ageing = np.clip((side + .11*smooth_noise + .16*np.sin(y*12) - (.97,.89,.76,.90)[variant])*2.8, 0, 1)
    ageing += np.clip(((.035,.07,.13,.05)[variant] - y + smooth_noise*.011)*12, 0, 1)
    ageing = np.clip(ageing + .58*scar, 0, .90)
    straw = np.stack((99.+.62*luma, 66.+.52*luma, 31.+.36*luma), axis=-1)
    rgb += ageing[:, :, None] * (straw-rgb)
    colour = to_image(np.dstack((rgb, opacity)))

    relief = 6.5*core + 1.3*rib + .043*gaussian_filter(fine, .85)
    dy, dx = np.gradient(relief)
    normal = np.stack((-1.45*dx, 2.0*dy, np.ones_like(dx)), axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    normal = to_image((normal*.5+.5)*255)
    roughness = np.clip(.52 + .24*ageing - .16*core + .045*smooth_noise + .025*fold, .35,.86)
    # glTF metallic-roughness is linear, green = roughness, blue = metalness.
    mask = to_image(np.stack((255*np.ones_like(y), 255*roughness, np.zeros_like(y)), axis=2))
    return colour, normal, mask


def main():
    OUT.mkdir(exist_ok=True)
    leaf = read_leaf("banana_clump", "banana_blade", (512, 2048))
    atlas = [Image.new(mode, (2048, 2048)) for mode in ("RGBA", "RGB", "RGB")]
    for tile in range(4):
        for sheet, layer in zip(atlas, banana_tile(leaf, tile)):
            sheet.paste(layer, (tile * 512, 0))
    atlas[0].save(OUT / "Banana_Colour.png", optimize=True)
    atlas[1].resize((1024, 1024), Image.Resampling.LANCZOS).save(OUT / "Banana_Normal.png", optimize=True)
    atlas[2].resize((512, 512), Image.Resampling.BOX).save(OUT / "Banana_Roughness.png", optimize=True)

    # Each coconut leaflet already has a folded cross section. Colour the waxy
    # midrib, the older edge and the longitudinal fibres in the existing sample.
    for name, dry in (("palm_pinna", False), ("dry_pinna", True)):
        pinna = read_leaf("coconut_palm", name, (256, 1024))
        rgb = pinna[:, :, :3]
        y, x = np.mgrid[:1024, :256]
        x = x / 255
        y = y / 1023
        luma = rgb @ [.24, .64, .12]
        ribs = luma - gaussian_filter(luma, (5, 2.5))
        midrib = np.exp(-((x-.507-.015*np.sin(y*4))/.030)**2)
        edge = np.clip(np.abs(x-.5)*2 + .14*np.sin(y*11) + (1-y)**6 - .67, 0, 1)
        rgb *= (1.03,.99,.92) if dry else (.93,1.08,1.10)
        rgb += (.7*ribs + 7.5*midrib)[:, :, None]
        rgb += edge[:, :, None] * ([12., 4., -2.] if dry else [29., 12., -4.])
        to_image(pinna).save(OUT / ("Palm_Dry.png" if dry else "Palm_Green.png"), optimize=True)


if __name__ == "__main__":
    main()
