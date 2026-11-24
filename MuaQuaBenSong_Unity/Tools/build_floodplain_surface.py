"""Bake a continuous scan-based floodplain, including the central tile's edge colors."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from build_ground_surface import ART, SCANS, damp_smoothness, luminance, world_maps
from site_ground import (X0, X1, Z0, Z1, HOUSE_X, HOUSE_Z, height, near_bank, far_bank,
                         path_distance, paddy_distance, smooth)


# World-space glTF bounds of the four Floodplain meshes in BoSong.glb, in metres.
WEST, EAST, SOUTH, NORTH = -114, 115, -61, 65
WIDTH, DEPTH = EAST - WEST, NORTH - SOUTH
SHAPE = (4096, 2048)
MASK_SHAPE = (1024, 512)


def grid(shape, row=0, stop=None):
    w, h = shape
    x = WEST + (np.arange(w, dtype="f4") + .5) * (WIDTH / w)
    z = SOUTH + (np.arange(row, h if stop is None else stop, dtype="f4") + .5) * (DEPTH / h)
    return np.meshgrid(x, z)


def sample(source, y, x, wrap=False):
    mode = "grid-wrap" if wrap else "nearest"
    def channel(pixels):
        return map_coordinates(pixels, [y, x], order=1, mode=mode, output=np.float32)
    if source.ndim == 2:
        return channel(source)
    return np.stack([channel(pixels) for pixels in source.transpose(2, 0, 1)], axis=2)


def noise(x, z, metres, radians, seed):
    # Independent random control points on a rotated lattice. Cubic interpolation
    # gives continuous slopes, with no fixed wavelength or repeated texture tile.
    c, s = np.cos(radians), np.sin(radians)
    u, v = (c*x+s*z)/metres, (c*z-s*x)/metres
    u = u - np.floor(u.min()) + 3
    v = v - np.floor(v.min()) + 3
    shape = (int(np.ceil(v.max()))+4, int(np.ceil(u.max()))+4)
    lattice = np.random.default_rng(seed).standard_normal(shape).astype("f4")
    return map_coordinates(lattice, [v, u], order=3, mode="nearest")


def existing_surface(filename, shape):
    w = round(shape[0] * (X1-X0) / WIDTH)
    h = round(shape[1] * (Z1-Z0) / DEPTH)
    with Image.open(ART / filename) as image:
        if image.mode == "RGBA":
            # Smoothness occupies A. Premultiplied-alpha filtering would let a
            # change to the water film bleed into the independent AO/detail channels.
            return np.stack([np.asarray(channel.resize((w, h), Image.Resampling.LANCZOS))
                             for channel in image.split()], axis=-1)
        return np.asarray(image.resize((w, h), Image.Resampling.LANCZOS))


def join_center(values, x, z, center):
    # Carry the central tile's boundary across each join. Its actual interior
    # also fills the unused part of this atlas so distant mip levels sample true neighbors.
    dx = x - np.clip(x, X0, X1)
    dz = z - np.clip(z, Z0, Z1)
    distance = np.hypot(dx, dz)
    edge = distance < 3.6
    if not edge.any():
        return
    h, w = center.shape[:2]
    u = ((x[edge] - 2*dx[edge] - X0) * w / (X1-X0)) - .5
    v = ((z[edge] - 2*dz[edge] - Z0) * h / (Z1-Z0)) - .5
    local = np.column_stack([map_coordinates(channel, [v, u], order=1, mode="nearest", output=np.float32)
                             for channel in center.transpose(2, 0, 1)])
    t = smooth(0, 3.6, distance[edge])[:, None]
    values[edge] = local + t * (values[edge] - local)


def scan(kind, filename, mode, metres):
    # Prefilter to the metric sampling rate of the destination atlas.
    pixels = round(metres * SHAPE[0] / WIDTH * 1.45)
    with Image.open(SCANS / kind / filename) as image:
        return np.asarray(image.convert(mode).resize((pixels, pixels), Image.Resampling.LANCZOS))


def match_interior(source, floodplain):
    # Transfer metre-scale ground variation into the detailed central tile. The
    # original bootscale photographic features and broad canopy shade remain.
    size = 640
    native = np.asarray(source.resize((size, size), Image.Resampling.LANCZOS), dtype="f4")
    x, z = np.meshgrid(X0+(np.arange(size)+.5)*(X1-X0)/size, Z0+(np.arange(size)+.5)*(Z1-Z0)/size)
    target = sample(floodplain, (z-SOUTH)*SHAPE[1]/DEPTH-.5, (x-WEST)*SHAPE[0]/WIDTH-.5)
    log_ratio = np.log(np.maximum(target, 8)/np.maximum(native, 8))
    change = gaussian_filter(log_ratio, (2.4, 2.4, 0), mode="nearest")
    change -= gaussian_filter(log_ratio, (62, 62, 0), mode="nearest")
    # Painted paddies, tracks, dwelling and low water banks keep their original material.
    yard = np.maximum(abs(x-HOUSE_X)-3.9, abs(z-HOUSE_Z)-3.3)
    open_ground = (smooth(-.28, -1.8, paddy_distance(x, z))*smooth(.70, 1.70, path_distance(x, z)) *
                   smooth(-.15, 1.2, yard)*smooth(.62, 1.62, np.maximum(near_bank(x)-z, z-far_bank(x))))
    gain = np.exp(np.clip(change, -.47, .47)*open_ground[..., None])
    original = np.array(source)
    for channel in range(3):
        tint = Image.fromarray(gain[..., channel].astype("f4")).resize(source.size, Image.Resampling.BILINEAR)
        original[..., channel] = np.clip(np.rint(original[..., channel]*np.asarray(tint)), 0, 255)
    Image.fromarray(original).save(ART / "Dat_Albedo.jpg", quality=93, subsampling=0)


def bake():
    ART.mkdir(parents=True, exist_ok=True)
    x, z = grid(MASK_SHAPE)
    bed = height(x, z).astype("f4")
    bank = np.maximum(near_bank(x)-z, z-far_bank(x))
    # Large patches follow the alluvial bank; smaller breaks suggest open grass,
    # exposed silt and decaying forest litter between the groves.
    warp_x = 1.85*noise(x, z, 11.3, .24, 5141) + .29*noise(x, z, 2.8, .97, 5217)
    warp_z = 1.65*noise(x, z, 9.8, -.71, 739) + .32*noise(x, z, 3.3, .32, 1201)
    a, b = x+warp_x, z+warp_z
    wide = .78*noise(a, b, 17.8, .53, 575) + .42*noise(a, b, 8.1, 1.26, 196)
    pockets = .69*noise(a, b, 3.6, -.91, 442) + .35*noise(a, b, 1.7, .38, 774)
    islands = .64*pockets + .26*noise(a, b, .95, .72, 465) + .16*noise(a, b, .51, -.28, 655)
    road = (1-smooth(.35, 1.29, path_distance(x, z))) * (1-smooth(28, 49, abs(x)))
    moist = np.maximum(1-smooth(.10, .69, bed), road*(.20+.36*smooth(-.55, .82, islands)))
    moist = np.maximum(moist, .34*(1-smooth(.5, 2.6+.5*pockets, bank)))
    moist = np.maximum(moist, .16*smooth(.35, 1.55, -wide+pockets) * smooth(.2, 1.1, bed))
    grass = (.14+.70*smooth(-.60, .81, islands+.19*wide))*(1-.975*road)*(1-.95*moist)
    masks = np.stack((grass, moist, wide, islands, warp_x, warp_z), axis=-1)
    scans = []
    for kind, metres, grade in (("soil", 1.3, (1.02, .94, .83)),
                                ("grass", 2., (.81, .79, .68)),
                                ("mud", 2.3, (1.22, 1.19, 1.12))):
        albedo = scan(kind, "albedo.jpg", "RGB", metres) * np.array(grade, dtype="f4")
        # Repeated patches of bright/dark scan lighting form a checkerboard at
        # altitude. Keep the material's hue and local photographic leaf/soil contrast.
        light = gaussian_filter(np.maximum(luminance(albedo), 8), len(albedo)*.09, mode="wrap")
        albedo *= np.clip((np.median(light)/light)**.93, .65, 1.55)[..., None]
        rough = scan(kind, "roughness.jpg", "L", metres) / np.float32(255)
        with Image.open(SCANS / kind / "height.png") as im:
            relief = np.asarray(im.resize((len(rough), len(rough)), Image.Resampling.BILINEAR), dtype="f4")
        if relief.ndim == 3:
            relief = relief[..., :3].mean(axis=-1)
        low, high = np.percentile(relief, [6, 94])
        relief = np.clip((relief-low)/(high-low), 0, 1)
        scans.append((metres, albedo, rough, relief))
    litter = scan("mud", "albedo.jpg", "RGB", 3.15).astype("f4")
    leaf_luma = np.log(np.maximum(luminance(litter), 4))
    leaves = smooth(.12, .7, leaf_luma-gaussian_filter(leaf_luma, .9, mode="wrap"))

    for shape, is_color, interior, outfile in (
            (SHAPE, True, "Dat_Albedo.jpg", "DongBang_Albedo.jpg"),
            (MASK_SHAPE, False, "Dat_Mask.png", "DongBang_Mask.png")):
        w, h = shape
        result = np.empty((h, w, 3 if is_color else 4), dtype="u1")
        for row in range(0, h, 48):
            end = min(h, row+48)
            x, z = grid(shape, row, end)
            factors = sample(masks, (z-SOUTH)*MASK_SHAPE[1]/DEPTH-.5, (x-WEST)*MASK_SHAPE[0]/WIDTH-.5)
            grassy, wet, wide, islands, warp_x, warp_z = factors.transpose(2, 0, 1)
            weights = ((1-grassy)*(1-wet), grassy, (1-grassy)*wet)
            values = np.zeros((end-row, w, 3 if is_color else 4), dtype="f4")
            roughness = np.zeros_like(x)
            total = np.zeros_like(x)
            for (metres, albedo, rough, relief), weight, angle in zip(scans, weights, (.42, -.83, 1.24)):
                size = len(rough)
                a, b = x+.63*warp_x, z+.63*warp_z
                c, s = np.cos(angle), np.sin(angle)
                u = (c*a+s*b) * (size/metres)
                v = (c*b-s*a) * (size/metres)
                grain = sample(relief, v, u, wrap=True)
                weight = weight*np.exp((grain-.5)*2.5)
                total += weight
                if is_color:
                    values += sample(albedo, v, u, wrap=True) * (weight*(.92+.14*grain))[..., None]
                else:
                    roughness += sample(rough, v, u, wrap=True) * weight
            if is_color:
                tone = np.clip(1+.035*wide+.065*islands, .82, 1.18)*(1-.12*wet)
                values *= (tone/total)[..., None]
                u = (x*.82-z*.57+.77*warp_z)*(len(litter)/3.15)
                v = (z*.82+x*.57+.77*warp_x)*(len(litter)/3.15)
                leaf_cover = sample(leaves, v, u, wrap=True)*(.19+.20*grassy)*np.clip(.70+.22*islands,.25,1)*(1-.42*wet)
                values += leaf_cover[..., None]*(sample(litter, v, u, wrap=True)-values)
            else:
                roughness /= total
                values[..., 1] = 255*(.96-.08*wet-.035*smooth(-1, 1, -wide))
                values[..., 2] = 255*np.clip(.94-.44*wet+.08*grassy, 0, 1)
                dry = np.clip((1-roughness*(.93-.39*wet)-.082*(1-wet))*.81, .11, .67)
                values[..., 3] = 255*damp_smoothness(dry, wet, grassy)
            result[row:end] = np.clip(np.rint(values), 0, 255).astype("u1")
        if is_color:
            # Regenerate the unmodified source each time so the correction never
            # accumulates across bakes.
            match_interior(world_maps(), result)
        center = existing_surface(interior, shape)
        for row in range(0, h, 48):
            end = min(h, row+48)
            x, z = grid(shape, row, end)
            values = result[row:end].astype("f4")
            join_center(values, x, z, center)
            result[row:end] = np.clip(np.rint(values), 0, 255).astype("u1")
        options = {"quality": 94, "subsampling": 0} if is_color else {}
        Image.fromarray(result).save(ART / outfile, **options)


if __name__ == "__main__":
    bake()
