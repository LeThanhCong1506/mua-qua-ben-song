"""Bake a continuous scan-based floodplain, including the central tile's edge colors."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from build_ground_surface import ART, SCANS, luminance
from site_ground import X0, X1, Z0, Z1, height, near_bank, far_bank, path_distance, smooth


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


def existing_surface(filename, shape):
    w = round(shape[0] * (X1-X0) / WIDTH)
    h = round(shape[1] * (Z1-Z0) / DEPTH)
    with Image.open(ART / filename) as image:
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


def bake():
    ART.mkdir(parents=True, exist_ok=True)
    x, z = grid(MASK_SHAPE)
    bed = height(x, z).astype("f4")
    bank = np.maximum(near_bank(x)-z, z-far_bank(x))
    # Large patches follow the alluvial bank; smaller breaks suggest open grass,
    # exposed silt and decaying forest litter between the groves.
    wide = (np.sin(.074*x+.096*z+1.2*np.sin(.081*z)) + .77*np.cos(.164*z-.041*x) +
            .54*np.sin(.18*x+.063*z+.6*np.cos(.21*z)))
    pockets = .54*np.sin(.40*x+.23*z+.79*np.sin(.26*z)) + .39*np.cos(.31*z-.49*x)
    islands = (.46*np.sin(.67*x+.92*z+.97*np.sin(z*.73)) + .32*np.sin(1.73*z-.46*x) +
               .20*np.cos(2.78*x+.82*z) + .09*np.sin(4.3*z+x*2.53) + .21*np.cos(.32*x-.44*z))
    road = (1-smooth(.35, 1.29, path_distance(x, z))) * (1-smooth(28, 49, abs(x)))
    moist = np.maximum(1-smooth(.10, .69, bed), road*(.20+.36*smooth(-.55, .82, islands)))
    moist = np.maximum(moist, .34*(1-smooth(.5, 2.6+pockets, bank)))
    moist = np.maximum(moist, .16*smooth(.35, 1.55, -wide+pockets) * smooth(.2, 1.1, bed))
    grass = (.14+.70*smooth(-.60, .81, islands+.19*wide))*(1-.975*road)*(1-.95*moist)
    masks = np.stack((grass, moist, wide, pockets), axis=-1)
    scans = []
    for kind, metres, grade in (("soil", 1.3, (1.02, .94, .83)),
                                ("grass", 2., (.81, .79, .68)),
                                ("mud", 2.3, (1.22, 1.19, 1.12))):
        albedo = scan(kind, "albedo.jpg", "RGB", metres) * np.array(grade, dtype="f4")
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
        center = existing_surface(interior, shape)
        w, h = shape
        result = np.empty((h, w, 3 if is_color else 4), dtype="u1")
        for row in range(0, h, 48):
            end = min(h, row+48)
            x, z = grid(shape, row, end)
            factors = sample(masks, (z-SOUTH)*MASK_SHAPE[1]/DEPTH-.5, (x-WEST)*MASK_SHAPE[0]/WIDTH-.5)
            grassy, wet, wide, pockets = factors.transpose(2, 0, 1)
            weights = ((1-grassy)*(1-wet), grassy, (1-grassy)*wet)
            values = np.zeros((end-row, w, 3 if is_color else 4), dtype="f4")
            roughness = np.zeros_like(x)
            total = np.zeros_like(x)
            for (metres, albedo, rough, relief), weight in zip(scans, weights):
                size = len(rough)
                u = (x+.18*np.sin(z*.48+x*.27)+.08*np.cos(.89*z+.36*x)) * (size/metres)
                v = (z+.19*np.sin(x*.48-z*.24)+.11*np.cos(.71*z+.62*x)) * (size/metres)
                grain = sample(relief, v, u, wrap=True)
                weight = weight*np.exp((grain-.5)*2.5)
                total += weight
                if is_color:
                    values += sample(albedo, v, u, wrap=True) * (weight*(.92+.14*grain))[..., None]
                else:
                    roughness += sample(rough, v, u, wrap=True) * weight
            if is_color:
                tone = (1+.063*np.sin(.76*x+.44*z+.7*np.sin(.24*z))+.039*np.sin(1.63*z-.34*x)+
                        .022*np.cos(3.06*x-.68*z)+.014*wide)*(1-.12*wet)
                values *= (tone/total)[..., None]
                u = (x*.82-z*.57+.18*np.sin(z*.69))*(len(litter)/3.15)
                v = (z*.82+x*.57+.15*np.sin(x*.47))*(len(litter)/3.15)
                leaf_cover = sample(leaves, v, u, wrap=True)*(.19+.20*grassy)*(.70+.22*pockets)*(1-.42*wet)
                values += leaf_cover[..., None]*(sample(litter, v, u, wrap=True)-values)
            else:
                roughness /= total
                values[..., 1] = 255*(.96-.08*wet-.035*smooth(-1, 1, -wide))
                values[..., 2] = 255*np.clip(.94-.44*wet+.08*grassy, 0, 1)
                values[..., 3] = 255*np.clip((1-roughness*(.93-.39*wet)-.082*(1-wet))*.81, .11, .67)
            join_center(values, x, z, center)
            result[row:end] = np.clip(np.rint(values), 0, 255).astype("u1")
        options = {"quality": 94, "subsampling": 0} if is_color else {}
        Image.fromarray(result).save(ART / outfile, **options)


if __name__ == "__main__":
    bake()
