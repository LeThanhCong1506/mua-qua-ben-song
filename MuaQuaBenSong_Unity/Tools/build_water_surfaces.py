"""Bake the river bed, local sky visibility, and independent, tileable wave slopes."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
SITE = PROJECT.parent / "MuaQuaBenSong_SinhCanh"
OUT = PROJECT / "Assets/MuaQuaBenSong/Art/Landscape/Water"
sys.path.insert(0, str(SITE / "Source"))
from bake_ground_occlusion import GLB, make_bvh, sky_visibility
from site_ground import X0, X1, Z0, Z1, PUDDLES, POOL_LEVELS, height, paddy_distance, pool_radius, smooth


def water_level(x, z):
    surface = np.where(paddy_distance(x, z) > -.40, .39, 0.)
    for puddle, level in zip(PUDDLES, POOL_LEVELS):
        surface = np.where(pool_radius(x, z, puddle) < 1.3, level, surface)
    return surface


def grid(n):
    t = (np.arange(n) + .5) / n
    return np.meshgrid(X0 + (X1-X0)*t, Z0 + (Z1-Z0)*t)


def receiver_visibility():
    # Sample at water height, including the ray occlusion beneath the actual hull,
    # jetty and overhanging foliage. An underwater ground AO is a different receiver.
    n = 512
    x, z = grid(n)
    y = np.maximum(height(x, z), water_level(x, z))
    points = np.ascontiguousarray(np.stack((x, y, z), axis=-1).reshape(-1, 3), dtype="f4")
    scene = GLB(SITE / "Models/Sinh_canh_ven_song.glb")
    hard, soft, handles = make_bvh(scene, list(scene.nodes()), (X0-3, X1+3, Z0-3, Z1+3))
    return Image.fromarray(sky_visibility(points, n, hard, soft, 20))


def terrain_height(x, z):
    """Sample the same two triangles per cell as the exported terrain mesh."""
    landscape = GLB(OUT.parent / "BoSong.glb")
    bed = np.full(x.shape, np.nan)
    for mesh in landscape.doc["meshes"]:
        if not mesh["name"].startswith(("Terrain_continu", "Floodplain_")):
            continue
        positions = landscape.data(mesh["primitives"][0]["attributes"]["POSITION"])
        xs, zs = np.unique(positions[:, 0]), np.unique(positions[:, 2])
        inside = (x >= xs[0]) & (x <= xs[-1]) & (z >= zs[0]) & (z <= zs[-1])
        if not inside.any():
            continue
        heights = positions[:, 1].reshape(zs.size, xs.size)
        xx, zz = x[inside], z[inside]
        i = np.clip(np.searchsorted(xs, xx) - 1, 0, xs.size - 2)
        j = np.clip(np.searchsorted(zs, zz) - 1, 0, zs.size - 2)
        u, v = (xx-xs[i]) / (xs[i+1]-xs[i]), (zz-zs[j]) / (zs[j+1]-zs[j])
        a, b, c, d = heights[j,i], heights[j,i+1], heights[j+1,i+1], heights[j+1,i]
        bed[inside] = a + u*(b-a) + v*(d-a) + np.maximum(u+v-1, 0)*(a-b+c-d)
    if not np.all(np.isfinite(bed)):
        raise ValueError("Water opacity atlas extends outside the terrain")
    return bed


def water_color(x, z, depth, bottom, visibility):
    transmission = np.exp(-depth * 4.2)[..., None]
    bed = bottom * np.array([.83, .84, .78]) + np.array([6., 7., 6.])
    silt = (np.sin(.32*x + .25*z + .53*np.sin(.25*z)) + .7*np.cos(.2*x-.54*z))
    body = np.array([57., 63., 52.]) + silt[..., None] * np.array([1.9, 1.4, 1.1])
    return (bed * transmission + body * (1-transmission)) * (.69 + .31*visibility[...,None])


def save_depth_color(filename, color, depth):
    # Linear blend opacity: most light reaches the first few centimetres of
    # wet earth, while suspended sediment obscures the deeper river channel.
    opacity = .95 - .75 * np.exp(-2.75 * depth)
    rgba = np.empty((*depth.shape, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(color, 0, 255)
    rgba[..., 3] = np.rint(opacity * 255)
    Image.fromarray(rgba).save(OUT / filename)


def write_bed(x, z, depth, visibility):
    n = x.shape[0]
    bottom = np.asarray(Image.open(OUT.parent / "Dat_Albedo.jpg").convert("RGB")
                        .resize((n,n), Image.Resampling.LANCZOS), dtype="f4")
    color = water_color(x, z, depth, bottom, visibility)
    real_depth = np.maximum(water_level(x, z) - terrain_height(x, z), 0)
    save_depth_color("WaterBed.png", color, real_depth)

    # Distant bends have clamped UV0. Their independent metric UV1 spans
    # the full terrain bounds and retains depth changes along both banks.
    outer_x, outer_z = np.meshgrid(-114 + (np.arange(1024) + .5) * (229 / 1024),
                                   -61 + (np.arange(512) + .5) * (126 / 512))
    outer_depth = np.maximum(-terrain_height(outer_x, outer_z), 0)
    ix = np.clip(np.floor((outer_x-X0) * n / (X1-X0)).astype(int), 0, n-1)
    iz = np.clip(np.floor((outer_z-Z0) * n / (Z1-Z0)).astype(int), 0, n-1)
    outer_color = water_color(outer_x, outer_z, outer_depth, bottom[iz,ix], visibility[iz,ix])
    save_depth_color("WaterBedOuter.png", outer_color, outer_depth)


def site_maps():
    n = 1024
    x, z = grid(n)
    depth = np.maximum(water_level(x, z)-height(x, z), 0)
    visibility = np.asarray(receiver_visibility().resize((n,n), Image.Resampling.BILINEAR)) / 255
    write_bed(x, z, depth, visibility)
    mask = np.zeros((n, n, 4), dtype="f4")
    mask[..., 1] = visibility
    mask[..., 2] = (.37 + .60*smooth(.0, .7, depth)) * (.67 + .33*visibility)
    mask[..., 3] = .95 - .055*smooth(.09, 1.1, depth) + .012*np.sin(.49*x + .7*z)
    Image.fromarray(np.uint8(np.clip(mask, 0, 1)*255+.5)).save(OUT / "WaterMask.png")


def wave_slopes():
    # RGB(A) stores independent XY slopes of a long fetch and small oblique ripples.
    # Frequencies are whole tile periods, including their slowly winding crests.
    n = 512
    v, u = np.mgrid[:n, :n] / n
    v = 1 - v
    rng = np.random.default_rng(1837)
    def family(components):
        du, dv = np.zeros_like(u), np.zeros_like(v)
        for kx, kz, amplitude in components:
            phase = 2*np.pi*(kx*u + kz*v) + rng.uniform(0, 2*np.pi)
            bend = .79*np.sin(2*np.pi*(u-v)+.68*np.sin(2*np.pi*v))
            envelope = .74+.26*np.cos(2*np.pi*(u+2*v)+rng.uniform(0,6))
            slope = amplitude * envelope * np.cos(phase + bend) / np.hypot(kx,kz)
            du += kx*slope
            dv += kz*slope
        return du, dv
    long_x, long_y = family([(3,1,.093),(4,-2,.054),(7,2,.068),(8,5,.038),(13,3,.035),(21,-3,.015)])
    fine_x, fine_y = family([(-1,6,.045),(4,11,.051),(-3,16,.037),(7,24,.027),(-8,33,.019),(15,49,.012)])
    # Expand the signed slopes into the stored bytes. GPU combine reverses this gain.
    packed = np.stack((long_x,long_y,fine_x,fine_y),axis=-1)*1.6+.5
    Image.fromarray(np.uint8(np.clip(packed,0,1)*255+.5)).save(OUT/"RippleCurrents.png")
    flat = np.full_like(packed, .5)
    flat[...,1] += .5*(long_y+fine_y)
    flat[...,3] += .5*(long_x+fine_x)
    Image.fromarray(np.uint8(np.clip(flat,0,1)*255+.5)).save(OUT/"RippleStill.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    wave_slopes()
    site_maps()
