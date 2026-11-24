"""Bake four opaque grass/seed strips. Mesh UVs keep a gutter inside each strip."""
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    size = 768
    strip = size // 4
    rng = np.random.default_rng(1438)
    v, u = np.mgrid[1:0:complex(size), -1:1:complex(strip)]
    # Root, middle, tip colours in sRGB for sedge, meadow grass, old blades and seed.
    palette = [
        ((86, 99, 56), (116, 145, 73), (151, 160, 89)),
        ((76, 99, 67), (96, 134, 81), (130, 153, 96)),
        ((94, 103, 57), (132, 143, 72), (180, 151, 92)),
        ((122, 111, 66), (167, 148, 87), (188, 174, 110)),
    ]
    strips = []
    for slot, (root, middle, tip) in enumerate(palette):
        root, middle, tip = map(np.asarray, (root, middle, tip))
        blend = np.minimum(v * 1.7, 1)[..., None]
        color = root + (middle - root) * blend
        color += (tip - middle) * np.maximum((v - .61) / .39, 0)[..., None] ** 1.7
        axis = u + .035 * np.sin(v * 7 + slot) + .011 * np.sin(v * 17)
        relief = 16 * np.exp(-(axis / .067) ** 2) - 7 * np.exp(-((axis - .135) / .083) ** 2)
        relief += 5 * np.tanh(axis * 5) + 8 * np.exp(-((abs(axis) - .88) / .08) ** 2)
        for rib in range(-8, 9):
            if rib == 0:
                continue
            center = rib * .107 * (1 - .10 * v) + .014 * np.sin(v * 9 + rib)
            relief += 4.5 * np.exp(-((axis - center) / .012) ** 2)
        if slot == 2:
            for _ in range(36):
                a, b = rng.uniform(-1, 1), rng.uniform(.32, 1)
                lesion = np.exp(-((u - a) / .06) ** 2 - ((v - b) / .008) ** 2)
                color += lesion[..., None] * np.array([-21, -32, -14])
        color += (relief + rng.normal(0, 1.2, v.shape))[..., None]
        strips.append(np.uint8(np.clip(color, 0, 255)))
    path = Path(__file__).resolve().parents[1] / "Assets/MuaQuaBenSong/Art/Vegetation/GrassBladeAtlas.png"
    Image.fromarray(np.concatenate(strips, axis=1)).resize((512, 1024), Image.Resampling.LANCZOS).save(path)


if __name__ == "__main__":
    main()
