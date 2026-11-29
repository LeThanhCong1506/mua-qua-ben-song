"""Bake UV-space subdivisions of the photographic bần and bamboo sprays for Unity."""
import argparse
from pathlib import Path
import struct

import numpy as np
from scipy.spatial import Delaunay


# Visible peripheral blades, traced petiole-to-tip on a 512-square view of each UV chart.
# Interior leaves overlap in the photograph and share their spray's larger movement.
BLADES = {
    'ban_chua': [
        (288,379,332,441), (362,372,407,438), (414,345,490,389), (446,316,485,283),
        (282,370,323,292), (134,290,42,337), (105,246,26,260), (88,206,6,159),
        (105,146,82,90), (150,203,169,131), (292,110,365,68), (286,65,327,28),
        (275,44,289,3), (401,209,410,121), (428,194,489,165), (419,213,487,251),
    ],
    'bamboo_clump': [
        (242,414,323,327), (286,377,423,394), (286,374,431,339), (186,332,101,257),
        (182,332,32,316), (269,288,310,207), (313,278,475,301), (313,276,495,236),
        (317,271,357,194), (161,236,8,235), (152,227,9,167), (170,229,142,152),
        (294,165,464,184), (313,143,498,137), (319,136,426,93), (225,113,267,11),
    ],
}
STEMS = {'ban_chua': [(212,407),(217,373),(240,287),(271,211)],
         'bamboo_clump': [(234,415),(227,342),(222,261),(235,195)]}


def controls(species, across, along):
    result = []
    # Keep individual bần tips visible on the photographic tier as the twig settles.
    tip_gain = 1.40 if species == 'ban_chua' else 1.
    for index, blade in enumerate(BLADES[species]):
        base, tip = np.asarray(blade, dtype=float).reshape(2, 2)
        direction = tip - base
        length = np.linalg.norm(direction)
        normal = np.array([-direction[1], direction[0]]) / length
        # A control on a diagonal would move against a shared edge. Locate it
        # a little inside the blade, away from both orientations of the grid.
        candidates = [base + direction*t + normal*offset
                      for t in (.88,.90,.92,.94,.96,.98,1.) for offset in (-1.5,0.,1.5)]
        def clearance(p):
            u, v = np.asarray(p) * [across, along] / 512 % 1
            separations = [u,1-u,v,1-v,abs(u-v)]
            if species == 'bamboo_clump':
                separations.append(abs(u+v-1))
            else:
                separations[-1] = abs(u+v-1)
            return min(separations) - .04*np.linalg.norm(p-tip)/length
        bend = max(candidates, key=clearance)
        displacement = normal * (tip_gain * np.clip(.099*length, 3., 8.5)) / 512
        result.extend([(base / 512, np.zeros(2), 0.),
                       (bend / 512, displacement, (index*2.399963 + .4) % (2*np.pi))])
    result.extend((np.array(p)/512, np.zeros(2), 0.) for p in STEMS[species])
    return result


def uv_key(uv):
    u,v = np.rint(uv*12).astype(int).T
    return u + 13*v


def split_triangle(uv, markers):
    axes = np.column_stack((uv[1]-uv[0], uv[2]-uv[0]))
    inverse = np.linalg.inv(axes)
    chart = [[0.,0.],[1.,0.],[0.,1.]]
    motion = [[0.,0.,0.]]*3
    for point, displacement, phase in markers:
        bc = inverse @ (point-uv[0])
        if min(1.-bc.sum(), *bc) > .001:
            chart.append(bc)
            motion.append([*(inverse @ displacement), phase])
    if len(chart) == 3:
        return None
    chart = np.asarray(chart); motion = np.asarray(motion)
    faces = Delaunay(chart).simplices  # Counterclockwise in canonical barycentric space.
    # Bound the stretch of every microtriangle at any phase. This prevents
    # an oblique gust from folding thin triangles alongside the original grid.
    gain = np.ones(len(chart))
    for face in faces:
        p = chart[face] @ axes.T
        gradients = np.linalg.inv(np.column_stack((p[1]-p[0], p[2]-p[0])))
        gradients = np.vstack((-gradients.sum(axis=0), gradients))
        delta = motion[face,:2] @ axes.T
        bound = np.sum(np.linalg.norm(delta,axis=1)*np.linalg.norm(gradients,axis=1))
        gain[face] = np.minimum(gain[face], min(1., .64/max(bound, 1e-12)))
    motion[:,:2] *= gain[:, None]
    return np.asarray(np.column_stack((chart[3:],motion[3:])),dtype='<f4'), faces.astype('u1')


def species_recipes(species):
    across, along = (2,3) if species == 'ban_chua' else (4,6)
    markers = controls(species, across, along)
    recipes = {}
    for row in range(along):
        for column in range(across):
            quad = (np.array([[0,0],[1,0],[1,1],[0,1]]) + [column,row]) / [across,along]
            for vertices in ((0,1,3),(1,2,3),(0,1,2),(0,2,3)):
                tri = quad[list(vertices)]
                keys = uv_key(tri); order = np.argsort(keys)
                recipe = split_triangle(tri[order], markers)
                if recipe is not None:
                    key = int(keys[order] @ [1,256,65536]);recipes[key] = recipe
    return recipes


def bake(path):
    data = bytearray(b'SPRY' + struct.pack('<II',1,len(BLADES)))
    for species in BLADES:
        recipes = species_recipes(species); name = species.encode('ascii')
        data.extend(struct.pack('<B',len(name)) + name + struct.pack('<H',len(recipes)))
        for key,(points,faces) in sorted(recipes.items()):
            data.extend(struct.pack('<IBB',key,len(points),len(faces)) + points.tobytes() + faces.tobytes())
    path.write_bytes(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1] / 'Assets/MuaQuaBenSong/Editor/PaintedLeafSprays.bytes')
    bake(parser.parse_args().output)
