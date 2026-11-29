"""Shape each photographed bần spray around its stem, including the distant crown."""
import numpy as np


def unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-8)


def spray_grid(root, direction, side, normal, bend, variation):
    """A 3 × 4 grid retains the exact atlas corners used by the close leaf mesh."""
    axis = unit(direction)
    roll = variation.uniform(-.58, .58)
    cup = variation.uniform(.50, .87)
    twist = variation.uniform(-.68, .68)
    sign = variation.choice((-1., 1.))
    points = []
    for j in range(4):
        v = j / 3.
        # The main stem in the photograph curves from 39% to 55% of its width.
        midrib = .39 + .16 * v
        station = root + direction*v + normal*bend*np.sin(np.pi*v) + side*(2*(midrib-.39))
        # Lateral shoots alternate along the main stem. Pitch their pairs separately.
        stagger = (0., .65, -.50, .18)[j] * sign
        for u in (0., .5, 1.):
            angle = 0. if j == 0 else roll + twist*(v-.35) + stagger + (cup if u < midrib else -cup)
            rib = side*(2*(u-midrib))
            cosine = np.cos(angle)
            turned = cosine*rib + np.sin(angle)*np.cross(axis, rib) + (1-cosine)*np.dot(axis, rib)*axis
            points.append(station + turned)
    return np.array(points)


UV = np.array([(u, 1-j/3.) for j in range(4) for u in (0., .5, 1.)])
FULL = np.array([(k,k+3,k+1) if t == 0 else (k+1,k+3,k+4)
                 for k in (0,1,3,4,6,7) for t in (0,1)])
# Complete UV rectangle around a raised interior point; every edge follows the
# transparent atlas border at every distance. Keep the central ridge at low cost.
OUTLINE = [0, 2, 9, 11, 7]
FAN = np.array([(0,2,4), (2,3,4), (3,1,4), (1,0,4)])
TIP_RIDGE = [0, 2, 9, 10, 11]
RIDGE_FACES = np.array([(0,2,3), (0,3,1), (1,3,4)])


def spread_centers(centers, count):
    """Nested coverage of real branch locations; never weld two different sprays."""
    center = (centers.min(0)+centers.max(0))*.5
    scale = np.maximum(np.ptp(centers, axis=0)*.5, .01)
    cloud = (centers-center)/scale
    next_index = np.argmax(np.sum(cloud*cloud, axis=1))
    nearest = np.full(len(cloud), np.inf)
    chosen = []
    for _ in range(count):
        chosen.append(next_index)
        nearest = np.minimum(nearest, np.sum((cloud-cloud[next_index])**2, axis=1))
        next_index = np.argmax(nearest)
    return sorted(chosen)


def emit_sprays(mesh, grids, tier, outer_count):
    grids = np.asarray(grids)
    extent = np.ptp(grids.reshape(-1, 3), axis=0)
    center = grids.reshape(-1, 3).min(0) + .5*extent
    if tier == 0:
        ids = range(len(grids))
    else:
        # Keep the original outer coverage; thin the upper interior independently
        # so neither outer edges nor the new growth vanish at a detail transition.
        centers = grids.mean(1)
        ids = spread_centers(centers[:outer_count], (0,351,124,84)[tier])
        inside = spread_centers(centers[outer_count:], (0,49,21,13)[tier])
        ids.extend(outer_count+i for i in inside)
    for index in ids:
        points = grids[index]
        root = points[0] + .78*(points[1]-points[0])
        if tier:
            # Preserve opacity at distance as fewer sprays remain. Scaling about
            # the actual petiole keeps the same woody attachment across all tiers.
            scale = (1., 1.03, 1.19, 1.44)[tier]
            outline, faces = (TIP_RIDGE, RIDGE_FACES) if tier == 3 else (OUTLINE, FAN)
            nodes, uv = root + scale*(points[outline]-root), UV[outline]
        else:
            nodes, uv, faces = points, UV, FULL
        first = len(mesh.p)
        mesh.push(nodes, uv, faces)
        surface = np.array(mesh.n[first:])
        outward = unit((nodes-center)/(extent*.5) + np.array([0., .28, 0.]))
        if np.dot(surface.mean(0), outward.mean(0)) < 0:
            surface = -surface
        mesh.n[first:] = unit(.56*surface+.44*outward)
    return ids
