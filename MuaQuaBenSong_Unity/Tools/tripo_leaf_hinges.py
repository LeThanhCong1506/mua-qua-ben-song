"""Extract blade hinges from the welded surface of the single-atlas Tripo banana clump."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra


def _islands(graph, selected):
    indices = np.flatnonzero(selected)
    count, labels = connected_components(graph[indices][:, indices], directed=False)
    return [indices[labels == label] for label in range(count)]


def tripo_hinges(position, triangles):
    """Return (Unity-local pivot XYZ, 2 + bend weight), with zeroes on rigid wood.

    The three pseudostems and nearly all blades are one mesh. Geodesic cuts
    separate overlapping leaves even when their outlines cross in world space.
    Thresholds are fractions of this scan's height and were measured at its whorls.
    """
    position = np.asarray(position, dtype=np.float64)
    height = np.ptp(position[:, 1])
    normalized = (position - position.min(axis=0)) / height
    _, first, welded = np.unique(np.round(normalized, 5), axis=0,
                                 return_index=True, return_inverse=True)
    welded = welded.ravel()
    points = normalized[first]
    faces = welded[np.asarray(triangles).reshape(-1, 3)]
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    graph = coo_matrix((lengths, edges.T), shape=(len(points), len(points))).tocsr()
    graph = graph + graph.T

    # The upper detached blade has its own petiole. Seed each surface at its
    # base so distance along a hanging blade keeps growing as its tip dips.
    surfaces = _islands(graph, np.ones(len(points), dtype=bool))
    bases = [part[points[part, 1] < points[part, 1].min() + .025] for part in surfaces]
    distance = dijkstra(graph, directed=False, indices=np.concatenate(bases), min_only=True)
    hinges = np.zeros((len(points), 4), dtype=np.float32)

    def assign(blade, cut):
        # Interpolate the cut on each boundary edge to locate the centre of
        # the petiole, independent of atlas splits or triangle orientation.
        inside = np.zeros(len(points), dtype=bool)
        inside[blade] = True
        a, b = edges[inside[edges[:, 0]] ^ inside[edges[:, 1]]].T
        t = (cut - distance[a]) / (distance[b] - distance[a])
        boundary = position[first[a]] + (position[first[b]] - position[first[a]]) * t[:, None]
        hinges[blade, :3] = np.median(boundary, axis=0)
        # Keep the sheath rigid for the first 1.8% of plant height; give the
        # broad end of each lamina full flex without a kink at the collar.
        start = cut + .018
        end = max(np.quantile(distance[blade], .985), start + .025)
        travel = np.clip((distance[blade] - start) / (end - start), 0., 1.)
        hinges[blade, 3] = 2. + travel * travel * (3. - 2. * travel)

    main = max(surfaces, key=len)
    on_main = np.zeros(len(points), dtype=bool)
    on_main[main] = True
    tips = []
    for cut in (.61, .31):
        for part in _islands(graph, on_main & (distance > cut)):
            tip = part[np.argmax(distance[part])]
            # The lower cut isolates the two blades of the young sucker. Its
            # pseudostem joins the large plants near the ground.
            if len(part) >= 80 and distance[tip] - cut > .065 and (cut > .5 or distance[tip] < .46):
                tips.append(tip)

    # Follow a leaf's isolated surface back toward the whorl until it would
    # merge with a different leaf. Keep the shared trunk outside both charts.
    tip_mask = np.zeros(len(points), dtype=bool)
    tip_mask[tips] = True
    assigned = set()
    for cut in np.arange(.14, .626, .012):
        for part in _islands(graph, on_main & (distance > cut)):
            seeds = part[tip_mask[part]]
            if len(seeds) == 1 and seeds[0] not in assigned:
                assign(part, cut)
                assigned.add(seeds[0])
        if len(assigned) == len(tips):
            break

    for part in surfaces:
        if part is not main:
            # Proximal section of the detached leaf follows its original stem.
            mask = np.zeros(len(points), dtype=bool)
            mask[part] = True
            for blade in _islands(graph, mask & (distance > .028)):
                if np.ptp(distance[blade]) > .065:
                    assign(blade, .028)
    return hinges[welded]
