"""Give the twig and its attached blade coincident vertices on the curved tree mesh."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def pin_stems(vertices, triangles, chart_size):
    vertices = np.asarray(vertices, dtype='<f4').copy()
    wood = vertices[:, 8] < 0
    petioles, owners = np.unique(vertices[~wood, 4:6], axis=0, return_inverse=True)
    existing = np.unique(vertices[wood, :2], axis=0)
    # Most traced bases are within a few pixels of an existing stalk vertex.
    # Reuse those vertices and reserve subdivision for visibly wider gaps.
    dist = np.linalg.norm((petioles[:, None]-existing)*chart_size, axis=2)
    split_cost = 3.5
    choices = np.column_stack((dist, np.full((len(petioles), len(petioles)), split_cost)))
    _, choices = linear_sum_assignment(choices)
    unresolved = []
    blade_indices = np.flatnonzero(~wood)
    for i, choice in enumerate(choices):
        if choice >= len(existing):
            unresolved.append(petioles[i])
            continue
        selected = blade_indices[owners == i]
        delta = existing[choice]-petioles[i]
        vertices[selected, :2] += delta
        vertices[selected, 6:8] += delta
        vertices[selected, 4:6] = existing[choice]
        # Root shader coordinates must be bit-identical to its woody counterpart.
        roots = selected[vertices[selected, 8] == 0]
        vertices[roots, :2] = existing[choice]
    blades = triangles[~wood[triangles[:, 0]]]
    stems = triangles[wood[triangles[:, 0]]].tolist()
    rows = list(vertices)

    for petiole in unresolved:
        # An attachment can land on the common edge of two triangles, including
        # the open end of a ribbon. Split both faces so the contact survives wind.
        point = petiole.astype(float)
        found = False
        refined = []
        shared_edges = {}
        for face in stems:
            marks = np.array([rows[i] for i in face], dtype=float)
            xy = marks[:, :2]
            close = np.max(np.abs(xy-point), axis=1) < 2e-7
            if close.any():
                rows[face[np.flatnonzero(close)[0]]][:2] = petiole
                refined.append(face)
                found = True
                continue
            u, v = np.linalg.solve((xy[1:]-xy[0]).T, point-xy[0])
            weights = np.array([1.-u-v, u, v])
            if weights.min() < -2e-5:
                refined.append(face)
                continue
            found = True
            k = int(np.argmin(weights))
            a, b = (k+1) % 3, (k+2) % 3
            edge = tuple(sorted((face[a], face[b]))) if weights[k] < 2e-5 else None
            index = shared_edges.get(edge)
            if index is None:
                index = len(rows)
                mark = np.asarray(weights @ marks, dtype='<f4')
                mark[:2] = petiole
                mark[8] = -1
                rows.append(mark)
                if edge is not None:
                    shared_edges[edge] = index
            if edge is not None:
                refined.extend(([face[k], face[a], index], [face[k], index, face[b]]))
            else:
                refined.extend([face[i], face[(i+1) % 3], index] for i in range(3))
        if not found:
            raise ValueError(f'No twig surface at petiole {point}')
        stems = refined

    return np.asarray(rows, dtype='<f4'), np.concatenate((np.asarray(stems, dtype='<u2'), blades))
