"""Detail the BURNER skin atlas in glTF texture space, preserving its hand UVs."""

from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


U_MIN, U_MAX = .08, .92
V_MIN, V_MAX = .05, .49
WRIST_STRIPS = {"left": (.505, .517), "right": (.524, .536)}


def _rgb(values):
    return Image.fromarray(np.clip(np.rint(values), 0, 255).astype(np.uint8))


def _noise(width, height, nx, ny, seed):
    """Band-limited noise periodic around the arm, continuous across its UV seam."""
    rng = np.random.default_rng(seed)
    coarse = rng.uniform(-1, 1, (ny, nx)).astype("f4")
    wrapped = Image.fromarray(np.pad(coarse, ((0, 0), (2, 2)), mode="wrap"))
    field = wrapped.resize((width, height), Image.Resampling.BICUBIC, box=(2, 0, nx + 2, ny))
    return np.asarray(field)


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _forearm_anatomy(u, v):
    """Tendon ridges and subcutaneous vessels on the wrist-to-cuff UV cylinder."""
    def ridge(path, breadth):
        distance = (u - path + .5) % 1.0 - .5
        return np.exp(-(distance / breadth) ** 2)

    # Match the two extensor ridges and single flexor modeled into the wrist.
    # Their edges soften as each cord disappears into the forearm muscle.
    distal = _smooth((v - .036) / .13) * _smooth((.80 - v) / .38)
    tendons = distal * (
        3.5 * ridge(.41 - .05 * v, .022 + .020 * v) +
        2.9 * ridge(.59 + .07 * v, .020 + .024 * v) +
        5.0 * ridge(.10 + .025 * v, .022 + .022 * v))

    def vein(path, breadth, fork, fork_width, fade, fork_fade):
        # A tributary tapers into the same ridge, so the join never doubles in height.
        main = fade * ridge(path, breadth)
        side = fork_fade * ridge(fork, fork_width)
        height = np.maximum(main, side)
        color = np.maximum(fade * ridge(path, breadth * 1.55),
                           fork_fade * ridge(fork, fork_width * 1.55))
        return height, color

    # The palmar-side networks sit on the flanks of the flexor. One crosses
    # the UV seam, whose texture coordinates meet on the underside of the arm.
    near = .206 - .061 * np.sin(np.pi * v) + .013 * np.sin(9.6 * v)
    far = .908 + .105 * _smooth((v - .08) / .72) - .011 * np.sin(11.0 * v)
    near_fork = 1 - _smooth((v - .14) / .35)
    far_fork = 1 - _smooth((v - .25) / .31)
    near_height, near_color = vein(
        near, .011 + .004 * v, near + .074 * near_fork, .008 + .003 * v,
        _smooth((v - .060) / .13) * _smooth((.98 - v) / .23),
        .67 * _smooth((v - .15) / .15) * _smooth((.55 - v) / .16))
    far_height, far_color = vein(
        far, .012 + .003 * v, far - .065 * far_fork, .008 + .003 * v,
        _smooth((v - .075) / .18) * _smooth((1.03 - v) / .21),
        .60 * _smooth((v - .22) / .16) * _smooth((.63 - v) / .15))
    return tendons + 4.3 * near_height + 3.9 * far_height, np.maximum(near_color, far_color)


def _hair(width, height):
    rng = np.random.default_rng(19137)
    coat = Image.new("L", (width, height))
    draw = ImageDraw.Draw(coat)
    roots = Image.new("L", coat.size)
    mark = ImageDraw.Draw(roots)
    for _ in range(1500):
        u, v = rng.uniform(0, 1, 2)
        dorsal = np.sin(np.pi * u) ** 2
        if rng.random() > (.15 + .85 * dorsal) * (.20 + .80 * v):
            continue
        length = rng.uniform(.006, .025)
        drift = (.30 * np.sin(2 * np.pi * u) + rng.normal(0, .27)) * length
        x, y = u * width, v * height
        points = [(x, y), (x + (.65 * drift + .08 * length) * width, y + .43 * length * height),
                  (x + drift * width, y + length * height)]
        darkness = int(rng.uniform(45, 155))
        draw.line(points, fill=darkness, width=max(1, round(width / 1550)))
        radius = width * (.00055 + .00065 * darkness / 155)
        mark.ellipse((x-radius, y-radius, x+radius, y+radius), fill=darkness)
    def soften(layer, radius):
        return np.asarray(layer.filter(ImageFilter.GaussianBlur(radius)), dtype="f4") / 255.
    return soften(coat, max(.35, width / 3200)), soften(roots, max(.5, width / 1900))


@lru_cache(maxsize=1)
def _forearm(width, height):
    """Generate matched albedo, roughness and tangent-space normal fields for one wrap."""
    u = np.arange(width, dtype="f4")[None, :] / width
    v = np.linspace(0, 1, height, dtype="f4")[:, None]
    dorsal = np.sin(np.pi * u) ** 2
    blotch = _noise(width, height, 15, 12, 1933)
    mids = _noise(width, height, 65, 45, 1967)
    skin = _noise(width, height, 289, 205, 1961)
    grain = _noise(width, height, 525, 420, 1969)
    pores = np.clip((-skin - .27) * 1.7, 0, 1) ** 2
    follicles = _noise(width, height, 179, 137, 1949)
    freckles = np.clip((-follicles - .71) * 4.2, 0, 1) ** 2 * (.3 + dorsal * .7)
    # Pigment varies at a second scale. Irregular groups of small spots remain legible after mip filtering.
    patches = _noise(width, height, 43, 38, 8649)
    pigment = np.clip((-patches - .65 - .13 * mids) * 3.3, 0, 1) ** 2 * (.18 + .82 * dorsal)
    texture = _noise(width, height, 130, 99, 8421)
    skin_lines = np.clip(.35 - np.abs(texture + .23 * mids), 0, .35) / .35
    skin_lines *= np.clip(-.1 - mids, 0, .8) * (.28 + .72 * dorsal)

    anatomy, vessel_tint = _forearm_anatomy(u, v)

    # Broken transverse folds are confined to the inner wrist.
    folds = np.zeros_like(anatomy)
    inner = (1 - dorsal) ** 2
    for center, width_uv, phase in [(.092, .0022, .3), (.158, .0018, 2.5), (.235, .0014, 3.6)]:
        line = center + .026 * np.cos(2 * np.pi * u + phase) + .006 * np.sin(6 * np.pi * u)
        folds += inner * np.exp(-((v - line) / width_uv) ** 2) * (.60 + .40 * mids)

    hair, roots = _hair(width, height)
    shade = (7.2 * blotch + 4.3 * mids + 1.45 * grain - 4.2 * pores - 9.5 * freckles
             - 8.5 * folds - 2.8 * skin_lines)
    # Bare skin continues from the palm. Sleeve occlusion belongs to scene lighting.
    wrist = 1 - _smooth(v / .30)
    base = np.array([145, 111, 91], dtype="f4")
    color = (base + wrist[..., None] * [1.5, 1.0, 1.0] + shade[..., None] * (1 - .32 * wrist[..., None])
             + dorsal[..., None] * [3, 1, .5] + blotch[..., None] * [1.4, -.7, -1.2]
             + vessel_tint[..., None] * [-3.1, -.85, .55] + pigment[..., None] * [-11, -13, -11]
             - hair[..., None] * [46, 37, 29] - roots[..., None] * [13, 14, 12])
    rough = 173 + 5.5 * blotch + 4.5 * mids + 5 * skin + 11 * pores + 6 * folds + 6 * skin_lines - 4 * hair
    surface = np.full((height, width, 3), 255, dtype="uint8")
    # The covered end is physically inside the roll. Attenuate only indirect
    # light in this narrow region; the exposed wrist has no former-cuff band.
    from roll_first_person_sleeves import ROLL_SHIFT
    roll_boundary = (.913 - (.292 + ROLL_SHIFT)) / (.913 - (.235 + ROLL_SHIFT))
    roll_boundary += .016 * np.sin(2*np.pi*u) + .009 * np.sin(4*np.pi*u)
    under_roll = _smooth((v - roll_boundary + .035) / .135)
    cavity = 48*under_roll + 28*folds + 8*skin_lines + 2.5*pores + 3*roots
    surface[:, :, 0] = np.rint(255 - np.minimum(76, cavity)).astype("uint8")
    surface[:, :, 1] = np.rint(rough).astype("uint8")

    relief = (-.90 * pores + .19 * grain - 1.35 * folds + anatomy - .22 * freckles
              - 1.38 * skin_lines - .85 * roots + .70 * mids)
    # Match slopes at different output resolutions. The transverse slope wraps around the tube.
    dx = (np.roll(relief, -1, axis=1) - np.roll(relief, 1, axis=1)) * (.5 * width / 1720)
    dy = np.gradient(relief, axis=0) * (height / 900)
    normal = _encode_normals(-dx, -dy)
    return {"Color": _rgb(color), "Surface": Image.fromarray(surface), "Normal": normal}


def _encode_normals(x, y):
    unit = 1 / np.sqrt(1 + x * x + y * y)
    return _rgb(np.stack((x * unit, y * unit, unit), axis=-1) * 127.5 + 127.5)


def _joint_folds(source, xyz, faces, uv, size):
    """Trace short skin folds over the actual surface of each middle finger joint in bind pose."""
    from roll_first_person_sleeves import frame_data, unit

    nodes, positions = frame_data(source)
    lookup = {node: p for node, p in zip(nodes, positions)}
    hierarchy = source.doc["nodes"]
    parents = {child: i for i, n in enumerate(hierarchy) for child in n.get("children", [])}
    image = Image.new("L", size)
    draw = ImageDraw.Draw(image)
    width = max(1, round(size[0] / 1350))
    for node, center in lookup.items():
        name = hierarchy[node].get("name", "")
        if not any(d in name for d in ("Index2_", "Middle2_", "Ring2_", "Pinky2_", "Thumb2_")):
            continue
        end = lookup[hierarchy[node]["children"][0]]
        axis = unit(end - lookup[parents[node]])
        dorsal = unit(np.array([0, 1, 0]) - axis[1] * axis)
        lateral = np.cross(axis, dorsal)
        length = np.linalg.norm(end - center)
        local = faces[np.linalg.norm(xyz[faces] - center, axis=-1).min(axis=1) < length * .80]
        tri = xyz[local]
        edge1, edge2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        phase = node * 1.81
        for side, offset, strength in [(1, -.035, 190), (1, .095, 95), (-1, .01, 140)]:
            previous = None
            for angle in np.linspace(-1.08, 1.08, 29):
                # A slight asymmetric bow follows the knuckle without drawing a ring around the finger.
                bend = offset + .063 * angle**2 + .024 * np.sin(3.1 * angle + phase)
                start = center + axis * length * bend
                ray = side * dorsal * np.cos(angle) + lateral * np.sin(angle)
                cross = np.cross(ray, edge2)
                denom = np.einsum("ij,ij->i", edge1, cross)
                delta = start - tri[:, 0]
                det = np.where(np.abs(denom) > 1e-9, denom, np.inf)
                a = np.einsum("ij,ij->i", delta, cross) / det
                tail = np.cross(delta, edge1)
                b = tail @ ray / det
                distance = np.einsum("ij,ij->i", edge2, tail) / det
                hits = np.flatnonzero((a >= 0) & (b >= 0) & (a+b <= 1) &
                                      (distance > 1e-7) & (distance < .9 * length))
                if not len(hits):
                    previous = None
                    continue
                hit = hits[distance[hits].argmin()]
                pixel = np.array([1 - a[hit] - b[hit], a[hit], b[hit]]) @ uv[local[hit]]
                if previous is not None and np.linalg.norm(previous - pixel) < size[0] * .014:
                    opacity = strength * (1 - (abs(angle) / 1.10)**2) * (.84 + .16 * np.sin(3 * angle + phase))
                    draw.line([tuple(previous), tuple(pixel)], fill=round(opacity), width=width)
                previous = pixel
    return np.asarray(image.filter(ImageFilter.GaussianBlur(max(.45, size[0]/3000))), dtype="f4") / 255.


def _local_hand_occlusion(xyz, normals, faces):
    """Cosine-weighted near-field visibility measured on the character's hand mesh."""
    from scipy.spatial import cKDTree
    from roll_first_person_sleeves import unit

    # Weld UV seams for consistent normals, then cast from a small surface offset.
    points, lookup = np.unique(xyz.round(6), axis=0, return_inverse=True)
    smooth = np.zeros_like(points)
    np.add.at(smooth, lookup, normals)
    smooth = unit(smooth)
    triangles = xyz[faces]
    a, b, c = triangles.transpose(1, 0, 2)
    e1, e2 = b - a, c - a
    centers = triangles.mean(axis=1)
    radius = np.linalg.norm(triangles-centers[:,None], axis=2).max()
    reach = .009
    nearby = cKDTree(centers).query_ball_point(points, reach + radius + .0003)
    sample = np.arange(24) + .5
    disk = np.sqrt(sample / len(sample))
    phi = sample * 2.39996323
    directions = np.column_stack((disk*np.cos(phi), disk*np.sin(phi), np.sqrt(1 - disk*disk)))
    sky_blocked = np.zeros(len(points), dtype="f4")
    for i, (point, n, candidates) in enumerate(zip(points, smooth, nearby)):
        if not candidates:
            continue
        ref = [0,1,0] if abs(n[1]) < .9 else [1,0,0]
        tangent = unit(np.cross(n, ref))
        rays = directions @ np.array([tangent, np.cross(n,tangent), n])
        cross = np.cross(rays[:,None], e2[candidates])
        det = np.einsum("rfj,fj->rf", cross, e1[candidates])
        det = np.where(abs(det)>1e-10, det, np.inf)
        delta = point + .00028*n - a[candidates]
        u = np.einsum("rfj,fj->rf", cross, delta)/det
        tail = np.cross(delta, e1[candidates])
        v = (rays @ tail.T)/det
        travel = np.sum(e2[candidates]*tail, axis=1)/det
        hits = (u>=0) & (v>=0) & (u+v<=1) & (travel>.0001) & (travel<reach)
        first = np.where(hits, travel, reach).min(axis=1)
        sky_blocked[i] = np.mean((1 - first/reach)**2)
    return sky_blocked[lookup]


@lru_cache(maxsize=1)
def skin_tone_mask(source, size):
    """Project the old cuff's influence onto both UV islands of each original hand."""
    from roll_first_person_sleeves import ring_data

    attributes, faces, sides = ring_data(source)
    xyz = attributes["POSITION"]
    w, h = size
    uv = attributes["TEXCOORD_0"] * np.array([w - 1, h - 1])
    mask = np.zeros((h, w), dtype="f4")
    proximity = _local_hand_occlusion(xyz, attributes["NORMAL"], faces)
    cavity_mask = np.zeros_like(mask)
    for rig in sides.values():
        wrist = rig["wrist"]
        depth = ((xyz - wrist) @ rig["direction"]) / rig["length"]
        weights = 1 - _smooth((depth - .025) / .26)
        needed = (weights[faces].max(axis=1) > .001) | (proximity[faces].max(axis=1) > .001)
        for face in faces[(xyz[faces[:, 0], 0] * wrist[0] > 0) & needed]:
            pts = uv[face]
            x0, y0 = np.maximum(0, np.floor(pts.min(axis=0)).astype(int))
            x1, y1 = np.minimum([w - 1, h - 1], np.ceil(pts.max(axis=0)).astype(int))
            a, b, c = pts
            ab, ac = b - a, c - a
            det = ab[0] * ac[1] - ab[1] * ac[0]
            if abs(det) < 1e-7:
                continue
            yy, xx = np.ogrid[y0:y1 + 1, x0:x1 + 1]
            bx = ((xx - a[0]) * ac[1] - (yy - a[1]) * ac[0]) / det
            cx = (ab[0] * (yy - a[1]) - ab[1] * (xx - a[0])) / det
            inside = (bx >= -.001) & (cx >= -.001) & (bx + cx <= 1.001)
            t = weights[face]
            field = t[0] + bx * (t[1] - t[0]) + cx * (t[2] - t[0])
            tile = mask[y0:y1 + 1, x0:x1 + 1]
            np.maximum(tile, np.where(inside, field, 0.), out=tile)
            a0, b0, c0 = proximity[face]
            occlusion = a0 + bx*(b0-a0) + cx*(c0-a0)
            tile = cavity_mask[y0:y1 + 1, x0:x1 + 1]
            np.maximum(tile, np.where(inside, occlusion, 0.), out=tile)
    # Dilation gives the retouched UVs the same color in their bilinear and mip gutters.
    guard = max(1, round(w / 500))
    raster = Image.fromarray(np.uint8(np.rint(mask.clip(0, 1) * 255)))
    raster = raster.filter(ImageFilter.MaxFilter(2 * guard + 1)).filter(ImageFilter.GaussianBlur(guard / 3))
    cavity_image = Image.fromarray(np.uint8(np.rint(255 * cavity_mask)))
    raster.info["near_occlusion"] = cavity_image.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(.65))

    # Read folds from both authored maps. Pigment by itself is not a height feature.
    # Exclude terminal phalanges to keep the scanned nail beds and finger pads intact.
    prim = source.doc["meshes"][0]["primitives"][0]
    mat = source.doc["materials"][prim["material"]]
    def slot(info):
        index = source.doc["textures"][info["index"]]["source"]
        view = source.doc["images"][index]["bufferView"]
        return Image.open(BytesIO(source.view(view))).convert("RGB").resize(size, Image.Resampling.LANCZOS)
    albedo = slot(mat["pbrMetallicRoughness"]["baseColorTexture"]).convert("L")
    large = np.asarray(albedo.filter(ImageFilter.GaussianBlur(max(1.5, w / 255))), dtype="f4")
    small = np.asarray(albedo.filter(ImageFilter.GaussianBlur(max(.42, w / 2450))), dtype="f4")
    normal = np.asarray(slot(mat["normalTexture"]), dtype="f4")
    slopes = np.hypot(normal[..., 0] - 127.5, normal[..., 1] - 127.5)
    trough = _smooth((large - small - 1.1) / 17) * (.22 + .78 * _smooth((slopes - 3) / 21))
    joint_ids = np.array(source.doc["skins"][0]["joints"])[attributes["JOINTS_0"]]
    tips = [i for i, node in enumerate(source.doc["nodes"])
            if any(n in node.get("name", "") for n in ("Thumb3_", "Index3_", "Middle3_", "Ring3_", "Pinky3_"))]
    influence = (np.isin(joint_ids, tips) * attributes["WEIGHTS_0"]).sum(1)
    protected = Image.new("L", size)
    paint = ImageDraw.Draw(protected)
    for face in faces[influence[faces].max(axis=1) > .10]:
        paint.polygon([tuple(p) for p in uv[face]], fill=255)
    protected = protected.filter(ImageFilter.MaxFilter(2 * guard + 1)).filter(ImageFilter.GaussianBlur(guard / 2))
    eligible = (1 - np.asarray(protected, dtype="f4") / 255.) * (1 - np.asarray(raster, dtype="f4") / 255.)
    # Companion fields share the original atlas/rig. Keeping them on this mask avoids reliance on map order.
    joints = _joint_folds(source, xyz, faces, uv, size)
    raster.info["folds"] = Image.fromarray(np.rint(255 * np.maximum(trough, joints) * eligible).astype("uint8"))
    raster.info["detail_area"] = Image.fromarray(np.rint(255 * eligible).astype("uint8"))
    return raster


def _existing_hands(bitmap, semantic, wrist_mask):
    """Apply fine relief over the original scan, including its existing nail and crease detail."""
    width, height = bitmap.size
    y0, y1 = round(.55 * height), round(.875 * height)
    original = bitmap.crop((0, y0, width, y1))
    pixels = np.asarray(original, dtype="f4")
    weight = (np.asarray(wrist_mask.crop((0, y0, width, y1)), dtype="f4") / 255.
              if wrist_mask is not None else np.zeros((y1 - y0, width), dtype="f4"))
    fine = _noise(width, y1 - y0, 530, 165, 812)
    pores = np.clip((-fine - .36) * 1.8, 0, 1) ** 2
    mid = _noise(width, y1 - y0, 90, 64, 8783)
    def field(key):
        saved = wrist_mask.info.get(key) if wrist_mask is not None else None
        return np.asarray(saved.crop((0, y0, width, y1)), dtype="f4") / 255. if saved is not None else 0.
    folds, area = field("folds"), field("detail_area")
    if semantic == "Color":
        # Skin relief is a luminance change. Existing pigmentation and nail color are retained.
        grey = np.asarray(original.convert("L"), dtype="f4")
        broad = np.asarray(original.convert("L").filter(ImageFilter.GaussianBlur(max(1., width / 390))), dtype="f4")
        delta = .105 * np.clip(grey - broad, -38, 38) + .85 * fine - 2.1 * pores
        # Remove the old sleeve's baked shadow in low frequencies. Soften the abrupt baked
        # line on its UV border without desaturating fingers, nails or the rest of the palm.
        broad_rgb = np.asarray(original.filter(ImageFilter.GaussianBlur(max(1., width / 620))), dtype="f4")
        residual = np.clip(pixels - broad_rgb, -7, 7)
        uncovered = np.array([149, 114, 94], dtype="f4") + .12 * (broad_rgb - [149, 114, 94]) + .70 * residual
        shading = delta - 11 * folds + area * (2.7 * mid + .6 * fine - 1.25 * pores)
        edited = _rgb(pixels + weight[..., None] * (uncovered - pixels) + shading[..., None])
    elif semantic == "Surface":
        # Short-radius mesh visibility captures the webbing between the fingers.
        # Small scanned and authored creases supply the sub-triangle cavities.
        pixels[..., 0] = 255 - np.minimum(76, 105*field("near_occlusion") + 36*folds + 2.5*area*pores)
        pixels[..., 1] += (weight * .78 * (172 - pixels[..., 1]) + 3 * fine + 7 * pores
                           + area * (3.2 * mid + 2.5 * pores) + 12 * folds)
        edited = _rgb(pixels)
    else:
        nx, ny, nz = (pixels / 127.5 - 1).transpose(2, 0, 1)
        relief = -.48 * pores + .13 * fine - 1.65 * folds + area * (.72 * mid - .12 * pores)
        dy, dx = np.gradient(relief)
        slope = max(.125, width / 2048)
        nz = np.maximum(.18, nz)
        # Low-frequency shading from the former cuff faces no longer corresponds to this wrist.
        retention = 1 - .73 * weight
        edited = _encode_normals(retention * nx / nz - slope * dx, retention * ny / nz - slope * dy)
    bitmap.paste(edited, (0, y0))


def detail_skin(bitmap, semantic, wrist_mask=None):
    """Return a detailed RGB atlas for the Color, Surface or Normal slot of the skin material."""
    if semantic not in ("Color", "Surface", "Normal"):
        raise ValueError(f"Unknown skin texture semantic {semantic!r}")
    result = bitmap.convert("RGB")
    if semantic == "Surface":
        # A glTF metallic/roughness source need not contain authored red AO.
        result = Image.merge("RGB", (Image.new("L", result.size, 255), result.getchannel("G"), result.getchannel("B")))
    width, height = result.size
    x0, x1 = (round(u * (width - 1)) for u in (U_MIN, U_MAX))
    y0, y1 = (round(v * (height - 1)) for v in (V_MIN, V_MAX))
    tile = np.asarray(_forearm(x1 - x0, y1 - y0 + 1)[semantic])
    margin = max(1, round(width / 340))
    # Pad all boundaries for bilinear/mipmap filtering. The right endpoint repeats the left UV.
    guarded = np.pad(tile, ((0, 0), (margin, margin + 1), (0, 0)), mode="wrap")
    guarded = np.pad(guarded, ((margin, margin), (0, 0), (0, 0)), mode="edge")
    result.paste(Image.fromarray(guarded), (x0 - margin, y0 - margin))
    _existing_hands(result, semantic, wrist_mask)
    return result


def bridge_wrists(bitmap, wrist_rings):
    """Blend each original cut edge to the shared wrap, respecting discontinuous hand UV islands."""
    result = bitmap.copy()
    pixels = np.asarray(bitmap)
    h, w = pixels.shape[:2]
    x0, x1 = (round(u * (w - 1)) for u in (U_MIN, U_MAX))
    us = np.linspace(U_MIN, U_MAX, x1 - x0 + 1)
    arm = pixels[round(.075 * (h - 1)), x0:x1 + 1].astype("f4")
    for side, vs in WRIST_STRIPS.items():
        segments = np.asarray(wrist_rings[side]).reshape(-1, 2, 3)
        index = np.searchsorted(segments[:, 1, 0], us, side="left").clip(0, len(segments) - 1)
        a, b = segments[index, 0], segments[index, 1]
        t = np.clip((us - a[:, 0]) / np.maximum(1e-8, b[:, 0] - a[:, 0]), 0, 1)
        uv = (a[:, 1:] * (1 - t[:, None]) + b[:, 1:] * t[:, None]) * [w - 1, h - 1]
        ix, iy = uv.astype(int).T
        fx, fy = (uv % 1).T[:, :, None]
        edge = ((pixels[iy, ix] * (1 - fx) + pixels[iy, ix + 1] * fx) * (1 - fy)
                + (pixels[iy + 1, ix] * (1 - fx) + pixels[iy + 1, ix + 1] * fx) * fy)
        y0, y1 = (round(v * (h - 1)) for v in vs)
        blend = _smooth(np.linspace(0, 1, y1 - y0 + 1))[:, None, None]
        strip = _rgb(edge * (1 - blend) + arm * blend)
        margin = max(1, round(h / 720))
        padded = np.pad(np.asarray(strip), ((margin, margin), (0, 0), (0, 0)), mode="edge")
        padded = np.pad(padded, ((0, 0), (margin, margin), (0, 0)), mode="edge")
        result.paste(Image.fromarray(padded), (x0 - margin, y0 - margin))
    return result
