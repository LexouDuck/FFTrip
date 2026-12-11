"""
Texture animations in the glTF (--gltf-texture-animations), with the KHR_texture_transform
and KHR_animation_pointer extensions.

glTF can't change a texture's pixels over time, but it can move where a material samples
it. So each part of the texture that animations change (an "area": a target rectangle, or
overlapping ones merged) gets a material of its own, whose image is a sheet of every look
the area takes on (slot 0, top left = its look in the main texture, then the others, in
rows, in a grid about as wide as high; each look with a border of the texels around the
area, for samples right on its edge). The polygons are cut along the areas' edges in texture space: the pieces inside
an area use its material, with texture coordinates into slot 0, and the animations move
the material's texture offset from slot to slot (STEP interpolation).

Several animations can change the same area (a gate's opening and closing, a palette
animation over a UV-animated one): a slot shows them together, each pasting over the
texture only the texels it changes.

Viewers that don't know the extensions show slot 0, which is the main texture: the model
looks as it does without them.
"""
import numpy as np

TEX_TRANSFORM = "KHR_texture_transform"
ANIM_POINTER = "KHR_animation_pointer"
EPS = 1e-3                   # in texels: texture coordinates are float32, and a bit off


def _areas(anims, image):
    """Rectangles (v0, v1, u0, u1) of the texels the animations of one image change,
    overlapping ones merged (until no two overlap), with the animations changing each."""
    rects = [([v0, v1, u0, u1], {a["anim"]}) for a in anims if a["image"] == image
             for (v0, v1, u0, u1) in a["targets"]]
    merged = True
    while merged:
        merged = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                (a, sa), (b, sb) = rects[i], rects[j]
                if a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]:
                    rects[i] = ([min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])], sa | sb)
                    del rects[j]
                    merged = True
                    break
            if merged:
                break
    return sorted(([tuple(r), s] for r, s in rects), key=lambda x: (x[0][0], x[0][2]))


def _split(poly, axis, c, keep_above):
    """Cuts a convex polygon (list of vertex rows: pos 3, nrm 3, texel uv 2) by the line
    uv[axis] = c: (part on the kept side, part on the other side), either may be empty."""
    col = 6 + axis
    s = np.array([v[col] - c for v in poly]) * (1 if keep_above else -1)
    if (s >= -EPS).all():
        return poly, []
    if (s <= EPS).all():
        return [], poly
    side = np.where(s > EPS, 1, np.where(s < -EPS, -1, 0))     # 0: on the line, in both
    keep, rest = [], []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        sp, sq = s[i], s[(i + 1) % n]
        if side[i] >= 0:
            keep.append(p)
        if side[i] <= 0:
            rest.append(p)
        if side[i] * side[(i + 1) % n] < 0:
            x = p + (q - p) * (sp / (sp - sq))
            x[col] = c
            keep.append(x)
            rest.append(x)
    return keep, rest


def _area3(poly):
    if len(poly) < 3:
        return 0.0
    p = np.array([v[:3] for v in poly])
    return np.linalg.norm(np.cross(p[1:-1] - p[0], p[2:] - p[0]).sum(0)) / 2


def _cut(prim, rect, size):
    """Splits a primitive's triangles into those inside rect (texel space) and the rest,
    cutting the ones that cross its edges. Returns (inside, outside) as lists of triangles,
    each a (3, 8) array: position, normal, texel uv; or None if no triangle reaches it."""
    v0, v1, u0, u1 = rect
    rows = np.concatenate([prim["pos"], prim["nrm"], prim["uv"] * size], 1)
    tris = rows[prim["tris"]]                                    # (n, 3, 8)
    lo, hi = tris[:, :, 6:].min(1), tris[:, :, 6:].max(1)
    inside = (lo[:, 0] >= u0 - EPS) & (hi[:, 0] <= u1 + EPS) & (lo[:, 1] >= v0 - EPS) & (hi[:, 1] <= v1 + EPS)
    apart = (hi[:, 0] <= u0 + EPS) | (lo[:, 0] >= u1 - EPS) | (hi[:, 1] <= v0 + EPS) | (lo[:, 1] >= v1 - EPS)
    if apart.all():
        return None
    ins, outs = list(tris[inside]), list(tris[~inside & apart])
    for tri in tris[~inside & ~apart]:
        rest = [r.copy() for r in tri]
        for axis, c, above in ((0, u0, True), (0, u1, False), (1, v0, True), (1, v1, False)):
            rest, out = _split(rest, axis, c, above)
            outs += _fan(out)
            if not rest:
                break
        ins += _fan(rest)
    return ins, outs


def _fan(poly):
    if _area3(poly) < 1e-12:
        return []
    out = []
    for i in range(1, len(poly) - 1):
        t = np.array([poly[0], poly[i], poly[i + 1]])
        if np.linalg.norm(np.cross(t[1, :3] - t[0, :3], t[2, :3] - t[0, :3])) > 1e-12:
            out.append(t)
    return out


def _grid(n, h, w):
    """(columns, rows) for n slots of h x w texels, about as wide as high."""
    best = None
    for c in range(1, n + 1):
        r = -(-n // c)
        side = max(c * w, r * h)
        if best is None or side < best[0]:
            best = (side, c, r)
    return best[1], best[2]


def _prim(tris, material, size, rect=None, grid=(1, 1)):
    t = np.array(tris).reshape(-1, 8)
    nrm = t[:, 3:6]
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    uv = t[:, 6:8]
    if rect is None:
        uv = uv / size
    else:
        v0, v1, u0, u1 = rect
        uv = np.stack([(uv[:, 0] - u0 + 1) / ((u1 - u0 + 2) * grid[0]),
                       (uv[:, 1] - v0 + 1) / ((v1 - v0 + 2) * grid[1])], 1)
    return dict(material=material, pos=t[:, :3], nrm=nrm, uv=uv,
                tris=np.arange(len(t), dtype=np.int64).reshape(-1, 3))


def states(a, length, start=None):
    """Distinct frame an animation shows at each frame 0..length of a clip, -1 for none (the
    main texture): a looping one runs from 0, an event one (start given) from `start`,
    staying on its last frame."""
    t = np.arange(length + 1)
    seq, d = np.array(a["seq"]), a["duration"]
    if a["looping"]:
        return seq[(t // d) % len(seq)]
    if start is None:
        return np.full(length + 1, -1)
    k = (t - start) // d
    k = k % len(seq) if a["playback"] == "trigger-loop" else np.minimum(k, len(seq) - 1)
    return np.where(t >= start, seq[np.maximum(k, 0)], -1)


def split_model(model, base, anims, clips, sheet_name):
    """The model with texture-animated areas on materials of their own, and its animations
    replaced by `clips`: [dict(name, frames, channels (as model.animations), tex={animation:
    states at each frame})], their `tex` becoming {material: (key frames, texture offsets)}. anims: the playable texture animations (textures.render's, with
    `seq`). base: the main texture of each image. sheet_name(image, anims, part) names a
    sheet's PNG. Returns a new export.Ripped."""
    import export
    by_image = {}
    for k, m in model.materials.items():
        if isinstance(k, tuple) and m["texture"] is not None:
            by_image[k[1]] = k
    amap = {a["anim"]: a for a in anims}
    materials = dict(model.materials)
    areas = []                                                   # (image key, rect, material key)
    for image, mkey in sorted(by_image.items()):
        for rect, ids in _areas(anims, image):
            areas.append(dict(image=image, rect=rect, key=("sheet", image, rect), ids=sorted(ids)))
    # every look of every area over all clips, and which slot each clip shows when
    for ar in areas:
        v0, v1, u0, u1 = ar["rect"]
        img = base[ar["image"]]
        main = img[v0:v1, u0:u1]
        order = sorted(ar["ids"], key=lambda i: (not amap[i]["looping"], i))
        looks, index = [main], {main.tobytes(): 0}
        cache = {}
        ar["clips"] = []
        for clip in clips:
            st = np.stack([clip["tex"].get(i, np.full(clip["frames"] + 1, -1)) for i in order], 1)
            change = np.nonzero(np.any(st[1:] != st[:-1], 1))[0] + 1
            times = np.concatenate([[0], change])
            slots = []
            for t in times:
                combo = tuple(st[t])
                if combo not in cache:
                    look = main.copy()
                    for i, f in zip(order, combo):
                        if f < 0:
                            continue
                        a = amap[i]
                        for (tv0, tv1, tu0, tu1), crop in zip(a["targets"], a["frames"][f]):
                            if tv0 >= v0 and tv1 <= v1 and tu0 >= u0 and tu1 <= u1:
                                was = img[tv0:tv1, tu0:tu1]
                                diff = np.any(crop != was, -1)
                                look[tv0 - v0:tv1 - v0, tu0 - u0:tu1 - u0][diff] = crop[diff]
                    b = look.tobytes()
                    if b not in index:
                        index[b] = len(looks)
                        looks.append(look)
                    cache[combo] = index[b]
                slots.append(cache[combo])
            ar["clips"].append((times, np.array(slots)))
        ar["slots"] = len(looks)
        h, w = v1 - v0 + 2, u1 - u0 + 2
        c, r = ar["grid"] = _grid(len(looks), h, w)
        around = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")[v0:v1 + 2, u0:u1 + 2]
        sheet = np.zeros((h * r, w * c, 4), np.uint8)
        for n, look in enumerate(looks):
            y, x = (n // c) * h, (n % c) * w
            sheet[y:y + h, x:x + w] = around
            sheet[y + 1:y + h - 1, x + 1:x + w - 1] = look
        src = model.materials[by_image[ar["image"]]]
        materials[ar["key"]] = dict(src, texture=sheet, slots=len(looks))
    # the polygons, cut along the areas' edges
    objects = []
    for oname, prims in model.objects:
        out = []
        for p in prims:
            k = p["material"]
            mine = [ar for ar in areas if isinstance(k, tuple) and ar["image"] == k[1]]
            if not mine:
                out.append(p)
                continue
            size = np.array([base[k[1]].shape[1], base[k[1]].shape[0]], float)
            rest = p
            for ar in mine:
                cut = _cut(rest, ar["rect"], size)
                if cut is None:
                    continue
                ins, outs = cut
                if ins:
                    out.append(_prim(ins, ar["key"], size, ar["rect"], ar["grid"]))
                rest = _prim(outs, k, size) if outs else None
                if rest is None:
                    break
            if rest is not None:
                out.append(rest)
        objects.append((oname, out))
    used = {p["material"] for _, prims in objects for p in prims}
    named = {}
    for ar in areas:
        if ar["key"] in used:
            named.setdefault((ar["image"], tuple(ar["ids"])), []).append(ar)
    for (image, ids), same in named.items():
        for n, ar in enumerate(same):
            f = sheet_name(image, list(ids), n if len(same) > 1 else None)
            materials[ar["key"]].update(name=f[:-4], file=f)
    animations = []
    for c, clip in enumerate(clips):
        tex = {}
        for ar in areas:
            if ar["key"] not in used:
                continue
            times, slots = ar["clips"][c]
            if len(slots) > 1 or slots[0] != 0:
                cols, rows = ar["grid"]
                tex[ar["key"]] = (times, np.stack([slots % cols / cols, slots // cols / rows], 1))
        animations.append(dict(clip, tex=tex))
    materials = {k: m for k, m in materials.items() if k in used or not isinstance(k, tuple) or k[0] != "sheet"}
    return export.Ripped(model.name, materials, objects, model.extras, model.rig, animations)
