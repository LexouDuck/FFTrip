"""
Textures of a map state: where each polygon's texels go in the output images (the layout),
the images themselves, and the texture animations, cropped to the pixels they change.

The game's texture is one 256x1024 image of 4-bit indices; each polygon picks one of 16
palettes to colour the rectangle of texels it uses (its "region"). An output image is
described texel by texel by where its colour comes from: a palette and a source texel.
"""
import numpy as np

import fftmap

TEX_W, TEX_H = fftmap.TEX_W, fftmap.TEX_H


# --------------------------------------------------------------------------- the game's texture

def _paste_frame(indices, anim, k):
    cx, cy = anim["canvas"]
    fx, fy = anim["frame_pos"][k]
    w, h = anim["w"], anim["h"]
    if cx + w > 256 or fx + w > 256 or cy + h > 1024 or fy + h > 1024:
        return False
    indices[cy:cy + h, cx:cx + w] = indices[fy:fy + h, fx:fx + w].copy()
    return True


class TexState:
    """A map state's texture as the game shows it when the map loads (looping animations at
    their first frame), its effective palettes, and its texture animations."""

    def __init__(self, st):
        self.st = st
        base_idx = st.texture.copy()
        uv_anims, pal_anims = [], []
        for i, row in enumerate(st.tex_anims or []):
            kind = fftmap.tex_anim_kind(row)
            if kind == "uv":
                a = fftmap.uv_anim(row)
                if a["frames"] and a["frame_pos"]:
                    uv_anims.append((i, a))
                    if a["looping"]:
                        _paste_frame(base_idx, a, 0)       # what the game shows from the first frame
            elif kind == "palette":
                pal_anims.append((i, fftmap.pal_anim(row)))
        palettes = st.palettes if st.palettes is not None else np.zeros((16, 16), np.uint16)
        eff = np.array([palettes[p] for p in range(16)])
        for i, a in pal_anims:
            if a["looping"] and st.pal_anim_frames is not None and a["start"] < len(st.pal_anim_frames):
                eff[a["palette"]] = st.pal_anim_frames[a["start"]]
        self.base_idx, self.eff, self.uv_anims, self.pal_anims = base_idx, eff, uv_anims, pal_anims

    def variants(self, kind_anim):
        """(indices, palettes) of each frame of one animation."""
        i, a, kind = kind_anim
        out = []
        if kind == "uv":
            for k in range(a["frames"]):
                idx = self.base_idx.copy()
                if not _paste_frame(idx, a, k):
                    break
                out.append((idx, self.eff))
        else:
            frames = self.st.pal_anim_frames
            for k in range(a["frames"]):
                if frames is None or a["start"] + k >= len(frames):
                    break
                pals = self.eff.copy()
                pals[a["palette"]] = frames[a["start"] + k]
                out.append((self.base_idx, pals))
        return out

    def animations(self):
        return ([(i, a, "uv") for i, a in self.uv_anims] + [(i, a, "palette") for i, a in self.pal_anims])


# --------------------------------------------------------------------------- layouts

def region_keys(uv, pal):
    """Per triangle, the region of its polygon: (palette, v0, v1, u0, u1), the texels it
    draws (v1 and u1 excluded). uv: (N,k,2) atlas texel coordinates of polygons."""
    lo = np.floor(uv.min(1)).astype(int)
    hi = np.maximum(np.ceil(uv.max(1)).astype(int), lo + 1)
    return np.stack([pal, lo[:, 1], hi[:, 1], lo[:, 0], hi[:, 0]], 1)


def _rgba(pals):
    return np.stack([fftmap.palette_rgba(p) for p in pals])          # (16, 16, 4)


class OutImage:
    """One output texture: for each texel, the palette (-1: empty) and source texel its colour
    comes from, which texels polygons use, and which block it belongs to (0: texels in their
    original place, n > 0: a moved region)."""

    def __init__(self, suffix, material, h=TEX_H):
        self.suffix, self.material = suffix, material
        self.srcpal = np.full((h, TEX_W), -1, np.int16)
        yy, xx = np.mgrid[0:h, 0:TEX_W]
        self.srcv, self.srcu = yy % TEX_H, xx
        self.used = np.zeros((h, TEX_W), bool)
        self.block = np.zeros((h, TEX_W), np.int32)

    @property
    def height(self):
        return self.srcpal.shape[0]

    def colour(self, idx, pals, rect=None):
        """RGBA image (or its rectangle (v0, v1, u0, u1)) for these 1024x256 indices and 16
        palettes."""
        sl = np.s_[:, :] if rect is None else np.s_[rect[0]:rect[1], rect[2]:rect[3]]
        sp, sv, su = self.srcpal[sl], self.srcv[sl], self.srcu[sl]
        out = np.zeros(sp.shape + (4,), np.uint8)
        ok = sp >= 0
        out[ok] = _rgba(pals)[sp[ok], idx[sv[ok], su[ok]]]
        return out

    def colour_at(self, ys, xs, idx, pals):
        """RGBA of the texels (ys, xs), which must not be empty."""
        return _rgba(pals)[self.srcpal[ys, xs], idx[self.srcv[ys, xs], self.srcu[ys, xs]]]


class Layout:
    """Output images, and where each polygon region goes: place[region] = (image, du, dv)."""

    def __init__(self):
        self.images, self.place = [], {}

    def lookup(self, keys):
        """(image index, du, dv) arrays for (N,5) region keys."""
        r = np.array([self.place[tuple(k)] for k in keys.tolist()], int).reshape(-1, 3)
        return r[:, 0], r[:, 1], r[:, 2]


def palette_layout(keys):
    """One full 256x1024 texture per palette used (the whole tileset in that palette)."""
    lay = Layout()
    index = {}
    for p in sorted({int(k[0]) for k in keys}):
        img = OutImage(f"_tex{p:02d}", f"pal{p:02d}")
        img.srcpal[:] = p
        index[p] = len(lay.images)
        lay.images.append(img)
    for k in {tuple(k) for k in keys.tolist()}:
        p, v0, v1, u0, u1 = k
        img = lay.images[index[p]]
        img.used[v0:v1 + 1, u0:u1 + 1] = True             # +1: the far edge can be sampled too
        lay.place[k] = (index[p], 0, 0)
    return lay


def _merge(rects):
    """Merge overlapping (v0, v1, u0, u1) rectangles into their bounding boxes."""
    rects = [list(r) for r in rects]
    merged = True
    while merged:
        merged = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                a, b = rects[i], rects[j]
                if a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]:
                    rects[i] = [min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])]
                    del rects[j]
                    merged = True
                    break
            if merged:
                break
    return [tuple(r) for r in rects]


def _free_spot(occupied, h, w):
    """Top-left (y, x) of the first h x w rectangle with nothing in it, or None."""
    H, W = occupied.shape
    if h > H or w > W:
        return None
    sat = np.zeros((H + 1, W + 1), np.int32)
    sat[1:, 1:] = occupied.cumsum(0).cumsum(1)
    sums = sat[h:, w:] - sat[:-h, w:] - sat[h:, :-w] + sat[:-h, :-w]
    free = np.argwhere(sums == 0)
    return tuple(free[0]) if len(free) else None


def composite_layout(keys):
    """One texture for the whole map, like a tilemap with a palette per tile: every texel is
    coloured with the palette of the polygons that use it. The few regions also used with
    another palette are copied, in their own palette, into empty space (the texture grows if
    there's none left) and their polygons' UVs moved there."""
    regions = sorted({tuple(k) for k in keys.tolist()})
    votes = np.zeros((16, TEX_H, TEX_W), np.int32)
    for p, v0, v1, u0, u1 in regions:
        votes[p, v0:v1, u0:u1] += 1
    claimed = votes.any(0)
    owner = np.where(claimed, votes.argmax(0), -1)
    img = OutImage("_tex", "texture")
    img.srcpal[:] = owner
    lay = Layout()
    lay.images.append(img)
    clash = {}
    for k in regions:
        p, v0, v1, u0, u1 = k
        if (owner[v0:v1, u0:u1] == p).all():
            img.used[v0:v1 + 1, u0:u1 + 1] = True
            lay.place[k] = (0, 0, 0)
        else:
            clash.setdefault(p, []).append(k)
    occupied = claimed.copy()
    copies = []
    for p, ks in clash.items():
        for r in _merge([(v0, min(v1 + 1, TEX_H), u0, min(u1 + 1, TEX_W)) for _, v0, v1, u0, u1 in ks]):
            copies.append((p, r, [k for k in ks if r[0] <= k[1] and k[2] <= r[1] and r[2] <= k[3] and k[4] <= r[3]]))
    copies.sort(key=lambda c: -(c[1][1] - c[1][0]) * (c[1][3] - c[1][2]))
    for n, (p, (v0, v1, u0, u1), ks) in enumerate(copies, 1):
        h, w = v1 - v0, u1 - u0
        spot = _free_spot(occupied, h, w)
        if spot is None:                               # grow the texture by h rows
            spot = (img.height, 0)
            grow = OutImage("", "", h)
            for a in ("srcpal", "srcv", "srcu", "used", "block"):
                setattr(img, a, np.concatenate([getattr(img, a), getattr(grow, a)]))
            occupied = np.concatenate([occupied, np.zeros((h, TEX_W), bool)])
        y, x = spot
        img.srcpal[y:y + h, x:x + w] = p
        img.srcv[y:y + h, x:x + w] = np.arange(v0, v1)[:, None]
        img.srcu[y:y + h, x:x + w] = np.arange(u0, u1)[None, :]
        img.used[y:y + h, x:x + w] = True
        img.block[y:y + h, x:x + w] = n
        occupied[y:y + h, x:x + w] = True
        for k in ks:
            lay.place[k] = (0, x - u0, y - v0)
    # leave out the empty 256-row pages at the end
    rows = np.nonzero((img.srcpal >= 0).any(1))[0]
    h = max(256, -(-(int(rows[-1]) + 1 if len(rows) else 1) // 256) * 256)
    if h < img.height:
        for a in ("srcpal", "srcv", "srcu", "used", "block"):
            setattr(img, a, getattr(img, a)[:h])
    return lay


# --------------------------------------------------------------------------- images and animations

def _bbox(mask):
    ys, xs = np.nonzero(mask)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def render(ts, lay, want_anims=True):
    """Base RGBA image per output image, and the texture animations as
    dict(anim, kind, playback, looping, duration, image, targets=[(v0, v1, u0, u1)],
    frames=[[crop per target] per distinct frame], src=[distinct frame of each frame]):
    every frame, cropped to the rectangle(s) of texels the animation changes."""
    base = [img.colour(ts.base_idx, ts.eff) for img in lay.images]
    anims = []
    if not want_anims:
        return base, anims
    for ka in ts.animations():
        i, a, kind = ka
        variants = ts.variants(ka)
        if not variants:
            continue
        for j, img in enumerate(lay.images):
            # texels the animation may change
            cand = img.used & (img.srcpal >= 0)
            if kind == "uv":
                cx, cy = a["canvas"]
                cand &= ((img.srcu >= cx) & (img.srcu < cx + a["w"]) &
                         (img.srcv >= cy) & (img.srcv < cy + a["h"]))
            else:
                cand &= img.srcpal == a["palette"]
            ys, xs = np.nonzero(cand)
            if not len(ys):
                continue
            first = img.colour_at(ys, xs, ts.base_idx, ts.eff)
            diff = np.zeros(len(ys), bool)
            for idx, pals in variants:
                diff |= (img.colour_at(ys, xs, idx, pals) != first).any(-1)
            if not diff.any():
                continue
            changed = np.zeros(img.srcpal.shape, bool)
            changed[ys[diff], xs[diff]] = True
            targets = [_bbox(changed & (img.block == b)) for b in np.unique(img.block[changed])]
            frames, src = [], []
            for idx, pals in variants:
                crops = [img.colour(idx, pals, t) for t in targets]
                for n, f in enumerate(frames):
                    if all(np.array_equal(c, d) for c, d in zip(crops, f)):
                        src.append(n)
                        break
                else:
                    src.append(len(frames))
                    frames.append(crops)
            where = (a["canvas"], a["w"], a["h"]) if kind == "uv" else ("palette", a["palette"])
            anims.append(dict(anim=i, kind=kind, playback=a["playback"], looping=a["looping"],
                              duration=a["duration"], image=j, targets=targets, frames=frames, src=src,
                              where=where))
    return base, anims


def frame_files(name, lay, a):
    """File names of an animation's distinct frames: [[file per target] per frame]."""
    stem = f"{name}{lay.images[a['image']].suffix}_anim{a['anim']:02d}"
    parts = [""] if len(a["targets"]) == 1 else [f"_part{t}" for t in range(len(a["targets"]))]
    return [[f"{stem}{p}_frame{n:02d}.png" for p in parts] for n in range(len(a["frames"]))]
