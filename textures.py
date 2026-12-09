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
            anims.append(dict(anim=i, kind=kind, playback=a["playback"], looping=a["looping"],
                              duration=a["duration"], image=j, targets=targets, frames=frames, src=src))
    return base, anims


def frame_files(name, lay, a):
    """File names of an animation's distinct frames: [[file per target] per frame]."""
    stem = f"{name}{lay.images[a['image']].suffix}_anim{a['anim']:02d}"
    parts = [""] if len(a["targets"]) == 1 else [f"_part{t}" for t in range(len(a["targets"]))]
    return [[f"{stem}{p}_frame{n:02d}.png" for p in parts] for n in range(len(a["frames"]))]
