#!/usr/bin/env python3
"""
fftrip - batch ripper for the 3D maps of Final Fantasy Tactics (PS1).

Reads the MAP directory of the disc (GNS index files, mesh files, texture files) and writes
one folder per map with the map in glTF (.gltf + .bin), COLLADA (.dae) and Wavefront OBJ
(.obj + .mtl), textures as PNG, plus a manifest.tsv. Other states of a map (night, other
room arrangements, weather) that look different are written next to it with a suffix.

    python fftrip.py "Final Fantasy Tactics.cue" -o fft_maps
    python fftrip.py "Final Fantasy Tactics.bin" -o fft_maps --only 1,56
    python fftrip.py path/to/MAP -o fft_maps                 # an extracted MAP folder
    python fftrip.py "Final Fantasy Tactics.cue" --dump MAP   # just copy the MAP folder out
"""
import argparse
import csv
import hashlib
import os
import re
import sys
import tempfile

import numpy as np

import export
import fftmap
from fftmap import state_label, state_name

HERE = os.path.dirname(os.path.abspath(__file__))
UNIT = 28            # game units per tile side; --scale default makes a tile 1 m wide


def safe(s):
    s = re.sub(r"[^\w\-]+", "_", s).strip("_")
    return s or "unnamed"


def load_names(path=os.path.join(HERE, "map_names.tsv")):
    names = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                num, _, name = line.rstrip("\n").partition("\t")
                if num.strip().isdigit():
                    names[int(num)] = name.strip()
    return names


# --------------------------------------------------------------------------- input sources

class DiscSource:
    """The MAP directory of a disc image; files are found by the LBA the GNS gives."""

    def __init__(self, path, tmpdir):
        import ecm
        from discimage import DiscImage, bin_from_cue
        src = path
        if path.lower().endswith(".cue"):
            src = bin_from_cue(path)
            if not os.path.exists(src) and os.path.exists(src + ".ecm"):
                src += ".ecm"
            elif not os.path.exists(src):
                raise SystemExit(f"{path} refers to {os.path.basename(src)}, which doesn't exist next to it")
        if ecm.is_ecm(src):
            decoded = os.path.join(tmpdir, safe(os.path.basename(src)) + ".bin")
            name = os.path.basename(src)

            def progress(done, total):
                print(f"\r  decoding {name}: {100 * done // max(total, 1)}%", end="", flush=True)

            try:
                ecm.decode(src, decoded, progress=progress)
            except ecm.ECMError as e:
                raise SystemExit(f"\n{e}")
            print(f"\r  decoding {name}: done, checksum OK", flush=True)
            src = decoded
        self.disc = DiscImage(src)
        try:
            entries = self.disc.listdir("MAP")
        except FileNotFoundError:
            raise SystemExit(f"{path}: no MAP directory on this disc - is it Final Fantasy Tactics?")
        self.files = {n.upper(): (lba, size) for n, lba, size, d in entries if not d}
        self.by_lba = {lba: (n, size) for n, (lba, size) in self.files.items()}
        self.disc_sectors = os.path.getsize(self.disc.path) // self.disc.sector_size

    def gns_files(self):
        return sorted(n for n in self.files if n.endswith(".GNS"))

    def read_name(self, name):
        lba, size = self.files[name]
        return self.disc.read(lba, size)

    def read_resource(self, r):
        for lba in (r.lba, r.lba & 0xFFFF):      # GaneshaDx only reads the low 16 bits
            if lba in self.by_lba:
                r.filename, size = self.by_lba[lba]
                return self.disc.read(lba, size)
        if 0 < r.size < 4 << 20 and r.lba + r.size // 2048 <= self.disc_sectors:
            r.filename = f"LBA {r.lba}"
            return self.disc.read(r.lba, r.size)
        return None

    def all_files(self):
        """(name, lba, data) of every file of the MAP directory."""
        for n in sorted(self.files):
            yield n, self.files[n][0], self.read_name(n)


class FolderSource:
    """An extracted MAP folder. Files are matched to GNS rows through lba.tsv (written by
    --dump) when present, else the way GaneshaDx does it: a map's files MAPnnn.<number> in
    increasing number order belong to its GNS rows in increasing LBA order."""

    def __init__(self, path):
        self.path = path
        self.names = {n.upper(): n for n in os.listdir(path)}
        self.by_lba = {}
        tsv = self.names.get("LBA.TSV")
        if tsv:
            with open(os.path.join(path, tsv), encoding="utf-8") as f:
                for row in csv.reader(f, delimiter="\t"):
                    if len(row) >= 2 and row[1].isdigit():
                        self.by_lba[int(row[1])] = row[0].upper()
        self._guess = {}

    def gns_files(self):
        return sorted(n for n in self.names if n.endswith(".GNS"))

    def read_name(self, name):
        with open(os.path.join(self.path, self.names[name]), "rb") as f:
            return f.read()

    def prepare(self, gns_name, resources):
        if self.by_lba:
            return
        stem = gns_name[:-4]
        files = [n for _, n in sorted((int(n.rsplit(".", 1)[1]), n) for n in self.names
                                      if n.startswith(stem + ".") and n.rsplit(".", 1)[1].isdigit())]
        lbas = sorted({r.lba for r in resources})
        if len(files) != len(lbas):
            print(f"  {gns_name}: {len(lbas)} files listed but {len(files)} found; "
                  "can't match them up without lba.tsv", file=sys.stderr)
            return
        # textures (always 131072 bytes) and meshes are matched separately, each in order
        tex_lbas = sorted({r.lba for r in resources if r.type == fftmap.T_TEXTURE})
        is_tex = {n: os.path.getsize(os.path.join(self.path, self.names[n])) == fftmap.TEX_SIZE for n in files}
        tex_files = [n for n in files if is_tex[n]]
        if len(tex_files) == len(tex_lbas):
            self._guess.update(zip(tex_lbas, tex_files))
            self._guess.update(zip([l for l in lbas if l not in tex_lbas], [n for n in files if not is_tex[n]]))
        else:
            self._guess.update(zip(lbas, files))

    def read_resource(self, r):
        n = self.by_lba.get(r.lba) or self._guess.get(r.lba)
        if n is None or n not in self.names:
            return None
        r.filename = n
        return self.read_name(n)


def dump(source, dest):
    os.makedirs(dest, exist_ok=True)
    rows = []
    for name, lba, data in source.all_files():
        with open(os.path.join(dest, name), "wb") as f:
            f.write(data)
        rows.append(f"{name}\t{lba}\t{len(data)}")
    with open(os.path.join(dest, "lba.tsv"), "w", newline="\n") as f:
        f.write("# file\tlba\tsize\n" + "\n".join(rows) + "\n")
    print(f"{len(rows)} files written to {dest} (with lba.tsv)")


# --------------------------------------------------------------------------- geometry

def _triangulate(pos, quads):
    """Corner index triples of each polygon's triangles: (0,1,2) and, for quads, (1,3,2)."""
    return [(0, 1, 2), (1, 3, 2)] if quads else [(0, 1, 2)]


class PolyGroups:
    """All triangles of one mesh part in view space (-x, -y, z), before orientation."""

    def __init__(self, polys, xform):
        tex_pos, tex_nrm, tex_uv, tex_pal = [], [], [], []
        black_pos = []
        for pos, nrm, uv, pal, page in ((polys.tt_pos, polys.tt_nrm, polys.tt_uv, polys.tt_pal, polys.tt_page),
                                        (polys.tq_pos, polys.tq_nrm, polys.tq_uv, polys.tq_pal, polys.tq_page)):
            if not len(pos):
                continue
            atlas = uv.astype(np.float64)
            atlas[:, :, 1] += page[:, None] * 256
            for tri in _triangulate(pos, pos.shape[1] == 4):
                tex_pos.append(pos[:, tri])
                tex_nrm.append(nrm[:, tri])
                tex_uv.append(atlas[:, tri])
                tex_pal.append(pal)
        for pos in (polys.ut_pos, polys.uq_pos):
            if len(pos):
                for tri in _triangulate(pos, pos.shape[1] == 4):
                    black_pos.append(pos[:, tri])
        flip = np.array([-1.0, -1.0, 1.0])

        def cat(lst, shape):
            return np.concatenate(lst) if lst else np.zeros(shape)

        self.tex_pos = cat(tex_pos, (0, 3, 3)) * flip
        self.tex_nrm = cat(tex_nrm, (0, 3, 3)) * flip
        self.tex_uv = cat(tex_uv, (0, 3, 2))           # texel coordinates in the 256x1024 atlas
        self.tex_pal = cat(tex_pal, (0,)).astype(int)
        self.black_pos = cat(black_pos, (0, 3, 3)) * flip
        if xform is not None:
            m, t = xform
            self.tex_pos = self.tex_pos @ m.T + t
            self.black_pos = self.black_pos @ m.T + t
            r = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)   # rotation part
            self.tex_nrm = self.tex_nrm @ r.T

    def votes(self):
        """+1 / -1 / 0 per textured triangle: does the (0,1,2) winding's right-hand normal agree
        with the normals stored in the file?"""
        geo = np.cross(self.tex_pos[:, 1] - self.tex_pos[:, 0], self.tex_pos[:, 2] - self.tex_pos[:, 0])
        return np.sign(np.einsum("ij,ij->i", geo, self.tex_nrm.sum(1)))


def _face_normals(pos):
    n = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(ln > 0, n / np.maximum(ln, 1e-12), [0.0, 1.0, 0.0])


def _weld(pos, nrm, uv):
    """Corner arrays (T,3,k) -> unique vertices + triangle indices."""
    key = np.concatenate([pos.reshape(-1, 3), nrm.reshape(-1, 3), uv.reshape(-1, 2)], 1)
    key = np.round(key, 6)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    return dict(pos=uniq[:, :3], nrm=uniq[:, 3:6], uv=uniq[:, 6:8],
                tris=inv.reshape(-1, 3).astype(np.uint32))


def cutout_flags(uv, pal, holes):
    """Per textured triangle: does the texture area it uses have transparent texels?
    uv: (T,3,2) atlas texel coordinates, holes: (16, 1025, 257) summed-area tables of the
    transparent texels of each palette."""
    lo = np.floor(uv.min(1)).astype(int)
    hi = np.ceil(uv.max(1)).astype(int)
    hi = np.maximum(hi, lo + 1)                    # the far edge's texels aren't drawn
    u0, v0 = np.clip(lo[:, 0], 0, 256), np.clip(lo[:, 1], 0, 1024)
    u1, v1 = np.clip(hi[:, 0], 0, 256), np.clip(hi[:, 1], 0, 1024)
    n = holes[pal, v1, u1] - holes[pal, v0, u1] - holes[pal, v1, u0] + holes[pal, v0, u0]
    return n > 0


def build_part(g, default_sign, scale, sides="auto", holes=None):
    """Primitives {material key: prim} of one mesh part, wound counter-clockwise around the
    normal stored for each polygon (polygons without a usable normal follow the map's majority).
    Textured keys are ("pal", palette, double-sided): with sides="auto", polygons whose texture
    has see-through texels (fences, gates, foliage) are double-sided, the others single-sided."""
    prims = {}
    if len(g.tex_pos):
        v = g.votes()
        flip = np.where(v == 0, default_sign, v) < 0
        pos, nrm, uv = g.tex_pos.copy(), g.tex_nrm.copy(), g.tex_uv.copy()
        for a in (pos, nrm, uv):
            a[flip] = a[flip][:, [0, 2, 1]]
        fn = _face_normals(pos)
        ln = np.linalg.norm(nrm, axis=2, keepdims=True)
        nrm = np.where(ln > 1e-6, nrm / np.maximum(ln, 1e-12), fn[:, None, :])
        uvn = uv / np.array([256.0, 1024.0])
        if sides == "auto" and holes is not None:
            two = cutout_flags(g.tex_uv, g.tex_pal, holes)
        else:
            two = np.full(len(g.tex_pal), sides == "double")
        for p in np.unique(g.tex_pal):
            for ds in (False, True):
                sel = (g.tex_pal == p) & (two == ds)
                if sel.any():
                    prims[("pal", int(p), ds)] = _weld(pos[sel] * scale, nrm[sel], uvn[sel])
    if len(g.black_pos):
        pos = g.black_pos.copy()
        if default_sign < 0:
            pos = pos[:, [0, 2, 1]]
        fn = np.repeat(_face_normals(pos)[:, None, :], 3, 1)
        prims["black"] = _weld(pos * scale, fn, np.zeros(pos.shape[:2] + (2,)))
    return prims


# --------------------------------------------------------------------------- textures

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
        eff = {p: palettes[p] for p in range(16)}
        for i, a in pal_anims:
            if a["looping"] and st.pal_anim_frames is not None and a["start"] < len(st.pal_anim_frames):
                eff[a["palette"]] = st.pal_anim_frames[a["start"]]
        self.base_idx, self.eff, self.uv_anims, self.pal_anims = base_idx, eff, uv_anims, pal_anims

    def holes(self):
        """Summed-area tables (16, 1025, 257) of each palette's transparent texels."""
        out = np.zeros((16, 1025, 257), np.int32)
        for p in range(16):
            mask = (np.asarray(self.eff[p]) == 0)[self.base_idx]
            out[p, 1:, 1:] = mask.cumsum(0).cumsum(1)
        return out


def texture_sets(ts, used_pals, uv_boxes, want_frames):
    """Base RGBA texture per used palette, texture-animation frames
    [(palette, anim index, frame, rgba)] (a frame identical to an earlier one is left out), and
    the animations [dict(palette, anim, kind, playback, looping, duration, rect, src)], where
    rect is the animated texel rectangle (u0, v0, u1, v1) (None: the whole texture) and src
    gives, for each frame of the animation, the frame whose image it shows."""
    base_idx, eff, uv_anims, pal_anims = ts.base_idx, ts.eff, ts.uv_anims, ts.pal_anims
    pal_frames = ts.st.pal_anim_frames
    base = {p: fftmap.palette_rgba(eff[p])[base_idx] for p in used_pals}
    frames, anims = [], []
    if not want_frames:
        return base, frames, anims

    def add(p, i, a, rect, images):
        seen, src = [], []
        for k, (key, make) in enumerate(images):
            j = next((j for s, j in seen if np.array_equal(s, key)), None)
            if j is None:
                seen.append((key, k))
                frames.append((p, i, k, make()))
                j = k
            src.append(j)
        if src:
            anims.append(dict(palette=p, anim=i, kind="uv" if rect else "palette", playback=a["playback"],
                              looping=a["looping"], duration=a["duration"], rect=rect, src=src))

    for i, a in uv_anims:
        cx, cy = a["canvas"]
        rect = (cx, cy, cx + a["w"], cy + a["h"])
        idxs = []
        for k in range(a["frames"]):
            idx = base_idx.copy()
            if not _paste_frame(idx, a, k):
                break
            idxs.append(idx)
        for p in used_pals:
            boxes = uv_boxes.get(p, np.zeros((0, 4)))
            hit = ((boxes[:, 0] < rect[2]) & (boxes[:, 2] > rect[0]) &
                   (boxes[:, 1] < rect[3]) & (boxes[:, 3] > rect[1]))
            if hit.any():
                add(p, i, a, rect, [(idx[cy:rect[3], cx:rect[2]],
                                     lambda idx=idx, p=p: fftmap.palette_rgba(eff[p])[idx]) for idx in idxs])
    for i, a in pal_anims:
        p = a["palette"]
        if p not in used_pals or pal_frames is None:
            continue
        js = [a["start"] + k for k in range(a["frames"]) if a["start"] + k < len(pal_frames)]
        add(p, i, a, None, [(pal_frames[j], lambda j=j: fftmap.palette_rgba(pal_frames[j])[base_idx])
                            for j in js])
    return base, frames, anims


# --------------------------------------------------------------------------- one map state -> model

def build_model(st, name, scale, sides="auto", anim_meshes=True, holes=None):
    parts = []
    if st.primary is not None:
        parts.append(("map", PolyGroups(st.primary, None)))
    if anim_meshes:
        for i, polys in sorted(st.anim_meshes.items()):
            if polys.n_polys:
                parts.append((f"animated_mesh_{i}",
                              PolyGroups(polys, fftmap.anim_mesh_transform(st.mesh_anim, i))))
    if not parts:
        return None
    votes = np.concatenate([g.votes() for _, g in parts])
    default_sign = -1 if (votes < 0).sum() > (votes > 0).sum() else 1
    objects, used, uv_boxes = [], set(), {}
    for oname, g in parts:
        prims = build_part(g, default_sign, scale, sides, holes)
        objects.append((oname, prims))
        used.update(k[1] for k in prims if k != "black")
        if len(g.tex_uv):
            boxes = np.concatenate([g.tex_uv.min(1), g.tex_uv.max(1)], 1)
            for p in np.unique(g.tex_pal):
                uv_boxes.setdefault(int(p), []).append(boxes[g.tex_pal == p])
    uv_boxes = {p: np.concatenate(b) for p, b in uv_boxes.items()}
    materials = {}
    for _, prims in objects:
        for k in prims:
            if k == "black":
                materials[k] = dict(name="untextured_black", texture=None, file=None,
                                    colour=(0.0, 0.0, 0.0), double_sided=sides == "double")
            else:
                materials[k] = dict(name=f"pal{k[1]:02d}" + ("_doublesided" if k[2] and sides == "auto" else ""),
                                    texture=None, file=f"{name}_tex{k[1]:02d}.png",
                                    colour=(1.0, 1.0, 1.0), double_sided=k[2])
    objs = []
    for oname, prims in objects:
        objs.append((oname, [dict(material=k, **prims[k])
                             for k in sorted(prims, key=lambda k: materials[k]["name"])]))
    agree = (votes > 0).sum() if default_sign > 0 else (votes < 0).sum()
    stats = dict(winding_agreement=f"{100 * agree / max(1, (votes != 0).sum()):.1f}%")
    return export.Ripped(name, materials, objs), sorted(used), uv_boxes, stats


def model_hash(model):
    h = hashlib.sha1()
    for oname, prims in model.objects:
        h.update(oname.encode())
        for p in prims:
            h.update(str(p["material"]).encode())
            for k in ("pos", "uv", "tris"):
                h.update(np.ascontiguousarray(p[k]).tobytes())
    for k in sorted(model.materials, key=str):
        t = model.materials[k]["texture"]
        if t is not None:
            h.update(t.tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- .blend

def blend_job(folder, name, frames, anims, args):
    """What blend.py needs to make <name>.blend: the glTF and the looping texture animations."""
    out = []
    for a in anims:
        if not a["looping"] or not a["duration"]:
            continue
        n = len(a["src"])
        steps = list(range(n)) + (list(range(n - 1, -1, -1)) if a["playback"] == "pingpong" else [])
        files, seq = [], []
        for k in steps:
            f = f"{name}_tex{a['palette']:02d}_anim{a['anim']:02d}_frame{a['src'][k]:02d}.png"
            if f not in files:
                files.append(f)
            seq.append(files.index(f))
        if len(files) < 2:
            continue
        rect = None
        if a["rect"]:
            u0, v0, u1, v1 = a["rect"]
            rect = [u0 / 256, v0 / 1024, u1 / 256, v1 / 1024]
        out.append(dict(texture=f"{name}_tex{a['palette']:02d}.png", anim=a["anim"], kind=a["kind"],
                        rect=rect, files=files, seq=seq, duration=a["duration"]))
    gltf = os.path.abspath(os.path.join(folder, f"{name}.gltf"))
    return dict(gltf=gltf, blend=gltf[:-5] + ".blend", pack=args.blend_pack,
                temp_gltf=args.no_gltf, anims=out)


def find_blender(given=None):
    """Path of a Blender executable: --blender, $BLENDER, `blender` on the PATH, or the usual
    install places (newest version first)."""
    import glob
    import shutil
    for c in (given, os.environ.get("BLENDER")):
        if c:
            return c
    c = shutil.which("blender")
    if c:
        return c
    pats = [r"C:\Program Files\Blender Foundation\Blender*\blender.exe",
            r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe",
            "/Applications/Blender*.app/Contents/MacOS/Blender",
            os.path.expanduser("~/Applications/Blender*.app/Contents/MacOS/Blender"),
            "/opt/blender*/blender", "/snap/bin/blender"]

    def version(p):
        return [int(x) for x in re.findall(r"\d+", p)] or [0]
    found = [p for pat in pats for p in glob.glob(pat)]
    return max(found, key=version) if found else None


def make_blends(jobs, blender=None):
    if not jobs:
        return
    print(f"writing {len(jobs)} .blend files")
    try:
        import bpy  # noqa: F401  (running inside Blender, or with the bpy module installed)
    except ImportError:
        bpy = None
    if bpy is not None:
        import blend
        blend.run(jobs)
        return
    exe = find_blender(blender)
    if not exe:
        raise SystemExit("--blend needs Blender (3.4 or newer): put it on the PATH, set BLENDER, "
                         "or give its path with --blender")
    import json
    import subprocess
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(jobs, f)
    try:
        r = subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "1",
                            "--python", os.path.join(HERE, "blend.py"), "--", f.name])
    except OSError as e:
        raise SystemExit(f"couldn't run Blender ({exe}): {e}")
    finally:
        os.remove(f.name)
    if r.returncode:
        raise SystemExit(f"Blender failed (exit code {r.returncode})")


# --------------------------------------------------------------------------- main

MANIFEST_COLS = ["folder", "file", "map", "name", "state", "textured_tris", "textured_quads",
                 "untextured_tris", "untextured_quads", "animated_meshes", "palettes",
                 "texanim_frames", "background_top", "background_bottom", "source_files", "note"]


def rip_map(source, gns_name, names, args, manifest):
    num = int(re.sub(r"\D", "", gns_name[:-4]) or 0)
    gns = source.read_name(gns_name)
    resources = fftmap.parse_gns(gns)
    if hasattr(source, "prepare"):
        source.prepare(gns_name, resources)
    m = fftmap.FFTMap(num, gns, source.read_resource)
    title = names.get(num, "")
    folder_name = f"MAP{num:03d}" + (f"_{safe(title)}" if title else "")
    for e in m.errors:
        print(f"  {gns_name}: {e}", file=sys.stderr)
    if not m.mesh_files:
        print(f"  MAP{num:03d}: no readable mesh files, skipped")
        return 0
    folder = os.path.join(args.out, folder_name)
    states = m.states()
    if args.states == "default":
        states = states[:1]
    done, written = {}, 0
    for state in states:
        st = m.build_state(state)
        if st is None:
            continue
        name = folder_name + state_name(state)
        ts = TexState(st)
        sides = "double" if args.double_sided else "single" if args.single_sided else "auto"
        built = build_model(st, name, args.scale, sides, not args.no_anim_meshes,
                            ts.holes() if sides == "auto" else None)
        if built is None:
            print(f"  {name}: no polygons, skipped")
            continue
        model, used, uv_boxes, stats = built
        base, frames, anims = texture_sets(ts, used, uv_boxes, not args.no_tex_anim or args.blend)
        for k, mat in model.materials.items():
            if k != "black":
                mat["texture"] = base[k[1]]
        hsh = model_hash(model)
        counts = st.primary.counts if st.primary is not None else (0, 0, 0, 0)
        files = sorted({r.filename for r in m.resources
                        if r.filename and (r.state == state or r.state == m.default_state)})
        row = dict(folder=folder_name, file=name, map=f"{num:03d}", name=title, state=state_label(state),
                   textured_tris=counts[0], textured_quads=counts[1], untextured_tris=counts[2],
                   untextured_quads=counts[3], animated_meshes=len([o for o, _ in model.objects if o != "map"]),
                   palettes=" ".join(f"{p:02d}" for p in used), texanim_frames=0,
                   background_top="", background_bottom="", source_files=" ".join(files), note="")
        if st.background:
            row["background_top"] = "#%02x%02x%02x" % st.background[0]
            row["background_bottom"] = "#%02x%02x%02x" % st.background[1]
        if hsh in done:
            row["note"] = f"identical to {done[hsh]}, not written"
            manifest.append(row)
            continue
        done[hsh] = name
        os.makedirs(folder, exist_ok=True)
        model.extras = dict(game="Final Fantasy Tactics (PS1)", map=f"MAP{num:03d}", name=title,
                            state=state_label(state), units=f"1 m = {1 / args.scale:g} game units "
                            f"({UNIT} units = 1 tile)", source_files=files)
        export.write_textures(folder, model)
        for p, a, k, rgba in frames:
            export.save_png(os.path.join(folder, f"{name}_tex{p:02d}_anim{a:02d}_frame{k:02d}.png"), rgba)
        row["texanim_frames"] = len(frames)
        if not args.no_gltf or args.blend:
            export.write_gltf(folder, model, args.embed_textures)
        if args.blend:
            args.blend_jobs.append(blend_job(folder, name, frames, anims, args))
        if not args.no_dae:
            export.write_dae(folder, model)
        if not args.no_obj:
            export.write_obj(folder, model, f"MAP{num:03d} {title} - {state_label(state)}")
        if args.verbose:
            row["note"] = f"winding agrees with stored normals: {stats['winding_agreement']}"
        manifest.append(row)
        written += 1
        tris = sum(len(p["tris"]) for _, ps in model.objects for p in ps)
        print(f"  {name}: {tris} triangles, {len(used)} palettes"
              + (f", {len(frames)} texture-animation frames" if frames else ""))
    for r in m.missing:
        print(f"  MAP{num:03d}: file for {r} not found", file=sys.stderr)
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="disc image (.cue/.bin/.iso/.bin.ecm) or an extracted MAP folder")
    ap.add_argument("-o", "--out", default="fft_maps", help="output folder (default: fft_maps)")
    ap.add_argument("--only", default="", help="only these map numbers, e.g. 1,56,85")
    ap.add_argument("--states", choices=("all", "default"), default="all",
                    help="'all' (default): every state that looks different (night, other "
                         "arrangements, weather); 'default': only the initial state")
    ap.add_argument("--scale", type=float, default=1.0 / UNIT,
                    help=f"metres per game unit (default 1/{UNIT}: one tile = 1 m)")
    ap.add_argument("--embed-textures", action="store_true", help="put the textures inside the .bin")
    sided = ap.add_mutually_exclusive_group()
    sided.add_argument("--single-sided", action="store_true",
                       help="make every polygon single-sided (default: only see-through ones, like "
                            "fences and gates, are double-sided)")
    sided.add_argument("--double-sided", action="store_true", help="make every polygon double-sided")
    ap.add_argument("--no-anim-meshes", action="store_true", help="leave out the animated mesh parts")
    ap.add_argument("--no-tex-anim", action="store_true", help="don't write texture-animation frame PNGs")
    ap.add_argument("--no-gltf", action="store_true")
    ap.add_argument("--no-dae", action="store_true")
    ap.add_argument("--no-obj", action="store_true")
    ap.add_argument("--blend", action="store_true",
                    help="also write a .blend per model, with the looping texture animations "
                         "set up (needs Blender 3.4+)")
    ap.add_argument("--blender", metavar="PATH", help="Blender executable to use for --blend")
    ap.add_argument("--blend-pack", action="store_true", help="pack the textures into the .blend files")
    ap.add_argument("--dump", metavar="DIR", help="copy the disc's MAP folder (+ lba.tsv) to DIR and stop")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        source = FolderSource(args.input) if os.path.isdir(args.input) else DiscSource(args.input, tmp)
        if args.dump:
            if isinstance(source, FolderSource):
                raise SystemExit("--dump needs a disc image")
            dump(source, args.dump)
            return
        only = {int(x) for x in re.split(r"[,\s]+", args.only) if x.strip()} if args.only else None
        names = load_names()
        gns_list = source.gns_files()
        if not gns_list:
            raise SystemExit(f"{args.input}: no MAP*.GNS files found")
        os.makedirs(args.out, exist_ok=True)
        manifest, total = [], 0
        args.blend_jobs = []
        for g in gns_list:
            num = int(re.sub(r"\D", "", g[:-4]) or 0)
            if only is not None and num not in only:
                continue
            total += rip_map(source, g, names, args, manifest)
        with open(os.path.join(args.out, "manifest.tsv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, MANIFEST_COLS, delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(manifest)
        make_blends(args.blend_jobs, args.blender)
        print(f"{total} models written to {args.out}")


if __name__ == "__main__":
    main()
