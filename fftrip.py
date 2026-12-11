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
import math
import os
import re
import sys
import tempfile

import numpy as np

import export
import fftmap
import gltfanim
import meshanim
import textures
import views
from fftmap import state_label, state_name

HERE = os.path.dirname(os.path.abspath(__file__))
UNIT = 28            # game units per tile side; --scale default makes a tile 1 m wide


def safe(s):
    s = re.sub(r"[^\w\-]+", "_", s).strip("_")
    return s or "unnamed"


def load_paths(path):
    """{map number: folder} from a list of paths (one per line, relative to the output
    folder), each ending with a file or folder name starting with MAPnnn, like
    ./CHAPTER_1/Dorter_Slums/MAP032_Slums_in_Dorter.gltf: the map goes in that file's
    folder, or in that folder."""
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            p = line.strip().replace("\\", "/")
            if not p or p.startswith("#"):
                continue
            parts = [x for x in p.split("/") if x not in ("", ".")]
            m = re.match(r"MAP(\d{3})", parts[-1], re.I) if parts else None
            if not m or ".." in parts:
                print(f"{path}:{n}: no MAPnnn file name, ignored: {p}", file=sys.stderr)
                continue
            num = int(m.group(1))
            folder = "/".join(parts[:-1] if "." in parts[-1] else parts)
            if out.setdefault(num, folder) != folder:
                print(f"{path}:{n}: MAP{num:03d} already goes in {out[num]}, ignored: {p}", file=sys.stderr)
    return out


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


def _twins(groups):
    """Per polygon of each (N,k,3) position array: True if an earlier polygon has the same
    corners. The game draws only the front of polygons, and gives a polygon that must be seen
    from both sides a twin with the opposite winding."""
    seen, out = set(), []
    for pos in groups:
        flags = np.zeros(len(pos), bool)
        for i, p in enumerate(pos):
            key = tuple(sorted(map(tuple, p.tolist())))
            flags[i] = key in seen
            seen.add(key)
        out.append(flags)
    return out


class PolyGroups:
    """All triangles of one mesh part in view space (-x, -y, z), in the game's corner order.
    With drop_twins, polygons that are the back side of an earlier one are left out."""

    def __init__(self, polys, xform, drop_twins=False, hidden=None, select=None):
        """hidden: polygons to leave out (dict tt, tq, ut, uq of bool arrays); select: of the
        others, those to keep (after twins are found, so that a polygon's back side counts
        as one even when it's in another group)."""
        tex_pos, tex_nrm, tex_uv, tex_pal, tex_key, tex_flat = [], [], [], [], [], []
        black_pos = []
        tex_sets = [(polys.tt_pos, polys.tt_nrm, polys.tt_uv, polys.tt_pal, polys.tt_page),
                    (polys.tq_pos, polys.tq_nrm, polys.tq_uv, polys.tq_pal, polys.tq_page)]
        black_sets = [polys.ut_pos, polys.uq_pos]
        kinds = ("tt", "tq", "ut", "uq")
        index = [np.arange(len(s[0])) for s in tex_sets] + [np.arange(len(a)) for a in black_sets]
        if hidden is not None:              # leave out the polygons the game never draws
            tex_sets = [tuple(a[~hidden[k]] for a in s) for s, k in zip(tex_sets, ("tt", "tq"))]
            black_sets = [a[~hidden[k]] for a, k in zip(black_sets, ("ut", "uq"))]
            index = [i[~hidden[k]] for i, k in zip(index, kinds)]
        if drop_twins:
            keep = [~t for t in _twins([s[0] for s in tex_sets] + black_sets)]
            tex_sets = [tuple(a[k] for a in s) for s, k in zip(tex_sets, keep[:2])]
            black_sets = [a[k] for a, k in zip(black_sets, keep[2:])]
            index = [i[k] for i, k in zip(index, keep)]
        if select is not None:
            keep = [select[k][i] for i, k in zip(index, kinds)]
            tex_sets = [tuple(a[k] for a in s) for s, k in zip(tex_sets, keep[:2])]
            black_sets = [a[k] for a, k in zip(black_sets, keep[2:])]
        for pos, nrm, uv, pal, page in tex_sets:
            if not len(pos):
                continue
            atlas = uv.astype(np.float64)
            atlas[:, :, 1] += page[:, None] * 256
            keys = textures.region_keys(atlas, pal)
            flat = np.ptp(atlas, axis=1) == 0      # all corners on the same texel column / row
            for tri in _triangulate(pos, pos.shape[1] == 4):
                tex_pos.append(pos[:, tri])
                tex_nrm.append(nrm[:, tri])
                tex_uv.append(atlas[:, tri])
                tex_pal.append(pal)
                tex_key.append(keys)
                tex_flat.append(flat)
        for pos in black_sets:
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
        self.tex_key = cat(tex_key, (0, 5)).astype(int)  # region of each triangle's polygon
        self.tex_flat = cat(tex_flat, (0, 2)).astype(bool)
        self.black_pos = cat(black_pos, (0, 3, 3)) * flip
        self.mirrored = False
        if xform is not None:
            m, t = xform
            self.tex_pos = self.tex_pos @ m.T + t
            self.black_pos = self.black_pos @ m.T + t
            r = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)   # rotation part
            self.tex_nrm = self.tex_nrm @ r.T
            self.mirrored = np.linalg.det(m) < 0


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


def _front(mirrored):
    """Corner order putting a triangle's front counter-clockwise (glTF, OBJ, COLLADA, Blender):
    the game's order (0, 1, 2) is clockwise seen from the front in view space."""
    return [0, 1, 2] if mirrored else [0, 2, 1]


def build_part(g, scale, lay):
    """Primitives {material key: prim} of one mesh part, with the game's winding (the game
    culls back faces). Stored normals that point behind their polygon (the game uses some to
    darken polygons) are turned around, so lit viewers don't show those polygons black.
    Returns (prims, number of triangles, number of normals turned around)."""
    prims, turned = {}, 0
    order = _front(g.mirrored)
    if len(g.tex_pos):
        pos, nrm, uv = g.tex_pos[:, order], g.tex_nrm[:, order], g.tex_uv[:, order]
        fn = _face_normals(pos)
        ln = np.linalg.norm(nrm, axis=2, keepdims=True)
        nrm = np.where(ln > 1e-6, nrm / np.maximum(ln, 1e-12), fn[:, None, :])
        back = np.einsum("ij,ikj->ik", fn, nrm) < -1e-6
        nrm[back] *= -1
        turned = int(back.any(1).sum())
        img, du, dv = lay.lookup(g.tex_key)
        for j in np.unique(img):
            sel = img == j
            # a polygon whose UVs don't change along an axis is coloured by one texel column/row:
            # point at its middle, not at its edge where a viewer might sample the neighbour
            moved = uv[sel] + (np.stack([du[sel], dv[sel]], 1) + 0.5 * g.tex_flat[sel])[:, None, :]
            uvn = moved / np.array([256.0, lay.images[j].height])
            prims[("img", int(j))] = _weld(pos[sel] * scale, nrm[sel], uvn)
    if len(g.black_pos):
        pos = g.black_pos[:, order]
        fn = np.repeat(_face_normals(pos)[:, None, :], 3, 1)
        prims["black"] = _weld(pos * scale, fn, np.zeros(pos.shape[:2] + (2,)))
    return prims, len(g.tex_pos), turned


# --------------------------------------------------------------------------- one map state -> model

def build_model(st, name, scale, double_sided=False, anim_meshes=True, layout=textures.palette_layout,
                keep_hidden=False, split_blockers=True):
    """(model, layout, palettes used, stats); the materials' textures are filled in later.
    With split_blockers, the polygons the game hides from camera views they'd block are in a
    part of their own, `map_view_blockers`."""
    parts = []
    if st.primary is not None:
        hidden = None if keep_hidden else st.hidden
        blockers = None
        if split_blockers and st.render_props is not None:
            blockers = views.blockers(st.primary, st.render_props, st.primary.counts)
            if not any(b.any() for b in blockers.values()):
                blockers = None
        if blockers is None:
            parts.append(("map", PolyGroups(st.primary, None, double_sided, hidden)))
        else:
            rest = {k: ~b for k, b in blockers.items()}
            for oname, select in (("map", rest), ("map_view_blockers", blockers)):
                if any(v.any() for v in select.values()):
                    parts.append((oname, PolyGroups(st.primary, None, double_sided, hidden, select)))
    meshes = [i for i, polys in sorted(st.anim_meshes.items()) if polys.n_polys] if anim_meshes else []
    rig, animations = mesh_animations(st, meshes, scale)
    for i in meshes:
        if f"animated_mesh_{i}" in rig:
            parts.append((f"animated_mesh_{i}", PolyGroups(st.anim_meshes[i], None, double_sided)))
    if not parts:
        return None
    keys = np.concatenate([g.tex_key for _, g in parts])
    lay = layout(keys)
    objects = []
    n_tex = n_turned = 0
    for oname, g in parts:
        prims, n, turned = build_part(g, scale, lay)
        n_tex, n_turned = n_tex + n, n_turned + turned
        objects.append((oname, prims))
    materials = {}
    for _, prims in objects:
        for k in prims:
            if k == "black":
                materials[k] = dict(name="untextured_black", texture=None, file=None,
                                    colour=(0.0, 0.0, 0.0), double_sided=double_sided)
            else:
                img = lay.images[k[1]]
                materials[k] = dict(name=img.material, texture=None, file=f"{name}{img.suffix}.png",
                                    colour=(1.0, 1.0, 1.0), double_sided=double_sided)
    objs = []
    for oname, prims in objects:
        objs.append((oname, [dict(material=k, **prims[k])
                             for k in sorted(prims, key=lambda k: materials[k]["name"])]))
    stats = dict(normals_turned=f"{n_turned} of {n_tex} textured triangles")
    used = sorted({int(p) for p in keys[:, 0]})
    return export.Ripped(name, materials, objs, rig=rig, animations=animations), lay, used, stats


def mesh_animations(st, meshes, scale):
    """Rest pose of the animated meshes (where the game puts them as the map loads) and their
    animations, one per animation state that moves something (state 0 plays by itself, the
    others on events)."""
    if not meshes:
        return {}, []
    still = dict(rot=np.zeros(3), pos=np.zeros(3), scale=np.ones(3))
    if st.mesh_anim is None:
        return {f"animated_mesh_{n}": dict(still, parent=None) for n in meshes}, []
    links, anims = meshanim.map_animations(st.mesh_anim, meshes)
    first = next((a["meshes"] for a in anims if a["state"] == 0), {})
    rig = {}
    for n in meshes:
        v = {k: first[n][k][0] for k in ("rot", "pos", "scale")} if n in first else dict(still)
        rig[f"animated_mesh_{n}"] = dict(rot=v["rot"], pos=v["pos"] * scale, scale=v["scale"],
                                         parent=f"animated_mesh_{links[n]}" if links[n] else None)
    out = []
    loop = next((a for a in anims if a["state"] == 0 and a["moving"]), None)
    for a in anims:
        if not a["moving"]:
            continue
        name = "mesh animations" if a["state"] == 0 else f"mesh animations, state {a['state']} (event)"
        channels = {f"animated_mesh_{n}": dict(rot=v["rot"], pos=v["pos"] * scale, scale=v["scale"])
                    for n, v in a["meshes"].items()}
        own = set(channels)
        if a["state"] and loop is not None:
            # the meshes the event leaves alone keep doing what they did, so that viewers
            # playing one animation at a time still show them moving
            for n, v in loop["meshes"].items():
                part = f"animated_mesh_{n}"
                if part not in channels:
                    channels[part] = {k: _wrap(v[k] * (scale if k == "pos" else 1), loop["loops"],
                                               loop["frames"], a["frames"]) for k in ("rot", "pos", "scale")}
        out.append(dict(name=name, state=a["state"], frames=a["frames"], loops=a["loops"],
                        channels=channels, own=own))
    return _drop_unseen(rig, out)


def _drop_unseen(rig, anims):
    """Leaves out the animated meshes that are never seen: scaled to nothing in their rest pose
    and all through every animation (as some map states hide them, e.g. MAP047 at night), or
    children of such meshes."""
    def flat(v):
        return np.any(np.isclose(np.asarray(v), 0), axis=-1)
    unseen = {p for p, r in rig.items()
              if flat(r["scale"]) and all(flat(a["channels"][p]["scale"]).all()
                                          for a in anims if p in a["channels"])}
    grew = True
    while grew:
        grew = False
        for p, r in rig.items():
            if p not in unseen and r["parent"] in unseen:
                unseen.add(p)
                grew = True
    if not unseen:
        return rig, anims
    rig = {p: r for p, r in rig.items() if p not in unseen}
    out = []
    for a in anims:
        channels = {p: c for p, c in a["channels"].items() if p not in unseen}
        if channels:
            out.append(dict(a, channels=channels, own=a["own"] - unseen))
    return rig, out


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
    for part in sorted(model.rig):
        h.update(repr(sorted((k, np.round(v, 6).tolist() if isinstance(v, np.ndarray) else v)
                             for k, v in model.rig[part].items())).encode())
    for a in model.animations:
        h.update(a["name"].encode())
        for part in sorted(a["channels"]):
            for k in ("rot", "pos", "scale"):
                h.update(np.ascontiguousarray(np.round(a["channels"][part][k], 6)).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- .blend

def _steps(a):
    """Distinct frame shown at each step of one loop of an animation (of the whole animation,
    for one that plays on an event)."""
    n = len(a["src"])
    order = list(range(n))
    if a["playback"] == "pingpong":
        order += list(range(n - 1, -1, -1))
    elif a["playback"] == "trigger-reverse":
        order = order[::-1]
    return [a["src"][k] for k in order]


def anim_extras(name, lay, anims):
    """Texture animations as listed in the glTF's asset.extras: where each frame image goes in
    which texture, and in what order and for how long the frames are shown."""
    out = []
    for a in anims:
        files = textures.frame_files(name, lay, a)
        img = lay.images[a["image"]]
        out.append(dict(texture=f"{name}{img.suffix}.png", animation=a["anim"], kind=a["kind"],
                        playback=a["playback"], frame_duration_60ths=a["duration"],
                        targets=[dict(texel_rect=dict(x=u0, y=v0, w=u1 - u0, h=v1 - v0),
                                      frames=[f[t] for f in files]) for t, (v0, v1, u0, u1) in enumerate(a["targets"])],
                        sequence=list(a["src"])))
    return out


def trigger_groups(anims):
    """Event-triggered animations that likely play together (a gate opening is one animation
    per side of the gate and per shadow): same playback, number of frames and timing, but
    each changing a different part of the texture (a part changed by several such
    animations, like a door's open and closed states, goes in different groups).
    Returns lists of animation indices, for groups of two or more."""
    by = {}
    seen = set()
    for a in sorted(anims, key=lambda a: a["anim"]):
        if a["looping"] or a["anim"] in seen:
            continue
        seen.add(a["anim"])
        by.setdefault((a["playback"], len(a["src"]), a["duration"]), []).append(a)
    groups = []
    for _, members in sorted(by.items(), key=lambda kv: kv[1][0]["anim"]):
        subs = []
        for a in members:
            for places, ids in subs:
                if a["where"] not in places:
                    places.add(a["where"])
                    ids.append(a["anim"])
                    break
            else:
                subs.append(({a["where"]}, [a["anim"]]))
        groups += [ids for _, ids in subs if len(ids) > 1]
    return groups


def playable(anims):
    """The texture animations that show something, with `seq` (see _steps)."""
    return [dict(a, seq=_steps(a)) for a in anims
            if a["duration"] and not (a["looping"] and len(a["frames"]) < 2) and a["playback"] != "disabled"]


def blend_job(folder, name, lay, anims, args, model, gltf=None):
    """What blend.py needs to make <name>.blend: the glTF (`gltf` if given, to delete
    afterwards) and the animations."""
    out = []
    for a in playable(anims):
        img = lay.images[a["image"]]
        files = textures.frame_files(name, lay, a)
        targets = [dict(rect=[u0 / 256, v0 / img.height, u1 / 256, v1 / img.height],
                        files=[f[t] for f in files]) for t, (v0, v1, u0, u1) in enumerate(a["targets"])]
        out.append(dict(texture=f"{name}{img.suffix}.png", anim=a["anim"], kind=a["kind"],
                        prop=f"fftrip{img.suffix}_anim{a['anim']:02d}", playback=a["playback"],
                        looping=a["looping"], targets=targets, seq=_steps(a), duration=a["duration"]))
    blend = os.path.abspath(os.path.join(folder, f"{name}.blend"))
    included = {a["anim"] for a in out}
    groups = [g for g in trigger_groups(anims) if set(g) <= included]
    segments, mesh_keys = blend_timeline(model, out, groups)
    return dict(gltf=os.path.abspath(gltf or blend[:-6] + ".gltf"), blend=blend, pack=args.blend_pack,
                temp_gltf=bool(args.no_gltf or gltf), anims=out, segments=segments, mesh_keys=mesh_keys)


FIRST_SEGMENT = 600          # frames of looping animations before the first event
HOLD = 120                   # frames an event's last frame stays before the next one


def _wrap(values, loops, frames, n):
    """values (frames + 1, k) over n + 1 frames: looping, or holding the last one."""
    idx = np.arange(n + 1)
    idx = idx % frames if loops and frames > 0 else np.minimum(idx, frames)
    return values[idx]


def _events(model, tex, groups):
    """What plays on events: each group of event texture animations, each one not in a
    group, and each mesh animation state, as dict(name, tex=[animation numbers], mesh=state,
    length), the length including a pause on the last frame."""
    out = []
    events = {}
    for a in tex:
        if not a["looping"]:
            events.setdefault(a["anim"], []).append(a)
    grouped = {i for g in groups for i in g}
    for ids in [list(g) for g in groups] + [[i] for i in sorted(events) if i not in grouped]:
        evs = [e for i in ids for e in events.get(i, [])]
        if evs:
            label = (f"texture animation {ids[0]:02d}" if len(ids) == 1 else
                     "texture animations " + ", ".join(f"{i:02d}" for i in ids))
            out.append(dict(name=f"{label} ({evs[0]['playback']})", tex=ids, mesh=None,
                            length=max(len(e["seq"]) * e["duration"] for e in evs) + HOLD))
    for a in model.animations:
        if a["state"] > 0:
            out.append(dict(name=f"mesh state {a['state']} (event)", tex=[], mesh=a["state"],
                            length=a["frames"] + HOLD))
    return out


def gltf_clips(model, tex, groups):
    """The glTF's animations with --gltf-texture-animations (for gltfanim.split_model): the
    looping animations (one whole cycle of them all, if not too long), then each event, as
    in the .blend's timeline, each with the looping animations still going."""
    loop0 = next((a for a in model.animations if a["state"] == 0), None)
    periods = [len(a["seq"]) * a["duration"] for a in tex if a["looping"]]
    if loop0 is not None and loop0["loops"]:
        periods.append(loop0["frames"])
    n = 1
    for p in periods:
        n = n * p // math.gcd(n, p)
    if periods:
        length = n if n <= meshanim.MAX_FRAMES else min(max(periods), meshanim.MAX_FRAMES)
    else:
        length = loop0["frames"] if loop0 is not None else 0

    def looping(n):
        ch = {}
        if loop0 is not None:
            ch = {part: {k: _wrap(v[k], loop0["loops"], loop0["frames"], n) for k in ("rot", "pos", "scale")}
                  for part, v in loop0["channels"].items()}
        return ch, {a["anim"]: gltfanim.states(a, n) for a in tex if a["looping"]}

    clips = []
    if length:
        ch, st = looping(length)
        name = "looping animations" if any(a["looping"] for a in tex) else loop0["name"]
        clips.append(dict(name=name, frames=length, channels=ch, tex=st))
    by_id = {a["anim"]: a for a in tex}
    for ev in _events(model, tex, groups):
        n = ev["length"]
        ch, st = looping(n)
        for i in ev["tex"]:
            st[i] = gltfanim.states(by_id[i], n, 0)
        name = ev["name"]
        if ev["mesh"] is not None:
            a = next(x for x in model.animations if x["state"] == ev["mesh"])
            name = a["name"]
            for part in a["own"]:
                ch[part] = {k: _wrap(a["channels"][part][k], False, a["frames"], n) for k in ("rot", "pos", "scale")}
        clips.append(dict(name=name, frames=n, channels=ch, tex=st))
    return clips


def blend_timeline(model, tex, groups):
    """The .blend's single timeline: the looping animations from frame 0, then each event
    (a group of event texture animations, or one that isn't in a group, or a mesh animation
    state) one after the other, the looping ones still going. Returns the segments
    [dict(name, start, length, tex=[animation numbers], mesh=state)] and the keys of the
    moving empties [dict(object, path, frames, values)], in Blender's axes (z up)."""
    loop0 = next((a for a in model.animations if a["state"] == 0), None)
    lengths = [len(a["seq"]) * a["duration"] for a in tex if a["looping"]]
    if loop0 is not None and loop0["loops"]:
        lengths.append(loop0["frames"])
    segments = [dict(name="looping animations", length=min(max(lengths + [HOLD]), FIRST_SEGMENT), tex=[], mesh=None)]
    segments += _events(model, tex, groups)
    start = 0
    for seg in segments:
        seg["start"] = start
        start += seg["length"]
    total = start
    keys = []
    for part, rest in model.rig.items():
        vals = {}
        for k in ("pos", "scale", "rot"):
            if loop0 is not None and part in loop0["channels"]:
                vals[k] = _wrap(loop0["channels"][part][k], loop0["loops"], loop0["frames"], total)
            else:
                vals[k] = np.repeat(np.asarray(rest[k], float)[None], total + 1, 0)
        moved = False
        for seg in segments:
            if seg["mesh"] is None:
                continue
            a = next(x for x in model.animations if x["state"] == seg["mesh"])
            if part in a["own"]:
                s, n = seg["start"], seg["length"] - 1
                for k in vals:
                    vals[k][s:s + n + 1] = _wrap(a["channels"][part][k], False, a["frames"], n)
                moved = True
        if not moved and (loop0 is None or part not in loop0["channels"]):
            continue
        p, sc, q = vals["pos"], vals["scale"], meshanim.quaternions(vals["rot"])
        # glTF's y-up -> Blender's z-up, as its glTF importer does
        for obj, path, v in ((f"{part}_move", "location", np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)),
                             (f"{part}_move", "scale", np.stack([sc[:, 0], sc[:, 2], sc[:, 1]], 1)),
                             (f"{part}_turn", "rotation_quaternion", np.stack([q[:, 3], q[:, 0], -q[:, 2], q[:, 1]], 1))):
            if np.ptp(v, axis=0).max() < 1e-7:
                continue
            idx = export._reduce(v)
            keys.append(dict(object=obj, path=path, frames=idx.tolist(), values=np.round(v[idx], 7).tolist()))
    return segments, keys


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
    rel = args.folders.get(num, folder_name)
    folder = os.path.join(args.out, rel)
    states = m.states()
    if args.states == "default":
        states = states[:1]
    done, written = {}, 0
    for state in states:
        st = m.build_state(state)
        if st is None:
            continue
        name = folder_name + state_name(state)
        ts = textures.TexState(st)
        built = build_model(st, name, args.scale, args.double_sided, not args.no_anim_meshes,
                            textures.palette_layout if args.palette_textures else textures.composite_layout,
                            args.keep_hidden, not args.no_view_blockers)
        if built is None:
            print(f"  {name}: no polygons, skipped")
            continue
        model, lay, used, stats = built
        base, anims = textures.render(ts, lay, not args.no_tex_anim or args.blend or args.gltf_texture_animations)
        for k, mat in model.materials.items():
            if k != "black":
                mat["texture"] = base[k[1]]
        frames = [(f, crop) for a in anims for files, crops in zip(textures.frame_files(name, lay, a), a["frames"])
                  for f, crop in zip(files, crops)]
        hsh = model_hash(model)
        counts = st.primary.counts if st.primary is not None else (0, 0, 0, 0)
        files = sorted({r.filename for r in m.resources
                        if r.filename and (r.state == state or r.state == m.default_state)})
        row = dict(folder=rel.replace(os.sep, "/"), file=name, map=f"{num:03d}", name=title, state=state_label(state),
                   textured_tris=counts[0], textured_quads=counts[1], untextured_tris=counts[2],
                   untextured_quads=counts[3], animated_meshes=len([o for o, _ in model.objects if o.startswith("animated_mesh_")]),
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
                            f"({UNIT} units = 1 tile)", source_files=files,
                            texture_animations=anim_extras(name, lay, anims))
        export.write_textures(folder, model)
        for f, crop in frames:
            export.save_png(os.path.join(folder, f), crop)
        row["texanim_frames"] = len(frames)
        plain = None                     # the glTF to make the .blend from
        if not args.no_gltf and args.gltf_texture_animations:
            tex = playable(anims)
            included = {a["anim"] for a in tex}
            clips = gltf_clips(model, tex, [g for g in trigger_groups(anims) if set(g) <= included])
            sheet = lambda image, ids, part: (f"{name}{lay.images[image].suffix}_anim" + "_".join(f"{i:02d}" for i in ids)
                                              + ("" if part is None else f"_part{part}") + "_sheet.png")
            split = gltfanim.split_model(model, base, tex, clips, sheet)
            export.write_textures(folder, split)
            export.write_gltf(folder, split)
            if args.blend:
                plain = os.path.join(folder, f"{name}_blend_source.gltf")
                export.write_gltf(folder, model, plain)
        elif not args.no_gltf or args.blend:
            export.write_gltf(folder, model)
        if args.preview and written == 0:
            export.write_glb(os.path.join(folder, "preview.glb"), model)
        if args.blend:
            args.blend_jobs.append(blend_job(folder, name, lay, anims, args, model, plain))
        if not args.no_dae:
            export.write_dae(folder, model)
        if not args.no_obj:
            export.write_obj(folder, model, f"MAP{num:03d} {title} - {state_label(state)}")
        if args.verbose:
            row["note"] = f"stored normals turned around: {stats['normals_turned']}"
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
    ap.add_argument("--paths", metavar="FILE",
                    help="where to put each map: a list of paths relative to the output folder, one per "
                         "line, ending with a MAPnnn file (or folder) name, e.g. "
                         "CHAPTER_1/Dorter_Slums/MAP032_Slums_in_Dorter.gltf (see sorted_paths.txt)")
    ap.add_argument("--only", default="", help="only these map numbers, e.g. 1,56,85")
    ap.add_argument("--states", choices=("all", "default"), default="all",
                    help="'all' (default): every state that looks different (night, other "
                         "arrangements, weather); 'default': only the initial state")
    ap.add_argument("--scale", type=float, default=1.0 / UNIT,
                    help=f"metres per game unit (default 1/{UNIT}: one tile = 1 m)")
    ap.add_argument("--preview", action="store_true",
                    help="also write preview.glb in each map folder: the map as it loads, in one file "
                         "with its texture (for The Models Resource's online preview)")
    ap.add_argument("--palette-textures", action="store_true",
                    help="one texture per palette (the whole tileset in that palette) instead of one "
                         "texture per map")
    ap.add_argument("--double-sided", action="store_true",
                    help="make every polygon double-sided (and leave out the back-side twins the game "
                         "uses for that); by default they're single-sided, as in the game")
    ap.add_argument("--no-anim-meshes", action="store_true", help="leave out the animated mesh parts")
    ap.add_argument("--no-view-blockers", action="store_true",
                    help="keep the polygons the game hides from some camera views in the map object, "
                         "instead of in map_view_blockers")
    ap.add_argument("--keep-hidden", action="store_true",
                    help="keep the polygons the game never draws (hidden from every camera angle)")
    ap.add_argument("--no-tex-anim", action="store_true", help="don't write texture-animation frame PNGs")
    ap.add_argument("--gltf-texture-animations", action="store_true",
                    help="put the texture animations in the .gltf, with the KHR_texture_transform and "
                         "KHR_animation_pointer extensions (few programs play them; the others show "
                         "the model as without this)")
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
        args.folders = load_paths(args.paths) if args.paths else {}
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
