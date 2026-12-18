"""
A ripped map (Ripped) and its conversion to a riplib.model.Model (to_model), which
riplib.export writes:
  .gltf + .bin   glTF 2.0, one node per mesh part, unlit materials
  .obj + .mtl    Wavefront OBJ, one object per mesh part
  .dae           COLLADA 1.4.1
  .png           textures, shared by all three

A model is a Ripped: name, materials {key: dict(name, texture (H,W,4) uint8 or None, file,
colour, double_sided)} and objects [(part name, [primitive])], where a primitive is
dict(material=key, pos (V,3), nrm (V,3), uv (V,2) (glTF convention, v down), tris (T,3)).
"""
import os

import numpy as np

import meshanim
from riplib import export as rexport
from riplib import model as rm

GENERATOR = "fftrip"


class Ripped:
    """rig: {part: dict(parent=part or None, rot (degrees, x then y then z), pos, scale)}, the
    rest pose of parts that move: their vertices are rotated, scaled, moved, then transformed
    by their parent. animations: [dict(name, frames, channels={part: dict(rot, pos, scale)})],
    values per 1/60 s as (frames + 1, 3) arrays."""

    def __init__(self, name, materials, objects, extras=None, rig=None, animations=None):
        self.name, self.materials, self.objects = name, materials, objects
        self.extras = extras or {}
        self.rig = rig or {}
        self.animations = animations or []


def _reduce(values, tol=1e-5):
    """Indices of the samples to keep: the others are within tol of the line through their
    kept neighbours."""
    keep = [0]
    for i in range(1, len(values) - 1):
        a, b = keep[-1], i + 1
        t = (i - a) / (b - a)
        if np.abs(values[a] + (values[b] - values[a]) * t - values[i]).max() > tol:
            keep.append(i)
    if len(values) > 1:
        keep.append(len(values) - 1)
    return np.array(keep)


def png_bytes(rgba):
    return rexport.png_bytes(rgba)


def save_png(path, rgba):
    rexport.write_png(path, rgba)


def _sorted_keys(model):
    return sorted(model.materials, key=lambda k: model.materials[k]["name"])


def _depth(model, part):
    d = 0
    while part in model.rig and model.rig[part]["parent"]:
        part, d = model.rig[part]["parent"], d + 1
    return d


# --------------------------------------------------------------------------- riplib model

def to_model(model, animations=True):
    """The riplib.model.Model of a Ripped, which riplib.export writes. Moving parts are a
    node pair: <part>_move (translation and scale) holding <part>_turn (rotation) holding the
    mesh, as the game rotates before it scales."""
    out = rm.Model(model.name, source="Final Fantasy Tactics (PS1)", generator=GENERATOR, extras=model.extras)
    used = {p["material"] for _o, prims in model.objects for p in prims}
    mats, images = {}, {}
    for k in _sorted_keys(model):
        m = model.materials[k]
        if k not in used:
            continue
        tex = None
        if m["texture"] is not None:
            if m["file"] not in images:
                images[m["file"]] = rm.Image(m["file"][:-4], m["texture"])
            # a sheet of looks, which animations scroll through
            tex = rm.Texture(images[m["file"]], wrap="clamp", filter="nearest",
                             offset=(0.0, 0.0) if m.get("slots") else None)
        mats[k] = out.add_material(rm.Material(
            m["name"], tex, color=(1.0, 1.0, 1.0, 1.0) if tex is not None else tuple(float(c) for c in m["colour"]),
            alpha_mode="MASK" if tex is not None else "OPAQUE", double_sided=bool(m["double_sided"])))
    move, turn = {}, {}
    for oname, prims in sorted(model.objects, key=lambda o: _depth(model, o[0])):
        if not prims:
            continue
        rp = [rm.Primitive(mats[p["material"]], p["pos"], p["tris"], nrm=p["nrm"],
                           uv=p["uv"] if model.materials[p["material"]]["texture"] is not None else None)
              for p in prims]
        mesh = rm.Mesh(oname, rp)
        if oname in model.rig:
            r = model.rig[oname]
            up = turn.get(r["parent"], out.root)
            move[oname] = out.add_node(f"{oname}_move", up, t=r["pos"], s=r["scale"])
            turn[oname] = out.add_node(f"{oname}_turn", move[oname], r=meshanim.quaternions(r["rot"][None])[0])
            out.add_mesh(mesh, turn[oname])
        else:
            out.add_mesh(mesh)
    for anim in model.animations if animations else ():
        chans = []
        times = np.arange(anim["frames"] + 1, dtype=np.float64) / 60.0
        for part, v in anim["channels"].items():
            if part not in move:
                continue
            rest = model.rig[part]
            for path, node, vals, restv in (
                    ("translation", move[part], v["pos"], rest["pos"]),
                    ("scale", move[part], v["scale"], rest["scale"]),
                    ("rotation", turn[part], meshanim.quaternions(v["rot"]), meshanim.quaternions(rest["rot"][None])[0])):
                if np.ptp(vals, axis=0).max() < 1e-6 and np.abs(vals[0] - restv).max() < 1e-6:
                    continue                 # stays in its rest pose
                keep = _reduce(vals)
                chans.append(rm.Channel(node, path, times[keep], vals[keep]))
        for k, (frames, offsets) in anim.get("tex", {}).items():
            if k not in mats:
                continue
            t = np.asarray(frames, np.float64)
            if t[-1] < anim["frames"]:       # last key at the end, so the animation lasts as long
                t = np.append(t, anim["frames"])
                offsets = np.concatenate([offsets, offsets[-1:]])
            chans.append(rm.Channel(mats[k], "uv_offset", t / 60.0, offsets, "STEP"))
        if chans:
            out.animations.append(rm.Animation(anim["name"], chans, fps=60, frames=anim["frames"]))
    return out


# --------------------------------------------------------------------------- writers (riplib)

def write_textures(folder, model):
    rexport.write_textures(folder, to_model(model, animations=False))


def write_gltf(folder, model, path=None):
    """<name>.gltf + <name>.bin (or path and its .bin), referencing the textures as the PNGs
    next to them (The Models Resource wants them as separate files)."""
    name = os.path.basename(path)[:-5] if path else model.name
    rexport.write_gltf(os.path.dirname(path) if path else folder, to_model(model), tex_anims=True, name=name, indent=1)


def write_glb(path, model):
    """One self-contained binary glTF file, textures included, as a still model in its rest
    pose (for previews)."""
    rexport.write_glb(os.path.dirname(path), to_model(model, animations=False), embed_textures=True,
                      name=os.path.basename(path)[:-4])


def write_glb_file(folder, model):
    """<name>.glb (--formats glb), referencing the textures as the PNGs next to it."""
    rexport.write_glb(folder, to_model(model))


def write_obj(folder, model, comment=""):
    rexport.write_obj(folder, to_model(model, animations=False), comment=comment)


def write_dae(folder, model):
    rexport.write_dae(folder, to_model(model))
