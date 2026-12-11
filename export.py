"""
Writers for static models (adapted from CvSotNrip / FF9rip):
  .gltf + .bin   glTF 2.0, one node per mesh part, unlit materials
  .obj + .mtl    Wavefront OBJ, one object per mesh part
  .dae           COLLADA 1.4.1
  .png           textures, shared by all three

A model is a Ripped: name, materials {key: dict(name, texture (H,W,4) uint8 or None, file,
colour, double_sided)} and objects [(part name, [primitive])], where a primitive is
dict(material=key, pos (V,3), nrm (V,3), uv (V,2) (glTF convention, v down), tris (T,3)).
"""
import io
import json
import os
import struct
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image

import gltfanim
import meshanim

UNLIT = "KHR_materials_unlit"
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


def _local(r):
    m = np.eye(4)
    m[:3, :3] = np.diag(r["scale"]) @ meshanim.rotation_matrix(r["rot"])
    m[:3, 3] = r["pos"]
    return m


def world_matrix(model, part):
    """4x4 rest-pose matrix of a part (identity if it doesn't move)."""
    m = np.eye(4)
    while part in model.rig:
        m = _local(model.rig[part]) @ m
        part = model.rig[part]["parent"]
    return m


def baked(model):
    """The model's objects with moving parts put in their rest pose, for formats without
    node transforms."""
    out = []
    for oname, prims in model.objects:
        if oname not in model.rig:
            out.append((oname, prims))
            continue
        m = world_matrix(model, oname)
        lin = m[:3, :3]
        nm = np.linalg.pinv(lin).T          # a mesh can be scaled to nothing (hidden until an event)
        flip = np.linalg.det(lin) < 0
        new = []
        for p in prims:
            q = dict(p)
            q["pos"] = p["pos"] @ lin.T + m[:3, 3]
            n = p["nrm"] @ nm.T
            q["nrm"] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            q["tris"] = p["tris"][:, ::-1] if flip else p["tris"]
            new.append(q)
        out.append((oname, new))
    return out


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


class _Buf:
    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []

    def view(self, raw, target=None):
        while len(self.data) % 4:
            self.data.append(0)
        v = dict(buffer=0, byteOffset=len(self.data), byteLength=len(raw))
        if target:
            v["target"] = target
        self.data += raw
        self.views.append(v)
        return len(self.views) - 1

    def accessor(self, arr, ctype, typ, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        a = dict(bufferView=self.view(arr.tobytes(), target), componentType=ctype,
                 count=int(arr.shape[0]), type=typ)
        if minmax:
            flat = arr.reshape(arr.shape[0], -1)
            a["min"] = [float(x) for x in flat.min(axis=0)]
            a["max"] = [float(x) for x in flat.max(axis=0)]
        self.accessors.append(a)
        return len(self.accessors) - 1


def png_bytes(rgba):
    """PNG of an (H,W,4) uint8 image: indexed colour with per-entry transparency when it has
    256 colours or fewer (every FFT texture does: 16), which is several times smaller and
    faster to write than RGBA; RGBA otherwise."""
    b = io.BytesIO()
    flat = np.ascontiguousarray(rgba).view(np.uint32).reshape(rgba.shape[:2])
    cols, idx = np.unique(flat, return_inverse=True)
    if len(cols) <= 256:
        pal = cols.view(np.uint8).reshape(-1, 4)
        im = Image.fromarray(idx.reshape(flat.shape).astype(np.uint8), "P")
        im.putpalette(pal[:, :3].tobytes())
        extra = {"transparency": pal[:, 3].tobytes()} if (pal[:, 3] < 255).any() else {}
        im.save(b, "PNG", **extra)
    else:
        Image.fromarray(rgba, "RGBA").save(b, "PNG")
    return b.getvalue()


def save_png(path, rgba):
    with open(path, "wb") as f:
        f.write(png_bytes(rgba))


def _sorted_keys(model):
    return sorted(model.materials, key=lambda k: model.materials[k]["name"])


def write_textures(folder, model):
    done = set()
    for mat in model.materials.values():
        if mat["texture"] is not None and mat["file"] not in done:
            done.add(mat["file"])
            save_png(os.path.join(folder, mat["file"]), mat["texture"])


def _gltf(model, embed_textures):
    """(glTF document, binary buffer); the buffer's uri is left for the caller to set.
    Textures are inside the buffer if embed_textures, else referenced as the PNGs."""
    buf = _Buf()
    mat_index, materials, images, textures, img_of_file = {}, [], [], [], {}
    for k in _sorted_keys(model):
        m = model.materials[k]
        mat = dict(name=m["name"], extensions={UNLIT: {}},
                   pbrMetallicRoughness=dict(metallicFactor=0.0, roughnessFactor=1.0))
        if m["texture"] is not None:
            if m["file"] not in img_of_file:
                if embed_textures:
                    images.append(dict(name=m["file"][:-4], mimeType="image/png",
                                       bufferView=buf.view(png_bytes(m["texture"]))))
                else:
                    images.append(dict(name=m["file"][:-4], uri=m["file"]))
                textures.append(dict(sampler=0, source=len(images) - 1))
                img_of_file[m["file"]] = len(textures) - 1
            mat["pbrMetallicRoughness"]["baseColorTexture"] = dict(index=img_of_file[m["file"]])
            if m.get("slots"):           # a sheet of looks, which animations scroll through
                mat["pbrMetallicRoughness"]["baseColorTexture"]["extensions"] = {
                    gltfanim.TEX_TRANSFORM: dict(offset=[0.0, 0.0])}
            mat.update(alphaMode="MASK", alphaCutoff=0.5)
        else:
            mat["pbrMetallicRoughness"]["baseColorFactor"] = [float(c) for c in m["colour"]] + [1.0]
        if m["double_sided"]:
            mat["doubleSided"] = True
        materials.append(mat)
        mat_index[k] = len(materials) - 1

    nodes = [dict(name=model.name, children=[])]
    meshes = []
    move, turn = {}, {}                  # node indices of moving parts
    order = sorted(model.objects, key=lambda o: _depth(model, o[0]))
    for oname, prims in order:
        if not prims:
            continue
        gprims = []
        for p in prims:
            attrs = dict(POSITION=buf.accessor(p["pos"].astype(np.float32), 5126, "VEC3", 34962, True),
                         NORMAL=buf.accessor(p["nrm"].astype(np.float32), 5126, "VEC3", 34962))
            if model.materials[p["material"]]["texture"] is not None:
                attrs["TEXCOORD_0"] = buf.accessor(p["uv"].astype(np.float32), 5126, "VEC2", 34962)
            gprims.append(dict(attributes=attrs, material=mat_index[p["material"]],
                               indices=buf.accessor(p["tris"].reshape(-1).astype(np.uint32),
                                                    5125, "SCALAR", 34963)))
        meshes.append(dict(name=oname, primitives=gprims))
        if oname in model.rig:
            # moved and scaled, then turned, then the mesh: the game rotates before it scales
            r = model.rig[oname]
            up = turn.get(r["parent"], 0)
            nodes.append(dict(name=f"{oname}_move", translation=[float(x) for x in r["pos"]],
                              scale=[float(x) for x in r["scale"]], children=[len(nodes) + 1]))
            move[oname] = len(nodes) - 1
            nodes[up].setdefault("children", []).append(len(nodes) - 1)
            nodes.append(dict(name=f"{oname}_turn", children=[len(nodes) + 1],
                              rotation=[float(x) for x in meshanim.quaternions(r["rot"][None])[0]]))
            turn[oname] = len(nodes) - 1
            nodes.append(dict(name=oname, mesh=len(meshes) - 1))
        else:
            nodes.append(dict(name=oname, mesh=len(meshes) - 1))
            nodes[0]["children"].append(len(nodes) - 1)
    animations = []
    for anim in model.animations:
        channels, samplers = [], []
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
                samplers.append(dict(input=buf.accessor(times[keep].astype(np.float32), 5126, "SCALAR", None, True),
                                     output=buf.accessor(vals[keep].astype(np.float32), 5126,
                                                         "VEC4" if path == "rotation" else "VEC3"),
                                     interpolation="LINEAR"))
                channels.append(dict(sampler=len(samplers) - 1, target=dict(node=node, path=path)))
        for k, (frames, offsets) in sorted(anim.get("tex", {}).items(), key=lambda x: mat_index[x[0]]):
            times = np.asarray(frames, np.float64)
            if times[-1] < anim["frames"]:   # last key at the end, so the animation lasts as long
                times = np.append(times, anim["frames"])
                offsets = np.concatenate([offsets, offsets[-1:]])
            times = times / 60.0
            samplers.append(dict(input=buf.accessor(times.astype(np.float32), 5126, "SCALAR", None, True),
                                 output=buf.accessor(offsets.astype(np.float32), 5126, "VEC2"),
                                 interpolation="STEP"))
            pointer = f"/materials/{mat_index[k]}/pbrMetallicRoughness/baseColorTexture/extensions/{gltfanim.TEX_TRANSFORM}/offset"
            channels.append(dict(sampler=len(samplers) - 1,
                                 target=dict(path="pointer", extensions={gltfanim.ANIM_POINTER: dict(pointer=pointer)})))
        if channels:
            animations.append(dict(name=anim["name"], channels=channels, samplers=samplers))
    while len(buf.data) % 4:
        buf.data.append(0)
    gltf = dict(asset=dict(version="2.0", generator=GENERATOR), scene=0,
                scenes=[dict(name=model.name, nodes=[0])], nodes=nodes, meshes=meshes,
                materials=materials, bufferViews=buf.views, accessors=buf.accessors,
                buffers=[dict(byteLength=len(buf.data))], extensionsUsed=[UNLIT])
    if animations:
        gltf["animations"] = animations
    if any(m.get("slots") for m in model.materials.values()):
        gltf["extensionsUsed"].append(gltfanim.TEX_TRANSFORM)
        if any(a.get("tex") for a in model.animations):
            gltf["extensionsUsed"].append(gltfanim.ANIM_POINTER)
    if images:
        gltf.update(images=images, textures=textures,
                    samplers=[dict(magFilter=9728, minFilter=9728, wrapS=33071, wrapT=33071)])
    if model.extras:
        gltf["asset"]["extras"] = model.extras
    return gltf, bytes(buf.data)


def _depth(model, part):
    d = 0
    while part in model.rig and model.rig[part]["parent"]:
        part, d = model.rig[part]["parent"], d + 1
    return d


def write_gltf(folder, model, path=None):
    """<name>.gltf + <name>.bin (or path and its .bin), referencing the textures as the PNGs
    next to them (The Models Resource wants them as separate files)."""
    gltf, data = _gltf(model, False)
    path = path or os.path.join(folder, f"{model.name}.gltf")
    gltf["buffers"][0]["uri"] = os.path.basename(path)[:-5] + ".bin"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(gltf, f, indent=1)
    with open(path[:-5] + ".bin", "wb") as f:
        f.write(data)


def write_glb(path, model):
    """One self-contained binary glTF file, textures included, as a still model in its rest
    pose (for previews)."""
    still = Ripped(model.name, model.materials, model.objects, model.extras, model.rig)
    gltf, data = _gltf(still, True)
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    data += b"\0" * (-len(data) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(data)))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", len(data), b"BIN\0") + data)


def write_obj(folder, model, comment=""):
    name = model.name
    L = [f"# {name} - ripped from Final Fantasy Tactics (PS1) with fftrip"]
    if comment:
        L.append(f"# {comment}")
    L.append(f"mtllib {name}.mtl")
    base = 1
    for oname, prims in baked(model):
        if not prims:
            continue
        L.append(f"o {oname}")
        for p in prims:
            L += [f"v {q[0]:.5f} {q[1]:.5f} {q[2]:.5f}" for q in p["pos"]]
            L += [f"vt {uv[0]:.6f} {1.0 - uv[1]:.6f}" for uv in p["uv"]]
            L += [f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}" for n in p["nrm"]]
            L.append(f"usemtl {model.materials[p['material']]['name']}")
            for t in p["tris"]:
                a, b, c = (int(i) + base for i in t)
                L.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
            base += len(p["pos"])
    M = [f"# {name}"]
    for k in _sorted_keys(model):
        m = model.materials[k]
        kd = "1.000 1.000 1.000" if m["texture"] is not None else " ".join(f"{c:.3f}" for c in m["colour"])
        M += ["", f"newmtl {m['name']}", "Ka 1.000 1.000 1.000", f"Kd {kd}",
              "Ks 0.000 0.000 0.000", "d 1.0", "illum 1"]
        if m["texture"] is not None:
            M += [f"map_Kd {m['file']}", f"map_d {m['file']}"]
    with open(os.path.join(folder, f"{name}.obj"), "w", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(folder, f"{name}.mtl"), "w", newline="\n") as f:
        f.write("\n".join(M) + "\n")


def _fl(a):
    return " ".join(f"{float(x):.6g}" for x in np.asarray(a).reshape(-1))


def write_dae(folder, model):
    name = model.name
    keys = _sorted_keys(model)
    mid = {k: f"{name}_{model.materials[k]['name']}" for k in keys}
    X = ['<?xml version="1.0" encoding="utf-8"?>',
         '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">',
         f'<asset><contributor><authoring_tool>{GENERATOR}</authoring_tool></contributor>'
         '<created>2000-01-01T00:00:00</created><modified>2000-01-01T00:00:00</modified>'
         '<unit name="meter" meter="1"/><up_axis>Y_UP</up_axis></asset>', "<library_images>"]
    imgs = {}
    for k in keys:
        m = model.materials[k]
        if m["texture"] is not None and m["file"] not in imgs:
            imgs[m["file"]] = f"{name}_img{len(imgs):02d}"
            X.append(f'<image id="{imgs[m["file"]]}"><init_from>{escape(m["file"])}</init_from></image>')
    X.append("</library_images><library_effects>")
    for k in keys:
        m = model.materials[k]
        X.append(f'<effect id="{mid[k]}_fx"><profile_COMMON>')
        if m["texture"] is not None:
            X.append(f'<newparam sid="surf"><surface type="2D"><init_from>{imgs[m["file"]]}</init_from></surface></newparam>'
                     '<newparam sid="samp"><sampler2D><source>surf</source><minfilter>NEAREST</minfilter>'
                     '<magfilter>NEAREST</magfilter></sampler2D></newparam>')
            diffuse = '<texture texture="samp" texcoord="UVMap"/>'
        else:
            diffuse = f"<color>{_fl(m['colour'])} 1</color>"
        ds = ('<extra><technique profile="GOOGLEEARTH"><double_sided>1</double_sided></technique></extra>'
              if m["double_sided"] else "")
        X.append(f'<technique sid="common"><lambert><diffuse>{diffuse}</diffuse></lambert></technique>'
                 f"{ds}</profile_COMMON></effect>")
    X.append("</library_effects><library_materials>")
    for k in keys:
        X.append(f'<material id="{mid[k]}" name="{model.materials[k]["name"]}"><instance_effect url="#{mid[k]}_fx"/></material>')
    X.append("</library_materials><library_geometries>")
    nodes = []
    for oname, prims in baked(model):
        if not prims:
            continue
        gid = f"{name}_{oname}"
        pos = np.vstack([p["pos"] for p in prims])
        nrm = np.vstack([p["nrm"] for p in prims])
        uv = np.vstack([p["uv"] for p in prims]).astype(np.float64)
        uv[:, 1] = 1.0 - uv[:, 1]
        X.append(f'<geometry id="{gid}" name="{oname}"><mesh>')
        for sid, arr, params in (("pos", pos, "XYZ"), ("nrm", nrm, "XYZ"), ("uv", uv, "ST")):
            X.append(f'<source id="{gid}_{sid}"><float_array id="{gid}_{sid}_a" count="{arr.size}">{_fl(arr)}</float_array>'
                     f'<technique_common><accessor source="#{gid}_{sid}_a" count="{len(arr)}" stride="{len(params)}">'
                     + "".join(f'<param name="{c}" type="float"/>' for c in params) + "</accessor></technique_common></source>")
        X.append(f'<vertices id="{gid}_v"><input semantic="POSITION" source="#{gid}_pos"/></vertices>')
        base = 0
        for p in prims:
            X.append(f'<triangles material="{model.materials[p["material"]]["name"]}" count="{len(p["tris"])}">'
                     f'<input semantic="VERTEX" source="#{gid}_v" offset="0"/>'
                     f'<input semantic="NORMAL" source="#{gid}_nrm" offset="0"/>'
                     f'<input semantic="TEXCOORD" source="#{gid}_uv" offset="0" set="0"/>'
                     f'<p>{" ".join(str(int(i) + base) for i in p["tris"].reshape(-1))}</p></triangles>')
            base += len(p["pos"])
        X.append("</mesh></geometry>")
        used = sorted({p["material"] for p in prims}, key=lambda k: model.materials[k]["name"])
        nodes.append(f'<node id="{gid}_node" name="{oname}" type="NODE"><matrix sid="transform">{_fl(np.eye(4))}</matrix>'
                     f'<instance_geometry url="#{gid}">'
                     "<bind_material><technique_common>"
                     + "".join(f'<instance_material symbol="{model.materials[k]["name"]}" target="#{mid[k]}">'
                               '<bind_vertex_input semantic="UVMap" input_semantic="TEXCOORD" input_set="0"/>'
                               "</instance_material>" for k in used)
                     + "</technique_common></bind_material></instance_geometry></node>")
    X.append("</library_geometries>")
    X.append(f'<library_visual_scenes><visual_scene id="{name}_scene" name="{name}">'
             f'<node id="{name}_root" name="{name}" type="NODE">' + "".join(nodes) + "</node>"
             f'</visual_scene></library_visual_scenes><scene><instance_visual_scene url="#{name}_scene"/></scene>')
    X.append("</COLLADA>")
    with open(os.path.join(folder, f"{name}.dae"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(X) + "\n")
