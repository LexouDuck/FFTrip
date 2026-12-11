#!/usr/bin/env python3
"""Dev tool: software-render a .gltf written by CvSotNrip to a PNG contact sheet (several
view angles), honouring textures, vertex colours, alpha mask/blend and back-face culling.

    python tools/render_gltf.py out/Clock_Tower/Clock_Tower.gltf preview.png [--size 320] [--camera]
--camera renders one view from the origin looking down -z (for scenes in camera space), with
--fov DEG (horizontal, default 60; the Royal Chapel's game camera is ~14, the Catacombs' ~67).
--anim N --frames 0,10,20 [--yaw RAD] renders those frames (60 fps) of animation N side by side."""
import json
import math
import os
import sys

import numpy as np
from PIL import Image

COMP = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _q2m(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load(path, anim=None, frame=0):
    """Triangles of the model, posed at `frame` (at 60 fps) of animation number `anim`."""
    gl = json.load(open(path))
    folder = os.path.dirname(path)
    buf = open(os.path.join(folder, gl["buffers"][0]["uri"]), "rb").read()

    def acc(i):
        a = gl["accessors"][i]
        v = gl["bufferViews"][a["bufferView"]]
        n = NCOMP[a["type"]]
        arr = np.frombuffer(buf, COMP[a["componentType"]], a["count"] * n, v["byteOffset"])
        return arr.reshape(a["count"], n) if n > 1 else arr

    # node transforms at the requested time
    trs = {i: dict(t=np.array(n.get("translation", [0, 0, 0]), float),
                   r=np.array(n.get("rotation", [0, 0, 0, 1]), float),
                   s=np.array(n.get("scale", [1, 1, 1]), float),
                   w=None) for i, n in enumerate(gl["nodes"])}
    if anim is not None:
        a = gl["animations"][anim]
        for ch in a["channels"]:
            smp = a["samplers"][ch["sampler"]]
            times = acc(smp["input"])
            out = acc(smp["output"])
            k = int(np.clip(np.searchsorted(times, frame / 60 - 1e-6), 0, len(times) - 1))
            node, path_ = ch["target"]["node"], ch["target"]["path"]
            if path_ == "weights":
                nt = len(out) // len(times)
                trs[node]["w"] = out[k * nt:(k + 1) * nt]
            else:
                v = np.array(out[k], float)
                if k > 0 and times[k] > frame / 60:             # between two keys: interpolate
                    f = (frame / 60 - times[k - 1]) / (times[k] - times[k - 1])
                    v = np.array(out[k - 1], float) * (1 - f) + v * f
                    if path_ == "rotation":
                        v /= np.linalg.norm(v)
                trs[node][{"translation": "t", "rotation": "r", "scale": "s"}[path_]] = v

    texs = []
    for t in gl.get("textures", []):
        img = gl["images"][t["source"]]
        texs.append(np.asarray(Image.open(os.path.join(folder, img["uri"])).convert("RGBA")).astype(np.float32) / 255)
    parent = {c: i for i, n in enumerate(gl["nodes"]) for c in n.get("children", [])}

    def world(i):
        x = trs[i]
        m = np.eye(4)
        m[:3, :3] = _q2m(x["r"]) * x["s"]
        m[:3, 3] = x["t"]
        return world(parent[i]) @ m if i in parent else m
    tris = []
    for ni, node in enumerate(gl["nodes"]):
        if "mesh" not in node:
            continue
        x = trs[ni]
        W4 = world(ni)
        M = W4[:3, :3]
        x = dict(x, t=W4[:3, 3])
        mesh = gl["meshes"][node["mesh"]]
        w = x["w"] if x["w"] is not None else mesh.get("weights")
        for p in mesh["primitives"]:
            mat = gl["materials"][p["material"]]
            pos = acc(p["attributes"]["POSITION"]).astype(float)
            if w is not None and "targets" in p:
                for wi, tg in zip(w, p["targets"]):
                    if wi:
                        pos = pos + wi * acc(tg["POSITION"])
            pos = pos @ M.T + x["t"]
            uv = acc(p["attributes"]["TEXCOORD_0"]) if "TEXCOORD_0" in p["attributes"] else None
            col = acc(p["attributes"]["COLOR_0"]) if "COLOR_0" in p["attributes"] else None
            idx = acc(p["indices"]).reshape(-1, 3)
            pbr = mat.get("pbrMetallicRoughness", {})
            tex = texs[pbr["baseColorTexture"]["index"]] if "baseColorTexture" in pbr else None
            alpha = pbr.get("baseColorFactor", [1, 1, 1, 1])[3]
            for t in idx:
                tris.append(dict(p=pos[t], uv=None if uv is None else uv[t], c=None if col is None else col[t],
                                 tex=tex, blend=mat.get("alphaMode") == "BLEND", alpha=alpha,
                                 two=mat.get("doubleSided", False)))
    return tris


def render(tris, view, proj, size, bg=(40, 40, 48)):
    W = H = size
    img = np.zeros((H, W, 3), np.float32)
    img[:] = np.array(bg) / 255
    zb = np.full((H, W), np.inf)
    order = sorted(range(len(tris)), key=lambda i: tris[i]["blend"])
    for i in order:
        t = tris[i]
        cam = (view[:3, :3] @ t["p"].T).T + view[:3, 3]
        if np.any(cam[:, 2] > -1e-3):
            continue
        sp = proj(cam)
        x, y = sp[:, 0], sp[:, 1]
        area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
        if area == 0 or (area > 0 and not t["two"]):     # y down on screen: glTF front faces (CCW as seen) have area < 0
            continue
        x0, x1 = int(max(0, math.floor(x.min()))), int(min(W - 1, math.ceil(x.max())))
        y0, y1 = int(max(0, math.floor(y.min()))), int(min(H - 1, math.ceil(y.max())))
        if x0 > x1 or y0 > y1:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((x[1] - gx) * (y[2] - gy) - (x[2] - gx) * (y[1] - gy)) / area
        w1 = ((x[2] - gx) * (y[0] - gy) - (x[0] - gx) * (y[2] - gy)) / area
        w2 = 1 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        iz = 1 / -cam[:, 2]
        wz = w0 * iz[0] + w1 * iz[1] + w2 * iz[2]
        depth = 1 / wz
        pc = [w0 * iz[0] / wz, w1 * iz[1] / wz, w2 * iz[2] / wz]
        rgba = np.ones(gx.shape + (4,), np.float32)
        if t["tex"] is not None and t["uv"] is not None:
            u = pc[0] * t["uv"][0, 0] + pc[1] * t["uv"][1, 0] + pc[2] * t["uv"][2, 0]
            v = pc[0] * t["uv"][0, 1] + pc[1] * t["uv"][1, 1] + pc[2] * t["uv"][2, 1]
            th, tw = t["tex"].shape[:2]
            ui = np.clip((u * tw).astype(int), 0, tw - 1)
            vi = np.clip((v * th).astype(int), 0, th - 1)
            rgba = t["tex"][vi, ui].copy()
        elif t["tex"] is None:
            rgba[..., :3] = 0.5 if t["c"] is None else 1.0
        if t["c"] is not None:
            c = pc[0][..., None] * t["c"][0] + pc[1][..., None] * t["c"][1] + pc[2][..., None] * t["c"][2]
            rgba[..., :3] *= c[..., :3]
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        m = inside & (depth < sub) & (rgba[..., 3] > 0.5)
        reg = img[y0:y1 + 1, x0:x1 + 1]
        if t["blend"]:
            reg[m] = np.clip(reg[m] + rgba[m, :3] * t["alpha"], 0, 1)
        else:
            reg[m] = rgba[m, :3]
            sub[m] = depth[m]
    return (img * 255).astype(np.uint8)


def look(yaw, pitch, center, dist):
    cy, sy, cp, sp_ = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    eye = center + dist * np.array([sy * cp, sp_, cy * cp])
    f = center - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    v = np.eye(4)
    v[:3, :3] = np.stack([r, u, -f])
    v[:3, 3] = -v[:3, :3] @ eye
    return v


def main():
    a = sys.argv[1:]
    size = 320
    camera = "--camera" in a
    if "--size" in a:
        size = int(a[a.index("--size") + 1])
    fov = 60.0
    if "--fov" in a:
        fov = float(a[a.index("--fov") + 1])
    src, dst = [x for x in a if not x.startswith("--") and not x.replace(".", "").isdigit()][:2]
    anim = int(a[a.index("--anim") + 1]) if "--anim" in a else None
    frames = [int(x) for x in a[a.index("--frames") + 1].split(",")] if "--frames" in a else None
    tris = load(src)
    allp = np.concatenate([t["p"] for t in tris])
    lo, hi = allp.min(0), allp.max(0)
    center = (lo + hi) / 2
    radius = np.linalg.norm(hi - lo) / 2 or 1
    if camera:
        f = size / 2 / math.tan(math.radians(fov / 2))
        proj = lambda c: np.stack([size / 2 + f * c[:, 0] / -c[:, 2], size / 2 - f * c[:, 1] / -c[:, 2]], 1)
        out = render(tris, np.eye(4), proj, size)
    else:
        f = size / 2 / math.tan(math.radians(20))
        dist = radius / math.sin(math.radians(20)) * 1.05
        proj = lambda c: np.stack([size / 2 + f * c[:, 0] / -c[:, 2], size / 2 - f * c[:, 1] / -c[:, 2]], 1)
        views = [(0, 0.15), (math.pi / 3, 0.35), (math.pi, 0.15), (-math.pi / 2, 0.6)]
        if anim is not None:
            yaw = float(a[a.index("--yaw") + 1]) if "--yaw" in a else math.pi / 3
            out = np.concatenate([render(load(src, anim, f), look(yaw, 0.35, center, dist * 1.3), proj, size)
                                  for f in frames], 1)
        else:
            out = np.concatenate([render(tris, look(y, p, center, dist), proj, size) for y, p in views], 1)
    Image.fromarray(out).save(dst)


if __name__ == "__main__":
    main()
