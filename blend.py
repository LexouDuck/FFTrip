"""
.blend output for fftrip: imports a ripped .gltf into Blender, adds the map's texture
animations (water, waterfalls, torches, palette cycling, event ones) to its materials, puts
them and the animated meshes' animations on one timeline, then saves a .blend next to it.
Runs inside Blender (3.4 or newer), either as the bpy module or as

    blender -b --factory-startup --python blend.py -- jobs.json

which fftrip.py does by itself with --blend. jobs.json is a list of
    {gltf, blend, pack, temp_gltf,
     anims: [{texture, anim, prop, kind, playback, looping, targets: [{rect, files}], seq, duration}],
     segments: [{name, start, length, tex, mesh}],
     mesh_keys: [{object, path, frames, values}]}
where `texture` is the base PNG of the material(s) to animate, each target a rectangle
(u0, v0, u1, v1) of it in glTF UV space with `files` the frame images to show there (crops
of the texture), `seq` which frame each step shows (one loop, or the whole animation for
one that plays on an event) and `duration` how long a step lasts, in 1/60 s (the scene runs
at 60 fps, so one step = `duration` frames). `prop` names the mesh objects' custom property
holding the frame to show, which the action keyframes. `segments` are the stretches of the
timeline (the first for the looping animations, then one per event, playing the texture
animations listed in `tex` or the mesh animation state `mesh`), each marked by a timeline
marker; `mesh_keys` the keys of the animated meshes' empties over the whole timeline, in
Blender's axes.
"""
import json
import os
import sys

FPS = 60


def _sock(sockets, ident):
    for s in sockets:
        if s.identifier == ident:
            return s
    return sockets[ident]


def _fcurves(action):
    """F-curves of an action, before and after Blender 4.4's layered actions."""
    try:
        fc = list(action.fcurves)
        if fc:
            return fc
    except AttributeError:
        pass
    out = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                out += list(bag.fcurves)
    return out


class _Graph:
    def __init__(self, mat):
        self.nt = mat.node_tree
        self.mat = mat

    def node(self, kind, x, y, **props):
        n = self.nt.nodes.new(kind)
        n.location = (x, y)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def link(self, a, b):
        self.nt.links.new(a, b)

    def mix(self, dtype, fac, a, b, x, y):
        m = self.node("ShaderNodeMix", x, y, data_type=dtype)
        suffix = "Color" if dtype == "RGBA" else "Float"
        self.link(fac, _sock(m.inputs, "Factor_Float"))
        self.link(a, _sock(m.inputs, "A_" + suffix))
        self.link(b, _sock(m.inputs, "B_" + suffix))
        return _sock(m.outputs, "Result_" + suffix)

    def math(self, op, a, b, x, y):
        m = self.node("ShaderNodeMath", x, y, operation=op)
        for sock, v in zip(m.inputs, (a, b)):
            if isinstance(v, (int, float)):
                sock.default_value = v
            else:
                self.link(v, sock)
        return m.outputs[0]


def _animate_material(mat, base, anims, load_sheet):
    """Insert the animations between `base` (the material's texture node) and whatever its
    colour and alpha fed: in each animated rectangle, the frame image the animation's frame
    counter picks replaces the texture."""
    g = _Graph(mat)
    color_to = [l.to_socket for l in base.outputs["Color"].links]
    alpha_to = [l.to_socket for l in base.outputs["Alpha"].links]
    vec = base.inputs["Vector"]
    uv = vec.links[0].from_socket if vec.is_linked else \
        g.node("ShaderNodeTexCoord", base.location.x - 400, base.location.y - 300).outputs["UV"]
    sep = g.node("ShaderNodeSeparateXYZ", base.location.x - 200, base.location.y - 300)
    g.link(uv, sep.inputs[0])
    color, alpha = base.outputs["Color"], base.outputs["Alpha"]
    x, y = base.location.x, base.location.y - 350
    # palette animations first: their rectangles can include UV animations' first frame
    for a in sorted(anims, key=lambda a: a["kind"] != "palette"):
        # the frame to show, from the object's custom property (-1: not playing, the texture as is)
        attr = g.node("ShaderNodeAttribute", x, y, attribute_type="OBJECT", attribute_name=a["prop"],
                      label=a["prop"])
        step = attr.outputs["Fac"]
        playing = g.math("GREATER_THAN", step, -0.5, x, y - 180)
        for t in a["targets"]:
            u0, v0, u1, v1 = t["rect"]
            bv0, bv1 = 1.0 - v1, 1.0 - v0             # glTF v runs down, Blender's up
            # UVs inside the rectangle -> 0..1 across it
            mp = g.node("ShaderNodeMapping", x + 200, y, vector_type="POINT")
            g.link(uv, mp.inputs["Vector"])
            mp.inputs["Scale"].default_value = (1.0 / (u1 - u0), 1.0 / (bv1 - bv0), 1.0)
            mp.inputs["Location"].default_value = (-u0 / (u1 - u0), -bv0 / (bv1 - bv0), 0.0)
            st = g.node("ShaderNodeSeparateXYZ", x + 400, y)
            g.link(mp.outputs[0], st.inputs[0])
            s_, t_ = st.outputs[0], st.outputs[1]
            # the frames are stacked in one sheet image, frame 0 at the bottom: t -> (t + frame) / K
            k = len(t["files"])
            sheet = load_sheet(t["files"], f"{a['prop']}_part{a['targets'].index(t)}_frames")
            row = g.math("MULTIPLY_ADD", t_, 1.0 / k, x + 600, y)
            g.link(g.math("DIVIDE", g.math("MAXIMUM", step, 0.0, x + 400, y - 150), float(k), x + 500, y - 150),
                   row.node.inputs[2])
            cv = g.node("ShaderNodeCombineXYZ", x + 800, y)
            g.link(s_, cv.inputs[0])
            g.link(row, cv.inputs[1])
            n = g.node("ShaderNodeTexImage", x + 1000, y, image=sheet, interpolation=base.interpolation,
                       extension="EXTEND", label=sheet.name)
            g.link(cv.outputs[0], n.inputs["Vector"])
            # inside the rectangle and playing
            m = g.math("MULTIPLY", g.math("GREATER_THAN", s_, 0.0, x + 1300, y),
                       g.math("LESS_THAN", s_, 1.0, x + 1300, y - 150), x + 1500, y)
            m = g.math("MULTIPLY", m, g.math("GREATER_THAN", t_, 0.0, x + 1300, y - 300), x + 1500, y - 150)
            m = g.math("MULTIPLY", m, g.math("LESS_THAN", t_, 1.0, x + 1300, y - 450), x + 1500, y - 300)
            m = g.math("MULTIPLY", m, playing, x + 1500, y - 450)
            color = g.mix("RGBA", m, color, n.outputs["Color"], x + 1700, y)
            alpha = g.mix("FLOAT", m, alpha, n.outputs["Alpha"], x + 1900, y)
            y -= 700
    for s in color_to:
        g.link(color, s)
    for s in alpha_to:
        g.link(alpha, s)


def _fcurve(act, obj, path, index):
    """A new F-curve of `act` for obj, before and after Blender 4.4's layered actions."""
    if hasattr(act, "fcurve_ensure_for_datablock"):
        return act.fcurve_ensure_for_datablock(obj, path, index=index)
    return act.fcurves.new(path, index=index)


def _assign(obj, act):
    obj.animation_data_create()
    obj.animation_data.action = act
    slots = getattr(act, "slots", None)
    if slots and obj.animation_data.action_slot is None:
        ident = "OB" + obj.name
        obj.animation_data.action_slot = next((s for s in slots if s.identifier == ident), slots[0])


def _key(fc, frames, values, interpolation):
    fc.keyframe_points.add(len(frames))
    co = [c for fv in zip(frames, values) for c in fv]
    fc.keyframe_points.foreach_set("co", co)
    for kp in fc.keyframe_points:
        kp.interpolation = interpolation
    fc.update()


def _timeline(bpy, objects, anims, segments, mesh_keys):
    """Everything on one timeline: the looping animations from frame 0, each event in its
    own stretch after that (marked by a timeline marker), the looping ones still going.
    The texture animations' frame counters are custom properties of the mesh objects
    (fftrip_tex_animAA, -1 when not playing) keyed in one action they share; the animated
    meshes' empties get their own keys. Returns the timeline's last frame."""
    scene = bpy.context.scene
    total = sum(s["length"] for s in segments) if segments else 0
    for o in objects:
        for a in anims:
            o[a["prop"]] = 0.0 if a["looping"] else -1.0
    if objects and anims:
        act = bpy.data.actions.new("texture animations")
        first = objects[0]
        _assign(first, act)
        for a in anims:
            path = f'["{a["prop"]}"]'
            seq, d = list(a["seq"]), a["duration"]
            if a["looping"]:
                frames = [k * d for k in range(len(seq) + 1)]
                values = seq + [seq[0]]
            else:
                frames, values = [0], [-1.0]
                for seg in segments:
                    if a["anim"] not in seg["tex"]:
                        continue
                    steps = len(seq) if a["playback"] != "trigger-loop" else max(1, (seg["length"] - 1) // d)
                    for k in range(steps):
                        frames.append(seg["start"] + k * d)
                        values.append(seq[k % len(seq)])
                    frames.append(seg["start"] + seg["length"])
                    values.append(-1.0)
            fc = _fcurve(act, first, path, 0)
            _key(fc, frames, [float(v) for v in values], "CONSTANT")
            if a["looping"]:
                fc.modifiers.new("CYCLES")
        for o in objects[1:]:
            _assign(o, act)
    for o in bpy.data.objects:                 # replace the glTF importer's animations
        if o.animation_data and o.name.endswith(("_move", "_turn")):
            for t in list(o.animation_data.nla_tracks):
                o.animation_data.nla_tracks.remove(t)
            o.animation_data.action = None
    for k in mesh_keys:
        obj = bpy.data.objects.get(k["object"])
        if obj is None:
            continue
        if obj.animation_data is None or obj.animation_data.action is None:
            _assign(obj, bpy.data.actions.new(f"{obj.name} animation"))
        if k["path"] == "rotation_quaternion":
            obj.rotation_mode = "QUATERNION"
        act = obj.animation_data.action
        for i in range(len(k["values"][0])):
            _key(_fcurve(act, obj, k["path"], i), k["frames"], [v[i] for v in k["values"]], "LINEAR")
    for a in list(bpy.data.actions):          # the glTF importer's, now unused
        if a.users == 0:
            bpy.data.actions.remove(a)
    scene.timeline_markers.clear()
    for seg in segments:
        scene.timeline_markers.new(seg["name"], frame=seg["start"])
    return total


def _frame_view(bpy):
    """Material preview, looking at the whole map."""
    import mathutils
    pts = [o.matrix_world @ mathutils.Vector(c) for o in bpy.data.objects if o.type == "MESH"
           for c in o.bound_box]
    if not pts:
        return
    lo = mathutils.Vector([min(p[i] for p in pts) for i in range(3)])
    hi = mathutils.Vector([max(p[i] for p in pts) for i in range(3)])
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.type = "MATERIAL"
                    space.clip_end = max(space.clip_end, (hi - lo).length * 10)
                    r = space.region_3d
                    r.view_location = (lo + hi) / 2
                    r.view_distance = (hi - lo).length * 1.2


def make_blend(job):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=False)
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.cameras,
                 bpy.data.lights, bpy.data.images):
        for item in list(coll):
            coll.remove(item)
    bpy.context.scene.render.fps = FPS     # before importing: the glTF's animations are in seconds
    try:
        bpy.ops.import_scene.gltf(filepath=job["gltf"], import_pack_images=False)
    except TypeError:                      # Blender < 3.6 has no such option and doesn't pack
        bpy.ops.import_scene.gltf(filepath=job["gltf"])
    folder = os.path.dirname(os.path.abspath(job["blend"]))

    def load_sheet(files, name):
        """The frame images stacked in one image (frame 0 at the bottom), packed in the .blend."""
        frames = [bpy.data.images.load(os.path.join(folder, f)) for f in files]
        w, h = frames[0].size
        sheet = bpy.data.images.new(name, w, h * len(frames), alpha=True)
        px = []
        for f in frames:
            px += list(f.pixels)                      # bottom row first, as Blender stores them
            bpy.data.images.remove(f)
        sheet.pixels.foreach_set(px)
        sheet.pack()
        return sheet

    by_texture = {}
    for a in job["anims"]:
        by_texture.setdefault(a["texture"], []).append(a)
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        for node in list(mat.node_tree.nodes):
            if node.type == "TEX_IMAGE" and node.image is not None:
                anims = by_texture.get(os.path.basename(node.image.filepath))
                if anims:
                    _animate_material(mat, node, anims, load_sheet)
    total = _timeline(bpy, [o for o in bpy.data.objects if o.type == "MESH"], job["anims"],
                      job.get("segments", []), job.get("mesh_keys", []))
    scene = bpy.context.scene
    scene.render.fps = FPS
    if total:
        scene.frame_start, scene.frame_end = 0, total
    scene.frame_set(0)
    _frame_view(bpy)
    for img in bpy.data.images:
        if img.source in ("FILE", "SEQUENCE") and img.filepath:
            if job.get("pack"):
                img.pack()
            else:
                img.filepath = "//" + os.path.relpath(bpy.path.abspath(img.filepath), folder).replace(os.sep, "/")
    # replacing a file makes Blender keep the old one as .blend1: remove it first
    out = os.path.abspath(job["blend"])
    for f in (out, out + "1"):
        if os.path.exists(f):
            os.remove(f)
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    if job.get("temp_gltf"):
        for f in (job["gltf"], job["gltf"][:-5] + ".bin"):
            if os.path.exists(f):
                os.remove(f)


def run(jobs, log=print):
    for n, job in enumerate(jobs, 1):
        make_blend(job)
        log(f"  [{n}/{len(jobs)}] {os.path.basename(job['blend'])}")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    with open(args[0], encoding="utf-8") as f:
        run(json.load(f), log=lambda s: print(s, flush=True))
