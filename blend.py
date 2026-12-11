"""
.blend output for fftrip: imports a ripped .gltf into Blender and adds the map's looping
texture animations (water, waterfalls, torches, palette cycling) to its materials, then
saves a .blend next to it. Runs inside Blender (3.4 or newer), either as the bpy module or as

    blender -b --factory-startup --python blend.py -- jobs.json

which fftrip.py does by itself with --blend. jobs.json is a list of
    {gltf, blend, pack, temp_gltf, anims: [{texture, anim, prop, kind, playback, looping,
                                            targets: [{rect, files}], seq, duration}]}
where `texture` is the base PNG of the material(s) to animate, each target a rectangle
(u0, v0, u1, v1) of it in glTF UV space with `files` the frame images to show there (crops
of the texture), `seq` which frame each step shows (one loop, or the whole animation for
one that plays on an event) and `duration` how long a step lasts, in 1/60 s (the scene runs
at 60 fps, so one step = `duration` frames). `prop` names the mesh objects' custom property
holding the frame to show, which the actions keyframe.
"""
import json
import math
import os
import sys

FPS = 60
MAX_FRAMES = 3600        # scene length cap (1 minute)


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


def _actions(bpy, objects, anims, groups=()):
    """The animations' frame counters are custom properties of the mesh objects, keyframed in
    actions: one with the looping animations, assigned to every mesh object, and one per
    animation that plays on a scripted event (with the looping ones too), plus one per group
    of event animations that likely play together, kept with a fake user for the Action
    Editor. Returns the length of the looping action's loop."""
    looping = [a for a in anims if a["looping"]]
    events = {}
    for a in anims:
        if not a["looping"]:
            events.setdefault(a["anim"], []).append(a)
    for o in objects:
        for a in anims:
            o[a["prop"]] = 0.0 if a["looping"] else -1.0
    if not objects or not anims:
        return 0

    def keys(obj, a, cyclic):
        path = f'["{a["prop"]}"]'
        seq = list(a["seq"]) + ([a["seq"][0]] if cyclic else [])
        if not cyclic:
            obj[a["prop"]] = -1.0
            obj.keyframe_insert(path, frame=0)          # not playing before it starts
        for k, v in enumerate(seq):
            obj[a["prop"]] = float(v)
            obj.keyframe_insert(path, frame=1 + k * a["duration"])
        for fc in _fcurves(obj.animation_data.action):
            if fc.data_path == path:
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT"
                if cyclic:
                    fc.modifiers.new("CYCLES")

    def make(name, items):
        act = bpy.data.actions.new(name)
        first = objects[0]
        first.animation_data_create()
        first.animation_data.action = act
        for a, cyclic in items:
            keys(first, a, cyclic)
        act.use_fake_user = True
        return act

    acts = []
    if looping:
        acts.append(make("texture animations (looping)", [(a, True) for a in looping]))
    for ids in groups:                     # event animations that play together
        evs = [a for i in ids for a in events.get(i, [])]
        if evs:
            acts.append(make(f"texture animations {', '.join(f'{i:02d}' for i in ids)} ({evs[0]['playback']})",
                             [(a, True) for a in looping] + [(a, a["playback"] == "trigger-loop") for a in evs]))
    for i, evs in sorted(events.items()):
        kind = evs[0]["playback"]
        acts.append(make(f"texture animation {i:02d} ({kind})",
                         [(a, True) for a in looping] + [(a, a["playback"] == "trigger-loop") for a in evs]))
    default = acts[0] if looping else None
    for o in objects:
        o.animation_data_create()
        o.animation_data.action = default
        if default is not None and hasattr(o.animation_data, "action_slot") and default.slots:
            o.animation_data.action_slot = default.slots[0]       # Blender 4.4+: share the slot
    for o in objects:                                              # reset the properties' values
        for a in anims:
            o[a["prop"]] = 0.0 if a["looping"] else -1.0
    return max([len(a["seq"]) * a["duration"] for a in looping] or [0])


def _event_meshes(bpy, gltf_path):
    """Put the animated meshes (their _move / _turn empties and the meshes under them) in an
    "animated meshes" collection, playing the animation the game plays by itself (state 0)
    or none, and give each event's animation (state N) a hidden collection of linked copies of
    them playing it, so it can be watched by showing that collection instead."""
    import json
    with open(gltf_path, encoding="utf-8") as f:
        nodes = json.load(f)["nodes"]
    rest = {}
    for n in nodes:                          # glTF's y-up -> Blender's z-up, as the importer does
        t, r, sc = n.get("translation", [0, 0, 0]), n.get("rotation", [0, 0, 0, 1]), n.get("scale", [1, 1, 1])
        rest[n.get("name")] = ((t[0], -t[2], t[1]), (r[3], r[0], -r[2], r[1]), (sc[0], sc[2], sc[1]))
    moving = [o for o in bpy.data.objects if o.name.startswith("animated_mesh_") and o.name.endswith(("_move", "_turn"))]
    if not moving:
        return
    events = sorted({a for a in bpy.data.actions if a.name.startswith("mesh animations, state")}, key=lambda a: a.name)
    for o in moving:
        ad = o.animation_data
        if ad is None:
            continue
        for t in list(ad.nla_tracks):        # the importer's (muted) tracks of the other animations
            ad.nla_tracks.remove(t)
        if ad.action in events:              # not played until an event: back to the rest pose
            ad.action = None
            o.rotation_mode = "QUATERNION"
            o.location, o.rotation_quaternion, o.scale = rest.get(o.name, o.matrix_basis.decompose())
    roots = [o for o in moving if o.name.endswith("_move") and not (o.parent and o.parent.name.startswith("animated_mesh_"))]
    scene = bpy.context.scene
    main = bpy.data.collections.new("animated meshes")
    scene.collection.children.link(main)

    def subtree(o):
        yield o
        for c in o.children:
            yield from subtree(c)
    for r in roots:
        for o in subtree(r):
            for c in list(o.users_collection):
                c.objects.unlink(o)
            main.objects.link(o)
    for act in events:
        coll = bpy.data.collections.new(act.name)
        scene.collection.children.link(coll)
        slots = {s.identifier: s for s in getattr(act, "slots", [])}

        def copy(o, parent):
            c = o.copy()                     # shares the mesh, materials and texture actions
            coll.objects.link(c)
            c.parent = parent
            c.matrix_parent_inverse = o.matrix_parent_inverse.copy()
            if o in moving:
                slot = slots.get("OB" + o.name)
                if slot is not None or not slots:
                    c.animation_data_create()
                    c.animation_data.action = act
                    if slot is not None:
                        c.animation_data.action_slot = slot
                elif c.animation_data:
                    c.animation_data.action = None
            for ch in o.children:
                copy(ch, c)
        for r in roots:
            copy(r, r.parent)
        lc = next(l for l in scene.view_layers[0].layer_collection.children if l.collection == coll)
        lc.hide_viewport = True
        coll.hide_render = True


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
    periods = []
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        for node in list(mat.node_tree.nodes):
            if node.type == "TEX_IMAGE" and node.image is not None:
                anims = by_texture.get(os.path.basename(node.image.filepath))
                if anims:
                    _animate_material(mat, node, anims, load_sheet)
                    periods += [len(a["seq"]) * a["duration"] for a in anims if a["looping"]]
    _actions(bpy, [o for o in bpy.data.objects if o.type == "MESH"], job["anims"], job.get("groups", ()))
    _event_meshes(bpy, job["gltf"])
    if job.get("mesh_frames"):
        periods.append(job["mesh_frames"])     # the meshes' looping animation
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    if periods:
        n = 1
        for p in periods:
            n = n * p // math.gcd(n, p) if p else n
        scene.frame_end = n if n <= MAX_FRAMES else min(max(periods), MAX_FRAMES)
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
