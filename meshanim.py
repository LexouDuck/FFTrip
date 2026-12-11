"""
Mesh animations: how a map's animated meshes (windmills, gears, gates, airships…) move.

The mesh-animation chunk of a mesh file (pointer 0x8C, 14620 bytes) holds, after 8-byte
headers: 128 keyframes of 40 s16 (rotation xyz in 1/4096 turns, position xyz, scale xyz in
1/4096, and per axis how to reach it: 5 tween to, 6 tween by, 10 oscillate), 64 instruction
lists of 16 steps (keyframe number, next step number, duration in 1/60 s), and 64 records
whose first byte links a mesh to a parent mesh. List n is for animated mesh n % 8 + 1 in
animation state n // 8: state 0 plays from the start, the others when an event sets them.

Playback follows GaneshaDx: each step tweens the mesh from where it is to (or by) its
keyframe over its duration, then goes to its next step (0: stop). An event's animation
starts from where state 0 left the mesh. A mesh's vertices are
rotated (x, then y, then z), scaled, moved, then transformed by its parent mesh, if any.
All of this is in view space (-x, -y, z), like the rest of fftrip.
"""
import math

import numpy as np

KEYFRAMES = 8
SETS = KEYFRAMES + 128 * 80 + 8
LINKS = SETS + 64 * 64 + 8
TWEEN_TO, TWEEN_BY, OSCILLATE = 5, 6, 10
MAX_FRAMES = 3600            # one minute at 60 fps


def keyframe(chunk, n):
    """Keyframe n (1-based): target rotation (degrees), position, scale and tween types."""
    k = np.frombuffer(chunk, "<i2", 40, KEYFRAMES + (n - 1) * 80).astype(np.float64)
    return dict(rot=np.array([-k[0], -k[1], k[2]]) / 4096 * 360,
                pos=np.array([-k[4], -k[5], k[6]]),             # as added to view-space vertices
                scale=k[8:11] / 4096,
                tween=dict(rot=k[30:33].astype(int), pos=k[33:36].astype(int), scale=k[36:39].astype(int)))


def steps(chunk, index):
    """Instruction list `index` (0..63): [(keyframe, next step, duration)]."""
    o = SETS + 64 * index
    return [(chunk[o + 4 * i], chunk[o + 4 * i + 1], int(np.frombuffer(chunk, "<i2", 1, o + 4 * i + 2)[0]))
            for i in range(16)]


def parent(chunk, index):
    return chunk[LINKS + 4 * index]


def _tween(kind, start, end, p, initial):
    out = start.copy()
    for a in range(3):
        if kind[a] == TWEEN_TO:
            out[a] = end[a] if initial else start[a] + (end[a] - start[a]) * p
        elif kind[a] == TWEEN_BY:
            out[a] = start[a] + end[a] * p
        elif kind[a] == OSCILLATE:
            out[a] = start[a] + end[a] * math.sin(2 * math.pi * p)
        # other kinds (0 and the unknown 9, 17, 18) leave the value where it is
    return out


def simulate(chunk, index, max_frames=MAX_FRAMES, start=None):
    """Rotation (degrees), position and scale of a mesh at each 1/60 s of animation list
    `index`, as (n, 3) arrays, and how it continues past the last frame: ("loop", start
    frame), ("hold", None) when it stops, or ("cut", None) when it runs past max_frames.
    `start`: the mesh's (rotation, position, scale) when the list starts, if it's already
    been placed (else it starts from nothing, and its first step puts it where it says).
    None if the list doesn't start with a keyframe."""
    prog = steps(chunk, index)
    if not 1 <= prog[0][0] <= 128:
        return None
    if start is None:
        rot, pos, scale = np.zeros(3), np.zeros(3), np.ones(3)
        initial = True
    else:
        rot, pos, scale = (np.array(v, np.float64) for v in start)
        initial = False
    frames, seen, i = [], {}, 0
    while True:
        n, nxt, dur = prog[i]
        if not 1 <= n <= 128:
            return _pack(frames, ("hold", None))
        key = (i, tuple(np.round(rot % 360, 3)), tuple(np.round(pos, 3)), tuple(np.round(scale, 5)))
        if key in seen:
            start = seen[key]
            if start and _same(frames[0], frames[start]):
                return _pack(frames[:len(frames) - start], ("loop", 0))   # no lead-in before the loop
            return _pack(frames, ("loop", start))
        seen[key] = max(len(frames) - 1, 0)
        k = keyframe(chunk, n)
        dur = max(dur, 1)

        def at(p):
            return (_tween(k["tween"]["rot"], rot, k["rot"], p, initial),
                    _tween(k["tween"]["pos"], pos, k["pos"], p, initial),
                    _tween(k["tween"]["scale"], scale, k["scale"], p, initial))
        if not frames:
            frames.append(at(0.0))
        for f in range(1, dur + 1):
            frames.append(at(f / dur))
            if len(frames) > max_frames:
                return _pack(frames, ("cut", None))
        rot, pos, scale = at(1.0)
        initial = False
        if nxt == 0:
            return _pack(frames, ("hold", None))
        i = nxt - 1


def _same(a, b):
    return (np.allclose((a[0] - b[0] + 180) % 360 - 180, 0, atol=1e-3) and np.allclose(a[1], b[1], atol=1e-3)
            and np.allclose(a[2], b[2], atol=1e-5))


def _pack(frames, end):
    return dict(rot=np.array([f[0] for f in frames]), pos=np.array([f[1] for f in frames]),
                scale=np.array([f[2] for f in frames]), end=end)


def extend(sim, n):
    """The simulation's values over n + 1 frames (looping, or holding the last frame)."""
    total = len(sim["rot"])
    idx = np.arange(n + 1)
    if sim["end"][0] == "loop" and total > 1:
        start = sim["end"][1]
        period = total - 1 - start
        if period > 0:
            idx = np.where(idx < total, idx, start + (idx - start) % period)
    idx = np.minimum(idx, total - 1)
    return {a: sim[a][idx] for a in ("rot", "pos", "scale")}


def quaternions(rot):
    """(n, 3) rotations in degrees (x, then y, then z) -> (n, 4) quaternions xyzw, without sign
    flips between consecutive ones."""
    h = np.radians(rot) / 2
    cx, sx, cy, sy, cz, sz = np.cos(h[:, 0]), np.sin(h[:, 0]), np.cos(h[:, 1]), np.sin(h[:, 1]), np.cos(h[:, 2]), np.sin(h[:, 2])
    # q = qz * qy * qx
    w = cz * cy * cx + sz * sy * sx
    x = cz * cy * sx - sz * sy * cx
    y = cz * sy * cx + sz * cy * sx
    z = sz * cy * cx - cz * sy * sx
    q = np.stack([x, y, z, w], 1)
    for j in range(1, len(q)):
        if np.dot(q[j], q[j - 1]) < 0:
            q[j] = -q[j]
    return q


def rotation_matrix(deg):
    def r(axis, a):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        if axis == 0:
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        if axis == 1:
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return r(2, deg[2]) @ r(1, deg[1]) @ r(0, deg[0])


def map_animations(chunk, meshes):
    """For a map's animated meshes (numbers 1..8): their parent links, and the animations of
    each animation state that moves something: [dict(state, frames, end, meshes={n: values})]
    with values {rot, pos, scale} as (frames + 1, 3) arrays. A mesh that state 0 doesn't place
    stays still (at no rotation, position 0, scale 1). Events start from where state 0 leaves
    the meshes: the end of their state-0 animation, or the start of its loop."""
    links = {n: parent(chunk, n - 1) for n in meshes}
    links = {n: (p if p in meshes and p != n else 0) for n, p in links.items()}
    anims, placed = [], {}
    for state in range(8):
        sims = {n: simulate(chunk, n - 1 + 8 * state, start=placed.get(n)) for n in meshes}
        if state == 0:
            for n, s in sims.items():
                if s is not None:
                    f = s["end"][1] if s["end"][0] == "loop" else -1
                    placed[n] = (s["rot"][f], s["pos"][f], s["scale"][f])
        sims = {n: s for n, s in sims.items() if s is not None}
        if not sims:
            continue
        # clip length: a whole number of every looping mesh's loop, and long enough for the
        # ones that stop (capped to a minute)
        clip, rest = 1, [1]
        for s in sims.values():
            total = len(s["rot"]) - 1
            if s["end"][0] == "loop" and s["end"][1] == 0 and total > 0:
                clip = clip * total // math.gcd(clip, total)
            else:
                rest.append(total)
        if clip > MAX_FRAMES:
            clip = max(len(s["rot"]) - 1 for s in sims.values())
        length = min(max(clip, max(rest)), MAX_FRAMES)
        values = {n: extend(s, length) for n, s in sims.items()}
        moving = any(np.ptp(v[a], axis=0).max() > 1e-6 for v in values.values() for a in v)
        if state == 0 or moving:
            anims.append(dict(state=state, frames=length, loops=all(s["end"][0] == "loop" for s in sims.values()),
                              meshes=values, moving=moving))
    return links, anims
