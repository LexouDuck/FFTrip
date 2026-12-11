"""
Polygons the game hides from a camera view because they'd block it.

Each polygon of the primary mesh has flags saying from which camera directions the game
doesn't draw it. From the four views the camera rests at (NE, SE, SW, NW, as GaneshaDx names
them), that's mostly walls, roofs and lids between the camera and what's behind: the near
walls of a room, or the lid over one of the rooms of MAP033. But the game also leaves out
polygons it couldn't see from there anyway (the floor of a room that's closed off from that
side), which aren't in the way of anything.

So a polygon counts as blocking a view if the game hides it from that view and, drawn, it
would be in front of something the game shows from there: each view is drawn (looking
down at it without perspective, from the camera's low and high angles, 26.5 and 39.4
degrees) with the polygons
the game shows from it, then each hidden polygon facing the camera is checked against
that picture.
"""
import hashlib
import math

import numpy as np

VIEW_BITS = (13, 12, 11, 10)            # flags for the NE, SE, SW, NW views (GaneshaDx)
YAWS = (3 * math.pi / 4, math.pi / 4, -math.pi / 4, -3 * math.pi / 4)
PITCHES = (math.radians(26.54), math.radians(39.37))   # the camera's low and high angles
                                                        # above the horizon (GaneshaDx)
PIXEL = 1.0                             # in the game's units (28 per tile)
DEPTH_EPS = 2.0                         # in front by more than this (game units)
MIN_PIXELS = 4                          # covering at least this much of what's shown


def _camera(yaw, pitch):
    back = np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)])
    right = np.cross([0.0, 1.0, 0.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    return back, right, up


def _triangles(polys, kinds):
    """View-space triangles (n, 3, 3), in the game's corner order, and the polygon each is
    part of, as (kind, index)."""
    tris, owner = [], []
    for k in kinds:
        pos = getattr(polys, k + "_pos").astype(np.float64) * [-1, -1, 1]
        if not len(pos):
            continue
        for tri in ([(0, 1, 2), (1, 3, 2)] if pos.shape[1] == 4 else [(0, 1, 2)]):
            tris.append(pos[:, tri])
            owner += [(k, i) for i in range(len(pos))]
    return (np.concatenate(tris) if tris else np.zeros((0, 3, 3))), owner


def _raster(tri2, depth, w, h):
    """Pixels covered by a projected triangle: (ys, xs, depths)."""
    x0, y0 = np.floor(tri2.min(0)).astype(int)
    x1, y1 = np.ceil(tri2.max(0)).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w - 1), min(y1, h - 1)
    if x1 < x0 or y1 < y0:
        return None
    ys, xs = np.arange(y0, y1 + 1)[:, None], np.arange(x0, x1 + 1)[None, :]
    px, py = xs + 0.5, ys + 0.5
    (ax, ay), (bx, by), (cx, cy) = tri2
    det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(det) < 1e-12:
        return None
    l0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / det
    l1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / det
    l2 = 1 - l0 - l1
    inside = (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
    if not inside.any():
        return None
    d = l0 * depth[0] + l1 * depth[1] + l2 * depth[2]
    yy, xx = np.nonzero(inside)
    return yy + y0, xx + x0, d[inside]


_cache = {}


def blockers(polys, props, counts):
    """The polygons the game hides from a camera view they'd block: dict(tt, tq, ut, uq) of
    bool arrays. (A map's states often share their mesh: each mesh is worked out once.)"""
    h = hashlib.sha1(np.ascontiguousarray(props).tobytes())
    for k in ("tt", "tq", "ut", "uq"):
        h.update(np.ascontiguousarray(getattr(polys, k + "_pos")).tobytes())
    key = h.hexdigest()
    if key not in _cache:
        _cache.clear()                  # one map at a time
        _cache[key] = _blockers(polys, props, counts)
    return {k: v.copy() for k, v in _cache[key].items()}


def _blockers(polys, props, counts):
    kinds = ("tt", "tq", "ut", "uq")
    flags, start = {}, 0
    for k, slots, n in zip(kinds, (512, 768, 64, 256), counts):
        f = np.zeros((n, 4), bool)
        m = min(n, slots)
        f[:m] = np.stack([(props[start:start + m] >> b) & 1 for b in VIEW_BITS], 1)
        flags[k] = f
        start += slots
    out = {k: np.zeros(n, bool) for k, n in zip(kinds, counts)}
    tris, owner = _triangles(polys, kinds)
    if not len(tris):
        return out
    hidden = np.array([flags[k][i] for k, i in owner])                   # (n, 4)
    # the front side, for the game's corner order (as fftrip writes the triangles)
    nrm = -np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    for (v, yaw), pitch in ((v, p) for v in enumerate(YAWS) for p in PITCHES):
        if not hidden[:, v].any():
            continue
        back, right, up = _camera(yaw, pitch)
        facing = nrm @ back > 1e-9 * np.linalg.norm(nrm, axis=1)
        sx, sy, depth = tris @ right, -(tris @ up), -(tris @ back)        # depth: farther is bigger
        x0, y0 = sx.min(), sy.min()
        w = int(math.ceil((sx.max() - x0) / PIXEL)) + 2
        h = int(math.ceil((sy.max() - y0) / PIXEL)) + 2
        screen = np.stack([(sx - x0) / PIXEL, (sy - y0) / PIXEL], -1)
        zbuf = np.full((h, w), np.inf)
        for t in np.nonzero(~hidden[:, v] & facing)[0]:                    # what the game shows
            r = _raster(screen[t], depth[t], w, h)
            if r is not None:
                np.minimum.at(zbuf, (r[0], r[1]), r[2])
        for t in np.nonzero(hidden[:, v] & facing)[0]:
            k, i = owner[t]
            if out[k][i]:
                continue
            r = _raster(screen[t], depth[t], w, h)
            if r is None:
                continue
            behind = zbuf[r[0], r[1]]
            if (np.isfinite(behind) & (r[2] < behind - DEPTH_EPS)).sum() >= MIN_PIXELS:
                out[k][i] = True
    return out
