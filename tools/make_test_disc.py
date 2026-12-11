#!/usr/bin/env python3
"""Dev tool: build a small synthetic FFT-style disc image (ISO9660 with a MAP folder holding
MAP001: a GNS, a texture, an initial mesh with an animated mesh and texture animations, a
night palette override and a weather override that only changes lighting) to test fftrip.py
without the game. Needs pycdlib (pip install pycdlib).

    python tools/make_test_disc.py test.iso [test.bin]
"""
import io
import struct
import sys

import numpy as np
import pycdlib


def ps1(r, g, b, stp=0):
    return (r >> 3) | ((g >> 3) << 5) | ((b >> 3) << 10) | (stp << 15)


def texture():
    idx = np.zeros((1024, 256), np.uint8)
    yy, xx = np.mgrid[0:256, 0:256]
    idx[0:256] = ((xx // 4 + yy // 4) % 15 + 1)               # page 0: diagonal stripes
    idx[0:256][(xx // 28 + yy // 28) % 2 == 0] = 1            # with a checker
    idx[256:512] = (yy % 16)                                    # page 1: horizontal bands, index 0 = transparent
    idx[0:16, 128:144] = 3                                      # UV animation frames at x=128,144,160
    idx[0:16, 144:160] = 7
    idx[0:16, 160:176] = 11
    idx[0:16, 64:80] = 15                                       # canvas (overwritten by frame 0)
    flat = idx.reshape(-1)
    return bytes((flat[0::2] | (flat[1::2] << 4)).astype(np.uint8))


def palettes(dark=False):
    hues = [(255, 80, 40), (60, 200, 60), (70, 110, 255), (230, 200, 90), (200, 70, 200)]
    out = []
    for p in range(16):
        h = hues[p % len(hues)]
        f = 0.4 if dark else 1.0
        out += [0] + [ps1(*(int(c * f * (0.3 + 0.7 * i / 15)) for c in h)) or 0x8000 for i in range(1, 16)]
    return struct.pack("<256H", *out)


def polys(tq, tt=(), uq=()):
    """tq: [(4 verts, 4 normals, 4 uv, palette, page)], tt same with 3, uq: [4 verts]."""
    b = io.BytesIO()
    b.write(struct.pack("<4H", len(tt), len(tq), 0, len(uq)))
    for t in tt:
        for v in t[0]:
            b.write(struct.pack("<3h", *v))
    for q in tq:
        for v in q[0]:
            b.write(struct.pack("<3h", *v))
    for q in uq:
        for v in q:
            b.write(struct.pack("<3h", *v))
    for t in tt:
        for n in t[1]:
            b.write(struct.pack("<3h", *n))
    for q in tq:
        for n in q[1]:
            b.write(struct.pack("<3h", *n))
    for t in tt:
        uv = t[2]
        b.write(bytes([uv[0][0], uv[0][1], t[3], 0x78, uv[1][0], uv[1][1], t[4], 0, uv[2][0], uv[2][1]]))
    for q in tq:
        uv = q[2]
        b.write(bytes([uv[0][0], uv[0][1], q[3], 0x78, uv[1][0], uv[1][1], q[4], 0,
                       uv[2][0], uv[2][1], uv[3][0], uv[3][1]]))
    b.write(b"\0" * 4 * len(uq))
    b.write(b"\0" * 2 * (len(tt) + len(tq)))
    return b.getvalue()


UP = [(0, -4096, 0)] * 4


# The game's corner order is clockwise seen from a polygon's front (with y pointing down)
def floor_quad(x, z, y, pal, page=0, u=0, v=0):
    return ([(x, y, z), (x, y, z + 28), (x + 28, y, z), (x + 28, y, z + 28)], UP,
            [(u, v), (u, v + 27), (u + 27, v), (u + 27, v + 27)], pal, page)


def wall_quad(x, z, y0, y1):
    # facing -z (towards the viewer); normal (0,0,-1)
    return ([(x, y1, z), (x + 28, y1, z), (x, y0, z), (x + 28, y0, z)], [(0, 0, -4096)] * 4,
            [(0, 0), (27, 0), (0, 23), (27, 23)], 2, 1)


def mesh_file(chunks):
    """chunks: {pointer offset: bytes}"""
    out = bytearray(196)
    for off, data in sorted(chunks.items()):
        while len(out) % 4:
            out.append(0)
        struct.pack_into("<I", out, off, len(out))
        out += data
    return bytes(out)


def lights(top, bottom):
    return b"\0" * 36 + bytes([40, 40, 40]) + bytes(top) + bytes(bottom) + b"\0\0\0"


def initial_mesh():
    tq = [floor_quad(x * 28, z * 28, 0, (x + z) % 2, 0, 28 * x, 28 * z) for x in range(3) for z in range(3)]
    tq.append(floor_quad(28, 0, -24, 1, 0, 0, 0))          # raised tile
    tq.append(wall_quad(28, 0, 0, -24))                      # its front wall
    tq.append(floor_quad(56, 56, -1, 4, 0, 64, 0))           # uses the UV animation canvas
    tri = ([(0, -2, 0), (0, -2, 28), (28, -2, 0)], [(0, -4096, 0)] * 3, [(0, 0), (0, 27), (27, 0)], 1, 0)
    primary = polys(tq, tt=[tri], uq=[[(84, 0, 0), (112, 0, 0), (84, 0, 28), (112, 0, 28)]])
    door = polys([([(-14, -40, 0), (14, -40, 0), (-14, 0, 0), (14, 0, 0)], [(0, 0, -4096)] * 4,
                   [(0, 0), (27, 0), (0, 39), (27, 39)], 1, 0)])
    tex_anim = bytearray(640)
    tex_anim[0:20] = bytes([16, 3, 0, 0, 4, 0, 16, 0, 32, 3, 0, 0, 0, 0, 1, 3, 0, 10, 0, 0])    # UV anim
    tex_anim[20:40] = bytes([1 << 4, 0, 0xE0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 2, 0, 20, 0, 0])  # palette 1
    pal_frames = bytearray(palettes())
    struct.pack_into("<16H", pal_frames, 32, *([ps1(255, 255, 0)] * 16))   # frame 1: all yellow
    anim = bytearray(14620)
    anim[0:8] = bytes([1, 0, 0, 0, 128, 0, 0, 0])
    k = struct.pack("<40h", 0, 1024, 0, 0, 70, -10, 98, 0, 4096, 4096, 4096, *([0] * 19),
                    5, 6, 5, 5, 5, 5, 5, 5, 5, 0)
    anim[8:88] = k              # keyframe 1: by 90 deg around y (tween by), to a place (tween to)
    sets = 8 + 128 * 80
    anim[sets:sets + 8] = bytes([2, 0, 0, 0, 16, 0, 64, 0])
    anim[sets + 8:sets + 12] = bytes([1, 1, 120, 0])          # mesh 1: keyframe 1 over 2 s, again
    return mesh_file({0x40: primary, 0x44: palettes(), 0x64: lights((10, 20, 120), (200, 200, 255)),
                      0x6C: bytes(tex_anim), 0x70: bytes(pal_frames), 0x8C: bytes(anim), 0x90: door})


def gns(rows):
    out = b""
    for kind, arr, tw, typ, lba, size in rows:
        out += struct.pack("<BBBBBBHII4x", kind, 0, arr, tw, 1, typ, 0, lba, (size + 2047) // 2048 * 2048)
    out += struct.pack("<BBBBBBHII4x", 0x22, 0, 0, 0, 1, 0x31, 0, 0, 0) * 3
    return out


def main(iso_path, bin_path=None):
    files = {"MAP001.12": texture(), "MAP001.13": initial_mesh(),
             "MAP001.14": mesh_file({0x44: palettes(dark=True), 0x64: lights((0, 0, 30), (0, 0, 60))}),
             "MAP001.15": mesh_file({0x64: lights((90, 90, 90), (120, 120, 120))})}
    plan = [("MAP001.12", 0x00, 0x17), ("MAP001.13", 0x00, 0x2E), ("MAP001.14", 0x80, 0x2F),
            ("MAP001.15", 0x20, 0x2F)]
    placeholder = gns([(0x22, 0, tw, t, 0, len(files[f])) for f, tw, t in plan])
    iso = pycdlib.PyCdlib()
    iso.new(interchange_level=1)
    iso.add_directory("/MAP")
    iso.add_fp(io.BytesIO(placeholder), len(placeholder), "/MAP/MAP001.GNS;1")
    for n, d in files.items():
        iso.add_fp(io.BytesIO(d), len(d), f"/MAP/{n};1")
    buf = io.BytesIO()
    iso.write_fp(buf)
    lba = {}
    for n in list(files) + ["MAP001.GNS"]:
        lba[n] = iso.get_record(iso_path=f"/MAP/{n};1").extent_location()
    iso.close()
    img = bytearray(buf.getvalue())
    real = gns([(0x22, 0, tw, t, lba[f], len(files[f])) for f, tw, t in plan])
    img[lba["MAP001.GNS"] * 2048:lba["MAP001.GNS"] * 2048 + len(real)] = real
    with open(iso_path, "wb") as f:
        f.write(img)
    print(f"{iso_path}: {len(img) // 2048} sectors")
    if bin_path:      # raw Mode 2 Form 1 sectors (no EDC/ECC, which fftrip doesn't check)
        with open(bin_path, "wb") as f:
            for s in range(len(img) // 2048):
                m, sec = divmod(s + 150, 75)
                mm, ss = divmod(m, 60)
                bcd = lambda v: (v // 10) * 16 + v % 10
                f.write(b"\x00" + b"\xff" * 10 + b"\x00" + bytes([bcd(mm), bcd(ss), bcd(sec), 2])
                        + b"\0\0\x08\0" * 2 + img[s * 2048:(s + 1) * 2048] + b"\0" * 280)
        print(f"{bin_path}: raw 2352-byte sectors")


if __name__ == "__main__":
    main(*sys.argv[1:])
