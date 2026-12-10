"""
Final Fantasy Tactics (PS1) map data: GNS index files, mesh files and texture files of the
disc's MAP directory.

Formats as documented on the FFHacktics wiki (Maps/GNS, Maps/Mesh, Maps/Texture) and as
read by GaneshaDx (https://github.com/Garmichael/GaneshaDx), the community map editor.

GNS: rows of 20 bytes
    0     u8   0x22 / 0x30 / 0x70 (marks a resource row)
    2     u8   room arrangement
    3     u8   bit 7 = night, bits 4-6 = weather (0 none, 1 none alt, 2 light, 3 normal, 4 heavy)
    4     u16  big-endian type: 0x0117 texture, 0x012E initial mesh, 0x012F override mesh,
               0x0130 alternate-state mesh (0x0131 and 0x0180.. are not files)
    8     u32  LBA (CD sector) of the file
    12    u32  file length rounded up to 2048
Mesh file: a 196-byte header of u32 pointers (0 = chunk absent), then the chunks.
Texture file: 256 x 1024 4-bit palette indices (4 texture pages of 256 x 256, stacked).
"""
import math
import struct

import numpy as np

T_TEXTURE, T_INITIAL, T_OVERRIDE, T_ALTERNATE = 0x17, 0x2E, 0x2F, 0x30
TYPE_NAMES = {T_TEXTURE: "texture", T_INITIAL: "initial mesh", T_OVERRIDE: "override mesh",
              T_ALTERNATE: "alternate mesh"}
WEATHER_NAMES = {0: "none", 1: "none-alt", 2: "light", 3: "normal", 4: "heavy"}

P_PRIMARY = 0x40
P_PALETTES = 0x44
P_LIGHTS = 0x64
P_TERRAIN = 0x68
P_TEX_ANIM = 0x6C
P_PAL_ANIM = 0x70
P_GRAY_PAL = 0x7C
P_MESH_ANIM = 0x8C
P_ANIM_MESH = [0x90 + 4 * i for i in range(8)]     # animated meshes 1..8
P_RENDER_PROPS = 0xB0

TEX_W, TEX_H = 256, 1024
TEX_SIZE = TEX_W * TEX_H // 2


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


# ------------------------------------------------------------------------- GNS

class Resource:
    """One GNS row: a texture or mesh file for one map state."""

    def __init__(self, row):
        self.row = bytes(row)
        self.type = row[5]
        self.arrangement = row[2]
        self.night = bool(row[3] & 0x80)
        self.weather = (row[3] >> 4) & 7
        self.lba = u32(row, 8)
        self.size = u32(row, 12)
        self.data = None          # file contents, filled in by the reader
        self.filename = None

    @property
    def state(self):
        return self.arrangement, self.night, self.weather

    @property
    def is_mesh(self):
        return self.type in (T_INITIAL, T_OVERRIDE, T_ALTERNATE)

    def __repr__(self):
        return (f"<{TYPE_NAMES.get(self.type, hex(self.type))} arr={self.arrangement} "
                f"{'night' if self.night else 'day'} weather={self.weather} lba={self.lba} size={self.size}>")


def parse_gns(data):
    """Texture and mesh rows of a GNS file, in file order (duplicates dropped)."""
    out, seen = [], set()
    for o in range(0, len(data) - 19, 20):
        row = data[o:o + 20]
        if row[0] not in (0x22, 0x30, 0x70) or row[4] != 1:
            continue
        if row[5] not in (T_TEXTURE, T_INITIAL, T_OVERRIDE, T_ALTERNATE):
            continue
        r = Resource(row)
        key = (r.type, r.state, r.lba)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def state_name(state):
    """'' for the default state, else e.g. '_night', '_arr1_weather-light'."""
    arr, night, weather = state
    s = ""
    if arr:
        s += f"_arr{arr}"
    if night:
        s += "_night"
    if weather:
        s += f"_weather-{WEATHER_NAMES.get(weather, weather)}"
    return s


def state_label(state):
    arr, night, weather = state
    return f"arrangement {arr}, {'night' if night else 'day'}, weather {WEATHER_NAMES.get(weather, weather)}"


# ------------------------------------------------------------------------- mesh files

class MeshFormatError(ValueError):
    pass


class Polys:
    """One polygon set (the primary mesh or one animated mesh), in the game's raw coordinates
    (x right, y down, z; 16-bit integers). Arrays per polygon type:
      tt / tq   textured triangles / quads: pos (N,3|4,3), nrm (N,3|4,3) float, uv (N,3|4,2),
                pal (N,), page (N,)
      ut / uq   untextured (black) triangles / quads: pos only
    """

    def __init__(self, data, p):
        if p + 8 > len(data):
            raise MeshFormatError("polygon header past end of file")
        ntt, ntq, nut, nuq = struct.unpack_from("<4H", data, p)
        need = 8 + (ntt * 3 + ntq * 4 + nut * 3 + nuq * 4) * 6 + (ntt * 3 + ntq * 4) * 6 \
            + ntt * 10 + ntq * 12 + (nut + nuq) * 4 + (ntt + ntq) * 2
        if p + need > len(data):
            raise MeshFormatError(f"polygon data ({ntt}/{ntq}/{nut}/{nuq}) runs past end of file")
        o = p + 8

        def take(n, dtype, shape):
            nonlocal o
            cnt = int(np.prod(shape)) if n else 0
            arr = np.frombuffer(data, dtype, cnt, o).reshape(shape) if n else np.zeros(shape, dtype)
            o += cnt * np.dtype(dtype).itemsize
            return arr

        self.counts = (ntt, ntq, nut, nuq)
        self.tt_pos = take(ntt, "<i2", (ntt, 3, 3)).astype(np.int32)
        self.tq_pos = take(ntq, "<i2", (ntq, 4, 3)).astype(np.int32)
        self.ut_pos = take(nut, "<i2", (nut, 3, 3)).astype(np.int32)
        self.uq_pos = take(nuq, "<i2", (nuq, 4, 3)).astype(np.int32)
        self.tt_nrm = take(ntt, "<i2", (ntt, 3, 3)).astype(np.float64) / 4096.0
        self.tq_nrm = take(ntq, "<i2", (ntq, 4, 3)).astype(np.float64) / 4096.0
        t = take(ntt, "u1", (ntt, 10)).astype(np.int32)
        q = take(ntq, "u1", (ntq, 12)).astype(np.int32)
        self.tt_uv = np.stack([t[:, 0:2], t[:, 4:6], t[:, 8:10]], 1) if ntt else np.zeros((0, 3, 2), np.int32)
        self.tq_uv = (np.stack([q[:, 0:2], q[:, 4:6], q[:, 8:10], q[:, 10:12]], 1)
                      if ntq else np.zeros((0, 4, 2), np.int32))
        self.tt_pal, self.tq_pal = t[:, 2] & 15, q[:, 2] & 15
        self.tt_page, self.tq_page = t[:, 6] & 3, q[:, 6] & 3
        o += (nut + nuq) * 4 + (ntt + ntq) * 2      # untextured unknowns, terrain bindings

    @property
    def n_polys(self):
        return sum(self.counts)


def _palettes(data, p, n=16):
    if not p or p + n * 32 > len(data):
        return None
    return np.frombuffer(data, "<u2", n * 16, p).reshape(n, 16).copy()


class MeshFile:
    """The chunks of one mesh file that matter for export (None = absent)."""

    def __init__(self, data):
        if len(data) < 0xC4:
            raise MeshFormatError("mesh file shorter than its header")
        self.data = data
        ptr = {o: u32(data, o) for o in range(0x40, 0xC4, 4)}
        ptr = {o: (0 if v >= len(data) else v) for o, v in ptr.items()}   # bad pointer = absent
        self.primary = Polys(data, ptr[P_PRIMARY]) if ptr[P_PRIMARY] else None
        self.anim_meshes = {}
        for i, o in enumerate(P_ANIM_MESH):
            if ptr[o]:
                try:
                    self.anim_meshes[i + 1] = Polys(data, ptr[o])
                except MeshFormatError:
                    pass
        self.palettes = _palettes(data, ptr[P_PALETTES])
        self.pal_anim_frames = _palettes(data, ptr[P_PAL_ANIM])
        p = ptr[P_TEX_ANIM]
        self.tex_anims = ([data[p + 20 * i:p + 20 * i + 20] for i in range(32)]
                          if p and p + 640 <= len(data) else None)
        p = ptr[P_MESH_ANIM]
        self.mesh_anim = data[p:p + 14620] if p and p + 14620 <= len(data) else None
        p = ptr[P_RENDER_PROPS]
        self.render_props = None
        if p and p + 896 + 3200 <= len(data):
            # 896 unknown bytes, then a u16 per polygon slot: 512 textured triangles, 768 textured
            # quads, 64 untextured triangles, 256 untextured quads. Bits 2-13: hidden when the
            # camera looks from each of 12 directions (bit 15: lit)
            self.render_props = np.frombuffer(data, "<u2", 1600, p + 896).copy()
        p = ptr[P_LIGHTS]
        self.background = None
        if p and p + 45 <= len(data):
            # 3 light colours (9 s16), 3 directions (9 s16), ambient (3 u8), then the top and
            # bottom background gradient colours (3 u8 each)
            b = data[p + 39:p + 45]
            self.background = (tuple(b[0:3]), tuple(b[3:6]))


# ------------------------------------------------------------------------- textures and palettes

def decode_texture(data):
    """(1024, 256) uint8 palette indices. Low nibble = left pixel."""
    raw = np.frombuffer(bytes(data[:TEX_SIZE]).ljust(TEX_SIZE, b"\0"), np.uint8)
    out = np.empty(TEX_W * TEX_H, np.uint8)
    out[0::2] = raw & 15
    out[1::2] = raw >> 4
    return out.reshape(TEX_H, TEX_W)


def palette_rgba(pal):
    """16 PS1 colours (u16: r5 g5 b5 stp) -> (16, 4) uint8. 0x0000 is transparent."""
    pal = np.asarray(pal, np.uint32)
    rgb = np.stack([pal & 31, (pal >> 5) & 31, (pal >> 10) & 31], 1)
    out = np.empty((len(pal), 4), np.uint8)
    out[:, :3] = np.round(rgb * 255.0 / 31.0).astype(np.uint8)
    out[:, 3] = np.where(pal == 0, 0, 255)
    return out


# Playback modes (byte 14 of a texture-animation row), as GaneshaDx names them. Only the looping
# ones play by themselves; the others wait for a scripted event (gates opening and so on).
UV_MODES = {0: "disabled", 1: "loop", 2: "pingpong", 5: "trigger", 6: "trigger", 7: "trigger",
            8: "trigger", 21: "trigger-reverse", 23: "trigger-reverse", 24: "trigger-reverse"}
PAL_MODES = {0: "trigger-loop", 3: "loop", 4: "pingpong", 13: "trigger"}


def tex_anim_kind(row):
    """'uv', 'palette' or None for one 20-byte texture-animation row (as GaneshaDx tells them apart)."""
    if row[1] == 3 and row[9] == 3:
        return "uv"
    if row[2] == 0xE0:
        return "palette"
    return None


def uv_anim(row):
    """Canvas and frame layout of a UV animation row; pixel coordinates in the 256x1024 texture."""
    cx, cy = row[0] * 4, row[2]
    fx, fy = row[8] * 4, row[10]
    a = dict(w=row[4] * 4, h=row[6], mode=row[14], frames=row[15], duration=row[17])
    a["canvas"] = (cx % 256, cy + (cx // 256) * 256)
    fpage, fx = fx // 256, fx % 256
    a["frame_pos"] = []
    w, h = a["w"], a["h"]
    if w and h:
        first_row = (256 - fx) // w
        per_row = 256 // w
        for k in range(a["frames"]):
            if k < first_row:
                a["frame_pos"].append((fx + k * w, fy + fpage * 256))
            else:
                r = (k - first_row) // per_row + 1
                c = (k - first_row) % per_row
                a["frame_pos"].append((8 + c * w, fy + r * h + fpage * 256))
    a["playback"] = UV_MODES.get(a["mode"], "unknown")
    a["looping"] = a["playback"] in ("loop", "pingpong")
    return a


def pal_anim(row):
    a = dict(palette=row[0] >> 4, start=row[8], mode=row[14], frames=row[15], duration=row[17])
    a["playback"] = PAL_MODES.get(a["mode"], "unknown")
    a["looping"] = a["playback"] in ("loop", "pingpong")
    return a


# ------------------------------------------------------------------------- animated mesh placement

def _rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def anim_mesh_transform(mesh_anim, index):
    """(M 3x3, t 3) placing animated mesh `index` (1..8) at the first keyframe of its first
    instruction, in GaneshaDx's view space (-x, -y, z), as GaneshaDx's glTF export does.
    None if the mesh has no usable keyframe (it is then left where it is)."""
    if mesh_anim is None:
        return None
    sets = 8 + 128 * 80 + 8
    frame_id = mesh_anim[sets + 64 * (index - 1)]
    if not 1 <= frame_id <= 128:
        return None
    k = np.frombuffer(mesh_anim, "<i2", 40, 8 + (frame_id - 1) * 80).astype(np.float64)
    rot = [-k[0] / 4096 * 360, -k[1] / 4096 * 360, k[2] / 4096 * 360]
    scale = k[8:11] / 4096
    scale = np.where(scale == 0, 1.0, scale)       # an all-zero keyframe would make the mesh vanish
    m = np.diag(scale) @ _rot(2, rot[2]) @ _rot(1, rot[1]) @ _rot(0, rot[0])
    t = np.array([-k[4], -k[5], k[6]])
    return m, t


# ------------------------------------------------------------------------- map states

def hidden_polygons(props, counts):
    """Polygons the game never draws, from whatever direction it's looked at:
    dict(tt, tq, ut, uq) of bool arrays."""
    never = ((props >> 2) & 0xFFF) == 0xFFF
    out, start = {}, 0
    for k, slots, n in zip(("tt", "tq", "ut", "uq"), (512, 768, 64, 256), counts):
        out[k] = np.zeros(n, bool)
        m = min(n, slots)
        out[k][:m] = never[start:start + m]
        start += slots
    return out


class MapState:
    """Everything needed to build one state of a map (arrangement, time of day, weather): each
    chunk is taken from the state's own files when they have it, else from the initial files."""

    def __init__(self, state, texture, mesh_files, initial_files):
        self.state = state
        self.texture = texture                 # (1024, 256) indices
        self.sources = []

        def pick(attr):
            for mf in mesh_files + initial_files:
                v = getattr(mf, attr)
                if v is not None and (not isinstance(v, dict) or v):
                    return v
            return None

        self.primary = pick("primary")
        self.hidden = None
        for mf in mesh_files + initial_files:
            if mf.primary is not None:
                if mf.render_props is not None:
                    self.hidden = hidden_polygons(mf.render_props, mf.primary.counts)
                break
        self.palettes = pick("palettes")
        self.pal_anim_frames = pick("pal_anim_frames")
        self.tex_anims = pick("tex_anims")
        self.mesh_anim = pick("mesh_anim")
        self.background = pick("background")
        self.anim_meshes = {}
        for i in range(1, 9):
            for mf in mesh_files + initial_files:
                if i in mf.anim_meshes:
                    self.anim_meshes[i] = mf.anim_meshes[i]
                    break


class FFTMap:
    """One map: its GNS rows with their files loaded, and the states they describe."""

    def __init__(self, number, gns_data, read_file):
        """read_file(resource) -> bytes of that resource's file, or None if it can't be found."""
        self.number = number
        self.resources = parse_gns(gns_data)
        self.missing = []
        self.errors = []
        self.mesh_files = {}
        self.textures = {}
        for r in self.resources:
            r.data = read_file(r)
            if r.data is None:
                self.missing.append(r)
                continue
            if r.is_mesh:
                try:
                    self.mesh_files[id(r)] = MeshFile(r.data)
                except MeshFormatError as e:
                    self.errors.append(f"{r}: {e}")
            elif len(r.data) >= TEX_SIZE // 2:
                self.textures[id(r)] = decode_texture(r.data)
        init = [r for r in self.resources if r.type == T_INITIAL and id(r) in self.mesh_files]
        self.default_state = init[0].state if init else (0, False, 0)

    def states(self):
        """All states, the default (initial) one first."""
        seen = [self.default_state]
        for r in self.resources:
            if r.state not in seen:
                seen.append(r.state)
        return seen

    def build_state(self, state):
        rs = sorted(self.resources, key=lambda r: r.lba)
        init_files = [self.mesh_files[id(r)] for r in rs
                      if r.state == self.default_state and id(r) in self.mesh_files]
        state_files = [self.mesh_files[id(r)] for r in rs
                       if r.state == state and id(r) in self.mesh_files]
        tex = next((self.textures[id(r)] for r in rs if r.state == state and id(r) in self.textures), None)
        if tex is None:
            tex = next((self.textures[id(r)] for r in rs
                        if r.state == self.default_state and id(r) in self.textures), None)
        if tex is None or not (state_files or state == self.default_state):
            return None
        return MapState(state, tex, state_files, init_files)
