# fftrip — batch map ripper for Final Fantasy Tactics (PS1)

Rips every 3D battle map of the PlayStation version of *Final Fantasy Tactics* into
ready-to-upload folders, one per map, each containing

| file | contents |
|---|---|
| `<name>.gltf` + `<name>.bin` | glTF 2.0: node `map` (the map), `map_view_blockers` (what the game hides from camera views it'd block, see below) + `animated_mesh_N` (the map's moving parts, with their animations), unlit materials |
| `<name>.glb` | with `--formats glb`: the same in one binary glTF file |
| `<name>.dae` | with `--formats dae`: COLLADA 1.4.1, same content |
| `<name>.obj` / `.mtl` | with `--formats obj`: Wavefront OBJ, one object per part |
| `<name>_tex.png` | the map's texture, each tile in its own palette (shared by all the formats; see below) |
| `<name>_tex_animAA_frameFF.png` | texture-animation frames (flowing water, flickering torches, palette cycling…): the rectangle of the texture that animation AA changes, as it looks on the animation's FFth distinct frame (`_partN_` when it changes several rectangles) |
| `<name>.blend` | with `--formats blend`: the model in Blender, with its texture animations playing |

and a `manifest.tsv` listing every model (map number and name, state, polygon counts,
palettes, background gradient colours, which disc files it came from).

None of these formats contain their textures: they reference the PNG files beside them,
since The Models Resource wants textures as separate files. Keep the PNGs next to the
models when moving them.

No GUI needed: plain Python 3.9+ with `numpy` and `Pillow`. The optional `.blend` output
also needs Blender 3.4 or newer (tested with 4.5 and 5.0).

## Install

```
pip install numpy pillow
```

## Usage

```
python fftrip.py "Final Fantasy Tactics.cue" -o fft_maps
python fftrip.py "Final Fantasy Tactics.bin" -o fft_maps --only 1,56,85     # some maps only
python fftrip.py "Final Fantasy Tactics.bin.ecm" -o fft_maps                # ECM images work too
python fftrip.py path/to/MAP -o fft_maps                                   # an extracted MAP folder
python fftrip.py "Final Fantasy Tactics.cue" --dump files                  # copy the MAP folder out (+ lba.tsv)
python fftrip.py "Final Fantasy Tactics.cue" -o fft_maps --formats gltf,blend  # also .blend files
```

Inputs can be `.cue`, raw `.bin` (2352-byte sectors), `.iso`, `.bin.ecm` (decoded to a
temporary `.bin` first, which needs as much free space as the `.bin`), or the disc's `MAP` folder already extracted.
`.chd` / `.pbp` images must be converted to `.bin/.cue` first (e.g. `chdman extractcd`).

| option | effect |
|---|---|
| `--only N,N,...` | only these map numbers (see `map_names.tsv`) |
| `--paths FILE` | where to put each map (see below; `sorted_paths.txt` sorts them by chapter) |
| `--states all\|default` | `all` (default): also write the other states of a map that look different (see below); `default`: only the state a map loads in |
| `--scale S` | metres per game unit (default 1/28: one tile = 1 m) |
| `--palette-textures` | one texture per palette used (`_texNN.png`: the whole tileset in palette NN) instead of one per map |
| `--double-sided` | make every polygon double-sided (leaving out the back-side twins, see below) |
| `--no-anim-meshes` | leave out the animated mesh parts |
| `--no-anims` | don't animate the mesh parts (they stay, still, in their rest pose); the texture animations stay |
| `--keep-hidden` | keep the polygons the game never draws (see below) |
| `--no-view-blockers` | keep the polygons the game hides from camera views they'd block in `map`, instead of in `map_view_blockers` (see below) |
| `--no-tex-anims` | no texture animations: no frame PNGs, none in the `.gltf` (`--gltf-texture-animations`) or the `.blend`, no `texture_animations` in the glTF's extras |
| `--gltf-texture-animations` | put the texture animations in the `.gltf` (see below) |
| `--fps N` | play the animations (mesh parts, textures) at N frames per second (default: 60, the game's) |
| `--formats LIST` | what to write for each model, comma-separated: `gltf` (`.gltf` + `.bin`), `glb`, `dae`, `obj`, `blend` (made by Blender from the glTF, see `--blender`); `none` for the textures only. Default: `gltf` (`--format` is the same option) |
| `--blender PATH` | the Blender executable to use (default: `$BLENDER`, `blender` on the PATH, or the usual install folders) |
| `--tmp DIR` | folder for temporary files (decoded `.ecm` disc images, Blender's job lists...; default: the system's temporary folder) |
| `--blend-pack` | pack the textures into the `.blend` files instead of referencing the PNGs |
| `--dump files` | instead of ripping, copy the disc's MAP folder into `<out>/_dump/files/` with an `lba.tsv` (fftrip reads that folder like the disc), and stop |
| `--list` | list the maps and states that would be ripped (file name, MAPnnn and state), write nothing and stop |
| `-v`, `--verbose` | print more: what is being done, details, and a traceback for each map that fails; also notes in the manifest how many stored normals were turned around (see below) |

### Texture animations and `.blend` files

glTF, COLLADA and OBJ have no way to describe a texture that changes over time (except
with glTF extensions few programs play, which `--gltf-texture-animations` uses: see
below), so in those formats the textures show the first frame and the frames are given as
separate PNGs. Each frame PNG
only holds the rectangle of the texture that the animation changes (a few dozen pixels
across, typically), and only distinct frames are written. The `.gltf` lists, in
`asset.extras.texture_animations`, where each frame goes (`texel_rect`, in pixels of the
texture), in which order the game shows them (`sequence`: which distinct frame each step
of the animation shows, with `playback` saying whether it loops, ping-pongs or waits for an
event) and for how long (`frame_duration_60ths`, per step).

With `--formats blend`, fftrip also makes a `.blend` of each model, in which all of its animations
are on a single timeline: press play (the viewport opens in Material Preview). The scene
runs at 60 fps, the game's frame rate, so each frame lasts as long as in the game (`--fps N`:
the same frames, at N per second).

The timeline starts with the looping animations (water, torches, palette cycling, the
windmill in MAP103…), for up to 10 seconds. Then come the animations that the game plays
on a scripted event, one after the other, each followed by a 2-second pause on its last
frame, while the looping ones keep going. Each starts at a named timeline marker:
`texture animation 05 (trigger)`, `mesh state 1 (event)` (MAP055's airship masts
falling)… To watch one, jump to its marker (or click near it in the timeline) and press
play. `trigger-reverse` animations play their frames backwards (a gate closing).

The game often changes several parts of the texture for one event: MAP001's gate opening
is four animations (both sides of the gate, its shadow on the floor and on the wall).
Event animations that look like they belong together (same playback, number of frames and
timing, each changing a different part of the texture) play together, under one marker
like `texture animations 01, 02, 03, 04 (trigger)`. That's a guess from the data: the
game's event scripts say which ones it actually plays together.

How it works: each texture animation's current frame is a custom property of the mesh
objects (`fftrip_tex_animAA`, -1 when it isn't playing), keyframed in the action `texture
animations`. In the material, an Attribute node reads it and shows that frame in the
animation's rectangle of the texture, taken from a sheet image of all its frames (packed in
the `.blend`). The animated meshes move by the keys on their `animated_mesh_N_move` and
`animated_mesh_N_turn` empties (the mesh objects themselves don't move: they're
children of those).

### Texture animations in the glTF (`--gltf-texture-animations`)

With `--gltf-texture-animations`, the `.gltf` plays the texture animations too, through two
glTF extensions: `KHR_texture_transform`, which lets a material shift where it samples its
texture, and `KHR_animation_pointer`, which lets an animation change that shift over time.
Few programs play them: the [Babylon.js sandbox](https://sandbox.babylonjs.com/) does
(pick the animation in its menu), and Blender's glTF importer brings them in as animated
Mapping nodes in the materials. Programs that don't know the extensions show the model as it
looks without the option. OBJ and COLLADA are the same either way.

Since glTF can't change a texture's pixels, each part of the texture that animations change
gets a material of its own, with a sheet image of every look that part takes on
(`_tex_anim00_sheet.png`, `_tex_anim01_05_sheet.png` for a part that animations 01 and 05
both change; the first look, top left, is the one in the main texture). The polygons are
cut along the edges of those parts (in texture space, so nothing moves) and the pieces
inside use the sheet; the animations step the material from look to look, at the frame
times the game uses. When several animations change the same part, the sheet has every
combination of their frames that occurs.

The animations are those of the `.blend`'s timeline (see above), each one complete by
itself: `looping animations` (everything that loops: one whole cycle of it, up to a
minute), then one per event (`texture animations 01, 02, 03, 04 (trigger)`, `mesh
animations, state 1 (event)`…), each with the looping ones still going and ending with a
2-second pause on its last frame.

fftrip makes the `.blend` files by running Blender in the background on the `.gltf`, once for
the whole run (if `fftrip.py` itself runs inside Blender's Python, or one where the `bpy`
module is installed, it does it directly): `riplib/blend.py`, the same in every *rip script,
imports and saves, and fftrip's `blend.py` adds the texture animations and the timeline in
between. The `.blend` references the PNGs next to it unless `--blend-pack`. Without `gltf` in
`--formats`, the `.gltf` is only written for Blender to read and deleted afterwards (likewise
a plain one, `_blend_source.gltf`, with `--gltf-texture-animations`).

## Output layout

```
fft_maps/
  manifest.tsv
  MAP001_At_Main_Gate_of_Igros_Castle/
      MAP001_At_Main_Gate_of_Igros_Castle.{gltf,bin,dae,obj,mtl}  + _tex.png, _tex_anim00_frame00.png ...
      MAP001_At_Main_Gate_of_Igros_Castle_night.{gltf,bin,dae,obj,mtl} + _night_tex.png ...
  MAP056_Orbonne_Monastery/
  ...
```

With `--paths FILE`, each map goes in the folder given for it in FILE instead: a list of
paths relative to the output folder, one per line, ending with a file (or folder) name
that starts with the map number, e.g. `./CHAPTER_1/Dorter_Slums/MAP032_Slums_in_Dorter.gltf`
puts MAP032 in `CHAPTER_1/Dorter_Slums/`. Only the folders are taken from it, so one line
per map is enough; the files keep their names. Maps it doesn't list stay in
`MAPnnn_Name/`. `sorted_paths.txt` sorts the maps by chapter (battles), cutscene-only
maps, side quests, skirmishes and unused maps.

Folder and file names are the map number plus the battlefield name the game's debug menu
gives it, from `map_names.tsv` (edit it to rename things; maps it doesn't name are just
`MAPnnn`).

### Map states

A map can come in several states: room arrangements (e.g. with and without furniture),
day / night, and weather. Each state can bring its own texture and its own palettes,
geometry, lighting… (anything a state doesn't have is taken from the initial state, as the
game does). Every state that turns out **different** from the ones already written (other
geometry, other textures or palettes) is written to the map's folder with a suffix:
`_night`, `_arr1`, `_weather-light`, `_night_weather-heavy`… Night versions mostly differ
by their palettes. States that only change the lighting or weather effects (neither is part
of the models) come out identical and are only listed in the manifest
("identical to …, not written").

## What it rips (and doesn't)

FFT's 3D models are its maps: every battlefield, plus the cutscene-only and unused ones
(116 named maps plus a few unnamed). Characters and monsters are sprites, the world map is
a flat image, and spell effects are sprites and particles drawn by effect code (no stored
meshes are documented for them), so the maps are what there is to rip as models.

Per map, from the mesh files:

* the **primary mesh**: textured triangles and quads (quads are split in two) and the
  untextured polygons, which the game always draws black (material `untextured_black`);
* the **animated meshes** (up to 8 per map: windmills, gears, gates, airships…) as
  separate parts, with their animations, played as
  [GaneshaDx](https://github.com/Garmichael/GaneshaDx) plays them: each mesh follows a
  list of steps, each turning, moving and scaling it to (or by) a keyframe over some time,
  or swinging it back and forth, and can be attached to another animated mesh. In the
  glTF, each is a node `animated_mesh_N_move` (position, scale) holding
  `animated_mesh_N_turn` (rotation) holding the mesh, and `mesh animations` is what the
  game plays as the map loads, looping if it loops (sampled at 60 fps). The game can switch
  to other lists on events, which move the meshes on from where they are (MAP036's bells
  swing from their belfry): those are the glTF's other animations, `mesh animations, state
  N (event)` (each one also keeps the meshes it doesn't move doing what they did, so
  that it can be played by itself). In a glTF viewer, pick the animation to play (the
  [Babylon.js sandbox](https://sandbox.babylonjs.com/) has a menu for it). In Blender's
  glTF import, the animations are on the `animated_mesh_N_move` and `_turn` empties, not
  on the mesh objects: select one of those empties to find them in the Action Editor (the
  active one plays; the others are muted NLA tracks). OBJ and COLLADA have the meshes
  where the game first puts them, without animation. Some map states hide animated meshes
  by scaling them to nothing and moving them out of sight (MAP047 at night, or in rain):
  meshes that stay hidden through every animation are left out;
* the texture (256×1024, 4 bits per pixel, four 256×256 pages stacked), which each polygon
  colours with one of 16 palettes. Since almost every texel is only ever used with one
  palette (98% of them), fftrip makes a single texture per map, like a tilemap with a
  palette per tile: each texel in the colours of the polygons that use it, texels no polygon
  uses left transparent. The few tiles also used with another palette are copied, in that
  palette, into unused space of the texture, and those polygons' UVs point to the copy. The
  texture is 256 pixels wide and 512 to 1024 tall (its empty pages at the end are left out).
  `--palette-textures` gives the previous layout instead: the whole 256×1024 tileset once
  per palette used, with the UVs as in the game. Colour `0x0000` is transparent (alpha mask);
* texture animations: UV animations (a rectangle of the texture replaced by frames taken from
  elsewhere in it) and palette animations (a palette replaced by a sequence of palettes).
  Looping animations (water, waterfalls, torches…) play by themselves: the main PNGs show
  their first frame, as the game does when the map loads. The others only play on a scripted
  event (a gate opening, a switch…): the main PNGs show the texture as stored. The frames of
  both kinds are also written as `_tex_animAA_frameFF.png`, cropped to what they change
  (see above).

Not exported: terrain data (the gameplay tiles: heights, surface types), lighting (three
directional lights + ambient, which the game applies per vertex; the materials are unlit
and the normals are kept), and the background gradient (its colours are in the manifest).

### Polygons hidden from some camera angles

Each polygon of the map says from which camera angles the game doesn't draw it. Polygons
it hides from every angle, and so never draws, are left out: 278 polygons in 28 maps, such
as two trees in MAP087 (`--keep-hidden` keeps them).

From the four views the camera rests at, the game hides the walls, roofs and lids that
would stand between the camera and what it's meant to show: the near walls of a room, the
lids over MAP033's four rooms (each view opens one of them). Those go in an object of their
own, `map_view_blockers`, next to `map` (24 maps): hide it to see into every room at once.
A polygon goes there if the game hides it from a view and, drawn, it would cover
something the game shows from there (checked by drawing each view from the camera's low
and high angles); polygons hidden only because they couldn't be seen from there anyway
(the floor of a closed-off room) stay in `map`. `--no-view-blockers` keeps everything in
`map`.

### Conventions

* Y up, right-handed. Positions are the game's `(-x, -y, z)` (the same view as GaneshaDx),
  i.e. a 180° turn of the raw data, so nothing is mirrored.
* Units: 1 m = 28 game units by default, so a tile is 1 m wide and one height step
  (12 units) is 0.43 m.
* Polygons are single-sided, as in the game, which only draws their front (given by the
  order of their corners, which fftrip keeps). Rooms can be seen into from the outside, and
  a polygon meant to be seen from both sides (tree, fence, gate, banner) comes as a pair of
  back-to-back twins, like in the game. `--double-sided` makes every polygon double-sided
  instead, and then leaves out the twins, which would otherwise flicker against each other
  (z-fighting).
* Normals are the ones the game stores for lighting. A few of them point behind their
  polygon, which darkens it in the game (and would make it look black in a lit viewer);
  those are turned around.
* UVs are exact: texel coordinates / (256, 1024).

## How it works

The disc's `MAP` folder holds, per map, a `MAPnnn.GNS` index and the files it points to by
CD sector: texture files (always 131072 bytes) and mesh files. fftrip reads the ISO9660
file system of the disc image to find them, reads each GNS row (type, arrangement,
day/night, weather, sector) and builds every state from the rows that apply to it.
Formats follow the [FFHacktics wiki](https://ffhacktics.com/wiki/Maps) (Maps/GNS,
Maps/Mesh, Maps/Texture) and GaneshaDx's reader:

* mesh file: a 196-byte header of pointers; `0x40` primary mesh, `0x44` palettes,
  `0x64` lights and background, `0x6C` texture animations, `0x70` palette-animation frames,
  `0x8C` mesh-animation keyframes, `0x90`–`0xAC` animated meshes 1–8;
* polygon block: 4 counts, then all positions (s16 xyz), the textured polygons' normals
  (s16, 1.0 = 4096), their texture data (u,v per corner + palette + page), then data not
  needed here.

With an extracted MAP folder (no disc), files are matched to GNS rows through the
`lba.tsv` that `--dump` writes; without it, as GaneshaDx does (a map's numbered files in
order = its rows in sector order; textures and meshes matched separately by size).

## Files

| file | |
|---|---|
| `fftrip.py` | command line, input handling, model building, textures |
| `fftmap.py` | GNS / mesh / texture parsing, map states |
| `meshanim.py` | playing the animated meshes' animations |
| `views.py` | which polygons block the camera views (`map_view_blockers`) |
| `gltfanim.py` | texture animations in the glTF (`--gltf-texture-animations`) |
| `export.py` | a ripped map as the riplib model (`riplib/model.py`), which `riplib/export.py` writes as glTF, COLLADA, OBJ and PNG |
| `textures.py` | texture layout, colouring and texture animations (cropped frames) |
| `blend.py` | hook of `riplib/blend.py` for the `.blend` files: runs inside Blender, after the `.gltf` is imported, and animates the textures |
| `riplib/` | code shared by every *rip script (FF8rip, FF9rip, FFTrip, CvSotNrip, MGSrip, MPHDSrip, SotCrip, SC2rip; the same files in each): `discimage.py` + `ecm.py` read disc images (`.cue`/`.bin`/`.iso`/`.bin.ecm`), `ndsrom.py` DS ROMs; `model.py` is the model every ripper builds before writing files (nodes, meshes, skins, materials, animations), which `export.py` writes as glTF, GLB, COLLADA and OBJ |
| `map_names.tsv` | map numbers → names |
| `sorted_paths.txt` | the maps sorted into folders, for `--paths` |
| `tools/make_test_disc.py` | builds a small synthetic disc image to test with (needs `pycdlib`) |
| `tools/render_gltf.py` | software-renders a ripped `.gltf` to a PNG, for checking |

The War of the Lions (PSP) uses the same map format, but keeps the files inside
`fftpack.bin`; it isn't supported.

## License

GPL-3.0, like FF9rip and GaneshaDx.
