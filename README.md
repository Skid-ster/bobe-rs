# bobeRS

A native Rust reimplementation of the **base** of [Bob](https://github.com/Bndrwe/bob) - a 3D
modelling engine with a tiny scripting language - built for Windows with MSVC.

This is an early milestone, not the full engine: it covers the language front end, Bob's core
primitives (box, cylinder, cone, sphere, icosphere, torus, tube, revolve), mesh
transforms/concatenation/materials, boolean operations (union, cut, intersect), edge bevels on
convex solids, the sheet operations (shell, solidify, Catmull-Clark subsurf), mirror/array/radial
patterns, align/on placement, the math builtins, splines and shading controls, the runtime names
(`units`, `del`, `t`/`frame`/`frames`/`fps`), `--set`/`--variant` splicing, OBJ + STL + GLB +
3MF import and OBJ + GLB export
(with `group()` producing a real glTF node hierarchy), a CPU path tracer with a BVH, lights,
camera, world and PNG output, plus a Roblox animation surface: R6/R15 rigs, joint posing with
Roblox easing, KeyframeSequence JSON export and multi-frame rendering (numbered PNGs, GIF,
y4m), with the geometry checks Bob-style tools report.

## What the base supports

- `.pipe` scripts: comments, numeric/string/list/boolean values, top-level variables,
  arithmetic (`+ - * / // % **`), comparisons, `and`/`or`/`not`, the `a if c else b` ternary,
  indexing, comprehensions, user `def` functions with defaults and recursion, shape calls
  with positional and named arguments, and `|` pipe chains.
- Shapes: `box`, `cylinder` (alias `cyl`), `cone`, `sphere`, `icosphere`, `torus`, `tube`,
  `revolve`, `pipe` (hollow cylinder), `polygon` (regular prism), `extrude2d` (an outline
  extruded between two z values, with optional `holes=`), `sweep`, `loft`, `sheet`,
  `text3d`, `gear`, `thread`, `plane`, `arc_tube` and `terrain`, with Bob's defaults,
  `axis=x|y|z`, `z0=`, `at=` and `rot=`. Sculta's shape names work too: `cube`, `uvsphere`,
  `lathe`, `ngon`, `tube_cyl`, `prism`, `text`, `helix`. `load("file.obj")` (alias `import`)
  reads an OBJ, STL, GLB or 3MF mesh from disk, `yup=true` rotating a Y-up OBJ/STL into Z-up
  (a GLB is already turned from glTF's Y-up; a 3MF is Z-up).
- Operations: `move`, `rot`, `scale`, `add` (boolean union), `union`, `cut`,
  `intersect` (true booleans, all taking `at=`), `join` (plain merge), `bevel` (and `fillet`,
  the same cut with a rounded default), `shell`/`solidify`, `offset`, `deform` (bend, twist,
  taper, lattice, curve), `subsurf`, `mirror`, `array`, `radial`, `align`/`on`/`align_z0`,
  `smooth`/`flat` shading, `mat` with Bob's named presets, `color` (colour only), `inst`
  copies and `group` (a GLB node hierarchy).
- Runtime names: `units("mm")` records the scene's unit (geometry stays metres, as in Bob),
  `del("name")` drops a part and its variable, `print(...)` and `clearance(a, b)` write to the
  run's log, and `t`, `frame`, `frames`, `fps` are the
  animation time (a still is frame 0 of 1 at 30 fps; during `render(frames=N)` they are live).
- Animation: `rig("r6")`/`rig("r15")` build a blocky character with named joints,
  `pose(t, joint, (rx, ry, rz), pos=, style=, dir=)` keys joint eulers and translations with
  Roblox easing, `marker(t, name, value)`, `curve(t, joint, value, type=)` and
  `face(t, control, value)` key marker events, `CurveAnimation` quaternion/vector curves and
  face tracks, `clip(...)` sets length/fps/loop/name/priority, and `--out anim.json` writes a
  KeyframeSequence JSON the Studio R6 bridge reads; `render(frames=N)` renders numbered
  PNG frames or a GIF/y4m.
- Math: `sqrt sin cos tan asin acos atan atan2 abs floor ceil round radians degrees exp log
  pow int float min max len sum range linspace clamp lerp ease rand spline bezier resample
  str zip`.
- Checks as values: `volume(part)` and `bbox(part)` return numbers and points,
  `section(part, z)` returns `[area, loops]`, `clearance(a, b)` the nearest distance, and
  `section`, `clearance` and `print(...)` write their lines to the run's log (printed, and
  in the JSON's `log`).
- Scene commands configure the built-in path tracer: `light` (point, area, sun),
  `sun`, `camera`, `world`/`sky`, `ground` and `render` (size, samples, bounces,
  clamp, exposure, seed, threads, tonemap). `group(...)` tags the parts
  it names and builds a real glTF node hierarchy in the GLB.
- Export: OBJ with normals, binary glTF 2.0 (GLB) with metallic-roughness materials (alpha,
  emission, transmission/ior, clearcoat and sheen as glTF extensions), embedded colour,
  roughness and normal maps, group nodes and shared instance meshes, Roblox
  `KeyframeSequence` JSON for a pose clip, and PNG/GIF/y4m renders of the scene.
- Per-part checks printed on every build: welded vertex/triangle counts, watertightness,
  boundary and non-manifold edges, shell count, bounding box, volume and genus. Edges are
  paired by direction, so a closed but inconsistently wound mesh is not watertight.

Coordinates: metres, Z up, degrees - as in Bob. Shapes are centred on the origin; `z0=` sets
their bottom. The GLB exporter rotates to glTF's Y-up convention, so Blender imports it upright.
OBJ is written in Bob coordinates (Z up): set Blender's OBJ importer Up Axis to Z if you use it.

## Grammar

A port of Bob's own recursive descent parser (`src/lang.rt`), so the precedence ladder and the
newline rules are Bob's:

```
program    := stmt*
stmt       := def | IDENT '=' expr | expr
def        := 'def' IDENT '(' params ')' ('=' | ':') expr
params     := (param (','? param)* ','?)?
param      := IDENT ('=' expr)?
expr       := cond ('|' IDENT args?)*
cond       := or ('if' or 'else' cond)?
or         := and ('or' and)*
and        := not ('and' not)*
not        := 'not' not | cmp
cmp        := sum (('=='|'!='|'<'|'>'|'<='|'>=') sum)?      at most one
sum        := term (('+'|'-') term)*
term       := unary (('*'|'/'|'//'|'%') unary)*
unary      := ('-'|'+') unary | power
power      := postfix ('**' unary)?                           right assoc
postfix    := atom ('[' expr ']')*
atom       := NUMBER | STRING | IDENT args?
            | '(' ')' | '(' expr ')' | '(' expr ',' [expr (',' expr)* ','] ')'
            | '[' ']' | '[' expr (',' expr)* ','? ']'
            | '[' expr comp_clause+ ']'
comp_clause := 'for' vars 'in' or ('if' or)?
vars       := IDENT (',' IDENT)* | '(' IDENT (',' IDENT)* ','? ')'
args       := '(' (arg (',' arg)* ','?)? ')'
arg        := IDENT '=' expr | expr
```

- Pipe is the lowest-precedence operator and desugars to a call with the left side as
  argument 0: `a + b | f(x)` is `f(a + b, x)`. Nothing may follow a pipe at a tighter
  precedence (`a | f() + 1` is an error), and `| op` may omit the parentheses.
- `not` binds looser than comparisons (`not a == b` is `not (a == b)`); `**` binds tighter
  than unary minus on its left (`-2**2` is -4) and is right associative.
- Comparisons do not chain: `1 < 2 < 3` is an error on the second `<`.
- Parentheses are overloaded as in Bob: `()` is an empty list, `(a)` is grouping, `(a,)` and
  `(a, b)` are lists. There is one list type in Bob; bobeRS keeps tuples as a distinct value.
- `and`/`or` short-circuit and return an operand (not a boolean), and the ternary is
  `then if cond else other`, right associative.
- Comprehensions: one or more `for` clauses, each with an optional `if` filter; later
  clauses nest inside earlier ones, exactly like Python's nested `for`. The iterable and the
  filter stop at `or_expr`, so a ternary there needs parentheses.
- Newlines end statements (`;` too), but are ignored inside `()`, `[]`, `{}`, and are joined
  away when the next token is `|` or the previous one is `| + - * / =`. So
  `x =\n 5` and a line starting with `|` continue, while `a and\n b` does not.
- The parser refuses nesting deeper than 200 (`recursion too deep`), and `def` params do not
  require commas (`def f(a b)` is two params), both as in Bob.

`bobers spec` prints the same subset with the shape and operation signatures:

```
shapes      box(w, d=w, h=d, z0=, at=, rot=)   centred in X/Y; z0= sets the bottom
            cylinder(r=0.5, h=1, segs=, axis=z)   also spelled cyl
            cone(r0=0.5, r1=0, h=1, segs=, axis=)
            sphere(r=0.5, segs=, rings=)   UV sphere
            icosphere(r=0.5, subdiv=1)
            torus(R=1, r=0.25, segs=, rings=, axis=)   in XY
            tube(path, r=0.08|[r,...], segs=, closed=)  path = [(x, y, z), ...]
            revolve(profile, segs=)       profile = [(r, z), ...] counter-clockwise; also lathe
            pipe(ro=0.5, ri=0.4, h=1, segs=, axis=)   hollow cylinder, also tube_cyl
            polygon(n=6, r=0.5, h=1)       regular prism, also spelled ngon
            extrude2d(pts, z0=0, z1=1, holes=)  extrude a 2D outline, also spelled prism
            sweep(profile, path, scale=, twist=, closed=)
                                          sweep a 2D profile [(x,y),...] along a path
            loft(sections, segs=, t=, align=, closed=, exact=)
                                          (z, [(x, y), ...]) sections, or 3D rings
            sheet(rows, t=0.02, wrap_u=false)  a thickened grid of (x,y,z) rows
            text3d(text, size=0.5, depth=0.1)  block letters, also spelled text
            gear(teeth, module=1, h=1, pressure_angle=20, bore=0)
                                          involute spur gear
            thread(r_minor, r_major=1.15*r_minor, pitch=0.3*r_minor, turns=4, segs=28)
                                          screw thread, also spelled helix
            plane(sx=1, sy=sx, t=0.001)    thin slab
            load(path, yup=false)          an OBJ, STL, GLB or 3MF mesh from disk; also import
            arc_tube(center, rx, rz=rx, start=-90, end=90, r=0.08, segs=)
                                          a tube along an elliptical arc
            terrain(sx=10, sy=sx, height=sx*0.2, res=128, seed=, octaves=6,
                    ridged=, falloff=, scale=, flat=)   noise heightfield solid
            every shape takes z0=, at=(x,y,z)|[points] and rot=(rx,ry,rz)

operations  move(x, y, z)
            rot(x, y, z, deg=true)         rotate about X, then Y, then Z
            scale(s) | scale(x, y, z)
            add(mesh)                     boolean union (at= copies unioned first)
            union(mesh)                   boolean union
            cut(mesh)                     boolean difference: this shape minus mesh
            intersect(mesh)               boolean intersection with mesh
            join(...)                     concatenate meshes and lists of meshes
            add/cut/intersect/union also take at=[points]: a copy at each point
            bevel(edges, w=0.1, segs=1)    chamfer; segs>1 rounds; edges is a selector:
                                          vertical horizontal top_rim bottom_rim outer_rim
                                          rim sharp convex concave all
            fillet(edges, w=0.1, segs=4)   bevel with a rounded default
            mirror(axis=x|y|z)            boolean union with the mirrored copy
            array(n=2, step=(1,0,0))       n copies, unioned; at=[points] places them
            radial(n=6, r=0, axis=z)       n copies turned around the axis, unioned
            shell(t=0.1, open_top=true)    hollow a solid, walls t thick, open top
            solidify(t=0.1, open_top=false)  hollow a solid closed, or thicken a sheet
            subsurf(levels=1, crease=0)    Catmull-Clark; crease= keeps edges sharper
            align(axis, min|center|max, val)   move that side of the part to val
            on(base) / align_z0(z)         stack on another part / set the bottom
            group("a/b", [names], pivot=)  GLB node hierarchy over the named parts
            smooth(angle=35) / flat()      shading; with no mesh they set the default
            mat(name|color=, metallic=, roughness=, emissive=, emission=,
                transmission=, ior=, depth=, clearcoat=, clearcoat_roughness=, sheen=,
                sheen_roughness=, sheen_color=, edge=, texture=, tscale=, round=,
                alpha=, wear=, rough_var=, aniso=, brush=spun|sunburst, dirt=,
                subsurface=, sss_radius=, sss_color=)
            color(r, g, b, alpha=)          set only the colour (a tuple or "#rrggbb")
            inst(part, at=, rot=, scale=, name=)   copies as name_0, name_1, ... (a count)
            units("m"|"cm"|"mm"|"um"|"in"|"ft")   the scene's unit name (geometry stays metres)
            del("name")                   drop a part and its variable

scene       light("point"|"spot"|"area"|"sun", at=, look=|dir=, color=, power=, size=, radius=, angle=, blend=)
            sun(dir, strength=3, color=, angle=)   camera(at, look, fov=40,
                  aperture=, focus=)
            world(top=, horizon=, bottom=, color=, strength=, sun=, sun_strength=,
                  hdri=, physical=,
                  sun_color=, sky=, ground=)
            ground(color=, roughness=, metallic=)
            render(size=(w,h), spp=64, bounces=4, clamp=10, exposure=, seed=,
                   tonemap=aces|none, ground=true, threads=, frames=, fps=, denoise=false,
                   bloom=, lens=, transparent=, view=iso|front|back|left|right|top,
                   studio=, round=)

time        t  frame  frames  fps      live during render(frames=N); a still is frame 0 of 1 at 30 fps

animation   rig("r6") rig("r15")     a blocky character rig; joints(r) lists the motors
            R6 joints:  RootJoint(HRP->Torso) Neck(Torso->Head) Left Shoulder
                        Right Shoulder Left Hip Right Hip
            R15 joints: Root Waist Neck LeftShoulder LeftElbow LeftWrist
                        RightShoulder RightElbow RightWrist LeftHip LeftKnee
                        LeftAnkle RightHip RightKnee RightAnkle
            pose(t, "LeftShoulder", (rx, ry, rz), pos=, style=, dir=)
                                          key a joint euler (degrees) at t seconds,
                                          with an optional position (studs)
            marker(t, "name", value=)      a marker event at t seconds
            curve(t, "LeftShoulder", (qx, qy, qz, qw), type=rotation|position)
                                          a CurveAnimation key: a quaternion
                                          curve, or (rx, ry, rz) as an euler;
                                          type="position" keys a translation
            face(t, "JawDrop", value)      a face-control track key
            clip(length=2, fps=30, loop=false, name=, priority=, part_scale=)
            easing: Linear Sine Back Quad Quart Quint Bounce Elastic Cubic Expo Circ
                    with dir=In|Out|InOut, or easing="QuadInOut"

math        sqrt sin cos tan asin acos atan atan2 abs floor ceil round radians degrees
            exp log pow int float min max len sum range linspace clamp lerp ease
            rand(i, seed=0) spline(pts, n=8) bezier(pts, segs=24) resample(pts, segs=24)

checks      volume(part) bbox(part)     the solid's volume; its [min, max] corner points
            section(part, z)           [area, loops] where the plane z cuts it
            clearance(a, b)            the nearest distance between two parts
            print(...)                 section, clearance and print write lines to the log
```

For `revolve`, run the profile counter-clockwise in the `(r, z)` plane (solid on the left) to get
outward-facing surfaces. Profile corners sharper than ~60 degrees get split normals, so rims stay
crisp while curved walls are smooth.

Booleans need closed, oriented solids (every primitive here is one). They are computed by the
`manifold-rust` kernel and the result is always watertight and manifold; `join` remains a
plain concatenation for when you want overlapping shells.

`shell(t, open_top=true)` erodes the solid inward by `t` along the intersection of each
vertex's face planes, then cuts the inner solid away - Bob's own approach (`ops.rt`). With the
top open the inner surface is lifted through the top first, so the result is a cup with a
watertight rim; with `open_top=false` the cavity stays closed (two nested surfaces). A wall
thicker than the solid has room for is refused. `solidify(t)` is `shell` with the top closed on
a solid, and thickens an open sheet (front copy, back copy, stitched rims) since a sheet has no
inside to hollow. `subsurf(levels, crease=0)` is Bob's Catmull-Clark: each triangle becomes
three quads, so the triangle count grows sixfold per level, and `crease=` keeps edges sharper
than that angle.

## Build, test, run

```sh
cargo build
cargo test
cargo run -- eval examples\base.pipe
cargo run -- eval examples\base.pipe --out examples\base.obj
cargo run -- eval examples\base.pipe --out examples\base.glb --scene
cargo run -- eval examples\boolean.pipe --out examples\boolean.glb --scene
cargo run -- eval examples\bevel.pipe --out examples\bevel.glb --scene
cargo run -- eval examples\ops.pipe --out examples\ops.glb --scene
cargo run --release -- eval examples\character.pipe --render proof\character_render.png
cargo run --release -- eval examples\materials.pipe --render proof\materials_render.png
cargo run --release -- eval examples\glass.pipe --render proof\glass_render.png
cargo run --release -- eval examples\character.pipe --render proof\character_denoised.png --denoise
cargo run --release -- eval proof\denoise_script.pipe --render proof\denoise_script.png
cargo run --release -- eval examples\character.pipe --render preview.png --preview
cargo run -- eval examples\r6_anim.pipe
cargo run -- eval examples\r6_anim.pipe --out proof\r6_wave_walk_idle.json
cargo run --release -- eval examples\r6_anim.pipe --render proof\r6_anim_bob\frame.png
cargo run --release -- eval examples\r6_anim.pipe --render proof\r6_anim_bob.gif
cargo run -- eval examples\r6_rig.pipe --out proof\r6_rig.glb --scene
python proof\make_hdri.py
cargo run --release -- eval proof\hdri.pipe --render proof\hdri_render.png
cargo run --release -- eval proof\shader.pipe --render proof\shader_render.png
cargo run --release -- eval examples\emissive.pipe --render proof\emissive_render.png
cargo run --release -- eval examples\sky.pipe --render proof\sky_render.png
python proof\image_diff.py old.png new.png
cargo run -- eval examples\base.pipe --set outer=0.3
cargo run -- eval examples\base.pipe --variant "outer=0.3" --variant "outer=0.5"
cargo run -- eval examples\base.pipe examples\boolean.pipe --out-dir proof\batch
cargo run -- eval examples\base.pipe --out-dir proof\batch --ext glb --ext obj
cargo run -- spec
```

`--out` writes the last part (as `bob --out` does); `--scene` writes every part, and
`--out anim.json` writes the animation clip. `--out` and `--render` may repeat, and a
`.png`/`.gif`/`.y4m` `--out` is a render (`--render` is the same). `bobers render` is `eval`
that requires a picture output. `--json` prints one JSON line per run in Bob's shape:
`{"script":..., "ok":true, "elapsed_ms":..., "parts": {"mug": {...}}, ...}`, where each part has
Bob's fields - `faces`, `watertight`, `volume`, `bbox_min`, `bbox_max`, `components` (when not
one), `genus` (when not 0), `material` (its name, when not `default`), `boundary_edges`/
`non_manifold_edges` (when not watertight) and `open_at` (the middle of the first leak) - plus
`verts`, `tris` and `surface_area` with `--full`, and the `lights`, `warnings`, `log`, `written`
and `render` summaries when there is something to report. As in Bob, a compact number is
rounded to 4 significant digits (a value below 1e-9 is 0); `--full` implies `--json` and keeps
every field, with exact numbers and `eval_ms`. bobeRS adds `script`, `set` and `units`, and a
`surface` object with the material's colour/metallic/roughness (Bob's `material` field is only
the name, and the `surface` numbers are bobeRS's own, kept exact). Warnings are Bob's: a
material name that is no preset, a named material dropped by a
union, a cut that misses, a part left empty, and parts that almost touch (within 2% of the
smaller one's size, up to 8 parts). `print(...)`, `section(...)` and `clearance(a, b)` fill the
`log`.
`--quiet`/`-q` silences a run (files are still written; as in Bob it also silences
`--json`).
`--out-dir DIR` is Bob's batch: every script (and every `--variant` of it) runs and writes
`DIR/<stem>.<ext>` (`DIR/<stem>_<k>.<ext>` for variant k), with one JSON line per run;
`--ext` picks the extension (it may repeat, and defaults to `glb` with `--out-dir`), and
`--ext png|gif|y4m` renders instead of exporting. One failing run does not stop the rest,
and the exit code is 1 if any failed. `--out` is refused in a batch, as in Bob. The output
folder (and any `--out` parent) is created when missing, a bobeRS extension: Bob needs the
folder to exist.
`--size` takes `WxH` or one number for a square (`W,H` and uppercase `X` are bobeRS
extensions; Bob splits only on a lowercase `x`). A script path of `-` reads stdin, `bobers
spec TOPIC` prints one section of the spec, and `bobers version` prints the version.
`--fps N` overrides `render(fps=)` with a whole number, as in Bob; the script's
`render(fps=)` keeps a real number (bobeRS does not truncate it to a whole number for the
frame loop the way Bob does). `--strict` (the default, as in Bob) rejects a self-crossing
`extrude2d` outline or hole, or a `revolve` profile that crosses itself (an open profile is
checked with its ends joined to the axis); `--no-strict` builds it with a warning instead.
`--set name=value` replaces the expression of the script's first top-level
`name = ...` and `--variant "a=1;b=2"` is one more run on top of `--set` (with `--out`,
variant k goes to `<stem>_<k>.<ext>`, as in Bob's batch mode). Parts are every top-level
statement that produces a mesh, so helper assignments count too - keep knobs as numbers and
build the final shapes in few statements.

`--render out.png` path traces the scene the script described (camera, lights, world, render
settings) and writes a PNG; `--preview` renders 400 px wide at the script's aspect (never
enlarged) with at most 8 samples, `--size WxH` / `--spp N` override the script's settings, and
`--denoise` (or
`render(denoise=true)`) filters the linear frame with OIDN before the tone curve. With
`render(frames=N)` (or `--frames N`) the script is evaluated once per frame with
`t`/`frame` live, and `--render` writes numbered PNGs (`out_0000.png`, ...) or, for a
`.gif` / `.y4m` path, one animated file. As in Bob, frames must be 1 to 10000 and fps 1 to
1000 when rendering.
A script without a `camera(...)` is
framed automatically around its parts, and one without lights gets a default sun, so every
scene renders something.

`examples/base.pipe` is a mug on a saucer exercising `box` (handle), `cylinder` (saucer) and
`revolve` (cup):

```
saucer: V=130 F=256 WT=ok B=0 NM=0 s=1 bbox=[-0.550,-0.550,-0.030]..[0.550,0.550,0.000] vol=0.0285 g=0
mug: V=560 F=1120 WT=ok B=0 NM=0 s=1 bbox=[-0.420,-0.420,0.004]..[0.560,0.420,0.624] vol=0.0562 g=1
```

(`WT` watertight, `B` boundary edges, `NM` non-manifold edges, `s` shells, `g` genus. The mug is
one shell of genus 1: `add` unions the handle onto the cup, so the handle's loop is a
through-hole.)

`examples/boolean.pipe` is the boolean milestone - a mug whose handle is attached with `union`
and a block with a drilled hole made by `cut`:

```
mug: V=226 F=452 WT=ok B=0 NM=0 s=1 bbox=[-0.400,-0.400,0.000]..[0.439,0.400,0.550] vol=0.1013 g=1
block: V=72 F=144 WT=ok B=0 NM=0 s=1 bbox=[0.700,-0.300,0.000]..[1.300,0.300,0.400] vol=0.1159 g=1
```

Both come out as one watertight shell of genus 1: the handle loop is a single through-hole on the
mug, and the drilled cylinder is a single through-hole in the block.

`examples/ops.pipe` is the mesh-operator milestone - a shelled cup, a subdivided blob, a mirrored
wing, an array of studs, a radial ring, `inst` pegs, a grouped arm and hand, a solidified sheet
and a cup stacked with `on`:

```
cup: V=16 F=28 WT=ok B=0 NM=0 s=1 bbox=[-0.300,-0.300,0.000]..[0.300,0.300,0.500] vol=0.0786 g=0
blob: V=218 F=432 WT=ok B=0 NM=0 s=1 bbox=[0.760,-0.240,0.010]..[1.240,0.240,0.490] vol=0.0717 g=0
wing: V=16 F=24 WT=ok B=0 NM=0 s=2 bbox=[-0.950,0.800,0.000]..[0.950,1.000,0.100] vol=0.0120
studs: V=104 F=192 WT=ok B=0 NM=0 s=4 bbox=[-1.050,-0.850,0.000]..[-0.350,-0.750,0.100] vol=0.0030
ring: V=64 F=96 WT=ok B=0 NM=0 s=8 bbox=[-0.450,0.750,0.000]..[0.450,1.650,0.100] vol=0.0040
peg_0: V=22 F=40 WT=ok B=0 NM=0 s=1 bbox=[-0.030,-0.529,-0.075]..[0.030,-0.471,0.075] vol=0.0004 g=0
peg_1: V=22 F=40 WT=ok B=0 NM=0 s=1 bbox=[0.220,-0.529,-0.075]..[0.280,-0.471,0.075] vol=0.0004 g=0
peg_2: V=22 F=40 WT=ok B=0 NM=0 s=1 bbox=[0.470,-0.529,-0.075]..[0.530,-0.471,0.075] vol=0.0004 g=0
arm: V=8 F=12 WT=ok B=0 NM=0 s=1 bbox=[-1.260,0.740,0.000]..[-1.140,0.860,0.600] vol=0.0086 g=0
hand: V=8 F=12 WT=ok B=0 NM=0 s=1 bbox=[-1.300,0.760,0.600]..[-1.100,0.840,0.700] vol=0.0016 g=0
sheet: V=144 F=288 WT=ok B=0 NM=0 s=1 bbox=[-0.500,-1.700,0.000]..[0.500,-0.700,0.300] vol=0.0449 g=1
part11: V=16 F=28 WT=ok B=0 NM=0 s=1 bbox=[-0.300,-0.300,0.490]..[0.300,0.300,0.990] vol=0.0786 g=0
```

The cup is the 0.6x0.6x0.5 solid minus its 0.06-thick walls' cavity (0.0786 = 0.18 - 0.48 * 0.48 *
0.44, exactly the hand number). The subdivided blob is lighter than its 0.125 box, the mirrored
wing and the array/radial patterns kept every copy as its own shell, and the solidified sheet is
a genus-1 ring. In the GLB the three pegs share one mesh (10 meshes for 12 parts) and `group()`
built a node hierarchy: `arm` is a child of the scene, `hand` a child of `arm`, and each part a
child of its group node.

## Test output

```
running 392 tests
...
test result: ok. 383 passed; 0 failed; 9 ignored; 0 measured; 0 filtered out

Running unittests src\main.rs
running 13 tests
.............
test result: ok. 13 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

Running tests\cli.rs
running 13 tests
.............
test result: ok. 13 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

Running tests\corpus.rs
running 2 tests
..
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

Running tests\e2e.rs
running 17 tests
test base_example_builds_a_saucer_and_a_mug ... ok
test base_example_exports_obj_and_glb ... ok
test bevel_example_builds_watertight_parts ... ok
test boolean_example_builds_a_genus_1_mug_and_block ... ok
test boolean_example_exports_glb ... ok
test cli_evaluates_and_writes_both_formats ... ok
test cli_exports_animation_json ... ok
test cli_renders_a_png_preview ... ok
test cli_renders_a_textured_part ... ok
test cli_renders_numbered_animation_frames ... ok
test cli_renders_transparent_rgba ... ok
test cli_set_and_variant_splice_top_level_values ... ok
test cli_spec_prints_the_subset ... ok
test ops_example_builds_and_exports_a_group_hierarchy ... ok
test path_traced_scene_writes_a_png ... ok
test r15_glb_blends_at_the_elbow ... ok
test rig_glb_exports_the_joint_hierarchy ... ok
test result: ok. 17 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

Running tests\mcp.rs
running 2 tests
..
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
```

The unit tests cover the lexer (spans, escapes, errors, line joining, `;`, bracket-depth newlines),
the parser (every production of the ladder above, precedence pairs, non-chaining comparisons,
the depth guard, comprehension variables, def forms, error positions), every primitive
(vertex/triangle counts, closedness, volume, crease normals), transforms and appends,evaluation (variables, arithmetic and Bob's list/string operators, short-circuiting,
ternaries, indexing, `def` defaults/recursion/shadowing, comprehensions, both recursion
guards, materials, all error classes), both exporters (OBJ face offsets; GLB header/chunks,
Y-up conversion, material dedupe, sRGB-to-linear, the material extensions, and the packed
roughness/normal maps), booleans: a `Geometry` <-> `MeshGL`
round trip, hand-checked cut/union/intersect volumes, a drilled box and a mug with a unioned
handle (both genus 1), a cut that splits into two shells, disjoint union/intersection, unit
normals after a boolean, and a deterministic property test over random box pairs asserting
watertightness, `vol(A cut B) <= vol(A)`,
`max(vol A, vol B) <= vol(A union B) <= vol A + vol B` and
`vol(A intersect B) + vol(A cut B) ~= vol(A)`;
and the step-4 builtins: cone/torus/icosphere/tube primitives, axis and placement
(`z0=`, `at=`, `rot=`), keyword aliases, Bob's defaults, `smooth`/`flat` shading, math
functions (with `rand` pinned to independently computed SplitMix64 values), `range`,
spline/resample, `join` as a merge, material presets and `inst` copies. The Sculta aliases and
the added primitives have their own tests: `cube`/`uvsphere`/`lathe`/`ngon`/`tube_cyl`/`prism`/
`plane`, `chamfer`/`translate`/`rotate`/`material`/`subtract`/`instance`, and keyword aliases
(`radius=`, `segments=`, `count=`), with `pipe`, `polygon` and `prism` also checked directly in
`geom` (watertight, genus, volume; `prism` includes a concave L outline through ear clipping).
The modelling primitives have their own tests: `sweep` (a mitred L path keeping its volume,
a taper, a closed ring of genus 1), `thread` (watertight between its minor and major
cylinders), `text3d` (glyph lookup and per-glyph extents), `sheet` thickening a grid (and a
wrapped one into a tube), `loft` between z sections and 3D rings (a cone from a tip),
`gear` (between its root and tip cylinders, a bore making it genus 1, Sculta's validation)
and `extrude2d` holes through the evaluator. Import has its own tests: an OBJ box with
quads, negative indices and `v/vt/vn` tokens, our own OBJ export round-tripped, a concave
ngon ear-clipped, ASCII and binary STL, the weld tolerance scaling with the model, and the
errors (a missing file, an unknown extension, a face past the vertex list, a non-finite
coordinate). The GLB/3MF readers are pinned too: our own GLB export round-tripped exactly
(positions, normals, faces and the material fields), group-node placement, a foreign GLB
with TRS nodes, a strip and a material, the material extensions round-tripped, a 3MF build
tree with components, units and basematerials, and the container errors (a truncated GLB,
an external buffer, a non-zip 3MF, a missing model part) plus the STEP refusal; the
evaluator checks `load`/`import` with `yup=`, `z0=` and a GLB (where `yup=` does not turn it
twice). The strict outline
check is tested on a bowtie outline (an error, or built with a warning under `--no-strict`),
a crossing hole, a crossing revolve profile joined to the axis, and clean rings, with the
CLI flag itself driven end to end. The geometry queries are checked too: `volume`/`bbox`,
`section` of a box and of a pipe (two loops), `clearance` between boxes, `print` and the
log order, `color` leaving the rest of the material alone, `bezier` through its control
points, `arc_tube`'s arc, and `terrain` (watertight, spanning its footprint, deterministic,
with a basin dipping below the ground).
Bevel has its own
tests: chamfered and rounded boxes (watertight, genus 0, volume shrinks), a top-rim-only cut
that leaves the bottom footprint, per-selector differences, a chamfered cylinder rim, a width
clamped instead of emptying the solid, unchanged output when no edge is sharp, an L prism
rebuilt through the z-prism path (vertical rounding and a rim), a prism with a drilled hole
whose rim bevel keeps its through-hole, a torus through the boolean-cutter path (genus kept,
convex cuts shrink it while concave fills grow it), a concave fill that adds material, a
refusal on an open mesh and the argument errors. The mesh operators have their own tests: a welded box
topology, open and closed shells (watertight, exact hand volumes, the cavity as a second
surface, a thickness that does not fit refused), a sheet thickened to its exact volume and a
solid hollowed, Catmull-Clark counts (six triangles per triangle per level), watertightness,
volume convergence and creases, mirror doubling a solid off the plane but merging one that
straddles it, array/radial copy counts and summed volumes, align min/center/max, offset moving
a box's surface to the exact grown and shrunk volumes and a cylinder's to its widened prism,
and every deform mode (bend keeps the arc length, twist turns the ends, taper scales along
the axis, lattice maps a box onto its 8 corners exactly, curve follows a 3D path and refuses
a degenerate one). The
evaluator adds `shell`/`solidify`/`subsurf`, `mirror`/`array`/`radial`/`align`/`on`, `group`
(part tagging by name and inst copies, pivots recorded, no match is an error) and `inst`'s
shared mesh ids. The GLB exporter tests group node names, parents, translations and
pivot-relative mesh data, plus one mesh serving several inst nodes. The runtime surface adds
tests for `units` (recorded, not rescaled), `del` (drops a part and its name), the time names
(and a script variable shadowing them), `bevel`/`fillet` through the evaluator, and the CLI's
`--set`/`--variant` splicing. The path tracer has its own tests: the BVH against brute force on
random triangles and rays (plus hits, misses, back faces and shadow rays), the sampling
statistics (the cosine hemisphere's mean cosine and a pi estimate from uniform hemisphere
samples, stratification cells, GGX/VNDF half vectors above the surface, sRGB round trips), and
whole renders (a sphere on a plane is finite, non-black, not firefly-blown and deterministic;
an empty scene shows the sky; the PNG header and size). The animation surface has its own
tests: the R6 and R15 rigs (joint counts and names, the Studio part tree, name resolution with
and without spaces, the rest pose landing every part on its table centre), every easing style
and direction at both endpoints and monotonic where it should be (with Back/Elastic overshoot
and Bounce's return checked), pose key interpolation and clamping, easing reshaping the
interpolation, the Studio clip parse -> export round trip (delta 0), the export schema fields,
and the evaluator's `rig`/`pose`/`clip`/`joints` with live time names and a posed rig. The
end-to-end tests evaluate the
example scripts and also drive the built CLI binary, including a traced scene written to
`proof/trace_test.png`, a `--preview` PNG, numbered animation frames, an animation JSON
export and the rig GLB's joint hierarchy through the CLI.

## Corpus

Eight real scripts from the upstream repository are checked in under `tests/corpus/` (their
upstream paths, URLs, sizes and sha256 sums are in `tests/corpus/MANIFEST.md`) and asserted by
`tests/corpus.rs`:

| File | Parse | Eval |
|---|---|---|
| `bench/tasks/pipe_tee.pipe` | ok | ok (axis= and z0= on cylinders, booleans) |
| `bench/cases/76_positional_segs.pipe` | ok | ok (cone, torus, at=, aliases) |
| `examples/threejs_scene.pipe` | ok | ok (bevel on boxes, material keywords, lights/camera/world/render) |
| `bench/cases/20_nested_comprehension.pipe` | ok | ok (add(at=), range) |
| `bench/cases/83_default_uses_param.pipe` | ok | ok (1 part: `def post(r, h=r * 4)`) |
| `examples/tree.pipe` | ok | ok (spline/resample/tube, join, inst, smooth/flat) |
| `bench/cases/54_expr_deep_parens.pipe` | error: `recursion too deep` | - |
| `bench/cases/55_expr_deep_chain.pipe` | ok | error: `recursion too deep` (eval guard) |

A recorded skip is asserted to fail with the same reason, so it cannot silently turn into a
pass: when a builtin lands, the table must move to "ok".

## Blender proof

`examples/base.glb` was imported headless into Blender 5.3.1 and rendered with EEVEE:

```
IMPORT_OK objects=2 vertices=972 polygons=1316
  object='saucer' verts=258 materials=['material_0']
  object='mug' verts=714 materials=['material_1']
BOUNDS min=(-0.55, -0.55, -0.03) max=(0.56, 0.55, 0.624) size=1.694
RENDER_OK proof/base_render.png
```

The render is saved at `proof/base_render.png` (720x720): the mug stands upright on its saucer
with correct material colours, which proves the GLB loads, is oriented correctly and carries its
meshes and materials. Reproduce with:

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --python-exit-code 1 `
  --python proof\render_proof.py -- examples\base.glb proof\base_render.png
```

`examples/boolean.glb` gets the same treatment:

```
IMPORT_OK objects=2 vertices=623 polygons=596
  object='mug' verts=470 materials=['material_0']
  object='block' verts=153 materials=['material_1']
BOUNDS min=(-0.4, -0.4, 0.0) max=(1.3, 0.4, 0.55) size=1.958
RENDER_OK proof/boolean_render.png
```

The render at `proof/boolean_render.png` (720x720) shows the mug with the handle fused to the
wall - the loop's through-hole is visible - and the block with the drilled hole, each with its
material colour. That proves the boolean output is a closed solid that survives GLB export and
import. Reproduce with:

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --python-exit-code 1 `
  --python proof\render_proof.py -- examples\boolean.glb proof\boolean_render.png
```

`examples/bevel.glb` (from `examples/bevel.pipe`: top-rim `segs=2`, all-edge `segs=1` and
all-edge `segs=3`) gets the same treatment:

```
IMPORT_OK objects=3 vertices=520 polygons=420
  object='plinth' verts=96 materials=['material_0']
  object='chamfer' verts=156 materials=['material_1']
  object='rounded' verts=268 materials=['material_2']
BOUNDS min=(-1.0, -1.0, 0.0) max=(1.0, 1.0, 0.75) size=2.926
RENDER_OK proof/bevel_render.png
```

The render at `proof/bevel_render.png` (720x720) shows the slab with its rounded top rim, the
gold block with single-segment chamfers and the steel block with three-segment rounded edges -
bevel output that is closed, correctly shaded and survives GLB export/import. Reproduce with:

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --python-exit-code 1 `
  --python proof\render_proof.py -- examples\bevel.glb proof\bevel_render.png
```

`examples/ops.glb` (from `examples/ops.pipe`) goes through `proof/ops_proof.py`, which also
checks the imported hierarchy and the shared mesh data:

```
IMPORT_OK meshes=12 empties=2
  object='arm' type=EMPTY parent=None
  object='arm.001' type=MESH parent='arm'
  object='hand' type=EMPTY parent='arm'
  object='hand.001' type=MESH parent='hand'
  ...
HIERARCHY_OK arm='arm' -> hand='hand'
SHARED_MESH_OK pegs=['peg_0', 'peg_1', 'peg_2'] data=peg_0
BOUNDS min=(-1.3, -1.7, -0.075) max=(1.24, 1.65, 0.99) size=4.337
RENDER_OK proof/ops_render.png
```

The render at `proof/ops_render.png` shows the shelled cup (its rim and cavity visible), the
subdivided blob, the mirrored plate, the gold studs, the copper ring, the solidified tube sheet
and the stacked cup - and the arm/hand group nodes really are a parent chain with the pegs
sharing one mesh datablock. Reproduce with:

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --python-exit-code 1 `
  --python proof\ops_proof.py -- examples\ops.glb proof\ops_render.png
```

## Roblox animation

`rig("r6")` / `rig("r15")` build the classic blocky character with Roblox's own joint names,
`pose(t, joint, (rx, ry, rz), style=, dir=)` keys a joint euler at a time in seconds, and
`clip(length=, fps=, loop=, name=, priority=)` describes the clip. `--out anim.json` writes a
Roblox-style `KeyframeSequence` JSON - the same schema a real Studio export uses (`name`,
`fps`, `lengthSeconds`, `priority`, `partScale`, and per keyframe a `time`/`name` and a pose
tree of `position`/`eulerDeg`/`cframe` per joint) - and `--render frames.png` (or `.gif` /
`.y4m`) renders the frames with `t` live.

A clip carries more than pose rotations: `pose(t, joint, euler, pos=(x, y, z))` also keys a
translation on the pose tree (the `position` and `cframe` a Studio export has), `marker(t,
"name", value=)` adds a marker event, `curve(t, joint, value, type=)` keys a
`CurveAnimation` curve - a quaternion rotation (`(qx, qy, qz, qw)`, or an euler converted to
one) or, with `type="position"`, a translation vector - and `face(t, "JawDrop", value)` keys
a face-control track. A rotation or position curve overrides the pose keys of its part while
it has keys, and markers, curves and face tracks round-trip through
`Clip::to_json`/`Clip::from_json` exactly.

`examples/r6_anim.pipe` is the R6 wave + walk + idle proof, its keys mirroring the real Studio
clip:

```
r = rig("r6")
clip(length=3.2, fps=30, loop=false, name="R6WaveWalkIdle", priority="Action")
pose(0.5, "Right Shoulder", (-90, 0, 0))
...
```

The JSON round trip is checked exactly: `tests/fixtures/clip_wave_walk_idle.json` is the real
Studio export, parsed and re-exported by `Clip::from_json` -> `Clip::to_json`, and every
keyframe, pose name, weight, position, euler, cframe and child order compares equal (worst
delta 0, well under the 1e-6 bound).

### Rig GLB proof

`examples/r6_rig.pipe` exported with `--out proof\r6_rig.glb --scene` and imported headless:

```
IMPORT_OK meshes=6 armature='R6' bones=7
  joint='HumanoidRootPart' parent=None
  joint='Torso' parent='HumanoidRootPart'
  joint='Head' parent='Torso'
  ...
PIVOTS_OK
  part='Torso' skinned=armature groups=7
  part='Head' skinned=armature groups=7
  ...
SKIN_OK
WEIGHTS_OK blended={'Torso': 24, 'Head': 12, 'Left Arm': 12, 'Right Arm': 12, 'Left Leg': 12, 'Right Leg': 12}
DEFORM_OK smooth_gap=0.000000 rigid_gap=0.422618
BOUNDS min=(-1.0, -0.775, -1.5) max=(1.0, 0.342, 1.204) size=3.544
ENGINE BLENDER_EEVEE
RENDER_OK proof/r6_rig_render.png
```

The GLB now carries a real glTF skin: the rig's joint nodes are the armature's joints (with inverse bind matrices), so Blender imports a 7-bone armature whose bone parentage is the Motor6D tree, and every body part is a skinned mesh with an armature modifier and one vertex group per joint. The pivots are checked numerically (Head 0.5 m above Torso, shoulders +/-0.5 m at 0.25 m, hips at -0.5 m). The weights are smooth, not rigid: each vertex blends between its part's joint and the joint across a seam by signed distance to the seam plane, every vertex's weights sum to 1, and the seam rings carry two joints at half weight each (the Head's whole bottom ring blends with Torso). The proof then poses the neck 50 degrees: the head's bottom ring stays on the torso's top ring (gap 0.000000 m) where a rigid head would separate them by 0.422618 m. The render at `proof/r6_rig_render.png` is the blocky R6 character with the neck turned and the left arm raised, the seams bending smoothly.

### R6 animation proof

`proof/r6_wave_walk_idle.json` is `examples/r6_anim.pipe` exported by bobeRS; the Studio R6
bridge (`episode/roblox_bridge/blender/r6_import/convert_r6_to_blender.py`) reads it into a
97-frame armature plan, and `proof/r6_anim_proof.py` bakes it, runs its numeric pose test and
renders frames:

```
PLAN_OK name=R6WaveWalkIdle bones=7 frames=97 fps=30 end=96 partScale=0.5
numeric test: worst euler delta 0.000000 deg | worst mesh rot delta 0.000400 deg | worst mesh centre delta 0.000000 m
rendered proof/r6_anim/f021.png
...
DONE
```

`proof/r6_anim/f000.png` (idle), `f021.png` (arm raised in the wave), `f060.png` and
`f072.png` (the two walk phases) were viewed: the right arm rises sideways to shoulder height
and rocks, and the legs scissor in opposite directions even though both hips carry the same
euler values (the mirrored joint frames).

The same clip through bobeRS's own path tracer, 16 frames at 320x400:

```
cargo run -- eval examples\r6_anim.pipe --render proof\r6_anim_bob\frame.png
cargo run -- eval examples\r6_anim.pipe --render proof\r6_anim_bob.gif
```

`proof/r6_anim_bob/frame_0000.png` (idle), `frame_0003.png` (wave) and `frame_0010.png`
(walk) were viewed, and `proof/r6_anim_bob.gif` is the assembled 16-frame GIF.

Reproduce the Blender side with:

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --python-exit-code 1 `
  --python proof\r6_anim_proof.py -- proof\r6_wave_walk_idle.json proof\r6_anim
```

### MCP server

`bobers-mcp` is a stdio Model Context Protocol server (the official Rust SDK, `rmcp`), so an agent can drive the rig and animation surface directly:

| Tool | What it does |
|---|---|
| `rig_info` | a rig's joints (motors, parents, C0/C1 frames) and body parts, in Roblox studs |
| `pose_clip` | builds a clip from pose keys, markers, `CurveAnimation` curves and face tracks; returns `KeyframeSequence` JSON, or writes it to `path`; also publishes it to the Studio bridge |
| `write_rig_glb` | exports the rig as a skinned GLB with smooth weights |

`cargo run --bin bobers-mcp` serves it on stdin/stdout. In OpenCode:

```sh
opencode mcp add bobers -- cargo run --bin bobers-mcp
```

or, in `opencode.jsonc`:

```jsonc
{
  "mcp": {
    "servers": {
      "bobers": { "type": "local", "command": ["cargo", "run", "--bin", "bobers-mcp"] }
    }
  }
}
```

`tests/mcp.rs` spawns the binary and speaks the protocol over stdio: the 2026-07-28 `server/discover` probe followed by requests without `initialize`, and the legacy `initialize` handshake followed by `tools/list` and a `tools/call` of all three tools.

The server also drives Roblox Studio through the Studio bridge in `studio_bridge/`.
`bobers-mcp` serves a small HTTP mailbox on `127.0.0.1:7878` (`BOBERS_BRIDGE_PORT`
overrides it), and the `BobersBridge` Studio plugin polls it: every clip `pose_clip`
builds is published there as a baked copy (all parts sampled at the clip's fps, so
`CurveAnimation` curves and the pose easing play through the `KeyframeSequence`), and the
plugin registers it, plays the `Animation` on an R6/R15 rig and also drives a
`FaceControls` instance from the face tracks (status under `ServerStorage.BobersBridge`,
reports back over `POST /ack`). In edit mode the plugin poses the rig itself, by driving
each `Motor6D`'s `C0` from the same sampled clip, since Studio's Animator only evaluates
the track in Run/Play mode. Install the plugin from `%LOCALAPPDATA%\Roblox\Plugins`,
allow HTTP requests in the place, and run the server - `studio_bridge/README.md` has the
steps, the design trade-offs and the limits. `studio_bridge/send_clip.ps1`
is a demo sender with no MCP client, and `studio_bridge/demo_rig.luau` builds the R6 test rig.

## Path tracer proof

The built-in CPU path tracer rendered two scenes at 720x1280 with 64 samples per pixel
(16 threads on an i5-13400, release build, idle machine on the Ultimate Performance plan,
median of three runs): `examples/character.pipe` in 23.5 s and `examples/materials.pipe`
in 53.6 s. The earlier 13.3 s / 21.4 s were recorded before the QMC sampler, MIS, the
material extras and the sky/environment work landed and do not reproduce on the current
build; they are kept here as history only.

### Path tracer performance

The path tracer was optimized without changing the image: the same seed still produces
the same sample sequence, and only the BVH's tie-breaking between exactly equal hits can
differ. Measured back-to-back on this machine (i5-13400, 16 threads, release build,
720x1280 at 64 spp):

| Scene | Before | After | Speedup |
|---|---|---|---|
| `examples/character.pipe` | 15.2 s | 11.1 s | 1.37x |
| `examples/materials.pipe` | 24.7 s | 16.9 s | 1.46x |
| `character.pipe --preview` (225x400, 8 spp) | 0.21 s | 0.16 s | 1.31x |

Each render is one frame, so seconds per frame equals the render time. Against the
pre-change renders: 99.99 dB (character), 97.11 dB (materials) and bit-identical for the
preview.

That table records one optimisation and is not reproducible now (its "before" build no
longer exists). Re-measured on the current build, same machine and settings (median of
three runs):

| Scene | Current build |
|---|---|
| `examples/character.pipe` (720x1280, 64 spp) | 23.54 s |
| `examples/materials.pipe` (720x1280, 64 spp) | 53.65 s |
| `character.pipe --preview` (400x711, 8 spp) | 1.32 s |

The current build is slower than the optimised numbers: many per-sample features landed
after that measurement (the QMC sampler, MIS and the light-selection schemes, the
material extras, the sky and environment tables), so the rows are not comparable. The
preview row also changed resolution - `--preview` is 400 px wide at the script's aspect
(400x711 for character.pipe), not the 225x400 of the old row.

What changed: thin LTO with one codegen unit; the BVH's nodes, triangles and test vectors
in SSE-backed `Vec3A` (the same floats, four lanes at a time); triangle edges and the face
normal precomputed at build time; children slab-tested once and visited front-to-back so a
hit tightens the tests that follow; four-row tiles in the parallel loop for load balance;
and per-material and per-pixel constants (GGX alpha, `f0`, diffuse scale, the
stratification grid) hoisted out of the sample loop.

### Sampler and denoiser

Two further changes cut the grain itself:

- **Owen-scrambled Sobol sampling** (`sobol_burley` 0.5.0): each pixel gets its own scramble
  seed and every path decision takes a fixed dimension slot (pixel jitter, light pick, light
  position, lobe choice, BSDF direction, Russian roulette), whether the branch uses the value
  or not, so the samples stay a net as paths diverge. Samples are consumed in 64-sample
  blocks, which also keeps the index below the sequence's 2^16 limit. Counts above one block
  are rounded down to whole blocks with a warning: a partial block on top of full ones
  measured *worse* (96 spp: 27.09 dB vs 64 spp: 31.20 dB - measured before the guard landed;
  the guard now renders exactly the 64-spp image for 96, as its test asserts).
- **OIDN denoising** (`--denoise`, `render(denoise=true)`): the first hit's albedo and
  world-space shading normal are averaged per pixel as guides, and Intel's `RT` filter runs
  on the linear HDR frame before the tone curve. It uses the CUDA device when one is present
  and the CPU otherwise.

Measured with the sampler and denoise measurement tests
(`cargo test --release --lib -- --ignored --nocapture --test-threads=1`, one test at a time
so the timings are clean), on a 128x96 sphere-on-plane scene
with an area light and a sun, 64 spp, seed 1, against a 1024-spp reference (seed 999),
PSNR on the ACES + sRGB image:

| 64 spp | PSNR | flat-region RMS | time (1 thread) |
|---|---|---|---|
| iid PCG32 | 25.64 dB | 0.0540 | 0.84 s |
| Owen-scrambled Sobol | 35.89 dB | 0.0149 | 1.07 s |
| Sobol + OIDN (high) | 42.39 dB | 0.0043 | +0.68 s CPU / +0.34 s CUDA |

The earlier rows (iid 20.19 dB / 0.1022 / 213 ms, Sobol 35.29 dB / 0.0171 / 270 ms,
OIDN +64 ms CPU) were measured before the later estimator and material work and no longer
reproduce - the denoised PSNR is the one that still matches exactly. The sampler costs
about 26% more time on this small scene (the research measured 41-44% on an even smaller
one) and buys 10.3 dB; the denoiser then adds 6.5 dB more. Denoise time at the
default 720x1280 frame, warm: **2.63 s on the CPU** and **249 ms on the RTX 5060 Ti's CUDA
device** (the earlier 394 ms / 131 ms no longer reproduce). Renders stay deterministic per
seed and identical across thread counts (QMC); OIDN makes no determinism guarantee, so
denoising is a separate step and `denoise` stays out of the determinism test.

### Lobes and MIS

Two more sampling changes, from the research folder's roadmap:

- **Fresnel lobe selection with one-sample lobe MIS** (`Material::spec_probability`,
  `Material::sample`): the diffuse/specular choice at a bounce is weighted by the lobes'
  energies (Fresnel at `n.v` against the metalness-weighted albedo) instead of `metallic`
  alone, so a dielectric also samples its specular lobe, and the sample is weighted by the
  full BSDF over the mixture density
  (`f * cos / (p_spec * pdf_spec + (1 - p_spec) * pdf_diffuse)`). This removes the old
  `max(1e-3)` lobe-probability bias and the missing indirect dielectric reflection.
- **MIS between light sampling and BSDF sampling for the analytic lights**: a BSDF-sampled
  ray now intersects the area rectangles and point-light disks analytically (the lights are
  not in the BVH) and both strategies are weighted with the power heuristic from the same
  solid-angle pdfs - one function (`Prepared::light_emission`) computes the light pdf for
  NEE and for the hit, so the two weights always sum to one. The sun stays a delta and
  NEE-only. The QMC dimension layout is unchanged (no new slots).
- **Emissive-triangle light sampling**: every emissive triangle joins the light-selection
  CDF by emitted power (`luminance(emission) * area`), so NEE can aim at emitters directly
  instead of waiting for a BSDF ray to hit one, and the emission a BSDF ray does hit is
  MIS-weighted against that strategy (the two weights sum to one, so the mean is
  unchanged). The same pick and 2D position slots are reused (barycentrics for a triangle),
  so the QMC dimension layout is again unchanged. `examples/emissive.pipe` is the emitter-lit
  proof scene: a small gallery lit by one glowing bar.

Measured on `examples/materials.pipe` at 360x640 with the two probe tests
(`sampling_probe` dumps raw linear frames, `sampling_compare` scores them), 64 spp seed 1
against a 1024-spp reference seed 999. The probe is driven by environment variables:
`BOBE_SCENE=materials.pipe BOBE_PHASE=mis BOBE_CLAMP=0 BOBE_REF_SPP=1024 cargo test
--release --lib sampling_probe -- --ignored --nocapture`, then the same with
`sampling_compare` (clear `target/sampling-proof` between scenes - the dumps carry no scene
tag). With `clamp=0`, where neither estimator is truncated, the noise is the RMS of two
seeds' half-difference and the mean is the 1024-spp one:

| clamp off | metal RMS | rest RMS | mean at 1024 spp |
|---|---|---|---|
| NEE only, no MIS (recorded at the time) | 1.836 | 0.253 | 0.62211 |
| MIS (recorded at the time) | 0.157 | 0.051 | 0.62086 |
| current build, re-measured | 0.2517 | 0.2193 | 0.64369 |

The metal noise dropped **12x** and the rest **5x** at the time, and the converged mean was
preserved to 0.2%: the MIS pair is unbiased, not a different image. Those two rows predate
the material extras, so they no longer reproduce; the current row does, its mean within
0.03% of the 1024-spp reference (0.64351). At the default clamp (10) the current build
measures mean 0.61683 (reference 0.61663), metal two-seed RMS 0.1245 and chrome/metal
flat-region RMS 0.0269, against mean 0.64369, metal RMS 0.2517 and flat RMS 0.0281 with the
clamp off: the clamp still trades a little mean for smoothness (the old
0.0146 before / 0.0199 after flat RMS no longer reproduce). The property is pinned by unit tests instead:
`mis_strategies_agree_with_a_brute_force_direct_light` (both strategies against a
quadrature of the direct light, for four material/view pairs) and
`power_heuristic_weights_sum_to_one`.

With the material extras in (alpha cutout/blend, a real coat, the sheen, wear, dirt,
anisotropy, roughness variation, the random-walk subsurface, the metal edge tint and the
depth medium), the same probe on `materials.pipe` at 64 spp (clamp off, seed 1 against a
1024-spp reference) measures a two-seed noise RMS of 0.249 (metal) and 0.219 (rest),
45.26 dB PSNR against the reference, with the mean preserved to 0.03% (0.64355 vs
0.64337). The row above was recorded before the texture, shader and material work, so its
noise cannot be attributed to any one change; the mean check is the unbiasedness one. The
extras cost noise, the random walk most: at the same settings a white-furnace sphere returns
0.91 of the incoming light through the subsurface model (its Fresnel entry and the specular
half), against 1.0 through the coat.

Emissive-triangle sampling, measured the same way on `examples/emissive.pipe` (the probe
test with `BOBE_SCENE=emissive.pipe`, 360x640, 64 spp, seeds 1 and 2, reference 1024 spp):

| 64 spp, emissive.pipe | two-seed noise RMS | PSNR vs reference | mean luma |
|---|---|---|---|
| before (BSDF hits only, recorded at the time) | 0.0687 | 42.92 dB | 1.30365 |
| after (emitter NEE + MIS, recorded at the time) | 0.0149 | 47.01 dB | 1.30878 |
| after, clamp=0 (recorded at the time) | 0.0179 | - | 2.53925 |
| before, clamp=0 (recorded at the time) | 0.0788 | - | 2.53970 |
| current build, clamp=10 (re-measured) | 0.0686 | 53.50 dB | 2.53925 |
| current build, clamp=0 (re-measured) | 0.0695 | 53.04 dB | 2.54146 |

The first four rows predate the indirect clamp/Russian roulette and the material extras and
no longer reproduce; the current rows do. The two-seed RMS no longer shows the 4.6x gain the
table recorded at the time (later estimator changes raised the noise of both), but the mean
check still holds: at clamp=0 the current mean is 2.54146 against the reference's 2.54152,
and 2.53925 at the default clamp - the clamp now keeps 99.9% of the mean, where the old
per-channel clamp kept 51.5% (1.30878 of 2.53925). PSNR is not comparable across the clamp
change (the reference's peak scales with the unclamped image). On `materials.pipe` the change
was noise-neutral at the time (metal RMS 0.0545 -> 0.0548): its one glow ball carries 0.25%
of the light power, so there is almost nothing for emitter sampling to win there. The
property is pinned by `emitter_mis_strategies_agree_with_a_brute_force_emitter` (both
strategies against a quadrature of one triangle's emission, for three material/view pairs)
and `emitter_cdf_is_power_weighted`.

- **Sky NEE**: the gradient sky joins the same selection CDF, with a 64-bin
  luminance table over `z` (uniform azimuth) as its direction pdf, so a vertex
  can aim a shadow ray at the sky and a BSDF ray that misses is MIS-weighted
  against it (`sky_table_is_a_pdf_and_the_sampler_matches_it`,
  `sky_mis_strategies_agree_with_a_brute_force_sky`). Measured on
  `examples/sky.pipe` (a plaza where the sky is the only light): two-seed noise
  RMS 0.0058 -> 0.0044 (**1.32x**) and PSNR against a 1024-spp reference 35.53
  -> 37.70 dB (**+2.2 dB**) at 64 spp, mean luma preserved (0.16299 -> 0.16304).
  Re-measured on the current build: RMS 0.0043, PSNR 38.18 dB, mean luma 0.16302
  (reference 0.16303), so the after row still holds. On `character.pipe`, where
  the sun and the area lights dominate, it is neutral (0.1203 -> 0.1214 at
  clamp=0, within the measurement's own spread - the current build measures
  whole-image RMS 0.0123, mean 0.29844, 48.59 dB), and giving the sky a 16x
  larger share of the picks made it worse (0.1453), so the selection weight
  stays conservative.

- **Indirect-only clamp + Russian roulette**: the radiance clamp now applies
  only to indirect contributions (the second vertex onward) and by luminance
  with hue preserved (Bob's `acc` clamp); direct light and camera-visible
  emission are never clamped. Russian roulette starts at the fourth vertex with
  `q = min(1, max(throughput))`, so bright paths are never killed and the
  default 4-bounce render is untouched. On `emissive.pipe` the old whole-path
  per-channel clamp kept only 51.5% of the mean (1.30878 vs 2.53925 with the
  clamp off); the new one keeps 99.9% (2.53925 of 2.54146, re-measured). On
  `materials.pipe` it is a documented bias trade in the other direction: the
  mean drops 4.2% (0.64369 -> 0.61683) and the metal two-seed RMS halves
  (0.2517 -> 0.1245), because the clamp is buying smoothness by truncating the
  tail. (Recorded at the time: mean +1.5%, 0.59646 -> 0.60570, metal RMS +39%,
  0.0551 -> 0.0764 - those no longer reproduce.) Pinned by
  `the_indirect_clamp_caps_luminance_and_keeps_hue` and
  `the_clamp_only_touches_indirect_light`.

- **Depth of field**: `camera(aperture=, focus=)` is a thin lens: `aperture` is the lens
  radius in metres, `focus` the distance to the focal plane (0 focuses on the look point).
  The lens sample is drawn only when the aperture is non-zero, so pinhole renders keep their
  exact sample sequence. Every lens ray through a pixel meets on the focal plane, so a
  surface there renders exactly as a pinhole render does - pinned by
  `depth_of_field_blurs_out_of_focus_geometry` (focused peak 0.44544 vs pinhole 0.44544;
  defocused spreads over 264 pixels with a 0.19 peak).
- **Point lights fixed**: the disk light's solid-angle pdf used the cosine at the *shading*
  point with the wrong sign, clamped to 1e-4, which made every point light ~1e4 times too
  dim (they never lit anything). The pdf now uses the true cosine; pinned by
  `point_light_nee_matches_a_disk_quadrature` (0.32807 vs 0.32821).
- **HDRI environments**: `world(hdri="sky.hdr")` loads a Radiance RGBE equirectangular map
  (`src/render/hdr.rs`: new-style RLE and flat scanlines, axis-order flips) and replaces the
  gradient sky. NEE importance-samples it from a 64x32 luminance table (marginal and
  conditional CDFs over the texel solid angles) with MIS against BSDF misses, exactly like
  the gradient. `env_distribution_is_a_pdf_and_the_sampler_matches_it` checks the pdf
  integrates to one and reproduces the map's radiance integral, and
  `an_hdri_world_replaces_the_gradient_sky` renders a flat red map end to end.
  The proof render `proof/hdri_render.png` (`proof/hdri.pipe` over the synthetic
  sunset map `proof/hdri_sky.hdr`, written by `proof/make_hdri.py`) shows the
  map as the only sky: the sunset band, the sun disk reflected in the mirror
  ball and the matte ball lit by the environment.
- **Bloom and lens**: `render(bloom=, lens=)` post-processes the linear frame
  before the tone curve: bloom blurs everything above 1.0 with a separable
  Gaussian (sigma 4 px) and adds it back at the given strength, and the lens
  applies a vignette plus a slight radial chromatic split. Zero is the exact
  identity (no work is done), pinned by
  `bloom_spreads_highlights_and_the_lens_vignettes`.

`proof/character_render.png`: an explorer stands on a grassy hill - blue shirt, navy trousers,
black boots with a soft sheen, a skin-toned head with a brown hair cap, two black eyes and a
small mouth. The warm key light from the left models the shirt and face, the cool fill lifts the
right arm, and the character casts a soft shadow to the right across the green hill. The grain is
visible at 100% (that proof render is not denoised), and the blue backdrop beyond the hill is the
floor lit only by the sky, the noisiest part of the frame.

`proof/materials_render.png`: twelve spheres on a grey gallery wall, one per material - rubber,
concrete, an emissive "glow" ball, brushed steel, wood, marble, chrome, red plastic, ceramic,
gold, steel and copper. The metals mirror the wall, the floor and each other (the chrome ball
shows the room's blue and a red patch), the matte rows read flat, and every sphere has a soft
contact shadow down-right. The emissive ball is a sampled light now: its warm glow tints the
wall and the nearby balls, where it used to be visible to camera rays only.

`proof/glass_render.png`: `examples/glass.pipe` - a glass ball and a low-ior
"water" ball on a plinth before a warm wall. The big ball shows the wall
refracted and inverted, its edge band is total internal reflection, and the
specular highlight is the area light; the fireflies around the contact shadows
are glass caustics, which a smooth dielectric path tracer resolves only slowly.
The material model is `mat(transmission=, ior=)`: exact Fresnel picks
reflection or Snell refraction, and the radiance compression entering
`(1/ior^2)` is undone leaving `(ior^2)`, so a closed object nets to one - pinned
by `glass_conserves_energy_in_a_uniform_furnace` (a uniform environment and a
glass sphere must stay at 1.0; at `ior=1` the sphere is invisible).

`proof/trace_test.png` (160x120, 8 spp) is written by the `path_traced_scene_writes_a_png`
end-to-end test: a red ball and a gold cube on a grey floor. The test checks the PNG exists with
its requested size, that every pixel is finite and non-negative, that the frame is neither black
nor blown out, and that it has real variation.

`proof/shader_render.png`: `proof/shader.pipe` - twelve tiles, one per procedural shader
(checker, noise, marble, wood, gradient, brick, voronoi, wave, stripes, alpine, windows,
ripple), each shaded in its part's object space.

`proof/emissive_render.png` (`examples/emissive.pipe`, 720x1280, 64 spp, 96 s) is the
emitter-lit gallery: the glowing bar is the only real light, the wall and the six balls are
lit by it, and the chrome ball shows it reflected. `proof/sky_render.png`
(`examples/sky.pipe`, same settings, 57 s) is the plaza under the gradient sky - the sky is
the only light and the soft shadow is pure sky occlusion.

`proof/character_denoised.png` is the same character frame as `proof/character_render.png`
with `--denoise` (OIDN over the linear frame, guided by albedo and shading normal), and
`proof/denoise_script.png` is `proof/denoise_script.pipe` - the `render(denoise=true)`
wiring without the CLI flag, at 64x48.

## Layout

```
bobe-rs/
  src/lexer.rs        tokens with line:column spans
  src/parser.rs       recursive-descent parser -> AST
  src/ast.rs          AST types
  src/geom.rs         mesh type, primitives, transforms, mesh checks
  src/ops.rs          shell/solidify, Catmull-Clark subsurf, mirror/array/radial, align
  src/boolean.rs      union/cut/intersect via manifold-rust (MeshGL conversion)
  src/bevel.rs        edge selection, the convex chamfer/round cut and the general
                      boolean-cutter path
  src/eval.rs         evaluator, argument binding, materials, scene commands
  src/import.rs       OBJ, STL, GLB and 3MF mesh readers (`load()`, `bobers inspect`)
  src/export/obj.rs   OBJ writer
  src/export/glb.rs   GLB (binary glTF 2.0) writer
  src/export/gif.rs   GIF89a writer for rendered frames
  src/export/y4m.rs   YUV4MPEG2 writer for rendered frames
  src/anim.rs         R6/R15 rigs, easing, pose keys, KeyframeSequence JSON
  src/render/mod.rs   path tracer: scene, camera, lights, shading, PNG output
  src/render/bvh.rs   bounding volume hierarchy over the scene triangles
  src/render/sampling.rs  Sobol sampler, RNG, hemisphere/GGX sampling, colour
  src/render/hdr.rs   the Radiance .hdr reader and equirect environment lookup
  src/render/denoise.rs   OIDN denoising with the albedo/normal guides
  src/main.rs         CLI (eval, spec)
  examples/base.pipe     mug + saucer sample
  examples/boolean.pipe  mug with a unioned handle + drilled block
  examples/bevel.pipe    top-rim, chamfer and rounded bevels
  examples/ops.pipe      shell/subdivide/mirror/array/radial/group/solidify
  examples/character.pipe  the character proof scene (camera, lights, world)
  examples/materials.pipe the material-grid proof scene
  examples/emissive.pipe the emitter-lit proof scene (emissive panel)
  examples/sky.pipe     the sky-lit proof scene (sky as the only light)
  examples/glass.pipe   the glass/ior proof scene
  examples/r6_anim.pipe  the R6 wave + walk + idle proof
  examples/r6_rig.pipe   the R6 rig alone (GLB joint hierarchy)
  proof/render_proof.py  Blender import/render proof
  proof/ops_proof.py     Blender import/render proof with hierarchy checks
  proof/r6_rig_proof.py   Blender proof of the rig GLB's skinned armature (bones, pivots, skin)
  proof/r6_anim_proof.py  Blender proof of the exported clip through the R6 bridge
  proof/hdri.pipe        HDRI proof scene (world(hdri=) is the only sky)
  proof/shader.pipe      one tile per procedural shader
  proof/make_hdri.py     writes the synthetic equirect map proof/hdri_sky.hdr
  proof/image_diff.py    compares two PNG renders (mean |diff|, PSNR)
  tests/corpus.rs     upstream corpus parse/eval tests
  tests/corpus/       real Bob .pipe files (MANIFEST.md has URLs + sha256)
  tests/fixtures/clip_wave_walk_idle.json  the real Studio R6 export (round trip)
  tests/e2e.rs        end-to-end tests
```

Dependencies: `glam` for vector math, `serde_json` for the GLB JSON, `zip` (deflate only)
for 3MF's zip container, `manifold-rust`
0.19.10 for boolean geometry, `rayon` + `png` for the renderer, `sobol_burley` for the QMC
sampler, and `oidn` for `--denoise` (Intel Open Image Denoise is Apache-2.0; the crate is
MIT and pinned to its 2.5.1 git tag because the crates.io package is missing files its
`bundled` feature needs). `manifold-rust` is a pure-Rust port of Manifold 3.5.4
(Apache-2.0): no C++ toolchain, cmake or submodule clone, so the Windows build stays native.
The project itself is MIT licensed.

## Known limits (honest)

- One material per part: `add` and the booleans keep the left side's material, and the right
  side's is dropped (a cut's new inner surface is not given the cutter's material). `add`
  and `union` warn (by material name) when the tool's material is lost, as Bob does.
- `mat` carries colour/metallic/roughness/emission plus transmission/ior, the `depth=`
  absorption medium, the metal `edge=` tint, clearcoat and sheen.
  Colours are sRGB, as a Bob script gives them, and become linear light at render and export;
  Bob's preset constants are linear, so the presets are sRGB-encoded to land on the same linear
  value (a test matrix covers tuple, hex and every preset). A component outside 0..1 is
  clamped (Bob keeps it), and named colours like `"ceramic"` are a bobeRS extension (Bob
  takes only `#rrggbb` or a tuple).
  Transmission is a smooth dielectric interface (Fresnel reflection or Snell refraction; its
  roughness is not used), so glass caustics are noisy. With `depth=` the colour is what one
  depth of the medium lets through: a path inside it is attenuated per segment by
  Beer-Lambert (entering starts it, leaving clears it, one medium deep as in Bob), and a
  shadow ray leaving it is attenuated over its distance to the exit surface.
  The clearcoat is a real coat lobe (a third GGX layer with its own Fresnel and the coat's
  selection probability, Bob's shape, its roughness from `clearcoat_roughness=`), the sheen
  is a Charlie fibre lobe tinted by `sheen_color=` with `sheen_roughness=` as its width
  (Bob's sheen is the plain `(1 - v.h)^5` add; these two fields are bobeRS's own), and the
  base diffuse is bobeRS's own too (Bob scales it by `1 - F`). A colour map
  is a PNG (`mat(texture="file.png", tscale=metres_per_tile)`), sampled through the geometry's
  texture coordinates; the roughness and bump maps (`rough_tex=`, `bump_tex=`) are sampled the
  same way: the roughness map's luminance replaces the material roughness, and the bump map
  tilts the shading normal by its height gradient one texel apart, scaled by `bump=`. Bob
  samples all three triplanar in world space (bobeRS has UVs); as in Bob, a texture's alpha
  channel is ignored - his images are RGB. Material alpha (`mat(alpha=)`) is Bob's
  stochastic cutout/blend: a camera or BSDF ray passes the surface with probability
  `1 - alpha` (not a bounce, so emission and the denoiser guides belong to the surface
  behind it), and shadow rays carry `1 - alpha` through each surface crossed, so a blended
  part casts a soft, half-strength shadow instead of an opaque one. Opaque surfaces still
  block exactly, and transmissive ones now pass what their interface does not reflect
  (tinted by the material colour on entry - or, with a depth, absorbed by the medium on the
  way out - Bob's `pass_through`). Along the main path glass is not tinted by the material
  colour (Bob tints on entry); bobeRS keeps the path energy-conserving, which is what the
  furnace test pins.
  GLB carries all three maps: the colour map as `baseColorTexture`, the roughness map
  packed into a `metallicRoughnessTexture`'s G channel (the factor becomes 1, as the
  renderer lets the map replace the roughness), and the bump map as a tangent-space
  `normalTexture` whose scale is `bump=`.
- Procedural shaders (`part | shader("checker", color2=, scale=, bump=)` or `mat(shader=)`) are
  Bob's patterns, ported from his source: checker, noise, marble, wood, gradient, brick,
  voronoi, wave, stripes, alpine, windows and ripple, in the part's object space, with his
  second colour, scale, bump (normal from the pattern's gradient), `lit` (glow of the light
  parts), `snow` (snow line of alpine, plank width of wood) and the windows' distance-faded
  facade. The `mat("wood")`/`mat("marble")`/`mat("concrete")`/`mat("alpine")`/`mat("windows")`
  presets carry their patterns, and GLB exports a pattern as its mean colour. A shader=
  naming the alpine or windows pattern loads that shader's preset too (Bob's
  `apply_material`), so `mat(shader="alpine")` is `mat("alpine")` before explicit arguments.
  Bob's other material extras are implemented as his source shades them: use marks
  (`wear=`), dirt in crevices (`dirt=`), anisotropy with the brush frames
  (`aniso=`, `brush=spun|sunburst`), uneven gloss (`rough_var=`), random-walk subsurface
  scattering (`subsurface=`, `sss_radius=`, `sss_color=`; porcelain and marble presets carry
  it), the metal `edge` grazing tint (his complex-IOR conductor Fresnel from Gulbrandsen's
  fit, blended in by the metalness) and the `depth=` medium. Still not copied: the emitter
  presets (`neon`/`emit`/`lamp`) get gloss but not Bob's glow colour and strength 5, and
  `plank=` (the wood shader's plank width) is only reachable as `snow=`.
- The path tracer is a subset of Bob's renderer. It has HDRI environments
  (`world(hdri="sky.hdr")`, an equirectangular Radiance `.hdr` replacing the
  gradient sky and importance-sampled by luminance) and bloom/lens effects
  (`render(bloom=, lens=)`), and material colour maps (PNG, through
  box-projected UVs). Direct
  light comes from next-event estimation, MIS-weighted against BSDF sampling for analytic
  lights and emissive triangles (a delta sun is NEE-only); the sky is a three-band
  gradient, or Bob's physical clear-sky model with `world(physical=haze)` (the haze is the Mie
  turbidity, and as in Bob it turns the sun on at strength 3). `world(fog=, fog_color=,
  fog_height=)` is Bob's distance fog: each ray segment is attenuated by the closed-form height
  integral (uniform when `fog_height` is 0) and gains the in-scattered colour - the sky along
  the ray when the sky is physical, else `fog_color * strength`. `world(glow=, glow_height=)`
  adds his light-pollution glow at the horizon, fading with elevation and not scaled by
  `strength`. Point lights
  are sampled as spheres of their `radius=`, spots as the same sphere masked by their
  `angle=` cone (softened by `blend=`), and area lights by area - or by solid angle (uniform in
  the bounding cone) when the light's geometric term spans more than 10x from the shading point,
  where area sampling measured 62x noisier; area stays better (1.05x-15x) in ordinary framing.
  A sun with an angular size (`world(sun_size=)` or `light("sun", angle=)`) is a disk sampled as
  a cone and MIS-weighted against BSDF rays that see it; size 0 is a delta. The world sun's
  disk is also drawn to camera rays that miss geometry (Bob's `camera` flag), on top of the
  sky; a `light("sun")` is not. Bob's only area
  shape is the rectangle (a square when `size=(w)`), so there is no disc/ellipse to port.
  Next-event estimation picks a light by its estimated contribution at the shading point
  (power over distance², cone-aware for spots) rather than by power alone; emissive triangles
  and the sky keep global weights. ACES and none are the
  tone curves: agx/filmic/standard fall back to ACES. `render(transparent=true)` writes RGBA
  (alpha is camera-ray coverage, no ground or backdrop, the sky still lights the scene).
  Renders are deterministic per seed
  (denoising is a separate OIDN step, outside that guarantee).
- `view=` presets apply only when no `camera()` is given (as in Bob). `studio=` adds Bob's
  three-point area-light rig; an unlit scene with a default world gets it automatically, with
  the default sky dimmed to 0.3. `round=` blends the shading normal toward the neighbouring
  face's normal within the radius of a hard edge (edge records are paired by welded position).
- Boolean normals ride through the kernel as interpolated vertex properties. Flat and curved
  shading survive, but a heavily cut curved surface can show slightly smeared normals; only
  normals that interpolate to zero are rebuilt from the adjacent faces.
- The fallback for dirty input is Manifold's robust engine, which is correct but can be slow on
  large self-intersecting meshes.
- Bevel follows Bob's whole path: a convex solid is clipped by the profile planes; any other
  watertight solid goes through his boolean cutters (edges swept as cutters along chained
  runs, fills for concave edges), with straight z prisms rebuilt from their outline
  (rounded verticals, inset rims, or both) and prisms with holes getting their rims
  rebuilt and the holes cut back through. A batch of cutters is only kept when the
  boolean keeps the input's shell count and genus (down to single cutters, which are
  skipped), so the output keeps the input's topology. An open mesh is still refused.
- `units(...)` only records the scene's unit name, as in Bob: the geometry stays in metres.
  `t`, `frame`, `frames`, `fps` are live during a frame sweep (`render(frames=N)`) and the
  still-frame values otherwise.
- Animation is the R6/R15 slice: no IK or physics - Bob has none either (his `@anim` is
  just per-frame re-evaluation of the script with `t`, `frame`, `frames` and `fps`, and his
  sources contain no rig, joint, IK solver or physics step to port), and marker events, `CurveAnimation`
  quaternion/vector curves and face-control tracks live in bobeRS's own clip JSON rather than
  being loaded as Roblox `AnimationClip` assets. The GLB armature has smooth skin weights
  across joints: a vertex blends between its part's joint and the neighbouring joint (parent
  or child) by signed distance to the seam plane, so a bent joint deforms instead of
  splitting (the proof poses the neck and keeps the seam gap at 0 where a rigid head would
  separate by 0.42 m). R15 uses Studio's real part
  sizes and joint frames (`morpherEditorR15.rbxmx`, rounded to 1e-4 studs, left values on both
  sides), as do its joint names and part tree. The `partScale` default is
  0.5 m/stud, the scale the Studio R6 export uses. Easing is stored per pose (Roblox's
  `Pose.EasingStyle`/`EasingDirection`) and sampled by bobeRS; the Blender bridge bakes linear
  interpolation and ignores it. The `bobers-mcp` binary serves the rig and clip tools over
  MCP and drives Studio through the `studio_bridge/` plugin (see its README): the mailbox
  serves each clip baked into dense keyframes, so curves and easing play through the
  `KeyframeSequence`; face tracks cannot be keyed in one, so the plugin drives a
  `FaceControls` instance instead (a dynamic head deforms, a blocky R6/R15 head has no
  facial rig to move); markers stay best effort; and the plugin previews poses in edit mode
  by driving `Motor6D.C0` directly, while Studio's Animator evaluates the track only in
  Run/Play mode.
- Shell is Bob's offset approach (least-squares vertex offset + boolean), so a solid with a face
  narrower than the wall is refused rather than folded. `solidify` hollows a closed solid
  (Bob's closed shell) but thickens an open sheet, which Bob's own solidify (a shell) cannot do.
  `subsurf` follows Bob's Catmull-Clark rules including `crease=`, but the shading of the result
  is angle-based rather than Bob's exact per-face fan clustering.
- `group(...)` tags parts by name (`name`, `name_0`, ...) and builds the GLB hierarchy; OBJ has
  no node tree, so groups only show in GLB. Group tags apply to the parts that exist at the
  call, and a later part that reuses the name is not tagged.
- `inst` copies share one GLB mesh through a node matrix; each copy is still a separate part
  in the checks and in OBJ (one object each).
- `deform` follows Sculta's five modes, but its shading is angle-based (35 degrees) rather
  than Bob's per-face normals, and `offset` welds through the plane solve without Bob's
  separate report of folded faces.
- `sweep`, `loft`, `sheet`, `text3d`, `gear`, `thread`, `arc_tube` and `terrain` follow
  Sculta's parameters and checks, but they are shaded at an angle (35 degrees; terrain at
  70) rather than Bob's exact per-face normals, and `thread` caps its ends flat instead of
  Sculta's exact cap faces.
- `smooth()`/`flat()` are applied to vertex normals: `flat()` splits vertices per face (so
  counts grow), and `smooth(angle)` averages normals at shared positions within the angle.
- Error positions use Bob's 1-based line and byte column, but render as `line:column:` rather
  than Bob's `line L col C:` (kept for the existing tests); the message text follows Bob.
- Double-quoted strings keep C-style escapes (bobeRS extension); single-quoted strings are raw,
  as Bob reads both. Strings may span lines.
- Booleans and tuples are bobeRS values; Bob has only numbers and lists. Comparisons and
  `not` return booleans here (Bob returns 1/0), and truthiness treats them the same.
- A comprehension's iterable, `and`/`or` operands, and `def` bodies follow Bob; a list of
  meshes assigned to a name merges into one part when used as a mesh (unioned, or
  concatenated by `join`), as Bob's `to_mesh` does.
- GLB uses unsigned-int indices and one primitive per part. A textured part carries
  TEXCOORD_0 and its PNG is embedded as the material's baseColorTexture; UVs are
  box-projected per vertex (the dominant normal axis picks the plane), so a boolean that
  rebuilds a mesh loses the channel and it is regenerated. Group
  nodes and inst sharing are GLB-only (OBJ writes flat objects).
  GLB import reads the binary container's embedded buffer, triangle primitives (lists,
  strips, fans) and the material fields above; a `.gltf` with external buffers and sparse
  accessors are refused with a message. 3MF import reads the core model: mesh objects,
  components, build items with transforms, the unit (converted to metres) and
  basematerials colours; the production/material extensions (per-triangle colours,
  texture coordinates, beams) are not carried.
- CLI parity is partial. A `--variant` with `--out` keeps bobeRS's numbered
  outputs instead of Bob's batch error. `inspect` and `load(...)` read OBJ, STL, GLB and
  3MF; STEP is refused with the reason (its trimmed B-rep surfaces need a CAD kernel, and
  Bob's own `load()` reads OBJ/STL only too).
  The JSON carries the material name (`material`) plus bobeRS's `surface` object of
  colour/metallic/roughness (bobeRS's own field, kept exact); Bob's numbers use
  his compact rounding (4 significant digits, written as briefly as they read
  back), and `--full` is exact in both. `--out-dir` and `--out` parents are created when missing
  where Bob needs the folder to exist, and `--size` also takes `W,H` or uppercase `X`.
  Named colours like `"ceramic"` are a bobeRS extension.

## Next steps

1. **Materials**: Bob's material fields are in - the metal `edge` tint, the `depth=`
   absorption medium, the coat, the sheen, the
   wear/dirt/anisotropy/roughness-variation/subsurface extras, the emitter presets' glow
   at strength 5 and `plank=`.
2. **Renderer depth**: Bob's light shapes (rectangle/square area, cone spot, sphere radius)
   are covered, and the world sun's disk is now both sampled and drawn in camera rays.
3. **Animation, deeper**: the Studio bridge plays curves (baked into keyframes by
   `bobers-mcp`), drives face tracks through `FaceControls` and previews poses in edit
   mode by driving `Motor6D.C0` (see `studio_bridge/README.md`). What stays open: face
   tracks only visibly move a dynamic head (a blocky R6/R15 head has no facial rig),
   markers are best effort, and the Animator itself still only evaluates the track in
   Run/Play mode. IK and physics have no Bob counterpart to port (his animation is the
   `@anim` frame sweep), so they are not planned as parity work.
4. **CLI parity, remaining**: Bob's `faces` is the polygon count while bobeRS reports
   triangles (geometry is a triangle soup by design; the parity harness flags it). The
   JSON text now matches Bob's: 4 significant digits, decimal rather than exponent
   notation, and insertion key order.
