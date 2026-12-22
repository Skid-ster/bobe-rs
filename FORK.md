# Fork notes

## What this is

bobeRS is an independent Rust reimplementation of the **base** of Bob, a 3D modelling engine
with a small scripting language: the language front end, core primitives, mesh operations,
booleans, OBJ + GLB export, a CPU path tracer with PNG output, and a Roblox animation surface
(R6/R15 rigs, joint posing, KeyframeSequence JSON, frame rendering). It is built for Windows
with MSVC.

Bob itself is MIT-licensed and lives at https://github.com/Bndrwe/bob. Upstream was forked
with the GitHub CLI on 2026-12-20 to https://github.com/Skid-ster/bob (a fork of Bndrwe/bob).
That fork is a reference copy of Bob's sources only: bobeRS does not import, vendor or link
any of its code. Bob's sources were read as the specification for this project (for example
`src/mesh.rt`, `src/lang.rt` and `src/ops.rt`), as the README notes.

## How it was made

bobeRS was built in milestones, each one checked against Bob's behaviour and sources:

1. Language front end: lexer with line:column spans, recursive-descent parser and AST
   (the grammar is a port of Bob's own parser, so precedence and newline rules match).
2. Primitives and checks: box, cylinder, cone, sphere, icosphere, torus, tube, revolve,
   transforms, concatenation, materials, and per-part checks (watertightness, boundary and
   non-manifold edges, shells, bbox, volume, genus).
3. Booleans: union, cut and intersect via the `manifold-rust` kernel, with a
   `Geometry` <-> `MeshGL` conversion.
4. Bevel (and `fillet`) on convex solids.
5. Runtime builtins: math functions, splines, shading, `units`, `del`, the time names.
6. Mesh operators: shell/solidify, Catmull-Clark subsurf, mirror, array, radial and align/on.
7. Export details: `group()` building a real GLB node hierarchy and `inst` copies sharing
   one mesh.
8. Path tracer: the scene commands (`camera`, `light`, `sun`, `world`, `ground`,
   `render`) feed a CPU path tracer - a SAH BVH, cosine diffuse and GGX metal shading,
   point/area/sun lights, a gradient sky, stratified samples, firefly clamping, Russian
   roulette and rayon threads - with PNG output and the CLI's `--render`/`--preview`.
9. Animation: R6/R15 rigs with Roblox's joint names and Motor6D frames, joint posing with
   per-key Roblox easing, a `KeyframeSequence` JSON reader/writer in the Studio export
   schema, live `t`/`frame`/`frames`/`fps` during a frame sweep, numbered PNG frames plus
   GIF and y4m output, and a joint-hierarchy GLB export for Blender with smooth skin
   weights across joints. A stdio MCP server (`bobers-mcp`, over `rmcp`) exposes the rig
   and clip tools to agents, and a local HTTP mailbox plus a Studio plugin
   (`studio_bridge/`) carry each `pose_clip` clip into Studio: the plugin rebuilds the
   `KeyframeSequence`, registers the `Animation` and plays it on an R6/R15 rig.

The code was written by an AI agent in OpenCode sessions. Tests were the gate: the suite
grew with each milestone, and the corpus and Blender proofs were checked separately.

## How to build it

Windows + MSVC is what it is developed on.

```sh
cargo build
cargo test
cargo run -- eval examples\base.pipe
cargo run -- spec
```

Dependencies are `glam` (vector math), `manifold-rust` (boolean geometry), `serde_json`
(GLB JSON), `rayon` + `png` (the renderer) and `rmcp` + `tokio` + `schemars` + `serde` (the
MCP server), all permissive (MIT/Apache-2.0) and pure Rust. There is no C++ toolchain or
cmake involved. The project itself is MIT licensed.

## How it is checked

- Unit and property tests plus end-to-end tests: 418 total (372 lib, 12 main, 13 cli,
  2 corpus, 17 e2e, 2 mcp), 409 passing (9 lib tests are ignored), run by `cargo test`.
- Corpus tests over real Bob scripts: eight upstream `.pipe` files checked in under
  `tests/corpus/` with their upstream paths, URLs and sha256 sums in `MANIFEST.md`. Two of
  them are recorded expected failures (a parser depth guard and an eval depth guard), so a
  skip cannot silently become a pass.
- Blender proofs: the exported GLBs are imported headless into Blender and rendered with
  EEVEE (`proof/render_proof.py`, `proof/ops_proof.py`). The renders are saved as
  `proof/*_render.png`; the ops proof also asserts the group hierarchy and shared inst meshes.
  The R6 rig GLB is checked the same way (`proof/r6_rig_proof.py`: joint hierarchy and pivot
  positions), and the exported R6 clip is driven through the Studio R6 bridge
  (`proof/r6_anim_proof.py`): its armature plan, numeric pose test (0 deg euler delta) and
  rendered frames are in `proof/r6_anim/`.
- Path tracer proofs: `proof/character_render.png` and `proof/materials_render.png` are
  720x1280 renders at 64 spp of `examples/character.pipe` and `examples/materials.pipe`, and
  `proof/trace_test.png` is written and checked by the e2e render test.

## What is honestly not done or unchecked

**Bob feature parity is not complete.** The README's "Known limits (honest)" and "Next
steps" sections are the full list; the biggest items are:

- The path tracer is close to Bob's but not identical: agx/filmic/standard tone curves fall
  back to ACES, and textures are sampled through UVs where Bob projects them triplanar. The
  sampler is Owen-scrambled Sobol against Bob's PCG32 and the denoiser is Intel OIDN rather
  than Bob's own, so noise and exact pixels differ even where the image converges to the
  same one. Bob's experimental GPU renderers (OptiX, Metal) are not ported. The metal edge
  tint and the depth medium are carried; material alpha, spot lights, transparent RGBA
  output, Bob's physical sky and HDRI environments, MIS for analytic lights, emissive
  triangles and the sky, a smooth dielectric interface for `transmission=`/`ior=` glass,
  depth of field, bloom and lens effects, a real coat lobe, a sheen lobe and the
  wear/dirt/anisotropy/roughness-variation/subsurface extras are in.
  Animation is the R6/R15 slice: no IK or physics, because Bob has none either - his
  `@anim` is per-frame script re-evaluation (`t`, `frame`, `frames`, `fps`) and his sources
  have no rig, joint, IK solver or physics step, so there is nothing to port; markers, `CurveAnimation` curves and face
  tracks are bobeRS clip-JSON data, not Roblox `AnimationClip` assets; the GLB armature is
  skinned with smooth weights across joints (a seam vertex blends the two joints, proven in
  the r6_rig Blender proof by posing the neck: the seam stays closed where a rigid head
  would separate by 0.42 m); R15 uses Studio's real proportions; and
  the Blender bridge ignores bobeRS easing when it bakes frames. `bobers-mcp` serves the rig
  and clip tools over MCP (rmcp) and drives Studio through the `studio_bridge/` plugin
  (verified live on this machine: the plugin fetched a clip, registered its Animation and
  the track posed the R6 rig in Run mode; then a clip with curves and face tracks:
  `bobers-mcp` baked it into 31 keyframes, the plugin rebuilt and played it, and the
  plugin's edit-mode preview posed the Motor6D C0s and the FaceControls). The mailbox
  serves the baked copy of a clip: curves and pose easing become dense linear keyframes,
  so they play; face tracks cannot be keyed in a `KeyframeSequence`, so the plugin drives
  `FaceControls` (visible on a dynamic head only - a blocky R6/R15 head has no facial
  rig); markers are best effort; and Studio's Animator still does not evaluate tracks in
  edit mode, which is why the plugin previews by driving `Motor6D.C0` (Transform does not
  apply in edit mode).
- Bevel handles non-convex solids through Bob's boolean-cutter path (see the README); an
  open mesh is still refused, and a bad batch of cutters is skipped rather than forced.
- One material per part: booleans and `add` keep the left side's material. The `mat` presets
  cover the surface fields (transmission/ior for glass, subsurface for porcelain and marble,
  procedural shaders for wood, marble, concrete, alpine and windows) but not every Bob extra;
  the README's "Known limits (honest)" lists the rest.
- Sweep, loft, sheet, gear, thread, text3d and `extrude2d` holes are implemented from
  Sculta's sources, but shaded at an angle rather than Bob's exact per-face normals.
- `group()` only shows in GLB; OBJ has no node tree.
- `solidify` thickening an open sheet is a bobeRS extension; Bob's solidify is a shell.
- `subsurf` follows Bob's Catmull-Clark rules, but its shading is angle-based rather than
  Bob's exact per-face fan clustering.

Also, bobeRS's outputs have not yet been compared against Bob's on the same scripts. The
harness for it is in `parity/` (`tests/parity.rs`): it runs both engines with the same flags
and diffs their OBJ vertex/face geometry, GLB structure, JSON fields and rendered PNGs. Its
diffing logic is proven locally by mutating recorded snapshots, but Bob is a Linux program and
this machine has no Linux runtime, so the cross-engine run itself is still blocked. The corpus
checks parse and eval success (or a recorded error), the unit tests check hand-computed
numbers, and the Blender proofs check that the GLBs import and render.
