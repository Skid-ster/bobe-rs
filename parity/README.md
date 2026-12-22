# Parity with the real Bob engine

bobeRS is a reimplementation of Bob (<https://github.com/bndrwe/bob>), so the
honest question is: do the two engines produce the same thing from the same
`.pipe` file? This folder holds the answer's machinery:

- `tests/parity.rs` - the harness: runs one script through both engines and
  diffs the outputs, plus the local proof of the diffing logic.
- `snapshots/` - recorded bobeRS outputs (`stdout.json`, `part.obj`,
  `scene.glb`, `render.png` per script) used by the local proof.
- `run-parity.ps1` / `run-parity.sh` - convenience launchers.

Bob is a 64-bit Linux program (its compiler, Rattle, only targets x86-64
Linux), so a real cross-engine run needs a Linux runtime: WSL, Docker or CI.
Everything except that final run works on Windows.

## The two kinds of run

### 1. Local proof, no Bob needed

```sh
cargo test --test parity
```

This runs two tests:

- `parity_snapshots_compare_clean_to_themselves` - every recorded snapshot
  must compare clean against itself, so the comparators do not fire on
  identical output.
- `parity_harness_detects_every_kind_of_mutation` - a snapshot is copied and
  mutated one field at a time (a moved OBJ vertex, a dropped face, a flipped
  face, a renamed GLB node, a moved POSITION bound, a changed material, a
  changed JSON volume, a missing part, PNG noise); each mutation must be
  caught as a failure of the matching area. A harness that cannot fail is
  worthless, so this is the proof that it can.

The snapshots are bobeRS's own output, not Bob's: they exercise the
comparators, they do not claim parity. Re-record them (for example after an
intentional geometry change) with:

```sh
cargo test --test parity -- --ignored record_parity_snapshots
```

`parity_snapshots_still_match_bobers` (also ignored) checks today's bobeRS
against the recorded snapshots without rewriting them.

### 2. Against Bob, on a Linux runtime

```sh
cargo test --test parity -- --ignored parity_against_the_real_bob_engine --nocapture
```

With `BOB_PARITY_BOB` unset the test prints a skip message and returns:

```
SKIP parity: Bob is not available on this machine. Set BOB_PARITY_BOB ...
```

## Setting up WSL

1. Install WSL and a Linux distribution (PowerShell as administrator, then
   reboot if asked):

   ```powershell
   wsl --install -d Ubuntu
   wsl --status
   ```

2. Install Bob inside WSL with its own installer:

   ```powershell
   wsl -e bash -lc "curl -fsSL https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.sh | sh"
   wsl -e bash -lc "bob version"
   ```

   If `bob` is not found in a non-login shell, use its full path (usually
   `~/.local/bin/bob`) in step 4.

3. Clone a Bob checkout on the Windows side (the harness reads it from
   Windows):

   ```powershell
   git clone https://github.com/Skid-ster/bob C:\src\bob
   ```

   `BOB_PARITY_CHECKOUT` is optional, but with it the harness checks that the
   corpus copies under `tests/corpus/` are byte-identical to the checkout and
   that the Bob binary's version matches the checkout's `src/cli.rt`.

4. Run it from this repository:

   ```powershell
   $env:BOB_PARITY_BOB = "wsl.exe -e bob"
   $env:BOB_PARITY_CHECKOUT = "C:\src\bob"
   .\parity\run-parity.ps1
   ```

   or set the variables and run the `cargo test` line above yourself.

`BOB_PARITY_BOB` is the program followed by its argument prefix: `bob` on a
Linux shell, `wsl.exe -e bob`, `wsl.exe -e /home/you/.local/bin/bob`, or
`docker exec <container> bob` style setups with any prefix that ends in the
Bob binary. The value is split on whitespace; wrap a path with spaces in
double quotes (`"C:\Program Files\bob.exe" -e bob`).

The harness only needs *a command that runs an engine*, so on Windows you can
also point it at bobeRS itself to prove the whole pipeline without Bob: it
then compares bobeRS against bobeRS and must print `parity: no differences`.

```powershell
$env:BOB_PARITY_BOB = '"C:\path\to\bobe-lanes\parity\target\debug\bobers.exe"'
cargo test --test parity -- --ignored parity_against_the_real_bob_engine --nocapture
```

### How the paths cross into WSL

Both engines run with their own scratch directory (under `%TEMP%`) as the
working directory. The script is copied in as `script.pipe` and every output
is a relative path (`part.obj`, `scene.glb`, `render.png`), so no path with
spaces in it is ever passed as an argument. For `wsl.exe` the harness passes
`--cd <scratch dir>` (a Windows path, which WSL translates) before the
command.

## What is compared

Both engines get the same flags:

```
eval script.pipe --json --full --scene
     --out part.obj --out scene.glb --render render.png
     --size 48x36 --spp 8 --frames 1
```

| Output | Checks | Tolerance |
|---|---|---|
| JSON line | part names; `faces`, `watertight`, `components`, `genus`, `verts`, `tris`, `material`, `boundary_edges`, `non_manifold_edges` exactly; `volume`, `surface_area`, `bbox_min/max`, `open_at` numerically; `lights`; `warnings`; `log`; `written` basenames; `render` presence | `BOB_PARITY_JSON_TOL` (rel, 1e-3) and `BOB_PARITY_JSON_ABS` (1e-4) |
| OBJ | welded vertex positions both ways; bounding box; total surface area; object names; boundary, non-manifold and inconsistently wound edges | `BOB_PARITY_VERTEX_TOL` (1e-3 m), `BOB_PARITY_AREA_TOL` (1e-2) |
| GLB | node hierarchy as paths from the scene roots; mesh names, primitive counts and POSITION min/max; materials | `BOB_PARITY_GLB_TOL` (1e-3) |
| PNG | PSNR of the rendered image | `BOB_PARITY_MIN_PSNR` (15 dB) |

The defaults are deliberately loose where two independent implementations
legitimately differ (floating-point geometry, two different samplers) and
exact where a field is discrete (counts, genus, watertightness, part names).
The PSNR bar is the loosest: two different path tracers at 8 spp disagree by
noise alone, so it only catches gross differences (wrong camera, missing
object, wrong colours). Raise `--spp`/`--size` by editing `PARITY_ARGS` for a
sharper comparison.

### Failures vs warnings

- `Fail` - a difference the harness treats as real: the run exits non-zero
  with the full list.
- `warn` - reported but not fatal. `BOB_PARITY_STRICT=1` turns warnings into
  failures; `BOB_PARITY_IGNORE="json.warnings,glb.extras"` downgrades areas
  (a prefix match: `json` covers every `json.*`).

Known warnings today:

- `glb.extras` - Bob's GLB carries light and camera nodes (KHR_lights_punctual),
  bobeRS's does not.
- `json.faces` - Bob's `faces` counts polygons, bobeRS's counts triangles.
  The triangle count is still compared exactly through `tris`.

### Reading the summary

A clean run prints `parity: no differences`. Otherwise each line is
`[FAIL|warn] area: message`, where the area names the comparator
(`json.parts`, `obj.vertices`, `obj.faces`, `obj.edges`, `glb.nodes`,
`glb.meshes`, `glb.materials`, `png`, `files`, ...).

## Honest limits

- **The Bob cross-run has not been executed yet**: this machine has no
  WSL, Docker or Linux runtime. The harness compiles, skips cleanly, and its
  diffing logic is proven by the mutation tests - but the first real run may
  need the tolerances tuned (especially `BOB_PARITY_MIN_PSNR`).
- The OBJ comparison is geometric, not a face-index match: Bob writes
  polygons over welded vertices, bobeRS writes triangles with split
  normals. Vertex sets, area and edge topology are compared instead.
- The GLB comparison is structural (node paths, mesh names, POSITION
  bounds, materials); the BIN chunk is not compared vertex by vertex.
- Only Bob's JSON fields are compared; bobeRS's own fields (`surface`,
  `units`, `script`, `set`) and timing fields are ignored.
- Scripts are compared one at a time; batch mode (`--out-dir`, `--variant`)
  is exercised by the corpus and CLI tests, not here.
