//! Command line interface: `bobers eval`, `bobers render` and `bobers spec`.

use std::fs;
use std::path::Path;
use std::process::ExitCode;

use bobe_rs::eval::{self, Material, Part};
use bobe_rs::export::{gif, glb, obj, y4m};
use bobe_rs::render;
use bobe_rs::{ast, lexer, parser};

const SPEC: &str = r##"bobers spec - the Bob subset this build understands

values      number  1, 0.5, 1.2e-3
            string  "text" or 'text'  (double quotes: \" \\ \n \t \r)
            list    [1, 2, (0.3, 0.5)]   () and (a, b) are lists too
            bool    true, false         (1 and 0 in arithmetic)
            mesh    the result of a shape or a pipe chain

variables   w = 1.2
            profile = [(0, 0), (0.4, 0), (0.4, 0.5)]
            m = box(w, 2, 3) | move(0, 0, 1)
comments    # to the end of the line

operators   -x  +x  not x
            x ** y                      right assoc, tighter than unary minus
            x * y   x / y   x // y   x % y
            x + y   x - y
            x == y  x != y  x < y  x <= y  x > y  x >= y    (no chaining)
            x and y  x or y             short-circuit, return an operand
            a if cond else b            ternary
            a | op(args) | op(args)      pipe: op(a, args)

functions   def name(a, b=1) = a + b     also `def name(a, b=1): a + b`
            defs shadow builtins; defaults may use earlier params
lists       [x * x for x in xs]          comprehension, with filters:
            [x for x in xs if x > 0 for y in ys]   later clauses nest deeper
            a[0]  a[-1]                 indexing, negative counts from the end

chain       value | op(args) | op(args) ...

shapes      box(w, d=w, h=d, z0=, at=, rot=)   centred in X/Y; z0= sets the bottom
            cylinder(r=0.5, h=1, segs=, axis=z)   also spelled cyl
            cone(r0=0.5, r1=0, h=1, segs=, axis=)
            sphere(r=0.5, segs=, rings=)   UV sphere, also spelled uvsphere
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

operations  move(x, y, z)                  translate
            rot(x, y, z, deg=true)         rotate about X, then Y, then Z
            scale(s) | scale(x, y, z)      uniform or per-axis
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
            offset(t=0.1)                 move the surface out by t (negative moves in)
            deform(mode, axis=z, angle=45, factor=0.5, corners=, subdivs=)
                                          bend twist taper (angle/factor), lattice
                                          (corners= 8 points in x,y,z bit order),
                                          curve (path=[(x,y,z),...], axis)
            subsurf(levels=1, crease=0)    Catmull-Clark; crease= keeps edges sharper
            align(axis, min|center|max, val)   move that side of the part to val
            on(base) / align_z0(z)         stack on another part / set the bottom
            group("a/b", [names], pivot=)  GLB node hierarchy over the named parts
            smooth(angle=35) / flat()      shading; with no mesh they set the default
            mat(name|color=, metallic=, roughness=, emissive=, emission=,
                transmission=, ior=, depth=, clearcoat=, clearcoat_roughness=, sheen=,
                sheen_roughness=, sheen_color=, edge=, texture=, rough_tex=, bump_tex=,
                tscale=, bump=, shader=, color2=, scale=, lit=, snow=, round=,
                alpha=, wear=, rough_var=, aniso=, brush=, dirt=,
                subsurface=, sss_radius=, sss_color=)
            color(r, g, b, alpha=)          set only the colour (a tuple or "#rrggbb")
            shader(kind, color2=, scale=, bump=)   a procedural pattern (checker noise
                                          marble wood gradient brick voronoi wave
                                          stripes alpine windows ripple)
                                          presets: steel gold copper glass ceramic wood ...
            inst(part, at=, rot=, scale=, name=)   copies as name_0, name_1, ... (a count)
            units("m"|"cm"|"mm"|"um"|"in"|"ft")   the scene's unit name (geometry stays metres)
            del("name")                   drop a part and its variable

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

scene       light("point"|"spot"|"area"|"sun", at=, look=|dir=, color=, power=, size=, radius=, angle=, blend=)
            sun(dir, strength=3, color=, angle=)   camera(at, look, fov=40,
                  aperture=, focus=)
            world(top=, horizon=, bottom=, color=, strength=, sun=, sun_strength=,
                  hdri=, physical=, fog=, fog_color=, fog_height=, glow=, glow_height=,
                  sun_color=, sky=, ground=)
            ground(color=, roughness=, metallic=)   the plane under the parts
            render(size=(w,h), spp=64, bounces=4, clamp=10, exposure=, seed=,
                   tonemap=aces|none, ground=true, threads=, frames=, fps=, denoise=false,
                   bloom=, lens=, transparent=, view=iso|front|back|left|right|top,
                   studio=, round=)

math        sqrt sin cos tan asin acos atan atan2 abs floor ceil round radians degrees
            exp log pow int float min max len sum range linspace clamp lerp ease
            rand(i, seed=0) spline(pts, n=8) bezier(pts, segs=24) resample(pts, segs=24)

checks      volume(part) bbox(part)     the solid's volume; its [min, max] corner points
            section(part, z)           [area, loops] where the plane z cuts it
            clearance(a, b)            the nearest distance between two parts
            print(...)                 section, clearance and print write lines to the log

units       metres, Z up, degrees

layout      newlines end statements; they are ignored inside ( ) [ ] and after
            | + - * / =  or before |  (so a pipe chain may span lines)

cli         bobers eval script.pipe                    build and print part checks
            bobers eval script.pipe --out model.obj    write the last part as OBJ
            bobers eval script.pipe --out model.glb    write the last part as GLB
            bobers eval script.pipe --out scene.glb --scene   write every part
            bobers eval script.pipe --out anim.json    write the pose keys as KeyframeSequence JSON
            bobers eval script.pipe --render out.png  path trace the scene as PNG
            bobers eval script.pipe --render out.png --preview   400 px wide, max 8 spp
            bobers eval script.pipe --render out.png --size 720x1280 --spp 64
            bobers eval script.pipe --render out.png --denoise   OIDN denoise the still
            bobers eval script.pipe --render frames.png       one numbered PNG per frame
            bobers eval script.pipe --render frames.gif       the frames as a GIF (or .y4m)
            bobers eval script.pipe --frames 12 --fps 12      override render(frames=, fps=)
            bobers eval script.pipe --json             checks as JSON (--full: every field)
            --strict (default) / --no-strict           reject / build (with a warning)
                                                       a self-crossing extrude2d or revolve outline
            bobers eval script.pipe --set w=2          replace the script's top-level w
            bobers eval script.pipe --variant "a=1;b=2"  one more run per variant (out_0,
                                          out_1, ... with --out)
            bobers eval a.pipe b.pipe --out-dir out --ext glb   batch: out/a.glb, out/b.glb
            bobers eval script.pipe --out-dir out --ext glb --ext obj
            bobers eval script.pipe --out-dir out --variant "w=2"   out/script_0.glb
            bobers render script.pipe --out out.png   eval that needs a picture output
            print(...) clearance(a, b)                write to the JSON "log"
            bobers inspect file.obj|file.stl|file.glb|file.3mf   load a mesh and print its checks
            bobers spec [topic]                        this text, or one section
"##;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            // An empty message means the failure was already reported (batch JSON).
            if !message.is_empty() {
                eprintln!("error: {message}");
            }
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let Some(command) = args.first() else {
        print_help();
        return Ok(());
    };
    match command.as_str() {
        "eval" => eval_command(&args[1..], false),
        "render" => eval_command(&args[1..], true),
        "spec" => {
            let topic = args.get(1).map(String::as_str).unwrap_or("");
            println!("{}", spec_text(topic)?);
            Ok(())
        }
        "inspect" => {
            let Some(path) = args.get(1) else {
                return Err("inspect needs a file".into());
            };
            let imported = bobe_rs::import::load_parts(path)?;
            for (index, imported) in imported.into_iter().enumerate() {
                let part = Part {
                    name: Some(imported.name),
                    geometry: imported.geometry,
                    material: imported.material,
                    group: None,
                    shared: None,
                };
                println!("{}", part_summary(&part, index));
            }
            Ok(())
        }
        "help" | "-h" | "--help" => {
            print_help();
            Ok(())
        }
        "version" | "-V" | "--version" => {
            println!("bobers {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        other => Err(format!("unknown command `{other}` (try `bobers help`)")),
    }
}

fn print_help() {
    println!("bobeRS {} - Bob's base, natively in Rust", env!("CARGO_PKG_VERSION"));
    println!();
    println!("usage:");
    println!("  bobers eval <script.pipe>... [options]");
    println!("  bobers render <script.pipe>... --out out.png [options]");
    println!("  bobers inspect <file.obj|file.stl|file.glb|file.3mf>   load a mesh and print its checks");
    println!("  bobers spec [topic]   print the supported subset grammar");
    println!("  bobers help           this text");
    println!();
    println!("options:");
    println!("  --out|-o FILE         write the model (.obj/.glb/.json) or a picture (.png/.gif/.y4m)");
    println!("  --render FILE         write a picture or video (same as a picture --out)");
    println!("  --scene               write every part, not just the last");
    println!("  --out-dir DIR         batch: write DIR/<script>.<ext> for every script and variant");
    println!("  --ext EXT             batch output extension (glb by default with --out-dir)");
    println!("  --json                one JSON line per run (--full: every field, exact)");
    println!("  --quiet|-q            print nothing from a run (files are still written)");
    println!("  --preview             a quick 400 px look at 8 samples");
    println!("  --size WxH|W          render size (square when one number)");
    println!("  --spp N               samples per pixel");
    println!("  --denoise             OIDN denoise the render");
    println!("  --frames N            override render(frames=)");
    println!("  --fps N               override render(fps=) (a whole number, as in Bob)");
    println!("  --set name=value      replace the script's first top-level `name = ...`");
    println!("  --variant \"a=1;b=2\"   one more run per variant");
    println!("  --strict/--no-strict  reject (default) or build with a warning a self-crossing outline");
}

/// Everything `eval` and `render` take, parsed once.
#[derive(Clone, Default)]
struct Options {
    scripts: Vec<String>,
    /// Model exports: .obj, .glb and the bobeRS .json animation clip.
    outs: Vec<String>,
    /// Picture and video outputs: .png, .gif, .y4m.
    renders: Vec<String>,
    out_dir: Option<String>,
    exts: Vec<String>,
    scene: bool,
    json: bool,
    full: bool,
    quiet: bool,
    preview: bool,
    denoise: bool,
    size: Option<(usize, usize)>,
    spp: Option<usize>,
    frames: Option<usize>,
    fps: Option<f64>,
    sets: Vec<String>,
    variants: Vec<String>,
    /// Bob's strict mode (the default): a self-crossing outline is an error.
    strict: bool,
}

fn parse_options(args: &[String]) -> Result<Options, String> {
    let mut o = Options { strict: true, ..Options::default() };
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--out" | "-o" => {
                i += 1;
                let value = args.get(i).ok_or("`--out` needs a path")?;
                // As in Bob: a picture path is a render, anything else an export.
                if is_render_path(value) {
                    o.renders.push(value.clone());
                } else {
                    o.outs.push(value.clone());
                }
            }
            "--render" | "-r" => {
                i += 1;
                o.renders.push(args.get(i).ok_or("`--render` needs a path")?.clone());
            }
            "--ext" => {
                i += 1;
                let value = args.get(i).ok_or("`--ext` needs an extension")?;
                o.exts.push(value.trim_start_matches('.').to_ascii_lowercase());
            }
            "--out-dir" => {
                i += 1;
                o.out_dir = Some(args.get(i).ok_or("`--out-dir` needs a directory")?.clone());
            }
            "--preview" => o.preview = true,
            "--denoise" => o.denoise = true,
            "--scene" => o.scene = true,
            "--json" => o.json = true,
            "--full" => {
                o.json = true;
                o.full = true;
            }
            "--quiet" | "-q" => o.quiet = true,
            "--strict" => o.strict = true,
            "--no-strict" => o.strict = false,
            "--spp" => {
                i += 1;
                let value = args.get(i).ok_or("`--spp` needs a number")?;
                o.spp = Some(
                    value.parse().map_err(|_| format!("`--spp {value}` is not a number"))?,
                );
            }
            "--size" => {
                i += 1;
                let value = args.get(i).ok_or("`--size` needs WxH")?;
                o.size = Some(parse_size(value)?);
            }
            "--frames" => {
                i += 1;
                let value = args.get(i).ok_or("`--frames` needs a number")?;
                let frames: usize =
                    value.parse().map_err(|_| format!("`--frames {value}` is not a number"))?;
                if frames == 0 {
                    return Err(format!("`--frames {value}` must be at least 1"));
                }
                o.frames = Some(frames);
            }
            "--fps" => {
                i += 1;
                let value = args.get(i).ok_or("`--fps` needs a number")?;
                // Bob's --fps is a whole number (the script's render(fps=) keeps
                // a real one), so a fraction is refused here.
                let fps: usize = value
                    .parse()
                    .map_err(|_| format!("`--fps {value}` is not a whole number"))?;
                if fps == 0 {
                    return Err(format!("`--fps {value}` must be at least 1"));
                }
                o.fps = Some(fps as f64);
            }
            "--set" => {
                i += 1;
                o.sets.push(args.get(i).ok_or("`--set` needs name=value")?.clone());
            }
            "--variant" => {
                i += 1;
                o.variants
                    .push(args.get(i).ok_or("`--variant` needs name=value[;name=value]")?.clone());
            }
            flag if flag.starts_with('-') && flag != "-" => {
                return Err(format!("unknown option `{flag}`"));
            }
            path => o.scripts.push(path.to_string()),
        }
        i += 1;
    }
    Ok(o)
}

/// `WxH`, `W,H` or one number for a square.
fn parse_size(value: &str) -> Result<(usize, usize), String> {
    let bad = || format!("`--size {value}` must be WxH");
    match value.split_once(['x', 'X', ',']) {
        Some((w, h)) => {
            let parse = |s: &str| s.trim().parse::<usize>().map_err(|_| bad());
            Ok((parse(w)?, parse(h)?))
        }
        None => {
            let side = value.parse::<usize>().map_err(|_| bad())?;
            Ok((side, side))
        }
    }
}

/// One eval run: a script, its sets and where its outputs go.
struct Plan {
    script: String,
    sets: Vec<String>,
    outs: Vec<String>,
    renders: Vec<String>,
    json: bool,
    full: bool,
    quiet: bool,
    /// The `-- set: ...` header of a multi-variant run.
    label: Option<String>,
    /// The variant tag for the JSON line.
    set_tag: Option<String>,
}

fn eval_command(args: &[String], render_command: bool) -> Result<(), String> {
    let o = parse_options(args)?;
    if render_command && o.renders.is_empty() && o.exts.is_empty() {
        return Err("render needs --out FILE.png".into());
    }
    // Bob's batch: several scripts, --out-dir or --ext. bobeRS keeps its older
    // `--variant` + `--out` numbering, so a variant alone is not a batch here.
    let batch = o.scripts.len() > 1 || o.out_dir.is_some() || !o.exts.is_empty();
    if batch && !(o.outs.is_empty() && o.renders.is_empty()) {
        return Err("a batch writes with --out-dir DIR and --ext, not --out".into());
    }
    let mut exts = o.exts.clone();
    if exts.is_empty() && o.out_dir.is_some() {
        exts.push("glb".into());
    }
    let scripts = if o.scripts.is_empty() { vec!["-".to_string()] } else { o.scripts.clone() };

    let mut failed = false;
    for script in &scripts {
        // Read once: a script from stdin serves every variant.
        let source = read_script(script);
        let runs = o.variants.len().max(1);
        for k in 0..runs {
            let variant = o.variants.get(k);
            let mut sets = o.sets.clone();
            if let Some(variant) = variant {
                sets.push(variant.clone());
            }
            let mut plan = Plan {
                script: script.clone(),
                sets,
                outs: Vec::new(),
                renders: Vec::new(),
                json: o.json,
                full: o.full,
                quiet: o.quiet,
                label: None,
                set_tag: None,
            };
            if batch {
                let mut name = script_stem(script);
                if let Some(variant) = variant {
                    name = format!("{name}_{k}");
                    plan.set_tag = Some(variant.clone());
                }
                // A batch line is machine-readable, as in Bob.
                plan.json = true;
                plan.quiet = false;
                for ext in &exts {
                    let path = batch_path(o.out_dir.as_deref(), &name, ext);
                    if is_render_ext(ext) {
                        plan.renders.push(path);
                    } else {
                        plan.outs.push(path);
                    }
                }
            } else {
                let multiple = runs > 1;
                if let Some(variant) = variant {
                    if multiple {
                        plan.label = Some(variant.clone());
                        plan.set_tag = Some(variant.clone());
                        plan.outs = o.outs.iter().map(|path| run_path(path, k)).collect();
                        plan.renders = o.renders.iter().map(|path| run_path(path, k)).collect();
                    }
                }
                if plan.outs.is_empty() {
                    plan.outs = o.outs.clone();
                }
                if plan.renders.is_empty() {
                    plan.renders = o.renders.clone();
                }
            }
            let started = std::time::Instant::now();
            if let Err(message) = eval_run(&plan, &o, &source) {
                let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                if !batch {
                    if plan.json && !message.is_empty() {
                        println!("{}", json_line(&error_json(&plan, &message, elapsed)));
                    }
                    return Err(if plan.json { String::new() } else { message });
                }
                failed = true;
                println!("{}", json_line(&error_json(&plan, &message, elapsed)));
            }
        }
    }
    if failed { Err(String::new()) } else { Ok(()) }
}

fn eval_run(plan: &Plan, o: &Options, source: &Result<String, String>) -> Result<(), String> {
    let started = std::time::Instant::now();
    let source = source.as_ref().map_err(|e| e.clone())?;
    let tokens = lexer::tokenize(source).map_err(|e| format!("{}: {e}", plan.script))?;
    let mut program =
        parser::parse_program(&tokens).map_err(|e| format!("{}: {e}", plan.script))?;
    for set in &plan.sets {
        apply_sets(&mut program, set)?;
    }

    let eval_started = std::time::Instant::now();
    let output = eval::eval_at_with(&program, eval::Frame::default(), Some(o.strict))
        .map_err(|e| format!("{}: {e}", plan.script))?;
    let eval_ms = eval_started.elapsed().as_secs_f64() * 1000.0;

    if !plan.quiet && !plan.json {
        if let Some(label) = &plan.label {
            println!("-- set: {label}");
        }
        // Bob prints warnings to stderr and the log after the parts.
        for warning in &output.warnings {
            eprintln!("warning: {warning}");
        }
        for (i, part) in output.parts.iter().enumerate() {
            println!("{}", part_summary(part, i));
        }
        if output.units != "m" {
            println!("units: {}", output.units);
        }
        for line in &output.log {
            println!("{line}");
        }
    }

    let mut written = Vec::new();
    write_outputs(plan, o, &output, &mut written)?;
    let render_summary = render_outputs(plan, o, &program, &output, &mut written)?;

    if plan.json && !plan.quiet {
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        let value =
            output_json(plan, &output, elapsed, eval_ms, &written, render_summary.as_deref());
        println!("{}", json_line(&value));
    }
    Ok(())
}

fn read_script(path: &str) -> Result<String, String> {
    if path == "-" {
        let mut source = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut source)
            .map_err(|e| format!("reading stdin: {e}"))?;
        Ok(source)
    } else {
        fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
    }
}

/// `dir/a.pipe` -> `a` (`-` stays `-`, as in Bob).
fn script_stem(script: &str) -> String {
    Path::new(script)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("bob")
        .to_string()
}

/// `out/part.glb` in a batch: `DIR/<name>.<ext>`, or just the name without `--out-dir`.
fn batch_path(out_dir: Option<&str>, name: &str, ext: &str) -> String {
    let file = format!("{name}.{ext}");
    match out_dir.filter(|dir| !dir.is_empty()) {
        Some(dir) => Path::new(dir).join(file).to_string_lossy().into_owned(),
        None => file,
    }
}

fn extension(path: &str) -> Option<String> {
    Path::new(path).extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase())
}

fn is_render_ext(ext: &str) -> bool {
    matches!(ext, "png" | "gif" | "y4m")
}

fn is_render_path(path: &str) -> bool {
    extension(path).as_deref().is_some_and(is_render_ext)
}

fn is_animated(path: &str) -> bool {
    matches!(extension(path).as_deref(), Some("gif") | Some("y4m"))
}

fn create_parent(path: &str) -> Result<(), String> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
    }
    Ok(())
}

/// Write a run's model exports: the last part (or every part with `--scene`), or the
/// animation clip for `.json`.
fn write_outputs(
    plan: &Plan,
    o: &Options,
    output: &eval::EvalOutput,
    written: &mut Vec<String>,
) -> Result<(), String> {
    for out_path in &plan.outs {
        create_parent(out_path)?;
        match extension(out_path).as_deref() {
            Some("json") => {
                let clip = output.clip.as_ref().ok_or_else(|| {
                    format!(
                        "{}: nothing to export as animation JSON \
                         (no pose(...) keys were recorded)",
                        plan.script
                    )
                })?;
                fs::write(out_path, clip.to_json()).map_err(|e| format!("{out_path}: {e}"))?;
            }
            Some("obj") | Some("glb") => {
                // Like Bob: --out writes the last part, --scene writes every part.
                let selected: Vec<Part> = if o.scene {
                    output.parts.clone()
                } else {
                    output.parts.last().cloned().into_iter().collect()
                };
                if selected.is_empty() {
                    return Err(format!("{}: nothing to export (no mesh parts)", plan.script));
                }
                if extension(out_path).as_deref() == Some("obj") {
                    fs::write(out_path, obj::export_obj(&selected))
                        .map_err(|e| format!("{out_path}: {e}"))?;
                } else {
                    fs::write(
                        out_path,
                        glb::export_glb_scene_with_skin(
                            &selected,
                            &output.group_pivots,
                            output.skin.as_ref(),
                        ),
                    )
                    .map_err(|e| format!("{out_path}: {e}"))?;
                }
            }
            _ => return Err(format!("`--out {out_path}` must end in .obj, .glb or .json")),
        }
        if !plan.quiet && !plan.json {
            println!("wrote {out_path}");
        }
        written.push(out_path.clone());
    }
    Ok(())
}

/// Render every picture and video the run names; one render per frame serves them all.
fn render_outputs(
    plan: &Plan,
    o: &Options,
    program: &ast::Program,
    output: &eval::EvalOutput,
    written: &mut Vec<String>,
) -> Result<Option<String>, String> {
    if plan.renders.is_empty() {
        return Ok(None);
    }
    let total_frames = o.frames.unwrap_or(output.scene.settings.frames).max(1);
    let fps = o.fps.unwrap_or(output.scene.settings.fps);
    // Bob's render limits.
    if total_frames > 10_000 || !(1.0..=1000.0).contains(&fps) {
        return Err("frames must be 1 to 10000 and fps 1 to 1000".into());
    }
    let animated = plan.renders.iter().any(|path| is_animated(path));
    if total_frames <= 1 && !animated {
        let mut scene = output.scene.clone();
        apply_render_overrides(
            &mut scene,
            o.preview,
            o.size,
            o.spp,
            o.frames,
            o.fps,
            o.denoise,
        );
        let meshes: Vec<render::MeshSource> = output
            .parts
            .iter()
            .map(|part| render::MeshSource {
                geometry: &part.geometry,
                surface: surface(&part.material),
            })
            .collect();
        let started = std::time::Instant::now();
        let mut image = render::render_scene(&scene, &meshes);
        if scene.settings.denoise {
            let started = std::time::Instant::now();
            let device =
                render::denoise::denoise(&mut image, render::denoise::quality_for(o.preview))?;
            if !plan.quiet && !plan.json {
                println!(
                    "denoised on {} in {:.0} ms",
                    device.name(),
                    started.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
        for path in &plan.renders {
            if !matches!(extension(path).as_deref(), Some("png") | None) {
                return Err(format!("`--render {path}`: a still is .png"));
            }
            create_parent(path)?;
            image.save_png(path, scene.settings.exposure, scene.settings.tonemap)?;
            written.push(path.clone());
            let line = format!(
                "rendered {}x{} at {} spp in {:.2} s -> {path}",
                scene.settings.width,
                scene.settings.height,
                scene.settings.spp,
                started.elapsed().as_secs_f64()
            );
            if !plan.quiet && !plan.json {
                println!("{line}");
            }
        }
        let summary = format!(
            "rendered {}x{} at {} spp",
            scene.settings.width, scene.settings.height, scene.settings.spp
        );
        return Ok(Some(summary));
    }
    let summary = render_frames(
        program,
        &plan.renders,
        total_frames,
        fps,
        o.preview,
        o.size,
        o.spp,
        o.denoise,
        o.strict,
        plan.quiet || plan.json,
        written,
    )?;
    Ok(Some(summary))
}

/// Render `frames` frames of the animation: the script is evaluated again at
/// every `t = frame / fps`, so `t`/`frame` are live, and the images go to
/// numbered PNGs (`out_0000.png`) or one `.gif` / `.y4m` per path.
#[allow(clippy::too_many_arguments)]
fn render_frames(
    program: &ast::Program,
    paths: &[String],
    frames: usize,
    fps: f64,
    preview: bool,
    size: Option<(usize, usize)>,
    spp: Option<usize>,
    denoise: bool,
    strict: bool,
    quiet: bool,
    written: &mut Vec<String>,
) -> Result<String, String> {
    for path in paths {
        if !is_animated(path) && !matches!(extension(path).as_deref(), Some("png") | None) {
            return Err(format!("`--render {path}`: frame output is .png, .gif or .y4m"));
        }
    }
    let animated_paths: Vec<String> =
        paths.iter().filter(|path| is_animated(path)).cloned().collect();
    let still_paths: Vec<String> =
        paths.iter().filter(|path| !is_animated(path)).cloned().collect();
    let mut buffers: Vec<Vec<render::Image>> = vec![Vec::new(); animated_paths.len()];

    let started = std::time::Instant::now();
    let mut look = (0.0f32, render::Tonemap::Aces);
    for frame in 0..frames {
        let time = frame as f64 / fps;
        let output = eval::eval_at_with(
            program,
            eval::Frame { time: Some(time), fps: Some(fps), frames: Some(frames) },
            Some(strict),
        )
        .map_err(|e| format!("frame {frame}: {e}"))?;
        let mut scene = output.scene.clone();
        apply_render_overrides(&mut scene, preview, size, spp, None, None, denoise);
        look = (scene.settings.exposure, scene.settings.tonemap);
        let meshes: Vec<render::MeshSource> = output
            .parts
            .iter()
            .map(|part| render::MeshSource {
                geometry: &part.geometry,
                surface: surface(&part.material),
            })
            .collect();
        let mut image = render::render_scene(&scene, &meshes);
        if scene.settings.denoise {
            render::denoise::denoise(&mut image, render::denoise::quality_for(preview))?;
        }
        for buffer in &mut buffers {
            buffer.push(image.clone());
        }
        for path in &still_paths {
            let frame_path = frame_path(path, frame);
            create_parent(&frame_path)?;
            image.save_png(&frame_path, scene.settings.exposure, scene.settings.tonemap)?;
            written.push(frame_path.clone());
            if !quiet {
                println!("frame {frame}/{frames}: wrote {frame_path}");
            }
        }
    }
    for (i, path) in animated_paths.iter().enumerate() {
        let images = &buffers[i];
        create_parent(path)?;
        match extension(path).as_deref() {
            Some("gif") => gif::write_gif(path, images, fps, look.0, look.1)?,
            Some("y4m") => y4m::write_y4m(path, images, fps, look.0, look.1)?,
            _ => unreachable!("animated is gif or y4m"),
        }
        written.push(path.clone());
        if !quiet {
            println!(
                "wrote {path}: {frames} frames at {fps} fps in {:.2} s",
                started.elapsed().as_secs_f64()
            );
        }
    }
    if !still_paths.is_empty() && !quiet {
        println!("rendered {frames} frames in {:.2} s", started.elapsed().as_secs_f64());
    }
    Ok(format!("rendered {frames} frames at {fps} fps"))
}

/// `--preview` (400 px, 8 spp), `--size`, `--spp`, `--denoise` and the frame
/// overrides on a scene.
fn apply_render_overrides(
    scene: &mut render::Scene,
    preview: bool,
    size: Option<(usize, usize)>,
    spp: Option<usize>,
    frames: Option<usize>,
    fps: Option<f64>,
    denoise: bool,
) {
    if preview {
        // Bob's --preview: 400 pixels wide at the script's aspect (never
        // enlarged), at most 8 samples.
        if scene.settings.width > 400 {
            scene.settings.height =
                (scene.settings.height * 400 / scene.settings.width).max(1);
            scene.settings.width = 400;
        }
        scene.settings.spp = scene.settings.spp.min(8);
    }
    // As in Bob, a zero override is "not set".
    if let Some((width, height)) = size.filter(|(width, height)| *width > 0 && *height > 0) {
        scene.settings.width = width;
        scene.settings.height = height;
    }
    if let Some(spp) = spp.filter(|spp| *spp > 0) {
        scene.settings.spp = spp;
    }
    if let Some(frames) = frames {
        scene.settings.frames = frames.max(1);
    }
    if let Some(fps) = fps.filter(|fps| *fps > 0.0) {
        scene.settings.fps = fps;
    }
    if denoise {
        scene.settings.denoise = true;
    }
}

/// `out/anim.png` frame 3 -> `out/anim_0003.png`.
fn frame_path(path: &str, frame: usize) -> String {
    let path = Path::new(path);
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("frame");
    let extension = path.extension().and_then(|s| s.to_str()).unwrap_or("png");
    let name = format!("{stem}_{frame:04}.{extension}");
    match path.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(parent) => parent.join(name).to_string_lossy().into_owned(),
        None => name,
    }
}

/// The renderer's copy of a part's material.
fn surface(material: &Material) -> render::Surface {
    render::Surface {
        color: material.color,
        alpha: material.alpha,
        metallic: material.metallic,
        roughness: material.roughness,
        emission: material.emissive,
        emission_strength: material.emission,
        transmission: material.transmission,
        ior: material.ior,
        clearcoat: material.clearcoat,
        clearcoat_roughness: material.clearcoat_roughness,
        sheen: material.sheen,
        sheen_roughness: material.sheen_roughness,
        sheen_color: material.sheen_color,
        edge: material.edge,
        depth: material.depth,
        texture: material.texture.clone(),
        rough_texture: material.rough_texture.clone(),
        bump_texture: material.bump_texture.clone(),
        tscale: material.tscale,
        bump: material.bump,
        shader: render::shader::Kind::from_name(&material.shader).map(|kind| render::Shader {
            kind,
            color2: render::sampling::srgb_to_linear(material.color2),
            scale: material.shader_scale.max(1e-3),
            lit: material.lit,
            snow: material.snow,
        }),
        round: material.round,
        wear: material.wear,
        rough_var: material.rough_var,
        aniso: material.aniso,
        brush: material.brush,
        dirt: material.dirt,
        subsurface: material.subsurface,
        sss_radius: material.sss_radius,
        sss_color: material.sss_color,
    }
}

/// Apply `name=value` (or several, `a=1;b=2`): each value replaces the expression of
/// the script's first top-level assignment to that name, as Bob's `--set` does.
fn apply_sets(program: &mut ast::Program, source: &str) -> Result<(), String> {
    let tokens = lexer::tokenize(source).map_err(|e| format!("--set {source}: {e}"))?;
    let parsed = parser::parse_program(&tokens).map_err(|e| format!("--set {source}: {e}"))?;
    for stmt in parsed.stmts {
        let ast::Stmt::Assign { name, value, .. } = stmt else {
            return Err(format!("--set {source}: give name=value"));
        };
        let slot = program.stmts.iter_mut().find_map(|stmt| match stmt {
            ast::Stmt::Assign { name: n, value, .. } if *n == name => Some(value),
            _ => None,
        });
        match slot {
            Some(old) => *old = value,
            None => {
                return Err(format!(
                    "--set {name}: the script has no top-level `{name} = ...`"
                ));
            }
        }
    }
    Ok(())
}

/// `out/part.glb` for run `k` -> `out/part_k.glb`, as Bob's batch names variants.
fn run_path(out: &str, k: usize) -> String {
    let path = Path::new(out);
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("glb");
    let name = format!("{stem}_{k}.{ext}");
    match path.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(parent) => parent.join(name).to_string_lossy().into_owned(),
        None => name,
    }
}

fn part_summary(part: &Part, index: usize) -> String {
    let stats = part.geometry.stats();
    let mut line = format!(
        "{}: V={} F={} WT={} B={} NM={} s={} bbox=[{:.3},{:.3},{:.3}]..[{:.3},{:.3},{:.3}] vol={:.4}",
        part.display_name(index),
        stats.vertices,
        stats.triangles,
        if stats.watertight() { "ok" } else { "no" },
        stats.boundary_edges,
        stats.non_manifold_edges,
        stats.shells,
        stats.bbox_min.x,
        stats.bbox_min.y,
        stats.bbox_min.z,
        stats.bbox_max.x,
        stats.bbox_max.y,
        stats.bbox_max.z,
        stats.volume,
    );
    if let Some(genus) = stats.genus {
        line.push_str(&format!(" g={genus}"));
    }
    line
}

/// A number for the JSON, as Bob's `G` formats it: exact with `full`, else 4
/// significant digits written as briefly as they read back (a value below
/// 1e-9 is 0). Whole digits are never dropped: the rounding stops at 0 decimal
/// places, so 12345 stays 12345, exactly as in Bob. A non-finite number is null.
fn json_number(x: f64, full: bool) -> serde_json::Value {
    if !x.is_finite() {
        return serde_json::Value::Null;
    }
    if full {
        return x.into();
    }
    let a = x.abs();
    if a < 1e-9 {
        // Bob writes nearly zero as 0.
        return 0.into();
    }
    let (mut y, mut d) = (a, 3usize);
    while y >= 10.0 && d > 0 {
        y /= 10.0;
        d -= 1;
    }
    while y < 1.0 && d < 15 {
        y *= 10.0;
        d += 1;
    }
    // Bob formats with d decimals, parses back, and prints the shortest form.
    let v = match format!("{x:.d$}").parse::<f64>() {
        Ok(v) => v,
        Err(_) => return x.into(),
    };
    // Bob's Display drops the ".0" of a whole number, so write it as a JSON
    // integer: the same text, and the same type once parsed.
    if v.fract() == 0.0 && v.abs() < 9.0e18 {
        (v as i64).into()
    } else {
        v.into()
    }
}

/// The JSON line as Bob writes it: serde_json prints a small number with ryu
/// (`1e-7`) where Bob's `Display` writes all its digits (`0.0000001`), so the
/// exponent forms are rewritten as plain decimals. String contents are left
/// alone.
fn json_line(value: &serde_json::Value) -> String {
    expand_exponents(&value.to_string())
}

fn expand_exponents(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut in_string = false;
    while i < b.len() {
        let c = b[i] as char;
        if in_string {
            out.push(c);
            if c == '\\' && i + 1 < b.len() {
                out.push(b[i + 1] as char);
                i += 2;
                continue;
            }
            if c == '"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if c == '"' {
            in_string = true;
            out.push(c);
            i += 1;
            continue;
        }
        let number = c.is_ascii_digit() || (c == '-' && i + 1 < b.len() && b[i + 1].is_ascii_digit());
        if !number {
            out.push(c);
            i += 1;
            continue;
        }
        let start = i;
        if b[i] == b'-' {
            i += 1;
        }
        while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
            i += 1;
        }
        let mut exp = None;
        if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
            let save = i;
            i += 1;
            let mut sign = 1i32;
            if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
                if b[i] == b'-' {
                    sign = -1;
                }
                i += 1;
            }
            let digits = i;
            let mut e = 0i32;
            while i < b.len() && b[i].is_ascii_digit() {
                e = e.saturating_mul(10).saturating_add((b[i] - b'0') as i32);
                i += 1;
            }
            if i > digits {
                exp = Some(sign * e);
            } else {
                i = save;
            }
        }
        match exp {
            Some(e) => out.push_str(&expand_number(&text[start..i], e)),
            None => out.push_str(&text[start..i]),
        }
    }
    out
}

/// `token` is `[-]digits[.digits]e<exp>`: the same value with the point moved.
fn expand_number(token: &str, exp: i32) -> String {
    let negative = token.starts_with('-');
    let unsigned = token.trim_start_matches('-');
    let mantissa = unsigned.split(['e', 'E']).next().unwrap_or(unsigned);
    let (int_part, frac_part) = match mantissa.split_once('.') {
        Some((a, b)) => (a, b),
        None => (mantissa, ""),
    };
    let digits = format!("{int_part}{frac_part}");
    let point = int_part.len() as i32 + exp;
    let mut out = if point <= 0 {
        format!("0.{}{digits}", "0".repeat((-point) as usize))
    } else if point as usize >= digits.len() {
        format!("{digits}{}", "0".repeat(point as usize - digits.len()))
    } else {
        format!("{}.{}", &digits[..point as usize], &digits[point as usize..])
    };
    if out.contains('.') {
        while out.ends_with('0') {
            out.pop();
        }
        if out.ends_with('.') {
            out.pop();
        }
    }
    if negative && out != "0" {
        out.insert(0, '-');
    }
    out
}

/// `[x,y,z]`, Bob's `jv`: compact numbers unless `full`.
fn json_vec3(v: glam::Vec3, full: bool) -> serde_json::Value {
    serde_json::json!([
        json_number(v.x as f64, full),
        json_number(v.y as f64, full),
        json_number(v.z as f64, full),
    ])
}

/// A part's checks in Bob's JSON shape: `faces`, `watertight`, `components`,
/// `genus`, `volume`, the bbox, `surface_area` (full only), `material` (the
/// material's name), the leak counts and `open_at` (where the first leak is).
/// bobeRS adds a `surface` object with the material's colour/metallic/roughness.
fn part_json(part: &Part, full: bool) -> serde_json::Value {
    let stats = part.geometry.stats();
    let mut map = serde_json::Map::new();
    map.insert("faces".into(), stats.triangles.into());
    map.insert("watertight".into(), stats.watertight().into());
    if full || stats.shells != 1 {
        map.insert("components".into(), stats.shells.into());
    }
    match stats.genus {
        Some(genus) if full || genus != 0 => {
            map.insert("genus".into(), genus.into());
        }
        None if full => {
            map.insert("genus".into(), serde_json::Value::Null);
        }
        _ => {}
    }
    map.insert("volume".into(), json_number(stats.volume, full));
    map.insert("bbox_min".into(), json_vec3(stats.bbox_min, full));
    map.insert("bbox_max".into(), json_vec3(stats.bbox_max, full));
    if full {
        map.insert("verts".into(), stats.vertices.into());
        map.insert("tris".into(), stats.triangles.into());
        map.insert("surface_area".into(), stats.surface_area.into());
    }
    if full || part.material.name != "default" {
        map.insert("material".into(), part.material.name.clone().into());
    }
    if full || !stats.watertight() {
        map.insert("boundary_edges".into(), stats.boundary_edges.into());
        map.insert("non_manifold_edges".into(), stats.non_manifold_edges.into());
    }
    if !stats.watertight() {
        if let Some(open_at) = stats.open_at {
            map.insert("open_at".into(), json_vec3(open_at, full));
        }
    }
    map.insert(
        "surface".into(),
        serde_json::json!({
            "color": part.material.color,
            "metallic": part.material.metallic,
            "roughness": part.material.roughness,
        }),
    );
    serde_json::Value::Object(map)
}

/// Bob's per-run JSON line: `ok`, `elapsed_ms`, `parts`, `lights`, `warnings`,
/// `log`, `written` and `render`, plus bobeRS's `script`, `set` and `units`.
fn output_json(
    plan: &Plan,
    output: &eval::EvalOutput,
    elapsed_ms: f64,
    eval_ms: f64,
    written: &[String],
    render_summary: Option<&str>,
) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    map.insert("script".into(), plan.script.clone().into());
    if let Some(set) = &plan.set_tag {
        map.insert("set".into(), set.clone().into());
    }
    map.insert("ok".into(), true.into());
    if plan.full {
        map.insert("elapsed_ms".into(), elapsed_ms.into());
        map.insert("eval_ms".into(), eval_ms.into());
    } else {
        // Bob's compact form rounds milliseconds to a whole number.
        map.insert("elapsed_ms".into(), (elapsed_ms.round() as i64).into());
    }
    let mut parts = serde_json::Map::new();
    for (i, part) in output.parts.iter().enumerate() {
        parts.insert(part.display_name(i), part_json(part, plan.full));
    }
    map.insert("parts".into(), parts.into());
    if !output.log.is_empty() || plan.full {
        map.insert("log".into(), serde_json::json!(output.log));
    }
    map.insert("units".into(), output.units.clone().into());
    if plan.full || !output.scene.lights.is_empty() {
        map.insert("lights".into(), output.scene.lights.len().into());
    }
    // Bob's lists: left out when empty unless --full keeps every field.
    for (key, values) in [("warnings", &output.warnings), ("log", &output.log)] {
        if !values.is_empty() || plan.full {
            map.insert(key.into(), serde_json::json!(values));
        }
    }
    if !written.is_empty() || plan.full {
        map.insert("written".into(), serde_json::json!(written));
    }
    if !output.warnings.is_empty() || plan.full {
        map.insert("warnings".into(), serde_json::json!(output.warnings));
    }
    if let Some(summary) = render_summary {
        map.insert("render".into(), summary.into());
    }
    serde_json::Value::Object(map)
}

/// `{"script":...,"ok":false,"error":"..."}`; `elapsed_ms` only with `--full`, as in Bob.
fn error_json(plan: &Plan, message: &str, elapsed_ms: f64) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    map.insert("script".into(), plan.script.clone().into());
    if let Some(set) = &plan.set_tag {
        map.insert("set".into(), set.clone().into());
    }
    map.insert("ok".into(), false.into());
    map.insert("error".into(), message.into());
    if plan.full {
        map.insert("elapsed_ms".into(), elapsed_ms.into());
    }
    serde_json::Value::Object(map)
}

/// One section of the spec text (the first word of a section names it), or all of it.
fn spec_text(topic: &str) -> Result<String, String> {
    if topic.is_empty() {
        return Ok(SPEC.trim_end().to_string());
    }
    for section in SPEC.split("\n\n") {
        let first = section.split_whitespace().next().unwrap_or("");
        if first == topic {
            return Ok(section.trim_end().to_string());
        }
    }
    Err(format!("no spec topic '{topic}' (see `bobers spec`)"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_paths_use_the_stem_and_extension() {
        assert_eq!(
            batch_path(Some("out"), "mug", "glb"),
            Path::new("out").join("mug.glb").to_string_lossy().into_owned()
        );
        assert_eq!(batch_path(None, "mug", "obj"), "mug.obj");
        assert_eq!(script_stem("a\\b\\mug.pipe"), "mug");
        assert_eq!(script_stem("mug.pipe"), "mug");
        assert_eq!(script_stem("-"), "-");
    }

    #[test]
    fn render_paths_are_pictures() {
        assert!(is_render_path("out.png"));
        assert!(is_render_path("OUT.GIF"));
        assert!(!is_render_path("out.glb"));
        assert!(!is_render_path("anim.json"));
    }

    #[test]
    fn square_sizes_are_accepted() {
        assert_eq!(parse_size("64").unwrap(), (64, 64));
        assert_eq!(parse_size("64x48").unwrap(), (64, 48));
        assert_eq!(parse_size("64,48").unwrap(), (64, 48));
        assert!(parse_size("64x").is_err());
    }

    #[test]
    fn zero_overrides_are_not_set() {
        let mut scene = render::Scene::default();
        let before = (
            scene.settings.width,
            scene.settings.height,
            scene.settings.spp,
            scene.settings.fps,
        );
        apply_render_overrides(&mut scene, false, Some((0, 0)), Some(0), None, Some(0.0), false);
        assert_eq!(
            (scene.settings.width, scene.settings.height, scene.settings.spp, scene.settings.fps),
            before
        );
        apply_render_overrides(&mut scene, false, Some((32, 24)), Some(2), None, Some(12.0), false);
        assert_eq!(
            (scene.settings.width, scene.settings.height, scene.settings.spp, scene.settings.fps),
            (32, 24, 2, 12.0)
        );
    }

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn fps_takes_a_whole_number() {
        let o = parse_options(&args(&["a.pipe", "--fps", "12"])).unwrap();
        assert_eq!(o.fps, Some(12.0));
        // Bob's --fps is a usize: a fraction, zero or a word is refused.
        for bad in ["2.5", "0", "x"] {
            assert!(parse_options(&args(&["--fps", bad])).is_err(), "{bad} was accepted");
        }
    }

    #[test]
    fn preview_is_bobs_400_wide_look() {
        let mut scene = render::Scene::default();
        scene.settings.width = 640;
        scene.settings.height = 480;
        scene.settings.spp = 64;
        scene.settings.bounces = 4;
        apply_render_overrides(&mut scene, true, None, None, None, None, false);
        assert_eq!((scene.settings.width, scene.settings.height), (400, 300));
        assert_eq!(scene.settings.spp, 8);
        assert_eq!(scene.settings.bounces, 4, "preview does not cut bounces");

        // A portrait keeps its aspect from the width, as Bob's does.
        let mut scene = render::Scene::default();
        scene.settings.width = 720;
        scene.settings.height = 1280;
        apply_render_overrides(&mut scene, true, None, None, None, None, false);
        assert_eq!((scene.settings.width, scene.settings.height), (400, 711));

        // A small scene is not enlarged.
        let mut scene = render::Scene::default();
        scene.settings.width = 100;
        scene.settings.height = 80;
        apply_render_overrides(&mut scene, true, None, None, None, None, false);
        assert_eq!((scene.settings.width, scene.settings.height), (100, 80));

        // A low sample count is kept: preview caps at 8, it does not raise it.
        let mut scene = render::Scene::default();
        scene.settings.spp = 2;
        apply_render_overrides(&mut scene, true, None, None, None, None, false);
        assert_eq!(scene.settings.spp, 2);
    }

    #[test]
    fn spec_topics_are_sections() {
        let cli = spec_text("cli").unwrap();
        assert!(cli.starts_with("cli "), "{cli}");
        assert!(cli.contains("bobers eval script.pipe"));
        assert!(cli.contains("clearance"));
        assert!(cli.contains("bobers inspect"));
        assert!(!cli.contains("shapes"));
        assert!(spec_text("shapes").unwrap().contains("box(w"));
        assert!(spec_text("shapes").unwrap().contains("load(path"));
        assert!(spec_text("nope").is_err());
    }

    #[test]
    fn inspect_loads_a_mesh_file() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("base.obj");
        let args = ["inspect".to_string(), path.to_string_lossy().into_owned()];
        assert!(run(&args).is_ok());
        let args = ["inspect".to_string(), "no such file.obj".to_string()];
        assert!(run(&args).is_err());
        let args = ["inspect".to_string()];
        assert!(run(&args).is_err());
    }

    #[test]
    fn inspect_reads_a_glb_and_refuses_step_with_the_reason() {
        let dir = std::env::temp_dir().join(format!("bobe-inspect-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let part = Part {
            name: Some("box".into()),
            geometry: bobe_rs::geom::box_mesh(1.0, 1.0, 1.0, None),
            material: Material::default(),
            group: None,
            shared: None,
        };
        let glb = dir.join("box.glb");
        std::fs::write(&glb, bobe_rs::export::glb::export_glb(&[part])).unwrap();
        let args = ["inspect".to_string(), glb.to_string_lossy().into_owned()];
        assert!(run(&args).is_ok());

        // STEP is refused with the reason, not a generic format error.
        let step = dir.join("part.step");
        std::fs::write(&step, "ISO-10303-21;").unwrap();
        let args = ["inspect".to_string(), step.to_string_lossy().into_owned()];
        let error = run(&args).unwrap_err();
        assert!(error.contains("CAD kernel"), "{error}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn surface_area_is_a_full_json_field() {
        let part = Part {
            name: Some("box".into()),
            geometry: bobe_rs::geom::box_mesh(1.0, 1.0, 1.0, None),
            material: Material::default(),
            group: None,
            shared: None,
        };
        // Bob writes it only with --full.
        assert!(part_json(&part, false).get("surface_area").is_none());
        let full = part_json(&part, true);
        assert!((full["surface_area"].as_f64().unwrap() - 6.0).abs() < 1e-6, "{full}");
    }

    #[test]
    fn open_meshes_report_where_they_leak() {
        let part = Part {
            name: Some("triangle".into()),
            geometry: bobe_rs::geom::Geometry {
                positions: vec![glam::Vec3::ZERO, glam::Vec3::X, glam::Vec3::Y],
                normals: vec![glam::Vec3::Z; 3],
                indices: vec![0, 1, 2],
                // The UV channel the renderer lane added; a bare triangle has none.
                uvs: Vec::new(),
            },
            material: Material::default(),
            group: None,
            shared: None,
        };
        let json = part_json(&part, false);
        assert_eq!(json["watertight"], false);
        let at: Vec<f32> =
            json["open_at"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
        assert_eq!(at, [0.5, 0.0, 0.0]);
        // A closed part has no leak location.
        let box_part = Part { geometry: bobe_rs::geom::box_mesh(1.0, 1.0, 1.0, None), ..part };
        assert!(part_json(&box_part, false).get("open_at").is_none());
    }

    #[test]
    fn json_lines_expand_exponents_like_bobs_display() {
        assert_eq!(expand_exponents(r#"{"a":1e-7}"#), r#"{"a":0.0000001}"#);
        assert_eq!(expand_exponents(r#"{"a":-2.5e-3}"#), r#"{"a":-0.0025}"#);
        assert_eq!(expand_exponents(r#"{"a":1.5e3}"#), r#"{"a":1500}"#);
        assert_eq!(
            expand_exponents(r#"{"a":1e300}"#),
            format!(r#"{{"a":1{}}}"#, "0".repeat(300))
        );
        // String contents are not touched.
        assert_eq!(expand_exponents(r#"{"s":"1e-7"}"#), r#"{"s":"1e-7"}"#);
        assert_eq!(expand_exponents("no numbers"), "no numbers");
    }

    #[test]
    fn compact_json_numbers_round_like_bobs() {
        // Bob's G: 4 significant digits written as briefly as they read back.
        assert_eq!(json_number(123.456, false), serde_json::json!(123.5));
        assert_eq!(json_number(0.0285, false), serde_json::json!(0.0285));
        assert_eq!(json_number(3.14159265, false), serde_json::json!(3.142));
        // The rounding stops at 0 decimals, so whole digits are kept.
        assert_eq!(json_number(12345.0, false), serde_json::json!(12345));
        // Nearly zero is 0, as Bob writes it.
        assert_eq!(json_number(4e-10, false), serde_json::json!(0));
        // --full is exact.
        assert_eq!(json_number(123.456, true), serde_json::json!(123.456));
        // A non-finite number is null, as Bob writes it.
        assert_eq!(json_number(f64::NAN, false), serde_json::Value::Null);
        assert_eq!(json_number(f64::INFINITY, true), serde_json::Value::Null);

        // part_json uses it for Bob's numbers: the volume rounds in compact
        // form and stays exact with --full.
        let sphere = Part {
            name: Some("sphere".into()),
            geometry: bobe_rs::geom::sphere_mesh(0.5, 16, None),
            material: Material::default(),
            group: None,
            shared: None,
        };
        let compact = part_json(&sphere, false);
        let full = part_json(&sphere, true);
        let exact = sphere.geometry.stats().volume;
        assert_eq!(compact["volume"], json_number(exact, false));
        assert_eq!(full["volume"], serde_json::json!(exact));
        assert_ne!(
            compact["volume"], full["volume"],
            "a sphere's volume has more than 4 significant digits"
        );
    }

    #[test]
    fn strict_flags_switch_outline_validation() {
        // Strict is the default, as in Bob.
        assert!(parse_options(&[]).unwrap().strict);
        assert!(!parse_options(&["--no-strict".to_string()]).unwrap().strict);
        assert!(parse_options(&["--strict".to_string()]).unwrap().strict);

        let dir = std::env::temp_dir().join(format!("bobe-rs-main-strict-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("bowtie.pipe");
        std::fs::write(&script, "m = extrude2d([(0, 0), (1, 1), (1, 0), (0, 1)])\n").unwrap();
        let args = ["eval".to_string(), script.to_string_lossy().into_owned()];
        // A self-crossing outline is an error by default...
        assert!(run(&args).is_err());
        // ...and builds, with a warning, under --no-strict.
        let mut args = args.to_vec();
        args.push("--no-strict".to_string());
        assert!(run(&args).is_ok());
        std::fs::remove_dir_all(dir).ok();
    }
}
