//! Command line interface: `bobers eval` and `bobers spec`.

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
            mat(name|color=, metallic=, roughness=)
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
            pose(t, "LeftShoulder", (rx, ry, rz), style=, dir=)
                                          key a joint euler (degrees) at t seconds
            clip(length=2, fps=30, loop=false, name=, priority=, part_scale=)
            easing: Linear Sine Back Quad Quart Quint Bounce Elastic Cubic Expo Circ
                    with dir=In|Out|InOut, or easing="QuadInOut"

scene       light("point"|"area"|"sun", at=, look=|dir=, color=, power=, size=, radius=)
            sun(dir, strength=3, color=, angle=)   camera(at, look, fov=40)
            world(top=, horizon=, bottom=, color=, strength=, sun=, sun_strength=,
                  sun_color=, sky=, ground=)
            ground(color=, roughness=, metallic=)   the plane under the parts
            render(size=(w,h), spp=64, bounces=4, clamp=10, exposure=, seed=,
                   tonemap=aces|none, ground=true, threads=, frames=, fps=, denoise=false)

math        sqrt sin cos tan asin acos atan atan2 abs floor ceil round radians degrees
            exp log pow int float min max len sum range linspace clamp lerp ease
            rand(i, seed=0) spline(pts, n=8) resample(pts, segs=24)

units       metres, Z up, degrees

layout      newlines end statements; they are ignored inside ( ) [ ] and after
            | + - * / =  or before |  (so a pipe chain may span lines)

cli         bobers eval script.pipe                    build and print part checks
            bobers eval script.pipe --out model.obj    write the last part as OBJ
            bobers eval script.pipe --out model.glb    write the last part as GLB
            bobers eval script.pipe --out scene.glb --scene   write every part
            bobers eval script.pipe --out anim.json    write the pose keys as KeyframeSequence JSON
            bobers eval script.pipe --render out.png  path trace the scene as PNG
            bobers eval script.pipe --render out.png --preview   400 px, 8 spp
            bobers eval script.pipe --render out.png --size 720x1280 --spp 64
            bobers eval script.pipe --render out.png --denoise   OIDN denoise the still
            bobers eval script.pipe --render frames.png       one numbered PNG per frame
            bobers eval script.pipe --render frames.gif       the frames as a GIF (or .y4m)
            bobers eval script.pipe --frames 12 --fps 12      override render(frames=, fps=)
            bobers eval script.pipe --json             checks as JSON
            bobers eval script.pipe --set w=2          replace the script's top-level w
            bobers eval script.pipe --variant "a=1;b=2"  one more run per variant (out_0,
                                          out_1, ... with --out)
            bobers spec                                this text
"##;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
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
        "eval" => eval_command(&args[1..]),
        "spec" => {
            println!("{SPEC}");
            Ok(())
        }
        "help" | "-h" | "--help" => {
            print_help();
            Ok(())
        }
        "-V" | "--version" => {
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
    println!("  bobers eval <script.pipe> [--out model.obj|model.glb|anim.json] [--scene] [--json]");
    println!("               [--render out.png|out.gif|out.y4m [--preview] [--size WxH] [--spp N]]");
    println!("               [--denoise] [--frames N] [--fps F]");
    println!("               [--set name=value]... [--variant \"a=1;b=2\"]...");
    println!("  bobers spec     print the supported subset grammar");
    println!("  bobers help     this text");
}

fn eval_command(args: &[String]) -> Result<(), String> {
    let mut script: Option<String> = None;
    let mut out: Option<String> = None;
    let mut render_out: Option<String> = None;
    let mut preview = false;
    let mut size: Option<(usize, usize)> = None;
    let mut spp: Option<usize> = None;
    let mut scene = false;
    let mut json_output = false;
    let mut sets: Vec<String> = Vec::new();
    let mut variants: Vec<String> = Vec::new();
    let mut frames_override: Option<usize> = None;
    let mut fps_override: Option<f64> = None;
    let mut denoise = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "-o" => {
                i += 1;
                out = Some(args.get(i).ok_or("`--out` needs a path")?.clone());
            }
            "--render" | "-r" => {
                i += 1;
                render_out = Some(args.get(i).ok_or("`--render` needs a path")?.clone());
            }
            "--preview" => preview = true,
            "--denoise" => denoise = true,
            "--spp" => {
                i += 1;
                let value = args.get(i).ok_or("`--spp` needs a number")?;
                spp = Some(value.parse().map_err(|_| format!("`--spp {value}` is not a number"))?);
            }
            "--size" => {
                i += 1;
                let value = args.get(i).ok_or("`--size` needs WxH")?;
                let (w, h) = value
                    .split_once(['x', 'X', ','])
                    .ok_or_else(|| format!("`--size {value}` must be WxH"))?;
                let parse = |s: &str| s.trim().parse::<usize>().map_err(|_| format!("`--size {value}` must be WxH"));
                size = Some((parse(w)?, parse(h)?));
            }
            "--scene" => scene = true,
            "--json" => json_output = true,
            "--frames" => {
                i += 1;
                let value = args.get(i).ok_or("`--frames` needs a number")?;
                frames_override = Some(
                    value.parse().map_err(|_| format!("`--frames {value}` is not a number"))?,
                );
            }
            "--fps" => {
                i += 1;
                let value = args.get(i).ok_or("`--fps` needs a number")?;
                let fps: f64 =
                    value.parse().map_err(|_| format!("`--fps {value}` is not a number"))?;
                if !fps.is_finite() || fps <= 0.0 {
                    return Err(format!("`--fps {value}` must be above 0"));
                }
                fps_override = Some(fps);
            }
            "--set" => {
                i += 1;
                sets.push(args.get(i).ok_or("`--set` needs name=value")?.clone());
            }
            "--variant" => {
                i += 1;
                variants.push(
                    args.get(i).ok_or("`--variant` needs name=value[;name=value]")?.clone(),
                );
            }
            flag if flag.starts_with('-') => return Err(format!("unknown option `{flag}`")),
            path => {
                if script.replace(path.to_string()).is_some() {
                    return Err("the base build evaluates one script at a time".into());
                }
            }
        }
        i += 1;
    }

    let script = script.ok_or("no script given: `bobers eval model.pipe`")?;
    if preview && render_out.is_none() {
        return Err("`--preview` needs `--render out.png`".into());
    }
    let source = fs::read_to_string(&script).map_err(|e| format!("{script}: {e}"))?;
    let tokens = lexer::tokenize(&source).map_err(|e| format!("{script}: {e}"))?;
    let program = parser::parse_program(&tokens).map_err(|e| format!("{script}: {e}"))?;

    // --set applies to every run; each --variant is one more run on top of it.
    // With variants, the plain run is not done (as in Bob): run k is variant k.
    let runs: Vec<(String, Vec<String>)> = if variants.is_empty() {
        vec![(String::new(), sets.clone())]
    } else {
        variants
            .iter()
            .map(|variant| {
                let mut all = sets.clone();
                all.push(variant.clone());
                (variant.clone(), all)
            })
            .collect()
    };
    let multiple = runs.len() > 1;

    for (k, (label, run_sets)) in runs.iter().enumerate() {
        let mut run_program = program.clone();
        for set in run_sets {
            apply_sets(&mut run_program, set)?;
        }
        let output = eval::eval(&run_program).map_err(|e| format!("{script}: {e}"))?;

        if json_output {
            let parts: Vec<serde_json::Value> =
                output.parts.iter().enumerate().map(|(i, part)| part_json(part, i)).collect();
            let mut value = serde_json::json!({
                "script": script,
                "units": output.units,
                "parts": parts,
            });
            if multiple {
                value["set"] = serde_json::Value::String(label.clone());
            }
            println!("{value}");
        } else {
            if multiple {
                println!("-- set: {label}");
            }
            for (i, part) in output.parts.iter().enumerate() {
                println!("{}", part_summary(part, i));
            }
            if output.units != "m" {
                println!("units: {}", output.units);
            }
        }

        if let Some(out_path) = &out {
            let out_path = if multiple { run_path(out_path, k) } else { out_path.clone() };
            if let Some(parent) = Path::new(&out_path).parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
                }
            }
            let extension = Path::new(&out_path)
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase());
            match extension.as_deref() {
                Some("json") => {
                    let clip = output.clip.as_ref().ok_or_else(|| {
                        format!(
                            "{script}: nothing to export as animation JSON \
                             (no pose(...) keys were recorded)"
                        )
                    })?;
                    fs::write(&out_path, clip.to_json()).map_err(|e| format!("{out_path}: {e}"))?;
                }
                Some("obj") | Some("glb") => {
                    // Like Bob: --out writes the last part, --scene writes every part.
                    let selected: Vec<Part> = if scene {
                        output.parts.clone()
                    } else {
                        output.parts.last().cloned().into_iter().collect()
                    };
                    if selected.is_empty() {
                        return Err(format!("{script}: nothing to export (no mesh parts)"));
                    }
                    if extension.as_deref() == Some("obj") {
                        fs::write(&out_path, obj::export_obj(&selected))
                            .map_err(|e| format!("{out_path}: {e}"))?;
                    } else {
                        fs::write(
                            &out_path,
                            glb::export_glb_scene(&selected, &output.group_pivots),
                        )
                        .map_err(|e| format!("{out_path}: {e}"))?;
                    }
                }
                _ => return Err(format!("`--out {out_path}` must end in .obj, .glb or .json")),
            }
            println!("wrote {out_path}");
        }

        if let Some(render_path) = &render_out {
            let path = if multiple { run_path(render_path, k) } else { render_path.clone() };
            let total_frames = frames_override.unwrap_or(output.scene.settings.frames).max(1);
            let fps = fps_override.unwrap_or(output.scene.settings.fps).max(1e-6);
            let extension = Path::new(&path)
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase());
            let animated = matches!(extension.as_deref(), Some("gif") | Some("y4m"));
            if total_frames <= 1 && !animated {
                let mut scene = output.scene.clone();
                apply_render_overrides(
                    &mut scene,
                    preview,
                    size,
                    spp,
                    frames_override,
                    fps_override,
                    denoise,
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
                    let device = render::denoise::denoise(
                        &mut image,
                        render::denoise::quality_for(preview),
                    )?;
                    println!(
                        "denoised on {} in {:.0} ms",
                        device.name(),
                        started.elapsed().as_secs_f64() * 1000.0
                    );
                }
                image.save_png(&path, scene.settings.exposure, scene.settings.tonemap)?;
                println!(
                    "rendered {}x{} at {} spp in {:.2} s -> {path}",
                    scene.settings.width,
                    scene.settings.height,
                    scene.settings.spp,
                    started.elapsed().as_secs_f64()
                );
            } else {
                render_frames(
                    &run_program,
                    &path,
                    total_frames,
                    fps,
                    preview,
                    size,
                    spp,
                    denoise,
                )?;
            }
        }
    }

    Ok(())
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
        // Bob's --preview: 400 px on the long side, 8 samples.
        let long = scene.settings.width.max(scene.settings.height).max(1);
        let scale = 400.0 / long as f32;
        scene.settings.width = ((scene.settings.width as f32 * scale).round() as usize).max(1);
        scene.settings.height = ((scene.settings.height as f32 * scale).round() as usize).max(1);
        scene.settings.spp = 8;
        scene.settings.bounces = scene.settings.bounces.min(2);
    }
    if let Some((width, height)) = size {
        scene.settings.width = width.max(1);
        scene.settings.height = height.max(1);
    }
    if let Some(spp) = spp {
        scene.settings.spp = spp.max(1);
    }
    if let Some(frames) = frames {
        scene.settings.frames = frames.max(1);
    }
    if let Some(fps) = fps {
        scene.settings.fps = fps;
    }
    if denoise {
        scene.settings.denoise = true;
    }
}

/// Render `frames` frames of the animation: the script is evaluated again at
/// every `t = frame / fps`, so `t`/`frame` are live, and the images go to
/// numbered PNGs (`out_0000.png`) or one `.gif` / `.y4m`.
fn render_frames(
    program: &ast::Program,
    path: &str,
    frames: usize,
    fps: f64,
    preview: bool,
    size: Option<(usize, usize)>,
    spp: Option<usize>,
    denoise: bool,
) -> Result<(), String> {
    let extension = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    let animated = matches!(extension.as_deref(), Some("gif") | Some("y4m"));
    if !animated && !matches!(extension.as_deref(), Some("png") | None) {
        return Err(format!("`--render {path}`: frame output is .png, .gif or .y4m"));
    }
    let started = std::time::Instant::now();
    let mut images = Vec::with_capacity(frames);
    let mut look = (0.0f32, render::Tonemap::Aces);
    for frame in 0..frames {
        let time = frame as f64 / fps;
        let output = eval::eval_at(
            program,
            eval::Frame { time: Some(time), fps: Some(fps), frames: Some(frames) },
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
        if animated {
            images.push(image);
        } else {
            let frame_path = frame_path(path, frame);
            image.save_png(&frame_path, scene.settings.exposure, scene.settings.tonemap)?;
            println!("frame {frame}/{frames}: wrote {frame_path}");
        }
    }
    if animated {
        match extension.as_deref() {
            Some("gif") => gif::write_gif(path, &images, fps, look.0, look.1)?,
            Some("y4m") => y4m::write_y4m(path, &images, fps, look.0, look.1)?,
            _ => unreachable!("animated is gif or y4m"),
        }
        println!(
            "wrote {path}: {frames} frames at {fps} fps in {:.2} s",
            started.elapsed().as_secs_f64()
        );
    } else {
        println!(
            "rendered {frames} frames in {:.2} s",
            started.elapsed().as_secs_f64()
        );
    }
    Ok(())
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
        metallic: material.metallic,
        roughness: material.roughness,
        emission: material.emissive,
        emission_strength: material.emission,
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

fn part_json(part: &Part, index: usize) -> serde_json::Value {
    let stats = part.geometry.stats();
    serde_json::json!({
        "name": part.display_name(index),
        "vertices": stats.vertices,
        "faces": stats.triangles,
        "watertight": stats.watertight(),
        "boundary_edges": stats.boundary_edges,
        "non_manifold_edges": stats.non_manifold_edges,
        "shells": stats.shells,
        "genus": stats.genus,
        "volume": stats.volume,
        "bbox_min": [stats.bbox_min.x, stats.bbox_min.y, stats.bbox_min.z],
        "bbox_max": [stats.bbox_max.x, stats.bbox_max.y, stats.bbox_max.z],
        "material": {
            "color": part.material.color,
            "metallic": part.material.metallic,
            "roughness": part.material.roughness,
        },
    })
}
