//! End-to-end CLI tests: the batch (`--out-dir`/`--ext`), Bob's JSON fields and
//! the flags Bob's `cli.rt` has that bobeRS now shares.

use std::path::PathBuf;
use std::process::{Command, Output};

use serde_json::Value;

fn bobers(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_bobers")).args(args).output().unwrap()
}

fn example(name: &str) -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join(name)
        .to_string_lossy()
        .into_owned()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bobe-rs-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Every JSON line the CLI printed (part summary lines are plain text).
fn json_lines(output: &Output) -> Vec<Value> {
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|line| line.trim_start().starts_with('{'))
        .map(|line| serde_json::from_str(line).unwrap_or_else(|e| panic!("bad JSON {line}: {e}")))
        .collect()
}

fn png_size(path: &PathBuf) -> (u32, u32) {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10], "not a PNG");
    (
        u32::from_be_bytes(bytes[16..20].try_into().unwrap()),
        u32::from_be_bytes(bytes[20..24].try_into().unwrap()),
    )
}

const SCENE: &str = "b = box(1, 1, 1, z0=0)\n\
                     light(\"point\", at=(2, -2, 3), power=30)\n\
                     camera((3, -4, 2.5), (0, 0, 0.5))\n\
                     render(size=(64, 48), spp=1)\n";

#[test]
fn batch_out_dir_writes_every_script_and_variant() {
    let dir = scratch("batch");
    let mug = dir.join("mug.pipe");
    let cube = dir.join("cube.pipe");
    std::fs::write(&mug, "w = 1\nbox(w, 1, 1)\n").unwrap();
    std::fs::write(&cube, "box(2, 2, 2)\n").unwrap();
    let (mug, cube) = (mug.to_str().unwrap(), cube.to_str().unwrap());

    let out = dir.join("out");
    let result = bobers(&["eval", mug, cube, "--out-dir", out.to_str().unwrap(), "--ext", "glb"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert!(out.join("mug.glb").exists());
    assert!(out.join("cube.glb").exists());
    let lines = json_lines(&result);
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert_eq!(lines[0]["ok"], true);
    assert_eq!(lines[0]["script"], mug);
    assert!(lines[0]["parts"].is_object(), "{:?}", lines[0]);
    assert_eq!(lines[1]["script"], cube);

    // --out-dir alone defaults the extension to glb.
    let out = dir.join("default-ext");
    let result = bobers(&["eval", mug, "--out-dir", out.to_str().unwrap()]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert!(out.join("mug.glb").exists());

    // Each variant is its own numbered run.
    let out = dir.join("variants");
    let result = bobers(&[
        "eval", mug, "--out-dir", out.to_str().unwrap(), "--variant", "w=2", "--variant", "w=3",
    ]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert!(out.join("mug_0.glb").exists());
    assert!(out.join("mug_1.glb").exists());
    let lines = json_lines(&result);
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["set"], "w=2");
    assert_eq!(lines[1]["set"], "w=3");
}

#[test]
fn ext_chooses_the_format_per_mode() {
    let dir = scratch("ext");
    let script = dir.join("part.pipe");
    std::fs::write(&script, "box(1, 1, 1)\n").unwrap();
    let script = script.to_str().unwrap();

    // Several model extensions write one file each.
    let out = dir.join("models");
    let result = bobers(&[
        "eval", script, "--out-dir", out.to_str().unwrap(), "--ext", "obj", "--ext", "glb",
    ]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert!(out.join("part.obj").exists());
    assert!(out.join("part.glb").exists());

    // png / gif are renders.
    let scene = dir.join("scene.pipe");
    std::fs::write(&scene, SCENE).unwrap();
    let out = dir.join("pictures");
    let result = bobers(&[
        "eval", scene.to_str().unwrap(), "--out-dir", out.to_str().unwrap(), "--ext", "png",
        "--size", "32x24", "--spp", "1",
    ]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert_eq!(png_size(&out.join("scene.png")), (32, 24));

    let out = dir.join("video");
    let result = bobers(&[
        "eval", scene.to_str().unwrap(), "--out-dir", out.to_str().unwrap(), "--ext", "gif",
        "--size", "16x12", "--spp", "1",
    ]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let gif = std::fs::read(out.join("scene.gif")).unwrap();
    assert_eq!(&gif[..6], b"GIF89a");
}

#[test]
fn a_batch_rejects_out_and_takes_out_dir() {
    let dir = scratch("batch-reject");
    let script = dir.join("part.pipe");
    std::fs::write(&script, "box(1, 1, 1)\n").unwrap();
    let script = script.to_str().unwrap();
    let out = dir.join("out");

    for extra in [
        ["--out", dir.join("x.glb").to_str().unwrap()],
        ["--render", dir.join("x.png").to_str().unwrap()],
    ] {
        let result = bobers(&[
            "eval", script, "--out-dir", out.to_str().unwrap(), extra[0], extra[1],
        ]);
        assert!(!result.status.success(), "{extra:?} was accepted");
        assert!(
            String::from_utf8_lossy(&result.stderr).contains("a batch writes with --out-dir"),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

#[test]
fn a_failing_batch_run_does_not_stop_the_rest() {
    let dir = scratch("batch-fail");
    let bad = dir.join("bad.pipe");
    let good = dir.join("good.pipe");
    std::fs::write(&bad, "box(1) | not_an_op(2)\n").unwrap();
    std::fs::write(&good, "box(1, 1, 1)\n").unwrap();
    let out = dir.join("out");
    let result = bobers(&[
        "eval", bad.to_str().unwrap(), good.to_str().unwrap(),
        "--out-dir", out.to_str().unwrap(), "--ext", "glb",
    ]);
    assert!(!result.status.success(), "a failed run must exit 1");
    assert!(out.join("good.glb").exists(), "the good run still ran");
    let lines = json_lines(&result);
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert_eq!(lines[0]["ok"], false);
    assert!(lines[0]["error"].as_str().is_some_and(|e| !e.is_empty()));
    assert_eq!(lines[1]["ok"], true);
}

#[test]
fn json_has_bobs_part_fields() {
    let base = example("base.pipe");
    let result = bobers(&["eval", &base, "--json"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let lines = json_lines(&result);
    assert_eq!(lines.len(), 1, "{lines:?}");
    let value = &lines[0];
    assert_eq!(value["ok"], true);
    assert!(value["elapsed_ms"].is_number());
    let parts = value["parts"].as_object().unwrap();
    assert!(parts.contains_key("saucer"), "{parts:?}");
    assert!(parts.contains_key("mug"), "{parts:?}");

    let saucer = &parts["saucer"];
    assert!(saucer["faces"].is_u64());
    assert_eq!(saucer["watertight"], true);
    assert!(saucer["volume"].is_number());
    assert_eq!(saucer["bbox_min"].as_array().unwrap().len(), 3);
    assert_eq!(saucer["bbox_max"].as_array().unwrap().len(), 3);
    // Compact JSON leaves out what is plain: one component, genus 0, clean edges, verts.
    assert!(saucer.get("components").is_none(), "{saucer:?}");
    assert!(saucer.get("genus").is_none(), "{saucer:?}");
    assert!(saucer.get("verts").is_none(), "{saucer:?}");
    assert!(saucer.get("boundary_edges").is_none(), "{saucer:?}");
    // `add` is a boolean union, so the mug is one genus-1 shell: compact JSON
    // leaves out components (one) and keeps genus.
    assert!(parts["mug"].get("components").is_none(), "{:?}", parts["mug"]);
    assert_eq!(parts["mug"]["genus"], 1);
    // bobeRS's own field: a surface object (Bob's material field is the name).
    assert!(saucer["surface"]["color"].is_array());
    // The default material is left out, as in Bob.
    assert!(saucer.get("material").is_none(), "{saucer:?}");
    assert_eq!(value["units"], "m");

    // --full keeps every field, exact.
    let full = bobers(&["eval", &base, "--full"]);
    assert!(full.status.success(), "{}", String::from_utf8_lossy(&full.stderr));
    let value = &json_lines(&full)[0];
    assert!(value["eval_ms"].is_number(), "{value}");
    assert!(value["elapsed_ms"].is_f64(), "{value}");
    let saucer = &value["parts"]["saucer"];
    assert_eq!(saucer["verts"], 130);
    assert_eq!(saucer["tris"], saucer["faces"]);
    assert_eq!(saucer["components"], 1);
    assert_eq!(saucer["genus"], 0);
    assert!(saucer["boundary_edges"].is_u64());
    assert!(saucer["non_manifold_edges"].is_u64());
    // --full keeps the material name and the surface area too.
    assert_eq!(saucer["material"], "default");
    assert!(saucer["surface_area"].as_f64().is_some_and(|area| area > 0.0), "{saucer}");
    // A watertight part has no open_at even in full mode, as in Bob.
    assert!(saucer.get("open_at").is_none(), "{saucer}");
}

#[test]
fn json_has_bobs_warnings_log_and_open_at() {
    let dir = scratch("json-warnings");
    let script = dir.join("fields.pipe");
    std::fs::write(
        &script,
        "w = box(1, 1, 1)\n\
         b = box(1, 1, 1) | mat(\"gold\")\n\
         c = w | add(b)\n\
         s = box(1, 1, 1) | mat(\"steel\") | move(3, 0, 0)\n\
         q = box(1, 1, 1)\n\
         r = box(1, 1, 1) | move(1.01, 1.01, 1.01)\n\
         p = revolve([(0, 0), (1, 0), (1, 1)]) | move(-3, 0, 0)\n\
         print(\"hello\", 2)\n\
         d = clearance(box(1, 1, 1), box(1, 1, 1) | move(2, 0, 0))\n",
    )
    .unwrap();
    let result = bobers(&["eval", script.to_str().unwrap(), "--json"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let line = &json_lines(&result)[0];
    // Bob's material field is the name; a default material is left out.
    assert_eq!(line["parts"]["s"]["material"], "steel");
    assert!(line["parts"]["c"].get("material").is_none(), "{line}");
    // A leaky part says where the first leak is, and keeps its edge counts.
    let p = &line["parts"]["p"];
    assert!(p["boundary_edges"].as_u64().is_some_and(|n| n > 0), "{p}");
    assert_eq!(p["open_at"].as_array().map(Vec::len), Some(3), "{p}");
    assert!(line["parts"]["q"].get("open_at").is_none(), "{line}");
    // The warnings and log lists are Bob's.
    let warnings = line["warnings"].as_array().expect("warnings");
    assert!(
        warnings.iter().any(|w| w.as_str().is_some_and(|w| w.contains("mat \"gold\" lost"))),
        "{warnings:?}"
    );
    assert!(
        warnings.iter().any(|w| w.as_str().is_some_and(|w| w.contains("almost touch"))),
        "{warnings:?}"
    );
    assert_eq!(
        line["log"],
        serde_json::json!(["hello 2 ", "clearance: 1.0000"])
    );

    // Text mode: warnings on stderr, the log on stdout, as Bob prints them.
    let result = bobers(&["eval", script.to_str().unwrap()]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("warning: "), "{stderr}");
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(stdout.contains("hello 2"), "{stdout}");
    assert!(stdout.contains("clearance: 1.0000"), "{stdout}");
}

#[test]
fn a_json_error_is_a_json_line() {
    let dir = scratch("json-error");
    let bad = dir.join("bad.pipe");
    std::fs::write(&bad, "box(1) | not_an_op(2)\n").unwrap();
    let result = bobers(&["eval", bad.to_str().unwrap(), "--json"]);
    assert!(!result.status.success());
    let lines = json_lines(&result);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert_eq!(lines[0]["ok"], false);
    assert!(lines[0]["error"].as_str().is_some_and(|e| !e.is_empty()));
}

#[test]
fn quiet_writes_files_without_output_and_out_repeats() {
    let dir = scratch("quiet");
    let script = dir.join("part.pipe");
    std::fs::write(&script, "box(1, 1, 1)\n").unwrap();
    let obj = dir.join("part.obj");
    let glb = dir.join("part.glb");
    let result = bobers(&[
        "eval", script.to_str().unwrap(),
        "--out", obj.to_str().unwrap(),
        "--out", glb.to_str().unwrap(),
        "--quiet",
    ]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert!(result.stdout.is_empty(), "{}", String::from_utf8_lossy(&result.stdout));
    assert!(obj.exists());
    assert!(glb.exists());

    // As in Bob, --quiet also silences the --json line.
    let result = bobers(&["eval", script.to_str().unwrap(), "--json", "--quiet"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert!(result.stdout.is_empty(), "{}", String::from_utf8_lossy(&result.stdout));
}

#[test]
fn size_accepts_one_square_number() {
    let dir = scratch("square");
    let script = dir.join("scene.pipe");
    std::fs::write(&script, SCENE).unwrap();
    let png = dir.join("square.png");
    let result = bobers(&[
        "eval", script.to_str().unwrap(), "--render", png.to_str().unwrap(),
        "--size", "24", "--spp", "1",
    ]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert_eq!(png_size(&png), (24, 24));
}

#[test]
fn render_is_eval_that_needs_a_picture() {
    let dir = scratch("render-command");
    let script = dir.join("scene.pipe");
    std::fs::write(&script, SCENE).unwrap();
    let script = script.to_str().unwrap();

    let result = bobers(&["render", script]);
    assert!(!result.status.success());
    assert!(
        String::from_utf8_lossy(&result.stderr).contains("render needs --out"),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );

    let png = dir.join("r.png");
    let result = bobers(&[
        "render", script, "--out", png.to_str().unwrap(), "--size", "16x16", "--spp", "1",
    ]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert_eq!(png_size(&png), (16, 16));
}

#[test]
fn fps_is_whole_on_the_cli_but_real_in_the_script() {
    let dir = scratch("fps");
    let script = dir.join("scene.pipe");
    let scene = |fps: &str| {
        format!(
            "b = box(1, 1, 1)\n\
             camera((3, -4, 2.5), (0, 0, 0.5))\n\
             light(\"point\", at=(2, -2, 3), power=30)\n\
             render(size=(16, 12), spp=1{fps})\n"
        )
    };
    let png = dir.join("f.png");
    // Bob's --fps is a whole number.
    std::fs::write(&script, scene("")).unwrap();
    let result = bobers(&[
        "eval", script.to_str().unwrap(), "--render", png.to_str().unwrap(), "--fps", "2.5",
    ]);
    assert!(!result.status.success(), "a fractional --fps was accepted");
    assert!(
        String::from_utf8_lossy(&result.stderr).contains("whole number"),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    // The script's render(fps=) keeps a real number (bobeRS does not truncate).
    std::fs::write(&script, scene(", fps=2.5")).unwrap();
    let result = bobers(&["eval", script.to_str().unwrap(), "--render", png.to_str().unwrap()]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert!(png.exists());
}

#[test]
fn spec_takes_a_topic_and_version_prints() {
    let result = bobers(&["spec", "cli"]);
    assert!(result.status.success());
    let text = String::from_utf8(result.stdout).unwrap();
    assert!(text.starts_with("cli "), "{text}");
    assert!(text.contains("bobers eval script.pipe"), "{text}");
    assert!(!text.contains("box(w"), "cli must not print the shapes section");

    let result = bobers(&["spec", "nope"]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("no spec topic"));

    let result = bobers(&["version"]);
    assert!(result.status.success());
    assert!(String::from_utf8(result.stdout).unwrap().starts_with("bobers "));
}

#[test]
fn a_script_can_come_from_stdin() {
    use std::io::Write;
    use std::process::Stdio;

    let mut child = Command::new(env!("CARGO_BIN_EXE_bobers"))
        .args(["eval", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(b"box(1, 1, 1)\n").unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("V=") && text.contains("WT=ok"), "{text}");
}
