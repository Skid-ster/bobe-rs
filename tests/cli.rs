//! End-to-end CLI tests: the flags shared with Bob's `cli.rt` beyond the base
//! subset - repeated outputs, --quiet, square sizes, `render`, `version`,
//! `spec TOPIC` and a script from stdin.

use std::path::PathBuf;
use std::process::{Command, Output};

fn bobers(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_bobers")).args(args).output().unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bobe-rs-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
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
