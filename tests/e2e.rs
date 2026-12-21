//! End-to-end: the example script evaluates, reports sane checks, and
//! exports OBJ + GLB both through the library and through the real CLI.

use std::path::PathBuf;

use bobe_rs::eval::{self, Part};
use bobe_rs::export::{glb, obj};
use bobe_rs::{lexer, parser};

fn example_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples").join("base.pipe")
}

fn boolean_example_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples").join("boolean.pipe")
}

fn build_example() -> Vec<Part> {
    let source = std::fs::read_to_string(example_path()).expect("examples/base.pipe exists");
    let tokens = lexer::tokenize(&source).expect("example lexes");
    let program = parser::parse_program(&tokens).expect("example parses");
    eval::eval(&program).expect("example evaluates").parts
}

fn build_boolean_example() -> Vec<Part> {
    let source =
        std::fs::read_to_string(boolean_example_path()).expect("examples/boolean.pipe exists");
    let tokens = lexer::tokenize(&source).expect("boolean example lexes");
    let program = parser::parse_program(&tokens).expect("boolean example parses");
    eval::eval(&program).expect("boolean example evaluates").parts
}

fn scratch_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bobe-rs-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// One skinned mesh's per-vertex (joint slot, weight) pairs with zero weights
/// dropped, from a GLB's `JOINTS_0`/`WEIGHTS_0` accessors. Every vertex's
/// weights must sum to 1.
fn skin_weights(bytes: &[u8], document: &serde_json::Value, mesh: usize) -> Vec<Vec<(usize, f32)>> {
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let bin_header = 20 + json_len + 8;
    let attributes = &document["meshes"][mesh]["primitives"][0]["attributes"];
    let range = |accessor: usize| {
        let view = &document["bufferViews"]
            [document["accessors"][accessor]["bufferView"].as_u64().unwrap() as usize];
        (
            bin_header + view["byteOffset"].as_u64().unwrap() as usize,
            document["accessors"][accessor]["count"].as_u64().unwrap() as usize,
        )
    };
    let (joints_at, count) = range(attributes["JOINTS_0"].as_u64().unwrap() as usize);
    let (weights_at, weights_count) = range(attributes["WEIGHTS_0"].as_u64().unwrap() as usize);
    assert_eq!(count, weights_count);
    (0..count)
        .map(|i| {
            let mut sum = 0.0f32;
            let mut entries = Vec::new();
            for k in 0..4 {
                let joint = u16::from_le_bytes(
                    bytes[joints_at + 8 * i + 2 * k..joints_at + 8 * i + 2 * k + 2]
                        .try_into()
                        .unwrap(),
                ) as usize;
                let weight = f32::from_le_bytes(
                    bytes[weights_at + 16 * i + 4 * k..weights_at + 16 * i + 4 * k + 4]
                        .try_into()
                        .unwrap(),
                );
                sum += weight;
                if weight > 1e-6 {
                    entries.push((joint, weight));
                }
            }
            assert!((sum - 1.0).abs() < 1e-5, "vertex {i} weights sum to {sum}");
            entries
        })
        .collect()
}

#[test]
fn base_example_builds_a_saucer_and_a_mug() {
    let parts = build_example();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].name.as_deref(), Some("saucer"));
    assert_eq!(parts[1].name.as_deref(), Some("mug"));

    let saucer = parts[0].geometry.stats();
    assert!(saucer.watertight(), "{saucer:?}");
    assert_eq!(saucer.shells, 1);
    assert_eq!(saucer.genus, Some(0));

    let mug = parts[1].geometry.stats();
    assert!(mug.watertight(), "{mug:?}");
    // add() unions the handle onto the cup: one shell with the handle's
    // through-hole.
    assert_eq!(mug.shells, 1);
    assert_eq!(mug.genus, Some(1), "{mug:?}");
    assert!((mug.volume - 0.0562).abs() < 1e-3, "mug volume {}", mug.volume);
    assert!(mug.triangles > 500, "mug has {} triangles", mug.triangles);

    assert_eq!(parts[1].material.color, [201.0 / 255.0, 111.0 / 255.0, 74.0 / 255.0]);
    assert_eq!(parts[0].material.color, [0.93, 0.91, 0.86]);
}

#[test]
fn base_example_exports_obj_and_glb() {
    let parts = build_example();

    let obj_text = obj::export_obj(&parts);
    assert!(obj_text.contains("o saucer\n"));
    assert!(obj_text.contains("o mug\n"));
    assert!(obj_text.lines().any(|line| line.starts_with("vn ")));
    assert!(obj_text.lines().filter(|line| line.starts_with("f ")).count() > 500);

    let glb_bytes = glb::export_glb(&parts);
    assert_eq!(&glb_bytes[0..4], b"glTF");
    let total = u32::from_le_bytes(glb_bytes[8..12].try_into().unwrap()) as usize;
    assert_eq!(total, glb_bytes.len());
    let json_len = u32::from_le_bytes(glb_bytes[12..16].try_into().unwrap()) as usize;
    let document: serde_json::Value = serde_json::from_slice(&glb_bytes[20..20 + json_len]).unwrap();
    assert_eq!(document["asset"]["version"].as_str(), Some("2.0"));
    assert_eq!(document["nodes"].as_array().unwrap().len(), 2);
    assert_eq!(document["materials"].as_array().unwrap().len(), 2);
}

#[test]
fn boolean_example_builds_a_genus_1_mug_and_block() {
    let parts = build_boolean_example();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].name.as_deref(), Some("mug"));
    assert_eq!(parts[1].name.as_deref(), Some("block"));

    let mug = parts[0].geometry.stats();
    assert!(mug.watertight(), "{mug:?}");
    assert_eq!(mug.shells, 1, "the handle is unioned, not concatenated: {mug:?}");
    assert_eq!(mug.genus, Some(1), "{mug:?}");

    let block = parts[1].geometry.stats();
    assert!(block.watertight(), "{block:?}");
    assert_eq!(block.shells, 1);
    assert_eq!(block.genus, Some(1), "the drilled hole is a through-hole: {block:?}");
    let expected = 0.6 * 0.6 * 0.4 - std::f64::consts::PI * 0.15 * 0.15 * 0.4;
    assert!(
        (block.volume - expected).abs() / expected < 0.02,
        "volume {} expected {expected}",
        block.volume
    );
}

#[test]
fn boolean_example_exports_glb() {
    let parts = build_boolean_example();
    let glb_bytes = glb::export_glb(&parts);
    assert_eq!(&glb_bytes[0..4], b"glTF");
    let total = u32::from_le_bytes(glb_bytes[8..12].try_into().unwrap()) as usize;
    assert_eq!(total, glb_bytes.len());
    let json_len = u32::from_le_bytes(glb_bytes[12..16].try_into().unwrap()) as usize;
    let document: serde_json::Value = serde_json::from_slice(&glb_bytes[20..20 + json_len]).unwrap();
    assert_eq!(document["asset"]["version"].as_str(), Some("2.0"));
    assert_eq!(document["nodes"].as_array().unwrap().len(), 2);
}

#[test]
fn cli_evaluates_and_writes_both_formats() {
    let dir = scratch_dir();
    let obj_path = dir.join("base.obj");
    let glb_path = dir.join("base.glb");
    for out in [&obj_path, &glb_path] {
        let status = std::process::Command::new(env!("CARGO_BIN_EXE_bobers"))
            .arg("eval")
            .arg(example_path())
            .arg("--out")
            .arg(out)
            .status()
            .unwrap();
        assert!(status.success(), "cli failed for {}", out.display());
    }
    assert!(std::fs::metadata(&obj_path).unwrap().len() > 10_000);
    assert!(std::fs::metadata(&glb_path).unwrap().len() > 10_000);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn bevel_example_builds_watertight_parts() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples").join("bevel.pipe");
    let source = std::fs::read_to_string(path).unwrap();
    let program = parser::parse_program(&lexer::tokenize(&source).unwrap()).unwrap();
    let parts = eval::eval(&program).unwrap().parts;
    assert_eq!(parts.len(), 3);
    let names: Vec<&str> = parts.iter().filter_map(|p| p.name.as_deref()).collect();
    assert_eq!(names, ["plinth", "chamfer", "rounded"]);
    for part in &parts {
        let stats = part.geometry.stats();
        assert!(stats.watertight(), "{}: {stats:?}", part.display_name(0));
        assert_eq!(stats.shells, 1, "{}: {stats:?}", part.display_name(0));
        assert_eq!(stats.genus, Some(0), "{}: {stats:?}", part.display_name(0));
    }
    let glb_bytes = glb::export_glb(&parts);
    assert_eq!(&glb_bytes[0..4], b"glTF");
}

#[test]
fn cli_set_and_variant_splice_top_level_values() {
    // A directory of its own: the other CLI tests share and remove theirs.
    let dir = std::env::temp_dir().join(format!("bobe-rs-e2e-set-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("knob.pipe");
    std::fs::write(&script, "w = 1\nbox(w, 1, 1)\n").unwrap();

    // --set replaces the expression of the first top-level `w = ...`.
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_bobers"))
        .arg("eval")
        .arg(&script)
        .arg("--set")
        .arg("w=2")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("bbox=[-1.000,-0.500,-0.500]..[1.000,0.500,0.500]"), "{text}");

    // Each --variant is one more run (numbered outputs), not one run with all of them.
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_bobers"))
        .arg("eval")
        .arg(&script)
        .arg("--variant")
        .arg("w=2")
        .arg("--variant")
        .arg("w=3")
        .arg("--out")
        .arg(dir.join("knob.glb"))
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(dir.join("knob_0.glb").exists());
    assert!(dir.join("knob_1.glb").exists());

    // A name the script never assigns at top level is an error, not a silent no-op.
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_bobers"))
        .arg("eval")
        .arg(&script)
        .arg("--set")
        .arg("nope=1")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("no top-level"), "{out:?}");

    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn cli_spec_prints_the_subset() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_bobers")).arg("spec").output().unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("revolve(profile, segs=)"), "{text}");
    assert!(text.contains("add(mesh)"), "{text}");
}

#[test]
fn ops_example_builds_and_exports_a_group_hierarchy() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples").join("ops.pipe");
    let source = std::fs::read_to_string(path).unwrap();
    let program = parser::parse_program(&lexer::tokenize(&source).unwrap()).unwrap();
    let output = eval::eval(&program).unwrap();
    assert_eq!(output.parts.len(), 12, "{:?}", output.parts.iter().map(|p| &p.name).collect::<Vec<_>>());
    for part in &output.parts {
        let stats = part.geometry.stats();
        assert!(stats.watertight(), "{}: {stats:?}", part.display_name(0));
    }
    // The cup is hollow: less than the 0.6 x 0.6 x 0.5 solid.
    let cup = &output.parts[0];
    assert!((cup.geometry.stats().volume - 0.0786).abs() < 1e-3, "cup {}", cup.geometry.stats().volume);
    // The mirrored wing and the radial ring kept their copies.
    assert_eq!(output.parts[2].geometry.stats().shells, 2);
    assert_eq!(output.parts[3].geometry.stats().shells, 4);
    assert_eq!(output.parts[4].geometry.stats().shells, 8);
    // The arm and hand are tagged, and the pivots are recorded.
    let group_of = |name: &str| {
        output.parts.iter().find(|p| p.name.as_deref() == Some(name)).unwrap().group.clone()
    };
    assert_eq!(group_of("arm").as_deref(), Some("arm"));
    assert_eq!(group_of("hand").as_deref(), Some("arm/hand"));
    assert_eq!(output.group_pivots.len(), 2);

    let glb_bytes = glb::export_glb_scene(&output.parts, &output.group_pivots);
    assert_eq!(&glb_bytes[0..4], b"glTF");
    let total = u32::from_le_bytes(glb_bytes[8..12].try_into().unwrap()) as usize;
    assert_eq!(total, glb_bytes.len());
    let json_len = u32::from_le_bytes(glb_bytes[12..16].try_into().unwrap()) as usize;
    let document: serde_json::Value = serde_json::from_slice(&glb_bytes[20..20 + json_len]).unwrap();
    let nodes = document["nodes"].as_array().unwrap();
    // 12 parts + the arm and hand group nodes.
    assert_eq!(nodes.len(), 14, "{nodes:?}");
    // The three pegs share one mesh.
    let peg_meshes: Vec<u64> = ["peg_0", "peg_1", "peg_2"]
        .iter()
        .map(|name| {
            nodes.iter().find(|n| n["name"] == *name).unwrap()["mesh"].as_u64().unwrap()
        })
        .collect();
    assert_eq!(peg_meshes[0], peg_meshes[1]);
    assert_eq!(peg_meshes[1], peg_meshes[2]);
    assert_eq!(document["meshes"].as_array().unwrap().len(), 10);
    // The arm group holds the arm part and the hand group, which holds the hand.
    let arm_group = nodes.iter().find(|n| n["name"] == "arm" && n.get("children").is_some()).unwrap();
    let hand_index =
        nodes.iter().position(|n| n["name"] == "hand" && n.get("children").is_some()).unwrap() as u64;
    let arm_children: Vec<u64> =
        arm_group["children"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    assert!(arm_children.contains(&hand_index), "{arm_children:?}");
    assert_eq!(nodes[hand_index as usize]["children"].as_array().unwrap().len(), 1);
}

#[test]
fn rig_glb_exports_the_joint_hierarchy() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples").join("r6_rig.pipe");
    let source = std::fs::read_to_string(path).unwrap();
    let program = parser::parse_program(&lexer::tokenize(&source).unwrap()).unwrap();
    let output = eval::eval(&program).unwrap();
    assert_eq!(output.parts.len(), 6);
    let skin = output.skin.as_ref().expect("a rig export carries a skin");
    let glb_bytes = glb::export_glb_scene_with_skin(&output.parts, &output.group_pivots, Some(skin));
    let json_len = u32::from_le_bytes(glb_bytes[12..16].try_into().unwrap()) as usize;
    let document: serde_json::Value = serde_json::from_slice(&glb_bytes[20..20 + json_len]).unwrap();
    let nodes = document["nodes"].as_array().unwrap();
    // 6 part nodes and 8 joint nodes: the R6 root, HRP and the 6 body joints.
    assert_eq!(nodes.len(), 14, "{nodes:?}");
    let index = |name: &str| {
        nodes
            .iter()
            .position(|n| n["name"] == name && n.get("children").is_some())
            .unwrap_or_else(|| panic!("no group node {name}")) as u64
    };
    let group = |name: &str| &nodes[index(name) as usize];
    let children: Vec<u64> =
        group("Torso")["children"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    for joint in ["Head", "Left Arm", "Right Arm", "Left Leg", "Right Leg"] {
        assert!(children.contains(&index(joint)), "{joint} missing from {children:?}");
    }
    // The joint chain: R6 -> HRP -> Torso -> Head.
    let has_child = |parent: &str, child: u64| {
        group(parent)["children"].as_array().unwrap().iter().any(|v| v.as_u64() == Some(child))
    };
    assert!(has_child("HumanoidRootPart", index("Torso")));
    assert!(has_child("Torso", index("Head")));
    // The head joint is half a metre above the torso pivot (glTF Y-up).
    let translation: Vec<f64> =
        group("Head")["translation"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    assert_eq!(translation, [0.0, 0.5, 0.0]);

    // The rig is also a real skin: 7 joints (HRP + 6 parts), the root first,
    // and every body part is a skinned scene root.
    let skins = document["skins"].as_array().unwrap();
    assert_eq!(skins.len(), 1);
    let joints: Vec<u64> =
        skins[0]["joints"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    assert_eq!(joints.len(), 7);
    assert_eq!(skins[0]["skeleton"].as_u64(), Some(joints[0]));
    assert_eq!(skins[0]["name"].as_str(), Some("R6"));
    let head_joint = joints.iter().position(|j| *j == index("Head")).unwrap();
    assert_eq!(head_joint, 2, "the joints are in pose-tree order");
    // Inverse bind matrix 2 translates the head by -0.5 in glTF Y.
    let accessor = skins[0]["inverseBindMatrices"].as_u64().unwrap() as usize;
    let bin_header = 20 + json_len + 8;
    let view = &document["bufferViews"][document["accessors"][accessor]["bufferView"].as_u64().unwrap() as usize];
    let offset = bin_header + view["byteOffset"].as_u64().unwrap() as usize;
    let read = |i: usize| f32::from_le_bytes(glb_bytes[offset + 4 * i..offset + 4 * i + 4].try_into().unwrap());
    let matrix = 16 * head_joint;
    assert_eq!([read(matrix + 12), read(matrix + 13), read(matrix + 14)], [0.0, -0.5, 0.0]);
    let roots: Vec<u64> =
        document["scenes"][0]["nodes"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    for part in ["Torso", "Head", "Left Arm", "Right Arm", "Left Leg", "Right Leg"] {
        let node = nodes.iter().position(|n| n["name"] == part && n.get("mesh").is_some()).unwrap() as u64;
        assert_eq!(nodes[node as usize]["skin"].as_u64(), Some(0), "{part}");
        assert!(roots.contains(&node), "{part} must be a skinned root, not a joint child");
    }

    // The skin is smooth, not rigid: the head's bottom ring (the neck seam)
    // blends half Torso and half Head.
    let head_mesh = nodes.iter().position(|n| n["name"] == "Head" && n.get("mesh").is_some()).unwrap();
    let weights =
        skin_weights(&glb_bytes, &document, nodes[head_mesh]["mesh"].as_u64().unwrap() as usize);
    let torso_joint = joints.iter().position(|j| *j == index("Torso")).unwrap();
    let blended: Vec<&Vec<(usize, f32)>> =
        weights.iter().filter(|entries| entries.len() == 2).collect();
    assert!(blended.len() >= 4, "the neck seam should blend, got {}", blended.len());
    for entries in blended {
        let mut slots: Vec<usize> = entries.iter().map(|(slot, _)| *slot).collect();
        slots.sort();
        assert_eq!(slots, vec![torso_joint, head_joint]);
        assert!((entries[0].1 - 0.5).abs() < 1e-5, "{entries:?}");
    }
}

#[test]
fn r15_glb_blends_at_the_elbow() {
    // The R15 tree has real elbows and knees, where a smooth skin matters
    // most: the upper arm's bottom ring shares the elbow with the lower arm.
    let source = "r = rig(\"r15\")";
    let program = parser::parse_program(&lexer::tokenize(source).unwrap()).unwrap();
    let output = eval::eval(&program).unwrap();
    assert_eq!(output.parts.len(), 15);
    let skin = output.skin.as_ref().expect("the R15 rig carries a skin");
    let glb_bytes = glb::export_glb_scene_with_skin(&output.parts, &output.group_pivots, Some(skin));
    let json_len = u32::from_le_bytes(glb_bytes[12..16].try_into().unwrap()) as usize;
    let document: serde_json::Value = serde_json::from_slice(&glb_bytes[20..20 + json_len]).unwrap();
    let nodes = document["nodes"].as_array().unwrap();
    let joints: Vec<u64> =
        document["skins"][0]["joints"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    assert_eq!(joints.len(), 16, "HRP plus 15 parts");
    let slot = |name: &str| {
        joints.iter().position(|joint| nodes[*joint as usize]["name"] == name).unwrap()
    };
    let mesh = nodes
        .iter()
        .position(|n| n["name"] == "LeftUpperArm" && n.get("mesh").is_some())
        .unwrap();
    let weights = skin_weights(
        &glb_bytes,
        &document,
        nodes[mesh]["mesh"].as_u64().unwrap() as usize,
    );
    let (shoulder, elbow) = (slot("LeftUpperArm"), slot("LeftLowerArm"));
    let at_elbow = weights.iter().filter(|entries| {
        entries.len() == 2
            && entries.iter().any(|(joint, _)| *joint == elbow)
            && entries.iter().any(|(joint, _)| *joint == shoulder)
    });
    assert!(at_elbow.count() >= 4, "the elbow seam should blend: {weights:?}");
}

/// The render milestone: a scene traced on the CPU writes a real PNG, and the
/// frame is checked for size, finiteness, brightness and spread.
#[test]
fn cli_renders_numbered_animation_frames() {
    let dir = std::env::temp_dir().join(format!("bobe-rs-e2e-frames-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("anim.pipe");
    std::fs::write(
        &script,
        "r = rig(\"r6\")\n\
         clip(length=0.2, fps=10)\n\
         pose(0, \"Right Shoulder\", (0, 0, 0))\n\
         pose(0.2, \"Right Shoulder\", (0, 0, 30))\n\
         marker = box(0.3, 0.3, 0.3, at=(t, -1, 1))\n\
         camera((3, -4, 2), (0, 0, 0))\n\
         render(size=(32, 32), spp=1, frames=3, fps=10)\n",
    )
    .unwrap();
    let image = dir.join("frame.png");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_bobers"))
        .arg("eval")
        .arg(&script)
        .arg("--render")
        .arg(&image)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("rendered 3 frames"), "{text}");
    for frame in 0..3 {
        let path = dir.join(format!("frame_{frame:04}.png"));
        assert!(path.exists(), "{}", path.display());
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(u32::from_be_bytes(bytes[16..20].try_into().unwrap()), 32);
    }
    // --frames overrides the script.
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_bobers"))
        .arg("eval")
        .arg(&script)
        .arg("--render")
        .arg(dir.join("short.png"))
        .arg("--frames")
        .arg("2")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(dir.join("short_0000.png").exists());
    assert!(dir.join("short_0001.png").exists());
    assert!(!dir.join("short_0002.png").exists());
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn cli_exports_animation_json() {
    let dir = std::env::temp_dir().join(format!("bobe-rs-e2e-anim-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("pose.pipe");
    std::fs::write(
        &script,
        "r = rig(\"r6\")\n\
         clip(length=1, fps=30, name=\"E2E\")\n\
         pose(0, \"Neck\", (0, 0, 0))\n\
         pose(1, \"Neck\", (0, 0, 20), style=\"Sine\", dir=\"InOut\", pos=(0, 0.5, 0))\n\
         marker(0.5, \"beat\", value=2)\n\
         curve(0, \"Right Shoulder\", (0, 0, 0, 1))\n\
         curve(1, \"Right Shoulder\", (0, 0, 0.3827, 0.9239))\n\
         face(0.25, \"JawDrop\", 0.5)\n",
    )
    .unwrap();
    let json_path = dir.join("anim.json");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_bobers"))
        .arg("eval")
        .arg(&script)
        .arg("--out")
        .arg(&json_path)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
    assert_eq!(value["name"], "E2E");
    assert_eq!(value["rig"], "R6");
    assert_eq!(value["keyframes"].as_array().unwrap().len(), 2);
    let head = &value["keyframes"][1]["poses"][0]["children"][0]["children"][0];
    assert_eq!(head["name"], "Head");
    assert_eq!(head["easingStyle"], "Sine");
    // The pose translation, marker, curve and face track all reach the file.
    let position: Vec<f64> =
        head["position"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    assert_eq!(position, [0.0, 0.5, 0.0]);
    assert_eq!(value["markers"][0]["name"], "beat");
    assert_eq!(value["markers"][0]["value"], 2.0);
    assert_eq!(value["curveAnimation"]["curves"][0]["type"], "RotationCurve");
    assert_eq!(value["faceTracks"][0]["name"], "JawDrop");
    // A script with no pose keys has nothing to export.
    let plain = dir.join("plain.pipe");
    std::fs::write(&plain, "box(1, 1, 1)\n").unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_bobers"))
        .arg("eval")
        .arg(&plain)
        .arg("--out")
        .arg(dir.join("empty.json"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("no pose"), "{out:?}");
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn path_traced_scene_writes_a_png() {
    use bobe_rs::render;

    let source = r#"
        floor = box(6, 6, 0.1, z0=-0.1) | mat(color=(0.7, 0.7, 0.72), roughness=0.8)
        ball = sphere(0.45, z0=0) | mat(color=(0.85, 0.2, 0.2), roughness=0.4)
        cube = box(0.5, 0.5, 0.5, z0=0) | move(0.9, 0.15, 0) | mat("gold")
        light("area", at=(-1.5, -2, 3), look=(0, 0, 0.5), power=200, size=1)
        camera((2.4, -3, 1.8), (0, 0, 0.4), fov=38)
        world(top=(0.35, 0.5, 0.85), horizon=(0.85, 0.88, 0.95))
        render(size=(160, 120), spp=8)
    "#;
    let program = parser::parse_program(&lexer::tokenize(source).unwrap()).unwrap();
    let output = eval::eval(&program).unwrap();
    let scene = &output.scene;
    assert_eq!((scene.settings.width, scene.settings.height), (160, 120));
    assert_eq!(scene.settings.spp, 8);
    assert!(scene.camera.set);

    let meshes: Vec<render::MeshSource> = output
        .parts
        .iter()
        .map(|part| render::MeshSource {
            geometry: &part.geometry,
            surface: render::Surface {
                color: part.material.color,
                metallic: part.material.metallic,
                roughness: part.material.roughness,
                emission: part.material.emissive,
                emission_strength: part.material.emission,
                ..render::Surface::default()
            },
        })
        .collect();
    let image = render::render_scene(scene, &meshes);
    assert_eq!((image.width, image.height), (160, 120));
    assert_eq!(image.pixels.len(), 160 * 120);

    // No NaN, no negative radiance.
    for pixel in &image.pixels {
        assert!(pixel.is_finite(), "{pixel:?}");
        assert!(pixel.min_element() >= 0.0, "{pixel:?}");
    }
    // Not a black frame, not blown out, with real variation across the image.
    let (min_luma, max_luma, mean_luma) = image.luma_stats();
    assert!(min_luma >= 0.0);
    assert!(max_luma > 0.02, "a black frame: {min_luma} {max_luma} {mean_luma}");
    assert!(mean_luma > 0.005, "too dark: {mean_luma}");
    assert!(max_luma < 100.0, "fireflies: {max_luma}");
    let first = image.pixels[0];
    assert!(image.pixels.iter().any(|p| *p != first), "a flat frame");
    // The red ball and the gold cube really are colour: some pixel is warmer
    // than it is blue.
    assert!(image.pixels.iter().any(|p| p.x > p.z * 1.2));

    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("proof").join("trace_test.png");
    image.save_png(&path, scene.settings.exposure, scene.settings.tonemap).unwrap();
    assert!(path.exists());
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    assert_eq!((width, height), (160, 120));
}

#[test]
fn cli_renders_a_textured_part() {
    let dir = std::env::temp_dir().join(format!("bobe-rs-e2e-texture-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // A 2x2 checker PNG.
    let png_path = dir.join("checker.png");
    {
        let file = std::fs::File::create(&png_path).unwrap();
        let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), 2, 2);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]).unwrap();
        writer.finish().unwrap();
    }
    // Forward slashes: a Windows path in a double-quoted script string would
    // read its backslashes as escapes.
    let path = png_path.to_string_lossy().replace('\\', "/");
    let script = dir.join("scene.pipe");
    std::fs::write(
        &script,
        format!(
            "b = box(1, 1, 1, z0=0) | mat(color=(1, 1, 1), texture=\"{path}\")\n\
             light(\"point\", at=(2, -2, 3), power=30)\n\
             camera((3, -4, 2.5), (0, 0, 0.5))\n\
             render(size=(64, 48), spp=8)\n"
        ),
    )
    .unwrap();
    let image = dir.join("textured.png");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_bobers"))
        .arg("eval")
        .arg(&script)
        .arg("--render")
        .arg(&image)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let bytes = std::fs::read(&image).unwrap();
    assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    assert_eq!(u32::from_be_bytes(bytes[16..20].try_into().unwrap()), 64);
    assert_eq!(u32::from_be_bytes(bytes[20..24].try_into().unwrap()), 48);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn cli_renders_transparent_rgba() {
    let dir = std::env::temp_dir().join(format!("bobe-rs-e2e-alpha-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("scene.pipe");
    std::fs::write(
        &script,
        "b = box(1, 1, 1, z0=0) | mat(color=(0.8, 0.4, 0.2))\n\
         light(\"point\", at=(2, -2, 3), power=30)\n\
         camera((3, -4, 2.5), (0, 0, 0.5))\n\
         render(size=(32, 24), spp=2, transparent=true)\n",
    )
    .unwrap();
    let image = dir.join("alpha.png");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_bobers"))
        .arg("eval")
        .arg(&script)
        .arg("--render")
        .arg(&image)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let bytes = std::fs::read(&image).unwrap();
    assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    // IHDR colour type: 6 is RGBA.
    assert_eq!(bytes[25], 6, "transparent output is RGBA");
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn cli_renders_a_png_preview() {
    let dir = std::env::temp_dir().join(format!("bobe-rs-e2e-render-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("scene.pipe");
    std::fs::write(
        &script,
        "b = box(1, 1, 1, z0=0) | mat(color=(0.8, 0.4, 0.2), roughness=0.5)\n\
         light(\"point\", at=(2, -2, 3), power=30)\n\
         camera((3, -4, 2.5), (0, 0, 0.5))\n\
         render(size=(640, 480), spp=8)\n",
    )
    .unwrap();
    let image = dir.join("preview.png");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_bobers"))
        .arg("eval")
        .arg(&script)
        .arg("--render")
        .arg(&image)
        .arg("--preview")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    // --preview is 400 px on the long side and 8 spp.
    assert!(text.contains("rendered 400x300 at 8 spp"), "{text}");
    let bytes = std::fs::read(&image).unwrap();
    assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
    let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    assert_eq!((width, height), (400, 300));
    std::fs::remove_dir_all(dir).ok();
}
