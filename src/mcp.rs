//! The bobeRS MCP server: the animation and rig surface for agents.
//!
//! `bobers-mcp` speaks the Model Context Protocol over stdio (rmcp) and
//! wraps bobeRS's own rig and animation code: a rig's joints and parts, a
//! pose clip as `KeyframeSequence` JSON (the schema the Studio R6 bridge
//! reads), optionally written to disk, and the rig GLB with its smooth skin
//! for Blender.
//!
//! It does not talk to Roblox Studio itself. Driving Studio needs a
//! Studio-side bridge - a plugin inside Studio that receives the clip - and
//! this crate does not ship one; the written JSON is exactly what such a
//! bridge consumes.

use rmcp::handler::server::wrapper::Parameters;
use rmcp::{schemars, tool, tool_router, transport::stdio, ServiceExt};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::anim::{self, Clip, CurveKind, Easing, EasingDirection, EasingStyle, Rig};
use crate::export::glb;
use crate::{eval, lexer, parser};

/// The bobeRS MCP server. Stateless: every tool rebuilds what it needs.
#[derive(Clone, Copy, Debug, Default)]
pub struct BobersServer;

/// Serve the MCP protocol on stdin/stdout until the client disconnects.
pub async fn serve_stdio() -> Result<(), String> {
    let running = BobersServer
        .serve(stdio())
        .await
        .map_err(|error| format!("mcp: initialize: {error}"))?;
    running.waiting().await.map_err(|error| format!("mcp: {error}"))?;
    Ok(())
}

fn default_rig() -> String {
    "r6".into()
}

fn rig_of(name: &str) -> Result<Rig, String> {
    Rig::by_name(name).ok_or_else(|| format!("unknown rig `{name}` (r6, r15)"))
}

/// The body part a joint name means, as a script's `pose(...)` resolves it.
fn part_of(rig: &Rig, joint: &str) -> Result<String, String> {
    let index = rig.resolve_joint(joint).ok_or_else(|| {
        format!(
            "the {} rig has no joint `{joint}` (joints: {})",
            rig.name,
            rig.joint_names().join(", ")
        )
    })?;
    Ok(rig.joints[index].part1.clone())
}

fn numbers3(values: &[f64], what: &str) -> Result<[f64; 3], String> {
    match values {
        [x, y, z] => Ok([*x, *y, *z]),
        other => Err(format!("{what} must be three numbers, got {other:?}")),
    }
}

fn easing_of(style: Option<&str>, direction: Option<&str>) -> Result<Easing, String> {
    let style = match style {
        Some(name) => EasingStyle::parse(name)
            .ok_or_else(|| format!("unknown easing style `{name}`"))?,
        None => EasingStyle::Linear,
    };
    let direction = match direction {
        Some(name) => EasingDirection::parse(name)
            .ok_or_else(|| format!("unknown easing direction `{name}`"))?,
        None => EasingDirection::In,
    };
    Ok(Easing { style, direction })
}

fn finite(time: f64, what: &str) -> Result<f64, String> {
    if time.is_finite() {
        Ok(time)
    } else {
        Err(format!("{what}: t must be a finite time in seconds"))
    }
}

// ---------------------------------------------------------------------------
// Arguments
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RigArgs {
    /// Rig name: "r6" or "r15".
    #[serde(default = "default_rig")]
    pub rig: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct PoseArgs {
    /// Time in seconds.
    pub t: f64,
    /// Joint, motor or body-part name; spaces, case and _/- do not matter.
    pub joint: String,
    /// XYZ euler angles in degrees.
    pub euler: Vec<f64>,
    /// Optional joint translation in studs (x, y, z).
    #[serde(default)]
    pub pos: Option<Vec<f64>>,
    /// Roblox easing style (Linear, Sine, Back, ...).
    #[serde(default)]
    pub style: Option<String>,
    /// Roblox easing direction (In, Out, InOut).
    #[serde(default)]
    pub dir: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct MarkerArgs {
    /// Time in seconds.
    pub t: f64,
    /// Event name.
    pub name: String,
    /// Value carried with the event.
    #[serde(default)]
    pub value: f64,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct CurveArgs {
    /// Time in seconds.
    pub t: f64,
    /// Joint or part name.
    pub joint: String,
    /// Rotation: (qx, qy, qz, qw) or an euler; position: (x, y, z).
    pub value: Vec<f64>,
    /// "rotation" (default) or "position".
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct FaceArgs {
    /// Time in seconds.
    pub t: f64,
    /// Face control name, e.g. "JawDrop".
    pub control: String,
    /// Control weight.
    pub value: f64,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ClipArgs {
    /// Rig name: "r6" or "r15".
    #[serde(default = "default_rig")]
    pub rig: String,
    /// Pose keys, applied in order.
    #[serde(default)]
    pub poses: Vec<PoseArgs>,
    /// Marker events.
    #[serde(default)]
    pub markers: Vec<MarkerArgs>,
    /// CurveAnimation keys.
    #[serde(default)]
    pub curves: Vec<CurveArgs>,
    /// Face-control keys.
    #[serde(default)]
    pub face: Vec<FaceArgs>,
    /// Clip length in seconds.
    #[serde(default)]
    pub length: Option<f64>,
    /// Frames per second.
    #[serde(default)]
    pub fps: Option<f64>,
    /// Whether the clip loops.
    #[serde(default)]
    pub looped: Option<bool>,
    /// Clip name.
    #[serde(default)]
    pub name: Option<String>,
    /// AnimationPriority (Core, Idle, Movement, Action, Action2, ...).
    #[serde(default)]
    pub priority: Option<String>,
    /// Metres per stud (Studio's R6 scale is 0.5).
    #[serde(default)]
    pub part_scale: Option<f64>,
    /// Write the JSON here instead of returning it.
    #[serde(default)]
    pub path: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RigGlbArgs {
    /// Rig name: "r6" or "r15".
    #[serde(default = "default_rig")]
    pub rig: String,
    /// Output path (.glb).
    pub path: String,
    /// Metres per stud (Studio's R6 scale is 0.5).
    #[serde(default)]
    pub part_scale: Option<f64>,
}

// ---------------------------------------------------------------------------
// Work
// ---------------------------------------------------------------------------

/// A rig's joints and parts as JSON, in Roblox studs.
pub fn rig_info_json(rig: &Rig) -> String {
    let joints: Vec<serde_json::Value> = rig
        .joints
        .iter()
        .map(|joint| {
            serde_json::json!({
                "name": joint.name,
                "part0": joint.part0,
                "part1": joint.part1,
                "parent": joint.parent,
                "c0": joint.c0_pos,
                "c1": joint.c1_pos,
            })
        })
        .collect();
    let parts: Vec<serde_json::Value> = rig
        .parts
        .iter()
        .map(|part| {
            serde_json::json!({
                "name": part.name,
                "size": part.size,
                "centre": part.center,
            })
        })
        .collect();
    serde_json::json!({
        "rig": rig.name,
        "units": "studs",
        "space": "Roblox: X right, Y up, Z back",
        "joints": joints,
        "parts": parts,
    })
    .to_string()
}

/// Build the clip a set of MCP arguments describes, exactly as the
/// equivalent script's `rig`/`pose`/`marker`/`curve`/`face`/`clip` calls do.
pub fn build_clip(args: &ClipArgs) -> Result<Clip, String> {
    let rig = rig_of(&args.rig)?;
    let mut clip = Clip::new();
    clip.rig = Some(rig.name.clone());
    if let Some(length) = args.length {
        if !length.is_finite() || length < 0.0 {
            return Err("length must be 0 or more seconds".into());
        }
        clip.length = length;
    }
    if let Some(fps) = args.fps {
        if !fps.is_finite() || fps <= 0.0 {
            return Err("fps must be above 0".into());
        }
        clip.fps = fps;
    }
    if let Some(looped) = args.looped {
        clip.looped = looped;
    }
    if let Some(name) = &args.name {
        clip.name = name.clone();
    }
    if let Some(priority) = &args.priority {
        clip.priority = priority.clone();
    }
    if let Some(scale) = args.part_scale {
        if !scale.is_finite() || scale <= 0.0 {
            return Err("part_scale must be above 0".into());
        }
        clip.part_scale = scale;
    }
    for pose in &args.poses {
        let time = finite(pose.t, "pose")?;
        let part = part_of(&rig, &pose.joint)?;
        let euler = numbers3(&pose.euler, "euler")?;
        let position = pose.pos.as_deref().map(|pos| numbers3(pos, "pos")).transpose()?;
        let easing = easing_of(pose.style.as_deref(), pose.dir.as_deref())?;
        clip.key_part(time, &part, euler, position, easing, Some(rig.pose_tree()));
    }
    for curve in &args.curves {
        let time = finite(curve.t, "curve")?;
        let part = part_of(&rig, &curve.joint)?;
        let kind = match curve.kind.as_deref().map(str::to_ascii_lowercase).as_deref() {
            None | Some("rotation") | Some("rotationcurve") | Some("quaternion") => {
                CurveKind::Rotation
            }
            Some("position") | Some("vectorcurve") | Some("translation") => CurveKind::Position,
            Some(other) => {
                return Err(format!("unknown curve type `{other}` (rotation, position)"));
            }
        };
        let value = anim::curve_value(kind, &curve.value)?;
        clip.curve_mut(&part, kind).key_mut(time).value = value;
    }
    for face in &args.face {
        let time = finite(face.t, "face")?;
        clip.face_mut(&face.control).key_mut(time).value = vec![face.value];
    }
    for marker in &args.markers {
        let time = finite(marker.t, "marker")?;
        clip.add_marker(time, &marker.name, marker.value);
    }
    Ok(clip)
}

/// The clip JSON, written to `path` when one is given (its parent made), else
/// returned.
pub fn pose_clip(args: &ClipArgs) -> Result<String, String> {
    let clip = build_clip(args)?;
    let text = clip.to_json();
    match &args.path {
        Some(path) => {
            if let Some(parent) = std::path::Path::new(path).parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("{}: {e}", parent.display()))?;
                }
            }
            std::fs::write(path, &text).map_err(|e| format!("{path}: {e}"))?;
            Ok(format!("wrote {path} ({} bytes)", text.len()))
        }
        None => Ok(text),
    }
}

/// The rig as a skinned GLB with smooth weights, for Blender.
pub fn export_rig_glb(args: &RigGlbArgs) -> Result<String, String> {
    let rig = rig_of(&args.rig)?;
    if let Some(scale) = args.part_scale {
        if !scale.is_finite() || scale <= 0.0 {
            return Err("part_scale must be above 0".into());
        }
    }
    // The rig builder is the script builtin: run the same call a .pipe file
    // would, so the parts, group pivots and skin cannot drift from it.
    let mut source = format!("r = rig(\"{}\")\n", rig.name.to_ascii_lowercase());
    if let Some(scale) = args.part_scale {
        source.push_str(&format!("clip(part_scale={scale})\n"));
    }
    let tokens = lexer::tokenize(&source).map_err(|error| error.to_string())?;
    let program = parser::parse_program(&tokens).map_err(|error| error.to_string())?;
    let output = eval::eval(&program).map_err(|error| error.to_string())?;
    let skin = output.skin.as_ref().ok_or("the rig built no skin")?;
    let bytes = glb::export_glb_scene_with_skin(&output.parts, &output.group_pivots, Some(skin));
    if let Some(parent) = std::path::Path::new(&args.path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
    }
    std::fs::write(&args.path, &bytes).map_err(|e| format!("{}: {e}", args.path))?;
    Ok(format!(
        "wrote {} ({} bytes, {} parts, {} joints)",
        args.path,
        bytes.len(),
        output.parts.len(),
        skin.joints.len()
    ))
}

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

#[tool_router]
impl BobersServer {
    /// List a rig's joints and body parts.
    #[tool(
        description = "List a rig's joints (motors, parents, C0/C1 frames) and body parts \
                       (sizes and centres), in Roblox studs."
    )]
    async fn rig_info(&self, Parameters(args): Parameters<RigArgs>) -> Result<String, String> {
        Ok(rig_info_json(&rig_of(&args.rig)?))
    }

    /// Build a pose clip.
    #[tool(
        description = "Build an R6/R15 clip from pose keys, markers, curves and face tracks; \
                       returns Roblox KeyframeSequence JSON, or writes it to `path` (the \
                       Studio R6 bridge reads that file)."
    )]
    async fn pose_clip(&self, Parameters(args): Parameters<ClipArgs>) -> Result<String, String> {
        pose_clip(&args)
    }

    /// Export the rig GLB.
    #[tool(
        description = "Export the R6/R15 rig as a skinned GLB (joint armature, smooth skin \
                       weights) for Blender."
    )]
    async fn write_rig_glb(
        &self,
        Parameters(args): Parameters<RigGlbArgs>,
    ) -> Result<String, String> {
        export_rig_glb(&args)
    }
}

#[rmcp::tool_handler(name = "bobeRS", instructions = "bobeRS rig and animation tools: inspect a rig, build Roblox KeyframeSequence clips, export skinned GLBs.")]
impl rmcp::ServerHandler for BobersServer {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rig_info_lists_the_r6_joints() {
        let text = rig_info_json(&Rig::r6());
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["rig"], "R6");
        let names: Vec<&str> =
            value["joints"].as_array().unwrap().iter().map(|j| j["name"].as_str().unwrap()).collect();
        assert!(names.contains(&"RootJoint"));
        assert!(names.contains(&"Right Shoulder"));
        assert_eq!(value["parts"][0]["name"], "Torso");
        assert_eq!(value["parts"][0]["size"], serde_json::json!([2.0, 2.0, 1.0]));
    }

    #[test]
    fn a_pose_clip_matches_the_script_export() {
        let source = "r = rig(\"r6\")\n\
                      clip(length=1.5, fps=24, loop=true, name=\"Wave\", priority=\"Action\")\n\
                      pose(0.2, \"Right Shoulder\", (-90, 0, 0), style=\"Sine\", dir=\"InOut\")\n\
                      pose(0.2, \"Head\", (10, -5, 0), pos=(0, 0.5, 0))\n\
                      curve(0.2, \"Head\", (0, 0, 0.3827, 0.9239), type=\"rotation\")\n\
                      face(0.1, \"JawDrop\", 0.5)\n\
                      marker(0.2, \"footstep\", 2)\n";
        let tokens = lexer::tokenize(source).unwrap();
        let program = parser::parse_program(&tokens).unwrap();
        let scripted = eval::eval(&program).unwrap().clip.expect("the script made a clip");

        let args = ClipArgs {
            rig: "r6".into(),
            poses: vec![
                PoseArgs {
                    t: 0.2,
                    joint: "Right Shoulder".into(),
                    euler: vec![-90.0, 0.0, 0.0],
                    pos: None,
                    style: Some("Sine".into()),
                    dir: Some("InOut".into()),
                },
                PoseArgs {
                    t: 0.2,
                    joint: "Head".into(),
                    euler: vec![10.0, -5.0, 0.0],
                    pos: Some(vec![0.0, 0.5, 0.0]),
                    style: None,
                    dir: None,
                },
            ],
            markers: vec![MarkerArgs { t: 0.2, name: "footstep".into(), value: 2.0 }],
            curves: vec![CurveArgs {
                t: 0.2,
                joint: "Head".into(),
                value: vec![0.0, 0.0, 0.3827, 0.9239],
                kind: Some("rotation".into()),
            }],
            face: vec![FaceArgs { t: 0.1, control: "JawDrop".into(), value: 0.5 }],
            length: Some(1.5),
            fps: Some(24.0),
            looped: Some(true),
            name: Some("Wave".into()),
            priority: Some("Action".into()),
            part_scale: None,
            path: None,
        };
        let built = build_clip(&args).unwrap();
        assert_eq!(scripted.compare(&built).expect("same structure"), 0.0);
        assert_eq!(scripted.to_json(), built.to_json());
    }

    #[test]
    fn a_bad_rig_or_joint_is_a_clear_error() {
        let args = ClipArgs {
            rig: "r7".into(),
            poses: vec![],
            markers: vec![],
            curves: vec![],
            face: vec![],
            length: None,
            fps: None,
            looped: None,
            name: None,
            priority: None,
            part_scale: None,
            path: None,
        };
        assert!(build_clip(&args).unwrap_err().contains("unknown rig"));

        let mut args = args;
        args.rig = "r6".into();
        args.poses.push(PoseArgs {
            t: 0.0,
            joint: "Nope".into(),
            euler: vec![0.0, 0.0, 0.0],
            pos: None,
            style: None,
            dir: None,
        });
        assert!(build_clip(&args).unwrap_err().contains("no joint `Nope`"));
    }

    #[test]
    fn the_rig_glb_is_written_with_a_skin() {
        let dir = std::env::temp_dir().join(format!("bobe-rs-mcp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("rig.glb");
        let args = RigGlbArgs {
            rig: "r6".into(),
            path: path.to_string_lossy().into_owned(),
            part_scale: None,
        };
        let message = export_rig_glb(&args).unwrap();
        assert!(message.contains("6 parts"), "{message}");
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[0..4], b"glTF");
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let text = std::str::from_utf8(&bytes[20..20 + json_len]).unwrap();
        assert!(text.contains("JOINTS_0") && text.contains("WEIGHTS_0"), "the skin is written");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
