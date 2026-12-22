//! The bobeRS MCP server: the animation and rig surface for agents.
//!
//! `bobers-mcp` speaks the Model Context Protocol over stdio (rmcp) and
//! wraps bobeRS's own rig and animation code: a rig's joints and parts, a
//! pose clip as `KeyframeSequence` JSON (the schema the Studio R6 bridge
//! reads), optionally written to disk, and the rig GLB with its smooth skin
//! for Blender.
//!
//! Driving Studio works through the Studio bridge: this server also keeps a
//! tiny HTTP mailbox on localhost that the Studio plugin (`studio_bridge/`)
//! polls. Every clip `pose_clip` builds is published there, so the plugin can
//! register it as an `Animation` and play it on an R6/R15 rig without any
//! copy-paste. See [`StudioBridge`].

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use rmcp::handler::server::wrapper::Parameters;
use rmcp::{schemars, tool, tool_router, transport::stdio, ServiceExt};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::anim::{self, Clip, CurveKind, Easing, EasingDirection, EasingStyle, Keyframe, Rig};
use crate::export::glb;
use crate::{eval, lexer, parser};

/// The bobeRS MCP server. Stateless: every tool rebuilds what it needs.
#[derive(Clone, Copy, Debug, Default)]
pub struct BobersServer;

/// Serve the MCP protocol on stdin/stdout until the client disconnects.
///
/// Also starts the Studio bridge (unless its port is taken).
pub async fn serve_stdio() -> Result<(), String> {
    start_bridge();
    let running = BobersServer
        .serve(stdio())
        .await
        .map_err(|error| format!("mcp: initialize: {error}"))?;
    running.waiting().await.map_err(|error| format!("mcp: {error}"))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Studio bridge: the mailbox the Studio plugin polls
// ---------------------------------------------------------------------------

/// The port the Studio plugin polls by default (`BOBERS_BRIDGE_PORT` overrides
/// it; the plugin reads its own `bridgeUrl` plugin setting).
pub const BRIDGE_PORT: u16 = 7878;

/// The bridge of this process, if the port could be bound. Set once by
/// [`start_bridge`]; a process without the bridge just writes clip files.
static BRIDGE: OnceLock<Option<StudioBridge>> = OnceLock::new();

fn bridge() -> Option<&'static StudioBridge> {
    BRIDGE.get().and_then(Option::as_ref)
}

/// Start the bridge on `BOBERS_BRIDGE_PORT` (or [`BRIDGE_PORT`]), once per
/// process. A taken port disables it with a note on stderr instead of failing
/// the server: the MCP tools still work, only the plugin cannot poll.
fn start_bridge() {
    let _ = BRIDGE.set(match StudioBridge::start(bridge_port()) {
        Ok(bridge) => Some(bridge),
        Err(error) => {
            eprintln!("{error} (the Studio bridge is off)");
            None
        }
    });
}

fn bridge_port() -> u16 {
    std::env::var("BOBERS_BRIDGE_PORT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(BRIDGE_PORT)
}

#[derive(Debug, Default)]
struct BridgeState {
    /// Bumped by every publish; the plugin plays a clip once per sequence.
    seq: u64,
    /// When the latest clip was published (Unix milliseconds): the plugin
    /// compares it with its own start time, so reloading it does not replay
    /// an old clip while a clip sent during the reload still plays.
    published_millis: u128,
    /// The latest clip JSON, served as `GET /clip`.
    clip: Option<String>,
    /// The plugin's latest acknowledgement, opaque JSON.
    ack: Option<String>,
    /// Requests served, for `GET /health`.
    requests: u64,
}

fn unix_millis() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis())
        .unwrap_or(0)
}

/// A local HTTP mailbox between `bobers-mcp` and the Studio plugin.
///
/// `pose_clip` publishes the clip it built; the plugin polls `GET /clip`
/// (receiving `{"seq": n, "clip": {...}}`), builds a `KeyframeSequence`,
/// registers it with `KeyframeSequenceProvider`, plays it on the selected rig
/// and reports back with `POST /ack`. `GET /health` says whether the bridge
/// is up and `GET /ack` returns the plugin's last report.
///
/// WebSocket was the other candidate: Roblox has no WebSocket client for
/// plugins, so polling is the simplest transport that needs no copy-paste and
/// no extra dependency (this is std's `TcpListener` only). A file mailbox was
/// rejected because plugin file access is not a documented, portable API.
#[derive(Clone, Debug, Default)]
pub struct StudioBridge {
    state: Arc<Mutex<BridgeState>>,
    port: u16,
}

impl StudioBridge {
    /// Bind `127.0.0.1:port` (`0` picks a free port) and serve in the
    /// background. The thread ends with the process.
    pub fn start(port: u16) -> Result<Self, String> {
        let listener = TcpListener::bind(("127.0.0.1", port))
            .map_err(|error| format!("studio bridge: cannot listen on 127.0.0.1:{port}: {error}"))?;
        let port = listener
            .local_addr()
            .map_err(|error| format!("studio bridge: {error}"))?
            .port();
        let bridge = StudioBridge { state: Arc::default(), port };
        let serving = bridge.clone();
        std::thread::Builder::new()
            .name("studio-bridge".into())
            .spawn(move || serving.accept_loop(listener))
            .map_err(|error| format!("studio bridge: {error}"))?;
        Ok(bridge)
    }

    /// The bound port (`BOBERS_BRIDGE_PORT` or [`BRIDGE_PORT`] unless a test
    /// bound `0`).
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Hand a clip to the plugin: it becomes the latest `GET /clip` payload
    /// under a new sequence number and publish time.
    pub fn publish(&self, clip: &str) -> u64 {
        let mut state = self.state.lock().expect("bridge state");
        state.seq += 1;
        state.published_millis = unix_millis();
        state.clip = Some(clip.to_string());
        state.seq
    }

    /// The latest published sequence number and clip.
    pub fn latest(&self) -> (u64, Option<String>) {
        let state = self.state.lock().expect("bridge state");
        (state.seq, state.clip.clone())
    }

    /// The plugin's latest acknowledgement.
    pub fn ack(&self) -> Option<String> {
        self.state.lock().expect("bridge state").ack.clone()
    }

    fn accept_loop(&self, listener: TcpListener) {
        for stream in listener.incoming() {
            match stream {
                Ok(stream) => self.handle(stream),
                Err(_) => std::thread::sleep(Duration::from_millis(20)),
            }
        }
    }

    fn handle(&self, mut stream: TcpStream) {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let Some((method, path, body)) = read_request(&mut stream) else { return };
        let path = path.split('?').next().unwrap_or("/").to_string();
        {
            self.state.lock().expect("bridge state").requests += 1;
        }
        let (status, body) = match (method.as_str(), path.as_str()) {
            ("GET", "/clip") => {
                let state = self.state.lock().expect("bridge state");
                let clip = state.clip.as_deref().unwrap_or("null");
                let published = if state.clip.is_some() { state.published_millis } else { 0 };
                (
                    "200 OK",
                    format!("{{\"seq\":{},\"publishedAt\":{},\"clip\":{}}}", state.seq, published, clip),
                )
            }
            ("GET", "/health") => {
                let state = self.state.lock().expect("bridge state");
                (
                    "200 OK",
                    format!(
                        "{{\"ok\":true,\"bridge\":\"bobeRS\",\"port\":{},\"seq\":{},\"hasClip\":{},\"requests\":{}}}",
                        self.port,
                        state.seq,
                        state.clip.is_some(),
                        state.requests
                    ),
                )
            }
            ("GET", "/ack") => {
                let ack = self.state.lock().expect("bridge state").ack.clone();
                ("200 OK", format!("{{\"ack\":{}}}", ack.as_deref().unwrap_or("null")))
            }
            ("POST", "/ack") => {
                let text = String::from_utf8_lossy(&body).into_owned();
                self.state.lock().expect("bridge state").ack = Some(text);
                ("200 OK", "{\"ok\":true}".to_string())
            }
            _ => ("404 Not Found", "{\"error\":\"not found\"}".to_string()),
        };
        respond(&mut stream, status, &body);
    }
}

/// Read one HTTP/1.x request: method, path and body (per `Content-Length`).
fn read_request(stream: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 2048];
    let header_end = loop {
        if let Some(position) = buffer.windows(4).position(|window| window == b"\r\n\r\n") {
            break position;
        }
        if buffer.len() > 64 * 1024 {
            return None;
        }
        let read = stream.read(&mut chunk).ok()?;
        if read == 0 {
            return None;
        }
        buffer.extend_from_slice(&chunk[..read]);
    };
    let head = String::from_utf8_lossy(&buffer[..header_end]).into_owned();
    let mut lines = head.lines();
    let mut request = lines.next()?.split_whitespace();
    let method = request.next()?.to_string();
    let path = request.next()?.to_string();
    let mut content_length = 0usize;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = buffer[header_end + 4..].to_vec();
    while body.len() < content_length {
        let read = stream.read(&mut chunk).ok()?;
        if read == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..read]);
    }
    body.truncate(content_length);
    Some((method, path, body))
}

fn respond(stream: &mut TcpStream, status: &str, body: &str) {
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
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
/// returned. Either way it is published to the Studio bridge, where the
/// plugin picks it up.
pub fn pose_clip(args: &ClipArgs) -> Result<String, String> {
    let clip = build_clip(args)?;
    let text = clip.to_json();
    if let Some(bridge) = bridge() {
        // The plugin gets a baked copy: a KeyframeSequence cannot carry
        // CurveAnimation curves, so they are sampled into its keyframes.
        let rig = rig_of(&args.rig)?;
        bridge.publish(&studio_clip_json(&clip, &rig));
    }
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

// ---------------------------------------------------------------------------
// Studio baking: what the plugin receives
// ---------------------------------------------------------------------------

/// The longest clip the bridge bakes (seconds): a stray marker far past the
/// animation must not turn into minutes of dense keyframes.
const MAX_BAKE_SECONDS: f64 = 120.0;

/// The fps the Studio bridge bakes at: the clip's own rate, clamped to a
/// sane 1..120 (the default when the field is missing or invalid is 30).
fn bake_rate(clip: &Clip) -> f64 {
    if clip.fps.is_finite() && (1.0..=120.0).contains(&clip.fps) {
        clip.fps
    } else {
        30.0
    }
}

/// The last time any channel of the clip has a value, capped at
/// [`MAX_BAKE_SECONDS`].
fn clip_end(clip: &Clip) -> f64 {
    let mut end = 0.0f64;
    for key in &clip.keys {
        end = end.max(key.time);
    }
    for curve in clip.curves.iter().chain(&clip.face_tracks) {
        for key in &curve.keys {
            end = end.max(key.time);
        }
    }
    for marker in &clip.markers {
        end = end.max(marker.time);
    }
    end.max(0.0).min(MAX_BAKE_SECONDS)
}

/// Whether a clip has anything a `KeyframeSequence` can play.
fn has_animation_channels(clip: &Clip) -> bool {
    !clip.keys.is_empty() || clip.curves.iter().any(|curve| !curve.keys.is_empty())
}

/// Bake a clip into dense linear keyframes: every part is sampled at a fixed
/// fps through the same interpolation [`Clip::sample_quat`] and
/// [`Clip::sample_position`] use (pose keys with their easing, curve overrides
/// on top), so a `KeyframeSequence` - which cannot carry curves - still plays
/// them. The curves are dropped from the result (they are in the keys now);
/// markers and face tracks stay, since Roblox animations cannot key face
/// controls and the Studio plugin drives `FaceControls` itself.
pub fn bake_for_studio(clip: &Clip, rig: &Rig) -> Clip {
    let rate = bake_rate(clip);
    let end = clip_end(clip);
    let step = 1.0 / rate;
    let mut times = Vec::new();
    let mut t = 0.0;
    while t < end - 1e-9 {
        times.push(t);
        t += step;
    }
    times.push(end);

    let mut baked = clip.clone();
    baked.keys.clear();
    baked.curves.clear();
    baked.notes = Some(format!(
        "baked for the Studio bridge at {rate} fps: pose keys and curves sampled into {} keyframes; face tracks stay JSON-only",
        times.len()
    ));
    for (index, time) in times.iter().enumerate() {
        let mut root = rig.pose_tree();
        let mut names = Vec::new();
        root.walk(&mut |node| names.push(node.name.clone()));
        for name in &names {
            if let Some(node) = root.find_mut(name) {
                let rotation = clip.sample_quat(name, *time);
                let position = clip.sample_position(name, *time);
                node.set_pose(anim::quat_to_euler(rotation), position, Easing::LINEAR);
            }
        }
        baked.keys.push(Keyframe { time: *time, name: format!("Bake{index}"), root });
    }
    baked
}

/// The JSON the Studio plugin receives: a clip with animation channels baked
/// into dense keyframes; a clip with nothing to bake (markers or face tracks
/// only) is served as authored.
pub fn studio_clip_json(clip: &Clip, rig: &Rig) -> String {
    if has_animation_channels(clip) {
        bake_for_studio(clip, rig).to_json()
    } else {
        clip.to_json()
    }
}

/// The rig as a skinned GLB with smooth weights, for Blender.
pub fn export_rig_glb(args: &RigGlbArgs) -> Result<String, String> {    let rig = rig_of(&args.rig)?;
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
                       returns Roblox KeyframeSequence JSON, or writes it to `path`. The clip \
                       is also published to the local Studio bridge mailbox, where the \
                       BobersBridge Studio plugin picks it up and plays it on a rig."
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
    fn the_bridge_clip_bakes_curves_and_easing_into_keyframes() {
        let rig = Rig::r6();
        let mut clip = Clip::new();
        clip.rig = Some("R6".into());
        clip.fps = 30.0;
        clip.length = 1.0;
        clip.looped = true;
        clip.key_part(0.0, "Right Arm", [0.0, 0.0, 0.0], None, Easing::LINEAR, Some(rig.pose_tree()));
        clip.key_part(
            1.0,
            "Right Arm",
            [80.0, 0.0, 0.0],
            None,
            Easing { style: EasingStyle::Quad, direction: EasingDirection::In },
            Some(rig.pose_tree()),
        );
        clip.curve_mut("Head", CurveKind::Rotation).key_mut(0.0).value = vec![0.0, 0.0, 0.0, 1.0];
        clip.curve_mut("Head", CurveKind::Rotation).key_mut(0.5).value =
            vec![0.0, 0.0, 0.382_683_43, 0.923_879_5];
        clip.curve_mut("Torso", CurveKind::Position).key_mut(0.0).value = vec![0.0, 0.0, 0.0];
        clip.curve_mut("Torso", CurveKind::Position).key_mut(1.0).value = vec![0.0, 1.0, 0.0];
        clip.face_mut("JawDrop").key_mut(0.0).value = vec![0.0];
        clip.face_mut("JawDrop").key_mut(1.0).value = vec![1.0];
        clip.add_marker(0.5, "footstep", 2.0);

        let baked = bake_for_studio(&clip, &rig);
        assert!(baked.curves.is_empty(), "curves are sampled into the keys");
        assert_eq!(baked.face_tracks.len(), 1, "face tracks cannot be keyed: kept for the plugin");
        assert_eq!(baked.markers.len(), 1);
        assert!(baked.looped);
        assert_eq!(baked.rig.as_deref(), Some("R6"));
        assert_eq!(baked.fps, 30.0);
        assert_eq!(baked.keys.len(), 31, "0..=1 s at 30 fps");
        assert_eq!(baked.keys[0].time, 0.0);
        assert_eq!(baked.keys[30].time, 1.0);
        for key in &baked.keys {
            let mut nodes = 0;
            key.root.walk(&mut |node| {
                nodes += 1;
                assert_eq!(node.easing, Easing::LINEAR, "baked keys interpolate linearly");
            });
            assert_eq!(nodes, 7, "a full R6 tree per key");
        }
        // The dense keys reproduce the source sampling: the eased pose and
        // the curve overrides.
        for t in [0.1, 0.25, 0.5, 0.75, 0.95] {
            let expected = clip.sample_quat("Right Arm", t);
            let got = baked.sample_quat("Right Arm", t);
            assert!(expected.angle_between(got) < 0.02, "arm at {t}: {expected:?} vs {got:?}");
            let expected = clip.sample_quat("Head", t);
            let got = baked.sample_quat("Head", t);
            assert!(expected.angle_between(got) < 0.02, "head at {t}: {expected:?} vs {got:?}");
            let expected = clip.sample_position("Torso", t);
            let got = baked.sample_position("Torso", t);
            for axis in 0..3 {
                assert!(
                    (expected[axis] - got[axis]).abs() < 0.02,
                    "torso at {t}: {expected:?} vs {got:?}"
                );
            }
        }
    }

    #[test]
    fn only_clips_with_animation_channels_are_baked_for_the_bridge() {
        let rig = Rig::r6();
        // A marker-only clip stays as authored: there is nothing to bake.
        let mut markers = Clip::new();
        markers.add_marker(0.5, "event", 1.0);
        assert_eq!(studio_clip_json(&markers, &rig), markers.to_json());
        // A pose clip is baked: dense linear keys at the clip's own fps.
        let mut clip = Clip::new();
        clip.fps = 10.0;
        clip.key_part(0.0, "Head", [0.0, 0.0, 0.0], None, Easing::LINEAR, Some(rig.pose_tree()));
        clip.key_part(0.3, "Head", [30.0, 0.0, 0.0], None, Easing::LINEAR, Some(rig.pose_tree()));
        let text = studio_clip_json(&clip, &rig);
        let parsed = Clip::from_json(&text).expect("the baked JSON still parses");
        assert_eq!(parsed.keys.len(), 4, "0, 0.1, 0.2 and 0.3 s at 10 fps");
        for key in &parsed.keys {
            assert!(key.root.find("Head").is_some(), "every part is keyed at every tick");
        }
        assert!(parsed.notes.unwrap().contains("baked"), "the bake is documented in the notes");
    }

    /// One HTTP/1.1 exchange with the bridge: (status line and headers, body).
    fn http(port: u16, request: &str) -> (String, String) {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the bridge listens");
        stream.write_all(request.as_bytes()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").expect("a full response");
        (head.to_string(), body.to_string())
    }

    #[test]
    fn the_studio_bridge_serves_the_latest_clip_and_the_plugins_ack() {
        let bridge = StudioBridge::start(0).expect("a free port");
        let port = bridge.port();
        assert_ne!(port, 0, "binding port 0 resolves to the real port");

        // Nothing published yet: the plugin sees a null clip, not an error.
        let (head, body) = http(port, "GET /clip HTTP/1.1\r\nHost: bridge\r\n\r\n");
        assert!(head.starts_with("HTTP/1.1 200"), "{head}");
        let value: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(value["seq"], 0);
        assert_eq!(value["publishedAt"], 0);
        assert_eq!(value["clip"], serde_json::Value::Null);

        // The latest publish wins, and the sequence plus publish time tell
        // the plugin it is new.
        let clip = r#"{"name":"Wave","rig":"R6","keyframes":[]}"#;
        assert_eq!(bridge.publish(clip), 1);
        assert_eq!(bridge.publish(clip), 2);
        let (_, body) = http(port, "GET /clip HTTP/1.1\r\nHost: bridge\r\n\r\n");
        let value: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(value["seq"], 2);
        assert!(value["publishedAt"].as_u64().unwrap() > 0, "{body}");
        assert_eq!(value["clip"]["name"], "Wave");
        assert_eq!(bridge.latest(), (2, Some(clip.to_string())));

        // The plugin's report round-trips through POST /ack and GET /ack.
        let ack = r#"{"seq":2,"status":"played","rig":"R6"}"#;
        let request = format!(
            "POST /ack HTTP/1.1\r\nHost: bridge\r\nContent-Length: {}\r\n\r\n{ack}",
            ack.len()
        );
        let (_, body) = http(port, &request);
        assert_eq!(body, "{\"ok\":true}");
        assert_eq!(bridge.ack().as_deref(), Some(ack));
        let (_, body) = http(port, "GET /ack HTTP/1.1\r\nHost: bridge\r\n\r\n");
        assert_eq!(body, format!("{{\"ack\":{ack}}}"));

        // /health proves the bridge is up and counting requests.
        let (_, health) = http(port, "GET /health HTTP/1.1\r\nHost: bridge\r\n\r\n");
        assert!(health.contains("\"ok\":true"), "{health}");
        assert!(health.contains("\"hasClip\":true"), "{health}");
        // Five requests so far: this health call is the fifth.
        assert!(health.contains("\"requests\":5"), "{health}");

        // Anything else is a clear 404, not a hang.
        let (head, _) = http(port, "GET /nope HTTP/1.1\r\nHost: bridge\r\n\r\n");
        assert!(head.starts_with("HTTP/1.1 404"), "{head}");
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
