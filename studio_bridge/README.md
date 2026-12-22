# Studio bridge

The Studio bridge lets `bobers-mcp` drive Roblox Studio: a clip built by
`pose_clip` is picked up by a Studio plugin, rebuilt as a `KeyframeSequence` /
`Animation`, and played on an R6/R15 rig - no copy-paste. `CurveAnimation`
curves and pose easing play too (the mailbox serves a baked copy of the clip),
face tracks are driven through `FaceControls`, and the plugin poses the rig in
edit mode so a builder sees the clip without pressing Play.

## Design

Two halves with HTTP between them:

- **`bobers-mcp`** (Rust, `src/mcp.rs`) serves a tiny HTTP mailbox on
  `127.0.0.1:7878` (`BOBERS_BRIDGE_PORT` overrides the port; the port is
  skipped with a note on stderr if it is taken):
  - `GET /clip` -> `{"seq": n, "publishedAt": <unix ms>, "clip": <baked KeyframeSequence JSON or null>}`
  - `GET /health` -> `{"ok": true, "bridge": "bobeRS", "seq": n, "hasClip": bool, ...}`
  - `POST /ack` and `GET /ack` -> the plugin's last report
  Every `pose_clip` call publishes the clip it built (whether it returns the
  JSON or writes it to `path`) with a new sequence number and publish time.
- **`BobersBridge.lua`** (Studio plugin):
  - polls `/clip` every 0.5 s,
  - builds a `KeyframeSequence` from it: the `Keyframe`/`Pose` tree with
    `Weight`, `CFrame`, `Loop` and `Priority` (markers best effort),
  - registers it with `KeyframeSequenceProvider:RegisterKeyframeSequence`,
  - loads an `Animation` on the selected rig's `Animator` and plays it,
  - drives a `FaceControls` instance from the clip's face tracks (see below),
  - poses the rig itself in edit mode (see below),
  - writes status under `ServerStorage.BobersBridge` and POSTs an ack.

Why this design:

- HTTP is the only channel from a plugin to the outside world that works in
  this Studio: the Rust side is std's `TcpListener` (no new dependency) and
  the plugin uses `HttpService`.
- A **file mailbox** was rejected: Studio's plugin sandbox has no file API in
  this Studio version (verified - `readfile` and `writefile` are `nil` in a
  plugin).
- **Agent-pasted `execute_luau`** was rejected as the bridge itself: it works,
  but it needs an agent in the loop for every clip instead of a self-contained
  bridge.
- Gotcha: Studio blocks requests to literal private IPs
  (`http://127.0.0.1:7878` -> "Request to private/reserved IP addresses is not
  allowed") but allows `http://localhost:7878`, so the plugin polls
  `localhost` while the server binds `127.0.0.1`.

## Baking: curves and easing become keyframes

A `KeyframeSequence` can only carry `Pose` keyframes: there is no place for
`CurveAnimation` curves, and `Enum.PoseEasingStyle` does not have every
`EasingStyle` name. So the mailbox does not serve the authored clip: `pose_clip`
publishes a **baked copy** built by `bake_for_studio` (`src/mcp.rs`):

- every part is sampled at the clip's own fps (clamped to 1..120, 30 when
  missing or invalid) through the same interpolation the clip sampler uses -
  pose keys with their Roblox easing, rotation/position curve overrides on
  top, clamping before the first and after the last key,
- each sample is a full pose tree with `Linear` easing, so a 1 s clip becomes
  31 keyframes at 30 fps; the KeyframeSequence then plays exactly what
  `sample_quat`/`sample_position` say (Back/Elastic/Bounce overshoot included),
- the curves are dropped from the baked copy (they are in the keys now),
  markers and face tracks stay,
- baking is capped at 120 s (a stray marker far in the future cannot turn into
  minutes of dense keyframes).

The JSON returned by `pose_clip` (or written to its `path`) is untouched: it
is still the authored clip with curves and face tracks, and it still round
trips. Only the mailbox copy is baked. A clip with no animation channels
(markers or face tracks only) is served as authored.

## Face tracks: FaceControls driving

Roblox animations cannot key face controls: a `KeyframeSequence` has no face
data, so a face track can never play through the Animator. The documented
channel for facial expressions is the `FaceControls` instance - "a
FaceControls object that is a child of a head MeshPart can change the facial
expressions of the head ... editing the properties ... deforms the MeshPart's
geometry" (Roblox's FaceControls docs). The plugin therefore:

- creates a `FaceControls` under the rig's `Head` (or reuses one) when a clip
  has face tracks, and sets every tracked control from the sampled track
  (linear between keys, clamped to 0..1) at 30 Hz while the clip plays,
- restores the original values (and destroys the instance if it created it)
  on Stop or when another clip plays.

An R6/R15 **blocky head is not an animatable head**: it has no facial rig, so
the values are set and inspectable (`Head.bobeRS_FaceControls.JawDrop`) but
nothing visibly moves. That is the honest fallback, not a bug - a dynamic head
(MeshPart with a facial rig) deforms from the same values.

## Edit-mode preview

Studio's `Animator` does not evaluate `AnimationTrack`s in edit mode (weight
0, time frozen), and `Motor6D.Transform` is not applied in edit mode either -
but changing `Motor6D.C0` does move the parts (all verified live). So while a
clip is loaded, the plugin also runs its own preview loop:

- every Motor6D of the rig gets `C0 = restC0 * sampledPose(t)` at 30 Hz, where
  `sampledPose` is the same sampler over the clip's keyframes (the baked copy
  makes it exact),
- the clock loops (looped clips) or clamps (others),
- during Run/Play the loop gives the rest pose back, because the Animator takes
  over there; it resumes when the playtest stops,
- Stop restores every `C0` and clears the markers it set. Each posed motor
  carries a `bobeRS_PreviewC0` attribute with its rest `C0`, so a plugin reload
  (or a Studio restart) restores the rig on the next load instead of leaving it
  deformed.

The Animator track is still loaded and playing, so Run/Play shows the clip
immediately, faces included.

## Install

1. `cargo build --bin bobers-mcp`
2. Copy `BobersBridge.lua` into `%LOCALAPPDATA%\Roblox\Plugins` (create the
   folder), then restart Studio. (With "Reload local plugins on change" on,
   restarting is not needed.)
3. In the place, allow HTTP requests: run
   `game:GetService("HttpService").HttpEnabled = true` in the command bar, or
   File -> Experience Settings -> Security -> Allow HTTP Requests.
4. Start `bobers-mcp` from your MCP client (or use the demo sender below).
5. Call `pose_clip` - the plugin plays the clip on the selected rig (or the
   first R6/R15 rig in Workspace) and previews it in edit mode.

The plugin's toolbar (bobeRS) has three buttons: **Auto play** (toggle the
polling), **Play latest** (play the latest clip even if it was already played)
and **Stop** (stop the track, the face driver and the preview).

## Demo without an MCP client

```powershell
cargo build --bin bobers-mcp

# In Studio: HTTP requests on, plugin installed, an R6 rig in Workspace
# (studio_bridge\demo_rig.luau builds the one used in the live check).

powershell -ExecutionPolicy Bypass -File studio_bridge\send_clip.ps1 -HoldSeconds 120
```

`send_clip.ps1` speaks the MCP protocol over stdio to a fresh `bobers-mcp`
(initialize, `tools/call pose_clip`) and holds the server open so the plugin
can poll the clip. `-Clip '<json>'` sends a different clip. (Pass the clip
through PowerShell's `&` call operator rather than `powershell -File` when it
contains quotes: the Windows command line would strip them.)

## Live check (verified on this machine)

Earlier check, pose-only clip: Studio with a Baseplate place and an R6 rig from
`demo_rig.luau` (`Workspace.bobeRS_R6_Rig`, `Humanoid.RigType = R6`, six
`Motor6D`s); clip `BobersWave` (Right Shoulder 0 -> -90 -> 0 deg, Sine/InOut,
looped, priority Action); the registered `Animation` posed the rig in Run mode
(`Right Shoulder.Transform` at t=0.35 was `CFrame.Angles(-90deg, 0, 0)`).

Curves, face tracks and the edit-mode preview, checked with a clip that has
all of them (`BobersCurveCheck`: Right Shoulder 0 -> -90 deg with Sine/InOut,
a Head rotation curve 0 -> 90 deg about Z and a Head position curve
0 -> (0, 0.5, 0), `JawDrop` and `LeftEyeClosed` face tracks 0 -> 1, a marker at
0.5 s, looped, 1 s):

- The mailbox served the baked copy:
  `"notes":"baked for the Studio bridge at 30 fps: pose keys and curves sampled into 31 keyframes; face tracks stay JSON-only"`.
- The plugin's ack over HTTP:
  `{"ack":{"status":"played","rig":"R6","seq":1,"detail":"7e84954f2483a568fd455258bf0d9a26"}}`.
- Read back from `ServerStorage.BobersBridge.BobersCurveCheck`
  (`KeyframeSequence`): 31 keyframes, 0.000..1.000 s. Per keyframe
  (`Pose.CFrame`):
  - `t=0`: Head `0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1` (identity).
  - `t=0.5`: Head `0, 0.25, 0, 0.923879564, -0.382683426, -0, 0.382683426, 0.923879564, -0, 0, 0, 1`
    (45 deg about Z, lifted 0.25 studs: both Head curves sampled),
    Right Arm `0, 0, 0, 1, 0, -0, 0, 0.707106709, 0.707106829, 0, -0.707106829, 0.707106709`
    (-45 deg about X: the Sine/InOut pose at half time).
  - `t=1`: Head `0, 0.5, 0, 0.707106769, -0.707106769, -0, 0.707106769, 0.707106769, -0, 0, 0, 1`
    (90 deg), Right Arm `0, 0, 0, 1, 0, -0, 0, -1.19209275e-07, 1, 0, -1, -1.19209275e-07`
    (-90 deg).
- Edit-mode preview (no Play pressed; `RunMode=false`, `Previewing=true`,
  `PreviewMotors=6`): Right Shoulder `C0` went from
  `1, 0.5, 0, 0, -0.935927033, 0.352194428, 0, 0.352194428, 0.935927033, -1, 0, 0`
  to `1, 0.5, 0, 0, -0.103307113, 0.994649529, 0, 0.994649529, 0.103307113, -1, 0, 0`
  0.45 s later, the Neck's `C0` likewise, and `Right Arm.Position` moved from
  `1.644, 3.792, 0` to `1.549, 3.054, 0`.
- `Head.bobeRS_FaceControls` (created, 2 tracks): `JawDrop` and
  `LeftEyeClosed` went from 0.6826 to 0.1652 in the same 0.45 s - the face
  tracks are driving (no visible change on the blocky head, as documented).
- The viewport screenshot of the same moment shows the rig with the right arm
  raised and the head tilted, in edit mode.

## Limits

- Face tracks cannot be keyed in a `KeyframeSequence`; they are driven through
  `FaceControls` and only visibly move a dynamic head. A blocky R6/R15 head
  has no facial rig: the values are set, nothing moves.
- Markers are best effort (`KeyframeMarker` is not scriptable in every Studio
  version).
- Easing is exact through the mailbox (baked). A hand-fed clip JSON that never
  went through `bobers-mcp` still only carries easing names that exist in
  `Enum.PoseEasingStyle`, and the preview samples its pose keys linearly.
- `partScale` is not applied in Studio: the rig's own scale is used.
- One rig at a time: the selected one, else the first R6/R15 rig in Workspace.
- Studio's `Animator` does not evaluate `AnimationTrack`s in edit mode
  (verified: weight 0, frozen time): the plugin's preview is what moves the rig
  there, and it steps aside during Run/Play.
- The preview writes `Motor6D.C0` while it runs; Stop restores it, and the
  `bobeRS_PreviewC0` attributes restore it after a reload. A Studio crash
  mid-preview leaves the attributes to the next load (and the place is
  undoable in Studio).
- The mailbox is plain HTTP on localhost, with no auth or TLS: any local
  process can read or post to it while `bobers-mcp` runs.
- Polling adds up to 0.5 s of latency.
- The plugin is installed as a file in the Plugins folder: the Studio plugin
  authoring API (`PluginService:CreatePluginAsync`) needs a published place and
  the `studio.plugin:apis` MCP permission, which an unpublished local place does
  not have.
