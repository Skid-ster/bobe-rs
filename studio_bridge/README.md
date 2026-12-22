# Studio bridge

The Studio bridge lets `bobers-mcp` drive Roblox Studio: a clip built by
`pose_clip` is picked up by a Studio plugin, rebuilt as a `KeyframeSequence` /
`Animation`, and played on an R6/R15 rig - no copy-paste.

## Design

Two halves with HTTP between them:

- **`bobers-mcp`** (Rust, `src/mcp.rs`) serves a tiny HTTP mailbox on
  `127.0.0.1:7878` (`BOBERS_BRIDGE_PORT` overrides the port; the port is
  skipped with a note on stderr if it is taken):
  - `GET /clip` -> `{"seq": n, "publishedAt": <unix ms>, "clip": <KeyframeSequence JSON or null>}`
  - `GET /health` -> `{"ok": true, "bridge": "bobeRS", "seq": n, "hasClip": bool, ...}`
  - `POST /ack` and `GET /ack` -> the plugin's last report
  Every `pose_clip` call publishes the clip it built (whether it returns the
  JSON or writes it to `path`) with a new sequence number and publish time.
- **`BobersBridge.lua`** (Studio plugin):
  - polls `/clip` every 0.5 s,
  - builds a `KeyframeSequence`: the `Keyframe`/`Pose` tree with `Weight`,
    `CFrame`, easing where the enum names exist, `Loop` and `Priority`
    (markers best effort),
  - registers it with `KeyframeSequenceProvider:RegisterKeyframeSequence`,
  - loads an `Animation` on the selected rig's `Animator` and plays it,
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
   first R6/R15 rig in Workspace).

The plugin's toolbar (bobeRS) has three buttons: **Auto play** (toggle the
polling), **Play latest** (play the latest clip even if it was already played)
and **Stop**. The plugin setting `bridgeUrl` overrides the mailbox URL.

## Demo without an MCP client

```powershell
cargo build --bin bobers-mcp

# In Studio: HTTP requests on, plugin installed, an R6 rig in Workspace
# (studio_bridge\demo_rig.luau builds the one used in the live check).

powershell -ExecutionPolicy Bypass -File studio_bridge\send_clip.ps1 -HoldSeconds 120
```

`send_clip.ps1` speaks the MCP protocol over stdio to a fresh `bobers-mcp`
(initialize, `tools/call pose_clip`) and holds the server open so the plugin
can poll the clip. `-Clip '<json>'` sends a different clip.

## Live check (verified on this machine)

- Studio 0.751 with a Baseplate place, an R6 rig from `demo_rig.luau`
  (`Workspace.bobeRS_R6_Rig`, `Humanoid.RigType = R6`, six `Motor6D`s).
- Clip `BobersWave`: Right Shoulder 0 deg at t=0, -90 deg at t=0.35, 0 deg at
  t=0.7 (`Sine`/`InOut`), `looped` true, priority `Action`.
- Read back from Studio's `ServerStorage.BobersBridge.BobersWave`
  (`KeyframeSequence`), pose names and the Right Arm pose per keyframe:

  ```
  t=0.00 names=Head,HumanoidRootPart,Left Arm,Left Leg,Right Arm,Right Leg,Torso rightArm=0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, -1
  t=0.35 names=Head,HumanoidRootPart,Left Arm,Left Leg,Right Arm,Right Leg,Torso rightArm=0, 0, 0, 1, 0, 0, 0, 6.12323426e-17, -1, 0, -1, -6.12323426e-17
  t=0.70 names=Head,HumanoidRootPart,Left Arm,Left Leg,Right Arm,Right Leg,Torso rightArm=0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, -1
  ```

- `Animation.AnimationId = d21006f0dc64f4c42507cde2c84ac140` (the id
  `RegisterKeyframeSequence` returned), and the plugin's ack came back over
  HTTP: `{"ack":{"status":"played","rig":"R6","seq":1,"detail":"d21006f0dc64f4c42507cde2c84ac140"}}`.
- Playback: in Run mode the track has weight 1 and, frozen at t=0.35,
  `Right Shoulder.Transform = 0, 0, 0, 1, -0, 0, 0, -1.1920929e-07, 1.00000012, -0, -1.00000012, -1.1920929e-07`,
  i.e. `CFrame.Angles(-90deg, 0, 0)`; the viewport screenshot shows the raised
  right arm.

## Limits

- Only pose keyframes play: `CurveAnimation` curves and face tracks have no
  `KeyframeSequence` representation, so they stay in the JSON.
- Markers are best effort (`KeyframeMarker` is not scriptable in every Studio
  version).
- Easing is carried only where the name exists in `Enum.PoseEasingStyle`
  (Sine/Quad/... map; Back/Circular have no pose equivalent) and
  `Enum.PoseEasingDirection` (In/Out/InOut map directly).
- `partScale` is not applied in Studio: the rig's own scale is used.
- One rig at a time: the selected one, else the first R6/R15 rig in Workspace.
- Studio's `Animator` does not evaluate `AnimationTrack`s in edit mode
  (verified: weight 0, frozen time), so the track is loaded and playing but
  the rig only visibly moves in Run/Play mode.
- The mailbox is plain HTTP on localhost, with no auth or TLS: any local
  process can read or post to it while `bobers-mcp` runs.
- Polling adds up to 0.5 s of latency.
- The plugin is installed as a file in the Plugins folder: the Studio plugin
  authoring API (`PluginService:CreatePluginAsync`) needs a published place and
  the `studio.plugin:apis` MCP permission, which an unpublished local place does
  not have.
