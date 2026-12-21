//! `bobers-mcp`: the bobeRS MCP server over stdio.
//!
//! Tools: `rig_info`, `pose_clip` (KeyframeSequence JSON, optionally to a
//! file) and `write_rig_glb` (the skinned rig GLB). See `bobe_rs::mcp`.

use std::process::ExitCode;

#[tokio::main(flavor = "current_thread")]
async fn main() -> ExitCode {
    match bobe_rs::mcp::serve_stdio().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
