//! The MCP server as an agent sees it: spawned as a process, spoken to over
//! stdio with newline-delimited JSON-RPC (initialize, tools/list, tools/call).

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{json, Value};

struct Session {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl Session {
    fn start() -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_bobers-mcp"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("the MCP server binary starts");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self { child, stdin, stdout, next_id: 1 }
    }

    fn send(&mut self, message: Value) {
        writeln!(self.stdin, "{message}").unwrap();
        self.stdin.flush().unwrap();
    }

    /// Send a request and read until its response arrives.
    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        loop {
            let mut line = String::new();
            let read = self.stdout.read_line(&mut line).unwrap();
            assert!(read > 0, "the server closed before answering {method}");
            let value: Value = serde_json::from_str(&line).expect("every line is JSON");
            if value.get("id") == Some(&json!(id)) {
                assert!(value.get("error").is_none(), "{method}: {value}");
                return value["result"].clone();
            }
        }
    }

    fn call(&mut self, tool: &str, arguments: Value) -> Value {
        let result = self.request("tools/call", json!({"name": tool, "arguments": arguments}));
        assert_ne!(result["isError"], json!(true), "{tool}: {result}");
        result
    }

    fn finish(mut self) {
        drop(self.stdin);
        let status = self.child.wait().unwrap();
        assert!(status.success(), "the server exits cleanly on EOF: {status}");
    }
}

#[test]
fn the_mcp_server_answers_the_discover_probe() {
    // OpenCode probes a server for the 2026-07-28 revision before connecting:
    // a `server/discover` request carrying the protocol version and the
    // client's capabilities in `_meta`, then requests without `initialize`.
    let meta = json!({
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
    });
    let mut session = Session::start();
    let discovered = session.request("server/discover", json!({"_meta": meta}));
    let versions: Vec<&str> = discovered["supportedVersions"]
        .as_array()
        .expect("the discover result lists versions")
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(versions.contains(&"2026-07-28"), "{versions:?}");
    assert!(discovered["capabilities"]["tools"].is_object());
    // No initialize handshake on this revision: the next request carries the
    // metadata and is served directly.
    let tools = session.request("tools/list", json!({"_meta": meta}));
    assert_eq!(tools["tools"].as_array().unwrap().len(), 3);
    session.finish();
}

#[test]
fn the_mcp_server_speaks_the_protocol() {
    let mut session = Session::start();

    let initialized = session.request(
        "initialize",
        json!({
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "bobeRS test", "version": "0"},
        }),
    );
    assert_eq!(initialized["serverInfo"]["name"], "bobeRS");
    assert!(initialized["protocolVersion"].as_str().is_some_and(|v| !v.is_empty()));
    assert!(initialized["capabilities"]["tools"].is_object());
    session.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));

    let tools = session.request("tools/list", json!({}));
    let names: Vec<&str> = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["name"].as_str().unwrap())
        .collect();
    for expected in ["rig_info", "pose_clip", "write_rig_glb"] {
        assert!(names.contains(&expected), "{expected} missing from {names:?}");
    }
    // Every tool carries a description and an input schema.
    for tool in tools["tools"].as_array().unwrap() {
        assert!(tool["description"].as_str().is_some_and(|d| !d.is_empty()), "{tool}");
        assert_eq!(tool["inputSchema"]["type"], "object", "{tool}");
    }

    let info = session.call("rig_info", json!({"rig": "r6"}));
    let text = info["content"][0]["text"].as_str().unwrap();
    let value: Value = serde_json::from_str(text).unwrap();
    assert_eq!(value["rig"], "R6");
    assert!(value["joints"].as_array().unwrap().iter().any(|j| j["name"] == "RootJoint"));

    let clip = session.call(
        "pose_clip",
        json!({
            "rig": "r6",
            "length": 1.0,
            "poses": [
                {"t": 0.0, "joint": "Right Shoulder", "euler": [0.0, 0.0, 0.0]},
                {"t": 0.5, "joint": "Right Shoulder", "euler": [-90.0, 0.0, 0.0], "style": "Sine", "dir": "InOut"},
            ],
            "markers": [{"t": 0.5, "name": "wave", "value": 1.0}],
        }),
    );
    let text = clip["content"][0]["text"].as_str().unwrap();
    let value: Value = serde_json::from_str(text).unwrap();
    assert_eq!(value["name"], "Clip");
    assert_eq!(value["lengthSeconds"], 1.0);
    assert_eq!(value["keyframes"].as_array().unwrap().len(), 2);
    assert_eq!(value["markers"][0]["name"], "wave");
    let poses = value["keyframes"][1]["poses"][0]["children"][0]["children"].as_array().unwrap();
    assert!(poses.iter().any(|p| p["name"] == "Right Arm"), "{poses:?}");

    let dir = std::env::temp_dir().join(format!("bobe-rs-mcp-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let glb_path = dir.join("rig.glb");
    let written = session.call(
        "write_rig_glb",
        json!({"rig": "r6", "path": glb_path.to_string_lossy()}),
    );
    let message = written["content"][0]["text"].as_str().unwrap();
    assert!(message.contains("6 parts"), "{message}");
    let bytes = std::fs::read(&glb_path).unwrap();
    assert_eq!(&bytes[0..4], b"glTF");
    std::fs::remove_dir_all(&dir).unwrap();

    session.finish();
}
