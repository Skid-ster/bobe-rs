//! Parity harness against the real Bob engine, and its local self-proof.
//!
//! bobeRS reimplements Bob (<https://github.com/bndrwe/bob>), a 64-bit Linux
//! program, so a real cross-engine run needs a Linux runtime (WSL, Docker or
//! CI). `parity_against_the_real_bob_engine` is ignored by default: with
//! `BOB_PARITY_BOB` set to a command that runs Bob (for example
//! `wsl.exe -e bob`) it runs the same `.pipe` files through both engines with
//! the same flags and diffs what they write; without it the test prints a
//! skip message and returns. `parity/README.md` has the setup.
//!
//! What is compared, per script (expected = Bob, actual = bobeRS):
//! - the JSON line: part names and every field Bob prints (`faces`,
//!   `watertight`, `components`, `genus`, `volume`, `bbox_min`/`max`,
//!   `verts`, `tris`, `surface_area`, `material`, `boundary_edges`,
//!   `non_manifold_edges`, `open_at`), plus `lights`, `warnings`, `log`,
//!   `written` file names and whether a render happened. Numbers use a
//!   relative/absolute tolerance; counts and flags must match exactly.
//! - the OBJ: welded vertex positions (tolerance), bounding box, total
//!   surface area, object names, and the edge topology (boundary edges,
//!   non-manifold edges, inconsistently wound edges).
//! - the GLB: the node hierarchy as paths from the scene roots, mesh names,
//!   primitive counts and POSITION bounds, and the materials. Light/camera
//!   nodes are reported separately as a warning (bobeRS's GLB does not
//!   export them yet).
//! - the rendered PNG: PSNR against the other engine's image.
//!
//! A difference is a `Fail` unless it is a `Warn` (or downgraded through
//! `BOB_PARITY_IGNORE`); the run fails if any `Fail` remains.
//!
//! The diffing logic is proven locally without Bob: checked-in snapshots of
//! bobeRS's own outputs (`parity/snapshots/`) compare clean to themselves,
//! and each one is mutated one field at a time - a moved vertex, a dropped or
//! flipped face, a renamed GLB node, a moved POSITION bound, a changed
//! material, a changed JSON volume, a missing part, PNG noise - and every
//! mutation must be caught.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

// ---------------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------------

/// How close two outputs must be to count as the same. Every field can be
/// overridden from the environment (see `from_env`).
#[derive(Clone, Debug)]
struct Limits {
    /// Absolute distance (metres) for matching vertices, bounds and GLB
    /// POSITION minima/maxima.
    vertex_tol: f64,
    /// Relative difference allowed in a mesh's total surface area.
    area_rel: f64,
    /// Relative and absolute difference allowed in JSON numbers.
    json_rel: f64,
    json_abs: f64,
    /// Absolute difference allowed in GLB material factors.
    glb_tol: f64,
    /// Rendered images must reach this PSNR (dB) to count as the same.
    min_psnr: f64,
    /// Every `Warn` difference becomes a failure.
    strict: bool,
    /// Difference areas downgraded to warnings (`BOB_PARITY_IGNORE`).
    ignore: Vec<String>,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            vertex_tol: 1e-3,
            area_rel: 1e-2,
            json_rel: 1e-3,
            json_abs: 1e-4,
            glb_tol: 1e-3,
            min_psnr: 15.0,
            strict: false,
            ignore: Vec::new(),
        }
    }
}

impl Limits {
    fn from_env() -> Self {
        let mut limits = Self::default();
        let number = |name: &str, slot: &mut f64| {
            if let Some(value) = std::env::var_os(name)
                && let Some(parsed) = value.to_str().and_then(|text| text.parse().ok())
            {
                *slot = parsed;
            }
        };
        number("BOB_PARITY_VERTEX_TOL", &mut limits.vertex_tol);
        number("BOB_PARITY_AREA_TOL", &mut limits.area_rel);
        number("BOB_PARITY_JSON_TOL", &mut limits.json_rel);
        number("BOB_PARITY_JSON_ABS", &mut limits.json_abs);
        number("BOB_PARITY_GLB_TOL", &mut limits.glb_tol);
        number("BOB_PARITY_MIN_PSNR", &mut limits.min_psnr);
        if let Some(flag) = std::env::var_os("BOB_PARITY_STRICT") {
            limits.strict = flag != "0";
        }
        if let Some(list) = std::env::var_os("BOB_PARITY_IGNORE") {
            limits.ignore = list
                .to_string_lossy()
                .split(',')
                .map(|entry| entry.trim().to_string())
                .filter(|entry| !entry.is_empty())
                .collect();
        }
        limits
    }
}

// ---------------------------------------------------------------------------
// Differences
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Severity {
    Fail,
    Warn,
}

#[derive(Debug)]
struct Difference {
    area: String,
    severity: Severity,
    message: String,
}

#[derive(Default, Debug)]
struct Report {
    differences: Vec<Difference>,
}

impl Report {
    fn push(&mut self, area: &str, severity: Severity, message: impl Into<String>) {
        self.differences
            .push(Difference { area: area.to_string(), severity, message: message.into() });
    }

    fn fail(&mut self, area: &str, message: impl Into<String>) {
        self.push(area, Severity::Fail, message);
    }

    fn warn(&mut self, area: &str, message: impl Into<String>) {
        self.push(area, Severity::Warn, message);
    }

    fn has_failures(&self) -> bool {
        self.differences.iter().any(|difference| difference.severity == Severity::Fail)
    }

    fn failures(&self) -> usize {
        self.differences.iter().filter(|difference| difference.severity == Severity::Fail).count()
    }

    /// Apply the run's limits: `BOB_PARITY_IGNORE` areas become warnings,
    /// and strict mode turns every warning into a failure.
    fn apply(&mut self, limits: &Limits) {
        for difference in &mut self.differences {
            let ignored = limits.ignore.iter().any(|prefix| {
                difference.area == *prefix
                    || difference.area.starts_with(format!("{prefix}.").as_str())
            });
            if ignored {
                difference.severity = Severity::Warn;
            }
            if limits.strict && difference.severity == Severity::Warn {
                difference.severity = Severity::Fail;
            }
        }
    }

    fn summary(&self) -> String {
        if self.differences.is_empty() {
            return "parity: no differences".to_string();
        }
        let mut out = format!(
            "parity: {} difference(s), {} failure(s)",
            self.differences.len(),
            self.failures()
        );
        for difference in &self.differences {
            let label = match difference.severity {
                Severity::Fail => "FAIL",
                Severity::Warn => "warn",
            };
            out.push_str(&format!(
                "\n  [{label}] {}: {}",
                difference.area, difference.message
            ));
        }
        out
    }
}

impl std::fmt::Display for Report {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.summary())
    }
}

// ---------------------------------------------------------------------------
// Number helpers
// ---------------------------------------------------------------------------

/// `|a - b|` within `abs + rel * max(|a|, |b|)`.
fn close(a: f64, b: f64, rel: f64, abs: f64) -> bool {
    (a - b).abs() <= abs + rel * a.abs().max(b.abs())
}

fn json_number(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// JSON comparison
// ---------------------------------------------------------------------------

/// Fields bobeRS adds to the JSON that Bob does not print (documented in the
/// README); they are ignored when comparing against Bob.
const TOP_LEVEL_BOBERS_ONLY: &[&str] = &["script", "set", "units"];
const PART_BOBERS_ONLY: &[&str] = &["surface"];

fn error_of(value: &Value) -> String {
    value["error"].as_str().unwrap_or("").trim().to_string()
}

fn compare_json(expected: &str, actual: &str, limits: &Limits, report: &mut Report) {
    let expected: Value = match serde_json::from_str(expected) {
        Ok(value) => value,
        Err(error) => {
            report.fail("json", format!("expected JSON does not parse: {error}"));
            return;
        }
    };
    let actual: Value = match serde_json::from_str(actual) {
        Ok(value) => value,
        Err(error) => {
            report.fail("json", format!("actual JSON does not parse: {error}"));
            return;
        }
    };

    let ok = |value: &Value| value["ok"].as_bool().unwrap_or(false);
    if ok(&expected) != ok(&actual) {
        report.fail(
            "json.ok",
            format!(
                "ok differs: expected {} (error {:?}) vs actual {} (error {:?})",
                ok(&expected),
                error_of(&expected),
                ok(&actual),
                error_of(&actual)
            ),
        );
        return;
    }
    if !ok(&expected) {
        let (expected_error, actual_error) = (error_of(&expected), error_of(&actual));
        if expected_error.is_empty() || actual_error.is_empty() {
            report.fail(
                "json.error",
                format!(
                    "both runs failed but one says nothing: expected {expected_error:?}, actual {actual_error:?}"
                ),
            );
        } else if expected_error != actual_error {
            report.warn(
                "json.error",
                format!(
                    "both runs failed but the messages differ: expected {expected_error:?}, actual {actual_error:?}"
                ),
            );
        }
        return;
    }

    let empty = serde_json::Map::new();
    let expected_parts = expected["parts"].as_object().unwrap_or(&empty);
    let actual_parts = actual["parts"].as_object().unwrap_or(&empty);
    for (name, expected_part) in expected_parts {
        match actual_parts.get(name) {
            Some(actual_part) => compare_part(name, expected_part, actual_part, limits, report),
            None => report.fail("json.parts", format!("part {name:?} is missing from the actual output")),
        }
    }
    for name in actual_parts.keys() {
        if !expected_parts.contains_key(name) {
            report.fail("json.parts", format!("part {name:?} is only in the actual output"));
        }
    }

    let expected_lights = expected.get("lights").and_then(json_number).unwrap_or(0.0);
    let actual_lights = actual.get("lights").and_then(json_number).unwrap_or(0.0);
    if expected_lights != actual_lights {
        report.fail(
            "json.lights",
            format!("light count: expected {expected_lights} vs actual {actual_lights}"),
        );
    }

    compare_string_lists(expected.get("warnings"), actual.get("warnings"), "json.warnings", false, report);
    compare_string_lists(expected.get("log"), actual.get("log"), "json.log", true, report);

    let expected_written = basenames(expected.get("written"));
    let actual_written = basenames(actual.get("written"));
    if expected_written != actual_written {
        report.fail(
            "json.written",
            format!("written files: expected {expected_written:?} vs actual {actual_written:?}"),
        );
    }

    if expected.get("render").is_some() != actual.get("render").is_some() {
        report.fail(
            "json.render",
            format!(
                "render summary: expected {:?} vs actual {:?}",
                expected.get("render"),
                actual.get("render")
            ),
        );
    }

    // A field Bob prints that this comparison does not know about: say so
    // rather than passing silently.
    const HANDLED: &[&str] = &[
        "ok", "elapsed_ms", "eval_ms", "parts", "lights", "warnings", "log", "written", "render",
    ];
    for key in expected.as_object().map(|object| object.keys()).into_iter().flatten() {
        if !HANDLED.contains(&key.as_str()) && !TOP_LEVEL_BOBERS_ONLY.contains(&key.as_str()) {
            report.warn(
                "json",
                format!("unhandled top-level JSON field {key:?} (expected {})", expected[key.as_str()]),
            );
        }
    }
}

fn compare_part(name: &str, expected: &Value, actual: &Value, limits: &Limits, report: &mut Report) {
    let empty = serde_json::Map::new();
    let expected = expected.as_object().unwrap_or(&empty);
    let actual = actual.as_object().unwrap_or(&empty);
    for (key, expected_value) in expected {
        if PART_BOBERS_ONLY.contains(&key.as_str()) {
            continue;
        }
        let Some(actual_value) = actual.get(key) else {
            report.fail(
                "json.parts",
                format!("part {name:?}: field {key:?} is missing from the actual output (expected {expected_value})"),
            );
            continue;
        };
        match key.as_str() {
            // Bob's `faces` counts polygons; bobeRS's counts triangles. That
            // is a known semantic difference, so it is a warning; the
            // triangle count is compared exactly through `tris`.
            "faces" => {
                if expected_value != actual_value {
                    report.warn(
                        "json.faces",
                        format!(
                            "part {name:?}: faces: expected {expected_value} (Bob counts polygons) vs actual {actual_value} (bobeRS counts triangles); the triangle count is compared through `tris`"
                        ),
                    );
                }
            }
            "volume" | "surface_area" => compare_close(
                name, key, expected_value, actual_value, limits.json_rel, limits.json_abs, report,
            ),
            "bbox_min" | "bbox_max" | "open_at" => compare_vector(
                name, key, expected_value, actual_value, limits.json_rel, limits.json_abs, report,
            ),
            _ => compare_exact(name, key, expected_value, actual_value, report),
        }
    }
    for key in actual.keys() {
        if !expected.contains_key(key) && !PART_BOBERS_ONLY.contains(&key.as_str()) {
            report.warn(
                "json.parts",
                format!("part {name:?}: field {key:?} is only in the actual output ({})", actual[key]),
            );
        }
    }
}

fn compare_exact(name: &str, key: &str, expected: &Value, actual: &Value, report: &mut Report) {
    let same = match (expected, actual) {
        (Value::Number(a), Value::Number(b)) => match (a.as_f64(), b.as_f64()) {
            (Some(a), Some(b)) => a == b,
            _ => a == b,
        },
        _ => expected == actual,
    };
    if !same {
        report.fail("json.parts", format!("part {name:?}: {key}: expected {expected} vs actual {actual}"));
    }
}

fn compare_close(
    name: &str,
    key: &str,
    expected: &Value,
    actual: &Value,
    rel: f64,
    abs: f64,
    report: &mut Report,
) {
    match (json_number(expected), json_number(actual)) {
        (Some(a), Some(b)) if close(a, b, rel, abs) => {}
        (Some(a), Some(b)) => report.fail(
            "json.parts",
            format!("part {name:?}: {key}: expected {a} vs actual {b} (tolerance {rel} rel, {abs} abs)"),
        ),
        _ => compare_exact(name, key, expected, actual, report),
    }
}

fn compare_vector(
    name: &str,
    key: &str,
    expected: &Value,
    actual: &Value,
    rel: f64,
    abs: f64,
    report: &mut Report,
) {
    let (Some(expected), Some(actual)) = (expected.as_array(), actual.as_array()) else {
        compare_exact(name, key, expected, actual, report);
        return;
    };
    if expected.len() != actual.len() {
        report.fail(
            "json.parts",
            format!("part {name:?}: {key}: expected {} components, actual {}", expected.len(), actual.len()),
        );
        return;
    }
    for (index, (expected, actual)) in expected.iter().zip(actual).enumerate() {
        match (json_number(expected), json_number(actual)) {
            (Some(a), Some(b)) if close(a, b, rel, abs) => {}
            (Some(a), Some(b)) => report.fail(
                "json.parts",
                format!("part {name:?}: {key}[{index}]: expected {a} vs actual {b}"),
            ),
            _ => compare_exact(name, &format!("{key}[{index}]"), expected, actual, report),
        }
    }
}

fn strings(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(|value| value.as_array())
        .map(|list| list.iter().filter_map(|item| item.as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

fn compare_string_lists(
    expected: Option<&Value>,
    actual: Option<&Value>,
    area: &str,
    ordered: bool,
    report: &mut Report,
) {
    let (mut expected, mut actual) = (strings(expected), strings(actual));
    if !ordered {
        expected.sort();
        actual.sort();
    }
    if expected != actual {
        report.fail(area, format!("expected {expected:?} vs actual {actual:?}"));
    }
}

fn basenames(value: Option<&Value>) -> Vec<String> {
    let mut names: Vec<String> = strings(value)
        .iter()
        .map(|path| path.replace('\\', "/").rsplit('/').next().unwrap_or(path).to_string())
        .collect();
    names.sort();
    names
}

// ---------------------------------------------------------------------------
// OBJ comparison
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Debug)]
struct ObjMesh {
    verts: Vec<[f64; 3]>,
    faces: Vec<Vec<usize>>,
    objects: Vec<String>,
}

fn parse_obj(text: &str) -> ObjMesh {
    let mut mesh = ObjMesh::default();
    for line in text.lines() {
        let mut words = line.split_whitespace();
        match words.next() {
            Some("v") => {
                let numbers: Vec<f64> = words.take(3).filter_map(|word| word.parse().ok()).collect();
                if numbers.len() == 3 {
                    mesh.verts.push([numbers[0], numbers[1], numbers[2]]);
                }
            }
            Some("o") => {
                if let Some(name) = words.next() {
                    mesh.objects.push(name.to_string());
                }
            }
            Some("f") => {
                let mut face = Vec::new();
                for word in words {
                    let first = word.split('/').next().unwrap_or("");
                    if let Ok(index) = first.parse::<i64>() {
                        let resolved = if index < 0 { mesh.verts.len() as i64 + index } else { index - 1 };
                        if resolved >= 0 {
                            face.push(resolved as usize);
                        }
                    }
                }
                if face.len() >= 3 {
                    mesh.faces.push(face);
                }
            }
            _ => {}
        }
    }
    mesh
}

/// Cluster points within `tol` of each other. Returns each point's cluster
/// and one representative per cluster.
fn weld(points: &[[f64; 3]], tol: f64) -> (Vec<usize>, Vec<[f64; 3]>) {
    let tol = tol.max(1e-12);
    let cell = |point: &[f64; 3]| {
        (
            (point[0] / tol).floor() as i64,
            (point[1] / tol).floor() as i64,
            (point[2] / tol).floor() as i64,
        )
    };
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    let mut cluster = Vec::with_capacity(points.len());
    let mut representatives: Vec<[f64; 3]> = Vec::new();
    for point in points {
        let (x, y, z) = cell(point);
        let mut found = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = grid.get(&(x + dx, y + dy, z + dz)) {
                        for &representative in list {
                            let other = representatives[representative];
                            let distance = (other[0] - point[0]).powi(2)
                                + (other[1] - point[1]).powi(2)
                                + (other[2] - point[2]).powi(2);
                            if distance <= tol * tol {
                                found = Some(representative);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let representative = match found {
            Some(representative) => representative,
            None => {
                let representative = representatives.len();
                representatives.push(*point);
                grid.entry((x, y, z)).or_default().push(representative);
                representative
            }
        };
        cluster.push(representative);
    }
    (cluster, representatives)
}

/// Greedily match `expected` against `actual` within `tol`; returns the
/// unmatched points on each side.
fn match_point_sets(
    expected: &[[f64; 3]],
    actual: &[[f64; 3]],
    tol: f64,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let tol = tol.max(1e-12);
    let cell = |point: &[f64; 3]| {
        (
            (point[0] / tol).floor() as i64,
            (point[1] / tol).floor() as i64,
            (point[2] / tol).floor() as i64,
        )
    };
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (index, point) in actual.iter().enumerate() {
        grid.entry(cell(point)).or_default().push(index);
    }
    let mut used = vec![false; actual.len()];
    let mut unmatched = Vec::new();
    for point in expected {
        let (x, y, z) = cell(point);
        let mut match_index = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = grid.get(&(x + dx, y + dy, z + dz)) {
                        for &candidate in list {
                            if used[candidate] {
                                continue;
                            }
                            let other = actual[candidate];
                            let distance = (other[0] - point[0]).powi(2)
                                + (other[1] - point[1]).powi(2)
                                + (other[2] - point[2]).powi(2);
                            if distance <= tol * tol {
                                match_index = Some(candidate);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        match match_index {
            Some(index) => used[index] = true,
            None => unmatched.push(*point),
        }
    }
    let extra = actual
        .iter()
        .enumerate()
        .filter(|(index, _)| !used[*index])
        .map(|(_, point)| *point)
        .collect();
    (unmatched, extra)
}

fn bbox(points: &[[f64; 3]]) -> Option<([f64; 3], [f64; 3])> {
    let first = points.first()?;
    let mut min = *first;
    let mut max = *first;
    for point in points {
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    Some((min, max))
}

fn polygon_area(points: &[[f64; 3]]) -> f64 {
    let mut normal = [0.0f64; 3];
    for index in 0..points.len() {
        let a = points[index];
        let b = points[(index + 1) % points.len()];
        normal[0] += a[1] * b[2] - a[2] * b[1];
        normal[1] += a[2] * b[0] - a[0] * b[2];
        normal[2] += a[0] * b[1] - a[1] * b[0];
    }
    0.5 * (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt()
}

fn obj_area(mesh: &ObjMesh) -> f64 {
    mesh.faces
        .iter()
        .map(|face| polygon_area(&face.iter().map(|&index| mesh.verts[index]).collect::<Vec<_>>()))
        .sum()
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct EdgeStats {
    /// Edges used an odd number of times: a hole in the surface.
    boundary: usize,
    /// Edges used by more than two faces.
    non_manifold: usize,
    /// Edges whose two directions do not balance: inconsistent winding.
    wound: usize,
}

fn edge_stats(mesh: &ObjMesh, cluster: &[usize]) -> EdgeStats {
    let mut edges: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    for face in &mesh.faces {
        for index in 0..face.len() {
            let a = cluster[face[index]];
            let b = cluster[face[(index + 1) % face.len()]];
            if a == b {
                continue;
            }
            let entry = edges.entry((a.min(b), a.max(b))).or_insert((0, 0));
            if a < b {
                entry.0 += 1;
            } else {
                entry.1 += 1;
            }
        }
    }
    let mut stats = EdgeStats::default();
    for (forward, backward) in edges.values() {
        let total = forward + backward;
        if total % 2 == 1 {
            stats.boundary += 1;
        }
        if total > 2 {
            stats.non_manifold += 1;
        }
        if forward != backward {
            stats.wound += 1;
        }
    }
    stats
}

fn compare_obj(expected_text: &str, actual_text: &str, limits: &Limits, report: &mut Report) {
    let expected = parse_obj(expected_text);
    let actual = parse_obj(actual_text);
    if expected.verts.is_empty() && expected.faces.is_empty() {
        if !actual.verts.is_empty() || !actual.faces.is_empty() {
            report.fail("obj", "expected an empty OBJ, actual is not empty");
        }
        return;
    }

    let tolerance = limits.vertex_tol;
    let (expected_cluster, expected_points) = weld(&expected.verts, tolerance);
    let (actual_cluster, actual_points) = weld(&actual.verts, tolerance);
    let (missing, extra) = match_point_sets(&expected_points, &actual_points, tolerance);
    if !missing.is_empty() || !extra.is_empty() {
        report.fail(
            "obj.vertices",
            format!(
                "welded vertex sets differ: {} of {} expected vertices have no match, {} of {} actual vertices are extra (first missing {:?}, first extra {:?})",
                missing.len(),
                expected_points.len(),
                extra.len(),
                actual_points.len(),
                missing.first(),
                extra.first()
            ),
        );
    }

    if let (Some((expected_min, expected_max)), Some((actual_min, actual_max))) =
        (bbox(&expected.verts), bbox(&actual.verts))
    {
        for axis in 0..3 {
            if !close(expected_min[axis], actual_min[axis], 0.0, tolerance)
                || !close(expected_max[axis], actual_max[axis], 0.0, tolerance)
            {
                report.fail(
                    "obj.bounds",
                    format!(
                        "bounding box differs: expected {:?}..{:?} vs actual {:?}..{:?}",
                        expected_min, expected_max, actual_min, actual_max
                    ),
                );
                break;
            }
        }
    }

    let mut expected_objects = expected.objects.clone();
    expected_objects.sort();
    let mut actual_objects = actual.objects.clone();
    actual_objects.sort();
    if expected_objects != actual_objects {
        report.fail(
            "obj.objects",
            format!("object names: expected {expected_objects:?} vs actual {actual_objects:?}"),
        );
    }

    let (expected_area, actual_area) = (obj_area(&expected), obj_area(&actual));
    if (expected_area - actual_area).abs() > limits.area_rel * expected_area.max(actual_area) + 1e-9 {
        let change = 100.0 * (actual_area - expected_area) / expected_area.max(1e-12);
        report.fail(
            "obj.faces",
            format!("total surface area differs: expected {expected_area:.6} vs actual {actual_area:.6} ({change:+.2}%)"),
        );
    }

    let expected_edges = edge_stats(&expected, &expected_cluster);
    let actual_edges = edge_stats(&actual, &actual_cluster);
    if expected_edges.boundary != actual_edges.boundary {
        report.fail(
            "obj.edges",
            format!("boundary edges: expected {} vs actual {}", expected_edges.boundary, actual_edges.boundary),
        );
    }
    if expected_edges.non_manifold != actual_edges.non_manifold {
        report.fail(
            "obj.edges",
            format!(
                "non-manifold edges: expected {} vs actual {}",
                expected_edges.non_manifold, actual_edges.non_manifold
            ),
        );
    }
    if expected_edges.wound != actual_edges.wound {
        report.fail(
            "obj.edges",
            format!(
                "inconsistently wound edges: expected {} vs actual {}",
                expected_edges.wound, actual_edges.wound
            ),
        );
    }
}

// ---------------------------------------------------------------------------
// GLB comparison
// ---------------------------------------------------------------------------

struct GlbFile {
    json: Value,
    bin: Vec<u8>,
}

fn parse_glb(bytes: &[u8]) -> Result<GlbFile, String> {
    if bytes.len() < 20 || &bytes[0..4] != b"glTF".as_slice() {
        return Err("not a GLB (no glTF magic)".to_string());
    }
    let word = |offset: usize| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
    let version = word(4);
    if version != 2 {
        return Err(format!("GLB container version {version}, not 2"));
    }
    let total = word(8);
    if total != bytes.len() {
        return Err(format!("GLB header says {total} bytes, the file has {}", bytes.len()));
    }
    let json_len = word(12);
    if &bytes[16..20] != b"JSON".as_slice() {
        return Err("the first GLB chunk is not JSON".to_string());
    }
    if 20 + json_len > bytes.len() {
        return Err("the JSON chunk runs past the end of the file".to_string());
    }
    let json_text = std::str::from_utf8(&bytes[20..20 + json_len])
        .map_err(|error| format!("the JSON chunk is not UTF-8: {error}"))?
        .trim_end_matches(|character| character == ' ' || character == '\0');
    let json: Value = serde_json::from_str(json_text).map_err(|error| format!("GLB JSON: {error}"))?;
    let mut bin = Vec::new();
    let bin_start = 20 + json_len;
    if bin_start + 8 <= bytes.len() {
        let bin_len = word(bin_start);
        if &bytes[bin_start + 4..bin_start + 8] != b"BIN\0".as_slice() {
            return Err("the second GLB chunk is not BIN".to_string());
        }
        if bin_start + 8 + bin_len > bytes.len() {
            return Err("the BIN chunk runs past the end of the file".to_string());
        }
        bin = bytes[bin_start + 8..bin_start + 8 + bin_len].to_vec();
    }
    Ok(GlbFile { json, bin })
}

fn write_glb(json: &Value, bin: &[u8]) -> Vec<u8> {
    let mut json_bytes = serde_json::to_vec(json).expect("GLB JSON is serializable");
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let mut bin_padded = bin.to_vec();
    while bin_padded.len() % 4 != 0 {
        bin_padded.push(0);
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin_padded.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin_padded);
    out
}

/// Every node reachable from the scene's roots, keyed by its path from the
/// root (`"arm/hand"`). Light and camera nodes are returned separately: Bob
/// exports them into the GLB, bobeRS does not (yet).
fn node_paths(json: &Value) -> (BTreeMap<String, usize>, Vec<String>) {
    let nodes = json["nodes"].as_array().cloned().unwrap_or_default();
    let roots: Vec<usize> = json["scenes"]
        .get(0)
        .and_then(|scene| scene["nodes"].as_array())
        .map(|list| list.iter().filter_map(|index| index.as_u64().map(|n| n as usize)).collect())
        .unwrap_or_default();
    let mut paths: BTreeMap<String, usize> = BTreeMap::new();
    let mut extras = Vec::new();
    let mut stack: Vec<(usize, String)> =
        roots.into_iter().rev().map(|root| (root, String::new())).collect();
    let mut visited = 0usize;
    while let Some((index, parent)) = stack.pop() {
        visited += 1;
        if visited > 100_000 {
            break;
        }
        let Some(node) = nodes.get(index) else { continue };
        let name = node["name"].as_str().unwrap_or("");
        let path = if parent.is_empty() { name.to_string() } else { format!("{parent}/{name}") };
        if name == "camera" || name.starts_with("light_") {
            extras.push(path.clone());
        } else {
            *paths.entry(path.clone()).or_insert(0) += 1;
        }
        if let Some(children) = node["children"].as_array() {
            for child in children.iter().rev() {
                if let Some(child) = child.as_u64() {
                    stack.push((child as usize, path.clone()));
                }
            }
        }
    }
    extras.sort();
    (paths, extras)
}

#[derive(Clone, Debug)]
struct MeshInfo {
    name: String,
    primitives: usize,
    /// Per primitive, the POSITION accessor's (min, max); `None` when the
    /// accessor is missing its bounds (which glTF requires).
    bounds: Vec<Option<([f64; 3], [f64; 3])>>,
}

fn mesh_infos(json: &Value) -> Vec<MeshInfo> {
    let accessors = json["accessors"].as_array().cloned().unwrap_or_default();
    let Some(meshes) = json["meshes"].as_array() else { return Vec::new() };
    meshes
        .iter()
        .map(|mesh| {
            let primitives = mesh["primitives"].as_array().cloned().unwrap_or_default();
            let bounds = primitives
                .iter()
                .map(|primitive| {
                    let index = primitive["attributes"]["POSITION"].as_u64()? as usize;
                    let entry = accessors.get(index)?;
                    let min = entry["min"].as_array()?;
                    let max = entry["max"].as_array()?;
                    if min.len() != 3 || max.len() != 3 {
                        return None;
                    }
                    let vector = |values: &Vec<Value>| {
                        Some([values[0].as_f64()?, values[1].as_f64()?, values[2].as_f64()?])
                    };
                    Some((vector(min)?, vector(max)?))
                })
                .collect();
            MeshInfo { name: mesh["name"].as_str().unwrap_or("").to_string(), primitives: primitives.len(), bounds }
        })
        .collect()
}

fn group_meshes(infos: Vec<MeshInfo>) -> BTreeMap<String, Vec<MeshInfo>> {
    let mut grouped: BTreeMap<String, Vec<MeshInfo>> = BTreeMap::new();
    for info in infos {
        grouped.entry(info.name.clone()).or_default().push(info);
    }
    grouped
}

#[derive(Clone, Debug)]
struct MaterialInfo {
    base: [f64; 4],
    metallic: f64,
    roughness: f64,
    emissive: [f64; 3],
}

fn material_infos(json: &Value) -> Vec<MaterialInfo> {
    let Some(materials) = json["materials"].as_array() else { return Vec::new() };
    materials
        .iter()
        .map(|material| {
            let pbr = &material["pbrMetallicRoughness"];
            let mut base = [1.0, 1.0, 1.0, 1.0];
            if let Some(values) = pbr["baseColorFactor"].as_array() {
                for (slot, value) in base.iter_mut().zip(values) {
                    if let Some(number) = value.as_f64() {
                        *slot = number;
                    }
                }
            }
            let mut emissive = [0.0; 3];
            if let Some(values) = material["emissiveFactor"].as_array() {
                for (slot, value) in emissive.iter_mut().zip(values) {
                    if let Some(number) = value.as_f64() {
                        *slot = number;
                    }
                }
            }
            MaterialInfo {
                base,
                metallic: pbr["metallicFactor"].as_f64().unwrap_or(1.0),
                roughness: pbr["roughnessFactor"].as_f64().unwrap_or(1.0),
                emissive,
            }
        })
        .collect()
}

fn materials_close(a: &MaterialInfo, b: &MaterialInfo, tol: f64) -> bool {
    a.base.iter().zip(&b.base).all(|(x, y)| (x - y).abs() <= tol)
        && (a.metallic - b.metallic).abs() <= tol
        && (a.roughness - b.roughness).abs() <= tol
        && a.emissive.iter().zip(&b.emissive).all(|(x, y)| (x - y).abs() <= tol)
}

fn compare_glb(expected: &[u8], actual: &[u8], limits: &Limits, report: &mut Report) {
    let expected = match parse_glb(expected) {
        Ok(glb) => glb,
        Err(error) => {
            report.fail("glb", format!("expected GLB: {error}"));
            return;
        }
    };
    let actual = match parse_glb(actual) {
        Ok(glb) => glb,
        Err(error) => {
            report.fail("glb", format!("actual GLB: {error}"));
            return;
        }
    };
    for (label, glb) in [("expected", &expected), ("actual", &actual)] {
        if glb.json["asset"]["version"].as_str() != Some("2.0") {
            report.fail(
                "glb",
                format!("{label} GLB asset.version is {:?}, not \"2.0\"", glb.json["asset"]["version"]),
            );
        }
    }

    let (expected_paths, expected_extras) = node_paths(&expected.json);
    let (actual_paths, actual_extras) = node_paths(&actual.json);
    if expected_paths != actual_paths {
        let mut lines = Vec::new();
        for (path, count) in &expected_paths {
            match actual_paths.get(path) {
                None => lines.push(format!("missing {path:?} x{count}")),
                Some(other) if other != count => lines.push(format!("{path:?} x{count} vs x{other}")),
                _ => {}
            }
        }
        for (path, count) in &actual_paths {
            if !expected_paths.contains_key(path) {
                lines.push(format!("extra {path:?} x{count}"));
            }
        }
        report.fail("glb.nodes", format!("node hierarchy differs: {}", lines.join("; ")));
    }
    if expected_extras != actual_extras {
        report.warn(
            "glb.extras",
            format!(
                "light/camera nodes: expected {expected_extras:?} vs actual {actual_extras:?} (bobeRS's GLB does not export lights or the camera yet)"
            ),
        );
    }

    let expected_meshes = group_meshes(mesh_infos(&expected.json));
    let actual_meshes = group_meshes(mesh_infos(&actual.json));
    let mut names: Vec<&String> = expected_meshes.keys().chain(actual_meshes.keys()).collect();
    names.sort();
    names.dedup();
    for name in names {
        match (expected_meshes.get(name), actual_meshes.get(name)) {
            (Some(expected_list), Some(actual_list)) if expected_list.len() == actual_list.len() => {
                for (expected_mesh, actual_mesh) in expected_list.iter().zip(actual_list) {
                    if expected_mesh.primitives != actual_mesh.primitives {
                        report.fail(
                            "glb.meshes",
                            format!(
                                "mesh {name:?}: expected {} primitive(s) vs actual {}",
                                expected_mesh.primitives, actual_mesh.primitives
                            ),
                        );
                    }
                    for (index, (expected_bound, actual_bound)) in
                        expected_mesh.bounds.iter().zip(&actual_mesh.bounds).enumerate()
                    {
                        match (expected_bound, actual_bound) {
                            (Some((expected_min, expected_max)), Some((actual_min, actual_max))) => {
                                for axis in 0..3 {
                                    if !close(expected_min[axis], actual_min[axis], 0.0, limits.glb_tol)
                                        || !close(expected_max[axis], actual_max[axis], 0.0, limits.glb_tol)
                                    {
                                        report.fail(
                                            "glb.meshes",
                                            format!(
                                                "mesh {name:?} primitive {index}: POSITION bounds expected {:?}..{:?} vs actual {:?}..{:?}",
                                                expected_min, expected_max, actual_min, actual_max
                                            ),
                                        );
                                        break;
                                    }
                                }
                            }
                            (None, None) => {}
                            _ => report.fail(
                                "glb.meshes",
                                format!("mesh {name:?} primitive {index}: POSITION bounds are present in one GLB only"),
                            ),
                        }
                    }
                }
            }
            (Some(expected_list), None) => report.fail(
                "glb.meshes",
                format!("mesh {name:?} x{} is missing from the actual GLB", expected_list.len()),
            ),
            (None, Some(actual_list)) => report.fail(
                "glb.meshes",
                format!("mesh {name:?} x{} is only in the actual GLB", actual_list.len()),
            ),
            (Some(expected_list), Some(actual_list)) => report.fail(
                "glb.meshes",
                format!(
                    "mesh {name:?}: expected {} copy/copies vs actual {}",
                    expected_list.len(),
                    actual_list.len()
                ),
            ),
            (None, None) => {}
        }
    }

    let expected_materials = material_infos(&expected.json);
    let actual_materials = material_infos(&actual.json);
    if expected_materials.len() != actual_materials.len() {
        report.fail(
            "glb.materials",
            format!(
                "material count: expected {} vs actual {}",
                expected_materials.len(),
                actual_materials.len()
            ),
        );
    }
    let mut used = vec![false; actual_materials.len()];
    for (index, expected_material) in expected_materials.iter().enumerate() {
        let matched = actual_materials
            .iter()
            .enumerate()
            .position(|(slot, actual_material)| {
                !used[slot] && materials_close(expected_material, actual_material, limits.glb_tol)
            });
        match matched {
            Some(slot) => used[slot] = true,
            None => report.fail(
                "glb.materials",
                format!("expected material {index} {expected_material:?} has no match in {actual_materials:?}"),
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// PNG comparison
// ---------------------------------------------------------------------------

struct Image {
    width: u32,
    height: u32,
    /// Straight RGBA, 8 bits per channel.
    rgba: Vec<u8>,
}

fn decode_png(path: &Path) -> Result<Image, String> {
    let file = std::fs::File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader =
        decoder.read_info().map_err(|error| format!("{}: {error}", path.display()))?;
    let mut buffer = vec![
        0;
        reader
            .output_buffer_size()
            .ok_or_else(|| format!("{}: the image is too large", path.display()))?
    ];
    let info = reader
        .next_frame(&mut buffer)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let (width, height) = (info.width, info.height);
    let data = &buffer[..];
    let channels = match info.color_type {
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Indexed => {
            return Err(format!("{}: indexed colour was not expanded", path.display()));
        }
    };
    let stride = if info.bit_depth == png::BitDepth::Sixteen { 2 } else { 1 };
    let sample = |index: usize| -> u8 {
        match info.bit_depth {
            png::BitDepth::Eight => data[index],
            png::BitDepth::Sixteen => data[index * 2],
            other => unreachable!("EXPAND leaves 8 or 16 bits, not {other:?}"),
        }
    };
    let mut rgba = Vec::with_capacity((width as usize * height as usize) * 4);
    for pixel in 0..(width as usize * height as usize) {
        let base = pixel * channels;
        let read = |channel: usize| -> u8 {
            if channels > channel { sample((base + channel) * stride) } else { 255 }
        };
        let (r, g, b, a) = match channels {
            1 => {
                let value = read(0);
                (value, value, value, 255)
            }
            2 => {
                let value = read(0);
                (value, value, value, read(1))
            }
            3 => (read(0), read(1), read(2), 255),
            _ => (read(0), read(1), read(2), read(3)),
        };
        rgba.extend_from_slice(&[r, g, b, a]);
    }
    Ok(Image { width, height, rgba })
}

/// PSNR in dB over the RGBA channels (255 is the peak).
fn psnr(expected: &Image, actual: &Image) -> Result<f64, String> {
    if (expected.width, expected.height) != (actual.width, actual.height) {
        return Err(format!(
            "image size differs: expected {}x{} vs actual {}x{}",
            expected.width, expected.height, actual.width, actual.height
        ));
    }
    if expected.rgba.len() != actual.rgba.len() {
        return Err("image data differs in length".to_string());
    }
    let mut sum = 0.0f64;
    for (a, b) in expected.rgba.iter().zip(&actual.rgba) {
        let delta = *a as f64 - *b as f64;
        sum += delta * delta;
    }
    let mse = sum / expected.rgba.len() as f64;
    if mse == 0.0 { Ok(f64::INFINITY) } else { Ok(10.0 * (255.0 * 255.0 / mse).log10()) }
}

fn compare_png(expected: &Path, actual: &Path, min_psnr: f64, report: &mut Report) {
    let expected = match decode_png(expected) {
        Ok(image) => image,
        Err(error) => {
            report.fail("png", format!("expected image: {error}"));
            return;
        }
    };
    let actual = match decode_png(actual) {
        Ok(image) => image,
        Err(error) => {
            report.fail("png", format!("actual image: {error}"));
            return;
        }
    };
    match psnr(&expected, &actual) {
        Ok(value) if value >= min_psnr => {}
        Ok(value) => report.fail(
            "png",
            format!("rendered image PSNR {value:.2} dB is below the {min_psnr:.1} dB threshold"),
        ),
        Err(error) => report.fail("png", error),
    }
}

// ---------------------------------------------------------------------------
// Whole-run comparison
// ---------------------------------------------------------------------------

/// One engine's output for one script: the JSON line plus the files it wrote.
struct Outputs {
    dir: PathBuf,
    json: String,
}

fn read_outputs(dir: &Path) -> Outputs {
    Outputs {
        dir: dir.to_path_buf(),
        json: std::fs::read_to_string(dir.join("stdout.json")).unwrap_or_default(),
    }
}

fn compare_outputs(expected: &Outputs, actual: &Outputs, limits: &Limits) -> Report {
    let mut report = Report::default();
    if expected.json.trim().is_empty() && !actual.json.trim().is_empty() {
        report.fail("json", "the expected run printed no JSON line");
    } else if actual.json.trim().is_empty() && !expected.json.trim().is_empty() {
        report.fail("json", "the actual run printed no JSON line");
    } else if expected.json.trim().is_empty() {
        report.fail("json", "neither run printed a JSON line");
    } else {
        compare_json(&expected.json, &actual.json, limits, &mut report);
    }

    for file in ["part.obj", "scene.glb", "render.png"] {
        let expected_path = expected.dir.join(file);
        let actual_path = actual.dir.join(file);
        match (expected_path.is_file(), actual_path.is_file()) {
            (true, true) => match file {
                "part.obj" => compare_obj(
                    &std::fs::read_to_string(&expected_path).unwrap(),
                    &std::fs::read_to_string(&actual_path).unwrap(),
                    limits,
                    &mut report,
                ),
                "scene.glb" => compare_glb(
                    &std::fs::read(&expected_path).unwrap(),
                    &std::fs::read(&actual_path).unwrap(),
                    limits,
                    &mut report,
                ),
                _ => compare_png(&expected_path, &actual_path, limits.min_psnr, &mut report),
            },
            (false, false) => {}
            (true, false) => report.fail("files", format!("the expected run wrote {file}, the actual run did not")),
            (false, true) => report.fail("files", format!("the actual run wrote {file}, the expected run did not")),
        }
    }
    report.apply(limits);
    report
}

// ---------------------------------------------------------------------------
// Running the engines
// ---------------------------------------------------------------------------

struct Engine {
    program: String,
    prefix: Vec<String>,
    wsl: bool,
    label: String,
}

fn bobers_engine() -> Engine {
    Engine {
        program: env!("CARGO_BIN_EXE_bobers").to_string(),
        prefix: Vec::new(),
        wsl: false,
        label: "bobeRS".to_string(),
    }
}

/// Split a command line on whitespace, keeping double-quoted runs together
/// (so a path with spaces works: `"C:\Program Files\bob.exe" -e bob`).
fn split_command(spec: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut quoted = false;
    for character in spec.chars() {
        match character {
            '"' => quoted = !quoted,
            c if c.is_whitespace() && !quoted => {
                if !current.is_empty() {
                    words.push(std::mem::take(&mut current));
                }
            }
            c => current.push(c),
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

/// The Bob command from `BOB_PARITY_BOB`, or `None` (the parity test skips).
/// The first word is the program; the rest is its argument prefix, e.g.
/// `wsl.exe -e bob` or a path to the Linux binary under `wsl.exe -e`.
fn bob_engine() -> Option<Engine> {
    let spec = std::env::var("BOB_PARITY_BOB").ok()?;
    let mut words = split_command(&spec).into_iter();
    let program = words.next()?;
    let prefix: Vec<String> = words.collect();
    let wsl = program.to_ascii_lowercase().contains("wsl");
    Some(Engine { program, prefix, wsl, label: "Bob".to_string() })
}

/// The flags both engines get: JSON with every field, every part exported to
/// OBJ and GLB, one small rendered frame.
const PARITY_ARGS: &[&str] = &[
    "--json",
    "--full",
    "--scene",
    "--out",
    "part.obj",
    "--out",
    "scene.glb",
    "--render",
    "render.png",
    "--size",
    "48x36",
    "--spp",
    "8",
    "--frames",
    "1",
];

fn run_engine(engine: &Engine, script: &Path, out_dir: &Path, args: &[&str]) -> Output {
    std::fs::create_dir_all(out_dir).expect("create the run directory");
    std::fs::copy(script, out_dir.join("script.pipe")).expect("copy the script into the run directory");
    let mut command = Command::new(&engine.program);
    // wsl.exe translates a Windows working directory itself; --cd makes it
    // explicit and works before -e on every WSL 2 build.
    if engine.wsl && !engine.prefix.iter().any(|word| word == "--cd") {
        command.arg("--cd").arg(out_dir);
    }
    command.args(&engine.prefix);
    command.arg("eval").arg("script.pipe").args(args);
    command.current_dir(out_dir);
    command.output().unwrap_or_else(|error| {
        panic!("cannot run {} ({}): {error}", engine.label, engine.program)
    })
}

fn last_json(stdout: &[u8]) -> String {
    String::from_utf8_lossy(stdout)
        .lines()
        .filter(|line| line.trim_start().starts_with('{'))
        .last()
        .unwrap_or("")
        .trim()
        .to_string()
}

fn run_outputs(engine: &Engine, script: &Path, out_dir: &Path) -> Outputs {
    let output = run_engine(engine, script, out_dir, PARITY_ARGS);
    Outputs { dir: out_dir.to_path_buf(), json: last_json(&output.stdout) }
}

// ---------------------------------------------------------------------------
// Paths and the script set
// ---------------------------------------------------------------------------

const CORPUS_SCRIPTS: &[&str] = &[
    "bench/tasks/pipe_tee.pipe",
    "bench/cases/76_positional_segs.pipe",
    "examples/threejs_scene.pipe",
    "bench/cases/20_nested_comprehension.pipe",
    "bench/cases/83_default_uses_param.pipe",
    "examples/tree.pipe",
    "bench/cases/54_expr_deep_parens.pipe",
    "bench/cases/55_expr_deep_chain.pipe",
];

/// Snapshots of bobeRS's own output, recorded from the scripts in
/// `SNAPSHOTS` with `PARITY_ARGS`. They are the local proof's fixtures, not a
/// claim about Bob.
const SNAPSHOTS: &[(&str, &str)] = &[
    ("base", "examples/base.pipe"),
    ("default_uses_param", "tests/corpus/bench/cases/83_default_uses_param.pipe"),
    ("pipe_tee", "tests/corpus/bench/tasks/pipe_tee.pipe"),
    ("threejs_scene", "tests/corpus/examples/threejs_scene.pipe"),
];

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn snapshot_root() -> PathBuf {
    manifest_dir().join("parity").join("snapshots")
}

/// A fresh scratch directory for one test, named by its tag (tests in one
/// process share the PID, so the tag must be unique per use).
fn temp_root(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bobe-parity-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create the scratch directory");
    dir
}

/// The corpus scripts, plus anything `BOB_PARITY_SCRIPTS` adds (a
/// semicolon-separated list of `.pipe` files or folders, e.g. a Bob
/// checkout's examples).
fn parity_scripts() -> Vec<PathBuf> {
    let mut scripts: Vec<PathBuf> = CORPUS_SCRIPTS
        .iter()
        .map(|relative| manifest_dir().join("tests").join("corpus").join(relative))
        .collect();
    if let Some(extra) = std::env::var_os("BOB_PARITY_SCRIPTS") {
        for entry in extra.to_string_lossy().split(';').map(str::trim).filter(|entry| !entry.is_empty()) {
            let path = PathBuf::from(entry);
            if path.is_dir() {
                let mut found: Vec<PathBuf> = std::fs::read_dir(&path)
                    .expect("read the extra script folder")
                    .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                    .filter(|path| path.extension().is_some_and(|extension| extension == "pipe"))
                    .collect();
                found.sort();
                scripts.extend(found);
            } else {
                scripts.push(path);
            }
        }
    }
    scripts
}

// ---------------------------------------------------------------------------
// The Bob cross-run
// ---------------------------------------------------------------------------

fn bob_version(engine: &Engine) -> Option<String> {
    let output = Command::new(&engine.program).args(&engine.prefix).arg("version").output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// If `BOB_PARITY_CHECKOUT` names a Bob checkout, check that the checked-in
/// corpus copies are byte-identical to it and that the running binary is its
/// version.
fn check_bob_checkout(bob: &Engine, report: &mut Report) {
    let Some(checkout) = std::env::var_os("BOB_PARITY_CHECKOUT").map(PathBuf::from) else {
        report.warn(
            "checkout",
            "BOB_PARITY_CHECKOUT is not set, so the corpus copies were not checked against a Bob checkout",
        );
        return;
    };
    for relative in CORPUS_SCRIPTS {
        let ours = manifest_dir().join("tests").join("corpus").join(relative);
        let theirs = checkout.join(relative);
        if !theirs.is_file() {
            report.warn("checkout", format!("{relative} is missing from the checkout at {}", checkout.display()));
        } else if std::fs::read(&ours).unwrap() != std::fs::read(&theirs).unwrap() {
            report.fail(
                "checkout",
                format!("{relative} differs from the copy in the Bob checkout: the corpus is not from this checkout"),
            );
        }
    }
    if let Ok(text) = std::fs::read_to_string(checkout.join("src").join("cli.rt"))
        && let Some(expected) = text.lines().find_map(|line| {
            line.trim()
                .strip_prefix("const VERSION: &str = \"")
                .and_then(|rest| rest.split('"').next())
        })
    {
        match bob_version(bob) {
            Some(installed) if installed.contains(expected) => {}
            Some(installed) => report.warn(
                "checkout",
                format!("the Bob binary reports {installed:?} but the checkout is version {expected:?}"),
            ),
            None => report.warn("checkout", "could not read `bob version` from the Bob command"),
        }
    }
}

#[test]
#[ignore = "needs a Linux runtime and a Bob binary; set BOB_PARITY_BOB (see parity/README.md)"]
fn parity_against_the_real_bob_engine() {
    let Some(bob) = bob_engine() else {
        eprintln!(
            "SKIP parity: Bob is not available on this machine. Set BOB_PARITY_BOB to a command that runs Bob (for example `wsl.exe -e bob`) and, optionally, BOB_PARITY_CHECKOUT to a Bob checkout; see parity/README.md."
        );
        return;
    };
    let limits = Limits::from_env();
    let mut report = Report::default();
    check_bob_checkout(&bob, &mut report);
    let root = temp_root("bob-parity");
    let bobers = bobers_engine();
    for (index, script) in parity_scripts().iter().enumerate() {
        let slug =
            format!("{index:02}-{}", script.file_stem().map(|stem| stem.to_string_lossy()).unwrap_or_default());
        let expected = run_outputs(&bob, script, &root.join(&slug).join("bob"));
        let actual = run_outputs(&bobers, script, &root.join(&slug).join("bobeRS"));
        let compared = compare_outputs(&expected, &actual, &limits);
        for mut difference in compared.differences {
            difference.message = format!("[{slug}] {}", difference.message);
            report.differences.push(difference);
        }
    }
    let summary = report.summary();
    println!("{summary}");
    assert!(!report.has_failures(), "parity against Bob found differences:\n{summary}");
}

// ---------------------------------------------------------------------------
// Local proof: snapshots and mutations (no Bob needed)
// ---------------------------------------------------------------------------

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("create the copy directory");
    for entry in std::fs::read_dir(from).expect("read the source directory") {
        let entry = entry.expect("a directory entry");
        if entry.path().is_file() {
            std::fs::copy(entry.path(), to.join(entry.file_name())).expect("copy a snapshot file");
        }
    }
}

fn edit_lines(path: &Path, edit: impl FnOnce(&mut Vec<String>)) {
    let text = std::fs::read_to_string(path).expect("read the file to edit");
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    edit(&mut lines);
    std::fs::write(path, lines.join("\n") + "\n").expect("write the edited file");
}

fn move_first_obj_vertex(dir: &Path) {
    edit_lines(&dir.join("part.obj"), |lines| {
        let line = lines.iter_mut().find(|line| line.starts_with("v ")).expect("an OBJ vertex");
        let mut words = line.split_whitespace();
        words.next();
        let mut values: Vec<f64> = words.map(|word| word.parse().unwrap()).collect();
        values[0] += 0.05;
        *line = format!("v {} {} {}", values[0], values[1], values[2]);
    });
}

fn drop_last_obj_face(dir: &Path) {
    edit_lines(&dir.join("part.obj"), |lines| {
        let index = lines.iter().rposition(|line| line.starts_with("f ")).expect("an OBJ face");
        lines.remove(index);
    });
}

fn flip_first_obj_face(dir: &Path) {
    edit_lines(&dir.join("part.obj"), |lines| {
        let line = lines.iter_mut().find(|line| line.starts_with("f ")).expect("an OBJ face");
        let mut words: Vec<&str> = line.split_whitespace().collect();
        words[1..].reverse();
        *line = words.join(" ");
    });
}

fn edit_glb(dir: &Path, edit: impl FnOnce(&mut Value)) {
    let path = dir.join("scene.glb");
    let bytes = std::fs::read(&path).expect("read the GLB");
    let glb = parse_glb(&bytes).expect("a valid GLB");
    let mut json = glb.json;
    edit(&mut json);
    std::fs::write(&path, write_glb(&json, &glb.bin)).expect("write the edited GLB");
}

fn rename_first_glb_node(dir: &Path) {
    edit_glb(dir, |json| {
        let node = json["nodes"]
            .as_array_mut()
            .expect("nodes")
            .iter_mut()
            .find(|node| node["name"].is_string())
            .expect("a named node");
        let name = node["name"].as_str().unwrap().to_string();
        node["name"] = Value::String(format!("{name}_mutated"));
    });
}

fn bump_first_glb_position_bound(dir: &Path) {
    edit_glb(dir, |json| {
        let accessor = json["accessors"]
            .as_array_mut()
            .expect("accessors")
            .iter_mut()
            .find(|accessor| accessor["min"].is_array())
            .expect("a POSITION accessor with bounds");
        let max = accessor["max"].as_array_mut().unwrap();
        max[0] = Value::from(max[0].as_f64().unwrap() + 1.0);
    });
}

fn roughen_first_glb_material(dir: &Path) {
    edit_glb(dir, |json| {
        let pbr = &mut json["materials"][0]["pbrMetallicRoughness"];
        let old = pbr["roughnessFactor"].as_f64().unwrap_or(1.0);
        pbr["roughnessFactor"] = Value::from(if old > 0.5 { old - 0.4 } else { old + 0.4 });
    });
}

fn edit_json(dir: &Path, edit: impl FnOnce(&mut Value)) {
    let path = dir.join("stdout.json");
    let text = std::fs::read_to_string(&path).expect("read the JSON snapshot");
    let mut json: Value = serde_json::from_str(&text).expect("a JSON line");
    edit(&mut json);
    std::fs::write(&path, serde_json::to_string(&json).unwrap() + "\n").expect("write the edited JSON");
}

fn scale_first_part_volume(dir: &Path) {
    edit_json(dir, |json| {
        let parts = json["parts"].as_object_mut().expect("parts");
        let part = parts.values_mut().next().expect("a part");
        let volume = part["volume"].as_f64().expect("a volume");
        part["volume"] = Value::from(volume * 1.05);
    });
}

fn remove_a_part(dir: &Path) {
    edit_json(dir, |json| {
        let parts = json["parts"].as_object_mut().expect("parts");
        let name = parts.keys().next().expect("a part").clone();
        parts.remove(&name);
    });
}

fn add_png_noise(dir: &Path) {
    let path = dir.join("render.png");
    let image = decode_png(&path).expect("decode the render");
    let mut data = image.rgba.clone();
    for (index, byte) in data.iter_mut().enumerate() {
        if index % 4 != 3 {
            *byte = byte.wrapping_add(32);
        }
    }
    let file = std::fs::File::create(&path).expect("rewrite the render");
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), image.width, image.height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header().unwrap().write_image_data(&data).unwrap();
}

fn snapshot_copy(slug: &str) -> PathBuf {
    let dir = temp_root(&format!("mutate-{slug}"));
    copy_dir(&snapshot_root().join(slug), &dir);
    dir
}

/// The limits for the mutation proof: the default ones, but the PSNR bar is
/// set high enough that a noisy render is caught (two engines' renders are
/// compared at a much lower bar; see `parity/README.md`).
fn mutation_limits() -> Limits {
    Limits { min_psnr: 40.0, ..Limits::default() }
}

fn diff_mutated_snapshot(slug: &str, mutate: impl FnOnce(&Path)) -> Report {
    let dir = snapshot_copy(slug);
    mutate(&dir);
    compare_outputs(&read_outputs(&snapshot_root().join(slug)), &read_outputs(&dir), &mutation_limits())
}

fn assert_detected(report: &Report, area: &str, label: &str) {
    assert!(
        report
            .differences
            .iter()
            .any(|difference| difference.area == area && difference.severity == Severity::Fail),
        "{label} was not caught as a {area} failure:\n{report}"
    );
}

/// Rewrites the checked-in snapshots from today's bobeRS. Run it after an
/// intentional output change, then review and commit the diff:
/// `cargo test --test parity -- --ignored record_parity_snapshots`.
#[test]
#[ignore = "rewrites parity/snapshots"]
fn record_parity_snapshots() {
    let engine = bobers_engine();
    for (slug, script) in SNAPSHOTS {
        let dir = snapshot_root().join(slug);
        let _ = std::fs::remove_dir_all(&dir);
        let output = run_engine(&engine, &manifest_dir().join(script), &dir, PARITY_ARGS);
        assert!(
            output.status.success(),
            "{slug}: bobeRS failed\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let json = last_json(&output.stdout);
        assert!(!json.is_empty(), "{slug}: bobeRS printed no JSON line");
        std::fs::write(dir.join("stdout.json"), json + "\n").expect("write stdout.json");
        std::fs::remove_file(dir.join("script.pipe")).expect("remove the script copy");
        println!("recorded {slug}");
    }
}

/// Checks today's bobeRS against the recorded snapshots without rewriting
/// them: `cargo test --test parity -- --ignored parity_snapshots_still_match_bobers`.
#[test]
#[ignore = "checks bobeRS against the snapshots; fails when outputs intentionally change"]
fn parity_snapshots_still_match_bobers() {
    let engine = bobers_engine();
    let root = temp_root("snapshot-check");
    let mut report = Report::default();
    for (slug, script) in SNAPSHOTS {
        let actual = run_outputs(&engine, &manifest_dir().join(script), &root.join(slug));
        let expected = read_outputs(&snapshot_root().join(slug));
        let compared = compare_outputs(&expected, &actual, &Limits::default());
        for mut difference in compared.differences {
            difference.area = format!("{slug}: {}", difference.area);
            report.differences.push(difference);
        }
    }
    assert!(!report.has_failures(), "bobeRS changed against the snapshots:\n{report}");
}

#[test]
fn parity_snapshots_compare_clean_to_themselves() {
    for (slug, _) in SNAPSHOTS {
        let outputs = read_outputs(&snapshot_root().join(slug));
        assert!(
            !outputs.json.trim().is_empty(),
            "{slug}: parity/snapshots/{slug}/stdout.json is missing - run `cargo test --test parity -- --ignored record_parity_snapshots`"
        );
        let report = compare_outputs(&outputs, &outputs, &Limits::default());
        assert!(report.differences.is_empty(), "{slug}: an unmutated snapshot must compare clean:\n{report}");
    }
}

#[test]
fn parity_harness_detects_every_kind_of_mutation() {
    let slug = "base";
    let clean = compare_outputs(
        &read_outputs(&snapshot_root().join(slug)),
        &read_outputs(&snapshot_root().join(slug)),
        &mutation_limits(),
    );
    assert!(!clean.has_failures(), "the unmutated snapshot must compare clean:\n{clean}");

    let cases: &[(&str, &str, fn(&Path))] = &[
        ("a moved OBJ vertex", "obj.vertices", move_first_obj_vertex),
        ("a dropped OBJ face", "obj.edges", drop_last_obj_face),
        ("a flipped OBJ face", "obj.edges", flip_first_obj_face),
        ("a renamed GLB node", "glb.nodes", rename_first_glb_node),
        ("a moved GLB POSITION bound", "glb.meshes", bump_first_glb_position_bound),
        ("a changed GLB material", "glb.materials", roughen_first_glb_material),
        ("a changed JSON volume", "json.parts", scale_first_part_volume),
        ("a missing JSON part", "json.parts", remove_a_part),
        ("PNG noise", "png", add_png_noise),
    ];
    for (label, area, mutate) in cases {
        let report = diff_mutated_snapshot(slug, mutate);
        assert_detected(&report, area, label);
    }
}

#[test]
fn parity_command_splitting_keeps_quoted_paths() {
    assert_eq!(split_command("wsl.exe -e bob").join("|"), "wsl.exe|-e|bob");
    assert_eq!(
        split_command("\"C:\\Program Files\\bob.exe\" --fast").join("|"),
        "C:\\Program Files\\bob.exe|--fast"
    );
    assert_eq!(split_command("  bob  ").join("|"), "bob");
    assert!(split_command("").is_empty());
}

#[test]
fn parity_obj_area_difference_is_detected() {
    // The same four corners and the same outline, but with an extra triangle
    // over them: only the total area changes.
    let square = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n";
    let extra = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\nf 1 2 3\n";
    let mut report = Report::default();
    compare_obj(square, extra, &Limits::default(), &mut report);
    assert_detected(&report, "obj.faces", "an extra triangle");
}
