//! Mesh import: OBJ and STL (Bob's `load("file.obj")`), plus GLB and 3MF
//! scenes for `load(...)` and `bobers inspect`.
//!
//! The OBJ and STL readers follow Bob's `load_mesh` (`src/cli.rt`): OBJ takes
//! `v` and `f` lines (a face token may be `v`, `v/vt`, `v//vn` or `v/vt/vn`,
//! and a negative index counts from the end), STL takes binary records or
//! ASCII `vertex` lines, vertices are welded at `1e-6 * max(1, bbox
//! diagonal)`, and degenerate faces are dropped. As in Bob, normals in the
//! file are ignored: the loaded mesh is flat-shaded until a script asks for
//! `smooth()`.
//!
//! GLB is the binary glTF 2.0 container our exporter writes, and 3MF is a zip
//! of XML (the model part holds vertices, triangles and a build tree). Both
//! are read with their node/object structure kept as parts, each with the
//! material the file gave it. glTF is Y-up by spec, so a GLB is turned to
//! Bob's Z-up on the way in (the exact inverse of the exporter's turn); 3MF
//! is Z-up already. STEP is a CAD B-rep format, not a mesh format, and is
//! refused with the reason.

use std::collections::HashMap;
use std::io::Read;

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use serde_json::Value as Json;

use crate::eval::Material;
use crate::geom::{self, Geometry};
use crate::render::sampling::linear_to_srgb;

/// The weld resolution Bob uses: a micron at model scale, scaled up with the
/// part so a large model does not weld apart.
fn weld_eps(positions: &[Vec3]) -> f32 {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for position in positions {
        lo = lo.min(*position);
        hi = hi.max(*position);
    }
    if positions.is_empty() {
        return 1e-6;
    }
    let diagonal = (hi - lo).length() as f64;
    1e-6 * diagonal.max(1.0) as f32
}

/// One part read from a file: the mesh and the material the file gave it.
#[derive(Clone, Debug)]
pub struct ImportedPart {
    pub name: String,
    pub geometry: Geometry,
    pub material: Material,
}

impl ImportedPart {
    fn plain(name: impl Into<String>, geometry: Geometry) -> Self {
        Self { name: name.into(), geometry, material: Material::default() }
    }
}

/// The file name without its folder and extension, as a part name.
fn stem(path: &str) -> String {
    std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("mesh")
        .to_string()
}

/// Read a mesh file as parts, by its extension (ignoring case): OBJ and STL
/// give one part; GLB gives one part per node primitive and 3MF one per build
/// item (with components inlined).
pub fn load_parts(path: &str) -> Result<Vec<ImportedPart>, String> {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".glb") {
        let data = std::fs::read(path).map_err(|e| format!("reading {path}: {e}"))?;
        return read_glb(&data, path);
    }
    if lower.ends_with(".3mf") {
        let data = std::fs::read(path).map_err(|e| format!("reading {path}: {e}"))?;
        return read_3mf(&data, path);
    }
    if lower.ends_with(".step") || lower.ends_with(".stp") {
        return Err(step_refusal(path));
    }
    if lower.ends_with(".gltf") {
        return Err(format!(
            "unsupported mesh format: {path} (a .gltf is JSON with external buffers; \
             save it as binary .glb instead)"
        ));
    }
    let data = std::fs::read(path).map_err(|e| format!("reading {path}: {e}"))?;
    let (verts, faces) = if lower.ends_with(".stl") {
        read_stl(&data)
    } else if lower.ends_with(".obj") {
        read_obj(&data)
    } else {
        return Err(format!("unsupported mesh format: {path}"));
    };
    let name = stem(path);
    Ok(vec![ImportedPart::plain(name, finish(verts, faces, path)?)])
}

/// Read any supported mesh file as one geometry (the parts concatenated):
/// the `load(...)` builtin's value.
pub fn load_mesh(path: &str) -> Result<Geometry, String> {
    let mut merged = Geometry::new();
    for part in load_parts(path)? {
        merged.append(&part.geometry);
    }
    Ok(merged)
}

/// `load(path, yup=)`: the mesh, with Bob's Y-up rotation when `yup` is true.
/// The flag applies to OBJ and STL, which carry no up axis; a GLB is already
/// turned from glTF's Y-up and a 3MF is Z-up, so it does not apply there.
pub fn load_mesh_yup(path: &str, yup: bool) -> Result<Geometry, String> {
    let mut geometry = load_mesh(path)?;
    let lower = path.to_ascii_lowercase();
    if yup && (lower.ends_with(".obj") || lower.ends_with(".stl")) {
        // Y-up to Z-up as Bob's load(yup=true) does: (x, y, z) -> (x, -z, y).
        geometry.transform(Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2));
    }
    Ok(geometry)
}

/// Why STEP cannot be a mesh import, in one honest paragraph.
fn step_refusal(path: &str) -> String {
    format!(
        "{path}: STEP is a CAD B-rep format, not a mesh format - its solids are bounded \
         surfaces (planes, cylinders, NURBS) trimmed by curves, so turning them into triangles \
         needs a CAD kernel: surface evaluation, curve intersection and a tessellator. Bob's \
         own load() reads OBJ and STL only for the same reason. Export the part as GLB, 3MF, \
         OBJ or STL from your CAD tool and load that instead"
    )
}

/// A polygon soup checked, welded and turned into a flat-shaded triangle mesh.
fn finish(mut verts: Vec<Vec3>, faces: Vec<Vec<u32>>, path: &str) -> Result<Geometry, String> {
    for v in &verts {
        if !(v.x.is_finite() && v.y.is_finite() && v.z.is_finite()) {
            return Err(format!("{path}: vertex coordinates must be finite numbers"));
        }
    }
    let n = verts.len();
    if faces.iter().any(|f| f.iter().any(|&i| i as usize >= n)) {
        return Err(format!("{path}: a face refers to a missing vertex"));
    }
    let (remap, welded) = weld(&verts, weld_eps(&verts));
    verts = welded;
    // The welded faces, with repeats next to each other and spikes dropped,
    // as Bob's weld does.
    let mut cleaned: Vec<Vec<u32>> = Vec::with_capacity(faces.len());
    for face in &faces {
        let mut out: Vec<u32> = Vec::with_capacity(face.len());
        for &i in face {
            let r = remap[i as usize];
            if out.last() != Some(&r) {
                out.push(r);
            }
        }
        while out.len() > 1 && out[0] == out[out.len() - 1] {
            out.pop();
        }
        if out.len() >= 3 {
            cleaned.push(out);
        }
    }
    let mut geometry = Geometry::new();
    for face in &cleaned {
        let mut triangles: Vec<[u32; 3]> = Vec::new();
        geom::triangulate_face(&verts, face, &mut triangles);
        for [a, b, c] in triangles {
            let (pa, pb, pc) = (verts[a as usize], verts[b as usize], verts[c as usize]);
            let normal = (pb - pa).cross(pc - pa).normalize_or_zero();
            let base = geometry.positions.len() as u32;
            geometry.positions.extend_from_slice(&[pa, pb, pc]);
            geometry.normals.extend_from_slice(&[normal, normal, normal]);
            geometry.indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }
    Ok(geometry)
}

/// Weld positions within `eps`: `(remap, welded)`.
fn weld(positions: &[Vec3], eps: f32) -> (Vec<u32>, Vec<Vec3>) {
    let cell = |p: Vec3| {
        [
            (p.x / eps).floor() as i64,
            (p.y / eps).floor() as i64,
            (p.z / eps).floor() as i64,
        ]
    };
    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    let mut welded: Vec<Vec3> = Vec::new();
    let mut remap: Vec<u32> = Vec::with_capacity(positions.len());
    for &position in positions {
        let [x, y, z] = cell(position);
        let mut found = u32::MAX;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(ids) = grid.get(&[x + dx, y + dy, z + dz]) {
                        for &id in ids {
                            if (welded[id as usize] - position).length_squared() <= eps * eps {
                                found = id;
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        if found == u32::MAX {
            found = welded.len() as u32;
            welded.push(position);
            grid.entry(cell(position)).or_default().push(found);
        }
        remap.push(found);
    }
    (remap, welded)
}

/// A number from a word, or None.
fn num(word: &str) -> Option<f64> {
    word.parse::<f64>().ok()
}

/// The numbers among a line's words after the first (Bob's `line_nums`).
fn line_nums(words: &[&str]) -> Vec<f64> {
    words.iter().skip(1).filter_map(|w| num(w)).collect()
}

/// OBJ text into a polygon soup: `v` positions and `f` faces.
fn read_obj(data: &[u8]) -> (Vec<Vec3>, Vec<Vec<u32>>) {
    let text = String::from_utf8_lossy(data);
    let mut verts: Vec<Vec3> = Vec::new();
    let mut faces: Vec<Vec<u32>> = Vec::new();
    for line in text.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.len() < 2 {
            continue;
        }
        if words[0] == "v" {
            let xs = line_nums(&words);
            if xs.len() >= 3 {
                verts.push(Vec3::new(xs[0] as f32, xs[1] as f32, xs[2] as f32));
            }
        } else if words[0] == "f" {
            let mut face: Vec<u32> = Vec::new();
            for token in &words[1..] {
                let first = token.split('/').next().unwrap_or(token);
                if let Ok(i) = first.parse::<i64>() {
                    let index = if i < 0 { verts.len() as i64 + i } else { i - 1 };
                    if index >= 0 && index <= u32::MAX as i64 {
                        face.push(index as u32);
                    }
                }
            }
            if face.len() >= 3 {
                faces.push(face);
            }
        }
    }
    (verts, faces)
}

/// The little-endian word at `i`, or 0 where the bytes run out.
fn read_u32(bytes: &[u8], i: usize) -> u32 {
    if i + 4 > bytes.len() {
        return 0;
    }
    u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap())
}

/// An f32 from its bits, widened; a NaN reads as 0 (Bob's `wide_f32`).
fn wide_f32(bits: u32) -> f32 {
    let x = f32::from_bits(bits);
    if x.is_nan() { 0.0 } else { x }
}

/// STL bytes into a triangle soup: binary records when the header says so,
/// ASCII `vertex` lines otherwise, as Bob decides between them.
fn read_stl(data: &[u8]) -> (Vec<Vec3>, Vec<Vec<u32>>) {
    let mut verts: Vec<Vec3> = Vec::new();
    let mut faces: Vec<Vec<u32>> = Vec::new();
    let binary = data.len() >= 84
        && (!data.starts_with(b"solid") || 84 + 50 * read_u32(data, 80) as usize == data.len());
    if binary {
        // A header may claim more faces than the file holds; read the ones it has.
        let claimed = read_u32(data, 80) as usize;
        let n = claimed.min((data.len() - 84) / 50);
        for i in 0..n {
            let base = 84 + i * 50 + 12;
            let mut face = Vec::with_capacity(3);
            for k in 0..3 {
                let o = base + k * 12;
                face.push(verts.len() as u32);
                verts.push(Vec3::new(
                    wide_f32(read_u32(data, o)),
                    wide_f32(read_u32(data, o + 4)),
                    wide_f32(read_u32(data, o + 8)),
                ));
            }
            faces.push(face);
        }
        return (verts, faces);
    }
    let text = String::from_utf8_lossy(data);
    let mut face: Vec<u32> = Vec::new();
    for line in text.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.is_empty() {
            continue;
        }
        if words[0].starts_with("vertex") {
            let xs = line_nums(&words);
            if xs.len() == 3 {
                face.push(verts.len() as u32);
                verts.push(Vec3::new(xs[0] as f32, xs[1] as f32, xs[2] as f32));
            }
        } else if words[0].starts_with("endloop") {
            faces.push(std::mem::take(&mut face));
        }
    }
    (verts, faces)
}

// ---------------------------------------------------------------------------
// GLB (binary glTF 2.0)
// ---------------------------------------------------------------------------

const GLB_JSON_CHUNK: u32 = 0x4E4F_534A; // "JSON"
const GLB_BIN_CHUNK: u32 = 0x004E_4942; // "BIN\0"

/// glTF's Y-up back to Bob's Z-up: (x, y, z) -> (x, -z, y), the exact inverse
/// of the exporter's (x, y, z) -> (x, z, -y). A component move, not a matrix
/// product, so an exported part round-trips exactly.
fn zup(point: Vec3) -> Vec3 {
    Vec3::new(point.x, -point.z, point.y)
}

/// Read a GLB: nodes with their transforms, mesh primitives (indices,
/// normals, UVs) and materials, flattened to world-space parts.
fn read_glb(data: &[u8], path: &str) -> Result<Vec<ImportedPart>, String> {
    if data.len() < 12 || &data[0..4] != b"glTF" {
        return Err(format!("{path}: not a GLB file (the glTF magic is missing)"));
    }
    let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
    if version != 2 {
        return Err(format!("{path}: unsupported GLB version {version} (only glTF 2.0)"));
    }
    let declared = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
    if declared > data.len() {
        return Err(format!("{path}: the GLB is truncated ({} of {declared} bytes)", data.len()));
    }
    let total = declared;
    let mut json: Option<&[u8]> = None;
    let mut bin: &[u8] = &[];
    let mut i = 12;
    while i + 8 <= total {
        let len = u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
        let kind = u32::from_le_bytes(data[i + 4..i + 8].try_into().unwrap());
        let start = i + 8;
        if start + len > total {
            return Err(format!("{path}: a GLB chunk runs past the end of the file"));
        }
        match kind {
            GLB_JSON_CHUNK => json = Some(&data[start..start + len]),
            GLB_BIN_CHUNK => bin = &data[start..start + len],
            _ => {}
        }
        i = start + len;
    }
    let json = json.ok_or_else(|| format!("{path}: the GLB has no JSON chunk"))?;
    // The JSON chunk is padded to four bytes with spaces.
    let end = json.iter().rposition(|b| !b.is_ascii_whitespace()).map_or(0, |p| p + 1);
    let doc: Json = serde_json::from_slice(&json[..end])
        .map_err(|e| format!("{path}: invalid glTF JSON: {e}"))?;
    if doc["asset"]["version"].as_str().is_none_or(|v| !v.starts_with("2")) {
        return Err(format!("{path}: not a glTF 2.0 asset"));
    }
    let nodes = doc["nodes"].as_array().cloned().unwrap_or_default();
    // The scene's roots, or every node no node lists as a child.
    let mut roots: Vec<usize> = Vec::new();
    if let Some(scene) = doc["scenes"].get(doc["scene"].as_u64().unwrap_or(0) as usize) {
        if let Some(list) = scene["nodes"].as_array() {
            roots = list.iter().filter_map(|n| n.as_u64().map(|n| n as usize)).collect();
        }
    }
    if roots.is_empty() {
        let mut child = vec![false; nodes.len()];
        for node in &nodes {
            if let Some(children) = node["children"].as_array() {
                for c in children.iter().filter_map(|c| c.as_u64()) {
                    if let Some(slot) = child.get_mut(c as usize) {
                        *slot = true;
                    }
                }
            }
        }
        roots = (0..nodes.len()).filter(|i| !child[*i]).collect();
    }
    let mut parts = Vec::new();
    let mut visiting = vec![false; nodes.len()];
    for root in roots {
        visit_node(&doc, bin, path, root, Mat4::IDENTITY, &mut visiting, &mut parts)?;
    }
    Ok(parts)
}

/// Walk one node: place its mesh (or not) and recurse into its children.
fn visit_node(
    doc: &Json,
    bin: &[u8],
    path: &str,
    index: usize,
    parent: Mat4,
    visiting: &mut [bool],
    out: &mut Vec<ImportedPart>,
) -> Result<(), String> {
    let Some(node) = doc["nodes"].get(index) else {
        return Err(format!("{path}: a node refers to a missing node {index}"));
    };
    if visiting.get(index).copied().unwrap_or(false) {
        return Err(format!("{path}: the node hierarchy has a cycle"));
    }
    if let Some(slot) = visiting.get_mut(index) {
        *slot = true;
    }
    // A skinned mesh's node transform is ignored (the skin puts it in world space).
    let skinned = node.get("skin").is_some();
    let world = if skinned { Mat4::IDENTITY } else { parent * node_matrix(node) };
    if let Some(mesh) = node["mesh"].as_u64() {
        let name = node["name"].as_str().unwrap_or("mesh").to_string();
        add_gltf_mesh(doc, bin, path, mesh as usize, &name, world, out)?;
    }
    if let Some(children) = node["children"].as_array() {
        for child in children.iter().filter_map(|c| c.as_u64()) {
            visit_node(doc, bin, path, child as usize, world, visiting, out)?;
        }
    }
    if let Some(slot) = visiting.get_mut(index) {
        *slot = false;
    }
    Ok(())
}

/// A node's local transform: `matrix` when present, else translation /
/// rotation (quaternion) / scale.
fn node_matrix(node: &Json) -> Mat4 {
    if let Some(m) = node["matrix"].as_array() {
        let mut values = [0.0f32; 16];
        for (slot, value) in values.iter_mut().zip(m) {
            *slot = value.as_f64().unwrap_or(0.0) as f32;
        }
        return Mat4::from_cols_array(&values);
    }
    let triple = |key: &str, default: Vec3| -> Vec3 {
        let Some(list) = node[key].as_array() else { return default };
        let at = |i: usize, d: f32| list.get(i).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d);
        Vec3::new(at(0, default.x), at(1, default.y), at(2, default.z))
    };
    let translation = triple("translation", Vec3::ZERO);
    let scale = triple("scale", Vec3::ONE);
    let rotation = match node["rotation"].as_array() {
        Some(r) if r.len() >= 4 => {
            let q = Quat::from_xyzw(
                r[0].as_f64().unwrap_or(0.0) as f32,
                r[1].as_f64().unwrap_or(0.0) as f32,
                r[2].as_f64().unwrap_or(0.0) as f32,
                r[3].as_f64().unwrap_or(1.0) as f32,
            );
            if q.length_squared() > 0.0 { q.normalize() } else { Quat::IDENTITY }
        }
        _ => Quat::IDENTITY,
    };
    Mat4::from_scale_rotation_translation(scale, rotation, translation)
}

/// Turn a triangle strip or fan's index list into a triangle list.
fn strip_indices(indices: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(indices.len().saturating_sub(2) * 3);
    for i in 2..indices.len() {
        if i % 2 == 0 {
            out.extend_from_slice(&[indices[i - 2], indices[i - 1], indices[i]]);
        } else {
            out.extend_from_slice(&[indices[i - 1], indices[i - 2], indices[i]]);
        }
    }
    out
}

fn fan_indices(indices: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(indices.len().saturating_sub(2) * 3);
    for i in 2..indices.len() {
        out.extend_from_slice(&[indices[0], indices[i - 1], indices[i]]);
    }
    out
}

/// Give each triangle corner its own vertex with the face normal (used when
/// the file has no NORMAL accessor). UVs follow their corner.
fn flat_corners(geometry: &Geometry) -> Geometry {
    let mut out = Geometry::new();
    let has_uvs = geometry.uvs.len() == geometry.positions.len();
    for triangle in geometry.indices.chunks_exact(3) {
        let [a, b, c] = [
            triangle[0] as usize,
            triangle[1] as usize,
            triangle[2] as usize,
        ];
        let (pa, pb, pc) = (
            geometry.positions[a],
            geometry.positions[b],
            geometry.positions[c],
        );
        let normal = (pb - pa).cross(pc - pa).normalize_or_zero();
        let base = out.positions.len() as u32;
        for vertex in [a, b, c] {
            out.positions.push(geometry.positions[vertex]);
            out.normals.push(normal);
            if has_uvs {
                out.uvs.push(geometry.uvs[vertex]);
            }
        }
        out.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    out
}

/// Every primitive of one glTF mesh as parts.
fn add_gltf_mesh(
    doc: &Json,
    bin: &[u8],
    path: &str,
    mesh: usize,
    name: &str,
    world: Mat4,
    out: &mut Vec<ImportedPart>,
) -> Result<(), String> {
    let Some(primitives) = doc["meshes"][mesh]["primitives"].as_array() else {
        return Ok(());
    };
    for (index, primitive) in primitives.iter().enumerate() {
        let mode = primitive["mode"].as_u64().unwrap_or(4);
        // Points and lines are not surfaces.
        if !(4..=6).contains(&mode) {
            continue;
        }
        let attributes = &primitive["attributes"];
        let Some(position) = attributes["POSITION"].as_u64() else {
            continue;
        };
        let positions = accessor_f64(doc, bin, position as usize, path)?;
        if positions.len() % 3 != 0 {
            return Err(format!("{path}: a POSITION accessor is not a VEC3"));
        }
        let mut geometry = Geometry::new();
        geometry.positions = positions
            .chunks_exact(3)
            .map(|c| Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32))
            .collect();
        let n = geometry.positions.len();
        if let Some(normal) = attributes["NORMAL"].as_u64() {
            let normals = accessor_f64(doc, bin, normal as usize, path)?;
            if normals.len() == n * 3 {
                geometry.normals = normals
                    .chunks_exact(3)
                    .map(|c| Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32))
                    .collect();
            }
        }
        if let Some(uv) = attributes["TEXCOORD_0"].as_u64() {
            let uvs = accessor_f64(doc, bin, uv as usize, path)?;
            if uvs.len() == n * 2 {
                geometry.uvs =
                    uvs.chunks_exact(2).map(|c| Vec2::new(c[0] as f32, c[1] as f32)).collect();
            }
        }
        let indices: Vec<u32> = match primitive["indices"].as_u64() {
            Some(accessor) => accessor_f64(doc, bin, accessor as usize, path)?
                .iter()
                .map(|x| *x as u32)
                .collect(),
            None => (0..n as u32).collect(),
        };
        if indices.iter().any(|&i| i as usize >= n) {
            return Err(format!("{path}: a primitive index is past its vertex list"));
        }
        geometry.indices = match mode {
            4 => indices,
            5 => strip_indices(&indices),
            _ => fan_indices(&indices),
        };
        if geometry.positions.is_empty() || geometry.indices.is_empty() {
            continue;
        }
        // No normals in the file: flat-shade, as the OBJ/STL readers do.
        if geometry.normals.len() != n {
            geometry = flat_corners(&geometry);
        }
        if world != Mat4::IDENTITY {
            geometry.transform(world);
        }
        for point in &mut geometry.positions {
            *point = zup(*point);
        }
        for normal in &mut geometry.normals {
            *normal = zup(*normal);
        }
        let part_name =
            if primitives.len() > 1 { format!("{name}_{index}") } else { name.to_string() };
        out.push(ImportedPart {
            name: part_name,
            geometry,
            material: gltf_material(doc, primitive["material"].as_u64()),
        });
    }
    Ok(())
}

/// The bobeRS material a glTF material maps to, reading the pbr factors and
/// the material extensions Bob's exporter writes.
fn gltf_material(doc: &Json, index: Option<u64>) -> Material {
    let mut material = Material::default();
    let Some(entry) = index.and_then(|i| doc["materials"].get(i as usize)) else {
        return material;
    };
    let pbr = &entry["pbrMetallicRoughness"];
    if let Some(factor) = pbr["baseColorFactor"].as_array() {
        let channel = |i: usize, default: f32| {
            factor.get(i).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(default)
        };
        material.color = linear_to_srgb(Vec3::new(channel(0, 1.0), channel(1, 1.0), channel(2, 1.0)));
        material.alpha = channel(3, 1.0).clamp(0.0, 1.0);
    } else {
        // glTF's default base colour is white.
        material.color = linear_to_srgb(Vec3::ONE);
    }
    if entry["alphaMode"].as_str() == Some("OPAQUE") {
        material.alpha = 1.0;
    }
    // The glTF defaults are 1 (a fully rough metal); our own exporter always
    // writes both factors.
    material.metallic = pbr["metallicFactor"].as_f64().map(|x| x as f32).unwrap_or(1.0);
    material.roughness = pbr["roughnessFactor"].as_f64().map(|x| x as f32).unwrap_or(1.0);
    if let Some(emissive) = entry["emissiveFactor"].as_array() {
        let channel = |i: usize| emissive.get(i).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        let e = Vec3::new(channel(0), channel(1), channel(2));
        if e != Vec3::ZERO {
            material.emissive = linear_to_srgb(e);
            material.emission = 1.0;
        }
    }
    let extensions = &entry["extensions"];
    if let Some(strength) = extensions["KHR_materials_emissive_strength"]["emissiveStrength"].as_f64()
    {
        material.emission = strength as f32;
    }
    if let Some(t) = extensions["KHR_materials_transmission"]["transmissionFactor"].as_f64() {
        material.transmission = t as f32;
    }
    if let Some(ior) = extensions["KHR_materials_ior"]["ior"].as_f64() {
        material.ior = ior as f32;
    }
    if !extensions["KHR_materials_clearcoat"].is_null() {
        if let Some(c) = extensions["KHR_materials_clearcoat"]["clearcoatFactor"].as_f64() {
            material.clearcoat = c as f32;
        }
        if let Some(r) = extensions["KHR_materials_clearcoat"]["clearcoatRoughnessFactor"].as_f64() {
            material.clearcoat_roughness = r as f32;
        }
    }
    if !extensions["KHR_materials_sheen"].is_null() {
        if let Some(tint) = extensions["KHR_materials_sheen"]["sheenColorFactor"].as_array() {
            let channel = |i: usize| tint.get(i).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            let c = Vec3::new(channel(0), channel(1), channel(2));
            material.sheen = c.max_element();
            if material.sheen > 0.0 {
                material.sheen_color = linear_to_srgb(c / material.sheen);
            }
        }
        if let Some(r) = extensions["KHR_materials_sheen"]["sheenRoughnessFactor"].as_f64() {
            material.sheen_roughness = r as f32;
        }
    }
    material
}

/// One bufferView's bytes and layout from the GLB's binary chunk.
fn view_bytes<'a>(
    doc: &Json,
    bin: &'a [u8],
    view_index: usize,
    path: &str,
) -> Result<(usize, Option<usize>), String> {
    let view = &doc["bufferViews"][view_index];
    if view.is_null() {
        return Err(format!("{path}: an accessor refers to a missing bufferView"));
    }
    let buffer = view["buffer"].as_u64().unwrap_or(0);
    if buffer != 0 {
        return Err(format!(
            "{path}: external buffers are not supported (buffer {buffer}); a GLB keeps its data in the binary chunk"
        ));
    }
    let offset = view["byteOffset"].as_u64().unwrap_or(0) as usize;
    let length = view["byteLength"].as_u64().unwrap_or(0) as usize;
    if offset + length > bin.len() {
        return Err(format!("{path}: a bufferView runs past the GLB's binary chunk"));
    }
    Ok((offset, view["byteStride"].as_u64().map(|s| s as usize)))
}

/// An accessor's components as f64, honouring componentType, byteStride and
/// `normalized`.
fn accessor_f64(doc: &Json, bin: &[u8], index: usize, path: &str) -> Result<Vec<f64>, String> {
    let Some(accessor) = doc["accessors"].get(index) else {
        return Err(format!("{path}: missing accessor {index}"));
    };
    if accessor.get("sparse").is_some() {
        return Err(format!("{path}: sparse accessors are not supported"));
    }
    let count = accessor["count"].as_u64().unwrap_or(0) as usize;
    let components = match accessor["type"].as_str() {
        Some("SCALAR") => 1,
        Some("VEC2") => 2,
        Some("VEC3") => 3,
        Some("VEC4") => 4,
        Some("MAT2") => 4,
        Some("MAT3") => 9,
        Some("MAT4") => 16,
        other => return Err(format!("{path}: unsupported accessor type {other:?}")),
    };
    let component = accessor["componentType"].as_u64().unwrap_or(0);
    let (size, read): (usize, fn(&[u8]) -> f64) = match component {
        5120 => (1, |b| b[0] as i8 as f64),
        5121 => (1, |b| b[0] as f64),
        5122 => (2, |b| i16::from_le_bytes([b[0], b[1]]) as f64),
        5123 => (2, |b| u16::from_le_bytes([b[0], b[1]]) as f64),
        5125 => (4, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64),
        5126 => (4, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64),
        other => return Err(format!("{path}: unsupported accessor componentType {other}")),
    };
    let mut values = vec![0.0f64; count * components];
    if let Some(view_index) = accessor["bufferView"].as_u64() {
        let (offset, stride) = view_bytes(doc, bin, view_index as usize, path)?;
        let start = offset + accessor["byteOffset"].as_u64().unwrap_or(0) as usize;
        let stride = stride.unwrap_or(components * size);
        for i in 0..count {
            for c in 0..components {
                let at = start + i * stride + c * size;
                if at + size > bin.len() {
                    return Err(format!("{path}: an accessor reads past the GLB's binary chunk"));
                }
                values[i * components + c] = read(&bin[at..at + size]);
            }
        }
    }
    if accessor["normalized"].as_bool().unwrap_or(false) {
        for value in &mut values {
            *value = match component {
                5120 => (*value / 127.0).max(-1.0),
                5121 => *value / 255.0,
                5122 => (*value / 32767.0).max(-1.0),
                5123 => *value / 65535.0,
                _ => *value,
            };
        }
    }
    Ok(values)
}

// ---------------------------------------------------------------------------
// 3MF (a zip of XML)
// ---------------------------------------------------------------------------

/// One XML tag from the small scanner 3MF needs.
struct XmlTag {
    name: String,
    attrs: Vec<(String, String)>,
    closing: bool,
}

impl XmlTag {
    fn attr(&self, name: &str) -> Option<&str> {
        self.attrs.iter().find(|(key, _)| key == name).map(|(_, value)| value.as_str())
    }
}

/// The local name of a possibly namespace-prefixed XML name.
fn local_name(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

/// Decode the XML entities a 3MF attribute can carry.
fn decode_entities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let tail = &rest[amp..];
        let Some(end) = tail.find(';') else {
            out.push_str(tail);
            return out;
        };
        let entity = &tail[1..end];
        match entity {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            other if other.starts_with("#x") || other.starts_with("#X") => {
                if let Some(c) = u32::from_str_radix(&other[2..], 16).ok().and_then(char::from_u32) {
                    out.push(c);
                }
            }
            other if other.starts_with('#') => {
                if let Some(c) = other[1..].parse::<u32>().ok().and_then(char::from_u32) {
                    out.push(c);
                }
            }
            other => {
                out.push('&');
                out.push_str(other);
                out.push(';');
            }
        }
        rest = &tail[end + 1..];
    }
    out.push_str(rest);
    out
}

/// The '>' that ends a tag, skipping quoted attribute values.
fn tag_end(text: &str) -> Option<usize> {
    let mut quote: Option<char> = None;
    for (i, c) in text.char_indices() {
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                }
            }
            None => match c {
                '"' | '\'' => quote = Some(c),
                '>' => return Some(i),
                _ => {}
            },
        }
    }
    None
}

/// Parse one tag's inside (`name attr="value" ... /`).
fn parse_tag(inner: &str) -> Result<XmlTag, String> {
    let mut inner = inner.trim();
    let closing = inner.starts_with('/');
    if closing {
        inner = inner[1..].trim_start();
    }
    if inner.ends_with('/') {
        inner = inner[..inner.len() - 1].trim_end();
    }
    let name_end = inner.find(|c: char| c.is_ascii_whitespace()).unwrap_or(inner.len());
    let name = local_name(&inner[..name_end]).to_string();
    if name.is_empty() {
        return Err("an XML tag has no name".into());
    }
    let mut attrs = Vec::new();
    let mut rest = &inner[name_end..];
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let eq = rest.find('=').ok_or_else(|| format!("XML attribute without '=' in <{name}>"))?;
        let key = rest[..eq].trim();
        let after = rest[eq + 1..].trim_start();
        let quote = after.chars().next().ok_or_else(|| format!("XML attribute {key} has no value"))?;
        if quote != '"' && quote != '\'' {
            return Err(format!("XML attribute {key} is not quoted"));
        }
        let value_end = after[1..]
            .find(quote)
            .ok_or_else(|| format!("XML attribute {key} has no closing quote"))?;
        attrs.push((
            local_name(key).to_string(),
            decode_entities(&after[1..1 + value_end]),
        ));
        rest = &after[2 + value_end..];
    }
    Ok(XmlTag { name, attrs, closing })
}

/// Every element tag of an XML document, in order (text, comments, CDATA,
/// processing instructions and the doctype are skipped).
fn xml_tags(text: &str) -> Result<Vec<XmlTag>, String> {
    let mut tags = Vec::new();
    let mut i = 0;
    while let Some(open) = text[i..].find('<') {
        let start = i + open;
        let rest = &text[start..];
        let skip = |prefix: &str, suffix: &str| -> Result<usize, String> {
            match rest.find(suffix) {
                Some(end) => Ok(start + end + suffix.len()),
                None => Err(format!("unterminated XML {prefix}")),
            }
        };
        if rest.starts_with("<!--") {
            i = skip("<!--", "-->")?;
        } else if rest.starts_with("<?") {
            i = skip("<?", "?>")?;
        } else if rest.starts_with("<![CDATA[") {
            i = skip("<![CDATA[", "]]>")?;
        } else if rest.starts_with("<!") {
            i = skip("<!", ">")?;
        } else {
            let end = tag_end(rest).ok_or_else(|| "an XML tag is not closed".to_string())?;
            tags.push(parse_tag(&rest[1..end])?);
            i = start + end + 1;
        }
    }
    Ok(tags)
}

/// A 3MF object: a mesh, a component list, or both.
#[derive(Default)]
struct Object3mf {
    name: String,
    mesh: Option<Mesh3mf>,
    components: Vec<(u32, Mat4)>,
    material: Option<(u32, usize)>,
}

/// A 3MF mesh: shared vertices and per-triangle vertex ids and material refs.
#[derive(Default)]
struct Mesh3mf {
    vertices: Vec<Vec3>,
    triangles: Vec<[u32; 3]>,
    materials: Vec<Option<(u32, usize)>>,
}

/// The metres in one 3MF unit.
fn unit_scale(unit: &str) -> f32 {
    match unit {
        "micron" => 1e-6,
        "millimeter" => 1e-3,
        "centimeter" => 1e-2,
        "inch" => 0.0254,
        "foot" => 0.3048,
        "meter" => 1.0,
        _ => 1e-3,
    }
}

/// A 3MF transform: 12 numbers of a 4x3 row-vector matrix
/// `m00 m01 m02 m10 m11 m12 m20 m21 m22 m30 m31 m32` (translation last).
/// Kept as a column-vector `Mat4` so `parent * child` composes the tree.
fn transform_3mf(text: &str) -> Option<Mat4> {
    let mut n = [0f32; 12];
    let mut count = 0;
    for (slot, word) in n.iter_mut().zip(text.split_whitespace()) {
        *slot = word.parse().ok()?;
        count += 1;
    }
    if count != 12 {
        return None;
    }
    Some(Mat4::from_cols(
        Vec4::new(n[0], n[1], n[2], 0.0),
        Vec4::new(n[3], n[4], n[5], 0.0),
        Vec4::new(n[6], n[7], n[8], 0.0),
        Vec4::new(n[9], n[10], n[11], 1.0),
    ))
}

/// A `#RRGGBB` or `#RRGGBBAA` colour as sRGB channels plus alpha.
fn hex_color(text: &str) -> Option<[f32; 4]> {
    let hex = text.trim().trim_start_matches('#');
    if hex.len() != 6 && hex.len() != 8 {
        return None;
    }
    let channel = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).ok().map(|c| c as f32 / 255.0);
    Some([
        channel(0)?,
        channel(2)?,
        channel(4)?,
        if hex.len() == 8 { channel(6)? } else { 1.0 },
    ])
}

/// Read a 3MF: the model part's objects and build tree, in metres.
fn read_3mf(data: &[u8], path: &str) -> Result<Vec<ImportedPart>, String> {
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(data))
        .map_err(|e| format!("{path}: not a 3MF (zip) file: {e}"))?;
    let names: Vec<String> =
        archive.file_names().filter_map(|n| n.ok()).map(|n| n.into_owned()).collect();
    // The model part: the .rels relationship, the usual path, or the first .model.
    let mut model_name: Option<String> = None;
    let mut rels_text = String::new();
    if let Ok(mut file) = archive.by_name("_rels/.rels") {
        file.read_to_string(&mut rels_text)
            .map_err(|e| format!("{path}: reading _rels/.rels: {e}"))?;
    }
    if !rels_text.is_empty() {
        if let Ok(tags) = xml_tags(&rels_text) {
            for tag in tags {
                if tag.name == "Relationship" && tag.attr("Type").is_some_and(|t| t.ends_with("/3dmodel"))
                {
                    if let Some(target) = tag.attr("Target") {
                        model_name = Some(target.trim_start_matches('/').to_string());
                    }
                }
            }
        }
    }
    let model_name = model_name
        .filter(|name| names.iter().any(|n| n == name))
        .or_else(|| {
            if names.iter().any(|n| n == "3D/3dmodel.model") {
                Some("3D/3dmodel.model".to_string())
            } else {
                names.iter().find(|n| n.to_ascii_lowercase().ends_with(".model")).cloned()
            }
        })
        .ok_or_else(|| format!("{path}: the 3MF has no model part (no .model entry)"))?;
    let mut text = String::new();
    archive
        .by_name(&model_name)
        .map_err(|e| format!("{path}: reading {model_name}: {e}"))?
        .read_to_string(&mut text)
        .map_err(|e| format!("{path}: reading {model_name}: {e}"))?;
    let tags = xml_tags(&text).map_err(|e| format!("{path}: {e}"))?;
    parse_3mf_model(&tags, path)
}

/// The material a 3MF `pid`/`pindex` reference names.
fn material_3mf(
    starts: &HashMap<u32, usize>,
    colors: &[[f32; 4]],
    reference: Option<(u32, usize)>,
) -> Material {
    let color = reference
        .and_then(|(pid, pindex)| starts.get(&pid).map(|start| start + pindex))
        .and_then(|index| colors.get(index));
    match color {
        Some(color) => Material {
            color: [color[0], color[1], color[2]],
            alpha: color[3],
            ..Material::default()
        },
        None => Material::default(),
    }
}

/// The `pid`/`pindex` (or `pid`/`p1`) pair of a tag.
fn material_ref(tag: &XmlTag, index_name: &str) -> Option<(u32, usize)> {
    let pid = tag.attr("pid")?.parse().ok()?;
    let pindex = tag.attr(index_name)?.parse().ok()?;
    Some((pid, pindex))
}

/// Parse the 3MF model XML into parts: every build item, with components
/// inlined and the unit converted to metres.
fn parse_3mf_model(tags: &[XmlTag], path: &str) -> Result<Vec<ImportedPart>, String> {
    let mut unit = 1e-3f32;
    let mut objects: HashMap<u32, Object3mf> = HashMap::new();
    let mut build: Vec<(u32, Mat4)> = Vec::new();
    let mut colors: Vec<[f32; 4]> = Vec::new();
    let mut starts: HashMap<u32, usize> = HashMap::new();
    let mut current_object: Option<u32> = None;
    let mut current_mesh: Option<Mesh3mf> = None;
    let mut current_base: Option<u32> = None;
    let (mut in_vertices, mut in_triangles, mut in_components, mut in_build) =
        (false, false, false, false);
    for tag in tags {
        match tag.name.as_str() {
            "model" if !tag.closing => {
                unit = unit_scale(tag.attr("unit").unwrap_or("millimeter"));
            }
            "basematerials" => {
                if tag.closing {
                    current_base = None;
                } else {
                    let id = tag.attr("id").and_then(|v| v.parse().ok());
                    if let Some(id) = id {
                        starts.insert(id, colors.len());
                        current_base = Some(id);
                    }
                }
            }
            "base" if !tag.closing => {
                if current_base.is_some() {
                    if let Some(color) = tag.attr("displaycolor").and_then(hex_color) {
                        colors.push(color);
                    }
                }
            }
            "object" => {
                if tag.closing {
                    current_object = None;
                } else {
                    let id: u32 = tag
                        .attr("id")
                        .and_then(|v| v.parse().ok())
                        .ok_or_else(|| format!("{path}: a 3MF object has no id"))?;
                    objects.insert(
                        id,
                        Object3mf {
                            name: tag.attr("name").unwrap_or("").to_string(),
                            material: material_ref(&tag, "pindex"),
                            ..Object3mf::default()
                        },
                    );
                    current_object = Some(id);
                }
            }
            "mesh" => {
                if tag.closing {
                    if let (Some(id), Some(mesh)) = (current_object, current_mesh.take()) {
                        if let Some(object) = objects.get_mut(&id) {
                            object.mesh = Some(mesh);
                        }
                    }
                } else {
                    current_mesh = Some(Mesh3mf::default());
                }
            }
            "vertices" => in_vertices = !tag.closing,
            "vertex" if !tag.closing && in_vertices => {
                let coordinate = |name: &str| -> Result<f32, String> {
                    tag.attr(name)
                        .and_then(|v| v.parse::<f32>().ok())
                        .ok_or_else(|| format!("{path}: a 3MF vertex has no {name}"))
                };
                if let Some(mesh) = &mut current_mesh {
                    mesh.vertices.push(Vec3::new(
                        coordinate("x")?,
                        coordinate("y")?,
                        coordinate("z")?,
                    ));
                }
            }
            "triangles" => in_triangles = !tag.closing,
            "triangle" if !tag.closing && in_triangles => {
                let corner = |name: &str| -> Result<u32, String> {
                    tag.attr(name)
                        .and_then(|v| v.parse::<u32>().ok())
                        .ok_or_else(|| format!("{path}: a 3MF triangle has no {name}"))
                };
                let v = [corner("v1")?, corner("v2")?, corner("v3")?];
                if let Some(mesh) = &mut current_mesh {
                    mesh.triangles.push(v);
                    mesh.materials.push(material_ref(&tag, "p1"));
                }
            }
            "components" => in_components = !tag.closing,
            "component" if !tag.closing && in_components => {
                let objectid = tag
                    .attr("objectid")
                    .and_then(|v| v.parse::<u32>().ok())
                    .ok_or_else(|| format!("{path}: a 3MF component has no objectid"))?;
                let transform = tag.attr("transform").and_then(transform_3mf).unwrap_or(Mat4::IDENTITY);
                if let Some(id) = current_object {
                    if let Some(object) = objects.get_mut(&id) {
                        object.components.push((objectid, transform));
                    }
                }
            }
            "build" => in_build = !tag.closing,
            "item" if !tag.closing && in_build => {
                let objectid = tag
                    .attr("objectid")
                    .and_then(|v| v.parse::<u32>().ok())
                    .ok_or_else(|| format!("{path}: a 3MF build item has no objectid"))?;
                let transform = tag.attr("transform").and_then(transform_3mf).unwrap_or(Mat4::IDENTITY);
                build.push((objectid, transform));
            }
            _ => {}
        }
    }
    let mut parts = Vec::new();
    let mut used_names: HashMap<String, usize> = HashMap::new();
    for (objectid, transform) in build {
        let before = parts.len();
        resolve_3mf(&objects, objectid, transform, unit, 0, &starts, &colors, &mut parts, path)?;
        for part in &mut parts[before..] {
            let count = used_names.entry(part.name.clone()).or_insert(0);
            if *count > 0 {
                part.name = format!("{}_{}", part.name, count);
            }
            *count += 1;
        }
    }
    Ok(parts)
}

/// Inline one 3MF object and its components into parts, applying the
/// build/component transforms and the unit.
#[allow(clippy::too_many_arguments)]
fn resolve_3mf(
    objects: &HashMap<u32, Object3mf>,
    id: u32,
    transform: Mat4,
    unit: f32,
    depth: usize,
    starts: &HashMap<u32, usize>,
    colors: &[[f32; 4]],
    out: &mut Vec<ImportedPart>,
    path: &str,
) -> Result<(), String> {
    if depth > 32 {
        return Err(format!("{path}: the 3MF component tree is too deep (a cycle?)"));
    }
    let object = objects
        .get(&id)
        .ok_or_else(|| format!("{path}: a build item or component refers to missing object {id}"))?;
    let name = if object.name.is_empty() { format!("object_{id}") } else { object.name.clone() };
    if let Some(mesh) = &object.mesh {
        let n = mesh.vertices.len();
        if mesh.triangles.iter().flatten().any(|&i| i as usize >= n) {
            return Err(format!("{path}: a 3MF triangle refers to a missing vertex"));
        }
        let mut geometry = Geometry::new();
        for [a, b, c] in &mesh.triangles {
            let (pa, pb, pc) = (mesh.vertices[*a as usize], mesh.vertices[*b as usize], mesh.vertices[*c as usize]);
            let normal = (pb - pa).cross(pc - pa).normalize_or_zero();
            let base = geometry.positions.len() as u32;
            geometry.positions.extend_from_slice(&[pa, pb, pc]);
            geometry.normals.extend_from_slice(&[normal, normal, normal]);
            geometry.indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
        if !geometry.indices.is_empty() {
            geometry.transform(Mat4::from_scale(Vec3::splat(unit)) * transform);
            let reference = object
                .material
                .or_else(|| mesh.materials.iter().flatten().next().copied());
            let material = material_3mf(starts, colors, reference);
            out.push(ImportedPart { name, geometry, material });
        }
    }
    for (child, local) in &object.components {
        resolve_3mf(
            objects,
            *child,
            transform * *local,
            unit,
            depth + 1,
            starts,
            colors,
            out,
            path,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::Part;
    use crate::export::glb as glb_export;
    use crate::export::obj;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("bobe-rs-import-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn obj_quads_and_negative_indices_load_a_closed_box() {
        // A unit box as 8 corners and 6 quads: outward winding, one face given
        // with negative indices and one token with texture/normal slots.
        let text = "\
# a box
v -0.5 -0.5 -0.5
v 0.5 -0.5 -0.5
v 0.5 0.5 -0.5
v -0.5 0.5 -0.5
v -0.5 -0.5 0.5
v 0.5 -0.5 0.5
v 0.5 0.5 0.5
v -0.5 0.5 0.5
vt 0 0
vn 0 0 1
f 4 3 2 1
f 5 6 7 8
f -8 -7 -3 -4
f 2/1/1 3/1/1 7/1/1 6/1/1
f 3 4 8 7
f 4 1 5 8
";
        let (verts, faces) = read_obj(text.as_bytes());
        assert_eq!(verts.len(), 8);
        assert_eq!(faces.len(), 6);
        let g = finish(verts, faces, "box.obj").unwrap();
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        assert!((s.volume - 1.0).abs() < 1e-5, "volume {}", s.volume);
        assert_eq!(s.bbox_min, Vec3::splat(-0.5));
        assert_eq!(s.bbox_max, Vec3::splat(0.5));
    }

    #[test]
    fn obj_round_trips_our_own_export() {
        let parts = vec![Part {
            name: Some("box".into()),
            geometry: geom::box_mesh(1.0, 2.0, 3.0, None),
            material: Material::default(),
            group: None,
            shared: None,
        }];
        let text = obj::export_obj(&parts);
        let (verts, faces) = read_obj(text.as_bytes());
        let g = finish(verts, faces, "box.obj").unwrap();
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert!((s.volume - 6.0).abs() < 1e-4, "volume {}", s.volume);
        assert_eq!(s.bbox_min, Vec3::new(-0.5, -1.0, -1.5));
        assert_eq!(s.bbox_max, Vec3::new(0.5, 1.0, 1.5));
    }

    #[test]
    fn obj_concave_ngon_ear_clips() {
        // An L outline extruded into a slab, as one 6-gon cap plus walls.
        let outline = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)];
        let g = geom::prism_mesh(&outline, 0.0, 0.5);
        let parts = vec![Part {
            name: Some("l".into()),
            geometry: g,
            material: Material::default(),
            group: None,
            shared: None,
        }];
        let text = obj::export_obj(&parts);
        let (verts, faces) = read_obj(text.as_bytes());
        let loaded = finish(verts, faces, "l.obj").unwrap();
        let s = loaded.stats();
        assert!(s.watertight(), "{s:?}");
        assert!((s.volume - 1.5).abs() < 1e-4, "volume {}", s.volume);
    }

    #[test]
    fn ascii_stl_reads_vertex_lines() {
        let text = "\
solid tri
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 0 1 0
    endloop
  endfacet
endsolid tri
";
        let (verts, faces) = read_stl(text.as_bytes());
        assert_eq!(verts.len(), 3);
        assert_eq!(faces.len(), 1);
        let g = finish(verts, faces, "tri.stl").unwrap();
        assert_eq!(g.triangle_count(), 1);
        // A single triangle is open.
        assert!(!g.stats().watertight());
    }

    #[test]
    fn binary_stl_reads_50_byte_records() {
        let mut bytes = vec![0u8; 80];
        bytes[0..5].copy_from_slice(b"solid"); // a binary file may still say solid
        bytes.extend_from_slice(&1u32.to_le_bytes());
        let mut record = Vec::new();
        record.extend_from_slice(&[0.0f32; 3].map(|x| x.to_le_bytes()).concat());
        for corner in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            record.extend_from_slice(&corner.map(|x| x.to_le_bytes()).concat());
        }
        record.extend_from_slice(&[0u8; 2]);
        bytes.extend_from_slice(&record);
        let (verts, faces) = read_stl(&bytes);
        assert_eq!(verts.len(), 3);
        assert_eq!(faces, vec![vec![0, 1, 2]]);
        assert_eq!(verts[1], Vec3::new(1.0, 0.0, 0.0));
    }

    #[test]
    fn load_mesh_reads_files_and_rejects_bad_input() {
        let path = scratch("tri.obj");
        std::fs::write(&path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        let g = load_mesh(path.to_str().unwrap()).unwrap();
        assert_eq!(g.triangle_count(), 1);
        assert_eq!(g.vertex_count(), 3);

        let missing = load_mesh("no such file.obj").unwrap_err();
        assert!(missing.contains("reading no such file.obj"), "{missing}");

        let bad_ext = scratch("mesh.ply");
        std::fs::write(&bad_ext, b"ply").unwrap();
        assert!(load_mesh(bad_ext.to_str().unwrap()).unwrap_err().contains("unsupported mesh format"));

        let bad_face = scratch("bad.obj");
        std::fs::write(&bad_face, "v 0 0 0\nv 1 0 0\nf 1 2 9\n").unwrap();
        let error = load_mesh(bad_face.to_str().unwrap()).unwrap_err();
        assert!(error.contains("a face refers to a missing vertex"), "{error}");

        let nan = scratch("nan.obj");
        std::fs::write(&nan, "v 0 0 nan\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        let error = load_mesh(nan.to_str().unwrap()).unwrap_err();
        assert!(error.contains("finite numbers"), "{error}");
        // The scratch folder is shared with the other tests running in
        // parallel, so only this test's files are removed.
        for name in ["tri.obj", "mesh.ply", "bad.obj", "nan.obj"] {
            std::fs::remove_file(scratch(name)).ok();
        }
    }

    #[test]
    fn weld_joins_close_points_and_scales_with_the_model() {
        let (remap, welded) = weld(&[Vec3::ZERO, Vec3::new(1e-7, 0.0, 0.0), Vec3::X], 1e-6);
        assert_eq!(remap, [0, 0, 1]);
        assert_eq!(welded.len(), 2);
        // A 1 km model welds at a metre-scale tolerance, as Bob's scaled eps does.
        let positions = [Vec3::ZERO, Vec3::new(500.0, 0.0, 0.0), Vec3::new(1000.0, 0.0, 0.0)];
        let eps = weld_eps(&positions);
        assert!((eps - 1e-3).abs() < 1e-9, "eps {eps}");
    }

    // -------------------------------------------------------------- GLB

    /// A GLB container around a JSON document and a BIN chunk, as the
    /// exporter writes it.
    fn glb_container(document: &Json, bin: &[u8]) -> Vec<u8> {
        let mut json = serde_json::to_vec(document).unwrap();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let mut bin = bin.to_vec();
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let total = 12 + 8 + json.len() + 8 + bin.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(&GLB_JSON_CHUNK.to_le_bytes());
        out.extend_from_slice(&json);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&GLB_BIN_CHUNK.to_le_bytes());
        out.extend_from_slice(&bin);
        out
    }

    fn write_scratch(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = scratch(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn glb_round_trips_our_own_export_exactly() {
        use crate::eval::SharedMesh;
        // Two boxes of one material, the second an inst copy placed by a node
        // matrix (the exporter's shared-mesh path).
        let geometry = geom::box_mesh(1.0, 2.0, 3.0, Some(0.0));
        let material = Material {
            color: [0.8, 0.2, 0.1],
            metallic: 0.6,
            roughness: 0.3,
            ..Material::default()
        };
        let first = Part {
            name: Some("box".into()),
            geometry: geometry.clone(),
            material: material.clone(),
            group: None,
            shared: Some(SharedMesh { id: 1, transform: Mat4::IDENTITY }),
        };
        let second = Part {
            name: Some("copy".into()),
            geometry: geometry.clone(),
            material: material.clone(),
            group: None,
            shared: Some(SharedMesh {
                id: 1,
                transform: Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0)),
            }),
        };
        let bytes = glb_export::export_glb(&[first.clone(), second]);
        let path = write_scratch("roundtrip.glb", &bytes);
        let parts = load_parts(path.to_str().unwrap()).unwrap();
        assert_eq!(parts.len(), 2, "one part per node");
        // The first copy round-trips exactly: the Y-up turn is a component
        // move and its inverse is exact.
        assert_eq!(parts[0].name, "box");
        assert_eq!(parts[0].geometry.positions, geometry.positions);
        assert_eq!(parts[0].geometry.normals, geometry.normals);
        assert_eq!(parts[0].geometry.indices, geometry.indices);
        // The inst copy shares the mesh and is placed by +1 in x.
        assert_eq!(parts[1].name, "copy");
        assert_eq!(parts[1].geometry.indices, geometry.indices);
        for (a, b) in parts[1].geometry.positions.iter().zip(&geometry.positions) {
            let want = Vec3::new(b.x + 1.0, b.y, b.z);
            assert!((*a - want).length() < 1e-5, "{a:?} != {want:?}");
        }
        // The material fields the GLB carries come back.
        for part in &parts {
            assert!((part.material.color[0] - material.color[0]).abs() < 1e-6, "{:?}", part.material.color);
            assert!((part.material.color[1] - material.color[1]).abs() < 1e-6);
            assert!((part.material.color[2] - material.color[2]).abs() < 1e-6);
            assert_eq!(part.material.metallic, material.metallic);
            assert_eq!(part.material.roughness, material.roughness);
        }
        // The merged geometry loads through load() as two boxes.
        let merged = load_mesh(path.to_str().unwrap()).unwrap();
        assert_eq!(merged.triangle_count(), geometry.triangle_count() * 2);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn glb_material_extensions_round_trip() {
        let material = Material {
            alpha: 0.5,
            emissive: [1.0, 0.5, 0.0],
            emission: 3.0,
            transmission: 0.8,
            ior: 1.4,
            clearcoat: 0.6,
            clearcoat_roughness: 0.1,
            ..Material::default()
        };
        let part = Part {
            name: Some("glass".into()),
            geometry: geom::box_mesh(1.0, 1.0, 1.0, None),
            material,
            group: None,
            shared: None,
        };
        let bytes = glb_export::export_glb(&[part]);
        let path = write_scratch("material.glb", &bytes);
        let parts = load_parts(path.to_str().unwrap()).unwrap();
        let m = &parts[0].material;
        assert!((m.alpha - 0.5).abs() < 1e-6, "{}", m.alpha);
        assert!((m.emission - 3.0).abs() < 1e-6, "{}", m.emission);
        assert!((m.transmission - 0.8).abs() < 1e-6);
        assert!((m.ior - 1.4).abs() < 1e-6);
        assert!((m.clearcoat - 0.6).abs() < 1e-6);
        assert!((m.clearcoat_roughness - 0.1).abs() < 1e-6);
        assert!((m.emissive[0] - 1.0).abs() < 1e-5, "{:?}", m.emissive);
        assert!((m.emissive[1] - 0.5).abs() < 1e-5, "{:?}", m.emissive);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn glb_group_nodes_place_their_parts() {
        let mut arm = Part {
            name: Some("arm".into()),
            geometry: geom::box_mesh(1.0, 1.0, 1.0, Some(0.0)),
            material: Material::default(),
            group: Some("arm".into()),
            shared: None,
        };
        let mut hand = Part {
            name: Some("hand".into()),
            geometry: geom::box_mesh(1.0, 1.0, 1.0, Some(2.0)),
            material: Material::default(),
            group: Some("arm/hand".into()),
            shared: None,
        };
        let pivots = vec![
            ("arm".to_string(), Vec3::new(0.0, 0.0, 1.0)),
            ("arm/hand".to_string(), Vec3::new(0.0, 0.0, 3.0)),
        ];
        arm.group = Some("arm".into());
        hand.group = Some("arm/hand".into());
        let bytes = glb_export::export_glb_scene(&[arm, hand], &pivots);
        let path = write_scratch("groups.glb", &bytes);
        let parts = load_parts(path.to_str().unwrap()).unwrap();
        assert_eq!(parts.len(), 2);
        // The hand box spans z 2..3 and lives under pivots 1 and 3: the node
        // chain puts it back where it was (tolerance for the matrix product).
        let hand = parts.iter().find(|p| p.name == "hand").unwrap();
        let (lo, hi) = hand.geometry.bounds().unwrap();
        assert!((lo - Vec3::new(-0.5, -0.5, 2.0)).length() < 1e-5, "{lo:?}");
        assert!((hi - Vec3::new(0.5, 0.5, 3.0)).length() < 1e-5, "{hi:?}");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn glb_reads_a_foreign_file_with_trs_nodes_and_materials() {
        // One node (translation) whose child scales a mesh with an indexed
        // primitive (material) and a non-indexed strip without normals.
        let mut bin: Vec<u8> = Vec::new();
        let push_f32 = |bin: &mut Vec<u8>, values: &[f32]| {
            for v in values {
                bin.extend_from_slice(&v.to_le_bytes());
            }
        };
        let pos_offset = bin.len();
        push_f32(&mut bin, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let pos_len = bin.len() - pos_offset;
        let idx_offset = bin.len();
        for index in [0u16, 1, 2] {
            bin.extend_from_slice(&index.to_le_bytes());
        }
        let strip_offset = bin.len();
        push_f32(&mut bin, &[
            0.0, 0.0, 0.0, //
            1.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, //
            1.0, 1.0, 0.0,
        ]);
        let strip_len = bin.len() - strip_offset;
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let document = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [
                { "name": "root", "translation": [1.0, 2.0, 3.0], "children": [1] },
                { "name": "child", "scale": [2.0, 2.0, 2.0], "mesh": 0 },
            ],
            "meshes": [{ "primitives": [
                {
                    "attributes": { "POSITION": 0 },
                    "indices": 1,
                    "material": 0,
                },
                {
                    "attributes": { "POSITION": 2 },
                    "mode": 5,
                },
            ] }],
            "materials": [{
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.5, 0.25, 0.125, 0.5],
                    "metallicFactor": 0.25,
                    "roughnessFactor": 0.75,
                },
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" },
                { "bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC3" },
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos_offset, "byteLength": pos_len },
                { "buffer": 0, "byteOffset": idx_offset, "byteLength": 6 },
                { "buffer": 0, "byteOffset": strip_offset, "byteLength": strip_len },
            ],
            "buffers": [{ "byteLength": bin.len() }],
        });
        let bytes = glb_container(&document, &bin);
        let path = write_scratch("foreign.glb", &bytes);
        let parts = load_parts(path.to_str().unwrap()).unwrap();
        assert_eq!(parts.len(), 2, "{parts:?}");
        // The indexed triangle: (0,0,0), (1,0,0), (0,1,0) scaled 2, moved
        // (1,2,3), then Y-up -> Z-up: (x, -z, y).
        assert_eq!(parts[0].name, "child_0");
        let want = [Vec3::new(1.0, -3.0, 2.0), Vec3::new(3.0, -3.0, 2.0), Vec3::new(1.0, -3.0, 4.0)];
        for (a, b) in parts[0].geometry.positions.iter().zip(&want) {
            assert!((*a - *b).length() < 1e-6, "{a:?} != {b:?}");
        }
        let material = &parts[0].material;
        let srgb = linear_to_srgb(Vec3::new(0.5, 0.25, 0.125));
        assert!((material.color[0] - srgb[0]).abs() < 1e-6);
        assert!((material.alpha - 0.5).abs() < 1e-6);
        assert_eq!(material.metallic, 0.25);
        assert_eq!(material.roughness, 0.75);
        // The strip without normals: 4 vertices -> 2 flat-shaded triangles.
        assert_eq!(parts[1].name, "child_1");
        assert_eq!(parts[1].geometry.triangle_count(), 2);
        assert_eq!(parts[1].geometry.normals.len(), 6);
        assert!(parts[1].geometry.normals.iter().all(|n| (n.length() - 1.0).abs() < 1e-5));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn glb_refuses_bad_containers_and_accessors() {
        assert!(read_glb(b"nope", "x.glb").unwrap_err().contains("not a GLB"));
        let mut truncated = glb_container(&serde_json::json!({ "asset": { "version": "2.0" } }), &[]);
        truncated.truncate(truncated.len() - 4);
        // The header still claims the full length.
        let length_at = u32::from_le_bytes(truncated[8..12].try_into().unwrap());
        truncated[8..12].copy_from_slice(&(length_at + 4).to_le_bytes());
        assert!(read_glb(&truncated, "x.glb").unwrap_err().contains("truncated"));
        // An accessor pointing at an external buffer.
        let document = serde_json::json!({
            "asset": { "version": "2.0" },
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
            "bufferViews": [{ "buffer": 1, "byteLength": 36 }],
            "buffers": [{ "byteLength": 0 }, { "byteLength": 36, "uri": "x.bin" }],
        });
        let error = read_glb(&glb_container(&document, &[]), "x.glb").unwrap_err();
        assert!(error.contains("external buffers"), "{error}");
    }

    // -------------------------------------------------------------- 3MF

    fn zip_3mf(files: &[(&str, &[u8])]) -> Vec<u8> {
        use std::io::Write;
        let mut buffer = std::io::Cursor::new(Vec::new());
        {
            let mut writer = zip::ZipWriter::new(&mut buffer);
            let options = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            for (name, data) in files {
                writer.start_file(*name, options).unwrap();
                writer.write_all(data).unwrap();
            }
            writer.finish().unwrap();
        }
        buffer.into_inner()
    }

    /// A unit cube (1 mm cube) as 8 corners and 12 outward triangles.
    const CUBE_3MF: &str = r#"
      <mesh>
        <vertices>
          <vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/>
          <vertex x="1" y="1" z="0"/><vertex x="0" y="1" z="0"/>
          <vertex x="0" y="0" z="1"/><vertex x="1" y="0" z="1"/>
          <vertex x="1" y="1" z="1"/><vertex x="0" y="1" z="1"/>
        </vertices>
        <triangles>
          <triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="3" v3="2"/>
          <triangle v1="4" v2="5" v3="6"/><triangle v1="4" v2="6" v3="7"/>
          <triangle v1="0" v2="1" v3="5"/><triangle v1="0" v2="5" v3="4"/>
          <triangle v1="1" v2="2" v3="6"/><triangle v1="1" v2="6" v3="5"/>
          <triangle v1="2" v2="3" v3="7"/><triangle v1="2" v2="7" v3="6"/>
          <triangle v1="3" v2="0" v3="4"/><triangle v1="3" v2="4" v3="7"/>
        </triangles>
      </mesh>
    "#;

    fn model_3mf(resources: &str, build: &str) -> String {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>{resources}</resources>
  <build>{build}</build>
</model>"#
        )
    }

    fn read_3mf_model(xml: &str) -> Result<Vec<ImportedPart>, String> {
        let bytes = zip_3mf(&[
            ("[Content_Types].xml", b"<?xml version=\"1.0\"?><Types/>"),
            (
                "_rels/.rels",
                br#"<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>"#,
            ),
            ("3D/3dmodel.model", xml.as_bytes()),
        ]);
        read_3mf(&bytes, "test.3mf")
    }

    #[test]
    fn three_mf_reads_a_build_tree_in_metres() {
        let resources = format!(
            r#"<basematerials id="5"><base name="Red" displaycolor='#FF0000FF'/></basematerials>
               <object id="1" type="model" name="cube" pid="5" pindex="0">{CUBE_3MF}</object>
               <object id="2" type="model"><components>
                 <component objectid="1" transform="1 0 0 0 1 0 0 0 1 10 0 0"/>
               </components></object>"#
        );
        let build = r#"<item objectid="2"/><item objectid="1" transform="1 0 0 0 1 0 0 0 1 0 0 20"/>"#;
        let parts = read_3mf_model(&model_3mf(&resources, build)).unwrap();
        assert_eq!(parts.len(), 2);
        // A 1 mm cube, in metres, at the component's +10 mm x.
        let (lo, hi) = parts[0].geometry.bounds().unwrap();
        assert!((lo - Vec3::new(0.010, 0.0, 0.0)).length() < 1e-7, "{lo:?}");
        assert!((hi - Vec3::new(0.011, 0.001, 0.001)).length() < 1e-7, "{hi:?}");
        let stats = parts[0].geometry.stats();
        assert!(stats.watertight(), "{stats:?}");
        assert!((stats.volume - 1e-9).abs() < 1e-15, "volume {}", stats.volume);
        assert!((parts[0].material.color[0] - 1.0).abs() < 1e-6);
        assert_eq!(parts[0].material.color[1], 0.0);
        // The second build item is the same cube 20 mm up.
        let (lo, _) = parts[1].geometry.bounds().unwrap();
        assert!((lo.z - 0.020).abs() < 1e-7, "{lo:?}");
        // Names: the object's, with a suffix on a repeat.
        assert_eq!(parts[0].name, "cube");
        assert_eq!(parts[1].name, "cube_1");
    }

    #[test]
    fn three_mf_honours_units_and_rejects_bad_archives() {
        let resources = r#"<object id="1" type="model"><mesh>
            <vertices><vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/></vertices>
            <triangles><triangle v1="0" v2="1" v3="2"/></triangles>
        </mesh></object>"#;
        let xml = model_3mf(resources, r#"<item objectid="1"/>"#).replace(
            r#"unit="millimeter""#,
            r#"unit="meter""#,
        );
        let parts = read_3mf_model(&xml).unwrap();
        assert_eq!(parts.len(), 1);
        let (_, hi) = parts[0].geometry.bounds().unwrap();
        assert!((hi - Vec3::new(1.0, 1.0, 0.0)).length() < 1e-6, "{hi:?}");

        assert!(read_3mf(b"not a zip", "x.3mf").unwrap_err().contains("not a 3MF"));
        let empty = zip_3mf(&[("readme.txt", b"nothing")]);
        let error = read_3mf(&empty, "x.3mf").unwrap_err();
        assert!(error.contains("no model part"), "{error}");
    }

    // -------------------------------------------------------------- STEP

    #[test]
    fn step_is_refused_with_the_reason() {
        let path = write_scratch("part.step", b"ISO-10303-21;\nEND-ISO-10303-21;");
        let error = load_parts(path.to_str().unwrap()).unwrap_err();
        assert!(error.contains("CAD"), "{error}");
        assert!(error.contains("STEP"), "{error}");
        assert!(error.contains("GLB, 3MF, OBJ or STL"), "{error}");
        // .stp too, and through load().
        let path = write_scratch("part.stp", b"ISO-10303-21;");
        assert!(load_mesh(path.to_str().unwrap()).unwrap_err().contains("CAD"));
        std::fs::remove_file(&path).ok();
    }
}
