//! Binary glTF 2.0 (GLB) export.
//!
//! Bob works in metres with Z up; glTF is Y up, so positions and normals are
//! rotated -90 degrees about X on the way out (Blender rotates them back on
//! import). Each part becomes one node/mesh with a metallic-roughness material.
//!
//! `group("arm/hand", [...], pivot=)` tags parts with a group path. Those
//! paths become real glTF nodes - one per path segment, parents first - with
//! the pivot as the node origin, exactly as Bob's exporter builds them: a
//! grouped part's mesh vertices are written around the group origin and the
//! group node chain translates them back into place. `inst` copies carry a
//! shared mesh id, so one copy's mesh data serves them all and each copy is a
//! node with its own transform.

use std::collections::HashMap;

use glam::{Mat4, Vec3};
use serde_json::{json, Value as Json};

use crate::anim::Skin;
use crate::eval::{Material, Part};

const JSON_CHUNK: u32 = 0x4E4F_534A; // "JSON"
const BIN_CHUNK: u32 = 0x004E_4942; // "BIN\0"

/// Z up -> glTF's Y up: (x, y, z) -> (x, z, -y).
fn yup(point: Vec3) -> Vec3 {
    Vec3::new(point.x, point.z, -point.y)
}

/// The same turn as a matrix, for conjugating node transforms.
fn yup_matrix() -> Mat4 {
    Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2)
}

/// The path above group `g` ("a" for "a/b", "" for "a").
fn parent(group: &str) -> &str {
    match group.rfind('/') {
        Some(index) => &group[..index],
        None => "",
    }
}

/// Where group `g` has its origin: the last pivot= given to it or, failing
/// that, to the nearest group above it (Bob's `origin`).
fn origin(pivots: &[(String, Vec3)], group: &str) -> Vec3 {
    let mut best = (0usize, Vec3::ZERO);
    for (path, pivot) in pivots {
        let n = path.len();
        if n >= best.0
            && group.as_bytes().get(..n) == Some(path.as_bytes())
            && group.as_bytes().get(n).is_none_or(|c| *c == b'/')
        {
            best = (n, *pivot);
        }
    }
    best.1
}

/// Write parts as a GLB byte container.
pub fn export_glb(parts: &[Part]) -> Vec<u8> {
    export_glb_scene(parts, &[])
}

/// Write parts as a GLB, with the group pivots from `group(..., pivot=)`.
pub fn export_glb_scene(parts: &[Part], pivots: &[(String, Vec3)]) -> Vec<u8> {
    export_glb_scene_with_skin(parts, pivots, None)
}

/// Write parts as a GLB, with the group pivots from `group(..., pivot=)` and,
/// when `skin` is given, a glTF skin: the rig's joint nodes become an
/// armature (joint list + inverse bind matrices) and each body part carries
/// `JOINTS_0`/`WEIGHTS_0` (rigid, one joint per part), so Blender imports it
/// as a skinned mesh on a real armature.
///
/// A skinned part's mesh is written in world space and its node is a scene
/// root: glTF ignores the transform of a node holding a skinned mesh, so a
/// mesh left under its joint would not deform at all.
pub fn export_glb_scene_with_skin(
    parts: &[Part],
    pivots: &[(String, Vec3)],
    skin: Option<&Skin>,
) -> Vec<u8> {
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views: Vec<Json> = Vec::new();
    let mut accessors: Vec<Json> = Vec::new();
    let mut meshes: Vec<Json> = Vec::new();
    let mut nodes: Vec<Json> = Vec::new();
    let mut materials: Vec<Json> = Vec::new();
    let mut material_slots: Vec<Material> = Vec::new();
    // Embedded colour maps: one glTF image/texture per distinct PNG path.
    let mut images: Vec<Json> = Vec::new();
    let mut textures: Vec<Json> = Vec::new();
    let mut texture_slots: HashMap<String, usize> = HashMap::new();
    // Shared mesh id -> (mesh index, transform of the first copy that wrote it).
    let mut shared_meshes: HashMap<u64, (usize, Mat4)> = HashMap::new();
    let mut node_of_part: Vec<usize> = Vec::with_capacity(parts.len());
    // Joint group path -> index in the skin's joint list (vertex group id).
    let mut joint_slot: HashMap<&str, u16> = HashMap::new();
    if let Some(skin) = skin {
        for path in &skin.joints {
            joint_slot.insert(path.as_str(), joint_slot.len() as u16);
        }
    }
    let mut skinned_part: Vec<bool> = vec![false; parts.len()];

    for (index, part) in parts.iter().enumerate() {
        let name = part.display_name(index);
        let group = part.group.as_deref().unwrap_or("");
        let pivot = origin(pivots, group);
        let skinned_joint = skin.and_then(|skin| skin.joint_of(&name));
        skinned_part[index] = skinned_joint.is_some();
        let mut node = json!({ "name": name });
        let mut matrix: Option<Mat4> = None;
        let mut mesh_index: Option<usize> = None;

        if let Some(shared) = &part.shared {
            if let Some((first_mesh, first_transform)) = shared_meshes.get(&shared.id) {
                // The mesh holds the first copy's geometry: place this copy by
                // the ratio of the two transforms, then undo the group origin
                // the parent node chain adds back.
                let relative = shared.transform * first_transform.inverse();
                let placed = Mat4::from_translation(-yup(pivot))
                    * yup_matrix()
                    * relative
                    * yup_matrix().inverse();
                if placed != Mat4::IDENTITY {
                    matrix = Some(placed);
                }
                mesh_index = Some(*first_mesh);
            }
        }

        if mesh_index.is_none() && !part.geometry.indices.is_empty() {
            // A grouped part's mesh is written around its group's origin; a
            // shared mesh keeps world coordinates (the node matrix places
            // it), and a skinned part must be in world space too (its node
            // transform is ignored by the skin).
            let shift =
                if part.shared.is_some() || skinned_joint.is_some() { Vec3::ZERO } else { pivot };
            let positions: Vec<[f32; 3]> =
                part.geometry.positions.iter().map(|p| yup(*p - shift).to_array()).collect();
            let normals: Vec<[f32; 3]> =
                part.geometry.normals.iter().map(|n| yup(*n).to_array()).collect();

            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for position in &positions {
                for axis in 0..3 {
                    min[axis] = min[axis].min(position[axis]);
                    max[axis] = max[axis].max(position[axis]);
                }
            }

            let position_accessor =
                push_vec3(&mut bin, &mut buffer_views, &mut accessors, &positions, Some((min, max)));
            let normal_accessor =
                push_vec3(&mut bin, &mut buffer_views, &mut accessors, &normals, None);
            let index_accessor =
                push_indices(&mut bin, &mut buffer_views, &mut accessors, &part.geometry.indices);
            let mut attributes = json!({
                "POSITION": position_accessor,
                "NORMAL": normal_accessor,
            });
            // A textured part also carries its texture coordinates: the
            // geometry's UV channel, or box projection when a boolean
            // rebuilt the mesh without one.
            if part.material.texture.is_some() && !positions.is_empty() {
                let uvs: Vec<[f32; 2]> =
                    if part.geometry.uvs.len() == part.geometry.positions.len() {
                        part.geometry.uvs.iter().map(|uv| uv.to_array()).collect()
                    } else {
                        part.geometry
                            .positions
                            .iter()
                            .zip(&part.geometry.normals)
                            .map(|(p, n)| crate::geom::box_uv(*p, *n).to_array())
                            .collect()
                    };
                let uv_accessor =
                    push_vec2(&mut bin, &mut buffer_views, &mut accessors, &uvs);
                attributes["TEXCOORD_0"] = json!(uv_accessor);
            }
            if let Some(joint) = skinned_joint {
                // A blocky body part is rigid: every vertex follows its joint
                // with weight 1.
                let (joints, weights) = push_skin_attributes(
                    &mut bin,
                    &mut buffer_views,
                    &mut accessors,
                    joint_slot[joint] as u32,
                    part.geometry.positions.len(),
                );
                attributes["JOINTS_0"] = json!(joints);
                attributes["WEIGHTS_0"] = json!(weights);
                node["skin"] = json!(0);
            }

            // One material per distinct colour/finish; parts share them.
            let material = &part.material;
            let slot = match material_slots.iter().position(|m| m == material) {
                Some(slot) => slot,
                None => {
                    material_slots.push(material.clone());
                    let mut pbr = json!({
                        "baseColorFactor": [
                            srgb_to_linear(material.color[0]),
                            srgb_to_linear(material.color[1]),
                            srgb_to_linear(material.color[2]),
                            1.0,
                        ],
                        "metallicFactor": material.metallic,
                        "roughnessFactor": material.roughness,
                    });
                    if let Some(path) = &material.texture {
                        match embed_texture(
                            path,
                            &mut bin,
                            &mut buffer_views,
                            &mut images,
                            &mut textures,
                            &mut texture_slots,
                        ) {
                            Ok(index) => pbr["baseColorTexture"] = json!({ "index": index }),
                            Err(error) => eprintln!("warning: {error}; the GLB keeps the flat colour"),
                        }
                    }
                    materials.push(json!({
                        "name": format!("material_{}", material_slots.len() - 1),
                        "pbrMetallicRoughness": pbr,
                        "doubleSided": true,
                    }));
                    material_slots.len() - 1
                }
            };

            meshes.push(json!({
                "name": name,
                "primitives": [{
                    "attributes": attributes,
                    "indices": index_accessor,
                    "material": slot,
                }],
            }));
            let written = meshes.len() - 1;
            mesh_index = Some(written);
            if let Some(shared) = &part.shared {
                shared_meshes.insert(shared.id, (written, shared.transform));
            }
        }

        // glTF forbids empty accessors: an empty part (a boolean that made
        // nothing) is a bare named node, as in Bob.
        if let Some(index) = mesh_index {
            node["mesh"] = json!(index);
        }
        if let Some(matrix) = matrix {
            node["matrix"] =
                json!(matrix.to_cols_array().iter().map(|v| *v as f64).collect::<Vec<_>>());
        }
        node_of_part.push(nodes.len());
        nodes.push(node);
    }

    // Group nodes: one per path and each of its parents, parents first.
    let mut paths: Vec<String> = Vec::new();
    for part in parts {
        let Some(group) = &part.group else { continue };
        for i in 1..=group.len() {
            if (i == group.len() || group.as_bytes()[i] == b'/') && !paths.iter().any(|p| p == &group[..i]) {
                paths.push(group[..i].to_string());
            }
        }
    }
    let group_base = nodes.len();
    for group in &paths {
        let above = parent(group);
        let segment = group[above.len()..].trim_start_matches('/');
        let mut children: Vec<usize> = Vec::new();
        for (index, part) in parts.iter().enumerate() {
            if part.group.as_deref() == Some(group.as_str()) && !skinned_part[index] {
                children.push(node_of_part[index]);
            }
        }
        for (i, path) in paths.iter().enumerate() {
            if parent(path) == group {
                children.push(group_base + i);
            }
        }
        let translation = yup(origin(pivots, group) - origin(pivots, above));
        nodes.push(json!({
            "name": segment,
            "translation": [translation.x as f64, translation.y as f64, translation.z as f64],
            "children": children,
        }));
    }

    // Roots: ungrouped parts, skinned parts (their node transform is ignored,
    // so they sit outside the skeleton), then top-level group nodes.
    let mut roots: Vec<usize> = Vec::new();
    for (index, part) in parts.iter().enumerate() {
        if part.group.is_none() || skinned_part[index] {
            roots.push(node_of_part[index]);
        }
    }
    for (i, path) in paths.iter().enumerate() {
        if parent(path).is_empty() {
            roots.push(group_base + i);
        }
    }

    // The skin: the rig's joint nodes (already written as the group chain)
    // plus an inverse bind matrix per joint. The joints are translation-only,
    // so a bind matrix is the joint's global pivot.
    let mut skins: Vec<Json> = Vec::new();
    if let Some(skin) = skin {
        if !skin.joints.is_empty() {
            let mut joints: Vec<usize> = Vec::new();
            let mut bind: Vec<[f32; 16]> = Vec::new();
            for path in &skin.joints {
                let Some(i) = paths.iter().position(|p| p == path) else { continue };
                joints.push(group_base + i);
                bind.push(Mat4::from_translation(-yup(origin(pivots, path))).to_cols_array());
            }
            let accessor = push_mat4(&mut bin, &mut buffer_views, &mut accessors, &bind);
            skins.push(json!({
                "name": skin.root.split('/').next().unwrap_or("Skin"),
                "joints": joints,
                "inverseBindMatrices": accessor,
                "skeleton": joints.first().copied(),
            }));
        }
    }

    let buffer_length = bin.len();
    let mut document = json!({
        "asset": { "version": "2.0", "generator": format!("bobeRS {}", env!("CARGO_PKG_VERSION")) },
        "scene": 0,
        "scenes": [{ "nodes": roots }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{ "byteLength": buffer_length }],
    });
    if !skins.is_empty() {
        document["skins"] = json!(skins);
    }
    if !images.is_empty() {
        document["images"] = json!(images);
        document["textures"] = json!(textures);
        document["samplers"] = json!([{
            "magFilter": 9729, // linear
            "minFilter": 9729,
            "wrapS": 10497, // repeat
            "wrapT": 10497,
        }]);
    }

    let json_bytes = serde_json::to_vec(&document).expect("GLB JSON is serializable");
    let mut json_padded = json_bytes;
    while json_padded.len() % 4 != 0 {
        json_padded.push(b' ');
    }
    let mut bin_padded = bin;
    while bin_padded.len() % 4 != 0 {
        bin_padded.push(0);
    }

    let total = 12 + 8 + json_padded.len() + 8 + bin_padded.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_padded.len() as u32).to_le_bytes());
    out.extend_from_slice(&JSON_CHUNK.to_le_bytes());
    out.extend_from_slice(&json_padded);
    out.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
    out.extend_from_slice(&BIN_CHUNK.to_le_bytes());
    out.extend_from_slice(&bin_padded);
    out
}

fn pad_to_4(bin: &mut Vec<u8>) {
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
}

fn push_vec3(
    bin: &mut Vec<u8>,
    buffer_views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    data: &[[f32; 3]],
    bounds: Option<([f32; 3], [f32; 3])>,
) -> usize {
    pad_to_4(bin);
    let offset = bin.len();
    for vector in data {
        for component in vector {
            bin.extend_from_slice(&component.to_le_bytes());
        }
    }
    let view = buffer_views.len();
    buffer_views.push(json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": data.len() * 12,
        "target": 34962, // ARRAY_BUFFER
    }));
    let accessor = accessors.len();
    let mut entry = json!({
        "bufferView": view,
        "componentType": 5126, // FLOAT
        "count": data.len(),
        "type": "VEC3",
    });
    if let Some((min, max)) = bounds {
        entry["min"] = json!([min[0] as f64, min[1] as f64, min[2] as f64]);
        entry["max"] = json!([max[0] as f64, max[1] as f64, max[2] as f64]);
    }
    accessors.push(entry);
    accessor
}

fn push_indices(
    bin: &mut Vec<u8>,
    buffer_views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    data: &[u32],
) -> usize {
    pad_to_4(bin);
    let offset = bin.len();
    for index in data {
        bin.extend_from_slice(&index.to_le_bytes());
    }
    let view = buffer_views.len();
    buffer_views.push(json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": data.len() * 4,
        "target": 34963, // ELEMENT_ARRAY_BUFFER
    }));
    let accessor = accessors.len();
    accessors.push(json!({
        "bufferView": view,
        "componentType": 5125, // UNSIGNED_INT
        "count": data.len(),
        "type": "SCALAR",
    }));
    accessor
}

/// A `VEC2` float accessor (texture coordinates).
fn push_vec2(
    bin: &mut Vec<u8>,
    buffer_views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    data: &[[f32; 2]],
) -> usize {
    pad_to_4(bin);
    let offset = bin.len();
    for vector in data {
        for component in vector {
            bin.extend_from_slice(&component.to_le_bytes());
        }
    }
    let view = buffer_views.len();
    buffer_views.push(json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": data.len() * 8,
        "target": 34962, // ARRAY_BUFFER
    }));
    let accessor = accessors.len();
    accessors.push(json!({
        "bufferView": view,
        "componentType": 5126, // FLOAT
        "count": data.len(),
        "type": "VEC2",
    }));
    accessor
}

/// Embed a PNG as a glTF image/texture (deduplicated by path) and return its
/// texture index.
fn embed_texture(
    path: &str,
    bin: &mut Vec<u8>,
    buffer_views: &mut Vec<Json>,
    images: &mut Vec<Json>,
    textures: &mut Vec<Json>,
    slots: &mut HashMap<String, usize>,
) -> Result<usize, String> {
    if let Some(slot) = slots.get(path) {
        return Ok(*slot);
    }
    let bytes = std::fs::read(path).map_err(|e| format!("texture {path}: {e}"))?;
    pad_to_4(bin);
    let offset = bin.len();
    bin.extend_from_slice(&bytes);
    pad_to_4(bin);
    let view = buffer_views.len();
    buffer_views.push(json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": bytes.len(),
    }));
    let image = images.len();
    images.push(json!({ "bufferView": view, "mimeType": "image/png" }));
    let index = textures.len();
    textures.push(json!({ "source": image, "sampler": 0 }));
    slots.insert(path.to_string(), index);
    Ok(index)
}
/// `JOINTS_0` (u16 vec4) and `WEIGHTS_0` (f32 vec4) for a rigidly skinned
/// part: every vertex is joint `joint` at weight 1. Returns the two accessors.
fn push_skin_attributes(
    bin: &mut Vec<u8>,
    buffer_views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    joint: u32,
    count: usize,
) -> (usize, usize) {
    pad_to_4(bin);
    let offset = bin.len();
    for _ in 0..count {
        for value in [joint as u16, 0, 0, 0] {
            bin.extend_from_slice(&value.to_le_bytes());
        }
    }
    let view = buffer_views.len();
    buffer_views.push(json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": count * 8,
        "target": 34962, // ARRAY_BUFFER
    }));
    let joints = accessors.len();
    accessors.push(json!({
        "bufferView": view,
        "componentType": 5123, // UNSIGNED_SHORT
        "count": count,
        "type": "VEC4",
    }));

    pad_to_4(bin);
    let offset = bin.len();
    for _ in 0..count {
        for value in [1.0f32, 0.0, 0.0, 0.0] {
            bin.extend_from_slice(&value.to_le_bytes());
        }
    }
    let view = buffer_views.len();
    buffer_views.push(json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": count * 16,
        "target": 34962, // ARRAY_BUFFER
    }));
    let weights = accessors.len();
    accessors.push(json!({
        "bufferView": view,
        "componentType": 5126, // FLOAT
        "count": count,
        "type": "VEC4",
    }));
    (joints, weights)
}

/// A `MAT4` float accessor (inverse bind matrices), column-major.
fn push_mat4(
    bin: &mut Vec<u8>,
    buffer_views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    data: &[[f32; 16]],
) -> usize {
    pad_to_4(bin);
    let offset = bin.len();
    for matrix in data {
        for value in matrix {
            bin.extend_from_slice(&value.to_le_bytes());
        }
    }
    let view = buffer_views.len();
    buffer_views.push(json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": data.len() * 64,
    }));
    let accessor = accessors.len();
    accessors.push(json!({
        "bufferView": view,
        "componentType": 5126, // FLOAT
        "count": data.len(),
        "type": "MAT4",
    }));
    accessor
}

fn srgb_to_linear(component: f32) -> f64 {
    let c = component as f64;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::{Material, SharedMesh};
    use crate::geom;

    fn box_part(name: &str, material: Material, z0: Option<f64>) -> Part {
        Part {
            name: Some(name.into()),
            geometry: geom::box_mesh(2.0, 4.0, 6.0, z0),
            material,
            group: None,
            shared: None,
        }
    }

    fn read_glb(bytes: &[u8]) -> Json {
        read_glb_bin(bytes).0
    }

    fn read_glb_bin(bytes: &[u8]) -> (Json, Vec<u8>) {
        assert_eq!(&bytes[0..4], b"glTF");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
        let total = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        assert_eq!(total, bytes.len(), "header length must match file length");
        let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), JSON_CHUNK);
        let json_text = std::str::from_utf8(&bytes[20..20 + json_len]).unwrap().trim_end();
        let doc: Json = serde_json::from_str(json_text).unwrap();
        let bin_header = 20 + json_len;
        let bin_len = u32::from_le_bytes(bytes[bin_header..bin_header + 4].try_into().unwrap()) as usize;
        assert_eq!(u32::from_le_bytes(bytes[bin_header + 4..bin_header + 8].try_into().unwrap()), BIN_CHUNK);
        assert_eq!(bin_header + 8 + bin_len, bytes.len());
        assert_eq!(doc["buffers"][0]["byteLength"].as_u64().unwrap() as usize, bin_len); // tiny meshes need no padding
        let bin = bytes[bin_header + 8..bin_header + 8 + bin_len].to_vec();
        (doc, bin)
    }

    /// The components of an accessor as f32, from the BIN chunk.
    fn accessor_f32(doc: &Json, bin: &[u8], accessor: usize) -> Vec<f32> {
        let entry = &doc["accessors"][accessor];
        let view = &doc["bufferViews"][entry["bufferView"].as_u64().unwrap() as usize];
        let offset = view["byteOffset"].as_u64().unwrap() as usize;
        let components = match entry["type"].as_str().unwrap() {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            other => panic!("unexpected accessor type {other}"),
        };
        let count = entry["count"].as_u64().unwrap() as usize;
        (0..count * components)
            .map(|i| f32::from_le_bytes(bin[offset + 4 * i..offset + 4 * i + 4].try_into().unwrap()))
            .collect()
    }

    /// The components of a u16 accessor, from the BIN chunk.
    fn accessor_u16(doc: &Json, bin: &[u8], accessor: usize) -> Vec<u16> {
        let entry = &doc["accessors"][accessor];
        let view = &doc["bufferViews"][entry["bufferView"].as_u64().unwrap() as usize];
        let offset = view["byteOffset"].as_u64().unwrap() as usize;
        let count = entry["count"].as_u64().unwrap() as usize;
        (0..count * 4)
            .map(|i| u16::from_le_bytes(bin[offset + 2 * i..offset + 2 * i + 2].try_into().unwrap()))
            .collect()
    }

    #[test]
    fn writes_a_valid_glb_container() {
        let doc = read_glb(&export_glb(&[box_part("box", Material::default(), None)]));
        assert_eq!(doc["asset"]["version"].as_str(), Some("2.0"));
        assert_eq!(doc["meshes"].as_array().unwrap().len(), 1);
        assert_eq!(doc["nodes"].as_array().unwrap().len(), 1);
        assert_eq!(doc["materials"].as_array().unwrap().len(), 1);

        let position_accessor = doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
            .as_u64().unwrap() as usize;
        assert_eq!(doc["accessors"][position_accessor]["count"].as_u64(), Some(24));
        assert_eq!(doc["accessors"][position_accessor]["componentType"].as_u64(), Some(5126));
    }

    #[test]
    fn converts_z_up_to_gltf_y_up() {
        let doc = read_glb(&export_glb(&[box_part("box", Material::default(), Some(0.0))]));
        let position_accessor = doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
            .as_u64().unwrap() as usize;
        let min = doc["accessors"][position_accessor]["min"].as_array().unwrap();
        let max = doc["accessors"][position_accessor]["max"].as_array().unwrap();
        // Bob bbox: x -1..1, y -2..2, z 0..6 -> glTF x -1..1, y 0..6, z -2..2.
        assert_eq!((min[0].as_f64(), min[1].as_f64(), min[2].as_f64()), (Some(-1.0), Some(0.0), Some(-2.0)));
        assert_eq!((max[0].as_f64(), max[1].as_f64(), max[2].as_f64()), (Some(1.0), Some(6.0), Some(2.0)));
    }

    #[test]
    fn deduplicates_materials() {
        let red = Material { color: [1.0, 0.0, 0.0], ..Material::default() };
        let parts = vec![
            box_part("a", red.clone(), None),
            box_part("b", red, None),
            box_part("c", Material::default(), None),
        ];
        let doc = read_glb(&export_glb(&parts));
        assert_eq!(doc["materials"].as_array().unwrap().len(), 2);
        assert_eq!(doc["meshes"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn a_textured_part_exports_texcoords_and_an_embedded_image() {
        // A 2x2 PNG on disk.
        let path = std::env::temp_dir().join(format!("bobe-glb-tex-{}.png", std::process::id()));
        {
            let file = std::fs::File::create(&path).unwrap();
            let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), 2, 2);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0]).unwrap();
            writer.finish().unwrap();
        }
        let bytes = std::fs::read(&path).unwrap();
        let material = Material {
            texture: Some(path.to_string_lossy().into_owned()),
            ..Material::default()
        };
        let (doc, bin) = read_glb_bin(&export_glb(&[box_part("box", material, None)]));
        std::fs::remove_file(&path).ok();

        let attributes = &doc["meshes"][0]["primitives"][0]["attributes"];
        let uv_accessor = attributes["TEXCOORD_0"].as_u64().expect("TEXCOORD_0") as usize;
        let uv = accessor_f32(&doc, &bin, uv_accessor);
        assert_eq!(uv.len(), 24 * 2, "one uv per vertex");

        let pbr = &doc["materials"][0]["pbrMetallicRoughness"];
        let texture = pbr["baseColorTexture"]["index"].as_u64().unwrap() as usize;
        assert_eq!(doc["textures"][texture]["source"].as_u64(), Some(0));
        assert_eq!(doc["images"][0]["mimeType"].as_str(), Some("image/png"));
        // The embedded bytes are the PNG file's.
        let view = doc["images"][0]["bufferView"].as_u64().unwrap() as usize;
        let offset = doc["bufferViews"][view]["byteOffset"].as_u64().unwrap() as usize;
        let length = doc["bufferViews"][view]["byteLength"].as_u64().unwrap() as usize;
        assert_eq!(&bin[offset..offset + length], &bytes[..]);
    }

    #[test]
    fn converts_srgb_colours_to_linear() {
        let doc = read_glb(&export_glb(&[box_part(
            "box",
            Material { color: [0.5, 0.0, 1.0], metallic: 0.0, roughness: 0.5, ..Material::default() },
            None,
        )]));
        let factor = doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"].as_array().unwrap();
        assert!((factor[0].as_f64().unwrap() - 0.21404114).abs() < 1e-6);
        assert_eq!(factor[1].as_f64(), Some(0.0));
        assert_eq!(factor[2].as_f64(), Some(1.0));
        assert_eq!(factor[3].as_f64(), Some(1.0));
    }

    #[test]
    fn an_empty_part_is_a_bare_named_node() {
        // A boolean that made nothing (disjoint intersect) must not write
        // zero-count accessors, which glTF forbids.
        let empty = Part {
            name: Some("nothing".into()),
            geometry: geom::Geometry::new(),
            material: Material::default(),
            group: None,
            shared: None,
        };
        let doc = read_glb(&export_glb(&[empty]));
        let nodes = doc["nodes"].as_array().unwrap();
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0]["name"].as_str(), Some("nothing"));
        assert!(nodes[0].get("mesh").is_none(), "{nodes:?}");
        assert!(doc["meshes"].as_array().unwrap().is_empty());
        assert!(doc["accessors"].as_array().unwrap().is_empty());
        assert!(doc["bufferViews"].as_array().unwrap().is_empty());
        assert_eq!(doc["scenes"][0]["nodes"], json!([0]));
    }

    #[test]
    fn group_paths_become_a_real_node_hierarchy() {
        let mut arm = box_part("arm", Material::default(), Some(0.0));
        arm.group = Some("arm".into());
        let mut hand = box_part("hand", Material::default(), Some(2.0));
        hand.group = Some("arm/hand".into());
        let pivots = vec![
            ("arm".to_string(), Vec3::new(0.0, 0.0, 1.0)),
            ("arm/hand".to_string(), Vec3::new(0.0, 0.0, 3.0)),
        ];
        let doc = read_glb(&export_glb_scene(&[arm, hand], &pivots));

        // Nodes: part arm (0), part hand (1), group arm (2), group hand (3).
        let nodes = doc["nodes"].as_array().unwrap();
        assert_eq!(nodes.len(), 4, "{nodes:?}");
        assert_eq!(nodes[0]["name"].as_str(), Some("arm"));
        assert_eq!(nodes[1]["name"].as_str(), Some("hand"));
        // The group chain: scene -> arm group -> hand group -> hand part.
        assert_eq!(doc["scenes"][0]["nodes"], json!([2]));
        assert_eq!(nodes[2]["name"].as_str(), Some("arm"));
        assert_eq!(nodes[2]["translation"], json!([0.0, 1.0, 0.0]));
        assert_eq!(nodes[2]["children"], json!([0, 3]));
        assert_eq!(nodes[3]["name"].as_str(), Some("hand"));
        // Relative to the arm pivot: (0,0,3) - (0,0,1), turned to Y up.
        assert_eq!(nodes[3]["translation"], json!([0.0, 2.0, 0.0]));
        assert_eq!(nodes[3]["children"], json!([1]));

        // A grouped part's mesh is written around its group origin: the hand
        // box (z 2..8) around z=3 is z -1..5, i.e. glTF y -1..5.
        let position_accessor =
            doc["meshes"][1]["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize;
        let min = doc["accessors"][position_accessor]["min"].as_array().unwrap();
        let max = doc["accessors"][position_accessor]["max"].as_array().unwrap();
        assert_eq!(min[1].as_f64(), Some(-1.0), "{min:?}");
        assert_eq!(max[1].as_f64(), Some(5.0), "{max:?}");
    }

    #[test]
    fn a_skin_writes_an_armature_and_rigid_weights() {
        // Two joints a metre apart, one box part bound to the second.
        let mut hand = box_part("hand", Material::default(), Some(0.0));
        hand.group = Some("rig/root/hand".into());
        let pivots = vec![
            ("rig/root".to_string(), Vec3::ZERO),
            ("rig/root/hand".to_string(), Vec3::new(0.0, 0.0, 1.0)),
        ];
        let skin = Skin {
            root: "rig/root".into(),
            joints: vec!["rig/root".into(), "rig/root/hand".into()],
            parts: vec![("hand".into(), "rig/root/hand".into())],
        };
        let (doc, bin) =
            read_glb_bin(&export_glb_scene_with_skin(&[hand], &pivots, Some(&skin)));

        // One skin over both joints, rooted at the first.
        let skins = doc["skins"].as_array().unwrap();
        assert_eq!(skins.len(), 1);
        let joints: Vec<u64> =
            skins[0]["joints"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
        assert_eq!(joints.len(), 2);
        assert_eq!(skins[0]["skeleton"].as_u64(), Some(joints[0]));
        assert_eq!(skins[0]["name"].as_str(), Some("rig"));

        // Inverse bind matrices: identity for the root, -1 m in glTF Y for
        // the hand joint (bob z=1 is glTF y=1).
        let accessor = skins[0]["inverseBindMatrices"].as_u64().unwrap() as usize;
        assert_eq!(doc["accessors"][accessor]["type"].as_str(), Some("MAT4"));
        assert_eq!(doc["accessors"][accessor]["count"].as_u64(), Some(2));
        let ibm = accessor_f32(&doc, &bin, accessor);
        let translation = |i: usize| [ibm[16 * i + 12], ibm[16 * i + 13], ibm[16 * i + 14]];
        assert_eq!(translation(0), [0.0, 0.0, 0.0]);
        assert_eq!(translation(1), [0.0, -1.0, 0.0]);

        // The part node carries the skin and is a scene root (a skinned
        // mesh's node transform is ignored, so it must not hang off a joint).
        let nodes = doc["nodes"].as_array().unwrap();
        let part_node = nodes
            .iter()
            .position(|n| n["name"] == "hand" && n.get("mesh").is_some())
            .unwrap();
        assert_eq!(nodes[part_node]["skin"].as_u64(), Some(0));
        assert!(
            doc["scenes"][0]["nodes"].as_array().unwrap().contains(&json!(part_node)),
            "the skinned part must be a root"
        );

        // JOINTS_0 says joint 1 (the hand) for every vertex, WEIGHTS_0 is 1.
        let primitive = &doc["meshes"][0]["primitives"][0];
        let joints_accessor = primitive["attributes"]["JOINTS_0"].as_u64().unwrap() as usize;
        let weights_accessor = primitive["attributes"]["WEIGHTS_0"].as_u64().unwrap() as usize;
        let joints = accessor_u16(&doc, &bin, joints_accessor);
        assert_eq!(joints.len(), 24 * 4);
        assert!(joints.chunks(4).all(|j| j == [1, 0, 0, 0]), "{joints:?}");
        let weights = accessor_f32(&doc, &bin, weights_accessor);
        assert!(weights.chunks(4).all(|w| w == [1.0, 0.0, 0.0, 0.0]));

        // The mesh keeps world coordinates: the box spans z 0..6, so glTF
        // y 0..6, not the pivot-shifted -1..5 a grouped part gets.
        let accessor = primitive["attributes"]["POSITION"].as_u64().unwrap() as usize;
        assert_eq!(doc["accessors"][accessor]["min"][1].as_f64(), Some(0.0));
        assert_eq!(doc["accessors"][accessor]["max"][1].as_f64(), Some(6.0));
    }

    #[test]
    fn inst_copies_share_one_mesh() {
        let mut a = box_part("copy_0", Material::default(), None);
        a.shared = Some(SharedMesh { id: 7, transform: Mat4::IDENTITY });
        let mut b = box_part("copy_1", Material::default(), None);
        b.shared = Some(SharedMesh {
            id: 7,
            transform: Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0)),
        });
        let doc = read_glb(&export_glb(&[a, b]));
        // One mesh for both copies, two nodes.
        assert_eq!(doc["meshes"].as_array().unwrap().len(), 1);
        assert_eq!(doc["nodes"].as_array().unwrap().len(), 2);
        assert_eq!(doc["nodes"][0]["mesh"].as_u64(), Some(0));
        assert_eq!(doc["nodes"][1]["mesh"].as_u64(), Some(0));
        // The second node is the first, moved +1 in x (glTF space).
        let matrix = doc["nodes"][1]["matrix"].as_array().unwrap();
        assert_eq!(matrix.len(), 16);
        assert_eq!(matrix[12].as_f64(), Some(1.0), "{matrix:?}");
        assert!(doc["nodes"][0].get("matrix").is_none(), "an identity placement needs no matrix");
    }
}
