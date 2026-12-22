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
/// `JOINTS_0`/`WEIGHTS_0`, so Blender imports it as a skinned mesh on a real
/// armature.
///
/// The weights are smooth, not rigid: a vertex blends between its part's
/// joint and the joint across a seam (the parent or a child in the pose tree)
/// by its signed distance to that seam's plane, so the seam stays closed when
/// a joint bends instead of splitting into two rigid blocks. Away from every
/// seam a vertex is rigid on its own joint.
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
    // glTF extensions used by the materials, listed in `extensionsUsed`.
    let mut extensions_used: Vec<&'static str> = Vec::new();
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
    // The rest-pose centre and smallest extent of every skinned body part, by
    // joint path, and the blend seams between them: what the smooth weights
    // need beyond the joint tree.
    let mut rest_by_path: HashMap<String, (Vec3, f32)> = HashMap::new();
    if let Some(skin) = skin {
        for (index, part) in parts.iter().enumerate() {
            let name = part.display_name(index);
            if let (Some(path), Some(rest)) = (skin.joint_of(&name), part_rest(part)) {
                rest_by_path.insert(path.to_string(), rest);
            }
        }
    }
    let seams = match skin {
        Some(skin) => build_seams(skin, &rest_by_path, pivots, &joint_slot),
        None => HashMap::new(),
    };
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
                // Smooth across the seams: a vertex near the joint between
                // this part and a neighbour blends the two joints, so a
                // bent joint deforms instead of splitting.
                let slot = joint_slot[joint];
                let per_vertex = smooth_weights(
                    &part.geometry.positions,
                    slot,
                    seams.get(&slot).map(Vec::as_slice).unwrap_or(&[]),
                );
                let (joints, weights) = push_skin_attributes(
                    &mut bin,
                    &mut buffer_views,
                    &mut accessors,
                    &per_vertex,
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
                    // A viewer without Bob's procedural shaders gets the
                    // pattern's mean colour (his export does the same).
                    let base = if material.shader.is_empty() {
                        [
                            srgb_to_linear(material.color[0]),
                            srgb_to_linear(material.color[1]),
                            srgb_to_linear(material.color[2]),
                        ]
                    } else {
                        let a = [
                            srgb_to_linear(material.color[0]),
                            srgb_to_linear(material.color[1]),
                            srgb_to_linear(material.color[2]),
                        ];
                        let b = [
                            srgb_to_linear(material.color2[0]),
                            srgb_to_linear(material.color2[1]),
                            srgb_to_linear(material.color2[2]),
                        ];
                        [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5]
                    };
                    let mut pbr = json!({
                        "baseColorFactor": [base[0], base[1], base[2], material.alpha],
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
                    // The roughness map rides in G of a metallicRoughness
                    // texture; the factor becomes 1 so the map is the value.
                    if let Some(path) = &material.rough_texture {
                        let embedded = std::fs::read(path)
                            .map_err(|e| format!("texture {path}: {e}"))
                            .and_then(|bytes| roughness_map_png(&bytes));
                        match embedded {
                            Ok(png) => {
                                let index = embed_image(
                                    &format!("rough:{path}"),
                                    &png,
                                    &mut bin,
                                    &mut buffer_views,
                                    &mut images,
                                    &mut textures,
                                    &mut texture_slots,
                                );
                                pbr["metallicRoughnessTexture"] = json!({ "index": index });
                                pbr["roughnessFactor"] = json!(1.0);
                            }
                            Err(error) => {
                                eprintln!("warning: {error}; the GLB keeps the flat roughness")
                            }
                        }
                    }
                    // The bump map becomes a tangent-space normal map; its
                    // strength is the normal texture's scale.
                    let mut normal_texture: Option<usize> = None;
                    if let (Some(path), true) = (&material.bump_texture, material.bump > 0.0) {
                        let embedded = std::fs::read(path)
                            .map_err(|e| format!("texture {path}: {e}"))
                            .and_then(|bytes| normal_map_png(&bytes));
                        match embedded {
                            Ok(png) => {
                                normal_texture = Some(embed_image(
                                    &format!("bump:{path}"),
                                    &png,
                                    &mut bin,
                                    &mut buffer_views,
                                    &mut images,
                                    &mut textures,
                                    &mut texture_slots,
                                ));
                            }
                            Err(error) => {
                                eprintln!("warning: {error}; the GLB keeps no normal map")
                            }
                        }
                    }
                    let mut entry = json!({
                        "name": format!("material_{}", material_slots.len() - 1),
                        "pbrMetallicRoughness": pbr,
                        "doubleSided": true,
                    });
                    if let Some(index) = normal_texture {
                        entry["normalTexture"] = json!({ "index": index, "scale": material.bump });
                    }
                    // Alpha: glTF ignores baseColorFactor's alpha under the
                    // default OPAQUE, so a translucent part asks for BLEND.
                    if material.alpha < 1.0 {
                        entry["alphaMode"] = json!("BLEND");
                    }
                    // Emissive colour (linear, clamped as glTF wants) and the
                    // strength extension when it is not 1 (Bob's shape).
                    let emissive: Vec<f32> = material
                        .emissive
                        .iter()
                        .map(|c| srgb_to_linear(*c) as f32)
                        .collect();
                    if emissive.iter().any(|c| *c > 0.0) {
                        entry["emissiveFactor"] = json!([
                            emissive[0].clamp(0.0, 1.0),
                            emissive[1].clamp(0.0, 1.0),
                            emissive[2].clamp(0.0, 1.0),
                        ]);
                    }
                    let mut extensions = serde_json::Map::new();
                    let use_extension = |used: &mut Vec<&'static str>, name: &'static str| {
                        if !used.contains(&name) {
                            used.push(name);
                        }
                    };
                    if material.emission != 1.0 && emissive.iter().any(|c| *c > 0.0) {
                        extensions.insert(
                            "KHR_materials_emissive_strength".into(),
                            json!({ "emissiveStrength": material.emission }),
                        );
                        use_extension(&mut extensions_used, "KHR_materials_emissive_strength");
                    }
                    if material.transmission > 0.0 {
                        extensions.insert(
                            "KHR_materials_transmission".into(),
                            json!({ "transmissionFactor": material.transmission }),
                        );
                        extensions.insert(
                            "KHR_materials_ior".into(),
                            json!({ "ior": material.ior }),
                        );
                        use_extension(&mut extensions_used, "KHR_materials_transmission");
                        use_extension(&mut extensions_used, "KHR_materials_ior");
                    }
                    if material.clearcoat > 0.0 {
                        extensions.insert(
                            "KHR_materials_clearcoat".into(),
                            json!({
                                "clearcoatFactor": material.clearcoat,
                                "clearcoatRoughnessFactor": material.clearcoat_roughness,
                            }),
                        );
                        use_extension(&mut extensions_used, "KHR_materials_clearcoat");
                    }
                    if material.sheen > 0.0 {
                        let tint = [
                            srgb_to_linear(material.sheen_color[0]) as f32 * material.sheen,
                            srgb_to_linear(material.sheen_color[1]) as f32 * material.sheen,
                            srgb_to_linear(material.sheen_color[2]) as f32 * material.sheen,
                        ];
                        extensions.insert(
                            "KHR_materials_sheen".into(),
                            json!({
                                "sheenColorFactor": tint,
                                "sheenRoughnessFactor": material.sheen_roughness,
                            }),
                        );
                        use_extension(&mut extensions_used, "KHR_materials_sheen");
                    }
                    if !extensions.is_empty() {
                        entry["extensions"] = Json::Object(extensions);
                    }

                    materials.push(entry);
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
    if !extensions_used.is_empty() {
        document["extensionsUsed"] = json!(extensions_used);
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

/// The rest-pose centre and smallest bbox extent of a part, bob metres.
/// Empty geometry has no rest box.
fn part_rest(part: &Part) -> Option<(Vec3, f32)> {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for point in &part.geometry.positions {
        min = min.min(*point);
        max = max.max(*point);
    }
    if !min.is_finite() || !max.is_finite() {
        return None;
    }
    Some(((min + max) * 0.5, (max - min).min_element().max(1e-6)))
}

/// A blend seam between one joint and an adjacent one (its parent or a child
/// in the pose tree): vertices near it share the two joints.
struct Seam {
    /// The adjacent joint, as a slot in the glTF skin's joint list.
    joint: u16,
    /// Unit normal from this part's centre toward the neighbour's.
    normal: Vec3,
    /// The adjacent joint's pivot, bob metres.
    pivot: Vec3,
    /// Distance over which the blend falls from the neighbour to this joint.
    half_width: f32,
}

/// The seams of every joint, keyed by its slot in the skin's joint list.
fn build_seams(
    skin: &Skin,
    rest: &HashMap<String, (Vec3, f32)>,
    pivots: &[(String, Vec3)],
    slots: &HashMap<&str, u16>,
) -> HashMap<u16, Vec<Seam>> {
    let mut seams: HashMap<u16, Vec<Seam>> = HashMap::new();
    fn parent(path: &str) -> Option<&str> {
        path.rfind('/').map(|index| &path[..index])
    }
    for path in &skin.joints {
        let (Some((centre, extent)), Some(&slot)) = (rest.get(path), slots.get(path.as_str()))
        else {
            continue;
        };
        let mut neighbours: Vec<(&str, bool)> = Vec::new();
        if let Some(above) = parent(path) {
            if skin.joints.iter().any(|joint| joint == above) {
                neighbours.push((above, false));
            }
        }
        for other in &skin.joints {
            if parent(other) == Some(path.as_str()) {
                neighbours.push((other, true));
            }
        }
        for (other, is_child) in neighbours {
            let (Some((other_centre, other_extent)), Some(&other_slot)) =
                (rest.get(other), slots.get(other))
            else {
                continue;
            };
            let delta = *other_centre - *centre;
            if delta.length() < 1e-6 {
                continue;
            }
            // The seam is where the connecting motor sits: a child's pivot
            // for a child, this joint's own pivot for the parent.
            let seam_path = if is_child { other } else { path.as_str() };
            seams.entry(slot).or_default().push(Seam {
                joint: other_slot,
                normal: delta.normalize(),
                pivot: origin(pivots, seam_path),
                half_width: 0.5 * extent.min(*other_extent),
            });
        }
    }
    seams
}

/// Smooth skin weights for one part's vertices: each vertex starts rigid on
/// its own joint and takes half a neighbour's weight on the seam plane,
/// falling to none one half-width away on its own side and to all of it on
/// the neighbour's. Overlapping seams (a corner near two joints) share the
/// weight and the four largest entries are kept, normalized to 1.
fn smooth_weights(positions: &[Vec3], own: u16, seams: &[Seam]) -> Vec<[(u16, f32); 4]> {
    positions
        .iter()
        .map(|vertex| {
            let mut blends: Vec<(u16, f32)> = Vec::new();
            let mut total = 0.0f32;
            for seam in seams {
                let distance = (*vertex - seam.pivot).dot(seam.normal);
                let u = (distance / seam.half_width).clamp(-1.0, 1.0);
                // An odd smoothstep: 0 on the seam, +/-1 at the ends.
                let smooth = 0.5 * u * (3.0 - u * u);
                let weight = 0.5 * (1.0 + smooth);
                if weight > 1e-4 {
                    blends.push((seam.joint, weight));
                    total += weight;
                }
            }
            let mut entries: Vec<(u16, f32)> = Vec::with_capacity(blends.len() + 1);
            if total > 1.0 {
                entries.extend(blends.iter().map(|(joint, weight)| (*joint, weight / total)));
            } else {
                entries.push((own, 1.0 - total));
                entries.extend(blends);
            }
            entries.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut out = [(0u16, 0.0f32); 4];
            let sum: f32 = entries.iter().take(4).map(|entry| entry.1).sum();
            for (slot, entry) in out.iter_mut().zip(entries.iter().take(4)) {
                *slot = (entry.0, entry.1 / sum);
            }
            out
        })
        .collect()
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

/// Embed a PNG file as a glTF image/texture (deduplicated by path) and
/// return its texture index.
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
    Ok(embed_image(path, &bytes, bin, buffer_views, images, textures, slots))
}

/// Embed PNG bytes as a glTF image/texture under `key` (deduplicated) and
/// return the texture index.
fn embed_image(
    key: &str,
    bytes: &[u8],
    bin: &mut Vec<u8>,
    buffer_views: &mut Vec<Json>,
    images: &mut Vec<Json>,
    textures: &mut Vec<Json>,
    slots: &mut HashMap<String, usize>,
) -> usize {
    if let Some(slot) = slots.get(key) {
        return *slot;
    }
    pad_to_4(bin);
    let offset = bin.len();
    bin.extend_from_slice(bytes);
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
    slots.insert(key.to_string(), index);
    index
}

/// A PNG's 8-bit pixels: (width, height, channels, data).
fn decode_png(bytes: &[u8]) -> Result<(u32, u32, usize, Vec<u8>), String> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().map_err(|e| format!("reading a PNG: {e}"))?;
    let size = reader.output_buffer_size().ok_or("the PNG's output size overflows")?;
    let mut buffer = vec![0; size];
    let info = reader.next_frame(&mut buffer).map_err(|e| format!("reading a PNG: {e}"))?;
    buffer.truncate(info.buffer_size());
    let channels = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => return Err("an indexed PNG stayed indexed".into()),
    };
    Ok((info.width, info.height, channels, buffer))
}

/// The luminance (0..1) of pixel `i` of an 8-bit image with `channels`.
fn pixel_luma(channels: usize, data: &[u8], i: usize) -> f32 {
    match channels {
        1 => data[i] as f32 / 255.0,
        2 => data[2 * i] as f32 / 255.0,
        n => {
            let o = i * n;
            (0.2126 * data[o] as f32 + 0.7152 * data[o + 1] as f32 + 0.0722 * data[o + 2] as f32)
                / 255.0
        }
    }
}

/// Encode 8-bit RGB or grayscale pixels as a PNG.
fn encode_png(width: u32, height: u32, channels: usize, pixels: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(std::io::Cursor::new(&mut out), width, height);
        encoder.set_color(if channels == 1 { png::ColorType::Grayscale } else { png::ColorType::Rgb });
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|e| format!("writing a PNG: {e}"))?;
        writer.write_image_data(pixels).map_err(|e| format!("writing a PNG: {e}"))?;
        writer.finish().map_err(|e| format!("writing a PNG: {e}"))?;
    }
    Ok(out)
}

/// A roughness map as glTF's metallicRoughness texture: G is the map's
/// luminance (the value the renderer uses in place of the roughness), R is
/// unused (255) and B is 255 so the metallic factor still applies.
fn roughness_map_png(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let (width, height, channels, data) = decode_png(bytes)?;
    let mut out = Vec::with_capacity((width * height * 3) as usize);
    for i in 0..(width * height) as usize {
        let luma = (pixel_luma(channels, &data, i).clamp(0.0, 1.0) * 255.0).round() as u8;
        out.extend_from_slice(&[255, luma, 255]);
    }
    encode_png(width, height, 3, &out)
}

/// A height (bump) map as a tangent-space normal map: the central differences
/// of the height field tilt the normal, with +Y up as glTF wants it. The
/// strength stays on the material's `normalTexture.scale`.
fn normal_map_png(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let (width, height, channels, data) = decode_png(bytes)?;
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 {
        return Err("an empty bump map".into());
    }
    let at = |x: usize, y: usize| pixel_luma(channels, &data, y.min(h - 1) * w + x.min(w - 1));
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let dx = at(x + 1, y) - at(x.saturating_sub(1), y);
            let dy = at(x, y + 1) - at(x, y.saturating_sub(1));
            let n = Vec3::new(-dx, -dy, 1.0).normalize();
            out.extend_from_slice(&[
                ((n.x * 0.5 + 0.5) * 255.0).round() as u8,
                ((n.y * 0.5 + 0.5) * 255.0).round() as u8,
                ((n.z * 0.5 + 0.5) * 255.0).round() as u8,
            ]);
        }
    }
    encode_png(width, height, 3, &out)
}
/// `JOINTS_0` (u16 vec4) and `WEIGHTS_0` (f32 vec4) from per-vertex
/// joint/weight pairs. Returns the two accessors.
fn push_skin_attributes(
    bin: &mut Vec<u8>,
    buffer_views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    weights: &[[(u16, f32); 4]],
) -> (usize, usize) {
    pad_to_4(bin);
    let offset = bin.len();
    for entry in weights {
        for (joint, _) in entry {
            bin.extend_from_slice(&joint.to_le_bytes());
        }
    }
    let view = buffer_views.len();
    buffer_views.push(json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": weights.len() * 8,
        "target": 34962, // ARRAY_BUFFER
    }));
    let joints = accessors.len();
    accessors.push(json!({
        "bufferView": view,
        "componentType": 5123, // UNSIGNED_SHORT
        "count": weights.len(),
        "type": "VEC4",
    }));

    pad_to_4(bin);
    let offset = bin.len();
    for entry in weights {
        for (_, weight) in entry {
            bin.extend_from_slice(&weight.to_le_bytes());
        }
    }
    let view = buffer_views.len();
    buffer_views.push(json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": weights.len() * 16,
        "target": 34962, // ARRAY_BUFFER
    }));
    let weight_accessor = accessors.len();
    accessors.push(json!({
        "bufferView": view,
        "componentType": 5126, // FLOAT
        "count": weights.len(),
        "type": "VEC4",
    }));
    (joints, weight_accessor)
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

    /// One mesh's vertices as (position, joints, weights).
    fn skin_vertices(doc: &Json, bin: &[u8], mesh: usize) -> Vec<([f32; 3], [u16; 4], [f32; 4])> {
        let attributes = &doc["meshes"][mesh]["primitives"][0]["attributes"];
        let accessor = |name: &str| attributes[name].as_u64().unwrap() as usize;
        let positions = accessor_f32(doc, bin, accessor("POSITION"));
        let joints = accessor_u16(doc, bin, accessor("JOINTS_0"));
        let weights = accessor_f32(doc, bin, accessor("WEIGHTS_0"));
        (0..positions.len() / 3)
            .map(|i| {
                (
                    [positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]],
                    [joints[4 * i], joints[4 * i + 1], joints[4 * i + 2], joints[4 * i + 3]],
                    [weights[4 * i], weights[4 * i + 1], weights[4 * i + 2], weights[4 * i + 3]],
                )
            })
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
    fn roughness_and_bump_maps_embed_as_gltf_textures() {
        // A 2x2 grayscale map on disk, used as both the roughness and the
        // bump (height) map.
        let path = std::env::temp_dir().join(format!("bobe-glb-maps-{}.png", std::process::id()));
        {
            let file = std::fs::File::create(&path).unwrap();
            let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), 2, 2);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&[0, 64, 128, 255]).unwrap();
            writer.finish().unwrap();
        }
        let material = Material {
            rough_texture: Some(path.to_string_lossy().into_owned()),
            bump_texture: Some(path.to_string_lossy().into_owned()),
            bump: 0.5,
            ..Material::default()
        };
        let (doc, bin) = read_glb_bin(&export_glb(&[box_part("mapped", material, None)]));
        std::fs::remove_file(&path).ok();

        /// Decode an embedded image from the GLB.
        fn image(doc: &Json, bin: &[u8], index: usize) -> (u32, u32, png::ColorType, Vec<u8>) {
            let view = doc["images"][index]["bufferView"].as_u64().unwrap() as usize;
            let offset = doc["bufferViews"][view]["byteOffset"].as_u64().unwrap() as usize;
            let length = doc["bufferViews"][view]["byteLength"].as_u64().unwrap() as usize;
            let mut decoder =
                png::Decoder::new(std::io::Cursor::new(&bin[offset..offset + length]));
            decoder.set_transformations(png::Transformations::normalize_to_color8());
            let mut reader = decoder.read_info().unwrap();
            let mut buffer = vec![0; reader.output_buffer_size().unwrap()];
            let info = reader.next_frame(&mut buffer).unwrap();
            buffer.truncate(info.buffer_size());
            (info.width, info.height, info.color_type, buffer)
        }

        // The roughness map: G is the height map's luminance, B stays 255
        // so the metallic factor applies, and the factor is 1.
        let pbr = &doc["materials"][0]["pbrMetallicRoughness"];
        assert_eq!(pbr["roughnessFactor"].as_f64(), Some(1.0));
        let roughness = pbr["metallicRoughnessTexture"]["index"].as_u64().unwrap() as usize;
        assert_eq!(doc["textures"][roughness]["source"].as_u64(), Some(0));
        let (w, h, kind, px) = image(&doc, &bin, 0);
        assert_eq!((w, h, kind), (2, 2, png::ColorType::Rgb));
        assert_eq!(&px[0..3], &[255, 0, 255]);
        assert_eq!(&px[3..6], &[255, 64, 255]);
        assert_eq!(&px[6..9], &[255, 128, 255]);
        assert_eq!(&px[9..12], &[255, 255, 255]);

        // The bump map: a normal map, scaled by the bump strength.
        assert_eq!(doc["materials"][0]["normalTexture"]["scale"].as_f64(), Some(0.5));
        let normal = doc["materials"][0]["normalTexture"]["index"].as_u64().unwrap() as usize;
        assert_eq!(doc["textures"][normal]["source"].as_u64(), Some(1));
        let (w, h, kind, px) = image(&doc, &bin, 1);
        assert_eq!((w, h, kind), (2, 2, png::ColorType::Rgb));
        // Every normal points out of the surface (+z in tangent space).
        assert!(px.chunks(3).all(|n| n[2] > 127));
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
    fn writes_the_material_alpha() {
        let translucent = Material { alpha: 0.4, ..Material::default() };
        let doc = read_glb(&export_glb(&[box_part("box", translucent, None)]));
        let material = &doc["materials"][0];
        let factor = material["pbrMetallicRoughness"]["baseColorFactor"].as_array().unwrap();
        assert_eq!(factor[3].as_f64(), Some(0.4f32 as f64), "{factor:?}");
        assert_eq!(material["alphaMode"].as_str(), Some("BLEND"));
        // Fully opaque: alpha one and no blend mode.
        let doc = read_glb(&export_glb(&[box_part("box", Material::default(), None)]));
        let material = &doc["materials"][0];
        let factor = material["pbrMetallicRoughness"]["baseColorFactor"].as_array().unwrap();
        assert_eq!(factor[3].as_f64(), Some(1.0));
        assert!(material.get("alphaMode").is_none(), "{material:?}");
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
    fn a_skin_without_neighbours_writes_rigid_weights() {
        // Two joints a metre apart, one box part bound to the second: the
        // first joint has no geometry, so there is no seam to blend and the
        // part stays rigid on its own joint.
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
    fn a_skin_blends_weights_across_a_seam() {
        // Two equal boxes meeting at z = 0, each driven by its own joint, both
        // joint pivots on the seam plane. Across the seam the weights must
        // blend 50/50 from both sides; away from it each box stays rigid.
        let boxed = |name: &str, z0: f64, group: &str| Part {
            name: Some(name.into()),
            geometry: geom::box_mesh(2.0, 2.0, 2.0, Some(z0)),
            material: Material::default(),
            group: Some(group.into()),
            shared: None,
        };
        let parts = [boxed("lower", -2.0, "rig/root/lower"), boxed("upper", 0.0, "rig/root/lower/upper")];
        let pivots = vec![
            ("rig/root".to_string(), Vec3::ZERO),
            ("rig/root/lower".to_string(), Vec3::ZERO),
            ("rig/root/lower/upper".to_string(), Vec3::ZERO),
        ];
        let skin = Skin {
            root: "rig/root".into(),
            joints: vec!["rig/root".into(), "rig/root/lower".into(), "rig/root/lower/upper".into()],
            parts: vec![
                ("lower".into(), "rig/root/lower".into()),
                ("upper".into(), "rig/root/lower/upper".into()),
            ],
        };
        let (doc, bin) = read_glb_bin(&export_glb_scene_with_skin(&parts, &pivots, Some(&skin)));

        // Mesh 0 is the lower box (own joint slot 1, neighbour 2), mesh 1 the
        // upper (own 2, neighbour 1).
        for (mesh, own, neighbour) in [(0usize, 1u16, 2u16), (1, 2, 1)] {
            let vertices = skin_vertices(&doc, &bin, mesh);
            assert_eq!(vertices.len(), 24);
            let mut blended = 0;
            for (position, joints, weights) in &vertices {
                let sum: f32 = weights.iter().sum();
                assert!((sum - 1.0).abs() < 1e-6, "weights {weights:?} sum {sum}");
                // Sorted: the largest weight first.
                assert!(weights[0] >= weights[1] && weights[1] >= weights[2]);
                // The box spans y -2..2 in glTF space; y = 0 is the seam face.
                if position[1].abs() < 1e-6 {
                    blended += 1;
                    assert_eq!(*joints, [own, neighbour, 0, 0], "{joints:?}");
                    assert!((weights[0] - 0.5).abs() < 1e-6, "{weights:?}");
                    assert!((weights[1] - 0.5).abs() < 1e-6, "{weights:?}");
                } else {
                    assert_eq!(*joints, [own, 0, 0, 0], "{joints:?}");
                    assert_eq!(*weights, [1.0, 0.0, 0.0, 0.0], "{weights:?}");
                }
            }
            assert_eq!(blended, 12, "the seam ring: the top face and the top edges of the sides");
        }
    }

    #[test]
    fn materials_carry_alpha_emission_and_the_surface_extensions() {
        let material = Material {
            color: [1.0, 0.0, 0.0],
            alpha: 0.5,
            metallic: 0.2,
            roughness: 0.4,
            emissive: [1.0, 0.5, 0.0],
            emission: 3.0,
            transmission: 0.8,
            ior: 1.4,
            clearcoat: 0.6,
            clearcoat_roughness: 0.1,
            sheen: 0.3,
            sheen_roughness: 0.2,
            sheen_color: [0.0, 1.0, 0.0],
            ..Material::default()
        };
        let doc = read_glb(&export_glb(&[box_part("glass", material, None)]));
        let m = &doc["materials"][0];
        // The JSON carries f32 values widened to f64.
        let close = |value: &Json, want: f64| {
            let got = value.as_f64().unwrap();
            assert!((got - want).abs() < 1e-6, "{got} != {want}");
        };
        close(&m["pbrMetallicRoughness"]["baseColorFactor"][3], 0.5);
        assert_eq!(m["alphaMode"].as_str(), Some("BLEND"));
        close(&m["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"], 3.0);
        close(&m["extensions"]["KHR_materials_transmission"]["transmissionFactor"], 0.8);
        close(&m["extensions"]["KHR_materials_ior"]["ior"], 1.4);
        close(&m["extensions"]["KHR_materials_clearcoat"]["clearcoatFactor"], 0.6);
        close(&m["extensions"]["KHR_materials_clearcoat"]["clearcoatRoughnessFactor"], 0.1);
        close(&m["extensions"]["KHR_materials_sheen"]["sheenRoughnessFactor"], 0.2);
        let used: Vec<&str> = doc["extensionsUsed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        for name in [
            "KHR_materials_emissive_strength",
            "KHR_materials_transmission",
            "KHR_materials_ior",
            "KHR_materials_clearcoat",
            "KHR_materials_sheen",
        ] {
            assert!(used.contains(&name), "{name} not in {used:?}");
        }
        // An opaque plain material stays OPAQUE, with no extensions.
        let doc = read_glb(&export_glb(&[box_part("plain", Material::default(), None)]));
        assert!(doc["materials"][0].get("alphaMode").is_none());
        assert!(doc["materials"][0].get("extensions").is_none());
        assert!(doc.get("extensionsUsed").is_none());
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
