//! Boolean operations on meshes: union, cut (difference) and intersect,
//! backed by the `manifold-rust` kernel - a pure-Rust port of Manifold 3.5.4.
//!
//! Our [`Geometry`] carries per-vertex normals and duplicates vertices at
//! shading seams (a box has 24 vertices for 8 corners). Manifold's `MeshGL`
//! has exactly the same shape: interleaved per-vertex properties plus
//! `merge_from_vert`/`merge_to_vert` pairs that say which property vertices
//! are one geometric vertex. So normals travel in the property channels,
//! survive the boolean (interpolated along new edges), and come back out.
//! Materials stay a per-part choice in the evaluator: the left operand keeps
//! its material, as with `add`.

use std::collections::HashMap;
use std::fmt;

use glam::Vec3;
use manifold_rust::manifold::Manifold;
use manifold_rust::types::{Error as ManifoldError, MeshGL};

use crate::geom::Geometry;

/// Position-welding resolution for seam vertices, in metres (a micron), the
/// same resolution [`Geometry::stats`] uses.
const WELD: f32 = 1e-6;

/// The three boolean operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoolOp {
    /// A ∪ B.
    Union,
    /// A - B.
    Cut,
    /// A ∩ B.
    Intersect,
}

impl BoolOp {
    pub fn name(self) -> &'static str {
        match self {
            BoolOp::Union => "union",
            BoolOp::Cut => "cut",
            BoolOp::Intersect => "intersect",
        }
    }
}

/// A boolean that could not be computed (invalid input or a kernel failure).
#[derive(Clone, Debug)]
pub struct BooleanError {
    pub message: String,
}

impl BooleanError {
    fn new(message: impl Into<String>) -> Self {
        Self { message: message.into() }
    }
}

impl fmt::Display for BooleanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BooleanError {}

// ---------------------------------------------------------------------------
// Geometry <-> MeshGL
// ---------------------------------------------------------------------------

fn weld_key(position: Vec3) -> [i64; 3] {
    [
        (position.x / WELD).round() as i64,
        (position.y / WELD).round() as i64,
        (position.z / WELD).round() as i64,
    ]
}

/// Convert to Manifold's GL-style mesh: `num_prop = 6` (position + normal),
/// one property vertex per input vertex, and merge pairs that collapse
/// seam duplicates onto one geometric vertex.
pub fn to_mesh_gl(geometry: &Geometry) -> MeshGL {
    let mut mesh = MeshGL { num_prop: 6, ..MeshGL::default() };
    mesh.vert_properties.reserve(geometry.positions.len() * 6);
    for (index, position) in geometry.positions.iter().enumerate() {
        let normal = geometry.normals.get(index).copied().unwrap_or(Vec3::ZERO);
        mesh.vert_properties
            .extend_from_slice(&[position.x, position.y, position.z, normal.x, normal.y, normal.z]);
    }
    mesh.tri_verts = geometry.indices.clone();

    // Every seam duplicate merges onto the first vertex at its position, so
    // the kernel sees a closed manifold while the property corners (and thus
    // the flat/smooth shading) stay distinct.
    let mut first_at: HashMap<[i64; 3], u32> = HashMap::new();
    for (index, position) in geometry.positions.iter().enumerate() {
        let key = weld_key(*position);
        match first_at.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => {
                mesh.merge_from_vert.push(index as u32);
                mesh.merge_to_vert.push(*entry.get());
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(index as u32);
            }
        }
    }
    mesh
}

/// Convert a Manifold mesh back. Positions and normals come from the property
/// channels; unused property vertices are dropped; missing or degenerate
/// normals are rebuilt from the adjacent faces.
pub fn from_mesh_gl(mesh: &MeshGL) -> Geometry {
    let num_prop = mesh.num_prop as usize;
    let num_vert = mesh.vert_properties.len().checked_div(num_prop).unwrap_or(0);

    let mut geometry = Geometry::new();
    geometry.positions.reserve(num_vert);
    geometry.normals.reserve(num_vert);
    for index in 0..num_vert {
        let offset = index * num_prop;
        let property = &mesh.vert_properties[offset..offset + num_prop];
        geometry.positions.push(Vec3::new(property[0], property[1], property[2]));
        let normal = if num_prop >= 6 {
            Vec3::new(property[3], property[4], property[5])
        } else {
            Vec3::ZERO
        };
        geometry.normals.push(if normal.is_finite() { normal } else { Vec3::ZERO });
    }
    geometry.indices = mesh.tri_verts.clone();

    compact(&mut geometry);
    repair_normals(&mut geometry);
    geometry
}

/// Drop vertices no triangle references and renumber the indices.
fn compact(geometry: &mut Geometry) {
    let mut remap: Vec<Option<u32>> = vec![None; geometry.positions.len()];
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    for index in &mut geometry.indices {
        let old = *index as usize;
        *index = match remap[old] {
            Some(new) => new,
            None => {
                let new = positions.len() as u32;
                remap[old] = Some(new);
                positions.push(geometry.positions[old]);
                normals.push(geometry.normals[old]);
                new
            }
        };
    }
    geometry.positions = positions;
    geometry.normals = normals;
}

/// Normalize the normals that came through the kernel and fill in any that
/// collapsed to zero (a vertex whose property corners interpolated to
/// nothing) with the area-weighted average of its faces.
fn repair_normals(geometry: &mut Geometry) {
    let mut summed = vec![Vec3::ZERO; geometry.positions.len()];
    for triangle in geometry.indices.as_chunks::<3>().0 {
        let (a, b, c) = (triangle[0] as usize, triangle[1] as usize, triangle[2] as usize);
        let face = (geometry.positions[b] - geometry.positions[a])
            .cross(geometry.positions[c] - geometry.positions[a]);
        for vertex in [a, b, c] {
            summed[vertex] += face;
        }
    }
    for (normal, sum) in geometry.normals.iter_mut().zip(&summed) {
        let length = normal.length();
        if !normal.is_finite() || length < 1e-6 {
            *normal = sum.normalize_or_zero();
        } else {
            *normal /= length;
        }
    }
}

// ---------------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------------

fn import(geometry: &Geometry, side: &str) -> Result<Manifold, BooleanError> {
    let mesh = to_mesh_gl(geometry);
    if mesh.tri_verts.is_empty() {
        return Err(BooleanError::new(format!("the {side} mesh is empty")));
    }
    let manifold = Manifold::from_mesh_gl(&mesh);
    let status = manifold.status();
    if status != ManifoldError::NoError {
        // Dirty soup (self-intersections, doubled sheets): the robust engine
        // accepts it. It can be slow, so it is only the fallback.
        let robust = Manifold::from_mesh_gl_robust(&mesh);
        if robust.status() == ManifoldError::NoError {
            return Ok(robust);
        }
        return Err(BooleanError::new(format!(
            "the {side} mesh was rejected by the kernel ({}; robust engine: {})",
            status,
            robust.status()
        )));
    }
    Ok(manifold)
}

/// Apply a boolean to two meshes. Both must be closed, oriented solids.
pub fn boolean(a: &Geometry, b: &Geometry, op: BoolOp) -> Result<Geometry, BooleanError> {
    let left = import(a, "left")?;
    let right = import(b, "right")?;
    let result = match op {
        BoolOp::Union => left.union(&right),
        BoolOp::Cut => left.difference(&right),
        BoolOp::Intersect => left.intersection(&right),
    };
    let status = result.status();
    if status != ManifoldError::NoError {
        return Err(BooleanError::new(format!("the kernel failed ({}): {status}", op.name())));
    }
    Ok(from_mesh_gl(&result.get_mesh_gl(-1)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{box_mesh, cylinder_mesh, revolve_mesh, Stats};
    use glam::Mat4;

    fn moved(mut geometry: Geometry, x: f32, y: f32, z: f32) -> Geometry {
        geometry.transform(Mat4::from_translation(Vec3::new(x, y, z)));
        geometry
    }

    fn box_at(w: f64, d: f64, h: f64, x: f32, y: f32, z: f32) -> Geometry {
        moved(box_mesh(w, d, h, None), x, y, z)
    }

    fn run(a: &Geometry, b: &Geometry, op: BoolOp) -> Geometry {
        boolean(a, b, op).unwrap_or_else(|error| panic!("{} failed: {error}", op.name()))
    }

    fn watertight(geometry: &Geometry) -> Stats {
        let stats = geometry.stats();
        assert!(stats.watertight(), "not watertight: {stats:?}");
        stats
    }

    #[test]
    fn conversion_round_trips_a_box() {
        let original = box_mesh(2.0, 4.0, 6.0, None);
        let manifold = Manifold::from_mesh_gl(&to_mesh_gl(&original));
        assert_eq!(manifold.status(), ManifoldError::NoError);
        let back = from_mesh_gl(&manifold.get_mesh_gl(-1));

        let (before, after) = (original.stats(), back.stats());
        assert!(after.watertight(), "{after:?}");
        assert_eq!(before.triangles, after.triangles);
        assert_eq!(before.shells, after.shells);
        assert_eq!(before.genus, after.genus);
        assert!((before.volume - after.volume).abs() < 1e-6);

        // Flat shading survives: the box's seams stay split and every normal
        // is an axis unit vector.
        for normal in &back.normals {
            assert!((normal.length() - 1.0).abs() < 1e-5, "normal {normal:?}");
            let axis = normal.abs().max_element();
            assert!(axis > 0.999, "non-axis normal {normal:?}");
        }
    }

    #[test]
    fn cut_subtracts_volume() {
        let a = box_mesh(2.0, 2.0, 2.0, None);
        let b = box_at(1.0, 1.0, 1.0, 0.5, 0.5, 0.5);
        let out = run(&a, &b, BoolOp::Cut);
        let stats = watertight(&out);
        assert_eq!(stats.shells, 1);
        assert!((stats.volume - 7.0).abs() < 1e-4, "volume {}", stats.volume);
    }

    #[test]
    fn union_and_intersect_agree_with_hand_arithmetic() {
        // A: 2x2x2 cube (8). B: 1x1x1 cube overlapping A by 0.5x1x1.
        let a = box_mesh(2.0, 2.0, 2.0, None);
        let b = box_at(1.0, 1.0, 1.0, 1.0, 0.0, 0.0);
        let union = watertight(&run(&a, &b, BoolOp::Union));
        let intersect = watertight(&run(&a, &b, BoolOp::Intersect));
        assert!((union.volume - 8.5).abs() < 1e-4, "union {}", union.volume);
        assert!((intersect.volume - 0.5).abs() < 1e-4, "intersect {}", intersect.volume);
    }

    #[test]
    fn box_with_a_drilled_hole_is_genus_1() {
        let block = box_mesh(0.6, 0.6, 0.4, Some(0.0));
        let drill = cylinder_mesh(0.15, 0.8, 32, Some(-0.2));
        let out = run(&block, &drill, BoolOp::Cut);
        let stats = watertight(&out);
        assert_eq!(stats.shells, 1, "{stats:?}");
        assert_eq!(stats.genus, Some(1), "{stats:?}");
        let expected = 0.6 * 0.6 * 0.4 - std::f64::consts::PI * 0.15 * 0.15 * 0.4;
        assert!(
            (stats.volume - expected).abs() / expected < 0.02,
            "volume {} expected {expected}",
            stats.volume
        );
    }

    #[test]
    fn mug_with_a_unioned_handle_is_genus_1() {
        // A hollow cup: closed profile, outer wall r=0.4, inner r=0.34.
        let cup = revolve_mesh(
            &[(0.0, 0.0), (0.4, 0.0), (0.4, 0.55), (0.34, 0.55), (0.34, 0.06), (0.0, 0.06)],
            48,
        );
        // A rectangular handle that bites into the wall at top and bottom.
        let top = box_at(0.16, 0.08, 0.08, 0.43, 0.0, 0.48);
        let bottom = box_at(0.16, 0.08, 0.08, 0.43, 0.0, 0.16);
        let outer = box_at(0.08, 0.08, 0.32, 0.48, 0.0, 0.32);
        let handle = run(&run(&top, &bottom, BoolOp::Union), &outer, BoolOp::Union);
        let mug = run(&cup, &handle, BoolOp::Union);

        let stats = watertight(&mug);
        assert_eq!(stats.shells, 1, "{stats:?}");
        assert_eq!(stats.genus, Some(1), "{stats:?}");
        assert!(stats.volume > cup.stats().volume, "handle should add material");
    }

    #[test]
    fn cut_through_the_middle_splits_into_two_shells() {
        let block = box_mesh(2.0, 1.0, 1.0, None);
        let slab = box_mesh(0.4, 2.0, 2.0, None);
        let out = run(&block, &slab, BoolOp::Cut);
        let stats = watertight(&out);
        assert_eq!(stats.shells, 2, "{stats:?}");
        assert!((stats.volume - 1.6).abs() < 1e-4, "volume {}", stats.volume);
    }

    #[test]
    fn union_of_disjoint_boxes_keeps_two_shells() {
        let a = box_mesh(1.0, 1.0, 1.0, None);
        let b = box_at(1.0, 1.0, 1.0, 3.0, 0.0, 0.0);
        let stats = watertight(&run(&a, &b, BoolOp::Union));
        assert_eq!(stats.shells, 2);
        assert!((stats.volume - 2.0).abs() < 1e-5, "volume {}", stats.volume);
    }

    #[test]
    fn intersecting_disjoint_boxes_is_empty() {
        let a = box_mesh(1.0, 1.0, 1.0, None);
        let b = box_at(1.0, 1.0, 1.0, 3.0, 0.0, 0.0);
        let out = run(&a, &b, BoolOp::Intersect);
        assert_eq!(out.triangle_count(), 0);
        assert_eq!(out.stats().volume, 0.0);
    }

    #[test]
    fn booleans_keep_unit_normals() {
        let a = box_mesh(1.0, 1.0, 1.0, None);
        let b = moved(cylinder_mesh(0.4, 1.5, 16, None), 0.3, 0.0, 0.0);
        let out = run(&a, &b, BoolOp::Union);
        assert!(!out.normals.is_empty());
        for (index, normal) in out.normals.iter().enumerate() {
            assert!((normal.length() - 1.0).abs() < 1e-4, "normal {index} = {normal:?}");
        }
        // The box's flat faces keep their axis-aligned normals.
        assert!(out.normals.iter().any(|n| n.abs().max_element() > 0.999));
    }

    #[test]
    fn boolean_volume_invariants_hold_for_random_boxes() {
        // Deterministic xorshift, so a failure is reproducible.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };

        for case in 0..12 {
            let (aw, ad, ah) = (0.5 + next(), 0.5 + next(), 0.5 + next());
            let (bw, bd, bh) = (0.5 + next(), 0.5 + next(), 0.5 + next());
            let (bx, by, bz) = (next() as f32 - 0.5, next() as f32 - 0.5, next() as f32 - 0.5);
            let a = box_mesh(aw, ad, ah, None);
            let b = box_at(bw, bd, bh, bx, by, bz);
            let (sa, sb) = (a.stats(), b.stats());

            let union = run(&a, &b, BoolOp::Union);
            let intersect = run(&a, &b, BoolOp::Intersect);
            let cut = run(&a, &b, BoolOp::Cut);
            for out in [&union, &intersect, &cut] {
                let stats = out.stats();
                assert!(stats.watertight(), "case {case}: {stats:?}");
            }

            let (vu, vi, vc) =
                (union.stats().volume, intersect.stats().volume, cut.stats().volume);
            let scale = sa.volume.max(1.0);
            let eps = 1e-6 * scale;
            assert!(vc <= sa.volume + eps, "case {case}: cut {vc} > A {}", sa.volume);
            assert!(vu >= sa.volume.max(sb.volume) - eps, "case {case}: union {vu} too small");
            assert!(vu <= sa.volume + sb.volume + eps, "case {case}: union {vu} too large");
            assert!(
                (vi + vc - sa.volume).abs() < 1e-4 * scale,
                "case {case}: intersect {vi} + cut {vc} != A {}",
                sa.volume
            );
        }
    }
}
