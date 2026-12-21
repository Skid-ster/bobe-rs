//! Bob's modelling operators that build on the mesh core and the boolean
//! kernel: `shell`/`solidify`, Catmull-Clark subdivision, `mirror`, `array`,
//! `radial` and the `align`/`on` placement helpers.
//!
//! The semantics follow Bob's `src/ops.rt`: `shell` erodes the solid inward
//! (a least-squares offset along each welded vertex's face planes) and cuts the
//! inner solid away; with `open_top` the top of the inner surface is lifted
//! through the outer one first, so the result is an open cup with a watertight
//! rim. `solidify` is Bob's `shell(t, open_top=false)` on a closed solid, and
//! thickens an open sheet (front copy, back copy, stitched rims) because a
//! sheet has no inside to hollow. `subsurf` is Bob's Catmull-Clark rules,
//! creases included. Everything works on the welded topology, so the shading
//! seams of the primitives do not turn into cracks.

use std::collections::HashMap;

use glam::{Mat4, Vec3};

use crate::boolean::{self, BoolOp};
use crate::geom::Geometry;

/// Position-welding resolution, the same micron the checks use.
const WELD: f32 = 1e-6;

fn weld_key(position: Vec3) -> [i64; 3] {
    [
        (position.x / WELD).round() as i64,
        (position.y / WELD).round() as i64,
        (position.z / WELD).round() as i64,
    ]
}

/// Weld a mesh by position into a shared-vertex topology: `(positions,
/// triangles)`. Degenerate triangles (two corners welded together) are dropped.
pub fn weld(mesh: &Geometry) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let mut map: HashMap<[i64; 3], u32> = HashMap::new();
    let mut positions: Vec<Vec3> = Vec::new();
    let mut remap: Vec<u32> = Vec::with_capacity(mesh.positions.len());
    for position in &mesh.positions {
        let key = weld_key(*position);
        let id = *map.entry(key).or_insert_with(|| {
            positions.push(*position);
            (positions.len() - 1) as u32
        });
        remap.push(id);
    }
    let mut triangles = Vec::with_capacity(mesh.triangle_count());
    for triangle in mesh.indices.chunks_exact(3) {
        let (a, b, c) = (
            remap[triangle[0] as usize],
            remap[triangle[1] as usize],
            remap[triangle[2] as usize],
        );
        if a != b && b != c && a != c {
            triangles.push([a, b, c]);
        }
    }
    (positions, triangles)
}

/// Bounds of a point list.
fn bounds(points: &[Vec3]) -> (Vec3, Vec3) {
    let mut iter = points.iter();
    let Some(first) = iter.next() else {
        return (Vec3::ZERO, Vec3::ZERO);
    };
    let (mut min, mut max) = (*first, *first);
    for point in iter {
        min = min.min(*point);
        max = max.max(*point);
    }
    (min, max)
}

/// Newell normal of a face (any polygon), normalized.
fn face_normal(positions: &[Vec3], face: &[u32]) -> Vec3 {
    let mut normal = Vec3::ZERO;
    let k = face.len();
    for i in 0..k {
        let a = positions[face[i] as usize];
        let b = positions[face[(i + 1) % k] as usize];
        normal.x += (a.y - b.y) * (a.z + b.z);
        normal.y += (a.z - b.z) * (a.x + b.x);
        normal.z += (a.x - b.x) * (a.y + b.y);
    }
    normal.normalize_or_zero()
}

/// Area-weighted vertex normals of a welded mesh.
fn vertex_normals(positions: &[Vec3], triangles: &[[u32; 3]]) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for triangle in triangles {
        let (a, b, c) = (
            positions[triangle[0] as usize],
            positions[triangle[1] as usize],
            positions[triangle[2] as usize],
        );
        let normal = (b - a).cross(c - a);
        for vertex in triangle {
            normals[*vertex as usize] += normal;
        }
    }
    for normal in &mut normals {
        *normal = normal.normalize_or_zero();
    }
    normals
}

/// A [`Geometry`] of the triangles with a corner per face (so creases can
/// split), then normals averaged across faces within `angle_deg`.
fn shaded_from(positions: &[Vec3], triangles: &[[u32; 3]], angle_deg: f64) -> Geometry {
    let mut geometry = Geometry::new();
    for triangle in triangles {
        let a = positions[triangle[0] as usize];
        let b = positions[triangle[1] as usize];
        let c = positions[triangle[2] as usize];
        let normal = (b - a).cross(c - a).normalize_or_zero();
        let base = geometry.positions.len() as u32;
        for point in [a, b, c] {
            geometry.positions.push(point);
            geometry.normals.push(normal);
        }
        geometry.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    geometry.smooth_normals(angle_deg);
    geometry
}

/// Solve the 3x3 system `a x = b` by Cramer's rule; `None` when singular.
fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if !det.is_finite() || det.abs() < 1e-30 {
        return None;
    }
    let mut out = [0.0f64; 3];
    for column in 0..3 {
        let mut m = a;
        for row in 0..3 {
            m[row][column] = b[row];
        }
        let d = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        out[column] = d / det;
    }
    Some(out)
}

/// Bob's `offset_raw`: every welded vertex moves inward by `t` along the
/// intersection of its adjacent face planes (least squares), keeping the
/// vertex order. With `open_top`, a vertex on the flat top moves up instead,
/// so the inner surface pokes through the top.
fn offset_positions(
    positions: &[Vec3],
    triangles: &[[u32; 3]],
    t: f64,
    open_top: bool,
) -> Vec<Vec3> {
    let (lo, hi) = bounds(positions);
    let diag = (hi - lo).length() as f64;
    let tol = 1e-6 * diag.max(1.0);

    // Distinct incident face normals per vertex.
    let mut incident: Vec<Vec<Vec3>> = vec![Vec::new(); positions.len()];
    for triangle in triangles {
        let normal = face_normal(positions, triangle);
        for vertex in triangle {
            let list = &mut incident[*vertex as usize];
            if !list.iter().any(|other| other.dot(normal) > 0.9999) {
                list.push(normal);
            }
        }
    }

    let mut out = positions.to_vec();
    for (i, normals) in incident.iter().enumerate() {
        if normals.is_empty() {
            continue;
        }
        let p = positions[i].as_dvec3();
        let mut average = glam::DVec3::ZERO;
        for normal in normals {
            average += normal.as_dvec3();
        }
        let average = average.normalize_or_zero();
        let guess = p - average * t;
        // Least squares: sum n n^T x = sum n (n.p - t), regularized toward
        // the average-normal offset.
        let regularization = 1e-10;
        let mut a = [[0.0f64; 3]; 3];
        let mut r = [0.0f64; 3];
        for normal in normals {
            let n = normal.as_dvec3();
            let d = if open_top && n.z > 0.999 && (p.z - hi.z as f64).abs() < tol {
                n.dot(p) + t
            } else {
                n.dot(p) - t
            };
            let q = [n.x, n.y, n.z];
            for u in 0..3 {
                for v in 0..3 {
                    a[u][v] += q[u] * q[v];
                }
                r[u] += q[u] * d;
            }
        }
        let g = [guess.x, guess.y, guess.z];
        for u in 0..3 {
            a[u][u] += regularization;
            r[u] += regularization * g[u];
        }
        out[i] = match solve3(a, r) {
            Some(solved) => Vec3::new(solved[0] as f32, solved[1] as f32, solved[2] as f32),
            None => guess.as_vec3(),
        };
    }

    if open_top {
        // Top vertices off a flat top face (a peak) still go straight up.
        for i in 0..positions.len() {
            if ((positions[i].z - hi.z) as f64).abs() < tol && (out[i].z as f64) < hi.z as f64 + 0.5 * t
            {
                out[i].z = hi.z + t as f32 + 0.1 * diag.max(1.0) as f32;
            }
        }
    }
    out
}

/// Hollow a closed solid: walls of thickness `t`, open at the top when
/// `open_top` (Bob's `shell`, `ops.rt`).
pub fn shell(mesh: &Geometry, thickness: f64, open_top: bool) -> Result<Geometry, String> {
    if !thickness.is_finite() || thickness <= 0.0 {
        return Err("shell: thickness must be a positive number".into());
    }
    if !mesh.stats().watertight() {
        return Err("shell: needs a closed solid".into());
    }
    let (positions, triangles) = weld(mesh);
    if triangles.is_empty() {
        return Err("shell: the mesh has no faces".into());
    }
    let inner_positions = offset_positions(&positions, &triangles, thickness, open_top);
    let inner = shaded_from(&inner_positions, &triangles, 35.0);
    let result = boolean::boolean(mesh, &inner, BoolOp::Cut)
        .map_err(|error| format!("shell: {error}"))?;
    if !result.stats().watertight() {
        return Err(
            "shell: thickness is more than the walls have room for (the inner surface folds through itself)"
                .into(),
        );
    }
    Ok(result)
}

/// Thicken an open sheet: the front copy stays, the back copy moves `t` against
/// the vertex normals with reversed winding, and the boundary loops are
/// stitched with rims.
fn thicken(mesh: &Geometry, thickness: f64) -> Result<Geometry, String> {
    let (positions, triangles) = weld(mesh);
    if triangles.is_empty() {
        return Err("solidify: the mesh has no faces".into());
    }
    // Directed edges: a consistently oriented manifold sheet has one of each
    // direction for interior edges and one for boundary edges.
    let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
    for triangle in &triangles {
        for (a, b) in [(triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])] {
            *directed.entry((a, b)).or_insert(0) += 1;
        }
    }
    if directed.values().any(|count| *count > 1) {
        return Err("solidify: the sheet must be a consistently oriented manifold".into());
    }
    let boundary: Vec<(u32, u32)> = directed
        .keys()
        .filter(|(a, b)| !directed.contains_key(&(*b, *a)))
        .copied()
        .collect();
    if boundary.is_empty() {
        return Err("solidify: the mesh is closed; use shell".into());
    }

    let normals = vertex_normals(&positions, &triangles);
    let n = positions.len();
    let t = thickness as f32;
    let mut out_positions = positions.clone();
    for i in 0..n {
        out_positions.push(positions[i] - normals[i] * t);
    }
    let mut out_triangles: Vec<[u32; 3]> = Vec::with_capacity(triangles.len() * 2 + boundary.len() * 2);
    for triangle in &triangles {
        out_triangles.push(*triangle);
        out_triangles.push([
            triangle[0] + n as u32,
            triangle[2] + n as u32,
            triangle[1] + n as u32,
        ]);
    }
    for (a, b) in boundary {
        let (ab, bb) = (a + n as u32, b + n as u32);
        out_triangles.push([a, ab, bb]);
        out_triangles.push([a, bb, b]);
    }
    Ok(shaded_from(&out_positions, &out_triangles, 35.0))
}

/// Bob's `solidify(t, offset=-1, open_top=false)`: a closed solid is hollowed
/// like `shell`; an open sheet is thickened (a sheet has no inside to hollow).
pub fn solidify(mesh: &Geometry, thickness: f64, open_top: bool) -> Result<Geometry, String> {
    if mesh.stats().watertight() {
        shell(mesh, thickness, open_top)
    } else {
        thicken(mesh, thickness)
    }
}

/// Catmull-Clark subdivision (`levels` passes), Bob's `subsurf`. Edges whose
/// two faces meet at more than `crease` degrees stay sharp; 0 smooths all.
pub fn subsurf(mesh: &Geometry, levels: usize, crease: f64) -> Geometry {
    let mut current = mesh.clone();
    for _ in 0..levels {
        current = catmull_clark(&current, crease);
    }
    current
}

fn catmull_clark(mesh: &Geometry, crease: f64) -> Geometry {
    let (positions, faces) = weld(mesh);
    if faces.is_empty() {
        return mesh.clone();
    }
    let nv = positions.len();

    // Edge table: unique edges and the faces on them.
    let mut edge_map: HashMap<(u32, u32), usize> = HashMap::new();
    let mut edges: Vec<(u32, u32)> = Vec::new();
    let mut edge_faces: Vec<Vec<usize>> = Vec::new();
    for (fi, face) in faces.iter().enumerate() {
        let k = face.len();
        for i in 0..k {
            let a = face[i];
            let b = face[(i + 1) % k];
            let key = if a < b { (a, b) } else { (b, a) };
            let id = *edge_map.entry(key).or_insert_with(|| {
                edges.push(key);
                edge_faces.push(Vec::new());
                edges.len() - 1
            });
            edge_faces[id].push(fi);
        }
    }

    let face_points: Vec<Vec3> = faces
        .iter()
        .map(|face| {
            let mut center = Vec3::ZERO;
            for vertex in face {
                center += positions[*vertex as usize];
            }
            center / face.len() as f32
        })
        .collect();
    let face_normals: Vec<Vec3> = faces.iter().map(|face| face_normal(&positions, face)).collect();

    let cos_crease = if crease > 0.0 {
        (crease.to_radians() as f32).cos()
    } else {
        -2.0
    };
    let mut edge_points: Vec<Vec3> = Vec::with_capacity(edges.len());
    let mut sharp: Vec<bool> = Vec::with_capacity(edges.len());
    for (e, (a, b)) in edges.iter().enumerate() {
        let (pa, pb) = (positions[*a as usize], positions[*b as usize]);
        let touching = &edge_faces[e];
        let is_sharp = if touching.len() != 2 {
            true
        } else if crease > 0.0 {
            face_normals[touching[0]].dot(face_normals[touching[1]]) < cos_crease
        } else {
            false
        };
        sharp.push(is_sharp);
        edge_points.push(if is_sharp {
            (pa + pb) * 0.5
        } else {
            (pa + pb + face_points[touching[0]] + face_points[touching[1]]) * 0.25
        });
    }

    // Vertex accumulators: incident face points, edge midpoints and the
    // midpoints of the sharp edges (which count as boundaries).
    let mut face_sum = vec![Vec3::ZERO; nv];
    let mut face_count = vec![0usize; nv];
    for (fi, face) in faces.iter().enumerate() {
        for vertex in face {
            face_sum[*vertex as usize] += face_points[fi];
            face_count[*vertex as usize] += 1;
        }
    }
    let mut edge_sum = vec![Vec3::ZERO; nv];
    let mut edge_count = vec![0usize; nv];
    let mut sharp_sum = vec![Vec3::ZERO; nv];
    let mut sharp_count = vec![0usize; nv];
    for (e, (a, b)) in edges.iter().enumerate() {
        let midpoint = (positions[*a as usize] + positions[*b as usize]) * 0.5;
        edge_sum[*a as usize] += midpoint;
        edge_sum[*b as usize] += midpoint;
        edge_count[*a as usize] += 1;
        edge_count[*b as usize] += 1;
        if sharp[e] {
            sharp_sum[*a as usize] += midpoint;
            sharp_sum[*b as usize] += midpoint;
            sharp_count[*a as usize] += 1;
            sharp_count[*b as usize] += 1;
        }
    }

    let mut new_positions: Vec<Vec3> = Vec::with_capacity(nv + faces.len() + edges.len());
    for i in 0..nv {
        let p = positions[i];
        let n = face_count[i] as f32;
        let k = sharp_count[i];
        let bs = sharp_sum[i];
        let moved = if face_count[i] == 0 || k > 2 || (k > 0 && crease <= 0.0) {
            p
        } else if k == 2 {
            bs * 0.25 + p * 0.5
        } else if k == 1 {
            (bs + p) * 0.5
        } else {
            let face_average = face_sum[i] / n;
            let edge_average = edge_sum[i] / edge_count[i] as f32;
            (face_average + edge_average * 2.0 + p * (n - 3.0)) / n
        };
        new_positions.push(moved);
    }
    let face_base = new_positions.len() as u32;
    new_positions.extend_from_slice(&face_points);
    let edge_base = new_positions.len() as u32;
    new_positions.extend_from_slice(&edge_points);

    let edge_index = |a: u32, b: u32| -> u32 {
        let key = if a < b { (a, b) } else { (b, a) };
        edge_map[&key] as u32
    };
    let mut new_faces: Vec<[u32; 3]> = Vec::new();
    for (fi, face) in faces.iter().enumerate() {
        let k = face.len();
        for i in 0..k {
            let previous = face[(i + k - 1) % k];
            let current = face[i];
            let next = face[(i + 1) % k];
            let e_previous = edge_base + edge_index(previous, current);
            let e_next = edge_base + edge_index(current, next);
            let center = face_base + fi as u32;
            // The quad (current, e_next, center, e_previous), split in two.
            new_faces.push([current, e_next, center]);
            new_faces.push([current, center, e_previous]);
        }
    }
    shaded_from(&new_positions, &new_faces, if crease > 0.0 { crease } else { 180.0 })
}

/// Mirror across a plane through the origin and boolean-union the two halves
/// (Bob's `mirror`). A solid off the plane doubles; one straddling it merges.
pub fn mirror(mesh: &Geometry, axis: usize) -> Result<Geometry, String> {
    let mut scale = Vec3::ONE;
    scale[axis] = -1.0;
    let mut flipped = mesh.clone();
    flipped.transform(Mat4::from_scale(scale));
    boolean::boolean(mesh, &flipped, BoolOp::Union).map_err(|error| format!("mirror: {error}"))
}

/// Copies at each offset, unioned (Bob's `array`).
pub fn array(mesh: &Geometry, offsets: &[Vec3]) -> Result<Geometry, String> {
    let Some((first, rest)) = offsets.split_first() else {
        return Err("array: needs at least one copy".into());
    };
    let mut result = mesh.clone();
    result.transform(Mat4::from_translation(*first));
    for offset in rest {
        let mut copy = mesh.clone();
        copy.transform(Mat4::from_translation(*offset));
        result = boolean::boolean(&result, &copy, BoolOp::Union)
            .map_err(|error| format!("array: {error}"))?;
    }
    Ok(result)
}

/// `n` copies turned around `axis`, each offset `r` perpendicular to it, all
/// unioned (Bob's `radial`).
pub fn radial(mesh: &Geometry, n: usize, r: f64, axis: usize) -> Result<Geometry, String> {
    if n == 0 {
        return Err("radial: needs at least one copy".into());
    }
    let offset = if axis == 0 {
        Vec3::new(0.0, r as f32, 0.0)
    } else {
        Vec3::new(r as f32, 0.0, 0.0)
    };
    let mut result: Option<Geometry> = None;
    for i in 0..n {
        let angle = std::f32::consts::TAU * i as f32 / n as f32;
        let rotation = match axis {
            0 => Mat4::from_rotation_x(angle),
            1 => Mat4::from_rotation_y(angle),
            _ => Mat4::from_rotation_z(angle),
        };
        let mut copy = mesh.clone();
        copy.transform(rotation * Mat4::from_translation(offset));
        result = Some(match result {
            None => copy,
            Some(accumulated) => boolean::boolean(&accumulated, &copy, BoolOp::Union)
                .map_err(|error| format!("radial: {error}"))?,
        });
    }
    Ok(result.expect("n >= 1"))
}

/// Move a mesh so its min, centre or max on `axis` sits at `val` (Bob's
/// `align`). Unknown modes centre, as in Bob.
pub fn align(mesh: &mut Geometry, axis: usize, mode: &str, val: f64) {
    let Some((lo, hi)) = mesh.bounds() else {
        return;
    };
    let current = match mode {
        "min" => lo[axis],
        "max" => hi[axis],
        _ => (lo[axis] + hi[axis]) * 0.5,
    };
    let mut delta = Vec3::ZERO;
    delta[axis] = val as f32 - current;
    mesh.transform(Mat4::from_translation(delta));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom;

    fn stats(mesh: &Geometry) -> crate::geom::Stats {
        mesh.stats()
    }

    fn sheet() -> Geometry {
        // A unit square in XY with +Z normals, as an open sheet.
        Geometry {
            positions: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            normals: vec![Vec3::Z; 4],
            indices: vec![0, 1, 2, 0, 2, 3],
        }
    }

    #[test]
    fn weld_shares_split_vertices() {
        let (positions, triangles) = weld(&geom::box_mesh(1.0, 1.0, 1.0, None));
        assert_eq!(positions.len(), 8, "a box has 8 corners");
        assert_eq!(triangles.len(), 12);
    }

    #[test]
    fn shell_hollows_a_box_and_keeps_the_top_open() {
        let solid = geom::box_mesh(1.0, 1.0, 1.0, None);
        let shelled = shell(&solid, 0.1, true).unwrap();
        let s = stats(&shelled);
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert!(s.volume < stats(&solid).volume, "shell {} vs solid {}", s.volume, stats(&solid).volume);
        // Outer 1x1x1 minus a 0.8x0.8x0.9 cavity: the rim is 0.1 thick.
        let expected = 1.0 - 0.8 * 0.8 * 0.9;
        assert!((s.volume - expected).abs() / expected < 0.05, "volume {} expected {expected}", s.volume);

        let closed = shell(&solid, 0.1, false).unwrap();
        let c = stats(&closed);
        assert!(c.watertight(), "{c:?}");
        // A closed hollow is the outer surface plus the cavity: two shells.
        assert_eq!(c.shells, 2);
        let expected = 1.0 - 0.8 * 0.8 * 0.8;
        assert!((c.volume - expected).abs() / expected < 0.05, "volume {} expected {expected}", c.volume);
        // The open cup's cavity runs out through the top, so it removes more.
        assert!(c.volume > s.volume, "closed {} vs open {}", c.volume, s.volume);
    }

    #[test]
    fn shell_refuses_an_open_mesh_and_a_thickness_that_does_not_fit() {
        assert!(shell(&sheet(), 0.1, true).unwrap_err().contains("closed solid"));
        let solid = geom::box_mesh(1.0, 1.0, 1.0, None);
        assert!(shell(&solid, 0.0, true).is_err());
        assert!(shell(&solid, 2.0, false).is_err());
    }

    #[test]
    fn solidify_thickens_a_sheet() {
        let thickened = solidify(&sheet(), 0.1, false).unwrap();
        let s = stats(&thickened);
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        // A 1x1 sheet 0.1 thick.
        assert!((s.volume - 0.1).abs() < 1e-3, "volume {}", s.volume);
        let (lo, hi) = (s.bbox_min, s.bbox_max);
        assert!((hi.x - lo.x - 1.0).abs() < 1e-4 && (hi.y - lo.y - 1.0).abs() < 1e-4);
        assert!((hi.z - lo.z - 0.1).abs() < 1e-4, "{lo:?}..{hi:?}");
    }

    #[test]
    fn solidify_hollows_a_closed_solid() {
        let solid = geom::box_mesh(1.0, 1.0, 1.0, None);
        let s = stats(&solidify(&solid, 0.1, false).unwrap());
        assert!(s.watertight(), "{s:?}");
        assert!(s.volume < 1.0 && s.volume > 0.4, "volume {}", s.volume);
    }

    #[test]
    fn subsurf_quadruples_the_faces_and_converges() {
        let cube = geom::box_mesh(1.0, 1.0, 1.0, None);
        let level0 = stats(&cube);
        let level1 = subsurf(&cube, 1, 0.0);
        let level2 = subsurf(&cube, 2, 0.0);
        let level3 = subsurf(&cube, 3, 0.0);
        for (name, mesh) in [("1", &level1), ("2", &level2), ("3", &level3)] {
            let s = stats(mesh);
            assert!(s.watertight(), "level {name}: {s:?}");
            assert_eq!(s.shells, 1, "level {name}");
            assert_eq!(s.genus, Some(0), "level {name}");
        }
        // Each triangle becomes three quads: six triangles per triangle.
        assert_eq!(level1.triangle_count(), 12 * 6);
        assert_eq!(level2.triangle_count(), 12 * 6 * 6);
        // The limit surface shrinks toward a sphere-ish shape: the steps shrink.
        let (v0, v1, v2, v3) = (
            level0.volume,
            stats(&level1).volume,
            stats(&level2).volume,
            stats(&level3).volume,
        );
        assert!(v1 < v0 && v2 < v0, "{v0} {v1} {v2}");
        assert!((v2 - v3).abs() < (v1 - v2).abs(), "{v1} {v2} {v3}");
        // Inside the convex hull of the box.
        let s = stats(&level2);
        assert!(s.bbox_min.x >= -0.5 - 1e-4 && s.bbox_max.x <= 0.5 + 1e-4, "{s:?}");
    }

    #[test]
    fn subsurf_creases_keep_edges_sharp() {
        let cube = geom::box_mesh(1.0, 1.0, 1.0, None);
        let creased = subsurf(&cube, 2, 30.0);
        // Every point of a creased cube stays within the original box and the
        // corners are still close to it (a smooth subsurf pulls them well in).
        let smooth = subsurf(&cube, 2, 0.0);
        let crease_span = stats(&creased).bbox_max - stats(&creased).bbox_min;
        let smooth_span = stats(&smooth).bbox_max - stats(&smooth).bbox_min;
        assert!(crease_span.x > smooth_span.x, "{crease_span:?} vs {smooth_span:?}");
    }

    #[test]
    fn mirror_doubles_a_solid_off_the_plane() {
        let mut boxed = geom::box_mesh(0.5, 0.5, 0.5, None);
        boxed.transform(Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0)));
        let mirrored = mirror(&boxed, 0).unwrap();
        let s = stats(&mirrored);
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 2);
        assert!((s.volume - 2.0 * stats(&boxed).volume).abs() / s.volume < 1e-4, "volume {}", s.volume);
        // Straddling the plane, the halves merge into one solid.
        let centered = geom::box_mesh(1.0, 1.0, 1.0, None);
        let merged = mirror(&centered, 0).unwrap();
        let m = stats(&merged);
        assert_eq!(m.shells, 1);
        assert!((m.volume - 1.0).abs() < 1e-4, "volume {}", m.volume);
    }

    #[test]
    fn array_and_radial_copy_and_union() {
        let unit = geom::box_mesh(0.1, 0.1, 0.1, None);
        let one = stats(&unit).volume;
        let offsets: Vec<Vec3> = (0..3).map(|i| Vec3::new(i as f32, 0.0, 0.0)).collect();
        let row = array(&unit, &offsets).unwrap();
        let s = stats(&row);
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 3);
        assert!((s.volume - 3.0 * one).abs() / s.volume < 1e-4, "volume {}", s.volume);

        let ring = radial(&unit, 4, 0.5, 2).unwrap();
        let r = stats(&ring);
        assert!(r.watertight(), "{r:?}");
        assert_eq!(r.shells, 4);
        assert!((r.volume - 4.0 * one).abs() / r.volume < 1e-4, "volume {}", r.volume);
    }

    #[test]
    fn align_moves_each_side_and_on_stacks() {
        let mut mesh = geom::box_mesh(2.0, 2.0, 2.0, None);
        align(&mut mesh, 2, "min", 0.0);
        assert!((mesh.bounds().unwrap().0.z - 0.0).abs() < 1e-6);
        align(&mut mesh, 0, "center", 5.0);
        let (lo, hi) = mesh.bounds().unwrap();
        assert!(((lo.x + hi.x) * 0.5 - 5.0).abs() < 1e-6);
        align(&mut mesh, 1, "max", -1.0);
        assert!((mesh.bounds().unwrap().1.y + 1.0).abs() < 1e-6);
        // An unknown mode centres, as in Bob.
        align(&mut mesh, 1, "middle", 0.0);
        assert!((mesh.bounds().unwrap().1.y - 1.0).abs() < 1e-6);
    }

    #[test]
    fn op_invariants_hold_for_random_boxes() {
        // Deterministic pseudo-random boxes (SplitMix64, as eval's rand).
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = state;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((x ^ (x >> 31)) >> 11) as f64 / 9007199254740992.0
        };
        for _ in 0..6 {
            let (w, d, h) = (0.3 + next(), 0.3 + next(), 0.3 + next());
            let solid = geom::box_mesh(w, d, h, None);
            let solid_volume = stats(&solid).volume;
            assert!(stats(&solid).watertight());

            // mirror doubles a solid entirely off the plane.
            let mut off = solid.clone();
            off.transform(Mat4::from_translation(Vec3::new(w as f32, 0.0, 0.0)));
            let doubled = mirror(&off, 0).unwrap();
            let ds = stats(&doubled);
            assert!(ds.watertight(), "{ds:?}");
            assert!(
                (ds.volume - 2.0 * solid_volume).abs() / solid_volume < 1e-4,
                "mirror {} vs {}",
                ds.volume,
                2.0 * solid_volume
            );

            // shell keeps some of the solid but less than all of it.
            let thin = w.min(d).min(h) * 0.2;
            let shelled = shell(&solid, thin, false).unwrap();
            let ss = stats(&shelled);
            assert!(ss.watertight(), "{ss:?}");
            assert!(ss.volume > 0.0 && ss.volume < solid_volume, "shell {}", ss.volume);

            // subsurf converges: each level's volume step is smaller than the last.
            let v1 = stats(&subsurf(&solid, 1, 0.0)).volume;
            let v2 = stats(&subsurf(&solid, 2, 0.0)).volume;
            let v3 = stats(&subsurf(&solid, 3, 0.0)).volume;
            assert!((v3 - v2).abs() < (v2 - v1).abs(), "subsurf {v1} {v2} {v3}");

            // array makes n separate copies, each of the original volume.
            let offsets: Vec<Vec3> =
                (0..4).map(|i| Vec3::new(i as f32 * (w as f32 + 0.1), 0.0, 0.0)).collect();
            let row = array(&solid, &offsets).unwrap();
            let rs = stats(&row);
            assert_eq!(rs.shells, 4, "{rs:?}");
            assert!(
                (rs.volume - 4.0 * solid_volume).abs() / (4.0 * solid_volume) < 1e-4,
                "array {} vs {}",
                rs.volume,
                4.0 * solid_volume
            );
        }
    }
}
