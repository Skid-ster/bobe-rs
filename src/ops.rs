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

use glam::{DVec3, Mat4, Vec3};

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
/// vertex order. A flat top face at height `top` (within `tol`) moves up
/// instead, so the walls beside it stay parallel to the outside (open shells).
fn offset_raw_d(
    positions: &[DVec3],
    triangles: &[[u32; 3]],
    t: f64,
    top: f64,
    tol: f64,
) -> Vec<DVec3> {
    let mut incident: Vec<Vec<DVec3>> = vec![Vec::new(); positions.len()];
    for triangle in triangles {
        let a = positions[triangle[0] as usize];
        let b = positions[triangle[1] as usize];
        let c = positions[triangle[2] as usize];
        let normal = (b - a).cross(c - a).normalize_or_zero();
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
        let p = positions[i];
        let average = normals.iter().sum::<DVec3>().normalize_or_zero();
        let guess = p - average * t;
        // Least squares: sum n n^T x = sum n (n.p - t), regularized toward
        // the average-normal offset.
        let regularization = 1e-10;
        let mut a = [[0.0f64; 3]; 3];
        let mut r = [0.0f64; 3];
        for normal in normals {
            let n = *normal;
            let d = if n.z > 0.999 && (p.z - top).abs() < tol {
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
            Some(solved) => DVec3::new(solved[0], solved[1], solved[2]),
            None => guess,
        };
    }

    // A vertex inside a straight edge sees only the two normals beside it, so
    // the solve keeps its place along the edge while the corners at the ends
    // slide; on a short wall they pass it and the surface folds. Put it back
    // between its corners, in proportion.
    let n = positions.len();
    let mut adjacent: Vec<Vec<u32>> = vec![Vec::new(); n];
    for triangle in triangles {
        for j in 0..3 {
            let a = triangle[j];
            let b = triangle[(j + 1) % 3];
            adjacent[a as usize].push(b);
            adjacent[b as usize].push(a);
        }
    }
    let mut moved: Vec<(usize, DVec3)> = Vec::new();
    for i in 0..n {
        let normals = &incident[i];
        if normals.len() != 2 {
            continue;
        }
        let e = normals[0].cross(normals[1]).normalize_or_zero();
        let p = positions[i];
        // The corner reached walking along d through such vertices.
        let corner = |d: DVec3| -> Option<usize> {
            let mut current = i;
            for _ in 0..n {
                let pc = positions[current];
                let mut next = usize::MAX;
                for b in &adjacent[current] {
                    if (positions[*b as usize] - pc).normalize_or_zero().dot(d) > 1.0 - 1e-9 {
                        next = *b as usize;
                    }
                }
                if next == usize::MAX {
                    return None;
                }
                let nb = &incident[next];
                if nb.len() != 2
                    || nb.iter().any(|q| q.dot(normals[0]) < 0.9999 && q.dot(normals[1]) < 0.9999)
                {
                    return Some(next);
                }
                current = next;
            }
            None
        };
        if let (Some(ca), Some(cb)) = (corner(-e), corner(e)) {
            let pa = positions[ca];
            let ab = positions[cb] - pa;
            let l2 = ab.length_squared();
            if l2 > 1e-24 {
                let s = (p - pa).dot(ab) / l2;
                let qa = out[ca];
                moved.push((i, qa + (out[cb] - qa) * s));
            }
        }
    }
    for (vi, q) in moved {
        out[vi] = q;
    }
    out
}

/// Offset every surface inward by `t` (negative moves it outward), Bob's
/// `offset_inward`: the plane solve above, then the mesh is used as is.
pub fn offset_inward(mesh: &Geometry, t: f64) -> Result<Geometry, String> {
    if !t.is_finite() {
        return Err("offset: the distance must be a finite number".into());
    }
    let (positions, triangles) = weld(mesh);
    if triangles.is_empty() {
        return Err("offset: needs a part".into());
    }
    let input: Vec<DVec3> = positions.iter().map(|p| p.as_dvec3()).collect();
    let moved = offset_raw_d(&input, &triangles, t, 0.0, -1.0);
    let flat: Vec<Vec3> = moved.iter().map(|p| p.as_vec3()).collect();
    Ok(shaded_from(&flat, &triangles, 35.0))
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
    let (lo, hi) = bounds(&positions);
    let diag = (hi - lo).length() as f64;
    let tol = 1e-6 * diag.max(1.0);
    let input: Vec<DVec3> = positions.iter().map(|p| p.as_dvec3()).collect();
    let mut moved = offset_raw_d(
        &input,
        &triangles,
        thickness,
        if open_top { hi.z as f64 } else { -1.0 },
        if open_top { tol } else { -1.0 },
    );
    if open_top {
        // Top vertices off a flat top face (a peak) still go straight up.
        for i in 0..positions.len() {
            if ((positions[i].z - hi.z) as f64).abs() < tol
                && moved[i].z < hi.z as f64 + 0.5 * thickness
            {
                moved[i].z = hi.z as f64 + thickness + 0.1 * diag.max(1.0);
            }
        }
    }
    let inner_positions: Vec<Vec3> = moved.iter().map(|p| p.as_vec3()).collect();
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

// ---------------------------------------------------------------------------
// Deform (Sculta's bend, twist, taper, lattice and curve)
// ---------------------------------------------------------------------------

fn bounds_d(points: &[DVec3]) -> (DVec3, DVec3) {
    let mut iter = points.iter();
    let Some(first) = iter.next() else {
        return (DVec3::ZERO, DVec3::ZERO);
    };
    let (mut lo, mut hi) = (*first, *first);
    for p in iter {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    (lo, hi)
}

/// Point (i, j) of triangle a b c cut into n x n:
/// `a + (b - a) i / n + (c - a) j / n`.
fn grid(a: DVec3, b: DVec3, c: DVec3, n: usize, i: usize, j: usize) -> DVec3 {
    a + (b - a) * (i as f64 / n as f64) + (c - a) * (j as f64 / n as f64)
}

/// One point on edge u -> v at fraction k / n, shared exactly by both
/// triangles of the edge (the point is always computed from the canonical
/// direction, so the two sides get bit-identical positions).
fn edge_grid_id(
    u: u32,
    v: u32,
    k: usize,
    positions: &[DVec3],
    n: usize,
    out: &mut Vec<DVec3>,
    edges: &mut HashMap<(u32, u32, usize), u32>,
) -> u32 {
    let (key, start, end, index) = if u < v {
        ((u, v, k), u, v, k)
    } else {
        ((v, u, n - k), v, u, n - k)
    };
    *edges.entry(key).or_insert_with(|| {
        let p = positions[start as usize];
        let q = positions[end as usize];
        out.push(p + (q - p) * (index as f64 / n as f64));
        (out.len() - 1) as u32
    })
}

fn grid_id(
    triangle: &[u32; 3],
    positions: &[DVec3],
    n: usize,
    i: usize,
    j: usize,
    out: &mut Vec<DVec3>,
    edges: &mut HashMap<(u32, u32, usize), u32>,
) -> u32 {
    let (ta, tb, tc) = (triangle[0], triangle[1], triangle[2]);
    if j == 0 {
        return edge_grid_id(ta, tb, i, positions, n, out, edges);
    }
    if i == 0 {
        return edge_grid_id(ta, tc, j, positions, n, out, edges);
    }
    if i + j == n {
        return edge_grid_id(tb, tc, j, positions, n, out, edges);
    }
    out.push(grid(
        positions[ta as usize],
        positions[tb as usize],
        positions[tc as usize],
        n,
        i,
        j,
    ));
    (out.len() - 1) as u32
}

/// Cut every triangle into n x n pieces, sharing the edge points.
fn deform_grid(
    positions: &[DVec3],
    triangles: &[[u32; 3]],
    n: usize,
) -> (Vec<DVec3>, Vec<[u32; 3]>) {
    let mut out_positions: Vec<DVec3> = Vec::new();
    let mut out_triangles: Vec<[u32; 3]> = Vec::new();
    let mut edges: HashMap<(u32, u32, usize), u32> = HashMap::new();
    for triangle in triangles {
        let mut ids = vec![u32::MAX; (n + 1) * (n + 1)];
        for i in 0..=n {
            for j in 0..=(n - i) {
                ids[i * (n + 1) + j] =
                    grid_id(triangle, positions, n, i, j, &mut out_positions, &mut edges);
            }
        }
        let id = |i: usize, j: usize| ids[i * (n + 1) + j];
        for i in 0..n {
            for j in 0..(n - i) {
                let (p, q, r) = (id(i, j), id(i + 1, j), id(i, j + 1));
                out_triangles.push([p, q, r]);
                if i + j + 1 < n {
                    out_triangles.push([q, id(i + 1, j + 1), r]);
                }
            }
        }
    }
    (out_positions, out_triangles)
}

/// Replace component `a` of v with `x`.
fn put(mut v: DVec3, a: usize, x: f64) -> DVec3 {
    v[a] = x;
    v
}

/// Turn v by the rotation that takes direction a to b (unchanged when parallel).
fn turn(v: DVec3, a: DVec3, b: DVec3) -> DVec3 {
    let axis = a.cross(b);
    let s = axis.length();
    if s <= 1e-9 {
        return v;
    }
    let k = axis / s;
    let g = s.atan2(a.dot(b).clamp(-1.0, 1.0));
    (v * g.cos() + k.cross(v) * g.sin() + k * (k.dot(v) * (1.0 - g.cos()))).normalize_or_zero()
}

/// How finely to cut the triangles before deforming: up to four halvings
/// until no edge is longer than 1.15 times the part's length along the axis
/// over `steps`, while the triangle count stays under 40k. Returns the grid
/// and its triangles.
fn deform_prepare(
    positions: &[DVec3],
    triangles: &[[u32; 3]],
    len: f64,
    steps: usize,
) -> (Vec<DVec3>, Vec<[u32; 3]>) {
    let mut longest = 0.0f64;
    for t in triangles {
        let (a, b, c) = (
            positions[t[0] as usize],
            positions[t[1] as usize],
            positions[t[2] as usize],
        );
        longest = longest.max((a - b).length()).max((b - c).length()).max((c - a).length());
    }
    let mut n = 1usize;
    while n < 16
        && longest > (len / steps as f64).max(1e-4) * 1.15
        && triangles.len() * n * n * 4 <= 40000
    {
        n *= 2;
        longest *= 0.5;
    }
    deform_grid(positions, triangles, n)
}

/// Orient and shade a deformed grid back into a `Geometry`.
fn deformed_geometry(positions: Vec<DVec3>, mut triangles: Vec<[u32; 3]>) -> Geometry {
    let volume: f64 = triangles
        .iter()
        .map(|t| {
            let a = positions[t[0] as usize];
            let b = positions[t[1] as usize];
            let c = positions[t[2] as usize];
            a.dot(b.cross(c)) / 6.0
        })
        .sum();
    if volume < 0.0 {
        for t in &mut triangles {
            t.swap(1, 2);
        }
    }
    let flat: Vec<Vec3> = positions.iter().map(|p| p.as_vec3()).collect();
    shaded_from(&flat, &triangles, 35.0)
}

/// Sculta's deform: mode 0 bend, 1 twist or 2 taper along `axis` by `angle`
/// degrees or `factor`, or 4 lattice the part's box into the 8 corners in
/// (x, y, z) bit order.
pub fn deform(
    mesh: &Geometry,
    mode: usize,
    axis: usize,
    angle: f64,
    factor: f64,
    steps: usize,
    corners: &[Vec3],
) -> Result<Geometry, String> {
    if mode == 4 && corners.len() != 8 {
        return Err("deform: lattice needs corners= of 8 points in (x,y,z) bit order".into());
    }
    let (positions, triangles) = weld(mesh);
    if triangles.is_empty() {
        return Err("deform: needs a part".into());
    }
    let tv: Vec<DVec3> = positions.iter().map(|p| p.as_dvec3()).collect();
    let (lo, hi) = bounds_d(&tv);
    let size = hi - lo;
    let ax = if mode == 4 { 2 } else { axis % 3 };
    let (l0, len) = (lo[ax], size[ax]);
    let st = if mode == 4 {
        6
    } else if steps > 0 {
        steps.max(2)
    } else if mode == 2 {
        8
    } else {
        (angle.abs() / 12.0).ceil().clamp(8.0, 24.0) as usize
    };
    let (mut out, out_triangles) = deform_prepare(&tv, &triangles, len, st);
    let c = lo.lerp(hi, 0.5);
    let span = len.max(1e-6);
    let g = angle.to_radians();
    let (ia, ja, bx) = ((ax + 1) % 3, (ax + 2) % 3, if ax == 2 { 0 } else { 2 });
    for v in out.iter_mut() {
        let p = *v;
        let r = p - c;
        let u = (p[ax] - l0) / span;
        *v = if mode == 0 {
            if g.abs() <= 1e-5 {
                p
            } else {
                // Arc radius length / angle keeps the length along the centre line.
                let radius = span / g;
                let theta = r[ax] / radius;
                let q = radius - r[bx];
                put(put(p, ax, c[ax] + q * theta.sin()), bx, c[bx] + radius - q * theta.cos())
            }
        } else if mode < 3 {
            let (s, cs, sc) = if mode == 1 {
                ((g * (u - 0.5)).sin(), (g * (u - 0.5)).cos(), 1.0)
            } else {
                (0.0, 1.0, (1.0 + factor.clamp(-0.95, 4.0) * u).max(0.05))
            };
            let (x, y) = (r[ia], r[ja]);
            put(
                put(p, ia, c[ia] + (x * cs - y * s) * sc),
                ja,
                c[ja] + (x * s + y * cs) * sc,
            )
        } else {
            let h = |a: usize| (r[a] / size[a].max(1e-6) + 0.5).clamp(0.0, 1.0);
            let e = |a: usize| {
                corners[a]
                    .as_dvec3()
                    .lerp(corners[a + 1].as_dvec3(), h(0))
                    .lerp(
                        corners[a + 2].as_dvec3().lerp(corners[a + 3].as_dvec3(), h(0)),
                        h(1),
                    )
            };
            e(0).lerp(e(4), h(2))
        };
    }
    Ok(deformed_geometry(out, out_triangles))
}

/// Sculta's `deform("curve")`: bend a part along a 3D polyline `path`, the
/// part's length along `axis` mapping to the path's arc length.
pub fn deform_curve(
    mesh: &Geometry,
    path: &[Vec3],
    axis: usize,
    steps: usize,
) -> Result<Geometry, String> {
    let mut cln: Vec<DVec3> = Vec::new();
    for q in path {
        let q = q.as_dvec3();
        if cln.last().is_none_or(|last| (q - *last).length() > 1e-12) {
            cln.push(q);
        }
    }
    let np = cln.len();
    if np < 2 {
        return Err("deform: curve path needs at least 2 points".into());
    }
    let (positions, triangles) = weld(mesh);
    if triangles.is_empty() {
        return Err("deform: needs a part".into());
    }
    let tv: Vec<DVec3> = positions.iter().map(|p| p.as_dvec3()).collect();
    let (lo, hi) = bounds_d(&tv);
    let size = hi - lo;
    let ax = axis % 3;
    let (l0, len) = (lo[ax], size[ax]);
    let st = if steps > 0 {
        steps.max(2)
    } else if np < 8 {
        8
    } else if np > 24 {
        24
    } else {
        np
    };
    let (mut out, out_triangles) = deform_prepare(&tv, &triangles, len, st);
    let mut cum: Vec<f64> = Vec::with_capacity(np);
    cum.push(0.0);
    for i in 1..np {
        cum.push(cum[i - 1] + (cln[i] - cln[i - 1]).length());
    }
    let total = cum[np - 1];
    if total < 1e-6 {
        return Err("deform: curve path has zero length".into());
    }
    let mut frames: Vec<(DVec3, DVec3)> = Vec::with_capacity(np);
    let t0 = (cln[1] - cln[0]).normalize_or_zero();
    let mut cur_n = if t0.z.abs() < 0.9 {
        t0.cross(DVec3::Z).normalize_or_zero()
    } else {
        t0.cross(DVec3::Y).normalize_or_zero()
    };
    let mut cur_b = t0.cross(cur_n).normalize_or_zero();
    frames.push((cur_n, cur_b));
    let mut prev_t = t0;
    for i in 1..np {
        let next_t = if i + 1 == np {
            (cln[np - 1] - cln[np - 2]).normalize_or_zero()
        } else {
            (cln[i + 1] - cln[i - 1]).normalize_or_zero()
        };
        cur_n = turn(cur_n, prev_t, next_t);
        cur_b = next_t.cross(cur_n).normalize_or_zero();
        prev_t = next_t;
        frames.push((cur_n, cur_b));
    }
    let c = lo.lerp(hi, 0.5);
    let span = len.max(1e-6);
    let (b1, b2) = match ax {
        0 => (DVec3::Y, DVec3::Z),
        1 => (DVec3::X, DVec3::Z),
        _ => (DVec3::X, DVec3::Y),
    };
    for v in out.iter_mut() {
        let p = *v;
        let rel = p - c;
        let u = (p[ax] - l0) / span;
        let lx = rel.dot(b1);
        let ly = rel.dot(b2);
        let target = u.clamp(0.0, 1.0) * total;
        let mut idx = 0;
        while idx + 2 < np && cum[idx + 1] < target {
            idx += 1;
        }
        let seg = (cum[idx + 1] - cum[idx]).max(1e-9);
        let frac = ((target - cum[idx]) / seg).clamp(0.0, 1.0);
        let pp = cln[idx].lerp(cln[idx + 1], frac);
        let f0 = frames[idx];
        let f1 = frames[idx + 1];
        let nn = f0.0.lerp(f1.0, frac).normalize_or_zero();
        let nb = f0.1.lerp(f1.1, frac).normalize_or_zero();
        *v = pp + nn * lx + nb * ly;
    }
    Ok(deformed_geometry(out, out_triangles))
}

// ---------------------------------------------------------------------------
// More modelling: sheet, loft, gear
// ---------------------------------------------------------------------------

/// Assemble polygon faces into a shaded solid, orienting it outward.
fn solid_from_faces(positions: &[Vec3], faces: &[Vec<u32>]) -> Geometry {
    let mut g = Geometry::new();
    let mut volume = 0.0f64;
    for f in faces {
        if f.len() < 3 {
            continue;
        }
        let normal = face_normal(positions, f);
        for i in 1..f.len() - 1 {
            let (a, b, c) = (
                positions[f[0] as usize],
                positions[f[i] as usize],
                positions[f[i + 1] as usize],
            );
            volume += a.as_dvec3().dot(b.as_dvec3().cross(c.as_dvec3())) / 6.0;
            let base = g.positions.len() as u32;
            g.positions.extend_from_slice(&[a, b, c]);
            g.normals.extend_from_slice(&[normal, normal, normal]);
            g.indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }
    if volume < 0.0 {
        for triangle in g.indices.chunks_exact_mut(3) {
            triangle.swap(1, 2);
        }
        for normal in &mut g.normals {
            *normal = -*normal;
        }
    }
    g.smooth_normals(35.0);
    g
}

/// Vertex of grid point (r, c) in `thicken_grid`: its front, or its back.
fn gid(cols: usize, r: usize, c: usize, back: usize) -> u32 {
    ((r * cols + c) * 2 + back) as u32
}

/// The (unnormalised) normal of quad (r, c) of a grid: from point (r, c) to
/// (r + 1, c + 1), the last column wrapping round; zero when there is no such
/// quad.
fn quad_normal(g: &[Vec<Vec3>], r: usize, c: usize, nu: usize) -> Vec3 {
    if r >= g.len().saturating_sub(1) || c >= nu {
        return Vec3::ZERO;
    }
    let (a, b) = (&g[r], &g[r + 1]);
    let cn = (c + 1) % a.len();
    let p0 = a[c];
    let p2 = b[cn] - p0;
    (a[cn] - p0).cross(p2) + p2.cross(b[c] - p0)
}

/// Thicken a grid of points (rows of one length) into a solid: each point
/// moves `front` along its normal for the front and `back` against it for the
/// back, and rims join the two round the edge. `wrap` joins each row's last
/// point to its first (Sculta's `sheet`, and its `loft` with a wall).
pub fn thicken_grid(grid: &[Vec<Vec3>], front: f32, back: f32, wrap: bool) -> Geometry {
    let rows = grid.len();
    let cols = grid.first().map_or(0, |r| r.len());
    if rows < 2 || cols < 2 || (wrap && cols < 3) || grid.iter().any(|r| r.len() != cols) {
        return Geometry::new();
    }
    // Each point's normal: the sum of its quads' normals.
    let nu = if wrap { cols } else { cols - 1 };
    let mut normals: Vec<Vec3> = Vec::with_capacity(rows * cols);
    let mut any = Vec3::ZERO;
    for r in 0..rows {
        for c in 0..cols {
            let cm = if c > 0 {
                c - 1
            } else if wrap {
                cols - 1
            } else {
                cols
            };
            let n = quad_normal(grid, r, c, nu)
                + quad_normal(grid, r, cm, nu)
                + quad_normal(grid, r.wrapping_sub(1), c, nu)
                + quad_normal(grid, r.wrapping_sub(1), cm, nu);
            if any.length() == 0.0 && n.length() > 1e-12 {
                any = n;
            }
            normals.push(n);
        }
    }
    let mut positions: Vec<Vec3> = Vec::with_capacity(rows * cols * 2);
    for (r, row) in grid.iter().enumerate() {
        for (c, p) in row.iter().enumerate() {
            let n = normals[r * cols + c];
            let n = if n.length() > 1e-12 { n } else { any }.normalize_or_zero();
            positions.push(*p + n * front);
            positions.push(*p - n * back);
        }
    }
    let l = rows - 1;
    let mut faces: Vec<Vec<u32>> = Vec::new();
    for c in 0..nu {
        let cn = (c + 1) % cols;
        for r in 0..l {
            faces.push(vec![
                gid(cols, r, c, 0),
                gid(cols, r, cn, 0),
                gid(cols, r + 1, cn, 0),
                gid(cols, r + 1, c, 0),
            ]);
            faces.push(vec![
                gid(cols, r, c, 1),
                gid(cols, r + 1, c, 1),
                gid(cols, r + 1, cn, 1),
                gid(cols, r, cn, 1),
            ]);
        }
        faces.push(vec![
            gid(cols, 0, c, 0),
            gid(cols, 0, c, 1),
            gid(cols, 0, cn, 1),
            gid(cols, 0, cn, 0),
        ]);
        faces.push(vec![
            gid(cols, l, c, 0),
            gid(cols, l, cn, 0),
            gid(cols, l, cn, 1),
            gid(cols, l, c, 1),
        ]);
    }
    if !wrap {
        for r in 0..l {
            faces.push(vec![
                gid(cols, r, 0, 0),
                gid(cols, r + 1, 0, 0),
                gid(cols, r + 1, 0, 1),
                gid(cols, r, 0, 1),
            ]);
            faces.push(vec![
                gid(cols, r, nu, 0),
                gid(cols, r, nu, 1),
                gid(cols, r + 1, nu, 1),
                gid(cols, r + 1, nu, 0),
            ]);
        }
    }
    solid_from_faces(&positions, &faces)
}

/// A loft section as Sculta takes it: counter-clockwise (keeping the first
/// point) and with points added along its longest edges up to `n`, so its
/// corners stay.
fn loft_ring(p: &[(f64, f64)], n: usize) -> Vec<Vec3> {
    let m = p.len();
    let mut a2 = 0.0;
    for i in 0..m {
        let (x0, y0) = p[i];
        let (x1, y1) = p[(i + 1) % m];
        a2 += x0 * y1 - x1 * y0;
    }
    let mut q: Vec<Vec3> = Vec::with_capacity(m);
    for i in 0..m {
        let (x, y) = p[if a2 < 0.0 { (m - i) % m } else { i }];
        q.push(Vec3::new(x as f32, y as f32, 0.0));
    }
    let mut cnt = vec![1usize; m];
    let mut extra = m;
    while extra < n {
        let mut best = 0;
        let mut step = -1.0f32;
        for i in 0..m {
            let s = q[(i + 1) % m].distance(q[i]) / cnt[i] as f32;
            if s > step {
                step = s;
                best = i;
            }
        }
        cnt[best] += 1;
        extra += 1;
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..m {
        let count = cnt[i];
        for k in 0..count {
            out.push(q[i].lerp(q[(i + 1) % m], k as f32 / count as f32));
        }
    }
    out
}

/// `cur` turned round (its start moved) to lie closest to `prev`, both about
/// their centres.
fn align_ring(prev: &[Vec3], cur: &[Vec3]) -> Vec<Vec3> {
    let n = prev.len();
    let mut pc = Vec3::ZERO;
    let mut cc = Vec3::ZERO;
    for i in 0..n {
        pc += prev[i];
        cc += cur[i];
    }
    let (pc, cc) = (pc / n as f32, cc / n as f32);
    let mut best = 0;
    let mut best_cost = f32::MAX;
    for s in 0..n {
        let mut cost = 0.0f32;
        let mut i = 0;
        while i < n && cost < best_cost {
            cost += (cur[(i + s) % n] - cc - (prev[i] - pc)).length_squared();
            i += 1;
        }
        if cost < best_cost - 1e-12 {
            best_cost = cost;
            best = s;
        }
    }
    (0..n).map(|i| cur[(i + best) % n]).collect()
}

/// Sculta's loft: sections (z, profile) in rising z, each with `n` points or
/// more (shorter ones gain points along their edges), turned to line up with
/// the one below when `align`, joined with flat caps or as an open wall `t`
/// thick.
pub fn loft_z(sections: &[(f64, Vec<(f64, f64)>)], n: usize, t: f64, align: bool) -> Geometry {
    let mut rings: Vec<Vec<Vec3>> = Vec::new();
    for (z, p) in sections {
        if p.len() < 3 {
            return Geometry::new();
        }
        let mut r = loft_ring(p, n);
        if align {
            if let Some(previous) = rings.last() {
                r = align_ring(previous, &r);
            }
        }
        for q in &mut r {
            q.z = *z as f32;
        }
        rings.push(r);
    }
    if t > 1e-9 {
        thicken_grid(&rings, 0.0, t as f32, true)
    } else {
        crate::geom::skin_rings(&rings, false)
    }
}

/// Loft between ring sections of 3D points: a section of one point is a tip,
/// repeated to the others' length, then the rings are skinned.
pub fn loft_sections(sections: &[Vec<Vec3>], closed: bool) -> Geometry {
    let k = sections.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(sections.len());
    for s in sections {
        let mut s = s.clone();
        if s.len() == 1 {
            while s.len() < k {
                s.push(s[0]);
            }
        }
        rings.push(s);
    }
    crate::geom::skin_rings(&rings, closed)
}

/// Half the angle one tooth of an involute gear spans at radius `r`:
/// `pitch_half` less the involute function at `r`. Inside the base circle the
/// flank runs radially, so the angle stays `pitch_half`.
fn tooth_half_angle(pitch_half: f64, rb: f64, r: f64) -> f64 {
    if r <= rb {
        return pitch_half;
    }
    let phi = (rb / r).clamp(-1.0, 1.0).acos();
    pitch_half - (phi.tan() - phi)
}

/// An involute spur gear with standard full-depth teeth (addendum `module`,
/// dedendum 1.25 `module`) and 0.04 `module` of backlash, centred on z = 0
/// with tooth 0 on +x. `bore` cuts a 32-sided round hole through the middle.
pub fn gear(
    teeth: f64,
    module: f64,
    h: f64,
    pressure_angle: f64,
    bore: f64,
) -> Result<Geometry, String> {
    if !(teeth >= 4.0 && teeth <= 200.0) || teeth != teeth.floor() {
        return Err(format!("gear: teeth must be a whole number from 4 to 200, not {teeth}"));
    }
    if !(module > 0.0) || !module.is_finite() {
        return Err("gear: module must be a positive number".into());
    }
    if !(h > 0.0) || !h.is_finite() {
        return Err("gear: h must be a positive number".into());
    }
    if !(5.0..=45.0).contains(&pressure_angle) {
        return Err("gear: pressure_angle must be from 5 to 45 degrees".into());
    }
    let z = teeth;
    let rp = module * z * 0.5;
    let ra = rp + module;
    // At least 0.75 module, since teeth >= 4.
    let rf = rp - module * 1.25;
    let alpha = pressure_angle.to_radians();
    let rb = rp * alpha.cos();
    if !(bore >= 0.0) || !(bore < rf) {
        return Err(format!("gear: bore must be from 0 to below the root radius {rf:.4}"));
    }
    let half_pitch = std::f64::consts::PI / z;
    // Each flank gives up half of the backlash at the pitch circle.
    let pitch_half = half_pitch * 0.5 - module * 0.02 / rp + (alpha.tan() - alpha);
    // The tooth is never thinner than `thin` nor wider than 0.9 of its pitch.
    let thin = half_pitch * 0.05;
    let wide = half_pitch * 0.9;
    let low = rb.max(rf);
    let mut tip = ra;
    if tooth_half_angle(pitch_half, rb, ra) < thin {
        let (mut lo, mut hi) = (low, ra);
        for _ in 0..40 {
            let mid = (lo + hi) * 0.5;
            if tooth_half_angle(pitch_half, rb, mid) < thin {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        tip = lo;
    }
    let n = z as usize;
    // Points along each flank, from the root (or base circle) to the tip.
    let nf: usize = if n <= 64 { 4 } else { 3 };
    let mut flank: Vec<(f64, f64)> = Vec::with_capacity(nf);
    for j in 0..nf {
        let r = low + (tip - low) * j as f64 / (nf - 1) as f64;
        flank.push((r, tooth_half_angle(pitch_half, rb, r).clamp(thin, wide)));
    }
    let root_step = rf < rb;
    let root_half = flank[0].1;
    let polar = |r: f64, t: f64| (r * t.cos(), r * t.sin());
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for k in 0..n {
        let c = std::f64::consts::TAU * k as f64 / z;
        pts.push(polar(rf, c - half_pitch));
        if root_step {
            pts.push(polar(rf, c - root_half));
        }
        for p in &flank {
            pts.push(polar(p.0, c - p.1));
        }
        pts.push(polar(tip, c));
        for j in (0..nf).rev() {
            let p = flank[j];
            pts.push(polar(p.0, c + p.1));
        }
        if root_step {
            pts.push(polar(rf, c + root_half));
        }
    }
    let g = crate::geom::prism_mesh(&pts, -h * 0.5, h * 0.5);
    if bore > 0.0 {
        let circle: Vec<(f64, f64)> = (0..32)
            .map(|i| {
                let a = std::f64::consts::TAU * i as f64 / 32.0;
                (bore * a.cos(), bore * a.sin())
            })
            .collect();
        let hole = crate::geom::prism_mesh(&circle, -h, h);
        return boolean::boolean(&g, &hole, BoolOp::Cut).map_err(|error| format!("gear: {error}"));
    }
    Ok(g)
}

/// Whether boxes [alo, ahi] and [blo, bhi] come within `pad` of each other.
pub fn boxes_overlap(alo: Vec3, ahi: Vec3, blo: Vec3, bhi: Vec3, pad: f64) -> bool {
    let pad = pad as f32;
    !(ahi.x < blo.x - pad
        || bhi.x < alo.x - pad
        || ahi.y < blo.y - pad
        || bhi.y < alo.y - pad
        || ahi.z < blo.z - pad
        || bhi.z < alo.z - pad)
}

/// The distance from point p to triangle a b c (Ericson, Real-Time Collision Detection).
pub fn point_tri_dist(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length() as f64;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length() as f64;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).length() as f64;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length() as f64;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).length() as f64;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length() as f64;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).length() as f64
}

/// The smallest distance from a vertex of either mesh to a triangle of the other,
/// or `cap` if none is smaller (Bob's `clearance`).
pub fn clearance(a: &Geometry, b: &Geometry, cap: f64) -> f64 {
    let (va, ta) = weld(a);
    let (vb, tb) = weld(b);
    let (alo, ahi) = bounds(&va);
    let (blo, bhi) = bounds(&vb);
    let mut best = cap;
    for p in &va {
        if boxes_overlap(*p, *p, blo, bhi, best) {
            for t in &tb {
                let d = point_tri_dist(*p, vb[t[0] as usize], vb[t[1] as usize], vb[t[2] as usize]);
                if d < best {
                    best = d;
                }
            }
        }
    }
    for p in &vb {
        if boxes_overlap(*p, *p, alo, ahi, best) {
            for t in &ta {
                let d = point_tri_dist(*p, va[t[0] as usize], va[t[1] as usize], va[t[2] as usize]);
                if d < best {
                    best = d;
                }
            }
        }
    }
    best
}

/// Cross-section of a mesh at height z: total enclosed area and loop count
/// (Bob's `section`).
pub fn section(mesh: &Geometry, z: f64) -> (f64, usize) {
    let (positions, triangles) = weld(mesh);
    let mut segments: Vec<(Vec3, Vec3)> = Vec::new();
    for t in &triangles {
        let p = [
            positions[t[0] as usize],
            positions[t[1] as usize],
            positions[t[2] as usize],
        ];
        let mut pts: Vec<Vec3> = Vec::new();
        for i in 0..3 {
            let a = p[i];
            let b = p[(i + 1) % 3];
            if (a.z as f64 - z) * (b.z as f64 - z) < 0.0 {
                let s = ((z - a.z as f64) / (b.z as f64 - a.z as f64)) as f32;
                pts.push(a.lerp(b, s));
            }
        }
        if pts.len() == 2 {
            let n = (p[1] - p[0]).cross(p[2] - p[0]);
            let d = pts[1] - pts[0];
            if d.cross(Vec3::Z).dot(n) >= 0.0 {
                segments.push((pts[0], pts[1]));
            } else {
                segments.push((pts[1], pts[0]));
            }
        }
    }
    // Signed area via the divergence theorem on the cut.
    let mut area = 0.0f64;
    for (a, b) in &segments {
        area += a.x as f64 * b.y as f64 - b.x as f64 * a.y as f64;
    }
    // Loops: connected components of segment endpoints.
    fn root(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            x = parent[x];
        }
        x
    }
    let mut parent: Vec<usize> = (0..segments.len()).collect();
    for i in 0..segments.len() {
        for j in i + 1..segments.len() {
            let a = segments[i];
            let b = segments[j];
            let close = |p: Vec3, q: Vec3| (p - q).length() < 1e-7;
            if close(a.0, b.0) || close(a.0, b.1) || close(a.1, b.0) || close(a.1, b.1) {
                let ri = root(&mut parent, i);
                let rj = root(&mut parent, j);
                if ri != rj {
                    parent[ri] = rj;
                }
            }
        }
    }
    let mut loops = 0;
    for i in 0..segments.len() {
        if root(&mut parent, i) == i {
            loops += 1;
        }
    }
    ((area * 0.5).abs(), loops)
}

/// 2D cross product of the turns (a - o) x (b - o).
fn cross2(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

/// Whether segments a-b and c-d properly cross (each straddles the other's line).
pub fn seg_cross(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let d1 = cross2(a, b, c);
    let d2 = cross2(a, b, d);
    let d3 = cross2(c, d, a);
    let d4 = cross2(c, d, b);
    ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
}

/// Whether two sides of a ring cross, or one doubles back along the side before it
/// (Bob's `crosses`; the strict outline check uses it).
pub fn crosses(p: &[(f64, f64)]) -> bool {
    let n = p.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        let a = p[(i + n - 1) % n];
        let b = p[i];
        let c = p[(i + 1) % n];
        let (x1, y1, x2, y2) = (a.0 - b.0, a.1 - b.1, c.0 - b.0, c.1 - b.1);
        let (l1, l2) = ((x1 * x1 + y1 * y1).sqrt(), (x2 * x2 + y2 * y2).sqrt());
        if l1 > 0.0 && l2 > 0.0 {
            let (u1, u2) = ((x1 / l1, y1 / l1), (x2 / l2, y2 / l2));
            if (u1.0 * u2.1 - u1.1 * u2.0).abs() < 1e-12 && u1.0 * u2.0 + u1.1 * u2.1 > 0.0 {
                return true;
            }
        }
        // Sides two apart on: adjacent sides share an end, and side n-1 is next to side 0.
        for j in i + 2..n {
            if (i > 0 || j + 1 < n)
                && seg_cross(p[i], p[(i + 1) % n], p[j], p[(j + 1) % n])
            {
                return true;
            }
        }
    }
    false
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
            uvs: Vec::new(),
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
    fn offset_moves_the_surface_in_and_out() {
        let cube = geom::box_mesh(1.0, 1.0, 1.0, None);
        let grown = offset_inward(&cube, -0.1).unwrap();
        let s = stats(&grown);
        assert!(s.watertight(), "{s:?}");
        assert!((s.volume - 1.728).abs() < 1e-3, "volume {} (expected 1.2^3)", s.volume);
        assert!((s.bbox_min.x + 0.6).abs() < 1e-5 && (s.bbox_max.x - 0.6).abs() < 1e-5, "{s:?}");

        let shrunk = offset_inward(&cube, 0.1).unwrap();
        let s = stats(&shrunk);
        assert!(s.watertight(), "{s:?}");
        assert!((s.volume - 0.512).abs() < 1e-3, "volume {} (expected 0.8^3)", s.volume);
    }

    #[test]
    fn offset_keeps_a_cylinder_watertight() {
        let cyl = geom::cylinder_mesh(0.5, 1.0, 24, None);
        let before = stats(&cyl).volume;
        let out = offset_inward(&cyl, -0.05).unwrap();
        let s = stats(&out);
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert!(s.volume > before, "{} vs {}", s.volume, before);
        // The offset grows the radius by 0.05 and each cap by 0.05: the
        // 24-gon prism of radius 0.55 and height 1.1.
        let area = 24.0 / 2.0 * 0.55 * 0.55 * (std::f64::consts::TAU / 24.0).sin();
        let expected = area * 1.1;
        assert!((s.volume - expected).abs() / expected < 0.01, "volume {} expected {expected}", s.volume);
    }

    #[test]
    fn bend_curves_a_tall_box() {
        let tall = geom::box_mesh(0.2, 0.2, 2.0, None);
        let before = stats(&tall);
        let bent = deform(&tall, 0, 2, 90.0, 0.0, 0, &[]).unwrap();
        let s = stats(&bent);
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        // The arc keeps the length along the centre line: the volume is close.
        assert!((s.volume - before.volume).abs() / before.volume < 0.05, "{} vs {}", s.volume, before.volume);
        // A 90 degree bend of a 2-long bar (arc radius 2 / (pi/2)) swings its
        // middle out by radius * (1 - cos(pi/4)) plus the half-thickness.
        assert!(s.bbox_max.x > 0.4, "{s:?}");
    }

    #[test]
    fn twist_turns_the_ends() {
        let bar = geom::box_mesh(0.5, 0.1, 2.0, None);
        let before = stats(&bar).volume;
        let twisted = deform(&bar, 1, 2, 90.0, 0.0, 0, &[]).unwrap();
        let s = stats(&twisted);
        assert!(s.watertight(), "{s:?}");
        assert!((s.volume - before).abs() / before < 0.02, "{} vs {}", s.volume, before);
        // The top end is turned 45 degrees: the long side gains a y extent.
        assert!(s.bbox_max.y > 0.1, "{s:?}");
    }

    #[test]
    fn taper_scales_along_the_axis() {
        let bar = geom::box_mesh(1.0, 1.0, 2.0, Some(0.0));
        // factor -0.5: the top is half the bottom.
        let tapered = deform(&bar, 2, 2, 0.0, -0.5, 0, &[]).unwrap();
        let s = stats(&tapered);
        assert!(s.watertight(), "{s:?}");
        let top = tapered.positions.iter().filter(|p| p.z > 2.0 - 1e-4);
        let widest = top.into_iter().map(|p| p.x.abs().max(p.y.abs())).fold(0.0f32, f32::max);
        assert!(widest < 0.3, "top half-width {widest}");
        let bottom = tapered.positions.iter().filter(|p| p.z < 1e-4);
        let widest = bottom.into_iter().map(|p| p.x.abs().max(p.y.abs())).fold(0.0f32, f32::max);
        assert!(widest > 0.49, "bottom half-width {widest}");
    }

    #[test]
    fn lattice_moves_the_eight_corners() {
        let cube = geom::box_mesh(1.0, 1.0, 1.0, None);
        // (x, y, z) bit order: the last four corners (z bit set) go up by 0.2.
        let mut corners = Vec::new();
        for bits in 0..8 {
            let x = if bits & 1 == 0 { -0.5 } else { 0.5 };
            let y = if bits & 2 == 0 { -0.5 } else { 0.5 };
            let z = if bits & 4 == 0 { -0.5 } else { 0.7 };
            corners.push(Vec3::new(x as f32, y as f32, z as f32));
        }
        let out = deform(&cube, 4, 2, 0.0, 0.0, 0, &corners).unwrap();
        let s = stats(&out);
        assert!(s.watertight(), "{s:?}");
        assert!((s.bbox_max.z - 0.7).abs() < 1e-4, "{s:?}");
        // The trilinear map of a box to a box is exact: 1 x 1 x 1.2.
        assert!((s.volume - 1.2).abs() < 1e-3, "volume {}", s.volume);
    }

    #[test]
    fn curve_bends_along_a_path() {
        let bar = geom::box_mesh(0.2, 0.2, 1.0, Some(0.0));
        let before = stats(&bar).volume;
        let path = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 1.0)];
        let out = deform_curve(&bar, &path, 2, 0).unwrap();
        let s = stats(&out);
        assert!(s.watertight(), "{s:?}");
        // Bob maps the part's whole length onto the path's arc length (2 here),
        // so the part is stretched to about twice its volume.
        assert!((s.volume - before * 2.0).abs() / (before * 2.0) < 0.15, "{} vs {}", s.volume, before * 2.0);
        assert!(s.bbox_max.x > 0.9, "{s:?}");
        // A degenerate path is refused.
        assert!(deform_curve(&bar, &[Vec3::ZERO, Vec3::ZERO], 2, 0).is_err());
    }

    #[test]
    fn sheet_thickens_a_grid() {
        let grid = vec![
            vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)],
            vec![Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.0, 1.0, 0.0)],
        ];
        let g = thicken_grid(&grid, 0.025, 0.025, false);
        let s = stats(&g);
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.genus, Some(0));
        assert!((s.volume - 0.05).abs() < 1e-4, "volume {}", s.volume);
        // A wrapped row is an open tube: a through-hole.
        let wrapped = vec![
            vec![Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(-1.0, 0.0, 0.0)],
            vec![Vec3::new(1.0, 0.0, 1.0), Vec3::new(0.0, 1.0, 1.0), Vec3::new(-1.0, 0.0, 1.0)],
        ];
        let s = stats(&thicken_grid(&wrapped, 0.05, 0.05, true));
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.genus, Some(1));
        // Fewer than two rows makes nothing.
        assert!(thicken_grid(&grid[0..1], 0.1, 0.1, false).triangle_count() == 0);
    }

    #[test]
    fn loft_between_sections() {
        // Two squares, 1 wide at z=0 and 0.5 at z=1: a frustum.
        let sections = vec![
            (0.0, vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]),
            (1.0, vec![(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]),
        ];
        let s = stats(&loft_z(&sections, 16, 0.0, true));
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.genus, Some(0));
        assert!((s.volume - (1.0 + 0.5 + 0.25) / 3.0).abs() < 1e-3, "volume {}", s.volume);
        // With a wall thickness it is still a closed solid, with more material.
        let wall = stats(&loft_z(&sections, 16, 0.05, true));
        assert!(wall.watertight(), "{wall:?}");
        // Ring sections of 3D points: a triangle up to a tip is a cone.
        let cone = loft_sections(
            &[
                vec![Vec3::new(-1.0, -1.0, 0.0), Vec3::new(1.0, -1.0, 0.0), Vec3::new(0.0, 1.0, 0.0)],
                vec![Vec3::new(0.0, 0.0, 1.0)],
            ],
            false,
        );
        let s = stats(&cone);
        assert!(s.watertight(), "{s:?}");
        let base = 2.0;
        assert!((s.volume - base / 3.0).abs() < 0.05, "volume {}", s.volume);
    }

    #[test]
    fn gear_has_teeth_and_an_optional_bore() {
        let g = gear(12.0, 0.1, 0.2, 20.0, 0.0).unwrap();
        let s = stats(&g);
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        // Between the root cylinder and the tip cylinder.
        let root = std::f64::consts::PI * 0.475 * 0.475 * 0.2;
        let tip = std::f64::consts::PI * 0.7 * 0.7 * 0.2;
        assert!(s.volume > root && s.volume < tip, "volume {} not in {root}..{tip}", s.volume);
        assert!((s.bbox_max.x - 0.7).abs() < 1e-3, "{s:?}");

        let bored = gear(12.0, 0.1, 0.2, 20.0, 0.2).unwrap();
        let b = stats(&bored);
        assert!(b.watertight(), "{b:?}");
        assert_eq!(b.genus, Some(1), "{b:?}");
        assert!(b.volume < s.volume);

        // Validation follows Sculta's.
        assert!(gear(3.0, 0.1, 0.2, 20.0, 0.0).unwrap_err().contains("4 to 200"));
        assert!(gear(12.5, 0.1, 0.2, 20.0, 0.0).unwrap_err().contains("whole number"));
        assert!(gear(12.0, 0.0, 0.2, 20.0, 0.0).unwrap_err().contains("module"));
        assert!(gear(12.0, 0.1, 0.2, 90.0, 0.0).unwrap_err().contains("pressure_angle"));
        assert!(gear(12.0, 0.1, 0.2, 20.0, 10.0).unwrap_err().contains("bore"));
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

    #[test]
    fn crosses_catches_bowties_spikes_and_clean_rings() {
        // A square is simple, in either winding.
        let square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        assert!(!crosses(&square));
        assert!(!crosses(&square.iter().rev().copied().collect::<Vec<_>>()));
        // A bowtie: side 0-1 crosses side 2-3.
        let bowtie = [(0.0, 0.0), (1.0, 1.0), (1.0, 0.0), (0.0, 1.0)];
        assert!(crosses(&bowtie));
        // A spike doubling back on itself.
        let spike = [(0.0, 0.0), (1.0, 0.0), (0.5, 0.0), (0.5, 1.0)];
        assert!(crosses(&spike));
        // A concave but simple L.
        let l = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)];
        assert!(!crosses(&l));
    }
}
