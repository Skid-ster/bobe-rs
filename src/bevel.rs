//! Bevel: chamfer (or round, `segs > 1`) the selected sharp edges of a solid.
//!
//! The edge selection follows Bob's `ops::select_edges`: sharp means the two
//! face normals differ by more than 30 degrees, the selectors are Bob's names
//! (`top_rim`, `all`, ...), and an edge is convex when `n1 x n2` runs along it.
//! The cut follows Bob's convex path in `ops::bevel`: the solid is clipped by
//! one half-space per chord of the edge's profile (a quadratic Bezier through
//! the two face-side offsets), and a chamfer also gets the corner triangles
//! where three beveled edges meet.
//!
//! This is the documented subset: watertight **convex** solids. Bob's general
//! path (boolean cutters swept along edge chains, z-prism rebuilds, fills for
//! concave edges) is not implemented; a non-convex solid is refused with an
//! error instead of being silently left un-beveled.

use std::collections::HashMap;

use glam::{DVec3, Vec3};

use crate::geom::Geometry;

/// Edge selectors `bevel` accepts, as in Bob's `select_edges`.
pub const SELECTORS: &[&str] = &[
    "vertical",
    "horizontal",
    "top_rim",
    "top",
    "bottom_rim",
    "bottom",
    "outer_rim",
    "rims",
    "rim",
    "sharp",
    "all",
    "convex",
    "concave",
];

/// An indexed polyhedron with `f64` positions: the working form of the bevel.
struct Polyhedron {
    verts: Vec<DVec3>,
    faces: Vec<Vec<u32>>,
}

/// One sharp edge with its two face normals; `fwd` is true when the face with
/// `n1` runs from `a` to `b` (Bob's `EdgeInfo`).
#[derive(Clone, Copy)]
struct SharpEdge {
    a: u32,
    b: u32,
    n1: DVec3,
    n2: DVec3,
    fwd: bool,
}

impl Polyhedron {
    fn bounds(&self) -> (DVec3, DVec3) {
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        for v in &self.verts {
            lo = lo.min(*v);
            hi = hi.max(*v);
        }
        if self.verts.is_empty() { (DVec3::ZERO, DVec3::ZERO) } else { (lo, hi) }
    }

    /// Every vertex lies behind every face plane (Bob's `is_convex_solid`).
    fn is_convex(&self) -> bool {
        let (lo, hi) = self.bounds();
        let tol = 1e-7 * (hi - lo).length().max(1.0);
        let mut planes: Vec<(DVec3, f64)> = Vec::new();
        for f in &self.faces {
            let Some((n, w)) = plane_of(&self.verts, f) else { continue };
            let mut dup = false;
            for (pn, pw) in &planes {
                if pn.dot(n) > 1.0 - 1e-9 && (pw - w).abs() < 1e-7 {
                    dup = true;
                    break;
                }
            }
            if !dup {
                planes.push((n, w));
            }
        }
        for (n, w) in &planes {
            for v in &self.verts {
                if n.dot(*v) - w > tol {
                    return false;
                }
            }
        }
        true
    }

    /// Clip by the half-space `n . p <= w`, capping the opening. Intersection
    /// points are cached per edge, so both faces of an edge share one vertex
    /// and the result stays closed.
    fn clip(&mut self, n: DVec3, w: f64, eps: f64) {
        let mut out: Vec<Vec<u32>> = Vec::with_capacity(self.faces.len() + 1);
        let mut cut: Vec<u32> = Vec::new();
        let mut edge_cut: HashMap<(u32, u32), u32> = HashMap::new();
        for f in &self.faces {
            let k = f.len();
            let mut nf: Vec<u32> = Vec::with_capacity(k + 2);
            for i in 0..k {
                let u = f[i];
                let v = f[(i + 1) % k];
                let du = n.dot(self.verts[u as usize]) - w;
                let dv = n.dot(self.verts[v as usize]) - w;
                if du <= eps {
                    if nf.last() != Some(&u) {
                        nf.push(u);
                    }
                    if du.abs() <= eps {
                        cut.push(u);
                    }
                }
                if (du < -eps && dv > eps) || (du > eps && dv < -eps) {
                    let key = if u < v { (u, v) } else { (v, u) };
                    let id = match edge_cut.get(&key) {
                        Some(id) => *id,
                        None => {
                            let t = du / (du - dv);
                            let p = self.verts[u as usize].lerp(self.verts[v as usize], t);
                            self.verts.push(p);
                            let id = (self.verts.len() - 1) as u32;
                            edge_cut.insert(key, id);
                            id
                        }
                    };
                    if nf.last() != Some(&id) {
                        nf.push(id);
                    }
                    cut.push(id);
                }
            }
            while nf.len() > 1 && nf[0] == *nf.last().unwrap() {
                nf.pop();
            }
            if nf.len() >= 3 {
                out.push(nf);
            }
        }
        // The cap: every cut point once, in order around their centroid.
        let mut uniq: Vec<u32> = Vec::new();
        for id in cut {
            if !uniq.contains(&id) {
                uniq.push(id);
            }
        }
        if uniq.len() >= 3 {
            let c: DVec3 =
                uniq.iter().map(|&i| self.verts[i as usize]).sum::<DVec3>() / uniq.len() as f64;
            let u = perpendicular(n);
            let v = n.cross(u);
            let mut pts: Vec<(f64, f64, u32)> = uniq
                .iter()
                .map(|&i| {
                    let d = self.verts[i as usize] - c;
                    (d.dot(v).atan2(d.dot(u)), d.length_squared(), i)
                })
                .collect();
            pts.sort_by(|a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(
                    a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal),
                )
            });
            out.push(pts.into_iter().map(|p| p.2).collect());
        }
        self.faces = out;
    }

    /// Merge vertices within `tol`, drop the faces that collapse, and drop
    /// duplicate faces. The convex clip leaves hair-thin slivers where several
    /// near-parallel planes meet; after merging their ends those faces are
    /// degenerate and go, and the two sheets they joined become one.
    fn weld_and_clean(&mut self, tol: f64) {
        let n = self.verts.len();
        let mut remap = vec![u32::MAX; n];
        let mut newv: Vec<DVec3> = Vec::new();
        for i in 0..n {
            if remap[i] != u32::MAX {
                continue;
            }
            let p = self.verts[i];
            let id = newv.len() as u32;
            newv.push(p);
            for j in i..n {
                if remap[j] == u32::MAX && self.verts[j].distance(p) <= tol {
                    remap[j] = id;
                }
            }
        }
        let mut faces: Vec<Vec<u32>> = Vec::new();
        for f in &self.faces {
            let mut nf: Vec<u32> = Vec::new();
            for &i in f {
                let r = remap[i as usize];
                if nf.last() != Some(&r) {
                    nf.push(r);
                }
            }
            while nf.len() > 1 && nf[0] == *nf.last().unwrap() {
                nf.pop();
            }
            // A pinched face repeats a vertex; keep its first visit.
            let mut uniq: Vec<u32> = Vec::new();
            for r in nf {
                if !uniq.contains(&r) {
                    uniq.push(r);
                }
            }
            if uniq.len() >= 3 && !faces.iter().any(|other| same_loop(other, &uniq)) {
                faces.push(uniq);
            }
        }
        self.verts = newv;
        self.faces = faces;
    }

    /// Every directed edge appears once and its reverse once (a closed
    /// orientable surface).
    fn is_closed(&self) -> bool {
        let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
        for f in &self.faces {
            let k = f.len();
            for i in 0..k {
                *directed.entry((f[i], f[(i + 1) % k])).or_insert(0) += 1;
            }
        }
        directed.values().all(|&count| count == 1)
            && directed.keys().all(|&(a, b)| directed.contains_key(&(b, a)))
    }
}

/// Whether two loops are the same cycle, ignoring where they start.
fn same_loop(a: &[u32], b: &[u32]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let k = a.len();
    (0..k).any(|s| (0..k).all(|i| a[i] == b[(i + s) % k]))
}

/// Newell normal and plane offset of a polygon, normalized; `None` if degenerate.
fn plane_of(verts: &[DVec3], f: &[u32]) -> Option<(DVec3, f64)> {
    let k = f.len();
    let mut n = DVec3::ZERO;
    for i in 0..k {
        let a = verts[f[i] as usize];
        let b = verts[f[(i + 1) % k] as usize];
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    let len = n.length();
    if len < 1e-14 {
        return None;
    }
    let n = n / len;
    Some((n, n.dot(verts[f[0] as usize])))
}

fn perpendicular(n: DVec3) -> DVec3 {
    let a = if n.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
    n.cross(a).normalize()
}

/// With outward normals and the edge directed as face 1 runs it, the corner
/// points outward exactly when `n1 x n2` points along the edge (Bob's
/// `edge_convex`).
fn edge_convex(e: &SharpEdge, pa: DVec3, pb: DVec3) -> bool {
    let d = if e.fwd { pb - pa } else { pa - pb };
    let c = e.n1.cross(e.n2);
    c.length() > 1e-6 && c.dot(d) > 0.0
}

fn selected(e: &SharpEdge, selector: &str, verts: &[DVec3], lo: DVec3, hi: DVec3, tol: f64) -> bool {
    let pa = verts[e.a as usize];
    let pb = verts[e.b as usize];
    let d = (pb - pa).normalize_or_zero();
    // Sculta counts an edge as vertical up to about 45 degrees, horizontal
    // within about 11.5 degrees, and a rim edge as exactly horizontal.
    let vertical = d.z.abs() >= 0.7 - 1e-9;
    let horizontal = d.z.abs() <= 0.2;
    let horiz = d.z.abs() < 1e-3;
    let top = (pa.z - hi.z).abs() < tol && (pb.z - hi.z).abs() < tol;
    let bottom = (pa.z - lo.z).abs() < tol && (pb.z - lo.z).abs() < tol;
    let rim = horiz && (e.n1.z.abs() > 0.99 || e.n2.z.abs() > 0.99);
    let convex = edge_convex(e, pa, pb);
    match selector {
        "vertical" => vertical && convex,
        "horizontal" => horizontal && convex,
        "top_rim" | "top" => top && convex,
        "bottom_rim" | "bottom" => bottom && convex,
        "outer_rim" | "rims" => (top || bottom) && convex,
        "rim" => rim && convex,
        "sharp" | "all" => true,
        "convex" => convex,
        "concave" => !convex,
        _ => false,
    }
}

/// The profile chords of one edge as half-spaces (Bob's `bevel_planes`).
fn bevel_planes(
    pa: DVec3,
    pb: DVec3,
    n1: DVec3,
    n2: DVec3,
    w1: f64,
    w2: f64,
    segs: usize,
) -> Vec<(DVec3, f64)> {
    let len = pb.distance(pa);
    if len < 1e-9 {
        return Vec::new();
    }
    let e = (pb - pa) / len;
    let mut t1 = e.cross(n1).normalize_or_zero();
    if t1.dot(n2) > 0.0 {
        t1 = -t1;
    }
    let mut t2 = e.cross(n2).normalize_or_zero();
    if t2.dot(n1) > 0.0 {
        t2 = -t2;
    }
    let a = t1 * w1;
    let b = t2 * w2;
    // A quadratic Bezier with the control weight that makes it a circle arc.
    let weight = t1.dot(t2).clamp(-1.0, 1.0).acos().mul_add(0.5, 0.0).sin();
    let mut profile: Vec<DVec3> = vec![a];
    for i in 1..segs {
        let t = i as f64 / segs as f64;
        let w0 = (1.0 - t) * (1.0 - t);
        let wc = 2.0 * t * (1.0 - t) * weight;
        let w2 = t * t;
        profile.push((a * w0 + b * w2) / (w0 + wc + w2));
    }
    profile.push(b);
    let mut out = Vec::new();
    for pair in profile.windows(2) {
        let p0 = pa + pair[0];
        let p1 = pa + pair[1];
        let mut n = e.cross(p1 - p0).normalize_or_zero();
        if n.dot(pa - p0) < 0.0 {
            n = -n;
        }
        if n.length_squared() > 1e-24 {
            out.push((n, n.dot(p0)));
        }
    }
    out
}

/// Corner triangles where three beveled edges meet on a chamfer (Bob's
/// `segs == 1` corner cut): the plane through the points where each pair of
/// chamfers meets on the shared face.
fn corner_planes(
    picked: &[SharpEdge],
    widths: &[(f64, f64)],
    verts: &[DVec3],
    tol: f64,
    width: f64,
) -> Vec<(DVec3, f64)> {
    let mut ends: Vec<(DVec3, DVec3, f64)> = Vec::new();
    for (e, &(w1, w2)) in picked.iter().zip(widths) {
        let pa = verts[e.a as usize];
        let pb = verts[e.b as usize];
        let d = pb - pa;
        if d.length() > 1e-12 {
            let w = w1.min(w2);
            ends.push((pa, d.normalize(), w));
            ends.push((pb, -d.normalize(), w));
        }
    }
    let mut out = Vec::new();
    let mut used = vec![false; ends.len()];
    for i in 0..ends.len() {
        if used[i] {
            continue;
        }
        let v = ends[i].0;
        let mut dirs: Vec<DVec3> = Vec::new();
        let mut w = width;
        for j in i..ends.len() {
            if !used[j] && (ends[j].0 - v).length() <= tol {
                used[j] = true;
                if !dirs.iter().any(|d| d.dot(ends[j].1) > 1.0 - 1e-9) {
                    dirs.push(ends[j].1);
                }
                w = w.min(ends[j].2);
            }
        }
        if dirs.len() == 3 && dirs[0].dot(dirs[1]).abs() < 0.2 && dirs[1].dot(dirs[2]).abs() < 0.2 && dirs[2].dot(dirs[0]).abs() < 0.2 {
            let p0 = v + (dirs[0] + dirs[1]) * w;
            let p1 = v + (dirs[1] + dirs[2]) * w;
            let p2 = v + (dirs[2] + dirs[0]) * w;
            let mut n = (p1 - p0).cross(p2 - p0);
            if n.length() > 1e-14 {
                n = n.normalize();
                if n.dot(v - p0) < 0.0 {
                    n = -n;
                }
                out.push((n, n.dot(p0)));
            }
        }
    }
    out
}

/// Build a `Geometry` from the polyhedron: each face is fanned from its centroid
/// so collinear boundary points never make a degenerate triangle, and the face
/// normal is carried on every corner.
fn build(poly: &Polyhedron) -> Geometry {
    let mut g = Geometry::new();
    let mut volume = 0.0f64;
    for f in &poly.faces {
        let Some((n, _)) = plane_of(&poly.verts, f) else { continue };
        let c: DVec3 =
            f.iter().map(|&i| poly.verts[i as usize]).sum::<DVec3>() / f.len() as f64;
        let normal = Vec3::new(n.x as f32, n.y as f32, n.z as f32);
        let center = g.positions.len() as u32;
        g.positions.push(Vec3::new(c.x as f32, c.y as f32, c.z as f32));
        g.normals.push(normal);
        let mut ring = Vec::with_capacity(f.len());
        for &i in f {
            let p = poly.verts[i as usize];
            ring.push(g.positions.len() as u32);
            g.positions.push(Vec3::new(p.x as f32, p.y as f32, p.z as f32));
            g.normals.push(normal);
        }
        for k in 0..ring.len() {
            g.indices.extend_from_slice(&[center, ring[k], ring[(k + 1) % ring.len()]]);
            let a = poly.verts[f[k] as usize];
            let b = poly.verts[f[(k + 1) % ring.len()] as usize];
            volume += c.dot(a.cross(b)) / 6.0;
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
    g
}

/// Chamfer (`segs == 1`) or round (`segs > 1`) the selected sharp edges.
///
/// Supports the documented subset: a watertight convex solid. Selectors are
/// Bob's; a selection that matches nothing returns the mesh unchanged.
pub fn bevel(
    mesh: &Geometry,
    selector: &str,
    width: f64,
    segs: usize,
) -> Result<Geometry, String> {
    if !SELECTORS.contains(&selector) {
        return Err(format!(
            "bevel: unknown edge selector `{selector}` (valid: {})",
            SELECTORS.join(" ")
        ));
    }
    if !width.is_finite() || width <= 0.0 {
        return Err(format!("bevel: the width must be a positive number, got {width}"));
    }
    let segs = segs.clamp(1, 64);

    // Weld by position: split shading normals must not split the topology.
    let mut weld: HashMap<[i64; 3], u32> = HashMap::new();
    let mut verts: Vec<DVec3> = Vec::new();
    let mut remap: Vec<u32> = Vec::with_capacity(mesh.positions.len());
    for p in &mesh.positions {
        let key = [
            (p.x as f64 * 1e6).round() as i64,
            (p.y as f64 * 1e6).round() as i64,
            (p.z as f64 * 1e6).round() as i64,
        ];
        let id = *weld.entry(key).or_insert_with(|| {
            verts.push(p.as_dvec3());
            (verts.len() - 1) as u32
        });
        remap.push(id);
    }
    let mut tris: Vec<[u32; 3]> = Vec::new();
    for t in mesh.indices.chunks_exact(3) {
        let f = [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]];
        if f[0] != f[1] && f[1] != f[2] && f[2] != f[0] {
            tris.push(f);
        }
    }
    if tris.is_empty() {
        return Ok(mesh.clone());
    }
    let face_normals: Vec<DVec3> = tris
        .iter()
        .map(|f| {
            (verts[f[1] as usize] - verts[f[0] as usize])
                .cross(verts[f[2] as usize] - verts[f[0] as usize])
                .normalize_or_zero()
        })
        .collect();

    // Undirected edge -> (face, runs low -> high), in face order.
    let mut edges: HashMap<(u32, u32), Vec<(usize, bool)>> = HashMap::new();
    for (fi, f) in tris.iter().enumerate() {
        for k in 0..3 {
            let a = f[k];
            let b = f[(k + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            edges.entry(key).or_default().push((fi, a == key.0));
        }
    }
    if edges.values().any(|uses| uses.len() != 2) {
        return Err("bevel: the mesh must be watertight (every edge in exactly two faces)".into());
    }

    // Sharp edges at 30 degrees, with Bob's normal order.
    let mut sharp: Vec<SharpEdge> = Vec::new();
    let mut keys: Vec<(u32, u32)> = edges.keys().copied().collect();
    keys.sort();
    for key in keys {
        let uses = &edges[&key];
        let (f1, fwd) = uses[0];
        let f2 = uses[1].0;
        let (n1, n2) = (face_normals[f1], face_normals[f2]);
        const CREASE_COS: f64 = 0.866_025_403_784_438_6; // cos 30 degrees
        if n1.dot(n2) < CREASE_COS - 1e-9 {
            sharp.push(SharpEdge { a: key.0, b: key.1, n1, n2, fwd });
        }
    }

    let (lo, hi) = Polyhedron { verts: verts.clone(), faces: Vec::new() }.bounds();
    let tol = 1e-5 * (hi - lo).length().max(1.0);
    let picked: Vec<SharpEdge> = sharp
        .iter()
        .copied()
        .filter(|e| selected(e, selector, &verts, lo, hi, tol))
        .collect();
    if picked.is_empty() {
        return Ok(mesh.clone());
    }

    // A rim is limited by the height so a wide chamfer cannot eat the cap.
    let height = (hi.z - lo.z).max(0.0);
    let limit = match selector {
        "top_rim" | "top" | "bottom_rim" | "bottom" => width.min(height * 0.9),
        "outer_rim" | "rims" | "rim" | "horizontal" | "all" => width.min(height * 0.45),
        _ => width,
    };
    // And no edge is cut wider than half of any other sharp edge leaving its
    // ends (collinear neighbours are the same run and do not count).
    let mut widths: Vec<(f64, f64)> = Vec::with_capacity(picked.len());
    for e in &picked {
        let pa = verts[e.a as usize];
        let pb = verts[e.b as usize];
        let dir = (pb - pa).normalize_or_zero();
        let mut w = limit;
        for q in &sharp {
            if q.a == e.a && q.b == e.b {
                continue;
            }
            let shares_a = q.a == e.a || q.b == e.a;
            let shares_b = q.a == e.b || q.b == e.b;
            if shares_a == shares_b {
                continue;
            }
            let qa = verts[q.a as usize];
            let qb = verts[q.b as usize];
            let qd = qb - qa;
            let len = qd.length();
            if len <= 1e-12 {
                continue;
            }
            let cross = qd.cross(dir).length() / len;
            if cross < 1e-6 {
                continue;
            }
            w = w.min(len * 0.5 * cross);
        }
        widths.push((w.max(1e-6), w.max(1e-6)));
    }

    // The planes, from the original positions (the clip grows the vertex list).
    let mut planes: Vec<(DVec3, f64)> = Vec::new();
    for (e, &(w1, w2)) in picked.iter().zip(&widths) {
        let pa = verts[e.a as usize];
        let pb = verts[e.b as usize];
        planes.extend(bevel_planes(pa, pb, e.n1, e.n2, w1, w2, segs));
    }
    if segs == 1 {
        planes.extend(corner_planes(&picked, &widths, &verts, tol, limit));
    }

    let mut poly = Polyhedron { verts, faces: tris.iter().map(|t| t.to_vec()).collect() };
    if !poly.is_convex() {
        return Err(format!(
            "bevel: `{selector}` selected {} edges, but only convex solids are supported \
             (Bob's boolean-cutter path for non-convex meshes is not implemented)",
            picked.len()
        ));
    }
    let (lo, hi) = poly.bounds();
    let eps = 1e-9 * (hi - lo).length().max(1.0);
    for (n, w) in planes {
        poly.clip(n, w, eps);
        if poly.faces.is_empty() {
            break;
        }
    }
    if poly.faces.is_empty() {
        return Err("bevel: the cut removes the whole solid (width too large)".into());
    }
    poly.weld_and_clean(1e-6 * (hi - lo).length().max(1.0));
    if poly.faces.is_empty() {
        return Err("bevel: the cut removes the whole solid (width too large)".into());
    }
    if !poly.is_closed() {
        return Err("bevel: the cut left a self-touching surface (try a smaller width)".into());
    }
    Ok(build(&poly))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom;

    fn boxy(w: f64, d: f64, h: f64) -> Geometry {
        geom::box_mesh(w, d, h, None)
    }

    #[test]
    fn chamfers_a_box_and_stays_watertight() {
        let g = boxy(2.0, 2.0, 2.0);
        let b = bevel(&g, "all", 0.2, 1).expect("bevel");
        let s = b.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        assert!(s.volume < 8.0 && s.volume > 7.0, "volume {}", s.volume);
        // Every original corner is chamfered away: no vertex sits at (+-1, +-1, +-1).
        for p in &b.positions {
            let corner = p.x.abs() > 0.999 && p.y.abs() > 0.999 && p.z.abs() > 0.999;
            assert!(!corner, "corner {p:?} survived");
        }
        // Counts grow: 12 edges x (a chamfer face) plus 8 corner triangles.
        assert!(b.triangle_count() > g.triangle_count(), "{}", b.triangle_count());
    }

    #[test]
    fn rounds_a_box_with_two_segments() {
        let b = bevel(&boxy(1.0, 1.0, 1.0), "all", 0.1, 2).expect("bevel");
        let s = b.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        assert!(s.volume < 1.0 && s.volume > 0.8, "volume {}", s.volume);
    }

    #[test]
    fn top_rim_only_cuts_the_top() {
        let b = bevel(&boxy(2.0, 2.0, 1.0), "top_rim", 0.1, 2).expect("bevel");
        let s = b.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.genus, Some(0));
        assert!((s.bbox_min.z - -0.5).abs() < 1e-6);
        assert!((s.bbox_max.z - 0.5).abs() < 1e-6);
        assert!((s.bbox_max.x - 1.0).abs() < 1e-5, "{s:?}");
        // The top cap shrank: no top vertex keeps the full 1.0 x 1.0 extent.
        let top = b.positions.iter().filter(|p| (p.z - 0.5).abs() < 1e-6);
        assert!(top.clone().count() > 0);
        assert!(top.into_iter().all(|p| p.x.abs() < 0.999), "the top was not inset");
    }

    #[test]
    fn no_sharp_edges_returns_the_mesh_unchanged() {
        let sphere = geom::sphere_mesh(1.0, 16, None);
        let b = bevel(&sphere, "all", 0.1, 1).expect("bevel");
        assert_eq!(b.triangle_count(), sphere.triangle_count());
        assert_eq!(b.positions.len(), sphere.positions.len());
    }

    #[test]
    fn non_convex_solids_are_refused_with_a_reason() {
        let torus = geom::torus_mesh(1.0, 0.25, 16, 8);
        let error = bevel(&torus, "all", 0.05, 1).expect_err("torus should be refused");
        assert!(error.contains("only convex solids"), "{error}");
    }

    #[test]
    fn rejects_bad_arguments() {
        let g = boxy(1.0, 1.0, 1.0);
        assert!(bevel(&g, "sideways", 0.1, 1).unwrap_err().contains("unknown edge selector"));
        assert!(bevel(&g, "all", 0.0, 1).unwrap_err().contains("positive"));
        assert!(bevel(&g, "all", -1.0, 1).unwrap_err().contains("positive"));
    }

    #[test]
    fn a_width_past_the_solid_is_clamped_not_emptied() {
        let b = bevel(&boxy(1.0, 1.0, 0.1), "all", 10.0, 1).expect("bevel");
        let s = b.stats();
        assert!(s.watertight(), "{s:?}");
        assert!(s.volume > 0.0, "volume {}", s.volume);
    }

    #[test]
    fn selectors_pick_different_edges() {
        let g = boxy(2.0, 2.0, 1.0);
        let vertical = bevel(&g, "vertical", 0.1, 1).expect("bevel");
        // Only the 4 vertical edges are cut: the top and bottom caps keep their
        // full extent, unlike an all-edge bevel.
        let s = vertical.stats();
        assert!(s.watertight(), "{s:?}");
        assert!((s.bbox_max.z - 0.5).abs() < 1e-6);
        assert!((s.bbox_max.x - 1.0).abs() < 1e-5);
        // The top rim chamfer inset the top corners, the vertical bevel leaves
        // the top face at full extent.
        let top = vertical.positions.iter().filter(|p| (p.z - 0.5).abs() < 1e-6);
        assert!(top.into_iter().any(|p| p.x.abs() > 0.999));
    }

    #[test]
    fn a_cylinder_rims_can_be_chamfered() {
        let cyl = geom::cylinder_mesh(1.0, 2.0, 16, None);
        let b = bevel(&cyl, "top_rim", 0.1, 1).expect("bevel");
        let s = b.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert!((s.bbox_min.z - -1.0).abs() < 1e-5);
    }
}
