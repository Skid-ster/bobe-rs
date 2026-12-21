//! Bevel: chamfer (or round, `segs > 1`) the selected sharp edges of a solid.
//!
//! The edge selection follows Bob's `ops::select_edges`: sharp means the two
//! face normals differ by more than 30 degrees, the selectors are Bob's names
//! (`top_rim`, `all`, ...), and an edge is convex when `n1 x n2` runs along it.
//!
//! Convex solids take Bob's fast path (`ops::bevel`): the solid is clipped by
//! one half-space per chord of each edge's profile (a quadratic Bezier through
//! the two face-side offsets), and a chamfer also gets the corner triangles
//! where three beveled edges meet.
//!
//! Everything else takes Bob's general path: straight z prisms are rebuilt
//! from their outline (rounded vertical corners, inset rim rings, or both),
//! prisms with holes get their rims rebuilt and the holes cut back through,
//! and the rest is cut (or, at a concave edge, filled) by boolean cutters
//! swept along chained edge runs. Batches of cutters are only kept when the
//! boolean stays watertight with the same shell count and genus.

use std::collections::HashMap;

use glam::{DVec3, Vec3};

use crate::boolean::{self, BoolOp};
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

fn norm(v: DVec3) -> DVec3 {
    v.normalize_or_zero()
}

/// Signed area of a 2D ring (positive counter-clockwise).
fn area2(l: &[(f64, f64)]) -> f64 {
    let k = l.len();
    let mut s = 0.0;
    for i in 0..k {
        let a = l[i];
        let b = l[(i + 1) % k];
        s += a.0 * b.1 - b.0 * a.1;
    }
    s * 0.5
}

fn cross2(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

/// Whether segments ab and cd properly cross.
fn seg_cross(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let d1 = cross2(a, b, c);
    let d2 = cross2(a, b, d);
    let d3 = cross2(c, d, a);
    let d4 = cross2(c, d, b);
    ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
}

/// An indexed polyhedron with `f64` positions: the working form of the bevel.
#[derive(Clone, Default)]
struct Polyhedron {
    verts: Vec<DVec3>,
    faces: Vec<Vec<u32>>,
}

/// One sharp edge with its two face normals; `fwd` is true when the face with
/// `n1` runs from `pa` to `pb` (Bob's `EdgeInfo`).
#[derive(Clone, Copy)]
struct SharpEdge {
    pa: DVec3,
    pb: DVec3,
    n1: DVec3,
    n2: DVec3,
    fwd: bool,
}

/// A cutter mesh with its batch key: whether it fills (union) or cuts
/// (subtract), and a bounding ball.
struct Cutter {
    mesh: Polyhedron,
    fill: bool,
    center: DVec3,
    radius: f64,
}

impl Polyhedron {
    fn new() -> Self {
        Self::default()
    }

    fn add_vert(&mut self, p: DVec3) -> u32 {
        self.verts.push(p);
        (self.verts.len() - 1) as u32
    }

    fn quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.faces.push(vec![a, b, c, d]);
    }

    fn append(&mut self, other: &Polyhedron) {
        let base = self.verts.len() as u32;
        self.verts.extend_from_slice(&other.verts);
        for f in &other.faces {
            self.faces.push(f.iter().map(|i| i + base).collect());
        }
    }

    fn volume(&self) -> f64 {
        let mut total = 0.0;
        for f in &self.faces {
            if f.len() < 3 {
                continue;
            }
            let a = self.verts[f[0] as usize];
            for i in 1..f.len() - 1 {
                let b = self.verts[f[i] as usize];
                let c = self.verts[f[i + 1] as usize];
                total += a.dot(b.cross(c)) / 6.0;
            }
        }
        total
    }

    /// Flip every face when the volume comes out negative (Bob's `Mesh::orient`).
    fn orient(&mut self) {
        if self.volume() < 0.0 {
            for f in &mut self.faces {
                f.reverse();
            }
        }
    }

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
        // Drop vertices no face references any more.
        let mut used = vec![false; self.verts.len()];
        for f in &self.faces {
            for &i in f {
                used[i as usize] = true;
            }
        }
        let mut remap = vec![u32::MAX; self.verts.len()];
        let mut kept = Vec::new();
        for (i, is_used) in used.iter().enumerate() {
            if *is_used {
                remap[i] = kept.len() as u32;
                kept.push(self.verts[i]);
            }
        }
        for f in &mut self.faces {
            for i in f.iter_mut() {
                *i = remap[*i as usize];
            }
        }
        self.verts = kept;
    }

    /// Merge vertices within `tol` only (Bob's `Mesh::weld`).
    fn weld(&mut self, tol: f64) {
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
        for f in &mut self.faces {
            let mut nf: Vec<u32> = Vec::new();
            for &i in f.iter() {
                let r = remap[i as usize];
                if nf.last() != Some(&r) {
                    nf.push(r);
                }
            }
            while nf.len() > 1 && nf[0] == *nf.last().unwrap() {
                nf.pop();
            }
            *f = nf;
        }
        self.faces.retain(|f| f.len() >= 3);
        self.verts = newv;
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

    /// From a triangle mesh, welding positions at the micron the checks use.
    fn from_geometry(mesh: &Geometry) -> Polyhedron {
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
        let mut faces = Vec::with_capacity(mesh.triangle_count());
        for t in mesh.indices.chunks_exact(3) {
            let f = [remap[t[0] as usize], remap[t[1] as usize], remap[t[2] as usize]];
            if f[0] != f[1] && f[1] != f[2] && f[2] != f[0] {
                faces.push(f.to_vec());
            }
        }
        Polyhedron { verts, faces }
    }

    fn to_geometry(&self) -> Geometry {
        build(self)
    }

    /// Fan-triangulated corners of every face, for point-in-solid tests.
    fn tri_positions(&self) -> Vec<(DVec3, DVec3, DVec3)> {
        let mut out = Vec::new();
        for f in &self.faces {
            if f.len() < 3 {
                continue;
            }
            let a = self.verts[f[0] as usize];
            for i in 1..f.len() - 1 {
                out.push((a, self.verts[f[i] as usize], self.verts[f[i + 1] as usize]));
            }
        }
        out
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
fn edge_convex(e: &SharpEdge) -> bool {
    let d = if e.fwd { e.pb - e.pa } else { e.pa - e.pb };
    let c = e.n1.cross(e.n2);
    c.length() > 1e-6 && c.dot(d) > 0.0
}

fn selected(e: &SharpEdge, selector: &str, lo: DVec3, hi: DVec3, tol: f64) -> bool {
    let pa = e.pa;
    let pb = e.pb;
    let d = norm(pb - pa);
    // Sculta counts an edge as vertical up to about 45 degrees, horizontal
    // within about 11.5 degrees, and a rim edge as exactly horizontal.
    let vertical = d.z.abs() >= 0.7 - 1e-9;
    let horizontal = d.z.abs() <= 0.2;
    let horiz = d.z.abs() < 1e-3;
    let top = (pa.z - hi.z).abs() < tol && (pb.z - hi.z).abs() < tol;
    let bottom = (pa.z - lo.z).abs() < tol && (pb.z - lo.z).abs() < tol;
    let rim = horiz && (e.n1.z.abs() > 0.99 || e.n2.z.abs() > 0.99);
    let convex = edge_convex(e);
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

/// Joins collinear edges that share normals into longer runs (Bob's `chain`).
fn chain(mut es: Vec<SharpEdge>, tol: f64) -> Vec<SharpEdge> {
    let mut changed = true;
    while changed {
        changed = false;
        let mut i = 0;
        while i < es.len() {
            let mut j = i + 1;
            while j < es.len() {
                let e1 = es[i];
                let e2 = es[j];
                let same_n = (e1.n1 - e2.n1).length() < 1e-6 && (e1.n2 - e2.n2).length() < 1e-6
                    || (e1.n1 - e2.n2).length() < 1e-6 && (e1.n2 - e2.n1).length() < 1e-6;
                if same_n {
                    let d1 = norm(e1.pb - e1.pa);
                    let d2 = norm(e2.pb - e2.pa);
                    if d1.cross(d2).length() < 1e-6 {
                        let mut joined: Option<(DVec3, DVec3)> = None;
                        if (e1.pb - e2.pa).length() < tol {
                            joined = Some((e1.pa, e2.pb));
                        } else if (e1.pb - e2.pb).length() < tol {
                            joined = Some((e1.pa, e2.pa));
                        } else if (e1.pa - e2.pa).length() < tol {
                            joined = Some((e1.pb, e2.pb));
                        } else if (e1.pa - e2.pb).length() < tol {
                            joined = Some((e1.pb, e2.pa));
                        }
                        if let Some((p, q)) = joined {
                            es[i] = SharpEdge { pa: p, pb: q, ..e1 };
                            es.remove(j);
                            changed = true;
                            continue;
                        }
                    }
                }
                j += 1;
            }
            i += 1;
        }
    }
    es
}

/// Corner i of a ring: the point, unit vectors to the previous and next points,
/// and the lengths of those two sides.
fn corner(p: &[(f64, f64)], i: usize) -> ((f64, f64), (f64, f64), (f64, f64), f64, f64) {
    let n = p.len();
    let a = p[(i + n - 1) % n];
    let b = p[i];
    let c = p[if i + 1 == n { 0 } else { i + 1 }];
    let (x1, y1, x2, y2) = (a.0 - b.0, a.1 - b.1, c.0 - b.0, c.1 - b.1);
    let (l1, l2) = ((x1 * x1 + y1 * y1).sqrt(), (x2 * x2 + y2 * y2).sqrt());
    (
        b,
        (if l1 > 1e-30 { x1 / l1 } else { 0.0 }, if l1 > 1e-30 { y1 / l1 } else { 0.0 }),
        (if l2 > 1e-30 { x2 / l2 } else { 0.0 }, if l2 > 1e-30 { y2 / l2 } else { 0.0 }),
        l1,
        l2,
    )
}

/// Whether two sides of a ring cross, or one doubles back along the side before it.
fn crosses(p: &[(f64, f64)]) -> bool {
    let n = p.len();
    let mut i = 0;
    while i < n {
        let (_, u1, u2, _, _) = corner(p, i);
        if (u1.0 * u2.1 - u1.1 * u2.0).abs() < 1e-12 && u1.0 * u2.0 + u1.1 * u2.1 > 0.0 {
            return true;
        }
        let mut j = i + 2;
        while j < n {
            if (i > 0 || j + 1 < n) && seg_cross(p[i], p[(i + 1) % n], p[j], p[(j + 1) % n]) {
                return true;
            }
            j += 1;
        }
        i += 1;
    }
    false
}

/// The outline with each corner turning 20 degrees or more cut back by up to w
/// along both sides (no more than half of either), chamfered or rounded with
/// `segs` segments; `own` maps each output point to its source corner.
fn round_outline(p: &[(f64, f64)], w: f64, segs: usize) -> Option<(Vec<(f64, f64)>, Vec<usize>)> {
    let mut out: Vec<(f64, f64)> = Vec::new();
    let mut own: Vec<usize> = Vec::new();
    for i in 0..p.len() {
        let (b, u1, u2, l1, l2) = corner(p, i);
        let dot = u1.0 * u2.0 + u1.1 * u2.1;
        if dot < -0.9396926 {
            out.push(b);
            own.push(i);
        } else {
            // A circular arc tangent to both sides where they are cut back by d.
            let d = w.min(l1.min(l2) * 0.5);
            let half = dot.clamp(-1.0, 1.0).acos() * 0.5;
            let dc = d / half.cos() / (2.0 + 2.0 * dot).sqrt();
            let ctr = (b.0 + (u1.0 + u2.0) * dc, b.1 + (u1.1 + u2.1) * dc);
            let rr = d * half.tan();
            let a0 = (u1.1 * d + b.1 - ctr.1).atan2(u1.0 * d + b.0 - ctr.0);
            let mut da =
                (u2.1 * d + b.1 - ctr.1).atan2(u2.0 * d + b.0 - ctr.0) - a0;
            if da > std::f64::consts::PI {
                da -= 2.0 * std::f64::consts::PI;
            }
            if da < -std::f64::consts::PI {
                da += 2.0 * std::f64::consts::PI;
            }
            for s in 0..=segs {
                let t = a0 + da * s as f64 / segs as f64;
                let q = (ctr.0 + rr * t.cos(), ctr.1 + rr * t.sin());
                // Two cuts that meet halfway along a side leave one point there.
                if out
                    .last()
                    .is_none_or(|l| (l.0 - q.0).abs() + (l.1 - q.1).abs() > w * 1e-9)
                {
                    out.push(q);
                    own.push(i);
                }
            }
        }
    }
    if let (Some(a), Some(b)) = (out.first(), out.last()) {
        if (a.0 - b.0).abs() + (a.1 - b.1).abs() <= w * 1e-9 {
            out.pop();
            own.pop();
        }
    }
    if crosses(&out) { None } else { Some((out, own)) }
}

/// The ring with every side moved in by d, each corner along its miter.
fn inset(p: &[(f64, f64)], d: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(p.len());
    for i in 0..p.len() {
        let (b, u1, u2, _, _) = corner(p, i);
        let denom = 1.0 - u1.0 * u2.0 - u1.1 * u2.1;
        let k = if denom.abs() < 1e-12 { 0.0 } else { d / denom };
        out.push((b.0 + (u1.1 - u2.1) * k, b.1 + (u2.0 - u1.0) * k));
    }
    out
}

/// The prism rebuilt from rings of the outline inset along a chamfer (segs 1)
/// or a quarter round at the top and/or bottom, or None if the inset folds.
#[allow(clippy::too_many_arguments)]
fn rim_rings(
    p: &[(f64, f64)],
    z0: f64,
    z1: f64,
    w: f64,
    segs: usize,
    top: bool,
    bot: bool,
    cap: &[(f64, f64)],
) -> Option<Polyhedron> {
    let n = p.len();
    let w = w.min((z1 - z0) * if top && bot { 0.45 } else { 0.9 });
    let inner = inset(p, w);
    if crosses(if cap.is_empty() { &inner } else { cap }) {
        return None;
    }
    // Rings from the bottom up: the profile from the bottom cap to the side,
    // then from the side to the top cap; an end left sharp has one ring at its cap.
    let mut o = Polyhedron::new();
    let last = segs * 2 + 1;
    let mut k = 0;
    for s in 0..=last {
        let up = s > segs;
        let t = (if up { last - s } else { s }) as f64 / segs as f64;
        let a = t * std::f64::consts::PI * 0.5;
        let (d, h) = if !(if up { top } else { bot }) {
            (0.0, 0.0)
        } else if segs == 1 {
            (w * (1.0 - t), w * t)
        } else {
            (w * (1.0 - a.sin()), w * (1.0 - a.cos()))
        };
        if (if up { top } else { bot }) || s == 0 || s == last {
            let ring = if d == w && !cap.is_empty() { cap.to_vec() } else { inset(p, d) };
            for q in ring {
                o.add_vert(DVec3::new(q.0, q.1, if up { z1 - h } else { z0 + h }));
            }
            k += 1;
        }
    }
    let mut cap0: Vec<u32> = Vec::with_capacity(n);
    let mut cap1: Vec<u32> = Vec::with_capacity(n);
    for i in 0..n {
        cap0.push((n - 1 - i) as u32);
        cap1.push(((k - 1) * n + i) as u32);
        for r in 0..k.saturating_sub(1) {
            let (a, b) = ((r * n + i) as u32, (r * n + (i + 1) % n) as u32);
            o.faces.push(vec![a, b, b + n as u32, a + n as u32]);
        }
    }
    o.faces.push(cap0);
    o.faces.push(cap1);
    Some(o)
}

/// The outline (counter-clockwise) and z range of a solid that is a straight
/// z prism whose walls connect its two caps (Bob's `z_prism`, adapted to a
/// triangulated cap: the ring is walked from the walls' top edges).
fn z_prism(m: &Polyhedron) -> Option<(Vec<(f64, f64)>, f64, f64)> {
    let (lo, hi) = m.bounds();
    let zt = (hi.z - lo.z) * 1e-4;
    if zt <= 1e-12 {
        return None;
    }
    let nv = m.verts.len();
    let mut nx: Vec<usize> = vec![usize::MAX; nv];
    for f in &m.faces {
        let Some((n, _)) = plane_of(&m.verts, f) else { return None };
        let k = f.len();
        let mut up = true;
        let mut down = true;
        let mut wall = true;
        for i in 0..k {
            let (a, b) = (f[i] as usize, f[(i + 1) % k] as usize);
            let (za, zb) = (m.verts[a].z, m.verts[b].z);
            let t = (za - hi.z).abs() < zt;
            let d = (za - lo.z).abs() < zt;
            up = up && t;
            down = down && d;
            wall = wall && (t || d);
            if n.z.abs() < 0.02 && t && (zb - hi.z).abs() < zt {
                if nx[b] != usize::MAX {
                    return None;
                }
                nx[b] = a;
            }
        }
        if !(up && n.z > 0.99) && !(down && n.z < -0.99) && !(wall && n.z.abs() < 0.02) {
            return None;
        }
    }
    let loops = walk_loops(m, &mut nx)?;
    if loops.len() != 1 {
        return None;
    }
    let ring = loops.into_iter().next()?;
    if ring.len() < 3 || crosses(&ring) || area2(&ring) <= 0.0 {
        return None;
    }
    for i in 0..ring.len() {
        if corner(&ring, i).3 <= zt * 1e-6 {
            return None;
        }
    }
    Some((ring, lo.z, hi.z))
}

/// Walk the `nx` successor map into closed loops of (x, y), consuming it.
fn walk_loops(m: &Polyhedron, nx: &mut [usize]) -> Option<Vec<Vec<(f64, f64)>>> {
    let nv = m.verts.len();
    let mut loops = Vec::new();
    for i in 0..nv {
        if nx[i] == usize::MAX {
            continue;
        }
        let mut l: Vec<(f64, f64)> = Vec::new();
        let mut v = i;
        while v < nv && nx[v] != usize::MAX {
            let p = m.verts[v];
            l.push((p.x, p.y));
            let n = nx[v];
            nx[v] = usize::MAX;
            v = n;
        }
        if v != i || l.len() < 3 {
            return None;
        }
        loops.push(l);
    }
    Some(loops)
}

/// The outline (counter-clockwise), the holes as prisms reaching past both
/// caps, and the z range of a straight z prism whose caps may be many faces
/// (Bob's `z_foot`).
fn z_foot(m: &Polyhedron) -> Option<(Vec<(f64, f64)>, Polyhedron, f64, f64)> {
    let (lo, hi) = m.bounds();
    let zt = (hi.z - lo.z) * 1e-4;
    if zt <= 1e-12 {
        return None;
    }
    let nv = m.verts.len();
    let mut nx: Vec<usize> = vec![usize::MAX; nv];
    for f in &m.faces {
        let Some((n, _)) = plane_of(&m.verts, f) else { return None };
        let nz = n.z;
        let k = f.len();
        let mut up = true;
        let mut down = true;
        let mut wall = true;
        for i in 0..k {
            let (a, b) = (f[i] as usize, f[(i + 1) % k] as usize);
            let (za, zb) = (m.verts[a].z, m.verts[b].z);
            let t = (za - hi.z).abs() < zt;
            let d = (za - lo.z).abs() < zt;
            up = up && t;
            down = down && d;
            wall = wall && (t || d);
            if nz.abs() < 0.02 && t && (zb - hi.z).abs() < zt {
                if nx[b] != usize::MAX {
                    return None;
                }
                nx[b] = a;
            }
        }
        if !(up && nz > 0.99) && !(down && nz < -0.99) && !(wall && nz.abs() < 0.02) {
            return None;
        }
    }
    let loops = walk_loops(m, &mut nx)?;
    let mut outer: Vec<(f64, f64)> = Vec::new();
    let mut holes = Polyhedron::new();
    for l in loops {
        if crosses(&l) {
            return None;
        }
        if area2(&l) > 0.0 {
            if !outer.is_empty() {
                return None;
            }
            outer = l;
        } else {
            let hole = crate::geom::prism_mesh(&l, lo.z + lo.z - hi.z, hi.z + hi.z - lo.z);
            holes.append(&Polyhedron::from_geometry(&hole));
        }
    }
    if outer.is_empty() { None } else { Some((outer, holes, lo.z, hi.z)) }
}

/// Top and/or bottom rims of a z prism with holes (or caps of many faces):
/// the prism of the outline alone beveled, with the holes then cut through.
fn holed_rims(m: &Polyhedron, w: f64, segs: usize, top: bool, bot: bool) -> Option<Geometry> {
    let (outer, holes, z0, z1) = z_foot(m)?;
    let o = rim_rings(&outer, z0, z1, w, segs, top, bot, &[])?;
    let o = o.to_geometry();
    let holes = holes.to_geometry();
    boolean::boolean(&o, &holes, BoolOp::Cut).ok()
}

/// Profile points of a bevel around the edge corner at the origin.
fn bevel_profile(
    pa: DVec3,
    pb: DVec3,
    n1: DVec3,
    n2: DVec3,
    w1: f64,
    w2: f64,
    segs: usize,
) -> Option<(DVec3, Vec<DVec3>)> {
    let len = (pb - pa).length();
    if len < 1e-9 {
        return None;
    }
    let e = (pb - pa) / len;
    let mut t1 = norm(e.cross(n1));
    if t1.dot(n2) > 0.0 {
        t1 = -t1;
    }
    let mut t2 = norm(e.cross(n2));
    if t2.dot(n1) > 0.0 {
        t2 = -t2;
    }
    let a = t1 * w1;
    let b = t2 * w2;
    let mut prof: Vec<DVec3> = vec![a];
    let weight = (t1.dot(t2).clamp(-1.0, 1.0)).acos().mul_add(0.5, 0.0).sin();
    for i in 1..segs {
        let t = i as f64 / segs as f64;
        let w0 = (1.0 - t) * (1.0 - t);
        let wc = 2.0 * t * (1.0 - t) * weight;
        let w2 = t * t;
        prof.push((a * w0 + b * w2) / (w0 + wc + w2));
    }
    prof.push(b);
    Some((e, prof))
}

/// Half-spaces n.p <= w whose intersection with a convex solid bevels the edge.
#[allow(clippy::too_many_arguments)]
fn bevel_planes(
    pa: DVec3,
    pb: DVec3,
    n1: DVec3,
    n2: DVec3,
    w1: f64,
    w2: f64,
    segs: usize,
) -> Vec<(DVec3, f64)> {
    let mut out = Vec::new();
    if let Some((e, prof)) = bevel_profile(pa, pb, n1, n2, w1, w2, segs) {
        for pair in prof.windows(2) {
            let p0 = pa + pair[0];
            let p1 = pa + pair[1];
            let mut n = norm(e.cross(p1 - p0));
            if n.dot(pa - p0) < 0.0 {
                n = -n;
            }
            if n.length_squared() > 1e-24 {
                out.push((n, n.dot(p0)));
            }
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
    tol: f64,
    width: f64,
) -> Vec<(DVec3, f64)> {
    let mut ends: Vec<(DVec3, DVec3, f64)> = Vec::new();
    for (e, &(w1, w2)) in picked.iter().zip(widths) {
        let d = e.pb - e.pa;
        let l = d.length();
        if l > 1e-12 {
            let w = w1.min(w2);
            ends.push((e.pa, d / l, w));
            ends.push((e.pb, -d / l, w));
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
                dirs.push(ends[j].1);
                w = w.min(ends[j].2);
            }
        }
        if dirs.len() == 3
            && dirs[0].dot(dirs[1]).abs() < 0.2
            && dirs[1].dot(dirs[2]).abs() < 0.2
            && dirs[2].dot(dirs[0]).abs() < 0.2
        {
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

/// End a % 2 (pa, pb) of edge a / 2.
fn end_of(es: &[SharpEdge], a: usize) -> DVec3 {
    let e = es[a / 2];
    if a % 2 == 0 { e.pa } else { e.pb }
}

/// Whether edge a / 2 runs on at its end a % 2 into edge b / 2 along a face they
/// share, turning less than 45 degrees toward the side its cutter takes away.
fn bends_in(es: &[SharpEdge], a: usize, b: usize) -> bool {
    let e = es[a / 2];
    let o = es[b / 2];
    let d = norm(end_of(es, a) - end_of(es, a ^ 1));
    let f = norm(end_of(es, b ^ 1) - end_of(es, b));
    let j = 1.0 - 1e-9;
    d.dot(f) > 0.7071
        && f.dot(e.n1 + e.n2) > 1e-6
        && e.n1.dot(o.n1).max(e.n1.dot(o.n2)).max(e.n2.dot(o.n1)).max(e.n2.dot(o.n2)) > j
}

/// p run along e to the plane through the origin across n.
fn onto(p: DVec3, e: DVec3, n: DVec3) -> DVec3 {
    let denom = e.dot(n);
    if denom.abs() < 1e-12 {
        p
    } else {
        p - e * (p.dot(n) / denom)
    }
}

/// The edge's direction and the cutter's profile in the plane through the
/// origin, perpendicular to it, with the corner at the origin.
fn cutter_profile(
    pa: DVec3,
    pb: DVec3,
    n1: DVec3,
    n2: DVec3,
    w1: f64,
    w2: f64,
    segs: usize,
    fill: bool,
) -> Option<(DVec3, Vec<DVec3>)> {
    let w = w1.max(w2);
    let (e, mut prof) = bevel_profile(pa, pb, n1, n2, w1, w2, segs)?;
    let out_dir = norm(n1 + n2);
    if fill {
        // The faces run toward each other's outside. Just the gap between them,
        // its corner a hair inside the solid: anything deeper could poke out
        // where the solid is thin.
        for p in prof.iter_mut() {
            *p = -*p;
        }
        prof.push(out_dir * (w * -0.02));
    } else {
        let (a, b) = (prof[0], prof[segs]);
        let h = w * 0.75;
        prof.push(b + n2 * h);
        prof.push(out_dir * (h * 2.0));
        prof.push(a + n1 * h);
    }
    Some((e, prof))
}

/// Edge code / 2 of a chain (see `bevel`), run from pa to pb if code is odd: its
/// start, end, direction, how far its cutter runs on past an open end, the
/// cutter's profile, and its faces' normals in the order of the faces of the
/// edge before it.
#[allow(clippy::type_complexity)]
fn chain_edge(
    es: &[SharpEdge],
    ws: &[(f64, f64)],
    code: usize,
    q: (DVec3, DVec3),
    segs: usize,
    fill: bool,
) -> Option<(DVec3, DVec3, DVec3, f64, Vec<DVec3>, (DVec3, DVec3))> {
    let mut e0 = es[code / 2];
    let (mut w1, mut w2) = ws[code / 2];
    if code & 1 == 0 {
        std::mem::swap(&mut e0.pa, &mut e0.pb);
    }
    let (mut n1, mut n2) = (e0.n1, e0.n2);
    if q.0.dot(n2) + q.1.dot(n1) > q.0.dot(n1) + q.1.dot(n2) {
        std::mem::swap(&mut n1, &mut n2);
        std::mem::swap(&mut w1, &mut w2);
    }
    let (e, prof) = cutter_profile(e0.pa, e0.pb, n1, n2, w1, w2, segs, fill)?;
    Some((e0.pa, e0.pb, e, if fill { 0.0 } else { w1.max(w2) }, prof, (n1, n2)))
}

/// A ring stack skinned into a closed (or open) prism, as Bob's `mesh::skin`.
fn skin(rings: &[Vec<DVec3>], closed: bool) -> Polyhedron {
    let mut m = Polyhedron::new();
    let n = rings.len();
    let k = if n > 0 { rings[0].len() } else { 0 };
    if n < 2 || k < 3 || rings.iter().any(|r| r.len() != k) {
        return m;
    }
    for r in rings {
        for p in r {
            m.add_vert(*p);
        }
    }
    let spans = if closed { n } else { n - 1 };
    for i in 0..spans {
        let a = i * k;
        let b = (i + 1) % n * k;
        for j in 0..k {
            let jn = (j + 1) % k;
            m.quad(
                (a + j) as u32,
                (a + jn) as u32,
                (b + jn) as u32,
                (b + j) as u32,
            );
        }
    }
    if !closed {
        let mut f0 = Vec::new();
        let mut f1 = Vec::new();
        for j in 0..k {
            f0.push((k - 1 - j) as u32);
            f1.push(((n - 1) * k + j) as u32);
        }
        m.faces.push(f0);
        m.faces.push(f1);
    }
    m.orient();
    m
}

/// The prism swept along a chain of edges, mitred where they meet (Bob's
/// `chain_cutter`).
#[allow(clippy::too_many_arguments)]
fn chain_cutter(
    es: &[SharpEdge],
    ws: &[(f64, f64)],
    ch: &[usize],
    closed: bool,
    segs: usize,
    fill: bool,
    run: (bool, bool),
) -> Option<Polyhedron> {
    let nc = ch.len();
    let mut rings: Vec<Vec<DVec3>> = Vec::new();
    // The edge before: the last one, round a loop, its faces in the order of the first's.
    let (n1, n2) = (es[ch[0] / 2].n1, es[ch[0] / 2].n2);
    let (_, _, mut f, _, mut pf, mut q) =
        chain_edge(es, ws, ch[nc - 1], (n1, n2), segs, fill)?;
    for (j, &code) in ch.iter().enumerate() {
        let (v, b, e, w, pk, nq) =
            chain_edge(es, ws, code, if j == 0 { (n1, n2) } else { q }, segs, fill)?;
        // Each profile point at the start, run on past an open end, or at a joint
        // run along both edges to their bisecting plane; and past the end of an
        // open chain.
        let mv = norm(e + f);
        let mut r = Vec::new();
        let mut t = Vec::new();
        for i in 0..pk.len() {
            let (p, o) = (pk[i], pf[i]);
            r.push(if j == 0 && !closed {
                v - e * (if run.0 { w } else { 0.0 }) + p
            } else {
                v + (onto(p, e, mv) + onto(o, f, mv)) * 0.5
            });
            t.push(b + e * (if run.1 { w } else { 0.0 }) + p);
        }
        rings.push(r);
        if j + 1 == nc && !closed {
            rings.push(t);
        }
        q = nq;
        f = e;
        pf = pk;
    }
    Some(skin(&rings, closed))
}

/// Whether p is inside the triangle list, by parity along three directions
/// with a majority vote (Bob's `csg::inside`).
fn inside(p: DVec3, tris: &[(DVec3, DVec3, DVec3)]) -> bool {
    let dirs = [
        DVec3::new(0.5773502, 0.5773503, 0.5773504),
        DVec3::new(-0.31, 0.83, -0.46),
        DVec3::new(0.71, -0.29, 0.64),
    ];
    let mut votes = 0;
    for d0 in dirs {
        let d = d0.normalize();
        let mut cnt = 0;
        for (a, b, c) in tris {
            let e1 = *b - *a;
            let e2 = *c - *a;
            let pv = d.cross(e2);
            let det = e1.dot(pv);
            if det.abs() < 1e-14 {
                continue;
            }
            let inv = 1.0 / det;
            let tv = p - *a;
            let u = tv.dot(pv) * inv;
            if u < 0.0 || u > 1.0 {
                continue;
            }
            let qv = tv.cross(e1);
            let v = d.dot(qv) * inv;
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            if e2.dot(qv) * inv > 1e-9 {
                cnt += 1;
            }
        }
        if cnt % 2 == 1 {
            votes += 1;
        }
    }
    votes >= 2
}

/// Triangulate a face in its own plane: a convex face is fanned from its
/// centroid (robust against collinear boundary points), a concave one is ear
/// clipped (a centroid fan would fold across the concavity).
fn face_triangles(verts: &[DVec3], f: &[u32], n: DVec3) -> Vec<[u32; 3]> {
    let k = f.len();
    if k == 3 {
        return vec![[f[0], f[1], f[2]]];
    }
    let points: Vec<DVec3> = f.iter().map(|&i| verts[i as usize]).collect();
    let mut convex = true;
    for i in 0..k {
        let a = points[i];
        let b = points[(i + 1) % k];
        let c = points[(i + 2) % k];
        if (b - a).cross(c - b).dot(n) < -1e-12 {
            convex = false;
            break;
        }
    }
    if convex {
        let mut out = Vec::with_capacity(k);
        for i in 0..k {
            out.push([u32::MAX, f[i], f[(i + 1) % k]]);
        }
        return out;
    }
    // Project to the face plane and ear clip.
    let u = perpendicular(n);
    let v = n.cross(u);
    let mut flat: Vec<(f64, f64)> = points
        .iter()
        .map(|p| (p.dot(u), p.dot(v)))
        .collect();
    let area: f64 = (0..k)
        .map(|i| flat[i].0 * flat[(i + 1) % k].1 - flat[(i + 1) % k].0 * flat[i].1)
        .sum();
    if area < 0.0 {
        for p in &mut flat {
            p.0 = -p.0;
        }
    }
    let local = crate::geom::triangulate_polygon(&flat);
    if local.is_empty() {
        // Degenerate: fan anyway.
        let mut out = Vec::with_capacity(k - 2);
        for i in 1..k - 1 {
            out.push([f[0], f[i], f[i + 1]]);
        }
        return out;
    }
    local.into_iter().map(|[a, b, c]| [f[a], f[b], f[c]]).collect()}

/// Build a `Geometry` from the polyhedron: each face is triangulated in its
/// own plane (convex faces fanned, concave ones ear clipped), and the face
/// normal is carried on every corner.
fn build(poly: &Polyhedron) -> Geometry {
    let mut g = Geometry::new();
    let mut volume = 0.0f64;
    for f in &poly.faces {
        if f.len() < 3 {
            continue;
        }
        let Some((n, _)) = plane_of(&poly.verts, f) else { continue };
        let normal = Vec3::new(n.x as f32, n.y as f32, n.z as f32);
        // A centroid vertex, used by the convex fan.
        let c: DVec3 = f.iter().map(|&i| poly.verts[i as usize]).sum::<DVec3>() / f.len() as f64;
        let centroid = g.positions.len() as u32;
        g.positions.push(Vec3::new(c.x as f32, c.y as f32, c.z as f32));
        g.normals.push(normal);
        let mut corner: HashMap<u32, u32> = HashMap::with_capacity(f.len());
        for &i in f {
            let p = poly.verts[i as usize];
            corner.insert(i, g.positions.len() as u32);
            g.positions.push(Vec3::new(p.x as f32, p.y as f32, p.z as f32));
            g.normals.push(normal);
        }
        for [a, b, cc] in face_triangles(&poly.verts, f, n) {
            let id = |i: u32| {
                if i == u32::MAX {
                    centroid
                } else {
                    corner[&i]
                }
            };
            let pos = |i: u32| if i == u32::MAX { c } else { poly.verts[i as usize] };
            g.indices.extend_from_slice(&[id(a), id(b), id(cc)]);
            volume += pos(a).dot(pos(b).cross(pos(cc))) / 6.0;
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

/// Whether a and b are at most s apart.
fn near(a: DVec3, b: DVec3, s: f64) -> bool {
    let d = a - b;
    d.dot(d) <= s * s
}

/// Chamfer (`segs == 1`) or round (`segs > 1`) the selected sharp edges.
///
/// Convex solids take the clipped-plane path; every other watertight solid
/// takes Bob's boolean-cutter path (with z-prism rebuilds and concave fills).
/// Selectors are Bob's; a selection that matches nothing returns the mesh
/// unchanged.
pub fn bevel(mesh: &Geometry, selector: &str, width: f64, segs: usize) -> Result<Geometry, String> {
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

    let poly = Polyhedron::from_geometry(mesh);
    if poly.faces.is_empty() {
        return Ok(mesh.clone());
    }
    let face_normals: Vec<DVec3> = poly
        .faces
        .iter()
        .map(|f| plane_of(&poly.verts, f).map(|p| p.0).unwrap_or(DVec3::ZERO))
        .collect();

    // Undirected edge -> (face, runs low -> high), in face order.
    let mut edges: HashMap<(u32, u32), Vec<(usize, bool)>> = HashMap::new();
    for (fi, f) in poly.faces.iter().enumerate() {
        let k = f.len();
        for i in 0..k {
            let a = f[i];
            let b = f[(i + 1) % k];
            let key = if a < b { (a, b) } else { (b, a) };
            edges.entry(key).or_default().push((fi, a == key.0));
        }
    }
    if edges.values().any(|uses| uses.len() != 2) {
        return Err("bevel: the mesh must be watertight (every edge in exactly two faces)".into());
    }

    // Sharp edges at 30 degrees, with Bob's normal order.
    let mut keys: Vec<(u32, u32)> = edges.keys().copied().collect();
    keys.sort();
    let mut all_sharp: Vec<SharpEdge> = Vec::new();
    for key in keys {
        let uses = &edges[&key];
        let (f1, fwd) = uses[0];
        let f2 = uses[1].0;
        let (n1, n2) = (face_normals[f1], face_normals[f2]);
        const CREASE_COS: f64 = 0.866_025_403_784_438_6; // cos 30 degrees
        if n1.dot(n2) < CREASE_COS - 1e-9 {
            all_sharp.push(SharpEdge {
                pa: poly.verts[key.0 as usize],
                pb: poly.verts[key.1 as usize],
                n1,
                n2,
                fwd,
            });
        }
    }

    let (lo, hi) = poly.bounds();
    let tol = 1e-5 * (hi - lo).length().max(1.0);
    let es = chain(
        all_sharp
            .iter()
            .copied()
            .filter(|e| selected(e, selector, lo, hi, tol))
            .collect(),
        tol,
    );
    let sharp = chain(all_sharp.clone(), tol);
    let convex = poly.is_convex();

    // Bob's width rules: a rim is held to the height, and elsewhere a
    // neighbour in one of the edge's faces narrows the cut on that face only.
    let flat = |n: DVec3| n.z.abs() * (1.0 - n.z.abs()) < 1e-6;
    let flat_prism = sharp.iter().all(|e| flat(e.n1) && flat(e.n2));
    let mut prism = matches!(
        selector.bytes().next(),
        Some(b'v' | b'h' | b't' | b'b' | b'o' | b'r')
    ) && flat_prism;
    let (mut top, mut bot) = match selector {
        "top_rim" | "top" => (true, false),
        "bottom_rim" | "bottom" => (false, true),
        "outer_rim" | "rims" | "rim" | "all" => (true, true),
        "horizontal" => (prism, prism),
        _ => (false, false),
    };
    // sharp/all on a smooth-sided convex z prism (a cylinder) selects only its cap rims.
    let mut rims_only = false;
    if (selector == "sharp" || selector == "all") && flat_prism && !es.is_empty() && convex {
        let mut only = true;
        let mut t_any = false;
        let mut b_any = false;
        for e in &es {
            let t = (e.pa.z - hi.z).abs() <= tol && (e.pb.z - hi.z).abs() <= tol;
            let b = (e.pa.z - lo.z).abs() <= tol && (e.pb.z - lo.z).abs() <= tol;
            if !t && !b {
                only = false;
                break;
            }
            t_any = t_any || t;
            b_any = b_any || b;
        }
        if only {
            prism = true;
            top = t_any;
            bot = b_any;
            rims_only = true;
        }
    }
    let rim = prism && (selector != "all" || rims_only) && (top || bot);
    let mut ws: Vec<(f64, f64)> = Vec::with_capacity(es.len());
    for e in &es {
        let mut w1 = if rim {
            width.min((hi.z - lo.z) * if top && bot { 0.45 } else { 0.9 })
        } else {
            width
        };
        let mut w2 = w1;
        // For rims, how fast the edge shortens as the cap is set in (Sculta keeps 10% of it).
        let mut shrink = 0.0;
        for q in &sharp {
            // Exactly one shared end: a neighbour, not the edge itself.
            let mut shared = 0usize;
            for (x, y) in [(q.pa, e.pa), (q.pa, e.pb), (q.pb, e.pa), (q.pb, e.pb)] {
                if (x - y).length() <= tol {
                    shared += 1;
                }
            }
            let qv = q.pb - q.pa;
            if shared == 1 && rim {
                if qv.z.abs() <= tol {
                    let (s, f) = if (q.pa - e.pa).length() <= tol || (q.pb - e.pa).length() <= tol {
                        (e.pa, e.pb)
                    } else {
                        (e.pb, e.pa)
                    };
                    let other = if (q.pa - s).length() <= tol { q.pb } else { q.pa };
                    let c = norm(f - s)
                        .dot(norm(other - s))
                        .clamp(-1.0, 0.999999);
                    shrink += ((1.0 + c) / (1.0 - c)).sqrt();
                }
            } else if shared == 1 {
                let f1 = !prism && qv.dot(e.n1).abs() <= tol;
                let f2 = !prism && qv.dot(e.n2).abs() <= tol;
                let lim = qv.length()
                    * 0.5
                    * if prism { 1.0 } else { norm(qv).cross(norm(e.pb - e.pa)).length() };
                if !f2 || f1 {
                    w1 = w1.min(lim);
                }
                if !f1 || f2 {
                    w2 = w2.min(lim);
                }
            }
        }
        if shrink > 0.0 {
            w1 = w1.min((e.pb - e.pa).length() * 0.9 / shrink);
            w2 = w1;
        }
        ws.push((w1.max(1e-9), w2.max(1e-9)));
    }

    // Convex solid: the beveled shape is the solid clipped by one plane per
    // profile chord; no booleans needed.
    if !es.is_empty() && convex {
        let mut planes: Vec<(DVec3, f64)> = Vec::new();
        for (e, &(w1, w2)) in es.iter().zip(&ws) {
            planes.extend(bevel_planes(e.pa, e.pb, e.n1, e.n2, w1, w2, segs));
        }
        if segs == 1 {
            planes.extend(corner_planes(&es, &ws, tol, width));
        }
        let mut work = poly.clone();
        let (lo, hi) = work.bounds();
        let eps = 1e-9 * (hi - lo).length().max(1.0);
        for (n, w) in planes {
            work.clip(n, w, eps);
            if work.faces.is_empty() {
                break;
            }
        }
        if work.faces.is_empty() {
            return Err("bevel: the cut removes the whole solid (width too large)".into());
        }
        work.weld_and_clean(1e-6 * (hi - lo).length().max(1.0));
        if work.faces.is_empty() {
            return Err("bevel: the cut removes the whole solid (width too large)".into());
        }
        if !work.is_closed() {
            return Err("bevel: the cut left a self-touching surface (try a smaller width)".into());
        }
        return Ok(build(&work));
    }

    // A straight z prism without holes is rebuilt from its outline, as Sculta
    // does it: rounded corners for the vertical edges, inset rings for the
    // rims, both for all.
    if !es.is_empty() {
        if let Some((pts, z0, z1)) = z_prism(&poly) {
            // all: the vertical edges rounded first, then both rims of the rounded
            // outline. all (as chamfers): the walls follow the outline with its
            // corners cut, and the caps the outline set in, each cap point repeated
            // for its corner's points on the wall.
            let (cut, own) = if selector == "all" && segs == 1 {
                round_outline(&pts, width, 1).unwrap_or_default()
            } else {
                (Vec::new(), Vec::new())
            };
            let cap: Vec<(f64, f64)> = if cut.is_empty() {
                Vec::new()
            } else {
                let c = inset(&pts, width.min((z1 - z0) * 0.45));
                own.iter().map(|i| c[*i]).collect()
            };
            let r = if selector == "vertical" {
                round_outline(&pts, width, segs)
                    .map(|o| Polyhedron::from_geometry(&crate::geom::prism_mesh(&o.0, z0, z1)))
            } else if top && bot && selector == "all" {
                if cut.is_empty() {
                    None
                } else {
                    rim_rings(&cut, z0, z1, width, 1, true, true, &cap)
                }
            } else if top || bot {
                rim_rings(&pts, z0, z1, width, segs, top, bot, &[])
            } else {
                None
            };
            if let Some(mut o) = r {
                if selector == "all" {
                    o.weld(width * 1e-9);
                }
                return Ok(o.to_geometry());
            }
        }
    }
    if !es.is_empty() && (top || bot) && selector != "all" {
        if let Some(o) = holed_rims(&poly, width, segs, top, bot) {
            return Ok(o);
        }
    }

    // The general path: one cutter per chained edge run, then batched booleans
    // checked against the input's shells and genus.
    let tris = poly.tri_positions();
    let n = es.len();
    // A concave edge has solid just beside it on face 1's outside; like Sculta,
    // it is filled in rather than cut.
    let mut fills: Vec<bool> = Vec::with_capacity(n);
    let hollow: Vec<SharpEdge> = all_sharp
        .iter()
        .copied()
        .filter(|e| selected(e, "concave", lo, hi, tol))
        .collect();
    for (e, &(w1, w2)) in es.iter().zip(&ws) {
        let probe = (e.pa + e.pb) * 0.5 + (e.n1 - e.n2) * (w1.min(w2) * 0.01);
        fills.push(inside(probe, &tris));
    }
    // Where a cut edge runs on along a flat face into one other cut edge,
    // turning less than 45 degrees toward the side being cut, the run is cut
    // by one cutter swept along it, mitred at its joints. link[2k + end] is the
    // other edge's end there.
    let mut link: Vec<usize> = vec![usize::MAX; n * 2];
    for a in 0..n * 2 {
        let mut b = (a | 1) + 1;
        while b < n * 2 {
            if (end_of(&es, a) - end_of(&es, b)).length() <= tol {
                link[a] = if link[a] == usize::MAX { b } else { usize::MAX - 1 };
                link[b] = if link[b] == usize::MAX { a } else { usize::MAX - 1 };
            }
            b += 1;
        }
    }
    for a in 0..n * 2 {
        let b = link[a];
        if b < n * 2
            && !(link[b] == a && !fills[a / 2] && !fills[b / 2] && bends_in(&es, a, b) && bends_in(&es, b, a))
        {
            link[a] = usize::MAX;
        }
    }
    // Chains of linked edges, from an end without a link or around a loop, as
    // codes 2k + forward: edge k run from pa to pb or back.
    let mut cutters: Vec<Cutter> = Vec::new();
    let mut done: Vec<bool> = vec![false; n];
    for s in 0..n {
        if done[s] {
            continue;
        }
        // Back to the chain's first edge; at = the end it is entered by.
        let mut at = s * 2;
        let mut closed = false;
        while link[at] < n * 2 && !closed {
            at = link[at] ^ 1;
            closed = at / 2 == s;
        }
        let mut ch: Vec<usize> = Vec::new();
        while at < n * 2 && !done[at / 2] {
            ch.push(at ^ 1);
            done[at / 2] = true;
            at = link[at ^ 1];
        }
        if ch.is_empty() {
            continue;
        }
        let (pa, pb) = (es[s].pa, es[s].pb);
        let (w1, w2) = ws[s];
        let fill = fills[s];
        // A cut runs on past each free end of its chain so the cuts at a corner
        // overlap, but not where the edge runs into more solid there.
        let runs = |end: usize| {
            let (n1, n2) = (es[end / 2].n1, es[end / 2].n2);
            let p = end_of(&es, end);
            let d = norm(p - end_of(&es, end ^ 1));
            let w = ws[end / 2].0.min(ws[end / 2].1);
            closed
                || fill
                || !(hollow
                    .iter()
                    .any(|h| (h.pa - p).length() <= tol || (h.pb - p).length() <= tol)
                    && inside(p + d * (w * 0.5) - (n1 + n2) * (w * 0.01), &tris))
        };
        let run = (runs(ch[0] ^ 1), runs(ch[ch.len() - 1]));
        if let Some(c) = chain_cutter(&es, &ws, &ch, closed, segs, fill, run) {
            // With a ball holding the cutter, not its box: which cutters share a
            // batch must not change when the part is turned.
            let (mut o, mut r) = (
                (pa + pb) * 0.5,
                (pb - pa).length() * 0.5 + w1.max(w2) * 3.0,
            );
            if ch.len() > 1 {
                o = DVec3::ZERO;
                for p in &c.verts {
                    o += *p / c.verts.len() as f64;
                }
                r = tol;
                for p in &c.verts {
                    r = r.max((*p - o).length() + tol);
                }
            }
            cutters.push(Cutter { mesh: c, fill, center: o, radius: r });
        }
    }
    if cutters.is_empty() {
        return Ok(mesh.clone());
    }

    // Cutters whose balls are apart go into one mesh and one boolean: fills
    // first, then cuts. A batch that would open a closed solid, split off a
    // loose sliver, or open or close a tunnel is split in two and retried,
    // down to single cutters, which are left out.
    let mut out = mesh.clone();
    let r0 = out.stats();
    let mut work: Vec<Vec<usize>> = Vec::new();
    for pass in [false, true] {
        let first = work.len();
        for i in (0..cutters.len()).rev() {
            if cutters[i].fill == pass {
                let (c, r) = (cutters[i].center, cutters[i].radius);
                match work.iter_mut().skip(first).find(|b| {
                    !b.iter()
                        .any(|&j| near(c, cutters[j].center, r + cutters[j].radius + tol))
                }) {
                    Some(b) => b.push(i),
                    None => work.push(vec![i]),
                }
            }
        }
    }
    while let Some(b) = work.pop() {
        let mut c = Polyhedron::new();
        for &j in &b {
            c.append(&cutters[j].mesh);
        }
        let op = if cutters[b[0]].fill { BoolOp::Union } else { BoolOp::Cut };
        let next = boolean::boolean(&out, &c.to_geometry(), op);
        let keep = match &next {
            Err(_) => false,
            Ok(next) => {
                if !r0.watertight() {
                    true
                } else {
                    let r1 = next.stats();
                    r1.watertight() && r1.shells == r0.shells && r1.genus == r0.genus
                }
            }
        };
        match (keep, next) {
            (true, Ok(next)) => out = next,
            _ => {
                if b.len() > 1 {
                    let h = b.len() / 2;
                    work.push(b[h..].to_vec());
                    work.push(b[..h].to_vec());
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{self, Stats};
    use glam::Mat4;

    fn boxy(w: f64, d: f64, h: f64) -> Geometry {
        geom::box_mesh(w, d, h, None)
    }

    fn watertight(g: &Geometry) -> Stats {
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        s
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
    fn non_convex_z_prism_rebuilds_its_outline() {
        // A concave L prism: the z-prism path rebuilds it with rounded verticals.
        let l = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)];
        let solid = geom::prism_mesh(&l, 0.0, 0.5);
        let before = solid.stats();
        let out = bevel(&solid, "vertical", 0.1, 2).expect("bevel");
        let s = watertight(&out);
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        assert!(s.volume < before.volume, "{} vs {}", s.volume, before.volume);
        assert!((s.bbox_min.z - 0.0).abs() < 1e-6 && (s.bbox_max.z - 0.5).abs() < 1e-6, "{s:?}");

        // A rim of the same prism.
        let out = bevel(&solid, "top_rim", 0.1, 1).expect("bevel");
        let s = watertight(&out);
        assert_eq!(s.genus, Some(0));
        assert!(s.volume < before.volume);
        // The bottom is untouched, the top is inset.
        assert!((s.bbox_min.z - 0.0).abs() < 1e-6);
        assert!((s.bbox_max.z - 0.5).abs() < 1e-6);
    }

    #[test]
    fn prism_with_a_hole_bevels_its_rims() {
        // A block with a drilled hole: the holed-rim path rebuilds the rim and
        // cuts the hole back through.
        let block = geom::box_mesh(1.0, 1.0, 0.5, Some(0.0));
        let drill = geom::cylinder_mesh(0.2, 1.0, 24, Some(-0.25));
        let holed = crate::boolean::boolean(&block, &drill, crate::boolean::BoolOp::Cut).unwrap();
        let before = holed.stats();
        assert_eq!(before.genus, Some(1));
        let out = bevel(&holed, "top_rim", 0.05, 1).expect("bevel");
        let s = watertight(&out);
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(1), "the hole must stay a through-hole");
        assert!(s.volume < before.volume);
    }

    #[test]
    fn non_convex_solid_uses_the_boolean_cutter_path() {
        // A torus has no sharp edges at high resolution but does at 8x4.
        let torus = geom::torus_mesh(1.0, 0.25, 8, 4);
        let before = torus.stats();
        let out = bevel(&torus, "all", 0.05, 1).expect("bevel");
        let s = watertight(&out);
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(1), "the bevel must keep the through-hole");
        // Cutting convex edges removes material, filling concave ones adds it:
        // both stay within a small band around the original volume.
        assert!((s.volume - before.volume).abs() / before.volume < 0.02, "{} vs {}", s.volume, before.volume);

        let convex = watertight(&bevel(&torus, "convex", 0.05, 1).expect("bevel"));
        assert!(convex.volume < before.volume, "{} vs {}", convex.volume, before.volume);
        assert_eq!(convex.genus, Some(1));
        let concave = watertight(&bevel(&torus, "concave", 0.05, 1).expect("bevel"));
        assert!(concave.volume > before.volume, "{} vs {}", concave.volume, before.volume);
        assert_eq!(concave.genus, Some(1));
    }

    #[test]
    fn a_slot_in_a_block_bevels_with_chained_runs() {
        // A slot cut into the top of a block leaves collinear runs of edges
        // around it: the general path chains them into single cutters.
        let block = geom::box_mesh(1.0, 1.0, 0.5, Some(0.0));
        let slot = geom::box_mesh(0.4, 0.2, 0.3, None);
        let slotted =
            crate::boolean::boolean(&block, &slot, crate::boolean::BoolOp::Cut).unwrap();
        let before = slotted.stats();
        assert!(before.watertight(), "{before:?}");
        let out = bevel(&slotted, "all", 0.02, 1).expect("bevel");
        let s = watertight(&out);
        assert_eq!(s.shells, before.shells);
        assert_eq!(s.genus, before.genus);
        assert!(s.volume < before.volume);
    }

    #[test]
    fn concave_edges_are_filled() {
        // Two boxes unioned into a cross: the four inner vertical edges are
        // concave, so beveling them adds material instead of removing it.
        let a = boxy(1.0, 1.0, 1.0);
        let mut b = boxy(1.0, 1.0, 1.0);
        b.transform(Mat4::from_translation(Vec3::new(0.5, 0.5, 0.0)));
        let cross = crate::boolean::boolean(&a, &b, crate::boolean::BoolOp::Union).unwrap();
        let before = cross.stats();
        assert!(before.watertight(), "{before:?}");
        let out = bevel(&cross, "concave", 0.1, 1).expect("bevel");
        let s = watertight(&out);
        assert_eq!(s.shells, before.shells);
        assert_eq!(s.genus, before.genus);
        assert!(s.volume > before.volume, "a concave fill adds material: {} vs {}", s.volume, before.volume);
    }

    #[test]
    fn refuses_an_open_mesh() {
        // A revolve with an open profile is a sheet: bevel needs a closed solid.
        let open = geom::revolve_mesh(&[(0.5, 0.0), (1.0, 0.0), (1.0, 1.0)], 16);
        let error = bevel(&open, "all", 0.05, 1).expect_err("open mesh");
        assert!(error.contains("watertight"), "{error}");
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
