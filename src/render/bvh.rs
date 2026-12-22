//! A bounding volume hierarchy over the scene's triangles.
//!
//! Built with binned SAH (12 bins per axis), traversed front-to-back with an
//! explicit stack. Rays are two-sided: a hit on a back face is still a hit,
//! flagged so shading can flip the normal.

use glam::{Vec2, Vec3, Vec3A};

/// One triangle with interpolated vertex normals and the material it shades
/// with (an index into the renderer's material table). The vectors are `Vec3A`
/// (SSE-backed): every operation stays per-lane, so the results are the same
/// floats as with `Vec3`, just computed four lanes at a time.
#[derive(Clone, Copy, Debug)]
pub struct Triangle {
    pub v: [Vec3A; 3],
    pub n: [Vec3A; 3],
    /// Texture coordinates per corner (from the geometry's UV channel).
    pub uv: [Vec2; 3],
    pub material: u32,
    /// Index into the renderer's rounded-edge records (3 normals per triangle
    /// edge), or `u32::MAX` when the part has no rounding.
    pub edge: u32,
    /// The edges out of `v[0]`, kept so a ray test does not recompute them.
    edge1: Vec3A,
    edge2: Vec3A,
    /// The unnormalised face normal `edge1 x edge2`.
    face: Vec3A,
    /// The same normal, normalized once at build time.
    face_n: Vec3A,
}

impl Triangle {
    pub fn new(v: [Vec3; 3], n: [Vec3; 3], uv: [Vec2; 3], material: u32) -> Self {
        let v = v.map(Vec3A::from);
        let n = n.map(Vec3A::from);
        let edge1 = v[1] - v[0];
        let edge2 = v[2] - v[0];
        let face = edge1.cross(edge2);
        Self { v, n, uv, material, edge: u32::MAX, edge1, edge2, face, face_n: face.normalize_or_zero() }
    }

    /// Twice the triangle's area (the length of the unnormalised face normal).
    pub fn double_area(&self) -> f32 {
        self.face.length()
    }

    /// The geometric face normal (normalized).
    pub fn face_normal(&self) -> Vec3 {
        Vec3::from(self.face_n)
    }

    /// The length of the edge opposite each corner: corner 0 (v0) faces
    /// v1-v2, corner 1 faces v2-v0 and corner 2 faces v0-v1.
    pub fn opposite_edges(&self) -> [f32; 3] {
        [
            (self.v[2] - self.v[1]).length(),
            (self.v[2] - self.v[0]).length(),
            (self.v[1] - self.v[0]).length(),
        ]
    }

    pub fn centroid(&self) -> Vec3 {
        Vec3::from((self.v[0] + self.v[1] + self.v[2]) / 3.0)
    }

    pub fn bounds(&self) -> (Vec3, Vec3) {
        (
            Vec3::from(self.v[0].min(self.v[1]).min(self.v[2])),
            Vec3::from(self.v[0].max(self.v[1]).max(self.v[2])),
        )
    }

    /// Möller-Trumbore, two-sided. Returns (t, u, v, front) with u/v the
    /// barycentric weights of `v[1]`/`v[2]`.
    #[inline]
    pub fn intersect(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_min: f32,
        t_max: f32,
    ) -> Option<(f32, f32, f32, bool)> {
        self.intersect_a(Vec3A::from(origin), Vec3A::from(dir), t_min, t_max)
    }

    #[inline]
    fn intersect_a(
        &self,
        origin: Vec3A,
        dir: Vec3A,
        t_min: f32,
        t_max: f32,
    ) -> Option<(f32, f32, f32, bool)> {
        let pvec = dir.cross(self.edge2);
        let det = self.edge1.dot(pvec);
        if det.abs() < 1e-12 {
            return None;
        }
        let inv_det = 1.0 / det;
        let tvec = origin - self.v[0];
        let u = tvec.dot(pvec) * inv_det;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let qvec = tvec.cross(self.edge1);
        let v = dir.dot(qvec) * inv_det;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = self.edge2.dot(qvec) * inv_det;
        if t < t_min || t > t_max {
            return None;
        }
        Some((t, u, v, det > 0.0))
    }
}

/// A ray hit: the distance, the triangle, barycentrics and the facing.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub t: f32,
    pub triangle: u32,
    pub u: f32,
    pub v: f32,
    pub front: bool,
}

impl Hit {
    /// The shading normal: the triangle's interpolated normal, flipped when
    /// the ray hit the back face, then oriented against the ray.
    pub fn normal(&self, triangle: &Triangle, dir: Vec3) -> Vec3 {
        let w = 1.0 - self.u - self.v;
        let mut n = triangle.n[0] * w + triangle.n[1] * self.u + triangle.n[2] * self.v;
        if !self.front {
            n = -n;
        }
        if n.length_squared() < 1e-12 {
            n = triangle.face;
        }
        let n = Vec3::from(n.normalize_or_zero());
        if n.dot(dir) > 0.0 { -n } else { n }
    }

    /// The geometric normal, oriented against the ray.
    pub fn geometric_normal(&self, triangle: &Triangle) -> Vec3 {
        let ng = Vec3::from(triangle.face_n);
        if self.front { ng } else { -ng }
    }

    /// The interpolated texture coordinate at the hit.
    pub fn uv(&self, triangle: &Triangle) -> Vec2 {
        let w = 1.0 - self.u - self.v;
        triangle.uv[0] * w + triangle.uv[1] * self.u + triangle.uv[2] * self.v
    }
}

#[derive(Clone, Copy, Debug)]
struct Node {
    min: Vec3A,
    max: Vec3A,
    /// Internal: the two children. Leaf: `left` is the first slot in `order`.
    left: u32,
    right: u32,
    /// Triangles in a leaf; 0 for an internal node.
    count: u32,
}

/// The hierarchy over a fixed triangle list. `intersect`/`occluded` take a
/// triangle slot as the stable id.
pub struct Bvh {
    triangles: Vec<Triangle>,
    /// Triangle slots in leaf order.
    order: Vec<u32>,
    nodes: Vec<Node>,
}

/// Leaves hold at most this many triangles.
const MAX_LEAF: usize = 4;
/// SAH bins per axis.
const BINS: usize = 12;
/// The deepest the tree may go: past it a node becomes a leaf. It bounds the
/// traversal stack (one entry per level at most) even on pathological input.
const MAX_DEPTH: usize = 48;

impl Bvh {
    pub fn new(triangles: Vec<Triangle>) -> Self {
        let centroids: Vec<Vec3> = triangles.iter().map(Triangle::centroid).collect();
        let mut order: Vec<u32> = (0..triangles.len() as u32).collect();
        let mut nodes = Vec::new();
        if !triangles.is_empty() {
            let end = order.len();
            build_node(&triangles, &centroids, &mut order, &mut nodes, 0, end, 0);
        }
        Self { triangles, order, nodes }
    }

    pub fn triangles(&self) -> &[Triangle] {
        &self.triangles
    }

    pub fn is_empty(&self) -> bool {
        self.triangles.is_empty()
    }

    /// The nearest hit along the ray in `(t_min, t_max)`, if any.
    #[inline]
    pub fn intersect(&self, origin: Vec3, dir: Vec3, t_max: f32) -> Option<Hit> {
        if self.nodes.is_empty() {
            return None;
        }
        let origin = Vec3A::from(origin);
        let dir = Vec3A::from(dir);
        let inv = dir.recip();
        let mut best: Option<Hit> = None;
        let mut closest = t_max;
        let mut stack = [StackEntry { node: 0, t: 0.0 }; STACK];
        let mut depth = 1;
        match slab(&self.nodes[0], origin, inv, closest) {
            Some(t) => stack[0] = StackEntry { node: 0, t },
            None => return None,
        }
        while depth > 0 {
            depth -= 1;
            let entry = stack[depth];
            if entry.t > closest {
                continue;
            }
            let node = &self.nodes[entry.node as usize];
            if node.count > 0 {
                let start = node.left as usize;
                for &slot in &self.order[start..start + node.count as usize] {
                    let triangle = &self.triangles[slot as usize];
                    if let Some((t, u, v, front)) = triangle.intersect_a(origin, dir, 1e-4, closest)
                    {
                        closest = t;
                        best = Some(Hit { t, triangle: slot, u, v, front });
                    }
                }
            } else {
                // Test both children once, then descend into the nearer
                // child first so a hit tightens `closest` before the other
                // box is visited.
                let left = slab(&self.nodes[node.left as usize], origin, inv, closest);
                let right = slab(&self.nodes[node.right as usize], origin, inv, closest);
                match (left, right) {
                    (Some(tl), Some(tr)) => {
                        if tl <= tr {
                            stack[depth] = StackEntry { node: node.right, t: tr };
                            stack[depth + 1] = StackEntry { node: node.left, t: tl };
                        } else {
                            stack[depth] = StackEntry { node: node.left, t: tl };
                            stack[depth + 1] = StackEntry { node: node.right, t: tr };
                        }
                        depth += 2;
                    }
                    (Some(tl), None) => {
                        stack[depth] = StackEntry { node: node.left, t: tl };
                        depth += 1;
                    }
                    (None, Some(tr)) => {
                        stack[depth] = StackEntry { node: node.right, t: tr };
                        depth += 1;
                    }
                    (None, None) => {}
                }
            }
        }
        best
    }

    /// Whether anything blocks the ray before `t_max` (shadow rays).
    #[inline]
    pub fn occluded(&self, origin: Vec3, dir: Vec3, t_max: f32) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let origin = Vec3A::from(origin);
        let dir = Vec3A::from(dir);
        let inv = dir.recip();
        let mut stack = [StackEntry { node: 0, t: 0.0 }; STACK];
        let mut depth = 1;
        match slab(&self.nodes[0], origin, inv, t_max) {
            Some(t) => stack[0] = StackEntry { node: 0, t },
            None => return false,
        }
        while depth > 0 {
            depth -= 1;
            let entry = stack[depth];
            let node = &self.nodes[entry.node as usize];
            if node.count > 0 {
                let start = node.left as usize;
                for &slot in &self.order[start..start + node.count as usize] {
                    if self.triangles[slot as usize]
                        .intersect_a(origin, dir, 1e-4, t_max)
                        .is_some()
                    {
                        return true;
                    }
                }
            } else {
                let left = slab(&self.nodes[node.left as usize], origin, inv, t_max);
                let right = slab(&self.nodes[node.right as usize], origin, inv, t_max);
                match (left, right) {
                    (Some(tl), Some(tr)) => {
                        if tl <= tr {
                            stack[depth] = StackEntry { node: node.right, t: tr };
                            stack[depth + 1] = StackEntry { node: node.left, t: tl };
                        } else {
                            stack[depth] = StackEntry { node: node.left, t: tl };
                            stack[depth + 1] = StackEntry { node: node.right, t: tr };
                        }
                        depth += 2;
                    }
                    (Some(tl), None) => {
                        stack[depth] = StackEntry { node: node.left, t: tl };
                        depth += 1;
                    }
                    (None, Some(tr)) => {
                        stack[depth] = StackEntry { node: node.right, t: tr };
                        depth += 1;
                    }
                    (None, None) => {}
                }
            }
        }
        false
    }

    /// The transmittance along the ray up to `t_max`: every triangle it crosses
    /// multiplies in `through` (a blended or transmissive surface passes part
    /// of a shadow ray), and the walk stops once a surface returns zero
    /// (opaque) or the product is negligible. The product commutes, so the
    /// traversal order does not matter.
    #[inline]
    pub fn transmit(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_max: f32,
        mut through: impl FnMut(&Triangle) -> Vec3,
    ) -> Vec3 {
        if self.nodes.is_empty() {
            return Vec3::ONE;
        }
        let origin = Vec3A::from(origin);
        let dir = Vec3A::from(dir);
        let inv = dir.recip();
        let mut transmittance = Vec3::ONE;
        let mut stack = [StackEntry { node: 0, t: 0.0 }; STACK];
        let mut depth = 1;
        match slab(&self.nodes[0], origin, inv, t_max) {
            Some(t) => stack[0] = StackEntry { node: 0, t },
            None => return transmittance,
        }
        while depth > 0 {
            depth -= 1;
            let entry = stack[depth];
            let node = &self.nodes[entry.node as usize];
            if node.count > 0 {
                let start = node.left as usize;
                for &slot in &self.order[start..start + node.count as usize] {
                    let triangle = &self.triangles[slot as usize];
                    if triangle.intersect_a(origin, dir, 1e-4, t_max).is_some() {
                        transmittance *= through(triangle);
                        if transmittance.max_element() < 1e-3 {
                            return transmittance;
                        }
                    }
                }
            } else {
                let left = slab(&self.nodes[node.left as usize], origin, inv, t_max);
                let right = slab(&self.nodes[node.right as usize], origin, inv, t_max);
                match (left, right) {
                    (Some(tl), Some(tr)) => {
                        if tl <= tr {
                            stack[depth] = StackEntry { node: node.right, t: tr };
                            stack[depth + 1] = StackEntry { node: node.left, t: tl };
                        } else {
                            stack[depth] = StackEntry { node: node.left, t: tl };
                            stack[depth + 1] = StackEntry { node: node.right, t: tr };
                        }
                        depth += 2;
                    }
                    (Some(tl), None) => {
                        stack[depth] = StackEntry { node: node.left, t: tl };
                        depth += 1;
                    }
                    (None, Some(tr)) => {
                        stack[depth] = StackEntry { node: node.right, t: tr };
                        depth += 1;
                    }
                    (None, None) => {}
                }
            }
        }
        transmittance
    }
}

/// One traversal stack entry: the node and the near distance its slab test
/// gave when it was pushed, so popping never repeats the test.
#[derive(Clone, Copy)]
struct StackEntry {
    node: u32,
    t: f32,
}

/// The deepest the traversal stack can get: two entries per tree level.
const STACK: usize = 2 * MAX_DEPTH + 4;

/// Ray/box slab test, returning the near distance when the box is hit in
/// `(0, t_max)`.
#[inline]
fn slab(node: &Node, origin: Vec3A, inv: Vec3A, t_max: f32) -> Option<f32> {
    let t0 = (node.min - origin) * inv;
    let t1 = (node.max - origin) * inv;
    let near = t0.min(t1).max_element().max(0.0);
    let far = t0.max(t1).min_element().min(t_max);
    if near <= far { Some(near) } else { None }
}

fn build_node(
    triangles: &[Triangle],
    centroids: &[Vec3],
    order: &mut [u32],
    nodes: &mut Vec<Node>,
    start: usize,
    end: usize,
    depth: usize,
) -> u32 {
    let count = end - start;
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for &slot in &order[start..end] {
        let (lo, hi) = triangles[slot as usize].bounds();
        min = min.min(lo);
        max = max.max(hi);
    }
    let index = nodes.len() as u32;
    nodes.push(Node {
        min: Vec3A::from(min),
        max: Vec3A::from(max),
        left: start as u32,
        right: 0,
        count: count as u32,
    });
    if count <= MAX_LEAF || depth >= MAX_DEPTH {
        return index;
    }

    // Centroid bounds per axis for the SAH bins.
    let mut cmin = Vec3::splat(f32::INFINITY);
    let mut cmax = Vec3::splat(f32::NEG_INFINITY);
    for &slot in &order[start..end] {
        let c = centroids[slot as usize];
        cmin = cmin.min(c);
        cmax = cmax.max(c);
    }

    let mut best_cost = f32::INFINITY;
    let mut best_axis = 0usize;
    let mut best_left = 0usize;
    for axis in 0..3 {
        let extent = cmax[axis] - cmin[axis];
        if extent <= 1e-9 {
            continue;
        }
        let mut counts = [0usize; BINS];
        let mut lo = [Vec3::splat(f32::INFINITY); BINS];
        let mut hi = [Vec3::splat(f32::NEG_INFINITY); BINS];
        for &slot in &order[start..end] {
            let c = centroids[slot as usize];
            let bin = (((c[axis] - cmin[axis]) / extent) * BINS as f32) as usize;
            let bin = bin.min(BINS - 1);
            counts[bin] += 1;
            let (bmin, bmax) = triangles[slot as usize].bounds();
            lo[bin] = lo[bin].min(bmin);
            hi[bin] = hi[bin].max(bmax);
        }
        // Sweep the bins from each side, keeping the bounds so far.
        let mut left_area = [0.0f32; BINS];
        let mut left_count = [0usize; BINS];
        let mut acc_min = Vec3::splat(f32::INFINITY);
        let mut acc_max = Vec3::splat(f32::NEG_INFINITY);
        let mut total = 0usize;
        for bin in 0..BINS {
            acc_min = acc_min.min(lo[bin]);
            acc_max = acc_max.max(hi[bin]);
            total += counts[bin];
            left_count[bin] = total;
            left_area[bin] = area(acc_min, acc_max);
        }
        let mut right_area = [0.0f32; BINS];
        let mut right_count = [0usize; BINS];
        let mut acc_min = Vec3::splat(f32::INFINITY);
        let mut acc_max = Vec3::splat(f32::NEG_INFINITY);
        let mut total = 0usize;
        for bin in (0..BINS).rev() {
            acc_min = acc_min.min(lo[bin]);
            acc_max = acc_max.max(hi[bin]);
            total += counts[bin];
            right_count[bin] = total;
            right_area[bin] = area(acc_min, acc_max);
        }
        for split in 0..BINS - 1 {
            let (lc, rc) = (left_count[split], right_count[split + 1]);
            if lc == 0 || rc == 0 {
                continue;
            }
            let cost = left_area[split] * lc as f32 + right_area[split + 1] * rc as f32;
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_left = lc;
            }
        }
    }

    if best_left == 0 || best_left == count {
        return index;
    }

    // Partition the slots: bins at or left of the split come first.
    let extent = cmax[best_axis] - cmin[best_axis];
    order[start..end].sort_unstable_by_key(|&slot| {
        let c = centroids[slot as usize][best_axis];
        let bin = (((c - cmin[best_axis]) / extent) * BINS as f32) as usize;
        (bin.min(BINS - 1), slot)
    });
    let mid = start + best_left;
    let left = build_node(triangles, centroids, order, nodes, start, mid, depth + 1);
    let right = build_node(triangles, centroids, order, nodes, mid, end, depth + 1);
    nodes[index as usize].left = left;
    nodes[index as usize].right = right;
    nodes[index as usize].count = 0;
    index
}

fn area(min: Vec3, max: Vec3) -> f32 {
    let d = (max - min).max(Vec3::ZERO);
    2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad() -> Vec<Triangle> {
        let a = Vec3::new(-1.0, -1.0, 0.0);
        let b = Vec3::new(1.0, -1.0, 0.0);
        let c = Vec3::new(1.0, 1.0, 0.0);
        let d = Vec3::new(-1.0, 1.0, 0.0);
        vec![
            Triangle::new([a, b, c], [Vec3::Z; 3], [Vec2::ZERO; 3], 0),
            Triangle::new([a, c, d], [Vec3::Z; 3], [Vec2::ZERO; 3], 1),
        ]
    }

    #[test]
    fn ray_hits_and_misses() {
        let bvh = Bvh::new(quad());
        let hit = bvh.intersect(Vec3::new(0.0, 0.0, 2.0), -Vec3::Z, f32::INFINITY);
        let hit = hit.expect("a ray down the middle hits");
        assert!((hit.t - 2.0).abs() < 1e-5, "{hit:?}");
        assert!(hit.front);

        // Outside the quad.
        assert!(bvh.intersect(Vec3::new(3.0, 0.0, 2.0), -Vec3::Z, f32::INFINITY).is_none());
        // Parallel to it.
        assert!(bvh.intersect(Vec3::new(0.0, 0.0, 2.0), Vec3::X, f32::INFINITY).is_none());
        // Pointing away.
        assert!(bvh.intersect(Vec3::new(0.0, 0.0, 2.0), Vec3::Z, f32::INFINITY).is_none());
        // Behind the origin.
        assert!(bvh.intersect(Vec3::new(0.0, 0.0, 2.0), -Vec3::Z, 1.0).is_none());
    }

    #[test]
    fn nearest_triangle_wins() {
        let mut triangles = quad();
        let mut far = triangles[0];
        far.v = far.v.map(|v| v - Vec3A::from(Vec3::Z * 5.0));
        triangles.push(far);
        let bvh = Bvh::new(triangles);
        let hit = bvh.intersect(Vec3::new(0.0, 0.0, 2.0), -Vec3::Z, f32::INFINITY).unwrap();
        assert!((hit.t - 2.0).abs() < 1e-5, "{hit:?}");
    }

    #[test]
    fn occluded_stops_at_any_hit() {
        let bvh = Bvh::new(quad());
        assert!(bvh.occluded(Vec3::new(0.0, 0.0, 2.0), -Vec3::Z, f32::INFINITY));
        assert!(!bvh.occluded(Vec3::new(0.0, 0.0, 2.0), -Vec3::Z, 1.0));
        assert!(!bvh.occluded(Vec3::new(3.0, 0.0, 2.0), -Vec3::Z, f32::INFINITY));
    }

    #[test]
    fn transmit_multiplies_every_surface_crossed() {
        // Two triangles in the ray's way, each passing half: the product is a
        // quarter (the order of the traversal does not matter).
        let bvh = Bvh::new(quad());
        let origin = Vec3::new(0.0, 0.0, 2.0);
        let half = bvh.transmit(origin, -Vec3::Z, f32::INFINITY, |_| Vec3::splat(0.5));
        assert_eq!(half, Vec3::splat(0.25));
        // An opaque surface ends the walk at zero.
        let blocked = bvh.transmit(origin, -Vec3::Z, f32::INFINITY, |triangle| {
            if triangle.material == 0 { Vec3::splat(0.5) } else { Vec3::ZERO }
        });
        assert_eq!(blocked, Vec3::ZERO);
        // A ray that misses passes everything.
        let miss = bvh.transmit(Vec3::new(3.0, 0.0, 2.0), -Vec3::Z, f32::INFINITY, |_| Vec3::ZERO);
        assert_eq!(miss, Vec3::ONE);
        // Out of range is not crossed.
        let short = bvh.transmit(origin, -Vec3::Z, 1.0, |_| Vec3::ZERO);
        assert_eq!(short, Vec3::ONE);
    }

    #[test]
    fn back_faces_are_hits_too() {
        let bvh = Bvh::new(quad());
        let hit = bvh.intersect(Vec3::new(0.0, 0.0, -2.0), Vec3::Z, f32::INFINITY).unwrap();
        assert!(!hit.front, "seen from below it is a back face");
    }

    #[test]
    fn a_hit_interpolates_uvs() {
        let tri = Triangle::new(
            [Vec3::ZERO, Vec3::X, Vec3::Y],
            [Vec3::Z; 3],
            [Vec2::ZERO, Vec2::X, Vec2::Y],
            0,
        );
        let bvh = Bvh::new(vec![tri]);
        // Through the centroid: barycentrics (1/3, 1/3) on the two edge corners.
        let hit = bvh.intersect(Vec3::new(1.0 / 3.0, 1.0 / 3.0, 1.0), -Vec3::Z, f32::INFINITY).unwrap();
        let uv = hit.uv(&bvh.triangles()[hit.triangle as usize]);
        assert!((uv - Vec2::new(1.0 / 3.0, 1.0 / 3.0)).length() < 1e-5, "{uv:?}");
    }

    /// A deterministic pseudo-random stream for the property test.
    fn next(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 33) as f32) / (u32::MAX >> 1) as f32
    }

    #[test]
    fn matches_brute_force() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut triangles = Vec::new();
        for _ in 0..200 {
            let mut vertex = || Vec3::new(next(&mut state) * 4.0 - 2.0, next(&mut state) * 4.0 - 2.0, next(&mut state) * 4.0 - 2.0);
            let v = [vertex(), vertex(), vertex()];
            triangles.push(Triangle::new(v, [Vec3::Z; 3], [Vec2::ZERO; 3], 0));
        }
        let bvh = Bvh::new(triangles.clone());
        for _ in 0..500 {
            let origin = Vec3::new(next(&mut state) * 8.0 - 4.0, next(&mut state) * 8.0 - 4.0, next(&mut state) * 8.0 - 4.0);
            let dir = Vec3::new(next(&mut state) - 0.5, next(&mut state) - 0.5, next(&mut state) - 0.5).normalize_or_zero();
            if dir == Vec3::ZERO {
                continue;
            }
            let mut brute: Option<(f32, u32)> = None;
            for (slot, triangle) in triangles.iter().enumerate() {
                if let Some((t, _, _, _)) = triangle.intersect(origin, dir, 1e-4, f32::INFINITY)
                    && brute.is_none_or(|(bt, _)| t < bt)
                {
                    brute = Some((t, slot as u32));
                }
            }
            let hit = bvh.intersect(origin, dir, f32::INFINITY);
            match (brute, hit) {
                (None, None) => {}
                (Some((t, slot)), Some(hit)) => {
                    assert!((hit.t - t).abs() < 1e-4, "t {} vs {t}", hit.t);
                    assert_eq!(hit.triangle, slot);
                }
                (brute, hit) => panic!("brute {brute:?} vs bvh {hit:?}"),
            }
        }
    }
}
