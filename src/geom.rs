//! Triangle geometry: a small mesh type, the base primitives, transforms and
//! the checks Bob-style reporting needs (watertightness, shells, volume, bbox).

use std::collections::HashMap;

use glam::{Mat3, Mat4, Vec3};

/// A triangle mesh with per-vertex normals, indexed by `u32`.
#[derive(Clone, Debug, Default)]
pub struct Geometry {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub indices: Vec<u32>,
}

impl Geometry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    fn push_vertex(&mut self, position: Vec3, normal: Vec3) -> u32 {
        let index = self.positions.len() as u32;
        self.positions.push(position);
        self.normals.push(normal);
        index
    }

    fn push_triangle(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend_from_slice(&[a, b, c]);
    }

    /// Concatenate `other` onto this mesh (no vertex welding, no boolean).
    pub fn append(&mut self, other: &Geometry) {
        let base = self.positions.len() as u32;
        self.positions.extend_from_slice(&other.positions);
        self.normals.extend_from_slice(&other.normals);
        self.indices.extend(other.indices.iter().map(|index| index + base));
    }

    /// Apply a 4x4 transform to positions and the inverse-transpose to normals.
    /// A mirroring transform also flips the winding so faces stay outward.
    pub fn transform(&mut self, matrix: Mat4) {
        let linear = Mat3::from_mat4(matrix);
        let normal_matrix = linear.inverse().transpose();
        for position in &mut self.positions {
            *position = matrix.transform_point3(*position);
        }
        for normal in &mut self.normals {
            *normal = (normal_matrix * *normal).normalize_or_zero();
        }
        if linear.determinant() < 0.0 {
            for triangle in self.indices.chunks_exact_mut(3) {
                triangle.swap(1, 2);
            }
        }
    }

    /// Rotate so the mesh's Z axis becomes `axis` (0 = x, 1 = y, 2 = z),
    /// exactly as Bob's `orient_axis`: +Z turns into +X or +Y.
    pub fn orient_axis(&mut self, axis: usize) {
        match axis {
            0 => self.transform(Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2)),
            1 => self.transform(Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
            _ => {}
        }
    }

    /// Average the normals that meet at each position, but only across
    /// corners whose normals are within `angle_deg` of each other, so hard
    /// edges keep their crease. `angle_deg <= 0` makes everything flat.
    pub fn smooth_normals(&mut self, angle_deg: f64) {
        if angle_deg <= 0.0 {
            self.flat_normals();
            return;
        }
        let limit = (angle_deg as f32).to_radians().cos();
        let mut groups: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
        for &index in &self.indices {
            let key = position_key(self.positions[index as usize]);
            groups.entry(key).or_default().push(index);
        }
        for corners in groups.values() {
            let mut unique: Vec<u32> = Vec::new();
            for &index in corners {
                if !unique.contains(&index) {
                    unique.push(index);
                }
            }
            let mut sums: Vec<Vec3> = Vec::new();
            let mut assignment: Vec<usize> = Vec::with_capacity(unique.len());
            for &index in &unique {
                let normal = self.normals[index as usize];
                let found = sums.iter().position(|sum| sum.normalize_or_zero().dot(normal) >= limit);
                let cluster = match found {
                    Some(cluster) => cluster,
                    None => {
                        sums.push(Vec3::ZERO);
                        sums.len() - 1
                    }
                };
                sums[cluster] += normal;
                assignment.push(cluster);
            }
            let averages: Vec<Vec3> = sums.iter().map(|sum| sum.normalize_or_zero()).collect();
            for (slot, &index) in unique.iter().enumerate() {
                self.normals[index as usize] = averages[assignment[slot]];
            }
        }
    }

    /// Split every triangle so its three corners carry the face normal: the
    /// fully faceted look of Bob's `flat()`.
    pub fn flat_normals(&mut self) {
        let mut positions = Vec::with_capacity(self.indices.len());
        let mut normals = Vec::with_capacity(self.indices.len());
        let mut indices = Vec::with_capacity(self.indices.len());
        for triangle in self.indices.chunks_exact(3) {
            let a = self.positions[triangle[0] as usize];
            let b = self.positions[triangle[1] as usize];
            let c = self.positions[triangle[2] as usize];
            let normal = (b - a).cross(c - a).normalize_or_zero();
            let base = positions.len() as u32;
            positions.extend_from_slice(&[a, b, c]);
            normals.extend_from_slice(&[normal, normal, normal]);
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
        self.positions = positions;
        self.normals = normals;
        self.indices = indices;
    }

    /// Axis-aligned bounding box as `(min, max)`.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let mut positions = self.positions.iter();
        let first = *positions.next()?;
        let mut min = first;
        let mut max = first;
        for position in positions {
            min = min.min(*position);
            max = max.max(*position);
        }
        Some((min, max))
    }

    /// Topology and mass checks, computed after welding vertices that share a
    /// position (so split normals do not count as separate geometry).
    pub fn stats(&self) -> Stats {
        let triangles = self.triangle_count();

        // Weld by position, 1e-6 m (a micron) resolution.
        let mut weld: HashMap<[i64; 3], u32> = HashMap::new();
        let mut welded_positions: Vec<Vec3> = Vec::new();
        let mut remap = Vec::with_capacity(self.positions.len());
        for position in &self.positions {
            let key = [
                (position.x as f64 * 1e6).round() as i64,
                (position.y as f64 * 1e6).round() as i64,
                (position.z as f64 * 1e6).round() as i64,
            ];
            let id = *weld.entry(key).or_insert_with(|| {
                welded_positions.push(*position);
                (welded_positions.len() - 1) as u32
            });
            remap.push(id);
        }

        // Each undirected edge with its two directed counts, so a closed but
        // inconsistently wound mesh is caught: every edge of a closed surface
        // must run once each way (Bob's `is_closed`).
        let mut edges: HashMap<(u32, u32), (usize, usize)> = HashMap::new();
        let mut used = vec![false; welded_positions.len()];
        let mut sets = DisjointSet::new(welded_positions.len());
        for triangle in self.indices.chunks_exact(3) {
            let a = remap[triangle[0] as usize];
            let b = remap[triangle[1] as usize];
            let c = remap[triangle[2] as usize];
            for vertex in [a, b, c] {
                used[vertex as usize] = true;
            }
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let key = if u < v { (u, v) } else { (v, u) };
                let counts = edges.entry(key).or_insert((0, 0));
                if u < v {
                    counts.0 += 1;
                } else {
                    counts.1 += 1;
                }
                sets.union(u, v);
            }
        }

        let mut boundary_edges = 0;
        let mut non_manifold_edges = 0;
        for (forward, backward) in edges.values() {
            let total = forward + backward;
            if total == 1 {
                boundary_edges += 1;
            } else if !(*forward == 1 && *backward == 1) {
                // More than two faces, or two faces running the same way.
                non_manifold_edges += 1;
            }
        }

        let mut roots = std::collections::HashSet::new();
        for (vertex, is_used) in used.iter().enumerate() {
            if *is_used {
                roots.insert(sets.find(vertex as u32));
            }
        }
        let shells = roots.len();
        // Only vertices a triangle references are part of the surface.
        let used_vertices = used.iter().filter(|is_used| **is_used).count();

        let volume: f64 = self
            .indices
            .chunks_exact(3)
            .map(|triangle| {
                let a = self.positions[triangle[0] as usize].as_dvec3();
                let b = self.positions[triangle[1] as usize].as_dvec3();
                let c = self.positions[triangle[2] as usize].as_dvec3();
                a.dot(b.cross(c)) / 6.0
            })
            .sum();

        let (bbox_min, bbox_max) = self.bounds().unwrap_or_default();

        let watertight = boundary_edges == 0 && non_manifold_edges == 0;
        let genus = if watertight && shells == 1 {
            let chi = used_vertices as i64 - edges.len() as i64 + triangles as i64;
            if (2 - chi).rem_euclid(2) == 0 { Some((2 - chi) / 2) } else { None }
        } else {
            None
        };

        Stats {
            vertices: used_vertices,
            triangles,
            boundary_edges,
            non_manifold_edges,
            shells,
            volume,
            bbox_min,
            bbox_max,
            genus,
        }
    }
}

/// Checks reported for one part.
#[derive(Clone, Debug)]
pub struct Stats {
    /// Vertices after welding positions.
    pub vertices: usize,
    pub triangles: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    /// Connected pieces (by welded vertex).
    pub shells: usize,
    /// Signed volume; the sum over shells, so overlapping shells count twice.
    pub volume: f64,
    pub bbox_min: Vec3,
    pub bbox_max: Vec3,
    /// Euler-characteristic genus when watertight and a single shell.
    pub genus: Option<i64>,
}

impl Stats {
    pub fn watertight(&self) -> bool {
        self.boundary_edges == 0 && self.non_manifold_edges == 0
    }
}

/// Weld key for a position: 1e-6 m (a micron) resolution.
fn position_key(position: Vec3) -> [i64; 3] {
    [
        (position.x as f64 * 1e6).round() as i64,
        (position.y as f64 * 1e6).round() as i64,
        (position.z as f64 * 1e6).round() as i64,
    ]
}

struct DisjointSet {
    parent: Vec<u32>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self { parent: (0..n as u32).collect() }
    }

    fn find(&mut self, x: u32) -> u32 {
        let mut root = x;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        let mut current = x;
        while self.parent[current as usize] != root {
            let next = self.parent[current as usize];
            self.parent[current as usize] = root;
            current = next;
        }
        root
    }

    fn union(&mut self, a: u32, b: u32) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb as usize] = ra;
        }
    }
}

// ---------------------------------------------------------------------------
// Primitives
// ---------------------------------------------------------------------------

/// Add a flat-shaded quad. `u` and `v` are half-extents; the normal is
/// `u × v`, and the winding is counter-clockwise seen from that normal.
fn add_quad(g: &mut Geometry, center: Vec3, u: Vec3, v: Vec3) {
    let normal = u.cross(v).normalize();
    let p0 = center - u - v;
    let p1 = center + u - v;
    let p2 = center + u + v;
    let p3 = center - u + v;
    let a = g.push_vertex(p0, normal);
    let b = g.push_vertex(p1, normal);
    let c = g.push_vertex(p2, normal);
    let d = g.push_vertex(p3, normal);
    g.push_triangle(a, b, c);
    g.push_triangle(a, c, d);
}

/// Axis-aligned box centred in X/Y. `z0` sets the bottom; without it the box
/// is centred on the origin in Z too. 24 vertices (flat normals), 12 triangles.
pub fn box_mesh(w: f64, d: f64, h: f64, z0: Option<f64>) -> Geometry {
    let (w, d, h) = (w as f32, d as f32, h as f32);
    let z_bottom = z0.map(|z| z as f32).unwrap_or(-h / 2.0);
    let z_top = z_bottom + h;
    let (hx, hy, hz) = (w / 2.0, d / 2.0, h / 2.0);
    let z_center = (z_bottom + z_top) / 2.0;

    let mut g = Geometry::new();
    // +X and -X
    add_quad(&mut g, Vec3::new(hx, 0.0, z_center), Vec3::new(0.0, hy, 0.0), Vec3::new(0.0, 0.0, hz));
    add_quad(&mut g, Vec3::new(-hx, 0.0, z_center), Vec3::new(0.0, 0.0, hz), Vec3::new(0.0, hy, 0.0));
    // +Y and -Y
    add_quad(&mut g, Vec3::new(0.0, hy, z_center), Vec3::new(0.0, 0.0, hz), Vec3::new(hx, 0.0, 0.0));
    add_quad(&mut g, Vec3::new(0.0, -hy, z_center), Vec3::new(hx, 0.0, 0.0), Vec3::new(0.0, 0.0, hz));
    // +Z and -Z
    add_quad(&mut g, Vec3::new(0.0, 0.0, z_top), Vec3::new(hx, 0.0, 0.0), Vec3::new(0.0, hy, 0.0));
    add_quad(&mut g, Vec3::new(0.0, 0.0, z_bottom), Vec3::new(0.0, hy, 0.0), Vec3::new(hx, 0.0, 0.0));
    g
}

/// Capped cylinder along Z, centred in X/Y. `z0` sets the bottom.
pub fn cylinder_mesh(r: f64, h: f64, segs: usize, z0: Option<f64>) -> Geometry {
    let r = r as f32;
    let h = h as f32;
    let segs = segs.max(3);
    let z_bottom = z0.map(|z| z as f32).unwrap_or(-h / 2.0);
    let z_top = z_bottom + h;
    let mut g = Geometry::new();

    let mut bottom = Vec::with_capacity(segs);
    let mut top = Vec::with_capacity(segs);
    for i in 0..segs {
        let angle = i as f32 / segs as f32 * std::f32::consts::TAU;
        let (sin, cos) = angle.sin_cos();
        let normal = Vec3::new(cos, sin, 0.0);
        bottom.push(g.push_vertex(Vec3::new(r * cos, r * sin, z_bottom), normal));
        top.push(g.push_vertex(Vec3::new(r * cos, r * sin, z_top), normal));
    }
    for i in 0..segs {
        let j = (i + 1) % segs;
        let (b0, b1, t0, t1) = (bottom[i], bottom[j], top[i], top[j]);
        g.push_triangle(b0, b1, t1);
        g.push_triangle(b0, t1, t0);
    }

    // Caps get their own vertices so their normals stay flat.
    let top_center = g.push_vertex(Vec3::new(0.0, 0.0, z_top), Vec3::Z);
    let bottom_center = g.push_vertex(Vec3::new(0.0, 0.0, z_bottom), -Vec3::Z);
    let mut top_cap = Vec::with_capacity(segs);
    let mut bottom_cap = Vec::with_capacity(segs);
    for i in 0..segs {
        let angle = i as f32 / segs as f32 * std::f32::consts::TAU;
        let (sin, cos) = angle.sin_cos();
        top_cap.push(g.push_vertex(Vec3::new(r * cos, r * sin, z_top), Vec3::Z));
        bottom_cap.push(g.push_vertex(Vec3::new(r * cos, r * sin, z_bottom), -Vec3::Z));
    }
    for i in 0..segs {
        let j = (i + 1) % segs;
        g.push_triangle(top_center, top_cap[i], top_cap[j]);
        g.push_triangle(bottom_center, bottom_cap[j], bottom_cap[i]);
    }
    g
}

/// UV sphere with smooth normals. `segs` is the longitude count; latitude
/// bands are half of it. `z0` sets the bottom (the centre is `z0 + r`).
pub fn sphere_mesh(r: f64, segs: usize, z0: Option<f64>) -> Geometry {
    let mut g = sphere_mesh_rings(r, segs, (segs / 2).max(2));
    if let Some(z) = z0 {
        g.transform(Mat4::from_translation(Vec3::new(0.0, 0.0, z as f32 + r as f32)));
    }
    g
}

/// UV sphere with an explicit latitude band count, centred on the origin.
pub fn sphere_mesh_rings(r: f64, segs: usize, rings: usize) -> Geometry {
    let r = r as f32;
    let lon = segs.max(3);
    let lat = rings.max(2);
    let mut g = Geometry::new();

    let top = g.push_vertex(Vec3::Z * r, Vec3::Z);
    let bottom = g.push_vertex(-Vec3::Z * r, -Vec3::Z);

    let mut rings: Vec<Vec<u32>> = Vec::new();
    for j in 1..lat {
        let phi = std::f32::consts::PI * j as f32 / lat as f32;
        let (sin_phi, cos_phi) = phi.sin_cos();
        let z = cos_phi * r;
        let radius = sin_phi * r;
        let mut ring = Vec::with_capacity(lon);
        for i in 0..lon {
            let angle = i as f32 / lon as f32 * std::f32::consts::TAU;
            let (sin_a, cos_a) = angle.sin_cos();
            let position = Vec3::new(radius * cos_a, radius * sin_a, z);
            let normal = Vec3::new(sin_phi * cos_a, sin_phi * sin_a, cos_phi);
            ring.push(g.push_vertex(position, normal));
        }
        rings.push(ring);
    }

    // Top fan.
    for i in 0..lon {
        let j = (i + 1) % lon;
        g.push_triangle(top, rings[0][i], rings[0][j]);
    }
    // Bands between rings.
    for k in 0..rings.len() - 1 {
        for i in 0..lon {
            let j = (i + 1) % lon;
            let (u0, u1) = (rings[k][i], rings[k][j]);
            let (l0, l1) = (rings[k + 1][i], rings[k + 1][j]);
            g.push_triangle(u0, l0, l1);
            g.push_triangle(u0, l1, u1);
        }
    }
    // Bottom fan.
    let last = &rings[rings.len() - 1];
    for i in 0..lon {
        let j = (i + 1) % lon;
        g.push_triangle(bottom, last[j], last[i]);
    }
    g
}

/// Cone or frustum along Z, centred in Z: `r0` at the bottom, `r1` at the top.
/// A zero radius becomes a pole, so `cone(r, 0, h)` is a pointed cone.
pub fn cone_mesh(r0: f64, r1: f64, h: f64, segs: usize) -> Geometry {
    let half = h / 2.0;
    revolve_mesh(&[(0.0, -half), (r0, -half), (r1, half), (0.0, half)], segs)
}

/// Hollow cylinder (a pipe or Bob's `tube_cyl`) along Z, centred: outer
/// radius `ro`, inner radius `ri`, height `h`. Every surface has its own
/// vertices, so the two rims stay hard edges.
pub fn pipe_mesh(ro: f64, ri: f64, h: f64, segs: usize) -> Geometry {
    let (ro, ri, h) = (ro as f32, ri as f32, h as f32);
    let segs = segs.max(3);
    let hz = h / 2.0;
    let mut g = Geometry::new();

    // Walls: outer faces out, inner faces in.
    let mut outer_bottom = Vec::with_capacity(segs);
    let mut outer_top = Vec::with_capacity(segs);
    let mut inner_bottom = Vec::with_capacity(segs);
    let mut inner_top = Vec::with_capacity(segs);
    for i in 0..segs {
        let angle = i as f32 / segs as f32 * std::f32::consts::TAU;
        let (sin, cos) = angle.sin_cos();
        let outward = Vec3::new(cos, sin, 0.0);
        outer_bottom.push(g.push_vertex(Vec3::new(ro * cos, ro * sin, -hz), outward));
        outer_top.push(g.push_vertex(Vec3::new(ro * cos, ro * sin, hz), outward));
        inner_bottom.push(g.push_vertex(Vec3::new(ri * cos, ri * sin, -hz), -outward));
        inner_top.push(g.push_vertex(Vec3::new(ri * cos, ri * sin, hz), -outward));
    }
    for i in 0..segs {
        let j = (i + 1) % segs;
        g.push_triangle(outer_bottom[i], outer_bottom[j], outer_top[j]);
        g.push_triangle(outer_bottom[i], outer_top[j], outer_top[i]);
        g.push_triangle(inner_bottom[i], inner_top[j], inner_bottom[j]);
        g.push_triangle(inner_bottom[i], inner_top[i], inner_top[j]);
    }

    // Rims: an annulus at each end, facing +Z and -Z.
    let mut top_outer = Vec::with_capacity(segs);
    let mut top_inner = Vec::with_capacity(segs);
    let mut bottom_outer = Vec::with_capacity(segs);
    let mut bottom_inner = Vec::with_capacity(segs);
    for i in 0..segs {
        let angle = i as f32 / segs as f32 * std::f32::consts::TAU;
        let (sin, cos) = angle.sin_cos();
        top_outer.push(g.push_vertex(Vec3::new(ro * cos, ro * sin, hz), Vec3::Z));
        top_inner.push(g.push_vertex(Vec3::new(ri * cos, ri * sin, hz), Vec3::Z));
        bottom_outer.push(g.push_vertex(Vec3::new(ro * cos, ro * sin, -hz), -Vec3::Z));
        bottom_inner.push(g.push_vertex(Vec3::new(ri * cos, ri * sin, -hz), -Vec3::Z));
    }
    for i in 0..segs {
        let j = (i + 1) % segs;
        g.push_triangle(top_inner[i], top_outer[j], top_inner[j]);
        g.push_triangle(top_inner[i], top_outer[i], top_outer[j]);
        g.push_triangle(bottom_inner[i], bottom_inner[j], bottom_outer[j]);
        g.push_triangle(bottom_inner[i], bottom_outer[j], bottom_outer[i]);
    }
    g
}

/// Regular n-gon prism along Z, centred: `n` sides, circumradius `r`, height `h`
/// (Bob's `polygon`/`ngon`).
pub fn polygon_mesh(n: usize, r: f64, h: f64) -> Geometry {
    let n = n.clamp(3, 4096);
    let r = r as f32;
    let hz = h as f32 / 2.0;
    let points: Vec<(f32, f32)> = (0..n)
        .map(|i| {
            let angle = i as f32 / n as f32 * std::f32::consts::TAU;
            (r * angle.cos(), r * angle.sin())
        })
        .collect();
    let mut g = Geometry::new();
    for i in 0..n {
        let j = (i + 1) % n;
        let (a, b) = (points[i], points[j]);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len = (dx * dx + dy * dy).sqrt().max(1e-20);
        let normal = Vec3::new(dy / len, -dx / len, 0.0);
        let a0 = g.push_vertex(Vec3::new(a.0, a.1, -hz), normal);
        let b0 = g.push_vertex(Vec3::new(b.0, b.1, -hz), normal);
        let b1 = g.push_vertex(Vec3::new(b.0, b.1, hz), normal);
        let a1 = g.push_vertex(Vec3::new(a.0, a.1, hz), normal);
        g.push_triangle(a0, b0, b1);
        g.push_triangle(a0, b1, a1);
    }
    let top = g.push_vertex(Vec3::new(0.0, 0.0, hz), Vec3::Z);
    let bottom = g.push_vertex(Vec3::new(0.0, 0.0, -hz), -Vec3::Z);
    let mut top_ring = Vec::with_capacity(n);
    let mut bottom_ring = Vec::with_capacity(n);
    for &(x, y) in &points {
        top_ring.push(g.push_vertex(Vec3::new(x, y, hz), Vec3::Z));
        bottom_ring.push(g.push_vertex(Vec3::new(x, y, -hz), -Vec3::Z));
    }
    for i in 0..n {
        let j = (i + 1) % n;
        g.push_triangle(top, top_ring[i], top_ring[j]);
        g.push_triangle(bottom, bottom_ring[j], bottom_ring[i]);
    }
    g
}

/// Triangulate a simple polygon (counter-clockwise) by ear clipping, returning
/// index triples. A degenerate outline falls back to a fan.
pub(crate) fn triangulate_polygon(points: &[(f64, f64)]) -> Vec<[usize; 3]> {
    let n = points.len();
    let mut out = Vec::new();
    if n < 3 {
        return out;
    }
    let mut idx: Vec<usize> = (0..n).collect();
    let mut guard = 0;
    while idx.len() > 3 {
        guard += 1;
        if guard > n * n + 16 {
            break;
        }
        let k = idx.len();
        let mut found = false;
        for i in 0..k {
            let (ia, ib, ic) = (idx[(i + k - 1) % k], idx[i], idx[(i + 1) % k]);
            let (a, b, c) = (points[ia], points[ib], points[ic]);
            let cross = (b.0 - a.0) * (c.1 - b.1) - (b.1 - a.1) * (c.0 - b.0);
            if cross <= 1e-14 {
                continue; // reflex or collinear: not an ear
            }
            let mut inside = false;
            for &q in &idx {
                if q == ia || q == ib || q == ic {
                    continue;
                }
                let p = points[q];
                let d1 = (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0);
                let d2 = (c.0 - b.0) * (p.1 - b.1) - (c.1 - b.1) * (p.0 - b.0);
                let d3 = (a.0 - c.0) * (p.1 - c.1) - (a.1 - c.1) * (p.0 - c.0);
                if d1 >= 0.0 && d2 >= 0.0 && d3 >= 0.0 {
                    inside = true;
                    break;
                }
            }
            if !inside {
                out.push([ia, ib, ic]);
                idx.remove(i);
                found = true;
                break;
            }
        }
        if !found {
            break;
        }
    }
    if idx.len() == 3 {
        out.push([idx[0], idx[1], idx[2]]);
    } else if out.is_empty() {
        // Degenerate outline: a fan still makes a closed (if folded) solid.
        for i in 1..idx.len() - 1 {
            out.push([idx[0], idx[i], idx[i + 1]]);
        }
    }
    out
}

/// Extrude a simple 2D outline from z0 to z1 (Bob's `extrude2d`/`prism`).
/// The outline is made counter-clockwise; caps are ear-clipped, sides flat.
pub fn prism_mesh(profile: &[(f64, f64)], z0: f64, z1: f64) -> Geometry {
    let mut points: Vec<(f64, f64)> = Vec::with_capacity(profile.len());
    for &point in profile {
        if points.last().is_none_or(|last| {
            (last.0 - point.0).abs() > 1e-12 || (last.1 - point.1).abs() > 1e-12
        }) {
            points.push(point);
        }
    }
    if points.len() > 1 {
        let first = points[0];
        if let Some(last) = points.last() {
            if (last.0 - first.0).abs() <= 1e-12 && (last.1 - first.1).abs() <= 1e-12 {
                points.pop();
            }
        }
    }
    if points.len() < 3 {
        return Geometry::new();
    }
    let area: f64 = (0..points.len())
        .map(|i| {
            let a = points[i];
            let b = points[(i + 1) % points.len()];
            a.0 * b.1 - b.0 * a.1
        })
        .sum();
    if area < 0.0 {
        points.reverse();
    }
    let (z0, z1) = (z0 as f32, z1 as f32);
    let triangles = triangulate_polygon(&points);
    let mut g = Geometry::new();
    // Caps.
    for triangle in &triangles {
        let [a, b, c] = *triangle;
        for (indices, normal) in [([a, b, c], Vec3::Z), ([c, b, a], -Vec3::Z)] {
            let z = if normal.z > 0.0 { z1 } else { z0 };
            let base = g.positions.len() as u32;
            for index in indices {
                g.positions.push(Vec3::new(points[index].0 as f32, points[index].1 as f32, z));
                g.normals.push(normal);
            }
            g.indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }
    // Sides, one quad per outline edge with the edge's outward normal.
    let count = points.len();
    for i in 0..count {
        let j = (i + 1) % count;
        let (a, b) = (points[i], points[j]);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len = (dx * dx + dy * dy).sqrt().max(1e-20);
        let normal = Vec3::new((dy / len) as f32, (-dx / len) as f32, 0.0);
        let a0 = g.push_vertex(Vec3::new(a.0 as f32, a.1 as f32, z0), normal);
        let b0 = g.push_vertex(Vec3::new(b.0 as f32, b.1 as f32, z0), normal);
        let b1 = g.push_vertex(Vec3::new(b.0 as f32, b.1 as f32, z1), normal);
        let a1 = g.push_vertex(Vec3::new(a.0 as f32, a.1 as f32, z1), normal);
        g.push_triangle(a0, b0, b1);
        g.push_triangle(a0, b1, a1);
    }
    g
}

/// Torus in the XY plane around Z: ring radius `big_r`, tube radius `r`.
pub fn torus_mesh(big_r: f64, r: f64, segs: usize, rings: usize) -> Geometry {
    let (big_r, r) = (big_r as f32, r as f32);
    let segs = segs.max(3);
    let rings = rings.max(3);
    let mut g = Geometry::new();
    for i in 0..segs {
        let u = i as f32 / segs as f32 * std::f32::consts::TAU;
        let (sin_u, cos_u) = u.sin_cos();
        for j in 0..rings {
            let v = j as f32 / rings as f32 * std::f32::consts::TAU;
            let (sin_v, cos_v) = v.sin_cos();
            let rr = big_r + r * cos_v;
            g.push_vertex(
                Vec3::new(rr * cos_u, rr * sin_u, r * sin_v),
                Vec3::new(cos_v * cos_u, cos_v * sin_u, sin_v),
            );
        }
    }
    for i in 0..segs {
        let next_i = (i + 1) % segs;
        for j in 0..rings {
            let next_j = (j + 1) % rings;
            let a = (i * rings + j) as u32;
            let b = (next_i * rings + j) as u32;
            let c = (next_i * rings + next_j) as u32;
            let d = (i * rings + next_j) as u32;
            g.push_triangle(a, b, c);
            g.push_triangle(a, c, d);
        }
    }
    g
}

/// Geodesic sphere: an icosahedron subdivided `subdiv` times and projected
/// onto the sphere, with smooth normals. `subdiv` is capped at 6.
pub fn icosphere_mesh(r: f64, subdiv: usize) -> Geometry {
    let subdiv = subdiv.min(6);
    let t = (1.0 + 5.0f32.sqrt()) / 2.0;
    let mut verts: Vec<Vec3> = vec![
        Vec3::new(-1.0, t, 0.0),
        Vec3::new(1.0, t, 0.0),
        Vec3::new(-1.0, -t, 0.0),
        Vec3::new(1.0, -t, 0.0),
        Vec3::new(0.0, -1.0, t),
        Vec3::new(0.0, 1.0, t),
        Vec3::new(0.0, -1.0, -t),
        Vec3::new(0.0, 1.0, -t),
        Vec3::new(t, 0.0, -1.0),
        Vec3::new(t, 0.0, 1.0),
        Vec3::new(-t, 0.0, -1.0),
        Vec3::new(-t, 0.0, 1.0),
    ];
    for vertex in &mut verts {
        *vertex = vertex.normalize();
    }
    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    let mut cache: HashMap<(u32, u32), u32> = HashMap::new();
    for _ in 0..subdiv {
        cache.clear();
        let mut next = Vec::with_capacity(tris.len() * 4);
        for tri in &tris {
            let mut mid = [0u32; 3];
            for e in 0..3 {
                let a = tri[e];
                let b = tri[(e + 1) % 3];
                let key = if a < b { (a, b) } else { (b, a) };
                let id = *cache.entry(key).or_insert_with(|| {
                    verts.push((verts[key.0 as usize] + verts[key.1 as usize]).normalize());
                    (verts.len() - 1) as u32
                });
                mid[e] = id;
            }
            next.push([tri[0], mid[0], mid[2]]);
            next.push([tri[1], mid[1], mid[0]]);
            next.push([tri[2], mid[2], mid[1]]);
            next.push([mid[0], mid[1], mid[2]]);
        }
        tris = next;
    }
    let radius = r as f32;
    let mut g = Geometry::new();
    for vertex in &verts {
        g.push_vertex(*vertex * radius, *vertex);
    }
    for tri in &tris {
        g.push_triangle(tri[0], tri[1], tri[2]);
    }
    g
}

/// Tube of one radius (or radii interpolated along the path) swept along a
/// polyline, with parallel-transported rings and flat caps at open ends.
pub fn tube_mesh(path: &[Vec3], radii: &[f64], segs: usize, closed: bool) -> Geometry {
    let segs = segs.max(3);
    let mut points: Vec<Vec3> = Vec::new();
    for &point in path {
        if points.last().is_none_or(|last| last.distance(point) > 1e-9) {
            points.push(point);
        }
    }
    if closed && points.len() > 2 && points.first() == points.last() {
        points.pop();
    }
    if points.len() < 2 {
        return Geometry::new();
    }
    let n = points.len();
    let rs: Vec<f32> = if radii.is_empty() {
        vec![0.08]
    } else {
        radii.iter().map(|r| *r as f32).collect()
    };
    let radius_at = |i: usize| -> f32 {
        if rs.len() == 1 {
            return rs[0];
        }
        let t = if closed { i as f32 / n as f32 } else { i as f32 / (n - 1) as f32 };
        let u = t * (rs.len() - 1) as f32;
        let k = (u.floor() as usize).min(rs.len() - 2);
        let s = u - k as f32;
        rs[k] * (1.0 - s) + rs[k + 1] * s
    };
    let tangent = |i: usize| -> Vec3 {
        let before = if i > 0 {
            points[i - 1]
        } else if closed {
            points[n - 1]
        } else {
            points[i]
        };
        let after = if i + 1 < n {
            points[i + 1]
        } else if closed {
            points[0]
        } else {
            points[i]
        };
        let t = after - before;
        if t.length_squared() > 1e-20 {
            t.normalize()
        } else {
            Vec3::Z
        }
    };

    // Parallel transport: project the previous normal into each new plane.
    let mut ring_normals: Vec<Vec3> = Vec::with_capacity(n);
    let t0 = tangent(0);
    let mut normal = if t0.x.abs() < 0.9 { t0.cross(Vec3::X) } else { t0.cross(Vec3::Y) }.normalize();
    for i in 0..n {
        let t = tangent(i);
        normal -= t * normal.dot(t);
        if normal.length_squared() < 1e-12 {
            normal = if t.x.abs() < 0.9 { t.cross(Vec3::X) } else { t.cross(Vec3::Y) };
        }
        normal = normal.normalize();
        ring_normals.push(normal);
    }

    let mut g = Geometry::new();
    let mut rings: Vec<Vec<u32>> = Vec::with_capacity(n);
    for i in 0..n {
        let binormal = tangent(i).cross(ring_normals[i]);
        let radius = radius_at(i);
        let mut ring = Vec::with_capacity(segs);
        for j in 0..segs {
            let angle = j as f32 / segs as f32 * std::f32::consts::TAU;
            let (sin, cos) = angle.sin_cos();
            let direction = ring_normals[i] * cos + binormal * sin;
            ring.push(g.push_vertex(points[i] + direction * radius, direction));
        }
        rings.push(ring);
    }
    let spans = if closed { n } else { n - 1 };
    for i in 0..spans {
        let a = &rings[i];
        let b = &rings[(i + 1) % n];
        for j in 0..segs {
            let jn = (j + 1) % segs;
            g.push_triangle(a[j], a[jn], b[jn]);
            g.push_triangle(a[j], b[jn], b[j]);
        }
    }
    if !closed {
        // Flat caps: separate vertices so the rim stays a hard edge.
        for (end, sign) in [(0usize, -1.0f32), (n - 1, 1.0)] {
            let t = tangent(end) * sign;
            let normal = ring_normals[end];
            let binormal = tangent(end).cross(normal);
            let radius = radius_at(end);
            let center = g.push_vertex(points[end], t);
            let mut cap = Vec::with_capacity(segs);
            for j in 0..segs {
                let angle = j as f32 / segs as f32 * std::f32::consts::TAU;
                let (sin, cos) = angle.sin_cos();
                let direction = normal * cos + binormal * sin;
                cap.push(g.push_vertex(points[end] + direction * radius, t));
            }
            for j in 0..segs {
                let jn = (j + 1) % segs;
                if sign < 0.0 {
                    g.push_triangle(center, cap[jn], cap[j]);
                } else {
                    g.push_triangle(center, cap[j], cap[jn]);
                }
            }
        }
    }
    g
}

fn normalize2(v: (f64, f64)) -> (f64, f64) {
    let len = (v.0 * v.0 + v.1 * v.1).sqrt();
    if len <= 1e-12 { (0.0, 0.0) } else { (v.0 / len, v.1 / len) }
}

/// Lazily build one ring of vertices at `point`, `variant` (0 = incoming side
/// or the averaged smooth normal, 1 = outgoing side after a crease).
#[allow(clippy::too_many_arguments)]
fn ring_vertices(
    g: &mut Geometry,
    rings: &mut [[Option<Vec<u32>>; 2]],
    point: usize,
    variant: usize,
    r: f64,
    z: f64,
    normal: (f64, f64),
    segs: usize,
) -> Vec<u32> {
    if let Some(existing) = &rings[point][variant] {
        return existing.clone();
    }
    let mut out = Vec::new();
    if r.abs() < 1e-9 {
        // A point on the axis: one shared pole vertex.
        let nz = if normal.1 >= 0.0 { 1.0f32 } else { -1.0 };
        out.push(g.push_vertex(Vec3::new(0.0, 0.0, z as f32), Vec3::new(0.0, 0.0, nz)));
    } else {
        for j in 0..segs {
            let angle = j as f64 / segs as f64 * std::f64::consts::TAU;
            let (sin, cos) = angle.sin_cos();
            let position = Vec3::new((r * cos) as f32, (r * sin) as f32, z as f32);
            let n = Vec3::new(
                (normal.0 * cos) as f32,
                (normal.0 * sin) as f32,
                normal.1 as f32,
            );
            out.push(g.push_vertex(position, n.normalize_or_zero()));
        }
    }
    rings[point][variant] = Some(out.clone());
    out
}

/// Lathe a `(r, z)` profile around the Z axis.
///
/// For outward-facing surfaces the profile should run counter-clockwise in
/// the (r, z) plane (the solid on the left of the direction of travel): e.g.
/// `[(0, 0), (0.4, 0), (0.4, 0.5), (0, 0.5)]` is a closed cylinder. Profile
/// corners sharper than about 60 degrees get split normals, so rims stay
/// crisp while curved walls stay smooth.
pub fn revolve_mesh(profile: &[(f64, f64)], segs: usize) -> Geometry {
    let segs = segs.max(3);
    let mut points: Vec<(f64, f64)> = Vec::with_capacity(profile.len());
    for &point in profile {
        let duplicate = points.last().is_some_and(|last| {
            (last.0 - point.0).abs() < 1e-12 && (last.1 - point.1).abs() < 1e-12
        });
        if !duplicate {
            points.push(point);
        }
    }
    debug_assert!(points.len() >= 2, "revolve needs at least two distinct points");

    // Per-segment 2D normals; for a counter-clockwise profile these point out.
    let mut segment_normals: Vec<(f64, f64)> = Vec::with_capacity(points.len() - 1);
    for pair in points.windows(2) {
        let (dr, dz) = (pair[1].0 - pair[0].0, pair[1].1 - pair[0].1);
        let len = (dr * dr + dz * dz).sqrt();
        if len <= 1e-12 {
            segment_normals.push((0.0, 0.0));
        } else {
            segment_normals.push((dz / len, -dr / len));
        }
    }

    // Ring normals per point: one averaged ring when smooth, two when creased.
    const CREASE_COS: f64 = 0.5; // 60 degrees
    let mut normals: Vec<Vec<(f64, f64)>> = Vec::with_capacity(points.len());
    for i in 0..points.len() {
        let incoming = if i > 0 { Some(segment_normals[i - 1]) } else { None };
        let outgoing = if i + 1 < points.len() { Some(segment_normals[i]) } else { None };
        match (incoming, outgoing) {
            (Some(a), Some(b)) => {
                let dot = a.0 * b.0 + a.1 * b.1;
                if dot >= CREASE_COS {
                    normals.push(vec![normalize2((a.0 + b.0, a.1 + b.1))]);
                } else {
                    normals.push(vec![a, b]);
                }
            }
            (Some(only), None) | (None, Some(only)) => normals.push(vec![only]),
            (None, None) => unreachable!("profile has at least two points"),
        }
    }

    let mut g = Geometry::new();
    let mut rings: Vec<[Option<Vec<u32>>; 2]> = vec![[None, None]; points.len()];
    for i in 0..points.len() - 1 {
        let (r0, z0) = points[i];
        let (r1, z1) = points[i + 1];
        if r0.abs() < 1e-9 && r1.abs() < 1e-9 {
            continue; // segment on the axis: nothing to sweep
        }
        // At the start point this segment uses the outgoing side; at the end
        // point it uses the incoming side (ring 0).
        let variant = if normals[i].len() > 1 { 1 } else { 0 };
        let ring_a = ring_vertices(
            &mut g, &mut rings, i, variant, r0, z0, normals[i][variant], segs,
        );
        let ring_b = ring_vertices(
            &mut g, &mut rings, i + 1, 0, r1, z1, normals[i + 1][0], segs,
        );
        let pole_a = r0.abs() < 1e-9;
        let pole_b = r1.abs() < 1e-9;
        for j in 0..segs {
            let jn = (j + 1) % segs;
            let a = ring_a[if pole_a { 0 } else { j }];
            let d = ring_a[if pole_a { 0 } else { jn }];
            let b = ring_b[if pole_b { 0 } else { j }];
            let c = ring_b[if pole_b { 0 } else { jn }];
            match (pole_a, pole_b) {
                (true, true) => {}
                (true, false) => g.push_triangle(a, c, b),
                (false, true) => g.push_triangle(a, d, c),
                (false, false) => {
                    g.push_triangle(a, d, c);
                    g.push_triangle(a, c, b);
                }
            }
        }
    }
    g
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_is_closed_with_expected_counts() {
        let g = box_mesh(2.0, 4.0, 6.0, None);
        assert_eq!(g.vertex_count(), 24);
        assert_eq!(g.triangle_count(), 12);
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        assert!((s.volume - 48.0).abs() < 1e-3, "volume {}", s.volume);
        assert_eq!(s.bbox_min, Vec3::new(-1.0, -2.0, -3.0));
        assert_eq!(s.bbox_max, Vec3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn box_z0_places_the_bottom() {
        let s = box_mesh(1.0, 1.0, 2.0, Some(0.5)).stats();
        assert!((s.bbox_min.z - 0.5).abs() < 1e-6);
        assert!((s.bbox_max.z - 2.5).abs() < 1e-6);
    }

    #[test]
    fn cylinder_is_closed() {
        let g = cylinder_mesh(1.0, 2.0, 16, None);
        assert_eq!(g.vertex_count(), 4 * 16 + 2);
        assert_eq!(g.triangle_count(), 4 * 16);
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        let expected = std::f64::consts::PI * 2.0;
        assert!((s.volume - expected).abs() / expected < 0.05, "volume {}", s.volume);
    }

    #[test]
    fn sphere_is_closed() {
        let g = sphere_mesh(1.0, 16, None);
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        let expected = 4.0 / 3.0 * std::f64::consts::PI;
        assert!((s.volume - expected).abs() / expected < 0.12, "volume {}", s.volume);
    }

    #[test]
    fn sphere_z0_places_the_bottom() {
        let s = sphere_mesh(0.5, 12, Some(1.0)).stats();
        assert!((s.bbox_min.z - 1.0).abs() < 1e-5);
        assert!((s.bbox_max.z - 2.0).abs() < 1e-5);
    }

    #[test]
    fn revolve_closes_a_box_profile() {
        let g = revolve_mesh(&[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], 64);
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert!((s.volume - std::f64::consts::PI).abs() < 0.05, "volume {}", s.volume);
    }

    #[test]
    fn revolve_creases_split_normals() {
        let g = revolve_mesh(&[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], 16);
        // The 90 degree rim at (r=1, z=0) needs two rings of 16 vertices.
        let at_rim = g
            .positions
            .iter()
            .filter(|p| (p.x.hypot(p.y) - 1.0).abs() < 1e-5 && p.z.abs() < 1e-5)
            .count();
        assert!(at_rim >= 2 * 16, "expected a split ring at the bottom rim, got {at_rim}");
    }

    #[test]
    fn revolve_with_a_non_closed_profile_is_open() {
        let s = revolve_mesh(&[(0.5, 0.0), (1.0, 0.0), (1.0, 1.0)], 16).stats();
        assert!(!s.watertight());
        assert!(s.boundary_edges > 0);
    }

    #[test]
    fn transforms_move_rotate_scale() {
        let mut g = box_mesh(1.0, 1.0, 1.0, None);
        g.transform(Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0)));
        assert!((g.stats().bbox_min.x - 1.5).abs() < 1e-5);

        let mut g = box_mesh(2.0, 1.0, 1.0, None);
        g.transform(Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2));
        let s = g.stats();
        assert!((s.bbox_min.x + 0.5).abs() < 1e-5);
        assert!((s.bbox_max.y - 1.0).abs() < 1e-5);

        let mut g = box_mesh(1.0, 1.0, 1.0, None);
        g.transform(Mat4::from_scale(Vec3::new(2.0, 3.0, 4.0)));
        let s = g.stats();
        assert!((s.bbox_max - Vec3::new(1.0, 1.5, 2.0)).length() < 1e-5);
        for normal in &g.normals {
            assert!((normal.length() - 1.0).abs() < 1e-5, "normal {normal:?}");
        }
    }

    #[test]
    fn watertightness_requires_consistent_winding() {
        let mut g = box_mesh(1.0, 1.0, 1.0, None);
        // Flip one triangle: every edge still has two faces, but its edges now
        // run the wrong way, which Bob's is_closed rejects.
        g.indices.swap(1, 2);
        let s = g.stats();
        assert!(!s.watertight(), "{s:?}");
        assert!(s.non_manifold_edges > 0, "{s:?}");
    }

    #[test]
    fn append_concatenates_meshes() {
        let mut a = box_mesh(1.0, 1.0, 1.0, None);
        let b = box_mesh(1.0, 1.0, 1.0, Some(1.0));
        a.append(&b);
        assert_eq!(a.vertex_count(), 48);
        assert_eq!(a.triangle_count(), 24);
        let s = a.stats();
        assert!(s.watertight());
        assert_eq!(s.shells, 2);
    }

    #[test]
    fn cone_is_closed_and_tapered() {
        let s = cone_mesh(0.5, 0.2, 1.0, 24).stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        let expected = std::f64::consts::PI * (0.25 + 0.1 + 0.04) / 3.0;
        assert!((s.volume - expected).abs() / expected < 0.02, "volume {}", s.volume);
    }

    #[test]
    fn cone_with_a_tip_is_closed() {
        let s = cone_mesh(0.5, 0.0, 1.0, 24).stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        let expected = std::f64::consts::PI * 0.25 / 3.0;
        assert!((s.volume - expected).abs() / expected < 0.02, "volume {}", s.volume);
    }

    #[test]
    fn pipe_is_a_hollow_cylinder() {
        let g = pipe_mesh(0.5, 0.4, 1.0, 32);
        // 8 rings of 32 vertices: outer/inner walls and the two rims.
        assert_eq!(g.vertex_count(), 8 * 32);
        assert_eq!(g.triangle_count(), 8 * 32);
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        // A hollow cylinder is a tube: one through-hole, genus 1.
        assert_eq!(s.genus, Some(1));
        let area = 32.0 / 2.0 * (std::f64::consts::TAU / 32.0).sin();
        let expected = area * (0.25 - 0.16) * 1.0;
        assert!((s.volume - expected).abs() / expected < 0.01, "volume {} expected {expected}", s.volume);
    }

    #[test]
    fn polygon_is_a_regular_prism() {
        let g = polygon_mesh(6, 0.5, 1.0);
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        let area = 6.0 / 2.0 * 0.25 * (std::f64::consts::TAU / 6.0).sin();
        assert!((s.volume - area).abs() / area < 0.01, "volume {}", s.volume);
        // Fewer than three sides is clamped, not empty.
        assert!(polygon_mesh(1, 0.5, 1.0).stats().watertight());
    }

    #[test]
    fn prism_extrudes_a_simple_outline() {
        // A square, given clockwise: the winding is fixed up and the volume is positive.
        let square = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)];
        let s = prism_mesh(&square, 0.0, 2.0).stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        assert!((s.volume - 2.0).abs() < 1e-4, "volume {}", s.volume);
        // An L shape is concave: ear clipping must still close it.
        let l = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)];
        let s = prism_mesh(&l, 0.0, 0.5).stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert!((s.volume - 1.5).abs() < 1e-4, "volume {}", s.volume);
        // A repeated last point is the same outline.
        let mut closed = square.to_vec();
        closed.push(square[0]);
        assert!((prism_mesh(&closed, 0.0, 2.0).stats().volume - 2.0).abs() < 1e-4);
        // Fewer than three points makes nothing.
        assert_eq!(prism_mesh(&[(0.0, 0.0), (1.0, 0.0)], 0.0, 1.0).triangle_count(), 0);
    }

    #[test]
    fn torus_is_closed_with_genus_1() {
        let s = torus_mesh(1.0, 0.25, 32, 16).stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(1));
        let expected = 2.0 * std::f64::consts::PI.powi(2) * 1.0 * 0.25 * 0.25;
        assert!((s.volume - expected).abs() / expected < 0.05, "volume {}", s.volume);
    }

    #[test]
    fn icosphere_subdivides_and_stays_closed() {
        assert_eq!(icosphere_mesh(1.0, 0).triangle_count(), 20);
        let g = icosphere_mesh(1.0, 2);
        assert_eq!(g.triangle_count(), 20 * 16);
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        let expected = 4.0 / 3.0 * std::f64::consts::PI;
        assert!((s.volume - expected).abs() / expected < 0.05, "volume {}", s.volume);
        for p in &g.positions {
            assert!((p.length() - 1.0).abs() < 1e-5, "point {p:?} not on the sphere");
        }
    }

    #[test]
    fn sphere_rings_are_explicit() {
        let few = sphere_mesh_rings(1.0, 12, 4);
        let many = sphere_mesh_rings(1.0, 12, 10);
        assert!(many.triangle_count() > few.triangle_count());
        assert!(many.stats().watertight());
    }

    #[test]
    fn tube_follows_a_path_and_caps_its_ends() {
        let path = [Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 1.0)];
        let g = tube_mesh(&path, &[0.1], 8, false);
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert!(s.volume > 0.0, "volume {}", s.volume);
    }

    #[test]
    fn tube_radii_taper_along_the_path() {
        let path = [Vec3::ZERO, Vec3::new(0.0, 0.0, 2.0)];
        let g = tube_mesh(&path, &[0.2, 0.05], 8, false);
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        // A 8-gon cross-section, not a circle: area factor n/2 sin(2 pi / n).
        let area = 8.0 / 2.0 * (std::f64::consts::TAU / 8.0).sin();
        let expected = area * 2.0 * (0.04 + 0.01 + 0.0025) / 3.0;
        assert!((s.volume - expected).abs() / expected < 0.02, "volume {}", s.volume);
    }

    #[test]
    fn flat_normals_are_the_face_normal() {
        let mut g = sphere_mesh(1.0, 8, None);
        g.flat_normals();
        for tri in g.indices.chunks_exact(3) {
            let n = g.normals[tri[0] as usize];
            assert_eq!(n, g.normals[tri[1] as usize]);
            assert_eq!(n, g.normals[tri[2] as usize]);
            let a = g.positions[tri[0] as usize];
            let b = g.positions[tri[1] as usize];
            let c = g.positions[tri[2] as usize];
            let face = (b - a).cross(c - a).normalize();
            assert!(n.dot(face) > 0.99, "normal {n:?} vs face {face:?}");
        }
    }

    #[test]
    fn smooth_normals_merge_within_the_angle_and_keep_creases() {
        // A box's 90-degree edges stay split at 35 degrees: still six distinct normals.
        let mut g = box_mesh(1.0, 1.0, 1.0, None);
        g.smooth_normals(35.0);
        let mut set = std::collections::HashSet::new();
        for n in &g.normals {
            set.insert([
                (n.x * 1000.0).round() as i64,
                (n.y * 1000.0).round() as i64,
                (n.z * 1000.0).round() as i64,
            ]);
        }
        assert_eq!(set.len(), 6, "box normals {set:?}");
        // A sphere's neighbours are within the angle: one normal per position.
        let mut g = sphere_mesh(1.0, 16, None);
        g.smooth_normals(35.0);
        for n in &g.normals {
            assert!((n.length() - 1.0).abs() < 1e-4, "normal {n:?}");
        }
        let mut by_position: HashMap<[i64; 3], Vec3> = HashMap::new();
        for tri in g.indices.chunks_exact(3) {
            for &index in tri {
                let key = position_key(g.positions[index as usize]);
                let normal = g.normals[index as usize];
                match by_position.get(&key) {
                    Some(first) => assert!(
                        first.dot(normal) > 0.999,
                        "position {key:?} has normals {first:?} and {normal:?}"
                    ),
                    None => {
                        by_position.insert(key, normal);
                    }
                }
            }
        }
    }

    #[test]
    fn orient_axis_turns_z_into_x_or_y() {
        let mut g = cylinder_mesh(0.5, 2.0, 16, None);
        g.orient_axis(0);
        let s = g.stats();
        assert!((s.bbox_max.x - 1.0).abs() < 1e-5, "{s:?}");
        assert!((s.bbox_max.z - 0.5).abs() < 1e-5, "{s:?}");
        let mut g = cylinder_mesh(0.5, 2.0, 16, None);
        g.orient_axis(1);
        let s = g.stats();
        assert!((s.bbox_max.y - 1.0).abs() < 1e-5, "{s:?}");
        assert!((s.bbox_max.z - 0.5).abs() < 1e-5, "{s:?}");
        let mut g = cylinder_mesh(0.5, 2.0, 16, None);
        g.orient_axis(2);
        assert!((g.stats().bbox_max.z - 1.0).abs() < 1e-5);
    }
}
