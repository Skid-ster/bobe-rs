//! Triangle geometry: a small mesh type, the base primitives, transforms and
//! the checks Bob-style reporting needs (watertightness, shells, volume, bbox).

use std::collections::HashMap;

use glam::{Mat3, Mat4, Vec2, Vec3};

/// A triangle mesh with per-vertex normals, indexed by `u32`.
///
/// `uvs` is parallel to `positions` (texture coordinates in metres, one tile
/// per metre) when non-empty. Every primitive built here gets box-projected
/// UVs (the dominant normal axis picks the plane, as Bob's triplanar photo
/// textures do in world space); operations that rebuild the mesh without
/// them (booleans) leave it empty, and consumers regenerate it on demand
/// with [`Geometry::ensure_uvs`].
#[derive(Clone, Debug, Default)]
pub struct Geometry {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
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
        self.uvs.push(box_uv(position, normal));
        index
    }

    /// Whether the mesh carries texture coordinates parallel to its
    /// positions.
    pub fn has_uvs(&self) -> bool {
        self.uvs.len() == self.positions.len() && !self.positions.is_empty()
    }

    /// Fill `uvs` with box-projected coordinates when it is missing (a mesh
    /// rebuilt by a boolean, or built by hand): the dominant normal axis per
    /// vertex picks the projection plane, so every face of a box gets an
    /// undistorted map.
    pub fn ensure_uvs(&mut self) {
        if self.has_uvs() {
            return;
        }
        self.uvs = self
            .positions
            .iter()
            .zip(&self.normals)
            .map(|(position, normal)| box_uv(*position, *normal))
            .collect();
        // A mesh with positions but no normals still gets a map (normal zero
        // projects on z, the least surprising default).
        if self.uvs.len() < self.positions.len() {
            self.uvs
                .extend(self.positions[self.uvs.len()..].iter().map(|p| box_uv(*p, Vec3::ZERO)));
        }
    }

    fn push_triangle(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend_from_slice(&[a, b, c]);
    }

    /// Concatenate `other` onto this mesh (no vertex welding, no boolean).
    pub fn append(&mut self, other: &Geometry) {
        let base = self.positions.len() as u32;
        let self_ok = self.positions.is_empty() || self.uvs.len() == self.positions.len();
        let other_ok = other.positions.is_empty() || other.uvs.len() == other.positions.len();
        let keep_uvs = self_ok && other_ok;
        self.positions.extend_from_slice(&other.positions);
        self.normals.extend_from_slice(&other.normals);
        if keep_uvs {
            self.uvs.extend_from_slice(&other.uvs);
        } else {
            self.uvs.clear();
        }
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
        let mut uvs = Vec::with_capacity(self.indices.len());
        let mut indices = Vec::with_capacity(self.indices.len());
        let keep_uvs = self.has_uvs();
        for triangle in self.indices.chunks_exact(3) {
            let a = self.positions[triangle[0] as usize];
            let b = self.positions[triangle[1] as usize];
            let c = self.positions[triangle[2] as usize];
            let normal = (b - a).cross(c - a).normalize_or_zero();
            let base = positions.len() as u32;
            positions.extend_from_slice(&[a, b, c]);
            normals.extend_from_slice(&[normal, normal, normal]);
            if keep_uvs {
                for corner in triangle {
                    uvs.push(self.uvs[*corner as usize]);
                }
            }
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
        self.positions = positions;
        self.normals = normals;
        self.uvs = uvs;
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
        // The first open or non-manifold edge (by welded vertex ids), for where a leak is.
        let mut open_edge: Option<(u32, u32)> = None;
        for (&(u, v), &(forward, backward)) in &edges {
            let total = forward + backward;
            let bad = total == 1 || !(forward == 1 && backward == 1);
            if bad && open_edge.is_none_or(|(a, b)| (u, v) < (a, b)) {
                open_edge = Some((u, v));
            }
            if total == 1 {
                boundary_edges += 1;
            } else if !(forward == 1 && backward == 1) {
                // More than two faces, or two faces running the same way.
                non_manifold_edges += 1;
            }
        }
        let open_at = open_edge.map(|(u, v)| {
            (welded_positions[u as usize] + welded_positions[v as usize]) * 0.5
        });

        let mut roots = std::collections::HashSet::new();
        for (vertex, is_used) in used.iter().enumerate() {
            if *is_used {
                roots.insert(sets.find(vertex as u32));
            }
        }
        let shells = roots.len();
        // Only vertices a triangle references are part of the surface.
        let used_vertices = used.iter().filter(|is_used| **is_used).count();

        let mut volume = 0.0;
        let mut surface_area = 0.0;
        for triangle in self.indices.chunks_exact(3) {
            let a = self.positions[triangle[0] as usize].as_dvec3();
            let b = self.positions[triangle[1] as usize].as_dvec3();
            let c = self.positions[triangle[2] as usize].as_dvec3();
            volume += a.dot(b.cross(c)) / 6.0;
            surface_area += (b - a).cross(c - a).length() * 0.5;
        }

        // Bob's `area`: the sum of the triangle areas, in square metres, is
        // accumulated with the volume above.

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
            surface_area,
            bbox_min,
            bbox_max,
            genus,
            open_at,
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
    /// The total triangle area in square metres (Bob's `surface_area`).
    pub surface_area: f64,
    pub bbox_min: Vec3,
    pub bbox_max: Vec3,
    /// The middle of the first open or non-manifold edge, to say where a leak
    /// is (Bob's `open_at`); `None` when the mesh is watertight.
    pub open_at: Option<Vec3>,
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

/// Box-projected texture coordinates of a point: the dominant axis of the
/// normal picks which two position components become `(u, v)`.
pub fn box_uv(position: Vec3, normal: Vec3) -> Vec2 {
    let a = normal.abs();
    if a.z >= a.x && a.z >= a.y {
        Vec2::new(position.x, position.y)
    } else if a.x >= a.y {
        Vec2::new(position.y, position.z)
    } else {
        Vec2::new(position.x, position.z)
    }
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
pub(crate) fn triangulate_polygon(points: &[(f64, f64)]) -> Vec<[usize; 3]> {    let n = points.len();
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

/// Triangulate a face given as indices into `positions` by ear clipping in its
/// dominant plane; the triangles keep the face's winding.
pub(crate) fn triangulate_face(positions: &[Vec3], face: &[u32], out: &mut Vec<[u32; 3]>) {
    if face.len() == 3 {
        out.push([face[0], face[1], face[2]]);
        return;
    }
    if face.len() < 3 {
        return;
    }
    // Newell's normal, as Mesh::face_normal takes it.
    let mut n = Vec3::ZERO;
    for i in 0..face.len() {
        let a = positions[face[i] as usize];
        let b = positions[face[(i + 1) % face.len()] as usize];
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    // Project onto the plane that keeps orientation: (u, v) with u x v along
    // the dominant normal axis, so a face wound around n keeps its sign.
    let (u, v) = if n.x.abs() >= n.y.abs() && n.x.abs() >= n.z.abs() {
        (1, 2)
    } else if n.y.abs() >= n.z.abs() {
        (2, 0)
    } else {
        (0, 1)
    };
    let axis = |p: Vec3, a: usize| if a == 0 { p.x } else if a == 1 { p.y } else { p.z };
    let flat: Vec<(f64, f64)> = face
        .iter()
        .map(|&i| {
            let p = positions[i as usize];
            (axis(p, u) as f64, axis(p, v) as f64)
        })
        .collect();
    let area: f64 = (0..flat.len())
        .map(|i| {
            let a = flat[i];
            let b = flat[(i + 1) % flat.len()];
            a.0 * b.1 - b.0 * a.1
        })
        .sum();
    // Ear clipping wants counter-clockwise input; reverse a clockwise face and
    // flip its triangles back.
    let reversed = area < 0.0;
    let order: Vec<usize> = if reversed {
        (0..face.len()).rev().collect()
    } else {
        (0..face.len()).collect()
    };
    let ordered: Vec<(f64, f64)> = order.iter().map(|&i| flat[i]).collect();
    for triangle in triangulate_polygon(&ordered) {
        let mut mapped = [
            face[order[triangle[0]]],
            face[order[triangle[1]]],
            face[order[triangle[2]]],
        ];
        if reversed {
            mapped.swap(1, 2);
        }
        out.push(mapped);
    }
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

/// The value at fraction `f` (0..1) of values spread evenly from start to end,
/// linearly between them.
fn spread(values: &[f64], f: f64) -> f64 {
    let n = values.len();
    if n < 2 {
        return if n == 1 { values[0] } else { 1.0 };
    }
    let x = f.clamp(0.0, 1.0) * (n - 1) as f64;
    let i = (x as usize).min(n - 2);
    let a = values[i];
    a + (values[i + 1] - a) * (x - i as f64)
}

/// A vector perpendicular to n.
fn perpendicular_to(n: Vec3) -> Vec3 {
    if n.x.abs() < 0.9 {
        n.cross(Vec3::X).normalize_or_zero()
    } else {
        n.cross(Vec3::Y).normalize_or_zero()
    }
}

/// Turn v by the rotation that takes direction a to b (unchanged when parallel).
pub(crate) fn turn(v: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let axis = a.cross(b);
    let s = axis.length();
    if s <= 1e-9 {
        return v;
    }
    let k = axis / s;
    let g = s.atan2(a.dot(b).clamp(-1.0, 1.0));
    (v * g.cos() + k.cross(v) * g.sin() + k * (k.dot(v) * (1.0 - g.cos()))).normalize_or_zero()
}

/// Push a triangle with its face normal.
fn push_flat_triangle(g: &mut Geometry, a: Vec3, b: Vec3, c: Vec3) {
    let normal = (b - a).cross(c - a).normalize_or_zero();
    let base = g.positions.len() as u32;
    g.positions.extend_from_slice(&[a, b, c]);
    g.normals.extend_from_slice(&[normal, normal, normal]);
    g.indices.extend_from_slice(&[base, base + 1, base + 2]);
}

/// Push a polygon with its Newell normal as triangles, collapsing repeated
/// positions (a tip ring repeats its point) and triangulating properly so
/// collinear boundary points never leave a hole.
fn push_polygon(g: &mut Geometry, points: &[Vec3]) {
    let mut ring: Vec<Vec3> = Vec::with_capacity(points.len());
    for &p in points {
        if ring.last().is_none_or(|last| last.distance_squared(p) > 1e-20) {
            ring.push(p);
        }
    }
    while ring.len() > 1 && ring[0].distance_squared(*ring.last().unwrap()) <= 1e-20 {
        ring.pop();
    }
    if ring.len() < 3 {
        return;
    }
    let mut normal = Vec3::ZERO;
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        normal.x += (a.y - b.y) * (a.z + b.z);
        normal.y += (a.z - b.z) * (a.x + b.x);
        normal.z += (a.x - b.x) * (a.y + b.y);
    }
    let normal = normal.normalize_or_zero();
    let mut triangles: Vec<[usize; 3]> = Vec::new();
    if ring.len() == 3 {
        triangles.push([0, 1, 2]);
    } else {
        // Project to the polygon's plane and ear clip.
        let u = perpendicular_to(normal);
        let v = normal.cross(u);
        let mut flat: Vec<(f64, f64)> =
            ring.iter().map(|p| (p.dot(u) as f64, p.dot(v) as f64)).collect();
        let area: f64 = (0..flat.len())
            .map(|i| flat[i].0 * flat[(i + 1) % flat.len()].1 - flat[(i + 1) % flat.len()].0 * flat[i].1)
            .sum();
        if area < 0.0 {
            for p in &mut flat {
                p.0 = -p.0;
            }
        }
        let clipped = triangulate_polygon(&flat);
        let expected_area = area.abs() * 0.5;
        let clipped_area: f64 = clipped
            .iter()
            .map(|[a, b, c]| {
                ((flat[*b].0 - flat[*a].0) * (flat[*c].1 - flat[*a].1)
                    - (flat[*b].1 - flat[*a].1) * (flat[*c].0 - flat[*a].0))
                    .abs()
                    * 0.5
            })
            .sum();
        if clipped.len() == ring.len() - 2 && (clipped_area - expected_area).abs() <= 1e-9 * expected_area.max(1.0) {
            triangles = clipped;
        } else {
            // A fan keeps the surface closed even where it is degenerate.
            for i in 1..ring.len() - 1 {
                triangles.push([0, i, i + 1]);
            }
        }
    }
    for [a, b, c] in triangles {
        let base = g.positions.len() as u32;
        g.positions.extend_from_slice(&[ring[a], ring[b], ring[c]]);
        g.normals.extend_from_slice(&[normal, normal, normal]);
        g.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
}

/// Join rings of equal length into a tube: quads between neighbours and flat
/// caps at the ends, or the last ring joined back to the first when `closed`.
/// The result is shaded at 35 degrees (Bob's `mesh::skin`, shaded).
pub(crate) fn skin_rings(rings: &[Vec<Vec3>], closed: bool) -> Geometry {
    let n = rings.len();
    let k = rings.first().map_or(0, |r| r.len());
    if n < 2 || k < 3 || rings.iter().any(|r| r.len() != k) {
        return Geometry::new();
    }
    let mut g = Geometry::new();
    let spans = if closed { n } else { n - 1 };
    for i in 0..spans {
        let a = &rings[i];
        let b = &rings[(i + 1) % n];
        for j in 0..k {
            let jn = (j + 1) % k;
            push_polygon(&mut g, &[a[j], a[jn], b[jn], b[j]]);
        }
    }
    if !closed {
        for (ring, start) in [(rings[0].as_slice(), true), (rings[n - 1].as_slice(), false)] {
            let mut cap: Vec<Vec3> = ring.to_vec();
            if start {
                cap.reverse();
            }
            push_polygon(&mut g, &cap);
        }
    }
    // Orient outward, then shade.
    if signed_volume(&g) < 0.0 {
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

/// Signed volume of a closed triangle mesh.
pub(crate) fn signed_volume(g: &Geometry) -> f64 {
    g.indices
        .chunks_exact(3)
        .map(|triangle| {
            let a = g.positions[triangle[0] as usize].as_dvec3();
            let b = g.positions[triangle[1] as usize].as_dvec3();
            let c = g.positions[triangle[2] as usize].as_dvec3();
            a.dot(b.cross(c)) / 6.0
        })
        .sum()
}

/// Sweep a closed 2D profile along a polyline (Bob's `mesh::sweep`): the
/// profile's x and y lie across the path, carried along by parallel transport.
/// Ring i of n is scaled by `scales` (spread evenly) and twisted by `twist`
/// degrees times i / (n - 1). `up` starts the frame as Sculta does: x along
/// d x Z (d x X when the start is within about 26 degrees of vertical) and y
/// along d x x, where d is the start direction.
pub fn sweep_mesh(
    path_in: &[Vec3],
    profile: &[(f64, f64)],
    scales: &[f64],
    twist: f64,
    closed: bool,
    up: bool,
) -> Geometry {
    let mut size = 1.0f64;
    for p in profile {
        size = size.max(p.0.abs()).max(p.1.abs());
    }
    let tol = 1e-12 * size;
    let mut path: Vec<Vec3> = Vec::with_capacity(path_in.len());
    for p in path_in {
        if path.last().is_none_or(|last| ((*p - *last).length() as f64) > tol) {
            path.push(*p);
        }
    }
    if closed && path.len() > 2 && ((path[0] - *path.last().unwrap()).length() as f64) <= tol {
        path.pop();
    }
    let n = path.len();
    if n < 2 || profile.len() < 3 {
        return Geometry::new();
    }
    let d0 = (path[1] - path[0]).normalize_or_zero();
    let sd = if closed { (path[1] - path[n - 1]).normalize_or_zero() } else { d0 };
    let mut prev_u = if !up {
        perpendicular_to(d0)
    } else {
        sd.cross(if sd.z.abs() < 0.9 { Vec3::Z } else { Vec3::X })
            .normalize_or_zero()
    };
    let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(n);
    let mut prev_t = d0;
    for i in 0..n {
        // Incoming and outgoing directions; an open path's ends have only one.
        let has_in = closed || i > 0;
        let has_out = closed || i + 1 < n;
        let p = path[i];
        let d_in = if has_in { (p - path[(i + n - 1) % n]).normalize_or_zero() } else { d0 };
        let d_out = if has_out { (path[(i + 1) % n] - p).normalize_or_zero() } else { d_in };
        let d_in = if has_in { d_in } else { d_out };
        let bis = d_in + d_out;
        let t = if bis.length() as f64 > 1e-9 { bis.normalize_or_zero() } else { d_in };
        // Mitre a bend: the ring lies in the bisecting plane, stretched along
        // the bend so the tube keeps its size on both sides. Very sharp bends
        // are capped at 4x.
        let c = (t.dot(d_in) as f64).max(0.25);
        let bend = d_out - d_in;
        let k = if bend.length() as f64 > 1e-9 { bend.normalize_or_zero() } else { Vec3::ZERO };
        // Parallel transport of the frame: turned with the path, or projected.
        let u = if up && i > 0 {
            turn(prev_u, prev_t, t)
        } else {
            let proj = prev_u - t * prev_u.dot(t);
            if i > 0 && proj.length() as f64 <= 1e-2 {
                turn(prev_u, prev_t, t)
            } else {
                proj.normalize_or_zero()
            }
        };
        prev_t = t;
        let w = t.cross(u);
        prev_u = u;
        let f = i as f64 / (n - 1) as f64;
        let s = spread(scales, f);
        let ang = twist.to_radians() * f;
        let mut ring = Vec::with_capacity(profile.len());
        for pp in profile {
            let (x, y) = if ang == 0.0 {
                *pp
            } else {
                (pp.0 * ang.cos() - pp.1 * ang.sin(), pp.0 * ang.sin() + pp.1 * ang.cos())
            };
            let q = (u * (x as f32) + w * (y as f32)) * (s as f32);
            let q = q + k * (q.dot(k) * (1.0 / (c as f32) - 1.0));
            ring.push(p + q);
        }
        rings.push(ring);
    }
    skin_rings(&rings, closed)
}

/// A screw thread along Z from 0 to `height`, radius fading from `r0` between
/// turns to `r1` on them (Bob's `mesh::make_thread`).
pub fn thread_mesh(r0: f64, r1: f64, pitch: f64, height: f64, segs: usize, rings: usize) -> Geometry {
    let segs = segs.max(3);
    let rings = rings.max(1);
    let mut g = Geometry::new();
    let mut positions: Vec<Vec3> = Vec::with_capacity((rings + 1) * segs);
    for i in 0..=rings {
        let z = i as f64 / rings as f64 * height;
        let fade = (z.min(height - z) / (pitch * 0.35)).clamp(0.0, 1.0);
        for j in 0..segs {
            let f = j as f64 / segs as f64;
            let a = std::f64::consts::TAU * f;
            let mut ph = z / pitch - f;
            ph -= ph.floor();
            let w = ((ph - 0.12).min(0.88 - ph) / 0.32).clamp(0.0, 1.0);
            let r = r0 + (r1 - r0) * w * fade;
            positions.push(Vec3::new((r * a.cos()) as f32, (r * a.sin()) as f32, z as f32));
        }
    }
    let at = |i: usize, j: usize| positions[i * segs + j % segs];
    for i in 0..rings {
        for j in 0..segs {
            let (p0, p1, p2, p3) = (
                at(i, j),
                at(i, j + 1),
                at(i + 1, j + 1),
                at(i + 1, j),
            );
            // Split along the shorter diagonal, as Sculta does.
            if p0.distance_squared(p2) <= p1.distance_squared(p3) {
                push_flat_triangle(&mut g, p0, p1, p2);
                push_flat_triangle(&mut g, p0, p2, p3);
            } else {
                push_flat_triangle(&mut g, p1, p2, p3);
                push_flat_triangle(&mut g, p1, p3, p0);
            }
        }
    }
    // Caps.
    for (ring, z, sign) in [(0usize, 0.0f32, -1.0f32), (rings, height as f32, 1.0f32)] {
        let center = Vec3::new(0.0, 0.0, z);
        for j in 0..segs {
            let a = at(ring, j);
            let b = at(ring, j + 1);
            if sign < 0.0 {
                push_flat_triangle(&mut g, center, b, a);
            } else {
                push_flat_triangle(&mut g, center, a, b);
            }
        }
    }
    g.smooth_normals(35.0);
    g
}

/// The characters of Sculta's 5x7 text font, and each one's 7 rows (top
/// first), 5 bits a row (left in the high bit), stored as 48 + bits.
pub const FONT_CHARS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._:";
const FONT: &str = ">AAOAAANAANAAN?@@@@@?NAAAAANO@@N@@OO@@N@@@?@@GAA>AAAOAAAO44444O7222BB<ABDHDBA@@@@@@OAKEEAAAAIECAAA>AAAAA>NAAN@@@>AAAEB=NAANDBA?@@>11NO444444AAAAAA>AAAAA:4AAAEEKAAA:4:AAAA:4444O1248@O>ACEIA>4<4444>>A168@ON11>11NBBBO222O@N11A>>@NAAA>O124888>AA>AA>>AA?11>000O00000000<<000000O0440440";

/// Where byte `b` (upper-cased) is in `FONT_CHARS`, or 99 for a byte not there.
pub fn glyph(b: u8) -> usize {
    let u = if b.is_ascii_lowercase() { b - 32 } else { b };
    FONT_CHARS.as_bytes().iter().position(|x| *x == u).unwrap_or(99)
}

/// Sculta's text3d: each row run of a glyph a box, a cell (`size` / 7) high
/// less a 4% gap, `depth` deep on z = 0, glyphs 6 cells apart, centred.
pub fn text3d_mesh(text: &str, size: f64, depth: f64) -> Geometry {
    let cell = size / 7.0;
    let mut gx = (cell - text.len() as f64 * cell * 6.0) * 0.5;
    let mut out = Geometry::new();
    for ch in text.bytes() {
        let k = glyph(ch);
        for r in 0..7 {
            if k >= 99 {
                break;
            }
            let bits = FONT
                .as_bytes()
                .get(k * 7 + r)
                .map(|b| *b as usize - 48)
                .unwrap_or(0);
            let mut c = 0usize;
            while c < 5 {
                let a = c;
                while c < 5 && bits & (16usize >> c) != 0 {
                    c += 1;
                }
                if c > a {
                    let w = (c - a) as f64;
                    let p = Vec3::new(
                        (gx + (a as f64 + w * 0.5) * cell) as f32,
                        ((3.0 - r as f64) * cell) as f32,
                        (depth * 0.5) as f32,
                    );
                    let mut b = box_mesh(w * cell - cell * 0.04, cell * 0.96, depth, None);
                    b.transform(Mat4::from_translation(p));
                    out.append(&b);
                } else {
                    c += 1;
                }
            }
        }
        gx += cell * 6.0;
    }
    out
}

// ---------------------------------------------------------------- terrain

/// A hash of a lattice point to 0..1 (Bob's `hash3`).
fn hash3(x: i64, y: i64, z: i64) -> f64 {
    let mut h =
        (x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663) ^ z.wrapping_mul(83492791)) as u64;
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    (h & 0xFF_FFFF) as f64 / 16_777_216.0
}

fn smooth_t(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

/// Value noise and its gradient at p (Bob's `value_noise`).
fn value_noise(p: Vec3) -> (f64, Vec3) {
    let (px, py, pz) = (p.x as f64, p.y as f64, p.z as f64);
    let (xi, yi, zi) = (px.floor(), py.floor(), pz.floor());
    let (tx, ty, tz) = (px - xi, py - yi, pz - zi);
    let (fx, fy, fz) = (smooth_t(tx), smooth_t(ty), smooth_t(tz));
    let (x, y, z) = (xi as i64, yi as i64, zi as i64);
    let c000 = hash3(x, y, z);
    let c100 = hash3(x + 1, y, z);
    let c010 = hash3(x, y + 1, z);
    let c110 = hash3(x + 1, y + 1, z);
    let c001 = hash3(x, y, z + 1);
    let c101 = hash3(x + 1, y, z + 1);
    let c011 = hash3(x, y + 1, z + 1);
    let c111 = hash3(x + 1, y + 1, z + 1);
    let k1 = c100 - c000;
    let k2 = c010 - c000;
    let k3 = c001 - c000;
    let k4 = c110 - c010 - k1;
    let k5 = c011 - c001 - k2;
    let k6 = c101 - c001 - k1;
    let k7 = c111 - c011 - c101 + c001 - k4;
    let v = c000
        + k1 * fx
        + k2 * fy
        + k3 * fz
        + k4 * fx * fy
        + k5 * fy * fz
        + k6 * fz * fx
        + k7 * fx * fy * fz;
    let g = Vec3::new(
        (6.0 * tx * (1.0 - tx) * (k1 + k4 * fy + k6 * fz + k7 * fy * fz)) as f32,
        (6.0 * ty * (1.0 - ty) * (k2 + k4 * fx + k5 * fz + k7 * fx * fz)) as f32,
        (6.0 * tz * (1.0 - tz) * (k3 + k5 * fy + k6 * fx + k7 * fx * fy)) as f32,
    );
    (v, g)
}

/// Heightfield value at (x, y) in noise units: eroded fbm (slopes damp the
/// finer octaves, as in Quilez's terrain) or a ridged multifractal.
fn terrain_h(x: f64, y: f64, z: f64, oct: usize, ridged: f64) -> f64 {
    let (mut s, mut a, mut w) = (0.0, 0.5, 1.0);
    let mut g = Vec3::ZERO;
    let (mut px, mut py) = (x, y);
    for _ in 0..oct {
        let (n, dn) = value_noise(Vec3::new(px as f32, py as f32, z as f32));
        let r = 1.0 - (2.0 * n - 1.0).abs();
        let r = r * r * w;
        w = (r * 2.0).clamp(0.0, 1.0);
        g += dn * a as f32;
        s += a * (ridged * r
            + (1.0 - ridged) * (2.0 * n - 1.0) / (1.0 + (g.x * g.x + g.y * g.y) as f64));
        let qx = px * 1.6 - py * 1.2 + 3.1;
        py = px * 1.2 + py * 1.6 + 7.7;
        px = qx;
        a *= 0.5;
    }
    s
}

fn smooth_step(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Watertight heightfield solid over [-sx/2, sx/2] x [-sy/2, sy/2], peaks at
/// `height`, flat ground at z = 0 and a thin base below. `falloff` (fraction of
/// the size) fades the relief to flat ground at the edges; `flat` = (x, y, r)
/// carves a shallow basin. `feature` is the noise feature size (0: 30% of the
/// long side). `res` is the grid resolution along the long side.
#[allow(clippy::too_many_arguments)]
pub fn terrain_mesh(
    sx: f64,
    sy: f64,
    height: f64,
    res: usize,
    seed: f64,
    oct: usize,
    ridged: f64,
    falloff: f64,
    feature: f64,
    flat: Vec3,
) -> Geometry {
    let long = sx.max(sy);
    let nx = ((res as f64 * sx / long).round() as usize).max(2);
    let ny = ((res as f64 * sy / long).round() as usize).max(2);
    let f = if feature > 0.0 { feature } else { long * 0.3 };
    let dip = if flat.z as f64 > 0.0 { height * 0.03 } else { 0.0 };
    let zb = -dip - height * 0.005;
    let w = nx + 3;
    let mut verts: Vec<Vec3> = Vec::with_capacity(w * (ny + 1));
    let (mut lo, mut hi) = (1e300f64, -1e300f64);
    for k in 0..w * (ny + 1) {
        let i = k % w;
        // The two points past the profile close the row's loop at the base.
        let ix = if i > nx {
            if i == nx + 1 { nx } else { 0 }
        } else {
            i
        };
        let x = sx * (ix as f64 / nx as f64 - 0.5);
        let y = sy * ((k / w) as f64 / ny as f64 - 0.5);
        let h = if i > nx {
            zb
        } else {
            terrain_h(x / f + 0.37, y / f + 0.61, seed * 3.71 + 0.5, oct, ridged)
        };
        if i <= nx {
            lo = lo.min(h);
            hi = hi.max(h);
        }
        verts.push(Vec3::new(x as f32, y as f32, h as f32));
    }
    for k in 0..verts.len() {
        if k % w <= nx {
            let p = verts[k];
            let mut h = ((p.z as f64 - lo) / (hi - lo).max(1e-9)).max(0.0);
            h = h * h.sqrt() * height;
            let d = (sx * 0.5 - p.x.abs() as f64).min(sy * 0.5 - p.y.abs() as f64)
                / (falloff * long).max(1e-12);
            h *= smooth_step(0.0, 1.0, d);
            let d = (((p.x - flat.x) as f64).powi(2) + ((p.y - flat.y) as f64).powi(2)).sqrt()
                / (flat.z as f64).max(1e-12);
            let b = dip * (1.0 - d * d).max(0.0);
            verts[k].z = ((h + b) * smooth_step(1.0, 2.0, d) - b) as f32;
        }
    }
    let mut faces: Vec<Vec<u32>> = Vec::new();
    for k in 0..w {
        for j in 0..ny {
            let a = (j * w + k) as u32;
            let b = (j * w + (k + 1) % w) as u32;
            faces.push(vec![a, b, b + w as u32, a + w as u32]);
        }
    }
    // The two end caps: each row's closed loop as one polygon.
    let top = (ny * w) as u32;
    let mut first: Vec<u32> = Vec::with_capacity(w);
    let mut last: Vec<u32> = Vec::with_capacity(w);
    for k in 0..w {
        first.push((w - 1 - k) as u32);
        last.push(top + k as u32);
    }
    faces.push(first);
    faces.push(last);

    let mut geometry = Geometry::new();
    for p in &verts {
        geometry.positions.push(*p);
        geometry.normals.push(Vec3::ZERO);
    }
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    for face in &faces {
        triangulate_face(&geometry.positions, face, &mut triangles);
    }
    for t in triangles {
        geometry.indices.extend_from_slice(&t);
    }
    geometry.flat_normals();
    geometry.smooth_normals(70.0);
    geometry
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
    fn stats_report_surface_area_and_where_a_leak_is() {
        // A 2x4x6 box: 2*(2*4 + 2*6 + 4*6) = 88 square metres, no leak.
        let s = box_mesh(2.0, 4.0, 6.0, None).stats();
        assert!((s.surface_area - 88.0).abs() < 1e-5, "area {}", s.surface_area);
        // The merged API is `open_at: Option<Vec3>` (the model lane's type):
        // `None` says watertight, so there is no zero sentinel to confuse with
        // a real leak at the origin.
        assert_eq!(s.open_at, None);

        // One triangle: half a square metre, three boundary edges, and the
        // leak sits on the first edge in sorted order, (0, 1).
        let mut g = Geometry::new();
        g.positions = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
        g.normals = vec![Vec3::Z; 3];
        g.indices = vec![0, 1, 2];
        let s = g.stats();
        assert!((s.surface_area - 0.5).abs() < 1e-6, "area {}", s.surface_area);
        assert_eq!(s.boundary_edges, 3);
        assert_eq!(s.open_at, Some(Vec3::new(0.5, 0.0, 0.0)));
    }

    #[test]
    fn box_z0_places_the_bottom() {
        let s = box_mesh(1.0, 1.0, 2.0, Some(0.5)).stats();
        assert!((s.bbox_min.z - 0.5).abs() < 1e-6);
        assert!((s.bbox_max.z - 2.5).abs() < 1e-6);
    }

    #[test]
    fn stats_report_surface_area() {
        // A 2 x 4 x 6 box: 2 * (8 + 12 + 24).
        let s = box_mesh(2.0, 4.0, 6.0, None).stats();
        assert!((s.surface_area - 88.0).abs() < 1e-4, "{}", s.surface_area);
        // A faceted unit sphere is close to 4 pi.
        let sphere = sphere_mesh(1.0, 32, None).stats();
        let expected = 4.0 * std::f64::consts::PI;
        assert!(
            (sphere.surface_area - expected).abs() / expected < 0.05,
            "sphere area {}",
            sphere.surface_area
        );
        // Scaling by 2 scales the area by 4.
        let mut g = box_mesh(1.0, 1.0, 1.0, None);
        g.transform(Mat4::from_scale(Vec3::splat(2.0)));
        assert!((g.stats().surface_area - 24.0).abs() < 1e-4, "{}", g.stats().surface_area);
    }

    #[test]
    fn terrain_is_a_watertight_heightfield() {
        let g = terrain_mesh(10.0, 6.0, 1.0, 32, 0.0, 6, 0.0, 0.1, 0.0, Vec3::ZERO);
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        assert!(s.volume > 0.0, "volume {}", s.volume);
        // It spans the requested footprint, peaks near `height` and keeps a base.
        assert!((s.bbox_min.x + 5.0).abs() < 1e-4 && (s.bbox_max.x - 5.0).abs() < 1e-4, "{s:?}");
        assert!((s.bbox_min.y + 3.0).abs() < 1e-4 && (s.bbox_max.y - 3.0).abs() < 1e-4, "{s:?}");
        assert!(s.bbox_max.z > 0.5 && s.bbox_max.z <= 1.0 + 1e-4, "{s:?}");
        assert!(s.bbox_min.z < 0.0);
        // The highest point sits on the surface, and the same seed gives the same shape.
        let again = terrain_mesh(10.0, 6.0, 1.0, 32, 0.0, 6, 0.0, 0.1, 0.0, Vec3::ZERO);
        assert_eq!(g.stats().volume, again.stats().volume);
        // A flat basin carves a dip below the ground at its centre.
        let centre_z = |g: &Geometry| {
            let mut best = (f32::MAX, 0.0f32);
            for p in &g.positions {
                let d = p.x * p.x + p.y * p.y;
                if d < best.0 {
                    best = (d, p.z);
                }
            }
            best.1
        };
        let plain = centre_z(&g);
        assert!(plain >= 0.0, "{plain}");
        let basin = terrain_mesh(10.0, 6.0, 1.0, 32, 0.0, 6, 0.0, 0.1, 0.0, Vec3::new(0.0, 0.0, 2.0));
        assert!(centre_z(&basin) < 0.0, "{}", centre_z(&basin));
        assert!(basin.stats().watertight());
    }

    #[test]
    fn stats_point_at_where_a_mesh_is_open() {
        // A single triangle: three boundary edges, so it is open, and the leak
        // location is the middle of its first edge.
        let mut g = Geometry::new();
        g.positions = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
        g.normals = vec![Vec3::Z; 3];
        g.indices = vec![0, 1, 2];
        let s = g.stats();
        assert!(!s.watertight());
        assert_eq!(s.open_at, Some(Vec3::new(0.5, 0.0, 0.0)));
        // A closed box has none.
        assert_eq!(box_mesh(1.0, 1.0, 1.0, None).stats().open_at, None);
    }

    #[test]
    fn box_uv_picks_the_dominant_normal_axis() {
        let p = Vec3::new(1.0, 2.0, 3.0);
        assert_eq!(box_uv(p, Vec3::Z), Vec2::new(1.0, 2.0));
        assert_eq!(box_uv(p, -Vec3::Z), Vec2::new(1.0, 2.0));
        assert_eq!(box_uv(p, Vec3::X), Vec2::new(2.0, 3.0));
        assert_eq!(box_uv(p, Vec3::Y), Vec2::new(1.0, 3.0));
        // Ties go to the earlier axis, so a zero normal maps on z.
        assert_eq!(box_uv(p, Vec3::ZERO), Vec2::new(1.0, 2.0));
    }

    #[test]
    fn primitives_carry_uvs_parallel_to_their_positions() {
        let meshes = [
            box_mesh(1.0, 2.0, 3.0, None),
            cylinder_mesh(0.5, 1.0, 12, None),
            sphere_mesh(0.5, 12, None),
            torus_mesh(1.0, 0.25, 12, 8),
            icosphere_mesh(0.5, 1),
        ];
        for g in meshes {
            assert!(g.has_uvs(), "a primitive without uvs");
            assert_eq!(g.uvs.len(), g.positions.len());
        }
    }

    #[test]
    fn uvs_survive_append_and_flatten_but_not_a_missing_side() {
        let mut a = box_mesh(1.0, 1.0, 1.0, None);
        let b = box_mesh(1.0, 1.0, 1.0, Some(1.0));
        a.append(&b);
        assert_eq!(a.uvs.len(), a.positions.len());

        let mut bare = box_mesh(1.0, 1.0, 1.0, None);
        bare.uvs.clear();
        let mut c = box_mesh(1.0, 1.0, 1.0, None);
        c.append(&bare);
        assert!(c.uvs.is_empty(), "one side without uvs drops them");

        let mut flat = box_mesh(1.0, 1.0, 1.0, None);
        let corner_uv = flat.uvs[0];
        flat.flat_normals();
        assert_eq!(flat.uvs.len(), flat.positions.len());
        // A corner keeps its original uv through the split.
        assert_eq!(flat.uvs[0], corner_uv);
    }

    #[test]
    fn ensure_uvs_fills_a_bare_mesh() {
        let mut g = box_mesh(1.0, 1.0, 1.0, None);
        let expected = g.uvs.clone();
        g.uvs.clear();
        g.ensure_uvs();
        assert_eq!(g.uvs, expected);
        // Idempotent: a mesh that has them is untouched.
        let again = g.uvs.clone();
        g.ensure_uvs();
        assert_eq!(g.uvs, again);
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
    fn sweep_follows_a_path_with_a_mitre() {
        // A square profile 0.2 x 0.2 along an L path of length 2: the mitred
        // joint keeps the cross-section, so the volume is area x length.
        let profile = [(-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1)];
        let path = [Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 1.0)];
        let g = sweep_mesh(&path, &profile, &[1.0], 0.0, false, true);
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        assert!((s.volume - 0.08).abs() < 1e-4, "volume {}", s.volume);
        // Tapering to half at the far end removes material.
        let tapered = sweep_mesh(&path, &profile, &[1.0, 0.5], 0.0, false, true);
        assert!(tapered.stats().watertight());
        assert!(tapered.stats().volume < s.volume);
        // A closed path is a ring: one through-hole.
        let ring = [
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::new(-0.5, 0.0, 0.0),
            Vec3::new(0.0, -0.5, 0.0),
        ];
        let g = sweep_mesh(&ring, &profile, &[1.0], 0.0, true, true);
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.genus, Some(1));
        // Too few points makes nothing.
        assert_eq!(sweep_mesh(&path, &[(0.0, 0.0), (1.0, 0.0)], &[1.0], 0.0, false, true).triangle_count(), 0);
    }

    #[test]
    fn thread_is_a_watertight_screw() {
        let g = thread_mesh(0.3, 0.345, 0.09, 0.27, 32, 24);
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        assert!((s.bbox_min.z - 0.0).abs() < 1e-5 && (s.bbox_max.z - 0.27).abs() < 1e-5, "{s:?}");
        assert!(s.bbox_max.x <= 0.345 + 1e-4, "{s:?}");
        // Between the minor and the major cylinder.
        let low = std::f64::consts::PI * 0.3 * 0.3 * 0.27;
        let high = std::f64::consts::PI * 0.345 * 0.345 * 0.27;
        assert!(s.volume > low && s.volume < high, "volume {} not in {low}..{high}", s.volume);
    }

    #[test]
    fn text3d_builds_one_box_per_row_run() {
        assert!(glyph(b'A') < 99);
        assert_eq!(glyph(b'a'), glyph(b'A'));
        assert_eq!(glyph(b'!'), 99);
        let g = text3d_mesh("B", 7.0, 0.1);
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        // 7 units tall (one cell per unit), 5 wide, 0.1 deep; runs are a cell
        // wide less a 4% gap, so the extents stop half a gap short.
        assert!((s.bbox_max.z - s.bbox_min.z - 0.1).abs() < 1e-5);
        assert!((s.bbox_min.x + 2.48).abs() < 1e-2 && (s.bbox_max.x - 2.48).abs() < 1e-2, "{s:?}");
        assert!((s.bbox_min.y + 3.48).abs() < 1e-2 && (s.bbox_max.y - 3.48).abs() < 1e-2, "{s:?}");
        // A space adds no geometry; two letters are two sets of boxes.
        let two = text3d_mesh("AB", 7.0, 0.1).stats();
        assert!(two.watertight());
        assert!(text3d_mesh(" ", 7.0, 0.1).triangle_count() == 0);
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
