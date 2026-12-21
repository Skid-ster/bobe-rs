//! OBJ and STL mesh import, Bob's `load("file.obj")` and `bobers inspect`.
//!
//! The readers follow Bob's `load_mesh` (`src/cli.rt`): OBJ takes `v` and `f`
//! lines (a face token may be `v`, `v/vt`, `v//vn` or `v/vt/vn`, and a negative
//! index counts from the end), STL takes binary records or ASCII `vertex`
//! lines, vertices are welded at `1e-6 * max(1, bbox diagonal)`, and degenerate
//! faces are dropped. As in Bob, normals in the file are ignored: the loaded
//! mesh is flat-shaded until a script asks for `smooth()`.

use std::collections::HashMap;

use glam::Vec3;

use crate::geom::{self, Geometry};

/// The weld resolution Bob uses: a micron at model scale, scaled up with the
/// part so a large model does not weld apart.
fn weld_eps(positions: &[Vec3]) -> f32 {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for position in positions {
        lo = lo.min(*position);
        hi = hi.max(*position);
    }
    if positions.is_empty() {
        return 1e-6;
    }
    let diagonal = (hi - lo).length() as f64;
    1e-6 * diagonal.max(1.0) as f32
}

/// Read an OBJ or STL mesh from `path`, by its extension (ignoring case).
pub fn load_mesh(path: &str) -> Result<Geometry, String> {
    let data = std::fs::read(path).map_err(|e| format!("reading {path}: {e}"))?;
    let lower = path.to_ascii_lowercase();
    let (verts, faces) = if lower.ends_with(".stl") {
        read_stl(&data)
    } else if lower.ends_with(".obj") {
        read_obj(&data)
    } else {
        return Err(format!("unsupported mesh format: {path}"));
    };
    finish(verts, faces, path)
}

/// A polygon soup checked, welded and turned into a flat-shaded triangle mesh.
fn finish(mut verts: Vec<Vec3>, faces: Vec<Vec<u32>>, path: &str) -> Result<Geometry, String> {
    for v in &verts {
        if !(v.x.is_finite() && v.y.is_finite() && v.z.is_finite()) {
            return Err(format!("{path}: vertex coordinates must be finite numbers"));
        }
    }
    let n = verts.len();
    if faces.iter().any(|f| f.iter().any(|&i| i as usize >= n)) {
        return Err(format!("{path}: a face refers to a missing vertex"));
    }
    let (remap, welded) = weld(&verts, weld_eps(&verts));
    verts = welded;
    // The welded faces, with repeats next to each other and spikes dropped,
    // as Bob's weld does.
    let mut cleaned: Vec<Vec<u32>> = Vec::with_capacity(faces.len());
    for face in &faces {
        let mut out: Vec<u32> = Vec::with_capacity(face.len());
        for &i in face {
            let r = remap[i as usize];
            if out.last() != Some(&r) {
                out.push(r);
            }
        }
        while out.len() > 1 && out[0] == out[out.len() - 1] {
            out.pop();
        }
        if out.len() >= 3 {
            cleaned.push(out);
        }
    }
    let mut geometry = Geometry::new();
    for face in &cleaned {
        let mut triangles: Vec<[u32; 3]> = Vec::new();
        triangulate(&verts, face, &mut triangles);
        for [a, b, c] in triangles {
            let (pa, pb, pc) = (verts[a as usize], verts[b as usize], verts[c as usize]);
            let normal = (pb - pa).cross(pc - pa).normalize_or_zero();
            let base = geometry.positions.len() as u32;
            geometry.positions.extend_from_slice(&[pa, pb, pc]);
            geometry.normals.extend_from_slice(&[normal, normal, normal]);
            geometry.indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }
    Ok(geometry)
}

/// Weld positions within `eps`: `(remap, welded)`.
fn weld(positions: &[Vec3], eps: f32) -> (Vec<u32>, Vec<Vec3>) {
    let cell = |p: Vec3| {
        [
            (p.x / eps).floor() as i64,
            (p.y / eps).floor() as i64,
            (p.z / eps).floor() as i64,
        ]
    };
    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    let mut welded: Vec<Vec3> = Vec::new();
    let mut remap: Vec<u32> = Vec::with_capacity(positions.len());
    for &position in positions {
        let [x, y, z] = cell(position);
        let mut found = u32::MAX;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(ids) = grid.get(&[x + dx, y + dy, z + dz]) {
                        for &id in ids {
                            if (welded[id as usize] - position).length_squared() <= eps * eps {
                                found = id;
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        if found == u32::MAX {
            found = welded.len() as u32;
            welded.push(position);
            grid.entry(cell(position)).or_default().push(found);
        }
        remap.push(found);
    }
    (remap, welded)
}

/// Triangulate a face by ear clipping in its dominant plane; the triangles
/// keep the face's winding.
fn triangulate(positions: &[Vec3], face: &[u32], out: &mut Vec<[u32; 3]>) {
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
    let flat: Vec<(f64, f64)> =
        face.iter().map(|&i| (axis(positions[i as usize], u) as f64, axis(positions[i as usize], v) as f64)).collect();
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
    for triangle in geom::triangulate_polygon(&ordered) {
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

/// A number from a word, or None.
fn num(word: &str) -> Option<f64> {
    word.parse::<f64>().ok()
}

/// The numbers among a line's words after the first (Bob's `line_nums`).
fn line_nums(words: &[&str]) -> Vec<f64> {
    words.iter().skip(1).filter_map(|w| num(w)).collect()
}

/// OBJ text into a polygon soup: `v` positions and `f` faces.
fn read_obj(data: &[u8]) -> (Vec<Vec3>, Vec<Vec<u32>>) {
    let text = String::from_utf8_lossy(data);
    let mut verts: Vec<Vec3> = Vec::new();
    let mut faces: Vec<Vec<u32>> = Vec::new();
    for line in text.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.len() < 2 {
            continue;
        }
        if words[0] == "v" {
            let xs = line_nums(&words);
            if xs.len() >= 3 {
                verts.push(Vec3::new(xs[0] as f32, xs[1] as f32, xs[2] as f32));
            }
        } else if words[0] == "f" {
            let mut face: Vec<u32> = Vec::new();
            for token in &words[1..] {
                let first = token.split('/').next().unwrap_or(token);
                if let Ok(i) = first.parse::<i64>() {
                    let index = if i < 0 { verts.len() as i64 + i } else { i - 1 };
                    if index >= 0 && index <= u32::MAX as i64 {
                        face.push(index as u32);
                    }
                }
            }
            if face.len() >= 3 {
                faces.push(face);
            }
        }
    }
    (verts, faces)
}

/// The little-endian word at `i`, or 0 where the bytes run out.
fn read_u32(bytes: &[u8], i: usize) -> u32 {
    if i + 4 > bytes.len() {
        return 0;
    }
    u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap())
}

/// An f32 from its bits, widened; a NaN reads as 0 (Bob's `wide_f32`).
fn wide_f32(bits: u32) -> f32 {
    let x = f32::from_bits(bits);
    if x.is_nan() { 0.0 } else { x }
}

/// STL bytes into a triangle soup: binary records when the header says so,
/// ASCII `vertex` lines otherwise, as Bob decides between them.
fn read_stl(data: &[u8]) -> (Vec<Vec3>, Vec<Vec<u32>>) {
    let mut verts: Vec<Vec3> = Vec::new();
    let mut faces: Vec<Vec<u32>> = Vec::new();
    let binary = data.len() >= 84
        && (!data.starts_with(b"solid") || 84 + 50 * read_u32(data, 80) as usize == data.len());
    if binary {
        // A header may claim more faces than the file holds; read the ones it has.
        let claimed = read_u32(data, 80) as usize;
        let n = claimed.min((data.len() - 84) / 50);
        for i in 0..n {
            let base = 84 + i * 50 + 12;
            let mut face = Vec::with_capacity(3);
            for k in 0..3 {
                let o = base + k * 12;
                face.push(verts.len() as u32);
                verts.push(Vec3::new(
                    wide_f32(read_u32(data, o)),
                    wide_f32(read_u32(data, o + 4)),
                    wide_f32(read_u32(data, o + 8)),
                ));
            }
            faces.push(face);
        }
        return (verts, faces);
    }
    let text = String::from_utf8_lossy(data);
    let mut face: Vec<u32> = Vec::new();
    for line in text.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.is_empty() {
            continue;
        }
        if words[0].starts_with("vertex") {
            let xs = line_nums(&words);
            if xs.len() == 3 {
                face.push(verts.len() as u32);
                verts.push(Vec3::new(xs[0] as f32, xs[1] as f32, xs[2] as f32));
            }
        } else if words[0].starts_with("endloop") {
            faces.push(std::mem::take(&mut face));
        }
    }
    (verts, faces)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::obj;
    use crate::eval::Material;
    use crate::eval::Part;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("bobe-rs-import-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn obj_quads_and_negative_indices_load_a_closed_box() {
        // A unit box as 8 corners and 6 quads: outward winding, one face given
        // with negative indices and one token with texture/normal slots.
        let text = "\
# a box
v -0.5 -0.5 -0.5
v 0.5 -0.5 -0.5
v 0.5 0.5 -0.5
v -0.5 0.5 -0.5
v -0.5 -0.5 0.5
v 0.5 -0.5 0.5
v 0.5 0.5 0.5
v -0.5 0.5 0.5
vt 0 0
vn 0 0 1
f 4 3 2 1
f 5 6 7 8
f -8 -7 -3 -4
f 2/1/1 3/1/1 7/1/1 6/1/1
f 3 4 8 7
f 4 1 5 8
";
        let (verts, faces) = read_obj(text.as_bytes());
        assert_eq!(verts.len(), 8);
        assert_eq!(faces.len(), 6);
        let g = finish(verts, faces, "box.obj").unwrap();
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert_eq!(s.genus, Some(0));
        assert!((s.volume - 1.0).abs() < 1e-5, "volume {}", s.volume);
        assert_eq!(s.bbox_min, Vec3::splat(-0.5));
        assert_eq!(s.bbox_max, Vec3::splat(0.5));
    }

    #[test]
    fn obj_round_trips_our_own_export() {
        let parts = vec![Part {
            name: Some("box".into()),
            geometry: geom::box_mesh(1.0, 2.0, 3.0, None),
            material: Material::default(),
            group: None,
            shared: None,
        }];
        let text = obj::export_obj(&parts);
        let (verts, faces) = read_obj(text.as_bytes());
        let g = finish(verts, faces, "box.obj").unwrap();
        let s = g.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert!((s.volume - 6.0).abs() < 1e-4, "volume {}", s.volume);
        assert_eq!(s.bbox_min, Vec3::new(-0.5, -1.0, -1.5));
        assert_eq!(s.bbox_max, Vec3::new(0.5, 1.0, 1.5));
    }

    #[test]
    fn obj_concave_ngon_ear_clips() {
        // An L outline extruded into a slab, as one 6-gon cap plus walls.
        let outline = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)];
        let g = geom::prism_mesh(&outline, 0.0, 0.5);
        let parts = vec![Part {
            name: Some("l".into()),
            geometry: g,
            material: Material::default(),
            group: None,
            shared: None,
        }];
        let text = obj::export_obj(&parts);
        let (verts, faces) = read_obj(text.as_bytes());
        let loaded = finish(verts, faces, "l.obj").unwrap();
        let s = loaded.stats();
        assert!(s.watertight(), "{s:?}");
        assert!((s.volume - 1.5).abs() < 1e-4, "volume {}", s.volume);
    }

    #[test]
    fn ascii_stl_reads_vertex_lines() {
        let text = "\
solid tri
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 0 1 0
    endloop
  endfacet
endsolid tri
";
        let (verts, faces) = read_stl(text.as_bytes());
        assert_eq!(verts.len(), 3);
        assert_eq!(faces.len(), 1);
        let g = finish(verts, faces, "tri.stl").unwrap();
        assert_eq!(g.triangle_count(), 1);
        // A single triangle is open.
        assert!(!g.stats().watertight());
    }

    #[test]
    fn binary_stl_reads_50_byte_records() {
        let mut bytes = vec![0u8; 80];
        bytes[0..5].copy_from_slice(b"solid"); // a binary file may still say solid
        bytes.extend_from_slice(&1u32.to_le_bytes());
        let mut record = Vec::new();
        record.extend_from_slice(&[0.0f32; 3].map(|x| x.to_le_bytes()).concat());
        for corner in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            record.extend_from_slice(&corner.map(|x| x.to_le_bytes()).concat());
        }
        record.extend_from_slice(&[0u8; 2]);
        bytes.extend_from_slice(&record);
        let (verts, faces) = read_stl(&bytes);
        assert_eq!(verts.len(), 3);
        assert_eq!(faces, vec![vec![0, 1, 2]]);
        assert_eq!(verts[1], Vec3::new(1.0, 0.0, 0.0));
    }

    #[test]
    fn load_mesh_reads_files_and_rejects_bad_input() {
        let path = scratch("tri.obj");
        std::fs::write(&path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        let g = load_mesh(path.to_str().unwrap()).unwrap();
        assert_eq!(g.triangle_count(), 1);
        assert_eq!(g.vertex_count(), 3);

        let missing = load_mesh("no such file.obj").unwrap_err();
        assert!(missing.contains("reading no such file.obj"), "{missing}");

        let bad_ext = scratch("mesh.ply");
        std::fs::write(&bad_ext, b"ply").unwrap();
        assert!(load_mesh(bad_ext.to_str().unwrap()).unwrap_err().contains("unsupported mesh format"));

        let bad_face = scratch("bad.obj");
        std::fs::write(&bad_face, "v 0 0 0\nv 1 0 0\nf 1 2 9\n").unwrap();
        let error = load_mesh(bad_face.to_str().unwrap()).unwrap_err();
        assert!(error.contains("a face refers to a missing vertex"), "{error}");

        let nan = scratch("nan.obj");
        std::fs::write(&nan, "v 0 0 nan\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        let error = load_mesh(nan.to_str().unwrap()).unwrap_err();
        assert!(error.contains("finite numbers"), "{error}");
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    #[test]
    fn weld_joins_close_points_and_scales_with_the_model() {
        let (remap, welded) = weld(&[Vec3::ZERO, Vec3::new(1e-7, 0.0, 0.0), Vec3::X], 1e-6);
        assert_eq!(remap, [0, 0, 1]);
        assert_eq!(welded.len(), 2);
        // A 1 km model welds at a metre-scale tolerance, as Bob's scaled eps does.
        let positions = [Vec3::ZERO, Vec3::new(500.0, 0.0, 0.0), Vec3::new(1000.0, 0.0, 0.0)];
        let eps = weld_eps(&positions);
        assert!((eps - 1e-3).abs() < 1e-9, "eps {eps}");
    }
}
