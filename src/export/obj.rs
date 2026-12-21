//! Wavefront OBJ export, with normals, in Bob coordinates (Z up, metres).

use crate::eval::Part;

/// Write parts as one OBJ text: one `o` group per part, `v`/`vn`/`f v//vn`.
pub fn export_obj(parts: &[Part]) -> String {
    let mut out = String::from("# bobeRS OBJ export\n");
    let mut vertex_offset = 1usize;
    let mut normal_offset = 1usize;
    for (index, part) in parts.iter().enumerate() {
        out.push_str(&format!("o {}\n", part.display_name(index)));
        for position in &part.geometry.positions {
            out.push_str(&format!("v {} {} {}\n", num(position.x), num(position.y), num(position.z)));
        }
        for normal in &part.geometry.normals {
            out.push_str(&format!("vn {} {} {}\n", num(normal.x), num(normal.y), num(normal.z)));
        }
        for triangle in part.geometry.indices.chunks_exact(3) {
            let a = vertex_offset + triangle[0] as usize;
            let b = vertex_offset + triangle[1] as usize;
            let c = vertex_offset + triangle[2] as usize;
            let na = normal_offset + triangle[0] as usize;
            let nb = normal_offset + triangle[1] as usize;
            let nc = normal_offset + triangle[2] as usize;
            out.push_str(&format!("f {a}//{na} {b}//{nb} {c}//{nc}\n"));
        }
        vertex_offset += part.geometry.positions.len();
        normal_offset += part.geometry.normals.len();
    }
    out
}

/// Compact float formatting: `0.5`, `1`, `-2.25`.
fn num(value: f32) -> String {
    if value == 0.0 {
        return "0".to_string();
    }
    let text = format!("{value:.6}");
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::Material;
    use crate::geom;

    #[test]
    fn writes_vertices_normals_and_faces() {
        let parts = vec![Part {
            name: Some("box".into()),
            geometry: geom::box_mesh(1.0, 1.0, 1.0, None),
            material: Material::default(),
            group: None,
            shared: None,
        }];
        let text = export_obj(&parts);
        assert!(text.contains("o box\n"));
        assert_eq!(text.lines().filter(|l| l.starts_with("v ")).count(), 24);
        assert_eq!(text.lines().filter(|l| l.starts_with("vn ")).count(), 24);
        assert_eq!(text.lines().filter(|l| l.starts_with("f ")).count(), 12);
        assert!(text.contains("f 1//1 2//2 3//3"));
    }

    #[test]
    fn offsets_faces_for_the_second_object() {
        let parts = vec![
            Part { name: Some("a".into()), geometry: geom::box_mesh(1.0, 1.0, 1.0, None), material: Material::default(), group: None, shared: None },
            Part { name: Some("b".into()), geometry: geom::box_mesh(1.0, 1.0, 1.0, None), material: Material::default(), group: None, shared: None },
        ];
        let text = export_obj(&parts);
        // The second box starts at vertex 25.
        let second = text.split("o b\n").nth(1).unwrap();
        assert!(second.lines().any(|l| l.starts_with("f 25//25")), "{second}");
    }
}
