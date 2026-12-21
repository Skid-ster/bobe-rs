//! An equirectangular HDRI: the Radiance RGBE (`.hdr`) reader and the
//! environment-map lookup the renderer uses as its sky.

use glam::Vec3;

/// An equirectangular environment map: linear RGB, row-major, row 0 at the
/// zenith (+Z), column 0 at azimuth 0 (+X), wrapping around in longitude.
#[derive(Clone, Debug)]
pub struct EnvMap {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<Vec3>,
}

impl EnvMap {
    /// The map's coordinates for a direction: `u` around +Z from +X in
    /// `[0, 1)`, `v` from the zenith (0) to the nadir (1).
    pub fn coords(dir: Vec3) -> (f32, f32) {
        let d = dir.normalize_or_zero();
        let u = (d.y.atan2(d.x) / std::f32::consts::TAU + 0.5).rem_euclid(1.0);
        let v = d.z.clamp(-1.0, 1.0).acos() / std::f32::consts::PI;
        (u, v)
    }

    /// The map's linear radiance along `dir`, bilinear in the map (longitude
    /// wraps, latitude clamps), zero for an empty map.
    pub fn sample(&self, dir: Vec3) -> Vec3 {
        if self.width == 0 || self.height == 0 {
            return Vec3::ZERO;
        }
        let (u, v) = Self::coords(dir);
        let x = u * self.width as f32 - 0.5;
        // Latitude clamps at the poles (the first and last row are the caps);
        // longitude wraps.
        let y = (v * self.height as f32 - 0.5).clamp(0.0, self.height as f32 - 1.0);
        let x0 = x.floor();
        let y0 = y.floor();
        let fx = x - x0;
        let fy = y - y0;
        let x0 = (x0 as isize).rem_euclid(self.width as isize) as usize;
        let x1 = (x0 + 1) % self.width;
        let y0 = y0 as usize;
        let y1 = (y0 + 1).min(self.height - 1);
        let at = |x: usize, y: usize| self.pixels[y * self.width + x];
        let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
        let bottom = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
        top * (1.0 - fy) + bottom * fy
    }
}

/// Read a Radiance `.hdr` file.
pub fn load(path: impl AsRef<std::path::Path>) -> Result<EnvMap, String> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&bytes).map_err(|message| format!("{}: {message}", path.display()))
}

/// Parse a Radiance RGBE image (new-style RLE scanlines, or flat RGBE).
pub fn parse(bytes: &[u8]) -> Result<EnvMap, String> {
    let mut at = 0usize;
    let line = |at: &mut usize| -> Option<String> {
        if *at >= bytes.len() {
            return None;
        }
        let start = *at;
        while *at < bytes.len() && bytes[*at] != b'\n' {
            *at += 1;
        }
        let text = String::from_utf8_lossy(&bytes[start..*at]).trim_end_matches('\r').to_string();
        *at += 1;
        Some(text)
    };
    let magic = line(&mut at).ok_or("empty file")?;
    if !magic.starts_with("#?") {
        return Err(format!("not a Radiance image (magic `{magic}`)"));
    }
    let mut format = String::new();
    loop {
        let header = line(&mut at).ok_or("truncated header")?;
        if header.is_empty() {
            break;
        }
        if let Some(value) = header.strip_prefix("FORMAT=") {
            format = value.to_string();
        }
    }
    if !format.is_empty() && format != "32-bit_rle_rgbe" {
        return Err(format!("unsupported FORMAT={format}"));
    }
    let resolution = line(&mut at).ok_or("missing resolution")?;
    let mut words = resolution.split_whitespace();
    let (first, first_n) = match (words.next(), words.next()) {
        (Some(axis), Some(n)) => (axis, n.parse::<usize>().map_err(|_| "bad resolution")?),
        _ => return Err(format!("bad resolution `{resolution}`")),
    };
    let (second, second_n) = match (words.next(), words.next()) {
        (Some(axis), Some(n)) => (axis, n.parse::<usize>().map_err(|_| "bad resolution")?),
        _ => return Err(format!("bad resolution `{resolution}`")),
    };
    if !first.starts_with(['-', '+']) || !second.starts_with(['-', '+']) {
        return Err(format!("bad resolution `{resolution}`"));
    }
    // The first axis is the row direction (usually -Y), the second the
    // columns (+X): the stored order is the row order.
    let (height, width) = (first_n, second_n);
    let flip_rows = first == "+Y";
    let flip_columns = second == "-X";

    let mut pixels = vec![Vec3::ZERO; width * height];
    for row in 0..height {
        let y = if flip_rows { height - 1 - row } else { row };
        if at + 4 <= bytes.len() && bytes[at] == 2 && bytes[at + 1] == 2 && (bytes[at + 2] & 0x80) == 0
        {
            let line_width = ((bytes[at + 2] as usize) << 8) | bytes[at + 3] as usize;
            if line_width != width {
                return Err(format!("scanline width {line_width} != {width}"));
            }
            at += 4;
            // Four channels, each run-length encoded.
            let mut rgba = vec![[0u8; 4]; width];
            for channel in 0..4 {
                let mut x = 0;
                while x < width {
                    let count = *bytes.get(at).ok_or("truncated scanline")? as usize;
                    at += 1;
                    if count > 128 {
                        let run = count - 128;
                        let value = *bytes.get(at).ok_or("truncated scanline")?;
                        at += 1;
                        for _ in 0..run {
                            if x < width {
                                rgba[x][channel] = value;
                                x += 1;
                            }
                        }
                    } else {
                        for _ in 0..count {
                            rgba[x][channel] = *bytes.get(at).ok_or("truncated scanline")?;
                            at += 1;
                            x += 1;
                        }
                    }
                }
            }
            for (x, texel) in rgba.iter().enumerate() {
                let x = if flip_columns { width - 1 - x } else { x };
                pixels[y * width + x] = rgbe_to_vec3(*texel);
            }
        } else {
            // Flat RGBE quads.
            for x in 0..width {
                let quad = bytes.get(at..at + 4).ok_or("truncated pixel data")?;
                at += 4;
                let x = if flip_columns { width - 1 - x } else { x };
                pixels[y * width + x] = rgbe_to_vec3([quad[0], quad[1], quad[2], quad[3]]);
            }
        }
    }
    Ok(EnvMap { width, height, pixels })
}

/// The shared-exponent RGBE triple as linear floats: `(r, g, b) * 2^(e-136)`.
fn rgbe_to_vec3([r, g, b, e]: [u8; 4]) -> Vec3 {
    if e == 0 {
        return Vec3::ZERO;
    }
    let scale = (2.0f32).powi(e as i32 - (128 + 8));
    Vec3::new(r as f32, g as f32, b as f32) * scale
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal Radiance file: header, resolution and flat RGBE rows.
    fn flat_file(rows: &[[[u8; 4]; 2]], height_axis: &str, column_axis: &str) -> Vec<u8> {
        let mut file = Vec::new();
        file.extend_from_slice(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n");
        file.extend_from_slice(format!("{height_axis} {height} {column_axis} 2\n", height = rows.len()).as_bytes());
        for row in rows {
            for texel in row {
                file.extend_from_slice(texel);
            }
        }
        file
    }

    #[test]
    fn rgbe_decodes_the_shared_exponent() {
        // The mantissas are in 1/256ths at e = 128: 128 is 0.5.
        let c = rgbe_to_vec3([128, 64, 32, 128]);
        assert!((c - Vec3::new(0.5, 0.25, 0.125)).length() < 1e-6, "{c:?}");
        // One step of e doubles, one below halves.
        assert!((rgbe_to_vec3([8, 4, 2, 129]) - Vec3::new(0.0625, 0.03125, 0.015625)).length() < 1e-6);
        assert!((rgbe_to_vec3([8, 4, 2, 127]) - Vec3::new(0.015625, 0.0078125, 0.00390625)).length() < 1e-6);
        // A zero exponent is black.
        assert_eq!(rgbe_to_vec3([255, 255, 255, 0]), Vec3::ZERO);
    }

    #[test]
    fn parses_a_flat_file_and_its_axis_order() {
        let rows = [
            [[128, 0, 0, 128], [0, 128, 0, 128]],
            [[0, 0, 128, 128], [128, 128, 128, 128]],
        ];
        // -Y +X: row 0 is the top, columns left to right.
        let map = parse(&flat_file(&rows, "-Y", "+X")).unwrap();
        assert_eq!((map.width, map.height), (2, 2));
        assert_eq!(map.pixels[0], Vec3::new(0.5, 0.0, 0.0));
        assert_eq!(map.pixels[1], Vec3::new(0.0, 0.5, 0.0));
        assert_eq!(map.pixels[2], Vec3::new(0.0, 0.0, 0.5));
        // +Y -X: rows and columns both flip.
        let map = parse(&flat_file(&rows, "+Y", "-X")).unwrap();
        assert_eq!(map.pixels[0], Vec3::new(0.5, 0.5, 0.5));
        assert_eq!(map.pixels[3], Vec3::new(0.5, 0.0, 0.0));
    }

    #[test]
    fn parses_new_style_rle_scanlines() {
        // One 4-pixel row, RLE: header 2,2,0,4 then four channels.
        let mut file = Vec::new();
        file.extend_from_slice(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 4\n");
        file.extend_from_slice(&[2, 2, 0, 4]);
        // R channel: a run of 4 bytes of 200.
        file.extend_from_slice(&[128 + 4, 200]);
        // G: two literals 10, 20 then a run of 2 of 30.
        file.extend_from_slice(&[2, 10, 20, 128 + 2, 30]);
        // B and E: runs.
        file.extend_from_slice(&[128 + 4, 5, 128 + 4, 129]);
        let map = parse(&file).unwrap();
        assert_eq!((map.width, map.height), (4, 1));
        // e = 129: the mantissas are doubled over their 1/256 scale.
        let scale = 2.0 / 256.0;
        assert_eq!(map.pixels[0], Vec3::new(200.0, 10.0, 5.0) * scale);
        assert_eq!(map.pixels[1], Vec3::new(200.0, 20.0, 5.0) * scale);
        assert_eq!(map.pixels[2], Vec3::new(200.0, 30.0, 5.0) * scale);
    }

    #[test]
    fn rejects_garbage() {
        assert!(parse(b"not an image").is_err());
        assert!(parse(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 2\n\x01\x02").is_err());
        assert!(parse(b"#?RADIANCE\nFORMAT=32-bit_rle_xyze\n\n-Y 2 +X 2\n").is_err());
    }

    #[test]
    fn lookup_follows_the_equirect_convention() {
        // A 4x2 map: columns are +X, +Y, -X, -Y at the equator; row 0 is up.
        let pixels = vec![
            Vec3::new(1.0, 0.0, 0.0), // up: red
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0), // down: blue
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let map = EnvMap { width: 4, height: 2, pixels };
        // Zenith is row 0, nadir row 1; the equator blends the two.
        assert!((map.sample(Vec3::Z) - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-5);
        assert!((map.sample(Vec3::NEG_Z) - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-5);
        let side = map.sample(Vec3::X);
        assert!((side.x - 0.5).abs() < 1e-5 && (side.z - 0.5).abs() < 1e-5, "{side:?}");
        // Longitude wraps: the last column is next to the first.
        let (u, v) = EnvMap::coords(Vec3::X);
        assert!((u - 0.5).abs() < 1e-5, "{u}");
        assert!((v - 0.5).abs() < 1e-5, "{v}");
    }
}
