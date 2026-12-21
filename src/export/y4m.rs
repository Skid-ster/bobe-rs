//! YUV4MPEG2 (.y4m) output for rendered animation frames: the raw video
//! format ffmpeg reads directly, so a preview can become an mp4 in one step.

use crate::render::{Image, Tonemap};

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `fps` as an exact-ish rational, e.g. 30 -> 30:1, 29.97 -> 2997:100.
fn ratio(fps: f64) -> (u32, u32) {
    let denominator = 1000u32;
    let numerator = (fps * denominator as f64).round().max(1.0) as u32;
    let divisor = gcd(numerator, denominator).max(1);
    (numerator / divisor, denominator / divisor)
}

/// Write frames as `C420mpeg2` y4m (limited-range BT.601, as SD video).
pub fn write_y4m(
    path: &str,
    images: &[Image],
    fps: f64,
    exposure: f32,
    tonemap: Tonemap,
) -> Result<(), String> {
    if images.is_empty() {
        return Err("y4m: no frames".into());
    }
    let (width, height) = (images[0].width, images[0].height);
    if width == 0 || height == 0 {
        return Err(format!("y4m: bad frame size {width}x{height}"));
    }
    let (num, den) = ratio(fps);
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(
        format!("YUV4MPEG2 W{width} H{height} F{num}:{den} Ip A1:1 C420mpeg2\n").as_bytes(),
    );
    let chroma_w = width.div_ceil(2);
    let chroma_h = height.div_ceil(2);
    for image in images {
        if image.width != width || image.height != height {
            return Err("y4m: every frame must have the same size".into());
        }
        let rgb = image.rgb8(exposure, tonemap);
        let mut luma = vec![0u8; width * height];
        let mut u_plane = vec![0u8; chroma_w * chroma_h];
        let mut v_plane = vec![0u8; chroma_w * chroma_h];
        // BT.601 limited range: Y 16..235, chroma 16..240 centred on 128.
        for y in 0..height {
            for x in 0..width {
                let i = (y * width + x) * 3;
                let (r, g, b) = (rgb[i] as f64, rgb[i + 1] as f64, rgb[i + 2] as f64);
                luma[y * width + x] =
                    (16.0 + 0.2568 * r + 0.5041 * g + 0.0979 * b).clamp(0.0, 255.0) as u8;
            }
        }
        for cy in 0..chroma_h {
            for cx in 0..chroma_w {
                let mut sum_u = 0.0;
                let mut sum_v = 0.0;
                let mut count = 0.0;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let x = (cx * 2 + dx).min(width - 1);
                        let y = (cy * 2 + dy).min(height - 1);
                        let i = (y * width + x) * 3;
                        let (r, g, b) = (rgb[i] as f64, rgb[i + 1] as f64, rgb[i + 2] as f64);
                        sum_u += 128.0 - 0.1482 * r - 0.2910 * g + 0.4392 * b;
                        sum_v += 128.0 + 0.4392 * r - 0.3688 * g - 0.0714 * b;
                        count += 1.0;
                    }
                }
                u_plane[cy * chroma_w + cx] = (sum_u / count).clamp(0.0, 255.0) as u8;
                v_plane[cy * chroma_w + cx] = (sum_v / count).clamp(0.0, 255.0) as u8;
            }
        }
        out.extend_from_slice(b"FRAME\n");
        out.extend_from_slice(&luma);
        out.extend_from_slice(&u_plane);
        out.extend_from_slice(&v_plane);
    }
    std::fs::write(path, out).map_err(|e| format!("{path}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn fps_is_a_reduced_ratio() {
        assert_eq!(ratio(30.0), (30, 1));
        assert_eq!(ratio(29.97), (2997, 100));
        assert_eq!(ratio(7.5), (15, 2));
    }

    #[test]
    fn writes_a_y4m_header_and_frames() {
        let dir = std::env::temp_dir().join(format!("bobe-rs-y4m-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.y4m");
        let white = Image { width: 4, height: 2, pixels: vec![Vec3::ONE; 8], alpha: None, aovs: None };
        let black = Image { width: 4, height: 2, pixels: vec![Vec3::ZERO; 8], alpha: None, aovs: None };
        write_y4m(path.to_str().unwrap(), &[white, black], 12.0, 0.0, Tonemap::None).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let header_end = bytes.iter().position(|b| *b == b'\n').unwrap();
        let header = std::str::from_utf8(&bytes[..header_end]).unwrap();
        assert_eq!(header, "YUV4MPEG2 W4 H2 F12:1 Ip A1:1 C420mpeg2");
        // Two frames, each tagged: 4x2 luma + 2x1 + 2x1 chroma = 12 bytes.
        let frames = String::from_utf8_lossy(&bytes[header_end + 1..]);
        assert_eq!(frames.matches("FRAME\n").count(), 2);
        assert_eq!(bytes.len(), header_end + 1 + 2 * (6 + 12));
        std::fs::remove_dir_all(dir).ok();
    }
}
