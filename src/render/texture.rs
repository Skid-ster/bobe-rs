//! Image textures for materials: an 8-bit PNG decoded to linear RGB texels,
//! sampled bilinearly with repeat wrapping.
//!
//! Bob applies his photo textures triplanar in world space; bobeRS instead
//! carries box-projected UVs on the geometry (see `geom::box_uv`) and samples
//! the map through them, so the same coordinates go out to the GLB's
//! TEXCOORD_0.

use std::path::Path;

use glam::{Vec2, Vec3};

/// A decoded texture: linear RGB, row-major from the top-left of the image.
#[derive(Clone, Debug, PartialEq)]
pub struct Texture {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<Vec3>,
}

impl Texture {
    /// A 1x1 white texture: what a material falls back to when its image
    /// cannot be read (the colour is then unchanged).
    pub fn white() -> Self {
        Self { width: 1, height: 1, pixels: vec![Vec3::ONE] }
    }

    /// Decode a PNG. Only the colour channels are used; alpha is ignored.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
        // Palettes, sub-byte depths and transparency chunks become 8-bit
        // colour, which keeps the reader below simple.
        decoder.set_transformations(png::Transformations::EXPAND);
        let mut reader =
            decoder.read_info().map_err(|e| format!("{}: {e}", path.display()))?;
        let mut buffer = vec![0; reader.output_buffer_size().ok_or_else(|| {
            format!("{}: the image is too large", path.display())
        })?];
        let info = reader
            .next_frame(&mut buffer)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let (width, height) = (info.width as usize, info.height as usize);
        if width == 0 || height == 0 {
            return Err(format!("{}: empty image", path.display()));
        }
        let channels = match info.color_type {
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
            png::ColorType::Grayscale => 1,
            png::ColorType::GrayscaleAlpha => 2,
            png::ColorType::Indexed => {
                return Err(format!("{}: indexed colour was not expanded", path.display()));
            }
        };
        let sample = |index: usize| -> f32 {
            match info.bit_depth {
                png::BitDepth::Eight => buffer[index] as f32 / 255.0,
                png::BitDepth::Sixteen => {
                    // Big-endian: the high byte is the 8-bit approximation.
                    u16::from_be_bytes([buffer[index * 2], buffer[index * 2 + 1]]) as f32
                        / 65535.0
                }
                other => unreachable!("EXPAND leaves 8 or 16 bits, not {other:?}"),
            }
        };
        // 16-bit channels take two bytes each.
        let stride = if info.bit_depth == png::BitDepth::Sixteen { 2 } else { 1 };
        let mut pixels = Vec::with_capacity(width * height);
        for texel in 0..width * height {
            let base = texel * channels * stride;
            let channel = |c: usize| sample(base + c * stride);
            let rgb = match channels {
                3 | 4 => [channel(0), channel(1), channel(2)],
                _ => {
                    let grey = channel(0);
                    [grey, grey, grey]
                }
            };
            pixels.push(super::sampling::srgb_to_linear(rgb));
        }
        Ok(Self { width, height, pixels })
    }

    /// The linear colour at `uv`, bilinear and repeating (glTF's convention:
    /// u right, v down from the image's top-left).
    pub fn sample(&self, uv: Vec2) -> Vec3 {
        let x = uv.x * self.width as f32 - 0.5;
        let y = uv.y * self.height as f32 - 0.5;
        let (x0, y0) = (x.floor(), y.floor());
        let (tx, ty) = (x - x0, y - y0);
        let at = |ix: i64, iy: i64| -> Vec3 {
            let ix = ix.rem_euclid(self.width as i64) as usize;
            let iy = iy.rem_euclid(self.height as i64) as usize;
            self.pixels[iy * self.width + ix]
        };
        let (x0, y0) = (x0 as i64, y0 as i64);
        let top = at(x0, y0).lerp(at(x0 + 1, y0), tx);
        let bottom = at(x0, y0 + 1).lerp(at(x0 + 1, y0 + 1), tx);
        top.lerp(bottom, ty)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Write a small PNG to a unique temp file and return its path.
    fn write_png(name: &str, width: u32, height: u32, color: png::ColorType, data: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("bobe-tex-{}-{name}.png", std::process::id()));
        let file = std::fs::File::create(&path).unwrap();
        let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
        encoder.set_color(color);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(data).unwrap();
        writer.finish().unwrap();
        path
    }

    #[test]
    fn loads_a_png_as_linear_rgb() {
        // 2x1: pure red, mid grey.
        let path = write_png("linear", 2, 1, png::ColorType::Rgb, &[255, 0, 0, 128, 128, 128]);
        let texture = Texture::load(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!((texture.width, texture.height), (2, 1));
        assert_eq!(texture.pixels[0], Vec3::new(1.0, 0.0, 0.0));
        // sRGB 128 -> linear ~0.2158.
        assert!((texture.pixels[1].x - 0.2158).abs() < 1e-3, "{:?}", texture.pixels[1]);
    }

    #[test]
    fn rgba_and_grey_are_read() {
        let path = write_png("rgba", 1, 1, png::ColorType::Rgba, &[255, 255, 255, 0]);
        let texture = Texture::load(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(texture.pixels[0], Vec3::ONE);

        let path = write_png("grey", 1, 1, png::ColorType::Grayscale, &[255]);
        let texture = Texture::load(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(texture.pixels[0], Vec3::ONE);
    }

    #[test]
    fn sampling_is_bilinear_and_repeats() {
        let texture =
            Texture { width: 2, height: 1, pixels: vec![Vec3::ZERO, Vec3::ONE] };
        // Centre between the two texels is the average.
        assert!((texture.sample(Vec2::new(0.5, 0.5)).x - 0.5).abs() < 1e-6);
        // A texel centre is exact.
        assert!(texture.sample(Vec2::new(0.25, 0.5)).x < 1e-6);
        // Wrapping: u = 1.25 is u = 0.25 again.
        assert!((texture.sample(Vec2::new(1.25, 0.5)).x - texture.sample(Vec2::new(0.25, 0.5)).x).abs() < 1e-6);
        // And negative u wraps too.
        assert!((texture.sample(Vec2::new(-0.75, 0.5)).x - texture.sample(Vec2::new(0.25, 0.5)).x).abs() < 1e-6);
    }

    #[test]
    fn a_missing_file_is_an_error() {
        assert!(Texture::load("does-not-exist.png").is_err());
    }
}
