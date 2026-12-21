//! A minimal GIF89a writer for rendered animation frames.
//!
//! No dependency: a fixed 256-colour global palette (a 6x6x6 RGB cube plus 40
//! greys), nearest-colour mapping, the Netscape looping extension and standard
//! LZW compression. Good enough for previews; PNG frames stay the lossless
//! output.

use std::collections::HashMap;

use crate::render::{Image, Tonemap};

/// 216 cube colours then 40 greys: 256 entries.
fn palette() -> [[u8; 3]; 256] {
    let mut table = [[0u8; 3]; 256];
    let mut index = 0;
    for r in 0..6u8 {
        for g in 0..6u8 {
            for b in 0..6u8 {
                table[index] = [r * 51, g * 51, b * 51];
                index += 1;
            }
        }
    }
    for i in 0..40u32 {
        let v = (i * 255 / 39) as u8;
        table[index] = [v, v, v];
        index += 1;
    }
    table
}

fn distance(a: [u8; 3], b: [u8; 3]) -> u32 {
    a.iter()
        .zip(&b)
        .map(|(x, y)| {
            let d = *x as i32 - *y as i32;
            (d * d) as u32
        })
        .sum()
}

/// The palette index closest to a colour: the cube cell or the grey ramp.
fn index_of(color: [u8; 3], palette: &[[u8; 3]; 256]) -> u8 {
    let cell = |c: u8| ((c as u32 * 5 + 127) / 255) as usize;
    let (r, g, b) = (cell(color[0]), cell(color[1]), cell(color[2]));
    let cube = (r * 36 + g * 6 + b) as u8;
    let luma = ((color[0] as u32 * 30 + color[1] as u32 * 59 + color[2] as u32 * 11) / 100) as u8;
    let grey = 216 + ((luma as u32 * 39 + 127) / 255) as u8;
    if distance(color, palette[grey as usize]) < distance(color, palette[cube as usize]) {
        grey
    } else {
        cube
    }
}

struct BitWriter {
    out: Vec<u8>,
    bits: u32,
    count: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self { out: Vec::new(), bits: 0, count: 0 }
    }

    fn write(&mut self, code: u16, size: u32) {
        self.bits |= (code as u32) << self.count;
        self.count += size;
        while self.count >= 8 {
            self.out.push((self.bits & 0xFF) as u8);
            self.bits >>= 8;
            self.count -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.count > 0 {
            self.out.push((self.bits & 0xFF) as u8);
        }
        self.out
    }
}

/// The GIF LZW stream for one frame (min code size 8).
fn lzw(pixels: &[u8]) -> Vec<u8> {
    const CLEAR: u16 = 256;
    const END: u16 = 257;
    let mut writer = BitWriter::new();
    let mut size = 9u32;
    let mut dict: HashMap<(u16, u8), u16> = HashMap::new();
    let mut next = 258u16;
    writer.write(CLEAR, size);
    let Some(&first) = pixels.first() else {
        writer.write(END, size);
        return writer.finish();
    };
    let mut prefix = first as u16;
    for &pixel in &pixels[1..] {
        let key = (prefix, pixel);
        if let Some(&code) = dict.get(&key) {
            prefix = code;
            continue;
        }
        writer.write(prefix, size);
        dict.insert(key, next);
        next += 1;
        // The decoder is one entry behind, so the width grows only once the
        // table has one more entry than the next code it will read.
        if next > (1 << size) && size < 12 {
            size += 1;
        }
        if next >= 4096 {
            writer.write(CLEAR, size);
            dict.clear();
            next = 258;
            size = 9;
        }
        prefix = pixel as u16;
    }
    writer.write(prefix, size);
    writer.write(END, size);
    writer.finish()
}

fn put_block(out: &mut Vec<u8>, data: &[u8]) {
    for chunk in data.chunks(255) {
        out.push(chunk.len() as u8);
        out.extend_from_slice(chunk);
    }
    out.push(0);
}

/// Write frames as an animated GIF at `fps`, looping forever.
pub fn write_gif(
    path: &str,
    images: &[Image],
    fps: f64,
    exposure: f32,
    tonemap: Tonemap,
) -> Result<(), String> {
    if images.is_empty() {
        return Err("gif: no frames".into());
    }
    let (width, height) = (images[0].width, images[0].height);
    if width == 0 || height == 0 || width > u16::MAX as usize || height > u16::MAX as usize {
        return Err(format!("gif: bad frame size {width}x{height}"));
    }
    let palette = palette();
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"GIF89a");
    out.extend_from_slice(&(width as u16).to_le_bytes());
    out.extend_from_slice(&(height as u16).to_le_bytes());
    // Global colour table, 8-bit colour, 256 entries.
    out.push(0xF7);
    out.push(0); // background
    out.push(0); // aspect
    for colour in &palette {
        out.extend_from_slice(colour);
    }
    // Loop forever (Netscape 2.0).
    out.extend_from_slice(&[0x21, 0xFF, 0x0B]);
    out.extend_from_slice(b"NETSCAPE2.0");
    out.extend_from_slice(&[0x03, 0x01, 0x00, 0x00, 0x00]);

    let delay = ((100.0 / fps).round() as u16).max(1);
    for image in images {
        if image.width != width || image.height != height {
            return Err("gif: every frame must have the same size".into());
        }
        let rgb = image.rgb8(exposure, tonemap);
        let indices: Vec<u8> = rgb
            .chunks_exact(3)
            .map(|px| index_of([px[0], px[1], px[2]], &palette))
            .collect();
        // Graphic control extension: keep the frame, wait `delay`.
        out.extend_from_slice(&[0x21, 0xF9, 0x04, 0x04]);
        out.extend_from_slice(&delay.to_le_bytes());
        out.extend_from_slice(&[0x00, 0x00]);
        // Image descriptor: full frame, no local table.
        out.push(0x2C);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(width as u16).to_le_bytes());
        out.extend_from_slice(&(height as u16).to_le_bytes());
        out.push(0);
        out.push(8); // LZW minimum code size
        put_block(&mut out, &lzw(&indices));
    }
    out.push(0x3B);
    std::fs::write(path, out).map_err(|e| format!("{path}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn frame(colour: Vec3, width: usize, height: usize) -> Image {
        Image { width, height, pixels: vec![colour; width * height], alpha: None, aovs: None }
    }

    #[test]
    fn the_palette_has_256_entries() {
        let palette = palette();
        assert_eq!(palette.len(), 256);
        assert_eq!(palette[0], [0, 0, 0]);
        assert_eq!(palette[215], [255, 255, 255]);
        assert_eq!(palette[255], [255, 255, 255]);
        // A pure red maps to the red cube corner, a grey to the grey ramp.
        assert_eq!(index_of([255, 0, 0], &palette), 5 * 36);
        assert!(index_of([128, 128, 128], &palette) >= 216);
    }

    #[test]
    fn writes_a_gif_container_with_one_frame_each() {
        let dir = std::env::temp_dir().join(format!("bobe-rs-gif-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.gif");
        let images = [
            frame(Vec3::new(1.0, 0.0, 0.0), 8, 4),
            frame(Vec3::new(0.0, 1.0, 0.0), 8, 4),
        ];
        write_gif(path.to_str().unwrap(), &images, 10.0, 0.0, Tonemap::None).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..6], b"GIF89a");
        assert_eq!(u16::from_le_bytes([bytes[6], bytes[7]]), 8);
        assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), 4);
        // One image descriptor per frame and the trailer.
        assert_eq!(bytes.iter().filter(|b| **b == 0x2C).count(), 2);
        assert_eq!(*bytes.last().unwrap(), 0x3B);
        // Both frames keep 10 fps: 10 hundredths of a second.
        assert!(bytes.windows(2).any(|w| w == [10, 0]));
        std::fs::remove_dir_all(dir).ok();
    }
}
