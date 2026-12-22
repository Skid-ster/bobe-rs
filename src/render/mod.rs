//! A small CPU path tracer: a BVH over the scene triangles, a perspective
//! camera, cosine-weighted diffuse and GGX specular bounces chosen by Fresnel
//! probability, point/area/sun lights, emissive triangles and the gradient sky
//! with next-event estimation in MIS with BSDF sampling, Owen-scrambled Sobol
//! sampling and PNG output.
//!
//! This is the renderer behind the scene commands (`camera`, `light`, `sun`,
//! `world`, `ground`, `render`). It is deliberately a subset of Bob's
//! renderer: no textures, glass, bloom or HDRI. See the README's known limits.

pub mod bvh;
pub mod denoise;
pub mod hdr;
pub mod sampling;
pub mod shader;
pub mod texture;

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use glam::{Vec2, Vec3};
use rayon::prelude::*;

use crate::geom::{self, Geometry};
use bvh::{Bvh, Triangle};
use sampling::{SampleSource, Sampler, PI, TAU};
pub use shader::Shader;
use texture::Texture;

/// A surface as the script's `mat` describes it: sRGB colour, metal and
/// roughness, an emissive colour (sRGB) with a strength, and the dielectric
/// layer (transmission, ior) plus the coat and the fabric sheen.
#[derive(Clone, Debug, PartialEq)]
pub struct Surface {
    pub color: [f32; 3],
    /// Opacity 0..1 (Bob's `alpha`): below one the surface is a stochastic
    /// cutout/blend - a ray passes through with probability `1 - alpha`.
    pub alpha: f32,
    pub metallic: f32,
    pub roughness: f32,
    pub emission: [f32; 3],
    pub emission_strength: f32,
    pub transmission: f32,
    pub ior: f32,
    pub clearcoat: f32,
    /// The coat lobe's own roughness, and the sheen lobe's roughness and tint.
    pub clearcoat_roughness: f32,
    pub sheen: f32,
    pub sheen_roughness: f32,
    pub sheen_color: [f32; 3],
    /// The metal grazing tint (Bob's `edge=`, sRGB): the complex-IOR edge
    /// colour of a conductor's Fresnel. Zero = plain Schlick on F0.
    pub edge: [f32; 3],
    /// Absorption depth in metres (Bob's `depth=`): the material colour is
    /// what one depth of the medium lets through. 0 = no medium.
    pub depth: f32,
    /// Image textures (PNG paths) modulating the colour, the roughness and
    /// the normal (a height map), and how many metres one tile covers.
    pub texture: Option<String>,
    pub rough_texture: Option<String>,
    pub bump_texture: Option<String>,
    pub tscale: f32,
    /// Height-map strength for `bump_texture` (and the procedural shaders).
    pub bump: f32,
    /// The procedural pattern (`shader(...)` or `mat(shader=...)`), if any.
    pub shader: Option<Shader>,
    /// Round the shading normal near hard edges as if they had this radius.
    pub round: f32,
    /// Use marks 0..1: smudges dull the gloss, tone in patches and a fine
    /// grain tilts the normal (Bob's `wear=`).
    pub wear: f32,
    /// Uneven gloss 0..1: patches of higher roughness from smooth noise
    /// (Bob's `rough_var=`).
    pub rough_var: f32,
    /// Brushed metal 0..1 (Bob's `aniso=`) and the groove direction
    /// (`brush=`: 0 along the height, 1 spun, 2 sunburst).
    pub aniso: f32,
    pub brush: u8,
    /// Grime 0..1 in crevices (Bob's `dirt=`).
    pub dirt: f32,
    /// Subsurface scattering: weight 0..1, mean free path per channel (m)
    /// and colour (sRGB; zero = the material colour), Bob's `subsurface=`,
    /// `sss_radius=` and `sss_color=`.
    pub subsurface: f32,
    pub sss_radius: [f32; 3],
    pub sss_color: [f32; 3],
}

impl Default for Surface {
    fn default() -> Self {
        Self {
            color: [0.8, 0.8, 0.8],
            alpha: 1.0,
            metallic: 0.0,
            roughness: 0.5,
            emission: [0.0, 0.0, 0.0],
            emission_strength: 0.0,
            transmission: 0.0,
            ior: 1.5,
            clearcoat: 0.0,
            clearcoat_roughness: 0.03,
            sheen: 0.0,
            sheen_roughness: 0.5,
            sheen_color: [1.0, 1.0, 1.0],
            edge: [0.0, 0.0, 0.0],
            depth: 0.0,
            texture: None,
            rough_texture: None,
            bump_texture: None,
            tscale: 1.0,
            bump: 0.0,
            shader: None,
            round: 0.0,
            wear: 0.0,
            rough_var: 0.0,
            aniso: 0.0,
            brush: 0,
            dirt: 0.0,
            subsurface: 0.0,
            sss_radius: [0.003, 0.0015, 0.001],
            sss_color: [0.0, 0.0, 0.0],
        }
    }
}

/// One mesh handed to the renderer: geometry plus the surface it shades with.
pub struct MeshSource<'a> {
    pub geometry: &'a Geometry,
    pub surface: Surface,
}

/// What the scene's `camera(...)` sets. Until it is called, the camera frames
/// the parts automatically (as Bob does).
#[derive(Clone, Debug)]
pub struct Camera {
    pub eye: Vec3,
    pub look: Vec3,
    pub fov: f32,
    /// The thin lens's radius in metres; 0 is a pinhole (no depth of field).
    pub aperture: f32,
    /// The distance to the focal plane; 0 focuses on the look point.
    pub focus: f32,
    pub set: bool,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            eye: Vec3::new(4.0, -6.0, 4.0),
            look: Vec3::ZERO,
            fov: 40.0,
            aperture: 0.0,
            focus: 0.0,
            set: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightKind {
    Point,
    Spot,
    Area,
    Sun,
}

/// A light from `light(...)` or `sun(...)`.
#[derive(Clone, Debug)]
pub struct Light {
    pub kind: LightKind,
    /// Point/area position; ignored by a sun.
    pub at: Vec3,
    /// Area: the direction the rectangle emits. Sun: the direction *toward*
    /// the sun. Point: unused.
    pub dir: Vec3,
    /// sRGB.
    pub color: [f32; 3],
    /// Watts for point/area, irradiance for a sun (Bob's `power`).
    pub power: f32,
    /// Area light width and height in metres (height 0 means square).
    pub size: (f32, f32),
    /// A sun's angular radius in degrees, or a light's soft radius.
    pub radius: f32,
    /// A spot's cone angle in degrees and the soft share of its edge (Bob's
    /// `angle=`/`blend=`).
    pub angle: f32,
    pub blend: f32,
}

impl Default for Light {
    fn default() -> Self {
        Self {
            kind: LightKind::Point,
            at: Vec3::new(3.0, -3.0, 5.0),
            dir: Vec3::new(-0.3, 0.4, -1.0).normalize(),
            color: [1.0, 1.0, 1.0],
            power: 800.0,
            size: (1.0, 0.0),
            radius: 0.1,
            angle: 45.0,
            blend: 0.15,
        }
    }
}

/// The sky and its sun, from `world(...)`/`sky(...)`.
#[derive(Clone, Debug)]
pub struct World {
    pub top: [f32; 3],
    pub horizon: [f32; 3],
    pub bottom: [f32; 3],
    pub strength: f32,
    /// The direction toward the sun.
    pub sun_dir: Vec3,
    pub sun_color: [f32; 3],
    /// A sun light is added when this is above zero (`world(sun=...)` sets 3).
    pub sun_strength: f32,
    pub sun_size: f32,
    /// An equirectangular HDRI (a `.hdr` path): it replaces the gradient sky.
    pub hdri: Option<String>,
    /// Haze (Mie turbidity) of Bob's physical sky: > 0 switches the sky from
    /// the three-band gradient to the clear-sky scattering model.
    pub physical: f32,
    /// Distance fog: density per metre, its colour, and the height over which
    /// it thins (`exp(-z / fog_height)`; 0 = uniform), as Bob's `world(fog=,
    /// fog_color=, fog_height=)`.
    pub fog: f32,
    pub fog_color: [f32; 3],
    pub fog_height: f32,
    /// Light-pollution glow near the horizon and the height it fades over
    /// (a sine of elevation), Bob's `world(glow=, glow_height=)`.
    pub glow: [f32; 3],
    pub glow_height: f32,
    /// Whether `world()`/`sky()` was called: until it is, an unlit scene gets
    /// the studio rig and a dimmed sky, as in Bob.
    pub set: bool,
}

impl Default for World {
    fn default() -> Self {
        Self {
            top: [0.35, 0.5, 0.85],
            horizon: [0.85, 0.88, 0.95],
            bottom: [0.25, 0.23, 0.22],
            strength: 1.0,
            sun_dir: Vec3::new(0.4, -0.5, 0.75).normalize(),
            sun_color: [1.0, 0.95, 0.88],
            sun_strength: 0.0,
            sun_size: 2.0,
            hdri: None,
            physical: 0.0,
            fog: 0.0,
            fog_color: [0.8, 0.85, 0.9],
            fog_height: 0.0,
            glow: [0.0, 0.0, 0.0],
            glow_height: 0.12,
            set: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tonemap {
    /// The ACES filmic curve Bob defaults to.
    Aces,
    /// No curve: the linear value, clamped.
    None,
}

/// `render(...)`'s settings.
#[derive(Clone, Debug)]
pub struct RenderSettings {
    pub width: usize,
    pub height: usize,
    pub spp: usize,
    pub bounces: usize,
    /// Indirect-radiance clamp (0 = off): caps the tail of indirect light by
    /// luminance, leaving direct light and camera-visible emission exact.
    pub clamp: f32,
    pub exposure: f32,
    pub seed: u64,
    pub tonemap: Tonemap,
    pub ground: bool,
    /// 0 = every core.
    pub threads: usize,
    /// How many animation frames to render (`render(frames=N)`); 1 is a still.
    pub frames: usize,
    /// The animation frame rate the time names use.
    pub fps: f64,
    /// Capture the albedo/normal guides and denoise the frame after rendering.
    pub denoise: bool,
    /// Bloom strength on the linear frame (0 = off).
    pub bloom: f32,
    /// Lens strength (vignette + chromatic split) on the linear frame (0 = off).
    pub lens: f32,
    /// RGBA output: alpha is camera-ray coverage, no ground, the sky still
    /// lights the scene.
    pub transparent: bool,
    /// The camera preset when no camera() is given: iso front back left right top.
    pub view: usize,
    /// Add the three-point studio rig (also added automatically when nothing
    /// lights the scene).
    pub studio: bool,
    /// Rounded-edge shading radius for materials without their own.
    pub round: f32,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            spp: 64,
            bounces: 4,
            clamp: 10.0,
            exposure: 0.0,
            seed: 1,
            tonemap: Tonemap::Aces,
            ground: true,
            threads: 0,
            frames: 1,
            fps: 30.0,
            denoise: false,
            bloom: 0.0,
            lens: 0.0,
            transparent: false,
            view: 0,
            studio: false,
            round: 0.0,
        }
    }
}

/// The ground plane under the scene: on by default, a neutral grey.
#[derive(Clone, Debug)]
pub struct Ground {
    pub enabled: bool,
    pub color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
}

impl Default for Ground {
    fn default() -> Self {
        Self { enabled: true, color: [0.6, 0.6, 0.62], metallic: 0.0, roughness: 0.6 }
    }
}

/// Everything the scene commands configure, independent of the parts.
#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub camera: Camera,
    pub lights: Vec<Light>,
    pub world: World,
    pub settings: RenderSettings,
    pub ground: Ground,
}

/// A rendered frame: linear radiance, one RGB triple per pixel, row-major
/// from the top-left.
#[derive(Clone, Debug)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<Vec3>,
    /// Per-pixel coverage in `[0, 1]` for `render(transparent=true)`
    /// (camera rays that hit anything); `None` for an opaque frame.
    pub alpha: Option<Vec<f32>>,
    /// First-hit albedo and shading normal, when the render captured them
    /// for the denoiser (`render(denoise=true)`).
    pub aovs: Option<DenoiseAovs>,
}

/// The denoiser's auxiliary buffers, one entry per pixel: the average of the
/// first hit's albedo and world-space shading normal over the pixel's samples
/// (OIDN's anti-aliased convention - the normal is not renormalized).
#[derive(Clone, Debug)]
pub struct DenoiseAovs {
    /// In `[0, 1]`: the diffuse colour, or F0 for metals.
    pub albedo: Vec<Vec3>,
    /// World space, `[-1, 1]`; zero where the ray saw the sky.
    pub normal: Vec<Vec3>,
}

impl Image {
    /// The 8-bit sRGB bytes, after exposure and the tone curve.
    pub fn rgb8(&self, exposure: f32, tonemap: Tonemap) -> Vec<u8> {
        let gain = 2f32.powf(exposure);
        let mut out = Vec::with_capacity(self.pixels.len() * 3);
        for &pixel in &self.pixels {
            let c = pixel * gain;
            let c = match tonemap {
                Tonemap::Aces => Vec3::new(aces(c.x), aces(c.y), aces(c.z)),
                Tonemap::None => c,
            };
            let srgb = sampling::linear_to_srgb(c);
            for channel in srgb {
                out.push((channel.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            }
        }
        out
    }

    /// Write the frame as an 8-bit PNG: RGB, or RGBA when the frame has an
    /// alpha channel (`render(transparent=true)`).
    pub fn save_png(
        &self,
        path: impl AsRef<Path>,
        exposure: f32,
        tonemap: Tonemap,
    ) -> Result<(), String> {
        let path = path.as_ref();
        if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let file = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut encoder = png::Encoder::new(BufWriter::new(file), self.width as u32, self.height as u32);
        encoder.set_color(if self.alpha.is_some() { png::ColorType::Rgba } else { png::ColorType::Rgb });
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|e| format!("{}: {e}", path.display()))?;
        let mut bytes = self.rgb8(exposure, tonemap);
        if let Some(alpha) = &self.alpha {
            // Straight alpha: the colour is the mean of the covered rays.
            let mut rgba = Vec::with_capacity(self.pixels.len() * 4);
            for (pixel, a) in bytes.chunks_exact(3).zip(alpha) {
                rgba.extend_from_slice(pixel);
                rgba.push((a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            }
            bytes = rgba;
        }
        writer
            .write_image_data(&bytes)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        writer.finish().map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(())
    }

    /// (min, max, mean) of the linear luminance, for checking a frame is not
    /// black or blown out.
    pub fn luma_stats(&self) -> (f32, f32, f32) {
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut sum = 0.0f64;
        for pixel in &self.pixels {
            let luma = 0.2126 * pixel.x + 0.7152 * pixel.y + 0.0722 * pixel.z;
            min = min.min(luma);
            max = max.max(luma);
            sum += luma as f64;
        }
        let mean = sum / self.pixels.len().max(1) as f64;
        (min, max, mean as f32)
    }
}

/// Bloom: everything brighter than a threshold is blurred with a separable
/// Gaussian and added back at `strength` - the glow around highlights.
fn apply_bloom(pixels: &mut [Vec3], width: usize, height: usize, strength: f32) {
    const THRESHOLD: f32 = 1.0;
    let mut bright: Vec<Vec3> = pixels
        .iter()
        .map(|&p| {
            let l = luminance(p);
            if l > THRESHOLD { p * ((l - THRESHOLD) / l) } else { Vec3::ZERO }
        })
        .collect();
    // Separable Gaussian, sigma 4 px.
    const RADIUS: isize = 12;
    let sigma = 4.0f32;
    let kernel: Vec<f32> = (-RADIUS..=RADIUS)
        .map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp())
        .collect();
    let norm: f32 = kernel.iter().sum();
    let kernel: Vec<f32> = kernel.iter().map(|k| k / norm).collect();

    let mut temp = vec![Vec3::ZERO; bright.len()];
    for y in 0..height {
        for x in 0..width {
            let mut sum = Vec3::ZERO;
            for (k, offset) in (-RADIUS..=RADIUS).enumerate() {
                let xx = (x as isize + offset).clamp(0, width as isize - 1) as usize;
                sum += bright[y * width + xx] * kernel[k];
            }
            temp[y * width + x] = sum;
        }
    }
    for y in 0..height {
        for x in 0..width {
            let mut sum = Vec3::ZERO;
            for (k, offset) in (-RADIUS..=RADIUS).enumerate() {
                let yy = (y as isize + offset).clamp(0, height as isize - 1) as usize;
                sum += temp[yy * width + x] * kernel[k];
            }
            bright[y * width + x] = sum;
        }
    }
    for (pixel, glow) in pixels.iter_mut().zip(&bright) {
        *pixel += *glow * strength;
    }
}

/// Lens effects: a vignette and a slight radial chromatic split, both scaled
/// by `strength`.
fn apply_lens(pixels: &mut [Vec3], width: usize, height: usize, strength: f32) {
    let source = pixels.to_vec();
    let (cx, cy) = (width as f32 * 0.5, height as f32 * 0.5);
    let half = (cx * cx + cy * cy).sqrt().max(1.0);
    let tap = |x: f32, y: f32, channel: usize| -> f32 {
        let x = x.clamp(0.0, width as f32 - 1.0);
        let y = y.clamp(0.0, height as f32 - 1.0);
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(width - 1), (y0 + 1).min(height - 1));
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let at = |x: usize, y: usize| source[y * width + x][channel];
        (at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx) * (1.0 - fy)
            + (at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx) * fy
    };
    let shift = strength * 0.02;
    for y in 0..height {
        for x in 0..width {
            let (dx, dy) = (x as f32 - cx, y as f32 - cy);
            let r = (dx * dx + dy * dy).sqrt() / half;
            let vignette = (1.0 - strength * r * r).max(0.0);
            let red = tap(cx + dx * (1.0 + shift), cy + dy * (1.0 + shift), 0);
            let green = source[y * width + x].y;
            let blue = tap(cx + dx * (1.0 - shift), cy + dy * (1.0 - shift), 2);
            pixels[y * width + x] = Vec3::new(red, green, blue) * vignette;
        }
    }
}

/// The ACES filmic curve (Narkowicz's fit), as Bob applies it.
fn aces(x: f32) -> f32 {
    let (a, b, c, d, e) = (2.51, 0.03, 2.43, 0.59, 0.14);
    ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
}

fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The indirect-radiance clamp: cap the luminance at `limit`, keeping the
/// colour's hue (Bob's `acc` clamp). Direct light and camera-visible emission
/// are never passed through it.
fn clamp_indirect(c: Vec3, limit: f32) -> Vec3 {
    if limit <= 0.0 {
        return c;
    }
    let lum = luminance(c);
    if lum > limit { c * (limit / lum) } else { c }
}

/// The alpha a perceptual roughness maps to (roughness squared, kept off zero
/// so the GGX peak stays finite).
fn alpha_of(roughness: f32) -> f32 {
    (roughness.clamp(0.0, 1.0) * roughness.clamp(0.0, 1.0)).max(0.01)
}

/// Beer-Lambert transmittance over distance `t` of a medium `(colour,
/// extinction)`: `colour^(t * extinction)` (Bob's `absorb`).
fn absorb(medium: (Vec3, f32), t: f32) -> Vec3 {
    let (colour, extinction) = medium;
    if extinction <= 0.0 {
        return Vec3::ONE;
    }
    let e = extinction * t;
    Vec3::new(colour.x.powf(e), colour.y.powf(e), colour.z.powf(e))
}

/// Conductor Fresnel from reflectivity `r` and edge tint `g` (Gulbrandsen
/// 2014, Bob's `fresnel_metal`): the complex IOR they map to, then the exact
/// unpolarised Fresnel term at `c = cos(theta)`. At normal incidence this is
/// `r` whatever the tint; at grazing it goes to one.
fn fresnel_metal(c: f32, r: f32, g: f32) -> f32 {
    let r = r.clamp(0.0, 0.99);
    let sr = r.sqrt();
    let n = g * (1.0 - r) / (1.0 + r) + (1.0 - g) * (1.0 + sr) / (1.0 - sr);
    let k2 = (((n + 1.0) * (n + 1.0) * r - (n - 1.0) * (n - 1.0)) / (1.0 - r)).max(0.0);
    let c2 = c * c;
    let s2 = 1.0 - c2;
    let t0 = n * n - k2 - s2;
    let ab = (t0 * t0 + 4.0 * n * n * k2).sqrt();
    let a = (0.5 * (ab + t0)).max(0.0).sqrt();
    let t1 = ab + c2;
    let t2 = 2.0 * a * c;
    let rs = (t1 - t2) / (t1 + t2);
    let t3 = c2 * ab + s2 * s2;
    let t4 = t2 * s2;
    0.5 * rs * (1.0 + (t3 - t4) / (t3 + t4))
}

// ------------------------------------------------------------------ prepared

#[derive(Clone, Copy)]
struct Material {
    albedo: Vec3,
    /// Opacity 0..1: a ray passes through with probability `1 - opacity`.
    opacity: f32,
    metallic: f32,
    /// `alpha_of(roughness)`, the GGX alpha.
    alpha: f32,
    /// `0.04` lerped to the albedo by the metalness, plus the clearcoat's.
    f0: Vec3,
    /// `(1 - metallic) / pi`, the Lambertian lobe's scale (times the opaque
    /// share).
    diffuse: f32,
    emission: Vec3,
    /// The share of the surface that is a dielectric interface.
    transmission: f32,
    /// The interface's index of refraction.
    ior: f32,
    /// The grazing fabric sheen (0..1).
    sheen: f32,
    /// The colour, roughness and bump maps' slots in the renderer's texture
    /// table, if any.
    texture: Option<u32>,
    rough_texture: Option<u32>,
    bump_texture: Option<u32>,
    /// UV multiplier: `1 / tscale`, so a bigger tile size shrinks the pattern.
    uv_scale: f32,
    /// Height-map strength.
    bump: f32,
    /// The clearcoat share, kept so a roughness map can re-derive the alpha.
    clearcoat: f32,
    /// The coat lobe's own GGX alpha (from `clearcoat_roughness=`).
    coat_alpha: f32,
    /// The sheen lobe's tint (linear) and roughness.
    sheen_color: Vec3,
    sheen_roughness: f32,
    /// The metal grazing tint (linear), Bob's `edge=`.
    edge: Vec3,
    /// The absorption medium's depth in metres (0 = none).
    depth: f32,
    /// The perceptual roughness, kept so the shaders can jitter it.
    roughness: f32,
    /// The procedural pattern, its second colour (linear) and the parameters
    /// the special patterns read.
    shader: Option<Shader>,
    /// The emissive colour and its strength, kept apart for the windows
    /// pattern, which tints one by the other.
    emissive: Vec3,
    emission_strength: f32,
    /// The part's centre and half height: the shaders' object space and the
    /// gradient's span.
    origin: Vec3,
    half_height: f32,
    /// Rounded-edge shading radius (0 = sharp).
    round: f32,
    /// Use marks and uneven gloss (0 = none), Bob's `wear=` and `rough_var=`.
    wear: f32,
    rough_var: f32,
    /// Anisotropy: alpha along the brush frame's `t` is `a / asp`, along `b`
    /// `a * asp` (1 = isotropic), the brush kind and the hit's brush direction.
    asp: f32,
    brush: u8,
    bt: Vec3,
    /// Grime in crevices 0..1 (Bob's `dirt=`).
    dirt: f32,
    /// Subsurface: weight 0..1, mean free path per channel, walk colour
    /// (linear; zero = the albedo).
    sss: f32,
    sss_radius: Vec3,
    sss_color: Vec3,
    /// Plain Lambert only: the surface a subsurface walk leaves through
    /// (Bob's `lam`), which has no specular lobe.
    lambert: bool,
}

impl Material {
    fn prepare(surface: &Surface, textures: &[String]) -> Self {
        let albedo = sampling::srgb_to_linear(surface.color);
        let metallic = surface.metallic.clamp(0.0, 1.0);
        let roughness = surface.roughness.clamp(0.0, 1.0);
        let transmission = surface.transmission.clamp(0.0, 1.0);
        let clearcoat = surface.clearcoat.clamp(0.0, 1.0);
        let emissive = sampling::srgb_to_linear(surface.emission);
        let emission_strength = surface.emission_strength.max(0.0);
        // The coat is its own lobe over the base (Bob's coat): F0 is the
        // base's only, the coat has a 4% Fresnel of its own.
        let f0 = Vec3::splat(0.04).lerp(albedo, metallic);
        let slot = |path: &Option<String>| {
            path.as_ref()
                .and_then(|path| textures.iter().position(|known| known == path))
                .map(|slot| slot as u32)
        };
        Self {
            albedo,
            metallic,
            alpha: alpha_of(roughness),
            opacity: surface.alpha.clamp(0.0, 1.0),
            f0,
            // The opaque share of a partly transmissive surface.
            diffuse: (1.0 - metallic) / PI * (1.0 - transmission),
            emission: emissive * emission_strength,
            transmission,
            ior: surface.ior.clamp(1.0, 4.0),
            sheen: surface.sheen.clamp(0.0, 1.0),
            texture: slot(&surface.texture),
            rough_texture: slot(&surface.rough_texture),
            bump_texture: slot(&surface.bump_texture),
            uv_scale: 1.0 / surface.tscale.max(1e-3),
            bump: surface.bump,
            clearcoat,
            coat_alpha: alpha_of(surface.clearcoat_roughness),
            sheen_color: sampling::srgb_to_linear(surface.sheen_color),
            sheen_roughness: surface.sheen_roughness.clamp(0.0, 1.0),
            edge: sampling::srgb_to_linear(surface.edge),
            depth: surface.depth.max(0.0),
            roughness,
            shader: surface.shader,
            emissive,
            emission_strength,
            origin: Vec3::ZERO,
            half_height: 1.0,
            round: surface.round.max(0.0),
            wear: surface.wear.clamp(0.0, 1.0),
            rough_var: surface.rough_var.clamp(0.0, 1.0),
            asp: {
                let aniso = surface.aniso.clamp(0.0, 1.0);
                if aniso <= 0.0 { 1.0 } else { (1.0 - 0.9 * aniso).sqrt() }
            },
            brush: surface.brush,
            bt: Vec3::ZERO,
            dirt: surface.dirt.clamp(0.0, 1.0),
            sss: surface.subsurface.clamp(0.0, 1.0),
            sss_radius: Vec3::from(surface.sss_radius).max(Vec3::splat(1e-7)),
            sss_color: sampling::srgb_to_linear(surface.sss_color),
            lambert: false,
        }
    }

    /// Give the material its part's frame: the shaders' object space (the
    /// part's centre) and the height the gradient pattern spans.
    fn place(&mut self, origin: Vec3, half_height: f32) {
        self.origin = origin;
        self.half_height = half_height.max(1e-6);
    }

    /// The absorption medium of this material: its colour (linear, floored
    /// above zero) and extinction `1 / depth`, or zero when it has no depth
    /// or no transmission (Bob's `medium`).
    fn medium(&self) -> (Vec3, f32) {
        if self.depth > 0.0 && self.transmission > 0.0 {
            (self.albedo.max(Vec3::splat(1e-4)), 1.0 / self.depth)
        } else {
            (Vec3::ZERO, 0.0)
        }
    }

    /// Beer-Lambert transmittance over `t` metres of this material's medium.
    fn absorb_medium(&self, t: f32) -> Vec3 {
        absorb(self.medium(), t)
    }

    /// The GGX alpha for `roughness` (the base lobe's).
    fn alpha_for(&self, roughness: f32) -> f32 {
        alpha_of(roughness)
    }

    /// The specular lobe's D(h) and G1(v) at `v`: isotropic GGX, or the
    /// anisotropic one along the brush frame (Bob's `aniso_dg`, which uses the
    /// plain squared roughness rather than the clearcoat-mixed alpha).
    fn spec_dg(&self, n: Vec3, h: Vec3, v: Vec3) -> (f32, f32) {
        if self.asp < 1.0 {
            sampling::aniso_dg(n, h, v, self.roughness * self.roughness, self.asp, self.bt)
        } else {
            (sampling::ggx_d(n.dot(h), self.alpha), sampling::smith_g1(n.dot(v), self.alpha))
        }
    }

    /// This material with its procedural shader and its colour, roughness and
    /// bump maps sampled at the hit (Bob's `eval_material` + `photo`): the
    /// shader recolours and jitters it, the colour map multiplies the albedo,
    /// the roughness map replaces the roughness with its luminance, and the
    /// bump map tilts the shading normal by the height gradient one texel
    /// apart. `p` is the world hit, `n` its shading normal, `dir` the ray,
    /// `footprint` the world size of a pixel there. Returns the material and
    /// the (possibly tilted) normal.
    fn shade(
        &self,
        textures: &[Texture],
        uv: Vec2,
        p: Vec3,
        n: Vec3,
        dir: Vec3,
        footprint: f32,
    ) -> (Self, Vec3) {
        let mut shaded = *self;
        let mut n = n;
        if let Some(shader) = self.shader {
            let out = shader::eval(&shader::Input {
                shader,
                p: p - self.origin,
                n,
                dir,
                origin: self.origin,
                half_height: self.half_height,
                bump: self.bump,
                color: self.albedo,
                roughness: self.roughness,
                metallic: self.metallic,
                emissive: self.emissive,
                emission_strength: self.emission_strength,
                footprint,
            });
            shaded.albedo = out.color;
            shaded.roughness = out.roughness;
            shaded.metallic = out.metallic;
            shaded.emission = out.emission;
            shaded.alpha = self.alpha_for(out.roughness);
            n = out.normal;
        }
        // Bob's surface finish, after the pattern and before the photo maps:
        // use marks, then uneven gloss.
        let local = p - self.origin;
        if self.wear > 0.0 {
            let smudge = shader::fbm(local * 25.0 + Vec3::new(3.1, 7.7, 1.3), 4);
            let gradient = shader::turn_gradient(shader::fbm_d(shader::turn(local) * 250.0, 3).1);
            let tangent = gradient - n * gradient.dot(n);
            // The fine grain fades once a pixel covers it (no moire far away).
            let fade = (1.0 - footprint * 500.0).clamp(0.0, 1.0);
            shaded.albedo *= 1.0 - 0.12 * self.wear * smudge;
            shaded.roughness += self.wear * 0.25 * shader::smooth_range(0.4, 0.8, smudge);
            n = (n - tangent * (self.wear * 0.02 * fade)).normalize_or(n);
        }
        if self.rough_var > 0.0 {
            // Smudges a few cm across with finer streaks inside, on a lattice
            // off the axes.
            shaded.roughness += self.rough_var
                * 0.3
                * shader::smooth_range(0.3, 0.85, shader::fbm(shader::turn(local) * 30.0, 5));
        }
        if self.wear > 0.0 || self.rough_var > 0.0 {
            shaded.alpha = self.alpha_for(shaded.roughness);
        }
        if self.asp < 1.0 {
            // Spun grooves run round the part's vertical axis, sunburst out
            // from it; the default frame runs up vertical faces.
            let radial = Vec3::new(local.x, local.y, 0.0);
            shaded.bt = match self.brush {
                1 => radial,
                2 => Vec3::Z.cross(radial),
                _ => Vec3::ZERO,
            };
        }
        let uv = uv * self.uv_scale;
        if let Some(slot) = self.texture {
            shaded.albedo *= textures[slot as usize].sample(uv);
        }
        if let Some(slot) = self.rough_texture {
            let roughness = luminance(textures[slot as usize].sample(uv)).clamp(0.0, 1.0);
            shaded.roughness = roughness;
            shaded.alpha = self.alpha_for(roughness);
        }
        if let Some(slot) = self.bump_texture {
            if self.bump != 0.0 {
                let map = &textures[slot as usize];
                let (du, dv) = (
                    Vec2::new(1.0 / map.width as f32, 0.0),
                    Vec2::new(0.0, 1.0 / map.height as f32),
                );
                let height = |offset: Vec2| luminance(map.sample(uv + offset));
                let (h0, hu, hv) = (height(Vec2::ZERO), height(du), height(dv));
                let (t, b) = sampling::onb(n);
                let tilt = t * (hu - h0) + b * (hv - h0);
                n = (n - tilt * self.bump).normalize_or(n);
            }
        }
        // The albedo changed: the metal's F0 and the diffuse share follow it.
        shaded.sync();
        (shaded, n)
    }

    /// Re-derive the dependent material values after the albedo or roughness
    /// changed: the metal's F0, the diffuse share and the base GGX alpha.
    fn sync(&mut self) {
        self.f0 = Vec3::splat(0.04).lerp(self.albedo, self.metallic);
        self.diffuse = (1.0 - self.metallic) / PI * (1.0 - self.transmission);
        self.alpha = self.alpha_for(self.roughness);
    }

    /// The selection probabilities of the three lobes (diffuse, base
    /// specular, coat) at `nv = n.v`, from their energies (Bob's
    /// `lobe_probs`): a metal is mostly specular, a dielectric mostly diffuse
    /// at normal incidence and up to half specular at grazing, and a coat
    /// takes its own Fresnel-weighted share.
    fn lobe_probabilities(&self, nv: f32) -> (f32, f32, f32) {
        if self.lambert {
            return (1.0, 0.0, 0.0);
        }
        let f0 = luminance(self.f0);
        let fw = (1.0 - nv.clamp(0.0, 1.0)).powi(5);
        let ws = f0 + (1.0 - f0) * fw;
        let wd = (1.0 - self.metallic) * luminance(self.albedo);
        let wc = self.clearcoat * (0.04 + 0.96 * fw);
        let total = ws + wd + wc + 1e-6;
        let ps = (ws / total).clamp(0.1, 0.95);
        let pc = if self.clearcoat > 0.0 { (wc / total).clamp(0.05, 0.5) } else { 0.0 };
        let pd = (1.0 - ps - pc).max(0.0);
        (pd, ps, pc)
    }

    /// The solid-angle density of the specular lobe at `h` (the half vector of
    /// `v` and the sampled direction), Bob's `ggx_pdf` with the anisotropic D
    /// and G1 when brushed.
    fn spec_pdf(&self, n: Vec3, h: Vec3, v: Vec3) -> f32 {
        let nv = n.dot(v);
        if nv <= 0.0 || n.dot(h) <= 0.0 || v.dot(h) <= 0.0 {
            return 0.0;
        }
        let (d, g1) = self.spec_dg(n, h, v);
        d * g1 / (4.0 * nv)
    }

    /// The coat lobe's solid-angle density at `h`: the same visible-normal
    /// form with the coat's own alpha.
    fn coat_pdf(&self, n: Vec3, h: Vec3, v: Vec3) -> f32 {
        let nv = n.dot(v);
        if nv <= 0.0 || n.dot(h) <= 0.0 || v.dot(h) <= 0.0 {
            return 0.0;
        }
        sampling::ggx_d(n.dot(h), self.coat_alpha) * sampling::smith_g1(nv, self.coat_alpha)
            / (4.0 * nv)
    }

    /// The solid-angle density of the combined BSDF at `l`: the three-lobe
    /// mixture weighted by the selection probabilities. `l` must be above the
    /// shading normal.
    fn bsdf_pdf(&self, n: Vec3, v: Vec3, l: Vec3) -> f32 {
        let nl = n.dot(l);
        if nl <= 0.0 {
            return 0.0;
        }
        let nv = n.dot(v).max(1e-4);
        let (pd, ps, pc) = self.lobe_probabilities(nv);
        let h = (v + l).normalize_or_zero();
        if h == Vec3::ZERO {
            return 0.0;
        }
        let mut pdf = pd * (nl / PI);
        if ps > 0.0 {
            pdf += ps * self.spec_pdf(n, h, v);
        }
        if pc > 0.0 {
            pdf += pc * self.coat_pdf(n, h, v);
        }
        // The transmissive share is a delta lobe: at a finite direction only
        // the opaque share has density.
        pdf * (1.0 - self.transmission)
    }

    /// The BSDF value at `l` (no cosine): the Lambertian lobe, the GGX
    /// microfacet lobe and the coat over them.
    fn eval(&self, n: Vec3, v: Vec3, l: Vec3) -> Vec3 {
        let opaque = 1.0 - self.transmission;
        if self.lambert {
            // The surface a subsurface walk leaves through: plain Lambert.
            return self.albedo * (1.0 / PI);
        }
        let nv = n.dot(v).max(1e-4);
        let nl = n.dot(l).max(1e-4);
        let h = (v + l).normalize_or_zero();
        let vh = if h == Vec3::ZERO { 0.0 } else { v.dot(h).max(0.0) };
        let mut brdf = Vec3::ZERO;
        if self.metallic < 1.0 {
            brdf += self.albedo * self.diffuse;
        }
        if self.sheen > 0.0 && h != Vec3::ZERO {
            // A fabric sheen: Charlie's distribution with the sheen's own
            // roughness and colour (bobeRS's extra fields; Bob's sheen is
            // the plain (1 - v.h)^5 add).
            let d = sampling::charlie_d(n.dot(h).max(1e-4), self.sheen_roughness);
            brdf += self.sheen_color * (self.sheen * d * sampling::charlie_vis(nv, nl));
        }
        if h != Vec3::ZERO {
            // The metal's Fresnel: a plain Schlick on F0, or - with Bob's
            // `edge=` tint - his complex-IOR conductor curve blended in by the
            // metalness.
            let fresnel = if self.metallic > 0.0 && self.edge.max_element() > 0.0 {
                let b = self.albedo;
                sampling::schlick(Vec3::splat(0.04), vh).lerp(
                    Vec3::new(
                        fresnel_metal(vh, b.x, self.edge.x),
                        fresnel_metal(vh, b.y, self.edge.y),
                        fresnel_metal(vh, b.z, self.edge.z),
                    ),
                    self.metallic,
                )
            } else {
                sampling::schlick(self.f0, vh)
            };
            let (d, g1v) = self.spec_dg(n, h, v);
            let g = if self.asp < 1.0 {
                g1v * self.spec_dg(n, h, l).1
            } else {
                sampling::smith_g2(nv, nl, self.alpha)
            };
            brdf += fresnel * (d * g / (4.0 * nv * nl)) * opaque;
            if self.clearcoat > 0.0 {
                // The coat: a glossy dielectric layer over everything. It
                // takes part of the light below it and adds its own 4%
                // Fresnel reflection (Bob's coat lobe).
                let fc = 0.04 + 0.96 * (1.0 - vh).powi(5);
                let dc = sampling::ggx_d(n.dot(h), self.coat_alpha);
                let gc = sampling::smith_g1(nv, self.coat_alpha)
                    * sampling::smith_g1(nl, self.coat_alpha);
                brdf = brdf * (1.0 - fc * self.clearcoat)
                    + Vec3::splat(self.clearcoat * fc * dc * gc / (4.0 * nv * nl)) * opaque;
            }
        }
        brdf
    }

    /// One sample of the combined BSDF at `v`: the direction, the throughput
    /// factor `f * cos / pdf` and the mixture density at that direction.
    /// `u_lobe` picks the lobe, `(u1, u2)` the direction. `None` when the
    /// sampled direction is below the shading normal.
    ///
    /// The weight uses the *full* BSDF at the sampled direction, not just the
    /// lobe that generated it: with one sample per vertex the estimator for
    /// each lobe strategy is `f_total * cos * w_lobe / p_lobe`, and only
    /// `sum(w_lobe) = 1` makes the pair unbiased. A diffuse sample that lands
    /// in the specular peak must still carry the specular BRDF value.
    fn sample(
        &self,
        n: Vec3,
        v: Vec3,
        u_lobe: f32,
        u1: f32,
        u2: f32,
    ) -> Option<(Vec3, Vec3, f32)> {
        let nv = n.dot(v).max(1e-4);
        let (pd, ps, pc) = self.lobe_probabilities(nv);
        let l = if u_lobe < pd {
            sampling::cosine_hemisphere(n, u1, u2)
        } else if u_lobe < pd + ps {
            let h = if self.asp < 1.0 {
                let a = self.roughness * self.roughness;
                let (t, b) = sampling::brush_frame(n, self.bt);
                sampling::sample_ggx_vndf_aniso(
                    n,
                    t,
                    b,
                    v,
                    (a / self.asp).min(1.0),
                    a * self.asp,
                    u1,
                    u2,
                )
            } else {
                sampling::sample_ggx_vndf(n, v, self.alpha, u1, u2)
            };
            let l = (-v).reflect(h);
            if n.dot(l) <= 0.0 {
                return None;
            }
            l
        } else {
            let h = sampling::sample_ggx_vndf(n, v, self.coat_alpha, u1, u2);
            let l = (-v).reflect(h);
            if n.dot(l) <= 0.0 {
                return None;
            }
            l
        };
        let nl = n.dot(l);
        if nl <= 0.0 {
            return None;
        }
        let h = (v + l).normalize_or_zero();
        let mut pdf = pd * (nl / PI);
        if ps > 0.0 && h != Vec3::ZERO {
            pdf += ps * self.spec_pdf(n, h, v);
        }
        if pc > 0.0 && h != Vec3::ZERO {
            pdf += pc * self.coat_pdf(n, h, v);
        }
        let pdf = pdf.max(1e-8);
        Some((l, self.eval(n, v, l) * (nl / pdf), pdf))
    }

    /// One sample of the smooth dielectric interface: Fresnel chooses between
    /// reflection and Snell refraction (total internal reflection always
    /// reflects). `n` is the geometric normal oriented against `dir` and
    /// `entering` says the ray crosses from the outside in. Returns the next
    /// direction, the throughput factor and whether it refracted; the choice
    /// is exact, so the weight is only the radiance compression
    /// `(eta_i / eta_t)^2`, which nets to one across a closed object.
    fn sample_glass(&self, n: Vec3, dir: Vec3, entering: bool, u: f32) -> (Vec3, Vec3, bool) {
        let eta = if entering { 1.0 / self.ior } else { self.ior };
        let cos_i = (-dir).dot(n).max(1e-4);
        let fresnel = sampling::fresnel_dielectric(cos_i, eta);
        let reflected = dir - n * (2.0 * dir.dot(n));
        if u < fresnel {
            (reflected, Vec3::ONE, false)
        } else {
            match sampling::refract(dir, n, eta) {
                Some(next) => (next, Vec3::splat(eta * eta), true),
                None => (reflected, Vec3::ONE, false),
            }
        }
    }
}

/// The power heuristic: the weight of the strategy whose density is `a`
/// against the one whose density is `b`. The two weights sum to one.
fn power_heuristic(a: f32, b: f32) -> f32 {
    let (a2, b2) = (a * a, b * b);
    if a2 + b2 <= 0.0 { 0.0 } else { a2 / (a2 + b2) }
}

/// A spot light's cone mask for the direction `toward` (from the light to the
/// shading point) against the light's `dir`: 1 in the core, a smooth falloff
/// over the blended edge, 0 outside.
fn cone_factor(cos_out: f32, cos_in: f32, toward: Vec3, dir: Vec3) -> f32 {
    let ca = toward.dot(dir);
    if ca <= cos_out {
        return 0.0;
    }
    let s = ((ca - cos_out) / (cos_in - cos_out).max(1e-6)).clamp(0.0, 1.0);
    smoothstep(s)
}

/// The perceptual luminance of a linear colour: the weight light selection and
/// the clamp are measured in.
fn luminance(c: Vec3) -> f32 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

/// A triangle's area in world space.
fn triangle_area(triangle: &Triangle) -> f32 {
    0.5 * (Vec3::from(triangle.v[1]) - Vec3::from(triangle.v[0]))
        .cross(Vec3::from(triangle.v[2]) - Vec3::from(triangle.v[0]))
        .length()
}

/// The solid angle of the spherical triangle `a, b, c` (unit vectors) on the
/// unit sphere: Van Oosterom-Strackee's form of Girard's theorem,
/// `tan(Ω/2) = |a·(b×c)| / (1 + a·b + b·c + c·a)` with atan2 for the quadrant.
/// The solid-angle sampler works in the bounding cone, so only the tests
/// (which check the sampler against the exact rectangle solid angle) use it.
#[cfg(test)]
fn spherical_triangle_area(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let numerator = a.dot(b.cross(c)).abs();
    let denominator = 1.0 + a.dot(b) + b.dot(c) + c.dot(a);
    2.0 * numerator.atan2(denominator)
}

/// Whether a rectangle light is better sampled by solid angle than by area at
/// `p`: when the area sampler's weight `1/q_A = d²/cos` at the worst corner is
/// more than ten times the centre's, its heavy tail dominates its variance.
/// Both densities are exact, so the choice is a pure variance decision
/// (measured: 62x lower variance for solid angle on a 4x4 light 0.3 m away,
/// while area wins by 1.05x-15x in ordinary framing).
fn sample_by_solid_angle(
    p: Vec3,
    center: Vec3,
    edge_u: Vec3,
    edge_v: Vec3,
    normal: Vec3,
) -> bool {
    let weight = |q: Vec3| {
        let to = q - p;
        let d2 = to.length_squared().max(1e-6);
        let cos = (-to / d2.sqrt()).dot(normal).max(1e-3);
        d2 / cos
    };
    let centre = weight(center);
    let mut corner = 0.0f32;
    for (a, b) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
        corner = corner.max(weight(center + edge_u * a + edge_v * b));
    }
    corner > 10.0 * centre
}

/// The solid angle a rectangle (centre `center`, half-extent vectors `edge_u`
/// and `edge_v`) subtends from `p`, as the sum of its two spherical triangles.
/// The sampler itself works in the bounding cone; the tests use this to check
/// that the cone sampler's accepted directions cover exactly the rectangle.
#[cfg(test)]
fn rectangle_solid_angle(p: Vec3, center: Vec3, edge_u: Vec3, edge_v: Vec3) -> f32 {
    let corner = |a: f32, b: f32| (center + edge_u * a + edge_v * b - p).normalize_or_zero();
    let (p0, p1, p2, p3) =
        (corner(-0.5, -0.5), corner(0.5, -0.5), corner(0.5, 0.5), corner(-0.5, 0.5));
    spherical_triangle_area(p0, p1, p2) + spherical_triangle_area(p0, p2, p3)
}

/// The bounding cone of a rectangle from `p`: its axis and the cosine of its
/// half angle (the farthest corner). `None` when `p` is on the plane.
fn rectangle_cone(p: Vec3, center: Vec3, edge_u: Vec3, edge_v: Vec3) -> Option<(Vec3, f32)> {
    let to = center - p;
    let distance = to.length();
    if distance < 1e-6 {
        return None;
    }
    let axis = to / distance;
    let mut cos_max = 1.0f32;
    for (a, b) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
        let dir = (center + edge_u * a + edge_v * b - p).normalize_or_zero();
        cos_max = cos_max.min(axis.dot(dir));
    }
    Some((axis, cos_max.clamp(-1.0, 1.0 - 1e-6)))
}

/// Sample a direction uniformly in the bounding cone of a rectangle and keep
/// it only when it lands on the rectangle. Returns the direction, the distance
/// to it and the density: uniform in the cone, `1 / Ω_cone`, for every
/// accepted direction (a rejected sample contributes zero, so the cone's
/// density - not the rectangle's solid angle - is the one MIS must use).
fn sample_rectangle_solid_angle(
    p: Vec3,
    center: Vec3,
    edge_u: Vec3,
    edge_v: Vec3,
    normal: Vec3,
    u1: f32,
    u2: f32,
) -> Option<(Vec3, f32, f32)> {
    let (axis, cos_max) = rectangle_cone(p, center, edge_u, edge_v)?;
    // The emitting side only: `normal` points from the light into the scene.
    if axis.dot(normal) >= 0.0 {
        return None;
    }
    // Uniform in the cap: cos over [cos_max, 1], azimuth uniform.
    let cos_theta = 1.0 - u1 * (1.0 - cos_max);
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let phi = TAU * u2;
    let (t, b) = sampling::onb(axis);
    let wi = (t * phi.cos() + b * phi.sin()) * sin_theta + axis * cos_theta;
    // Does it hit the rectangle?
    let denom = wi.dot(normal);
    if denom.abs() < 1e-9 {
        return None;
    }
    let t_hit = (center - p).dot(normal) / denom;
    if t_hit <= 1e-6 {
        return None;
    }
    let rel = p + wi * t_hit - center;
    if (rel.dot(edge_u) / edge_u.length_squared()).abs() > 0.5
        || (rel.dot(edge_v) / edge_v.length_squared()).abs() > 0.5
    {
        return None;
    }
    Some((wi, t_hit, 1.0 / (TAU * (1.0 - cos_max))))
}

/// One emissive triangle in the light-sampling CDF: its slot in the BVH, its
/// area, the power it emits (`luminance(emission) * area`) and the cumulative
/// power up to and including it.
#[derive(Clone, Copy, Debug)]
struct Emitter {
    triangle: u32,
    area: f32,
    weight: f32,
    cdf: f32,
}

enum PreparedLightKind {
    /// A sphere: its radius softens the highlight and the shadow.
    Point { radius: f32 },
    /// A point inside a cone: cosines of the outer and inner half angles.
    Spot { radius: f32, cos_out: f32, cos_in: f32 },
    /// A rectangle: the two edge vectors and its emission normal.
    Area { edge_u: Vec3, edge_v: Vec3, normal: Vec3 },
    /// `dir` points toward the sun.
    Sun,
}

struct PreparedLight {
    kind: PreparedLightKind,
    at: Vec3,
    dir: Vec3,
    color: Vec3,
    power: f32,
    /// Selection weight (power times colour), the base of the
    /// contribution-aware pick.
    weight: f32,
    /// Sun: cosine of the disk's angular radius (1 = a delta sun) and the
    /// disk's emitted radiance (zero for a delta).
    cos_max: f32,
    le: Vec3,
    /// Visible to camera rays: the world sun's disk is drawn (Bob's `camera`
    /// flag), while a `light("sun")` is only sampled as a light.
    camera_visible: bool,
}

fn prepare_light(light: &Light) -> PreparedLight {
    let color = sampling::srgb_to_linear(light.color);
    let kind = match light.kind {
        LightKind::Point => PreparedLightKind::Point { radius: light.radius.max(0.0) },
        LightKind::Spot => {
            // Blender's convention (as in Bob): a spot has the intensity of a
            // point light of the same power, masked by the cone.
            let half = (light.angle.clamp(0.0, 180.0) * 0.5).to_radians();
            let blend = light.blend.clamp(0.0, 1.0);
            PreparedLightKind::Spot {
                radius: light.radius.max(0.0),
                cos_out: half.cos(),
                cos_in: (half * (1.0 - blend)).cos(),
            }
        }
        LightKind::Sun => PreparedLightKind::Sun,
        LightKind::Area => {
            let normal = light.dir.normalize_or(-Vec3::Z);
            let reference = if normal.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
            let right = normal.cross(reference).normalize_or(Vec3::X);
            let up = right.cross(normal).normalize_or(Vec3::Y);
            let height = if light.size.1 > 0.0 { light.size.1 } else { light.size.0 };
            PreparedLightKind::Area {
                edge_u: right * light.size.0.max(1e-3),
                edge_v: up * height.max(1e-3),
                normal,
            }
        }
    };
    // A sun's disk: `radius` is its angular diameter in degrees. The radiance
    // is the irradiance spread over the disk's solid angle, so what next-event
    // estimation integrates is the same as a delta sun.
    let mut cos_max = 1.0;
    let mut le = Vec3::ZERO;
    if light.kind == LightKind::Sun {
        let half = (light.radius.clamp(0.0, 180.0) * 0.5).to_radians();
        cos_max = half.cos();
        let omega = TAU * (1.0 - cos_max);
        if omega > 1e-9 {
            le = color * (light.power.max(0.0) / omega);
        } else {
            cos_max = 1.0;
        }
    }
    PreparedLight {
        kind,
        at: light.at,
        dir: light.dir,
        color,
        power: light.power.max(0.0),
        weight: light.power.max(0.0) * color.max_element().max(1e-6),
        cos_max,
        le,
        camera_visible: false,
    }
}

struct PreparedCamera {
    pos: Vec3,
    fwd: Vec3,
    right: Vec3,
    up: Vec3,
    tan_half: f32,
    aspect: f32,
    /// The thin lens's radius (0 = pinhole) and the focal plane distance.
    aperture: f32,
    focus: f32,
}

impl PreparedCamera {
    /// The camera ray through image point `(px, py)` from lens offset
    /// `(lens_x, lens_y)`: all lens rays through a pixel meet on the focal
    /// plane, so a point there renders exactly as a pinhole would.
    fn ray(&self, px: f32, py: f32, lens_x: f32, lens_y: f32) -> Ray {
        let dir = self.fwd
            + self.right * (px * self.tan_half * self.aspect)
            + self.up * (py * self.tan_half);
        if self.aperture <= 0.0 {
            return Ray { origin: self.pos, dir: dir.normalize_or_zero() };
        }
        let focus_point = self.pos + dir * self.focus;
        let origin = self.pos + self.right * lens_x + self.up * lens_y;
        Ray { origin, dir: (focus_point - origin).normalize_or_zero() }
    }
}

#[derive(Clone, Copy)]
struct Ray {
    origin: Vec3,
    dir: Vec3,
}

impl Ray {
    fn at(&self, t: f32) -> Vec3 {
        self.origin + self.dir * t
    }
}

/// A BSDF-sampled ray meeting an analytic light: the distance along the ray,
/// the light's index and the point hit.
#[derive(Clone, Copy)]
struct LightHit {
    t: f32,
    light: usize,
    point: Vec3,
}

/// One path sample's contribution to the denoiser's auxiliary buffers: the
/// first hit's albedo and shading normal. A ray that only sees the sky leaves
/// the default (no albedo modulation, no normal), as OIDN expects.
#[derive(Clone, Copy, Debug)]
struct AovSample {
    albedo: Vec3,
    normal: Vec3,
}

impl Default for AovSample {
    fn default() -> Self {
        Self { albedo: Vec3::ONE, normal: Vec3::ZERO }
    }
}

/// Bins of the sky's 1D direction table (over `z` in `[-1, 1]`).
const SKY_BINS: usize = 64;

/// A luminance table over an equirect HDRI for importance sampling: the
/// marginal CDF over rows and one conditional CDF per row, weighted by the
/// texel solid angle, so the direction density is exactly the map's radiance
/// over the sphere (up to the table's resolution).
struct EnvDistribution {
    width: usize,
    height: usize,
    /// The table's luminance per cell.
    luminance: Vec<f32>,
    /// Cumulative row weights and per-row cumulative column weights.
    marginal: Vec<f32>,
    conditional: Vec<f32>,
    total: f32,
    /// `∫ L dω` over the table: the map's irradiance-like power.
    radiance_integral: f32,
}

impl EnvDistribution {
    /// The table is capped: HDRI pixels are far finer than a sampling CDF
    /// needs, and every lookup after this is over the small table.
    const MAX_WIDTH: usize = 64;
    const MAX_HEIGHT: usize = 32;

    fn build(map: &hdr::EnvMap) -> Self {
        let width = map.width.clamp(1, Self::MAX_WIDTH);
        let height = map.height.clamp(1, Self::MAX_HEIGHT);
        let dtheta = PI / height as f32;
        let dphi = TAU / width as f32;
        let mut cell_luminance = vec![0.0f32; width * height];
        let mut marginal = vec![0.0f32; height];
        let mut conditional = vec![0.0f32; width * height];
        let mut total = 0.0f32;
        let mut radiance_integral = 0.0f32;
        for row in 0..height {
            let theta = (row as f32 + 0.5) * dtheta;
            let (sin, cos) = theta.sin_cos();
            let mut row_sum = 0.0;
            for col in 0..width {
                let phi = (col as f32 + 0.5) * dphi;
                let dir = Vec3::new(sin * phi.cos(), sin * phi.sin(), cos);
                let l = luminance(map.sample(dir));
                let cell = row * width + col;
                cell_luminance[cell] = l;
                // A cell's solid angle is sin(theta) dtheta dphi.
                radiance_integral += l * sin * dtheta * dphi;
                row_sum += l * sin;
                conditional[cell] = row_sum;
            }
            total += row_sum;
            marginal[row] = total;
        }
        Self { width, height, luminance: cell_luminance, marginal, conditional, total, radiance_integral }
    }

    /// A direction sampled proportionally to the map's radiance, and its
    /// solid-angle density.
    fn sample(&self, u1: f32, u2: f32) -> (Vec3, f32) {
        if self.total <= 0.0 {
            return (Vec3::Z, 0.0);
        }
        let dtheta = PI / self.height as f32;
        let dphi = TAU / self.width as f32;
        let target = u1 * self.total;
        let row = self.marginal.iter().position(|&cdf| cdf >= target).unwrap_or(self.height - 1);
        let before = if row == 0 { 0.0 } else { self.marginal[row - 1] };
        let row_weight = self.marginal[row] - before;
        let frac = if row_weight > 0.0 {
            ((target - before) / row_weight).clamp(0.0, 0.999_999)
        } else {
            0.5
        };
        let theta = (row as f32 + frac) * dtheta;

        let target = u2 * row_weight;
        let base = row * self.width;
        let col = (0..self.width)
            .find(|&col| self.conditional[base + col] >= target)
            .unwrap_or(self.width - 1);
        let before = if col == 0 { 0.0 } else { self.conditional[base + col - 1] };
        let col_weight = self.conditional[base + col] - before;
        let frac = if col_weight > 0.0 {
            ((target - before) / col_weight).clamp(0.0, 0.999_999)
        } else {
            0.5
        };
        let phi = (col as f32 + frac) * dphi;

        let (sin, cos) = theta.sin_cos();
        let dir = Vec3::new(sin * phi.cos(), sin * phi.sin(), cos);
        (dir, self.pdf_cell(row, col, dtheta, dphi))
    }

    /// The solid-angle density at `dir`.
    fn pdf(&self, dir: Vec3) -> f32 {
        if self.total <= 0.0 {
            return 0.0;
        }
        let (u, v) = hdr::EnvMap::coords(dir);
        let dtheta = PI / self.height as f32;
        let dphi = TAU / self.width as f32;
        let row = ((v * self.height as f32) as usize).min(self.height - 1);
        let col = ((u * self.width as f32) as usize).min(self.width - 1);
        self.pdf_cell(row, col, dtheta, dphi)
    }

    fn pdf_cell(&self, row: usize, col: usize, dtheta: f32, dphi: f32) -> f32 {
        self.luminance[row * self.width + col] / (self.total * dtheta * dphi)
    }
}

struct Prepared {
    bvh: Bvh,
    materials: Vec<Material>,
    /// The colour maps the materials sample, in the slots `Material::texture`
    /// indexes.
    textures: Vec<Texture>,
    lights: Vec<PreparedLight>,
    /// Every emissive triangle, by emitted power.
    emitters: Vec<Emitter>,
    /// The summed selection weight of the emissive triangles.
    emitter_total: f32,
    /// The sky the scene sees (gradient or physical) with its sampling table.
    sky: SkyModel,
    /// Distance fog along each ray segment (density 0 = off).
    fog: Fog,
    /// Per triangle edge, the neighbour's face normal across a hard edge
    /// (three per triangle, indexed by `Triangle::edge`); empty unless a
    /// material rounds its edges.
    edge_normals: Vec<Vec3>,
    /// The sky's selection weight (`4π * ∫ luminance dω`), 0 when it is black.
    sky_weight: f32,
    /// Luminance per `z` bin (the bin centres) and its cumulative sum: the
    /// direction-sampling CDF.
    sky_l: [f32; SKY_BINS],
    sky_l_total: f32,
    sky_cdf: [f32; SKY_BINS],
    /// An HDRI replacing the gradient sky, and its sampling table.
    env: Option<hdr::EnvMap>,
    env_dist: Option<EnvDistribution>,
    camera: PreparedCamera,
    width: usize,
    height: usize,
    spp: usize,
    bounces: usize,
    clamp: f32,
    seed: u64,
    threads: usize,
    /// Keep the first-hit albedo/normal buffers for the denoiser.
    capture_aovs: bool,
    /// Post-process strengths on the linear frame (0 = off).
    bloom: f32,
    lens: f32,
    /// RGBA output: colour is the mean of the rays that hit, alpha their share.
    transparent: bool,
}

/// The three-band sky radiance along `dir`: horizon to top above the horizon,
/// horizon to bottom below it. Depends only on the direction's `z`.
fn sky_color(top: Vec3, horizon: Vec3, bottom: Vec3, dir: Vec3) -> Vec3 {
    let d = dir.normalize_or_zero();
    if d.z >= 0.0 {
        horizon.lerp(top, smoothstep(d.z.powf(0.7)))
    } else {
        horizon.lerp(bottom, smoothstep((-d.z).powf(0.5)))
    }
}

/// `smoothstep` of `x` over `[a, b]` (Bob's `smooth_step`).
fn smooth_range(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Optical transmittance toward elevation cosine `z`: Rayleigh and Mie
/// extinction (the Mie scaled by `k`, for light that scattered high up) and
/// ozone, over a Kasten-Young air mass. Bob's `sky_tr`.
fn sky_transmittance(haze: f32, z: f32, k: f32) -> Vec3 {
    let z = z.max(0.0) * 800.0;
    let air_mass = (z * z + 1601.0).sqrt() - z;
    let rayleigh = Vec3::new(0.046, 0.108, 0.265);
    let mie = Vec3::splat(0.023 * haze);
    let ozone = Vec3::new(0.03, 0.035, 0.002);
    let optical = (rayleigh + mie) * k + ozone;
    let depth = optical * -air_mass;
    Vec3::new(depth.x.exp(), depth.y.exp(), depth.z.exp())
}

/// The analytic sky: Bob's three-band gradient, or his physical clear-sky
/// model when `physical` (the haze / Mie turbidity) is above zero.
#[derive(Clone, Copy)]
struct SkyModel {
    top: Vec3,
    horizon: Vec3,
    bottom: Vec3,
    strength: f32,
    physical: f32,
    sun_dir: Vec3,
    sun_strength: f32,
    /// Light-pollution glow at the horizon and the elevation over which it fades.
    glow: Vec3,
    glow_height: f32,
}

impl SkyModel {
    /// Bob's glow: strongest at and below the horizon, fading as
    /// `exp(-sin(elevation) / glow_height)` above it.
    fn glow_at(&self, z: f32) -> Vec3 {
        self.glow * (-z.max(0.0) / self.glow_height.max(1e-3)).exp()
    }

    fn gradient(&self, dir: Vec3) -> Vec3 {
        sky_color(self.top, self.horizon, self.bottom, dir) * self.strength
            + self.glow_at(dir.normalize_or_zero().z)
    }

    /// The sky along `dir`: the gradient, or single scattering (Rayleigh plus
    /// a Henyey-Greenstein Mie phase) lit by the sun as seen through the air,
    /// fading as the sun sinks into the Earth's shadow. The physical model
    /// blends into the ground band below the horizon.
    fn radiance(&self, dir: Vec3) -> Vec3 {
        if self.physical <= 0.0 {
            return self.gradient(dir);
        }
        let d = dir.normalize_or_zero();
        let haze = self.physical;
        let sun = self.sun_dir;
        let cg = d.dot(sun).clamp(-1.0, 1.0);
        let mie = 0.021 * haze;
        let hg = 1.5776 - 1.52 * cg;
        let pm = mie * 0.0337 / (hg * hg.sqrt()).max(1e-6);
        let rayleigh = Vec3::new(0.046, 0.108, 0.265);
        let scatter = rayleigh * (0.0597 * (1.0 + cg * cg)) + Vec3::splat(pm);
        let extinction = rayleigh + Vec3::splat(mie * 1.1);
        let view = sky_transmittance(haze, d.z, 1.0);
        // Light scattered higher up crossed less air; a second, short path
        // stands in for multiple scattering, which keeps the sky blue as the
        // sun sets.
        let k = 1.0 - d.z.clamp(0.0, 1.0);
        let sun_air = sky_transmittance(haze, sun.z, k * k * k * k)
            + sky_transmittance(haze, sun.z, 0.15) * 0.2;
        let ratio =
            Vec3::new(scatter.x / extinction.x, scatter.y / extinction.y, scatter.z / extinction.z);
        let lit = ratio
            * (Vec3::ONE - view)
            * sun_air
            * (4.0 * self.sun_strength * self.strength * smooth_range(-0.12, 0.0, sun.z));
        lit.lerp(self.bottom * luminance(lit), (-d.z).max(0.0).sqrt()) + self.glow_at(d.z)
    }
}

/// Distance fog, Bob's `world(fog=, fog_color=, fog_height=)`: an
/// exponential attenuator along each ray segment, with an optional height
/// falloff.
#[derive(Clone, Copy)]
struct Fog {
    /// Extinction per metre at z = 0.
    density: f32,
    /// The in-scattered colour (`fog_color * strength`; a physical sky
    /// replaces it with the sky along the ray).
    color: Vec3,
    /// The height over which the density falls by e; 0 = uniform.
    height: f32,
}

impl Fog {
    /// The optical depth along `origin + dir * t` for `t` in `[0, tmax]`: the
    /// closed-form integral of `density * exp(-z / height)`, as in Bob.
    fn optical_depth(&self, origin: Vec3, dir: Vec3, tmax: f32) -> f32 {
        let mut od = self.density * tmax;
        if self.height > 0.0 {
            let a = (dir.z * tmax / self.height).max(-700.0);
            od *= (-origin.z / self.height).exp()
                * if a.abs() < 1e-6 { 1.0 } else { (1.0 - (-a).exp()) / a };
        }
        od.max(0.0)
    }
}

impl Prepared {
    fn sky(&self, dir: Vec3) -> Vec3 {
        match &self.env {
            Some(map) => map.sample(dir) * self.sky.strength,
            None => self.sky.radiance(dir),
        }
    }

    /// A direction sampled proportionally to the sky's luminance, and its
    /// solid-angle density. `u1` inverts the `z` CDF, `u2` is the azimuth.
    fn sample_sky(&self, u1: f32, u2: f32) -> (Vec3, f32) {
        if let Some(dist) = &self.env_dist {
            return dist.sample(u1, u2);
        }
        let dz = 2.0 / SKY_BINS as f32;
        let mut bin = 0;
        while bin + 1 < SKY_BINS && self.sky_cdf[bin] < u1 {
            bin += 1;
        }
        let before = if bin == 0 { 0.0 } else { self.sky_cdf[bin - 1] };
        let width = self.sky_cdf[bin] - before;
        let frac = if width > 0.0 { ((u1 - before) / width).clamp(0.0, 0.999_999) } else { 0.5 };
        let z = -1.0 + (bin as f32 + frac) * dz;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = TAU * u2;
        let dir = Vec3::new(r * phi.cos(), r * phi.sin(), z);
        (dir, self.sky_pdf_bin(bin))
    }

    /// The solid-angle density of [`Prepared::sample_sky`] at `dir` (the same
    /// table the sampler inverts, so the MIS weights can never disagree).
    fn sky_pdf(&self, dir: Vec3) -> f32 {
        if self.sky_weight <= 0.0 {
            return 0.0;
        }
        if let Some(dist) = &self.env_dist {
            return dist.pdf(dir);
        }
        let z = dir.normalize_or_zero().z.clamp(-1.0, 1.0);
        let bin = (((z + 1.0) * 0.5) * SKY_BINS as f32)
            .floor()
            .clamp(0.0, SKY_BINS as f32 - 1.0) as usize;
        self.sky_pdf_bin(bin)
    }

    /// The density in `bin`: the bin's luminance over the table's total,
    /// converted from a density over `z` to one over solid angle.
    fn sky_pdf_bin(&self, bin: usize) -> f32 {
        if self.sky_l_total <= 0.0 {
            return 0.0;
        }
        let dz = 2.0 / SKY_BINS as f32;
        let p_z = self.sky_l[bin] / (self.sky_l_total * dz);
        p_z / TAU
    }

    fn bias(&self, p: Vec3) -> f32 {
        1e-4 * (1.0 + p.length())
    }

    /// The share of a shadow ray a surface passes: Bob's `pass_through`.
    /// Opaque surfaces stop it (zero), a blend passes `1 - alpha`, and a
    /// transmissive one passes what its interface does not reflect, tinted by
    /// the material's colour as the light enters it - or, with an absorption
    /// depth, by the medium over the distance to the surface on the way out.
    fn shadow_through(&self, triangle: &Triangle, origin: Vec3, dir: Vec3) -> Vec3 {
        let material = &self.materials[triangle.material as usize];
        let alpha = material.opacity.clamp(0.0, 1.0);
        let transmission = material.transmission.clamp(0.0, 1.0);
        let metallic = material.metallic.clamp(0.0, 1.0);
        let blend = alpha * transmission * (1.0 - metallic);
        let clear = Vec3::splat(1.0 - alpha);
        if blend <= 0.0 {
            return clear;
        }
        let cos = triangle.face_normal().dot(dir);
        let front = cos < 0.0;
        let ior = material.ior.max(1.0001);
        // bobeRS's Fresnel takes eta = eta_i / eta_t (Bob's convention is the
        // inverse), so the front face is 1 / ior here. A depth surface is
        // treated as if the ray started inside the medium it leaves (Bob),
        // which uses the outside angle on both sides.
        let eta = if front || material.depth > 0.0 { 1.0 / ior } else { ior };
        let fresnel = sampling::fresnel_dielectric(cos.abs(), eta);
        let tint = if material.depth > 0.0 {
            if front {
                Vec3::ONE
            } else {
                // The ray is taken to start inside the medium: absorb over
                // its whole travel to this surface (Bob's `pass_through`).
                let t = triangle
                    .intersect(origin, dir, 1e-4, f32::INFINITY)
                    .map_or(0.0, |(t, _, _, _)| t);
                material.absorb_medium(t)
            }
        } else if front {
            material.albedo
        } else {
            Vec3::ONE
        };
        clear + tint * (blend * (1.0 - fresnel))
    }

    /// Bob's random-walk subsurface scattering into the material under `p`:
    /// enters through the surface (geometric normal `ng`, shading normal `n`,
    /// viewer `wo`), scatters isotropically inside with the albedo inversion of
    /// Chiang et al. 2016 (the walk's total albedo matches the material's),
    /// one channel's distance chosen per step and weighted over all three. The
    /// mean free path is `sss_radius`. Returns the exit point, its outward
    /// geometric and shading normals, and the path weight; `None` if the walk
    /// never leaves (absorbed).
    fn walk<S: SampleSource>(
        &self,
        material: &Material,
        p: Vec3,
        ng: Vec3,
        n: Vec3,
        wo: Vec3,
        sampler: &mut S,
    ) -> Option<(Vec3, Vec3, Vec3, Vec3)> {
        let albedo = (if material.sss_color.max_element() > 0.0 {
            material.sss_color
        } else {
            material.albedo
        })
        .clamp(Vec3::ZERO, Vec3::splat(0.999));
        // Per channel: the extinction 1/radius and the scattering that makes
        // the walk's albedo match (Chiang's fit).
        let mut sigma_t = Vec3::ZERO;
        let mut sigma_s = Vec3::ZERO;
        for k in 0..3 {
            let a = albedo[k];
            let t = 1.0 / material.sss_radius[k].max(1e-7);
            sigma_t[k] = t;
            sigma_s[k] = t * (1.0 - (a * (-5.09406 + a * (2.61188 - a * 4.31805))).exp());
        }
        let ior = material.ior.max(1.0001);
        // Diffuse light refracted in stays inside the critical cone, so it
        // cannot skim along a curved surface and out again; the walk then
        // returns about 1 - 0.2 (1 - albedo) of the albedo.
        let mut weight = (Vec3::ONE
            - Vec3::splat(sampling::fresnel_dielectric(n.dot(wo).max(0.0), ior)))
            / (Vec3::splat(0.8) + Vec3::splat(0.2) * albedo.clamp(Vec3::ZERO, Vec3::ONE));
        let (r1, r2) = sampler.pair();
        let mut dir = sampling::cosine_hemisphere(-ng, r2 / (ior * ior), r1);
        let mut origin = p - ng * (1e-5 * (1.0 + p.length()));
        for _ in 0..256 {
            let k = ((sampler.next() * 3.0) as usize).min(2);
            let distance = -(1.0 - sampler.next()).ln() / sigma_t[k].max(1e-7);
            let hit = self.bvh.intersect(origin, dir, distance);
            let travelled = hit.as_ref().map_or(distance, |hit| hit.t);
            let transmittance = (-sigma_t * travelled).exp();
            let total = (transmittance.x + transmittance.y + transmittance.z).max(1e-30);
            if let Some(hit) = hit {
                let triangle = &self.bvh.triangles()[hit.triangle as usize];
                let point = origin + dir * hit.t;
                return Some((
                    point,
                    -hit.geometric_normal(triangle),
                    -hit.normal(triangle, dir),
                    weight * transmittance * (3.0 / total),
                ));
            }
            let density = sigma_t * transmittance;
            weight *= sigma_s * transmittance
                * (3.0 / (density.x + density.y + density.z + 1e-300));
            origin += dir * distance;
            let z = 1.0 - 2.0 * sampler.next();
            let (r, phi) = ((1.0 - z * z).max(0.0).sqrt(), TAU * sampler.next());
            dir = Vec3::new(r * phi.cos(), r * phi.sin(), z);
        }
        None
    }

    /// The shading normal of a hit, rounded near hard edges: within `radius`
    /// of an edge it turns toward the neighbouring face's normal, reaching the
    /// mean of the two on the edge itself (Bob's rounded edges).
    fn rounded_normal(&self, triangle: &Triangle, hit: &bvh::Hit, n: Vec3, radius: f32) -> Vec3 {
        if radius <= 0.0 || triangle.edge == u32::MAX {
            return n;
        }
        let double_area = triangle.double_area();
        let opposite = triangle.opposite_edges();
        let bary = [1.0 - hit.u - hit.v, hit.u, hit.v];
        let mut n = n;
        for k in 0..3 {
            let neighbour = self.edge_normals[(triangle.edge as usize) * 3 + k];
            if neighbour.length_squared() <= 0.0 {
                continue;
            }
            // The distance from corner k's edge, in metres.
            let distance = bary[k] * double_area / opposite[k].max(1e-30);
            if distance < radius {
                let s = 0.5 - 0.5 * distance / radius;
                n = n.lerp(neighbour, s);
            }
        }
        n.normalize_or_zero()
    }

    /// How much light `light` is expected to contribute at `p`: its power
    /// times colour, over the squared distance (a sun is distance-free), and
    /// zero outside a spot's cone. This is what next-event estimation picks
    /// lights by - a light behind the point or far away rarely wins.
    fn light_weight_at(&self, p: Vec3, light: &PreparedLight) -> f32 {
        let to = light.at - p;
        let mut weight = match light.kind {
            PreparedLightKind::Sun => light.weight,
            _ => light.weight / to.length_squared().max(1e-4),
        };
        if let PreparedLightKind::Spot { cos_out, cos_in, .. } = light.kind {
            weight *= cone_factor(cos_out, cos_in, -to.normalize_or_zero(), light.dir);
        }
        weight
    }

    /// The summed selection weight of the analytic lights at `p`.
    fn light_total_at(&self, p: Vec3) -> f32 {
        self.lights.iter().map(|light| self.light_weight_at(p, light)).sum()
    }

    /// The total selection weight at `p`: the lights (contribution-aware),
    /// the emissive triangles and the sky (both global).
    fn select_total_at(&self, p: Vec3) -> f32 {
        self.light_total_at(p) + self.emitter_total + self.sky_weight
    }

    /// The probability with which next-event estimation picks light `index`
    /// at `p`. The BSDF-hit strategy weights against the same value, so the
    /// two MIS strategies can never disagree.
    fn light_select(&self, p: Vec3, index: usize) -> f32 {
        let total = self.select_total_at(p);
        if total <= 0.0 {
            return 0.0;
        }
        self.light_weight_at(p, &self.lights[index]) / total
    }

    /// Where a BSDF-sampled ray met an analytic light: the distance, which
    /// light and the point.
    fn intersect_lights(&self, origin: Vec3, dir: Vec3, min_t: f32) -> Option<LightHit> {
        let mut best: Option<LightHit> = None;
        for (index, light) in self.lights.iter().enumerate() {
            let t = match &light.kind {
                PreparedLightKind::Point { radius } | PreparedLightKind::Spot { radius, .. } => {
                    // The same disk the NEE samples: through `at`, facing the
                    // shading point, of the effective radius.
                    let to_center = light.at - origin;
                    let distance = to_center.length();
                    if distance < 1e-5 {
                        continue;
                    }
                    let axis = to_center / distance;
                    let denom = dir.dot(axis);
                    if denom <= 1e-6 {
                        continue;
                    }
                    let t = distance / denom;
                    if t <= min_t {
                        continue;
                    }
                    let x = origin + dir * t;
                    let r = radius.min(distance * 0.5);
                    if (x - light.at).length_squared() > r * r {
                        continue;
                    }
                    t
                }
                PreparedLightKind::Area { edge_u, edge_v, normal } => {
                    let denom = dir.dot(*normal);
                    if denom.abs() <= 1e-6 {
                        continue;
                    }
                    let t = (light.at - origin).dot(*normal) / denom;
                    if t <= min_t {
                        continue;
                    }
                    let x = origin + dir * t;
                    let rel = x - light.at;
                    if (rel.dot(*edge_u) / edge_u.length_squared()).abs() > 0.5
                        || (rel.dot(*edge_v) / edge_v.length_squared()).abs() > 0.5
                    {
                        continue;
                    }
                    t
                }
                PreparedLightKind::Sun => {
                    // The sun's disk: a BSDF ray sees it when it points into
                    // the cone around the sun. It sits at infinity.
                    if light.cos_max >= 1.0 || dir.dot(light.dir) <= light.cos_max {
                        continue;
                    }
                    1e30
                }
            };
            if best.as_ref().map_or(true, |hit| t < hit.t) {
                best = Some(LightHit { t, light: index, point: origin + dir * t });
            }
        }
        best
    }

    /// The radiance `x` on `light` sends toward `origin`, and the solid-angle
    /// density the light-sampling strategy has for that direction. Shared by
    /// NEE and the BSDF-hit strategy, so the two MIS pdfs can never disagree.
    /// `None` when the light is not visible from `origin` (its back face).
    fn light_emission(&self, light: &PreparedLight, x: Vec3, origin: Vec3) -> Option<(Vec3, f32)> {
        let to = x - origin;
        let d2 = to.length_squared();
        if d2 < 1e-12 {
            return None;
        }
        let d = d2.sqrt();
        let wi = to / d;
        match &light.kind {
            PreparedLightKind::Point { radius } | PreparedLightKind::Spot { radius, .. } => {
                // A spot's cone masks the emission (its sampling density is
                // still the disk's, so the mask is part of the integrand).
                let cone = match &light.kind {
                    PreparedLightKind::Spot { cos_out, cos_in, .. } => {
                        cone_factor(*cos_out, *cos_in, -wi, light.dir)
                    }
                    _ => 1.0,
                };
                if cone <= 0.0 {
                    return None;
                }
                let to_center = light.at - origin;
                let center_distance = to_center.length().max(1e-4);
                let axis = to_center / center_distance;
                let r = radius.min(center_distance * 0.5).max(1e-6);
                // The disk faces `origin`: the cosine at the light between the
                // direction to the shading point (-wi) and the disk's axis is
                // the same as wi against the axis from origin to the light.
                let cos_light = wi.dot(axis).max(1e-4);
                // A uniform disk: p_A = 1 / (pi r^2), converted to solid angle.
                let pdf = d2 / (PI * r * r * cos_light);
                let emission = light.color * (light.power / (4.0 * PI * PI * r * r)) * cone;
                Some((emission, pdf))
            }
            PreparedLightKind::Area { edge_u, edge_v, normal } => {
                let cos_light = (-wi).dot(*normal);
                if cos_light <= 0.0 {
                    return None;
                }
                let area = edge_u.cross(*edge_v).length().max(1e-6);
                // The density of whichever strategy the hybrid picks (the
                // same rule direct() samples with).
                let pdf = if sample_by_solid_angle(origin, light.at, *edge_u, *edge_v, *normal) {
                    let (_, cos_max) =
                        rectangle_cone(origin, light.at, *edge_u, *edge_v).unwrap_or((Vec3::Z, 1.0));
                    1.0 / (TAU * (1.0 - cos_max)).max(1e-9)
                } else {
                    d2 / (area * cos_light)
                };
                let emission = light.color * (light.power / (PI * area));
                Some((emission, pdf))
            }
            PreparedLightKind::Sun => {
                if light.cos_max >= 1.0 {
                    return None;
                }
                let omega = TAU * (1.0 - light.cos_max);
                Some((light.le, 1.0 / omega))
            }
        }
    }

    /// Trace one camera ray. Returns the radiance and whether the camera ray
    /// hit anything at all (the alpha coverage of a transparent frame).
    fn trace<S: SampleSource>(&self, mut ray: Ray, sampler: &mut S, aov: &mut AovSample) -> (Vec3, bool) {
        let mut radiance = Vec3::ZERO;
        let mut covered = false;
        let mut throughput = Vec3::ONE;
        let bounces = self.bounces.max(1);
        *aov = AovSample::default();
        let mut first_hit = true;
        // The BSDF density of the last sampled direction, for MIS against the
        // light sampled at the next vertex, and whether it was a delta lobe
        // (glass): a delta direction cannot be hit by light sampling, so its
        // MIS weight is one.
        let mut bsdf_pdf = 0.0f32;
        let mut bsdf_delta = false;
        // The last surface vertex, for the per-point light selection of MIS
        // (the ray origin is biased off it).
        let mut last_p = Vec3::ZERO;
        // Only the indirect tail is clamped: the first vertex's direct light
        // and whatever the camera sees are left exact (Bob's `acc` clamp).
        let clamp = |c: Vec3, depth: usize| {
            if depth >= 1 { clamp_indirect(c, self.clamp) } else { c }
        };
        // Distance travelled along the path, for the shaders' pixel footprint.
        let mut travel = 0.0f32;
        // Consecutive alpha pass-throughs (Bob's guard): a stack of blended
        // surfaces is not allowed to keep a path alive forever.
        let mut passes = 0usize;
        // The absorption medium the ray is in: colour (linear) and extinction
        // (1 / depth), zero in air (Bob's `sig`).
        let mut medium = (Vec3::ZERO, 0.0f32);
        let mut depth = 0usize;
        while depth < bounces {
            let geometry = self.bvh.intersect(ray.origin, ray.dir, 1e30);
            // The medium absorbs the segment before anything at its end is
            // shaded (Bob's `sig`): light inside water dims with distance,
            // and a ray that escapes without a hit is absorbed entirely.
            if medium.1 > 0.0 {
                let tmax = geometry.as_ref().map_or(1e30, |hit| hit.t);
                throughput *= absorb(medium, tmax);
            }
            // Distance fog: attenuate the segment and add the in-scattered
            // colour (Bob's homogeneous or height fog). It is applied before
            // the intersection is shaded, so everything behind it dims.
            if self.fog.density > 0.0 {
                let tmax = geometry.as_ref().map_or(1e30, |hit| hit.t);
                let od = self.fog.optical_depth(ray.origin, ray.dir, tmax);
                let transmittance = (-od).exp();
                let color = if self.sky.physical > 0.0 {
                    // The sky along the ray, clamped above the horizon as in
                    // Bob, so fog never turns into the dark ground band.
                    let d = ray.dir;
                    self.sky.radiance(Vec3::new(d.x, d.y, d.z.max(0.03)).normalize_or_zero())
                } else {
                    self.fog.color
                };
                radiance += throughput * color * (1.0 - transmittance);
                throughput *= transmittance;
                if transmittance < 1e-4 {
                    break;
                }
            }
            // A BSDF-sampled ray can hit an analytic light (the lights are not
            // in the BVH): weight it against the light-sampling strategy. The
            // camera's own ray is not part of any MIS pair.
            if depth > 0 {
                if let Some(light_hit) = self.intersect_lights(ray.origin, ray.dir, 1e-4) {
                    if geometry.as_ref().map_or(true, |hit| light_hit.t < hit.t) {
                        let light = &self.lights[light_hit.light];
                        if let Some((emission, light_pdf)) =
                            self.light_emission(light, light_hit.point, ray.origin)
                        {
                            let select = self.light_select(last_p, light_hit.light);
                            let weight = if bsdf_delta {
                                1.0
                            } else {
                                power_heuristic(bsdf_pdf, select * light_pdf)
                            };
                            radiance += clamp(throughput * emission * weight, depth);
                            break;
                        }
                    }
                }
            }
            let Some(hit) = geometry else {
                // The world sun's disk, drawn to the camera (Bob's `camera`
                // flag): only at the first vertex, where no BSDF strategy
                // could have sampled it, so its weight is one. It sits at
                // infinity, on top of the sky.
                if depth == 0 {
                    for light in &self.lights {
                        if light.camera_visible
                            && matches!(light.kind, PreparedLightKind::Sun)
                            && light.cos_max < 1.0
                            && ray.dir.dot(light.dir) > light.cos_max
                        {
                            radiance += throughput * light.le;
                        }
                    }
                }
                // MIS against sky NEE (the same table density), except the
                // camera ray, which is not part of any MIS pair.
                let mut weight = 1.0;
                if depth > 0 && bsdf_pdf > 0.0 && !bsdf_delta && self.sky_weight > 0.0 {
                    let select = self.sky_weight / self.select_total_at(last_p);
                    weight = power_heuristic(bsdf_pdf, select * self.sky_pdf(ray.dir));
                }
                radiance += clamp(throughput * self.sky(ray.dir) * weight, depth);
                break;
            };
            let triangle = &self.bvh.triangles()[hit.triangle as usize];
            let base = &self.materials[triangle.material as usize];
            let mut p = ray.at(hit.t);
            travel += hit.t;
            // Alpha cutout / blend (Bob's rule): with probability
            // `1 - alpha` the surface is passed straight through. That is not
            // a bounce, and it leaves emission and the denoiser guides for
            // the surface behind it.
            if base.opacity < 1.0 {
                let passes_through =
                    if base.opacity <= 0.0 { true } else { sampler.next() >= base.opacity };
                if passes_through {
                    if passes >= 64 {
                        break;
                    }
                    passes += 1;
                    ray = Ray { origin: p + ray.dir * self.bias(p), dir: ray.dir };
                    continue;
                }
            }
            passes = 0;
            if depth == 0 {
                covered = true;
            }
            let uv = hit.uv(triangle);
            last_p = p;
            let n = self.rounded_normal(
                triangle,
                &hit,
                hit.normal(triangle, ray.dir),
                base.round,
            );
            let mut ng = hit.geometric_normal(triangle);
            if n.length_squared() < 0.5 {
                break;
            }
            // The maps (and the procedural shader) shade the hit: the colour,
            // roughness and normal they produce are the surface's.
            let footprint =
                travel * self.camera.tan_half * 2.0 / self.height.max(1) as f32;
            let (mut material, mut n) =
                base.shade(&self.textures, uv, p, n, ray.dir, footprint);
            let mut v = -ray.dir;
            let bias = self.bias(p);
            // Dirt settles where the surface is hemmed in (Bob's dirt=): one
            // short occlusion ray darkens and dulls crevices and corners.
            if material.dirt > 0.0 && depth < 2 {
                let reach = (material.half_height * 0.5).clamp(0.005, 0.2);
                let (u1, u2) = sampler.pair();
                let toward = sampling::cosine_hemisphere(n, u1, u2);
                if let Some(block) = self.bvh.intersect(p + ng * bias, toward, reach) {
                    let k = (material.dirt * 2.0 * (1.0 - block.t / reach)).min(1.0);
                    material.albedo =
                        material.albedo.lerp(material.albedo * Vec3::new(0.3, 0.26, 0.2), k);
                    material.roughness += (1.0 - material.roughness) * k;
                    material.sync();
                }
            }
            if first_hit {
                // The denoiser's guides: the surface colour the camera sees
                // (diffuse albedo, or F0 for metals) and the shading normal.
                *aov = AovSample {
                    albedo: material
                        .albedo
                        .lerp(material.f0, material.metallic)
                        .clamp(Vec3::ZERO, Vec3::ONE),
                    normal: n,
                };
                first_hit = false;
            }
            if material.emission.max_element() > 0.0 {
                // MIS against the emitter-sampling strategy at the previous
                // vertex: a camera ray (depth 0) sees the emission as is.
                let mut weight = 1.0;
                if depth > 0 && bsdf_pdf > 0.0 && !bsdf_delta {
                    let area = triangle_area(triangle);
                    let select = (luminance(material.emission) * area).max(0.0)
                        / self.select_total_at(last_p).max(1e-6);
                    let d2 = (p - ray.origin).length_squared().max(1e-12);
                    let cos_light = ray.dir.dot(ng).abs().max(1e-6);
                    let light_pdf = d2 / (cos_light * area.max(1e-6));
                    weight = power_heuristic(bsdf_pdf, select * light_pdf);
                }
                radiance += clamp(throughput * material.emission * weight, depth);
            }
            // Subsurface scattering (Bob's sss): a share of the diffuse
            // energy enters the surface and random-walks to an exit point,
            // where the path continues as a plain Lambert surface.
            if material.sss > 0.0 && hit.front {
                let share = (material.sss * (1.0 - material.metallic)).clamp(0.0, 1.0);
                if sampler.next() < 0.5 * share {
                    match self.walk(&material, p, ng, n, v, sampler) {
                        Some((exit, exit_ng, exit_n, weight)) => {
                            // Half the time it walks: weight two, so the
                            // estimator is unbiased.
                            throughput *= weight * 2.0;
                            p = exit;
                            ng = exit_ng;
                            n = exit_n;
                            v = exit_n;
                            material.albedo = Vec3::ONE;
                            material.metallic = 0.0;
                            material.roughness = 1.0;
                            material.transmission = 0.0;
                            material.clearcoat = 0.0;
                            material.sheen = 0.0;
                            material.emission = Vec3::ZERO;
                            material.lambert = true;
                            material.sync();
                        }
                        None => break,
                    }
                } else {
                    // What did not go in keeps only the gloss and the
                    // non-subsurface share of the diffuse.
                    material.albedo *= 1.0 - share;
                    throughput *= 1.0 / (1.0 - 0.5 * share);
                    material.sync();
                }
            }
            last_p = p;
            let bias = self.bias(p);
            if material.transmission < 1.0 {
                radiance +=
                    clamp(throughput * self.direct(p, n, v, &material, bias, sampler), depth);
            } else {
                // Keep the dimension slots aligned: the light sample is drawn
                // and unused (a pure glass surface has no NEE).
                let _ = sampler.next();
                let _ = sampler.pair();
            }
            if depth + 1 >= bounces {
                break;
            }

            // Fixed slots, in order: lobe choice, then two BSDF dimensions.
            // Every branch takes exactly these three, so dimensions stay
            // aligned across samples even as paths diverge.
            let u_lobe = sampler.next();
            let (u1, u2) = sampler.pair();
            let transmission = material.transmission;
            let (next, weight, pdf, delta) = if material.lambert {
                // The walk's exit: a plain cosine-sampled Lambert surface.
                let next = sampling::cosine_hemisphere(n, u1, u2);
                (next, Vec3::ONE, n.dot(next).max(1e-6) / PI, false)
            } else if transmission > 0.0 && u_lobe < transmission {
                // The dielectric interface: smooth, so its pdf is a delta.
                let (next, weight, refracted) =
                    material.sample_glass(ng, ray.dir, hit.front, u1);
                if refracted {
                    // Entering a medium starts absorption, leaving clears it
                    // (Bob's one-medium `sig`, from the unshaded material).
                    medium = if hit.front { base.medium() } else { (Vec3::ZERO, 0.0) };
                }
                (next, weight / transmission, 0.0, true)
            } else {
                let u_lobe = if transmission > 0.0 {
                    (u_lobe - transmission) / (1.0 - transmission)
                } else {
                    u_lobe
                };
                let Some((next, weight, pdf)) = material.sample(n, v, u_lobe, u1, u2) else {
                    break;
                };
                (
                    next,
                    weight / (1.0 - transmission).max(1e-6),
                    (1.0 - transmission) * pdf,
                    false,
                )
            };
            bsdf_pdf = pdf;
            bsdf_delta = delta;
            throughput *= weight;
            if !throughput.is_finite() || throughput.max_element() > 1e4 {
                break;
            }
            // Offset the next ray's origin on the side it leaves toward: a
            // refracted ray crosses to the other side of the surface, where
            // the unflipped normal would put the origin in front of it and
            // re-hit the same triangle.
            let side = if next.dot(ng) >= 0.0 { ng } else { -ng };
            ray = Ray { origin: p + side * bias, dir: next };
            // Russian roulette from the fourth vertex: the survival
            // probability is the throughput's own magnitude (capped at one),
            // so a bright path is never killed and a dim one rarely survives.
            if depth >= 3 {
                let q = throughput.max_element().min(1.0);
                if q < 1e-3 {
                    break;
                }
                if sampler.next() >= q {
                    break;
                }
                throughput /= q;
            }
            depth += 1;
        }
        (radiance, covered)
    }

    /// Next-event estimation: one light, chosen by power, sampled directly.
    /// The contribution is weighted against the BSDF-sampling strategy that
    /// can also hit the light (MIS); the sun is a delta and stays NEE-only.
    fn direct<S: SampleSource>(
        &self,
        p: Vec3,
        n: Vec3,
        v: Vec3,
        material: &Material,
        bias: f32,
        sampler: &mut S,
    ) -> Vec3 {
        // Contribution-aware selection: each light's weight here is its
        // estimated contribution at this point, so a distant or behind-the-
        // point light is rarely picked.
        let light_total = self.light_total_at(p);
        let select_total = light_total + self.emitter_total + self.sky_weight;
        if select_total <= 0.0 {
            return Vec3::ZERO;
        }
        let pick = sampler.next() * select_total;

        // The light sample's two numbers are drawn whatever the kind: a sun
        // has no position to sample and a triangle reuses them as barycentrics,
        // but the dimension slots stay aligned.
        let (u1, u2) = sampler.pair();

        // Radiance arriving from the light, the geometric term, the
        // solid-angle density of this sample and the selection probability of
        // the strategy that drew it, per kind.
        let (wi, li, distance, light_pdf, select) = if pick < light_total {
            // The light whose running per-point weight passes the pick.
            let mut running = 0.0;
            let mut index = self.lights.len() - 1;
            for (i, light) in self.lights.iter().enumerate() {
                running += self.light_weight_at(p, light);
                if running >= pick {
                    index = i;
                    break;
                }
            }
            let light = &self.lights[index];
            let select = self.light_weight_at(p, light) / select_total;
            let (wi, li, distance, light_pdf) = match &light.kind {
                PreparedLightKind::Point { radius } | PreparedLightKind::Spot { radius, .. } => {
                    // A sphere light: sample its disk as seen from p, so the
                    // highlight has a real size instead of a delta spike.
                    let to_center = light.at - p;
                    let center_distance = to_center.length().max(1e-4);
                    let axis = to_center / center_distance;
                    let (t, b) = sampling::onb(axis);
                    let disk = radius.min(center_distance * 0.5) * u1.max(0.0).sqrt();
                    let phi = TAU * u2;
                    let sample = light.at + (t * phi.cos() + b * phi.sin()) * disk;
                    let to = sample - p;
                    let distance = to.length().max(1e-4);
                    let wi = to / distance;
                    // The shared pdf: the radiance over it is what NEE integrates.
                    let Some((emission, pdf)) = self.light_emission(light, sample, p) else {
                        return Vec3::ZERO;
                    };
                    (wi, emission / pdf, distance, pdf)
                }
                PreparedLightKind::Area { edge_u, edge_v, normal } => {
                    if sample_by_solid_angle(p, light.at, *edge_u, *edge_v, *normal) {
                        // Uniform in the bounding cone (rejection), for lights
                        // so close that the area sampler's 1/d² tail is worse.
                        let Some((wi, distance, pdf)) = sample_rectangle_solid_angle(
                            p, light.at, *edge_u, *edge_v, *normal, u1, u2,
                        ) else {
                            return Vec3::ZERO;
                        };
                        let area = edge_u.cross(*edge_v).length().max(1e-6);
                        let emission = light.color * (light.power / (PI * area));
                        (wi, emission / pdf, distance, pdf)
                    } else {
                        // Uniform over the rectangle's area: the density is
                        // proportional to the geometric term it cancels.
                        let sample =
                            light.at + *edge_u * (u1 - 0.5) + *edge_v * (u2 - 0.5);
                        let to = sample - p;
                        let distance = to.length().max(1e-4);
                        let wi = to / distance;
                        let Some((emission, pdf)) = self.light_emission(light, sample, p) else {
                            return Vec3::ZERO;
                        };
                        (wi, emission / pdf, distance, pdf)
                    }
                }
                PreparedLightKind::Sun => {
                    if light.cos_max < 1.0 {
                        // Uniform in the disk's cone around the sun; the
                        // radiance over the density is the delta's.
                        let (t, b) = sampling::onb(light.dir);
                        let z = 1.0 - u1 * (1.0 - light.cos_max);
                        let st = (1.0 - z * z).max(0.0).sqrt();
                        let phi = TAU * u2;
                        let wi = (t * phi.cos() + b * phi.sin()) * st + light.dir * z;
                        let omega = TAU * (1.0 - light.cos_max);
                        (wi, light.color * light.power, f32::INFINITY, 1.0 / omega)
                    } else {
                        (light.dir, light.color * light.power, f32::INFINITY, 0.0)
                    }
                }
            };
            (wi, li, distance, light_pdf, select)
        } else if pick < light_total + self.emitter_total {
            // An emissive triangle, sampled uniformly by area. Its emission is
            // two-sided, exactly as a BSDF hit shades it.
            let pick = pick - light_total;
            let emitter = self
                .emitters
                .iter()
                .find(|emitter| emitter.cdf >= pick)
                .unwrap_or_else(|| self.emitters.last().unwrap());
            let select = emitter.weight.max(1e-6) / select_total;
            let triangle = &self.bvh.triangles()[emitter.triangle as usize];
            let a = Vec3::from(triangle.v[0]);
            let b = Vec3::from(triangle.v[1]);
            let c = Vec3::from(triangle.v[2]);
            // Uniform barycentrics: fold the unit square into the triangle.
            let (mut bu, mut bv) = (u1, u2);
            if bu + bv > 1.0 {
                bu = 1.0 - bu;
                bv = 1.0 - bv;
            }
            let sample = a + (b - a) * bu + (c - a) * bv;
            let to = sample - p;
            let d2 = to.length_squared().max(1e-12);
            let distance = d2.sqrt();
            let wi = to / distance;
            let normal = (b - a).cross(c - a);
            let cos_light = (wi.dot(normal) / normal.length().max(1e-9)).abs();
            if cos_light <= 1e-6 || emitter.area <= 0.0 {
                return Vec3::ZERO;
            }
            let light_pdf = d2 / (cos_light * emitter.area);
            let emission = self.materials[triangle.material as usize].emission;
            (wi, emission / light_pdf, distance, light_pdf, select)
        } else {
            // The sky, sampled proportionally to its luminance.
            let select = self.sky_weight / select_total;
            let (wi, pdf) = self.sample_sky(u1, u2);
            let li = self.sky(wi) / pdf.max(1e-9);
            (wi, li, f32::INFINITY, pdf, select)
        };
        let cos_surface = n.dot(wi);
        if cos_surface <= 0.0 {
            return Vec3::ZERO;
        }
        let origin = p + n * bias;
        let transmittance = if distance.is_finite() {
            self.bvh.transmit(origin, wi, distance - bias * 2.0, |triangle| {
                self.shadow_through(triangle, origin, wi)
            })
        } else {
            self.bvh.transmit(origin, wi, 1e30, |triangle| {
                self.shadow_through(triangle, origin, wi)
            })
        };
        if transmittance.max_element() <= 0.0 {
            return Vec3::ZERO;
        }

        let mut contribution = material.eval(n, v, wi) * li * cos_surface / select;
        contribution *= transmittance;
        if light_pdf > 0.0 {
            // MIS against the BSDF strategy, which samples the same light at
            // `wi` with the mixture density below.
            let weight = power_heuristic(select * light_pdf, material.bsdf_pdf(n, v, wi));
            contribution *= weight;
        }
        contribution
    }

    fn render(&self) -> Image {
        // Tiles of rows rather than one row per task: fewer rayon jobs, and
        // a thread stays in one corner of the BVH long enough for its nodes
        // to sit in cache. Every pixel is still computed independently, so
        // the image does not depend on the tiling.
        const TILE_ROWS: usize = 4;
        let tile = self.width * TILE_ROWS.min(self.height);
        let mut frame = vec![(Vec3::ZERO, AovSample::default(), 0.0); self.width * self.height];
        frame
            .par_chunks_mut(tile)
            .enumerate()
            .for_each(|(index, chunk)| {
                let first_row = index * TILE_ROWS;
                for (i, slot) in chunk.iter_mut().enumerate() {
                    *slot = self.pixel(i % self.width, first_row + i / self.width);
                }
            });
        let mut pixels = Vec::with_capacity(frame.len());
        let mut coverage = Vec::with_capacity(frame.len());
        let mut albedo = Vec::with_capacity(frame.len());
        let mut normal = Vec::with_capacity(frame.len());
        for (radiance, aov, alpha) in frame {
            pixels.push(radiance);
            coverage.push(alpha);
            if self.capture_aovs {
                albedo.push(aov.albedo);
                normal.push(aov.normal);
            }
        }
        // Bloom first, then the lens: the vignette darkens the glow's edges
        // as a real lens would. Transparent frames skip both, which would
        // spread colour over pixels with alpha 0.
        if self.bloom > 0.0 && !self.transparent {
            apply_bloom(&mut pixels, self.width, self.height, self.bloom);
        }
        if self.lens > 0.0 && !self.transparent {
            apply_lens(&mut pixels, self.width, self.height, self.lens);
        }
        Image {
            width: self.width,
            height: self.height,
            pixels,
            alpha: self.transparent.then_some(coverage),
            aovs: self.capture_aovs.then(|| DenoiseAovs { albedo, normal }),
        }
    }
    fn pixel(&self, x: usize, y: usize) -> (Vec3, AovSample, f32) {
        let spp = self.spp;
        let mut sum = Vec3::ZERO;
        let mut albedo = Vec3::ZERO;
        let mut normal = Vec3::ZERO;
        let mut hits = 0usize;
        for sample in 0..spp {
            // Sobol points are scrambled in blocks of 64: each block is a full
            // net of its own, so the sequence index stays below the crate's
            // 2^16-sample limit and a long render keeps its stratification.
            let block = (sample / sampling::QMC_BLOCK) as u64;
            let local = (sample % sampling::QMC_BLOCK) as u32;
            let scramble =
                mix_seed(self.seed ^ 0x5EED_5EED, x as u64, y as u64, block) as u32;
            let mut sampler = Sampler::new(scramble, local);
            let (jx, jy) = sampler.pair();
            let px = ((x as f32 + jx) / self.width as f32) * 2.0 - 1.0;
            let py = 1.0 - ((y as f32 + jy) / self.height as f32) * 2.0;
            // The lens sample (a disk) only exists with depth of field on, so
            // a pinhole render keeps its exact sample sequence.
            let (lens_x, lens_y) = if self.camera.aperture > 0.0 {
                let (u1, u2) = sampler.pair();
                let r = u1.max(0.0).sqrt() * self.camera.aperture;
                let phi = TAU * u2;
                (r * phi.cos(), r * phi.sin())
            } else {
                (0.0, 0.0)
            };
            let ray = self.camera.ray(px, py, lens_x, lens_y);
            let mut aov = AovSample::default();
            let (radiance, covered) = self.trace(ray, &mut sampler, &mut aov);
            if !self.transparent {
                sum += radiance;
                albedo += aov.albedo;
                normal += aov.normal;
            } else if covered {
                // Transparent: the colour is the mean over the rays that hit,
                // the alpha their share.
                sum += radiance;
                albedo += aov.albedo;
                normal += aov.normal;
                hits += 1;
            }
        }
        let scale = 1.0 / spp as f32;
        if self.transparent {
            let norm = 1.0 / hits.max(1) as f32;
            (
                sum * norm,
                AovSample { albedo: albedo * norm, normal: normal * norm },
                hits as f32 * scale,
            )
        } else {
            (sum * scale, AovSample { albedo: albedo * scale, normal: normal * scale }, 1.0)
        }
    }
}

/// A well-mixed per-sample seed: the render seed, pixel and sample index.
fn mix_seed(seed: u64, x: u64, y: u64, sample: u64) -> u64 {
    let mut h = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(x.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(y.wrapping_mul(0x94D0_49BB_1331_11EB))
        .wrapping_add(sample.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    h ^= h >> 32;
    h = h.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    h ^= h >> 29;
    h
}

/// Everything a render needs, from a scene and its meshes.
fn prepare_scene(scene: &Scene, meshes: &[MeshSource<'_>]) -> Prepared {
    let width = scene.settings.width.max(1);
    let height = scene.settings.height.max(1);
    let aspect = width as f32 / height as f32;

    // The parts' bounds frame the automatic camera.
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for mesh in meshes {
        for position in &mesh.geometry.positions {
            lo = lo.min(*position);
            hi = hi.max(*position);
        }
    }
    let has_bounds = lo.x.is_finite() && hi.x.is_finite();
    let (lo, hi) = if has_bounds { (lo, hi) } else { (Vec3::splat(-0.5), Vec3::splat(0.5)) };

    let camera = prepare_camera(&scene.camera, lo, hi, aspect, scene.settings.view);

    // Materials and triangles: one material slot per mesh, plus the ground.
    // Colour maps load once per distinct path; a failed load stays white so
    // the material colour shows through, and the slot order is unchanged.
    let mut texture_paths: Vec<String> = Vec::new();
    for mesh in meshes {
        for path in [
            &mesh.surface.texture,
            &mesh.surface.rough_texture,
            &mesh.surface.bump_texture,
        ]
        .into_iter()
        .flatten()
        {
            if !texture_paths.contains(path) {
                texture_paths.push(path.clone());
            }
        }
    }
    let textures: Vec<Texture> = texture_paths
        .iter()
        .map(|path| match Texture::load(path) {
            Ok(texture) => texture,
            Err(error) => {
                eprintln!("warning: texture {error}; using the material colour");
                Texture::white()
            }
        })
        .collect();
    let mut materials = Vec::new();
    let mut triangles = Vec::new();
    // Rounded-edge records: three neighbour normals per triangle edge.
    let mut edge_normals: Vec<Vec3> = Vec::new();
    for mesh in meshes {
        let slot = materials.len() as u32;
        // render(round=) is the default for materials without their own.
        let mut surface = mesh.surface.clone();
        if surface.round <= 0.0 {
            surface.round = scene.settings.round;
        }
        let mut material = Material::prepare(&surface, &texture_paths);
        // The shaders' object space: the part's centre and half height.
        let (part_lo, part_hi) =
            mesh.geometry.bounds().unwrap_or((Vec3::ZERO, Vec3::ZERO));
        material.place((part_lo + part_hi) * 0.5, (part_hi.z - part_lo.z) * 0.5);
        materials.push(material);
        let base = triangles.len();
        // Welded corner ids of each pushed triangle, for edge pairing.
        let mut corners: Vec<[u32; 3]> = Vec::new();
        let mut weld: std::collections::HashMap<[i64; 3], u32> = std::collections::HashMap::new();
        let welded: Vec<u32> = mesh
            .geometry
            .positions
            .iter()
            .map(|position| {
                let key = [
                    (position.x as f64 * 1e6).round() as i64,
                    (position.y as f64 * 1e6).round() as i64,
                    (position.z as f64 * 1e6).round() as i64,
                ];
                let next = weld.len() as u32;
                *weld.entry(key).or_insert(next)
            })
            .collect();
        let indices = &mesh.geometry.indices;
        for triangle in indices.chunks_exact(3) {
            let (a, b, c) =
                (triangle[0] as usize, triangle[1] as usize, triangle[2] as usize);
            if a >= mesh.geometry.positions.len()
                || b >= mesh.geometry.positions.len()
                || c >= mesh.geometry.positions.len()
            {
                continue;
            }
            let normal = |i: usize| {
                mesh.geometry.normals.get(i).copied().unwrap_or(Vec3::ZERO)
            };
            // The UV channel when the geometry carries one, box projection
            // otherwise (a mesh rebuilt by a boolean).
            let uv = |i: usize| {
                mesh.geometry
                    .uvs
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| geom::box_uv(mesh.geometry.positions[i], normal(i)))
            };
            triangles.push(Triangle::new(
                [
                    mesh.geometry.positions[a],
                    mesh.geometry.positions[b],
                    mesh.geometry.positions[c],
                ],
                [normal(a), normal(b), normal(c)],
                [uv(a), uv(b), uv(c)],
                slot,
            ));
            corners.push([welded[a], welded[b], welded[c]]);
        }
        // Rounded edges: pair each triangle edge with its neighbour (by
        // welded position) and keep the neighbour's face normal per corner.
        if materials[slot as usize].round > 0.0 {
            let edge_base = edge_normals.len() as u32;
            edge_normals.extend(std::iter::repeat_n(Vec3::ZERO, corners.len() * 3));
            let mut pairs: std::collections::HashMap<(u32, u32), (usize, usize)> =
                std::collections::HashMap::new();
            for (i, corner) in corners.iter().enumerate() {
                for k in 0..3 {
                    let (a, b) = (corner[(k + 1) % 3], corner[(k + 2) % 3]);
                    let key = if a < b { (a, b) } else { (b, a) };
                    match pairs.entry(key) {
                        std::collections::hash_map::Entry::Occupied(entry) => {
                            let (j, jk) = *entry.get();
                            let here = triangles[base + i].face_normal();
                            let there = triangles[base + j].face_normal();
                            edge_normals[(edge_base as usize + i) * 3 + k] = there;
                            edge_normals[(edge_base as usize + j) * 3 + jk] = here;
                        }
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            entry.insert((i, k));
                        }
                    }
                }
            }
            for (i, triangle) in triangles[base..].iter_mut().enumerate() {
                triangle.edge = edge_base + i as u32;
            }
        }
    }

    // The ground: a big plane under the lowest part (or z = 0 with no parts).
    // A transparent frame has no ground or backdrop: alpha is camera coverage.
    let ground_enabled =
        scene.ground.enabled && scene.settings.ground && !scene.settings.transparent;
    if ground_enabled {
        let z = if has_bounds { lo.z - 1e-4 } else { -1e-4 };
        let extent = if has_bounds {
            ((hi - lo).length() * 30.0).max(10.0)
        } else {
            10.0
        };
        let slot = materials.len() as u32;
        materials.push(Material::prepare(
            &Surface {
                color: scene.ground.color,
                metallic: scene.ground.metallic,
                roughness: scene.ground.roughness,
                ..Surface::default()
            },
            &texture_paths,
        ));
        let corners = [
            Vec3::new(-extent, -extent, z),
            Vec3::new(extent, -extent, z),
            Vec3::new(extent, extent, z),
            Vec3::new(-extent, extent, z),
        ];
        for [a, b, c] in [[0, 1, 2], [0, 2, 3]] {
            triangles.push(Triangle::new(
                [corners[a], corners[b], corners[c]],
                [Vec3::Z; 3],
                [corners[a], corners[b], corners[c]].map(|corner| geom::box_uv(corner, Vec3::Z)),
                slot,
            ));
        }
    }

    // The sky the scene sees: the gradient, or Bob's physical model.
    let mut sky = SkyModel {
        top: sampling::srgb_to_linear(scene.world.top),
        horizon: sampling::srgb_to_linear(scene.world.horizon),
        bottom: sampling::srgb_to_linear(scene.world.bottom),
        strength: scene.world.strength.max(0.0),
        physical: scene.world.physical.max(0.0),
        sun_dir: scene.world.sun_dir.normalize_or(Vec3::Z),
        sun_strength: scene.world.sun_strength.max(0.0),
        glow: sampling::srgb_to_linear(scene.world.glow),
        glow_height: scene.world.glow_height.max(0.0),
    };
    // Fog scatters the world's colour in (a physical sky's own at the ray's
    // direction, as in Bob) and attenuates everything behind it.
    let fog = Fog {
        density: scene.world.fog.max(0.0),
        color: sampling::srgb_to_linear(scene.world.fog_color) * scene.world.strength.max(0.0),
        height: scene.world.fog_height.max(0.0),
    };

    // Lights: the script's, plus the world sun when it is on. A scene with
    // neither gets a default sun so an unlit script still renders.
    let mut lights: Vec<PreparedLight> = scene.lights.iter().map(prepare_light).collect();
    if scene.world.sun_strength > 0.0 {
        let mut sun = prepare_light(&Light {
            kind: LightKind::Sun,
            dir: scene.world.sun_dir.normalize_or(Vec3::Z),
            color: scene.world.sun_color,
            power: scene.world.sun_strength,
            radius: scene.world.sun_size,
            ..Light::default()
        });
        if sky.physical > 0.0 {
            // A physical sky reddens its sun through the same air the sky
            // scatters in, and it sets below the horizon.
            sun.color *= sky_transmittance(sky.physical, sky.sun_dir.z, 1.0)
                * smooth_range(-0.03, 0.01, sky.sun_dir.z);
            // The drawn disk is the same radiance the light samples: keep it
            // in step with the tint.
            let omega = TAU * (1.0 - sun.cos_max);
            if omega > 1e-9 {
                sun.le = sun.color * (sun.power / omega);
            }
        }
        // Only the world sun is drawn in camera rays, as in Bob.
        sun.camera_visible = true;
        lights.push(sun);
    }
    // Bob's studio rig: on request, or when nothing lights the scene and the
    // world is still the default (an unlit script gets a shaped part instead
    // of a flat sun). The default sky dims so the rig shapes it.
    let auto_rig =
        scene.lights.is_empty() && scene.world.sun_strength <= 0.0 && !scene.world.set;
    if scene.settings.studio || auto_rig {
        if !scene.world.set {
            sky.strength *= 0.3;
        }
        for rig_light in studio_rig(lo, hi) {
            lights.push(prepare_light(&rig_light));
        }
    }
    // Emissive triangles are samplable lights too, by emitted power. They are
    // already visible to BSDF rays through the BVH; this CDF lets NEE reach
    // them directly, which is the variance win (the mean is unchanged: the
    // two strategies are MIS-weighted).
    let mut emitters = Vec::new();
    let mut emitter_total = 0.0f32;
    for (slot, triangle) in triangles.iter().enumerate() {
        let emission = materials[triangle.material as usize].emission;
        let area = triangle_area(triangle);
        let weight = luminance(emission) * area;
        if weight > 0.0 {
            emitter_total += weight;
            emitters.push(Emitter {
                triangle: slot as u32,
                area,
                weight,
                cdf: emitter_total,
            });
        }
    }

    // A partial 64-sample block on top of full ones is worse than dropping it
    // (96 spp measured 4.1 dB below 64), so round down and say so.
    let requested_spp = scene.settings.spp.max(1);
    let spp = sampling::guard_spp(requested_spp);
    if spp != requested_spp {
        eprintln!(
            "warning: {requested_spp} spp is not a multiple of {} and QMC measures worse there; rendering {spp} spp",
            sampling::QMC_BLOCK
        );
    }

    // The sky as a light: a 64-bin luminance table over z (uniform azimuth),
    // so NEE can aim at it and MIS can weight the misses.
    let dz = 2.0 / SKY_BINS as f32;
    let mut sky_l = [0.0f32; SKY_BINS];
    for (bin, value) in sky_l.iter_mut().enumerate() {
        let z = -1.0 + (bin as f32 + 0.5) * dz;
        if sky.physical > 0.0 {
            // The physical sky depends on the azimuth from the sun: average a
            // few directions per band so the 1D table still guides NEE.
            const AZIMUTHS: usize = 8;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let mut sum = 0.0;
            for a in 0..AZIMUTHS {
                let phi = a as f32 / AZIMUTHS as f32 * TAU;
                sum += luminance(sky.radiance(Vec3::new(r * phi.cos(), r * phi.sin(), z)));
            }
            *value = sum / AZIMUTHS as f32;
        } else {
            *value = luminance(sky.gradient(Vec3::new(0.0, 0.0, z)));
        }
    }
    let sky_l_total: f32 = sky_l.iter().sum();
    let mut sky_cdf = [0.0f32; SKY_BINS];
    let mut running = 0.0;
    for (bin, value) in sky_l.iter().enumerate() {
        running += value;
        sky_cdf[bin] = if sky_l_total > 0.0 { running / sky_l_total } else { 0.0 };
    }
    // An HDRI replaces the gradient sky (and its direction table).
    let env = scene.world.hdri.as_ref().and_then(|path| match hdr::load(path) {
        Ok(map) => Some(map),
        Err(error) => {
            eprintln!("warning: hdri {error}; using the gradient sky");
            None
        }
    });
    let env_dist = env.as_ref().map(EnvDistribution::build);
    // Selection weight: 4π * the sky's irradiance, the sphere-power scale an
    // analytic light's weight uses.
    let sky_weight = match &env_dist {
        Some(dist) => dist.radiance_integral * 4.0 * PI,
        None => sky_l_total * dz * TAU * TAU * 2.0,
    };

    let prepared = Prepared {
        bvh: Bvh::new(triangles),
        materials,
        textures,
        lights,
        emitters,
        emitter_total,
        edge_normals,
        sky,
        fog,
        sky_weight,
        sky_l,
        sky_l_total,
        sky_cdf,
        env,
        env_dist,
        camera,
        width,
        height,
        spp,
        bounces: scene.settings.bounces.max(1),
        clamp: scene.settings.clamp,
        seed: scene.settings.seed,
        threads: scene.settings.threads,
        capture_aovs: scene.settings.denoise,
        bloom: scene.settings.bloom.max(0.0),
        lens: scene.settings.lens.max(0.0),
        transparent: scene.settings.transparent,
    };
    prepared
}

/// Render `meshes` with `scene`'s camera, lights, world and settings.
pub fn render_scene(scene: &Scene, meshes: &[MeshSource<'_>]) -> Image {
    let prepared = prepare_scene(scene, meshes);
    match prepared.threads {
        0 => prepared.render(),
        n => rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .map(|pool| pool.install(|| prepared.render()))
            .unwrap_or_else(|_| prepared.render()),
    }
}

/// Default three-point studio rig, scaled to the scene (Bob's `studio_rig`):
/// a warm key, a dim cool fill and a white rim, all soft area lights.
fn studio_rig(lo: Vec3, hi: Vec3) -> Vec<Light> {
    let center = (lo + hi) * 0.5;
    let r = ((hi - lo).length() * 0.5).max(0.1);
    let mk = |offset: Vec3, power: f32, size: f32, color: [f32; 3]| {
        let at = center + offset * r;
        Light {
            kind: LightKind::Area,
            at,
            dir: (center - at).normalize_or(-Vec3::Z),
            color,
            power,
            size: (size, 0.0),
            radius: 0.0,
            angle: 60.0,
            blend: 0.2,
        }
    };
    let s = r * r;
    vec![
        mk(Vec3::new(-2.2, -2.6, 2.8), 100.0 * s, r * 1.6, [1.0, 0.96, 0.9]),
        mk(Vec3::new(3.0, -1.6, 1.2), 25.0 * s, r * 2.0, [0.85, 0.9, 1.0]),
        mk(Vec3::new(0.6, 3.0, 2.4), 60.0 * s, r * 1.2, [1.0, 1.0, 1.0]),
    ]
}

fn prepare_camera(camera: &Camera, lo: Vec3, hi: Vec3, aspect: f32, view: usize) -> PreparedCamera {
    let center = (lo + hi) * 0.5;
    let radius = ((hi - lo).length() * 0.5).max(1e-3);
    let half = (camera.fov.clamp(1.0, 180.0)).to_radians() * 0.5;
    let (pos, target) = if camera.set {
        (camera.eye, camera.look)
    } else {
        // Bob's view presets: iso front back left right top.
        let dir = match view {
            1 => Vec3::new(0.0, -1.0, 0.0),
            2 => Vec3::new(0.0, 1.0, 0.0),
            3 => Vec3::new(-1.0, 0.0, 0.0),
            4 => Vec3::new(1.0, 0.0, 0.0),
            5 => Vec3::new(0.0, -0.001, 1.0),
            _ => Vec3::new(1.0, -1.35, 0.95),
        }
        .normalize();
        // Fit the vertical field (or the horizontal one in portrait).
        let fit = if aspect < 1.0 { (half.tan() * aspect).atan() } else { half };
        let distance = radius / fit.sin().max(1e-4) * 1.08;
        (center + dir * distance, center)
    };
    let fwd = (target - pos).normalize_or(-Vec3::Z);
    let mut right = fwd.cross(Vec3::Z);
    if right.length() < 1e-6 {
        right = Vec3::X;
    }
    let right = right.normalize();
    let up = right.cross(fwd).normalize();
    PreparedCamera {
        pos,
        fwd,
        right,
        up,
        tan_half: half.tan(),
        aspect,
        aperture: camera.aperture.max(0.0),
        // No explicit focus distance: focus on the camera's target.
        focus: if camera.focus > 0.0 { camera.focus } else { (target - pos).length().max(1e-4) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom;
    use crate::render::sampling::Rng;

    fn simple_scene() -> Scene {
        let mut scene = Scene::default();
        scene.settings.width = 96;
        scene.settings.height = 64;
        scene.settings.spp = 6;
        scene.settings.bounces = 3;
        scene.camera =
            Camera { eye: Vec3::new(2.5, -2.5, 2.0), look: Vec3::new(0.0, 0.0, 0.4), fov: 40.0, ..Camera::default() };
        scene.lights.push(Light {
            kind: LightKind::Area,
            at: Vec3::new(-1.5, -2.0, 3.0),
            dir: Vec3::new(0.4, 0.5, -0.7).normalize(),
            power: 120.0,
            size: (1.0, 1.0),
            ..Light::default()
        });
        scene
    }

    #[test]
    fn wear_and_rough_variation_shade_the_surface() {
        let textures: [Texture; 0] = [];
        let base = Surface { color: [0.6, 0.5, 0.4], roughness: 0.3, ..Surface::default() };
        let plain = Material::prepare(&base, &[]);
        let (unshaded, normal) =
            plain.shade(&textures, Vec2::ZERO, Vec3::new(0.3, 0.2, 0.1), Vec3::Z, Vec3::NEG_Z, 0.0);
        assert_eq!(unshaded.roughness, 0.3);
        assert_eq!(normal, Vec3::Z);
        // Wear dulls the gloss, tones the colour and tilts the normal.
        let worn = Material::prepare(&Surface { wear: 1.0, ..base.clone() }, &[]);
        let (shaded, tilted) =
            worn.shade(&textures, Vec2::ZERO, Vec3::new(0.3, 0.2, 0.1), Vec3::Z, Vec3::NEG_Z, 0.0);
        assert!(shaded.roughness > 0.3, "{}", shaded.roughness);
        assert!(shaded.albedo.max_element() <= 0.6 + 1e-6, "{:?}", shaded.albedo);
        assert!(tilted.dot(Vec3::Z) > 0.9 && tilted.length() > 0.999, "{tilted:?}");
        assert_ne!(tilted, Vec3::Z, "the grain tilts the normal");
        // The grain fades once a pixel covers it.
        let (_, far) =
            worn.shade(&textures, Vec2::ZERO, Vec3::new(0.3, 0.2, 0.1), Vec3::Z, Vec3::NEG_Z, 0.1);
        assert_eq!(far, Vec3::Z, "a large footprint sees no grain");
        // Uneven gloss raises the roughness somewhere and the GGX alpha follows.
        let uneven = Material::prepare(&Surface { rough_var: 1.0, ..base }, &[]);
        let mut raised = false;
        for i in 0..20 {
            let p = Vec3::new(i as f32 * 0.037, 0.11, 0.05);
            let (shaded, _) =
                uneven.shade(&textures, Vec2::ZERO, p, Vec3::Z, Vec3::NEG_Z, 0.0);
            assert!((shaded.alpha - uneven.alpha_for(shaded.roughness)).abs() < 1e-6);
            assert!(shaded.roughness >= 0.3);
            raised |= shaded.roughness > 0.31;
        }
        assert!(raised, "the smudges must raise the roughness somewhere");
    }

    #[test]
    fn anisotropy_stretches_the_metal_highlight() {
        let scene = simple_scene();
        let sphere = geom::sphere_mesh_rings(0.5, 24, 16);
        let render = |aniso: f32| {
            let surface = Surface {
                color: [0.9, 0.9, 0.9],
                metallic: 1.0,
                roughness: 0.25,
                aniso,
                ..Surface::default()
            };
            render_scene(&scene, &[MeshSource { geometry: &sphere, surface }])
        };
        let plain = render(0.0);
        let brushed = render(1.0);
        let mean = |image: &Image| image.luma_stats().2;
        assert!(
            (mean(&plain) - mean(&brushed)).abs() < 0.1 * mean(&plain).max(0.05),
            "energy is roughly kept: {} vs {}",
            mean(&plain),
            mean(&brushed)
        );
        assert!(
            plain
                .pixels
                .iter()
                .zip(&brushed.pixels)
                .any(|(a, b)| (*a - *b).abs().max_element() > 0.05),
            "the highlight changes shape"
        );
    }

    #[test]
    fn dirt_darkens_where_the_surface_is_hemmed_in() {
        // An invisible (alpha 0) shell around the sphere still blocks its dirt
        // rays from every side, so the whole surface is hemmed in: the grime
        // darkens it and dulls the gloss.
        let scene = simple_scene();
        let mut scene = scene;
        scene.camera = Camera {
            eye: Vec3::new(1.2, -1.2, 0.8),
            look: Vec3::ZERO,
            fov: 40.0,
            set: true,
            ..Camera::default()
        };
        let shell = geom::box_mesh(1.06, 1.06, 1.06, Some(-0.53));
        let sphere = geom::sphere_mesh_rings(0.5, 24, 16);
        let render = |dirt: f32| {
            render_scene(
                &scene,
                &[
                    MeshSource {
                        geometry: &shell,
                        surface: Surface { alpha: 0.0, ..Surface::default() },
                    },
                    MeshSource {
                        geometry: &sphere,
                        surface: Surface {
                            color: [0.8, 0.7, 0.6],
                            roughness: 0.5,
                            dirt,
                            ..Surface::default()
                        },
                    },
                ],
            )
        };
        let clean = render(0.0);
        let grimy = render(1.0);
        let mean = |image: &Image| image.luma_stats().2;
        assert!(
            mean(&grimy) < 0.95 * mean(&clean),
            "dirt darkens the enclosed surface: {} vs {}",
            mean(&grimy),
            mean(&clean)
        );
    }

    #[test]
    fn subsurface_carries_light_through_a_thin_part() {
        // A sun behind a thin plate, the camera in front: without subsurface
        // the front face is dark (the sun is behind it, its NEE is culled),
        // with it the walk exits the back and gathers the sun there.
        let mut scene = Scene::default();
        scene.settings.width = 24;
        scene.settings.height = 24;
        scene.settings.spp = 8;
        scene.settings.bounces = 3;
        scene.settings.ground = false;
        scene.world.strength = 0.0;
        scene.world.set = true;
        scene.world.sun_dir = -Vec3::Z; // the sun is behind the plate
        scene.world.sun_strength = 3.0;
        scene.world.sun_size = 0.0;
        scene.camera = Camera {
            eye: Vec3::new(0.0, 0.0, 3.0),
            look: Vec3::ZERO,
            fov: 40.0,
            set: true,
            ..Camera::default()
        };
        let plate = geom::box_mesh(2.0, 2.0, 0.02, Some(-0.01));
        let render = |subsurface: f32| {
            let surface = Surface {
                color: [0.9, 0.9, 0.9],
                roughness: 0.6,
                subsurface,
                sss_radius: [0.005; 3],
                ..Surface::default()
            };
            render_scene(&scene, &[MeshSource { geometry: &plate, surface }])
        };
        let mean = |image: &Image| image.luma_stats().2;
        let dark = render(0.0);
        let glowing = render(1.0);
        assert!(
            mean(&glowing) > 3.0 * mean(&dark).max(1e-5),
            "the walk lets light through: {} vs {}",
            mean(&glowing),
            mean(&dark)
        );
        // The walk is sampled from the same sequence: still deterministic.
        assert_eq!(glowing.pixels, render(1.0).pixels);
    }

    #[test]
    fn renders_a_sphere_on_a_plane() {
        let scene = simple_scene();
        let sphere = geom::sphere_mesh_rings(0.5, 24, 16);
        let plane = geom::box_mesh(6.0, 6.0, 0.05, Some(-0.05));
        let image = render_scene(
            &scene,
            &[
                MeshSource {
                    geometry: &sphere,
                    surface: Surface { color: [0.9, 0.2, 0.2], roughness: 0.4, ..Surface::default() },
                },
                MeshSource {
                    geometry: &plane,
                    surface: Surface { color: [0.7, 0.7, 0.72], roughness: 0.8, ..Surface::default() },
                },
            ],
        );
        assert_eq!(image.width, 96);
        assert_eq!(image.height, 64);
        assert_eq!(image.pixels.len(), 96 * 64);
        for pixel in &image.pixels {
            assert!(pixel.is_finite(), "{pixel:?}");
            assert!(pixel.min_element() >= 0.0, "{pixel:?}");
        }
        let (min, max, mean) = image.luma_stats();
        assert!(min >= 0.0);
        assert!(max > 0.01, "a black frame: {min} {max} {mean}");
        assert!(mean > 0.001, "too dark: {mean}");
        assert!(max < 100.0, "fireflies: {max}");
        // Something moved: more than one distinct value.
        let first = image.pixels[0];
        assert!(image.pixels.iter().any(|p| *p != first));
    }

    #[test]
    fn renders_are_deterministic() {
        let scene = simple_scene();
        let sphere = geom::sphere_mesh_rings(0.5, 16, 12);
        let mesh = [MeshSource { geometry: &sphere, surface: Surface::default() }];
        let a = render_scene(&scene, &mesh);
        let b = render_scene(&scene, &mesh);
        assert_eq!(a.pixels, b.pixels);
    }

    /// A flat-colour PNG written to a temp file; returns its path.
    fn flat_texture(name: &str, value: u8) -> std::path::PathBuf {
        let path = std::env::temp_dir()
            .join(format!("bobe-render-tex-{}-{name}.png", std::process::id()));
        let file = std::fs::File::create(&path).unwrap();
        let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), 2, 2);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&[value; 12]).unwrap();
        writer.finish().unwrap();
        path
    }

    #[test]
    fn a_flat_texture_matches_the_same_flat_colour() {
        // A flat map times white is the map's colour: the same image as the
        // material colour the map encodes.
        let value = 128u8;
        let path = flat_texture("grey", value);
        let scene = simple_scene();
        let sphere = geom::sphere_mesh_rings(0.5, 16, 12);
        let s = value as f32 / 255.0;
        let plain = render_scene(
            &scene,
            &[MeshSource { geometry: &sphere, surface: Surface { color: [s, s, s], ..Surface::default() } }],
        );
        let textured = render_scene(
            &scene,
            &[MeshSource {
                geometry: &sphere,
                surface: Surface {
                    color: [1.0, 1.0, 1.0],
                    texture: Some(path.to_string_lossy().into_owned()),
                    ..Surface::default()
                },
            }],
        );
        std::fs::remove_file(&path).ok();
        for (a, b) in plain.pixels.iter().zip(&textured.pixels) {
            assert!((*a - *b).abs().max_element() < 1e-4, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn texture_coordinates_come_from_the_geometry() {
        // A 2x2 checker: any change of UV shows.
        let path = std::env::temp_dir()
            .join(format!("bobe-render-checker-{}.png", std::process::id()));
        {
            let file = std::fs::File::create(&path).unwrap();
            let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), 2, 2);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().unwrap();
            writer
                .write_image_data(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255])
                .unwrap();
            writer.finish().unwrap();
        }
        let scene = simple_scene();
        let surface = Surface {
            color: [1.0, 1.0, 1.0],
            texture: Some(path.to_string_lossy().into_owned()),
            ..Surface::default()
        };
        let plane = geom::box_mesh(2.0, 2.0, 0.01, None);
        let boxed = render_scene(&scene, &[MeshSource { geometry: &plane, surface: surface.clone() }]);
        // The same mesh with its UVs stretched four times in u: a different image.
        let mut stretched = plane.clone();
        for uv in &mut stretched.uvs {
            uv.x *= 4.0;
        }
        let stretched =
            render_scene(&scene, &[MeshSource { geometry: &stretched, surface: surface.clone() }]);
        // Without a UV channel the renderer box-projects, matching the original.
        let mut bare = plane.clone();
        bare.uvs.clear();
        let bare = render_scene(&scene, &[MeshSource { geometry: &bare, surface }]);
        std::fs::remove_file(&path).ok();
        assert!(
            boxed.pixels.iter().zip(&stretched.pixels).any(|(a, b)| (*a - *b).abs().max_element() > 1e-3),
            "stretched uvs should change the image"
        );
        for (a, b) in boxed.pixels.iter().zip(&bare.pixels) {
            assert!((*a - *b).abs().max_element() < 1e-5, "the fallback is the box projection");
        }
    }

    #[test]
    fn a_roughness_map_replaces_the_material_roughness() {
        let textures = [Texture { width: 1, height: 1, pixels: vec![Vec3::splat(0.25)] }];
        let surface = Surface { rough_texture: Some("r.png".into()), ..Surface::default() };
        let material = Material::prepare(&surface, &["r.png".to_string()]);
        let (shaded, normal) =
            material.shade(&textures, Vec2::new(0.5, 0.5), Vec3::ZERO, Vec3::Z, Vec3::NEG_Z, 0.0);
        assert_eq!(normal, Vec3::Z, "the rough map does not move the normal");
        assert!((shaded.alpha - alpha_of(0.25)).abs() < 1e-6, "{}", shaded.alpha);
    }

    #[test]
    fn a_bump_map_tilts_the_normal_by_the_height_gradient() {
        // 2x1: the height climbs along u.
        let textures = [Texture { width: 2, height: 1, pixels: vec![Vec3::ZERO, Vec3::ONE] }];
        let surface = Surface { bump_texture: Some("b.png".into()), bump: 1.0, ..Surface::default() };
        let material = Material::prepare(&surface, &["b.png".to_string()]);
        let n = Vec3::Z;
        let (t1, t2) = sampling::onb(n);
        let (_, tilted) =
            material.shade(&textures, Vec2::new(0.25, 0.5), Vec3::ZERO, n, Vec3::NEG_Z, 0.0);
        assert!((tilted.length() - 1.0).abs() < 1e-5, "the normal stays unit");
        // The height rises along u, so the normal leans against t1, not t2.
        assert!(tilted.dot(t1) < -1e-3, "{tilted:?} {t1:?}");
        assert!(tilted.dot(t2).abs() < 1e-5, "{tilted:?} {t2:?}");
        assert!(tilted.z > 0.0);
        // No bump strength, no tilt.
        let flat = Surface { bump_texture: Some("b.png".into()), bump: 0.0, ..Surface::default() };
        let material = Material::prepare(&flat, &["b.png".to_string()]);
        let (_, untilted) =
            material.shade(&textures, Vec2::new(0.25, 0.5), Vec3::ZERO, n, Vec3::NEG_Z, 0.0);
        assert_eq!(untilted, n);
    }

    #[test]
    fn a_colour_map_reaches_the_metal_f0() {
        let textures = [Texture { width: 1, height: 1, pixels: vec![Vec3::splat(0.5)] }];
        let surface = Surface {
            color: [1.0, 1.0, 1.0],
            metallic: 1.0,
            texture: Some("c.png".into()),
            ..Surface::default()
        };
        let material = Material::prepare(&surface, &["c.png".to_string()]);
        let (shaded, _) =
            material.shade(&textures, Vec2::ZERO, Vec3::ZERO, Vec3::Z, Vec3::NEG_Z, 0.0);
        assert!((shaded.f0 - Vec3::splat(0.5)).abs().max_element() < 1e-6, "{:?}", shaded.f0);
    }

    /// A colour PNG of any channel layout, written to a temp file.
    fn png_texture(name: &str, color: png::ColorType, data: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir()
            .join(format!("bobe-render-map-{}-{name}.png", std::process::id()));
        let file = std::fs::File::create(&path).unwrap();
        let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), 2, 2);
        encoder.set_color(color);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(data).unwrap();
        writer.finish().unwrap();
        path
    }

    #[test]
    fn texture_alpha_does_not_change_the_material() {
        // Bob's images are RGB: a map's alpha is not part of the material.
        let rgb = [255u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        let rgba: Vec<u8> = rgb
            .chunks_exact(3)
            .flat_map(|c| [c[0], c[1], c[2], 0])
            .collect();
        let rgb_path = png_texture("rgb", png::ColorType::Rgb, &rgb);
        let rgba_path = png_texture("rgba", png::ColorType::Rgba, &rgba);
        let scene = simple_scene();
        let sphere = geom::sphere_mesh_rings(0.5, 16, 12);
        let render = |path: &std::path::Path| {
            render_scene(
                &scene,
                &[MeshSource {
                    geometry: &sphere,
                    surface: Surface {
                        texture: Some(path.to_string_lossy().into_owned()),
                        ..Surface::default()
                    },
                }],
            )
        };
        let opaque = render(&rgb_path);
        let transparent = render(&rgba_path);
        std::fs::remove_file(&rgb_path).ok();
        std::fs::remove_file(&rgba_path).ok();
        assert_eq!(opaque.pixels, transparent.pixels);
    }

    #[test]
    fn a_procedural_shader_shades_a_part() {
        let scene = simple_scene();
        let sphere = geom::sphere_mesh_rings(0.5, 16, 12);
        let surface = Surface {
            shader: Some(Shader {
                kind: shader::Kind::Checker,
                color2: Vec3::new(0.1, 0.9, 0.1),
                scale: 8.0,
                lit: 0.0,
                snow: 0.0,
            }),
            ..Surface::default()
        };
        let plain = render_scene(
            &scene,
            &[MeshSource { geometry: &sphere, surface: Surface::default() }],
        );
        let patterned = render_scene(
            &scene,
            &[MeshSource { geometry: &sphere, surface: surface.clone() }],
        );
        assert!(
            plain
                .pixels
                .iter()
                .zip(&patterned.pixels)
                .any(|(a, b)| (*a - *b).abs().max_element() > 1e-3),
            "the pattern changes the image"
        );
        for pixel in &patterned.pixels {
            assert!(pixel.is_finite() && pixel.min_element() >= 0.0, "{pixel:?}");
        }
        // Deterministic like everything else.
        let again = render_scene(&scene, &[MeshSource { geometry: &sphere, surface }]);
        assert_eq!(patterned.pixels, again.pixels);
    }

    #[test]
    fn a_sun_disk_samples_a_cone() {
        let mut scene = Scene::default();
        scene.settings.ground = false;
        scene.world.strength = 0.0;
        let sun = Light {
            kind: LightKind::Sun,
            dir: Vec3::Z,
            power: 5.0,
            radius: 10.0,
            ..Light::default()
        };
        scene.lights.push(sun.clone());
        let prepared = prepare_scene(&scene, &[]);
        let material = Material::prepare(&Surface::default(), &[]);
        let (n, v) = (Vec3::Z, Vec3::Z);
        let mut rng = Rng::new(11);
        // A disk sun scatters over a cone: samples differ.
        let mut spread = 0.0f32;
        let mut values: Vec<Vec3> = Vec::new();
        for _ in 0..100 {
            let c = prepared.direct(Vec3::ZERO, n, v, &material, 1e-4, &mut rng);
            if let Some(first) = values.first() {
                spread = spread.max((c - *first).abs().max_element());
            }
            values.push(c);
        }
        assert!(spread > 1e-4, "a disk sun is not a delta");
        // The light's radiance over its density is the delta sun's radiance,
        // so next-event estimation integrates the same irradiance.
        let (le, pdf) = prepared
            .light_emission(&prepared.lights[0], Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO)
            .unwrap();
        let omega = TAU * (1.0 - (5.0f32).to_radians().cos());
        assert!((pdf - 1.0 / omega).abs() / pdf < 1e-4, "{pdf} vs {}", 1.0 / omega);
        assert!((le / pdf - Vec3::splat(5.0)).abs().max_element() < 1e-4, "{le:?}");
        // A delta sun (angle 0) is one direction: every sample the same.
        let mut delta_scene = scene.clone();
        delta_scene.lights[0].radius = 0.0;
        let delta = prepare_scene(&delta_scene, &[]);
        let first = delta.direct(Vec3::ZERO, n, v, &material, 1e-4, &mut rng);
        for _ in 0..20 {
            assert_eq!(delta.direct(Vec3::ZERO, n, v, &material, 1e-4, &mut rng), first);
        }
        assert!(delta.intersect_lights(Vec3::ZERO, Vec3::Z, 1e-4).is_none(), "a delta sun is not hit");
    }

    #[test]
    fn a_bsdf_ray_sees_the_sun_disk_only_inside_its_cone() {
        let mut scene = Scene::default();
        scene.world.strength = 0.0;
        scene.lights.push(Light {
            kind: LightKind::Sun,
            dir: Vec3::Z,
            power: 5.0,
            radius: 20.0,
            ..Light::default()
        });
        let prepared = prepare_scene(&scene, &[]);
        let inside = prepared.intersect_lights(Vec3::ZERO, Vec3::Z, 1e-4);
        assert!(inside.is_some(), "the disk is hit down its axis");
        let outside = prepared.intersect_lights(Vec3::ZERO, Vec3::X, 1e-4);
        assert!(outside.is_none(), "outside the cone there is nothing");
    }

    #[test]
    fn a_camera_ray_draws_the_world_suns_disk() {
        // Bob (render.rt): the world sun is a light with `camera` set, so a
        // camera ray that misses geometry and points into its cone adds the
        // disk's radiance on top of the sky. An explicit sun light is not
        // camera-visible.
        let mut scene = Scene::default();
        scene.settings.ground = false;
        scene.settings.width = 32;
        scene.settings.height = 32;
        scene.settings.spp = 2;
        scene.world.strength = 0.0; // black sky: the disk is the only light
        scene.world.sun_dir = Vec3::Z;
        scene.world.sun_strength = 5.0;
        scene.world.sun_size = 10.0;
        scene.camera = Camera { eye: Vec3::ZERO, look: Vec3::Z, fov: 60.0, set: true, ..Camera::default() };
        let prepared = prepare_scene(&scene, &[]);
        let sun = prepared
            .lights
            .iter()
            .find(|light| matches!(light.kind, PreparedLightKind::Sun))
            .expect("the world sun is a light");
        assert!(sun.camera_visible);
        assert!(sun.le.max_element() > 1.0, "the disk has real radiance: {:?}", sun.le);
        let image = prepared.render();
        let at = |x: usize, y: usize| image.pixels[y * 32 + x];
        let centre = at(16, 16);
        assert!(
            (centre - sun.le).abs().max_element() < sun.le.max_element() * 1e-3,
            "the centre sees the disk: {centre:?} vs {:?}",
            sun.le
        );
        let corner = at(0, 0);
        assert!(corner.max_element() < 1e-4, "outside the cone the sky is black: {corner:?}");

        // A `light("sun")` is not the world sun: the camera does not see it.
        let mut scene = Scene::default();
        scene.settings.ground = false;
        scene.settings.width = 8;
        scene.settings.height = 8;
        scene.settings.spp = 4;
        scene.world.strength = 0.0;
        scene.camera = Camera { eye: Vec3::ZERO, look: Vec3::Z, fov: 60.0, set: true, ..Camera::default() };
        scene.lights.push(Light {
            kind: LightKind::Sun,
            dir: Vec3::Z,
            power: 50.0,
            radius: 40.0,
            ..Light::default()
        });
        let prepared = prepare_scene(&scene, &[]);
        let image = prepared.render();
        assert!(
            image.pixels.iter().all(|p| p.max_element() < 1e-4),
            "an explicit sun is not drawn in camera rays"
        );
    }

    #[test]
    fn alpha_zero_passes_the_camera_ray_through() {
        // A fully transparent part is not there: alpha 0 always passes, so the
        // image is the one without the part (up to the bias restart).
        let mut scene = simple_scene();
        // No auto ground: it sits under the lowest part, so the sphere would
        // move it.
        scene.settings.ground = false;
        let sphere = geom::sphere_mesh_rings(0.5, 16, 12);
        let plane = geom::box_mesh(6.0, 6.0, 0.05, Some(-0.05));
        let plane_surface = Surface { color: [0.7, 0.7, 0.72], roughness: 0.8, ..Surface::default() };
        let alone = render_scene(
            &scene,
            &[MeshSource { geometry: &plane, surface: plane_surface.clone() }],
        );
        let hidden = render_scene(
            &scene,
            &[
                MeshSource {
                    geometry: &sphere,
                    surface: Surface { color: [0.9, 0.2, 0.2], roughness: 0.4, alpha: 0.0, ..Surface::default() },
                },
                MeshSource { geometry: &plane, surface: plane_surface.clone() },
            ],
        );
        // Not bit-exact: the ray restarts one bias off the passed surface,
        // which glossy shading can amplify per pixel - the means must agree.
        let mean = |image: &Image| image.luma_stats().2;
        assert!(
            (mean(&alone) - mean(&hidden)).abs() < 1e-3 * mean(&alone),
            "{} vs {}",
            mean(&alone),
            mean(&hidden)
        );
        // Opaque, the same sphere does block the plane.
        let opaque = render_scene(
            &scene,
            &[
                MeshSource {
                    geometry: &sphere,
                    surface: Surface { color: [0.9, 0.2, 0.2], roughness: 0.4, ..Surface::default() },
                },
                MeshSource { geometry: &plane, surface: plane_surface },
            ],
        );
        assert!(
            opaque.pixels.iter().zip(&alone.pixels).any(|(a, b)| (*a - *b).abs().max_element() > 0.05),
            "the opaque sphere must change the image"
        );
    }

    #[test]
    fn blended_alpha_is_the_expected_mixture() {
        // A wall that emits E around a black world: a camera ray either stops
        // on it and sees E, or passes and sees nothing. So each pixel's mean
        // is exactly alpha * E (the 64-point net stratifies the decision in
        // 64ths), a zero-variance check of the blend weight.
        let mut scene = Scene::default();
        scene.settings.ground = false;
        scene.settings.width = 8;
        scene.settings.height = 8;
        scene.settings.spp = 64;
        scene.settings.bounces = 1;
        scene.world.strength = 0.0;
        // As if world() had been called: no studio rig in the dark scene.
        scene.world.set = true;
        // The camera sits inside the sphere so every ray crosses one surface.
        scene.camera =
            Camera { eye: Vec3::ZERO, look: Vec3::Z, fov: 60.0, set: true, ..Camera::default() };
        let sphere = geom::sphere_mesh_rings(2.0, 24, 16);
        let mean = |alpha: f32| {
            let surface = Surface {
                alpha,
                emission: [1.0, 1.0, 1.0],
                emission_strength: 2.0,
                ..Surface::default()
            };
            render_scene(&scene, &[MeshSource { geometry: &sphere, surface }]).luma_stats().2
        };
        let full = mean(1.0);
        assert!(full > 1.0, "the wall emits: {full}");
        for alpha in [0.0, 0.25, 0.5, 0.75] {
            let got = mean(alpha);
            assert!(
                (got - alpha * full).abs() < 1e-3 * full,
                "alpha {alpha}: {got} vs {}",
                alpha * full
            );
        }
    }

    #[test]
    fn alpha_attenuates_shadow_rays() {
        // A closed slab between the shading point and the light is crossed
        // twice by the shadow ray, so a blend of alpha passes (1 - alpha)
        // each time, as Bob's `pass_through` does.
        let slab = geom::box_mesh(4.0, 4.0, 0.02, Some(1.0));
        let lit = |alpha: f32| {
            let mut scene = Scene::default();
            scene.settings.ground = false;
            scene.world.strength = 0.0;
            scene.lights.push(Light {
                kind: LightKind::Area,
                at: Vec3::new(0.0, 0.0, 3.0),
                dir: -Vec3::Z,
                power: 100.0,
                size: (1.0, 0.0),
                ..Light::default()
            });
            let meshes = [MeshSource { geometry: &slab, surface: Surface { alpha, ..Surface::default() } }];
            let prepared = prepare_scene(&scene, &meshes);
            let material = Material::prepare(&Surface::default(), &[]);
            let mut rng = Rng::new(7);
            prepared.direct(Vec3::ZERO, Vec3::Z, Vec3::Z, &material, 1e-4, &mut rng)
        };
        let clear = lit(0.0);
        assert!(clear.max_element() > 0.0, "the light reaches the point");
        assert_eq!(lit(1.0), Vec3::ZERO, "an opaque surface blocks it");
        let half = lit(0.5);
        assert!(
            (half - clear * 0.25).abs().max_element() < 1e-4,
            "{half:?} vs a quarter of {clear:?}"
        );
    }

    #[test]
    fn renders_are_identical_across_thread_counts() {
        // Every pixel owns its sampler, so the tiling must not change values.
        let mut scene = simple_scene();
        let sphere = geom::sphere_mesh_rings(0.5, 16, 12);
        let mesh = [MeshSource { geometry: &sphere, surface: Surface::default() }];
        scene.settings.threads = 1;
        let one = render_scene(&scene, &mesh);
        scene.settings.threads = 2;
        let two = render_scene(&scene, &mesh);
        assert_eq!(one.pixels, two.pixels);
    }

    #[test]
    fn fog_optical_depth_is_the_closed_form_integral() {
        let uniform = Fog { density: 0.1, color: Vec3::ZERO, height: 0.0 };
        assert!((uniform.optical_depth(Vec3::new(0.0, 0.0, 5.0), Vec3::X, 10.0) - 1.0).abs() < 1e-6);
        let height = Fog { density: 1.0, color: Vec3::ZERO, height: 1.0 };
        // Horizontal at z = 0: the density is 1 all along.
        assert!((height.optical_depth(Vec3::ZERO, Vec3::X, 2.0) - 2.0).abs() < 1e-5);
        // Horizontal at z = 1: the density is e^-1 all along.
        assert!(
            (height.optical_depth(Vec3::new(0.0, 0.0, 1.0), Vec3::X, 2.0)
                - 2.0 * (-1.0f32).exp())
            .abs()
                < 1e-5
        );
        // Straight up from z = 0 over two metres: the integral of e^-z.
        assert!(
            (height.optical_depth(Vec3::ZERO, Vec3::Z, 2.0) - (1.0 - (-2.0f32).exp())).abs()
                < 1e-5
        );
    }

    #[test]
    fn glow_sits_at_the_horizon() {
        let sky = SkyModel {
            top: Vec3::ZERO,
            horizon: Vec3::ZERO,
            bottom: Vec3::ZERO,
            strength: 0.0,
            physical: 0.0,
            sun_dir: Vec3::Z,
            sun_strength: 0.0,
            glow: Vec3::new(0.5, 0.25, 0.0),
            glow_height: 0.2,
        };
        let at_horizon = sky.radiance(Vec3::X);
        let up = sky.radiance(Vec3::Z);
        let down = sky.radiance(Vec3::NEG_Z);
        assert!((at_horizon.x - 0.5).abs() < 1e-6);
        assert!((down.x - 0.5).abs() < 1e-6, "below the horizon the glow is full");
        assert!(up.x < at_horizon.x && up.x > 0.0, "it fades upward: {up:?}");
    }

    #[test]
    fn fog_fills_an_empty_view_with_its_colour() {
        let mut scene = Scene::default();
        scene.settings.width = 8;
        scene.settings.height = 6;
        scene.settings.spp = 1;
        scene.settings.ground = false;
        scene.world.top = [0.0, 0.0, 0.0];
        scene.world.horizon = [0.0, 0.0, 0.0];
        scene.world.bottom = [0.0, 0.0, 0.0];
        scene.world.fog = 0.5;
        scene.world.fog_color = [1.0, 0.0, 0.0];
        let image = render_scene(&scene, &[]);
        for pixel in &image.pixels {
            assert!(
                (pixel.x - 1.0).abs() < 1e-4 && pixel.y < 1e-4 && pixel.z < 1e-4,
                "no hit: the fog is fully opaque at infinity: {pixel:?}"
            );
        }
    }

    #[test]
    fn fog_pulls_a_render_toward_its_colour() {
        let scene = simple_scene();
        let sphere = geom::sphere_mesh_rings(0.5, 16, 12);
        let mesh = [MeshSource { geometry: &sphere, surface: Surface::default() }];
        let clear = render_scene(&scene, &mesh);
        let mut fogged_scene = scene.clone();
        fogged_scene.world.fog = 0.05;
        fogged_scene.world.fog_color = [0.0, 0.0, 1.0];
        let fogged = render_scene(&fogged_scene, &mesh);
        let mean = |image: &Image, k: usize| {
            image.pixels.iter().map(|p| p[k]).sum::<f32>() / image.pixels.len() as f32
        };
        assert!(mean(&fogged, 2) > mean(&clear, 2), "blue fog adds blue");
        assert!(mean(&fogged, 0) < mean(&clear, 0), "and absorbs red");
        assert!(
            clear.pixels.iter().zip(&fogged.pixels).any(|(a, b)| (*a - *b).abs().max_element() > 1e-3)
        );
    }

    #[test]
    fn the_physical_sky_scatters_blue_and_reddens_at_sunset() {
        let day = SkyModel {
            top: Vec3::ZERO,
            horizon: Vec3::ZERO,
            bottom: Vec3::ZERO,
            strength: 1.0,
            physical: 2.0,
            sun_dir: Vec3::new(0.4, -0.5, 0.75).normalize(),
            sun_strength: 3.0,
            glow: Vec3::ZERO,
            glow_height: 0.12,
        };
        // A clear midday zenith is blue, not red.
        let zenith = day.radiance(Vec3::Z);
        assert!(zenith.z > zenith.x * 1.5, "a clear sky is blue: {zenith:?}");
        // At the sun's elevation the glow toward it beats the opposite azimuth.
        let elevation = day.sun_dir.z;
        let r = (1.0 - elevation * elevation).max(0.0).sqrt();
        let az = day.sun_dir.truncate().normalize_or(glam::Vec2::X);
        let toward = day.radiance(Vec3::new(az.x * r, az.y * r, elevation));
        let away = day.radiance(Vec3::new(-az.x * r, -az.y * r, elevation));
        assert!(luminance(toward) > luminance(away), "{toward:?} vs {away:?}");
        // Near sunset the horizon toward the sun is warm (red over blue).
        let sunset = SkyModel { sun_dir: Vec3::new(1.0, 0.0, 0.02).normalize(), ..day };
        let horizon = sunset.radiance(Vec3::new(1.0, 0.0, 0.05).normalize());
        assert!(horizon.x > horizon.z, "a sunset horizon is warm: {horizon:?}");
        // Thick air at the horizon removes more light, and more blue, than
        // the thin air overhead.
        let low = sky_transmittance(2.0, 0.0, 1.0);
        let high = sky_transmittance(2.0, 1.0, 1.0);
        assert!(low.max_element() < high.max_element(), "{low:?} {high:?}");
        assert!(low.z / low.x < high.z / high.x, "blue is scattered out first");
        // physical = 0 is the plain gradient.
        let gradient = SkyModel { physical: 0.0, ..day };
        let dir = Vec3::new(0.3, 0.2, 0.9).normalize();
        assert_eq!(gradient.radiance(dir), gradient.gradient(dir));
    }

    #[test]
    fn a_physical_sky_renders_blue_above_the_horizon() {
        let mut scene = Scene::default();
        scene.settings.width = 8;
        scene.settings.height = 6;
        scene.settings.spp = 1;
        scene.settings.ground = false;
        scene.world.physical = 2.0;
        scene.world.sun_dir = Vec3::new(0.2, -0.3, 0.8).normalize();
        scene.world.sun_strength = 3.0;
        // Looking along +Y with +Z up: the top row of the frame sees the sky.
        scene.camera = Camera {
            eye: Vec3::new(0.0, 0.0, 1.0),
            look: Vec3::new(0.0, 1.0, 1.0),
            fov: 90.0,
            ..Camera::default()
        };
        let image = render_scene(&scene, &[]);
        let top = image.pixels[0];
        assert!(luminance(top) > 1e-4, "the physical sky is black: {top:?}");
        assert!(top.z > top.x, "a clear daytime sky is blue: {top:?}");
    }

    #[test]
    fn a_spot_light_lights_only_its_cone() {
        let mut scene = Scene::default();
        scene.settings.ground = false;
        scene.world.strength = 0.0;
        scene.lights.push(Light {
            kind: LightKind::Spot,
            at: Vec3::new(0.0, 0.0, 2.0),
            dir: Vec3::NEG_Z,
            power: 100.0,
            angle: 30.0,
            blend: 0.2,
            ..Light::default()
        });
        let prepared = prepare_scene(&scene, &[]);
        let material = Material::prepare(&Surface::default(), &[]);
        let (n, v) = (Vec3::Z, Vec3::Z);
        let mut rng = Rng::new(7);
        let mut inside = 0.0;
        let mut outside = 0.0;
        for _ in 0..200 {
            inside += luma(prepared.direct(Vec3::ZERO, n, v, &material, 1e-4, &mut rng));
            outside += luma(prepared.direct(
                Vec3::new(1.5, 0.0, 0.0),
                n,
                v,
                &material,
                1e-4,
                &mut rng,
            ));
        }
        assert!(inside > 0.0, "the cone's axis is lit");
        assert_eq!(outside, 0.0, "beyond the cone there is no light");
    }

    #[test]
    fn a_wide_spot_is_a_point_light() {
        // angle 180 with blend 0 masks nothing in the upper hemisphere, and the
        // disk sampling is the same, so the two estimates agree exactly.
        let light = |kind| Light {
            kind,
            at: Vec3::new(0.2, -0.3, 2.0),
            power: 50.0,
            angle: 180.0,
            blend: 0.0,
            ..Light::default()
        };
        let estimate = |kind| {
            let mut scene = Scene::default();
            scene.settings.ground = false;
            scene.world.strength = 0.0;
            scene.lights.push(light(kind));
            let prepared = prepare_scene(&scene, &[]);
            let material = Material::prepare(&Surface::default(), &[]);
            let mut rng = Rng::new(11);
            let mut sum = 0.0;
            for _ in 0..100 {
                sum += luma(prepared.direct(Vec3::ZERO, Vec3::Z, Vec3::Z, &material, 1e-4, &mut rng));
            }
            sum
        };
        let spot = estimate(LightKind::Spot);
        let point = estimate(LightKind::Point);
        assert!(point > 0.0);
        assert!((spot - point).abs() < 1e-6 * point.max(1.0), "{spot} vs {point}");
    }

    #[test]
    fn transparent_output_has_coverage_alpha() {
        let mut scene = Scene::default();
        scene.settings.width = 16;
        scene.settings.height = 12;
        scene.settings.spp = 4;
        scene.settings.ground = false;
        scene.settings.transparent = true;
        let cube = geom::box_mesh(1.0, 1.0, 1.0, None);
        let meshes = [MeshSource { geometry: &cube, surface: Surface::default() }];
        let image = render_scene(&scene, &meshes);
        let alpha = image.alpha.as_ref().expect("transparent frames carry alpha");
        assert_eq!(alpha.len(), 16 * 12);
        // The centre is covered, a corner is not.
        assert_eq!(alpha[6 * 16 + 8], 1.0);
        assert_eq!(alpha[0], 0.0);
        assert!(image.pixels[6 * 16 + 8].max_element() > 0.0, "the part is shaded");
        assert_eq!(image.pixels[0], Vec3::ZERO, "an uncovered pixel is clear");

        // The PNG is RGBA.
        let path = std::env::temp_dir().join(format!("bobe-alpha-{}.png", std::process::id()));
        image.save_png(&path, 0.0, Tonemap::None).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(bytes[25], 6, "colour type 6 is RGBA");

        // Without transparent= the frame is opaque RGB.
        let mut opaque_scene = scene.clone();
        opaque_scene.settings.transparent = false;
        let opaque = render_scene(&opaque_scene, &meshes);
        assert!(opaque.alpha.is_none());
        // A fully covered pixel is the same estimator as the opaque render
        // (same samples, all of them counted), so it matches exactly.
        let centre = 6 * 16 + 8;
        assert_eq!(opaque.pixels[centre], image.pixels[centre]);
    }

    #[test]
    #[ignore = "measurement: renders two 512-spp references; run with --ignored --nocapture"]
    fn spot_light_measurement() {
        // A spot is a point light masked by a cone: its noise must measure
        // like the point light's, against each one's own 512-spp reference.
        let sphere = geom::sphere_mesh_rings(0.5, 32, 24);
        let plane = geom::box_mesh(6.0, 6.0, 0.05, Some(-0.05));
        let meshes = [
            MeshSource {
                geometry: &sphere,
                surface: Surface { color: [0.9, 0.2, 0.2], roughness: 0.4, ..Surface::default() },
            },
            MeshSource {
                geometry: &plane,
                surface: Surface { color: [0.7, 0.7, 0.72], roughness: 0.8, ..Surface::default() },
            },
        ];
        let mut measured = Vec::new();
        for (label, kind) in [("point", LightKind::Point), ("spot", LightKind::Spot)] {
            let mut scene = measurement_scene();
            scene.settings.denoise = false;
            scene.lights.clear();
            scene.lights.push(Light {
                kind,
                at: Vec3::new(-1.5, -2.0, 3.0),
                dir: Vec3::new(0.4, 0.5, -0.7).normalize(),
                power: 120.0,
                radius: 0.5,
                angle: 50.0,
                blend: 0.25,
                ..Light::default()
            });
            let (width, height) = (scene.settings.width, scene.settings.height);
            let mut reference_scene = scene.clone();
            reference_scene.settings.spp = 512;
            reference_scene.settings.seed = 999;
            let reference =
                displayed(&render_scene(&reference_scene, &meshes), 0.0, Tonemap::Aces);
            let test = displayed(&render_scene(&scene, &meshes), 0.0, Tonemap::Aces);
            let (db, rms) = (psnr(&test, &reference), flat_rms(&test, &reference, width, height));
            println!("{label} 64 spp: {db:.2} dB, flat RMS {rms:.4}");
            measured.push(db);
        }
        let (point, spot) = (measured[0], measured[1]);
        assert!(
            (spot - point).abs() < 1.5,
            "the spot should measure like the point light: {spot:.2} vs {point:.2} dB"
        );
    }

    #[test]
    fn rectangle_solid_angle_matches_its_area_integral() {
        // A 1x1 rectangle 3 m away, head on: Ω ≈ A cos / d² = 1/9.
        let center = Vec3::new(0.0, 0.0, 3.0);
        let (edge_u, edge_v) = (Vec3::X, Vec3::Y);
        let omega = rectangle_solid_angle(Vec3::ZERO, center, edge_u, edge_v);
        assert!((omega - 1.0 / 9.0).abs() < 0.01, "{omega}");
        // The exact spherical value against direct integration over the area.
        let steps = 160;
        let mut sum = 0.0f64;
        for i in 0..steps {
            for j in 0..steps {
                let x = (i as f32 + 0.5) / steps as f32 - 0.5;
                let y = (j as f32 + 0.5) / steps as f32 - 0.5;
                let to = center + edge_u * x + edge_v * y;
                let d2 = to.length_squared();
                let cos = to.z.abs() / to.length();
                sum += (cos / d2) as f64 * (1.0 / (steps * steps) as f64);
            }
        }
        assert!((omega as f64 - sum).abs() < sum * 0.01, "{omega} vs {sum}");
    }

    #[test]
    fn solid_angle_area_sampling_is_uniform_and_hits_the_rectangle() {
        // A rectangle 3 m away, seen head on.
        let center = Vec3::new(0.0, 0.0, 3.0);
        let (edge_u, edge_v, normal) = (Vec3::X, Vec3::Y, Vec3::NEG_Z);
        let omega = rectangle_solid_angle(Vec3::ZERO, center, edge_u, edge_v);
        let (_, cos_max) = rectangle_cone(Vec3::ZERO, center, edge_u, edge_v).unwrap();
        let cone = TAU * (1.0 - cos_max);
        let mut rng = Rng::new(3);
        let count = 20_000;
        let mut accepted = 0;
        for _ in 0..count {
            let (u1, u2) = (rng.f32(), rng.f32());
            if let Some((wi, distance, pdf)) =
                sample_rectangle_solid_angle(Vec3::ZERO, center, edge_u, edge_v, normal, u1, u2)
            {
                accepted += 1;
                // Every accepted direction carries the cone's density.
                assert!((pdf - 1.0 / cone).abs() < 1e-3, "{pdf} vs {}", 1.0 / cone);
                // And really hits the rectangle at that distance.
                let x = wi * distance;
                assert!((x.z - 3.0).abs() < 1e-3, "{x:?}");
                assert!(x.x.abs() <= 0.5 + 1e-3 && x.y.abs() <= 0.5 + 1e-3, "{x:?}");
            }
        }
        // The accepted share is the rectangle's solid angle over the cone's.
        let expected = omega / cone;
        let rate = accepted as f32 / count as f32;
        assert!((rate - expected).abs() < 0.02, "{rate} vs {expected}");
        // Behind the emitting side nothing is sampled.
        assert!(
            sample_rectangle_solid_angle(Vec3::new(0.0, 0.0, 6.0), center, edge_u, edge_v, normal, 0.5, 0.5)
                .is_none()
        );
    }

    /// Solid-angle light sampling against the old uniform-area sampling on a
    /// large, close light over a grazing surface: the case the `dist²/cos`
    /// term blows up. Both estimate the same direct-light integral.
    ///
    /// `cargo test --lib solid_angle_sampling_measures -- --ignored --nocapture`
    #[test]
    #[ignore = "measurement: prints the variance of both light-sampling estimators"]
    fn solid_angle_sampling_measures_less_noise_than_area_sampling() {
        // (label, light centre, light normal, surface normal, light size)
        let cases = [
            ("close facing", Vec3::new(0.0, 0.0, 1.2), Vec3::NEG_Z, Vec3::Z, 2.0),
            ("very close large", Vec3::new(0.0, 0.0, 0.3), Vec3::NEG_Z, Vec3::Z, 4.0),
            ("close edge-on", Vec3::new(1.5, 0.0, 0.6), Vec3::NEG_X, Vec3::Z, 2.0),
            ("mid facing", Vec3::new(0.0, 0.0, 3.0), Vec3::NEG_Z, Vec3::Z, 1.0),
            ("mid grazing surface", Vec3::new(0.0, 0.0, 3.0), Vec3::NEG_Z, Vec3::new(0.9, 0.0, 0.436).normalize(), 1.0),
        ];
        let mut ratios = Vec::new();
        for (label, at, light_dir, n, size) in cases {
            let mut scene = Scene::default();
            scene.settings.ground = false;
            scene.world.strength = 0.0;
            scene.lights.push(Light {
                kind: LightKind::Area,
                at,
                dir: light_dir,
                power: 100.0,
                size: (size, size),
                ..Light::default()
            });
            let prepared = prepare_scene(&scene, &[]);
            let light = &prepared.lights[0];
            let (edge_u, edge_v, normal) = match &light.kind {
                PreparedLightKind::Area { edge_u, edge_v, normal } => (*edge_u, *edge_v, *normal),
                _ => unreachable!(),
            };
            let area = edge_u.cross(edge_v).length();
            let emission = light.color * (light.power / (PI * area));
            let material = Material::prepare(
                &Surface { color: [0.7, 0.7, 0.7], roughness: 0.3, ..Surface::default() },
                &[],
            );
            let v = n;
            let p = Vec3::ZERO;
            let mut rng = Rng::new(21);
            let count = 200_000;
            let (mut solid, mut solid2, mut by_area, mut area2) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for _ in 0..count {
                let (u1, u2) = (rng.f32(), rng.f32());
                let s = match sample_rectangle_solid_angle(
                    p, light.at, edge_u, edge_v, normal, u1, u2,
                ) {
                    Some((wi, _, pdf)) => {
                        let cos = n.dot(wi).max(0.0);
                        luma(material.eval(n, v, wi) * emission * cos / pdf) as f64
                    }
                    None => 0.0,
                };
                solid += s;
                solid2 += s * s;
                let (u1, u2) = (rng.f32(), rng.f32());
                let x = light.at + edge_u * (u1 - 0.5) + edge_v * (u2 - 0.5);
                let to = x - p;
                let d2 = to.length_squared();
                let wi = to / d2.sqrt();
                let cos_s = n.dot(wi).max(0.0);
                let cos_l = (-wi).dot(normal).max(0.0);
                let a = if cos_l > 0.0 {
                    let pdf = d2 / (area * cos_l);
                    luma(material.eval(n, v, wi) * emission * cos_s / pdf) as f64
                } else {
                    0.0
                };
                by_area += a;
                area2 += a * a;
            }
            let mean = |s: f64| s / count as f64;
            let var = |s: f64, s2: f64| s2 / count as f64 - (s / count as f64).powi(2);
            let (ms, ma) = (mean(solid), mean(by_area));
            let (vs, va) = (var(solid, solid2), var(by_area, area2));
            println!(
                "{label}: solid mean {ms:.5} var {vs:.6}; area mean {ma:.5} var {va:.6} (variance ratio {:.3})",
                vs / va
            );
            // Both estimate the same integral (within their standard errors).
            let sigma = ((vs + va) / count as f64).sqrt();
            assert!((ms - ma).abs() < 4.0 * sigma, "{label}: {ms} vs {ma} (se {sigma})");
            ratios.push((label, vs / va, sample_by_solid_angle(Vec3::ZERO, at, edge_u, edge_v, normal)));
        }
        // Where the hybrid picks solid angle it must win big; where it keeps
        // area sampling, area must be at least as good (ratio > 1 means the
        // solid-angle estimator has the larger variance).
        for (label, ratio, solid) in &ratios {
            if *solid {
                assert!(*ratio < 0.1, "{label} (solid): {ratio}");
            } else {
                assert!(*ratio > 0.9, "{label} (area): {ratio}");
            }
        }
    }

    #[test]
    fn contribution_aware_selection_favours_the_near_light() {
        let mut scene = Scene::default();
        scene.settings.ground = false;
        scene.world.strength = 0.0;
        for z in [1.0, 10.0] {
            scene.lights.push(Light {
                kind: LightKind::Point,
                at: Vec3::new(0.0, 0.0, z),
                power: 100.0,
                radius: 0.05,
                ..Light::default()
            });
        }
        let prepared = prepare_scene(&scene, &[]);
        let p = Vec3::ZERO;
        let (near, far) = (prepared.light_select(p, 0), prepared.light_select(p, 1));
        assert!(near > 0.9, "the near light dominates: {near}");
        assert!(far < 0.02, "the far light is rare: {far}");
        assert!((near + far - 1.0).abs() < 1e-5, "the two are a distribution");
        // From up near the second light the roles flip: the pick follows the
        // shading point, not the scene.
        let q = Vec3::new(0.0, 0.0, 9.0);
        assert!(prepared.light_select(q, 1) > 0.9);
        assert!(prepared.light_select(q, 0) < 0.02);
    }

    #[test]
    fn a_spot_outside_its_cone_is_never_selected() {
        let mut scene = Scene::default();
        scene.settings.ground = false;
        scene.world.strength = 0.0;
        scene.lights.push(Light {
            kind: LightKind::Spot,
            at: Vec3::new(0.0, 0.0, 2.0),
            dir: Vec3::NEG_Z,
            power: 100.0,
            angle: 30.0,
            blend: 0.2,
            ..Light::default()
        });
        let prepared = prepare_scene(&scene, &[]);
        // Under the light the cone holds the point; off to the side it does not.
        assert!((prepared.light_select(Vec3::ZERO, 0) - 1.0).abs() < 1e-5);
        assert_eq!(prepared.light_select(Vec3::new(3.0, 0.0, 0.0), 0), 0.0);
    }

    /// Contribution-aware selection against plain power selection on a near
    /// and a far light: the variance proxy `Σ E[g_i²] / s_i` of the NEE
    /// estimator, with each light's second moment sampled on its own.
    ///
    /// `cargo test --lib contribution_aware_selection_measures -- --ignored --nocapture`
    #[test]
    #[ignore = "measurement: samples each light's second moment to compare the selection schemes"]
    fn contribution_aware_selection_measures_less_noise_than_power_selection() {
        let mut scene = Scene::default();
        scene.settings.ground = false;
        scene.world.strength = 0.0;
        for z in [1.0, 10.0] {
            scene.lights.push(Light {
                kind: LightKind::Point,
                at: Vec3::new(0.0, 0.0, z),
                power: 100.0,
                radius: 0.05,
                ..Light::default()
            });
        }
        let p = Vec3::ZERO;
        let (n, v) = (Vec3::Z, Vec3::Z);
        let material = Material::prepare(&Surface::default(), &[]);
        let count = 100_000;
        let mut second = [0.0f64; 2];
        for (i, moment) in second.iter_mut().enumerate() {
            let mut one = scene.clone();
            one.lights = vec![scene.lights[i].clone()];
            let prepared = prepare_scene(&one, &[]);
            let mut rng = Rng::new(i as u64 + 1);
            for _ in 0..count {
                let g = luma(prepared.direct(p, n, v, &material, 1e-4, &mut rng)) as f64;
                *moment += g * g;
            }
            *moment /= count as f64;
        }
        let prepared = prepare_scene(&scene, &[]);
        let aware = [prepared.light_select(p, 0), prepared.light_select(p, 1)];
        let power = [
            prepared.lights[0].weight / (prepared.lights[0].weight + prepared.lights[1].weight),
            prepared.lights[1].weight / (prepared.lights[0].weight + prepared.lights[1].weight),
        ];
        let proxy = |s: [f32; 2]| second[0] / s[0] as f64 + second[1] / s[1] as f64;
        println!(
            "second moments {second:?}; aware {aware:?} proxy {:.5}; power {power:?} proxy {:.5}",
            proxy(aware),
            proxy(power)
        );
        assert!(proxy(aware) < proxy(power));
    }

    #[test]
    fn view_presets_aim_the_auto_camera() {
        let (lo, hi) = (Vec3::splat(-1.0), Vec3::splat(1.0));
        let camera = |view| prepare_camera(&Camera::default(), lo, hi, 1.5, view);
        // iso is the default three-quarter view.
        assert!(camera(0).fwd.dot(Vec3::new(-1.0, 1.35, -0.95).normalize()) > 0.99);
        // front looks along +Y (from -Y), back the other way, left along +X,
        // right along -X, top down.
        assert!(camera(1).pos.y < -1.0 && camera(1).fwd.dot(Vec3::Y) > 0.99);
        assert!(camera(2).pos.y > 1.0 && camera(2).fwd.dot(-Vec3::Y) > 0.99);
        assert!(camera(3).pos.x < -1.0 && camera(3).fwd.dot(Vec3::X) > 0.99);
        assert!(camera(4).pos.x > 1.0 && camera(4).fwd.dot(-Vec3::X) > 0.99);
        assert!(camera(5).pos.z > 1.0 && camera(5).fwd.z < -0.99);
        // A camera() call wins over the preset.
        let set = Camera { eye: Vec3::X, look: Vec3::ZERO, set: true, ..Camera::default() };
        assert_eq!(prepare_camera(&set, lo, hi, 1.5, 3).pos, Vec3::X);
    }

    #[test]
    fn the_studio_rig_lights_an_unlit_scene() {
        let cube = geom::box_mesh(1.0, 1.0, 1.0, None);
        let meshes = [MeshSource { geometry: &cube, surface: Surface::default() }];
        // Nothing lights it: the automatic rig (three area lights) does, and
        // the default sky dims to let it shape the part.
        let mut scene = Scene::default();
        let prepared = prepare_scene(&scene, &meshes);
        assert_eq!(prepared.lights.len(), 3);
        assert!((prepared.sky.strength - 0.3).abs() < 1e-6);
        // studio=true adds it even when a light is already there.
        scene.lights.push(Light::default());
        scene.settings.studio = true;
        let prepared = prepare_scene(&scene, &meshes);
        assert_eq!(prepared.lights.len(), 4);
        assert!((prepared.sky.strength - 0.3).abs() < 1e-6);
        // A world() call stops the automatic rig and the dimming.
        scene.settings.studio = false;
        scene.world.set = true;
        let prepared = prepare_scene(&scene, &meshes);
        assert_eq!(prepared.lights.len(), 1);
        assert!((prepared.sky.strength - 1.0).abs() < 1e-6);
        // The rig really lights a render.
        let mut scene = Scene::default();
        scene.settings.width = 16;
        scene.settings.height = 12;
        scene.settings.spp = 2;
        let image = render_scene(&scene, &meshes);
        let (_, max, _) = image.luma_stats();
        assert!(max > 0.01, "the studio rig renders a lit part: {max}");
    }

    #[test]
    fn rounded_edges_soften_the_shading_normal() {
        let cube = geom::box_mesh(1.0, 1.0, 1.0, None);
        let surface = Surface { round: 0.15, ..Surface::default() };
        let meshes = [MeshSource { geometry: &cube, surface }];
        let mut scene = Scene::default();
        scene.settings.width = 32;
        scene.settings.height = 24;
        scene.settings.spp = 4;
        scene.settings.denoise = true; // capture the normals
        let image = render_scene(&scene, &meshes);
        let aovs = image.aovs.as_ref().expect("normals were captured");
        // Rounding blends two face normals near an edge: some normal has two
        // significant components. Without it every normal is axis aligned.
        let blended = |normal: Vec3| {
            let a = normal.abs();
            a.max_element() > 0.0 && a.min_element() > 0.15
        };
        assert!(aovs.normal.iter().any(|n| blended(*n)), "no rounded normal");

        let mut sharp = scene.clone();
        sharp.settings.denoise = false;
        let sharp = render_scene(&sharp, &[MeshSource { geometry: &cube, surface: Surface::default() }]);
        let mut soft = scene.clone();
        soft.settings.denoise = false;
        let soft = render_scene(&soft, &meshes);
        assert!(
            sharp.pixels.iter().zip(&soft.pixels).any(|(a, b)| (*a - *b).abs().max_element() > 1e-3),
            "rounding should change the image"
        );
    }

    #[test]
    fn round_edges_are_recorded_only_for_rounded_materials() {
        let cube = geom::box_mesh(1.0, 1.0, 1.0, None);
        let mut scene = Scene::default();
        scene.settings.ground = false;
        let prepared = prepare_scene(
            &scene,
            &[MeshSource { geometry: &cube, surface: Surface { round: 0.1, ..Surface::default() } }],
        );
        // 12 triangles x 3 corners, every edge shared on a closed cube.
        assert_eq!(prepared.edge_normals.len(), 12 * 3);
        assert!(prepared.edge_normals.iter().all(|n| n.length_squared() > 0.0));
        assert!(prepared.bvh.triangles().iter().all(|t| t.edge != u32::MAX));
        // No rounding: no records at all.
        let prepared = prepare_scene(
            &scene,
            &[MeshSource { geometry: &cube, surface: Surface::default() }],
        );
        assert!(prepared.edge_normals.is_empty());
        assert!(prepared.bvh.triangles().iter().all(|t| t.edge == u32::MAX));
        // render(round=) is the default for a material without its own.
        scene.settings.round = 0.2;
        let prepared = prepare_scene(&scene, &[MeshSource { geometry: &cube, surface: Surface::default() }]);
        assert_eq!(prepared.materials[0].round, 0.2);
        let prepared = prepare_scene(
            &scene,
            &[MeshSource { geometry: &cube, surface: Surface { round: 0.05, ..Surface::default() } }],
        );
        assert_eq!(prepared.materials[0].round, 0.05, "the material's own radius wins");
    }

    /// The automatic studio rig: 64 spp against a 512-spp reference, so the
    /// three-light default is shown to converge (and the sky dim is measured
    /// in the same image).
    ///
    /// `cargo test --lib studio_rig_measurement -- --ignored --nocapture`
    #[test]
    #[ignore = "measurement: renders a 512-spp reference; run with --ignored --nocapture"]
    fn studio_rig_measurement() {
        let mut scene = Scene::default();
        scene.settings.width = 128;
        scene.settings.height = 96;
        scene.settings.spp = 64;
        scene.settings.bounces = 4;
        scene.settings.denoise = false;
        // Nothing lights it: the automatic rig does.
        let sphere = geom::sphere_mesh_rings(0.5, 32, 24);
        let plane = geom::box_mesh(6.0, 6.0, 0.05, Some(-0.05));
        let meshes = [
            MeshSource {
                geometry: &sphere,
                surface: Surface { color: [0.9, 0.2, 0.2], roughness: 0.4, ..Surface::default() },
            },
            MeshSource {
                geometry: &plane,
                surface: Surface { color: [0.7, 0.7, 0.72], roughness: 0.8, ..Surface::default() },
            },
        ];
        let (width, height) = (scene.settings.width, scene.settings.height);
        let mut reference_scene = scene.clone();
        reference_scene.settings.spp = 512;
        reference_scene.settings.seed = 999;
        let reference = displayed(&render_scene(&reference_scene, &meshes), 0.0, Tonemap::Aces);
        let test = displayed(&render_scene(&scene, &meshes), 0.0, Tonemap::Aces);
        let (db, rms) = (psnr(&test, &reference), flat_rms(&test, &reference, width, height));
        println!("studio rig 64 spp: {db:.2} dB, flat RMS {rms:.4}");
        assert!(db > 20.0, "the studio rig should converge, got {db:.2} dB");
    }

    #[test]
    fn a_partial_qmc_block_is_dropped() {
        // 96 spp is 64 + half a block, which measures worse than 64; the
        // guard renders exactly the 64-spp image (and warns).
        let mut scene = simple_scene();
        scene.settings.width = 16;
        scene.settings.height = 12;
        let sphere = geom::sphere_mesh_rings(0.5, 12, 8);
        let mesh = [MeshSource { geometry: &sphere, surface: Surface::default() }];
        scene.settings.spp = 64;
        let whole = render_scene(&scene, &mesh);
        scene.settings.spp = 96;
        let partial = render_scene(&scene, &mesh);
        assert_eq!(whole.pixels, partial.pixels);
    }

    #[test]
    fn an_empty_scene_renders_the_sky() {
        let mut scene = Scene::default();
        scene.settings.width = 8;
        scene.settings.height = 8;
        scene.settings.spp = 1;
        scene.settings.ground = false;
        let image = render_scene(&scene, &[]);
        assert_eq!(image.pixels.len(), 64);
        // The sky gradient: the top row is bluer (or at least not black) and
        // differs from the bottom row.
        let top = image.pixels[0];
        let bottom = image.pixels[8 * 7];
        assert!(top.length() > 0.0);
        assert_ne!(top, bottom);
    }

    /// Glass is energy conserving: in a uniform furnace every path ends in
    /// the environment with weight one, because the radiance compression
    /// entering the glass (1/ior^2) is undone leaving it (ior^2). A sign error
    /// or a missing factor shows up as a dark or bright sphere.
    #[test]
    fn glass_conserves_energy_in_a_uniform_furnace() {
        let mut scene = Scene::default();
        scene.settings.width = 16;
        scene.settings.height = 12;
        scene.settings.spp = 192;
        scene.settings.bounces = 24;
        scene.settings.ground = false;
        scene.settings.clamp = 0.0;
        scene.world.top = [1.0; 3];
        scene.world.horizon = [1.0; 3];
        scene.world.bottom = [1.0; 3];
        scene.world.strength = 1.0;
        // Zero power keeps the default sun out.
        scene.lights.push(Light { kind: LightKind::Point, power: 0.0, ..Light::default() });
        let sphere = geom::sphere_mesh_rings(0.5, 24, 16);
        for (label, ior, tolerance) in [("glass", 1.5f32, 0.02f32), ("index matched", 1.0, 1e-4)] {
            let mesh = [MeshSource {
                geometry: &sphere,
                surface: Surface { transmission: 1.0, ior, ..Surface::default() },
            }];
            let image = render_scene(&scene, &mesh);
            let mean = image.pixels.iter().map(|p| luminance(*p)).sum::<f32>()
                / image.pixels.len() as f32;
            assert!((mean - 1.0).abs() < tolerance, "{label}: furnace mean {mean}");
        }
        // The coat and the subsurface walk are energy-conserving layers too:
        // the coat takes its Fresnel share and gives it back, the walk's
        // albedo inversion returns the material's albedo.
        for (label, surface, tolerance) in [
            (
                "coat",
                Surface { color: [1.0; 3], clearcoat: 1.0, clearcoat_roughness: 0.2, ..Surface::default() },
                0.05f32,
            ),
            (
                "subsurface",
                Surface { color: [1.0; 3], roughness: 1.0, subsurface: 1.0, sss_radius: [0.2; 3], ..Surface::default() },
                // About 9% short: the walk's Fresnel entry and the specular
                // half of the mixture, as Bob's approximate model has it.
                0.1,
            ),
        ] {
            let mesh = [MeshSource { geometry: &sphere, surface }];
            let image = render_scene(&scene, &mesh);
            let mean = image.pixels.iter().map(|p| luminance(*p)).sum::<f32>()
                / image.pixels.len() as f32;
            assert!((mean - 1.0).abs() < tolerance, "{label}: furnace mean {mean}");
        }
    }

    /// Bloom spreads a bright pixel into its neighbours (and adds energy),
    /// stays off at zero, and the lens vignette darkens the corners while
    /// leaving the centre alone.
    #[test]
    fn bloom_spreads_highlights_and_the_lens_vignettes() {
        let (width, height) = (32, 24);
        let mut pixels = vec![Vec3::ZERO; width * height];
        pixels[12 * width + 16] = Vec3::splat(20.0);
        let original = pixels.clone();

        // Zero strength is the identity.
        apply_bloom(&mut pixels, width, height, 0.0);
        assert_eq!(pixels, original);

        apply_bloom(&mut pixels, width, height, 0.5);
        // The centre keeps most of its value and neighbours pick up a halo.
        assert!(pixels[12 * width + 16].x > 15.0);
        assert!(pixels[12 * width + 15].x > 0.01);
        assert!(pixels[12 * width + 16 - 3].x > 0.0);
        // The kernel is finite: a far pixel stays dark.
        assert_eq!(pixels[0], Vec3::ZERO);
        // Bloom adds energy (it is an artistic glow, not a redistribution).
        let total = |p: &[Vec3]| p.iter().map(|c| c.x as f64).sum::<f64>();
        assert!(total(&pixels) > total(&original));

        // The lens: corners darkened, centre untouched.
        let flat = vec![Vec3::splat(1.0); width * height];
        let mut lensed = flat.clone();
        apply_lens(&mut lensed, width, height, 0.5);
        let centre = lensed[12 * width + 16];
        assert!((centre - Vec3::ONE).length() < 1e-5, "{centre:?}");
        let corner = lensed[0];
        assert!(corner.max_element() < 0.9, "{corner:?}");
        // The chromatic split: on a horizontal ramp, red is sampled further
        // out than blue, so left of centre red < blue.
        let ramp: Vec<Vec3> = (0..width * height)
            .map(|i| Vec3::splat((i % width) as f32))
            .collect();
        let mut lensed = ramp;
        apply_lens(&mut lensed, width, height, 0.5);
        let left = lensed[12 * width + 8];
        assert!(left.x < left.z, "{left:?}");
    }

    /// Depth of field: a thin bar at distance 3 is sharp when the focal plane
    /// is on it and spread (dimmer, wider) when the focus is much closer.
    #[test]
    fn depth_of_field_blurs_out_of_focus_geometry() {
        let mut scene = Scene::default();
        scene.settings.width = 64;
        scene.settings.height = 48;
        scene.settings.spp = 128;
        scene.settings.bounces = 1;
        scene.settings.ground = false;
        scene.world.strength = 0.0;
        // As world(strength=0) would: no automatic studio rig, so light the
        // bar explicitly (the test is about the lens, not the default rig).
        scene.world.set = true;
        scene.lights.push(Light {
            kind: LightKind::Point,
            at: Vec3::new(2.0, -2.0, 3.0),
            power: 30.0,
            ..Light::default()
        });
        scene.camera = Camera {
            eye: Vec3::new(0.0, -3.0, 0.0),
            look: Vec3::ZERO,
            fov: 40.0,
            set: true,
            ..Camera::default()
        };
        let bar = geom::box_mesh(0.1, 0.1, 1.0, Some(-0.5));
        let mesh = [MeshSource {
            geometry: &bar,
            surface: Surface { color: [1.0, 1.0, 1.0], roughness: 0.9, ..Surface::default() },
        }];
        let mut measure = |aperture: f32, focus: f32| {
            scene.camera.aperture = aperture;
            scene.camera.focus = focus;
            let image = render_scene(&scene, &mesh);
            let max = image.pixels.iter().map(|p| luminance(*p)).fold(0.0f32, f32::max);
            let lit = image.pixels.iter().filter(|p| luminance(**p) > 1e-4).count();
            (max, lit)
        };
        // A pinhole is the aperture-0 reference.
        let (pinhole_max, _pinhole_lit) = measure(0.0, 0.0);
        let (sharp_max, sharp_lit) = measure(0.08, 3.0);
        let (blurred_max, blurred_lit) = measure(0.08, 1.0);
        // Focus on the bar: all lens rays meet on the focal plane, so the
        // image is the pinhole image (the bar's 0.1 m depth is the only blur).
        assert!(
            (sharp_max - pinhole_max).abs() < 1e-3,
            "focused peak {sharp_max} vs pinhole {pinhole_max}"
        );

        // Focus far in front of it: the same energy over more, dimmer pixels.
        assert!(blurred_max < 0.7 * sharp_max, "{blurred_max} vs {sharp_max}");
        assert!(blurred_lit > sharp_lit, "{blurred_lit} vs {sharp_lit}");
    }

    /// The HDRI table is a pdf and the sampler matches it: the pdf integrates
    /// to one over the sphere, and `E[L/p]` over samples is the map's
    /// irradiance-like power (a table and sampler that disagreed would move it).
    #[test]
    fn env_distribution_is_a_pdf_and_the_sampler_matches_it() {
        let (width, height) = (16, 8);
        let mut pixels = vec![Vec3::new(0.1, 0.2, 0.3); width * height];
        for row in 0..height / 2 {
            for col in 0..width {
                pixels[row * width + col] = Vec3::new(4.0, 2.0, 1.0);
            }
        }
        pixels[3 * width + 5] = Vec3::splat(50.0);
        let map = hdr::EnvMap { width, height, pixels };
        let dist = EnvDistribution::build(&map);
        assert!(dist.total > 0.0);

        // Quadrature over directions: the pdf must integrate to one, and the
        // map's radiance to its own integral.
        let (theta_steps, phi_steps) = (128, 128);
        let (mut pdf_integral, mut radiance_integral) = (0.0f64, 0.0f64);
        for i in 0..theta_steps {
            let theta = (i as f32 + 0.5) / theta_steps as f32 * PI;
            let (sin, cos) = theta.sin_cos();
            for j in 0..phi_steps {
                let phi = (j as f32 + 0.5) / phi_steps as f32 * TAU;
                let dir = Vec3::new(sin * phi.cos(), sin * phi.sin(), cos);
                let dw = (sin * PI / theta_steps as f32 * TAU / phi_steps as f32) as f64;
                pdf_integral += dist.pdf(dir) as f64 * dw;
                radiance_integral += luminance(map.sample(dir)) as f64 * dw;
            }
        }
        assert!((pdf_integral - 1.0).abs() < 0.02, "pdf integrates to {pdf_integral}");
        assert!(
            (radiance_integral - dist.radiance_integral as f64).abs() < 0.02 * radiance_integral,
            "table {} vs quadrature {radiance_integral}",
            dist.radiance_integral
        );

        let mut rng = Rng::new(7);
        let count = 100_000;
        let mut sum = 0.0f64;
        for _ in 0..count {
            let (dir, pdf) = dist.sample(rng.f32(), rng.f32());
            assert!(pdf > 0.0);
            sum += (luminance(map.sample(dir)) / pdf) as f64;
        }
        let mean = sum / count as f64;
        assert!(
            (mean - radiance_integral).abs() < 0.03 * radiance_integral,
            "{mean} vs {radiance_integral}"
        );
    }

    /// An HDRI world replaces the gradient: a flat red map renders red
    /// everywhere, through the file loader.
    #[test]
    fn an_hdri_world_replaces_the_gradient_sky() {
        let path = std::env::temp_dir().join(format!("bobe-rs-env-test-{}.hdr", std::process::id()));
        let mut file = Vec::new();
        file.extend_from_slice(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 2\n");
        for _ in 0..4 {
            file.extend_from_slice(&[128, 0, 0, 128]);
        }
        std::fs::write(&path, &file).unwrap();
        let mut scene = Scene::default();
        scene.settings.width = 8;
        scene.settings.height = 8;
        scene.settings.spp = 1;
        scene.settings.ground = false;
        scene.world.hdri = Some(path.to_string_lossy().into_owned());
        // As world(hdri=...) would: no automatic studio rig or sky dimming.
        scene.world.set = true;
        let image = render_scene(&scene, &[]);
        std::fs::remove_file(&path).ok();
        for pixel in &image.pixels {
            assert!((pixel.x - 0.5).abs() < 1e-5 && pixel.y == 0.0 && pixel.z == 0.0, "{pixel:?}");
        }
    }

    #[test]
    fn auto_camera_frames_the_parts() {
        let camera = prepare_camera(&Camera::default(), Vec3::splat(-1.0), Vec3::splat(1.0), 0.5, 0);
        assert!(camera.pos.length() > 1.0);
        assert!(camera.fwd.dot((Vec3::ZERO - camera.pos).normalize()) > 0.99);
        // A portrait frame fits the width: the same parts get further away
        // than in a landscape one, so everything still fits horizontally.
        let landscape = prepare_camera(&Camera::default(), Vec3::splat(-1.0), Vec3::splat(1.0), 2.0, 0);
        assert!(camera.pos.length() > landscape.pos.length());
    }

    #[test]
    fn png_has_the_right_header_and_size() {
        let mut scene = Scene::default();
        scene.settings.width = 7;
        scene.settings.height = 5;
        scene.settings.spp = 1;
        scene.settings.ground = false;
        let image = render_scene(&scene, &[]);
        let path = std::env::temp_dir().join(format!("bobe-rs-png-test-{}.png", std::process::id()));
        image.save_png(&path, 0.0, Tonemap::Aces).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(&bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
        let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
        assert_eq!((width, height), (7, 5));
    }

    // ---------------------------------------------------------- measurement

    /// The pre-QMC sampler: one iid PCG32 stream per (pixel, sample), with
    /// the stratified pixel jitter. Only the measurement test below uses it.
    impl Prepared {
        fn pixel_pcg(&self, x: usize, y: usize) -> Vec3 {
            let spp = self.spp;
            let cells = (spp as f64).sqrt().ceil().max(1.0) as usize;
            let mut sum = Vec3::ZERO;
            for sample in 0..spp {
                let mut rng = Rng::new(mix_seed(self.seed, x as u64, y as u64, sample as u64));
                let (jx, jy) = sampling::stratified_cells(sample, cells, &mut rng);
                let px = ((x as f32 + jx) / self.width as f32) * 2.0 - 1.0;
                let py = 1.0 - ((y as f32 + jy) / self.height as f32) * 2.0;
                let ray = self.camera.ray(px, py, 0.0, 0.0);
                let mut aov = AovSample::default();
                let (radiance, _) = self.trace(ray, &mut rng, &mut aov);
                sum += radiance;
            }
            sum / spp as f32
        }

        fn render_pcg(&self) -> Image {
            let mut pixels = Vec::with_capacity(self.width * self.height);
            for y in 0..self.height {
                for x in 0..self.width {
                    pixels.push(self.pixel_pcg(x, y));
                }
            }
            Image { width: self.width, height: self.height, pixels, alpha: None, aovs: None }
        }
    }

    /// A scene with both a soft area light and a sun: the research folder's
    /// hard case for a sampler.
    fn measurement_scene() -> Scene {
        let mut scene = simple_scene();
        scene.settings.width = 128;
        scene.settings.height = 96;
        scene.settings.spp = 64;
        scene.settings.seed = 1;
        scene.settings.bounces = 4;
        scene.world.sun_strength = 2.0;
        scene
    }

    /// The displayed image as floats in `[0, 1]`: exposure, tone curve, sRGB.
    fn displayed(image: &Image, exposure: f32, tonemap: Tonemap) -> Vec<Vec3> {
        let gain = 2f32.powf(exposure);
        image
            .pixels
            .iter()
            .map(|&pixel| {
                let c = pixel * gain;
                let c = match tonemap {
                    Tonemap::Aces => Vec3::new(aces(c.x), aces(c.y), aces(c.z)),
                    Tonemap::None => c,
                };
                Vec3::from_array(sampling::linear_to_srgb(c))
            })
            .collect()
    }

    fn psnr(a: &[Vec3], b: &[Vec3]) -> f32 {
        let mse = a
            .iter()
            .zip(b)
            .map(|(x, y)| (*x - *y).length_squared() as f64)
            .sum::<f64>()
            / (a.len() * 3) as f64;
        10.0 * (1.0 / mse).log10() as f32
    }

    fn luma(c: Vec3) -> f32 {
        0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
    }

    /// RMS luma residual over pixels where the reference is flat (3x3 luma
    /// std below 0.02): the grain left in smooth regions.
    fn flat_rms(test: &[Vec3], reference: &[Vec3], width: usize, height: usize) -> f32 {
        flat_rms_masked(test, reference, width, height, None)
    }

    /// `flat_rms`, optionally restricted to a pixel mask (e.g. the metal balls).
    fn flat_rms_masked(
        test: &[Vec3],
        reference: &[Vec3],
        width: usize,
        height: usize,
        mask: Option<&[bool]>,
    ) -> f32 {
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for y in 1..height - 1 {
            for x in 1..width - 1 {
                let i = y * width + x;
                if mask.is_some_and(|mask| !mask[i]) {
                    continue;
                }
                let mut mean = 0.0f32;
                let mut values = [0.0f32; 9];
                for (k, (dx, dy)) in [
                    (-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1),
                ]
                .iter()
                .enumerate()
                {
                    let i = (y as isize + dy) as usize * width + (x as isize + dx) as usize;
                    values[k] = luma(reference[i]);
                    mean += values[k] / 9.0;
                }
                let std = (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 9.0).sqrt();
                if std < 0.02 {
                    let d = luma(test[i]) - luma(reference[i]);
                    sum += (d * d) as f64;
                    count += 1;
                }
            }
        }
        if count == 0 { 0.0 } else { (sum / count as f64).sqrt() as f32 }
    }

    /// Before/after the QMC sampler, against a high-spp reference.
    ///
    /// Run in release (a debug reference would take minutes):
    /// `cargo test --release --lib qmc_measurement -- --ignored --nocapture`
    #[test]
    #[ignore = "measurement: renders a 1024-spp reference; run in release with --ignored --nocapture"]
    fn qmc_measurement() {
        let scene = measurement_scene();
        let sphere = geom::sphere_mesh_rings(0.5, 32, 24);
        let plane = geom::box_mesh(6.0, 6.0, 0.05, Some(-0.05));
        let meshes = [
            MeshSource {
                geometry: &sphere,
                surface: Surface { color: [0.9, 0.2, 0.2], roughness: 0.4, ..Surface::default() },
            },
            MeshSource {
                geometry: &plane,
                surface: Surface { color: [0.7, 0.7, 0.72], roughness: 0.8, ..Surface::default() },
            },
        ];
        let (width, height) = (scene.settings.width, scene.settings.height);

        // Reference: the same renderer at 1024 spp with another seed.
        let mut reference_scene = scene.clone();
        reference_scene.settings.spp = 1024;
        reference_scene.settings.seed = 999;
        let reference = render_scene(&reference_scene, &meshes);
        let reference = displayed(&reference, 0.0, Tonemap::Aces);

        // Both samplers at 64 spp on one thread, so the timings compare.
        let mut single = scene.clone();
        single.settings.threads = 1;
        let prepared = prepare_scene(&single, &meshes);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();

        let started = std::time::Instant::now();
        let qmc = pool.install(|| prepared.render());
        let qmc_time = started.elapsed();

        let started = std::time::Instant::now();
        let pcg = prepared.render_pcg();
        let pcg_time = started.elapsed();

        let qmc = displayed(&qmc, 0.0, Tonemap::Aces);
        let pcg = displayed(&pcg, 0.0, Tonemap::Aces);
        let (qmc_psnr, pcg_psnr) = (psnr(&qmc, &reference), psnr(&pcg, &reference));
        println!("QMC 64 spp: {qmc_psnr:.2} dB, flat RMS {:.4}, {qmc_time:?}", flat_rms(&qmc, &reference, width, height));
        println!("PCG 64 spp: {pcg_psnr:.2} dB, flat RMS {:.4}, {pcg_time:?}", flat_rms(&pcg, &reference, width, height));
        assert!(
            qmc_psnr > pcg_psnr,
            "QMC {qmc_psnr:.2} dB should beat the iid sampler's {pcg_psnr:.2} dB"
        );
    }

    /// Denoise on/off, against the same high-spp reference, with the CPU and
    /// CUDA timings.
    ///
    /// `cargo test --release --lib denoise_measurement -- --ignored --nocapture`
    #[test]
    #[ignore = "measurement: renders a 1024-spp reference and denoises; run in release with --ignored --nocapture"]
    fn denoise_measurement() {
        let mut scene = measurement_scene();
        scene.settings.denoise = true;
        let sphere = geom::sphere_mesh_rings(0.5, 32, 24);
        let plane = geom::box_mesh(6.0, 6.0, 0.05, Some(-0.05));
        let meshes = [
            MeshSource {
                geometry: &sphere,
                surface: Surface { color: [0.9, 0.2, 0.2], roughness: 0.4, ..Surface::default() },
            },
            MeshSource {
                geometry: &plane,
                surface: Surface { color: [0.7, 0.7, 0.72], roughness: 0.8, ..Surface::default() },
            },
        ];
        let (width, height) = (scene.settings.width, scene.settings.height);

        let mut reference_scene = scene.clone();
        reference_scene.settings.spp = 1024;
        reference_scene.settings.seed = 999;
        reference_scene.settings.denoise = false;
        let reference = displayed(&render_scene(&reference_scene, &meshes), 0.0, Tonemap::Aces);

        let raw = render_scene(&scene, &meshes);
        assert!(raw.aovs.is_some(), "the guides were captured");
        let raw_display = displayed(&raw, 0.0, Tonemap::Aces);
        println!(
            "raw 64 spp: {:.2} dB, flat RMS {:.4}",
            psnr(&raw_display, &reference),
            flat_rms(&raw_display, &reference, width, height)
        );

        for (kind, label) in
            [(denoise::DenoiseDevice::Cpu, "CPU"), (denoise::DenoiseDevice::Cuda, "CUDA")]
        {
            let mut image = raw.clone();
            let started = std::time::Instant::now();
            match denoise::denoise_on(&mut image, oidn::Quality::High, kind) {
                Ok(()) => {
                    let elapsed = started.elapsed();
                    let denoised = displayed(&image, 0.0, Tonemap::Aces);
                    println!(
                        "denoised {label}: {:.2} dB, flat RMS {:.4}, {elapsed:?} (cold)",
                        psnr(&denoised, &reference),
                        flat_rms(&denoised, &reference, width, height)
                    );
                }
                Err(error) => println!("denoised {label}: unavailable ({error})"),
            }
        }

        // Timing at the default frame size (720x1280), on the 64-spp image
        // nearest-neighbour enlarged - the filter's cost depends on pixels,
        // not on where they came from. The first call per device pays the
        // driver context and filter setup, so the second is the one quoted.
        let (big_w, big_h) = (720, 1280);
        let scale = |pixels: &[Vec3], w: usize, h: usize| -> Vec<Vec3> {
            let mut out = Vec::with_capacity(big_w * big_h);
            for y in 0..big_h {
                for x in 0..big_w {
                    out.push(pixels[(y * h / big_h) * w + (x * w / big_w)]);
                }
            }
            out
        };
        let big = Image {
            width: big_w,
            height: big_h,
            pixels: scale(&raw.pixels, width, height),
            alpha: None,
            aovs: raw.aovs.as_ref().map(|aovs| DenoiseAovs {
                albedo: scale(&aovs.albedo, width, height),
                normal: scale(&aovs.normal, width, height),
            }),
        };
        for (kind, label) in
            [(denoise::DenoiseDevice::Cpu, "CPU"), (denoise::DenoiseDevice::Cuda, "CUDA")]
        {
            let mut image = big.clone();
            if denoise::denoise_on(&mut image, oidn::Quality::High, kind).is_err() {
                println!("{label} timing: unavailable");
                continue;
            }
            let started = std::time::Instant::now();
            denoise::denoise_on(&mut image, oidn::Quality::High, kind).expect("warm denoise");
            println!("{label} at 720x1280 (warm): {:?}", started.elapsed());
        }
    }

    /// A physical-sky measurement: the haze model at 64 spp against a
    /// 1024-spp reference, so the scattering sky is shown to converge.
    ///
    /// `cargo test --release --lib physical_sky_measurement -- --ignored --nocapture`
    #[test]
    #[ignore = "measurement: renders a 1024-spp reference; run in release with --ignored --nocapture"]
    fn physical_sky_measurement() {
        // The same scene with the gradient and the physical sky, each at
        // 64 spp against its own 512-spp reference: the physical model must
        // not add noise of its own.
        for physical in [0.0f32, 3.0] {
            let mut scene = measurement_scene();
            scene.settings.denoise = false;
            scene.world.physical = physical;
            scene.world.sun_dir = Vec3::new(0.4, -0.5, 0.35).normalize();
            scene.world.sun_strength = 3.0;
            let sphere = geom::sphere_mesh_rings(0.5, 32, 24);
            let plane = geom::box_mesh(6.0, 6.0, 0.05, Some(-0.05));
            let meshes = [
                MeshSource {
                    geometry: &sphere,
                    surface: Surface { color: [0.9, 0.2, 0.2], roughness: 0.4, ..Surface::default() },
                },
                MeshSource {
                    geometry: &plane,
                    surface: Surface { color: [0.7, 0.7, 0.72], roughness: 0.8, ..Surface::default() },
                },
            ];
            let (width, height) = (scene.settings.width, scene.settings.height);
            let mut reference_scene = scene.clone();
            reference_scene.settings.spp = 512;
            reference_scene.settings.seed = 999;
            let reference = displayed(&render_scene(&reference_scene, &meshes), 0.0, Tonemap::Aces);
            let test = displayed(&render_scene(&scene, &meshes), 0.0, Tonemap::Aces);
            let (db, rms) = (psnr(&test, &reference), flat_rms(&test, &reference, width, height));
            println!("sky physical={physical}: 64 spp {db:.2} dB, flat RMS {rms:.4}");
            assert!(db > 22.0, "the sky should converge, got {db:.2} dB");
        }
    }

    // ------------------------------------------------- sampling / MIS proof

    /// A point under one area light: both MIS strategies together must
    /// estimate the brute-force direct-lighting integral, and each alone
    /// only its share of it. Catches a missing weight, a double count or a
    /// pdf that does not match the sampler.
    #[test]
    fn mis_strategies_agree_with_a_brute_force_direct_light() {
        let mut scene = Scene::default();
        scene.settings.ground = false;
        // A black sky: only the area light is under test.
        scene.world.strength = 0.0;
        scene.lights.push(Light {
            kind: LightKind::Area,
            at: Vec3::new(0.0, 0.0, 2.0),
            dir: Vec3::new(0.0, 0.0, -1.0),
            power: 100.0,
            size: (1.0, 1.0),
            ..Light::default()
        });
        let prepared = prepare_scene(&scene, &[]);
        let p = Vec3::ZERO;
        let n = Vec3::Z;
        let light = &prepared.lights[0];
        let (edge_u, edge_v, normal) = match &light.kind {
            PreparedLightKind::Area { edge_u, edge_v, normal } => (*edge_u, *edge_v, *normal),
            _ => unreachable!(),
        };
        let area = edge_u.cross(edge_v).length();
        let emission = light.color * (light.power / (PI * area));
        // The density the light strategy has: the hybrid's choice, as direct().
        let solid = sample_by_solid_angle(p, light.at, edge_u, edge_v, normal);
        let cone_pdf = {
            let (_, cos_max) = rectangle_cone(p, light.at, edge_u, edge_v).unwrap();
            1.0 / (TAU * (1.0 - cos_max))
        };

        for (label, surface, v) in [
            (
                "rough dielectric",
                Surface { color: [0.6, 0.5, 0.4], roughness: 0.35, ..Surface::default() },
                Vec3::Z,
            ),
            (
                "smooth metal",
                Surface {
                    color: [0.9, 0.8, 0.5],
                    metallic: 1.0,
                    roughness: 0.1,
                    ..Surface::default()
                },
                Vec3::Z,
            ),
            (
                "grazing dielectric",
                Surface { color: [0.7, 0.7, 0.7], roughness: 0.25, ..Surface::default() },
                Vec3::new(0.9, 0.0, 0.436).normalize(),
            ),
            (
                "rough metal",
                Surface {
                    color: [0.6, 0.6, 0.6],
                    metallic: 1.0,
                    roughness: 0.5,
                    ..Surface::default()
                },
                Vec3::new(0.5, 0.5, 0.707).normalize(),
            ),
        ] {
            let material = Material::prepare(&surface, &[]);
            // Brute force: quadrature over the rectangle, Le cos_l / d^2 dA,
            // split by each strategy's MIS weight at the same direction.
            let steps = 160;
            let (mut truth, mut truth_nee, mut truth_bsdf) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..steps {
                for j in 0..steps {
                    let x = light.at
                        + edge_u * ((i as f32 + 0.5) / steps as f32 - 0.5)
                        + edge_v * ((j as f32 + 0.5) / steps as f32 - 0.5);
                    let to = x - p;
                    let d2 = to.length_squared();
                    let wi = to / d2.sqrt();
                    let cos_s = n.dot(wi).max(0.0);
                    let cos_l = (-wi).dot(normal).max(0.0);
                    let f = luma(material.eval(n, v, wi) * emission * cos_s * cos_l / d2)
                        as f64
                        * (area / (steps * steps) as f32) as f64;
                    truth += f;
                    let p_light = if solid { cone_pdf } else { d2 / (area * cos_l.max(1e-9)) };
                    let p_bsdf = material.bsdf_pdf(n, v, wi);
                    truth_nee += f * power_heuristic(p_light, p_bsdf) as f64;
                    truth_bsdf += f * power_heuristic(p_bsdf, p_light) as f64;
                }
            }

            let mut rng = Rng::new(17);
            let count = 100_000;
            let (mut nee, mut nee2, mut bsdf, mut bsdf2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for _ in 0..count {
                // The light strategy, as direct() runs it.
                let a = luma(prepared.direct(p, n, v, &material, 1e-4, &mut rng)) as f64;
                nee += a;
                nee2 += a * a;
                // The BSDF strategy: sample the mixture, then hit the light.
                let u_lobe = rng.f32();
                let (u1, u2) = rng.pair();
                let mut b = 0.0f64;
                if let Some((l, weight, pdf)) = material.sample(n, v, u_lobe, u1, u2) {
                    if n.dot(l) > 0.0 {
                        if let Some(hit) = prepared.intersect_lights(p + n * 1e-4, l, 1e-4) {
                            if let Some((radiance, light_pdf)) =
                                prepared.light_emission(light, hit.point, p)
                            {
                                let w = power_heuristic(
                                    pdf,
                                    prepared.light_select(p, 0) * light_pdf,
                                );
                                b = luma(weight * radiance * w) as f64;
                            }
                        }
                    }
                }
                bsdf += b;
                bsdf2 += b * b;
            }
            let count = count as f64;
            let (nee_mean, bsdf_mean) = (nee / count, bsdf / count);
            let se =
                |sum: f64, sum2: f64| ((sum2 / count - (sum / count).powi(2)) / count).sqrt();
            let (nee_se, bsdf_se) = (se(nee, nee2), se(bsdf, bsdf2));
            println!(
                "{label}: NEE {nee_mean:.5} (quad {truth_nee:.5}), BSDF {bsdf_mean:.5} \
                 (quad {truth_bsdf:.5}), sum {:.5} (quad {truth:.5})",
                nee_mean + bsdf_mean
            );
            assert!(
                (nee_mean - truth_nee).abs() < 4.0 * nee_se,
                "{label}: NEE {nee_mean:.5} vs {truth_nee:.5}"
            );
            assert!(
                (bsdf_mean - truth_bsdf).abs() < 4.0 * bsdf_se,
                "{label}: BSDF {bsdf_mean:.5} vs {truth_bsdf:.5}"
            );
            let sigma = (nee_se * nee_se + bsdf_se * bsdf_se).sqrt();
            assert!(
                (nee_mean + bsdf_mean - truth).abs() < 4.0 * sigma,
                "{label}: MIS total {:.5} vs {truth:.5}",
                nee_mean + bsdf_mean
            );
        }
    }

    /// One emissive triangle above a shading point: the emitter NEE strategy,
    /// the BSDF-hit strategy and their MIS sum must each estimate the
    /// analytic emitter integral (or its MIS share). Catches a wrong emitter
    /// pdf, a missing selection probability or a double count.
    #[test]
    fn emitter_mis_strategies_agree_with_a_brute_force_emitter() {
        let mut scene = Scene::default();
        scene.settings.ground = false;
        scene.settings.clamp = 0.0;
        // A black sky: only the emissive triangle is under test.
        scene.world.strength = 0.0;
        // A zero-power light keeps the default sun out of the scene.
        scene.lights.push(Light { kind: LightKind::Point, power: 0.0, ..Light::default() });
        let mut triangle = Geometry::new();
        triangle.positions = vec![
            Vec3::new(-0.6, -0.5, 1.6),
            Vec3::new(0.9, -0.2, 1.8),
            Vec3::new(-0.1, 0.8, 1.7),
        ];
        triangle.normals = vec![Vec3::Z; 3];
        triangle.indices = vec![0, 1, 2];
        let surface = Surface {
            color: [1.0, 0.8, 0.5],
            emission: [1.0, 0.7, 0.4],
            emission_strength: 5.0,
            ..Surface::default()
        };
        let meshes = [MeshSource { geometry: &triangle, surface }];
        let prepared = prepare_scene(&scene, &meshes);
        assert_eq!(prepared.emitters.len(), 1);
        assert_eq!(prepared.emitters[0].triangle, 0);
        assert_eq!(prepared.lights.len(), 1);
        assert_eq!(prepared.light_total_at(Vec3::ZERO), 0.0);
        let emitter = prepared.emitters[0];
        let tri = &prepared.bvh.triangles()[emitter.triangle as usize];
        let (a, b, c) = (Vec3::from(tri.v[0]), Vec3::from(tri.v[1]), Vec3::from(tri.v[2]));
        let normal = (b - a).cross(c - a).normalize();
        let emission = prepared.materials[tri.material as usize].emission;
        let select = emitter.weight / prepared.select_total_at(Vec3::ZERO);
        assert!((select - 1.0).abs() < 1e-6, "the only emitter is always picked: {select}");

        let p = Vec3::ZERO;
        let n = Vec3::Z;
        for (label, surface, v) in [
            (
                "rough dielectric",
                Surface { color: [0.6, 0.5, 0.4], roughness: 0.35, ..Surface::default() },
                Vec3::Z,
            ),
            (
                "smooth metal",
                Surface {
                    color: [0.9, 0.8, 0.5],
                    metallic: 1.0,
                    roughness: 0.1,
                    ..Surface::default()
                },
                Vec3::Z,
            ),
            (
                "rough metal",
                Surface {
                    color: [0.6, 0.6, 0.6],
                    metallic: 1.0,
                    roughness: 0.5,
                    ..Surface::default()
                },
                Vec3::new(0.5, 0.5, 0.707).normalize(),
            ),
        ] {
            let material = Material::prepare(&surface, &[]);
            // Brute force: quadrature over the triangle (fold the square into
            // it, which preserves the average), split by MIS weight.
            let steps = 160;
            let (mut truth, mut truth_nee, mut truth_bsdf) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..steps {
                for j in 0..steps {
                    let (mut bu, mut bv) = (
                        (i as f32 + 0.5) / steps as f32,
                        (j as f32 + 0.5) / steps as f32,
                    );
                    if bu + bv > 1.0 {
                        bu = 1.0 - bu;
                        bv = 1.0 - bv;
                    }
                    let x = a + (b - a) * bu + (c - a) * bv;
                    let to = x - p;
                    let d2 = to.length_squared();
                    let wi = to / d2.sqrt();
                    let cos_s = n.dot(wi).max(0.0);
                    let cos_l = (-wi).dot(normal).abs();
                    let f = luma(material.eval(n, v, wi) * emission * cos_s * cos_l / d2)
                        as f64
                        * (emitter.area / (steps * steps) as f32) as f64;
                    truth += f;
                    let p_light = select * d2 / (emitter.area * cos_l.max(1e-6));
                    let p_bsdf = material.bsdf_pdf(n, v, wi);
                    truth_nee += f * power_heuristic(p_light, p_bsdf) as f64;
                    truth_bsdf += f * power_heuristic(p_bsdf, p_light) as f64;
                }
            }

            let mut rng = Rng::new(29);
            let count = 200_000;
            let (mut nee, mut nee2, mut bsdf, mut bsdf2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for _ in 0..count {
                // The emitter strategy, as direct() runs it.
                let x = luma(prepared.direct(p, n, v, &material, 1e-4, &mut rng)) as f64;
                nee += x;
                nee2 += x * x;
                // The BSDF strategy: sample the mixture, then hit the emitter.
                let u_lobe = rng.f32();
                let (u1, u2) = rng.pair();
                let mut y = 0.0f64;
                if let Some((l, weight, pdf)) = material.sample(n, v, u_lobe, u1, u2) {
                    if n.dot(l) > 0.0 {
                        if let Some(hit) = prepared.bvh.intersect(p + n * 1e-4, l, 1e30) {
                            if hit.triangle == emitter.triangle {
                                let d2 = hit.t * hit.t;
                                let cos_l = l.dot(normal).abs().max(1e-6);
                                let p_light = select * d2 / (emitter.area * cos_l);
                                y = luma(weight * emission * power_heuristic(pdf, p_light))
                                    as f64;
                            }
                        }
                    }
                }
                bsdf += y;
                bsdf2 += y * y;
            }
            let count = count as f64;
            let (nee_mean, bsdf_mean) = (nee / count, bsdf / count);
            let se =
                |sum: f64, sum2: f64| ((sum2 / count - (sum / count).powi(2)) / count).sqrt();
            let (nee_se, bsdf_se) = (se(nee, nee2), se(bsdf, bsdf2));
            println!(
                "{label}: emitter NEE {nee_mean:.5} (quad {truth_nee:.5}), BSDF {bsdf_mean:.5} \
                 (quad {truth_bsdf:.5}), sum {:.5} (quad {truth:.5})",
                nee_mean + bsdf_mean
            );
            assert!(
                (nee_mean - truth_nee).abs() < 4.0 * nee_se,
                "{label}: NEE {nee_mean:.5} vs {truth_nee:.5} (se {nee_se})"
            );
            assert!(
                (bsdf_mean - truth_bsdf).abs() < 4.0 * bsdf_se,
                "{label}: BSDF {bsdf_mean:.5} vs {truth_bsdf:.5} (se {bsdf_se})"
            );
            let sigma = (nee_se * nee_se + bsdf_se * bsdf_se).sqrt();
            assert!(
                (nee_mean + bsdf_mean - truth).abs() < 4.0 * sigma,
                "{label}: MIS total {:.5} vs {truth:.5}",
                nee_mean + bsdf_mean
            );
        }
    }

    /// The sky direction table is a pdf and the sampler inverts it: the bins
    /// integrate to one, and the sampled directions carry the table's density
    /// (checked by re-weighting samples back to a uniform mean).
    #[test]
    fn sky_table_is_a_pdf_and_the_sampler_matches_it() {
        let scene = Scene::default();
        let prepared = prepare_scene(&scene, &[]);
        assert!(prepared.sky_weight > 0.0);
        let dz = 2.0 / SKY_BINS as f32;
        let integral: f32 =
            (0..SKY_BINS).map(|bin| prepared.sky_pdf_bin(bin) * dz * TAU).sum();
        assert!((integral - 1.0).abs() < 1e-4, "pdf integrates to {integral}");

        // Inversion: z-samples stratified over the bins must land in the same
        // bin, and their density must be the table's.
        let mut rng = Rng::new(41);
        let count = 200_000;
        let mut hist = [0usize; SKY_BINS];
        for _ in 0..count {
            let (dir, pdf) = prepared.sample_sky(rng.f32(), rng.f32());
            assert!((dir.length() - 1.0).abs() < 1e-4);
            let z = dir.z.clamp(-1.0, 1.0);
            let bin = (((z + 1.0) * 0.5) * SKY_BINS as f32)
                .floor()
                .clamp(0.0, SKY_BINS as f32 - 1.0) as usize;
            hist[bin] += 1;
            // The sample reports the same density the table gives at its bin.
            assert!((pdf - prepared.sky_pdf(dir)).abs() < 1e-5);
        }
        for bin in 0..SKY_BINS {
            let expected = prepared.sky_cdf[bin]
                - if bin == 0 { 0.0 } else { prepared.sky_cdf[bin - 1] };
            let measured = hist[bin] as f32 / count as f32;
            assert!(
                (measured - expected).abs() < 0.01,
                "bin {bin}: {measured} vs {expected}"
            );
        }
    }

    /// One point under the sky: the sky NEE strategy, the BSDF-miss strategy
    /// and their MIS sum must each estimate the analytic sky integral (or its
    /// MIS share). Catches a wrong table density or a missing weight.
    #[test]
    fn sky_mis_strategies_agree_with_a_brute_force_sky() {
        // Both the gradient and Bob's physical sky keep NEE and BSDF MIS consistent.
        for physical in [0.0f32, 2.0] {
            check_sky_mis(physical);
        }
    }

    fn check_sky_mis(physical: f32) {
        let mut scene = Scene::default();
        scene.settings.ground = false;
        scene.settings.clamp = 0.0;
        scene.world.top = [0.3, 0.45, 0.8];
        scene.world.horizon = [0.8, 0.82, 0.86];
        scene.world.bottom = [0.2, 0.18, 0.16];
        scene.world.strength = 0.9;
        scene.world.physical = physical;
        if physical > 0.0 {
            // A physical sky needs its sun up, which is what lights it.
            scene.world.sun_dir = Vec3::new(0.4, -0.5, 0.75).normalize();
            scene.world.sun_strength = 3.0;
        }
        // A zero-power light keeps the default sun out of the scene.
        scene.lights.push(Light { kind: LightKind::Point, power: 0.0, ..Light::default() });
        let mut prepared = prepare_scene(&scene, &[]);
        // The sun light is a separate MIS pair; drop it so the sky is the only
        // NEE strategy under test (the sky keeps its sun).
        prepared.lights.clear();
        let select = prepared.sky_weight / prepared.select_total_at(Vec3::ZERO);
        assert!((select - 1.0).abs() < 1e-6, "the sky is the only light: {select}");

        let p = Vec3::ZERO;
        let n = Vec3::Z;
        for (label, surface, v) in [
            (
                "rough dielectric",
                Surface { color: [0.6, 0.5, 0.4], roughness: 0.35, ..Surface::default() },
                Vec3::Z,
            ),
            (
                // A smooth metal's lobe is narrower than the quadrature grid
                // resolves; the analytic-light test covers that case.
                "glossy metal",
                Surface {
                    color: [0.9, 0.8, 0.5],
                    metallic: 1.0,
                    roughness: 0.4,
                    ..Surface::default()
                },
                Vec3::Z,
            ),
            (
                "rough metal grazing",
                Surface {
                    color: [0.6, 0.6, 0.6],
                    metallic: 1.0,
                    roughness: 0.5,
                    ..Surface::default()
                },
                Vec3::new(0.5, 0.5, 0.707).normalize(),
            ),
        ] {
            let material = Material::prepare(&surface, &[]);
            // Brute force: quadrature over the hemisphere, split by MIS weight.
            let steps = 160;
            let (mut truth, mut truth_nee, mut truth_bsdf) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..steps {
                let theta = (i as f32 + 0.5) / steps as f32 * (PI * 0.5);
                let (sin, cos) = (theta.sin(), theta.cos());
                for j in 0..steps {
                    let phi = (j as f32 + 0.5) / steps as f32 * TAU;
                    let l = Vec3::new(sin * phi.cos(), sin * phi.sin(), cos);
                    let dw = sin * (PI * 0.5 / steps as f32) * (TAU / steps as f32);
                    let f = luma(material.eval(n, v, l) * prepared.sky(l) * cos) as f64
                        * dw as f64;
                    truth += f;
                    let p_light = select * prepared.sky_pdf(l);
                    let p_bsdf = material.bsdf_pdf(n, v, l);
                    truth_nee += f * power_heuristic(p_light, p_bsdf) as f64;
                    truth_bsdf += f * power_heuristic(p_bsdf, p_light) as f64;
                }
            }

            let mut rng = Rng::new(43);
            let count = 200_000;
            let (mut nee, mut nee2, mut bsdf, mut bsdf2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for _ in 0..count {
                // The sky strategy, as direct() runs it.
                let x = luma(prepared.direct(p, n, v, &material, 1e-4, &mut rng)) as f64;
                nee += x;
                nee2 += x * x;
                // The BSDF strategy: sample the mixture, miss the (empty)
                // scene, weight the sky against the table density.
                let u_lobe = rng.f32();
                let (u1, u2) = rng.pair();
                let mut y = 0.0f64;
                if let Some((l, weight, pdf)) = material.sample(n, v, u_lobe, u1, u2) {
                    if n.dot(l) > 0.0 {
                        let w = power_heuristic(pdf, select * prepared.sky_pdf(l));
                        y = luma(weight * prepared.sky(l) * w) as f64;
                    }
                }
                bsdf += y;
                bsdf2 += y * y;
            }
            let count = count as f64;
            let (nee_mean, bsdf_mean) = (nee / count, bsdf / count);
            let se =
                |sum: f64, sum2: f64| ((sum2 / count - (sum / count).powi(2)) / count).sqrt();
            let (nee_se, bsdf_se) = (se(nee, nee2), se(bsdf, bsdf2));
            println!(
                "{label}: sky NEE {nee_mean:.5} (quad {truth_nee:.5}), BSDF {bsdf_mean:.5} \
                 (quad {truth_bsdf:.5}), sum {:.5} (quad {truth:.5})",
                nee_mean + bsdf_mean
            );
            assert!(
                (nee_mean - truth_nee).abs() < 4.0 * nee_se,
                "{label}: NEE {nee_mean:.5} vs {truth_nee:.5} (se {nee_se})"
            );
            assert!(
                (bsdf_mean - truth_bsdf).abs() < 4.0 * bsdf_se,
                "{label}: BSDF {bsdf_mean:.5} vs {truth_bsdf:.5} (se {bsdf_se})"
            );
            let sigma = (nee_se * nee_se + bsdf_se * bsdf_se).sqrt();
            assert!(
                (nee_mean + bsdf_mean - truth).abs() < 4.0 * sigma,
                "{label}: MIS total {:.5} vs {truth:.5}",
                nee_mean + bsdf_mean
            );
        }
    }

    /// A point light is a disk of its radius facing the shading point: NEE
    /// must estimate the analytic disk integral. (This caught a sign error
    /// that made every point light ~1e4 times too dim.)
    #[test]
    fn point_light_nee_matches_a_disk_quadrature() {
        let mut scene = Scene::default();
        scene.settings.ground = false;
        scene.settings.clamp = 0.0;
        scene.world.strength = 0.0;
        scene.lights.push(Light {
            kind: LightKind::Point,
            at: Vec3::new(0.8, -0.6, 2.2),
            power: 300.0,
            radius: 0.4,
            ..Light::default()
        });
        let prepared = prepare_scene(&scene, &[]);
        let light = &prepared.lights[0];
        let PreparedLightKind::Point { radius } = light.kind else { unreachable!() };
        let p = Vec3::ZERO;
        let n = Vec3::Z;
        let v = Vec3::Z;
        let material = Material::prepare(
            &Surface { color: [0.6, 0.5, 0.4], roughness: 0.35, ..Surface::default() },
            &[],
        );
        // The same disk the sampler uses: through the centre, facing p.
        let to_center = light.at - p;
        let center_distance = to_center.length();
        let axis = to_center / center_distance;
        let r = radius.min(center_distance * 0.5).max(1e-6);
        let emission = light.color * (light.power / (4.0 * PI * PI * r * r));
        let (t, b) = sampling::onb(axis);
        let steps = 160;
        let (dr, dphi) = (r / steps as f32, TAU / steps as f32);
        let mut truth = 0.0f64;
        for i in 0..steps {
            let rr = (i as f32 + 0.5) * dr;
            for j in 0..steps {
                let phi = (j as f32 + 0.5) * dphi;
                let x = light.at + (t * phi.cos() + b * phi.sin()) * rr;
                let to = x - p;
                let d2 = to.length_squared();
                let wi = to / d2.sqrt();
                let cos_s = n.dot(wi).max(0.0);
                let cos_l = wi.dot(axis).abs();
                truth += luma(material.eval(n, v, wi) * emission * cos_s * cos_l / d2) as f64
                    * (rr * dr * dphi) as f64;
            }
        }

        let mut rng = Rng::new(13);
        let count = 100_000;
        let (mut sum, mut sum2) = (0.0f64, 0.0f64);
        for _ in 0..count {
            let x = luma(prepared.direct(p, n, v, &material, 1e-4, &mut rng)) as f64;
            sum += x;
            sum2 += x * x;
        }
        let count = count as f64;
        let mean = sum / count;
        let se = ((sum2 / count - mean * mean) / count).sqrt();
        println!("point light NEE {mean:.5} vs disk quadrature {truth:.5} (se {se:.6})");
        assert!((mean - truth).abs() < 4.0 * se, "{mean} vs {truth}");
        assert!(mean > 0.0);
    }

    /// The emitter CDF is weighted by emitted power: brighter and larger
    /// triangles get proportionally more of the selection mass.
    #[test]
    fn emitter_cdf_is_power_weighted() {
        let mut scene = Scene::default();
        scene.settings.ground = false;
        let dim = geom::box_mesh(0.4, 0.4, 0.4, None);
        let bright = geom::box_mesh(1.0, 1.0, 1.0, None);
        let meshes = [
            MeshSource {
                geometry: &dim,
                surface: Surface {
                    emission: [1.0, 1.0, 1.0],
                    emission_strength: 2.0,
                    ..Surface::default()
                },
            },
            MeshSource {
                geometry: &bright,
                surface: Surface {
                    emission: [1.0, 0.5, 0.25],
                    emission_strength: 8.0,
                    ..Surface::default()
                },
            },
        ];
        let prepared = prepare_scene(&scene, &meshes);
        assert_eq!(prepared.emitters.len(), dim.indices.len() / 3 + bright.indices.len() / 3);
        // The two boxes' powers, from their surface areas and emissions.
        let (dim_area, bright_area) = (6.0 * 0.16f32, 6.0 * 1.0f32);
        let dim_power = (luminance(sampling::srgb_to_linear([1.0, 1.0, 1.0])) * 2.0) * dim_area;
        let bright_power =
            (luminance(sampling::srgb_to_linear([1.0, 0.5, 0.25])) * 8.0) * bright_area;
        let emitter_total = prepared.emitters.last().unwrap().cdf;
        assert!(
            (emitter_total - (dim_power + bright_power)).abs() < 1e-3 * emitter_total,
            "{emitter_total} vs {}",
            dim_power + bright_power
        );
        // The CDF is monotone and ends at the total; the bright box holds the
        // larger share.
        let mut last = 0.0;
        for emitter in &prepared.emitters {
            assert!(emitter.cdf > last);
            last = emitter.cdf;
        }
        assert!((last - emitter_total).abs() < 1e-4);
        assert!(bright_power > 8.0 * dim_power);
        let first_bright = prepared.emitters.len() - bright.indices.len() / 3;
        // The dim box holds a small minority of the selection mass.
        assert!(prepared.emitters[first_bright - 1].cdf / emitter_total < 0.15);
    }

    #[test]
    fn the_indirect_clamp_caps_luminance_and_keeps_hue() {
        let c = Vec3::new(10.0, 5.0, 2.5);
        let lum = luminance(c);
        let clamped = clamp_indirect(c, 5.0);
        assert!((luminance(clamped) - 5.0).abs() < 1e-4);
        // Same hue: every channel scaled by the same factor.
        let scale = 5.0 / lum;
        assert!((clamped - c * scale).length() < 1e-4);
        // Under the limit, and with the clamp off, nothing changes.
        assert_eq!(clamp_indirect(Vec3::new(1.0, 0.5, 0.2), 5.0), Vec3::new(1.0, 0.5, 0.2));
        assert_eq!(clamp_indirect(c, 0.0), c);
    }

    /// The camera-visible emission is not clamped (only the indirect tail is):
    /// a bright emitter seen directly keeps its radiance even with a tiny
    /// clamp, while the indirectly lit floor darkens.
    #[test]
    fn the_clamp_only_touches_indirect_light() {
        let mut scene = simple_scene();
        scene.settings.width = 48;
        scene.settings.height = 32;
        scene.settings.spp = 16;
        scene.settings.bounces = 3;
        scene.settings.ground = false;
        scene.world.strength = 0.0;
        scene.lights.clear();
        let floor = geom::box_mesh(6.0, 6.0, 0.05, Some(-0.05));
        let mut emitter = geom::box_mesh(1.0, 1.0, 0.05, None);
        for position in &mut emitter.positions {
            *position += Vec3::new(0.0, 0.0, 1.5);
        }
        let meshes = [
            MeshSource {
                geometry: &floor,
                surface: Surface { color: [0.8, 0.8, 0.8], roughness: 0.9, ..Surface::default() },
            },
            MeshSource {
                geometry: &emitter,
                surface: Surface {
                    emission: [1.0, 1.0, 1.0],
                    emission_strength: 20.0,
                    ..Surface::default()
                },
            },
        ];
        scene.settings.clamp = 0.0;
        let open = render_scene(&scene, &meshes);
        scene.settings.clamp = 0.05;
        let clamped = render_scene(&scene, &meshes);
        let peak = |image: &Image| {
            image.pixels.iter().map(|p| p.max_element()).fold(0.0f32, f32::max)
        };
        // The emitter is seen directly: a 0.05 clamp does not cut it down to
        // 0.05 (a whole-path clamp would). Its indirect surroundings still
        // contribute a little to the same pixel, hence the tolerance.
        assert!(peak(&open) > 5.0, "the emitter should be bright: {}", peak(&open));
        assert!(peak(&clamped) > 20.0, "camera-visible emission was clamped: {}", peak(&clamped));
        assert!(
            (peak(&open) - peak(&clamped)).abs() < 0.05 * peak(&open),
            "{} vs {}",
            peak(&open),
            peak(&clamped)
        );
        // The floor is lit indirectly: the clamp can only darken it.
        let mean = |image: &Image| {
            image.pixels.iter().map(|p| luminance(*p)).sum::<f32>() / image.pixels.len() as f32
        };
        assert!(mean(&clamped) < mean(&open), "{} vs {}", mean(&clamped), mean(&open));
    }

    #[test]
    fn power_heuristic_weights_sum_to_one() {
        for (a, b) in [(0.5f32, 1.0f32), (3.0, 4.0), (1e-3, 2.0), (2.0, 1e-3), (1.0, 0.0)] {
            let (wa, wb) = (power_heuristic(a, b), power_heuristic(b, a));
            assert!((wa + wb - 1.0).abs() < 1e-6, "{a} {b}: {wa} + {wb}");
            assert!((0.0..=1.0).contains(&wa), "{a} {b}: {wa}");
        }
        // The denser strategy wins, and only one can win.
        assert!(power_heuristic(4.0, 1.0) > 0.9);
        assert!(power_heuristic(4.0, 1.0) > power_heuristic(2.0, 1.0));
        // Neither strategy has density: no weight (nothing is ever added).
        assert_eq!(power_heuristic(0.0, 0.0), 0.0);
    }

    /// The mixture density the BSDF strategy samples from is a pdf up to each
    /// lobe's below-horizon rejection: its hemisphere integral is
    /// `pd + ps * P(accept spec) + pc * P(accept coat)`. A wrong lobe
    /// probability or a missing lobe term would move it.
    #[test]
    fn the_bsdf_mixture_pdf_matches_its_lobes() {
        let n = Vec3::Z;
        let v = Vec3::Z;
        for surface in [
            Surface { color: [0.6, 0.5, 0.4], roughness: 0.35, ..Surface::default() },
            Surface { color: [0.9, 0.7, 0.3], metallic: 1.0, roughness: 0.3, ..Surface::default() },
            Surface { color: [0.8, 0.8, 0.8], roughness: 0.8, ..Surface::default() },
            Surface { color: [0.9, 0.9, 0.9], metallic: 0.5, roughness: 0.15, ..Surface::default() },
            // A coat and a sheen on top.
            Surface {
                color: [0.8, 0.3, 0.2],
                roughness: 0.4,
                clearcoat: 0.7,
                clearcoat_roughness: 0.1,
                sheen: 0.5,
                ..Surface::default()
            },
        ] {
            let material = Material::prepare(&surface, &[]);
            let mut rng = Rng::new(3);
            let count = 200_000;
            let (mut sum, mut sum2) = (0.0f64, 0.0f64);
            for _ in 0..count {
                let l = sampling::uniform_hemisphere(n, rng.f32(), rng.f32());
                let value = (2.0 * PI as f64) * material.bsdf_pdf(n, v, l) as f64;
                sum += value;
                sum2 += value * value;
            }
            let integral = sum / count as f64;
            let se = ((sum2 / count as f64 - integral * integral) / count as f64).sqrt();
            // Each lobe's acceptance fraction, from its own sampler.
            let (pd, ps, pc) = material.lobe_probabilities(n.dot(v));
            let mut accepted = |u_lobe: f32| {
                let count = 50_000;
                let ok = (0..count)
                    .filter(|_| material.sample(n, v, u_lobe, rng.f32(), rng.f32()).is_some())
                    .count() as f64
                    / count as f64;
                ok
            };
            let spec = if ps > 0.0 { accepted(pd + ps * 0.5) } else { 0.0 };
            let coat = if pc > 0.0 { accepted(pd + ps + pc * 0.5) } else { 0.0 };
            let expected = pd as f64 + ps as f64 * spec + pc as f64 * coat;
            assert!(
                (integral - expected).abs() < 5.0 * se + 2e-3,
                "integral {integral} (se {se}) vs {expected} for {surface:?}"
            );
        }
    }

    // Renders examples/materials.pipe at a reduced size and dumps raw linear
    // frames, so a later run can compare before/after at matched spp and seed:
    //
    //   $env:BOBE_PHASE="old"
    //   cargo test --release --lib sampling_probe -- --ignored --nocapture
    //   cargo test --release --lib sampling_compare -- --ignored --nocapture
    //
    // The dumps live in target/sampling-proof/ and are never committed.

    const PROBE_SIZE: (usize, usize) = (360, 640);
    const PROBE_SPP: usize = 64;
    const PROBE_REF_SPP: usize = 1024;

    fn probe_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target").join("sampling-proof")
    }

    fn eval_pipe(name: &str) -> crate::eval::EvalOutput {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join(name);
        let source = std::fs::read_to_string(&path).unwrap();
        let tokens = crate::lexer::tokenize(&source).unwrap();
        let program = crate::parser::parse_program(&tokens).unwrap();
        crate::eval::eval(&program).unwrap()
    }

    fn probe_surface(material: &crate::eval::Material) -> Surface {
        Surface {
            color: material.color,
            alpha: material.alpha,
            metallic: material.metallic,
            roughness: material.roughness,
            emission: material.emissive,
            emission_strength: material.emission,
            transmission: material.transmission,
            ior: material.ior,
            clearcoat: material.clearcoat,
            clearcoat_roughness: material.clearcoat_roughness,
            sheen: material.sheen,
            sheen_roughness: material.sheen_roughness,
            sheen_color: material.sheen_color,
            edge: material.edge,
            depth: material.depth,
            texture: material.texture.clone(),
            rough_texture: material.rough_texture.clone(),
            bump_texture: material.bump_texture.clone(),
            tscale: material.tscale,
            bump: material.bump,
            shader: shader::Kind::from_name(&material.shader).map(|kind| Shader {
                kind,
                color2: sampling::srgb_to_linear(material.color2),
                scale: material.shader_scale.max(1e-3),
                lit: material.lit,
                snow: material.snow,
            }),
            round: material.round,
            wear: material.wear,
            rough_var: material.rough_var,
            aniso: material.aniso,
            brush: material.brush,
            dirt: material.dirt,
            subsurface: material.subsurface,
            sss_radius: material.sss_radius,
            sss_color: material.sss_color,
        }
    }

    fn dump_raw(path: &std::path::Path, image: &Image) {
        let mut bytes = Vec::with_capacity(8 + 12 * image.pixels.len());
        bytes.extend_from_slice(&(image.width as u32).to_le_bytes());
        bytes.extend_from_slice(&(image.height as u32).to_le_bytes());
        for pixel in &image.pixels {
            for channel in [pixel.x, pixel.y, pixel.z] {
                bytes.extend_from_slice(&channel.to_le_bytes());
            }
        }
        std::fs::write(path, bytes).unwrap();
    }

    fn load_raw(path: &std::path::Path) -> (usize, usize, Vec<Vec3>) {
        let bytes = std::fs::read(path).unwrap();
        let width = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let height = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let mut pixels = Vec::with_capacity(width * height);
        for i in 0..width * height {
            let at = 8 + i * 12;
            let channel = |k: usize| {
                f32::from_le_bytes(bytes[at + 4 * k..at + 4 * k + 4].try_into().unwrap())
            };
            pixels.push(Vec3::new(channel(0), channel(1), channel(2)));
        }
        (width, height, pixels)
    }

    /// PSNR on linear radiance with `peak` = the reference's brightest channel.
    fn linear_psnr(a: &[Vec3], b: &[Vec3]) -> f32 {
        let peak = b.iter().map(|p| p.max_element()).fold(0.0f32, f32::max).max(1e-6);
        let mse = a.iter().zip(b).map(|(x, y)| (*x - *y).length_squared() as f64).sum::<f64>()
            / (a.len() * 3) as f64;
        10.0 * ((peak as f64 * peak as f64) / mse).log10() as f32
    }

    fn mean_luma(pixels: &[Vec3]) -> f32 {
        let sum: f64 = pixels.iter().map(|p| luma(*p) as f64).sum();
        (sum / pixels.len().max(1) as f64) as f32
    }

    /// The metal balls of materials.pipe: their centres and the mesh radius.
    const METAL_BALLS: [(f32, f32, f32); 5] = [
        (-1.05, 0.95, 0.6),  // gold
        (0.0, 0.95, 0.6),    // steel
        (1.05, 0.95, 0.6),   // copper
        (-1.05, 0.95, 1.55), // chrome
        (-1.05, 0.95, 2.5),  // brushed steel
    ];

    /// Which pixels' camera rays hit one of the metal balls (a sphere test).
    fn metal_mask(scene: &Scene, width: usize, height: usize) -> Vec<bool> {
        let camera = prepare_camera(&scene.camera, Vec3::splat(-1.0), Vec3::ONE, width as f32 / height as f32, 0);
        let mut mask = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let px = ((x as f32 + 0.5) / width as f32) * 2.0 - 1.0;
                let py = 1.0 - ((y as f32 + 0.5) / height as f32) * 2.0;
                let ray = camera.ray(px, py, 0.0, 0.0);
                let hit = METAL_BALLS.iter().any(|&(cx, cy, cz)| {
                    let center = Vec3::new(cx, cy, cz);
                    let t = (center - ray.origin).dot(ray.dir);
                    t > 0.0 && (ray.origin + ray.dir * t - center).length_squared() <= 0.32 * 0.32
                });
                mask.push(hit);
            }
        }
        mask
    }

    #[test]
    fn a_coat_adds_its_own_fresnel_lobe() {
        let n = Vec3::Z;
        let v = Vec3::new(0.6, 0.0, 0.8).normalize();
        let base = Surface { color: [0.6, 0.4, 0.2], roughness: 0.4, ..Surface::default() };
        let bare = Material::prepare(&base, &[]);
        let coated =
            Material::prepare(&Surface { clearcoat: 1.0, ..base.clone() }, &[]);
        // Three lobes that sum to one; the coat exists only with a coat.
        let (pd, ps, pc) = coated.lobe_probabilities(n.dot(v));
        assert!((pd + ps + pc - 1.0).abs() < 1e-5, "{pd} {ps} {pc}");
        assert!(pc > 0.0);
        assert_eq!(bare.lobe_probabilities(n.dot(v)).2, 0.0);
        // The coat reflects at the mirror direction, over the bare surface.
        // At the coat's peak (h = n, seen head on) its GGX lobe is huge.
        assert!(
            (coated.eval(n, n, n) - bare.eval(n, n, n)).max_element() > 0.0,
            "the coat adds a reflection: {:?} vs {:?}",
            coated.eval(n, n, n),
            bare.eval(n, n, n)
        );
        // Its roughness is the coat's own: a sharp coat has a taller peak.
        let broad = Material::prepare(
            &Surface { clearcoat: 1.0, clearcoat_roughness: 0.5, ..base },
            &[],
        );
        assert!(coated.coat_pdf(n, n, v) > broad.coat_pdf(n, n, v));
    }

    #[test]
    fn depth_medium_absorbs_by_beer_lambert() {
        let surface = Surface {
            color: [0.5, 0.5, 0.5],
            transmission: 1.0,
            depth: 1.0,
            ..Surface::default()
        };
        let material = Material::prepare(&surface, &[]);
        let colour = material.albedo; // linear light
        let (c, k) = material.medium();
        assert_eq!(c, colour);
        assert!((k - 1.0).abs() < 1e-6, "{k}");
        // One depth of the medium lets the colour through; two, its square.
        let one = material.absorb_medium(1.0);
        assert!((one - colour).length() < 1e-5, "{one:?} vs {colour:?}");
        let two = material.absorb_medium(2.0);
        assert!((two - colour * colour).length() < 1e-5, "{two:?}");
        // No depth, or no transmission: no medium.
        for surface in [
            Surface { color: [0.5; 3], transmission: 1.0, depth: 0.0, ..Surface::default() },
            Surface { color: [0.5; 3], transmission: 0.0, depth: 1.0, ..Surface::default() },
        ] {
            let material = Material::prepare(&surface, &[]);
            assert_eq!(material.absorb_medium(3.0), Vec3::ONE);
        }
        // The colour floor keeps a black medium above zero.
        let black = Material::prepare(
            &Surface { color: [0.0; 3], transmission: 1.0, depth: 0.5, ..Surface::default() },
            &[],
        );
        let through = black.absorb_medium(1.0);
        assert!(through.min_element() > 0.0 && through.max_element() < 1e-6, "{through:?}");
    }

    #[test]
    fn a_depth_medium_tints_the_shadow_ray() {
        // A 20 cm slab of water: a shadow ray leaving the floor below it
        // upward crosses the slab's top face from inside and is absorbed over
        // the distance it travelled in the medium (Bob's `pass_through`).
        let mut scene = Scene::default();
        scene.settings.width = 8;
        scene.settings.height = 8;
        scene.settings.ground = false;
        let slab = geom::box_mesh(2.0, 2.0, 0.2, Some(0.0));
        let water = Surface {
            color: [0.5, 0.5, 0.5],
            transmission: 1.0,
            ior: 1.33,
            depth: 1.0,
            ..Surface::default()
        };
        let prepared = prepare_scene(&scene, &[MeshSource { geometry: &slab, surface: water }]);
        let top = prepared
            .bvh
            .triangles()
            .iter()
            .find(|t| t.face_normal().z > 0.9)
            .expect("the slab has a top face");
        let origin = Vec3::new(0.0, 0.0, -0.5);
        let through = prepared.shadow_through(top, origin, Vec3::Z);
        let material = &prepared.materials[top.material as usize];
        // The top face is 0.7 m away; from inside, Fresnel is at the outside
        // angle (Bob passes ior for a depth surface, 1/ior in bobeRS's
        // convention), then the medium absorbs.
        let fresnel = sampling::fresnel_dielectric(1.0, 1.0 / 1.33);
        let expected = material.absorb_medium(0.7) * (1.0 - fresnel);
        assert!((through - expected).length() < 1e-4, "{through:?} vs {expected:?}");
        assert!(through.x < 0.7, "a metre of the medium absorbs: {through:?}");
        // The same surface without a depth passes untinted on the way out.
        let clear = prepare_scene(
            &scene,
            &[MeshSource {
                geometry: &slab,
                surface: Surface { color: [0.5; 3], transmission: 1.0, ior: 1.0, ..Surface::default() },
            }],
        );
        let top = clear.bvh.triangles().iter().find(|t| t.face_normal().z > 0.9).unwrap();
        let passed = clear.shadow_through(top, origin, Vec3::Z);
        assert!((passed - Vec3::ONE).length() < 1e-4, "{passed:?}");
    }

    #[test]
    fn a_depth_medium_absorbs_the_camera_path() {
        let mut scene = Scene::default();
        scene.settings.width = 16;
        scene.settings.height = 12;
        scene.settings.spp = 192;
        scene.settings.bounces = 12;
        scene.settings.ground = false;
        scene.settings.clamp = 0.0;
        scene.world.top = [1.0; 3];
        scene.world.horizon = [1.0; 3];
        scene.world.bottom = [1.0; 3];
        scene.world.strength = 1.0;
        scene.lights.push(Light { kind: LightKind::Point, power: 0.0, ..Light::default() });
        let sphere = geom::sphere_mesh_rings(0.5, 24, 16);
        let render = |surface: Surface| {
            render_scene(&scene, &[MeshSource { geometry: &sphere, surface }])
        };
        let mean = |image: &Image| {
            image.pixels.iter().map(|p| luminance(*p)).sum::<f32>() / image.pixels.len() as f32
        };
        // Clear glass in a white furnace stays one; a medium absorbs.
        let clear = mean(&render(Surface { transmission: 1.0, ..Surface::default() }));
        assert!((clear - 1.0).abs() < 0.02, "clear furnace mean {clear}");
        let grey = mean(&render(Surface {
            color: [0.5, 0.5, 0.5],
            transmission: 1.0,
            depth: 1.0,
            ..Surface::default()
        }));
        assert!(grey < 0.95 && grey > 0.1, "the medium absorbs: {grey}");
        // A red medium lets more red through than green.
        let red = render(Surface {
            color: [1.0, 0.2, 0.2],
            transmission: 1.0,
            depth: 1.0,
            ..Surface::default()
        });
        let mean = |channel: fn(&Vec3) -> f32| {
            red.pixels.iter().map(channel).sum::<f32>() / red.pixels.len() as f32
        };
        assert!(
            mean(|p| p.x) - mean(|p| p.y) > 0.05,
            "the medium tints: {} vs {}",
            mean(|p| p.x),
            mean(|p| p.y)
        );
    }

    #[test]
    fn metal_edge_tint_is_the_complex_ior_fresnel() {
        // Gulbrandsen's parametrization: at normal incidence the conductor
        // reflectance is the reflectivity itself, whatever the edge tint, and
        // at grazing incidence every conductor goes to a mirror.
        for (r, g) in [(0.98f32, 0.75f32), (0.75, 0.54), (0.95, 0.82)] {
            assert!((fresnel_metal(1.0, r, g) - r).abs() < 1e-6, "r={r} g={g}");
            assert!(
                (fresnel_metal(1.0, r, 0.2) - r).abs() < 1e-6,
                "the tint does not move normal incidence"
            );
            assert!((fresnel_metal(0.0, r, g) - 1.0).abs() < 1e-6);
        }
        // The tint shows at grazing angles: two edge tints differ mid-way.
        assert!((fresnel_metal(0.3, 0.9, 0.2) - fresnel_metal(0.3, 0.9, 0.9)).abs() > 1e-3);
        // A reflectivity of 1 is clamped under 1 so the n/k solve stays finite.
        assert!(fresnel_metal(0.5, 1.0, 0.5).is_finite());
    }

    #[test]
    fn the_edge_tint_tints_only_a_metal_fresnel() {
        let n = Vec3::Z;
        let v = Vec3::new(0.9, 0.0, 0.435).normalize();
        let l = Vec3::new(-0.9, 0.0, 0.435).normalize();
        let metal = |edge: [f32; 3], metallic: f32| {
            Material::prepare(
                &Surface {
                    color: [0.9, 0.5, 0.2],
                    metallic,
                    roughness: 0.2,
                    edge,
                    ..Surface::default()
                },
                &[],
            )
        };
        let warm = metal([0.9, 0.6, 0.2], 1.0).eval(n, v, l);
        let cool = metal([0.2, 0.5, 0.9], 1.0).eval(n, v, l);
        let plain = metal([0.0; 3], 1.0).eval(n, v, l);
        assert!((warm - cool).abs().max_element() > 1e-3, "{warm:?} vs {cool:?}");
        assert!((warm.x / warm.z) > (cool.x / cool.z), "the warm tint is redder: {warm:?} {cool:?}");
        // Without an edge tint the Fresnel is Schlick on F0, exactly.
        assert_eq!(plain, metal([0.0; 3], 1.0).eval(n, v, l));
        // A dielectric ignores it (Bob gates the tint on metallic > 0).
        let bare = metal([0.0; 3], 0.0).eval(n, v, l);
        let tinted = metal([0.9, 0.2, 0.1], 0.0).eval(n, v, l);
        assert_eq!(bare, tinted);
    }

    #[test]
    fn sheen_uses_its_colour_and_roughness() {
        let n = Vec3::Z;
        let v = Vec3::new(0.5, 0.0, 0.866).normalize();
        // Symmetric around a 45 degree half vector, where Charlie's lobe lives.
        let l = Vec3::new(0.866, 0.0, 0.5).normalize();
        let surface = |roughness: f32, color: [f32; 3]| Surface {
            sheen: 1.0,
            sheen_roughness: roughness,
            sheen_color: color,
            ..Surface::default()
        };
        let red = Material::prepare(&surface(0.5, [1.0, 0.0, 0.0]), &[]);
        let green = Material::prepare(&surface(0.5, [0.0, 1.0, 0.0]), &[]);
        let (a, b) = (red.eval(n, v, l), green.eval(n, v, l));
        assert!(a.x > b.x && b.y > a.y, "the sheen takes its colour: {a:?} {b:?}");
        // The sheen's roughness changes how it shades.
        let smooth = Material::prepare(&surface(0.2, [1.0, 1.0, 1.0]), &[]);
        let rough = Material::prepare(&surface(0.8, [1.0, 1.0, 1.0]), &[]);
        assert_ne!(smooth.eval(n, v, l), rough.eval(n, v, l));
    }


    /// The example scene the sampling probe renders: `BOBE_SCENE` names any
    /// file in `examples/`, default `materials.pipe`.
    fn probe_scene_name() -> String {
        std::env::var("BOBE_SCENE").unwrap_or_else(|_| "materials.pipe".to_string())
    }

    #[test]
    #[ignore = "measurement: renders an example scene at 64 and 1024 spp; run in release with --ignored --nocapture"]
    fn sampling_probe() {
        // BOBE_PHASE names the dumps, BOBE_SCENE picks the example scene,
        // BOBE_REF_SPP overrides the reference spp (0 skips it) and
        // BOBE_CLAMP overrides the radiance clamp.
        let phase = std::env::var("BOBE_PHASE").unwrap_or_else(|_| "old".to_string());
        let output = eval_pipe(&probe_scene_name());
        let mut scene = output.scene.clone();
        scene.settings.width = PROBE_SIZE.0;
        scene.settings.height = PROBE_SIZE.1;
        scene.settings.seed = 1;
        if let Ok(clamp) = std::env::var("BOBE_CLAMP") {
            scene.settings.clamp = clamp.parse().unwrap();
        }
        let meshes: Vec<MeshSource> = output
            .parts
            .iter()
            .map(|part| MeshSource {
                geometry: &part.geometry,
                surface: probe_surface(&part.material),
            })
            .collect();
        std::fs::create_dir_all(probe_dir()).unwrap();

        // Two seeds at the probe spp: their difference estimates the noise
        // without any reference.
        for (seed, suffix) in [(1u64, ""), (2, "b")] {
            scene.settings.spp = PROBE_SPP;
            scene.settings.seed = seed;
            let started = std::time::Instant::now();
            let image = render_scene(&scene, &meshes);
            println!("{phase}{suffix} {PROBE_SPP} spp: {:?}", started.elapsed());
            dump_raw(&probe_dir().join(format!("{phase}_64{suffix}.raw")), &image);
        }

        let ref_spp: usize = std::env::var("BOBE_REF_SPP")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(PROBE_REF_SPP);
        if ref_spp > 0 {
            scene.settings.spp = ref_spp;
            scene.settings.seed = 999;
            let started = std::time::Instant::now();
            let reference = render_scene(&scene, &meshes);
            println!("{phase} {ref_spp} spp reference: {:?}", started.elapsed());
            dump_raw(&probe_dir().join(format!("{phase}_ref.raw")), &reference);
        }
    }

    #[test]
    #[ignore = "measurement: compares the raw dumps sampling_probe wrote; run in release"]
    fn sampling_compare() {
        let output = eval_pipe(&probe_scene_name());
        // Every phase with dumps in the proof folder, in name order.
        let mut phases: Vec<String> = std::fs::read_dir(probe_dir())
            .map(|entries| {
                entries
                    .filter_map(|entry| {
                        let name = entry.ok()?.file_name().into_string().ok()?;
                        name.strip_suffix("_64.raw").map(str::to_string)
                    })
                    .collect()
            })
            .unwrap_or_default();
        phases.sort();
        let mut refs = Vec::new();
        for phase in &phases {
            let path = probe_dir().join(format!("{phase}_ref.raw"));
            if path.exists() {
                refs.push((phase, load_raw(&path)));
            }
        }
        // The metal-ball mask only means something for materials.pipe; other
        // scenes are measured whole.
        let mask = if probe_scene_name() == "materials.pipe" {
            Some(metal_mask(&output.scene, PROBE_SIZE.0, PROBE_SIZE.1))
        } else {
            None
        };
        // Reference-free noise: the RMS of the half-difference of two seeds.
        for phase in &phases {
            let a = probe_dir().join(format!("{phase}_64.raw"));
            let b = probe_dir().join(format!("{phase}_64b.raw"));
            if !(a.exists() && b.exists()) {
                continue;
            }
            let (_, _, pa) = load_raw(&a);
            let (_, _, pb) = load_raw(&b);
            let (mut metal, mut metal_n, mut other, mut other_n) = (0.0f64, 0usize, 0.0f64, 0usize);
            for (i, (x, y)) in pa.iter().zip(&pb).enumerate() {
                let d = ((luma(*x) - luma(*y)) as f64).powi(2) / 2.0;
                if mask.as_ref().is_some_and(|mask| mask[i]) {
                    metal += d;
                    metal_n += 1;
                } else {
                    other += d;
                    other_n += 1;
                }
            }
            if mask.is_some() {
                println!(
                    "{phase} noise (2 seeds): metal RMS {:.4}, other RMS {:.4}, mean luma {:.5}",
                    (metal / metal_n.max(1) as f64).sqrt(),
                    (other / other_n.max(1) as f64).sqrt(),
                    mean_luma(&pa)
                );
            } else {
                println!(
                    "{phase} noise (2 seeds): RMS {:.4}, mean luma {:.5}",
                    (other / other_n.max(1) as f64).sqrt(),
                    mean_luma(&pa)
                );
            }
        }
        for phase in &phases {
            let path = probe_dir().join(format!("{phase}_64.raw"));
            if !path.exists() {
                continue;
            }
            let (width, height, pixels) = load_raw(&path);
            let preview = Image { width, height, pixels: pixels.clone(), alpha: None, aovs: None };
            preview
                .save_png(probe_dir().join(format!("{phase}.png")), 0.0, Tonemap::Aces)
                .unwrap();
            let displayed = |image: &[Vec3]| -> Vec<Vec3> {
                image
                    .iter()
                    .map(|&p| {
                        let c = Vec3::new(aces(p.x), aces(p.y), aces(p.z));
                        Vec3::from_array(sampling::linear_to_srgb(c))
                    })
                    .collect()
            };
            for (ref_phase, (rw, rh, reference)) in &refs {
                assert_eq!((*rw, *rh), (width, height));
                let metal = mask
                    .as_deref()
                    .map(|mask| {
                        format!(
                            ", metal RMS {:.4}",
                            flat_rms_masked(
                                &displayed(&pixels),
                                &displayed(reference),
                                width,
                                height,
                                Some(mask)
                            )
                        )
                    })
                    .unwrap_or_default();
                println!(
                    "{phase}_64 vs {ref_phase}_ref: linear PSNR {:.2} dB, mean luma {:.5} vs {:.5} (delta {:+.5}), flat RMS {:.4}{metal}",
                    linear_psnr(&pixels, reference),
                    mean_luma(&pixels),
                    mean_luma(reference),
                    mean_luma(&pixels) - mean_luma(reference),
                    flat_rms_masked(&displayed(&pixels), &displayed(reference), width, height, None),
                );
            }
        }
    }
}
