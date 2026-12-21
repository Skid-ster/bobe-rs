//! A small CPU path tracer: a BVH over the scene triangles, a perspective
//! camera, cosine-weighted diffuse bounces, a GGX metal lobe, point/area/sun
//! lights, a gradient sky and PNG output.
//!
//! This is the renderer behind the scene commands (`camera`, `light`, `sun`,
//! `world`, `ground`, `render`). It is deliberately a subset of Bob's
//! renderer: no textures, denoiser, glass, bloom or HDRI. See the README's
//! known limits.

pub mod bvh;
pub mod sampling;

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use glam::Vec3;
use rayon::prelude::*;

use crate::geom::Geometry;
use bvh::{Bvh, Triangle};
use sampling::{Rng, PI, TAU};

/// A surface as the script's `mat` describes it: sRGB colour, metal and
/// roughness, and an emissive colour (sRGB) with a strength.
#[derive(Clone, Debug, PartialEq)]
pub struct Surface {
    pub color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub emission: [f32; 3],
    pub emission_strength: f32,
}

impl Default for Surface {
    fn default() -> Self {
        Self {
            color: [0.8, 0.8, 0.8],
            metallic: 0.0,
            roughness: 0.5,
            emission: [0.0, 0.0, 0.0],
            emission_strength: 0.0,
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
    pub set: bool,
}

impl Default for Camera {
    fn default() -> Self {
        Self { eye: Vec3::new(4.0, -6.0, 4.0), look: Vec3::ZERO, fov: 40.0, set: false }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightKind {
    Point,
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
    /// Per-sample radiance clamp (0 = off); kills fireflies.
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

    /// Write the frame as an 8-bit RGB PNG.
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
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|e| format!("{}: {e}", path.display()))?;
        writer
            .write_image_data(&self.rgb8(exposure, tonemap))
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

/// The ACES filmic curve (Narkowicz's fit), as Bob applies it.
fn aces(x: f32) -> f32 {
    let (a, b, c, d, e) = (2.51, 0.03, 2.43, 0.59, 0.14);
    ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
}

fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn clamp_radiance(c: Vec3, limit: f32) -> Vec3 {
    if limit <= 0.0 {
        c
    } else {
        Vec3::new(c.x.min(limit), c.y.min(limit), c.z.min(limit))
    }
}

/// The alpha a perceptual roughness maps to (roughness squared, kept off zero
/// so the GGX peak stays finite).
fn alpha_of(roughness: f32) -> f32 {
    (roughness.clamp(0.0, 1.0) * roughness.clamp(0.0, 1.0)).max(0.01)
}

// ------------------------------------------------------------------ prepared

#[derive(Clone, Copy)]
struct Material {
    albedo: Vec3,
    metallic: f32,
    roughness: f32,
    emission: Vec3,
}

impl Material {
    fn prepare(surface: &Surface) -> Self {
        Self {
            albedo: sampling::srgb_to_linear(surface.color),
            metallic: surface.metallic.clamp(0.0, 1.0),
            roughness: surface.roughness.clamp(0.0, 1.0),
            emission: sampling::srgb_to_linear(surface.emission)
                * surface.emission_strength.max(0.0),
        }
    }
}

enum PreparedLightKind {
    /// A sphere: its radius softens the highlight and the shadow.
    Point { radius: f32 },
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
    /// Selection weight and its cumulative sum over the lights.
    weight: f32,
    cdf: f32,
}

fn prepare_light(light: &Light) -> PreparedLight {
    let color = sampling::srgb_to_linear(light.color);
    let kind = match light.kind {
        LightKind::Point => PreparedLightKind::Point { radius: light.radius.max(0.0) },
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
    PreparedLight {
        kind,
        at: light.at,
        dir: light.dir,
        color,
        power: light.power.max(0.0),
        weight: light.power.max(0.0) * color.max_element().max(1e-6),
        cdf: 0.0,
    }
}

struct PreparedCamera {
    pos: Vec3,
    fwd: Vec3,
    right: Vec3,
    up: Vec3,
    tan_half: f32,
    aspect: f32,
}

impl PreparedCamera {
    fn ray(&self, px: f32, py: f32) -> Ray {
        let dir = self.fwd
            + self.right * (px * self.tan_half * self.aspect)
            + self.up * (py * self.tan_half);
        Ray { origin: self.pos, dir: dir.normalize_or_zero() }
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

struct Prepared {
    bvh: Bvh,
    materials: Vec<Material>,
    lights: Vec<PreparedLight>,
    light_total: f32,
    sky_top: Vec3,
    sky_horizon: Vec3,
    sky_bottom: Vec3,
    sky_strength: f32,
    camera: PreparedCamera,
    width: usize,
    height: usize,
    spp: usize,
    bounces: usize,
    clamp: f32,
    seed: u64,
    threads: usize,
}

impl Prepared {
    fn sky(&self, dir: Vec3) -> Vec3 {
        let d = dir.normalize_or_zero();
        let color = if d.z >= 0.0 {
            self.sky_horizon
                .lerp(self.sky_top, smoothstep(d.z.powf(0.7)))
        } else {
            self.sky_horizon
                .lerp(self.sky_bottom, smoothstep((-d.z).powf(0.5)))
        };
        color * self.sky_strength
    }

    fn bias(&self, p: Vec3) -> f32 {
        1e-4 * (1.0 + p.length())
    }

    fn trace(&self, mut ray: Ray, rng: &mut Rng) -> Vec3 {
        let mut radiance = Vec3::ZERO;
        let mut throughput = Vec3::ONE;
        for depth in 0..self.bounces.max(1) {
            let Some(hit) = self.bvh.intersect(ray.origin, ray.dir, 1e30) else {
                radiance += throughput * self.sky(ray.dir);
                break;
            };
            let triangle = &self.bvh.triangles()[hit.triangle as usize];
            let material = &self.materials[triangle.material as usize];
            let p = ray.at(hit.t);
            let n = hit.normal(triangle, ray.dir);
            let ng = hit.geometric_normal(triangle);
            if n.length_squared() < 0.5 {
                break;
            }
            let v = -ray.dir;
            radiance += throughput * material.emission;
            radiance += throughput * self.direct(p, n, v, material, rng);
            if depth + 1 >= self.bounces.max(1) {
                break;
            }

            let nv = n.dot(v).max(1e-4);
            let alpha = alpha_of(material.roughness);
            let p_spec = material.metallic;
            let f0 = Vec3::splat(0.04).lerp(material.albedo, material.metallic);
            let choose_spec = p_spec > 0.0 && rng.f32() < p_spec;
            let next = if choose_spec {
                let h = sampling::sample_ggx_vndf(n, v, alpha, rng.f32(), rng.f32());
                let l = (-v).reflect(h);
                let nl = n.dot(l);
                if nl <= 0.0 {
                    break;
                }
                let vh = v.dot(h).max(1e-4);
                let fresnel = sampling::schlick(f0, vh);
                // The VNDF pdf turns the BRDF/pdf ratio into F * G2 / G1(v).
                let g2 = sampling::smith_g2(nv, nl, alpha);
                let g1 = sampling::smith_g1(nv, alpha).max(1e-4);
                throughput *= fresnel * (g2 / (g1 * p_spec.max(1e-3)));
                l
            } else {
                let l = sampling::cosine_hemisphere(n, rng.f32(), rng.f32());
                // (1 - metallic) * albedo from the BRDF, over the 1 - metallic
                // lobe probability: the cosine pdf cancels and only albedo stays.
                throughput *= material.albedo;
                l
            };
            if !throughput.is_finite() || throughput.max_element() > 1e4 {
                break;
            }
            ray = Ray { origin: p + ng * self.bias(p), dir: next };
            if depth >= 2 {
                let q = throughput.max_element().clamp(0.05, 0.95);
                if rng.f32() >= q {
                    break;
                }
                throughput /= q;
            }
        }
        clamp_radiance(radiance, self.clamp)
    }

    /// Next-event estimation: one light, chosen by power, sampled directly.
    fn direct(&self, p: Vec3, n: Vec3, v: Vec3, material: &Material, rng: &mut Rng) -> Vec3 {
        if self.lights.is_empty() || self.light_total <= 0.0 {
            return Vec3::ZERO;
        }
        let pick = rng.f32() * self.light_total;
        let light = self
            .lights
            .iter()
            .find(|light| light.cdf >= pick)
            .unwrap_or_else(|| self.lights.last().unwrap());
        let inv_pdf = self.light_total / light.weight.max(1e-6);
        let nv = n.dot(v).max(1e-4);
        let alpha = alpha_of(material.roughness);
        let f0 = Vec3::splat(0.04).lerp(material.albedo, material.metallic);

        // Radiance arriving from the light and the geometric term, per kind.
        let (wi, li, distance) = match &light.kind {
            PreparedLightKind::Point { radius } => {
                // A sphere light: sample its disk as seen from p, so the
                // highlight has a real size instead of a delta spike.
                let to_center = light.at - p;
                let center_distance = to_center.length().max(1e-4);
                let axis = to_center / center_distance;
                let (t, b) = sampling::onb(axis);
                let disk = radius.min(center_distance * 0.5) * rng.f32().max(0.0).sqrt();
                let phi = TAU * rng.f32();
                let sample = light.at + (t * phi.cos() + b * phi.sin()) * disk;
                let to = sample - p;
                let distance = to.length().max(1e-4);
                let wi = to / distance;
                let cos_light = (-wi).dot(axis).max(0.0);
                // A Lambertian emitter of power P over a sphere of area
                // 4 pi R^2: radiance P / (4 pi^2 R^2); times the disk area
                // pi R^2 that is P / (4 pi).
                let irradiance = light.power / (4.0 * PI) * (cos_light / (distance * distance));
                (wi, light.color * irradiance, distance)
            }
            PreparedLightKind::Area { edge_u, edge_v, normal } => {
                let sample = light.at
                    + *edge_u * (rng.f32() - 0.5)
                    + *edge_v * (rng.f32() - 0.5);
                let to = sample - p;
                let distance = to.length().max(1e-4);
                let wi = to / distance;
                let cos_light = (-wi).dot(*normal);
                if cos_light <= 0.0 {
                    return Vec3::ZERO;
                }
                // A Lambertian emitter: radiance P / (pi A); the 1/A of the
                // area pdf cancels it, leaving P / pi.
                let li = light.color
                    * (light.power / PI)
                    * (cos_light / (distance * distance));
                (wi, li, distance)
            }
            PreparedLightKind::Sun => (light.dir, light.color * light.power, f32::INFINITY),
        };
        let cos_surface = n.dot(wi);
        if cos_surface <= 0.0 {
            return Vec3::ZERO;
        }
        let origin = p + n * self.bias(p);
        let blocked = if distance.is_finite() {
            self.bvh.occluded(origin, wi, distance - self.bias(p) * 2.0)
        } else {
            self.bvh.occluded(origin, wi, 1e30)
        };
        if blocked {
            return Vec3::ZERO;
        }

        // Diffuse plus microfacet specular at the light direction.
        let mut brdf = Vec3::ZERO;
        if material.metallic < 1.0 {
            brdf += material.albedo * ((1.0 - material.metallic) / PI);
        }
        let h = (v + wi).normalize_or_zero();
        if h != Vec3::ZERO {
            let nh = n.dot(h).max(1e-4);
            let nl = cos_surface.max(1e-4);
            let vh = v.dot(h).max(0.0);
            let fresnel = sampling::schlick(f0, vh);
            let d = sampling::ggx_d(nh, alpha);
            let g = sampling::smith_g2(nv, nl, alpha);
            brdf += fresnel * (d * g / (4.0 * nv * nl));
        }
        let contribution = brdf * li * cos_surface * inv_pdf;
        if self.clamp > 0.0 { clamp_radiance(contribution, self.clamp) } else { contribution }
    }

    fn render(&self) -> Image {
        let rows: Vec<Vec<Vec3>> = (0..self.height)
            .into_par_iter()
            .map(|y| {
                (0..self.width)
                    .map(|x| self.pixel(x, y))
                    .collect::<Vec<Vec3>>()
            })
            .collect();
        let mut pixels = Vec::with_capacity(self.width * self.height);
        for row in rows {
            pixels.extend(row);
        }
        Image { width: self.width, height: self.height, pixels }
    }

    fn pixel(&self, x: usize, y: usize) -> Vec3 {
        let mut sum = Vec3::ZERO;
        for sample in 0..self.spp.max(1) {
            let seed = mix_seed(self.seed, x as u64, y as u64, sample as u64);
            let mut rng = Rng::new(seed);
            let (jx, jy) = sampling::stratified(sample, self.spp.max(1), &mut rng);
            let px = ((x as f32 + jx) / self.width as f32) * 2.0 - 1.0;
            let py = 1.0 - ((y as f32 + jy) / self.height as f32) * 2.0;
            let ray = self.camera.ray(px, py);
            sum += self.trace(ray, &mut rng);
        }
        sum / self.spp.max(1) as f32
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

/// Render `meshes` with `scene`'s camera, lights, world and settings.
pub fn render_scene(scene: &Scene, meshes: &[MeshSource<'_>]) -> Image {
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

    let camera = prepare_camera(&scene.camera, lo, hi, aspect);

    // Materials and triangles: one material slot per mesh, plus the ground.
    let mut materials = Vec::new();
    let mut triangles = Vec::new();
    for mesh in meshes {
        let slot = materials.len() as u32;
        materials.push(Material::prepare(&mesh.surface));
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
            triangles.push(Triangle {
                v: [
                    mesh.geometry.positions[a],
                    mesh.geometry.positions[b],
                    mesh.geometry.positions[c],
                ],
                n: [normal(a), normal(b), normal(c)],
                material: slot,
            });
        }
    }

    // The ground: a big plane under the lowest part (or z = 0 with no parts).
    let ground_enabled = scene.ground.enabled && scene.settings.ground;
    if ground_enabled {
        let z = if has_bounds { lo.z - 1e-4 } else { -1e-4 };
        let extent = if has_bounds {
            ((hi - lo).length() * 30.0).max(10.0)
        } else {
            10.0
        };
        let slot = materials.len() as u32;
        materials.push(Material::prepare(&Surface {
            color: scene.ground.color,
            metallic: scene.ground.metallic,
            roughness: scene.ground.roughness,
            ..Surface::default()
        }));
        let corners = [
            Vec3::new(-extent, -extent, z),
            Vec3::new(extent, -extent, z),
            Vec3::new(extent, extent, z),
            Vec3::new(-extent, extent, z),
        ];
        for [a, b, c] in [[0, 1, 2], [0, 2, 3]] {
            triangles.push(Triangle {
                v: [corners[a], corners[b], corners[c]],
                n: [Vec3::Z; 3],
                material: slot,
            });
        }
    }

    // Lights: the script's, plus the world sun when it is on. A scene with
    // neither gets a default sun so an unlit script still renders.
    let mut lights: Vec<PreparedLight> = scene.lights.iter().map(prepare_light).collect();
    if scene.world.sun_strength > 0.0 {
        lights.push(prepare_light(&Light {
            kind: LightKind::Sun,
            dir: scene.world.sun_dir.normalize_or(Vec3::Z),
            color: scene.world.sun_color,
            power: scene.world.sun_strength,
            ..Light::default()
        }));
    }
    if lights.is_empty() {
        lights.push(prepare_light(&Light {
            kind: LightKind::Sun,
            dir: scene.world.sun_dir.normalize_or(Vec3::Z),
            color: scene.world.sun_color,
            power: 3.0,
            ..Light::default()
        }));
    }
    let mut total = 0.0;
    for light in &mut lights {
        total += light.weight;
        light.cdf = total;
    }

    let prepared = Prepared {
        bvh: Bvh::new(triangles),
        materials,
        lights,
        light_total: total,
        sky_top: sampling::srgb_to_linear(scene.world.top),
        sky_horizon: sampling::srgb_to_linear(scene.world.horizon),
        sky_bottom: sampling::srgb_to_linear(scene.world.bottom),
        sky_strength: scene.world.strength.max(0.0),
        camera,
        width,
        height,
        spp: scene.settings.spp.max(1),
        bounces: scene.settings.bounces.max(1),
        clamp: scene.settings.clamp,
        seed: scene.settings.seed,
        threads: scene.settings.threads,
    };

    match prepared.threads {
        0 => prepared.render(),
        n => rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .map(|pool| pool.install(|| prepared.render()))
            .unwrap_or_else(|_| prepared.render()),
    }
}

fn prepare_camera(camera: &Camera, lo: Vec3, hi: Vec3, aspect: f32) -> PreparedCamera {
    let center = (lo + hi) * 0.5;
    let radius = ((hi - lo).length() * 0.5).max(1e-3);
    let half = (camera.fov.clamp(1.0, 180.0)).to_radians() * 0.5;
    let (pos, target) = if camera.set {
        (camera.eye, camera.look)
    } else {
        let dir = Vec3::new(1.0, -1.35, 0.95).normalize();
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
    PreparedCamera { pos, fwd, right, up, tan_half: half.tan(), aspect }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom;

    fn simple_scene() -> Scene {
        let mut scene = Scene::default();
        scene.settings.width = 96;
        scene.settings.height = 64;
        scene.settings.spp = 6;
        scene.settings.bounces = 3;
        scene.camera =
            Camera { eye: Vec3::new(2.5, -2.5, 2.0), look: Vec3::new(0.0, 0.0, 0.4), fov: 40.0, set: true };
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

    #[test]
    fn auto_camera_frames_the_parts() {
        let camera = prepare_camera(&Camera::default(), Vec3::splat(-1.0), Vec3::splat(1.0), 0.5);
        assert!(camera.pos.length() > 1.0);
        assert!(camera.fwd.dot((Vec3::ZERO - camera.pos).normalize()) > 0.99);
        // A portrait frame fits the width: the same parts get further away
        // than in a landscape one, so everything still fits horizontally.
        let landscape = prepare_camera(&Camera::default(), Vec3::splat(-1.0), Vec3::splat(1.0), 2.0);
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
}
