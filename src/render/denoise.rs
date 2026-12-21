//! OIDN denoising of a finished frame: the linear HDR beauty plus the
//! first-hit albedo and normal guides, before any tonemapping.

use glam::Vec3;
use oidn::{Device, Quality, RayTracing};

use super::Image;

/// Which OIDN device filtered the image (reported by the CLI).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenoiseDevice {
    Cuda,
    Cpu,
}

impl DenoiseDevice {
    pub fn name(self) -> &'static str {
        match self {
            DenoiseDevice::Cuda => "CUDA",
            DenoiseDevice::Cpu => "CPU",
        }
    }
}

/// The OIDN quality for a still (`High`) or a preview (`Fast`).
pub fn quality_for(preview: bool) -> Quality {
    if preview { Quality::Fast } else { Quality::High }
}

/// Denoise `image` in place, in linear HDR before tonemapping.
///
/// Uses the CUDA device when one is available (much faster here), the CPU
/// otherwise. The albedo/normal guides must have been captured by the render
/// (`render(denoise=true)`).
pub fn denoise(image: &mut Image, quality: Quality) -> Result<DenoiseDevice, String> {
    if denoise_on(image, quality, DenoiseDevice::Cuda).is_ok() {
        return Ok(DenoiseDevice::Cuda);
    }
    denoise_on(image, quality, DenoiseDevice::Cpu)?;
    Ok(DenoiseDevice::Cpu)
}

/// Denoise on one specific device; the image is only touched on success.
pub fn denoise_on(image: &mut Image, quality: Quality, kind: DenoiseDevice) -> Result<(), String> {
    let aovs = image.aovs.as_ref().ok_or_else(|| {
        "denoise: the image has no albedo/normal guides (render with denoise=true)".to_string()
    })?;
    let device = match kind {
        DenoiseDevice::Cuda => Device::cuda(),
        DenoiseDevice::Cpu => Device::cpu(),
    }
    .map_err(|e| format!("OIDN {} device: {e}", kind.name()))?;
    let albedo: Vec<f32> = aovs.albedo.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
    let normal: Vec<f32> = aovs.normal.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
    let mut color: Vec<f32> = image.pixels.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
    let albedo = device.create_buffer(&albedo).map_err(|e| format!("OIDN: {e}"))?;
    let normal = device.create_buffer(&normal).map_err(|e| format!("OIDN: {e}"))?;
    RayTracing::try_new(&device)
        .map_err(|e| format!("OIDN: {e}"))?
        .hdr(true) // linear HDR radiance; sRGB is applied at display time
        .srgb(false)
        .image_dimensions(image.width, image.height)
        .albedo_normal_buffer(albedo, normal)
        .map_err(|e| format!("OIDN: {e}"))?
        .filter_quality(quality)
        .filter_in_place(&mut color)
        .map_err(|e| format!("OIDN: {e}"))?;
    image.pixels = color.chunks_exact(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom;
    use crate::render::{
        render_scene, Camera, Light, LightKind, MeshSource, Scene, Surface,
    };

    fn tiny_scene() -> Scene {
        let mut scene = Scene::default();
        scene.settings.width = 48;
        scene.settings.height = 32;
        scene.settings.spp = 8;
        scene.settings.bounces = 2;
        scene.settings.ground = false;
        // Capture the guides; the denoise call itself is made by the CLI.
        scene.settings.denoise = true;
        scene.camera = Camera {
            eye: Vec3::new(2.0, -2.0, 1.5),
            look: Vec3::ZERO,
            fov: 45.0,
            ..Camera::default()
        };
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
    fn denoise_smoke() {
        let scene = tiny_scene();
        let sphere = geom::sphere_mesh_rings(0.5, 16, 12);
        let meshes = [MeshSource {
            geometry: &sphere,
            surface: Surface { color: [0.8, 0.3, 0.3], roughness: 0.3, ..Surface::default() },
        }];
        let mut image = render_scene(&scene, &meshes);
        let (width, height) = (image.width, image.height);

        // The guides: albedo in [0, 1], finite normals in [-1, 1].
        let aovs = image.aovs.as_ref().expect("a denoise render captures the guides");
        assert_eq!(aovs.albedo.len(), width * height);
        assert_eq!(aovs.normal.len(), width * height);
        for a in &aovs.albedo {
            assert!(a.is_finite() && a.min_element() >= 0.0 && a.max_element() <= 1.0, "{a:?}");
        }
        for n in &aovs.normal {
            assert!(n.is_finite() && n.abs().max_element() <= 1.0 + 1e-5, "{n:?}");
        }

        let mean = |pixels: &[Vec3]| {
            pixels.iter().map(|p| (p.x + p.y + p.z) as f64).sum::<f64>()
                / (pixels.len().max(1) * 3) as f64
        };
        let before = image.pixels.clone();
        let before_mean = mean(&before);

        denoise_on(&mut image, Quality::High, DenoiseDevice::Cpu).expect("CPU denoise");

        assert!(image.pixels.iter().all(|p| p.is_finite() && p.min_element() >= 0.0));
        assert_ne!(image.pixels, before, "the filter changed nothing");
        let after_mean = mean(&image.pixels);
        assert!(
            (after_mean - before_mean).abs() < before_mean.max(0.01) * 0.2,
            "the filter moved the exposure: {before_mean} -> {after_mean}"
        );
    }

    #[test]
    fn denoise_needs_the_guides() {
        let mut image = Image {
            width: 4,
            height: 4,
            pixels: vec![Vec3::ONE; 16],
            alpha: None,
            aovs: None,
        };
        let error = denoise_on(&mut image, Quality::High, DenoiseDevice::Cpu).unwrap_err();
        assert!(error.contains("albedo/normal"), "{error}");
    }
}
