//! Sampling for the path tracer: a small deterministic RNG, stratified
//! pixel samples, hemisphere directions and the GGX half-vector.

use glam::Vec3;

pub const PI: f32 = std::f32::consts::PI;
pub const TAU: f32 = std::f32::consts::TAU;

/// PCG32: small, fast and deterministic, so a render is reproducible from its
/// seed no matter how the pixels are split across threads.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
    inc: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng { state: 0, inc: (0xda3e_39cb_94b9_5bdb << 1) | 1 };
        rng.next_u32();
        rng.state = rng.state.wrapping_add(seed);
        rng.next_u32();
        rng
    }

    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(6364136223846793005).wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// A float in `[0, 1)`.
    pub fn f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    pub fn pair(&mut self) -> (f32, f32) {
        (self.f32(), self.f32())
    }
}

/// Two numbers in `[0, 1)`, each inside its own cell of a square grid: sample
/// `index` of `spp` gets a different stratum, so a pixel's samples are spread
/// out instead of clumping.
pub fn stratified(index: usize, spp: usize, rng: &mut Rng) -> (f32, f32) {
    let cells = (spp as f64).sqrt().ceil().max(1.0) as usize;
    let slot = index % (cells * cells);
    let (x, y) = (slot % cells, slot / cells);
    (
        (x as f32 + rng.f32()) / cells as f32,
        (y as f32 + rng.f32()) / cells as f32,
    )
}

/// Two unit vectors perpendicular to `n` (Duff et al.), so `n` itself can be
/// the third axis of a right-handed frame.
pub fn onb(n: Vec3) -> (Vec3, Vec3) {
    let sign = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    (
        Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x),
        Vec3::new(b, sign + n.y * n.y * a, -n.y),
    )
}

/// A direction around `n`, distributed as `cos(theta) / pi` (the Lambertian
/// density): `u1` picks the cosine, `u2` the turn.
pub fn cosine_hemisphere(n: Vec3, u1: f32, u2: f32) -> Vec3 {
    let r = u1.max(0.0).sqrt();
    let phi = TAU * u2;
    let z = (1.0 - u1).max(0.0).sqrt();
    let (t, b) = onb(n);
    t * (r * phi.cos()) + b * (r * phi.sin()) + n * z
}

/// A direction uniformly over the hemisphere around `n`.
pub fn uniform_hemisphere(n: Vec3, u1: f32, u2: f32) -> Vec3 {
    let z = u1;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = TAU * u2;
    let (t, b) = onb(n);
    t * (r * phi.cos()) + b * (r * phi.sin()) + n * z
}

/// A GGX half-vector around `n` for perceptual roughness `alpha` (already
/// squared from roughness), importance-sampled from `D(h) * cos(theta_h)`.
pub fn sample_ggx(n: Vec3, alpha: f32, u1: f32, u2: f32) -> Vec3 {
    let a2 = alpha * alpha;
    let phi = TAU * u2;
    let cos_theta = ((1.0 - u1) / (1.0 + (a2 - 1.0) * u1)).max(0.0).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let (t, b) = onb(n);
    (t * (sin_theta * phi.cos()) + b * (sin_theta * phi.sin()) + n * cos_theta)
        .normalize_or_zero()
}

/// A GGX half-vector sampled from the distribution of *visible* normals
/// (Heitz), with `v` the direction toward the viewer. This keeps the weight
/// bounded at grazing angles, where plain NDF sampling fires off huge values.
pub fn sample_ggx_vndf(n: Vec3, v: Vec3, alpha: f32, u1: f32, u2: f32) -> Vec3 {
    let (t, b) = onb(n);
    // The local frame has n = +Z.
    let v_local = Vec3::new(v.dot(t), v.dot(b), v.dot(n));
    let vh = Vec3::new(alpha * v_local.x, alpha * v_local.y, v_local.z).normalize_or(Vec3::Z);
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = if lensq > 1e-12 {
        Vec3::new(-vh.y, vh.x, 0.0) / lensq.sqrt()
    } else {
        Vec3::X
    };
    let t2 = vh.cross(t1);
    let r = u1.max(0.0).sqrt();
    let phi = TAU * u2;
    let p1 = r * phi.cos();
    let p2 = r * phi.sin();
    let s = 0.5 * (1.0 + vh.z);
    let p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * p2;
    let nh = p1 * t1 + p2 * t2 + (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt() * vh;
    let nh = Vec3::new(alpha * nh.x, alpha * nh.y, nh.z.max(1e-6)).normalize_or(Vec3::Z);
    (t * nh.x + b * nh.y + n * nh.z).normalize_or(n)
}

/// The GGX/Trowbridge-Reitz normal distribution.
pub fn ggx_d(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let c = n_dot_h.max(0.0);
    let d = c * c * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d)
}

/// Smith masking-shadowing for one direction (Schlick-GGX with the height
/// correlated k = alpha / 2... the standard GGX k = alpha^2 / 2 form).
pub fn smith_g1(n_dot_v: f32, alpha: f32) -> f32 {
    let c = n_dot_v.max(0.0);
    let a2 = alpha * alpha;
    let g = c / (c + (a2 + (1.0 - a2) * c * c).max(1e-6).sqrt());
    2.0 * g
}

/// Height-correlated Smith masking-shadowing for both directions.
pub fn smith_g2(n_dot_v: f32, n_dot_l: f32, alpha: f32) -> f32 {
    let nv = n_dot_v.max(0.0);
    let nl = n_dot_l.max(0.0);
    let a2 = alpha * alpha;
    let gv = nl * (a2 + (1.0 - a2) * nv * nv).max(1e-12).sqrt();
    let gl = nv * (a2 + (1.0 - a2) * nl * nl).max(1e-12).sqrt();
    2.0 * nv * nl / (gv + gl).max(1e-12)
}

/// Schlick's Fresnel: the reflectance between `f0` at normal incidence and 1
/// at grazing.
pub fn schlick(f0: Vec3, cos_theta: f32) -> Vec3 {
    let m = 1.0 - cos_theta.max(0.0);
    let m2 = m * m;
    let m5 = m2 * m2 * m;
    f0 + (Vec3::ONE - f0) * m5
}

/// The linear colour of an sRGB triple, as the renderer works in radiance.
pub fn srgb_to_linear(color: [f32; 3]) -> Vec3 {
    let channel = |c: f32| {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    Vec3::new(channel(color[0]), channel(color[1]), channel(color[2]))
}

/// The sRGB triple of a linear colour, clamped for display.
pub fn linear_to_srgb(color: Vec3) -> [f32; 3] {
    let channel = |c: f32| {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
    };
    [channel(color.x), channel(color.y), channel(color.z)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_deterministic_and_in_range() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..1000 {
            let (x, y) = (a.f32(), b.f32());
            assert_eq!(x, y);
            assert!((0.0..1.0).contains(&x), "{x}");
        }
        let mut c = Rng::new(43);
        assert_ne!(c.f32(), Rng::new(42).f32());
    }

    #[test]
    fn cosine_hemisphere_is_cosine_distributed() {
        // With density cos/pi: E[z] = 2/3, E[z^2] = 1/2 and E[x] = E[y] = 0.
        let n = Vec3::new(0.0, 0.0, 1.0);
        let mut rng = Rng::new(7);
        let count = 100_000;
        let (mut z, mut z2, mut x, mut y) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for _ in 0..count {
            let d = cosine_hemisphere(n, rng.f32(), rng.f32());
            assert!((d.length() - 1.0).abs() < 1e-4, "{d:?}");
            assert!(d.z >= -1e-6, "{d:?}");
            z += d.z as f64;
            z2 += (d.z * d.z) as f64;
            x += d.x as f64;
            y += d.y as f64;
        }
        let count = count as f64;
        assert!((z / count - 2.0 / 3.0).abs() < 0.002, "mean z {}", z / count);
        assert!((z2 / count - 0.5).abs() < 0.003, "mean z^2 {}", z2 / count);
        assert!((x / count).abs() < 0.005, "mean x {}", x / count);
        assert!((y / count).abs() < 0.005, "mean y {}", y / count);
    }

    #[test]
    fn hemisphere_sampling_integrates_to_pi() {
        // The solid-angle integral of cos over the hemisphere is pi. With
        // uniform hemisphere samples (density 1/2pi) the estimator is
        // mean(2 pi cos), whose expectation is pi.
        let n = Vec3::new(0.0, 0.0, 1.0);
        let mut rng = Rng::new(11);
        let count = 200_000;
        let mut sum = 0.0f64;
        for _ in 0..count {
            let d = uniform_hemisphere(n, rng.f32(), rng.f32());
            assert!((d.length() - 1.0).abs() < 1e-4);
            sum += (2.0 * PI * d.z) as f64;
        }
        let mean = sum / count as f64;
        assert!((mean - std::f64::consts::PI).abs() < 0.01, "estimated pi {mean}");
    }

    #[test]
    fn stratified_samples_cover_the_cells() {
        let mut rng = Rng::new(3);
        // spp 16: a 4x4 grid, each sample in its own cell.
        let mut cells = std::collections::HashSet::new();
        for i in 0..16 {
            let (x, y) = stratified(i, 16, &mut rng);
            let cell = ((x * 4.0) as usize, (y * 4.0) as usize);
            assert!(cells.insert(cell), "cell {cell:?} twice");
            assert!((0.0..1.0).contains(&x) && (0.0..1.0).contains(&y));
        }
        assert_eq!(cells.len(), 16);
    }

    #[test]
    fn ggx_half_vectors_point_above_the_surface() {
        let n = Vec3::Z;
        let mut rng = Rng::new(5);
        for alpha in [0.05, 0.3, 0.8] {
            let mut mean_cos = 0.0f64;
            for _ in 0..10_000 {
                let h = sample_ggx(n, alpha, rng.f32(), rng.f32());
                assert!(h.z > 0.0, "{h:?}");
                assert!((h.length() - 1.0).abs() < 1e-4);
                mean_cos += h.z as f64;
            }
            // A rougher surface scatters wider: the mean cosine shrinks.
            let mean = mean_cos / 10_000.0;
            assert!(mean > 0.0 && mean < 1.0, "alpha {alpha}: {mean}");
        }
    }

    #[test]
    fn vndf_sampling_stays_on_the_hemisphere_at_grazing_angles() {
        let n = Vec3::Z;
        let mut rng = Rng::new(9);
        let alpha = 0.2;
        // A view almost along the surface: plain NDF sampling misbehaves
        // here, the visible-normal distribution does not.
        let v = Vec3::new(1.0, 0.0, 0.02).normalize();
        let mut sum = Vec3::ZERO;
        let count = 20_000;
        for _ in 0..count {
            let h = sample_ggx_vndf(n, v, alpha, rng.f32(), rng.f32());
            assert!(h.z > 0.0, "{h:?}");
            assert!((h.length() - 1.0).abs() < 1e-4);
            // The reflected direction of a valid half vector is above the
            // surface often; the half vector itself always is.
            sum += h;
        }
        let mean = sum / count as f32;
        assert!(mean.z > 0.5, "half vectors lean toward the normal: {mean:?}");
    }

    #[test]
    fn srgb_round_trips() {
        for c in [[0.0, 0.5, 1.0], [0.25, 0.75, 0.1]] {
            let linear = srgb_to_linear(c);
            let back = linear_to_srgb(linear);
            for i in 0..3 {
                assert!((back[i] - c[i]).abs() < 1e-4, "{c:?} -> {back:?}");
            }
        }
    }
}
