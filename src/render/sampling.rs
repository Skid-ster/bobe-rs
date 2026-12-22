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
        // The same state two warm-up steps reach, folded into one:
        // state = (inc + seed) * MULT + inc, with inc kept odd.
        const MULT: u64 = 6364136223846793005;
        const INC: u64 = (0xda3e_39cb_94b9_5bdb << 1) | 1;
        Rng { state: INC.wrapping_add(seed).wrapping_mul(MULT).wrapping_add(INC), inc: INC }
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
    stratified_cells(index, cells, rng)
}

/// `stratified` with the grid size already known, so a pixel rendering many
/// samples computes the square root once.
pub fn stratified_cells(index: usize, cells: usize, rng: &mut Rng) -> (f32, f32) {
    let cells = cells.max(1);
    let slot = index % (cells * cells);
    let (x, y) = (slot % cells, slot / cells);
    (
        (x as f32 + rng.f32()) / cells as f32,
        (y as f32 + rng.f32()) / cells as f32,
    )
}

/// Sobol samples are consumed in blocks of this many: each block is a fresh
/// Owen scramble of a full 64-point net. It is also the sequence's per-index
/// stride that keeps every index below the crate's 2^16-sample limit.
pub const QMC_BLOCK: usize = 64;

/// The sample count to actually render: whole 64-sample blocks above one
/// block. A partial block on top of full ones measured *worse* than dropping
/// it (96 spp: 27.09 dB vs 64 spp: 31.20 dB), so `--spp 96` renders 64 with a
/// warning. Counts up to one block are kept as given (`--preview`'s 8 spp).
pub fn guard_spp(spp: usize) -> usize {
    let spp = spp.max(1);
    if spp > QMC_BLOCK && spp % QMC_BLOCK != 0 { spp / QMC_BLOCK * QMC_BLOCK } else { spp }
}

/// Owen-scrambled Sobol, one dimension slot per decision.
///
/// Every call takes the next dimension whether the branch uses the value or
/// not, so a decision always lands on the same dimension no matter how the
/// path branches: the samples stay a net instead of drifting apart.
#[derive(Clone, Debug)]
pub struct Sampler {
    /// The per-pixel block's Owen scramble seed.
    scramble: u32,
    /// The sample's index inside its block, below `QMC_BLOCK`.
    index: u32,
    /// The next dimension to hand out.
    dim: u32,
    /// Four dimensions from `sample_4d` (identical values to four `sample`
    /// calls, computed with SIMD), served one at a time.
    cache: [f32; 4],
    cache_dim: u32,
}

impl Sampler {
    pub fn new(scramble: u32, index: u32) -> Self {
        Self { scramble, index, dim: 0, cache: [0.0; 4], cache_dim: u32::MAX }
    }

    /// One number in `[0, 1)`, from the next dimension slot.
    pub fn next(&mut self) -> f32 {
        let dim = self.dim;
        self.dim += 1;
        // The sequence has 256 dimensions. Past them, cycle through four with
        // a shifted seed (the crate's documented padding trick); only paths
        // with tens of bounces ever get there.
        if dim >= 256 {
            return sobol_burley::sample(self.index, dim % 4, self.scramble.wrapping_add(dim / 4));
        }
        if dim < self.cache_dim || dim >= self.cache_dim + 4 {
            self.cache_dim = dim & !3;
            self.cache = sobol_burley::sample_4d(self.index, self.cache_dim / 4, self.scramble);
        }
        self.cache[(dim - self.cache_dim) as usize]
    }

    /// The next two dimension slots, as a pair.
    pub fn pair(&mut self) -> (f32, f32) {
        (self.next(), self.next())
    }

    /// How many dimension slots have been consumed (for tests).
    pub fn dim(&self) -> u32 {
        self.dim
    }
}

/// Where a path's random numbers come from: the QMC [`Sampler`] in a render,
/// or the plain [`Rng`] in the measurement test that compares the two.
pub trait SampleSource {
    /// One number in `[0, 1)`.
    fn next(&mut self) -> f32;

    /// Two numbers in `[0, 1)`.
    fn pair(&mut self) -> (f32, f32) {
        (self.next(), self.next())
    }
}

impl SampleSource for Rng {
    fn next(&mut self) -> f32 {
        self.f32()
    }
}

impl SampleSource for Sampler {
    fn next(&mut self) -> f32 {
        Sampler::next(self)
    }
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

/// The solid-angle density of a direction `l` produced by
/// [`sample_ggx_vndf`] around `n` from `v`, with `h` the half vector
/// `normalize(v + l)`: the visible-normal density `D(h) G1(v) (v.h) / (n.v)`
/// over the reflection Jacobian `4 (v.h)`.
pub fn ggx_vndf_pdf(n: Vec3, v: Vec3, h: Vec3, l: Vec3, alpha: f32) -> f32 {
    let nv = n.dot(v);
    let nl = n.dot(l);
    let vh = v.dot(h);
    if nv <= 0.0 || nl <= 0.0 || vh <= 0.0 {
        return 0.0;
    }
    ggx_d(n.dot(h), alpha) * smith_g1(nv, alpha) / (4.0 * nv)
}

/// Brush frame of an anisotropic surface (Bob's): `t`, the rough direction,
/// runs around vertical faces (grooves run up them) and along x on flat tops
/// and bottoms; `bt` is the brush direction before projection (zero = the
/// default frame).
pub fn brush_frame(n: Vec3, bt: Vec3) -> (Vec3, Vec3) {
    let c = Vec3::Z.cross(n);
    let t = c + Vec3::new(0.3, 0.0, 0.0) * (1.0 - c.length() * 5.0).max(0.0);
    let projected = bt - n * bt.dot(n);
    let t = if projected.length() > 1e-9 { projected } else { t };
    let t = (t - n * t.dot(n)).normalize_or(Vec3::X);
    (t, n.cross(t))
}

/// Anisotropic GGX (Bob's `aniso_dg`): the normal distribution D(h) and Smith
/// G1(v), with alpha `a / asp` along the brush frame's `t` and `a * asp`
/// along `b`.
pub fn aniso_dg(n: Vec3, h: Vec3, v: Vec3, a: f32, asp: f32, bt: Vec3) -> (f32, f32) {
    let (t, b) = brush_frame(n, bt);
    let (ax, ay) = ((a / asp).min(1.0), a * asp);
    let (hx, hy, hz) = (h.dot(t) / ax, h.dot(b) / ay, n.dot(h));
    let k = hx * hx + hy * hy + hz * hz;
    let vz = n.dot(v);
    let (vx, vy) = (v.dot(t) * ax, v.dot(b) * ay);
    (
        1.0 / (PI * ax * ay * k * k + 1e-30),
        2.0 * vz / (vz + (vx * vx + vy * vy + vz * vz).sqrt()),
    )
}

/// An anisotropic GGX half-vector visible from `v` (Heitz's VNDF sampling
/// with `ax` along `t` and `ay` along `b`), Bob's `ggx_sample_vndf`.
#[allow(clippy::too_many_arguments)]
pub fn sample_ggx_vndf_aniso(
    n: Vec3,
    t: Vec3,
    b: Vec3,
    v: Vec3,
    ax: f32,
    ay: f32,
    u1: f32,
    u2: f32,
) -> Vec3 {
    let vh = Vec3::new(ax * v.dot(t), ay * v.dot(b), v.dot(n).max(1e-6)).normalize_or(Vec3::Z);
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = if lensq > 0.0 {
        Vec3::new(-vh.y, vh.x, 0.0) / lensq.sqrt()
    } else {
        Vec3::X
    };
    let t2 = vh.cross(t1);
    let r = u1.max(0.0).sqrt();
    let phi = TAU * u2;
    let p1 = r * phi.cos();
    let s = 0.5 * (1.0 + vh.z);
    let p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * r * phi.sin();
    let nh = t1 * p1
        + t2 * p2
        + vh * (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
    let ne = Vec3::new(ax * nh.x, ay * nh.y, nh.z.max(0.0)).normalize_or(Vec3::Z);
    (t * ne.x + b * ne.y + n * ne.z).normalize_or(n)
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

/// The Smith masking-shadowing for both directions of the Charlie sheen
/// distribution (Estevez & Kulla 2017, as in Filament).
pub fn charlie_vis(n_dot_v: f32, n_dot_l: f32) -> f32 {
    1.0 / (4.0 * (n_dot_l + n_dot_v - n_dot_l * n_dot_v) + 1e-6)
}

/// Charlie's normal distribution for the fabric sheen: `roughness` is the
/// fibre roughness (0 = a mirror-ish sheen, 1 = broad).
pub fn charlie_d(n_dot_h: f32, roughness: f32) -> f32 {
    let inv_r = 1.0 / roughness.max(1e-3);
    let sin2 = (1.0 - n_dot_h * n_dot_h).max(0.0);
    (2.0 + inv_r) * sin2.powf(0.5 * inv_r) / TAU
}

/// Exact dielectric Fresnel reflectance for unpolarized light. `cos_i` is the
/// angle of incidence (the cosine against the surface normal) and
/// `eta = eta_i / eta_t` the index ratio. One at or past total internal
/// reflection.
pub fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let cos_i = cos_i.clamp(0.0, 1.0);
    let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
    if sin2_t >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    // The s and p amplitudes, (eta_i cos_i - eta_t cos_t) over its sum with
    // cos_t = cos_t and eta = eta_i / eta_t.
    let rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    let rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    0.5 * (rs * rs + rp * rp)
}

/// Snell refraction of `dir` at a surface whose normal `n` is oriented
/// against `dir` (so `dir.n < 0`), with index ratio `eta = eta_i / eta_t`.
/// `None` on total internal reflection.
pub fn refract(dir: Vec3, n: Vec3, eta: f32) -> Option<Vec3> {
    let cos_i = (-dir.dot(n)).max(0.0);
    let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
    if sin2_t >= 1.0 {
        return None;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    Some((dir * eta + n * (eta * cos_i - cos_t)).normalize_or_zero())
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
    fn spp_guard_keeps_whole_blocks() {
        // One block or less: kept as asked (previews and quick tests).
        for spp in [1, 6, 8, 16, 32, 63, 64] {
            assert_eq!(guard_spp(spp), spp, "{spp}");
        }
        // A partial block on top of full ones is dropped.
        for (asked, kept) in [(65, 64), (80, 64), (96, 64), (100, 64), (127, 64), (128, 128), (129, 128), (192, 192)] {
            assert_eq!(guard_spp(asked), kept, "{asked}");
        }
    }

    #[test]
    fn sampler_matches_the_raw_sobol_sequence() {
        // The 4d cache must hand out exactly what per-dimension calls give.
        let mut sampler = Sampler::new(1234, 17);
        for dim in 0..12u32 {
            let expected = sobol_burley::sample(17, dim, 1234);
            assert_eq!(sampler.next(), expected, "dim {dim}");
        }
        assert_eq!(sampler.dim(), 12);
        // A different scramble decorrelates the pixels.
        let mut other = Sampler::new(1235, 17);
        assert_ne!(other.next(), Sampler::new(1234, 17).next());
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
    fn vndf_pdf_matches_the_sampler() {
        // Over the hemisphere, the integral of the VNDF direction pdf equals
        // the fraction of samples whose reflection stays above the surface:
        // estimate the integral by uniform quadrature and that fraction by
        // counting, and the two must agree.
        let n = Vec3::Z;
        let mut rng = Rng::new(21);
        for (v, alpha) in [
            (Vec3::Z, 0.3f32),
            (Vec3::new(0.6, 0.0, 0.8).normalize(), 0.2),
            (Vec3::new(0.9, 0.1, 0.3).normalize(), 0.5),
        ] {
            let count = 200_000;
            let mut sum = 0.0f64;
            let mut sum2 = 0.0f64;
            for _ in 0..count {
                let l = uniform_hemisphere(n, rng.f32(), rng.f32());
                let h = (v + l).normalize_or_zero();
                let value = (2.0 * PI as f64) * ggx_vndf_pdf(n, v, h, l, alpha) as f64;
                sum += value;
                sum2 += value * value;
            }
            let integral = sum / count as f64;
            let se = ((sum2 / count as f64 - integral * integral) / count as f64).sqrt();
            let accepted = (0..count)
                .filter(|_| {
                    let h = sample_ggx_vndf(n, v, alpha, rng.f32(), rng.f32());
                    let l = (-v).reflect(h);
                    l.z > 0.0
                })
                .count() as f64
                / count as f64;
            assert!(
                (integral - accepted).abs() < 5.0 * se + 1e-3,
                "{v:?} alpha {alpha}: integral {integral} vs accepted {accepted} (se {se})"
            );
        }
    }

    #[test]
    fn aniso_dg_is_isotropic_at_asp_one() {
        let n = Vec3::Z;
        let mut rng = Rng::new(31);
        for _ in 0..200 {
            let v = uniform_hemisphere(n, rng.f32(), rng.f32());
            let h = uniform_hemisphere(n, rng.f32(), rng.f32());
            let a = 0.02 + rng.f32() * 0.8;
            let (d, g1) = aniso_dg(n, h, v, a, 1.0, Vec3::new(0.3, 0.2, 0.0));
            let (d0, g10) = (ggx_d(n.dot(h), a), smith_g1(n.dot(v), a));
            assert!((d - d0).abs() < 1e-4 * d0.max(1.0), "{d} vs {d0}");
            assert!((g1 - g10).abs() < 1e-4, "{g1} vs {g10}");
        }
    }

    #[test]
    fn aniso_vndf_pdf_matches_the_sampler() {
        // As the isotropic test: the integral of the pdf over the hemisphere
        // (uniform quadrature) is the fraction of samples whose reflection
        // stays above the surface.
        let n = Vec3::Z;
        let mut rng = Rng::new(23);
        let brush = Vec3::new(0.2, 0.1, 0.0);
        for (v, a, asp) in [
            (Vec3::Z, 0.3f32, 0.5f32),
            (Vec3::new(0.6, 0.0, 0.8).normalize(), 0.2, 0.3),
            (Vec3::new(0.9, 0.1, 0.3).normalize(), 0.5, 0.7),
        ] {
            let (t, b) = brush_frame(n, brush);
            let (ax, ay) = ((a / asp).min(1.0), a * asp);
            let pdf = |v: Vec3, l: Vec3| -> f32 {
                if n.dot(l) <= 0.0 {
                    return 0.0;
                }
                let h = (v + l).normalize_or_zero();
                if h == Vec3::ZERO || v.dot(h) <= 0.0 {
                    return 0.0;
                }
                let (d, g1) = aniso_dg(n, h, v, a, asp, brush);
                d * g1 / (4.0 * n.dot(v).max(1e-4))
            };
            let count = 100_000;
            let mut sum = 0.0f64;
            let mut sum2 = 0.0f64;
            for _ in 0..count {
                let l = uniform_hemisphere(n, rng.f32(), rng.f32());
                let value = (2.0 * PI as f64) * pdf(v, l) as f64;
                sum += value;
                sum2 += value * value;
            }
            let integral = sum / count as f64;
            let se = ((sum2 / count as f64 - integral * integral) / count as f64).sqrt();
            let accepted = (0..count)
                .filter(|_| {
                    let h = sample_ggx_vndf_aniso(
                        n,
                        t,
                        b,
                        v,
                        ax,
                        ay,
                        rng.f32(),
                        rng.f32(),
                    );
                    ((-v).reflect(h)).z > 0.0
                })
                .count() as f64
                / count as f64;
            assert!(
                (integral - accepted).abs() < 5.0 * se + 1e-3,
                "{v:?} a {a} asp {asp}: integral {integral} vs accepted {accepted} (se {se})"
            );
        }
    }

    #[test]
    fn charlie_sheen_is_a_normalized_ndf() {
        // 2 pi * the integral of D(u) u du over the hemisphere is 1.
        for roughness in [0.2f32, 0.5, 1.0] {
            let steps = 20_000;
            let mut sum = 0.0f64;
            for i in 0..steps {
                let u = (i as f32 + 0.5) / steps as f32;
                sum += (charlie_d(u, roughness) * u) as f64;
            }
            let integral = sum / steps as f64 * 2.0 * std::f64::consts::PI;
            assert!((integral - 1.0).abs() < 1e-3, "roughness {roughness}: {integral}");
        }
    }

    #[test]
    fn dielectric_fresnel_is_right_at_the_landmarks() {
        // Normal incidence at the air/glass interface: ((1 - 1.5) / 2.5)^2.
        let f = fresnel_dielectric(1.0, 1.0 / 1.5);
        assert!((f - 0.04).abs() < 1e-6, "{f}");
        // An index-matched interface reflects nothing, at any angle.
        assert!(fresnel_dielectric(0.7, 1.0) < 1e-12);
        // Inside glass past the critical angle (sin c = 1/1.5, cos c = 0.745):
        // total internal reflection.
        assert_eq!(fresnel_dielectric(0.5, 1.5), 1.0);
        assert!(fresnel_dielectric(0.9, 1.5) < 1.0);
        // Fresnel reflectance grows toward grazing (cos shrinking to zero).
        let mut previous = 0.0;
        for i in (1..=10).rev() {
            let f = fresnel_dielectric(i as f32 / 10.0, 1.0 / 1.5);
            assert!(f >= previous - 1e-7, "not monotone at {i}: {f} < {previous}");
            previous = f;
        }
    }

    #[test]
    fn refraction_follows_snell_and_reflects_internally() {
        let n = Vec3::Z;
        // Air into glass at 45 degrees: sin(t) = sin(45) / 1.5.
        let dir = Vec3::new(1.0, 0.0, -1.0).normalize();
        let out = refract(dir, n, 1.0 / 1.5).expect("no tir entering");
        let expected = (std::f32::consts::FRAC_1_SQRT_2 / 1.5).asin();
        assert!((out.z.abs() - expected.cos()).abs() < 1e-4, "{out:?}");
        assert!((out.x - expected.sin()).abs() < 1e-4, "{out:?}");
        // Index matched: straight through.
        let same = refract(dir, n, 1.0).unwrap();
        assert!((same - dir).length() < 1e-5);
        // Inside glass at 60 degrees from the normal (past the 41.8 degree
        // critical angle) there is no refracted ray.
        let inside = Vec3::new(0.866, 0.0, -0.5).normalize();
        assert!(refract(inside, n, 1.5).is_none());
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
