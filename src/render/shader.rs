//! Bob's procedural material shaders (`shader(...)` or `mat(shader=...)`):
//! value-noise patterns in object space that recolour a surface between two
//! colours, jitter its roughness and tilt its normal by the pattern's bump.
//!
//! Ported from Bob's `render.rt` (`pattern`, `eval_material`, `planks`). The
//! patterns live in the part's own space (the hit point minus the part's
//! centre), so they stick to the part as it moves.

use glam::Vec3;

/// The procedural pattern kinds, Bob's SH_ constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Checker,
    Noise,
    Marble,
    Wood,
    Gradient,
    Brick,
    Voronoi,
    Wave,
    Stripes,
    Alpine,
    Windows,
    Ripple,
    /// A name Bob has no pattern for: it shades with the base colour only.
    Other,
}

impl Kind {
    /// The kind of a shader name: `None` for the empty name (no shader),
    /// [`Kind::Other`] for a name without a pattern.
    pub fn from_name(name: &str) -> Option<Self> {
        let kind = match name.to_ascii_lowercase().as_str() {
            "" => return None,
            "checker" => Kind::Checker,
            "noise" => Kind::Noise,
            "marble" => Kind::Marble,
            "wood" => Kind::Wood,
            "gradient" => Kind::Gradient,
            "brick" => Kind::Brick,
            "voronoi" => Kind::Voronoi,
            "wave" => Kind::Wave,
            "stripes" => Kind::Stripes,
            "alpine" => Kind::Alpine,
            "windows" => Kind::Windows,
            "ripple" => Kind::Ripple,
            _ => Kind::Other,
        };
        Some(kind)
    }
}

/// A material's procedural shader: the pattern, its second colour (linear),
/// its scale (pattern cells per metre) and the parameters the special
/// patterns read (`lit`, `snow`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shader {
    pub kind: Kind,
    pub color2: Vec3,
    pub scale: f32,
    pub lit: f32,
    pub snow: f32,
}

/// Everything a pattern shades from: the hit in part space (`p`, the point
/// minus the part's centre), its normal and view direction, the part's half
/// height (the gradient's span), the pattern settings, the base material and
/// the ray footprint in metres (how much of the pattern one pixel covers).
pub struct Input {
    pub shader: Shader,
    pub p: Vec3,
    pub n: Vec3,
    pub dir: Vec3,
    pub origin: Vec3,
    pub half_height: f32,
    pub bump: f32,
    pub color: Vec3,
    pub roughness: f32,
    pub metallic: f32,
    /// The emissive colour (linear) and its strength, kept apart because the
    /// windows pattern tints one by the other.
    pub emissive: Vec3,
    pub emission_strength: f32,
    pub footprint: f32,
}

/// The shaded surface: colour, roughness, metallic, emission and normal.
pub struct Output {
    pub color: Vec3,
    pub roughness: f32,
    pub metallic: f32,
    pub emission: Vec3,
    pub normal: Vec3,
}

fn hash3(x: i64, y: i64, z: i64) -> f32 {
    let mut h = (x
        .wrapping_mul(73856093)
        ^ y.wrapping_mul(19349663)
        ^ z.wrapping_mul(83492791)) as u64;
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^= h >> 33;
    (h & 0xFFFFFF) as f32 / 16777216.0
}

fn smooth_t(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Value noise and its gradient at `p`.
fn value_noise(p: Vec3) -> (f32, Vec3) {
    let xi = p.x.floor();
    let yi = p.y.floor();
    let zi = p.z.floor();
    let (tx, ty, tz) = (p.x - xi, p.y - yi, p.z - zi);
    let (fx, fy, fz) = (smooth_t(tx), smooth_t(ty), smooth_t(tz));
    let (x, y, z) = (xi as i64, yi as i64, zi as i64);
    let c000 = hash3(x, y, z);
    let c100 = hash3(x + 1, y, z);
    let c010 = hash3(x, y + 1, z);
    let c110 = hash3(x + 1, y + 1, z);
    let c001 = hash3(x, y, z + 1);
    let c101 = hash3(x + 1, y, z + 1);
    let c011 = hash3(x, y + 1, z + 1);
    let c111 = hash3(x + 1, y + 1, z + 1);
    let k1 = c100 - c000;
    let k2 = c010 - c000;
    let k3 = c001 - c000;
    let k4 = c110 - c010 - k1;
    let k5 = c011 - c001 - k2;
    let k6 = c101 - c001 - k1;
    let k7 = c111 - c011 - c101 + c001 - k4;
    let v = c000
        + k1 * fx
        + k2 * fy
        + k3 * fz
        + k4 * fx * fy
        + k5 * fy * fz
        + k6 * fz * fx
        + k7 * fx * fy * fz;
    let g = Vec3::new(
        6.0 * tx * (1.0 - tx) * (k1 + k4 * fy + k6 * fz + k7 * fy * fz),
        6.0 * ty * (1.0 - ty) * (k2 + k4 * fx + k5 * fz + k7 * fx * fz),
        6.0 * tz * (1.0 - tz) * (k3 + k5 * fy + k6 * fx + k7 * fx * fy),
    );
    (v, g)
}

/// Fractal noise in [0, 1] and its gradient.
pub(crate) fn fbm_d(p: Vec3, octaves: usize) -> (f32, Vec3) {
    let mut sum = 0.0;
    let mut gradient = Vec3::ZERO;
    let mut amplitude = 0.5;
    let mut frequency = 1.0;
    let mut q = p;
    for _ in 0..octaves {
        let (v, dv) = value_noise(q);
        sum += amplitude * v;
        gradient += dv * (amplitude * frequency);
        q = q * 2.03 + Vec3::new(1.7, 9.2, 3.1);
        amplitude *= 0.5;
        frequency *= 2.03;
    }
    let k = 1.0 / (1.0 - 2.0 * amplitude);
    (sum * k, gradient * k)
}

/// Fractal noise in [0, 1].
pub(crate) fn fbm(p: Vec3, octaves: usize) -> f32 {
    let mut sum = 0.0;
    let mut amplitude = 0.5;
    let mut q = p;
    for _ in 0..octaves {
        sum += amplitude * value_noise(q).0;
        q = q * 2.03 + Vec3::new(1.7, 9.2, 3.1);
        amplitude *= 0.5;
    }
    sum * (1.0 / (1.0 - 2.0 * amplitude))
}

fn voronoi(p: Vec3) -> f32 {
    let (xi, yi, zi) = (p.x.floor() as i64, p.y.floor() as i64, p.z.floor() as i64);
    let mut best = 1e9f32;
    for dx in -1..=1 {
        for dy in -1..=1 {
            for dz in -1..=1 {
                let (cx, cy, cz) = (xi + dx, yi + dy, zi + dz);
                let feature = Vec3::new(
                    cx as f32 + hash3(cx, cy, cz),
                    cy as f32 + hash3(cy, cz, cx + 7),
                    cz as f32 + hash3(cz, cx, cy + 13),
                );
                best = best.min(feature.distance(p));
            }
        }
    }
    best.clamp(0.0, 1.0)
}

/// Mortar lines of the brick pattern, in pattern space.
fn mortar(q: Vec3) -> bool {
    let row = q.z.floor();
    let offset = if (row as i64).rem_euclid(2) == 0 { 0.0 } else { 0.5 };
    let bx = q.x * 0.5 + offset;
    let by = q.y * 0.5 + offset;
    let m = 0.06;
    bx - bx.floor() < m || q.z - row < m * 2.0 || (by - by.floor() < m && q.y.abs() > 1e-9)
}

/// Scalar pattern in [0, 1], Bob's `pattern`.
fn pattern(kind: Kind, p: Vec3, scale: f32) -> f32 {
    // The tiny offset keeps faces lying exactly on a cell boundary (the
    // ground plane at z = 0) from flickering between two cells.
    let q = p * scale + Vec3::splat(1.234e-4);
    match kind {
        Kind::Checker => {
            let s = (q.x.floor() + q.y.floor() + q.z.floor()) as i64;
            if s.rem_euclid(2) == 0 { 0.0 } else { 1.0 }
        }
        Kind::Noise => fbm(q, 5),
        Kind::Marble => {
            // Thin dark veins where the turbulent phase crosses zero.
            let t = q.x * 0.6 + q.z * 0.4 + 6.0 * fbm(q * 0.8, 6);
            (1.0 - t.sin().abs()).powi(6) * 0.85 + 0.15 * fbm(q * 3.0, 3)
        }
        Kind::Wood => {
            // Rings around an axis along x, offset from the part: boards
            // show long flat-sawn grain instead of a target pattern.
            let r = ((q.y + 3.7) * (q.y + 3.7) + (q.z * 1.6 + 2.3) * (q.z * 1.6 + 2.3)).sqrt()
                + 0.5 * fbm(q * Vec3::new(0.15, 0.8, 0.8), 4)
                + 0.1 * fbm(q * 0.6, 2);
            let f = r * 3.0;
            let ring = f - f.floor();
            // Even earlywood with a thin dark latewood line near the end of each
            // ring, and fine streaks along the grain.
            let late = (1.0 - (ring - 0.82).abs() / 0.1).clamp(0.0, 1.0);
            let streak = fbm(q * Vec3::new(0.4, 12.0, 12.0), 3);
            late * late * 0.75 + 0.25 * streak
        }
        Kind::Brick => {
            if mortar(q) {
                1.0
            } else {
                0.15 * fbm(q * 3.0, 3)
            }
        }
        Kind::Voronoi => voronoi(q),
        Kind::Wave => 0.5 + 0.5 * (q.x * 2.0 + 2.0 * fbm(q * 0.5, 3)).sin(),
        Kind::Stripes => {
            let s = q.z.floor() as i64;
            if s.rem_euclid(2) == 0 { 0.0 } else { 1.0 }
        }
        _ => 0.0,
    }
}

/// Floor boards `w` wide along x, 7 times as long, rows staggered: each board
/// shifts the grain (returned point) and its tone; joints are thin dark lines
/// blended over the pixel footprint.
fn planks(p: Vec3, w: f32, footprint: f32) -> (Vec3, f32, f32) {
    let len = w * 7.0;
    let j = (p.y / w).floor();
    let u = p.x / len + hash3(j as i64, 3, 11);
    let h = hash3(u.floor() as i64, j as i64, 5);
    let (fy, fx) = ((p.y / w - j) * w, (u - u.floor()) * len);
    let e = fy.min(w - fy).min(fx.min(len - fx));
    let h7 = h * 7.0;
    (
        p + Vec3::new(h * 40.0, (h7 - h7.floor()) * 4.0, h),
        0.8 + 0.35 * h,
        1.0 - smooth_range(0.0008, 0.0008 + footprint + 1e-4, e),
    )
}

pub(crate) fn smooth_range(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `q` turned by a fixed rotation, so noise lattices run off the axes of flat
/// faces (Bob's `turn`).
pub(crate) fn turn(q: Vec3) -> Vec3 {
    Vec3::new(
        0.8 * q.y + 0.6 * q.z,
        0.36 * q.y - 0.8 * q.x - 0.48 * q.z,
        0.64 * q.z - 0.6 * q.x - 0.48 * q.y,
    )
}

/// The transpose of [`turn`]: the chain rule for the gradient of a function
/// of `turn(q)`.
pub(crate) fn turn_gradient(g: Vec3) -> Vec3 {
    Vec3::new(
        -0.8 * g.y - 0.6 * g.z,
        0.8 * g.x + 0.36 * g.y - 0.48 * g.z,
        0.6 * g.x - 0.48 * g.y + 0.64 * g.z,
    )
}

/// Shade one hit with its procedural shader, Bob's `eval_material`.
pub fn eval(input: &Input) -> Output {
    let shader = input.shader;
    let kind = shader.kind;
    let n = input.n;
    let mut p = input.p;
    let (mut plank_tone, mut gap) = (1.0, 0.0);
    if shader.snow > 0.0 && kind == Kind::Wood {
        (p, plank_tone, gap) = planks(p, shader.snow, input.footprint);
    }
    let q = p * shader.scale + Vec3::splat(1.234e-4);
    let mut brick_stone = 0.0;
    let (s, gradient) = match kind {
        Kind::Gradient => (
            (0.5 + 0.5 * p.z / input.half_height.max(1e-9)).clamp(0.0, 1.0),
            Vec3::ZERO,
        ),
        Kind::Noise | Kind::Alpine => {
            if input.bump > 0.0 {
                fbm_d(q, 5)
            } else {
                (fbm(q, 5), Vec3::ZERO)
            }
        }
        Kind::Ripple => {
            if input.bump > 0.0 {
                // Water: wave crests run across the view, so slopes tilt toward
                // the eye and reflections stretch into long vertical streaks.
                let f = Vec3::new(input.dir.x, input.dir.y + 1e-9, 0.0).normalize();
                let side = Vec3::new(-f.y, f.x, 0.0);
                // Only level faces ripple, not the sides of a body of water.
                let (_, g) = fbm_d(Vec3::new(q.dot(f), q.dot(side) * 0.25, q.z), 4);
                (
                    0.0,
                    f * g.x + side * (g.y * 0.25) * n.z.abs(),
                )
            } else {
                (0.0, Vec3::ZERO)
            }
        }
        Kind::Brick => {
            if input.bump > 0.0 {
                let (v, g) = fbm_d(q * 3.0, 3);
                brick_stone = 0.15 * v;
                (if mortar(q) { 1.0 } else { brick_stone }, g * 0.45)
            } else {
                let v = fbm(q * 3.0, 3);
                brick_stone = 0.15 * v;
                (if mortar(q) { 1.0 } else { brick_stone }, Vec3::ZERO)
            }
        }
        _ => (pattern(kind, p, shader.scale), Vec3::ZERO),
    };
    let mut color = input.color.lerp(shader.color2, s) * (plank_tone * (1.0 - 0.8 * gap));
    let mut roughness = input.roughness + (0.9 - input.roughness) * gap;
    let mut metallic = input.metallic;
    let mut emission = input.emissive * input.emission_strength;
    if kind == Kind::Alpine {
        // Grass on gentle low ground, rock on steep faces, snow above the snow
        // line except where it is too steep to stay; the noise breaks up every
        // border.
        let line = if shader.snow != 0.0 {
            shader.snow
        } else {
            input.origin.z + input.half_height * 0.35
        };
        let rock = smooth_range(0.8, 0.62, n.z + (s - 0.5) * 0.3);
        let snow = smooth_range(-0.03, 0.03, (input.p.z - line) / input.half_height.max(1e-9) + (s - 0.5) * 0.2)
            * smooth_range(0.45, 0.65, n.z + (s - 0.5) * 0.2);
        let grain = fbm(q * 5.0, 3);
        color = (input.color * (0.7 + 0.6 * s))
            .lerp(shader.color2 * (0.6 + 0.8 * grain), rock)
            .lerp(Vec3::new(0.9, 0.92, 0.96), snow);
        roughness = 0.9 - 0.45 * snow;
    }
    if shader.lit > 0.0 {
        emission *= s;
    }
    if kind == Kind::Windows && n.z.abs() < 0.5 {
        // Bays of `scale` per metre on the walls: a floor slab, then a strip of
        // curtain glass with a mullion between bays. Offices are runs of 2 to 8
        // bays on one floor that are lit or dark together, a few floors lit end
        // to end. Seen from far away (the footprint spans a bay or a floor), the
        // pattern turns into its average: first the run, then the whole facade.
        let side = n.x.abs() > n.y.abs();
        let sc = shader.scale;
        let u = (if side { p.y } else { p.x }) * sc;
        let v = p.z * sc;
        let (fu, fv) = (u - u.floor(), v - v.floor());
        let (iu, iv) = (u.floor() as i64, v.floor() as i64);
        let f = (input.origin.x * 7.3
            + input.origin.y * 3.1
            + (if side { n.x } else { n.y * 2.0 }).signum() * 5.0) as i64;
        let lit = if shader.lit > 0.0 { shader.lit } else { 0.5 };
        let g = (u / (2.0 + 7.0 * hash3(iv, f, 7)).floor()).floor() as i64;
        let on = hash3(g, iv, f) < lit || hash3(iv, f, 3) < lit * 0.3;
        let hb = hash3(g, iv, f + 1);
        let bright = 0.15 + 0.85 * hb * hb * hb;
        let glass = fu > 0.1 && fu < 0.9 && fv > 0.3;
        let ga = 0.56;
        let a1 = smooth_range(0.3, 1.5, input.footprint * sc);
        let a2 = smooth_range(1.5, 6.0, input.footprint * sc);
        let hw = hash3(iu, iv, f);
        let e_det = if on && glass && hw > 0.1 {
            bright * (0.75 + 0.35 * fv) * (0.6 + 0.4 * hw)
        } else {
            0.0
        };
        let e_run = if on { bright * ga * 0.73 } else { 0.0 };
        let e = e_det + (e_run - e_det) * a1;
        let e = e + ((lit + (1.0 - lit) * lit * 0.3) * 0.36 * ga * 0.73 - e) * a2;
        let tint = Vec3::new(1.0, 0.72, 0.45).lerp(
            Vec3::new(0.82, 0.92, 1.0),
            0.7 * hash3(f, 1, 2) + 0.3 * hash3(g, iv, 5),
        );
        emission = input.emissive * tint * (input.emission_strength * e);
        let glass_share = if glass { 1.0 } else { 0.0 } * (1.0 - a1) + ga * a1;
        color = input.color.lerp(shader.color2, glass_share);
        metallic = metallic + (0.6 - metallic) * glass_share;
        roughness = roughness + (0.05 - roughness) * glass_share;
    }
    if kind == Kind::Marble || kind == Kind::Wood {
        roughness = (roughness + (s - 0.5) * 0.1).clamp(0.02, 1.0);
    }
    let mut normal = n;
    if input.bump > 0.0 {
        let e = 0.5 / shader.scale.max(1e-3) * 0.05;
        let g = if kind == Kind::Noise || kind == Kind::Alpine || kind == Kind::Ripple {
            gradient * shader.scale
        } else if kind == Kind::Brick {
            // Differences across the mortar edges, the stone linearised.
            let d = e * shader.scale;
            let at = |axis: Vec3| -> f32 {
                let qq = q + axis * d;
                ((if mortar(qq) { 1.0 } else { brick_stone + gradient.dot(axis) * d }) - s) / e
            };
            Vec3::new(at(Vec3::X), at(Vec3::Y), at(Vec3::Z))
        } else {
            Vec3::new(
                (pattern(kind, p + Vec3::X * e, shader.scale) - s) / e,
                (pattern(kind, p + Vec3::Y * e, shader.scale) - s) / e,
                (pattern(kind, p + Vec3::Z * e, shader.scale) - s) / e,
            )
        };
        let tangent = g - n * g.dot(n);
        normal = (n - tangent * (input.bump * 0.02 / shader.scale.max(1e-3) * shader.scale))
            .normalize_or(n);
    }
    Output { color, roughness: roughness.clamp(0.02, 1.0), metallic, emission, normal }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(kind: Kind, p: Vec3, n: Vec3) -> Input {
        Input {
            shader: Shader { kind, color2: Vec3::new(1.0, 0.0, 0.0), scale: 4.0, lit: 0.5, snow: 0.0 },
            p,
            n,
            dir: Vec3::NEG_Z,
            origin: Vec3::ZERO,
            half_height: 1.0,
            bump: 0.0,
            color: Vec3::new(0.5, 0.5, 0.5),
            roughness: 0.5,
            metallic: 0.0,
            emissive: Vec3::ZERO,
            emission_strength: 0.0,
            footprint: 0.0,
        }
    }

    #[test]
    fn every_pattern_is_deterministic_and_finite() {
        let kinds = [
            Kind::Checker,
            Kind::Noise,
            Kind::Marble,
            Kind::Wood,
            Kind::Gradient,
            Kind::Brick,
            Kind::Voronoi,
            Kind::Wave,
            Kind::Stripes,
            Kind::Alpine,
            Kind::Windows,
            Kind::Ripple,
            Kind::Other,
        ];
        let p = Vec3::new(0.31, 0.7, -0.2);
        let mut values = Vec::new();
        for kind in kinds {
            let out = eval(&input(kind, p, Vec3::Z));
            assert!(out.color.is_finite() && out.normal.is_finite(), "{kind:?}");
            assert!(out.color.min_element() >= 0.0, "{kind:?}: {:?}", out.color);
            assert!((out.normal.length() - 1.0).abs() < 1e-5, "{kind:?}");
            values.push(pattern(kind, p, 4.0));
            assert_eq!(pattern(kind, p, 4.0), *values.last().unwrap(), "{kind:?}");
        }
        // The patterns are not all the same function.
        assert!(values.windows(2).any(|w| (w[0] - w[1]).abs() > 1e-4), "{values:?}");
    }

    #[test]
    fn the_checker_alternates_between_neighbouring_cells() {
        let a = pattern(Kind::Checker, Vec3::new(0.1, 0.1, 0.1), 1.0);
        let b = pattern(Kind::Checker, Vec3::new(1.1, 0.1, 0.1), 1.0);
        assert_ne!(a, b);
        assert_eq!(a, pattern(Kind::Checker, Vec3::new(0.1, 0.1, 2.1), 1.0));
    }

    #[test]
    fn the_gradient_runs_over_the_parts_height() {
        let at = |z: f32| eval(&input(Kind::Gradient, Vec3::new(0.0, 0.0, z), Vec3::Z)).color;
        let low = at(-1.0);
        let mid = at(0.0);
        let high = at(1.0);
        assert!((low - Vec3::splat(0.5)).abs().max_element() < 1e-6, "{low:?}");
        assert!((mid - Vec3::new(0.75, 0.25, 0.25)).abs().max_element() < 1e-6, "{mid:?}");
        assert!((high - Vec3::new(1.0, 0.0, 0.0)).abs().max_element() < 1e-6, "{high:?}");
    }

    #[test]
    fn bump_tilts_the_normal_of_a_pattern() {
        let mut flat = input(Kind::Noise, Vec3::new(0.3, 0.4, 0.5), Vec3::Z);
        let (t1, t2) = crate::render::sampling::onb(Vec3::Z);
        let untilted = eval(&flat).normal;
        assert_eq!(untilted, Vec3::Z);
        flat.bump = 1.0;
        let tilted = eval(&flat).normal;
        assert!(tilted.dot(t1).abs() + tilted.dot(t2).abs() > 1e-4, "{tilted:?}");
        assert!((tilted.length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn windows_glow_on_walls_only() {
        let mut lit = input(Kind::Windows, Vec3::new(0.2, 0.3, 0.4), Vec3::X);
        lit.emissive = Vec3::ONE;
        lit.emission_strength = 2.5;
        lit.shader.lit = 1.0;
        // A pixel that spans a bay averages the pattern into a run.
        lit.footprint = 1.0;
        let wall = eval(&lit).emission;
        assert!(wall.max_element() > 0.0, "a lit wall glows: {wall:?}");
        let mut floor = lit;
        floor.n = Vec3::Z;
        assert_eq!(eval(&floor).emission, Vec3::ZERO, "a horizontal face is no window");
    }

    #[test]
    fn an_unknown_shader_keeps_the_base_colour() {
        let out = eval(&input(Kind::Other, Vec3::ONE, Vec3::Z));
        assert_eq!(out.color, Vec3::splat(0.5));
        assert_eq!(out.roughness, 0.5);
        assert_eq!(out.normal, Vec3::Z);
    }
}
