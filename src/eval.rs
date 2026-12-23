//! Evaluate a parsed Bob program into parts (meshes with materials).
//!
//! The evaluator follows Bob's runtime model where the language touches it:
//! a scope stack (function parameters shadow outer names), user `def`
//! functions resolved before builtins, short-circuiting `and`/`or` that return
//! an operand, operator overloading for numbers, strings, lists and meshes, and
//! the two recursion guards (call depth 200, evaluation depth 1000).

use std::collections::HashMap;
use std::fmt;

use glam::{Mat4, Quat, Vec3};

use crate::anim::{self, Clip, CurveKind, Easing, EasingDirection, EasingStyle, Rig};
use crate::ast::{Arg, BinOp, Call, CompClause, Expr, Param, Program, Stmt, UnOp};
use crate::boolean::{self, BoolOp};
use crate::geom::{self, Geometry};
use crate::lexer::{Span, fmt_num};
use crate::ops;
use crate::render;

/// A simple surface material. Colour is sRGB, 0..1, as Bob and CSS use it.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    /// The material's name: a preset's ("gold"), a colour string's ("#cc2222"),
    /// or "default". Bob warns by name when a boolean drops one.
    pub name: String,
    pub color: [f32; 3],
    /// Opacity 0..1 (Bob's `alpha`), carried for RGBA output; bobeRS renders
    /// opaque pictures today.
    pub alpha: f32,
    pub metallic: f32,
    pub roughness: f32,
    /// Emissive colour (sRGB) and strength: added to the radiance when a
    /// render ray hits the surface.
    pub emissive: [f32; 3],
    pub emission: f32,
    /// How much of the surface is a dielectric interface (glass): 1 is fully
    /// transmissive, 0 opaque.
    pub transmission: f32,
    /// The index of refraction of the transmissive part (1.5 is glass).
    pub ior: f32,
    /// A smooth glossy coat over the base: 0 none, 1 a full coat.
    pub clearcoat: f32,
    /// The coat layer's own roughness (a true coat lobe needs one; the renderer
    /// lane owns how it shades).
    pub clearcoat_roughness: f32,
    /// A grazing-angle fabric sheen: 0 none, 1 a full sheen.
    pub sheen: f32,
    /// The sheen lobe's roughness and tint (sRGB), for a true sheen BRDF.
    pub sheen_roughness: f32,
    pub sheen_color: [f32; 3],
    /// The metal grazing tint (Bob's `edge=`), sRGB: a conductor's complex-IOR
    /// edge colour for its Fresnel. Zero = plain Schlick on F0.
    pub edge: [f32; 3],
    /// Absorption depth in metres (Bob's `depth=`): the colour is what one
    /// depth of the medium lets through. 0 = no medium.
    pub depth: f32,
    /// Image textures (PNG paths) modulating the colour, the roughness and the
    /// normal (a height map), and how many metres one tile covers (larger tiles
    /// = smaller pattern).
    pub texture: Option<String>,
    pub rough_texture: Option<String>,
    pub bump_texture: Option<String>,
    pub tscale: f32,
    /// Height-map strength.
    pub bump: f32,
    /// The procedural shader's name ("" = none), its second colour (sRGB),
    /// its scale (pattern cells per metre) and the parameters its special
    /// patterns read (`lit`, `snow`).
    pub shader: String,
    pub color2: [f32; 3],
    pub shader_scale: f32,
    pub lit: f32,
    pub snow: f32,
    /// Rounded-edge shading radius (0 = sharp edges).
    pub round: f32,
    /// Use marks 0..1: smudges dull the gloss and tone in patches, with a fine
    /// grain that tilts the normal (Bob's `wear=`).
    pub wear: f32,
    /// Uneven gloss 0..1: patches of higher roughness from smooth noise
    /// (Bob's `rough_var=`).
    pub rough_var: f32,
    /// Brushed metal 0..1 (Bob's `aniso=`) and the groove direction
    /// (`brush=`): 0 along the height, 1 spun round the vertical axis,
    /// 2 sunburst out from it.
    pub aniso: f32,
    pub brush: u8,
    /// Grime 0..1 in crevices and corners, from a short occlusion ray
    /// (Bob's `dirt=`).
    pub dirt: f32,
    /// Subsurface scattering: the weight 0..1 of the random walk that
    /// replaces part of the diffuse lobe, the mean free path per channel in
    /// metres, and the walk's colour (zero = the material colour).
    pub subsurface: f32,
    pub sss_radius: [f32; 3],
    pub sss_color: [f32; 3],
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: "default".to_string(),
            // Bob's default colour is linear light (0.8); bobeRS stores sRGB and
            // the renderer/exporter convert it back, so it is encoded here.
            color: crate::render::sampling::linear_to_srgb(Vec3::splat(0.8)),
            alpha: 1.0,
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0, 0.0, 0.0],
            emission: 0.0,
            transmission: 0.0,
            ior: 1.5,
            clearcoat: 0.0,
            clearcoat_roughness: 0.03,
            sheen: 0.0,
            sheen_roughness: 0.5,
            sheen_color: [1.0, 1.0, 1.0],
            edge: [0.0, 0.0, 0.0],
            depth: 0.0,
            round: 0.0,
            texture: None,
            rough_texture: None,
            bump_texture: None,
            tscale: 1.0,
            bump: 0.0,
            // Bob's defaults: a dark second colour, four cells per metre,
            // no window light and no snow line.
            shader: String::new(),
            color2: crate::render::sampling::linear_to_srgb(Vec3::splat(0.1)),
            shader_scale: 4.0,
            lit: 0.0,
            snow: 0.0,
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

/// A mesh plus the material it was built with.
#[derive(Clone, Debug)]
pub struct MeshValue {
    pub geometry: Geometry,
    pub material: Material,
    /// Bob's `Mesh.smooth`: `None` when nothing set it, a positive angle to
    /// smooth at, `Some(0.0)` for flat shading.
    pub smooth: Option<f64>,
}

impl MeshValue {
    fn new(geometry: Geometry, material: Material) -> Self {
        Self { geometry, material, smooth: None }
    }

    /// Apply smooth (`angle > 0`) or flat shading to the geometry.
    fn shade(&mut self, angle: f64) {
        if angle > 0.0 {
            self.geometry.smooth_normals(angle);
        } else {
            self.geometry.flat_normals();
        }
        self.smooth = Some(angle);
    }

    /// The global `smooth()`/`flat()` default applies only to parts that did
    /// not choose their own shading, as in Bob.
    fn apply_default_shading(&mut self, default: Option<f64>) {
        if let Some(angle) = default.filter(|_| self.smooth.is_none()) {
            self.shade(angle);
        }
    }
}

/// One top-level part: what `eval` reports and exporters write.
#[derive(Clone, Debug)]
pub struct Part {
    pub name: Option<String>,
    pub geometry: Geometry,
    pub material: Material,
    /// The group path from `group("a/b", ...)`, if the part was tagged.
    pub group: Option<String>,
    /// An `inst` copy's link to the mesh it shares.
    pub shared: Option<SharedMesh>,
}

/// An `inst` copy's link to its source mesh: copies with the same `id` share
/// one glTF mesh, each placed by its own transform.
#[derive(Clone, Debug)]
pub struct SharedMesh {
    pub id: u64,
    /// This copy's world transform (the exporter takes the ratio to the first).
    pub transform: Mat4,
}

impl Part {
    pub fn display_name(&self, index: usize) -> String {
        self.name.clone().unwrap_or_else(|| format!("part{index}"))
    }
}

/// A runtime value. Bob has numbers, strings, lists, meshes, bare words and
/// none; bobeRS keeps booleans and tuples as their own values.
#[derive(Clone, Debug)]
pub enum Value {
    Num(f64),
    Str(String),
    Bool(bool),
    /// A bare word such as `x` or `top_rim`: Bob's `Sym` selector.
    Sym(String),
    List(Vec<Value>),
    Tuple(Vec<Value>),
    Mesh(MeshValue),
    /// A character rig made by `rig("r6")` / `rig("r15")`.
    Rig(Rig),
    None,
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Num(_) => "number",
            Value::Str(_) => "string",
            Value::Bool(_) => "boolean",
            Value::Sym(_) => "word",
            Value::List(_) => "list",
            Value::Tuple(_) => "tuple",
            Value::Mesh(_) => "mesh",
            Value::Rig(_) => "rig",
            Value::None => "none",
        }
    }
}

/// Bob's truthiness: 0, "", empty lists and none are false.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Num(n) => *n != 0.0,
        Value::Str(s) | Value::Sym(s) => !s.is_empty(),
        Value::Bool(b) => *b,
        Value::List(items) | Value::Tuple(items) => !items.is_empty(),
        Value::Mesh(_) => true,
        Value::Rig(_) => true,
        Value::None => false,
    }
}

/// Numbers, with booleans counting as 1 and 0 (as Bob's true/false do).
fn as_num(value: &Value) -> Option<f64> {
    match value {
        Value::Num(n) => Some(*n),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

/// How a value prints inside a string, as Bob's `show` does.
pub fn show(value: &Value) -> String {
    match value {
        Value::Num(n) => fmt_num(*n),
        Value::Str(s) | Value::Sym(s) => s.clone(),
        Value::Bool(b) => if *b { "1".into() } else { "0".into() },
        Value::None => "none".into(),
        Value::Mesh(mesh) => format!(
            "<mesh V={} F={}>",
            mesh.geometry.vertex_count(),
            mesh.geometry.triangle_count()
        ),
        Value::List(items) => {
            let inner: Vec<String> = items.iter().map(show).collect();
            format!("[{}]", inner.join(", "))
        }
        Value::Tuple(items) => {
            let inner: Vec<String> = items.iter().map(show).collect();
            format!("({})", inner.join(", "))
        }
        Value::Rig(rig) => format!("<rig {} joints={}>", rig.name, rig.joints.len()),
    }
}

/// Whether part `p` is `w` or one of the copies `w_0`, `w_1`, ... that `inst`
/// makes (Bob's `named`).
fn named(p: &str, w: &str) -> bool {
    let Some(rest) = p.strip_prefix(w) else {
        return false;
    };
    if rest.is_empty() {
        return true;
    }
    rest.strip_prefix('_')
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

/// Roblox's `AnimationPriority` names, lowest first.
const ANIM_PRIORITIES: &[&str] =
    &["Core", "Idle", "Movement", "Action", "Action2", "Action3", "Action4"];

/// `t * fps` without float noise at exact frames (frame 29 at 30 fps is 29).
fn snap(value: f64) -> f64 {
    let rounded = value.round();
    if (value - rounded).abs() < 1e-9 { rounded } else { value }
}

/// The easing of a `pose(...)`: `style=` + `dir=`, or one `easing="QuadInOut"`.
fn easing_args(args: &CallArgs, span: Span) -> Result<Easing, EvalError> {
    let mut easing = Easing::LINEAR;
    if let Some(style) = args.word(99, "style") {
        easing.style = EasingStyle::parse(&style).ok_or_else(|| {
            EvalError::new(
                format!(
                    "pose: unknown easing style `{style}`{}",
                    closest(&style, anim::EASING_STYLES)
                ),
                span,
            )
        })?;
    }
    if let Some(direction) = args.word(99, "dir").or_else(|| args.word(99, "direction")) {
        easing.direction = EasingDirection::parse(&direction).ok_or_else(|| {
            EvalError::new(
                format!(
                    "pose: unknown easing direction `{direction}` (In, Out, InOut)"
                ),
                span,
            )
        })?;
    }
    if let Some(combined) = args.word(99, "easing") {
        easing = parse_easing_name(&combined).ok_or_else(|| {
            EvalError::new(
                format!(
                    "pose: unknown easing `{combined}` (styles: {}; directions In, Out, InOut)",
                    anim::EASING_STYLES.join(", ")
                ),
                span,
            )
        })?;
    }
    Ok(easing)
}

/// `"QuadInOut"`, `"quad_in_out"`, `"SineOut"`: a style name with an optional
/// direction (default In).
fn parse_easing_name(name: &str) -> Option<Easing> {
    let key: String = name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_lowercase();
    for style in anim::EASING_STYLES {
        let style_key = style.to_ascii_lowercase();
        if let Some(rest) = key.strip_prefix(&style_key) {
            let direction = if rest.is_empty() {
                EasingDirection::In
            } else {
                EasingDirection::parse(rest)?
            };
            return Some(Easing { style: EasingStyle::parse(style)?, direction });
        }
    }
    None
}

/// Levenshtein distance, as Bob's `edits`.
fn edits(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.chars().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for j in 0..b.len() {
            let up = row[j + 1];
            let d = if x == b[j] { diag } else { diag + 1 };
            row[j + 1] = d.min(up + 1).min(row[j] + 1);
            diag = up;
        }
    }
    row[b.len()]
}

/// Bob's "did you mean" hint: the closest candidate within `len/3 + 1` edits.
pub fn closest(word: &str, candidates: &[&str]) -> String {
    let mut best: Option<(&str, usize)> = None;
    for candidate in candidates {
        let d = edits(word, candidate);
        if best.is_none_or(|(_, bd)| d < bd) {
            best = Some((candidate, d));
        }
    }
    match best {
        Some((candidate, d)) if d <= word.len() / 3 + 1 => {
            format!(" (did you mean `{candidate}`?)")
        }
        _ => String::new(),
    }
}

#[derive(Clone, Debug)]
pub struct EvalError {
    pub message: String,
    pub span: Option<Span>,
}

impl EvalError {
    pub fn new(message: impl Into<String>, span: Span) -> Self {
        Self { message: message.into(), span: Some(span) }
    }
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.span {
            Some(span) => write!(f, "{}:{}: {}", span.line, span.col, self.message),
            None => write!(f, "{}", self.message),
        }
    }
}

impl std::error::Error for EvalError {}

#[derive(Debug)]
pub struct EvalOutput {
    /// Every top-level statement that produced a mesh, in source order.
    pub parts: Vec<Part>,
    pub vars: HashMap<String, Value>,
    /// The last unit name `units(...)` set; geometry stays in metres, as in Bob.
    pub units: String,
    /// The pivots given to `group(..., pivot=)`, in call order: the GLB group
    /// nodes take their origins from them.
    pub group_pivots: Vec<(String, Vec3)>,
    /// The camera, lights, world and render settings the scene commands set.
    pub scene: crate::render::Scene,
    /// The animation clip `pose(...)` recorded, if any keys were made.
    pub clip: Option<Clip>,
    /// The skinned armature a `rig(...)` built, for a GLB export.
    pub skin: Option<crate::anim::Skin>,
    /// Warnings the run collected (Bob's `warnings`): a dropped material on
    /// `add`, a cut that missed, parts that almost touch, a self-crossing
    /// outline built with `--no-strict`, ...
    pub warnings: Vec<String>,
    /// Lines `print`, `section` and `clearance` wrote (Bob's `log`).
    pub log: Vec<String>,
}

/// A user function made by `def`.
#[derive(Clone, Debug)]
struct UserFn {
    name: String,
    params: Vec<Param>,
    body: Expr,
}

/// Evaluate a whole program.
///
/// Bob's guard allows 1000 nested expressions, and a native recursive
/// evaluator needs more stack than a default thread has to reach it, so the
/// work runs on a thread with a generous stack: the guard, not the stack,
/// decides when a script is too deep.
pub fn eval(program: &Program) -> Result<EvalOutput, EvalError> {
    eval_at(program, Frame::default())
}

/// The frame a script runs at during a frame sweep (`render(frames=N)`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Frame {
    /// Seconds since the clip started; `t`.
    pub time: Option<f64>,
    /// Frames per second; `fps` and `frame = t * fps`.
    pub fps: Option<f64>,
    /// The total frame count; `frames`.
    pub frames: Option<usize>,
}

/// Evaluate a program at one animation frame: `t`, `frame`, `frames` and
/// `fps` are live while it runs, so a script can be swept over a clip.
/// `Frame::default()` is a still: `t = 0`, frame 0 of 1 at the scene's fps.
pub fn eval_at(program: &Program, frame: Frame) -> Result<EvalOutput, EvalError> {
    eval_at_with(program, frame, None)
}

/// `eval_at` with the strictness switch: `strict` is Bob's `--strict`
/// (`Some(true)`, the default) or `--no-strict` (`Some(false)`), which builds
/// a self-crossing outline with a warning instead of an error.
pub fn eval_at_with(
    program: &Program,
    frame: Frame,
    strict: Option<bool>,
) -> Result<EvalOutput, EvalError> {
    const EVAL_STACK: usize = 24 * 1024 * 1024;
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("bobers eval".into())
            .stack_size(EVAL_STACK)
            .spawn_scoped(scope, || eval_on_this_thread(program, frame, strict.unwrap_or(true)))
            .expect("spawn the evaluator thread")
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

fn eval_on_this_thread(
    program: &Program,
    frame: Frame,
    strict: bool,
) -> Result<EvalOutput, EvalError> {
    let mut evaluator = Evaluator {
        vars: Vec::new(),
        funcs: Vec::new(),
        parts: Vec::new(),
        default_smooth: None,
        units: "m".to_string(),
        group_pivots: Vec::new(),
        scene: crate::render::Scene::default(),
        next_share: 0,
        depth: 0,
        eval_depth: 0,
        frame,
        rig: None,
        clip: Clip::new(),
        rig_parts: Vec::new(),
        skin: None,
        strict,
        warnings: Vec::new(),
        log: Vec::new(),
    };
    for stmt in &program.stmts {
        match stmt {
            Stmt::Assign { name, value, .. } => {
                let mut result = evaluator.eval_expr(value)?;
                if let Value::Mesh(mesh) = &mut result {
                    mesh.apply_default_shading(evaluator.default_smooth);
                    evaluator.parts.push(Part {
                        name: Some(name.clone()),
                        geometry: mesh.geometry.clone(),
                        material: mesh.material.clone(),
                        group: None,
                        shared: None,
                    });
                }
                evaluator.set_var(name, result);
            }
            Stmt::Def { name, params, body, .. } => {
                evaluator.funcs.push(UserFn {
                    name: name.clone(),
                    params: params.clone(),
                    body: body.clone(),
                });
            }
            Stmt::Expr(expr) => {
                let mut result = evaluator.eval_expr(expr)?;
                if let Value::Mesh(mesh) = &mut result {
                    mesh.apply_default_shading(evaluator.default_smooth);
                    evaluator.parts.push(Part {
                        name: None,
                        geometry: mesh.geometry.clone(),
                        material: mesh.material.clone(),
                        group: None,
                        shared: None,
                    });
                }
            }
        }
    }
    // After the whole script: a rig's parts are moved to the pose at the
    // current time, once every pose() key has been recorded.
    evaluator.apply_animation();
    let clip = if evaluator.clip.is_empty() { None } else { Some(evaluator.clip) };
    let warnings = finish_warnings(&evaluator.parts, std::mem::take(&mut evaluator.warnings));
    let mut vars = HashMap::new();
    for (name, value) in evaluator.vars {
        vars.insert(name, value);
    }
    Ok(EvalOutput {
        parts: evaluator.parts,
        vars,
        units: evaluator.units,
        group_pivots: evaluator.group_pivots,
        scene: evaluator.scene,
        clip,
        skin: evaluator.skin,
        warnings,
        log: evaluator.log,
    })
}

/// Bob's recursion limits: a call may nest 200 deep, an expression 1000.
const MAX_CALL_DEPTH: usize = 200;
const MAX_EVAL_DEPTH: usize = 1000;
/// The most copies `array` and `radial` make (Sculta's limit, as Bob takes it).
const MAX_COPIES: usize = 256;

struct Evaluator {
    /// The scope stack: later entries shadow earlier ones, as in Bob.
    vars: Vec<(String, Value)>,
    funcs: Vec<UserFn>,
    /// Parts made by scene commands such as `inst`, in creation order.
    parts: Vec<Part>,
    /// `smooth()`/`flat()` with no part: the angle new shapes are shaded at.
    default_smooth: Option<f64>,
    /// The unit name `units(...)` set; the geometry stays in metres.
    units: String,
    /// The pivots given to `group(..., pivot=)`, in call order.
    group_pivots: Vec<(String, Vec3)>,
    /// The camera, lights, world and render settings the scene commands set.
    scene: crate::render::Scene,
    /// The next id for `inst` copies that share one mesh.
    next_share: u64,
    depth: usize,
    eval_depth: usize,
    /// The animation frame the script runs at (`render(frames=...)` sweeps
    /// it); the default is a still at t = 0.
    frame: Frame,
    /// The rig of the last `rig(...)` call, if any.
    rig: Option<Rig>,
    /// The clip `clip(...)` configured and `pose(...)` keyed.
    clip: Clip,
    /// Indices in `parts` of the rig's blocky body parts.
    rig_parts: Vec<usize>,
    /// The skinned armature of the last `rig(...)`, for a GLB export.
    skin: Option<anim::Skin>,
    /// Whether a self-crossing outline is an error (the default, Bob's strict
    /// mode) or a warning that the surface passes through itself.
    strict: bool,
    /// Warnings collected while running (Bob's `scene.warn`): self-crossing
    /// outlines built with `--no-strict`, dropped materials, and the like.
    warnings: Vec<String>,
    /// Lines `print`, `section` and `clearance` logged (Bob's `scene.log`).
    log: Vec<String>,
}

impl Evaluator {
    fn lookup(&self, name: &str) -> Option<Value> {
        self.vars.iter().rev().find(|(n, _)| n == name).map(|(_, v)| v.clone())
    }

    fn set_var(&mut self, name: &str, value: Value) {
        if let Some((_, slot)) = self.vars.iter_mut().rev().find(|(n, _)| n == name) {
            *slot = value;
            return;
        }
        self.vars.push((name.to_string(), value));
    }

    /// Record a warning with Bob's `line N: ` prefix.
    fn warn(&mut self, span: Span, message: String) {
        self.warnings.push(format!("line {}: {message}", span.line));
    }

    fn find_fn(&self, name: &str) -> Option<usize> {
        // Bob scans from the start: the first definition of a name wins.
        self.funcs.iter().position(|f| f.name == name)
    }

    fn eval_expr(&mut self, expr: &Expr) -> Result<Value, EvalError> {
        if self.eval_depth > MAX_EVAL_DEPTH {
            return Err(EvalError::new("recursion too deep", expr.span()));
        }
        self.eval_depth += 1;
        let result = self.eval_inner(expr);
        self.eval_depth -= 1;
        result
    }

    fn eval_inner(&mut self, expr: &Expr) -> Result<Value, EvalError> {
        match expr {
            Expr::Number(n) => Ok(Value::Num(*n)),
            Expr::Str(s) => Ok(Value::Str(s.clone())),
            Expr::Bool(b) => Ok(Value::Bool(*b)),
            Expr::List(items) => Ok(Value::List(self.eval_all(items)?)),
            Expr::Tuple(items) => Ok(Value::Tuple(self.eval_all(items)?)),
            Expr::Var { name, span } => self.lookup_name(name, *span),
            Expr::Call(call) => self.call(call),
            Expr::Pipe { first, rest } => {
                let mut value = self.eval_expr(first)?;
                for call in rest {
                    value = self.pipe_call(call, value)?;
                }
                Ok(value)
            }
            Expr::Unary { op, expr, span } => self.eval_unary(*op, expr, *span),
            Expr::Binary { op, lhs, rhs, span } => self.eval_binary(*op, lhs, rhs, *span),
            Expr::Index { base, index, span } => {
                let base = self.eval_expr(base)?;
                let index = self.eval_expr(index)?;
                index_value(base, index, *span)
            }
            Expr::Cond { then_expr, cond, else_expr, .. } => {
                if truthy(&self.eval_expr(cond)?) {
                    self.eval_expr(then_expr)
                } else {
                    self.eval_expr(else_expr)
                }
            }
            Expr::Comp { body, clauses, .. } => {
                let mut out = Vec::new();
                self.comp_loop(body, clauses, 0, &mut out)?;
                Ok(Value::List(out))
            }
        }
    }

    fn eval_all(&mut self, items: &[Expr]) -> Result<Vec<Value>, EvalError> {
        items.iter().map(|item| self.eval_expr(item)).collect()
    }

    fn lookup_name(&self, name: &str, span: Span) -> Result<Value, EvalError> {
        if let Some(value) = self.lookup(name) {
            return Ok(value);
        }
        if name == "pi" {
            return Ok(Value::Num(std::f64::consts::PI));
        }
        // The time names of an animation frame; a still is frame 0 of 1 at the
        // scene's fps (30 unless render(fps=) or clip(fps=) said otherwise).
        let fps = self.frame.fps.unwrap_or(self.scene.settings.fps);
        let time = self.frame.time.unwrap_or(0.0);
        let total = self.frame.frames.unwrap_or(self.scene.settings.frames);
        match name {
            "t" => return Ok(Value::Num(time)),
            "frame" => return Ok(Value::Num(snap(time * fps))),
            "frames" => return Ok(Value::Num(total as f64)),
            "fps" => return Ok(Value::Num(fps)),
            _ => {}
        }
        if SELECTOR_WORDS.contains(&name) {
            return Ok(Value::Sym(name.to_string()));
        }
        let known: Vec<&str> = self.vars.iter().map(|(n, _)| n.as_str()).collect();
        Err(EvalError::new(
            format!("undefined variable `{name}`{}", closest(name, &known)),
            span,
        ))
    }

    fn call(&mut self, call: &Call) -> Result<Value, EvalError> {
        if let Some(idx) = self.find_fn(&call.name) {
            return self.call_user(idx, call, None);
        }
        if let Some(value) = self.math(call)? {
            return Ok(value);
        }
        self.construct(call)
    }

    fn pipe_call(&mut self, call: &Call, value: Value) -> Result<Value, EvalError> {
        if let Some(idx) = self.find_fn(&call.name) {
            return self.call_user(idx, call, Some(value));
        }
        self.apply_op(call, value)
    }

    fn call_user(
        &mut self,
        idx: usize,
        call: &Call,
        piped: Option<Value>,
    ) -> Result<Value, EvalError> {
        if self.depth > MAX_CALL_DEPTH {
            return Err(EvalError::new("recursion too deep", call.span));
        }
        let func = self.funcs[idx].clone();
        let mut positional = Vec::new();
        if let Some(value) = piped {
            positional.push(value);
        }
        let mut named = Vec::new();
        for arg in &call.args {
            match arg {
                Arg::Positional(expr) => positional.push(self.eval_expr(expr)?),
                Arg::Named { name, value, .. } => named.push((name.clone(), self.eval_expr(value)?)),
            }
        }
        if positional.len() > func.params.len() {
            return Err(EvalError::new(
                format!(
                    "{}: takes {} positional arguments, got {}; name the others",
                    func.name,
                    func.params.len(),
                    positional.len()
                ),
                call.span,
            ));
        }
        let known: Vec<&str> = func.params.iter().map(|p| p.name.as_str()).collect();
        for (name, _) in &named {
            if !func.params.iter().any(|p| &p.name == name) {
                return Err(EvalError::new(
                    format!("{}: unknown keyword `{name}`{}", func.name, closest(name, &known)),
                    call.span,
                ));
            }
        }
        let mark = self.vars.len();
        for (i, param) in func.params.iter().enumerate() {
            let value = if let Some(value) = positional.get(i) {
                if named.iter().any(|(n, _)| n == &param.name) {
                    self.vars.truncate(mark);
                    return Err(EvalError::new(
                        format!("{}: `{}` is given both by position and by keyword", func.name, param.name),
                        call.span,
                    ));
                }
                Ok(value.clone())
            } else if let Some((_, value)) = named.iter().find(|(n, _)| n == &param.name) {
                Ok(value.clone())
            } else if let Some(default) = &param.default {
                // Bound one at a time, so a default sees the params before it.
                self.eval_expr(default)
            } else {
                Err(EvalError::new(
                    format!("{}: missing argument `{}`", func.name, param.name),
                    call.span,
                ))
            };
            match value {
                Ok(value) => self.vars.push((param.name.clone(), value)),
                Err(error) => {
                    self.vars.truncate(mark);
                    return Err(error);
                }
            }
        }
        self.depth += 1;
        let result = self.eval_expr(&func.body);
        self.depth -= 1;
        self.vars.truncate(mark);
        result
    }

    fn eval_unary(&mut self, op: UnOp, expr: &Expr, span: Span) -> Result<Value, EvalError> {
        match op {
            UnOp::Not => Ok(Value::Bool(!truthy(&self.eval_expr(expr)?))),
            UnOp::Pos => self.eval_expr(expr),
            UnOp::Neg => match self.eval_expr(expr)? {
                Value::Num(n) => Ok(Value::Num(-n)),
                Value::Bool(b) => Ok(Value::Num(if b { -1.0 } else { 0.0 })),
                Value::List(items) | Value::Tuple(items) => {
                    let mut out = Vec::with_capacity(items.len());
                    for item in items {
                        match item {
                            Value::Num(n) => out.push(Value::Num(-n)),
                            _ => return Err(EvalError::new("cannot negate a list of non-numbers", span)),
                        }
                    }
                    Ok(Value::List(out))
                }
                other => Err(EvalError::new(format!("cannot negate a {}", other.type_name()), span)),
            },
        }
    }

    fn eval_binary(
        &mut self,
        op: BinOp,
        lhs: &Expr,
        rhs: &Expr,
        span: Span,
    ) -> Result<Value, EvalError> {
        match op {
            BinOp::And => {
                let left = self.eval_expr(lhs)?;
                if !truthy(&left) {
                    return Ok(left);
                }
                self.eval_expr(rhs)
            }
            BinOp::Or => {
                let left = self.eval_expr(lhs)?;
                if truthy(&left) {
                    return Ok(left);
                }
                self.eval_expr(rhs)
            }
            _ => {
                let left = self.eval_expr(lhs)?;
                let right = self.eval_expr(rhs)?;
                binop(op, left, right, span)
            }
        }
    }

    fn comp_loop(
        &mut self,
        body: &Expr,
        clauses: &[CompClause],
        i: usize,
        out: &mut Vec<Value>,
    ) -> Result<(), EvalError> {
        if i == clauses.len() {
            out.push(self.eval_expr(body)?);
            return Ok(());
        }
        let clause = &clauses[i];
        let iterable = self.eval_expr(&clause.iter)?;
        let items = match iterable {
            Value::List(items) | Value::Tuple(items) => items,
            other => {
                return Err(EvalError::new(
                    format!("cannot iterate over a {}", other.type_name()),
                    clause.span,
                ));
            }
        };
        let mark = self.vars.len();
        for item in items {
            if clause.vars.len() == 1 {
                self.vars.push((clause.vars[0].clone(), item));
            } else {
                let parts = match item {
                    Value::List(parts) | Value::Tuple(parts) => parts,
                    _ => {
                        self.vars.truncate(mark);
                        return Err(EvalError::new(
                            "cannot unpack a non-list in a comprehension",
                            clause.span,
                        ));
                    }
                };
                for (k, var) in clause.vars.iter().enumerate() {
                    self.vars.push((var.clone(), parts.get(k).cloned().unwrap_or(Value::None)));
                }
            }
            let keep = match &clause.filter {
                Some(filter) => truthy(&self.eval_expr(filter)?),
                None => true,
            };
            if keep {
                self.comp_loop(body, clauses, i + 1, out)?;
            }
            self.vars.truncate(mark);
        }
        Ok(())
    }

    fn construct(&mut self, call: &Call) -> Result<Value, EvalError> {
        match call.name.as_str() {
            "box" | "cube" => {
                let map = bind(call, &["w", "d", "h"], &["w", "d", "h", "z0", "at", "rot"])?;
                let w = self.num_optional(&map, "w")?.unwrap_or(1.0);
                let d = self.num_optional(&map, "d")?.unwrap_or(w);
                let h = self.num_optional(&map, "h")?.unwrap_or(d);
                positive(w, "w", call.span)?;
                positive(d, "d", call.span)?;
                positive(h, "h", call.span)?;
                self.placed(geom::box_mesh(w, d, h, None), &map, call.span)
            }
            "cylinder" | "cyl" => {
                let map = bind(
                    call,
                    &["r", "h", "segs"],
                    &["r", "h", "segs", "z0", "at", "rot", "axis"],
                )?;
                let r = self.num_optional(&map, "r")?.unwrap_or(0.5);
                let h = self.num_optional(&map, "h")?.unwrap_or(1.0);
                let segs = self.segs(&map, call.span)?;
                positive(r, "r", call.span)?;
                positive(h, "h", call.span)?;
                let mut geometry = geom::cylinder_mesh(r, h, segs, None);
                geometry.orient_axis(self.axis_of(&map, call.span)?);
                self.placed(geometry, &map, call.span)
            }
            "cone" => {
                let map = bind(
                    call,
                    &["r0", "r1", "h", "segs"],
                    &["r0", "r1", "h", "segs", "z0", "at", "rot", "axis"],
                )?;
                let r0 = self.num_optional(&map, "r0")?.unwrap_or(0.5);
                let r1 = self.num_optional(&map, "r1")?.unwrap_or(0.0);
                let h = self.num_optional(&map, "h")?.unwrap_or(1.0);
                let segs = self.segs(&map, call.span)?;
                if !r0.is_finite() || !r1.is_finite() || r0 < 0.0 || r1 < 0.0 || r0 + r1 == 0.0 {
                    return Err(EvalError::new(
                        "`cone` radii must be >= 0 and not both zero",
                        call.span,
                    ));
                }
                positive(h, "h", call.span)?;
                let mut geometry = geom::cone_mesh(r0, r1, h, segs);
                geometry.orient_axis(self.axis_of(&map, call.span)?);
                self.placed(geometry, &map, call.span)
            }
            "sphere" | "uvsphere" => {
                let map = bind(call, &["r", "segs"], &["r", "segs", "rings", "z0", "at", "rot"])?;
                let r = self.num_optional(&map, "r")?.unwrap_or(0.5);
                let segs = self.segs(&map, call.span)?;
                let rings = match self.num_optional(&map, "rings")? {
                    Some(value) => segment_count(value, call.span)?,
                    None => (segs / 2).max(12),
                };
                positive(r, "r", call.span)?;
                self.placed(geom::sphere_mesh_rings(r, segs, rings), &map, call.span)
            }
            "icosphere" => {
                let map = bind(call, &["r", "subdiv"], &["r", "subdiv", "z0", "at", "rot"])?;
                let r = self.num_optional(&map, "r")?.unwrap_or(0.5);
                let subdiv = self.num_optional(&map, "subdiv")?.unwrap_or(1.0);
                positive(r, "r", call.span)?;
                if !subdiv.is_finite() || subdiv < 0.0 {
                    return Err(EvalError::new("`subdiv` must be zero or more", call.span));
                }
                self.placed(geom::icosphere_mesh(r, subdiv as usize), &map, call.span)
            }
            "torus" => {
                let map = bind(
                    call,
                    &["R", "r", "segs"],
                    &["R", "r", "segs", "rings", "z0", "at", "rot", "axis"],
                )?;
                let big = self.num_optional(&map, "R")?.unwrap_or(1.0);
                let r = self.num_optional(&map, "r")?.unwrap_or(0.25);
                let segs = self.segs(&map, call.span)?;
                let rings = match self.num_optional(&map, "rings")? {
                    Some(value) => segment_count(value, call.span)?,
                    None => (segs / 2).max(12),
                };
                positive(big, "R", call.span)?;
                positive(r, "r", call.span)?;
                let mut geometry = geom::torus_mesh(big, r, segs, rings);
                geometry.orient_axis(self.axis_of(&map, call.span)?);
                self.placed(geometry, &map, call.span)
            }
            "tube" => {
                let map = bind(
                    call,
                    &["path", "r"],
                    &["path", "r", "segs", "closed", "z0", "at", "rot"],
                )?;
                let path = self.points_arg(&map, "path", call.span)?;
                let radii = self.radii_arg(&map, "r", call.span)?;
                let segs = self.segs(&map, call.span)?;
                let closed = self.bool_optional(&map, "closed")?.unwrap_or(false);
                self.placed(geom::tube_mesh(&path, &radii, segs, closed), &map, call.span)
            }
            "arc_tube" => {
                // Sculta's arc_tube(center, rx, rz=rx, start=-90, end=90, r=0.08):
                // a tube along an elliptical arc. Its at= is its center, as in
                // Bob, so at= is accepted and ignored.
                let map = bind(
                    call,
                    &["center", "rx", "rz", "start", "end", "r", "segs"],
                    &["center", "rx", "rz", "start", "end", "r", "segs", "at", "z0", "rot"],
                )?;
                let center = match self.vec3_optional(&map, "center")? {
                    Some(center) => center,
                    None => Vec3::ZERO,
                };
                let rx = self.num_optional(&map, "rx")?.unwrap_or(0.5);
                let rz = self.num_optional(&map, "rz")?.unwrap_or(rx as f64) as f32;
                let start = self.num_optional(&map, "start")?.unwrap_or(-90.0);
                let end = self.num_optional(&map, "end")?.unwrap_or(90.0);
                let r = self.num_optional(&map, "r")?.unwrap_or(0.08);
                positive(r, "r", call.span)?;
                let segs = match self.num_optional(&map, "segs")? {
                    Some(value) => count_of(value, 4.0, 4096.0, call.span)?,
                    None => 24,
                };
                let mut path = Vec::with_capacity(segs + 1);
                for i in 0..=segs {
                    let t = (start + (end - start) * i as f64 / segs as f64).to_radians();
                    path.push(Vec3::new(
                        center.x + rx as f32 * t.cos() as f32,
                        center.y,
                        center.z + rz * t.sin() as f32,
                    ));
                }
                let mut geometry = geom::tube_mesh(&path, &[r], 12, false);
                if let Some(rot) = self.vec3_optional(&map, "rot")? {
                    geometry.transform(euler_matrix(rot));
                }
                if let (Some(z0), Some((min, _))) = (self.num_optional(&map, "z0")?, geometry.bounds()) {
                    geometry
                        .transform(Mat4::from_translation(Vec3::new(0.0, 0.0, z0 as f32 - min.z)));
                }
                Ok(Value::Mesh(MeshValue::new(geometry, Material::default())))
            }
            "revolve" | "lathe" => {
                let map = bind(call, &["profile", "segs"], &["profile", "segs", "z0", "at", "rot"])?;
                let profile = self.profile_arg(&map, call.span)?;
                let profile = self.rev_profile(profile, call.span)?;
                let segs = self
                    .num_optional(&map, "segs")?
                    .map_or(Ok(32), |value| segment_count(value, call.span))?;
                self.placed(geom::revolve_mesh(&profile, segs), &map, call.span)
            }
            "pipe" | "tube_cyl" => {
                let map = bind(
                    call,
                    &["ro", "ri", "h", "segs"],
                    &["ro", "ri", "h", "segs", "z0", "at", "rot", "axis"],
                )?;
                let ro = self.num_optional(&map, "ro")?.unwrap_or(0.5);
                let ri = self.num_optional(&map, "ri")?.unwrap_or(0.4);
                let h = self.num_optional(&map, "h")?.unwrap_or(1.0);
                let segs = self.segs(&map, call.span)?;
                positive(ro, "ro", call.span)?;
                positive(h, "h", call.span)?;
                if !ri.is_finite() || ri <= 0.0 || ri >= ro {
                    return Err(EvalError::new(
                        "`pipe` needs 0 < ri < ro (the inner radius inside the outer one)",
                        call.span,
                    ));
                }
                let mut geometry = geom::pipe_mesh(ro, ri, h, segs);
                geometry.orient_axis(self.axis_of(&map, call.span)?);
                self.placed(geometry, &map, call.span)
            }
            "polygon" | "ngon" => {
                let map = bind(call, &["n", "r", "h"], &["n", "r", "h", "z0", "at", "rot"])?;
                let n = self.num_optional(&map, "n")?.unwrap_or(6.0);
                if !n.is_finite() || n < 3.0 {
                    return Err(EvalError::new("`polygon` needs n of at least 3 sides", call.span));
                }
                let r = self.num_optional(&map, "r")?.unwrap_or(0.5);
                let h = self.num_optional(&map, "h")?.unwrap_or(1.0);
                positive(r, "r", call.span)?;
                positive(h, "h", call.span)?;
                self.placed(geom::polygon_mesh(n.round().min(4096.0) as usize, r, h), &map, call.span)
            }
            "extrude2d" | "prism" => {
                let map =
                    bind(call, &["pts", "z0", "z1"], &["pts", "z0", "z1", "holes", "at", "rot"])?;
                let outline = self.points_arg(&map, "pts", call.span)?;
                let profile: Vec<(f64, f64)> =
                    outline.iter().map(|p| (p.x as f64, p.y as f64)).collect();
                // z0/z1 are the extrusion range, so placement takes only rot= and at=.
                let z0 = self.num_optional(&map, "z0")?.unwrap_or(0.0);
                let z1 = self.num_optional(&map, "z1")?.unwrap_or(1.0);
                if z0 == z1 {
                    return Err(EvalError::new("extrude2d: z0 and z1 must differ", call.span));
                }
                self.no_crossing("extrude2d", "outline", &profile, call.span)?;
                let mut geometry = geom::prism_mesh(&profile, z0, z1);
                if geometry.triangle_count() == 0 {
                    return Err(EvalError::new(
                        "extrude2d: needs an outline of at least 3 distinct (x, y) points",
                        call.span,
                    ));
                }
                if let Some((expr, span)) = map.get("holes") {
                    let value = self.eval_expr(expr)?;
                    let Value::List(holes) = value else {
                        return Err(EvalError::new("extrude2d: holes= must be a list of outlines", *span));
                    };
                    for hole in &holes {
                        let Some(points) = to_pts3(hole) else {
                            return Err(EvalError::new("extrude2d: bad hole", *span));
                        };
                        let hole_profile: Vec<(f64, f64)> =
                            points.iter().map(|p| (p.x as f64, p.y as f64)).collect();
                        if hole_profile.len() < 3 {
                            return Err(EvalError::new(
                                "extrude2d: a hole needs at least 3 points",
                                *span,
                            ));
                        }
                        self.no_crossing("extrude2d", "hole", &hole_profile, *span)?;
                        let d = (z1 - z0).abs();
                        let cutter = geom::prism_mesh(
                            &hole_profile,
                            z0.min(z1) - d,
                            z0.max(z1) + d,
                        );
                        geometry = boolean::boolean(&geometry, &cutter, BoolOp::Cut).map_err(
                            |error| {
                                EvalError::new(
                                    format!("extrude2d: a hole could not be cut: {error}"),
                                    *span,
                                )
                            },
                        )?;
                    }
                }
                if let Some(rot) = self.vec3_optional(&map, "rot")? {
                    geometry.transform(euler_matrix(rot));
                }
                self.place_at(geometry, &map, call.span)
            }
            "plane" => {
                let map = bind(call, &["sx", "sy", "t"], &["sx", "sy", "t", "z0", "at", "rot"])?;
                let sx = self.num_optional(&map, "sx")?.unwrap_or(1.0);
                let sy = self.num_optional(&map, "sy")?.unwrap_or(sx);
                let t = self.num_optional(&map, "t")?.unwrap_or(0.001);
                positive(sx, "sx", call.span)?;
                positive(sy, "sy", call.span)?;
                positive(t, "t", call.span)?;
                self.placed(geom::box_mesh(sx, sy, t, None), &map, call.span)
            }
            "load" | "import" => {
                // Bob's load("file.obj|.stl", yup=), also reading GLB and 3MF.
                let map = bind(call, &["path"], &["path", "file", "yup", "z0", "at", "rot"])?;
                let Some((expr, span)) = map.get("path").or_else(|| map.get("file")) else {
                    return Err(EvalError::new("load: missing path string", call.span));
                };
                let value = self.eval_expr(expr)?;
                let path = match &value {
                    Value::Str(path) | Value::Sym(path) => path.clone(),
                    other => {
                        return Err(EvalError::new(
                            format!("load: path must be a string, found {}", other.type_name()),
                            *span,
                        ))
                    }
                };
                let yup = self.bool_optional(&map, "yup")?.unwrap_or(false);
                let geometry = crate::import::load_mesh_yup(&path, yup)
                    .map_err(|error| EvalError::new(error, *span))?;
                self.placed(geometry, &map, call.span)
            }
            "terrain" => {
                // Sculta's terrain: a heightfield solid from value-noise fbm.
                let map = bind(
                    call,
                    &["sx", "sy", "height"],
                    &[
                        "sx", "sy", "height", "res", "seed", "octaves", "ridged", "falloff",
                        "scale", "flat", "z0", "at", "rot",
                    ],
                )?;
                let sx = self.num_optional(&map, "sx")?.unwrap_or(10.0);
                let sy = self.num_optional(&map, "sy")?.unwrap_or(sx);
                let height = self.num_optional(&map, "height")?.unwrap_or(sx * 0.2);
                let res = self.num_optional(&map, "res")?.unwrap_or(128.0);
                if !(sx > 0.0 && sy > 0.0 && height > 0.0 && (2.0..=2048.0).contains(&res)) {
                    return Err(EvalError::new(
                        "terrain: sizes and height must be positive, res 2..2048",
                        call.span,
                    ));
                }
                let octaves =
                    self.num_optional(&map, "octaves")?.unwrap_or(6.0).clamp(1.0, 12.0) as usize;
                let ridged = self.num_optional(&map, "ridged")?.unwrap_or(0.0);
                let falloff = self.num_optional(&map, "falloff")?.unwrap_or(0.0);
                let feature = self.num_optional(&map, "scale")?.unwrap_or(0.0);
                let seed = self.num_optional(&map, "seed")?.unwrap_or(0.0);
                let flat = self.vec3_optional(&map, "flat")?.unwrap_or(Vec3::ZERO);
                self.placed(
                    geom::terrain_mesh(
                        sx, sy, height, res as usize, seed, octaves, ridged, falloff, feature, flat,
                    ),
                    &map,
                    call.span,
                )
            }
            "sweep" => {
                let map = bind(
                    call,
                    &["profile", "path"],
                    &["profile", "path", "scale", "scale_end", "taper", "twist", "closed", "up"],
                )?;
                let profile = match map.get("profile") {
                    Some((expr, span)) => match self.eval_expr(expr)? {
                        Value::List(items) | Value::Tuple(items) => {
                            let mut profile = Vec::with_capacity(items.len());
                            for item in &items {
                                let Some(p) = point_of(item) else {
                                    return Err(EvalError::new("sweep: profile must be [(x, y), ...]", *span));
                                };
                                profile.push((p.x as f64, p.y as f64));
                            }
                            profile
                        }
                        _ => return Err(EvalError::new("sweep: profile must be [(x, y), ...]", *span)),
                    },
                    None => return Err(EvalError::new("sweep: profile must be [(x, y), ...]", call.span)),
                };
                let path = self.points_arg(&map, "path", call.span)?;
                let scale_end = match self.num_optional(&map, "scale_end")? {
                    Some(end) => Some(end),
                    None => self.num_optional(&map, "taper")?,
                };
                let scales: Vec<f64> = if let Some(end) = scale_end {
                    vec![1.0, end.clamp(0.05, 10.0)]
                } else if let Some((expr, span)) = map.get("scale") {
                    match self.eval_expr(expr)? {
                        Value::Num(n) => vec![n],
                        Value::List(xs) | Value::Tuple(xs) if !xs.is_empty() => xs
                            .iter()
                            .map(|x| {
                                as_num(x).ok_or_else(|| {
                                    EvalError::new("sweep: scale must be a number or a list", *span)
                                })
                            })
                            .collect::<Result<_, _>>()?,
                        _ => return Err(EvalError::new("sweep: scale must be a number or a list", *span)),
                    }
                } else {
                    vec![1.0]
                };
                let twist = self.num_optional(&map, "twist")?.unwrap_or(0.0);
                let closed = self.bool_optional(&map, "closed")?.unwrap_or(false);
                let up = self.bool_optional(&map, "up")?.unwrap_or(true);
                if path.len() < 2 || profile.len() < 3 {
                    return Err(EvalError::new(
                        "sweep: needs a profile of 3 or more points and a path of 2 or more distinct points",
                        call.span,
                    ));
                }
                self.placed(
                    geom::sweep_mesh(&path, &profile, &scales, twist, closed, up),
                    &map,
                    call.span,
                )
            }
            "loft" => self.loft(call),
            "sheet" => {
                let map = bind(call, &["rows", "t", "wrap_u"], &["rows", "t", "wrap_u", "at", "rot"])?;
                let mut grid: Vec<Vec<Vec3>> = Vec::new();
                if let Some((expr, _)) = map.get("rows") {
                    if let Value::List(rows) = self.eval_expr(expr)? {
                        for row in rows {
                            grid.push(to_pts3(&row).unwrap_or_default());
                        }
                    }
                }
                let t = self.num_optional(&map, "t")?.unwrap_or(0.02);
                let wrap = self.bool_optional(&map, "wrap_u")?.unwrap_or(false);
                let geometry = ops::thicken_grid(&grid, (t * 0.5) as f32, (t * 0.5) as f32, wrap);
                if geometry.triangle_count() == 0 || t <= 1e-6 {
                    return Err(EvalError::new(
                        "sheet: needs 2 or more rows of the same number (2 or more, 3 with wrap_u) of (x,y,z) points and t > 0",
                        call.span,
                    ));
                }
                self.place_at(geometry, &map, call.span)
            }
            "text3d" | "text" => {
                let map = bind(
                    call,
                    &["text", "size", "depth"],
                    &["text", "size", "depth", "h", "d", "t", "z0", "at", "rot"],
                )?;
                let text = match map.get("text") {
                    Some((expr, span)) => match self.eval_expr(expr)? {
                        Value::Str(s) | Value::Sym(s) => s,
                        other => {
                            return Err(EvalError::new(
                                format!("text3d: text must be a word or string, found {}", other.type_name()),
                                *span,
                            ))
                        }
                    },
                    None => String::new(),
                };
                let size = match self.num_optional(&map, "size")? {
                    Some(size) => size,
                    None => self.num_optional(&map, "h")?.unwrap_or(0.5),
                };
                let depth = match self.num_optional(&map, "depth")? {
                    Some(depth) => depth,
                    None => match self.num_optional(&map, "d")? {
                        Some(depth) => depth,
                        None => self.num_optional(&map, "t")?.unwrap_or(0.1),
                    },
                };
                if text.is_empty()
                    || text.len() > 64
                    || !(size > 1e-5 && depth > 1e-5)
                    || text.bytes().any(|c| c != b' ' && geom::glyph(c) == 99)
                {
                    return Err(EvalError::new(
                        "text3d: needs 1 to 64 characters of A-Z, 0-9, space and - . _ : and size and depth above 0",
                        call.span,
                    ));
                }
                self.placed(geom::text3d_mesh(&text, size, depth), &map, call.span)
            }
            "gear" => {
                let map = bind(
                    call,
                    &["teeth", "module", "h", "pressure_angle", "bore"],
                    &["teeth", "module", "h", "pressure_angle", "bore", "z0", "at", "rot"],
                )?;
                let teeth = self
                    .num_optional(&map, "teeth")?
                    .ok_or_else(|| EvalError::new("gear: needs teeth", call.span))?;
                let module = self.num_optional(&map, "module")?.unwrap_or(1.0);
                let h = self.num_optional(&map, "h")?.unwrap_or(1.0);
                let pressure = self.num_optional(&map, "pressure_angle")?.unwrap_or(20.0);
                let bore = self.num_optional(&map, "bore")?.unwrap_or(0.0);
                let geometry = ops::gear(teeth, module, h, pressure, bore)
                    .map_err(|error| EvalError::new(error, call.span))?;
                self.placed(geometry, &map, call.span)
            }
            "thread" | "helix" => {
                let map = bind(
                    call,
                    &["r_minor", "r_major", "pitch", "turns", "segs"],
                    &["r_minor", "r_major", "pitch", "turns", "segs", "z0", "at", "rot"],
                )?;
                let r0 = self
                    .num_optional(&map, "r_minor")?
                    .ok_or_else(|| EvalError::new("thread: needs r_minor", call.span))?;
                let r1 = self.num_optional(&map, "r_major")?.unwrap_or(r0 * 1.15);
                let pitch = self.num_optional(&map, "pitch")?.unwrap_or(r0 * 0.3);
                let turns = self.num_optional(&map, "turns")?.unwrap_or(4.0);
                let segs = self.num_optional(&map, "segs")?.unwrap_or(28.0);
                if !(segs >= 0.0) || segs != segs.floor() {
                    return Err(EvalError::new(
                        format!("thread: segs must be a whole number >= 0, not {segs}"),
                        call.span,
                    ));
                }
                if !(r0 > 1e-5 && r1 > r0 + 1e-5 && r1.is_finite()) {
                    return Err(EvalError::new(
                        "thread: needs finite 0 < r_minor < r_major",
                        call.span,
                    ));
                }
                if !(pitch > 1e-5 && pitch.is_finite() && turns > 0.25 && turns.is_finite()) {
                    return Err(EvalError::new(
                        "thread: needs finite pitch > 0 and turns > 0.25",
                        call.span,
                    ));
                }
                if !(pitch * turns <= 1e9 && r1 <= 1e9) {
                    return Err(EvalError::new(
                        "thread: too big (length and r_major must be at most 1e9)",
                        call.span,
                    ));
                }
                let rings = (turns * 8.0).ceil().clamp(8.0, 2048.0) as usize;
                let segs = segs.clamp(12.0, 96.0) as usize;
                self.placed(
                    geom::thread_mesh(r0, r1, pitch, pitch * turns, segs, rings),
                    &map,
                    call.span,
                )
            }
            "smooth" => self.smooth_or_flat(call, true),
            "flat" => self.smooth_or_flat(call, false),
            "join" => {
                let args = self.eval_args(call)?;
                let mut joined: Option<MeshValue> = None;
                for value in &args.pos {
                    gather_meshes(value, &mut joined);
                }
                joined
                    .map(Value::Mesh)
                    .ok_or_else(|| EvalError::new("join: takes parts or lists of parts", call.span))
            }
            "inst" | "instance" => self.inst(call),
            "group" => self.group(call),
            "units" | "unit" => {
                let map = bind(call, &["unit"], &["unit"])?;
                let unit = match map.get("unit") {
                    Some((expr, span)) => match self.eval_expr(expr)? {
                        Value::Str(s) | Value::Sym(s) => s,
                        other => {
                            return Err(EvalError::new(
                                format!(
                                    "units: the unit must be a word or string, found {}",
                                    other.type_name()
                                ),
                                *span,
                            ));
                        }
                    },
                    None => "m".to_string(),
                };
                if !UNIT_NAMES.contains(&unit.trim().to_ascii_lowercase().as_str()) {
                    return Err(EvalError::new(
                        format!("units: unknown unit `{unit}` (valid: m, cm, mm, um, in, ft)"),
                        call.span,
                    ));
                }
                self.units = unit;
                Ok(Value::None)
            }
            "del" | "remove" => {
                let map = bind(call, &["name"], &["name"])?;
                let name = match map.get("name") {
                    Some((expr, span)) => match self.eval_expr(expr)? {
                        Value::Str(s) | Value::Sym(s) => s,
                        other => {
                            return Err(EvalError::new(
                                format!(
                                    "del: the part name must be a word or string, found {}",
                                    other.type_name()
                                ),
                                *span,
                            ));
                        }
                    },
                    None => return Err(EvalError::new("del: needs a part name", call.span)),
                };
                // As in Bob: drop the first part with that name, and the name itself.
                if let Some(i) =
                    self.parts.iter().position(|part| part.name.as_deref() == Some(name.as_str()))
                {
                    self.parts.remove(i);
                }
                if let Some(i) = self.vars.iter().rposition(|(n, _)| n == &name) {
                    self.vars.remove(i);
                }
                Ok(Value::None)
            }
            "volume" => {
                let map = bind(call, &["part"], &["part"])?;
                let part = self.mesh_arg(&map, "part", call.span)?;
                Ok(Value::Num(part.geometry.stats().volume))
            }
            "bbox" => {
                let map = bind(call, &["part"], &["part"])?;
                let part = self.mesh_arg(&map, "part", call.span)?;
                let (lo, hi) = part.geometry.bounds().unwrap_or_default();
                Ok(Value::List(vec![point_value(lo), point_value(hi)]))
            }
            "print" => {
                // Bob's print: each value shown, then a space, one log line.
                let mut line = String::new();
                for arg in &call.args {
                    match arg {
                        Arg::Positional(expr) => {
                            let value = self.eval_expr(expr)?;
                            line.push_str(&show(&value));
                            line.push(' ');
                        }
                        Arg::Named { name, value, .. } => {
                            let _ = self.eval_expr(value)?;
                            return Err(EvalError::new(
                                format!("print: `{name}` is a keyword; print takes values"),
                                call.span,
                            ));
                        }
                    }
                }
                self.log.push(line);
                Ok(Value::None)
            }
            "section" => {
                let map = bind(call, &["part", "z"], &["part", "z"])?;
                let part = self.mesh_arg(&map, "part", call.span)?;
                let z = self.num_optional(&map, "z")?.unwrap_or(0.0);
                let (area, loops) = ops::section(&part.geometry, z);
                self.log
                    .push(format!("section z={}: area={:.4} loops={}", fmt_num(z), area, loops));
                Ok(Value::List(vec![Value::Num(area), Value::Num(loops as f64)]))
            }
            "clearance" => {
                // The smallest gap between two meshes, logged as Bob does.
                let map = bind(call, &["a", "b"], &["a", "b"])?;
                let a = self.mesh_arg(&map, "a", call.span)?;
                let b = self.mesh_arg(&map, "b", call.span)?;
                let d = ops::clearance(&a.geometry, &b.geometry, 1e300);
                self.log.push(format!("clearance: {d:.4}"));
                Ok(Value::Num(d))
            }
            // ------------------------------------------------------ animation
            "rig" => self.make_rig(call),
            "pose" => self.pose(call),
            "marker" => self.marker(call),
            "curve" => self.curve(call),
            "face" => self.face(call),
            "clip" => self.clip_settings(call),
            "joints" | "bones" => self.joints(call),
            // ------------------------------------------------------ rendering
            "light" | "lamp" => {
                let args = self.eval_args(call)?;
                let span = call.span;
                let kind_name = args
                    .word(0, "kind")
                    .map(|kind| kind.to_ascii_lowercase())
                    .unwrap_or_else(|| "point".to_string());
                let kind = match kind_name.as_str() {
                    "sun" | "directional" => render::LightKind::Sun,
                    "area" => render::LightKind::Area,
                    "spot" => render::LightKind::Spot,
                    // anything else is a point light.
                    _ => render::LightKind::Point,
                };
                let color = args.color(99, "color", span)?.unwrap_or([1.0, 1.0, 1.0]);
                let power = match args.opt_num(99, "power", span)? {
                    Some(power) => power,
                    None => args.opt_num(99, "strength", span)?.unwrap_or(
                        if kind == render::LightKind::Sun { 3.0 } else { 800.0 },
                    ),
                } as f32;
                let size = match args.get(99, "size") {
                    Some(Value::List(xs) | Value::Tuple(xs)) if xs.len() == 2 => {
                        let width = as_num(&xs[0]).ok_or_else(|| {
                            EvalError::new("light: size= must be a number or (w, h)", span)
                        })?;
                        let height = as_num(&xs[1]).ok_or_else(|| {
                            EvalError::new("light: size= must be a number or (w, h)", span)
                        })?;
                        (width.max(0.0) as f32, height.max(0.0) as f32)
                    }
                    Some(value) => {
                        let side = as_num(value).ok_or_else(|| {
                            EvalError::new("light: size= must be a number or (w, h)", span)
                        })?;
                        (side.max(0.0) as f32, 0.0)
                    }
                    None => (1.0, 0.0),
                };
                let radius = args
                    .opt_num(99, "radius", span)?
                    .unwrap_or(if kind == render::LightKind::Sun { 0.5 } else { 0.1 })
                    as f32;
                // A spot's cone: the full angle in degrees and the soft share
                // of its edge, Bob's defaults.
                let angle = args.opt_num(99, "angle", span)?.unwrap_or(45.0) as f32;
                let blend = args.opt_num(99, "blend", span)?.unwrap_or(0.15) as f32;
                let ats = match args.get(99, "at") {
                    Some(value) => placements_of(value).ok_or_else(|| {
                        EvalError::new(
                            format!(
                                "{}: at= must be a point or a list of points",
                                call.name
                            ),
                            span,
                        )
                    })?,
                    None => vec![Vec3::new(3.0, -3.0, 5.0)],
                };
                let look = args.point(99, "look");
                let given_dir = args.point(99, "dir");
                for at in ats {
                    let dir = match kind {
                        // Kept as the direction toward the sun.
                        render::LightKind::Sun => match (look, given_dir) {
                            (Some(look), _) => (at - look).normalize_or(Vec3::Z),
                            (None, Some(dir)) => -dir.normalize_or(Vec3::NEG_Z),
                            (None, None) => Vec3::new(0.3, -0.4, 1.0).normalize(),
                        },
                        // Area: the direction the rectangle emits.
                        _ => match (look, given_dir) {
                            (Some(look), _) => (look - at).normalize_or(Vec3::NEG_Z),
                            (None, Some(dir)) => dir.normalize_or(Vec3::NEG_Z),
                            (None, None) => Vec3::new(-0.3, 0.4, -1.0).normalize(),
                        },
                    };
                    self.scene.lights.push(render::Light {
                        kind,
                        at,
                        dir,
                        color,
                        power,
                        size,
                        radius,
                        angle,
                        blend,
                    });
                }
                Ok(Value::None)
            }
            "sun" => {
                let args = self.eval_args(call)?;
                let span = call.span;
                // Bob's sun shines along dir=; the light stores where it is.
                let dir = args
                    .point(0, "dir")
                    .unwrap_or(Vec3::new(-0.4, 0.5, -0.75))
                    .normalize_or(Vec3::NEG_Z);
                let color = args.color(99, "color", span)?.unwrap_or([1.0, 0.96, 0.9]);
                let strength = match args.opt_num(99, "strength", span)? {
                    Some(strength) => strength,
                    None => args.opt_num(99, "power", span)?.unwrap_or(3.0),
                };
                let radius = args.opt_num(99, "angle", span)?.unwrap_or(0.5) as f32;
                self.scene.lights.push(render::Light {
                    kind: render::LightKind::Sun,
                    at: Vec3::ZERO,
                    dir: -dir,
                    color,
                    power: strength.max(0.0) as f32,
                    size: (0.0, 0.0),
                    radius,
                    angle: 0.0,
                    blend: 0.0,
                });
                Ok(Value::None)
            }
            "camera" => {
                let args = self.eval_args(call)?;
                let span = call.span;
                if let Some(at) = args.point(0, "at").or_else(|| args.point(99, "eye")) {
                    self.scene.camera.eye = at;
                }
                if let Some(look) = args.point(1, "look").or_else(|| args.point(99, "target")) {
                    self.scene.camera.look = look;
                }
                if let Some(fov) = args.opt_num(99, "fov", span)? {
                    self.scene.camera.fov = fov as f32;
                }
                if let Some(aperture) = args.opt_num(99, "aperture", span)? {
                    self.scene.camera.aperture = aperture.max(0.0) as f32;
                }
                if let Some(focus) = args.opt_num(99, "focus", span)? {
                    self.scene.camera.focus = focus.max(0.0) as f32;
                }
                // ortho= is accepted but not implemented.
                self.scene.camera.set = true;
                Ok(Value::None)
            }
            "world" | "sky" => {
                let args = self.eval_args(call)?;
                let span = call.span;
                {
                    let world = &mut self.scene.world;
                    if let Some(color) = args.color(99, "color", span)? {
                        world.top = color;
                        world.horizon = color;
                        world.bottom = color;
                    }
                    if let Some(color) = args.color(99, "top", span)? {
                        world.top = color;
                    }
                    if let Some(color) = args.color(99, "horizon", span)? {
                        world.horizon = color;
                    }
                    if let Some(color) = args.color(99, "bottom", span)? {
                        world.bottom = color;
                    }
                    if let Some(strength) = args.opt_num(99, "strength", span)? {
                        world.strength = strength.max(0.0) as f32;
                    }
                    // physical= first, as in Bob: it can turn the sun on, and
                    // an explicit sun_strength= afterwards still wins.
                    if let Some(physical) = args.opt_num(99, "physical", span)? {
                        world.physical = physical.max(0.0) as f32;
                    }
                    if world.physical > 0.0 && world.sun_strength == 0.0 {
                        world.sun_strength = 3.0;
                    }
                    if let Some(fog) = args.opt_num(99, "fog", span)? {
                        world.fog = fog.max(0.0) as f32;
                    }
                    if let Some(color) = args.color(99, "fog_color", span)? {
                        world.fog_color = color;
                    }
                    if let Some(height) = args.opt_num(99, "fog_height", span)? {
                        world.fog_height = height.max(0.0) as f32;
                    }
                    if let Some(color) = args.color(99, "glow", span)? {
                        world.glow = color;
                    }
                    if let Some(height) = args.opt_num(99, "glow_height", span)? {
                        world.glow_height = height.max(0.0) as f32;
                    }
                    if let Some(sun) = args.point(99, "sun") {
                        world.sun_dir = sun.normalize_or(Vec3::Z);
                        if world.sun_strength <= 0.0 {
                            world.sun_strength = 3.0;
                        }
                    }
                    if let Some(strength) = args.opt_num(99, "sun_strength", span)? {
                        world.sun_strength = strength.max(0.0) as f32;
                    }
                    if let Some(color) = args.color(99, "sun_color", span)? {
                        world.sun_color = color;
                    }
                    if let Some(size) = args.opt_num(99, "sun_size", span)? {
                        world.sun_size = size as f32;
                    }
                    // An equirectangular HDRI replaces the gradient sky; the
                    // renderer loads it when it prepares the scene.
                    match args.get(99, "hdri") {
                        Some(Value::Str(path)) | Some(Value::Sym(path)) => {
                            world.hdri = Some(path.clone());
                        }
                        Some(Value::Bool(false)) | Some(Value::None) => world.hdri = None,
                        Some(Value::Num(n)) if *n == 0.0 => world.hdri = None,
                        Some(other) => {
                            return Err(EvalError::new(
                                format!(
                                    "world: hdri= must be a file name, found {}",
                                    other.type_name()
                                ),
                                span,
                            ));
                        }
                        None => {}
                    }
                }
                // Extensions: world(sky=colour|false) and world(ground=...).
                match args.get(99, "sky") {
                    Some(Value::Bool(false)) => self.scene.world.strength = 0.0,
                    Some(Value::Num(n)) if *n == 0.0 => self.scene.world.strength = 0.0,
                    Some(Value::Bool(_)) | Some(Value::Num(_)) | None => {}
                    Some(value) => {
                        let color = parse_color(value, span)?;
                        self.scene.world.top = color;
                        self.scene.world.horizon = color;
                        self.scene.world.bottom = color;
                    }
                }
                match args.get(99, "ground") {
                    Some(Value::Bool(false)) => self.scene.ground.enabled = false,
                    Some(Value::Num(n)) if *n == 0.0 => self.scene.ground.enabled = false,
                    Some(Value::Bool(_)) | Some(Value::Num(_)) => {
                        self.scene.ground.enabled = true;
                    }
                    Some(value) => {
                        self.scene.ground.enabled = true;
                        self.scene.ground.color = parse_color(value, span)?;
                    }
                    None => {}
                }
                // world() called: no automatic studio rig or sky dimming.
                self.scene.world.set = true;
                Ok(Value::None)
            }
            "ground" | "floor" => {
                let args = self.eval_args(call)?;
                let span = call.span;
                self.scene.ground.enabled = true;
                if let Some(preset) = args.word(0, "name").and_then(|name| material_preset(&name)) {
                    self.scene.ground.color = preset.color;
                    self.scene.ground.metallic = preset.metallic;
                    self.scene.ground.roughness = preset.roughness;
                }
                if let Some(color) = args.color(99, "color", span)? {
                    self.scene.ground.color = color;
                }
                if let Some(metallic) = args.opt_num(99, "metallic", span)? {
                    self.scene.ground.metallic = metallic.clamp(0.0, 1.0) as f32;
                }
                if let Some(roughness) = args.opt_num(99, "roughness", span)? {
                    self.scene.ground.roughness = roughness.clamp(0.0, 1.0) as f32;
                }
                Ok(Value::None)
            }
            "render" | "settings" => {
                let args = self.eval_args(call)?;
                let span = call.span;
                let settings = &mut self.scene.settings;
                if let Some(size) = args.get(99, "size") {
                    match size {
                        Value::List(xs) | Value::Tuple(xs) if xs.len() == 2 => {
                            let width = as_num(&xs[0]).ok_or_else(|| {
                                EvalError::new("render: size= must be (width, height)", span)
                            })?;
                            let height = as_num(&xs[1]).ok_or_else(|| {
                                EvalError::new("render: size= must be (width, height)", span)
                            })?;
                            settings.width = width.max(1.0) as usize;
                            settings.height = height.max(1.0) as usize;
                        }
                        value => {
                            let side = as_num(value).ok_or_else(|| {
                                EvalError::new("render: size= must be (width, height)", span)
                            })?;
                            settings.width = side.max(1.0) as usize;
                            settings.height = settings.width;
                        }
                    }
                }
                if let Some(spp) = args.opt_num(99, "spp", span)? {
                    settings.spp = spp.max(1.0) as usize;
                }
                if let Some(bounces) = args.opt_num(99, "bounces", span)? {
                    settings.bounces = bounces.max(1.0) as usize;
                }
                if let Some(clamp) = args.opt_num(99, "clamp", span)? {
                    settings.clamp = clamp.max(0.0) as f32;
                }
                if let Some(exposure) = args.opt_num(99, "exposure", span)? {
                    settings.exposure = exposure as f32;
                }
                if let Some(seed) = args.opt_num(99, "seed", span)? {
                    settings.seed = seed.max(0.0) as u64;
                }
                if let Some(threads) = args.opt_num(99, "threads", span)? {
                    settings.threads = threads.max(0.0) as usize;
                }
                if let Some(frames) = args.opt_num(99, "frames", span)? {
                    settings.frames = frames.max(1.0) as usize;
                }
                if let Some(fps) = args.opt_num(99, "fps", span)? {
                    if !fps.is_finite() || fps <= 0.0 {
                        return Err(EvalError::new("render: fps must be above 0", span));
                    }
                    settings.fps = fps;
                }
                if let Some(ground) = args.flag(99, "ground") {
                    settings.ground = ground;
                }
                if let Some(denoise) = args.flag(99, "denoise") {
                    settings.denoise = denoise;
                }
                if let Some(bloom) = args.opt_num(99, "bloom", span)? {
                    settings.bloom = bloom.max(0.0) as f32;
                }
                if let Some(lens) = args.opt_num(99, "lens", span)? {
                    settings.lens = lens.max(0.0) as f32;
                }
                if let Some(transparent) = args.flag(99, "transparent") {
                    settings.transparent = transparent;
                }
                if let Some(view) = args.word(99, "view") {
                    settings.view = match view.to_ascii_lowercase().as_str() {
                        "iso" => 0,
                        "front" => 1,
                        "back" => 2,
                        "left" => 3,
                        "right" => 4,
                        "top" => 5,
                        other => {
                            return Err(EvalError::new(
                                format!(
                                    "view= must be iso, front, back, left, right or top, found `{other}`"
                                ),
                                span,
                            ));
                        }
                    };
                }
                if let Some(studio) = args.flag(99, "studio") {
                    settings.studio = studio;
                }
                if let Some(tonemap) = args.word(99, "tonemap") {
                    settings.tonemap = match tonemap.to_ascii_lowercase().as_str() {
                        "none" | "linear" => render::Tonemap::None,
                        _ => render::Tonemap::Aces,
                    };
                }
                if let Some(round) = args.opt_num(99, "round", span)? {
                    settings.round = round.max(0.0) as f32;
                }
                Ok(Value::None)
            }
            "add" | "union"
                if call.args.len() == 1 && matches!(call.args.first(), Some(Arg::Positional(_))) =>
            {
                // Bob's add with one argument and no at= just returns the mesh;
                // a list of meshes is merged into one part by union.
                let args = self.eval_args(call)?;
                let Some(value) = args.pos.first() else {
                    return Err(EvalError::new("add: needs a mesh", call.span));
                };
                self.mesh_value_union(value.clone(), call.span).map(Value::Mesh)
            }
            "move" | "translate" | "rot" | "rotate" | "scale" | "add" | "cut" | "subtract"
            | "difference" | "intersect" | "union" | "mat" | "material" | "color" | "shader"
            | "bevel" | "fillet"
            | "chamfer" | "mirror" | "array" | "radial" | "shell" | "solidify" | "hollow"
            | "subsurf" | "subdivide" | "align" | "align_z0" | "on" | "offset" | "deform" => {
                Err(EvalError::new(
                    format!("`{}` is an operation: put it after a mesh with `|`", call.name),
                    call.span,
                ))
            }
            other => Err(EvalError::new(format!("unknown function `{other}`"), call.span)),
        }
    }

    fn apply_op(&mut self, call: &Call, value: Value) -> Result<Value, EvalError> {
        // A list of meshes assigned to a name becomes one part: concatenated
        // for join, unioned for everything else (Bob's `a.mesh` / `gather`).
        let value = match value {
            list @ (Value::List(_) | Value::Tuple(_)) if call.name == "join" => {
                let mut joined: Option<MeshValue> = None;
                gather_meshes(&list, &mut joined);
                match joined {
                    Some(mesh) => Value::Mesh(mesh),
                    None => list,
                }
            }
            list @ (Value::List(_) | Value::Tuple(_)) => {
                Value::Mesh(self.mesh_value_union(list, call.span)?)
            }
            other => other,
        };
        let Value::Mesh(mut mesh) = value else {
            return Err(EvalError::new(
                format!("`{}` needs a mesh before it (use `shape(...) | {}(...)`)", call.name, call.name),
                call.span,
            ));
        };
        match call.name.as_str() {
            "move" | "translate" => {
                let map = bind(call, &["x", "y", "z"], &["x", "y", "z"])?;
                let x = self.num_optional(&map, "x")?.unwrap_or(0.0);
                let y = self.num_optional(&map, "y")?.unwrap_or(0.0);
                let z = self.num_optional(&map, "z")?.unwrap_or(0.0);
                mesh.geometry.transform(Mat4::from_translation(Vec3::new(x as f32, y as f32, z as f32)));
            }
            "rot" | "rotate" => {
                let map = bind(call, &["x", "y", "z", "deg"], &["x", "y", "z", "deg"])?;
                let x = self.num_optional(&map, "x")?.unwrap_or(0.0);
                let y = self.num_optional(&map, "y")?.unwrap_or(0.0);
                let z = self.num_optional(&map, "z")?.unwrap_or(0.0);
                let degrees = self.bool_optional(&map, "deg")?.unwrap_or(true);
                let rotation = if degrees {
                    Vec3::new(x as f32, y as f32, z as f32)
                } else {
                    Vec3::new(x.to_degrees() as f32, y.to_degrees() as f32, z.to_degrees() as f32)
                };
                // X first, then Y, then Z.
                mesh.geometry.transform(euler_matrix(rotation));
            }
            "scale" => {
                let map = bind(call, &["x", "y", "z"], &["x", "y", "z"])?;
                let x = self.num_optional(&map, "x")?;
                let y = self.num_optional(&map, "y")?;
                let z = self.num_optional(&map, "z")?;
                let scale = match (x, y, z) {
                    (Some(s), None, None) => Vec3::splat(s as f32),
                    (Some(x), Some(y), Some(z)) => Vec3::new(x as f32, y as f32, z as f32),
                    (None, None, None) => {
                        return Err(EvalError::new("`scale` needs a factor: `scale(s)` or `scale(x, y, z)`", call.span));
                    }
                    _ => {
                        return Err(EvalError::new("`scale` takes either one factor or three", call.span));
                    }
                };
                if scale.x == 0.0 || scale.y == 0.0 || scale.z == 0.0 || !scale.is_finite() {
                    return Err(EvalError::new("`scale` factors must be finite and non-zero", call.span));
                }
                mesh.geometry.transform(Mat4::from_scale(scale));
            }
            "bevel" | "fillet" | "chamfer" => {
                let map = bind(call, &["edges", "w", "segs"], &["edges", "w", "segs"])?;
                let selector = match map.get("edges") {
                    Some((expr, span)) => match self.eval_expr(expr)? {
                        Value::Sym(s) | Value::Str(s) => s,
                        other => {
                            return Err(EvalError::new(
                                format!(
                                    "`{}`: the edges come first as a word or string \
                                     (top_rim, all, ...), found {}",
                                    call.name,
                                    other.type_name()
                                ),
                                *span,
                            ));
                        }
                    },
                    None => "all".to_string(),
                };
                let w = self.num_optional(&map, "w")?.unwrap_or(0.1);
                let segs = match self.num_optional(&map, "segs")? {
                    Some(value) => {
                        if !value.is_finite() || value < 1.0 {
                            return Err(EvalError::new("`segs` must be at least 1", call.span));
                        }
                        value.round().min(64.0) as usize
                    }
                    None if call.name == "fillet" => 4,
                    None => 1,
                };
                mesh.geometry = crate::bevel::bevel(&mesh.geometry, &selector, w, segs)
                    .map_err(|error| EvalError::new(error, call.span))?;
                // The bevel rebuilt the normals flat; a shading angle set earlier
                // still applies, as Bob's mesh-level smooth angle would.
                if let Some(angle) = mesh.smooth {
                    mesh.shade(angle);
                }
            }
            "mirror" => {
                let map = bind(call, &["axis"], &["axis"])?;
                let axis = self.axis_arg(&map, "axis", 0, call.span)?;
                mesh.geometry = ops::mirror(&mesh.geometry, axis)
                    .map_err(|error| EvalError::new(error, call.span))?;
            }
            "array" => {
                let map = bind(call, &["n", "step"], &["n", "step", "at"])?;
                let offsets: Vec<Vec3> = if map.contains_key("at") {
                    // bobeRS extension: at= places the copies at explicit offsets,
                    // like add(at=), instead of n steps.
                    let points = self.placements_optional(&map, "at")?.unwrap_or_default();
                    if points.is_empty() {
                        return Err(EvalError::new("array: at= needs at least one point", call.span));
                    }
                    if points.len() > MAX_COPIES {
                        return Err(EvalError::new("array: at most 256 copies", call.span));
                    }
                    points
                } else {
                    let n = self.copy_count(&map, 2.0, call.span)?;
                    let step = self.vec3_optional(&map, "step")?.unwrap_or(Vec3::X);
                    (0..n).map(|i| step * i as f32).collect()
                };
                mesh.geometry = ops::array(&mesh.geometry, &offsets)
                    .map_err(|error| EvalError::new(error, call.span))?;
            }
            "radial" => {
                let map = bind(call, &["n", "r", "axis"], &["n", "r", "axis"])?;
                let n = self.copy_count(&map, 6.0, call.span)?;
                let r = self.num_optional(&map, "r")?.unwrap_or(0.0);
                let axis = self.axis_arg(&map, "axis", 2, call.span)?;
                mesh.geometry = ops::radial(&mesh.geometry, n, r, axis)
                    .map_err(|error| EvalError::new(error, call.span))?;
            }
            "shell" | "solidify" | "hollow" => {
                let map = bind(call, &["t", "open_top"], &["t", "open_top", "offset"])?;
                let t = self.num_optional(&map, "t")?.unwrap_or(0.1);
                if !t.is_finite() || t <= 0.0 {
                    return Err(EvalError::new("thickness must be a positive number", call.span));
                }
                // Sculta's solidify(t, offset=-1): only walls inside are made.
                if call.name != "shell" {
                    if let Some(offset) = self.num_optional(&map, "offset")? {
                        if offset != -1.0 {
                            return Err(EvalError::new(
                                "solidify: only offset=-1 (walls inside the surface) is supported",
                                call.span,
                            ));
                        }
                    }
                }
                // shell opens the top by default; solidify closes it, as in Bob.
                let open = self.bool_optional(&map, "open_top")?.unwrap_or(call.name == "shell");
                mesh.geometry = if call.name == "shell" {
                    ops::shell(&mesh.geometry, t, open)
                } else {
                    ops::solidify(&mesh.geometry, t, open)
                }
                .map_err(|error| EvalError::new(error, call.span))?;
            }
            "subsurf" | "subdivide" => {
                let map = bind(call, &["levels", "crease"], &["levels", "crease"])?;
                let levels = self.num_optional(&map, "levels")?.unwrap_or(1.0);
                if !levels.is_finite() || levels < 0.0 {
                    return Err(EvalError::new("`levels` must be zero or more", call.span));
                }
                let levels = levels.round().min(4.0) as usize;
                // crease= an angle in degrees, or true for Sculta's 55 (true reads as 1).
                let crease = self.num_optional(&map, "crease")?.unwrap_or(0.0);
                let crease = if crease == 1.0 { 55.0 } else { crease };
                if !crease.is_finite() || !(0.0..=180.0).contains(&crease) {
                    return Err(EvalError::new(
                        "`crease` must be an angle from 0 to 180 degrees",
                        call.span,
                    ));
                }
                mesh.geometry = ops::subsurf(&mesh.geometry, levels, crease);
                if let Some(angle) = mesh.smooth {
                    mesh.shade(angle);
                }
            }
            "offset" => {
                let map = bind(call, &["t"], &["t"])?;
                let t = self.num_optional(&map, "t")?.unwrap_or(0.1);
                if !t.is_finite() {
                    return Err(EvalError::new(
                        "offset: the distance must be a finite number",
                        call.span,
                    ));
                }
                // Bob's offset(t) is offset_inward(-t): positive moves the surface out.
                mesh.geometry = ops::offset_inward(&mesh.geometry, -t)
                    .map_err(|error| EvalError::new(error, call.span))?;
            }
            "deform" => {
                mesh.geometry = self.deform_op(call, &mesh.geometry)?;
            }
            "align" => {
                let map = bind(call, &["axis", "mode", "val"], &["axis", "mode", "val"])?;
                let axis = self.axis_arg(&map, "axis", 2, call.span)?;
                let mode = match map.get("mode") {
                    Some((expr, span)) => match self.eval_expr(expr)? {
                        Value::Sym(word) | Value::Str(word)
                            if ["min", "center", "max"].contains(&word.as_str()) =>
                        {
                            word
                        }
                        other => {
                            return Err(EvalError::new(
                                format!(
                                    "align: mode must be min, center or max, found {}",
                                    other.type_name()
                                ),
                                *span,
                            ));
                        }
                    },
                    None => "center".to_string(),
                };
                let val = self.num_optional(&map, "val")?.unwrap_or(0.0);
                ops::align(&mut mesh.geometry, axis, &mode, val);
            }
            "align_z0" => {
                let map = bind(call, &["z"], &["z"])?;
                let z = self.num_optional(&map, "z")?.unwrap_or(0.0);
                ops::align(&mut mesh.geometry, 2, "min", z);
            }
            "on" => {
                let map = bind(call, &["base"], &["base"])?;
                let base = self.mesh_arg(&map, "base", call.span)?;
                let top = base.geometry.bounds().map(|(_, hi)| hi.z).unwrap_or(0.0);
                ops::align(&mut mesh.geometry, 2, "min", top as f64);
            }
            "add" => {
                // Bob's add is a boolean union; at= copies are unioned first.
                // With no tool it just gives the part back (already merged).
                if !call.args.is_empty() {
                    let map = bind(call, &["mesh"], &["mesh", "at"])?;
                    let tool = self.tool_at(&map, call.span)?;
                    self.warn_lost_material(&mesh.material, &tool.material, call.span);
                    mesh.geometry =
                        boolean::boolean(&mesh.geometry, &tool.geometry, BoolOp::Union).map_err(
                            |error| EvalError::new(format!("`add` failed: {error}"), call.span),
                        )?;
                }
            }
            "cut" | "intersect" | "union" | "subtract" | "difference" => {
                let map = bind(call, &["mesh"], &["mesh", "at"])?;
                let other = self.tool_at(&map, call.span)?;
                let op = match call.name.as_str() {
                    "cut" | "subtract" | "difference" => BoolOp::Cut,
                    "intersect" => BoolOp::Intersect,
                    _ => BoolOp::Union,
                };
                // Bob says when a cut's tool box misses the part entirely: the
                // usual slip is a cutter at the wrong place.
                if op == BoolOp::Cut {
                    if let (Some((blo, bhi)), Some((tlo, thi))) =
                        (mesh.geometry.bounds(), other.geometry.bounds())
                    {
                        if !boxes_overlap(blo, bhi, tlo, thi, 0.0) {
                            self.warn(call.span, "cut misses the part".to_string());
                        }
                    }
                }
                if matches!(op, BoolOp::Union) {
                    self.warn_lost_material(&mesh.material, &other.material, call.span);
                }
                mesh.geometry = boolean::boolean(&mesh.geometry, &other.geometry, op).map_err(
                    |error| EvalError::new(format!("`{}` failed: {error}", call.name), call.span),
                )?;
            }
            "join" => {
                if !call.args.is_empty() {
                    let map = bind(call, &["mesh"], &["mesh"])?;
                    let other = self.mesh_arg_concat(&map, "mesh", call.span)?;
                    mesh.geometry.append(&other.geometry);
                }
            }
            "smooth" => {
                let map = bind(call, &["angle"], &["angle"])?;
                let angle = self.num_optional(&map, "angle")?.unwrap_or(35.0);
                mesh.shade(angle);
            }
            "flat" => {
                bind(call, &[], &[])?;
                mesh.shade(0.0);
            }
            "mat" | "material" => {
                // Bob's first argument is the preset/name and color= is keyword-only;
                // bobeRS also accepts a positional colour, as it always has.
                let map = bind(
                    call,
                    &["name"],
                    &[
                        "name", "color", "alpha", "metallic", "roughness", // stored
                        "emission", "emissive", "transmission", "ior", "clearcoat", "sheen",
                        "clearcoat_roughness", "sheen_roughness", "sheen_color", "edge",
                        "depth",
                        "texture", "rough_tex", "bump_tex", "tscale", // stored: the maps and their tile size
                        "bump", "shader", "color2", "scale", "lit", "snow", "plank", // stored: the shader
                        "round", // stored: rounded-edge shading radius
                        "wear", "rough_var", // stored: surface finish
                        "aniso", "brush", // stored: brushed-metal grooves
                        "dirt", // stored: grime in crevices
                        "subsurface", "sss_radius", "sss_color", // stored: the random walk
                        "faces", // checked, not stored
                    ],
                )?;
                // These material fields are evaluated (so errors still surface)
                // but have no effect yet.
                for key in ["faces"] {
                    if let Some((expr, _)) = map.get(key) {
                        let _ = self.eval_expr(expr)?;
                    }
                }
                // Sculta's faces= paints only some faces; Bob has one material a part.
                if map.contains_key("faces") {
                    self.warn(
                        call.span,
                        "mat(faces=) is not supported: the material covers the whole part"
                            .to_string(),
                    );
                }
                let mut known_name = true;
                if let Some((expr, span)) = map.get("name") {
                    let value = self.eval_expr(expr)?;
                    match &value {
                        Value::Str(name) | Value::Sym(name) => {
                            known_name = false;
                            if let Some(preset) = material_preset(name) {
                                mesh.material = preset;
                                known_name = true;
                            } else if name.starts_with('#') {
                                // A hex-looking name is a colour attempt: validate it.
                                mesh.material.color = parse_color_str(name)
                                    .map_err(|message| EvalError::new(message, *span))?;
                                known_name = true;
                            } else if let Ok(color) = parse_color_str(name) {
                                mesh.material.color = color;
                                known_name = true;
                            }
                            // Any other word is just a material name: no preset.
                            // Bob keeps the name whatever it resolved to.
                            mesh.material.name = name.clone();
                        }
                        other => mesh.material.color = parse_color(other, *span)?,
                    }
                }
                // Bob's shader preset (lang.rt `apply_material`): a shader= naming
                // the alpine or windows pattern applies that shader's named preset
                // first, so its colours, scale, bump and glow are set. Explicit
                // arguments below still override it. A non-string is ignored, as
                // Bob ignores it.
                let shader_name = match map.get("shader") {
                    Some((expr, _)) => match self.eval_expr(expr)? {
                        Value::Str(name) | Value::Sym(name) => Some(name),
                        _ => None,
                    },
                    None => None,
                };
                if let Some(name) = &shader_name {
                    if matches!(name.as_str(), "alpine" | "windows") {
                        if let Some(preset) = material_preset(name) {
                            mesh.material = preset;
                        }
                    }
                }
                if let Some((expr, span)) = map.get("color") {
                    let value = self.eval_expr(expr)?;
                    mesh.material.color = parse_color(&value, *span)?;
                }
                if let Some(metallic) = self.num_optional(&map, "metallic")? {
                    mesh.material.metallic = metallic.clamp(0.0, 1.0) as f32;
                }
                if let Some(roughness) = self.num_optional(&map, "roughness")? {
                    mesh.material.roughness = roughness.clamp(0.0, 1.0) as f32;
                }
                if let Some((expr, span)) = map.get("emissive") {
                    let value = self.eval_expr(expr)?;
                    mesh.material.emissive = parse_color(&value, *span)?;
                }
                if let Some(emission) = self.num_optional(&map, "emission")? {
                    mesh.material.emission = emission.max(0.0) as f32;
                }
                if let Some(transmission) = self.num_optional(&map, "transmission")? {
                    mesh.material.transmission = transmission.clamp(0.0, 1.0) as f32;
                }
                if let Some(ior) = self.num_optional(&map, "ior")? {
                    mesh.material.ior = ior.clamp(1.0, 4.0) as f32;
                }
                if let Some(clearcoat) = self.num_optional(&map, "clearcoat")? {
                    mesh.material.clearcoat = clearcoat.clamp(0.0, 1.0) as f32;
                }
                if let Some(roughness) = self.num_optional(&map, "clearcoat_roughness")? {
                    mesh.material.clearcoat_roughness = roughness.clamp(0.0, 1.0) as f32;
                }
                if let Some(sheen) = self.num_optional(&map, "sheen")? {
                    mesh.material.sheen = sheen.clamp(0.0, 1.0) as f32;
                }
                if let Some(roughness) = self.num_optional(&map, "sheen_roughness")? {
                    mesh.material.sheen_roughness = roughness.clamp(0.0, 1.0) as f32;
                }
                if let Some((expr, span)) = map.get("sheen_color") {
                    let value = self.eval_expr(expr)?;
                    mesh.material.sheen_color = parse_color(&value, *span)?;
                }
                if let Some((expr, span)) = map.get("edge") {
                    let value = self.eval_expr(expr)?;
                    mesh.material.edge = parse_color(&value, *span)?;
                }
                if let Some(depth) = self.num_optional(&map, "depth")? {
                    mesh.material.depth = depth.max(0.0) as f32;
                }
                if let Some(alpha) = self.num_optional(&map, "alpha")? {
                    mesh.material.alpha = alpha.clamp(0.0, 1.0) as f32;
                }
                // Image maps: an image path (PNG), sampled through the mesh's
                // texture coordinates; one tile spans `tscale` metres. Bob's
                // three slots are the colour, roughness and bump (height) maps.
                let old_maps = (
                    mesh.material.texture.clone(),
                    mesh.material.rough_texture.clone(),
                    mesh.material.bump_texture.clone(),
                );
                for (key, slot) in [("texture", 0u8), ("rough_tex", 1), ("bump_tex", 2)] {
                    let Some((expr, span)) = map.get(key) else { continue };
                    let value = self.eval_expr(expr)?;
                    let field = match slot {
                        0 => &mut mesh.material.texture,
                        1 => &mut mesh.material.rough_texture,
                        _ => &mut mesh.material.bump_texture,
                    };
                    match &value {
                        Value::Str(path) | Value::Sym(path) => *field = Some(path.clone()),
                        Value::Bool(false) | Value::None => *field = None,
                        Value::Num(n) if *n == 0.0 => *field = None,
                        other => {
                            return Err(EvalError::new(
                                format!(
                                    "{key}= must be an image file name, found {}",
                                    other.type_name()
                                ),
                                *span,
                            ));
                        }
                    }
                }
                // A photo replaces the procedural pattern, untinted unless
                // color= is given (Bob: the map times the material colour).
                let new_maps = (
                    mesh.material.texture.clone(),
                    mesh.material.rough_texture.clone(),
                    mesh.material.bump_texture.clone(),
                );
                if new_maps != old_maps {
                    mesh.material.shader.clear();
                    if !map.contains_key("color") {
                        mesh.material.color = [1.0, 1.0, 1.0];
                    }
                }
                if let Some(bump) = self.num_optional(&map, "bump")? {
                    mesh.material.bump = bump as f32;
                }
                if let Some(tscale) = self.num_optional(&map, "tscale")? {
                    mesh.material.tscale = tscale.max(1e-3) as f32;
                }
                if let Some(name) = shader_name {
                    mesh.material.shader = name;
                }
                if let Some((expr, span)) = map.get("color2") {
                    let value = self.eval_expr(expr)?;
                    mesh.material.color2 = parse_color(&value, *span)?;
                }
                if let Some(scale) = self.num_optional(&map, "scale")? {
                    mesh.material.shader_scale = scale.max(1e-3) as f32;
                }
                if let Some(lit) = self.num_optional(&map, "lit")? {
                    mesh.material.lit = lit.clamp(0.0, 1.0) as f32;
                }
                if let Some(snow) = self.num_optional(&map, "snow")? {
                    mesh.material.snow = snow as f32;
                }
                // `plank=` is Bob's name for the wood boards' width (the `snow` field).
                if let Some(plank) = self.num_optional(&map, "plank")? {
                    mesh.material.snow = plank as f32;
                }
                if let Some(round) = self.num_optional(&map, "round")? {
                    mesh.material.round = round.max(0.0) as f32;
                }
                if let Some(wear) = self.num_optional(&map, "wear")? {
                    mesh.material.wear = wear.clamp(0.0, 1.0) as f32;
                }
                if let Some(rough_var) = self.num_optional(&map, "rough_var")? {
                    mesh.material.rough_var = rough_var.clamp(0.0, 1.0) as f32;
                }
                if let Some(aniso) = self.num_optional(&map, "aniso")? {
                    mesh.material.aniso = aniso.clamp(0.0, 1.0) as f32;
                }
                if let Some(dirt) = self.num_optional(&map, "dirt")? {
                    mesh.material.dirt = dirt.clamp(0.0, 1.0) as f32;
                }
                if let Some(subsurface) = self.num_optional(&map, "subsurface")? {
                    mesh.material.subsurface = subsurface.clamp(0.0, 1.0) as f32;
                }
                if let Some((expr, span)) = map.get("sss_radius") {
                    // A length, not a colour: one number is grey, a tuple is per channel.
                    mesh.material.sss_radius = match self.eval_expr(expr)? {
                        Value::Num(r) => [(r as f32).max(0.0); 3],
                        Value::Tuple(items) | Value::List(items) if items.len() == 3 => {
                            let mut radius = [0.0f32; 3];
                            for (slot, item) in radius.iter_mut().zip(&items) {
                                let Value::Num(r) = item else {
                                    return Err(EvalError::new(
                                        "sss_radius components must be numbers".to_string(),
                                        *span,
                                    ));
                                };
                                *slot = (*r as f32).max(0.0);
                            }
                            radius
                        }
                        other => {
                            return Err(EvalError::new(
                                format!(
                                    "sss_radius= must be a number or (r,g,b), found {}",
                                    other.type_name()
                                ),
                                *span,
                            ));
                        }
                    };
                }
                if let Some((expr, span)) = map.get("sss_color") {
                    let value = self.eval_expr(expr)?;
                    mesh.material.sss_color = parse_color(&value, *span)?;
                }
                if let Some((expr, _)) = map.get("brush") {
                    if let Value::Str(word) | Value::Sym(word) = self.eval_expr(expr)? {
                        // Bob's words, exactly: anything else is the default frame.
                        mesh.material.brush = match word.as_str() {
                            "spun" => 1,
                            "sunburst" => 2,
                            _ => 0,
                        };
                    }
                }
                // Bob warns when a material name resolved to nothing and no
                // keyword argument gave the material anything: it will look plain.
                if !known_name && !map.keys().any(|key| key != "name") {
                    self.warn(
                        call.span,
                        format!(
                            "mat(\"{}\") is no preset, so it looks plain; give color= etc. (see `bobers spec operations`)",
                            mesh.material.name
                        ),
                    );
                }
            }
            "shader" => {
                // Bob's shader op: `part | shader("checker", color2=, scale=, bump=)`.
                let map = bind(call, &["kind"], &["kind", "color2", "scale", "bump"])?;
                let kind = match map.get("kind") {
                    Some((expr, span)) => match self.eval_expr(expr)? {
                        Value::Str(name) | Value::Sym(name) => name,
                        other => {
                            return Err(EvalError::new(
                                format!(
                                    "shader: the kind must be a word or string, found {}",
                                    other.type_name()
                                ),
                                *span,
                            ));
                        }
                    },
                    None => String::new(),
                };
                mesh.material.shader = kind;
                if let Some((expr, span)) = map.get("color2") {
                    let value = self.eval_expr(expr)?;
                    mesh.material.color2 = parse_color(&value, *span)?;
                }
                if let Some(scale) = self.num_optional(&map, "scale")? {
                    mesh.material.shader_scale = scale.max(1e-3) as f32;
                }
                if let Some(bump) = self.num_optional(&map, "bump")? {
                    mesh.material.bump = bump as f32;
                }
            }
            "color" => {
                // Sculta's color(r,g,b,a): sets only the colour (and alpha),
                // leaving the rest of the material as it is.
                let map = bind(call, &["r", "g", "b", "a"], &["r", "g", "b", "a", "alpha"])?;
                let color = match map.get("r") {
                    Some((expr, span)) => {
                        let value = self.eval_expr(expr)?;
                        match &value {
                            Value::Num(_) => {
                                let r = as_num(&value).unwrap();
                                let g = self.num_optional(&map, "g")?.unwrap_or(0.8);
                                let b = self.num_optional(&map, "b")?.unwrap_or(0.8);
                                parse_color(
                                    &Value::Tuple(vec![
                                        Value::Num(r),
                                        Value::Num(g),
                                        Value::Num(b),
                                    ]),
                                    *span,
                                )?
                            }
                            other => parse_color(other, *span)?,
                        }
                    }
                    None => [0.8, 0.8, 0.8],
                };
                mesh.material.color = color;
                if let Some(alpha) = self.num_optional(&map, "a")?.or(self.num_optional(&map, "alpha")?) {
                    mesh.material.alpha = alpha.clamp(0.0, 1.0) as f32;
                }
            }
            other => {
                return Err(EvalError::new(format!("unknown operation `{other}`"), call.span));
            }
        }
        Ok(Value::Mesh(mesh))
    }

    fn num_optional(
        &mut self,
        map: &HashMap<String, (&Expr, Span)>,
        name: &str,
    ) -> Result<Option<f64>, EvalError> {
        let Some((expr, arg_span)) = map.get(name) else {
            return Ok(None);
        };
        match self.eval_expr(expr)? {
            value if as_num(&value).is_some() => Ok(Some(as_num(&value).unwrap())),
            other => Err(EvalError::new(
                format!("`{name}` must be a number, found {}", other.type_name()),
                *arg_span,
            )),
        }
    }

    fn bool_optional(
        &mut self,
        map: &HashMap<String, (&Expr, Span)>,
        name: &str,
    ) -> Result<Option<bool>, EvalError> {
        let Some((expr, arg_span)) = map.get(name) else {
            return Ok(None);
        };
        match self.eval_expr(expr)? {
            Value::Bool(b) => Ok(Some(b)),
            Value::Num(n) => Ok(Some(n != 0.0)),
            other => Err(EvalError::new(
                format!("`{name}` must be a boolean, found {}", other.type_name()),
                *arg_span,
            )),
        }
    }

    fn mesh_arg(
        &mut self,
        map: &HashMap<String, (&Expr, Span)>,
        name: &str,
        span: Span,
    ) -> Result<MeshValue, EvalError> {
        let Some((expr, arg_span)) = map.get(name) else {
            return Err(EvalError::new(format!("missing argument `{name}`"), span));
        };
        let value = self.eval_expr(expr)?;
        if !matches!(value, Value::Mesh(_) | Value::List(_) | Value::Tuple(_)) {
            return Err(EvalError::new(
                format!("`{name}` must be a mesh, found {}", value.type_name()),
                *arg_span,
            ));
        }
        self.mesh_value_union(value, *arg_span)
    }

    /// The mesh argument, concatenating a list of meshes instead of unioning
    /// (Bob's `gather`, used by `join`).
    fn mesh_arg_concat(
        &mut self,
        map: &HashMap<String, (&Expr, Span)>,
        name: &str,
        span: Span,
    ) -> Result<MeshValue, EvalError> {
        let Some((expr, arg_span)) = map.get(name) else {
            return Err(EvalError::new(format!("missing argument `{name}`"), span));
        };
        let value = self.eval_expr(expr)?;
        let mut joined: Option<MeshValue> = None;
        gather_meshes(&value, &mut joined);
        joined.ok_or_else(|| EvalError::new(format!("`{name}` must be a mesh"), *arg_span))
    }

    /// One part from a value: a mesh is itself, a list of meshes is merged by
    /// boolean union (Bob's `to_mesh`).
    fn mesh_value_union(&mut self, value: Value, span: Span) -> Result<MeshValue, EvalError> {
        let mut parts: Vec<MeshValue> = Vec::new();
        collect_meshes(&value, &mut parts);
        let Some((first, rest)) = parts.split_first() else {
            return Err(EvalError::new("expected a mesh", span));
        };
        let mut out = first.clone();
        for part in rest {
            out.geometry = boolean::boolean(&out.geometry, &part.geometry, BoolOp::Union)
                .map_err(|error| {
                    EvalError::new(format!("could not union the meshes: {error}"), span)
                })?;
        }
        Ok(out)
    }

    fn profile_arg(
        &mut self,
        map: &HashMap<String, (&Expr, Span)>,
        span: Span,
    ) -> Result<Vec<(f64, f64)>, EvalError> {
        let Some((expr, arg_span)) = map.get("profile") else {
            return Err(EvalError::new("missing argument `profile`", span));
        };
        let value = self.eval_expr(expr)?;
        let Value::List(items) = value else {
            return Err(EvalError::new(
                format!("`profile` must be a list of (r, z) points, found {}", value.type_name()),
                *arg_span,
            ));
        };
        let mut profile = Vec::with_capacity(items.len());
        for item in &items {
            match item {
                Value::Tuple(pair) | Value::List(pair) if pair.len() == 2 => {
                    let (Value::Num(r), Value::Num(z)) = (&pair[0], &pair[1]) else {
                        return Err(EvalError::new("profile points must be two numbers (r, z)", *arg_span));
                    };
                    if !r.is_finite() || !z.is_finite() || *r < 0.0 {
                        return Err(EvalError::new(
                            format!("profile point ({r}, {z}) is invalid: r must be >= 0"),
                            *arg_span,
                        ));
                    }
                    profile.push((*r, *z));
                }
                other => {
                    return Err(EvalError::new(
                        format!("profile points must be (r, z) pairs, found {}", other.type_name()),
                        *arg_span,
                    ));
                }
            }
        }
        if profile.len() < 2 {
            return Err(EvalError::new("`profile` needs at least two points", *arg_span));
        }
        Ok(profile)
    }

    /// Bob's warning when a boolean keeps only the left material: say the
    /// tool's was dropped, once per run.
    fn warn_lost_material(&mut self, base: &Material, tool: &Material, span: Span) {
        if tool.name == "default" || tool.name == base.name {
            return;
        }
        let warning = format!(
            "line {}: add: mat \"{}\" lost, the union keeps \"{}\"",
            span.line, tool.name, base.name
        );
        if !self.warnings.iter().any(|w| *w == warning) {
            self.warnings.push(warning);
        }
    }

    /// As in Sculta, a loop that crosses itself is an error: the surface built from
    /// it would pass through itself. With `--no-strict` it is built with a warning.
    fn no_crossing(
        &mut self,
        shape: &str,
        what: &str,
        loop_pts: &[(f64, f64)],
        span: Span,
    ) -> Result<(), EvalError> {
        if ops::crosses(loop_pts) {
            if self.strict {
                return Err(EvalError::new(
                    format!(
                        "{shape}: the {what} crosses itself, so the surface would pass through itself"
                    ),
                    span,
                ));
            }
            self.warnings.push(format!(
                "line {}: {shape}: the {what} crosses itself, so the surface passes through itself (built: --no-strict)",
                span.line
            ));
        }
        Ok(())
    }

    /// Bob's revolve profile: repeated points go, then the profile is checked
    /// for self-crossing as Sculta does - a ring as it is, an open profile
    /// with its ends joined to the axis (r = 0).
    fn rev_profile(
        &mut self,
        profile: Vec<(f64, f64)>,
        span: Span,
    ) -> Result<Vec<(f64, f64)>, EvalError> {
        let mut p: Vec<(f64, f64)> = Vec::new();
        for q in profile {
            if p.last().is_none_or(|l: &(f64, f64)| (l.0 - q.0).abs() + (l.1 - q.1).abs() >= 1e-9) {
                p.push(q);
            }
        }
        let n = p.len();
        if n < 2 {
            return Ok(p);
        }
        let (f, e) = (p[0], p[n - 1]);
        let mut check = p.clone();
        if n > 3 && (f.0 - e.0).abs() + (f.1 - e.1).abs() < 1e-7 {
            // A ring: checked without its repeated last point.
            check.pop();
        } else {
            if e.0 > 1e-7 {
                check.push((0.0, e.1));
            }
            if f.0 > 1e-7 {
                check.insert(0, (0.0, f.1));
            }
        }
        self.no_crossing("revolve", "profile", &check, span)?;
        Ok(p)
    }

    // ------------------------------------------------ shapes, placement, math

    fn segs(&mut self, map: &HashMap<String, (&Expr, Span)>, span: Span) -> Result<usize, EvalError> {
        self.num_optional(map, "segs")?.map_or(Ok(32), |value| segment_count(value, span))
    }

    fn axis_of(&mut self, map: &HashMap<String, (&Expr, Span)>, span: Span) -> Result<usize, EvalError> {
        self.axis_arg(map, "axis", 2, span)
    }

    /// An axis argument (`x`/`y`/`z` or 0/1/2 as a word or string), or `default`.
    fn axis_arg(
        &mut self,
        map: &HashMap<String, (&Expr, Span)>,
        name: &str,
        default: usize,
        span: Span,
    ) -> Result<usize, EvalError> {
        let Some((expr, _)) = map.get(name) else {
            return Ok(default);
        };
        match self.eval_expr(expr)? {
            Value::Sym(word) | Value::Str(word) if word.len() == 1 && "xyzXYZ".contains(&word) => {
                Ok(axis_index(&word))
            }
            other => Err(EvalError::new(
                format!("axis must be x, y or z, not {}", other.type_name()),
                span,
            )),
        }
    }

    /// A copy count for `array`/`radial`: 1 to 256, as Bob's `copies_of`.
    fn copy_count(
        &mut self,
        map: &HashMap<String, (&Expr, Span)>,
        default: f64,
        span: Span,
    ) -> Result<usize, EvalError> {
        let n = self.num_optional(map, "n")?.unwrap_or(default);
        if !n.is_finite() || n < 1.0 {
            return Err(EvalError::new("count must be at least 1", span));
        }
        if n > MAX_COPIES as f64 {
            return Err(EvalError::new("count must be at most 256", span));
        }
        Ok(n as usize)
    }

    /// Apply rot=, then z0= (by bounding box), then at= (a copy at each point):
    /// the same order as Bob's `place`.
    fn placed(
        &mut self,
        mut geometry: Geometry,
        map: &HashMap<String, (&Expr, Span)>,
        span: Span,
    ) -> Result<Value, EvalError> {
        if let Some(rot) = self.vec3_optional(map, "rot")? {
            geometry.transform(euler_matrix(rot));
        }
        if let (Some(z0), Some((min, _))) = (self.num_optional(map, "z0")?, geometry.bounds()) {
            geometry.transform(Mat4::from_translation(Vec3::new(0.0, 0.0, z0 as f32 - min.z)));
        }
        self.place_at(geometry, map, span)
    }

    /// The at= part of placement: one copy per point (boolean-unioned when
    /// there are several), as Bob's `place` does.
    fn place_at(
        &mut self,
        mut geometry: Geometry,
        map: &HashMap<String, (&Expr, Span)>,
        span: Span,
    ) -> Result<Value, EvalError> {
        if let Some(points) = self.placements_optional(map, "at")? {
            if points.is_empty() {
                return Err(EvalError::new("`at` needs at least one point", span));
            }
            if points.len() == 1 {
                geometry.transform(Mat4::from_translation(points[0]));
            } else {
                let mut merged = translated(&geometry, points[0]);
                for point in &points[1..] {
                    merged = boolean::boolean(&merged, &translated(&geometry, *point), BoolOp::Union)
                        .map_err(|error| {
                            EvalError::new(format!("`at=` copies could not be unioned: {error}"), span)
                        })?;
                }
                geometry = merged;
            }
        }
        Ok(Value::Mesh(MeshValue::new(geometry, Material::default())))
    }

    fn vec3_optional(
        &mut self,
        map: &HashMap<String, (&Expr, Span)>,
        name: &str,
    ) -> Result<Option<Vec3>, EvalError> {
        let Some((expr, span)) = map.get(name) else {
            return Ok(None);
        };
        let value = self.eval_expr(expr)?;
        point_of(&value)
            .map(Some)
            .ok_or_else(|| EvalError::new(format!("`{name}` must be (x, y, z)"), *span))
    }

    fn placements_optional(
        &mut self,
        map: &HashMap<String, (&Expr, Span)>,
        name: &str,
    ) -> Result<Option<Vec<Vec3>>, EvalError> {
        let Some((expr, span)) = map.get(name) else {
            return Ok(None);
        };
        let value = self.eval_expr(expr)?;
        placements_of(&value)
            .map(Some)
            .ok_or_else(|| EvalError::new(format!("`{name}` must be (x,y,z) or a list of them"), *span))
    }

    fn points_arg(
        &mut self,
        map: &HashMap<String, (&Expr, Span)>,
        name: &str,
        span: Span,
    ) -> Result<Vec<Vec3>, EvalError> {
        let Some((expr, arg_span)) = map.get(name) else {
            return Err(EvalError::new(format!("missing argument `{name}`"), span));
        };
        let value = self.eval_expr(expr)?;
        match to_pts3(&value) {
            Some(points) if !points.is_empty() => Ok(points),
            _ => Err(EvalError::new(
                format!("`{name}` must be a list of (x, y, z) points"),
                *arg_span,
            )),
        }
    }

    fn radii_arg(
        &mut self,
        map: &HashMap<String, (&Expr, Span)>,
        name: &str,
        _span: Span,
    ) -> Result<Vec<f64>, EvalError> {
        let Some((expr, arg_span)) = map.get(name) else {
            return Ok(vec![0.08]);
        };
        let bad = |found: &str| {
            EvalError::new(
                format!("`{name}` must be a radius or a list of radii, found {found}"),
                *arg_span,
            )
        };
        match self.eval_expr(expr)? {
            Value::Num(r) => Ok(vec![r]),
            Value::List(items) | Value::Tuple(items) => items
                .iter()
                .map(|item| match item {
                    Value::Num(r) => Ok(*r),
                    other => Err(bad(other.type_name())),
                })
                .collect(),
            other => Err(bad(other.type_name())),
        }
    }

    /// `deform(mode, ...)`: Sculta's deform. The positional arguments depend on
    /// the mode, as in Bob: bend/twist/taper take axis then angle or factor,
    /// lattice takes its 8 corners, curve takes a path then the axis.
    fn deform_op(&mut self, call: &Call, geometry: &Geometry) -> Result<Geometry, EvalError> {
        let mut positional: Vec<Value> = Vec::new();
        let mut named: HashMap<String, Value> = HashMap::new();
        for arg in &call.args {
            match arg {
                Arg::Positional(expr) => positional.push(self.eval_expr(expr)?),
                Arg::Named { name, value, .. } => {
                    named.insert(name.clone(), self.eval_expr(value)?);
                }
            }
        }
        let bad = |message: String| EvalError::new(message, call.span);
        let mode_value = positional.first().or_else(|| named.get("mode"));
        let mode = match mode_value {
            Some(Value::Sym(word)) | Some(Value::Str(word)) => match word.as_str() {
                "bend" => 0,
                "twist" => 1,
                "taper" => 2,
                "lattice" => 4,
                "curve" => 5,
                _ => {
                    return Err(bad(format!(
                        "deform: mode must be bend, twist, taper, lattice or curve, found `{word}`"
                    )))
                }
            },
            _ => return Err(bad("deform: mode must be bend, twist, taper, lattice or curve".into())),
        };
        let argument = |index: usize, name: &str| -> Option<&Value> {
            positional.get(index).or_else(|| named.get(name))
        };
        let axis_value = |value: &Value| -> Option<usize> {
            match value {
                Value::Sym(word) | Value::Str(word)
                    if word.len() == 1 && "xyzXYZ".contains(word) =>
                {
                    Some(axis_index(word))
                }
                Value::Num(n) => Some((*n as i64).rem_euclid(3) as usize),
                _ => None,
            }
        };
        let subdivs = named.get("subdivs").and_then(as_num).unwrap_or(0.0);
        if !subdivs.is_finite() || subdivs < 0.0 {
            return Err(bad("deform: subdivs must be zero or more".into()));
        }
        let subdivs = subdivs.min(24.0) as usize;
        if mode == 5 {
            let path = match argument(1, "path") {
                Some(value) => to_pts3(value).ok_or_else(|| {
                    bad("deform('curve') path must be [(x, y, z), ...]".into())
                })?,
                None => return Err(bad("deform('curve') needs a path".into())),
            };
            let axis = match argument(2, "axis") {
                Some(value) => axis_value(value)
                    .ok_or_else(|| bad("deform: axis must be x, y or z".into()))?,
                None => 2,
            };
            return ops::deform_curve(geometry, &path, axis, subdivs)
                .map_err(|error| EvalError::new(error, call.span));
        }
        let axis = if mode == 4 {
            2
        } else {
            match argument(1, "axis") {
                Some(value) => axis_value(value)
                    .ok_or_else(|| bad("deform: axis must be x, y or z".into()))?,
                None => 2,
            }
        };
        let angle = argument(2, "angle").and_then(as_num).unwrap_or(45.0);
        let factor = argument(2, "factor").and_then(as_num).unwrap_or(0.5);
        let corners = if mode == 4 {
            match argument(1, "corners") {
                Some(value) => to_pts3(value).unwrap_or_default(),
                None => Vec::new(),
            }
        } else {
            Vec::new()
        };
        ops::deform(geometry, mode, axis, angle, factor, subdivs, &corners)
            .map_err(|error| EvalError::new(error, call.span))
    }

    /// `loft(sections, ...)`: Sculta's z-sections `[(z, [(x, y), ...]), ...]`,
    /// or ring sections of 3D points (a section of one point is a tip).
    fn loft(&mut self, call: &Call) -> Result<Value, EvalError> {
        let map = bind(
            call,
            &["sections", "segs", "t"],
            &["sections", "segs", "t", "align", "closed", "exact", "at", "rot"],
        )?;
        let sections = match map.get("sections") {
            Some((expr, _)) => self.eval_expr(expr)?,
            None => return Err(EvalError::new("loft: needs sections", call.span)),
        };
        let xs: Vec<Value> = match sections {
            Value::List(xs) => xs,
            _ => Vec::new(),
        };
        // Sculta's (z, [(x, y), ...]) sections, sorted by z; a repeated z leaves
        // a section with no points, which the loft refuses.
        let mut zs: Vec<(f64, Vec<(f64, f64)>)> = Vec::new();
        for x in &xs {
            if let Value::List(p) | Value::Tuple(p) = x {
                if p.len() == 2 {
                    if let (Value::Num(z), Some(q)) = (&p[0], to_pts2(&p[1])) {
                        zs.push((*z, q));
                        let mut i = zs.len() - 1;
                        while i > 0 && zs[i - 1].0 >= *z {
                            if zs[i - 1].0 == *z {
                                zs[i].1.clear();
                            }
                            zs.swap(i - 1, i);
                            i -= 1;
                        }
                    }
                }
            }
        }
        let exact = self.bool_optional(&map, "exact")?.unwrap_or(false);
        let geometry = if !zs.is_empty() && zs.len() == xs.len() {
            let k = zs.iter().map(|z| z.1.len()).max().unwrap_or(0);
            let same = zs.iter().all(|z| z.1.len() == k);
            if exact && !same {
                return Err(EvalError::new(
                    "loft: exact=true needs sections of one point count",
                    call.span,
                ));
            }
            let n = if same {
                k
            } else {
                match self.num_optional(&map, "segs")? {
                    Some(value) => segment_count(value, call.span)?.max(k),
                    None => 24.max(k),
                }
            };
            let t = self.num_optional(&map, "t")?.unwrap_or(0.0);
            let align = self.bool_optional(&map, "align")?.unwrap_or(true);
            ops::loft_z(&zs, n, t, align)
        } else {
            let mut sections: Vec<Vec<Vec3>> = Vec::new();
            for x in &xs {
                sections.push(to_pts3(x).unwrap_or_default());
            }
            let closed = self.bool_optional(&map, "closed")?.unwrap_or(false);
            ops::loft_sections(&sections, closed)
        };
        if geometry.triangle_count() == 0 {
            return Err(EvalError::new(
                "loft: needs 2 or more sections: [(x,y,z), ...] of one point count (3 or more; one point is a tip), or Sculta's (z, [(x, y), ...]) at different z",
                call.span,
            ));
        }
        self.place_at(geometry, &map, call.span)
    }

    fn smooth_or_flat(&mut self, call: &Call, smooth: bool) -> Result<Value, EvalError> {
        let mut positional = Vec::new();
        let mut angle_arg = None;
        for arg in &call.args {
            match arg {
                Arg::Positional(expr) => positional.push(self.eval_expr(expr)?),
                Arg::Named { name, value, .. } if name == "angle" => {
                    angle_arg = Some(self.eval_expr(value)?);
                }
                Arg::Named { name, .. } => {
                    return Err(EvalError::new(
                        format!("unknown option `{name}` for `{}`", call.name),
                        call.span,
                    ));
                }
            }
        }
        let angle = if smooth {
            match angle_arg.as_ref().and_then(as_num) {
                Some(angle) => angle,
                None => positional.iter().find_map(as_num).unwrap_or(35.0),
            }
        } else {
            0.0
        };
        if let Some(mut mesh) = positional.into_iter().find_map(|value| match value {
            Value::Mesh(mesh) => Some(mesh),
            _ => None,
        }) {
            mesh.shade(if smooth { angle } else { 0.0 });
            return Ok(Value::Mesh(mesh));
        }
        self.default_smooth = Some(if smooth { angle } else { 0.0 });
        Ok(Value::None)
    }

    fn inst(&mut self, call: &Call) -> Result<Value, EvalError> {
        let map = bind(call, &["part", "at"], &["part", "at", "rot", "scale", "name"])?;
        let source = self.mesh_arg(&map, "part", call.span)?;
        let at = self.placements_optional(&map, "at")?.ok_or_else(|| {
            EvalError::new("inst: at= must be (x,y,z) or a list of them", call.span)
        })?;
        if at.is_empty() {
            return Err(EvalError::new("inst: at= needs at least one point", call.span));
        }
        let n = at.len();
        let rotations = self.per_point_vec3(&map, "rot", n, Vec3::ZERO, call.span)?;
        let scales = self.per_point_vec3(&map, "scale", n, Vec3::ONE, call.span)?;
        let base = match map.get("name") {
            Some((expr, _)) => match self.eval_expr(expr)? {
                Value::Str(name) | Value::Sym(name) => name,
                other => show(&other),
            },
            None => "inst".to_string(),
        };
        let share = if n > 1 {
            let id = self.next_share;
            self.next_share += 1;
            Some(id)
        } else {
            None
        };
        for i in 0..n {
            if scales[i].min_element() <= 0.0 || !scales[i].is_finite() {
                return Err(EvalError::new("inst: scales must be above 0", call.span));
            }
            let matrix = Mat4::from_translation(at[i])
                * euler_matrix(rotations[i])
                * Mat4::from_scale(scales[i]);
            let mut copy = source.clone();
            copy.geometry.transform(matrix);
            copy.apply_default_shading(self.default_smooth);
            self.parts.push(Part {
                name: Some(format!("{base}_{i}")),
                geometry: copy.geometry,
                material: copy.material,
                group: None,
                shared: share.map(|id| SharedMesh { id, transform: matrix }),
            });
        }
        Ok(Value::Num(n as f64))
    }

    fn per_point_vec3(
        &mut self,
        map: &HashMap<String, (&Expr, Span)>,
        name: &str,
        n: usize,
        default: Vec3,
        span: Span,
    ) -> Result<Vec<Vec3>, EvalError> {
        let Some((expr, _)) = map.get(name) else {
            return Ok(vec![default; n]);
        };
        let value = self.eval_expr(expr)?;
        if let Value::Num(s) = value {
            return Ok(vec![Vec3::splat(s as f32); n]);
        }
        if let Some(point) = point_of(&value) {
            return Ok(vec![point; n]);
        }
        match &value {
            Value::List(items) if items.len() == n => {
                if let Some(points) = items.iter().map(point_of).collect::<Option<Vec<_>>>() {
                    return Ok(points);
                }
            }
            _ => {}
        }
        Err(EvalError::new(
            format!("`{name}` needs one value or one for each at= point"),
            span,
        ))
    }

    /// The mesh argument, copied to every point of at= (one copy without it).
    fn placed_copies(
        &mut self,
        map: &HashMap<String, (&Expr, Span)>,
        span: Span,
    ) -> Result<Vec<MeshValue>, EvalError> {
        let other = self.mesh_arg(map, "mesh", span)?;
        match self.placements_optional(map, "at")? {
            None => Ok(vec![other]),
            Some(points) if points.is_empty() => {
                Err(EvalError::new("`at` needs at least one point", span))
            }
            Some(points) => Ok(points
                .iter()
                .map(|point| {
                    let mut copy = other.clone();
                    copy.geometry.transform(Mat4::from_translation(*point));
                    copy
                })
                .collect()),
        }
    }

    /// The cutter of cut/intersect/union: at= copies boolean-unioned first,
    /// as Bob's `tool` does.
    fn tool_at(
        &mut self,
        map: &HashMap<String, (&Expr, Span)>,
        span: Span,
    ) -> Result<MeshValue, EvalError> {
        let mut copies = self.placed_copies(map, span)?;
        let mut merged = copies.remove(0);
        for copy in copies {
            merged.geometry = boolean::boolean(&merged.geometry, &copy.geometry, BoolOp::Union)
                .map_err(|error| {
                    EvalError::new(format!("`at=` copies could not be unioned: {error}"), span)
                })?;
        }
        Ok(merged)
    }

    fn group(&mut self, call: &Call) -> Result<Value, EvalError> {
        let map = bind(call, &["path", "parts"], &["path", "parts", "pivot"])?;
        let path = match map.get("path") {
            Some((expr, span)) => match self.eval_expr(expr)? {
                Value::Str(path) | Value::Sym(path) => path,
                other => {
                    return Err(EvalError::new(
                        format!(
                            "group: the path must be a word or string, found {}",
                            other.type_name()
                        ),
                        *span,
                    ));
                }
            },
            None => String::new(),
        };
        // A name also takes inst's copies name_0, name_1, ... as in Bob.
        let mut names: Vec<String> = Vec::new();
        if let Some((expr, span)) = map.get("parts") {
            match self.eval_expr(expr)? {
                Value::List(items) | Value::Tuple(items) => {
                    for item in &items {
                        match item {
                            Value::Str(name) | Value::Sym(name) => names.push(name.clone()),
                            other => {
                                return Err(EvalError::new(
                                    format!(
                                        "group: the parts must be words or strings, found {}",
                                        other.type_name()
                                    ),
                                    *span,
                                ));
                            }
                        }
                    }
                }
                other => {
                    return Err(EvalError::new(
                        format!(
                            "group: the parts must be a list of names, found {}",
                            other.type_name()
                        ),
                        *span,
                    ));
                }
            }
        }
        let mut found = 0;
        for name in &names {
            for part in &mut self.parts {
                if let Some(part_name) = &part.name {
                    if named(part_name, name) {
                        part.group = Some(path.clone());
                        found += 1;
                    }
                }
            }
        }
        if path.is_empty() || found == 0 {
            return Err(EvalError::new(
                "group: needs a path and a list of parts made earlier, in quotes: \
                 group(\"house/door\", [\"door\"], pivot=(x,y,z))",
                call.span,
            ));
        }
        if let Some(pivot) = self.vec3_optional(&map, "pivot")? {
            self.group_pivots.push((path, pivot));
        }
        Ok(Value::None)
    }

    // ---------------------------------------------------------- animation

    /// `rig("r6")` / `rig("r15")`: build the blocky rig, tag every part with
    /// its joint group node and make it the rig `pose(...)` keys.
    fn make_rig(&mut self, call: &Call) -> Result<Value, EvalError> {
        let args = self.eval_args(call)?;
        let name = args.word(0, "name").unwrap_or_else(|| "r6".to_string());
        let rig = Rig::by_name(&name).ok_or_else(|| {
            EvalError::new(
                format!(
                    "rig: unknown rig `{name}`{} (r6, r15)",
                    closest(&name.to_ascii_lowercase(), &["r6", "r15"])
                ),
                call.span,
            )
        })?;
        let scale = self.clip.part_scale as f32;
        let rest = rig.world_transforms(&|_| Quat::IDENTITY);

        // One group node per pose-tree node, its origin on the joint pivot
        // (bob metres): the GLB then imports as a joint hierarchy.
        let paths = rig.group_paths();
        for (path, part) in &paths {
            let pivot = match rig.joint_driving(part) {                Some(joint) => {
                    let parent = rest.get(&joint.part0).copied().unwrap_or(Mat4::IDENTITY);
                    let point = parent.transform_point3(Vec3::new(
                        joint.c0_pos[0] as f32,
                        joint.c0_pos[1] as f32,
                        joint.c0_pos[2] as f32,
                    ));
                    anim::to_bob([point.x as f64, point.y as f64, point.z as f64]) * scale
                }
                None => Vec3::ZERO,
            };
            self.group_pivots.push((path.clone(), pivot));
        }
        // The same pose tree, as the armature a skinned GLB export writes.
        self.skin = Some(anim::Skin::from_paths(&paths));

        for body in &rig.parts {
            let [sx, sy, sz] = body.size;
            // Roblox (X, Y, Z) -> bob (X, Z, Y), in metres.
            let mut geometry = geom::box_mesh(
                sx * self.clip.part_scale,
                sz * self.clip.part_scale,
                sy * self.clip.part_scale,
                None,
            );
            geometry.transform(Mat4::from_translation(
                anim::to_bob(body.center) * scale,
            ));
            let group = paths
                .iter()
                .find(|(_, part)| part == &body.name)
                .map(|(path, _)| path.clone());
            self.parts.push(Part {
                name: Some(body.name.clone()),
                geometry,
                material: Material { color: body.color, ..Material::default() },
                group,
                shared: None,
            });
            self.rig_parts.push(self.parts.len() - 1);
        }
        self.clip.rig = Some(rig.name.clone());
        self.rig = Some(rig.clone());
        Ok(Value::Rig(rig))
    }

    /// `pose(t, "LeftShoulder", (rx, ry, rz), style=, dir=)`: key one joint's
    /// euler at `t` seconds, interpolated with the key's easing.
    fn pose(&mut self, call: &Call) -> Result<Value, EvalError> {
        let args = self.eval_args(call)?;
        let span = call.span;
        let time = args.num(0, "t", span)?;
        if !time.is_finite() {
            return Err(EvalError::new("pose: t must be a finite time in seconds", span));
        }
        let joint = args.word(1, "joint").ok_or_else(|| {
            EvalError::new(
                "pose: needs a joint: pose(0.5, \"LeftShoulder\", (0, 0, 45))",
                span,
            )
        })?;
        let euler = args.point(2, "euler").ok_or_else(|| {
            EvalError::new("pose: needs an euler angle (rx, ry, rz) in degrees", span)
        })?;
        let easing = easing_args(&args, span)?;
        let part = self.pose_part(&joint, span, "pose")?;
        // A new keyframe is a snapshot of the pose around it (see
        // `Clip::key_part`): keying one joint must not reset the others.
        let euler = [euler.x as f64, euler.y as f64, euler.z as f64];
        let position = args
            .point(99, "pos")
            .or_else(|| args.point(99, "position"))
            .map(|position| [position.x as f64, position.y as f64, position.z as f64]);
        let default_tree = self.rig.as_ref().map(Rig::pose_tree);
        self.clip.key_part(time, &part, euler, position, easing, default_tree);
        Ok(Value::None)
    }

    /// The body part a joint name means in the active rig (or the name itself
    /// with no rig), for `pose(...)` and `curve(...)`.
    fn pose_part(&self, joint: &str, span: Span, what: &str) -> Result<String, EvalError> {
        match &self.rig {
            Some(rig) => {
                let index = rig.resolve_joint(joint).ok_or_else(|| {
                    EvalError::new(
                        format!(
                            "{what}: the {} rig has no joint `{joint}` (joints: {})",
                            rig.name,
                            rig.joint_names().join(", ")
                        ),
                        span,
                    )
                })?;
                Ok(rig.joints[index].part1.clone())
            }
            None => Ok(joint.to_string()),
        }
    }

    /// `marker(t, "name", value=)`: a marker event at `t` seconds.
    fn marker(&mut self, call: &Call) -> Result<Value, EvalError> {
        let args = self.eval_args(call)?;
        let span = call.span;
        let time = args.num(0, "t", span)?;
        if !time.is_finite() {
            return Err(EvalError::new("marker: t must be a finite time in seconds", span));
        }
        let name = args
            .word(1, "name")
            .ok_or_else(|| EvalError::new("marker: needs a name: marker(0.5, \"footstep\")", span))?;
        let value = args.opt_num(2, "value", span)?.unwrap_or(0.0);
        self.clip.add_marker(time, &name, value);
        Ok(Value::None)
    }

    /// `curve(t, "LeftShoulder", (qx, qy, qz, qw))` or
    /// `curve(t, "Root", (x, y, z), type="position")`: one key of a
    /// `CurveAnimation` curve. A 3-number rotation is an euler, converted.
    fn curve(&mut self, call: &Call) -> Result<Value, EvalError> {
        let args = self.eval_args(call)?;
        let span = call.span;
        let time = args.num(0, "t", span)?;
        if !time.is_finite() {
            return Err(EvalError::new("curve: t must be a finite time in seconds", span));
        }
        let joint = args.word(1, "joint").ok_or_else(|| {
            EvalError::new(
                "curve: needs a joint: curve(0.5, \"LeftShoulder\", (0, 0, 0, 1))",
                span,
            )
        })?;
        let part = self.pose_part(&joint, span, "curve")?;
        let numbers = args.numbers(2, "value").ok_or_else(|| {
            EvalError::new(
                "curve: needs a value: (qx, qy, qz, qw), an euler, or a position",
                span,
            )
        })?;
        let kind = match args.word(99, "type").or_else(|| args.word(99, "kind")).as_deref() {
            None | Some("rotation") | Some("RotationCurve") | Some("quaternion") => {
                CurveKind::Rotation
            }
            Some("position") | Some("VectorCurve") | Some("translation") => CurveKind::Position,
            Some(other) => {
                return Err(EvalError::new(
                    format!("curve: unknown type `{other}` (rotation, position)"),
                    span,
                ));
            }
        };
        let value = anim::curve_value(kind, &numbers)
            .map_err(|message| EvalError::new(format!("curve: {message}"), span))?;
        self.clip.curve_mut(&part, kind).key_mut(time).value = value;
        Ok(Value::None)
    }

    /// `face(t, "JawDrop", 0.5)`: a face-control track key.
    fn face(&mut self, call: &Call) -> Result<Value, EvalError> {
        let args = self.eval_args(call)?;
        let span = call.span;
        let time = args.num(0, "t", span)?;
        if !time.is_finite() {
            return Err(EvalError::new("face: t must be a finite time in seconds", span));
        }
        let control = args
            .word(1, "control")
            .or_else(|| args.word(1, "name"))
            .ok_or_else(|| {
                EvalError::new("face: needs a control: face(0.5, \"JawDrop\", 0.5)", span)
            })?;
        let value = args.num(2, "value", span)?;
        self.clip.face_mut(&control).key_mut(time).value = vec![value];
        Ok(Value::None)
    }

    /// `clip(length=, fps=, loop=, name=, priority=, part_scale=)`.
    fn clip_settings(&mut self, call: &Call) -> Result<Value, EvalError> {
        let args = self.eval_args(call)?;
        let span = call.span;
        if let Some(length) = args.opt_num(0, "length", span)? {
            if !length.is_finite() || length < 0.0 {
                return Err(EvalError::new("clip: length must be 0 or more seconds", span));
            }
            self.clip.length = length;
        }
        if let Some(fps) = args.opt_num(1, "fps", span)? {
            if !fps.is_finite() || fps <= 0.0 {
                return Err(EvalError::new("clip: fps must be above 0", span));
            }
            self.clip.fps = fps;
            self.scene.settings.fps = fps;
        }
        if let Some(looped) = args.flag(2, "loop") {
            self.clip.looped = looped;
        }
        if let Some(name) = args.word(99, "name") {
            self.clip.name = name;
        }
        if let Some(priority) = args.word(99, "priority") {
            let matched = ANIM_PRIORITIES
                .iter()
                .find(|p| p.eq_ignore_ascii_case(&priority))
                .copied();
            match matched {
                Some(priority) => self.clip.priority = priority.to_string(),
                None => {
                    return Err(EvalError::new(
                        format!(
                            "clip: unknown priority `{priority}`{}",
                            closest(&priority, ANIM_PRIORITIES)
                        ),
                        span,
                    ));
                }
            }
        }
        if let Some(scale) = args.opt_num(99, "part_scale", span)? {
            if !scale.is_finite() || scale <= 0.0 {
                return Err(EvalError::new("clip: part_scale must be above 0", span));
            }
            self.clip.part_scale = scale;
        }
        Ok(Value::None)
    }

    /// `joints()`: the active rig's joint names; `joints(r)` for a rig value.
    fn joints(&mut self, call: &Call) -> Result<Value, EvalError> {
        let args = self.eval_args(call)?;
        let names = match args.get(0, "rig") {
            Some(Value::Rig(rig)) => rig.joint_names(),
            Some(other) => {
                return Err(EvalError::new(
                    format!("joints: needs a rig, found {}", other.type_name()),
                    call.span,
                ));
            }
            None => match &self.rig {
                Some(rig) => rig.joint_names(),
                None => {
                    return Err(EvalError::new(
                        "joints: needs a rig: joints(rig(\"r6\"))",
                        call.span,
                    ));
                }
            },
        };
        Ok(Value::List(names.into_iter().map(Value::Str).collect()))
    }

    /// Move the rig's parts to their pose at the current time, once every
    /// `pose(...)` key is known: `delta = W(posed) @ W(rest)^-1` per part,
    /// converted from Roblox studs to bob metres.
    fn apply_animation(&mut self) {
        let Some(rig) = self.rig.clone() else { return };
        let time = self.frame.time.unwrap_or(0.0);
        let posed = rig.world_transforms_posed(&|part| {
            let position = self.clip.sample_position(part, time);
            anim::PoseTransform::new(
                self.clip.sample_quat(part, time),
                Vec3::new(position[0] as f32, position[1] as f32, position[2] as f32),
            )
        });
        let rest = rig.world_transforms(&|_| Quat::IDENTITY);
        let convert = anim::bob_matrix() * Mat4::from_scale(Vec3::splat(self.clip.part_scale as f32));
        let inverse = convert.inverse();
        for index in self.rig_parts.clone() {
            let Some(part) = self.parts.get_mut(index) else { continue };
            let Some(name) = part.name.clone() else { continue };
            let (Some(&p), Some(&r)) = (posed.get(&name), rest.get(&name)) else { continue };
            part.geometry.transform(convert * (p * r.inverse()) * inverse);
        }
    }

    fn eval_args(&mut self, call: &Call) -> Result<CallArgs, EvalError> {
        let mut pos = Vec::new();
        let mut named = HashMap::new();
        for arg in &call.args {
            match arg {
                Arg::Positional(expr) => pos.push(self.eval_expr(expr)?),
                Arg::Named { name, value, .. } => {
                    named.insert(name.clone(), self.eval_expr(value)?);
                }
            }
        }
        Ok(CallArgs { pos, named })
    }

    /// Bob's math builtins, resolved before shapes but after user `def`s.
    fn math(&mut self, call: &Call) -> Result<Option<Value>, EvalError> {
        const NAMES: &[&str] = &[
            "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "abs", "floor",
            "ceil", "round", "radians", "rad", "degrees", "deg", "exp", "log", "pow", "rand",
            "int", "float", "lerp", "ease", "clamp", "min", "max", "len", "sum", "range",
            "linspace", "resample", "spline", "bezier", "str", "zip",
        ];
        if !NAMES.contains(&call.name.as_str()) {
            return Ok(None);
        }
        let span = call.span;
        let args = self.eval_args(call)?;
        let value = match call.name.as_str() {
            "sqrt" => {
                let x = args.num(0, "x", span)?;
                if x < 0.0 {
                    return Err(EvalError::new("sqrt of a negative number", span));
                }
                Value::Num(x.sqrt())
            }
            "sin" => Value::Num(args.num(0, "x", span)?.sin()),
            "cos" => Value::Num(args.num(0, "x", span)?.cos()),
            "tan" => Value::Num(args.num(0, "x", span)?.tan()),
            "asin" => Value::Num(unit_arg("asin", args.num(0, "x", span)?, span)?.asin()),
            "acos" => Value::Num(unit_arg("acos", args.num(0, "x", span)?, span)?.acos()),
            "atan" => Value::Num(args.num(0, "x", span)?.atan()),
            "atan2" => Value::Num(args.num(0, "y", span)?.atan2(args.num(1, "x", span)?)),
            "abs" => Value::Num(args.num(0, "x", span)?.abs()),
            "floor" => Value::Num(args.num(0, "x", span)?.floor()),
            "ceil" => Value::Num(args.num(0, "x", span)?.ceil()),
            "round" => Value::Num(args.num(0, "x", span)?.round()),
            "radians" | "rad" => Value::Num(args.num(0, "x", span)?.to_radians()),
            "degrees" | "deg" => Value::Num(args.num(0, "x", span)?.to_degrees()),
            "exp" => Value::Num(args.num(0, "x", span)?.exp()),
            "log" => Value::Num(args.num(0, "x", span)?.ln()),
            "pow" => Value::Num(args.num(0, "x", span)?.powf(args.num(1, "y", span)?)),
            "rand" => {
                let i = args.num(0, "i", span)?;
                let seed = args.opt_num(1, "seed", span)?.unwrap_or(0.0);
                if i != i.floor() || seed != seed.floor() || i.abs().max(seed.abs()) > 4294967296.0 {
                    return Err(EvalError::new(
                        "rand: i and seed must be whole numbers from -2^32 to 2^32",
                        span,
                    ));
                }
                let mixed = splitmix64((i + 0.0).to_bits() ^ splitmix64((seed + 0.0).to_bits()));
                Value::Num(((mixed >> 11) as f64) * (1.0 / 9007199254740992.0))
            }
            "int" => Value::Num(args.num(0, "x", span)?.trunc()),
            "float" => Value::Num(args.num(0, "x", span)?),
            "lerp" => {
                let a = args.num(0, "a", span)?;
                Value::Num(a + (args.num(1, "b", span)? - a) * args.num(2, "x", span)?)
            }
            "ease" => {
                let x = args.num(0, "x", span)?.clamp(0.0, 1.0);
                Value::Num(x * x * (3.0 - x * 2.0))
            }
            "clamp" => Value::Num(
                args.num(0, "x", span)?
                    .clamp(args.num(1, "lo", span)?, args.num(2, "hi", span)?),
            ),
            "min" | "max" => {
                let items: Vec<Value> = if args.pos.len() == 1 {
                    match &args.pos[0] {
                        Value::List(items) => items.clone(),
                        other => vec![other.clone()],
                    }
                } else {
                    args.pos.clone()
                };
                let mut best: Option<f64> = None;
                for item in items {
                    let n = as_num(&item).ok_or_else(|| {
                        EvalError::new(format!("{} needs numbers", call.name), span)
                    })?;
                    best = Some(match best {
                        None => n,
                        Some(b) if call.name == "min" => b.min(n),
                        Some(b) => b.max(n),
                    });
                }
                Value::Num(best.ok_or_else(|| {
                    EvalError::new(format!("{} of nothing", call.name), span)
                })?)
            }
            "len" => match args.get(0, "x") {
                Some(Value::List(items) | Value::Tuple(items)) => Value::Num(items.len() as f64),
                Some(Value::Str(text)) => Value::Num(text.len() as f64),
                _ => return Err(EvalError::new("len needs a list or a string", span)),
            },
            "sum" => match args.get(0, "x") {
                Some(Value::List(items)) => {
                    let mut total = 0.0;
                    for item in items {
                        let Some(n) = as_num(item) else {
                            return Err(EvalError::new("sum needs numbers", span));
                        };
                        total += n;
                    }
                    Value::Num(total)
                }
                _ => return Err(EvalError::new("sum needs a list", span)),
            },
            "range" => {
                let (lo, hi, step) = if args.pos.len() >= 2 {
                    (
                        args.num(0, "start", span)?,
                        args.num(1, "stop", span)?,
                        args.opt_num(2, "step", span)?.unwrap_or(1.0),
                    )
                } else {
                    (0.0, args.num(0, "stop", span)?, 1.0)
                };
                if step == 0.0 {
                    return Err(EvalError::new("range step is zero", span));
                }
                let mut out = Vec::new();
                let mut x = lo;
                while (step > 0.0 && x < hi - step * 1e-9) || (step < 0.0 && x > hi - step * 1e-9) {
                    out.push(Value::Num(x));
                    x += step;
                    if out.len() > 1_000_000 {
                        return Err(EvalError::new("range too long", span));
                    }
                }
                return Ok(Some(Value::List(out)));
            }
            "linspace" => {
                let lo = args.num(0, "start", span)?;
                let hi = args.num(1, "stop", span)?;
                let n = args.opt_num(2, "n", span)?.unwrap_or(10.0).max(0.0) as usize;
                let mut out = Vec::new();
                for i in 0..n {
                    let t = if n > 1 { i as f64 / (n - 1) as f64 } else { 0.0 };
                    out.push(Value::Num(lo + (hi - lo) * t));
                }
                return Ok(Some(Value::List(out)));
            }
            "resample" => {
                let Some(points) = args.get(0, "pts").and_then(to_pts3) else {
                    return Err(EvalError::new("resample: needs 2 or more points", span));
                };
                if points.len() < 2 {
                    return Err(EvalError::new("resample: needs 2 or more points", span));
                }
                let n = count_of(
                    args.opt_num(1, "segs", span)?.unwrap_or(24.0),
                    1.0,
                    65536.0,
                    span,
                )?;
                let smooth = args.opt_num(99, "smooth", span)?.unwrap_or(0.0);
                if !smooth.is_finite() || !(0.0..=1.0).contains(&smooth) {
                    return Err(EvalError::new("resample: smooth must be between 0 and 1", span));
                }
                let path = if smooth > 0.0 { smooth_path(&points, smooth as f32) } else { points };
                let cubic = args.named.get("cubic").is_none_or(truthy);
                let out = sample_path(&path, n, cubic);
                return Ok(Some(Value::List(out.iter().map(|p| point_value(*p)).collect())));
            }
            "spline" => {
                let Some(points) = args.get(0, "pts").and_then(to_pts3) else {
                    return Err(EvalError::new(
                        "spline: points must be [(x,y), ...] or [(x,y,z), ...]",
                        span,
                    ));
                };
                let n = count_of(args.opt_num(1, "n", span)?.unwrap_or(8.0), 1.0, 256.0, span)?;
                let closed = args.named.get("closed").is_some_and(truthy);
                let out = spline_path(&points, n, closed);
                return Ok(Some(Value::List(out.iter().map(|p| point_value(*p)).collect())));
            }
            "bezier" => {
                // A Bezier curve through the control points, de Casteljau at
                // each of segs + 1 parameters.
                let Some(control) = args.get(0, "points").and_then(to_pts3) else {
                    return Err(EvalError::new("bezier: needs 2 or more control points", span));
                };
                if control.len() < 2 {
                    return Err(EvalError::new("bezier: needs 2 or more control points", span));
                }
                let n = count_of(args.opt_num(1, "segs", span)?.unwrap_or(24.0), 4.0, 128.0, span)?;
                let mut out = Vec::with_capacity(n + 1);
                for i in 0..=n {
                    let t = i as f32 / n as f32;
                    let mut work = control.clone();
                    let mut k = work.len();
                    while k > 1 {
                        for j in 0..k - 1 {
                            work[j] = work[j].lerp(work[j + 1], t);
                        }
                        k -= 1;
                    }
                    out.push(point_value(work[0]));
                }
                return Ok(Some(Value::List(out)));
            }
            "str" => Value::Str(args.pos.first().map(show).unwrap_or_else(|| "none".into())),
            "zip" => match (args.pos.first(), args.pos.get(1)) {
                (Some(Value::List(x)), Some(Value::List(y))) => {
                    Value::List(x.iter().zip(y).map(|(a, b)| Value::List(vec![a.clone(), b.clone()])).collect())
                }
                _ => return Err(EvalError::new("zip needs two lists", span)),
            },
            other => unreachable!("`{other}` is listed in NAMES but not handled"),
        };
        Ok(Some(value))
    }
}

/// Bare words that resolve to selector values, as Bob's fixed word list does.
const SELECTOR_WORDS: &[&str] = &[
    "x", "y", "z", "X", "Y", "Z", "min", "center", "max", "left", "right", "front", "back",
    "top", "bottom", "up", "down", "vertical", "horizontal", "top_rim", "bottom_rim",
    "outer_rim", "rim", "rims", "sharp", "convex", "concave", "all", "iso",
    "bend", "twist", "taper", "lattice", "curve",
    // mat(brush=): the groove directions of a brushed metal.
    "spun", "sunburst",
];

/// Unit names `units(...)` accepts, in any case (Bob's `UNITS` list).
const UNIT_NAMES: &[&str] = &[
    "m", "meter", "meters", "metre", "metres",
    "mm", "millimeter", "millimeters", "millimetre", "millimetres",
    "cm", "centimeter", "centimeters", "centimetre", "centimetres",
    "um", "micron", "microns", "micrometer", "micrometers", "micrometre", "micrometres",
    "in", "inch", "inches", "ft", "foot", "feet",
];

/// Euler XYZ in degrees (X applied first), as Bob's `Mat::euler_deg`.
fn euler_matrix(degrees: Vec3) -> Mat4 {
    Mat4::from_rotation_z(degrees.z.to_radians())
        * Mat4::from_rotation_y(degrees.y.to_radians())
        * Mat4::from_rotation_x(degrees.x.to_radians())
}

fn axis_index(word: &str) -> usize {
    match word {
        "x" | "X" => 0,
        "y" | "Y" => 1,
        _ => 2,
    }
}

fn translated(geometry: &Geometry, offset: Vec3) -> Geometry {
    let mut copy = geometry.clone();
    copy.transform(Mat4::from_translation(offset));
    copy
}

/// One point from a list/tuple of 2 to 4 numbers (missing z is 0), as Bob's `to_v3`.
fn point_of(value: &Value) -> Option<Vec3> {
    let (Value::List(items) | Value::Tuple(items)) = value else {
        return None;
    };
    if items.len() < 2 || items.len() > 4 {
        return None;
    }
    let mut coords = [0.0f32; 3];
    for (slot, item) in coords.iter_mut().zip(items) {
        let Value::Num(n) = item else {
            return None;
        };
        *slot = *n as f32;
    }
    Some(Vec3::from(coords))
}

/// Bob's `placements`: one (x, y, z) or a list of them.
fn placements_of(value: &Value) -> Option<Vec<Vec3>> {
    match value {
        Value::Tuple(items) => point_of(value)
            .map(|point| vec![point])
            .or_else(|| items.iter().map(point_of).collect()),
        Value::List(items) => {
            if items.iter().all(|item| matches!(item, Value::Num(_))) {
                point_of(value).map(|point| vec![point])
            } else {
                items.iter().map(point_of).collect()
            }
        }
        _ => None,
    }
}

/// A list or tuple of (x, y[, z]) points.
fn to_pts3(value: &Value) -> Option<Vec<Vec3>> {
    match value {
        Value::List(items) | Value::Tuple(items) => items.iter().map(point_of).collect(),
        _ => None,
    }
}

/// A list or tuple of (x, y) pairs.
fn to_pts2(value: &Value) -> Option<Vec<(f64, f64)>> {
    let items = match value {
        Value::List(items) | Value::Tuple(items) => items,
        _ => return None,
    };
    items
        .iter()
        .map(|item| match item {
            Value::List(pair) | Value::Tuple(pair) if pair.len() >= 2 => match (&pair[0], &pair[1]) {
                (Value::Num(x), Value::Num(y)) => Some((*x, *y)),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

fn point_value(point: Vec3) -> Value {
    Value::Tuple(vec![
        Value::Num(point.x as f64),
        Value::Num(point.y as f64),
        Value::Num(point.z as f64),
    ])
}

/// Append every mesh in `value` (lists included) to `out`, as Bob's `gather`.
fn gather_meshes(value: &Value, out: &mut Option<MeshValue>) {
    match value {
        Value::Mesh(mesh) => match out {
            Some(joined) => joined.geometry.append(&mesh.geometry),
            None => *out = Some(mesh.clone()),
        },
        Value::List(items) | Value::Tuple(items) => {
            for item in items {
                gather_meshes(item, out);
            }
        }
        _ => {}
    }
}

/// Collect every mesh in `value` (lists included) as its own part.
fn collect_meshes(value: &Value, out: &mut Vec<MeshValue>) {
    match value {
        Value::Mesh(mesh) => out.push(mesh.clone()),
        Value::List(items) | Value::Tuple(items) => {
            for item in items {
                collect_meshes(item, out);
            }
        }
        _ => {}
    }
}

/// Bob's SplitMix64 mix, used by `rand(i, seed=)`.
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn unit_arg(name: &str, x: f64, span: Span) -> Result<f64, EvalError> {
    if !(-1.0..=1.0).contains(&x) {
        return Err(EvalError::new(format!("{name}: argument must be between -1 and 1"), span));
    }
    Ok(x.clamp(-1.0, 1.0))
}

/// A whole-number count: clamped into `lo..=hi`, as Bob's `count_of`.
fn count_of(value: f64, lo: f64, hi: f64, span: Span) -> Result<usize, EvalError> {
    if !value.is_finite() {
        return Err(EvalError::new("count must be a finite number", span));
    }
    Ok(value.clamp(lo, hi) as usize)
}

/// The point a fraction `j / n` along the span p1..p2 of a centripetal
/// Catmull-Rom curve (Bob's `span_at`, Barry and Goldman's pyramid).
fn span_at(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, j: f32, n: f32) -> Vec3 {
    let t1 = p1.distance(p0).sqrt().max(1e-9);
    let t2 = t1 + p2.distance(p1).sqrt().max(1e-9);
    let t3 = t2 + p3.distance(p2).sqrt().max(1e-9);
    let t = t1 + (t2 - t1) * j / n;
    let a1 = p0.lerp(p1, t / t1);
    let a2 = p1.lerp(p2, (t - t1) / (t2 - t1));
    let a3 = p2.lerp(p3, (t - t2) / (t3 - t2));
    let b1 = a1.lerp(a2, t / t2);
    let b2 = a2.lerp(a3, (t - t1) / (t3 - t1));
    b1.lerp(b2, (t - t1) / (t2 - t1))
}

/// A smooth curve through the points (centripetal Catmull-Rom), `n` points
/// per span; `closed` runs back to the first point. Bob's `spline`.
fn spline_path(points: &[Vec3], n: usize, closed: bool) -> Vec<Vec3> {
    let m = points.len();
    if m < 3 || n < 2 {
        return points.to_vec();
    }
    let spans = if closed { m } else { m - 1 };
    let mut out = Vec::with_capacity(spans * n + 1);
    for i in 0..spans {
        let p1 = points[i];
        let p2 = points[(i + 1) % m];
        // Past an open end, mirror the neighbour so the curve runs straight out.
        let p0 = if closed || i > 0 { points[(i + m - 1) % m] } else { p1 * 2.0 - p2 };
        let p3 = if closed || i + 2 < m { points[(i + 2) % m] } else { p2 * 2.0 - p1 };
        for j in 0..n {
            out.push(span_at(p0, p1, p2, p3, j as f32, n as f32));
        }
    }
    if !closed {
        out.push(points[m - 1]);
    }
    out
}

/// One smoothing pass with fixed endpoints, reading the original neighbours.
fn smooth_path(path: &[Vec3], amount: f32) -> Vec<Vec3> {
    let mut out = Vec::with_capacity(path.len());
    for (i, p) in path.iter().enumerate() {
        if i == 0 || i + 1 == path.len() {
            out.push(*p);
        } else {
            let q = *p * 0.48 + path[i - 1] * 0.26 + path[i + 1] * 0.26;
            out.push(if amount >= 1.0 { q } else { p.lerp(q, amount) });
        }
    }
    out
}

/// Open path with a fixed number of intervals, evenly spaced in the point
/// index; `cubic` follows the spline curve, otherwise straight segments.
fn sample_path(path: &[Vec3], intervals: usize, cubic: bool) -> Vec<Vec3> {
    let mut out = Vec::with_capacity(intervals + 1);
    if path.len() < 2 || intervals == 0 {
        return out;
    }
    let last = path.len() - 1;
    for j in 0..=intervals {
        let u = (j as f32 / intervals as f32) * last as f32;
        let i = (u.floor() as usize).min(last - 1);
        let s = u - i as f32;
        let a = path[i];
        let b = path[i + 1];
        if cubic {
            // Past an open end, mirror the neighbour, as spline does.
            let before = if i == 0 { a * 2.0 - b } else { path[i - 1] };
            let after = if i + 1 == last { b * 2.0 - a } else { path[i + 2] };
            out.push(span_at(before, a, b, after, s, 1.0));
        } else {
            out.push(a.lerp(b, s));
        }
    }
    out
}

/// Bob's named material presets, mapped onto bobeRS's colour/metallic/roughness.
fn material_preset(name: &str) -> Option<Material> {
    let n = name.to_ascii_lowercase();
    let has = |word: &str| n.contains(word);
    // Bob's preset constants are linear light (his Material.color is linear);
    // bobeRS stores sRGB, so the finished preset is encoded once at the end.
    let mut material = Material { color: [0.8, 0.8, 0.8], ..Material::default() };
    // The emitter presets glow in their own colour (Bob: emissive = color).
    let mut emitter = false;
    if has("steel") || has("chrome") || has("aluminum") || has("aluminium") || has("metal") {
        let aluminium = has("aluminum") || has("aluminium");
        material.metallic = 1.0;
        material.roughness = if has("brushed") {
            material.aniso = 0.8;
            0.35
        } else if has("chrome") {
            0.05
        } else {
            0.2
        };
        material.color = if aluminium { [0.91, 0.92, 0.92] } else { [0.75, 0.76, 0.78] };
        // Edge tints from measured complex IORs (Gulbrandsen's fit).
        material.edge = if aluminium {
            [0.97, 0.979, 0.988]
        } else if has("chrome") {
            [0.571, 0.556, 0.688]
        } else {
            [0.577, 0.54, 0.579]
        };
    } else if has("gold") || has("brass") {
        material.metallic = 1.0;
        material.roughness = 0.2;
        material.color = if has("brass") { [0.89, 0.72, 0.42] } else { [1.0, 0.78, 0.34] };
        material.edge = if has("brass") { [0.988, 0.976, 0.843] } else { [0.998, 0.981, 0.751] };
    } else if has("copper") {
        material.metallic = 1.0;
        material.roughness = 0.25;
        material.color = [0.95, 0.64, 0.54];
        material.edge = [0.996, 0.957, 0.823];
    } else if has("glass") {
        material.roughness = 0.0;
        material.color = [0.98, 0.99, 1.0];
        material.transmission = 1.0;
        material.ior = 1.5;
    } else if has("water") {
        material.roughness = 0.0;
        material.color = [0.45, 0.8, 0.85];
        material.transmission = 1.0;
        material.ior = 1.33;
        // The colour is what one metre of the medium lets through.
        material.depth = 1.0;
    } else if has("plastic") {
        material.roughness = 0.35;
        material.clearcoat = 0.3;
    } else if has("rubber") {
        material.roughness = 0.9;
        material.color = [0.05, 0.05, 0.05];
    } else if has("ceramic") || has("porcelain") {
        material.roughness = 0.15;
        material.clearcoat = 0.8;
        material.color = [0.92, 0.91, 0.88];
        // Porcelain lets light a millimetre or two in (Bob's preset).
        material.subsurface = 1.0;
        material.sss_radius = [0.002, 0.0013, 0.0009];
    } else if has("wood") || has("oak") || has("walnut") {
        material.roughness = 0.55;
        material.color =
            if has("walnut") { [0.33, 0.2, 0.12] } else { [0.62, 0.43, 0.25] };
        material.shader = "wood".to_string();
        material.color2 = crate::render::sampling::linear_to_srgb(Vec3::from(material.color) * 0.6);
        material.shader_scale = 6.0;
    } else if has("marble") {
        material.roughness = 0.12;
        material.clearcoat = 0.6;
        material.color = [0.93, 0.92, 0.9];
        material.shader = "marble".to_string();
        material.color2 = crate::render::sampling::linear_to_srgb(Vec3::new(0.35, 0.36, 0.4));
        // Light goes a millimetre or so in: cast shadows stay crisp, their
        // edges soften (Bob's preset).
        material.subsurface = 0.6;
        material.sss_radius = [0.0015, 0.0013, 0.0011];
    } else if has("concrete") || has("stone") {
        material.roughness = 0.85;
        material.color = [0.55, 0.54, 0.52];
        material.shader = "noise".to_string();
        material.color2 = crate::render::sampling::linear_to_srgb(Vec3::new(0.42, 0.41, 0.4));
        material.bump = 0.3;
    } else if has("alpine") {
        material.roughness = 0.9;
        material.color = [0.14, 0.19, 0.07];
        material.shader = "alpine".to_string();
        material.color2 = crate::render::sampling::linear_to_srgb(Vec3::new(0.34, 0.31, 0.28));
        material.shader_scale = 0.5;
        material.bump = 0.4;
    } else if has("windows") {
        material.roughness = 0.8;
        material.color = [0.42, 0.41, 0.4];
        material.shader = "windows".to_string();
        material.color2 = crate::render::sampling::linear_to_srgb(Vec3::new(0.1, 0.13, 0.17));
        material.emissive =
            crate::render::sampling::linear_to_srgb(Vec3::new(1.0, 0.85, 0.62));
        material.emission = 2.5;
        material.shader_scale = 0.3;
    } else if has("fabric") || has("velvet") || has("cloth") {
        material.roughness = 0.95;
        material.sheen = 1.0;
    } else if has("neon") || has("emit") || has("lamp") {
        // Bob's emitter presets: strength 5, glowing in the material's colour.
        material.emission = 5.0;
        emitter = true;
    } else {
        return None;
    }
    // Bob's constants above are linear; sRGB is what bobeRS stores.
    material.color = crate::render::sampling::linear_to_srgb(Vec3::from(material.color));
    material.edge = crate::render::sampling::linear_to_srgb(Vec3::from(material.edge));
    if emitter {
        material.emissive = material.color;
    }
    Some(material)
}

/// Bob's keyword aliases, resolved against what a call actually accepts.
fn resolve_alias(name: &str, allowed: &[&str]) -> String {
    if allowed.contains(&name) {
        return name.to_string();
    }
    let target = match name {
        "radius" => "r",
        "segments" | "sides" => "segs",
        "width" => "w",
        "depth" => "d",
        "height" => "h",
        "thickness" | "wall" => "t",
        "rotate" => "rot",
        "center" => "at",
        "count" => "n",
        "subdivisions" | "level" => "levels",
        "outer" | "r_out" => "ro",
        "inner" | "r_in" => "ri",
        "major" => "R",
        "points" | "pts" => "path",
        _ => return name.to_string(),
    };
    if allowed.contains(&target) { target.to_string() } else { name.to_string() }
}

/// Evaluated arguments of a math or scene call.
struct CallArgs {
    pos: Vec<Value>,
    named: HashMap<String, Value>,
}

impl CallArgs {
    fn get(&self, index: usize, name: &str) -> Option<&Value> {
        self.pos.get(index).or_else(|| self.named.get(name))
    }

    fn num(&self, index: usize, name: &str, span: Span) -> Result<f64, EvalError> {
        let Some(value) = self.get(index, name) else {
            return Err(EvalError::new(format!("missing argument `{name}`"), span));
        };
        as_num(value).ok_or_else(|| {
            EvalError::new(format!("`{name}` must be a number, found {}", value.type_name()), span)
        })
    }

    fn opt_num(&self, index: usize, name: &str, span: Span) -> Result<Option<f64>, EvalError> {
        match self.get(index, name) {
            None => Ok(None),
            Some(value) => as_num(value).map(Some).ok_or_else(|| {
                EvalError::new(
                    format!("`{name}` must be a number, found {}", value.type_name()),
                    span,
                )
            }),
        }
    }

    /// A word or string argument (`axis=z`, `kind="area"`).
    fn word(&self, index: usize, name: &str) -> Option<String> {
        match self.get(index, name) {
            Some(Value::Str(text)) | Some(Value::Sym(text)) => Some(text.clone()),
            _ => None,
        }
    }

    /// A point: a tuple/list of 2 to 4 numbers.
    fn point(&self, index: usize, name: &str) -> Option<Vec3> {
        self.get(index, name).and_then(point_of)
    }

    /// A list of numbers: `(qx, qy, qz, qw)`.
    fn numbers(&self, index: usize, name: &str) -> Option<Vec<f64>> {
        match self.get(index, name)? {
            Value::List(items) | Value::Tuple(items) => items.iter().map(as_num).collect(),
            _ => None,
        }
    }

    /// A colour: a hex/name string or (r, g, b).
    fn color(
        &self,
        index: usize,
        name: &str,
        span: Span,
    ) -> Result<Option<[f32; 3]>, EvalError> {
        match self.get(index, name) {
            None => Ok(None),
            Some(value) => parse_color(value, span).map(Some),
        }
    }

    /// A boolean flag; numbers count as Bob's 1/0.
    fn flag(&self, index: usize, name: &str) -> Option<bool> {
        match self.get(index, name) {
            Some(Value::Bool(flag)) => Some(*flag),
            Some(value) => as_num(value).map(|n| n != 0.0),
            None => None,
        }
    }
}

/// Bob's `binop`: one function per operator pair, with overloading.
fn binop(op: BinOp, a: Value, b: Value, span: Span) -> Result<Value, EvalError> {
    if let (Some(x), Some(y)) = (as_num(&a), as_num(&b)) {
        let value = match op {
            BinOp::Add => x + y,
            BinOp::Sub => x - y,
            BinOp::Mul => x * y,
            BinOp::Div => {
                if y == 0.0 {
                    return Err(EvalError::new("division by zero", span));
                }
                x / y
            }
            BinOp::FloorDiv => {
                if y == 0.0 {
                    return Err(EvalError::new("division by zero", span));
                }
                (x / y).floor()
            }
            BinOp::Mod => {
                if y == 0.0 {
                    return Err(EvalError::new("modulo by zero", span));
                }
                x - y * (x / y).floor()
            }
            BinOp::Pow => x.powf(y),
            BinOp::Eq => return Ok(Value::Bool(x == y)),
            BinOp::Ne => return Ok(Value::Bool(x != y)),
            BinOp::Lt => return Ok(Value::Bool(x < y)),
            BinOp::Le => return Ok(Value::Bool(x <= y)),
            BinOp::Gt => return Ok(Value::Bool(x > y)),
            BinOp::Ge => return Ok(Value::Bool(x >= y)),
            BinOp::And | BinOp::Or => unreachable!("short-circuited before binop"),
        };
        return Ok(Value::Num(value));
    }
    match (a, b) {
        (Value::Str(x), y) if op == BinOp::Add => Ok(Value::Str(format!("{x}{}", show(&y)))),
        (x, Value::Str(y)) if op == BinOp::Add => Ok(Value::Str(format!("{}{y}", show(&x)))),
        (Value::Str(x), Value::Str(y)) if op == BinOp::Eq => Ok(Value::Bool(x == y)),
        (Value::List(mut x), Value::List(y)) if op == BinOp::Add => {
            x.extend(y);
            Ok(Value::List(x))
        }
        (Value::Tuple(x), Value::Tuple(y)) if op == BinOp::Add => {
            let mut out = x;
            out.extend(y);
            Ok(Value::List(out))
        }
        (Value::List(x) | Value::Tuple(x), Value::Num(s)) if op == BinOp::Mul || op == BinOp::Div => {
            let mut out = Vec::with_capacity(x.len());
            for v in x {
                match v {
                    Value::Num(n) => out.push(Value::Num(if op == BinOp::Mul { n * s } else { n / s })),
                    _ => return Err(EvalError::new("vector arithmetic needs numbers", span)),
                }
            }
            Ok(Value::List(out))
        }
        (Value::Mesh(x), Value::Mesh(y)) => {
            let bool_op = match op {
                BinOp::Add => BoolOp::Union,
                BinOp::Sub => BoolOp::Cut,
                BinOp::Mul => BoolOp::Intersect,
                _ => {
                    return Err(EvalError::new(
                        format!("cannot apply {} to meshes", op.name()),
                        span,
                    ));
                }
            };
            let MeshValue { geometry, material, smooth } = x;
            let geometry = boolean::boolean(&geometry, &y.geometry, bool_op)
                .map_err(|error| EvalError::new(format!("`{}` failed: {error}", op.name()), span))?;
            Ok(Value::Mesh(MeshValue { geometry, material, smooth }))
        }
        (a, b) => Err(EvalError::new(
            format!("cannot apply '{}' to a {} and a {}", op.name(), a.type_name(), b.type_name()),
            span,
        )),
    }
}

/// `a[i]`: lists and tuples index with wrapping for negative numbers.
fn index_value(base: Value, index: Value, span: Span) -> Result<Value, EvalError> {
    match (&base, &index) {
        (Value::List(items) | Value::Tuple(items), Value::Num(n)) => {
            let mut k = *n as i64;
            if k < 0 {
                k += items.len() as i64;
            }
            if k < 0 || k as usize >= items.len() {
                return Err(EvalError::new(
                    format!("index {} out of range (length {})", fmt_num(*n), items.len()),
                    span,
                ));
            }
            Ok(items[k as usize].clone())
        }
        (base, _) => Err(EvalError::new(format!("cannot index a {}", base.type_name()), span)),
    }
}

/// Map positional and named arguments onto parameter names.
fn bind<'a>(
    call: &'a Call,
    order: &[&str],
    allowed: &[&str],
) -> Result<HashMap<String, (&'a Expr, Span)>, EvalError> {
    let mut map: HashMap<String, (&Expr, Span)> = HashMap::new();
    let mut next = 0;
    for arg in &call.args {
        match arg {
            Arg::Positional(expr) => {
                if next >= order.len() {
                    return Err(EvalError::new(
                        format!("too many arguments to `{}` (at most {})", call.name, order.len()),
                        call.span,
                    ));
                }
                let name = order[next].to_string();
                next += 1;
                if map.insert(name.clone(), (expr, call.span)).is_some() {
                    return Err(EvalError::new(format!("argument `{name}` given twice"), call.span));
                }
            }
            Arg::Named { name, value, span } => {
                let name = resolve_alias(name, allowed);
                if !allowed.contains(&name.as_str()) {
                    return Err(EvalError::new(
                        format!(
                            "unknown option `{name}` for `{}`{}",
                            call.name,
                            closest(&name, allowed)
                        ),
                        *span,
                    ));
                }
                if map.insert(name.clone(), (value, *span)).is_some() {
                    return Err(EvalError::new(format!("argument `{name}` given twice"), *span));
                }
            }
        }
    }
    Ok(map)
}

fn positive(value: f64, name: &str, span: Span) -> Result<(), EvalError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(EvalError::new(format!("`{name}` must be a positive number, got {value}"), span))
    }
}

fn segment_count(value: f64, span: Span) -> Result<usize, EvalError> {
    if !value.is_finite() || value < 3.0 {
        return Err(EvalError::new("`segs` must be at least 3", span));
    }
    if value > 4096.0 {
        return Err(EvalError::new("`segs` is too large (max 4096)", span));
    }
    Ok(value.round() as usize)
}

const NAMED_COLORS: &[(&str, [f32; 3])] = &[
    ("white", [1.0, 1.0, 1.0]),
    ("black", [0.0, 0.0, 0.0]),
    ("gray", [0.5, 0.5, 0.5]),
    ("grey", [0.5, 0.5, 0.5]),
    ("red", [0.8, 0.1, 0.1]),
    ("green", [0.2, 0.6, 0.2]),
    ("blue", [0.2, 0.3, 0.8]),
    ("yellow", [0.9, 0.8, 0.2]),
    ("orange", [0.9, 0.5, 0.15]),
    ("purple", [0.5, 0.2, 0.6]),
    ("brown", [0.45, 0.28, 0.16]),
    ("pink", [0.9, 0.5, 0.6]),
    ("teal", [0.1, 0.5, 0.5]),
    ("steel", [0.6, 0.62, 0.65]),
    ("ceramic", [0.93, 0.91, 0.86]),
    ("wood", [0.55, 0.38, 0.22]),
];

fn parse_color(value: &Value, span: Span) -> Result<[f32; 3], EvalError> {
    match value {
        Value::Str(text) => parse_color_str(text).map_err(|message| EvalError::new(message, span)),
        Value::Tuple(items) | Value::List(items) => {
            if items.len() != 3 {
                return Err(EvalError::new("a colour needs three numbers (r, g, b)", span));
            }
            let mut color = [0.0f32; 3];
            for (slot, item) in color.iter_mut().zip(items) {
                let Value::Num(n) = item else {
                    return Err(EvalError::new("colour components must be numbers", span));
                };
                *slot = (*n as f32).clamp(0.0, 1.0);
            }
            Ok(color)
        }
        other => Err(EvalError::new(
            format!("colour must be a string or (r, g, b), found {}", other.type_name()),
            span,
        )),
    }
}

fn parse_color_str(text: &str) -> Result<[f32; 3], String> {
    if let Some(hex) = text.strip_prefix('#') {
        let digits: Vec<u8> = hex
            .chars()
            .map(|c| c.to_digit(16).map(|d| d as u8).ok_or_else(|| format!("`{c}` is not a hex digit")))
            .collect::<Result<_, _>>()
            .map_err(|message| format!("invalid colour `{text}`: {message}"))?;
        return match digits.len() {
            3 => Ok([
                (digits[0] * 17) as f32 / 255.0,
                (digits[1] * 17) as f32 / 255.0,
                (digits[2] * 17) as f32 / 255.0,
            ]),
            6 => Ok([
                (digits[0] * 16 + digits[1]) as f32 / 255.0,
                (digits[2] * 16 + digits[3]) as f32 / 255.0,
                (digits[4] * 16 + digits[5]) as f32 / 255.0,
            ]),
            _ => Err(format!("hex colour `{text}` must be #rgb or #rrggbb")),
        };
    }
    let lower = text.to_ascii_lowercase();
    NAMED_COLORS
        .iter()
        .find(|(name, _)| *name == lower)
        .map(|(_, color)| *color)
        .ok_or_else(|| format!("unknown colour `{text}`"))
}

/// Bob's `boxes_overlap`: two axis-aligned boxes that touch within `pad`.
fn boxes_overlap(alo: Vec3, ahi: Vec3, blo: Vec3, bhi: Vec3, pad: f32) -> bool {
    !(ahi.x < blo.x - pad
        || bhi.x < alo.x - pad
        || ahi.y < blo.y - pad
        || bhi.y < alo.y - pad
        || ahi.z < blo.z - pad
        || bhi.z < alo.z - pad)
}

/// The distance from a point to a triangle, Bob's `point_tri_dist` (computed in
/// f64 from the f32 positions, as Bob's numbers are f64).
fn point_tri_dist(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let (p, a, b, c) = (p.as_dvec3(), a.as_dvec3(), b.as_dvec3(), c.as_dvec3());
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length();
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).length();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).length();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length();
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).length()
}

/// The smallest distance from a vertex of either mesh to a triangle of the
/// other, or `cap` if none is smaller; vertices farther than `cap` from the
/// other mesh's box are skipped (Bob's `clearance`).
fn clearance(a: &Geometry, b: &Geometry, cap: f64) -> f64 {
    let (alo, ahi) = a.bounds().unwrap_or_default();
    let (blo, bhi) = b.bounds().unwrap_or_default();
    let mut best = cap;
    let triangles = |g: &Geometry| -> Vec<[Vec3; 3]> {
        g.indices
            .chunks_exact(3)
            .map(|t| {
                [
                    g.positions[t[0] as usize],
                    g.positions[t[1] as usize],
                    g.positions[t[2] as usize],
                ]
            })
            .collect()
    };
    let (ta, tb) = (triangles(a), triangles(b));
    for p in &a.positions {
        if boxes_overlap(*p, *p, blo, bhi, best as f32) {
            for t in &tb {
                let d = point_tri_dist(*p, t[0], t[1], t[2]);
                if d < best {
                    best = d;
                }
            }
        }
    }
    for p in &b.positions {
        if boxes_overlap(*p, *p, alo, ahi, best as f32) {
            for t in &ta {
                let d = point_tri_dist(*p, t[0], t[1], t[2]);
                if d < best {
                    best = d;
                }
            }
        }
    }
    best
}

/// Whether some vertex of `p` lies inside `q`.
fn any_inside(p: &Geometry, q: &Geometry) -> bool {
    p.positions.iter().any(|v| inside(*v, q))
}

/// Point-in-solid by ray parity against the triangles, with Bob's three
/// directions and a 2-of-3 vote.
fn inside(p: Vec3, g: &Geometry) -> bool {
    let dirs = [
        Vec3::new(0.5773502, 0.5773503, 0.5773504),
        Vec3::new(-0.31, 0.83, -0.46),
        Vec3::new(0.71, -0.29, 0.64),
    ];
    let mut votes = 0;
    for d0 in dirs {
        let d = d0.normalize();
        let mut count = 0;
        for t in g.indices.chunks_exact(3) {
            let a = g.positions[t[0] as usize];
            let b = g.positions[t[1] as usize];
            let c = g.positions[t[2] as usize];
            let e1 = b - a;
            let e2 = c - a;
            let pv = d.cross(e2);
            let det = e1.dot(pv);
            if det.abs() < 1e-14 {
                continue;
            }
            let inv = 1.0 / det;
            let tv = p - a;
            let u = tv.dot(pv) * inv;
            if u < 0.0 || u > 1.0 {
                continue;
            }
            let qv = tv.cross(e1);
            let v = d.dot(qv) * inv;
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            if e2.dot(qv) * inv > 1e-9 {
                count += 1;
            }
        }
        if count % 2 == 1 {
            votes += 1;
        }
    }
    votes >= 2
}

/// The warnings of a finished run: the eval warnings in `out`, then each part
/// left empty, then each pair of parts that come within 2% of the smaller
/// one's size without touching or overlapping - most likely a mistake, like a
/// handle ending just off its cup. Pairs are skipped above 8 parts and for
/// large meshes, as in Bob's `warnings`.
fn finish_warnings(parts: &[Part], mut out: Vec<String>) -> Vec<String> {
    for (i, part) in parts.iter().enumerate() {
        if part.geometry.indices.is_empty() {
            out.push(format!(
                "part \"{}\" is empty: its cut or intersect left nothing",
                part.display_name(i)
            ));
        }
    }
    if parts.len() <= 8 {
        for i in 0..parts.len() {
            for j in i + 1..parts.len() {
                let (a, b) = (&parts[i].geometry, &parts[j].geometry);
                let (Some((alo, ahi)), Some((blo, bhi))) = (a.bounds(), b.bounds()) else {
                    continue;
                };
                let t = (ahi - alo).length().min((bhi - blo).length()) as f64 * 0.02;
                if boxes_overlap(alo, ahi, blo, bhi, t as f32)
                    && a.vertex_count() * b.vertex_count() < 1_000_000
                {
                    let d = clearance(a, b, t);
                    if d > t * 1e-4 && d < t && !any_inside(a, b) && !any_inside(b, a) {
                        out.push(format!(
                            "parts \"{}\" and \"{}\" almost touch (gap {:.4}); join them with add() or move one",
                            parts[i].display_name(i),
                            parts[j].display_name(j),
                            d
                        ));
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::tokenize;
    use crate::parser::parse_program;

    fn eval_src(source: &str) -> Result<EvalOutput, EvalError> {
        let tokens = tokenize(source).unwrap();
        let program = parse_program(&tokens).unwrap();
        eval(&program)
    }

    fn num(source: &str) -> f64 {
        match eval_src(&format!("v = {source}")).unwrap().vars.get("v") {
            Some(Value::Num(n)) => *n,
            other => panic!("{source}: expected a number, got {other:?}"),
        }
    }

    #[test]
    fn builds_shapes_with_positional_and_named_args() {
        let out = eval_src("box(2, 1, 1, z0=0)\ncylinder(0.2, 1, segs=8)").unwrap();
        assert_eq!(out.parts.len(), 2);
        assert!((out.parts[0].geometry.bounds().unwrap().0.z - 0.0).abs() < 1e-6);
        assert_eq!(out.parts[1].geometry.triangle_count(), 4 * 8);
    }

    #[test]
    fn resolves_variables_and_arithmetic() {
        let out = eval_src("w = 1 + 2 * 3\nbox(w, 1, 1)").unwrap();
        let (min, max) = out.parts[0].geometry.bounds().unwrap();
        assert!((max.x - min.x - 7.0).abs() < 1e-5);
        assert!(matches!(out.vars.get("w"), Some(Value::Num(7.0))));
    }

    #[test]
    fn add_unions_meshes() {
        // Overlapping boxes fuse into one solid, as Bob's add does.
        let out = eval_src("box(1,1,1) | add(box(1,1,1) | move(0,0,0.5))").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert!((s.volume - 1.5).abs() < 1e-4, "volume {}", s.volume);
        // Disjoint pieces stay separate shells.
        let out = eval_src("box(1,1,1) | add(box(1,1,1) | move(0,0,2))").unwrap();
        let s = out.parts[0].geometry.stats();
        assert_eq!(s.shells, 2);
        assert!((s.volume - 2.0).abs() < 1e-4, "volume {}", s.volume);
        // A list of meshes assigned to a name merges into one part.
        let out = eval_src("xs = [box(1,1,1), box(1,1,1) | move(0,0,0.5)]\nm = xs | add()").unwrap();
        assert_eq!(out.parts.len(), 1);
        let s = out.parts[0].geometry.stats();
        assert_eq!(s.shells, 1);
        assert!((s.volume - 1.5).abs() < 1e-4, "volume {}", s.volume);
        // join still concatenates the same list.
        let out = eval_src("xs = [box(1,1,1), box(1,1,1) | move(0,0,0.5)]\nm = xs | join()").unwrap();
        assert_eq!(out.parts[0].geometry.stats().shells, 2);
    }

    #[test]
    fn boolean_operations_cut_union_and_intersect() {
        let out = eval_src("box(2,2,2) | cut(box(1,1,1) | move(0.5,0.5,0.5))").unwrap();
        let stats = out.parts[0].geometry.stats();
        assert!(stats.watertight(), "{stats:?}");
        assert!((stats.volume - 7.0).abs() < 1e-4, "cut volume {}", stats.volume);

        let out = eval_src("box(2,2,2) | union(box(1,1,1) | move(1,0,0))").unwrap();
        let stats = out.parts[0].geometry.stats();
        assert!(stats.watertight(), "{stats:?}");
        assert_eq!(stats.shells, 1);
        assert!((stats.volume - 8.5).abs() < 1e-4, "union volume {}", stats.volume);

        // join is a plain concatenation, not a boolean: overlapping shells stay.
        let out = eval_src("box(2,2,2) | join(box(1,1,1) | move(1,0,0))").unwrap();
        let stats = out.parts[0].geometry.stats();
        assert!(stats.watertight(), "{stats:?}");
        assert_eq!(stats.shells, 2);
        assert!((stats.volume - 9.0).abs() < 1e-4, "join volume {}", stats.volume);

        let out = eval_src("box(2,2,2) | intersect(box(1,1,1) | move(1,0,0))").unwrap();
        let stats = out.parts[0].geometry.stats();
        assert!(stats.watertight(), "{stats:?}");
        assert!((stats.volume - 0.5).abs() < 1e-4, "intersect volume {}", stats.volume);
    }

    #[test]
    fn booleans_keep_the_left_material() {
        let out = eval_src("box(2,2,2) | mat(color=\"red\") | cut(box(1,1,1))").unwrap();
        assert_eq!(out.parts[0].material.color, [0.8, 0.1, 0.1]);
    }

    #[test]
    fn mat_sets_colour_positional_and_named() {
        let out = eval_src("box(1,1,1) | mat(\"#ff0000\")\nbox(1,1,1) | mat(color=(0, 0.5, 1), roughness=0.2)").unwrap();
        assert_eq!(out.parts[0].material.color, [1.0, 0.0, 0.0]);
        assert_eq!(out.parts[1].material.color, [0.0, 0.5, 1.0]);
        assert!((out.parts[1].material.roughness - 0.2).abs() < 1e-6);
    }

    #[test]
    fn transforms_apply_in_pipe_order() {
        let out = eval_src("box(1,1,1) | rot(0,0,90) | move(1,0,0)").unwrap();
        let (min, max) = out.parts[0].geometry.bounds().unwrap();
        // A unit box rotated 90 deg about Z then moved +X by 1.
        assert!((min.x - 0.5).abs() < 1e-5, "min {min:?}");
        assert!((max.x - 1.5).abs() < 1e-5, "max {max:?}");
        assert!((min.y + 0.5).abs() < 1e-5);
    }

    #[test]
    fn revolve_accepts_a_variable_profile() {
        let out = eval_src("p = [(0,0), (0.5,0), (0.5,1), (0,1)]\nm = revolve(p, segs=32)").unwrap();
        let stats = out.parts[0].geometry.stats();
        assert!(stats.watertight());
        assert_eq!(stats.shells, 1);
    }

    #[test]
    fn each_mesh_statement_is_a_part_in_order() {
        let out = eval_src("a = box(1,1,1)\nb = a | move(0,0,1)\nb").unwrap();
        assert_eq!(out.parts.len(), 3);
        assert_eq!(out.parts[0].name.as_deref(), Some("a"));
        assert_eq!(out.parts[1].name.as_deref(), Some("b"));
        assert_eq!(out.parts[2].name, None);
    }

    #[test]
    fn reports_undefined_variable_with_position() {
        let err = eval_src("box(w, 1, 1)").unwrap_err();
        assert_eq!((err.span.unwrap().line, err.span.unwrap().col), (1, 5));
        assert!(err.to_string().contains("undefined variable `w`"), "{err}");
    }

    #[test]
    fn reports_unknown_function_and_option() {
        let err = eval_src("dodecahedron(1)").unwrap_err();
        assert!(err.to_string().contains("unknown function `dodecahedron`"), "{err}");

        let err = eval_src("box(1, 1, 1, weird=2)").unwrap_err();
        assert!(err.to_string().contains("unknown option `weird`"), "{err}");
    }

    #[test]
    fn reports_missing_and_duplicate_arguments() {
        let err = eval_src("revolve()").unwrap_err();
        assert!(err.to_string().contains("missing argument `profile`"), "{err}");

        let err = eval_src("box(1, 2, 3, w=4)").unwrap_err();
        assert!(err.to_string().contains("argument `w` given twice"), "{err}");
    }

    #[test]
    fn reports_type_errors() {
        let err = eval_src("w = \"wide\"\nbox(w, 1, 1)").unwrap_err();
        assert!(err.to_string().contains("`w` must be a number, found string"), "{err}");

        let err = eval_src("box(1,1,1) | add(2)").unwrap_err();
        assert!(err.to_string().contains("`mesh` must be a mesh"), "{err}");
    }

    #[test]
    fn reports_bad_geometry_values() {
        let err = eval_src("box(-1, 1, 1)").unwrap_err();
        assert!(err.to_string().contains("`w` must be a positive number"), "{err}");

        let err = eval_src("cylinder(1, 1, segs=2)").unwrap_err();
        assert!(err.to_string().contains("`segs` must be at least 3"), "{err}");
    }

    #[test]
    fn reports_operation_without_mesh() {
        let err = eval_src("move(1, 2, 3)").unwrap_err();
        assert!(err.to_string().contains("is an operation"), "{err}");

        let err = eval_src("w = 1 | move(1,2,3)").unwrap_err();
        assert!(err.to_string().contains("needs a mesh before it"), "{err}");
    }

    #[test]
    fn reports_division_by_zero() {
        let err = eval_src("w = 1 / 0").unwrap_err();
        assert!(err.to_string().contains("division by zero"), "{err}");
    }

    #[test]
    fn reports_bad_colours() {
        let err = eval_src("box(1,1,1) | mat(\"#zzz\")").unwrap_err();
        assert!(err.to_string().contains("not a hex digit"), "{err}");

        let err = eval_src("box(1,1,1) | mat(color=\"mauve\")").unwrap_err();
        assert!(err.to_string().contains("unknown colour `mauve`"), "{err}");
    }

    // ------------------------------------------------------------ T1 tests

    #[test]
    fn arithmetic_follows_bob() {
        assert_eq!(num("2 + 3 * 4"), 14.0);
        assert_eq!(num("7 // 2"), 3.0);
        assert_eq!(num("7 % 3"), 1.0);
        // Bob's modulo is floored, so it keeps the divisor's sign.
        assert_eq!(num("-7 % 3"), 2.0);
        assert_eq!(num("2 ** 10"), 1024.0);
        assert_eq!(num("2 ** 3 ** 2"), 512.0);
        // ** binds tighter than unary minus: -2**2 = -4.
        assert_eq!(num("-2 ** 2"), -4.0);
        assert_eq!(num("2 ** -1"), 0.5);
        assert_eq!(num("(1 + 2) * 3"), 9.0);
    }

    #[test]
    fn comparisons_return_booleans_and_do_not_chain() {
        assert!(matches!(eval_src("v = 1 < 2").unwrap().vars.get("v"), Some(Value::Bool(true))));
        assert!(matches!(eval_src("v = 2 <= 1").unwrap().vars.get("v"), Some(Value::Bool(false))));
        assert!(matches!(eval_src("v = 1 == 1").unwrap().vars.get("v"), Some(Value::Bool(true))));
        assert!(matches!(eval_src("v = 1 != 1").unwrap().vars.get("v"), Some(Value::Bool(false))));
    }

    #[test]
    fn and_or_short_circuit_and_return_an_operand() {
        assert_eq!(num("1 and 2"), 2.0);
        assert_eq!(num("0 and 2"), 0.0);
        assert_eq!(num("1 or 2"), 1.0);
        assert_eq!(num("0 or 2"), 2.0);
        // The right side is not evaluated when short-circuited.
        assert_eq!(num("0 and nope"), 0.0);
        assert_eq!(num("1 or nope"), 1.0);
        // not returns a boolean, and binds looser than comparisons.
        assert!(matches!(eval_src("v = not 1 == 2").unwrap().vars.get("v"), Some(Value::Bool(true))));
    }

    #[test]
    fn ternary_picks_a_branch() {
        assert_eq!(num("10 if 1 else 20"), 10.0);
        assert_eq!(num("10 if 0 else 20"), 20.0);
        assert_eq!(num("1 if 0 else 2 if 1 else 3"), 2.0);
    }

    #[test]
    fn index_reads_lists_and_wraps_negatives() {
        assert_eq!(num("[10, 20, 30][1]"), 20.0);
        assert_eq!(num("[10, 20, 30][-1]"), 30.0);
        let err = eval_src("a = [1]\na[2]").unwrap_err();
        assert!(err.to_string().contains("index 2 out of range (length 1)"), "{err}");
        let err = eval_src("a = 1\na[0]").unwrap_err();
        assert!(err.to_string().contains("cannot index a number"), "{err}");
    }

    #[test]
    fn strings_lists_and_tuples_have_bob_operators() {
        assert!(matches!(eval_src("v = \"a\" + 2").unwrap().vars.get("v"), Some(Value::Str(s)) if s == "a2"));
        assert!(matches!(eval_src("v = 2 + \"a\"").unwrap().vars.get("v"), Some(Value::Str(s)) if s == "2a"));
        assert!(matches!(eval_src("v = \"a\" == \"a\"").unwrap().vars.get("v"), Some(Value::Bool(true))));
        assert!(matches!(
            eval_src("v = [1] + [2, 3]").unwrap().vars.get("v"),
            Some(Value::List(items)) if items.len() == 3
        ));
        assert!(matches!(
            eval_src("v = [1, 2] * 2").unwrap().vars.get("v"),
            Some(Value::List(items)) if matches!(&items[1], Value::Num(n) if *n == 4.0)
        ));
        // A list of non-numbers cannot be scaled.
        let err = eval_src("v = [\"a\"] * 2").unwrap_err();
        assert!(err.to_string().contains("vector arithmetic needs numbers"), "{err}");
    }

    #[test]
    fn mesh_addition_is_a_boolean_union() {
        let out = eval_src("a = box(2,2,2)\nb = box(1,1,1) | move(1,0,0)\nm = a + b").unwrap();
        let stats = out.parts.last().unwrap().geometry.stats();
        assert!(stats.watertight(), "{stats:?}");
        assert_eq!(stats.shells, 1);
        assert!((stats.volume - 8.5).abs() < 1e-4, "union volume {}", stats.volume);

        let out = eval_src("a = box(2,2,2)\nb = box(1,1,1)\nm = a - b").unwrap();
        let stats = out.parts.last().unwrap().geometry.stats();
        assert!((stats.volume - 7.0).abs() < 1e-4, "cut volume {}", stats.volume);
    }

    #[test]
    fn def_makes_a_function_with_defaults_and_recursion() {
        let source = "def double(x) = x * 2\ndef add(a, b=10) = a + b\nv = double(3) + add(1)\nw = add(1, b=2)";
        let out = eval_src(source).unwrap();
        assert!(matches!(out.vars.get("v"), Some(Value::Num(n)) if *n == 17.0));
        assert!(matches!(out.vars.get("w"), Some(Value::Num(n)) if *n == 3.0));

        let source = "def fact(n) = 1 if n <= 1 else n * fact(n - 1)\nv = fact(5)";
        let out = eval_src(source).unwrap();
        assert!(matches!(out.vars.get("v"), Some(Value::Num(n)) if *n == 120.0));
    }

    #[test]
    fn def_defaults_see_earlier_params() {
        let out = eval_src("def post(r, h=r * 4) = r * h\nv = post(2)").unwrap();
        assert!(matches!(out.vars.get("v"), Some(Value::Num(n)) if *n == 16.0));
        // And an explicit value overrides the default.
        let out = eval_src("def post(r, h=r * 4) = r * h\nv = post(2, 3)").unwrap();
        assert!(matches!(out.vars.get("v"), Some(Value::Num(n)) if *n == 6.0));
    }

    #[test]
    fn user_functions_shadow_builtins() {
        let out = eval_src("def box(x) = x + 1\nv = box(2)").unwrap();
        assert!(matches!(out.vars.get("v"), Some(Value::Num(n)) if *n == 3.0));
    }

    #[test]
    fn a_function_can_be_piped_into() {
        let out = eval_src("def double(x) = x * 2\nv = 4 | double").unwrap();
        assert!(matches!(out.vars.get("v"), Some(Value::Num(n)) if *n == 8.0));
    }

    #[test]
    fn def_checks_its_arguments() {
        let err = eval_src("def f(a) = a\nv = f()").unwrap_err();
        assert!(err.to_string().contains("missing argument `a`"), "{err}");
        let err = eval_src("def f(a) = a\nv = f(1, 2)").unwrap_err();
        assert!(err.to_string().contains("takes 1 positional arguments, got 2"), "{err}");
        let err = eval_src("def f(a) = a\nv = f(b=1)").unwrap_err();
        assert!(err.to_string().contains("unknown keyword `b`"), "{err}");
        let err = eval_src("def f(a) = a\nv = f(1, a=2)").unwrap_err();
        assert!(err.to_string().contains("both by position and by keyword"), "{err}");
    }

    #[test]
    fn recursion_depth_is_guarded() {
        let err = eval_src("def f(n) = f(n)\nv = f(0)").unwrap_err();
        assert!(err.to_string().contains("recursion too deep"), "{err}");
    }

    #[test]
    fn comprehension_builds_lists() {
        assert!(matches!(
            eval_src("v = [x * x for x in [1, 2, 3]]").unwrap().vars.get("v"),
            Some(Value::List(items)) if items.len() == 3 && matches!(&items[2], Value::Num(n) if *n == 9.0)
        ));
        // Multi-for nests like Python.
        assert!(matches!(
            eval_src("v = [x * 10 + y for x in [1, 2] for y in [3, 4]]").unwrap().vars.get("v"),
            Some(Value::List(items)) if items.len() == 4 && matches!(&items[3], Value::Num(n) if *n == 24.0)
        ));
        // Filters.
        assert!(matches!(
            eval_src("v = [x for x in [1, 2, 3, 4] if x % 2 == 0]").unwrap().vars.get("v"),
            Some(Value::List(items)) if items.len() == 2
        ));
        // Tuple variables unpack.
        assert!(matches!(
            eval_src("v = [a + b for a, b in [(1, 2), (3, 4)]]").unwrap().vars.get("v"),
            Some(Value::List(items)) if items.len() == 2 && matches!(&items[1], Value::Num(n) if *n == 7.0)
        ));
        // The loop variable does not leak (a bare `x` would be a selector word).
        let err = eval_src("v = [item for item in [1]]\nw = item").unwrap_err();
        assert!(err.to_string().contains("undefined variable `item`"), "{err}");
    }

    #[test]
    fn comprehension_rejects_non_lists() {
        let err = eval_src("v = [x for x in 3]").unwrap_err();
        assert!(err.to_string().contains("cannot iterate over a number"), "{err}");
        let err = eval_src("v = [a + b for a, b in [1]]").unwrap_err();
        assert!(err.to_string().contains("cannot unpack a non-list"), "{err}");
    }

    #[test]
    fn undefined_names_get_a_hint() {
        let err = eval_src("wall = 1\nbox(wal, 1, 1)").unwrap_err();
        assert!(err.to_string().contains("did you mean `wall`"), "{err}");
    }

    #[test]
    fn eval_depth_is_guarded() {
        let source = format!("v = {}", vec!["1"; 1200].join(" + "));
        let err = eval_src(&source).unwrap_err();
        assert!(err.to_string().contains("recursion too deep"), "{err}");
    }

    // ------------------------------------------------------------ step 4 builtins

    #[test]
    fn primitives_take_bobs_defaults() {
        // box(sx, sy=sx, sz=sy)
        let out = eval_src("m = box(2, 3)").unwrap();
        let (min, max) = out.parts[0].geometry.bounds().unwrap();
        assert!((max - min - Vec3::new(2.0, 3.0, 3.0)).length() < 1e-5, "{min:?}..{max:?}");
        // cyl(r, h) defaults to r=0.5, h=1.
        let out = eval_src("m = cyl()").unwrap();
        let (min, max) = out.parts[0].geometry.bounds().unwrap();
        assert!((max - min - Vec3::new(1.0, 1.0, 1.0)).length() < 1e-5, "{min:?}..{max:?}");
        // sphere(r) defaults to r=0.5.
        let out = eval_src("m = sphere()").unwrap();
        let (min, max) = out.parts[0].geometry.bounds().unwrap();
        assert!((max - min - Vec3::splat(1.0)).length() < 1e-5, "{min:?}..{max:?}");
    }

    #[test]
    fn keyword_aliases_map_to_bob_names() {
        let a = eval_src("m = box(width=1, depth=2, height=3)").unwrap();
        let b = eval_src("m = box(1, 2, 3)").unwrap();
        assert_eq!(a.parts[0].geometry.bounds(), b.parts[0].geometry.bounds());
        let a = eval_src("m = sphere(radius=0.5, segments=6)").unwrap();
        let b = eval_src("m = sphere(0.5, 6)").unwrap();
        assert_eq!(a.parts[0].geometry.triangle_count(), b.parts[0].geometry.triangle_count());
    }

    #[test]
    fn cylinder_axis_orients_and_z0_stacks() {
        let out = eval_src("m = cyl(0.5, 2, axis=x)").unwrap();
        let (min, max) = out.parts[0].geometry.bounds().unwrap();
        assert!((max.x - 1.0).abs() < 1e-5 && (min.x + 1.0).abs() < 1e-5, "{min:?}..{max:?}");
        assert!((max.z - 0.5).abs() < 1e-5, "{min:?}..{max:?}");
        // z0 is applied after the axis turn: the bottom sits at 0.
        let out = eval_src("m = cyl(0.5, 2, axis=x, z0=0)").unwrap();
        let (min, _) = out.parts[0].geometry.bounds().unwrap();
        assert!(min.z.abs() < 1e-5, "min {min:?}");
        // axis as a string works too.
        let out = eval_src("m = cyl(0.5, 2, axis=\"y\")").unwrap();
        let (_, max) = out.parts[0].geometry.bounds().unwrap();
        assert!((max.y - 1.0).abs() < 1e-5, "max {max:?}");
    }

    #[test]
    fn cone_torus_and_icosphere_build() {
        for source in ["m = cone(0.5, 0, 1)", "m = torus(1, 0.25)", "m = icosphere(0.5, 1)"] {
            let out = eval_src(source).unwrap();
            let s = out.parts[0].geometry.stats();
            assert!(s.watertight(), "{source}: {s:?}");
            assert_eq!(s.shells, 1, "{source}");
        }
        // cone's segs is positional 4th: a tip and a base ring make 2 fans.
        let out = eval_src("m = cone(0.5, 0, 1, 6)").unwrap();
        assert_eq!(out.parts[0].geometry.triangle_count(), 2 * 6);
        // torus's segs is positional 3rd and rings defaults to segs/2 (at least 12).
        let out = eval_src("m = torus(1, 0.25, 8)").unwrap();
        assert_eq!(out.parts[0].geometry.triangle_count(), 8 * 12 * 2);
    }

    #[test]
    fn at_places_primitives_and_operations() {
        // A primitive at= translates it.
        let out = eval_src("m = box(1, 1, 1, at=(5, 0, 0))").unwrap();
        let (min, _) = out.parts[0].geometry.bounds().unwrap();
        assert!((min.x - 4.5).abs() < 1e-5, "min {min:?}");
        // add(at=) unions one copy per point (the copies are disjoint here).
        let out = eval_src(
            "m = box(0.2, 0.2, 0.2) | add(box(0.2, 0.2, 0.2), at=[(1, 0, 0), (0, 1, 0)])",
        )
        .unwrap();
        assert_eq!(out.parts[0].geometry.stats().shells, 3);
        // cut(at=) subtracts a copy at each point.
        let out = eval_src(
            "m = box(3, 1, 1) | cut(box(0.5, 2, 2), at=[(-0.8, 0, 0), (0.8, 0, 0)])",
        )
        .unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert!((s.volume - 2.0).abs() < 1e-4, "volume {}", s.volume);
    }

    #[test]
    fn smooth_and_flat_shade_parts() {
        // flat() splits every triangle: 12 triangles x 3 corners.
        let out = eval_src("m = box(1, 1, 1) | flat()").unwrap();
        assert_eq!(out.parts[0].geometry.vertex_count(), 36);
        // smooth() keeps the vertices and only averages normals.
        let out = eval_src("m = box(1, 1, 1) | smooth()").unwrap();
        assert_eq!(out.parts[0].geometry.vertex_count(), 24);
        // Without a mesh they set the global default and make no part.
        let out = eval_src("smooth(20)\nm = box(1, 1, 1)").unwrap();
        assert_eq!(out.parts.len(), 1);
        let out = eval_src("flat()\nm = box(1, 1, 1)").unwrap();
        assert_eq!(out.parts[0].geometry.vertex_count(), 36);
    }

    #[test]
    fn math_functions_follow_bob() {
        assert_eq!(num("sqrt(9)"), 3.0);
        assert_eq!(num("abs(-2.5)"), 2.5);
        assert_eq!(num("min(3, 1, 2)"), 1.0);
        assert_eq!(num("max(3, 1, 2)"), 3.0);
        assert_eq!(num("max([1, 5, 2])"), 5.0);
        assert!((num("radians(180)") - std::f64::consts::PI).abs() < 1e-12);
        assert!((num("degrees(pi)") - 180.0).abs() < 1e-12);
        assert!((num("cos(0)") - 1.0).abs() < 1e-12);
        assert!((num("sin(pi / 2)") - 1.0).abs() < 1e-12);
        assert_eq!(num("pow(2, 10)"), 1024.0);
        assert_eq!(num("clamp(5, 0, 3)"), 3.0);
        assert_eq!(num("lerp(0, 10, 0.25)"), 2.5);
        assert_eq!(num("sum([1, 2, 3])"), 6.0);
        assert_eq!(num("len([1, 2, 3])"), 3.0);
        let err = eval_src("sqrt(-1)").unwrap_err();
        assert!(err.to_string().contains("sqrt of a negative number"), "{err}");
    }

    #[test]
    fn range_builds_bob_lists() {
        let values = |source: &str| match eval_src(source).unwrap().vars.get("v") {
            Some(Value::List(items)) => items
                .iter()
                .map(|item| match item {
                    Value::Num(n) => *n,
                    other => panic!("expected numbers, got {other:?}"),
                })
                .collect::<Vec<f64>>(),
            other => panic!("expected a list, got {other:?}"),
        };
        assert_eq!(values("v = range(3)"), vec![0.0, 1.0, 2.0]);
        assert_eq!(values("v = range(1, 6, 2)"), vec![1.0, 3.0, 5.0]);
        assert_eq!(values("v = range(3, 0, -1)"), vec![3.0, 2.0, 1.0]);
        let err = eval_src("v = range(1, 2, 0)").unwrap_err();
        assert!(err.to_string().contains("range step is zero"), "{err}");
    }

    #[test]
    fn rand_is_deterministic_and_seeded() {
        let a = num("rand(7)");
        assert_eq!(a, num("rand(7)"), "rand must be deterministic");
        assert!((0.0..1.0).contains(&a), "rand out of range: {a}");
        assert_ne!(a, num("rand(8)"));
        assert_ne!(num("rand(7)"), num("rand(7, seed=2)"));
        // Pinned from an independent SplitMix64 implementation of Bob's formula.
        assert!((num("rand(7)") - 0.09572391418766635).abs() < 1e-15);
        assert!((num("rand(7, seed=2)") - 0.7155223586832773).abs() < 1e-15);
        assert!((num("rand(0)") - 0.6524484863740322).abs() < 1e-15);
        for i in 0..32 {
            let value = num(&format!("rand({i})"));
            assert!((0.0..1.0).contains(&value), "rand({i}) = {value}");
        }
        let err = eval_src("rand(1.5)").unwrap_err();
        assert!(err.to_string().contains("whole numbers"), "{err}");
    }

    #[test]
    fn spline_and_resample_follow_bob() {
        let points = |source: &str| match eval_src(source).unwrap().vars.get("v") {
            Some(Value::List(items)) => items.clone(),
            other => panic!("expected a list, got {other:?}"),
        };
        let curve = points("v = spline([(0, 0, 0), (1, 1, 0), (2, 0, 0)], 4)");
        // 2 spans x 4 points, plus the final point.
        assert_eq!(curve.len(), 9);
        assert!(matches!(&curve[0], Value::Tuple(p) if matches!(&p[0], Value::Num(n) if *n == 0.0)));
        assert!(matches!(curve.last(), Some(Value::Tuple(p)) if matches!(&p[0], Value::Num(n) if *n == 2.0)));
        // A curve passes through the middle control point.
        assert!(
            curve.iter().any(|p| matches!(p, Value::Tuple(p)
                if matches!((&p[0], &p[1]), (Value::Num(x), Value::Num(y)) if (*x - 1.0).abs() < 1e-6 && (*y - 1.0).abs() < 1e-6))),
            "spline missed (1, 1): {curve:?}"
        );
        let line = points("v = resample([(0, 0, 0), (0, 0, 3)], 6)");
        assert_eq!(line.len(), 7);
        assert!(matches!(line.last(), Some(Value::Tuple(p)) if matches!(&p[2], Value::Num(z) if (*z - 3.0).abs() < 1e-6)));
    }

    #[test]
    fn join_concatenates_without_a_boolean() {
        let out = eval_src("m = join(box(1, 1, 1), box(1, 1, 1) | move(0.5, 0, 0))").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 2, "join must not boolean");
        // Lists of meshes are gathered too.
        let out = eval_src("m = join([box(1, 1, 1), box(1, 1, 1) | move(0, 2, 0)])").unwrap();
        assert_eq!(out.parts[0].geometry.stats().shells, 2);
    }

    #[test]
    fn material_presets_set_colour_metallic_roughness() {
        let out = eval_src("box(1, 1, 1) | mat(\"gold\")").unwrap();
        let material = &out.parts[0].material;
        assert_eq!(material.metallic, 1.0);
        assert!((material.roughness - 0.2).abs() < 1e-6);
        // Stored sRGB, so the renderer's linear value is Bob's gold constant.
        let linear = crate::render::sampling::srgb_to_linear(material.color);
        assert!((linear.x - 1.0).abs() < 1e-6, "{linear:?}");
        assert!((linear.y - 0.78).abs() < 1e-6, "{linear:?}");
        assert!((linear.z - 0.34).abs() < 1e-6, "{linear:?}");
        // A metal preset really is metallic, not just grey.
        let out = eval_src("box(1, 1, 1) | mat(\"steel\")").unwrap();
        assert_eq!(out.parts[0].material.metallic, 1.0);
        // A name that is no preset is kept as a plain name, then explicit args apply.
        let out = eval_src("box(1, 1, 1) | mat(\"leaves\", color=(0.5, 0.6, 0.3), roughness=0.8)").unwrap();
        let material = &out.parts[0].material;
        assert_eq!(material.metallic, 0.0);
        assert_eq!(material.color, [0.5, 0.6, 0.3]);
        assert!((material.roughness - 0.8).abs() < 1e-6);
    }

    #[test]
    fn presets_copy_bobs_extra_fields() {
        // Bob's preset (lang.rt) sets every extra field by field; a preset
        // that drops one shades differently from his.
        let preset = |name: &str| {
            eval_src(&format!("box(1, 1, 1) | mat(\"{name}\")")).unwrap().parts[0].material.clone()
        };
        let plastic = preset("plastic");
        assert!((plastic.roughness - 0.35).abs() < 1e-6);
        assert!((plastic.clearcoat - 0.3).abs() < 1e-6, "plastic clearcoat {}", plastic.clearcoat);
        for name in ["ceramic", "porcelain"] {
            let m = preset(name);
            assert!((m.roughness - 0.15).abs() < 1e-6, "{name}");
            assert!((m.clearcoat - 0.8).abs() < 1e-6, "{name} clearcoat {}", m.clearcoat);
        }
        assert!((preset("marble").clearcoat - 0.6).abs() < 1e-6);
        for name in ["fabric", "velvet", "cloth"] {
            let m = preset(name);
            assert!((m.roughness - 0.95).abs() < 1e-6, "{name}");
            assert!((m.sheen - 1.0).abs() < 1e-6, "{name} sheen {}", m.sheen);
        }
        let water = preset("water");
        assert_eq!(water.transmission, 1.0);
        assert!((water.depth - 1.0).abs() < 1e-6, "water depth {}", water.depth);
        // An explicit argument still overrides the preset.
        let out = eval_src("box(1, 1, 1) | mat(\"plastic\", clearcoat=0.9)").unwrap();
        assert!((out.parts[0].material.clearcoat - 0.9).abs() < 1e-6);
    }

    #[test]
    fn mat_carries_the_absorption_depth() {
        let out = eval_src("box(1, 1, 1) | mat(depth=0.5, transmission=1)").unwrap();
        assert!((out.parts[0].material.depth - 0.5).abs() < 1e-6);
        // A negative depth is no medium.
        let out = eval_src("box(1, 1, 1) | mat(depth=-2)").unwrap();
        assert_eq!(out.parts[0].material.depth, 0.0);
        let out = eval_src("box(1, 1, 1)").unwrap();
        assert_eq!(out.parts[0].material.depth, 0.0);
    }

    #[test]
    fn mat_carries_the_edge_tint() {
        let out = eval_src("box(1, 1, 1) | mat(edge=(1, 0.5, 0))").unwrap();
        assert_eq!(out.parts[0].material.edge, [1.0, 0.5, 0.0]);
        let out = eval_src("box(1, 1, 1) | mat(edge=\"#336699\")").unwrap();
        assert_eq!(out.parts[0].material.edge, [0.2, 0.4, 0.6]);
        // Default: none.
        let out = eval_src("box(1, 1, 1)").unwrap();
        assert_eq!(out.parts[0].material.edge, [0.0; 3]);
    }

    #[test]
    fn metal_presets_carry_bobs_edge_tint() {
        // Bob's preset edge colours are linear constants (Gulbrandsen's
        // measured complex IORs); bobeRS stores sRGB and the renderer
        // linearises, so decode and compare to Bob's numbers.
        for (name, linear) in [
            ("steel", [0.577, 0.54, 0.579]),
            ("chrome", [0.571, 0.556, 0.688]),
            ("aluminium", [0.97, 0.979, 0.988]),
            ("gold", [0.998, 0.981, 0.751]),
            ("brass", [0.988, 0.976, 0.843]),
            ("copper", [0.996, 0.957, 0.823]),
        ] {
            let out = eval_src(&format!("box(1, 1, 1) | mat(\"{name}\")")).unwrap();
            same_colour(bobe_linear(out.parts[0].material.edge), linear, name);
        }
        // A non-metal preset has no edge tint.
        let out = eval_src("box(1, 1, 1) | mat(\"plastic\")").unwrap();
        assert_eq!(out.parts[0].material.edge, [0.0; 3]);
    }

    /// Bob's colour pipeline (lang.rt `colour`/`lin`): a script gives sRGB and
    /// the material holds linear light.
    fn bob_linear(c: [f64; 3]) -> [f64; 3] {
        let f = |x: f64| if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) };
        [f(c[0]), f(c[1]), f(c[2])]
    }

    /// What the renderer and the GLB exporter see for a bobeRS material.
    fn bobe_linear(c: [f32; 3]) -> [f64; 3] {
        let v = crate::render::sampling::srgb_to_linear(c);
        [v.x.into(), v.y.into(), v.z.into()]
    }

    fn same_colour(got: [f64; 3], want: [f64; 3], what: &str) {
        for k in 0..3 {
            assert!(
                (got[k] - want[k]).abs() < 1e-5,
                "{what}: channel {k} {got:?} != {want:?}"
            );
        }
    }

    #[test]
    fn every_colour_path_lands_on_bobs_linear_value() {
        // The same colour as a tuple, a hex string and a color= keyword.
        for script in [
            "box(1, 1, 1) | mat(color=(0.2, 0.4, 0.6))",
            "box(1, 1, 1) | mat(color=\"#336699\")",
            "box(1, 1, 1) | mat(\"#336699\")",
        ] {
            let out = eval_src(script).unwrap();
            same_colour(
                bobe_linear(out.parts[0].material.color),
                bob_linear([0.2, 0.4, 0.6]),
                script,
            );
        }
        // Bob's preset constants, from lang.rt's `preset`, are linear light.
        for (name, linear) in [
            ("steel", [0.75, 0.76, 0.78]),
            ("aluminium", [0.91, 0.92, 0.92]),
            ("gold", [1.0, 0.78, 0.34]),
            ("brass", [0.89, 0.72, 0.42]),
            ("copper", [0.95, 0.64, 0.54]),
            ("glass", [0.98, 0.99, 1.0]),
            ("water", [0.45, 0.8, 0.85]),
            ("rubber", [0.05, 0.05, 0.05]),
            ("ceramic", [0.92, 0.91, 0.88]),
            ("wood", [0.62, 0.43, 0.25]),
            ("walnut", [0.33, 0.2, 0.12]),
            ("marble", [0.93, 0.92, 0.9]),
            ("concrete", [0.55, 0.54, 0.52]),
            // No colour of their own: Bob's linear default.
            ("plastic", [0.8, 0.8, 0.8]),
            ("fabric", [0.8, 0.8, 0.8]),
        ] {
            let out = eval_src(&format!("box(1, 1, 1) | mat(\"{name}\")")).unwrap();
            same_colour(bobe_linear(out.parts[0].material.color), linear, name);
        }
        // The default material is Bob's 0.8 linear too.
        let out = eval_src("box(1, 1, 1)").unwrap();
        same_colour(bobe_linear(out.parts[0].material.color), [0.8, 0.8, 0.8], "default");
        // A preset then an explicit colour: the explicit one wins, in sRGB.
        let out = eval_src("box(1, 1, 1) | mat(\"gold\", color=(0.2, 0.4, 0.6))").unwrap();
        same_colour(
            bobe_linear(out.parts[0].material.color),
            bob_linear([0.2, 0.4, 0.6]),
            "override",
        );
    }

    #[test]
    fn materials_keep_bobs_name() {
        let out = eval_src("box(1, 1, 1) | mat(\"gold\")").unwrap();
        assert_eq!(out.parts[0].material.name, "gold");
        // The default material is Bob's "default".
        let out = eval_src("box(1, 1, 1)").unwrap();
        assert_eq!(out.parts[0].material.name, "default");
        // A hex name is kept as the name, as Bob keeps it.
        let out = eval_src("box(1, 1, 1) | mat(\"#336699\")").unwrap();
        assert_eq!(out.parts[0].material.name, "#336699");
        // Later settings keep the name: only a name argument changes it.
        let out = eval_src("box(1, 1, 1) | mat(\"gold\", color=(1, 0, 0))").unwrap();
        assert_eq!(out.parts[0].material.name, "gold");
        assert_eq!(out.parts[0].material.color, [1.0, 0.0, 0.0]);
    }

    #[test]
    fn warnings_collect_what_bob_warns_about() {
        // An unknown name with nothing else: it looks plain.
        let out = eval_src("box(1, 1, 1) | mat(\"leaves\")").unwrap();
        assert_eq!(out.warnings.len(), 1, "{:?}", out.warnings);
        assert!(out.warnings[0].starts_with("line 1: "), "{:?}", out.warnings);
        assert!(out.warnings[0].contains("no preset"), "{:?}", out.warnings);
        // A keyword argument gives it something: no warning.
        let out = eval_src("box(1, 1, 1) | mat(\"leaves\", roughness=0.4)").unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        // faces= is Sculta's per-face paint; Bob has one material a part.
        let out = eval_src("box(1, 1, 1) | mat(faces=[1], color=(1, 0, 0))").unwrap();
        assert!(out.warnings.iter().any(|w| w.contains("faces=")), "{:?}", out.warnings);
        // A tool's named material is dropped by a union.
        let out = eval_src("a = box(1, 1, 1)\nb = box(1, 1, 1) | mat(\"gold\")\na | add(b)").unwrap();
        assert!(
            out.warnings.iter().any(|w| w.contains("mat \"gold\" lost")),
            "{:?}",
            out.warnings
        );
        // A cut whose tool misses the part entirely.
        let out = eval_src("box(1, 1, 1) | cut(box(0.5, 0.5, 0.5) | move(5, 0, 0))").unwrap();
        assert!(
            out.warnings.iter().any(|w| w.contains("cut misses")),
            "{:?}",
            out.warnings
        );
        // A part a cut or intersect left empty.
        let out =
            eval_src("box(1, 1, 1) | intersect(box(1, 1, 1) | move(5, 0, 0))").unwrap();
        assert!(out.warnings.iter().any(|w| w.contains("is empty")), "{:?}", out.warnings);
        // Two parts that come close without touching.
        let out = eval_src("a = box(1, 1, 1)\nb = box(1, 1, 1) | move(1.01, 1.01, 0)").unwrap();
        assert!(
            out.warnings.iter().any(|w| w.contains("almost touch")),
            "{:?}",
            out.warnings
        );
        // Parts that really touch or overlap do not warn.
        let out = eval_src("a = box(1, 1, 1)\nb = box(1, 1, 1) | move(1, 0, 0)").unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
    }

    #[test]
    fn print_and_clearance_fill_the_log() {
        let out = eval_src(
            "print(\"hello\", 1 + 1)\nd = clearance(box(1, 1, 1), box(1, 1, 1) | move(2, 0, 0))",
        )
        .unwrap();
        assert_eq!(
            out.log,
            vec!["hello 2 ".to_string(), "clearance: 1.0000".to_string()]
        );
        match out.vars.get("d") {
            Some(Value::Num(d)) => assert_eq!(*d, 1.0),
            other => panic!("clearance returned {other:?}"),
        }
    }

    #[test]
    fn the_emitter_presets_glow_in_their_colour_and_plank_is_snow() {
        // Bob: the emitter presets set emissive = color and strength 5.
        let out = eval_src("box(1, 1, 1) | mat(\"neon\")").unwrap();
        let material = &out.parts[0].material;
        assert_eq!(material.emission, 5.0);
        assert_eq!(material.emissive, material.color);
        // Bob's plank= is the wood boards' width - the same field as snow=.
        let out = eval_src("box(1, 1, 1) | mat(\"wood\", plank=0.25)").unwrap();
        assert!((out.parts[0].material.snow - 0.25).abs() < 1e-6);
    }

    #[test]
    fn mat_carries_the_dielectric_fields() {
        let out = eval_src(
            "box(1, 1, 1) | mat(color=(0.5, 0.6, 0.9), transmission=1, ior=1.33, clearcoat=0.4, sheen=0.2)",
        )
        .unwrap();
        let material = &out.parts[0].material;
        assert_eq!(material.transmission, 1.0);
        assert!((material.ior - 1.33).abs() < 1e-5);
        assert!((material.clearcoat - 0.4).abs() < 1e-5);
        assert!((material.sheen - 0.2).abs() < 1e-5);
        // Defaults: opaque, glass-like ior, no coat or sheen.
        let out = eval_src("box(1, 1, 1) | mat(color=(1, 0, 0))").unwrap();
        let material = &out.parts[0].material;
        assert_eq!(material.transmission, 0.0);
        assert_eq!(material.ior, 1.5);
        assert_eq!(material.clearcoat, 0.0);
        assert_eq!(material.sheen, 0.0);
        // The glass preset is actually transmissive now.
        let out = eval_src("box(1, 1, 1) | mat(\"glass\")").unwrap();
        assert_eq!(out.parts[0].material.transmission, 1.0);
        assert_eq!(out.parts[0].material.ior, 1.5);
        // Out-of-range values are clamped, not kept.
        let out = eval_src("box(1, 1, 1) | mat(transmission=2, ior=0.5)").unwrap();
        assert_eq!(out.parts[0].material.transmission, 1.0);
        assert_eq!(out.parts[0].material.ior, 1.0);
    }

    #[test]
    fn shader_fields_are_carried_and_settable() {
        let out =
            eval_src("box(1, 1, 1) | mat(shader=\"checker\", color2=(1, 0, 0), scale=2, bump=0.5)")
                .unwrap();
        let material = &out.parts[0].material;
        assert_eq!(material.shader, "checker");
        assert_eq!(material.color2, [1.0, 0.0, 0.0]);
        assert_eq!(material.shader_scale, 2.0);
        assert_eq!(material.bump, 0.5);
        // The shader op sets the same fields on a part.
        let out =
            eval_src("box(1, 1, 1) | shader(\"marble\", color2=(0, 1, 0), scale=3, bump=1)")
                .unwrap();
        let material = &out.parts[0].material;
        assert_eq!(material.shader, "marble");
        assert_eq!(material.color2, [0.0, 1.0, 0.0]);
        assert_eq!(material.shader_scale, 3.0);
        assert_eq!(material.bump, 1.0);
        // A photo replaces the pattern and whitens an uncoloured material.
        let out = eval_src("box(1, 1, 1) | shader(\"wood\") | mat(texture=\"a.png\")").unwrap();
        let material = &out.parts[0].material;
        assert_eq!(material.shader, "");
        assert_eq!(material.color, [1.0, 1.0, 1.0]);
        // An explicit colour survives the map.
        let out =
            eval_src("box(1, 1, 1) | mat(texture=\"a.png\", color=(0, 0, 1))").unwrap();
        assert_eq!(out.parts[0].material.color, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn mat_shader_alpine_or_windows_loads_its_preset() {
        // Bob (lang.rt `apply_material`): a shader= naming the alpine or windows
        // pattern applies that preset first, so its colours, scale, bump and
        // glow are set, and explicit arguments still override them.
        let preset = |name: &str| {
            eval_src(&format!("box(1, 1, 1) | mat(\"{name}\")")).unwrap().parts[0].material.clone()
        };
        for name in ["alpine", "windows"] {
            let out = eval_src(&format!("box(1, 1, 1) | mat(shader=\"{name}\")")).unwrap();
            let mut expected = preset(name);
            expected.name = "default".to_string();
            assert_eq!(out.parts[0].material, expected, "mat(shader=\"{name}\")");
        }
        // An explicit colour wins over the preset's (Bob applies the preset
        // before color=).
        let out =
            eval_src("box(1, 1, 1) | mat(shader=\"alpine\", color=(1, 0, 0))").unwrap();
        assert_eq!(out.parts[0].material.color, [1.0, 0.0, 0.0]);
        // Any other shader name leaves the material settings alone.
        let out = eval_src("box(1, 1, 1) | mat(shader=\"checker\")").unwrap();
        let material = &out.parts[0].material;
        assert_eq!(material.shader, "checker");
        assert_eq!(material.roughness, 0.5);
        assert_eq!(material.emission, 0.0);
    }

    #[test]
    fn mat_carries_the_surface_finish() {
        let out = eval_src("box(1, 1, 1) | mat(wear=0.4, rough_var=0.7, dirt=0.2)").unwrap();
        let material = &out.parts[0].material;
        assert!((material.wear - 0.4).abs() < 1e-6);
        assert!((material.rough_var - 0.7).abs() < 1e-6);
        assert!((material.dirt - 0.2).abs() < 1e-6);
        // Defaults: no finish, and out-of-range values are clamped.
        let out = eval_src("box(1, 1, 1) | mat(color=(1, 0, 0))").unwrap();
        assert_eq!(out.parts[0].material.wear, 0.0);
        assert_eq!(out.parts[0].material.rough_var, 0.0);
        assert_eq!(out.parts[0].material.dirt, 0.0);
        let out = eval_src("box(1, 1, 1) | mat(wear=2, rough_var=-1, dirt=3)").unwrap();
        assert_eq!(out.parts[0].material.wear, 1.0);
        assert_eq!(out.parts[0].material.rough_var, 0.0);
        assert_eq!(out.parts[0].material.dirt, 1.0);
    }

    #[test]
    fn mat_carries_the_brushed_finish() {
        let out = eval_src("box(1, 1, 1) | mat(aniso=0.7, brush=spun)").unwrap();
        let material = &out.parts[0].material;
        assert!((material.aniso - 0.7).abs() < 1e-6);
        assert_eq!(material.brush, 1);
        let out = eval_src("box(1, 1, 1) | mat(brush=\"sunburst\")").unwrap();
        assert_eq!(out.parts[0].material.brush, 2);
        // Any other word is the default frame, as in Bob.
        let out = eval_src("box(1, 1, 1) | mat(brush=\"diagonal\")").unwrap();
        assert_eq!(out.parts[0].material.brush, 0);
        // Bob's brushed-steel preset is anisotropic.
        let out = eval_src("box(1, 1, 1) | mat(\"brushed steel\")").unwrap();
        assert!(out.parts[0].material.aniso > 0.0);
    }

    #[test]
    fn mat_carries_the_subsurface_fields() {
        let out = eval_src(
            "box(1, 1, 1) | mat(subsurface=0.5, sss_radius=0.01, sss_color=(1, 0.5, 0))",
        )
        .unwrap();
        let material = &out.parts[0].material;
        assert!((material.subsurface - 0.5).abs() < 1e-6);
        assert_eq!(material.sss_radius, [0.01, 0.01, 0.01]);
        assert_eq!(material.sss_color, [1.0, 0.5, 0.0]);
        let out = eval_src("box(1, 1, 1) | mat(sss_radius=(0.002, 0.001, 0.0005))").unwrap();
        assert_eq!(out.parts[0].material.sss_radius, [0.002, 0.001, 0.0005]);
        // The porcelain and marble presets scatter light, as Bob's do.
        let out = eval_src("box(1, 1, 1) | mat(\"ceramic\")").unwrap();
        assert_eq!(out.parts[0].material.subsurface, 1.0);
        let out = eval_src("box(1, 1, 1) | mat(\"marble\")").unwrap();
        assert!(out.parts[0].material.subsurface > 0.0);
        assert!(out.parts[0].material.subsurface < 1.0);
        // Default: none.
        let out = eval_src("box(1, 1, 1)").unwrap();
        assert_eq!(out.parts[0].material.subsurface, 0.0);
    }

    #[test]
    fn mat_carries_rough_and_bump_maps() {
        let out = eval_src(
            "box(1, 1, 1) | mat(texture=\"a.png\", rough_tex=\"b.png\", bump_tex=\"c.png\", bump=2, tscale=3)",
        )
        .unwrap();
        let material = &out.parts[0].material;
        assert_eq!(material.texture.as_deref(), Some("a.png"));
        assert_eq!(material.rough_texture.as_deref(), Some("b.png"));
        assert_eq!(material.bump_texture.as_deref(), Some("c.png"));
        assert_eq!(material.bump, 2.0);
        assert_eq!(material.tscale, 3.0);
        // Clearing one leaves the others.
        let out = eval_src(
            "box(1, 1, 1) | mat(rough_tex=\"b.png\", bump_tex=\"c.png\") | mat(bump_tex=0)",
        )
        .unwrap();
        assert_eq!(out.parts[0].material.rough_texture.as_deref(), Some("b.png"));
        assert_eq!(out.parts[0].material.bump_texture, None);
        // A non-string is an error that names the field.
        let err = eval_src("box(1, 1, 1) | mat(rough_tex=(1, 2))").unwrap_err();
        assert!(err.to_string().contains("rough_tex="), "{err}");
    }

    #[test]
    fn mat_carries_the_colour_map() {
        let out = eval_src("box(1, 1, 1) | mat(texture=\"brick.png\", tscale=2)").unwrap();
        let material = &out.parts[0].material;
        assert_eq!(material.texture.as_deref(), Some("brick.png"));
        assert_eq!(material.tscale, 2.0);
        // A bare material has no map, and mat(0) clears one.
        let out = eval_src("box(1, 1, 1) | mat(color=(1, 0, 0))").unwrap();
        assert_eq!(out.parts[0].material.texture, None);
        let out = eval_src("box(1, 1, 1) | mat(texture=\"a.png\") | mat(texture=0)").unwrap();
        assert_eq!(out.parts[0].material.texture, None);
        // A non-string is an error that names the field.
        let err = eval_src("box(1, 1, 1) | mat(texture=(1, 2))").unwrap_err();
        assert!(err.to_string().contains("texture="), "{err}");
    }

    #[test]
    fn selector_words_resolve_as_words() {
        let out = eval_src("m = cyl(0.5, 1, axis=x)").unwrap();
        assert!(out.parts[0].geometry.stats().watertight());
        // A word outside the selector list is still an undefined variable.
        let err = eval_src("m = cyl(0.5, 1, axis=q)").unwrap_err();
        assert!(err.to_string().contains("undefined variable `q`"), "{err}");
    }

    #[test]
    fn a_spot_light_keeps_its_cone() {
        let out = eval_src(
            "light(\"spot\", at=(0, 0, 3), look=(0, 0, 0), angle=30, blend=0.2, power=10)",
        )
        .unwrap();
        let light = &out.scene.lights[0];
        assert_eq!(light.kind, render::LightKind::Spot);
        assert_eq!(light.angle, 30.0);
        assert_eq!(light.blend, 0.2);
        // It points from the light at what it looks at.
        assert!((light.dir - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-5, "{:?}", light.dir);
        // The defaults are Bob's 45 degree cone with a 15% blend.
        let out = eval_src("light(\"spot\", at=(0, 0, 3), look=(0, 0, 0))").unwrap();
        assert_eq!(out.scene.lights[0].angle, 45.0);
        assert_eq!(out.scene.lights[0].blend, 0.15);
    }

    #[test]
    fn mat_and_render_carry_the_rounding_radius() {
        let out = eval_src("box(1, 1, 1) | mat(round=0.05)").unwrap();
        assert_eq!(out.parts[0].material.round, 0.05);
        let out = eval_src("render(round=0.1)").unwrap();
        assert_eq!(out.scene.settings.round, 0.1);
        // Negative values are clamped away.
        let out = eval_src("box(1, 1, 1) | mat(round=-1)").unwrap();
        assert_eq!(out.parts[0].material.round, 0.0);
    }

    #[test]
    fn render_view_and_studio_options_are_kept() {
        let out = eval_src("render(view=front, studio=true)").unwrap();
        assert_eq!(out.scene.settings.view, 1);
        assert!(out.scene.settings.studio);
        let out = eval_src("render(view=top)").unwrap();
        assert_eq!(out.scene.settings.view, 5);
        let out = eval_src("render(view=iso)").unwrap();
        assert_eq!(out.scene.settings.view, 0);
        // The default is the iso view and no forced rig.
        let out = eval_src("render(spp=1)").unwrap();
        assert_eq!(out.scene.settings.view, 0);
        assert!(!out.scene.settings.studio);
        // An unknown view is a word like any other: undefined.
        let err = eval_src("render(view=sideways)").unwrap_err();
        assert!(err.to_string().contains("sideways"), "{err}");
    }

    #[test]
    fn physical_sky_sets_the_haze_and_turns_the_sun_on() {
        let out = eval_src("world(physical=4)").unwrap();
        assert_eq!(out.scene.world.physical, 4.0);
        // As in Bob: a physical sky with no sun strength gets sun 3.
        assert_eq!(out.scene.world.sun_strength, 3.0);
        // An explicit sun strength wins, even zero.
        let out = eval_src("world(physical=4, sun_strength=1)").unwrap();
        assert_eq!(out.scene.world.sun_strength, 1.0);
        let out = eval_src("world(physical=4, sun_strength=0)").unwrap();
        assert_eq!(out.scene.world.sun_strength, 0.0);
        // Without physical= (or 0) nothing changes.
        let out = eval_src("world(strength=2)").unwrap();
        assert_eq!(out.scene.world.physical, 0.0);
        assert_eq!(out.scene.world.sun_strength, 0.0);
    }

    #[test]
    fn scene_commands_configure_the_renderer() {
        let source = "light(\"point\", at=(1, 2, 3), power=10)\nsun((0, 0, -1), strength=2)\ncamera((1, 2, 3), (0, 0, 0))\nworld(physical=2)\nrender(size=(64, 64), spp=1)\np = box(1, 1, 1)\ngroup(\"a/b\", [\"p\"], pivot=(0, 0, 0))\nm = box(1, 1, 1)";
        let out = eval_src(source).unwrap();
        assert_eq!(out.parts.len(), 2);
        let scene = &out.scene;
        assert!(scene.camera.set);
        assert_eq!(scene.camera.eye, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(scene.camera.look, Vec3::ZERO);
        assert_eq!(scene.lights.len(), 2, "the point light and the sun");
        assert_eq!(scene.lights[0].kind, render::LightKind::Point);
        assert_eq!(scene.lights[0].at, Vec3::new(1.0, 2.0, 3.0));
        assert!((scene.lights[0].power - 10.0).abs() < 1e-5);
        assert_eq!(scene.lights[1].kind, render::LightKind::Sun);
        assert_eq!(scene.lights[1].dir, Vec3::Z);
        assert!((scene.lights[1].power - 2.0).abs() < 1e-5);
        assert_eq!((scene.settings.width, scene.settings.height), (64, 64));
        assert_eq!(scene.settings.spp, 1);
    }

    #[test]
    fn world_carries_fog_and_glow() {
        let out = eval_src(
            "world(fog=0.1, fog_color=(1, 0.5, 0.25), fog_height=2, glow=(0, 1, 0), glow_height=0.3)",
        )
        .unwrap();
        let world = &out.scene.world;
        assert_eq!(world.fog, 0.1);
        assert_eq!(world.fog_color, [1.0, 0.5, 0.25]);
        assert_eq!(world.fog_height, 2.0);
        assert_eq!(world.glow, [0.0, 1.0, 0.0]);
        assert_eq!(world.glow_height, 0.3);
        // Defaults: no fog, no glow, Bob's glow falloff.
        let out = eval_src("world(strength=1)").unwrap();
        assert_eq!(out.scene.world.fog, 0.0);
        assert_eq!(out.scene.world.glow, [0.0, 0.0, 0.0]);
        assert_eq!(out.scene.world.glow_height, 0.12);
    }

    #[test]
    fn scene_commands_take_bobs_shapes() {
        let out = eval_src(
            "light(\"area\", at=[(1, 2, 3), (-1, 0, 2)], look=(0, 0, 1), power=50, size=(2, 1), color=\"#ffaa00\")\n\
             world(sun=(0, -1, 0.5), sky=(0.1, 0.2, 0.3), ground=\"#334455\", hdri=\"sky.hdr\")\n\
             render(size=120, spp=4, bounces=2, clamp=0, tonemap=\"none\", ground=false, bloom=0.4, lens=0.2)",
        )
        .unwrap();
        let scene = &out.scene;
        assert_eq!(scene.lights.len(), 2, "at=[...] is one light per point");
        assert_eq!(scene.lights[0].kind, render::LightKind::Area);
        assert_eq!(scene.lights[0].size, (2.0, 1.0));
        assert_eq!(scene.lights[0].color, [1.0, 170.0 / 255.0, 0.0]);
        // sun= points toward the sun and switches the world sun on.
        assert!(scene.world.sun_dir.z > 0.0);
        assert_eq!(scene.world.sun_strength, 3.0);
        // sky= is an extension: a colour sets every gradient band.
        assert_eq!(scene.world.top, [0.1, 0.2, 0.3]);
        assert_eq!(scene.world.horizon, [0.1, 0.2, 0.3]);
        assert_eq!(scene.world.hdri.as_deref(), Some("sky.hdr"));
        assert!(scene.ground.enabled);
        assert_eq!(scene.ground.color, [0x33 as f32 / 255.0, 0x44 as f32 / 255.0, 0x55 as f32 / 255.0]);
        // render(size=120) is square; ground=false turns the plane off.
        assert_eq!((scene.settings.width, scene.settings.height), (120, 120));
        assert_eq!(scene.settings.spp, 4);
        assert_eq!(scene.settings.bounces, 2);
        assert_eq!(scene.settings.clamp, 0.0);
        assert_eq!(scene.settings.tonemap, render::Tonemap::None);
        assert!(!scene.settings.ground);
        assert_eq!(scene.settings.bloom, 0.4);
        assert_eq!(scene.settings.lens, 0.2);
    }

    #[test]
    fn inst_places_copies_as_named_parts() {
        let source = "_leaf = box(1, 1, 1)\nn = inst(_leaf, at=[(0, 0, 0), (2, 0, 0)], name=\"leaf\", rot=(0, 0, 90), scale=0.5)";
        let out = eval_src(source).unwrap();
        assert!(matches!(out.vars.get("n"), Some(Value::Num(n)) if *n == 2.0));
        let names: Vec<&str> = out.parts.iter().filter_map(|p| p.name.as_deref()).collect();
        assert!(names.contains(&"leaf_0") && names.contains(&"leaf_1"), "{names:?}");
        let leaf_0 = out.parts.iter().find(|p| p.name.as_deref() == Some("leaf_0")).unwrap();
        let (min, max) = leaf_0.geometry.bounds().unwrap();
        assert!((max - min - Vec3::splat(0.5)).length() < 1e-5, "{min:?}..{max:?}");
    }

    #[test]
    fn tube_sweeps_a_path() {
        let out = eval_src("m = tube([(0, 0, 0), (0, 0, 1), (1, 0, 1)], [0.1, 0.05], segs=8)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
    }

    #[test]
    fn bevel_chamfers_and_rounds_selected_edges() {
        let out = eval_src("m = box(1, 1, 1, z0=0) | bevel(top_rim, 0.1)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.genus, Some(0));
        assert!((s.bbox_min.z - 0.0).abs() < 1e-6);

        let out = eval_src("m = box(1, 1, 1) | bevel(all, 0.1, segs=2)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert!(s.volume < 1.0, "volume {}", s.volume);

        // fillet is the same cut with a rounded default.
        let out = eval_src("m = box(1, 1, 1) | fillet(all, 0.1)").unwrap();
        assert!(out.parts[0].geometry.stats().watertight());

        // A selector with no sharp edge leaves the mesh alone.
        let out = eval_src("m = sphere(0.5) | bevel(all, 0.1)").unwrap();
        assert!(out.parts[0].geometry.stats().watertight());

        // Non-convex solids take Bob's general path instead of being refused.
        let out = eval_src("m = torus(1, 0.25, segs=8, rings=4) | bevel(all, 0.05)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.genus, Some(1));

        // An open mesh is still refused, with a reason.
        let err = eval_src("m = revolve([(0.5, 0), (1, 0), (1, 1)], 16) | bevel(all, 0.05)")
            .unwrap_err();
        assert!(err.to_string().contains("watertight"), "{err}");
    }

    #[test]
    fn deform_and_offset_run_through_the_language() {
        // bend: a tall box curves out sideways.
        let out = eval_src("m = box(0.2, 0.2, 2) | deform(bend, z, 90)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert!(s.bbox_max.x > 0.4, "{s:?}");

        // taper with a factor keeps the solid closed.
        let out = eval_src("m = box(1, 1, 2, z0=0) | deform(taper, z, factor=-0.5)").unwrap();
        assert!(out.parts[0].geometry.stats().watertight());

        // lattice from 8 corners in (x, y, z) bit order.
        let out = eval_src(
            "m = box(1, 1, 1) | deform(lattice, corners=[(0,0,0),(1,0,0),(0,1,0),(1,1,0),(0,0,1),(1,0,1),(0,1,1),(1,1,2)])",
        )
        .unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert!(s.bbox_max.z > 1.5, "{s:?}");

        // curve along a 3D path.
        let out = eval_src(
            "m = box(0.2, 0.2, 1, z0=0) | deform(curve, [(0, 0, 0), (0, 0, 1), (1, 0, 1)], z)",
        )
        .unwrap();
        assert!(out.parts[0].geometry.stats().watertight());

        // errors
        let err = eval_src("m = box(1, 1, 1) | deform(\"wobble\")").unwrap_err();
        assert!(err.to_string().contains("bend, twist, taper, lattice or curve"), "{err}");
        let err = eval_src("m = box(1, 1, 1) | deform(lattice)").unwrap_err();
        assert!(err.to_string().contains("8 points"), "{err}");

        // offset grows for positive t and shrinks for negative.
        let out = eval_src("m = box(1, 1, 1) | offset(0.1)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert!((s.volume - 1.728).abs() < 1e-3, "volume {}", s.volume);
        let out = eval_src("m = box(1, 1, 1) | offset(-0.1)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!((s.volume - 0.512).abs() < 1e-3, "volume {}", s.volume);
    }


    #[test]
    fn modelling_primitives_run_through_the_language() {
        let out = eval_src(
            "m = sweep([(-0.1,-0.1),(0.1,-0.1),(0.1,0.1),(-0.1,0.1)], [(0,0,0),(0,0,1),(1,0,1)])",
        )
        .unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert!((s.volume - 0.08).abs() < 1e-3, "volume {}", s.volume);

        let out = eval_src(
            "m = loft([(0, [(0,0),(1,0),(1,1),(0,1)]), (1, [(0,0),(0.5,0),(0.5,0.5),(0,0.5)])], segs=16)",
        )
        .unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert!((s.volume - 0.5833).abs() < 1e-3, "volume {}", s.volume);

        // Ring sections, with a tip.
        let out = eval_src("m = loft([[(0,0,0),(1,0,0),(0,1,0)], [(0.3,0.3,1)]])").unwrap();
        assert!(out.parts[0].geometry.stats().watertight());

        let out = eval_src("m = sheet([[(0,0,0),(1,0,0)],[(0,1,0),(1,1,0)]], t=0.1)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert!((s.volume - 0.1).abs() < 1e-3, "volume {}", s.volume);

        let out = eval_src("m = text3d(\"AB\", size=1, depth=0.2)").unwrap();
        assert!(out.parts[0].geometry.stats().watertight());

        let out = eval_src("m = gear(12, module=0.1, h=0.2, bore=0.2)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.genus, Some(1));

        let out = eval_src("m = thread(0.3, turns=3)").unwrap();
        assert!(out.parts[0].geometry.stats().watertight());

        // errors
        let err = eval_src("m = text3d(\"!\", size=1)").unwrap_err();
        assert!(err.to_string().contains("A-Z"), "{err}");
        let err = eval_src("m = gear(2)").unwrap_err();
        assert!(err.to_string().contains("4 to 200"), "{err}");
    }


    #[test]
    fn time_names_are_a_still_frame() {
        let out = eval_src("a = t\nb = frame\nc = frames\nd = fps").unwrap();
        for (name, expected) in [("a", 0.0), ("b", 0.0), ("c", 1.0), ("d", 30.0)] {
            match out.vars.get(name) {
                Some(Value::Num(n)) => assert_eq!(*n, expected, "{name}"),
                other => panic!("{name}: {other:?}"),
            }
        }
        // A script's own variable of the same name wins.
        let out = eval_src("t = 5\nv = t").unwrap();
        assert!(matches!(out.vars.get("v"), Some(Value::Num(n)) if *n == 5.0));
    }

    #[test]
    fn units_is_recorded_and_del_drops_a_part_and_its_name() {
        let source = "units(\"mm\")\na = box(1, 1, 1)\nb = box(2, 2, 2)\ndel(\"a\")";
        let out = eval_src(source).unwrap();
        assert_eq!(out.units, "mm");
        assert_eq!(out.parts.len(), 1);
        assert_eq!(out.parts[0].name.as_deref(), Some("b"));
        assert!(out.vars.get("a").is_none());
        assert!(out.vars.get("b").is_some());
        // The geometry is not rescaled: the unit is a scene name, as in Bob.
        let (min, max) = out.parts[0].geometry.bounds().unwrap();
        assert!((max - min - Vec3::splat(2.0)).length() < 1e-5);

        let err = eval_src("units(\"furlong\")").unwrap_err();
        assert!(err.to_string().contains("unknown unit"), "{err}");
    }

    // ------------------------------------------------------- step 6: mesh ops

    #[test]
    fn sculta_aliases_and_the_new_primitives() {
        // Shape aliases: cube, uvsphere, lathe.
        let a = eval_src("m = cube(2, 3, 4)").unwrap();
        let b = eval_src("m = box(2, 3, 4)").unwrap();
        assert_eq!(a.parts[0].geometry.bounds(), b.parts[0].geometry.bounds());
        let a = eval_src("m = uvsphere(0.5, segs=8)").unwrap();
        let b = eval_src("m = sphere(0.5, segs=8)").unwrap();
        assert_eq!(a.parts[0].geometry.triangle_count(), b.parts[0].geometry.triangle_count());
        let out = eval_src("m = lathe([(0,0),(0.5,0),(0.5,1),(0,1)])").unwrap();
        assert!(out.parts[0].geometry.stats().watertight());

        // ngon is polygon, tube_cyl is pipe.
        let out = eval_src("m = ngon(6, 0.5, 1)").unwrap();
        assert!(out.parts[0].geometry.stats().watertight());
        let out = eval_src("m = tube_cyl(0.5, 0.4, 1)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight() && s.genus == Some(1), "{s:?}");

        // prism/extrude2d and plane.
        let out = eval_src("m = prism([(0,0),(1,0),(1,1),(0,1)], 0, 1)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert!((s.volume - 1.0).abs() < 1e-4, "volume {}", s.volume);
        let out = eval_src("m = plane(2, 3)").unwrap();
        assert!(out.parts[0].geometry.stats().watertight());
        // extrude2d holes= cuts each hole outline through the prism.
        let out = eval_src(
            "m = prism([(0,0),(2,0),(2,2),(0,2)], 0, 1, holes=[[(0.5,0.5),(1.5,0.5),(1.5,1.5),(0.5,1.5)]])",
        )
        .unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.genus, Some(1), "{s:?}");
        assert!((s.volume - 3.0).abs() < 1e-3, "volume {}", s.volume);
        let err = eval_src("m = prism([(0,0),(1,0),(1,1)], holes=[[(0.2,0.2)]])").unwrap_err();
        assert!(err.to_string().contains("hole"), "{err}");

        // Operation aliases: chamfer, translate, rotate, material, subtract, instance.
        let out = eval_src("m = box(1, 1, 1) | chamfer(all, 0.05)").unwrap();
        assert!(out.parts[0].geometry.stats().watertight());
        let out = eval_src(
            "m = box(1, 1, 1) | translate(1, 0, 0) | rotate(0, 0, 90) | material(\"gold\")",
        )
        .unwrap();
        assert_eq!(out.parts[0].material.metallic, 1.0);
        let out = eval_src("a = box(1,1,1)\nb = box(0.5,0.5,0.5) | move(1, 0, 0)\nm = a | subtract(b)")
            .unwrap();
        assert!(out.parts.last().unwrap().geometry.stats().watertight());
        let out = eval_src("_p = box(1,1,1)\ninstance(_p, at=[(0,0,0), (2,0,0)])").unwrap();
        assert!(out.parts.iter().any(|p| p.name.as_deref() == Some("inst_1")));

        // Keyword aliases: radius=/segments= and count=.
        let a = eval_src("m = sphere(radius=0.5, segments=8)").unwrap();
        let b = eval_src("m = sphere(0.5, 8)").unwrap();
        assert_eq!(a.parts[0].geometry.triangle_count(), b.parts[0].geometry.triangle_count());
        let out = eval_src("m = box(0.1,0.1,0.1) | array(count=3, step=(1,0,0))").unwrap();
        assert_eq!(out.parts[0].geometry.stats().shells, 3);
    }

    #[test]
    fn shell_solidify_and_subsurf_run_through_the_evaluator() {
        // shell: an open cup is watertight and lighter than the solid.
        let out = eval_src("m = box(1, 1, 1) | shell(0.1)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert!(s.volume < 1.0, "volume {}", s.volume);
        // open_top=false closes the top: a different (bigger) solid.
        let out = eval_src("m = box(1, 1, 1) | shell(0.1, open_top=false)").unwrap();
        assert!(out.parts[0].geometry.stats().watertight());

        // solidify: a closed solid hollows; an open sheet (an open revolve) thickens.
        let out = eval_src("m = box(1, 1, 1) | solidify(0.1)").unwrap();
        assert!(out.parts[0].geometry.stats().watertight());
        let out = eval_src("m = revolve([(0.5, 0), (1, 0), (1, 1)], segs=16) | solidify(0.1)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1, "{s:?}");

        // subsurf keeps the mesh closed and shrinks it.
        let out = eval_src("m = box(1, 1, 1) | subsurf(2)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert!(s.volume < 1.0, "volume {}", s.volume);

        // Errors surface with the script position.
        let err = eval_src("m = box(1, 1, 1) | shell(0)").unwrap_err();
        assert!(err.to_string().contains("positive"), "{err}");
    }

    #[test]
    fn mirror_array_radial_align_and_on_run_through_the_evaluator() {
        // mirror(x): the box moves off the plane, so the union doubles it.
        let out = eval_src("m = box(0.2, 0.2, 0.2) | move(0.3, 0, 0) | mirror(x)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert_eq!(s.shells, 2, "{s:?}");
        assert!((s.volume - 2.0 * 0.008).abs() / s.volume < 1e-3, "volume {}", s.volume);

        // array: three copies along the step.
        let out = eval_src("m = box(0.1, 0.1, 0.1) | array(3, step=(0.2, 0, 0))").unwrap();
        assert_eq!(out.parts[0].geometry.stats().shells, 3);
        // at= places them at explicit offsets.
        let out = eval_src("m = box(0.1, 0.1, 0.1) | array(at=[(0, 0, 0), (0, 0.5, 0)])").unwrap();
        assert_eq!(out.parts[0].geometry.stats().shells, 2);

        // radial: four copies around z.
        let out = eval_src("m = box(0.1, 0.1, 0.1) | radial(4, r=0.5)").unwrap();
        assert_eq!(out.parts[0].geometry.stats().shells, 4);

        // align: the bottom to z=0, then the x centre to 2.
        let out = eval_src("m = box(1, 1, 1) | align(z, min, 0) | align(x, center, 2)").unwrap();
        let (lo, hi) = out.parts[0].geometry.bounds().unwrap();
        assert!(lo.z.abs() < 1e-5, "{lo:?}");
        assert!(((lo.x + hi.x) * 0.5 - 2.0).abs() < 1e-5, "{lo:?}..{hi:?}");
        // on(base): stacked on the base's top.
        let out = eval_src("a = box(1, 1, 1)\nb = box(0.5, 0.5, 0.5) | on(a)").unwrap();
        let (lo, _) = out.parts[1].geometry.bounds().unwrap();
        assert!((lo.z - 0.5).abs() < 1e-5, "{lo:?}");
        // align_z0 is align(z, min, z).
        let out = eval_src("m = box(1, 1, 1) | align_z0(2)").unwrap();
        assert!((out.parts[0].geometry.bounds().unwrap().0.z - 2.0).abs() < 1e-5);
    }

    #[test]
    fn group_tags_parts_and_records_pivots() {
        let source = "arm = box(0.2, 0.2, 1)\nhand = box(0.1, 0.1, 0.1)\ngroup(\"arm/hand\", [\"hand\"], pivot=(0, 0, 1))";
        let out = eval_src(source).unwrap();
        assert_eq!(out.parts.len(), 2);
        assert_eq!(out.parts[0].group, None);
        assert_eq!(out.parts[1].group.as_deref(), Some("arm/hand"));
        assert_eq!(out.group_pivots.len(), 1);
        assert_eq!(out.group_pivots[0].0, "arm/hand");
        assert_eq!(out.group_pivots[0].1, Vec3::new(0.0, 0.0, 1.0));

        // A name takes inst's copies too (name_0, name_1, ...), as in Bob.
        let source = "_b = box(1, 1, 1)\ninst(_b, at=[(0, 0, 0), (2, 0, 0)], name=\"leaf\")\ngroup(\"row\", [\"leaf\"])";
        let out = eval_src(source).unwrap();
        let tagged: Vec<&str> =
            out.parts.iter().filter_map(|p| p.group.as_deref()).collect();
        assert_eq!(tagged, ["row", "row"], "{:?}", out.parts);

        // No matching part is an error, and a pivot is only recorded with a match.
        assert!(eval_src("group(\"a\", [\"nope\"])").is_err());
        let out = eval_src("p = box(1, 1, 1)\ngroup(\"a\", [\"p\"])").unwrap();
        assert!(out.group_pivots.is_empty());
    }

    #[test]
    fn inst_copies_carry_a_shared_mesh_id() {
        let out = eval_src("_b = box(1, 1, 1)\ninst(_b, at=[(0, 0, 0), (2, 0, 0)])").unwrap();
        let copies: Vec<&Part> = out
            .parts
            .iter()
            .filter(|p| p.name.as_deref().is_some_and(|n| n.starts_with("inst_")))
            .collect();
        assert_eq!(copies.len(), 2);
        let a = copies[0].shared.as_ref().unwrap();
        let b = copies[1].shared.as_ref().unwrap();
        assert_eq!(a.id, b.id, "copies share one mesh");
        assert_eq!(a.transform, Mat4::IDENTITY);
        assert_eq!(b.transform.w_axis.truncate(), Vec3::new(2.0, 0.0, 0.0));
        // One point is one copy: nothing to share.
        let out = eval_src("_b = box(1, 1, 1)\ninst(_b, at=(0, 0, 0))").unwrap();
        let copy = out.parts.iter().find(|p| p.name.as_deref() == Some("inst_0")).unwrap();
        assert!(copy.shared.is_none());
    }

    // ------------------------------------------------------- step 8: animation

    fn eval_at_src(source: &str, frame: Frame) -> Result<EvalOutput, EvalError> {
        let tokens = tokenize(source).unwrap();
        let program = parse_program(&tokens).unwrap();
        eval_at(&program, frame)
    }

    fn var_num(out: &EvalOutput, name: &str) -> f64 {
        match out.vars.get(name) {
            Some(Value::Num(n)) => *n,
            other => panic!("{name}: expected a number, got {other:?}"),
        }
    }

    #[test]
    fn rig_builds_the_blocky_character_with_joint_groups() {
        let out = eval_src("r = rig(\"r6\")").unwrap();
        assert_eq!(out.parts.len(), 6);
        let names: Vec<&str> = out.parts.iter().filter_map(|p| p.name.as_deref()).collect();
        assert_eq!(names, ["Torso", "Head", "Left Arm", "Right Arm", "Left Leg", "Right Leg"]);
        assert_eq!(out.parts[0].group.as_deref(), Some("R6/HumanoidRootPart/Torso"));
        assert_eq!(out.parts[1].group.as_deref(), Some("R6/HumanoidRootPart/Torso/Head"));
        let pivot = |path: &str| {
            out.group_pivots.iter().find(|(p, _)| p == path).map(|(_, v)| *v).unwrap()
        };
        assert_eq!(pivot("R6/HumanoidRootPart"), Vec3::ZERO);
        assert!(
            (pivot("R6/HumanoidRootPart/Torso/Head") - Vec3::new(0.0, 0.0, 0.5)).length() < 1e-6
        );
        assert!(
            (pivot("R6/HumanoidRootPart/Torso/Left Arm") - Vec3::new(-0.5, 0.0, 0.25)).length()
                < 1e-6
        );
        // The rig is a real value, and joints() reads it.
        let out = eval_src("r = rig(\"r6\")\nn = joints(r)\ncount = len(n)").unwrap();
        assert_eq!(var_num(&out, "count"), 6.0);
        // R15 is the other rig.
        let out = eval_src("r = rig(\"r15\")").unwrap();
        assert_eq!(out.parts.len(), 15);
        // Unknown names are refused with a hint.
        let err = eval_src("r = rig(\"r2\")").unwrap_err();
        assert!(err.to_string().contains("unknown rig"), "{err}");
    }

    #[test]
    fn pose_keys_become_a_clip() {
        let source = "r = rig(\"r6\")\n\
                      clip(length=1, fps=24, loop=true, name=\"Wave\", priority=\"Movement\")\n\
                      pose(0, \"Right Shoulder\", (0, 0, 0))\n\
                      pose(1, \"RightShoulder\", (0, 0, 30), style=\"Quad\", dir=\"Out\")";
        let out = eval_src(source).unwrap();
        let clip = out.clip.expect("a clip");
        assert_eq!(clip.name, "Wave");
        assert_eq!(clip.fps, 24.0);
        assert_eq!(clip.length, 1.0);
        assert!(clip.looped);
        assert_eq!(clip.priority, "Movement");
        assert_eq!(clip.rig.as_deref(), Some("R6"));
        assert_eq!(clip.keys.len(), 2);
        // Every key carries the whole rig tree; only the arm moved.
        let arm = clip.keys[1].pose("Right Arm").unwrap();
        assert_eq!(arm.euler, [0.0, 0.0, 30.0]);
        assert_eq!(arm.easing.style, EasingStyle::Quad);
        assert_eq!(arm.easing.direction, EasingDirection::Out);
        assert_eq!(clip.keys[1].pose("Head").unwrap().euler, [0.0; 3]);
        // The exported JSON parses back to the same clip.
        let back = Clip::from_json(&clip.to_json()).unwrap();
        assert!(clip.compare(&back).unwrap() <= 1e-6);

        // Without a rig, a pose still records a key named as given.
        let out = eval_src("pose(0, \"Head\", (5, 0, 0))").unwrap();
        let clip = out.clip.expect("a clip");
        assert_eq!(clip.keys[0].pose("Head").unwrap().euler, [5.0, 0.0, 0.0]);

        // A later key is a snapshot: keying one joint keeps the others.
        let out = eval_src(
            "r = rig(\"r6\")\npose(0, \"Neck\", (10, 0, 0))\npose(1, \"Right Shoulder\", (0, 0, 30))",
        )
        .unwrap();
        let clip = out.clip.unwrap();
        assert_eq!(clip.keys[1].pose("Head").unwrap().euler, [10.0, 0.0, 0.0]);
        assert_eq!(clip.keys[1].pose("Right Arm").unwrap().euler, [0.0, 0.0, 30.0]);

        // Errors: unknown joint, unknown easing, a bad euler.
        let err = eval_src("r = rig(\"r6\")\npose(0, \"Tail\", (0, 0, 0))").unwrap_err();
        assert!(err.to_string().contains("no joint `Tail`"), "{err}");
        let err = eval_src("pose(0, \"Head\", (0, 0, 0), style=\"Wobble\")").unwrap_err();
        assert!(err.to_string().contains("unknown easing style"), "{err}");
        let err = eval_src("pose(0, \"Head\", 5)").unwrap_err();
        assert!(err.to_string().contains("euler"), "{err}");
    }

    #[test]
    fn pose_position_markers_curves_and_face_are_recorded() {
        let source = "r = rig(\"r15\")\n\
                      clip(length=1, fps=30)\n\
                      pose(0, \"RightShoulder\", (0, 0, 0), pos=(0, 0, 0))\n\
                      pose(1, \"RightShoulder\", (0, 0, 30), pos=(0, 1, 0), style=\"Quad\", dir=\"Out\")\n\
                      marker(0.5, \"footstep\", value=2)\n\
                      curve(0, \"RightShoulder\", (0, 0, 0, 1))\n\
                      curve(1, \"RightShoulder\", (0, 0, 0.7071, 0.7071))\n\
                      curve(0, \"Root\", (0, 0, 0), type=\"position\")\n\
                      face(0.25, \"JawDrop\", 0.5)";
        let out = eval_src(source).unwrap();
        let clip = out.clip.expect("a clip");
        // The pose tree carries the per-key translation and its cframe.
        let arm = clip.keys[1].pose("RightUpperArm").unwrap();
        assert_eq!(arm.position, [0.0, 1.0, 0.0]);
        assert_eq!(&arm.cframe[0..3], &[0.0, 1.0, 0.0]);
        assert_eq!(arm.euler, [0.0, 0.0, 30.0]);
        // Markers, curves and face tracks.
        assert_eq!(clip.markers.len(), 1);
        assert_eq!(clip.markers[0].name, "footstep");
        assert_eq!(clip.markers[0].value, 2.0);
        assert_eq!(clip.curves.len(), 2);
        assert_eq!(clip.face_tracks.len(), 1);
        assert_eq!(clip.face_tracks[0].name, "JawDrop");
        // The rotation curve (identity -> 90 deg) wins at the midpoint over
        // the pose's eased 22.5 deg.
        let mid = clip.sample_euler("RightUpperArm", 0.5);
        assert!((mid[2] - 45.0).abs() < 1e-2, "{mid:?}");
        // The exported JSON round trips with them all.
        let back = Clip::from_json(&clip.to_json()).unwrap();
        assert_eq!(clip.compare(&back).unwrap(), 0.0);

        // A 3-number curve value is an euler, converted to a quaternion.
        let out = eval_src("curve(0, \"Head\", (0, 0, 90))").unwrap();
        let clip = out.clip.unwrap();
        let q = clip.curves[0].keys[0].value.clone();
        let half = (45.0f64).to_radians();
        assert!((q[3] - half.cos()).abs() < 1e-6, "{q:?}");
        assert!((q[2] - half.sin()).abs() < 1e-6, "{q:?}");

        // Errors: a bad type, a malformed value, a missing marker name.
        let err = eval_src("curve(0, \"Head\", (0, 0, 0), type=\"speed\")").unwrap_err();
        assert!(err.to_string().contains("unknown type"), "{err}");
        let err = eval_src("curve(0, \"Head\", (0, 0))").unwrap_err();
        assert!(err.to_string().contains("rotation"), "{err}");
        let err = eval_src("marker(0)").unwrap_err();
        assert!(err.to_string().contains("needs a name"), "{err}");
    }

    #[test]
    fn a_pose_translation_moves_the_part_at_the_current_time() {
        let source = "r = rig(\"r15\")\n\
                      clip(length=1, fps=10)\n\
                      pose(0, \"RightShoulder\", (0, 0, 0), pos=(0, 0, 0))\n\
                      pose(1, \"RightShoulder\", (0, 0, 0), pos=(0, 2, 0))";
        let centre = |out: &EvalOutput, name: &str| {
            let (min, max) = out
                .parts
                .iter()
                .find(|p| p.name.as_deref() == Some(name))
                .unwrap()
                .geometry
                .bounds()
                .unwrap();
            [(min[0] + max[0]) / 2.0, (min[1] + max[1]) / 2.0, (min[2] + max[2]) / 2.0]
        };
        let rest = eval_at_src(source, Frame::default()).unwrap();
        let end = eval_at_src(
            source,
            Frame { time: Some(1.0), fps: Some(10.0), frames: Some(2) },
        )
        .unwrap();
        // 2 studs up at 0.5 m/stud is 1 m in bob Z (Roblox Y), for the whole
        // arm below the shoulder.
        for name in ["RightUpperArm", "RightLowerArm", "RightHand"] {
            let (a, b) = (centre(&rest, name), centre(&end, name));
            assert!((b[2] - a[2] - 1.0).abs() < 1e-4, "{name}: {a:?} -> {b:?}");
            assert!((b[0] - a[0]).abs() < 1e-4 && (b[1] - a[1]).abs() < 1e-4, "{name}: sideways");
        }
        // The left arm hangs off another joint and stays put.
        let (a, b) = (centre(&rest, "LeftUpperArm"), centre(&end, "LeftUpperArm"));
        assert!((a[0] - b[0]).abs() < 1e-5 && (a[2] - b[2]).abs() < 1e-5, "{a:?} -> {b:?}");
    }

    #[test]
    fn easing_names_parse_in_every_spelling() {        for source in [
            "pose(0, \"Head\", (0, 0, 0), easing=\"sine_in_out\")",
            "pose(0, \"Head\", (0, 0, 0), easing=\"SineInOut\")",
            "pose(0, \"Head\", (0, 0, 0), style=\"Sine\", dir=\"InOut\")",
            "pose(0, \"Head\", (0, 0, 0), style=\"sine\", direction=\"inout\")",
        ] {
            let out = eval_src(source).unwrap();
            let easing = out.clip.unwrap().keys[0].pose("Head").unwrap().easing;
            assert_eq!(easing.style, EasingStyle::Sine, "{source}");
            assert_eq!(easing.direction, EasingDirection::InOut, "{source}");
        }
        // A bare style is In.
        let out = eval_src("pose(0, \"Head\", (0, 0, 0), easing=\"Bounce\")").unwrap();
        let easing = out.clip.unwrap().keys[0].pose("Head").unwrap().easing;
        assert_eq!(easing.style, EasingStyle::Bounce);
        assert_eq!(easing.direction, EasingDirection::In);
        // A direction with no style is refused.
        let err = eval_src("pose(0, \"Head\", (0, 0, 0), easing=\"WobbleIn\")").unwrap_err();
        assert!(err.to_string().contains("unknown easing"), "{err}");
    }

    #[test]
    fn time_names_are_live_during_a_frame_render() {
        let frame = Frame { time: Some(0.3), fps: Some(10.0), frames: Some(5) };
        let out = eval_at_src("a = t\nb = frame\nc = frames\nd = fps", frame).unwrap();
        assert_eq!(var_num(&out, "a"), 0.3);
        assert_eq!(var_num(&out, "b"), 3.0);
        assert_eq!(var_num(&out, "c"), 5.0);
        assert_eq!(var_num(&out, "d"), 10.0);
        // The script's own render settings are read too.
        let out = eval_src("render(frames=4, fps=8)\na = frames\nb = fps").unwrap();
        assert_eq!(var_num(&out, "a"), 4.0);
        assert_eq!(var_num(&out, "b"), 8.0);
        // A still keeps the old constants.
        let out = eval_src("a = t\nb = frame\nc = frames\nd = fps").unwrap();
        assert_eq!(
            (var_num(&out, "a"), var_num(&out, "b"), var_num(&out, "c"), var_num(&out, "d")),
            (0.0, 0.0, 1.0, 30.0)
        );
    }

    #[test]
    fn the_rig_poses_with_the_clip_at_the_current_time() {
        let source = "r = rig(\"r6\")\n\
                      clip(length=1, fps=10)\n\
                      pose(0, \"Right Shoulder\", (0, 0, 0))\n\
                      pose(1, \"Right Shoulder\", (0, 0, 90))";
        let rest = eval_at_src(source, Frame::default()).unwrap();
        let half = eval_at_src(
            source,
            Frame { time: Some(0.5), fps: Some(10.0), frames: Some(2) },
        )
        .unwrap();
        let arm = |out: &EvalOutput| {
            out.parts
                .iter()
                .find(|p| p.name.as_deref() == Some("Right Arm"))
                .unwrap()
                .geometry
                .bounds()
                .unwrap()
        };
        let (rest_min, rest_max) = arm(&rest);
        let (half_min, half_max) = arm(&half);
        assert_ne!((rest_min, rest_max), (half_min, half_max), "the arm should move");
        // The head is unkeyed: it stays where the rest pose put it.
        let head = |out: &EvalOutput| {
            out.parts
                .iter()
                .find(|p| p.name.as_deref() == Some("Head"))
                .unwrap()
                .geometry
                .bounds()
                .unwrap()
        };
        assert_eq!(head(&rest), head(&half));
        // The posed part is still a watertight box.
        let out = eval_at_src(
            source,
            Frame { time: Some(0.5), fps: Some(10.0), frames: Some(2) },
        )
        .unwrap();
        assert!(out.parts[0].geometry.stats().watertight());

        // A keyed joint's clip samples at its own time even without a render sweep.
        let out = eval_src(
            "r = rig(\"r6\")\npose(0, \"Head\", (0, 0, 0))\npose(2, \"Head\", (0, 0, 40))",
        )
        .unwrap();
        assert_eq!(out.clip.unwrap().keys.len(), 2);
    }

    #[test]
    fn load_reads_a_mesh_file_and_turns_y_up() {
        let dir = std::env::temp_dir().join(format!("bobe-rs-eval-load-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tri.obj");
        std::fs::write(&path, "v 0 0 0\nv 0 1 0\nv 1 0 0\nf 1 2 3\n").unwrap();
        let script_path = path.to_string_lossy().replace('\\', "/");
        let out = eval_src(&format!("m = load(\"{script_path}\")")).unwrap();
        let (min, max) = out.parts[0].geometry.bounds().unwrap();
        assert_eq!((min, max), (Vec3::ZERO, Vec3::new(1.0, 1.0, 0.0)));
        // yup turns Y-up into Z-up: the y extent becomes the z extent.
        let out = eval_src(&format!("m = import(\"{script_path}\", yup=true)")).unwrap();
        let (min, max) = out.parts[0].geometry.bounds().unwrap();
        assert!(min.length() < 1e-6, "{min:?}");
        assert!((max - Vec3::new(1.0, 0.0, 1.0)).length() < 1e-6, "{max:?}");
        // Placement keywords apply as they do to every shape.
        let out = eval_src(&format!("m = load(\"{script_path}\", z0=2)")).unwrap();
        assert_eq!(out.parts[0].geometry.bounds().unwrap().0.z, 2.0);
        // A GLB loads too: its Y-up is already turned to Z-up, so yup= does
        // not turn it a second time.
        let glb_path = dir.join("box.glb");
        let part = Part {
            name: Some("box".into()),
            geometry: crate::geom::box_mesh(1.0, 2.0, 3.0, Some(0.0)),
            material: Material::default(),
            group: None,
            shared: None,
        };
        std::fs::write(&glb_path, crate::export::glb::export_glb(&[part])).unwrap();
        let glb_path = glb_path.to_string_lossy().replace('\\', "/");
        let out = eval_src(&format!("m = load(\"{glb_path}\")")).unwrap();
        let (min, max) = out.parts[0].geometry.bounds().unwrap();
        assert_eq!((min, max), (Vec3::new(-0.5, -1.0, 0.0), Vec3::new(0.5, 1.0, 3.0)));
        let out = eval_src(&format!("m = load(\"{glb_path}\", yup=true)")).unwrap();
        let (min, _) = out.parts[0].geometry.bounds().unwrap();
        assert_eq!(min, Vec3::new(-0.5, -1.0, 0.0));
        // A path that is not a string, and a file that is not there.
        let err = eval_src("m = load(1)").unwrap_err();
        assert!(err.to_string().contains("path must be a string"), "{err}");
        let err = eval_src("m = load(\"nope.obj\")").unwrap_err();
        assert!(err.to_string().contains("reading nope.obj"), "{err}");
        std::fs::remove_dir_all(dir).ok();
    }

    fn eval_strict(source: &str, strict: bool) -> Result<EvalOutput, EvalError> {
        let tokens = tokenize(source).unwrap();
        let program = parse_program(&tokens).unwrap();
        eval_at_with(&program, Frame::default(), Some(strict))
    }

    #[test]
    fn strict_rejects_a_self_crossing_outline_and_no_strict_warns() {
        // A bowtie outline crosses itself.
        let bowtie = "m = extrude2d([(0, 0), (1, 1), (1, 0), (0, 1)], z0=0, z1=0.5)";
        let err = eval_strict(bowtie, true).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("extrude2d: the outline crosses itself"), "{text}");
        // Strict is the default.
        assert!(eval_src(bowtie).is_err());
        // --no-strict builds it, with a warning that says so.
        let out = eval_strict(bowtie, false).unwrap();
        assert_eq!(out.parts.len(), 1);
        assert_eq!(out.warnings.len(), 1);
        assert!(out.warnings[0].contains("crosses itself"), "{:?}", out.warnings);
        assert!(out.warnings[0].contains("(built: --no-strict)"), "{:?}", out.warnings);
        assert!(out.warnings[0].contains("line 1:"), "{:?}", out.warnings);

        // A hole is checked too.
        let holed = "m = extrude2d([(0, 0), (2, 0), (2, 2), (0, 2)], holes=[[(0.5, 0.5), (1.5, 1.5), (1.5, 0.5), (0.5, 1.5)]])";
        let err = eval_strict(holed, true).unwrap_err();
        assert!(err.to_string().contains("the hole crosses itself"), "{err}");
        assert_eq!(eval_strict(holed, false).unwrap().warnings.len(), 1);

        // A clean outline and a clean ring are fine either way.
        let clean = "m = extrude2d([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)])";
        assert!(eval_strict(clean, true).unwrap().warnings.is_empty());
        let ring = "m = revolve([(1, 0), (2, 0), (2, 1), (1, 1), (1, 0)])";
        assert!(eval_strict(ring, true).unwrap().warnings.is_empty());
    }

    #[test]
    fn strict_checks_a_revolve_profile_with_its_ends_on_the_axis() {
        // The open profile is checked with its ends joined to the axis: this Z
        // outline crosses itself there.
        let crossed = "m = revolve([(1, 0), (0, 1), (1, 1), (0, 0)])";
        let err = eval_strict(crossed, true).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("revolve: the profile crosses itself"), "{text}");
        let out = eval_strict(crossed, false).unwrap();
        assert_eq!(out.warnings.len(), 1);
        // A profile that runs up the axis cleanly is accepted.
        let mug = "m = revolve([(0, 0), (0.4, 0), (0.4, 0.5), (0, 0.5)])";
        assert!(eval_strict(mug, true).is_ok());
        // Repeated points are dropped before the check, as Bob does.
        let repeated = "m = revolve([(0, 0), (0.4, 0), (0.4, 0), (0.4, 0.5), (0, 0.5)])";
        assert!(eval_strict(repeated, true).is_ok());
    }

    #[test]
    fn add_warns_when_the_tool_material_is_dropped() {
        let out =
            eval_src("box(1,1,1) | add(box(1,1,1) | move(0,0,0.5) | mat(\"gold\"))").unwrap();
        assert_eq!(out.warnings.len(), 1, "{:?}", out.warnings);
        assert_eq!(
            out.warnings[0],
            "line 1: add: mat \"gold\" lost, the union keeps \"default\""
        );
        // The base's name is the one kept.
        let out = eval_src(
            "box(1,1,1) | mat(\"steel\") | add(box(1,1,1) | move(0,0,0.5) | mat(\"gold\"))",
        )
        .unwrap();
        assert_eq!(
            out.warnings[0],
            "line 1: add: mat \"gold\" lost, the union keeps \"steel\""
        );
        // Same name, or a plain tool: nothing was lost.
        let out = eval_src(
            "box(1,1,1) | mat(\"gold\") | add(box(1,1,1) | move(0,0,0.5) | mat(\"gold\"))",
        )
        .unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        let out = eval_src("box(1,1,1) | add(box(1,1,1) | move(0,0,0.5))").unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        // union() is the same operation, and the warning is once per run.
        let out = eval_src(
            "box(1,1,1) | union(box(1,1,1) | move(0,0,0.5) | mat(\"gold\")) | union(box(1,1,1) | move(0,0,0.25) | mat(\"gold\"))",
        )
        .unwrap();
        assert_eq!(out.warnings.len(), 1, "{:?}", out.warnings);
        // add and union share the one warning: the same loss is said once.
        let out = eval_src(
            "box(1,1,1) | add(box(1,1,1) | move(0,0,0.5) | mat(\"gold\")) | union(box(1,1,1) | move(0,0,0.25) | mat(\"gold\"))",
        )
        .unwrap();
        assert_eq!(out.warnings.len(), 1, "{:?}", out.warnings);
        assert_eq!(
            out.warnings[0],
            "line 1: add: mat \"gold\" lost, the union keeps \"default\""
        );
        // A cut keeps the base material silently, as in Bob.
        let out = eval_src("box(1,1,1) | cut(box(1,1,1) | move(0,0,0.5) | mat(\"gold\"))").unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
    }

    #[test]
    fn material_names_come_from_strings_only() {
        let out = eval_src(
            "a = box(1,1,1) | mat(\"steel\")\nb = box(1,1,1) | mat(\"#ff0000\")\nc = box(1,1,1) | mat(color=(1,0,0))\nd = box(1,1,1) | mat((1,0,0))\ne = box(1,1,1)",
        )
        .unwrap();
        assert_eq!(out.parts[0].material.name, "steel");
        assert_eq!(out.parts[1].material.name, "#ff0000");
        assert_eq!(out.parts[2].material.name, "default");
        assert_eq!(out.parts[3].material.name, "default");
        assert_eq!(out.parts[4].material.name, "default");
        // dark_steel keeps the name given, while the preset sets the look.
        let out = eval_src("a = box(1,1,1) | mat(\"dark_steel\")").unwrap();
        assert_eq!(out.parts[0].material.name, "dark_steel");
        assert_eq!(out.parts[0].material.metallic, 1.0);
    }

    #[test]
    fn srgb_tuples_and_hex_agree_for_material_colours() {
        // One funnel for every colour: a tuple is clamped to 0..1 and kept as
        // sRGB, a hex string is its 8-bit sRGB, exactly as in CSS.
        let span = Span::default();
        let hex = |text: &str| parse_color_str(text).unwrap();
        let tuple = |rgb: [f64; 3]| {
            parse_color(
                &Value::Tuple(rgb.iter().map(|x| Value::Num(*x)).collect()),
                span,
            )
            .unwrap()
        };
        for (rgb, code) in [
            ([0.8, 0.1, 0.1], "#cc1a1a"),
            ([0.5, 0.5, 0.5], "#808080"),
            ([1.0, 0.0, 0.5], "#ff0080"),
            ([0.0, 0.0, 0.0], "#000000"),
            ([1.0, 1.0, 1.0], "#ffffff"),
        ] {
            let a = tuple(rgb);
            let b = hex(code);
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() <= 1.0 / 255.0 + 1e-7, "{rgb:?} vs {code}: {a:?} {b:?}");
            }
        }
        // Out-of-range tuple channels clamp like CSS; hex has no range to break.
        assert_eq!(tuple([2.0, -1.0, 0.5]), [1.0, 0.0, 0.5]);
        // Short hex is the CSS #rgb shorthand; named colours stay sRGB.
        assert_eq!(hex("#f00"), hex("#ff0000"));
        assert_eq!(hex("red"), [0.8, 0.1, 0.1]);
        // A colour is never linearised on the way in: the renderer does that.
        assert_eq!(hex("#808080"), [128.0 / 255.0; 3]);
        // Through mat: the tuple and hex forms land in the same field.
        let out = eval_src(
            "a = box(1,1,1) | mat(color=(0.5, 0.25, 0.75))\nb = box(1,1,1) | mat(color=\"#8040bf\")",
        )
        .unwrap();
        for (x, y) in out.parts[0].material.color.iter().zip(out.parts[1].material.color) {
            assert!((x - y).abs() <= 1.0 / 255.0 + 1e-7);
        }
        // As are the scene colours (a light's and the world's).
        let out = eval_src(
            "light(\"point\", at=(1,1,1), color=(1, 0.5, 0.25))\nworld(top=(0.2, 0.4, 0.6))\nbox(1,1,1)",
        )
        .unwrap();
        assert_eq!(out.scene.lights[0].color, [1.0, 0.5, 0.25]);
        assert_eq!(out.scene.world.top, [0.2, 0.4, 0.6]);
    }

    #[test]
    fn coat_and_sheen_parameters_are_material_data() {
        let out = eval_src(
            "a = box(1,1,1) | mat(clearcoat=1, clearcoat_roughness=0.2, sheen=1, sheen_roughness=0.8, sheen_color=\"#ff8000\")",
        )
        .unwrap();
        let m = &out.parts[0].material;
        assert_eq!(m.clearcoat, 1.0);
        assert!((m.clearcoat_roughness - 0.2).abs() < 1e-6);
        assert_eq!(m.sheen, 1.0);
        assert!((m.sheen_roughness - 0.8).abs() < 1e-6);
        assert!((m.sheen_color[0] - 1.0).abs() < 1e-6);
        assert!((m.sheen_color[1] - 128.0 / 255.0).abs() < 1e-6);
        assert_eq!(m.sheen_color[2], 0.0);
        // Out of range values clamp.
        let out = eval_src("a = box(1,1,1) | mat(clearcoat_roughness=2, sheen_roughness=-1)").unwrap();
        assert_eq!(out.parts[0].material.clearcoat_roughness, 1.0);
        assert_eq!(out.parts[0].material.sheen_roughness, 0.0);
        // The defaults: a sharp coat and a mid sheen, white.
        let out = eval_src("a = box(1,1,1)").unwrap();
        assert_eq!(out.parts[0].material.clearcoat_roughness, 0.03);
        assert_eq!(out.parts[0].material.sheen_roughness, 0.5);
        assert_eq!(out.parts[0].material.sheen_color, [1.0, 1.0, 1.0]);
        // A bad value is an error naming the option.
        let err = eval_src("a = box(1,1,1) | mat(sheen_color=1)").unwrap_err();
        assert!(err.to_string().contains("colour must be"), "{err}");
    }

    #[test]
    fn color_sets_only_the_colour() {
        let out = eval_src("a = box(1,1,1) | mat(\"gold\") | color(1, 0, 0)").unwrap();
        assert_eq!(out.parts[0].material.color, [1.0, 0.0, 0.0]);
        // The preset's look stays: color only touches the colour.
        assert_eq!(out.parts[0].material.metallic, 1.0);
        let out = eval_src("a = box(1,1,1) | color(\"#00ff00\", alpha=0.5)").unwrap();
        assert_eq!(out.parts[0].material.color, [0.0, 1.0, 0.0]);
        assert_eq!(out.parts[0].material.alpha, 0.5);
        let out = eval_src("a = box(1,1,1) | color((0, 0, 1))").unwrap();
        assert_eq!(out.parts[0].material.color, [0.0, 0.0, 1.0]);
        // A tuple and a hex string agree here as everywhere.
        let out = eval_src("a = box(1,1,1) | color((0.5, 0.25, 1))\nb = box(1,1,1) | color(\"#8040ff\")").unwrap();
        for (x, y) in out.parts[0].material.color.iter().zip(out.parts[1].material.color) {
            assert!((x - y).abs() <= 1.0 / 255.0 + 1e-7);
        }
    }

    #[test]
    fn geometry_queries_and_the_log() {
        let out = eval_src(
            "m = box(1, 2, 3)\n\
             v = volume(m)\n\
             e = bbox(m)\n\
             print(\"hello\", 2)\n\
             s = section(m, 0)\n\
             d = clearance(m, box(1, 2, 3) | move(4, 0, 0))",
        )
        .unwrap();
        assert!((var_num(&out, "v") - 6.0).abs() < 1e-6);
        let Value::List(extent) = out.vars.get("e").unwrap() else {
            panic!("bbox is a list of two points")
        };
        assert_eq!(extent.len(), 2);
        let Value::Tuple(lo) = &extent[0] else { panic!("a point") };
        assert_eq!(lo.iter().map(|x| as_num(x).unwrap()).collect::<Vec<_>>(), [-0.5, -1.0, -1.5]);
        // The 1 x 2 footprint at z = 0, one loop.
        let Value::List(s) = out.vars.get("s").unwrap() else { panic!("section is a list") };
        assert!((as_num(&s[0]).unwrap() - 2.0).abs() < 1e-5);
        assert_eq!(as_num(&s[1]).unwrap(), 1.0);
        // The 3 m gap between the boxes (x 0.5 to 3.5).
        assert!((var_num(&out, "d") - 3.0).abs() < 1e-4);
        // print and the query lines are the log, in order.
        assert_eq!(out.log.len(), 3, "{:?}", out.log);
        assert_eq!(out.log[0], "hello 2 ");
        assert_eq!(out.log[1], "section z=0: area=2.0000 loops=1");
        assert!(out.log[2].starts_with("clearance: 3"), "{:?}", out.log);
    }

    #[test]
    fn arc_tube_follows_an_arc_and_bezier_curves_through_its_controls() {
        // A half circle arc from (1, 0) over the top to (-1, 0): a tube whose box
        // spans x -1..1 and z 0..1 plus the tube radius.
        let out = eval_src("a = arc_tube((0, 0, 0), 1, start=0, end=180, r=0.1, segs=16)").unwrap();
        let (lo, hi) = out.parts[0].geometry.bounds().unwrap();
        assert!(lo.x < -1.0 && hi.x > 1.0, "{lo:?} {hi:?}");
        assert!((hi.z - 1.1).abs() < 1e-3, "{hi:?}");
        assert!(out.parts[0].geometry.stats().watertight());
        // bezier runs through the control points at its ends, within the hull.
        let out = eval_src(
            "p = bezier([(0, 0, 0), (1, 2, 0), (2, 0, 0)], segs=8)\nfirst = p[0]\nlast = p[-1]\ncount = len(p)",
        )
        .unwrap();
        assert_eq!(var_num(&out, "count"), 9.0);
        let first = &out.vars.get("first").unwrap();
        let Value::Tuple(first) = first else { panic!("a point") };
        assert!(as_num(&first[0]).unwrap().abs() < 1e-6 && as_num(&first[1]).unwrap().abs() < 1e-6);
        let Value::Tuple(last) = out.vars.get("last").unwrap() else { panic!("a point") };
        assert!((as_num(&last[0]).unwrap() - 2.0).abs() < 1e-6);
        // The midpoint of a symmetric curve is its average height (0.5 * 2).
        let out = eval_src("p = bezier([(0, 0, 0), (1, 2, 0), (2, 0, 0)], segs=4)\nmid = p[2]").unwrap();
        let Value::Tuple(mid) = out.vars.get("mid").unwrap() else { panic!("a point") };
        assert!((as_num(&mid[1]).unwrap() - 1.0).abs() < 1e-6, "{mid:?}");
    }

    #[test]
    fn terrain_builds_a_heightfield_part() {
        let out = eval_src("t = terrain(4, 4, 0.5, res=12)").unwrap();
        let s = out.parts[0].geometry.stats();
        assert!(s.watertight(), "{s:?}");
        assert_eq!(s.shells, 1);
        assert!(s.triangles > 100, "{s:?}");
        // The default height is a fifth of sx, and bad sizes are refused.
        let big = eval_src("t = terrain(10, 4)").unwrap();
        let hi = big.parts[0].geometry.bounds().unwrap().1.z;
        assert!((hi - 2.0).abs() < 1e-3, "default height {}", hi);
        let err = eval_src("t = terrain(0, 4)").unwrap_err();
        assert!(err.to_string().contains("terrain"), "{err}");
        let err = eval_src("t = terrain(4, 4, 1, res=1)").unwrap_err();
        assert!(err.to_string().contains("res 2..2048"), "{err}");
    }
}
