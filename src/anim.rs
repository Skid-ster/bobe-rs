//! Rig, posing, easing and Roblox `KeyframeSequence` animation.
//!
//! The model follows Roblox's: a rig is a tree of body parts joined by
//! `Motor6D`s (`part1 = part0 @ C0 @ pose @ C1^-1`), a clip is a list of
//! keyframes whose pose trees carry an XYZ euler per part, and easing is
//! Roblox's style + direction pair. The JSON writer/reader uses the schema of
//! a real Studio export (`clip_wave_walk_idle.json`): a pose tree per
//! keyframe with `position`, `eulerDeg` and `cframe` (`[pos, X, Y, Look]`).
//!
//! Coordinates: the rig tables are in Roblox studs (Y up, the character faces
//! -Z). Geometry is built in bobeRS metres (Z up) through [`to_bob`], which is
//! the same mapping the Blender R6 importer uses:
//! `v_bob = C @ v_roblox`, `C = [[1,0,0],[0,0,-1],[0,1,0]]`.

use std::collections::HashMap;

use glam::{Mat4, Quat, Vec3};

// ---------------------------------------------------------------------------
// Easing
// ---------------------------------------------------------------------------

/// Roblox's `EasingStyle` names, in the order the docs list them.
pub const EASING_STYLES: &[&str] = &[
    "Linear", "Sine", "Back", "Quad", "Quart", "Quint", "Bounce", "Elastic", "Cubic", "Expo",
    "Circ",
];
/// Roblox's `EasingDirection` names.
pub const EASING_DIRECTIONS: &[&str] = &["In", "Out", "InOut"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EasingStyle {
    Linear,
    Sine,
    Back,
    Quad,
    Quart,
    Quint,
    Bounce,
    Elastic,
    Cubic,
    Expo,
    Circ,
}

impl EasingStyle {
    pub fn parse(name: &str) -> Option<Self> {
        let name = name.trim().to_ascii_lowercase();
        EASING_STYLES.iter().find(|style| style.to_ascii_lowercase() == name).and_then(|style| {
            Some(match *style {
                "Linear" => Self::Linear,
                "Sine" => Self::Sine,
                "Back" => Self::Back,
                "Quad" => Self::Quad,
                "Quart" => Self::Quart,
                "Quint" => Self::Quint,
                "Bounce" => Self::Bounce,
                "Elastic" => Self::Elastic,
                "Cubic" => Self::Cubic,
                "Expo" => Self::Expo,
                "Circ" => Self::Circ,
                _ => return None,
            })
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::Sine => "Sine",
            Self::Back => "Back",
            Self::Quad => "Quad",
            Self::Quart => "Quart",
            Self::Quint => "Quint",
            Self::Bounce => "Bounce",
            Self::Elastic => "Elastic",
            Self::Cubic => "Cubic",
            Self::Expo => "Expo",
            Self::Circ => "Circ",
        }
    }

    /// Whether the curve is expected to be non-decreasing (Back, Elastic and
    /// Bounce overshoot or bounce by design).
    pub fn monotone(self) -> bool {
        !matches!(self, Self::Back | Self::Elastic | Self::Bounce)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EasingDirection {
    In,
    Out,
    InOut,
}

impl EasingDirection {
    pub fn parse(name: &str) -> Option<Self> {
        let name = name.trim().to_ascii_lowercase().replace('_', "").replace('-', "");
        match name.as_str() {
            "in" => Some(Self::In),
            "out" => Some(Self::Out),
            "inout" => Some(Self::InOut),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::In => "In",
            Self::Out => "Out",
            Self::InOut => "InOut",
        }
    }
}

/// A Roblox easing pair, as a `Pose` carries it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Easing {
    pub style: EasingStyle,
    pub direction: EasingDirection,
}

impl Default for Easing {
    fn default() -> Self {
        Self { style: EasingStyle::Linear, direction: EasingDirection::In }
    }
}

impl Easing {
    pub const LINEAR: Easing = Easing { style: EasingStyle::Linear, direction: EasingDirection::In };

    /// `f(x)` for x in 0..1. Endpoints are exact (0 and 1); overshoot (Back,
    /// Elastic) is kept, since that is what those curves are for.
    pub fn sample(self, x: f64) -> f64 {
        if !x.is_finite() {
            return if x > 0.0 { 1.0 } else { 0.0 };
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x >= 1.0 {
            return 1.0;
        }
        match self.direction {
            EasingDirection::In => ease_in(self.style, x),
            EasingDirection::Out => ease_out(self.style, x),
            EasingDirection::InOut => {
                if x < 0.5 {
                    ease_in(self.style, x * 2.0) * 0.5
                } else {
                    1.0 - ease_in(self.style, (1.0 - x) * 2.0) * 0.5
                }
            }
        }
    }
}

use std::f64::consts::{FRAC_PI_2, TAU};

fn ease_in(style: EasingStyle, x: f64) -> f64 {
    match style {
        EasingStyle::Linear => x,
        EasingStyle::Sine => 1.0 - (x * FRAC_PI_2).cos(),
        EasingStyle::Quad => x * x,
        EasingStyle::Cubic => x * x * x,
        EasingStyle::Quart => x.powi(4),
        EasingStyle::Quint => x.powi(5),
        EasingStyle::Expo => (10.0 * (x - 1.0)).exp2(),
        EasingStyle::Circ => 1.0 - (1.0 - x * x).sqrt(),
        EasingStyle::Back => {
            const C1: f64 = 1.70158;
            const C3: f64 = C1 + 1.0;
            C3 * x * x * x - C1 * x * x
        }
        EasingStyle::Elastic => {
            const C4: f64 = TAU / 3.0;
            -((10.0 * x - 10.0).exp2() * ((x * 10.0 - 10.75) * C4).sin())
        }
        EasingStyle::Bounce => 1.0 - bounce_out(1.0 - x),
    }
}

fn ease_out(style: EasingStyle, x: f64) -> f64 {
    match style {
        EasingStyle::Linear => x,
        EasingStyle::Sine => (x * FRAC_PI_2).sin(),
        EasingStyle::Quad => 1.0 - (1.0 - x) * (1.0 - x),
        EasingStyle::Cubic => 1.0 - (1.0 - x).powi(3),
        EasingStyle::Quart => 1.0 - (1.0 - x).powi(4),
        EasingStyle::Quint => 1.0 - (1.0 - x).powi(5),
        EasingStyle::Expo => 1.0 - (-10.0 * x).exp2(),
        EasingStyle::Circ => (1.0 - (x - 1.0) * (x - 1.0)).sqrt(),
        EasingStyle::Back => {
            const C1: f64 = 1.70158;
            const C3: f64 = C1 + 1.0;
            1.0 + C3 * (x - 1.0).powi(3) + C1 * (x - 1.0) * (x - 1.0)
        }
        EasingStyle::Elastic => {
            const C4: f64 = TAU / 3.0;
            (10.0 * x).exp2() * ((x * 10.0 - 0.75) * C4).sin() + 1.0
        }
        EasingStyle::Bounce => bounce_out(x),
    }
}

fn bounce_out(x: f64) -> f64 {
    const N1: f64 = 7.5625;
    const D1: f64 = 2.75;
    if x < 1.0 / D1 {
        N1 * x * x
    } else if x < 2.0 / D1 {
        let x = x - 1.5 / D1;
        N1 * x * x + 0.75
    } else if x < 2.5 / D1 {
        let x = x - 2.25 / D1;
        N1 * x * x + 0.9375
    } else {
        let x = x - 2.625 / D1;
        N1 * x * x + 0.984_375
    }
}

// ---------------------------------------------------------------------------
// Rigs
// ---------------------------------------------------------------------------

/// One `Motor6D`: `part1 = part0 @ C0 @ pose @ C1^-1`. Positions are studs in
/// the parent part's space (C0) and the child's space (C1); `parent` is the
/// joint above this one in the tree.
#[derive(Clone, Debug)]
pub struct Joint {
    pub name: String,
    pub part0: String,
    pub part1: String,
    pub parent: Option<String>,
    pub c0_pos: [f64; 3],
    pub c0_rot: [[f64; 3]; 3],
    pub c1_pos: [f64; 3],
}

/// A visible blocky body part.
#[derive(Clone, Debug)]
pub struct RigPart {
    pub name: String,
    /// Roblox size (X, Y, Z) in studs.
    pub size: [f64; 3],
    /// Roblox centre relative to the root part, in studs.
    pub center: [f64; 3],
    /// sRGB body colour.
    pub color: [f32; 3],
}

/// A named character rig: joints plus the blocky parts.
#[derive(Clone, Debug)]
pub struct Rig {
    pub name: String,
    pub joints: Vec<Joint>,
    pub parts: Vec<RigPart>,
}

const IDENT_ROT: [[f64; 3]; 3] =
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
/// R6 Torso/Head joint frame from `rig.json`.
const R6_FLIP: [[f64; 3]; 3] = [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]];
/// R6 left shoulder/hip frame.
const R6_LEFT: [[f64; 3]; 3] = [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
/// R6 right shoulder/hip frame.
const R6_RIGHT: [[f64; 3]; 3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]];

fn joint(
    name: &str,
    part0: &str,
    part1: &str,
    parent: Option<&str>,
    c0_pos: [f64; 3],
    c0_rot: [[f64; 3]; 3],
    c1_pos: [f64; 3],
) -> Joint {
    Joint {
        name: name.to_string(),
        part0: part0.to_string(),
        part1: part1.to_string(),
        parent: parent.map(str::to_string),
        c0_pos,
        c0_rot,
        c1_pos,
    }
}

fn part(name: &str, size: [f64; 3], center: [f64; 3], color: [f32; 3]) -> RigPart {
    RigPart { name: name.to_string(), size, center, color }
}

const R6_HEAD: [f32; 3] = [0.96, 0.80, 0.19];
const R6_TORSO: [f32; 3] = [0.05, 0.41, 0.67];
const R6_LEG: [f32; 3] = [0.29, 0.59, 0.29];

impl Rig {
    /// `rig("r6")` / `rig("R6")` / `rig("r15")`, case-insensitively.
    pub fn by_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "r6" => Some(Self::r6()),
            "r15" => Some(Self::r15()),
            _ => None,
        }
    }

    /// The classic six-motor R6 rig: RootJoint, Neck, shoulders and hips.
    pub fn r6() -> Self {
        Self {
            name: "R6".into(),
            joints: vec![
                joint("RootJoint", "HumanoidRootPart", "Torso", None, [0.0, 0.0, 0.0], R6_FLIP, [0.0, 0.0, 0.0]),
                joint("Neck", "Torso", "Head", Some("RootJoint"), [0.0, 1.0, 0.0], R6_FLIP, [0.0, -0.5, 0.0]),
                joint("Left Shoulder", "Torso", "Left Arm", Some("RootJoint"), [-1.0, 0.5, 0.0], R6_LEFT, [0.5, 0.5, 0.0]),
                joint("Right Shoulder", "Torso", "Right Arm", Some("RootJoint"), [1.0, 0.5, 0.0], R6_RIGHT, [-0.5, 0.5, 0.0]),
                joint("Left Hip", "Torso", "Left Leg", Some("RootJoint"), [-1.0, -1.0, 0.0], R6_LEFT, [-0.5, 1.0, 0.0]),
                joint("Right Hip", "Torso", "Right Leg", Some("RootJoint"), [1.0, -1.0, 0.0], R6_RIGHT, [0.5, 1.0, 0.0]),
            ],
            parts: vec![
                part("Torso", [2.0, 2.0, 1.0], [0.0, 0.0, 0.0], R6_TORSO),
                part("Head", [2.0, 1.0, 1.0], [0.0, 1.5, 0.0], R6_HEAD),
                part("Left Arm", [1.0, 2.0, 1.0], [-1.5, 0.0, 0.0], R6_HEAD),
                part("Right Arm", [1.0, 2.0, 1.0], [1.5, 0.0, 0.0], R6_HEAD),
                part("Left Leg", [1.0, 2.0, 1.0], [-0.5, -2.0, 0.0], R6_LEG),
                part("Right Leg", [1.0, 2.0, 1.0], [0.5, -2.0, 0.0], R6_LEG),
            ],
        }
    }

    /// The fifteen-motor R15 rig, with Roblox's real part sizes and joint
    /// frames: the numbers come from Studio's own R15 rig
    /// (`content/avatar/morpherEditorR15.rbxmx`), rounded to 1e-4 studs.
    /// The morph left sub-millistud asymmetries between the left and right
    /// sides, so the left joint values are used for both.
    pub fn r15() -> Self {
        let head = [0.96, 0.80, 0.19];
        let torso = [0.05, 0.41, 0.67];
        let leg = [0.29, 0.59, 0.29];
        let foot = [0.30, 0.22, 0.12];
        // Motor6D frames, Roblox studs: (name, part0, part1, parent, C0, C1).
        let joints = vec![
            joint("Root", "HumanoidRootPart", "LowerTorso", None, [0.0, -0.343, 0.0], IDENT_ROT, [0.0, -0.196, 0.0]),
            joint("Waist", "LowerTorso", "UpperTorso", Some("Root"), [0.0, 0.196, 0.0], IDENT_ROT, [0.0, -0.784, 0.0]),
            joint("Neck", "UpperTorso", "Head", Some("Waist"), [0.0, 0.784, 0.0], IDENT_ROT, [0.0, -0.5, 0.0]),
            joint("LeftShoulder", "UpperTorso", "LeftUpperArm", Some("Waist"), [-1.0, 0.5518, 0.0], IDENT_ROT, [0.5, 0.3864, 0.0]),
            joint("LeftElbow", "LeftUpperArm", "LeftLowerArm", Some("LeftShoulder"), [0.0, -0.3274, 0.0], IDENT_ROT, [0.0, 0.2535, 0.0]),
            joint("LeftWrist", "LeftLowerArm", "LeftHand", Some("LeftElbow"), [0.0, -0.4909, 0.0], IDENT_ROT, [0.0, 0.1225, 0.0]),
            joint("RightShoulder", "UpperTorso", "RightUpperArm", Some("Waist"), [1.0, 0.5518, 0.0], IDENT_ROT, [-0.5, 0.3864, 0.0]),
            joint("RightElbow", "RightUpperArm", "RightLowerArm", Some("RightShoulder"), [0.0, -0.3274, 0.0], IDENT_ROT, [0.0, 0.2535, 0.0]),
            joint("RightWrist", "RightLowerArm", "RightHand", Some("RightElbow"), [0.0, -0.4909, 0.0], IDENT_ROT, [0.0, 0.1225, 0.0]),
            joint("LeftHip", "LowerTorso", "LeftUpperLeg", Some("Root"), [-0.5, -0.196, 0.0], IDENT_ROT, [0.0, 0.4124, 0.0]),
            joint("LeftKnee", "LeftUpperLeg", "LeftLowerLeg", Some("LeftHip"), [0.0, -0.3931, 0.0], IDENT_ROT, [0.0, 0.3714, 0.0]),
            joint("LeftAnkle", "LeftLowerLeg", "LeftFoot", Some("LeftKnee"), [0.0, -0.5362, 0.0], IDENT_ROT, [0.0, 0.0999, 0.0]),
            joint("RightHip", "LowerTorso", "RightUpperLeg", Some("Root"), [0.5, -0.196, 0.0], IDENT_ROT, [0.0, 0.4124, 0.0]),
            joint("RightKnee", "RightUpperLeg", "RightLowerLeg", Some("RightHip"), [0.0, -0.3931, 0.0], IDENT_ROT, [0.0, 0.3714, 0.0]),
            joint("RightAnkle", "RightLowerLeg", "RightFoot", Some("RightKnee"), [0.0, -0.5362, 0.0], IDENT_ROT, [0.0, 0.0999, 0.0]),
        ];
        // The rest centres follow from the joint chain
        // (`centre(part1) = centre(part0) + C0 - C1`), so sizes and joint
        // frames stay one consistent set of real numbers.
        let sizes: [(&str, [f64; 3], [f32; 3]); 15] = [
            ("LowerTorso", [2.0, 0.3921, 1.0], torso),
            ("UpperTorso", [2.0, 1.568, 1.0], torso),
            ("Head", [2.0, 1.0, 1.0], head),
            ("LeftUpperArm", [1.0, 1.1453, 1.0], head),
            ("LeftLowerArm", [1.0, 1.0309, 1.0], head),
            ("LeftHand", [1.0, 0.294, 1.0], head),
            ("RightUpperArm", [1.0, 1.1453, 1.0], head),
            ("RightLowerArm", [1.0, 1.0309, 1.0], head),
            ("RightHand", [1.0, 0.294, 1.0], head),
            ("LeftUpperLeg", [1.0, 1.1922, 1.0], leg),
            ("LeftLowerLeg", [1.0, 1.1692, 1.0], leg),
            ("LeftFoot", [1.0, 0.294, 1.0], foot),
            ("RightUpperLeg", [1.0, 1.1922, 1.0], leg),
            ("RightLowerLeg", [1.0, 1.1692, 1.0], leg),
            ("RightFoot", [1.0, 0.294, 1.0], foot),
        ];
        let mut centre: HashMap<String, [f64; 3]> = HashMap::new();
        centre.insert("HumanoidRootPart".into(), [0.0; 3]);
        for j in &joints {
            if let Some(base) = centre.get(&j.part0).copied() {
                centre.insert(
                    j.part1.clone(),
                    [
                        base[0] + j.c0_pos[0] - j.c1_pos[0],
                        base[1] + j.c0_pos[1] - j.c1_pos[1],
                        base[2] + j.c0_pos[2] - j.c1_pos[2],
                    ],
                );
            }
        }
        let parts = sizes
            .iter()
            .map(|(name, size, color)| {
                part(name, *size, centre.get(*name).copied().unwrap_or([0.0; 3]), *color)
            })
            .collect();
        Self { name: "R15".into(), joints, parts }
    }

    /// The root part every pose tree starts at.
    pub fn root_part(&self) -> &str {
        &self.joints[0].part0
    }

    pub fn joint_names(&self) -> Vec<String> {
        self.joints.iter().map(|j| j.name.clone()).collect()
    }

    /// The joint a name means: a motor name (spaces, case and `_`/`-` don't
    /// matter: `LeftShoulder` = `Left Shoulder`), a part name, or `Root` for
    /// R6's `RootJoint`.
    pub fn resolve_joint(&self, name: &str) -> Option<usize> {
        fn norm(text: &str) -> String {
            text.chars()
                .filter(|c| !c.is_whitespace() && *c != '_' && *c != '-')
                .flat_map(char::to_lowercase)
                .collect()
        }
        let target = norm(name);
        if let Some(i) = self.joints.iter().position(|j| norm(&j.name) == target) {
            return Some(i);
        }
        if let Some(i) = self.joints.iter().position(|j| norm(&j.part1) == target) {
            return Some(i);
        }
        if target == "root" {
            return self.joints.iter().position(|j| norm(&j.name) == "rootjoint");
        }
        None
    }

    /// The joint driving a body part (its `part1`), if any.
    pub fn joint_driving(&self, part: &str) -> Option<&Joint> {
        self.joints.iter().find(|j| j.part1 == part)
    }

    /// The pose tree with every part at identity: HRP -> its children, depth first.
    pub fn pose_tree(&self) -> PoseNode {
        let mut root = PoseNode::identity(self.root_part());
        for joint in &self.joints {
            if let Some(parent) = root.find_mut(&joint.part0) {
                parent.children.push(PoseNode::identity(&joint.part1));
            }
        }
        root
    }

    /// Every node of the pose tree as (group path, part name), the root first.
    /// Paths start with the rig name: `R6/HumanoidRootPart/Torso/...`.
    pub fn group_paths(&self) -> Vec<(String, String)> {
        fn walk(node: &PoseNode, prefix: &str, out: &mut Vec<(String, String)>) {
            let path = format!("{prefix}/{}", node.name);
            out.push((path.clone(), node.name.clone()));
            for child in &node.children {
                walk(child, &path, out);
            }
        }
        let mut out = Vec::new();
        walk(&self.pose_tree(), &self.name, &mut out);
        out
    }

    /// World transform of every body part, Roblox space, studs:
    /// `part1 = part0 @ C0 @ pose @ C1^-1`, with `sample(part)` the pose
    /// quaternion. The root part is the identity.
    pub fn world_transforms(&self, sample: &dyn Fn(&str) -> Quat) -> HashMap<String, Mat4> {
        self.world_transforms_posed(&|part| PoseTransform::new(sample(part), Vec3::ZERO))
    }

    /// [`world_transforms`](Self::world_transforms) with a full pose per part
    /// (rotation and translation), as a `KeyframeSequence` pose carries it.
    pub fn world_transforms_posed(
        &self,
        sample: &dyn Fn(&str) -> PoseTransform,
    ) -> HashMap<String, Mat4> {
        let mut world: HashMap<String, Mat4> = HashMap::new();
        world.insert(self.root_part().to_string(), Mat4::IDENTITY);
        for joint in &self.joints {
            let Some(parent) = world.get(&joint.part0).copied() else {
                continue;
            };
            let c0 = affine(&joint.c0_rot, joint.c0_pos);
            let pose = sample(&joint.part1).matrix();
            let c1 = affine(&joint.c0_rot, joint.c1_pos);
            world.insert(joint.part1.clone(), parent * c0 * pose * c1.inverse());
        }
        world
    }
}

/// The skinned armature of a rig GLB export: the joint group paths and the
/// body part each joint drives. The GLB writer turns this into a glTF skin
/// (a joint list, inverse bind matrices and per-vertex joint/weight
/// attributes) so Blender imports a real armature instead of loose pivots.
#[derive(Clone, Debug, Default)]
pub struct Skin {
    /// The root joint's group path; every joint path starts with it.
    pub root: String,
    /// Every joint's group path in pose-tree order, parents first.
    pub joints: Vec<String>,
    /// Body part name -> the joint group path driving it.
    pub parts: Vec<(String, String)>,
}

impl Skin {
    /// The skin over the group paths `Rig::group_paths` made: each path is a
    /// joint and its leaf names the body part it drives.
    pub fn from_paths(paths: &[(String, String)]) -> Self {
        Self {
            root: paths.first().map(|(path, _)| path.clone()).unwrap_or_default(),
            joints: paths.iter().map(|(path, _)| path.clone()).collect(),
            parts: paths.iter().map(|(path, part)| (part.clone(), path.clone())).collect(),
        }
    }

    /// The joint group path driving `part`, if any.
    pub fn joint_of(&self, part: &str) -> Option<&str> {
        self.parts.iter().find(|(name, _)| name == part).map(|(_, path)| path.as_str())
    }
}

fn affine(rotation: &[[f64; 3]; 3], position: [f64; 3]) -> Mat4 {
    // `rotation` is row-major; a Mat4 column is one rotated basis vector.
    Mat4::from_cols(
        glam::Vec4::new(rotation[0][0] as f32, rotation[1][0] as f32, rotation[2][0] as f32, 0.0),
        glam::Vec4::new(rotation[0][1] as f32, rotation[1][1] as f32, rotation[2][1] as f32, 0.0),
        glam::Vec4::new(rotation[0][2] as f32, rotation[1][2] as f32, rotation[2][2] as f32, 0.0),
        glam::Vec4::new(position[0] as f32, position[1] as f32, position[2] as f32, 1.0),
    )
}

// ---------------------------------------------------------------------------
// Roblox <-> bobeRS coordinates
// ---------------------------------------------------------------------------

/// Roblox (X right, Y up, Z back) -> bobeRS (X right, Y forward-ish, Z up):
/// `(x, y, z) -> (x, -z, y)`, the same map the Blender R6 importer uses.
pub fn to_bob(point: [f64; 3]) -> Vec3 {
    Vec3::new(point[0] as f32, -point[2] as f32, point[1] as f32)
}

/// The rotation half of [`to_bob`] as a matrix, for conjugating transforms.
pub fn bob_matrix() -> Mat4 {
    Mat4::from_cols(
        glam::Vec4::X,
        glam::Vec4::Z,
        glam::Vec4::NEG_Y,
        glam::Vec4::W,
    )
}

// ---------------------------------------------------------------------------
// Euler <-> quaternion / CFrame
// ---------------------------------------------------------------------------

/// Roblox `CFrame.fromEulerAnglesXYZ` / `ToEulerAnglesXYZ`:
/// `R = Rx(x) @ Ry(y) @ Rz(z)`.
pub fn euler_matrix(deg: [f64; 3]) -> [[f64; 3]; 3] {
    let [x, y, z] = [deg[0].to_radians(), deg[1].to_radians(), deg[2].to_radians()];
    let (sx, cx) = x.sin_cos();
    let (sy, cy) = y.sin_cos();
    let (sz, cz) = z.sin_cos();
    [
        [cy * cz, -cy * sz, sy],
        [cx * sz + sx * sy * cz, cx * cz - sx * sy * sz, -sx * cy],
        [sx * sz - cx * sy * cz, sx * cz + cx * sy * sz, cx * cy],
    ]
}

/// The quaternion of an XYZ euler in degrees, same convention.
pub fn euler_to_quat(deg: [f64; 3]) -> Quat {
    let x = (deg[0] as f32).to_radians();
    let y = (deg[1] as f32).to_radians();
    let z = (deg[2] as f32).to_radians();
    (Quat::from_rotation_x(x) * Quat::from_rotation_y(y) * Quat::from_rotation_z(z)).normalize()
}

/// The XYZ euler (degrees) of a quaternion, the inverse of [`euler_to_quat`].
/// Near gimbal lock (y = +/-90) z is folded into x.
pub fn quat_to_euler(q: Quat) -> [f64; 3] {
    let m = Mat4::from_quat(q);
    // Column-major: m[0][2] is m.z_axis.x, m[1][2] is m.z_axis.y, and so on.
    let sy = m.z_axis.x.clamp(-1.0, 1.0) as f64;
    let ey = sy.asin();
    let (ex, ez) = if ey.cos().abs() > 1e-8 {
        ((-m.z_axis.y as f64).atan2(m.z_axis.z as f64), (-m.y_axis.x as f64).atan2(m.x_axis.x as f64))
    } else {
        (m.y_axis.z.atan2(m.y_axis.y) as f64, 0.0)
    };
    [ex.to_degrees(), ey.to_degrees(), ez.to_degrees()]
}

/// A curve key's value from the numbers a caller gave: a rotation as a
/// quaternion `(qx, qy, qz, qw)` or an euler `(rx, ry, rz)` converted to one,
/// or a position `(x, y, z)`.
pub fn curve_value(kind: CurveKind, numbers: &[f64]) -> Result<Vec<f64>, String> {
    match kind {
        CurveKind::Rotation => match numbers.len() {
            4 => Ok(numbers.to_vec()),
            3 => {
                let q = euler_to_quat([numbers[0], numbers[1], numbers[2]]);
                Ok(vec![q.x as f64, q.y as f64, q.z as f64, q.w as f64])
            }
            _ => Err("a rotation is (qx, qy, qz, qw) or an euler (rx, ry, rz)".into()),
        },
        _ => {
            if numbers.len() != 3 {
                return Err("a position is (x, y, z)".into());
            }
            Ok(numbers.to_vec())
        }
    }
}

/// A pose's `cframe` field: `[pos, X, Y, Look]` with `Look = -Z` (Roblox's
/// `LookVector` is the part's -Z axis).
pub fn euler_to_cframe(euler: [f64; 3], position: [f64; 3]) -> [f64; 12] {
    let r = euler_matrix(euler);
    [
        position[0], position[1], position[2],
        r[0][0], r[1][0], r[2][0],
        r[0][1], r[1][1], r[2][1],
        -r[0][2], -r[1][2], -r[2][2],
    ]
}

/// The rotation matrix of a pose's `cframe` field: `R = [X Y -Look]`.
pub fn cframe_matrix(cframe: &[f64; 12]) -> [[f64; 3]; 3] {
    let column = |i: usize| [cframe[3 + 3 * i], cframe[4 + 3 * i], cframe[5 + 3 * i]];
    let (x, y, look) = (column(0), column(1), column(2));
    [
        [x[0], y[0], -look[0]],
        [x[1], y[1], -look[1]],
        [x[2], y[2], -look[2]],
    ]
}

// ---------------------------------------------------------------------------
// Pose tree, keyframes, clip
// ---------------------------------------------------------------------------

/// One part's pose inside a keyframe: the Roblox `Pose` fields plus its
/// easing and children (the pose tree).
#[derive(Clone, Debug)]
pub struct PoseNode {
    pub name: String,
    pub weight: f64,
    pub position: [f64; 3],
    pub euler: [f64; 3],
    pub cframe: [f64; 12],
    pub easing: Easing,
    pub children: Vec<PoseNode>,
}

impl PoseNode {
    pub fn identity(name: &str) -> Self {
        Self {
            name: name.to_string(),
            weight: 1.0,
            position: [0.0; 3],
            euler: [0.0; 3],
            cframe: euler_to_cframe([0.0; 3], [0.0; 3]),
            easing: Easing::LINEAR,
            children: Vec::new(),
        }
    }

    pub fn find(&self, name: &str) -> Option<&PoseNode> {
        if self.name == name {
            return Some(self);
        }
        self.children.iter().find_map(|child| child.find(name))
    }

    pub fn find_mut(&mut self, name: &str) -> Option<&mut PoseNode> {
        if self.name == name {
            return Some(self);
        }
        self.children.iter_mut().find_map(|child| child.find_mut(name))
    }

    pub fn walk(&self, visit: &mut impl FnMut(&PoseNode)) {
        visit(self);
        for child in &self.children {
            child.walk(visit);
        }
    }

    /// Set the euler (and the cframe that follows from it) of one node.
    pub fn set_euler(&mut self, euler: [f64; 3], easing: Easing) {
        self.set_pose(euler, self.position, easing);
    }

    /// Set the position (and the cframe that follows from it) of one node.
    pub fn set_position(&mut self, position: [f64; 3], easing: Easing) {
        self.set_pose(self.euler, position, easing);
    }

    /// Set both halves of a pose - the euler and the position - and the
    /// cframe that follows from them.
    pub fn set_pose(&mut self, euler: [f64; 3], position: [f64; 3], easing: Easing) {
        self.euler = euler;
        self.position = position;
        self.cframe = euler_to_cframe(euler, position);
        self.easing = easing;
    }
}

/// One key of a curve: a time and its value (a quaternion xyzw, a vector3,
/// or one face-control weight).
#[derive(Clone, Debug, PartialEq)]
pub struct CurveKey {
    pub time: f64,
    pub value: Vec<f64>,
}

/// What a curve drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveKind {
    /// A joint's rotation: quaternion keys, xyzw (`RotationCurve`).
    Rotation,
    /// A joint's position in studs: vector3 keys (`VectorCurve`).
    Position,
    /// A face control (Roblox `FaceControls`) weight (`FloatCurve`).
    Face,
}

/// One `CurveAnimation` curve, or one face track: a named channel of keys.
/// A curve overrides the pose keys of the same part while it has keys.
#[derive(Clone, Debug)]
pub struct Curve {
    pub name: String,
    pub kind: CurveKind,
    /// Sorted by time.
    pub keys: Vec<CurveKey>,
}

impl Curve {
    pub fn new(name: &str, kind: CurveKind) -> Self {
        Self { name: name.to_string(), kind, keys: Vec::new() }
    }

    /// The key at `time`, inserted (and the keys kept sorted) if missing.
    pub fn key_mut(&mut self, time: f64) -> &mut CurveKey {
        let existing = self.keys.iter().position(|k| (k.time - time).abs() < 1e-9);
        let index = match existing {
            Some(index) => index,
            None => {
                let index = self.keys.iter().position(|k| k.time > time).unwrap_or(self.keys.len());
                self.keys.insert(index, CurveKey { time, value: Vec::new() });
                index
            }
        };
        &mut self.keys[index]
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// The value at `t`: slerped for rotation curves, lerped for the rest,
    /// clamped outside the keys.
    pub fn sample(&self, t: f64) -> Option<Vec<f64>> {
        let first = self.keys.first()?;
        if t <= first.time {
            return Some(first.value.clone());
        }
        for pair in self.keys.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            if t <= b.time {
                let span = b.time - a.time;
                let alpha = if span > 0.0 { (t - a.time) / span } else { 1.0 };
                return Some(match self.kind {
                    CurveKind::Rotation => {
                        let q = quat_of(&a.value).slerp(quat_of(&b.value), alpha as f32);
                        vec![q.x as f64, q.y as f64, q.z as f64, q.w as f64]
                    }
                    _ => a
                        .value
                        .iter()
                        .zip(&b.value)
                        .map(|(x, y)| x + (y - x) * alpha)
                        .collect(),
                });
            }
        }
        self.keys.last().map(|k| k.value.clone())
    }

    /// The rotation at `t`, for a rotation curve.
    pub fn sample_quat(&self, t: f64) -> Option<Quat> {
        self.sample(t).map(|value| quat_of(&value))
    }
}

fn quat_of(value: &[f64]) -> Quat {
    let get = |i: usize| value.get(i).copied().unwrap_or(if i == 3 { 1.0 } else { 0.0 }) as f32;
    Quat::from_xyzw(get(0), get(1), get(2), get(3)).normalize()
}

/// A marker event: Roblox's `KeyframeMarker` (name, time, value).
#[derive(Clone, Debug, PartialEq)]
pub struct Marker {
    pub time: f64,
    pub name: String,
    pub value: f64,
}

/// A joint's pose as a matrix input: rotation and translation together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseTransform {
    pub rotation: Quat,
    pub translation: Vec3,
}

impl PoseTransform {
    pub const IDENTITY: PoseTransform =
        PoseTransform { rotation: Quat::IDENTITY, translation: Vec3::ZERO };

    pub fn new(rotation: Quat, translation: Vec3) -> Self {
        Self { rotation, translation }
    }

    /// The pose CFrame, `T * R` (Roblox's `CFrame.new(pos) * CFrame.Angles`).
    pub fn matrix(self) -> Mat4 {
        Mat4::from_rotation_translation(self.rotation, self.translation)
    }
}

/// One keyframe: a time, a name, and the pose tree at that time.
#[derive(Clone, Debug)]
pub struct Keyframe {
    pub time: f64,
    pub name: String,
    pub root: PoseNode,
}

impl Keyframe {
    pub fn pose(&self, part: &str) -> Option<&PoseNode> {
        self.root.find(part)
    }
}

/// A whole animation clip, the in-memory `KeyframeSequence` JSON.
#[derive(Clone, Debug)]
pub struct Clip {
    pub name: String,
    pub fps: f64,
    pub length: f64,
    pub looped: bool,
    /// Roblox `AnimationPriority`: Core, Idle, Movement, Action, Action2..
    pub priority: String,
    /// Metres per stud for the rig this clip was made for.
    pub part_scale: f64,
    pub rig: Option<String>,
    pub source: Option<String>,
    pub notes: Option<String>,
    /// Sorted by time.
    pub keys: Vec<Keyframe>,
    /// Marker events, sorted by time.
    pub markers: Vec<Marker>,
    /// `CurveAnimation` curves (joint rotation and position), by name.
    pub curves: Vec<Curve>,
    /// Face-control tracks, by control name.
    pub face_tracks: Vec<Curve>,
}

impl Default for Clip {
    fn default() -> Self {
        Self::new()
    }
}

impl Clip {
    pub fn new() -> Self {
        Self {
            name: "Clip".into(),
            fps: 30.0,
            length: 2.0,
            looped: false,
            priority: "Action".into(),
            part_scale: 0.5,
            rig: None,
            source: None,
            notes: None,
            keys: Vec::new(),
            markers: Vec::new(),
            curves: Vec::new(),
            face_tracks: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
            && self.markers.is_empty()
            && self.curves.is_empty()
            && self.face_tracks.is_empty()
    }

    /// Add a marker event, keeping the markers sorted by time.
    pub fn add_marker(&mut self, time: f64, name: &str, value: f64) {
        self.markers.push(Marker { time, name: name.to_string(), value });
        self.markers.sort_by(|a, b| a.time.total_cmp(&b.time));
    }

    /// The curve for `name`/`kind`, created if missing.
    pub fn curve_mut(&mut self, name: &str, kind: CurveKind) -> &mut Curve {
        let existing = self.curves.iter().position(|c| c.name == name && c.kind == kind);
        let index = match existing {
            Some(index) => index,
            None => {
                self.curves.push(Curve::new(name, kind));
                self.curves.len() - 1
            }
        };
        &mut self.curves[index]
    }

    /// The curve for `name`/`kind`, if it has keys.
    pub fn curve(&self, name: &str, kind: CurveKind) -> Option<&Curve> {
        self.curves.iter().find(|c| c.name == name && c.kind == kind && !c.is_empty())
    }

    /// The face track for `control`, created if missing.
    pub fn face_mut(&mut self, control: &str) -> &mut Curve {
        let existing = self.face_tracks.iter().position(|c| c.name == control);
        let index = match existing {
            Some(index) => index,
            None => {
                self.face_tracks.push(Curve::new(control, CurveKind::Face));
                self.face_tracks.len() - 1
            }
        };
        &mut self.face_tracks[index]
    }

    /// The keyframe at `time` (within 1e-9), created from `default` if missing.
    /// Keys stay sorted by time.
    pub fn key_mut(&mut self, time: f64, default: Option<PoseNode>, name: Option<String>) -> &mut Keyframe {
        let existing = self.keys.iter().position(|k| (k.time - time).abs() < 1e-9);
        let index = match existing {
            Some(index) => index,
            None => {
                let key = Keyframe {
                    time,
                    name: name.unwrap_or_else(|| format!("Key{}", self.keys.len())),
                    root: default.unwrap_or_else(|| PoseNode::identity("HumanoidRootPart")),
                };
                let index = self.keys.iter().position(|k| k.time > time).unwrap_or(self.keys.len());
                self.keys.insert(index, key);
                index
            }
        };
        &mut self.keys[index]
    }

    /// Key one part's pose at `time`: the new keyframe is a snapshot of the
    /// nearest earlier key (else the nearest later one, else `default`), so
    /// keying one joint does not silently reset the others.
    pub fn key_part(
        &mut self,
        time: f64,
        part: &str,
        euler: [f64; 3],
        position: Option<[f64; 3]>,
        easing: Easing,
        default: Option<PoseNode>,
    ) -> &mut Keyframe {
        let nearest = self
            .keys
            .iter()
            .rev()
            .find(|key| key.time <= time)
            .or_else(|| self.keys.first())
            .map(|key| key.root.clone());
        let key = self.key_mut(time, nearest.or(default), None);
        if key.root.find(part).is_none() {
            key.root.children.push(PoseNode::identity(part));
        }
        let node = key.root.find_mut(part).expect("the part node exists");
        match position {
            Some(position) => node.set_pose(euler, position, easing),
            None => node.set_euler(euler, easing),
        }
        key
    }

    /// The pose quaternion of `part` at time `t`: a rotation curve when one
    /// exists, else slerp between the surrounding keys, with the easing of the
    /// key being reached.
    pub fn sample_quat(&self, part: &str, t: f64) -> Quat {
        if let Some(curve) = self.curve(part, CurveKind::Rotation) {
            if let Some(q) = curve.sample_quat(t) {
                return q;
            }
        }
        if self.keys.is_empty() {
            return Quat::IDENTITY;
        }
        let at = |key: &Keyframe| -> (Quat, Easing) {
            match key.pose(part) {
                Some(node) => (euler_to_quat(node.euler), node.easing),
                None => (Quat::IDENTITY, Easing::LINEAR),
            }
        };
        if t <= self.keys[0].time {
            return at(&self.keys[0]).0;
        }
        for i in 1..self.keys.len() {
            if t <= self.keys[i].time {
                let (q0, _) = at(&self.keys[i - 1]);
                let (q1, easing) = at(&self.keys[i]);
                let t0 = self.keys[i - 1].time;
                let t1 = self.keys[i].time;
                let alpha = if t1 > t0 { (t - t0) / (t1 - t0) } else { 1.0 };
                let alpha = easing.sample(alpha) as f32;
                return q0.slerp(q1, alpha).normalize();
            }
        }
        at(self.keys.last().expect("keys is not empty")).0
    }

    /// The euler (degrees) of `part` at time `t`.
    pub fn sample_euler(&self, part: &str, t: f64) -> [f64; 3] {
        quat_to_euler(self.sample_quat(part, t))
    }

    /// The position (studs) of `part` at time `t`: a position curve when one
    /// exists, else the pose keys' `position`, lerped with the key easing.
    pub fn sample_position(&self, part: &str, t: f64) -> [f64; 3] {
        if let Some(curve) = self.curve(part, CurveKind::Position) {
            if let Some(value) = curve.sample(t) {
                return [
                    value.first().copied().unwrap_or(0.0),
                    value.get(1).copied().unwrap_or(0.0),
                    value.get(2).copied().unwrap_or(0.0),
                ];
            }
        }
        if self.keys.is_empty() {
            return [0.0; 3];
        }
        let at = |key: &Keyframe| -> ([f64; 3], Easing) {
            match key.pose(part) {
                Some(node) => (node.position, node.easing),
                None => ([0.0; 3], Easing::LINEAR),
            }
        };
        if t <= self.keys[0].time {
            return at(&self.keys[0]).0;
        }
        for i in 1..self.keys.len() {
            if t <= self.keys[i].time {
                let (p0, _) = at(&self.keys[i - 1]);
                let (p1, easing) = at(&self.keys[i]);
                let t0 = self.keys[i - 1].time;
                let t1 = self.keys[i].time;
                let alpha = if t1 > t0 { (t - t0) / (t1 - t0) } else { 1.0 };
                let alpha = easing.sample(alpha);
                return [
                    p0[0] + (p1[0] - p0[0]) * alpha,
                    p0[1] + (p1[1] - p0[1]) * alpha,
                    p0[2] + (p1[2] - p0[2]) * alpha,
                ];
            }
        }
        at(self.keys.last().expect("keys is not empty")).0
    }
}

// ---------------------------------------------------------------------------
// JSON: the Studio export schema
// ---------------------------------------------------------------------------

const DEFAULT_NOTES: &str = "Pose names are body part names. eulerDeg is CFrame:ToEulerAnglesXYZ in degrees. \
cframe = [pos xyz, right xyz, up xyz, look xyz]. Written by bobeRS.";

fn write_string(out: &mut String, text: &str) {
    out.push_str(&serde_json::to_string(text).expect("a string serializes"));
}

fn write_num(out: &mut String, value: f64) {
    if value.is_finite() {
        let text = format!("{value}");
        out.push_str(if text == "-0" { "0" } else { &text });
    } else {
        out.push('0');
    }
}

fn write_nums(out: &mut String, values: &[f64]) {
    out.push('[');
    for (i, value) in values.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_num(out, *value);
    }
    out.push(']');
}

fn write_pose(out: &mut String, pose: &PoseNode) {
    out.push_str("{\"name\":");
    write_string(out, &pose.name);
    out.push_str(",\"weight\":");
    write_num(out, pose.weight);
    out.push_str(",\"position\":");
    write_nums(out, &pose.position);
    out.push_str(",\"eulerDeg\":");
    write_nums(out, &pose.euler);
    out.push_str(",\"cframe\":");
    write_nums(out, &pose.cframe);
    if pose.easing != Easing::LINEAR {
        out.push_str(",\"easingStyle\":");
        write_string(out, pose.easing.style.name());
        out.push_str(",\"easingDirection\":");
        write_string(out, pose.easing.direction.name());
    }
    out.push_str(",\"children\":[");
    for (i, child) in pose.children.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_pose(out, child);
    }
    out.push_str("]}");
}

fn write_curve(out: &mut String, curve: &Curve) {
    out.push_str("{\"name\":");
    write_string(out, &curve.name);
    out.push_str(",\"type\":");
    write_string(
        out,
        match curve.kind {
            CurveKind::Rotation => "RotationCurve",
            CurveKind::Position => "VectorCurve",
            CurveKind::Face => "FloatCurve",
        },
    );
    out.push_str(",\"keys\":[");
    for (i, key) in curve.keys.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"time\":");
        write_num(out, key.time);
        out.push_str(",\"value\":");
        write_nums(out, &key.value);
        out.push('}');
    }
    out.push_str("]}");
}

impl Clip {
    /// The clip as Roblox-style `KeyframeSequence` JSON, one line like the
    /// Studio export.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"name\":");
        write_string(&mut out, &self.name);
        out.push_str(",\"source\":");
        write_string(
            &mut out,
            self.source.as_deref().unwrap_or("bobeRS KeyframeSequence export"),
        );
        out.push_str(",\"rig\":");
        write_string(&mut out, self.rig.as_deref().unwrap_or("R6"));
        out.push_str(",\"fps\":");
        write_num(&mut out, self.fps);
        out.push_str(",\"lengthSeconds\":");
        write_num(&mut out, self.length);
        out.push_str(",\"loop\":");
        out.push_str(if self.looped { "true" } else { "false" });
        out.push_str(",\"priority\":");
        write_string(&mut out, &self.priority);
        out.push_str(",\"partScale\":");
        write_num(&mut out, self.part_scale);
        out.push_str(",\"notes\":");
        write_string(&mut out, self.notes.as_deref().unwrap_or(DEFAULT_NOTES));
        out.push_str(",\"keyframes\":[");
        for (i, key) in self.keys.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"time\":");
            write_num(&mut out, key.time);
            out.push_str(",\"name\":");
            write_string(&mut out, &key.name);
            out.push_str(",\"poses\":[");
            write_pose(&mut out, &key.root);
            out.push_str("]}");
        }
        out.push(']');
        if !self.markers.is_empty() {
            out.push_str(",\"markers\":[");
            for (i, marker) in self.markers.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str("{\"name\":");
                write_string(&mut out, &marker.name);
                out.push_str(",\"time\":");
                write_num(&mut out, marker.time);
                out.push_str(",\"value\":");
                write_num(&mut out, marker.value);
                out.push('}');
            }
            out.push(']');
        }
        if !self.curves.is_empty() {
            out.push_str(",\"curveAnimation\":{\"frameRate\":");
            write_num(&mut out, self.fps);
            out.push_str(",\"curves\":[");
            for (i, curve) in self.curves.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_curve(&mut out, curve);
            }
            out.push_str("]}");
        }
        if !self.face_tracks.is_empty() {
            out.push_str(",\"faceTracks\":[");
            for (i, track) in self.face_tracks.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_curve(&mut out, track);
            }
            out.push(']');
        }
        out.push('}');
        out
    }

    /// Parse the Studio export schema (unknown fields are ignored, missing
    /// ones take Roblox's defaults).
    pub fn from_json(text: &str) -> Result<Clip, String> {
        let root: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("anim json: {e}"))?;
        let object = root.as_object().ok_or("anim json: the top level must be an object")?;
        let text_of = |key: &str| object.get(key).and_then(|v| v.as_str()).map(str::to_string);
        let num_of = |key: &str, default: f64| {
            object.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
        };
        let keyframes = object
            .get("keyframes")
            .and_then(|v| v.as_array())
            .ok_or("anim json: `keyframes` must be a list")?;
        let mut keys = Vec::with_capacity(keyframes.len());
        for entry in keyframes {
            let entry = entry.as_object().ok_or("anim json: a keyframe must be an object")?;
            let time = entry
                .get("time")
                .and_then(|v| v.as_f64())
                .ok_or("anim json: a keyframe needs a numeric `time`")?;
            let name = entry.get("name").and_then(|v| v.as_str()).unwrap_or("Key").to_string();
            let poses = entry
                .get("poses")
                .and_then(|v| v.as_array())
                .ok_or("anim json: a keyframe needs a `poses` list")?;
            let mut roots = poses.iter().map(pose_from_json).collect::<Result<Vec<_>, _>>()?;
            let root = match roots.len() {
                0 => return Err("anim json: a keyframe has no poses".into()),
                1 => roots.pop().expect("one root"),
                _ => return Err("anim json: several root poses are not supported".into()),
            };
            keys.push(Keyframe { time, name, root });
        }
        keys.sort_by(|a, b| a.time.total_cmp(&b.time));
        let mut markers: Vec<Marker> = match object.get("markers").and_then(|v| v.as_array()) {
            Some(items) => items
                .iter()
                .filter_map(|item| {
                    let item = item.as_object()?;
                    Some(Marker {
                        time: item.get("time")?.as_f64()?,
                        name: item
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("Marker")
                            .to_string(),
                        value: item.get("value").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    })
                })
                .collect(),
            None => Vec::new(),
        };
        markers.sort_by(|a, b| a.time.total_cmp(&b.time));
        let mut curves = curves_from_json(
            object.get("curveAnimation").and_then(|v| v.get("curves")),
            CurveKind::Rotation,
        )?;
        for curve in &mut curves {
            curve.keys.sort_by(|a, b| a.time.total_cmp(&b.time));
        }
        let mut face_tracks = curves_from_json(object.get("faceTracks"), CurveKind::Face)?;
        for track in &mut face_tracks {
            track.keys.sort_by(|a, b| a.time.total_cmp(&b.time));
        }
        Ok(Clip {
            name: text_of("name").unwrap_or_else(|| "Clip".into()),
            fps: num_of("fps", 30.0),
            length: num_of("lengthSeconds", 2.0),
            looped: object.get("loop").and_then(|v| v.as_bool()).unwrap_or(false),
            priority: text_of("priority").unwrap_or_else(|| "Action".into()),
            part_scale: num_of("partScale", 0.5),
            rig: text_of("rig"),
            source: text_of("source"),
            notes: text_of("notes"),
            keys,
            markers,
            curves,
            face_tracks,
        })
    }

    /// The largest numeric difference between two clips' keyframes (times,
    /// weights, positions, eulers, cframes), or an error if their structure
    /// differs. Used to prove a parse -> export round trip.
    pub fn compare(&self, other: &Clip) -> Result<f64, String> {
        if self.keys.len() != other.keys.len() {
            return Err(format!("keyframe count {} != {}", self.keys.len(), other.keys.len()));
        }
        let mut worst = 0.0f64;
        for (i, (a, b)) in self.keys.iter().zip(&other.keys).enumerate() {
            worst = worst.max((a.time - b.time).abs());
            if a.name != b.name {
                return Err(format!("keyframe {i}: name `{}` != `{}`", a.name, b.name));
            }
            compare_pose(&a.root, &b.root, &mut worst)?;
        }
        if self.markers.len() != other.markers.len() {
            return Err(format!("marker count {} != {}", self.markers.len(), other.markers.len()));
        }
        for (a, b) in self.markers.iter().zip(&other.markers) {
            if a.name != b.name {
                return Err(format!("marker `{}` != `{}`", a.name, b.name));
            }
            worst = worst.max((a.time - b.time).abs()).max((a.value - b.value).abs());
        }
        compare_curves(&self.curves, &other.curves, "curve", &mut worst)?;
        compare_curves(&self.face_tracks, &other.face_tracks, "face track", &mut worst)?;
        Ok(worst)
    }
}

fn pose_from_json(value: &serde_json::Value) -> Result<PoseNode, String> {
    let object = value.as_object().ok_or("anim json: a pose must be an object")?;
    let name = object
        .get("name")
        .and_then(|v| v.as_str())
        .ok_or("anim json: a pose needs a `name`")?
        .to_string();
    let read3 = |key: &str| -> [f64; 3] {
        match object.get(key).and_then(|v| v.as_array()) {
            Some(items) if items.len() >= 3 => [
                items[0].as_f64().unwrap_or(0.0),
                items[1].as_f64().unwrap_or(0.0),
                items[2].as_f64().unwrap_or(0.0),
            ],
            _ => [0.0; 3],
        }
    };
    let euler = read3("eulerDeg");
    let position = read3("position");
    let cframe = match object.get("cframe").and_then(|v| v.as_array()) {
        Some(items) if items.len() == 12 => {
            let mut out = [0.0f64; 12];
            for (slot, item) in out.iter_mut().zip(items) {
                *slot = item.as_f64().unwrap_or(0.0);
            }
            out
        }
        _ => euler_to_cframe(euler, position),
    };
    let easing = Easing {
        style: object
            .get("easingStyle")
            .and_then(|v| v.as_str())
            .and_then(EasingStyle::parse)
            .unwrap_or(EasingStyle::Linear),
        direction: object
            .get("easingDirection")
            .and_then(|v| v.as_str())
            .and_then(EasingDirection::parse)
            .unwrap_or(EasingDirection::In),
    };
    let children = match object.get("children").and_then(|v| v.as_array()) {
        Some(items) => items.iter().map(pose_from_json).collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    Ok(PoseNode {
        name,
        weight: object.get("weight").and_then(|v| v.as_f64()).unwrap_or(1.0),
        position,
        euler,
        cframe,
        easing,
        children,
    })
}

/// Parse a `curves` array (a `CurveAnimation`'s or a face track list). A
/// missing array is no curves; `default` is the kind when `type` is absent.
fn curves_from_json(
    value: Option<&serde_json::Value>,
    default: CurveKind,
) -> Result<Vec<Curve>, String> {
    let Some(items) = value.and_then(|v| v.as_array()) else {
        return Ok(Vec::new());
    };
    items.iter().map(|item| curve_from_json(item, default)).collect()
}

fn curve_from_json(value: &serde_json::Value, default: CurveKind) -> Result<Curve, String> {
    let object = value.as_object().ok_or("anim json: a curve must be an object")?;
    let name = object.get("name").and_then(|v| v.as_str()).unwrap_or("Curve").to_string();
    let kind = match object.get("type").and_then(|v| v.as_str()) {
        Some("VectorCurve") => CurveKind::Position,
        Some("FloatCurve") => CurveKind::Face,
        Some("RotationCurve") => CurveKind::Rotation,
        _ => default,
    };
    let keys = match object.get("keys").and_then(|v| v.as_array()) {
        Some(items) => items
            .iter()
            .filter_map(|item| {
                let item = item.as_object()?;
                Some(CurveKey {
                    time: item.get("time")?.as_f64()?,
                    value: item
                        .get("value")?
                        .as_array()?
                        .iter()
                        .filter_map(|v| v.as_f64())
                        .collect(),
                })
            })
            .collect(),
        None => Vec::new(),
    };
    Ok(Curve { name, kind, keys })
}

/// Compare two curve lists (names, kinds, key times and values).
fn compare_curves(a: &[Curve], b: &[Curve], what: &str, worst: &mut f64) -> Result<(), String> {
    if a.len() != b.len() {
        return Err(format!("{what} count {} != {}", a.len(), b.len()));
    }
    for (x, y) in a.iter().zip(b) {
        if x.name != y.name || x.kind != y.kind {
            return Err(format!("{what} `{}` != `{}`", x.name, y.name));
        }
        if x.keys.len() != y.keys.len() {
            return Err(format!("{what} `{}`: {} keys != {}", x.name, x.keys.len(), y.keys.len()));
        }
        for (k, l) in x.keys.iter().zip(&y.keys) {
            *worst = worst.max((k.time - l.time).abs());
            for (v, w) in k.value.iter().zip(&l.value) {
                *worst = worst.max((v - w).abs());
            }
        }
    }
    Ok(())
}

fn compare_pose(a: &PoseNode, b: &PoseNode, worst: &mut f64) -> Result<(), String> {
    if a.name != b.name {
        return Err(format!("pose `{}` != `{}`", a.name, b.name));
    }
    *worst = worst.max((a.weight - b.weight).abs());
    for (x, y) in a.position.iter().zip(&b.position) {
        *worst = worst.max((x - y).abs());
    }
    for (x, y) in a.euler.iter().zip(&b.euler) {
        *worst = worst.max((x - y).abs());
    }
    for (x, y) in a.cframe.iter().zip(&b.cframe) {
        *worst = worst.max((x - y).abs());
    }
    if a.easing != b.easing {
        return Err(format!("pose `{}`: easing differs", a.name));
    }
    if a.children.len() != b.children.len() {
        return Err(format!(
            "pose `{}`: {} children != {}",
            a.name,
            a.children.len(),
            b.children.len()
        ));
    }
    for (x, y) in a.children.iter().zip(&b.children) {
        compare_pose(x, y, worst)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Clip {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("clip_wave_walk_idle.json");
        Clip::from_json(&std::fs::read_to_string(path).expect("the Studio clip fixture")).unwrap()
    }

    #[test]
    fn r6_has_the_six_motors_and_the_studio_part_tree() {
        let rig = Rig::r6();
        assert_eq!(rig.name, "R6");
        assert_eq!(rig.joints.len(), 6);
        assert_eq!(rig.parts.len(), 6);
        let names = rig.joint_names();
        assert_eq!(
            names,
            ["RootJoint", "Neck", "Left Shoulder", "Right Shoulder", "Left Hip", "Right Hip"]
        );
        // The pose tree is the one the real clip has: HRP -> Torso -> 5 parts.
        let tree = rig.pose_tree();
        assert_eq!(tree.name, "HumanoidRootPart");
        assert_eq!(tree.children.len(), 1);
        let torso = &tree.children[0];
        assert_eq!(torso.name, "Torso");
        let children: Vec<&str> = torso.children.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(children, ["Head", "Left Arm", "Right Arm", "Left Leg", "Right Leg"]);
    }

    #[test]
    fn r15_has_the_fifteen_motors() {
        let rig = Rig::r15();
        assert_eq!(rig.name, "R15");
        assert_eq!(rig.joints.len(), 15);
        assert_eq!(rig.parts.len(), 15);
        let names = rig.joint_names();
        for expected in [
            "Root", "Waist", "Neck", "LeftShoulder", "LeftElbow", "LeftWrist",
            "RightShoulder", "RightElbow", "RightWrist", "LeftHip", "LeftKnee",
            "LeftAnkle", "RightHip", "RightKnee", "RightAnkle",
        ] {
            assert!(names.iter().any(|n| n == expected), "missing {expected}");
        }
        // Every part is a child of exactly one node and the tree has 16 nodes
        // (HRP + 15 parts).
        let mut count = 0;
        rig.pose_tree().walk(&mut |_| count += 1);
        assert_eq!(count, 16);
    }

    #[test]
    fn r15_carries_the_real_avatar_proportions() {
        // From Studio's own R15 rig (morpherEditorR15.rbxmx), to 1e-4 studs.
        let rig = Rig::r15();
        let find = |name: &str| rig.parts.iter().find(|p| p.name == name).unwrap();
        assert_eq!(find("Head").size, [2.0, 1.0, 1.0]);
        assert_eq!(find("UpperTorso").size, [2.0, 1.568, 1.0]);
        assert_eq!(find("LowerTorso").size, [2.0, 0.3921, 1.0]);
        assert_eq!(find("LeftUpperArm").size, [1.0, 1.1453, 1.0]);
        assert_eq!(find("LeftHand").size, [1.0, 0.294, 1.0]);
        let close = |a: [f64; 3], b: [f64; 3]| {
            (0..3).all(|i| (a[i] - b[i]).abs() < 1e-4)
        };
        assert!(close(find("Head").center, [0.0, 2.117, 0.0]), "{:?}", find("Head").center);
        assert!(close(find("LeftUpperArm").center, [-1.5, 0.9983, 0.0]));
        assert!(close(find("LeftFoot").center, [-0.5, -2.156, 0.0]));
        // The parts meet: UpperTorso's bottom is LowerTorso's top.
        let waist = find("LowerTorso").center[1] + find("LowerTorso").size[1] / 2.0;
        let torso_bottom = find("UpperTorso").center[1] - find("UpperTorso").size[1] / 2.0;
        assert!((waist - torso_bottom).abs() < 1e-3, "{waist} != {torso_bottom}");
        // The real R15 is about as tall as R6: 4.92 studs, head top to feet.
        let top = find("Head").center[1] + find("Head").size[1] / 2.0;
        let bottom = find("LeftFoot").center[1] - find("LeftFoot").size[1] / 2.0;
        assert!((top - bottom - 4.92).abs() < 1e-3, "height {}", top - bottom);
        // The tree is Studio's: torso chain in the middle, limbs off it.
        let tree = rig.pose_tree();
        let lower = tree.find("LowerTorso").unwrap();
        let children: Vec<&str> = lower.children.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(children, ["UpperTorso", "LeftUpperLeg", "RightUpperLeg"]);
        let upper = tree.find("UpperTorso").unwrap();
        let children: Vec<&str> = upper.children.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(children, ["Head", "LeftUpperArm", "RightUpperArm"]);
    }

    #[test]
    fn joint_names_resolve_with_or_without_spaces() {
        let rig = Rig::r6();
        assert_eq!(rig.resolve_joint("LeftShoulder"), rig.resolve_joint("Left Shoulder"));
        assert_eq!(rig.resolve_joint("left shoulder"), rig.resolve_joint("LeftShoulder"));
        assert_eq!(rig.resolve_joint("Left Arm"), rig.resolve_joint("Left Shoulder"));
        assert_eq!(rig.resolve_joint("Root"), rig.resolve_joint("RootJoint"));
        assert_eq!(rig.resolve_joint("nope"), None);
    }

    #[test]
    fn every_easing_hits_both_endpoints() {
        for style in EASING_STYLES {
            let style = EasingStyle::parse(style).unwrap();
            for direction in EASING_DIRECTIONS {
                let easing = Easing { style, direction: EasingDirection::parse(direction).unwrap() };
                let label = format!("{style:?} {direction}");
                assert_eq!(easing.sample(0.0), 0.0, "{label}");
                assert_eq!(easing.sample(1.0), 1.0, "{label}");
                // Outside 0..1 it clamps.
                assert_eq!(easing.sample(-2.0), 0.0, "{label}");
                assert_eq!(easing.sample(3.0), 1.0, "{label}");
            }
        }
    }

    #[test]
    fn the_smooth_easings_are_monotonic() {
        for style in EASING_STYLES {
            let style = EasingStyle::parse(style).unwrap();
            if !style.monotone() {
                continue;
            }
            for direction in EASING_DIRECTIONS {
                let easing =
                    Easing { style, direction: EasingDirection::parse(direction).unwrap() };
                let mut last = 0.0;
                for i in 0..=200 {
                    let value = easing.sample(i as f64 / 200.0);
                    assert!(
                        value >= last - 1e-12,
                        "{style:?} {direction} went backwards at {i}: {value} < {last}"
                    );
                    last = value;
                }
            }
        }
    }

    #[test]
    fn back_and_elastic_overshoot_by_design() {
        let back_out = Easing { style: EasingStyle::Back, direction: EasingDirection::Out };
        let elastic_out = Easing { style: EasingStyle::Elastic, direction: EasingDirection::Out };
        for easing in [back_out, elastic_out] {
            assert!((0..=100).any(|i| easing.sample(i as f64 / 100.0) > 1.0), "{easing:?}");
        }
        // Bounce stays in 0..1 but is not monotonic.
        let bounce = Easing { style: EasingStyle::Bounce, direction: EasingDirection::Out };
        let values: Vec<f64> = (0..=100).map(|i| bounce.sample(i as f64 / 100.0)).collect();
        assert!(values.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(values.windows(2).any(|w| w[1] < w[0]), "bounce should come back down");
    }

    #[test]
    fn euler_and_cframe_agree() {
        for euler in [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [30.0, -20.0, 10.0], [-90.0, 0.0, 14.0]] {
            let cframe = euler_to_cframe(euler, [0.0; 3]);
            // The cframe's rotation is the euler matrix.
            let matrix = cframe_matrix(&cframe);
            let expected = euler_matrix(euler);
            for r in 0..3 {
                for c in 0..3 {
                    assert!(
                        (matrix[r][c] - expected[r][c]).abs() < 1e-12,
                        "{euler:?} [{r}][{c}]: {} != {}",
                        matrix[r][c],
                        expected[r][c]
                    );
                }
            }
            // And euler -> quat -> euler comes back.
            let back = quat_to_euler(euler_to_quat(euler));
            for axis in 0..3 {
                assert!(
                    (back[axis] - euler[axis]).abs() < 1e-4,
                    "{euler:?} -> {back:?}"
                );
            }
        }
    }

    #[test]
    fn pose_keys_interpolate_and_clamp() {
        let mut clip = Clip::new();
        let key = clip.key_mut(0.0, Some(PoseNode::identity("HumanoidRootPart")), None);
        key.root.children.push(PoseNode::identity("Limb"));
        key.root.find_mut("Limb").unwrap().set_euler([0.0, 0.0, 0.0], Easing::LINEAR);
        let key = clip.key_mut(1.0, Some(PoseNode::identity("HumanoidRootPart")), None);
        key.root.children.push(PoseNode::identity("Limb"));
        key.root.find_mut("Limb").unwrap().set_euler([90.0, 0.0, 0.0], Easing::LINEAR);

        // Before the first key and after the last: clamped.
        assert_eq!(clip.sample_euler("Limb", -1.0), [0.0, 0.0, 0.0]);
        let end = clip.sample_euler("Limb", 5.0);
        assert!((end[0] - 90.0).abs() < 1e-4, "{end:?}");
        // Halfway, slerp gives half the rotation.
        let mid = clip.sample_euler("Limb", 0.5);
        assert!((mid[0] - 45.0).abs() < 1e-4, "{mid:?}");
        // An unposed part stays identity.
        assert_eq!(clip.sample_quat("Torso", 0.5), Quat::IDENTITY);
        // No keys at all is identity.
        assert_eq!(Clip::new().sample_quat("Head", 0.3), Quat::IDENTITY);
    }

    #[test]
    fn easing_reshapes_the_interpolation() {
        let mut clip = Clip::new();
        let mut tree = PoseNode::identity("HumanoidRootPart");
        tree.children.push(PoseNode::identity("Limb"));
        let key = clip.key_mut(0.0, Some(tree.clone()), None);
        key.root.find_mut("Limb").unwrap().set_euler([0.0; 3], Easing::LINEAR);
        let key = clip.key_mut(1.0, Some(tree), None);
        key.root.find_mut("Limb").unwrap().set_euler(
            [80.0, 0.0, 0.0],
            Easing { style: EasingStyle::Quad, direction: EasingDirection::In },
        );
        // Quad In at 0.5 is 0.25, so about a quarter of the rotation.
        let mid = clip.sample_euler("Limb", 0.5);
        assert!((mid[0] - 20.0).abs() < 1e-3, "{mid:?}");
    }

    #[test]
    fn the_rest_pose_puts_every_part_at_its_table_centre() {
        for rig in [Rig::r6(), Rig::r15()] {
            let world = rig.world_transforms(&|_| Quat::IDENTITY);
            for part in &rig.parts {
                let centre = world[&part.name].transform_point3(Vec3::ZERO);
                let expected = Vec3::new(
                    part.center[0] as f32,
                    part.center[1] as f32,
                    part.center[2] as f32,
                );
                assert!(
                    (centre - expected).length() < 1e-5,
                    "{} {}: {centre:?} != {expected:?}",
                    rig.name,
                    part.name
                );
                assert!(rig.joint_driving(&part.name).is_some(), "{} has no joint", part.name);
            }
        }
    }

    #[test]
    fn a_shoulder_pose_rotates_about_the_shoulder_pivot() {
        let rig = Rig::r6();
        let rest = rig.world_transforms(&|_| Quat::IDENTITY);
        let posed = rig.world_transforms(&|part| {
            if part == "Right Arm" {
                euler_to_quat([-90.0, 0.0, 0.0])
            } else {
                Quat::IDENTITY
            }
        });
        let pivot = rest["Torso"].transform_point3(Vec3::new(1.0, 0.5, 0.0));
        let centre_rest = rest["Right Arm"].transform_point3(Vec3::ZERO);
        let centre_posed = posed["Right Arm"].transform_point3(Vec3::ZERO);
        // The arm spins around the shoulder: its centre keeps its distance
        // from the pivot (the rotation is about the pivot, not the origin).
        let distance = |p: Vec3| (p - pivot).length();
        assert!((distance(centre_rest) - distance(centre_posed)).abs() < 1e-4);
        assert!((centre_rest - centre_posed).length() > 0.1, "the arm should move");
        // And the head, unposed, stays exactly put.
        assert_eq!(rest["Head"], posed["Head"]);
    }

    #[test]
    fn the_studio_clip_round_trips_within_1e_6() {
        let original = fixture();
        assert_eq!(original.name, "ClipWaveWalkIdle");
        assert_eq!(original.fps, 30.0);
        assert_eq!(original.length, 3.2);
        assert_eq!(original.priority, "Action");
        assert_eq!(original.part_scale, 0.5);
        assert_eq!(original.keys.len(), 11);
        assert_eq!(original.rig.as_deref(), Some("R6"));

        let text = original.to_json();
        let reparsed = Clip::from_json(&text).expect("our own export parses");
        let worst = original.compare(&reparsed).expect("same structure");
        assert!(worst <= 1e-6, "round-trip delta {worst}");
        // The real clip's numbers survive exactly.
        assert_eq!(worst, 0.0, "round-trip delta {worst}");

        // And the pose tree really is HRP -> Torso -> 5 parts.
        let first = &original.keys[0];
        assert_eq!(first.root.name, "HumanoidRootPart");
        assert_eq!(first.root.children.len(), 1);
        assert_eq!(first.root.children[0].children.len(), 5);

        // A second export is byte-identical (the format is deterministic).
        assert_eq!(text, reparsed.to_json());
    }

    #[test]
    fn export_schema_carries_the_roblox_fields() {
        let mut clip = Clip::new();
        clip.name = "Test".into();
        clip.rig = Some("R6".into());
        clip.fps = 24.0;
        clip.length = 1.5;
        clip.looped = true;
        clip.priority = "Movement".into();
        let mut tree = Rig::r6().pose_tree();
        tree.find_mut("Head").unwrap().set_euler(
            [10.0, 0.0, -5.0],
            Easing { style: EasingStyle::Sine, direction: EasingDirection::InOut },
        );
        clip.key_mut(0.25, Some(tree), Some("Wave".into()));

        let value: serde_json::Value = serde_json::from_str(&clip.to_json()).unwrap();
        assert_eq!(value["name"], "Test");
        assert_eq!(value["fps"], 24.0);
        assert_eq!(value["lengthSeconds"], 1.5);
        assert_eq!(value["loop"], true);
        assert_eq!(value["priority"], "Movement");
        assert_eq!(value["partScale"], 0.5);
        let key = &value["keyframes"][0];
        assert_eq!(key["time"], 0.25);
        assert_eq!(key["name"], "Wave");
        let head = &key["poses"][0]["children"][0]["children"][0];
        assert_eq!(head["name"], "Head");
        let euler: Vec<f64> =
            head["eulerDeg"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!(euler, [10.0, 0.0, -5.0]);
        assert_eq!(head["easingStyle"], "Sine");
        assert_eq!(head["easingDirection"], "InOut");
        assert_eq!(head["cframe"].as_array().unwrap().len(), 12);
        // The cframe is the euler as [pos, X, Y, Look].
        let expected = euler_to_cframe([10.0, 0.0, -5.0], [0.0; 3]);
        let written: Vec<f64> =
            head["cframe"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        for (a, b) in written.iter().zip(&expected) {
            assert!((a - b).abs() <= 1e-12);
        }
    }

    #[test]
    fn pose_positions_interpolate_and_clamp() {
        let mut clip = Clip::new();
        let mut tree = PoseNode::identity("HumanoidRootPart");
        tree.children.push(PoseNode::identity("Limb"));
        let key = clip.key_mut(0.0, Some(tree.clone()), None);
        key.root.find_mut("Limb").unwrap().set_pose([0.0; 3], [0.0; 3], Easing::LINEAR);
        let key = clip.key_mut(1.0, Some(tree), None);
        key.root.find_mut("Limb").unwrap().set_pose([0.0; 3], [2.0, 4.0, 6.0], Easing::LINEAR);

        // Clamped outside, linear in between, and the cframe follows.
        assert_eq!(clip.sample_position("Limb", -1.0), [0.0; 3]);
        assert_eq!(clip.sample_position("Limb", 2.0), [2.0, 4.0, 6.0]);
        assert_eq!(clip.sample_position("Limb", 0.5), [1.0, 2.0, 3.0]);
        let node = clip.keys[1].pose("Limb").unwrap();
        assert_eq!(&node.cframe[0..3], &[2.0, 4.0, 6.0]);
        // An unposed part and an empty clip stay at the origin.
        assert_eq!(clip.sample_position("Head", 0.5), [0.0; 3]);
        assert_eq!(Clip::new().sample_position("Head", 0.3), [0.0; 3]);

        // The key easing reshapes the position too.
        let mut clip = Clip::new();
        let mut tree = PoseNode::identity("HumanoidRootPart");
        tree.children.push(PoseNode::identity("Limb"));
        let key = clip.key_mut(0.0, Some(tree.clone()), None);
        key.root.find_mut("Limb").unwrap().set_position([0.0; 3], Easing::LINEAR);
        let key = clip.key_mut(1.0, Some(tree), None);
        key.root.find_mut("Limb").unwrap().set_position(
            [8.0, 0.0, 0.0],
            Easing { style: EasingStyle::Quad, direction: EasingDirection::In },
        );
        let mid = clip.sample_position("Limb", 0.5);
        assert!((mid[0] - 2.0).abs() < 1e-9, "Quad In at 0.5 is 0.25: {mid:?}");
    }

    #[test]
    fn curves_override_the_pose_keys() {
        let mut clip = Clip::new();
        let mut tree = PoseNode::identity("HumanoidRootPart");
        tree.children.push(PoseNode::identity("Limb"));
        let key = clip.key_mut(0.0, Some(tree.clone()), None);
        key.root.find_mut("Limb").unwrap().set_pose([0.0; 3], [0.0; 3], Easing::LINEAR);
        let key = clip.key_mut(1.0, Some(tree), None);
        key.root.find_mut("Limb").unwrap().set_pose([30.0, 0.0, 0.0], [1.0, 0.0, 0.0], Easing::LINEAR);
        // Without curves the pose keys sample.
        assert!((clip.sample_euler("Limb", 0.5)[0] - 15.0).abs() < 1e-3);

        // A rotation curve (identity -> 90 deg about Z) wins over the euler.
        let curve = clip.curve_mut("Limb", CurveKind::Rotation);
        curve.key_mut(0.0).value = vec![0.0, 0.0, 0.0, 1.0];
        let half = Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
        curve.key_mut(1.0).value = vec![half.x as f64, half.y as f64, half.z as f64, half.w as f64];
        let mid = clip.sample_euler("Limb", 0.5);
        assert!(mid[2].abs() > 1.0, "the curve's 45 deg should beat the pose's 15: {mid:?}");
        assert!((mid[2].abs() - 22.5).abs() < 1e-3, "{mid:?}");

        // A position curve wins over the pose position.
        let curve = clip.curve_mut("Limb", CurveKind::Position);
        curve.key_mut(0.0).value = vec![0.0, 0.0, 0.0];
        curve.key_mut(1.0).value = vec![4.0, 0.0, 0.0];
        assert_eq!(clip.sample_position("Limb", 0.5), [2.0, 0.0, 0.0]);
    }

    #[test]
    fn markers_curves_and_face_tracks_round_trip() {
        let mut clip = Clip::new();
        clip.name = "Tracks".into();
        clip.fps = 24.0;
        clip.rig = Some("R15".into());
        clip.add_marker(0.5, "footstep", 2.0);
        clip.add_marker(0.1, "jump", 0.0);
        let curve = clip.curve_mut("LeftUpperArm", CurveKind::Rotation);
        curve.key_mut(0.0).value = vec![0.0, 0.0, 0.0, 1.0];
        curve.key_mut(0.5).value = vec![0.0, 0.0, 0.3827, 0.9239];
        let curve = clip.curve_mut("LowerTorso", CurveKind::Position);
        curve.key_mut(0.0).value = vec![0.0, 0.0, 0.0];
        curve.key_mut(1.0).value = vec![0.0, 1.5, 0.0];
        clip.face_mut("JawDrop").key_mut(0.25).value = vec![0.5];

        // Markers are kept sorted.
        let times: Vec<f64> = clip.markers.iter().map(|m| m.time).collect();
        assert_eq!(times, [0.1, 0.5]);

        let text = clip.to_json();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["markers"][1]["name"], "footstep");
        assert_eq!(value["markers"][1]["value"], 2.0);
        assert_eq!(value["curveAnimation"]["frameRate"], 24.0);
        assert_eq!(value["curveAnimation"]["curves"][0]["type"], "RotationCurve");
        assert_eq!(value["curveAnimation"]["curves"][1]["type"], "VectorCurve");
        assert_eq!(value["faceTracks"][0]["name"], "JawDrop");

        let back = Clip::from_json(&text).expect("our own export parses");
        assert_eq!(back.compare(&clip).expect("same structure"), 0.0);
        assert_eq!(text, back.to_json());

        // Rotation curves sample as quaternions, face tracks as floats.
        assert!(back.curve("LeftUpperArm", CurveKind::Rotation).is_some());
        let q = back.curve("LeftUpperArm", CurveKind::Rotation).unwrap().sample_quat(0.25).unwrap();
        assert!((q.length() - 1.0).abs() < 1e-6);
        assert_eq!(back.face_tracks[0].sample(0.25), Some(vec![0.5]));

        // A clip without them writes none of the sections.
        let plain = Clip::new();
        let text = plain.to_json();
        for section in ["markers", "curveAnimation", "faceTracks"] {
            assert!(!text.contains(section), "{section} in {text}");
        }
    }

    #[test]
    fn world_transforms_applies_a_pose_translation() {
        let rig = Rig::r15();
        let rest = rig.world_transforms(&|_| Quat::IDENTITY);
        // Raise the lower torso one stud: the whole upper body follows.
        let posed = rig.world_transforms_posed(&|part| {
            if part == "LowerTorso" {
                PoseTransform::new(Quat::IDENTITY, Vec3::new(0.0, 1.0, 0.0))
            } else {
                PoseTransform::IDENTITY
            }
        });
        let y = |world: &HashMap<String, Mat4>, part: &str| world[part].transform_point3(Vec3::ZERO).y;
        assert_eq!(y(&posed, "LowerTorso"), y(&rest, "LowerTorso") + 1.0);
        assert_eq!(y(&posed, "Head"), y(&rest, "Head") + 1.0);
        // A child below the moved joint stays put: the legs hang off the
        // lower torso, so they move too, but the root does not.
        assert_eq!(y(&posed, "HumanoidRootPart"), 0.0);
        // The old closure form still means no translation.
        let quat_only = rig.world_transforms(&|_| Quat::IDENTITY);
        assert_eq!(y(&quat_only, "Head"), y(&rest, "Head"));
    }

    #[test]
    fn imported_keys_sample_like_the_source() {
        let clip = fixture();
        // Between WalkA (2.0 s) and WalkB (2.4 s) the torso goes 4 -> 4 deg
        // and the arms 25 -> -25, so the midpoint is the slerp midpoint.
        let torso = clip.sample_euler("Torso", 2.2);
        assert!((torso[0] - 4.0).abs() < 1e-3, "{torso:?}");
        let arm = clip.sample_euler("Right Arm", 2.2);
        assert!(arm[2].abs() < 1e-3, "the arm passes through 0 at the midpoint: {arm:?}");
        // Key times reproduce the key values.
        let at_walk = clip.sample_euler("Right Arm", 2.0);
        assert!((at_walk[2] - 25.0).abs() < 1e-3, "{at_walk:?}");
    }
}
