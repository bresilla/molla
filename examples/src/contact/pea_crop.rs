//! Pea pods for the harvest scenes: two half shells held by a seam, with loose peas inside.

use crate::harness::prelude::*;
use crate::render::draw::Camera;
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc, JointDesc};
use molla_sim::{BodyParams, ColliderMass, MassProperties};
use std::collections::{BTreeMap, VecDeque};

/// Half length, half thickness and half width of a closed pod (m).
pub const POD: Vec3 = Vec3::new(0.0276, 0.0051, 0.01215);
pub const PEAS: usize = 5;
pub const PEA_RADIUS: f64 = 0.003885;
pub const PEA_MASS: f64 = 4.106e-4;
pub const SHELL_MASS: f64 = 0.001;
const WALL: f64 = 0.0005;
const RIM: f64 = 0.00005;
/// Distance of a half shell's body origin from the seam plane (m).
const ORIGIN: f64 = 0.003;
/// Time over which the load on a seam is averaged (s).
pub const HOLD: f64 = 1e-4;

/// Contact law and friction shared by crop and tools.
#[derive(Clone, Copy)]
pub struct Stuff {
    pub stiffness: f64,
    pub damping: f64,
    pub friction: f64,
}

pub fn shape(
    world: &mut RigidWorld,
    on: BodyHandle,
    geometry: ColliderGeometry,
    pose: Transform,
    stuff: Stuff,
) -> Result<()> {
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(on);
    desc.pose = pose;
    desc.friction = stuff.friction;
    desc.mass = ColliderMass::Mass(0.0);
    desc.contact_material.stiffness = stuff.stiffness;
    desc.contact_material.damping = stuff.damping;
    world.scene.insert_collider(desc)?;
    Ok(())
}

pub fn slab(
    world: &mut RigidWorld,
    on: BodyHandle,
    pose: Transform,
    half: Vec3,
    stuff: Stuff,
) -> Result<()> {
    let geometry = ColliderGeometry::Cuboid { half_extents: half };
    shape(world, on, geometry, pose, stuff)
}

/// Body that keeps the velocity it is given.
pub fn driven(
    world: &mut RigidWorld,
    pose: Transform,
    linear: Vec3,
    angular: Vec3,
) -> Result<BodyHandle> {
    let body = world.scene.insert_body(BodyDesc {
        kind: BodyKind::Kinematic,
        params: BodyParams::new().with_pose(pose),
        additional_mass: None::<MassProperties>,
        ..Default::default()
    })?;
    let still = Some(SpatialVector::ZERO);
    world.scene.set_kinematic_acceleration(body, still)?;
    let velocity = SpatialVector::new(linear, angular);
    world.scene.set_body_velocity(body, velocity)?;
    Ok(body)
}

/// Half shell on the side `s` of the seam plane of `pose`: a floor and four rims.
pub fn half_shell(
    world: &mut RigidWorld,
    pose: Transform,
    s: f64,
    stuff: Stuff,
) -> Result<BodyHandle> {
    let at = pose.compose(&Transform::from_translation(Vec3::Y * s * ORIGIN));
    let outline = Vec3::new(POD.x, 0.5 * POD.y, POD.z);
    let inertia = rigid::box_inertia(SHELL_MASS, outline);
    let body = rigid::body(world, at, SHELL_MASS, inertia)?;
    for (centre, half) in shell_parts(s) {
        let pose = Transform::from_translation(centre);
        slab(world, body, pose, half, stuff)?;
    }
    Ok(body)
}

/// Centres and half extents of the five plates of a half shell in its body frame.
fn shell_parts(s: f64) -> [(Vec3, Vec3); 5] {
    let floor = Vec3::Y * s * (POD.y - WALL - ORIGIN);
    let (low, high) = (RIM, POD.y - 2.0 * WALL);
    let (mid, tall) = (s * (0.5 * (low + high) - ORIGIN), 0.5 * (high - low));
    let end = Vec3::new(WALL, tall, POD.z);
    let side = Vec3::new(POD.x - 2.0 * WALL, tall, WALL);
    let at = |x: f64, z: f64| Vec3::new(x, mid, z);
    [
        (floor, Vec3::new(POD.x, WALL, POD.z)),
        (at(WALL - POD.x, 0.0), end),
        (at(POD.x - WALL, 0.0), end),
        (at(0.0, WALL - POD.z), side),
        (at(0.0, POD.z - WALL), side),
    ]
}

pub fn pea(world: &mut RigidWorld, at: Vec3, stuff: Stuff) -> Result<BodyHandle> {
    let inertia = rigid::ball_inertia(PEA_MASS, PEA_RADIUS);
    let body = rigid::body(world, Transform::from_translation(at), PEA_MASS, inertia)?;
    let geometry = ColliderGeometry::Ball { radius: PEA_RADIUS };
    shape(world, body, geometry, Transform::IDENTITY, stuff)?;
    Ok(body)
}

pub struct Pod {
    pub halves: [BodyHandle; 2],
    pub seam: JointHandle,
    pub peas: Vec<BodyHandle>,
    pub opened: Option<Opening>,
    /// Time until which the pod is held in place (s).
    held: Option<f64>,
    loads: VecDeque<Vec3>,
    /// Last time a tool, or a pod pressed by a tool, touched this pod.
    touched: f64,
}

#[derive(Clone, Copy)]
pub struct Opening {
    /// Average load on the seam when it opened (N).
    pub load: f64,
    pub touched: bool,
}

#[derive(Clone, Copy)]
enum Role {
    Tool,
    Shell(usize),
    Pea(usize),
}

/// Pods and the tools that work on them in one world.
pub struct Crop {
    pub world: RigidWorld,
    pub pods: Vec<Pod>,
    pub time: f64,
    /// Average seam load at which a pod opens (N).
    pub strength: f64,
    /// Opens every seam at this time, whatever its load.
    pub timer: Option<f64>,
    /// Largest contact load so far on each pea (N).
    pub pea_loads: Vec<f64>,
    /// Deepest overlap so far of a shell, and of a pea away from shells (m).
    pub overlap: [f64; 2],
    roles: BTreeMap<BodyHandle, Role>,
    pub deep: BTreeMap<String, [f64; 4]>,
}

impl Crop {
    pub fn new(strength: f64) -> Result<Self> {
        let mut world = RigidWorld::new()?;
        world.set_reaction_readout(true)?;
        world.solver.substeps = 1;
        world.solver.contact_impacts = false;
        Ok(Self {
            world,
            pods: Vec::new(),
            time: 0.0,
            strength,
            timer: None,
            pea_loads: Vec::new(),
            overlap: [0.0; 2],
            roles: BTreeMap::new(),
            deep: BTreeMap::new(),
        })
    }

    pub fn tool(&mut self, body: BodyHandle) {
        self.roles.insert(body, Role::Tool);
    }

    pub fn pod(&mut self, pose: Transform, shell: Stuff, inner: Stuff) -> Result<()> {
        let world = &mut self.world;
        let halves = [
            half_shell(world, pose, -1.0, shell)?,
            half_shell(world, pose, 1.0, shell)?,
        ];
        let anchor = |s: f64| Transform::from_translation(Vec3::Y * -s * ORIGIN);
        let seam = world.scene.insert_joint(JointDesc {
            parent: Some(halves[0]),
            child: halves[1],
            kind: JointType::Fixed,
            frame_parent: anchor(-1.0),
            frame_child: anchor(1.0),
            axis: Vec3::Y,
        })?;
        let mut peas = Vec::new();
        for i in 0..PEAS {
            let x = (i as f64 - 0.5 * (PEAS - 1) as f64) * 0.0085;
            peas.push(pea(world, pose.transform_point(Vec3::X * x), inner)?);
        }
        for half in halves {
            self.roles.insert(half, Role::Shell(self.pods.len()));
        }
        for &p in &peas {
            self.roles.insert(p, Role::Pea(self.pea_loads.len()));
            self.pea_loads.push(0.0);
        }
        self.pods.push(Pod {
            halves,
            seam,
            peas,
            opened: None,
            held: None,
            loads: VecDeque::new(),
            touched: f64::NEG_INFINITY,
        });
        Ok(())
    }

    /// Hold the last pod where it is until the time `until`.
    pub fn hold(&mut self, until: f64) -> Result<()> {
        if let Some(pod) = self.pods.last_mut() {
            for &body in pod.peas.iter().chain([&pod.halves[0]]) {
                self.world.scene.set_body_kind(body, BodyKind::Fixed)?;
            }
            pod.held = Some(until);
        }
        Ok(())
    }

    fn let_go(&mut self) -> Result<()> {
        let due = |pod: &&mut Pod| pod.held.is_some_and(|t| self.time >= t);
        for pod in self.pods.iter_mut().filter(due) {
            for &body in pod.peas.iter().chain(&pod.halves) {
                self.world.scene.set_body_kind(body, BodyKind::Dynamic)?;
            }
            pod.held = None;
        }
        Ok(())
    }

    pub fn step(&mut self, dt: f64) -> Result<()> {
        self.let_go()?;
        self.world.step(dt)?;
        self.time += dt;
        self.read_contacts();
        self.open_seams(dt)
    }

    /// Pea loads, overlaps, and which pods are pressed by a tool, directly or through pods.
    fn read_contacts(&mut self) {
        let mut pressed = vec![false; self.pods.len()];
        let mut links = Vec::new();
        for pair in self.world.contact_pairs() {
            let force: f64 = pair.points.iter().map(|p| p.normal_force).sum();
            let depths = pair.points.iter().map(|p| p.penetration);
            let deepest = depths.fold(0.0, f64::max);
            let role = |b: Option<BodyHandle>| b.and_then(|b| self.roles.get(&b).copied());
            let pair = [role(pair.bodies[0]), role(pair.bodies[1])];
            let shell = pair.iter().flatten().any(|r| matches!(r, Role::Shell(_)));
            let pea = pair.iter().flatten().any(|r| matches!(r, Role::Pea(_)));
            if deepest > if shell { 5e-4 } else { 7.8e-4 } {
                let name = |r: &Option<Role>| match r {
                    Some(Role::Tool) => "tool",
                    Some(Role::Shell(_)) => "shell",
                    Some(Role::Pea(_)) => "pea",
                    None => "frame",
                };
                let key = format!("{} in {}", name(&pair[0]), name(&pair[1]));
                let seen = self.deep.entry(key).or_insert([self.time, 0.0, 0.0, 0.0]);
                seen[1] = seen[1].max(deepest * 1e3);
                seen[2] = seen[2].max(force);
                seen[3] += 1.0;
            }
            if shell {
                self.overlap[0] = self.overlap[0].max(deepest);
            } else if pea {
                self.overlap[1] = self.overlap[1].max(deepest);
            }
            if force <= 0.0 {
                continue;
            }
            for r in pair.iter().flatten() {
                if let Role::Pea(i) = r {
                    self.pea_loads[*i] = self.pea_loads[*i].max(force);
                }
            }
            match pair {
                [Some(Role::Shell(i)), Some(Role::Tool)]
                | [Some(Role::Tool), Some(Role::Shell(i))] => pressed[i] = true,
                [Some(Role::Shell(i)), Some(Role::Shell(j))] if i != j => links.push((i, j)),
                _ => {}
            }
        }
        let mut spreading = true;
        while spreading {
            spreading = false;
            for &(i, j) in &links {
                if pressed[i] != pressed[j] {
                    (pressed[i], pressed[j]) = (true, true);
                    spreading = true;
                }
            }
        }
        for (pod, _) in self.pods.iter_mut().zip(pressed).filter(|(_, p)| *p) {
            pod.touched = self.time;
        }
    }

    /// Open every seam whose load, averaged over [`HOLD`], reaches the strength.
    fn open_seams(&mut self, dt: f64) -> Result<()> {
        let steps = (HOLD / dt).round().max(1.0) as usize;
        let due = self.timer.is_some_and(|t| self.time >= t);
        let mut torn = Vec::new();
        for pod in self.pods.iter_mut().filter(|p| p.opened.is_none()) {
            let Some(reaction) = self.world.joint_reaction(pod.seam) else {
                continue;
            };
            let turn = self.world.scene.body_pose(pod.halves[1])?.rotation;
            pod.loads.push_back(turn.inverse() * reaction.child.linear);
            if pod.loads.len() > steps {
                pod.loads.pop_front();
            }
            let sum = pod.loads.iter().fold(Vec3::ZERO, |sum, &f| sum + f);
            let load = sum.length() / steps as f64;
            if load >= self.strength || due {
                pod.opened = Some(Opening {
                    load,
                    touched: self.time - pod.touched <= HOLD,
                });
                torn.push(pod.seam);
            }
        }
        self.world.scene.break_joints(&torn)?;
        Ok(())
    }

    pub fn opened(&self) -> usize {
        self.pods.iter().filter(|p| p.opened.is_some()).count()
    }
}

pub const PEA_GREEN: Color32 = Color32::from_rgb(38, 165, 75);

/// Draw a half shell as a rounded boat within the outline of its plates.
pub fn draw_shell(canvas: &mut Canvas, pose: Transform, s: f64, colour: Color32) {
    const AROUND: usize = 28;
    const LEVELS: [f64; 6] = [0.3, 0.6, 0.8, 0.92, 0.98, 1.0];
    let round = |v: f64| v.signum() * v.abs().powf(0.6);
    let place = |u: f64, i: usize| {
        let (sin, cos) = (i as f64 * std::f64::consts::TAU / AROUND as f64).sin_cos();
        let depth = POD.y * (1.0 - u.powi(8)).max(0.0).sqrt();
        let at = Vec3::new(
            POD.x * u * round(cos),
            s * (depth - ORIGIN),
            POD.z * u * round(sin),
        );
        pose.transform_point(at)
    };
    let mut points = vec![place(0.0, 0)];
    let mut triangles = Vec::new();
    for (level, u) in LEVELS.into_iter().enumerate() {
        points.extend((0..AROUND).map(|i| place(u, i)));
        for i in 0..AROUND {
            let ring = |level: usize, i: usize| 1 + level * AROUND + i % AROUND;
            if level == 0 {
                triangles.push([0, ring(0, i), ring(0, i + 1)]);
            } else {
                let (a, b) = (ring(level - 1, i), ring(level - 1, i + 1));
                let (c, d) = (ring(level, i), ring(level, i + 1));
                triangles.extend([[a, c, d], [a, d, b]]);
            }
        }
    }
    canvas.surface(&points, &triangles, colour);
}

/// Camera at the film time `t`, moving from the first to the second shot during `span`.
pub fn between_shots(shots: [Camera; 2], span: [f64; 2], t: f64) -> Camera {
    let [from, to] = shots;
    let u = ((t - span[0]) / (span[1] - span[0])).clamp(0.0, 1.0);
    let s = u * u * u * (10.0 - u * (15.0 - 6.0 * u));
    let mix = |a: f64, b: f64| a + (b - a) * s;
    Camera {
        target: from.target.lerp(to.target, s),
        distance: from.distance * (to.distance / from.distance).powf(s),
        yaw: mix(from.yaw, to.yaw),
        pitch: mix(from.pitch, to.pitch),
    }
}
