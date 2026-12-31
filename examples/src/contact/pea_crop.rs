//! Pea pods for the harvest scenes: two half shells held by a seam, with loose peas inside.

use crate::harness::prelude::*;
use crate::render::draw::Camera;
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc, ColliderHandle, JointDesc};
use molla_sim::{BodyParams, ColliderMass, MassProperties};
use std::collections::{BTreeMap, VecDeque};

/// Half length, half thickness and half width of a closed pod (m).
pub const POD: Vec3 = Vec3::new(0.0276, 0.0051, 0.01215);
pub const PEAS: usize = 5;
pub const PEA_RADIUS: f64 = 0.003885;
pub const PEA_MASS: f64 = 4.106e-4;
/// 1.93 cm3 of wall at 0.9 g/cm3 (kg).
pub const SHELL_MASS: f64 = 0.0017;
pub const WALL: f64 = 0.0005;
const RIM: f64 = 0.00005;
/// Distance of a half shell's body origin from the seam plane (m).
const ORIGIN: f64 = 0.003;
/// Time over which the load on a seam is averaged (s): half a swing of a pod on a spring as stiff as a
/// pea, 11.9 N/mm.
pub const HOLD: f64 = 2.1e-3;

/// Contact law and friction shared by crop and tools.
#[derive(Clone, Copy)]
pub struct Stuff {
    pub stiffness: f64,
    pub damping: f64,
    pub friction: f64,
}

/// Collision group of the fixed shapes.
const FIXED: u32 = 1 << 1;

pub fn shape(
    world: &mut RigidWorld,
    on: BodyHandle,
    geometry: ColliderGeometry,
    pose: Transform,
    stuff: Stuff,
) -> Result<()> {
    let through = world
        .scene
        .body(on)
        .is_some_and(|body| body.kind == BodyKind::Kinematic);
    fit(world, on, geometry, pose, stuff, through)
}

/// Shape on the body `on`; with `through` it may run through fixed shapes.
pub fn fit(
    world: &mut RigidWorld,
    on: BodyHandle,
    geometry: ColliderGeometry,
    pose: Transform,
    stuff: Stuff,
    through: bool,
) -> Result<()> {
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(on);
    desc.pose = pose;
    desc.friction = stuff.friction;
    desc.mass = ColliderMass::Mass(0.0);
    desc.contact_material.stiffness = stuff.stiffness;
    desc.contact_material.damping = stuff.damping;
    if world
        .scene
        .body(on)
        .is_some_and(|body| body.kind == BodyKind::Fixed)
    {
        desc.memberships = FIXED;
    } else if through {
        desc.filter = !FIXED;
    }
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
    Tool(&'static str),
    Shell(usize),
    Pea(usize),
}

fn called(role: Option<Role>) -> String {
    match role {
        Some(Role::Tool(name)) => name.into(),
        Some(Role::Shell(pod)) => format!("shell of pod {pod}"),
        Some(Role::Pea(pea)) => format!("pea {pea}"),
        None => "housing".into(),
    }
}

/// Pods and the tools that work on them in one world.
pub struct Crop {
    pub world: RigidWorld,
    pub pods: Vec<Pod>,
    pub time: f64,
    /// Average seam load at which a pod opens (N).
    pub strength: f64,
    /// Time over which the load on a seam is averaged (s).
    pub average: f64,
    /// Opens every seam at this time, whatever its load.
    pub timer: Option<f64>,
    /// Largest contact load so far on each pea (N).
    pub pea_loads: Vec<f64>,
    /// Largest work that pressed each pea together in one squeeze (J).
    pub pea_works: Vec<f64>,
    /// Depth and work so far of every contact that presses a pea.
    squeezes: BTreeMap<[ColliderHandle; 2], [f64; 2]>,
    /// Deepest overlap so far of a shell, and of a pea away from shells (m).
    pub overlap: [f64; 2],
    /// Time of the deepest overlap of a shell (s), and the two bodies in it.
    pub deepest: Option<(f64, [String; 2])>,
    roles: BTreeMap<BodyHandle, Role>,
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
            average: HOLD,
            timer: None,
            pea_loads: Vec::new(),
            pea_works: Vec::new(),
            squeezes: BTreeMap::new(),
            overlap: [0.0; 2],
            deepest: None,
            roles: BTreeMap::new(),
        })
    }

    pub fn tool(&mut self, body: BodyHandle, name: &'static str) {
        self.roles.insert(body, Role::Tool(name));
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
            self.pea_works.push(0.0);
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

    /// Set the last pod moving with a drum that turns at `rate` about the z axis through `centre`.
    pub fn carry(&mut self, centre: Vec3, rate: f64) -> Result<()> {
        let spin = Vec3::Z * rate;
        if let Some(pod) = self.pods.last() {
            for &body in pod.peas.iter().chain(&pod.halves) {
                let off = self.world.scene.body_pose(body)?.position - centre;
                let velocity = SpatialVector::new(spin.cross(off), spin);
                self.world.scene.set_body_velocity(body, velocity)?;
            }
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

    /// Pea loads and works, overlaps, and which pods are pressed by a tool, directly or through pods.
    fn read_contacts(&mut self) {
        let before = std::mem::take(&mut self.squeezes);
        let mut works = vec![0.0; self.pea_loads.len()];
        let mut pressed = vec![false; self.pods.len()];
        let mut links = Vec::new();
        for pair in self.world.contact_pairs() {
            let force: f64 = pair.points.iter().map(|p| p.normal_force).sum();
            let depths = pair.points.iter().map(|p| p.penetration);
            let deepest = depths.fold(0.0, f64::max);
            let sides = pair.colliders;
            let role = |b: Option<BodyHandle>| b.and_then(|b| self.roles.get(&b).copied());
            let pair = [role(pair.bodies[0]), role(pair.bodies[1])];
            let shell = pair.iter().flatten().any(|r| matches!(r, Role::Shell(_)));
            let pea = pair.iter().flatten().any(|r| matches!(r, Role::Pea(_)));
            if shell {
                if deepest > self.overlap[0] {
                    self.overlap[0] = deepest;
                    self.deepest = Some((self.time, pair.map(called)));
                }
            } else if pea {
                self.overlap[1] = self.overlap[1].max(deepest);
            }
            if force <= 0.0 {
                continue;
            }
            for r in pair.iter().flatten() {
                if let Role::Pea(i) = r {
                    self.pea_loads[*i] = self.pea_loads[*i].max(force);
                    let [depth, work] = before.get(&sides).copied().unwrap_or_default();
                    let work = work + force * (deepest - depth).max(0.0);
                    self.squeezes.insert(sides, [deepest, work]);
                    works[*i] += work;
                }
            }
            match pair {
                [Some(Role::Shell(i)), Some(Role::Tool(_))]
                | [Some(Role::Tool(_)), Some(Role::Shell(i))] => pressed[i] = true,
                [Some(Role::Shell(i)), Some(Role::Shell(j))] if i != j => links.push((i, j)),
                _ => {}
            }
        }
        for (most, work) in self.pea_works.iter_mut().zip(works) {
            *most = most.max(work);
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

    /// Open every seam whose load, averaged over some time, reaches the strength.
    fn open_seams(&mut self, dt: f64) -> Result<()> {
        let steps = (self.average / dt).round().max(1.0) as usize;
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
                    touched: self.time - pod.touched <= self.average,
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

pub const PEA_YELLOW: Color32 = Color32::from_rgb(255, 236, 0);
const SHELL_INSIDE: Color32 = Color32::from_rgb(244, 250, 214);

/// Draw a half shell as a rounded boat within the outline of its plates, with a light lining.
pub fn draw_shell(canvas: &mut Canvas, pose: Transform, s: f64, colour: Color32) {
    const AROUND: usize = 28;
    const LEVELS: [f64; 6] = [0.3, 0.6, 0.8, 0.92, 0.98, 1.0];
    let round = |v: f64| v.signum() * v.abs().powf(0.6);
    let place = |u: f64, i: usize, lining: bool| {
        let (sin, cos) = (i as f64 * std::f64::consts::TAU / AROUND as f64).sin_cos();
        let (thin, u) = if lining { (0.86, 0.97 * u) } else { (1.0, u) };
        let depth = thin * POD.y * (1.0 - u.powi(8)).max(0.0).sqrt();
        let at = Vec3::new(
            POD.x * u * round(cos),
            s * (depth - ORIGIN),
            POD.z * u * round(sin),
        );
        pose.transform_point(at)
    };
    for (lining, paint) in [(false, colour), (true, SHELL_INSIDE)] {
        let mut points = vec![place(0.0, 0, lining)];
        let mut triangles = Vec::new();
        for (level, u) in LEVELS.into_iter().enumerate() {
            points.extend((0..AROUND).map(|i| place(u, i, lining)));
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
        canvas.surface(&points, &triangles, paint);
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A pea thrown at a fixed plate gives all its kinetic energy to the squeeze.
    #[test]
    fn the_work_in_a_pea_is_the_energy_it_strikes_with() {
        let mut crop = Crop::new(1.0).unwrap();
        crop.world.scene.set_gravity(Vec3::ZERO).unwrap();
        let stuff = Stuff {
            stiffness: 1e5,
            damping: 10.0,
            friction: 0.5,
        };
        let plate = rigid::fixed(&mut crop.world, Transform::IDENTITY).unwrap();
        let half = Vec3::new(0.05, 0.01, 0.05);
        slab(&mut crop.world, plate, Transform::IDENTITY, half, stuff).unwrap();
        let start = Vec3::Y * (half.y + PEA_RADIUS + 1e-4);
        let ball = pea(&mut crop.world, start, stuff).unwrap();
        crop.roles.insert(ball, Role::Pea(0));
        (crop.pea_loads, crop.pea_works) = (vec![0.0], vec![0.0]);
        let down = SpatialVector::new(Vec3::Y * -3.0, Vec3::ZERO);
        crop.world.scene.set_body_velocity(ball, down).unwrap();
        for _ in 0..80 {
            crop.step(2.5e-5).unwrap();
        }
        let energy = 0.5 * PEA_MASS * 3.0_f64.powi(2);
        let share = crop.pea_works[0] / energy;
        assert!((share - 1.0).abs() < 0.1, "{share}");
        assert!(crop.world.scene.body_velocity(ball).unwrap().linear.y > 0.0);
    }
}
