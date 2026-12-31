mod banner;
mod finish;
mod scenery;
mod start;

use banner::Banner;
use finish::Finish;
use scenery::Journey;
use start::Start;

use crate::harness::prelude::*;
use crate::harness::sand::{self, Sand};
use crate::harness::water::{self, Fluid, Look};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, SdfGrid};
use molla_sim::joint_control::JointAxis;
use molla_sim::runtime::ColliderDesc;
use molla_solvers::box_tank_walls;
use molla_solvers::coupling::{add_wrench, body_state};
use molla_solvers::granular_coupling::{GranularCoupling, GranularLink};
use molla_solvers::sph_scene::{BOUNDARY_INSET, SphRigidBody};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "chain_reaction",
    about: "A rolling ball starts a chain in which each part sets off the next.",
    look_for: "every part is set off by the one before it, nothing by hand: dominoes open a sand box, the sand tips a balance, the balance opens a sluice, the water turns a wheel, the wheel closes a switch and a motor hoists the banner, whose weight a counterweight carries. Half speed.",
    view: View::Fixed(scenery::WIDE),
    seconds: 26.0,
    limits: Limits {
        budget: 1500.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

/// Half depth of the machine: sand and water run between two panes (m).
const HALF_DEPTH: f64 = 0.1;
/// Sand grid cell (m); plates are four cells thick.
const CELL: f64 = 0.015;
const PLATE: f64 = 4.0 * CELL;
/// Half depth of the plates for the sand: they reach past the panes, or grains slip by at the edge.
const PAST_PANE: f64 = HALF_DEPTH + 4.0 * CELL;
/// Sand box: left and right wall, height of the outlet's floor, slope of the floor and fill level.
const BOX: [f64; 2] = [-1.34, -1.10];
const OUTLET: f64 = 1.30;
const OPENING: f64 = 0.07;
const SLOPE: f64 = 0.7;
const FILL: f64 = 1.56;
const GATE_HALF: Vec3 = Vec3::new(0.5 * PLATE, 0.055, HALF_DEPTH);
/// Depth to which the closed gate sits in the floor, so that no sand runs out under it.
const SEAT: f64 = 0.004;
const GATE_LIFT: f64 = 0.10;

/// Balance: pivot, middle of the pan's floor, tip of the other arm and counterweight.
const PIVOT: Vec3 = Vec3::new(-0.30, 0.80, 0.0);
const PAN: Vec3 = Vec3::new(-0.89, 0.92, 0.0);
const PAN_HALF: f64 = 0.15;
const PAN_RIM: f64 = 0.14;
const TIP: Vec3 = Vec3::new(0.10, 0.80, 0.0);
const TIP_RADIUS: f64 = 0.02;
const WEIGHT_AT: f64 = -0.02;
const MASSES: [f64; 3] = [2.0, 1.0, 11.5];
/// Farthest the balance turns (rad).
const SWING: f64 = 0.21;

/// Water: particle spacing, and the box it stays in.
const S: f32 = 0.0125;
const MIN: [f32; 3] = [0.25, 0.2, -0.1];
const MAX: [f32; 3] = [1.3, 1.2, 0.1];
/// Tank: right wall, floor and water level; height of the opening in its right wall.
const TANK: [f64; 3] = [0.60, 0.80, 1.10];
const SLUICE: f64 = 0.06;
/// Half width of the opening and of the chute, and the end of the chute.
const CHUTE: [f64; 2] = [0.06, 0.77];
/// Water wheel: axle, radii of rim and sole, half width, buckets and mass.
const AXLE: Vec3 = Vec3::new(0.92, 0.60, 0.0);
const RIM: f64 = 0.24;
const SOLE: f64 = 0.16;
const WHEEL_HALF: f64 = 0.085;
const BUCKETS: usize = 12;
const WHEEL_MASS: f64 = 4.0;
const SLUICE_LIFT: f64 = 0.10;
const SLUICE_MASS: f64 = 0.8;
const LOOK: Look = Look {
    spacing: S as f64,
    min: Vec3::new(MIN[0] as f64, MIN[1] as f64, MIN[2] as f64),
    max: Vec3::new(MAX[0] as f64, MAX[1] as f64, MAX[2] as f64),
    foam: [1.7, 3.4],
};

/// Time between two exchanges of loads (s), and how much slower than real time the film runs.
const EXCHANGE: f64 = 1.0 / 300.0;
const SLOW: f64 = 2.0;
const SUBSTEPS: u32 = 4;
const GATE_MASS: f64 = 0.5;
/// Turn of the wheel that counts as moving (rad).
const TURNED: f64 = 0.2;

struct Machine {
    world: RigidWorld,
    sand: Sand,
    grip: GranularCoupling,
    fluid: Fluid,
    gate: BodyHandle,
    beam: BodyHandle,
    sluice: BodyHandle,
    wheel: BodyHandle,
    start: Start,
    finish: Finish,
    banner: Banner,
    journey: Journey,
    /// Largest energy each part gave up or carried so far (J): see [`PARTS`].
    energies: [f64; PARTS.len()],
    /// Energy of sand and water at the start (J).
    begun: [f64; 2],
    /// The banner moves on with every second exchange.
    banner_turn: bool,
    /// Work of the water on the wheel (J).
    wheel_work: f64,
    stopped: Option<f64>,
    /// Sand at the start (kg), and grains seen under the closed floor of the sand box.
    sand_mass: f64,
    slipped: usize,
    time: f64,
    /// Turn of the water wheel (rad).
    turned: f64,
    /// Load of the water on the sluice, averaged over the last frame (N).
    push: Vec3,
    leaked: usize,
    /// Time of every [`EVENTS`] (s).
    events: [Option<f64>; EVENTS.len()],
    /// Sand in the pan (kg) and turn of the wheel (rad): what set off the next link, and the most
    /// there was.
    sand_used: [f64; 2],
    turn_used: [f64; 2],
}

/// Least factor by which sand and wheel have more than the next link needs.
const RESERVE: f64 = 1.5;

/// What drives the chain, in order.
const PARTS: [&str; 5] = ["ball", "dominoes", "sand", "water", "battery"];

/// Links of the chain that a test can leave out.
#[derive(Clone, Copy, PartialEq)]
enum Missing {
    Nothing,
    #[cfg(test)]
    LastDomino,
    #[cfg(test)]
    Tab,
    #[cfg(test)]
    Finger,
}

const EVENTS: [&str; 10] = [
    "first domino falls",
    "last domino falls",
    "gate opens",
    "sand is in the pan",
    "balance tips",
    "sluice opens",
    "water runs",
    "wheel turns",
    "switch closes",
    "flag rises",
];

fn half3(v: Vec3) -> [f32; 3] {
    v.to_array().map(|x| x as f32)
}

/// Fixed plates of the sand box as middle, half extents and turn about z.
fn sand_box() -> Vec<(Vec3, Vec3, f64)> {
    let [left, right] = BOX;
    let mid = 0.5 * (left + right);
    let half = 0.5 * PLATE;
    let long = 0.5 * (right - left) / SLOPE.cos() + half;
    let floor = OUTLET + 0.5 * (right - left) * SLOPE.tan();
    let normal = Vec3::new(SLOPE.sin(), SLOPE.cos(), 0.0);
    let above = OUTLET + OPENING;
    vec![
        (
            Vec3::new(left - half, 1.55, 0.0),
            Vec3::new(half, 0.25, HALF_DEPTH),
            0.0,
        ),
        (
            Vec3::new(mid, floor, 0.0) - normal * half,
            Vec3::new(long, half, HALF_DEPTH),
            -SLOPE,
        ),
        (
            Vec3::new(right + PLATE - 0.01, OUTLET - half, 0.0),
            Vec3::new(PLATE + 0.01, half, HALF_DEPTH),
            0.0,
        ),
        (
            Vec3::new(right + half, 0.5 * (above + 1.8), 0.0),
            Vec3::new(half, 0.5 * (1.8 - above), HALF_DEPTH),
            0.0,
        ),
    ]
}

/// Plates of the pan about the middle of its floor.
fn pan_plates() -> [(Vec3, Vec3); 3] {
    let half = 0.5 * PLATE;
    let wall = Vec3::new(half, 0.5 * (PAN_RIM + PLATE), HALF_DEPTH);
    let side = Vec3::new(PAN_HALF + half, 0.5 * (PAN_RIM - PLATE), 0.0);
    [
        (
            Vec3::new(0.0, -half, 0.0),
            Vec3::new(PAN_HALF + PLATE, half, HALF_DEPTH),
        ),
        (side, wall),
        (Vec3::new(-side.x, side.y, 0.0), wall),
    ]
}

/// Sluice seen from the middle of its plate: plate, two posts, bridge and tab over the balance.
fn yoke() -> [(Vec3, Vec3); 4] {
    let plate = plate_middle();
    let at = |x: f64, y: f64| Vec3::new(x, y, 0.0) - plate;
    let height = SLUICE + 5.0 * f64::from(S);
    [
        (Vec3::ZERO, Vec3::new(0.006, 0.5 * height, HALF_DEPTH)),
        (at(plate.x, 1.08), Vec3::new(0.006, 0.20, 0.02)),
        (
            at(0.5 * (plate.x + TIP.x), 1.27),
            Vec3::new(0.5 * (plate.x - TIP.x) + 0.02, 0.012, 0.02),
        ),
        (at(TIP.x, 1.05), Vec3::new(0.02, 0.215, 0.02)),
    ]
}

/// Energy of the sand's height over the ground (J).
fn sand_height(sand: &Sand) -> f64 {
    let heights = sand.grains.iter().map(|g| f64::from(g.position[1]));
    heights.sum::<f64>() * sand.grain_mass() * 9.81
}

fn gate_start() -> Vec3 {
    Vec3::new(BOX[1] + 1.5 * PLATE, OUTLET + GATE_HALF.y - SEAT, 0.0)
}

/// Stem and crossbar on the gate, seen from its middle.
fn hook() -> [(Vec3, Vec3); 3] {
    let gate = gate_start();
    start::hook(gate.y + GATE_HALF.y).map(|(at, half)| (at - gate, half))
}

fn plate_middle() -> Vec3 {
    let gap = (BOUNDARY_INSET + 1.0) * f64::from(S);
    Vec3::new(TANK[0] + gap, TANK[1] + 0.5 * SLUICE, 0.0)
}

fn slider(world: &mut RigidWorld, body: BodyHandle, at: Vec3, lift: f64) -> Result<JointHandle> {
    let slide = rigid::joint(world, None, body, JointType::Prismatic, at, Vec3::Y)?;
    world
        .scene
        .set_joint_limits(slide, JointAxis::LinX, Some([0.0, lift]))?;
    Ok(slide)
}

/// The balance about its centre of mass: body, and the pan's place in the body frame.
fn balance(world: &mut RigidWorld) -> Result<(BodyHandle, Vec3)> {
    let [pan, arm, weight] = MASSES;
    let middle = 0.5 * (PAN + TIP);
    let parts = [
        (pan, Vec3::new(PAN.x, PIVOT.y, 0.0)),
        (arm, Vec3::new(middle.x, PIVOT.y, 0.0)),
        (weight, Vec3::new(WEIGHT_AT, PIVOT.y, 0.0)),
    ];
    let mass: f64 = parts.iter().map(|p| p.0).sum();
    let com = parts.iter().map(|p| p.1 * p.0).sum::<Vec3>() / mass;
    let own = [0.03, 0.08, 0.03];
    let spin: f64 = parts
        .iter()
        .zip(own)
        .map(|(p, own)| p.0 * (p.1 - com).length_squared() + own)
        .sum();
    let body = rigid::body(
        world,
        Transform::from_translation(com),
        mass,
        Vec3::new(0.1, spin, spin),
    )?;
    let hinge = rigid::joint(world, None, body, JointType::Revolute, PIVOT, Vec3::Z)?;
    world
        .scene
        .set_joint_limits(hinge, JointAxis::AngX, Some([0.0, SWING]))?;
    let mut tip = ColliderDesc::new(ColliderGeometry::Ball { radius: TIP_RADIUS });
    tip.parent = Some(body);
    tip.pose = Transform::from_translation(TIP - com);
    tip.friction = 0.2;
    world.scene.insert_collider(tip)?;
    Ok((body, PAN - com))
}

/// Walls of the tank and of the basin under it.
fn tank_walls() -> Vec<[f32; 3]> {
    let s = f64::from(S);
    let gap = BOUNDARY_INSET * s;
    let size: [f32; 3] = std::array::from_fn(|a| MAX[a] - MIN[a]);
    let mut walls: Vec<[f32; 3]> = box_tank_walls([0.0; 3], size, S)
        .into_iter()
        .map(|p| std::array::from_fn(|a| p[a] + MIN[a]))
        .collect();
    let [right, floor, _] = TANK;
    let left = f64::from(MIN[0]);
    let deep = Vec3::Z * (2.0 * HALF_DEPTH);
    walls.extend(water::narrow(&water::sheet(
        Vec3::new(left, floor - gap, -HALF_DEPTH),
        Vec3::X * (right + gap - left),
        deep,
        s,
    )));
    walls.extend(water::narrow(&water::sheet(
        Vec3::new(right + gap, floor + SLUICE + gap, -HALF_DEPTH),
        Vec3::Y * (f64::from(MAX[1]) - floor - SLUICE - gap),
        deep,
        s,
    )));
    let [half, end] = CHUTE;
    let edge = half + gap;
    let mut works = water::sheet(
        Vec3::new(right + gap, floor, -HALF_DEPTH),
        Vec3::Y * SLUICE,
        deep,
        s,
    );
    works.retain(|p| p.z.abs() > edge - 1e-9);
    let out = right + 3.0 * s;
    works.extend(water::sheet(
        Vec3::new(right + gap, floor - gap, -edge),
        Vec3::X * (end - right - gap),
        Vec3::Z * (2.0 * edge),
        s,
    ));
    for side in [-edge, edge] {
        works.extend(water::sheet(
            Vec3::new(out, floor, side),
            Vec3::X * (end - out),
            Vec3::Y * 0.08,
            s,
        ));
    }
    walls.extend(water::narrow(&works));
    walls
}

/// Bucket blade `k` from the sole to the rim, in the wheel's frame.
fn blade(k: usize) -> [Vec3; 2] {
    let a = TAU * k as f64 / BUCKETS as f64;
    let at = |r: f64, a: f64| Vec3::new(r * a.cos(), r * a.sin(), 0.0);
    [at(SOLE, a), at(RIM, a + 0.25)]
}

/// Skin of the wheel for the water: blades, sole and both side discs.
fn wheel_skin() -> Vec<Vec3> {
    let s = f64::from(S);
    let across = Vec3::Z * (2.0 * WHEEL_HALF);
    let mut out = Vec::new();
    for k in 0..BUCKETS {
        let [a, b] = blade(k);
        let shift = (b - a).normalize() * (0.8 * s);
        let from = a + shift - across * 0.5;
        out.extend(water::sheet(from, b - a - shift, across, s));
    }
    let ring = |r: f64, z: f64| {
        let n = (TAU * r / s).ceil() as usize;
        (0..n).map(move |i| {
            let a = TAU * i as f64 / n as f64;
            Vec3::new(r * a.cos(), r * a.sin(), z)
        })
    };
    let rows = (2.0 * WHEEL_HALF / s).round() as usize;
    for j in 0..=rows {
        out.extend(ring(
            SOLE,
            WHEEL_HALF * (2.0 * j as f64 / rows as f64 - 1.0),
        ));
    }
    let rings = ((RIM - SOLE) / s).ceil() as usize;
    for side in [-1.0, 1.0] {
        for j in 0..=rings {
            let r = SOLE + (RIM - SOLE) * j as f64 / rings as f64;
            out.extend(ring(r, side * (WHEEL_HALF + BOUNDARY_INSET * s)));
        }
    }
    out
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(machine(Missing::Nothing)?))
}

/// The machine; `missing` breaks the chain at one link.
fn machine(missing: Missing) -> Result<Machine> {
    #[cfg(test)]
    let links = [Missing::LastDomino, Missing::Tab, Missing::Finger].map(|link| link != missing);
    #[cfg(not(test))]
    let links = [missing == Missing::Nothing; 3];
    let [domino, tab, finger] = links;
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 4;
    rigid::ground(&mut world, 0.6)?;
    let mut cfg = GranularConfig::new(
        [-1.42, 0.0, -HALF_DEPTH as f32],
        [-0.45, 1.8, HALF_DEPTH as f32],
    );
    cfg.cell_size = CELL as f32;
    cfg.wall_friction = 0.1;
    let spacing = cfg.particle_spacing();
    let mut sand = Sand::new(cfg, GranularMaterial::dry_sand())?;
    let plates: Vec<Collider> = sand_box()
        .iter()
        .map(|&(at, half, turn)| {
            Collider::new(
                ColliderShape::Box {
                    half_extents: half3(half.with_z(PAST_PANE)),
                },
                half3(at),
            )
            .with_rotation(sand::about_z(turn))
            .with_friction(0.3)
        })
        .collect();
    sand.world.set_colliders(&plates)?;
    let [left, right] = BOX;
    let inside = |p: Vec3| p.y > OUTLET + (right - p.x).max(0.0) * SLOPE.tan() + 0.004;
    sand.world.spawn_particles(&sand::seeds(
        half3(Vec3::new(left, OUTLET, -HALF_DEPTH)),
        half3(Vec3::new(right, FILL, HALF_DEPTH)),
        spacing,
        |p| inside(p).then_some((p.y / 0.04) as u32 % 2),
    ))?;

    let gate_at = gate_start();
    let gate = rigid::body(
        &mut world,
        Transform::from_translation(gate_at),
        GATE_MASS,
        rigid::box_inertia(GATE_MASS, GATE_HALF),
    )?;
    slider(&mut world, gate, gate_at, GATE_LIFT)?;
    for (middle, half_extents) in hook() {
        let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents });
        desc.parent = Some(gate);
        desc.pose = Transform::from_translation(middle);
        desc.friction = 0.1;
        world.scene.insert_collider(desc)?;
    }
    let start = start::add(&mut world, domino)?;
    let (beam, pan) = balance(&mut world)?;
    let reach = PAN_HALF + PLATE + 0.03;
    let plates = pan_plates();
    let sdf = sand.world.add_sdf(SdfGrid::from_fn(
        [-reach as f32, -0.09, -0.21],
        [reach as f32, PAN_RIM as f32 + 0.03, 0.21],
        0.0075,
        |p| {
            let p = Vec3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z));
            plates
                .iter()
                .map(|&(at, half)| {
                    let half = half.with_z(PAST_PANE);
                    rigid::box_distance(p, Transform::from_translation(at), half)
                })
                .fold(f64::INFINITY, f64::min) as f32
        },
    ))?;
    let grip = GranularCoupling::new(
        &world,
        &mut sand.world,
        vec![
            GranularLink::new(
                gate,
                ColliderShape::Box {
                    half_extents: half3(GATE_HALF.with_z(PAST_PANE)),
                },
            )
            .with_friction(0.3),
            GranularLink::new(beam, ColliderShape::Grid { sdf })
                .with_local(Transform::from_translation(pan))
                .with_friction(0.5),
        ],
        1,
    )?;

    let plate = plate_middle();
    let sluice = rigid::body(
        &mut world,
        Transform::from_translation(plate),
        SLUICE_MASS,
        Vec3::splat(0.05),
    )?;
    slider(&mut world, sluice, plate, SLUICE_LIFT)?;
    if tab {
        let (at, half) = yoke()[3];
        let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
        desc.parent = Some(sluice);
        desc.pose = Transform::from_translation(at);
        desc.friction = 0.2;
        world.scene.insert_collider(desc)?;
    }
    let s = f64::from(S);
    let height = SLUICE + 5.0 * s;
    let mut skin = SphRigidBody::new(water::sheet(
        Vec3::new(0.0, -0.5 * height, -HALF_DEPTH),
        Vec3::Y * height,
        Vec3::Z * (2.0 * HALF_DEPTH),
        s,
    ));
    skin.pose = Transform::from_translation(plate);
    skin.com = plate;
    let spin = 0.5 * WHEEL_MASS * (RIM * RIM + SOLE * SOLE);
    let wheel = rigid::body(
        &mut world,
        Transform::from_translation(AXLE),
        WHEEL_MASS,
        Vec3::new(0.6 * spin, 0.6 * spin, spin),
    )?;
    rigid::joint(&mut world, None, wheel, JointType::Revolute, AXLE, Vec3::Z)?;
    let mut buckets = SphRigidBody::new(wheel_skin());
    buckets.pose = Transform::from_translation(AXLE);
    buckets.com = AXLE;
    let finish = finish::add(&mut world, wheel, AXLE, finger)?;
    let [right, floor, level] = TANK;
    let still = water::lattice(
        [MIN[0], floor as f32, MIN[2]],
        [right as f32, MAX[1], MAX[2]],
        S,
        |p| p.y < level,
    );
    let fluid = Fluid::new(S, MIN, MAX, still, &tank_walls(), vec![skin, buckets])?;
    sand.read()?;
    let banner = Banner::new(finish::bar_start(), &finish::standing_solids(AXLE))?;
    let sand_mass = sand.grains.len() as f64 * sand.grain_mass();
    let begun = [sand_height(&sand), fluid.water.energy(fluid.mass).1];
    eprintln!(
        "CHAIN {} grains, {:.2} kg of sand; {} water particles, {:.1} kg",
        sand.grains.len(),
        sand.grains.len() as f64 * sand.grain_mass(),
        fluid.water.positions.len(),
        fluid.water.positions.len() as f64 * fluid.mass
    );
    Ok(Machine {
        world,
        sand,
        grip,
        fluid,
        gate,
        beam,
        sluice,
        wheel,
        start,
        finish,
        banner,
        journey: Journey::default(),
        energies: [0.0; PARTS.len()],
        begun,
        banner_turn: false,
        wheel_work: 0.0,
        stopped: None,
        sand_mass,
        slipped: 0,
        time: 0.0,
        turned: 0.0,
        push: Vec3::ZERO,
        leaked: 0,
        events: [None; EVENTS.len()],
        sand_used: [f64::NAN, 0.0],
        turn_used: [f64::NAN, 0.0],
    })
}

impl Machine {
    /// Advances water, sand and bodies by `h`: both media start from the same state of the bodies,
    /// and their loads act on them together.
    fn exchange(&mut self, h: f64) -> Result<Vec3> {
        let wet = [self.sluice, self.wheel];
        for (k, handle) in wet.into_iter().enumerate() {
            let state = body_state(&self.world, handle)?;
            let body = self.fluid.sim.body_mut(k);
            body.pose = state.pose;
            body.com = state.com();
            body.linear_velocity = state.linear_velocity;
            body.angular_velocity = state.angular_velocity;
            if handle == self.wheel {
                self.turned -= state.angular_velocity.z * h;
            }
        }
        let part = (h / f64::from(SUBSTEPS)) as f32;
        let loads = self
            .fluid
            .sim
            .step_fsi(&self.fluid.engine, part, SUBSTEPS)?;
        for (handle, load) in wet.into_iter().zip(&loads) {
            add_wrench(&mut self.world, handle, load.force, load.torque)?;
        }
        self.finish.load(&mut self.world, h)?;
        let stepped = self.grip.step(&mut self.world, &mut self.sand.world, h);
        self.finish.unload(&mut self.world)?;
        for (handle, load) in wet.into_iter().zip(&loads) {
            add_wrench(&mut self.world, handle, -load.force, -load.torque)?;
        }
        stepped?;
        let spin = body_state(&self.world, self.wheel)?.angular_velocity.z;
        self.wheel_work += loads[1].torque.z * spin * h;
        let [top, speed] = self.finish.bar(&self.world)?;
        if self.banner_turn {
            self.banner.step(top, speed, 2.0 * h)?;
            let mut near = finish::standing_solids(AXLE);
            near.extend(self.finish.moving_solids(&self.world)?);
            self.banner.look(&near)?;
        }
        self.banner_turn = !self.banner_turn;
        Ok(loads[0].force)
    }

    /// Number of the view the chain has reached.
    fn view(&self) -> usize {
        let done = |k: usize| self.events[k].is_some();
        if self.stopped.is_some_and(|t| self.time > t + 0.5) {
            6
        } else if done(8) {
            5
        } else if self.turned > 1.0 {
            4
        } else if done(5) {
            3
        } else if done(1) {
            2
        } else {
            usize::from(self.time > 0.1)
        }
    }

    /// Takes down how much energy every part has given up.
    fn measure(&mut self) -> Result<()> {
        let [ball, dominoes] = self.start.energies(&self.world)?;
        let (kinetic, potential) = self.fluid.water.energy(self.fluid.mass);
        let now = [
            ball,
            dominoes,
            self.begun[0] - sand_height(&self.sand),
            self.begun[1] - kinetic - potential,
            self.finish.supplied(),
        ];
        for (most, now) in self.energies.iter_mut().zip(now) {
            *most = most.max(now);
        }
        Ok(())
    }

    fn angle(&self) -> f64 {
        self.world.scene.body_pose(self.beam).map_or(f64::NAN, |p| {
            let x = p.rotation * Vec3::X;
            x.y.atan2(x.x)
        })
    }

    fn lift(&self, body: BodyHandle, from: f64) -> f64 {
        self.world
            .scene
            .body_pose(body)
            .map_or(f64::NAN, |p| p.position.y - from)
    }

    /// Mass of the sand inside the pan (kg).
    fn in_pan(&self) -> f64 {
        let Ok(pose) = self.world.scene.body_pose(self.beam) else {
            return f64::NAN;
        };
        let pan = self.grip.links()[1].local.position;
        let held = self.sand.grains.iter().filter(|g| {
            let p = pose.inverse_transform_point(Vec3::from(g.position.map(f64::from))) - pan;
            p.x.abs() < PAN_HALF && (-0.02..PAN_RIM + 0.08).contains(&p.y)
        });
        held.count() as f64 * self.sand.grain_mass()
    }

    /// Sand in the box, in the pan, on its way down and on the ground (kg).
    fn sand_parts(&self) -> [f64; 4] {
        let mut count = [0; 4];
        for grain in &self.sand.grains {
            let height = f64::from(grain.position[1]);
            count[if height > OUTLET {
                0
            } else if height > 0.25 {
                2
            } else {
                3
            }] += 1;
        }
        let [upper, _, falling, ground] = count.map(|n| f64::from(n) * self.sand.grain_mass());
        let pan = self.in_pan();
        [upper, pan, falling - pan, ground]
    }

    /// Grains right under the sloped floor of the sand box, where none can fall.
    fn under_box(&self) -> usize {
        let [left, right] = BOX;
        let gone = |x: f64, y: f64| {
            let floor = OUTLET + (right - x) * SLOPE.tan() - PLATE / SLOPE.cos();
            x > left && x < right - 0.02 && y < floor && y > OUTLET - PLATE
        };
        let grains = self.sand.grains.iter();
        grains
            .filter(|g| gone(f64::from(g.position[0]), f64::from(g.position[1])))
            .count()
    }

    fn outside(&self) -> usize {
        let edge = TANK[0] + 3.0 * f64::from(S);
        let gone = |p: &&[f32; 3]| f64::from(p[0]) > edge || f64::from(p[1]) < TANK[1] - 0.02;
        self.fluid.water.positions.iter().filter(gone).count()
    }
}

impl Machine {
    /// Tank, chute, basin and water wheel.
    fn draw_works(&self, canvas: &mut Canvas) {
        let [right, floor, _] = TANK;
        let [left, low] = [f64::from(MIN[0]), f64::from(MIN[1])];
        let [far, top] = [f64::from(MAX[0]), f64::from(MAX[1])];
        let mut slab = |a: [f64; 2], b: [f64; 2], half: f64| {
            let at = Vec3::new(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.0);
            let size = Vec3::new(0.5 * (b[0] - a[0]), 0.5 * (b[1] - a[1]), half);
            canvas.cuboid(Transform::from_translation(at), size, palette::GRAPHITE);
        };
        let t = 0.012;
        slab([left - t, low - t], [left, top], HALF_DEPTH);
        slab([left, floor - t], [right, floor], HALF_DEPTH);
        slab([right, floor + SLUICE], [right + 0.5 * t, top], HALF_DEPTH);
        slab([right, floor - t], [CHUTE[1], floor], CHUTE[0]);
        slab([left, low - t], [far + t, low], HALF_DEPTH);
        slab([far, low], [far + t, floor], HALF_DEPTH);
        let Ok(pose) = self.world.scene.body_pose(self.wheel) else {
            return;
        };
        let across = Vec3::Z * WHEEL_HALF;
        for k in 0..BUCKETS {
            let [a, b] = blade(k);
            let corners = [a - across, b - across, b + across, a + across];
            let inside = 0.5 * (a + b) - (b - a).cross(Vec3::Z);
            let corners = corners.map(|p| pose.transform_point(p));
            canvas.quad(corners, pose.transform_point(inside), palette::VIOLET);
            canvas.quad(
                corners,
                pose.transform_point(a + b - inside),
                palette::VIOLET,
            );
        }
        canvas.cylinder(
            pose.transform_point(-across),
            pose.transform_point(across),
            SOLE,
            palette::VIOLET,
        );
    }
}

impl Scene for Machine {
    fn slowdown(&self) -> f64 {
        SLOW
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        let count = (dt / EXCHANGE).round().max(1.0) as usize;
        let h = dt / count as f64;
        let mut push = Vec3::ZERO;
        for _ in 0..count {
            push += self.exchange(h)? / count as f64;
            self.time += h;
        }
        self.push = push;
        self.sand.read()?;
        self.fluid.read()?;
        let (angle, out) = (self.angle(), self.outside());
        let sluice = self.lift(self.sluice, plate_middle().y);
        let pan = self.in_pan();
        let t = self.time;
        let gate = self.lift(self.gate, gate_start().y);
        let fallen = self.start.fallen(&self.world, 0.1);
        let happened = [
            fallen > 0,
            fallen == start::COUNT,
            gate > 0.01,
            pan > 0.05,
            angle > 0.02,
            sluice > 0.005,
            out > 50,
            self.turned > TURNED,
            self.finish.closed[0],
            self.finish.risen(&self.world) > 0.02,
        ];
        for ((slot, happened), name) in self.events.iter_mut().zip(happened).zip(EVENTS) {
            if happened && slot.is_none() {
                *slot = Some(t);
                eprintln!("CHAIN EVENT {t:6.2} s {name}");
            }
        }
        let note = |used: &mut [f64; 2], event: usize, now: f64| {
            if self.events[event] == Some(t) {
                used[0] = now;
            }
            used[1] = used[1].max(now);
        };
        note(&mut self.sand_used, 5, pan);
        note(&mut self.turn_used, 8, self.turned);
        if self.events[5].is_none() {
            self.leaked = self.leaked.max(out);
        }
        if self.events[9].is_some() && !self.finish.running() && self.stopped.is_none() {
            self.stopped = Some(t);
            eprintln!("CHAIN EVENT {t:6.2} s flag opens its switch");
        }
        self.slipped = self.slipped.max(self.under_box());
        self.measure()?;
        let view = self.view();
        self.journey.step(view, dt * SLOW);
        if ((t * 60.0).round() as usize).is_multiple_of(22) {
            let [upper, pan_mass, falling, ground] = self.sand_parts();
            eprintln!(
                "CHAIN SAND {t:5.2} box {upper:.2} pan {pan_mass:.2} falling {falling:.2} ground {ground:.2} kg of {:.2}, slipped {}",
                self.sand_mass, self.slipped
            );
            let grip = [0, 1].map(|k| self.grip.load(k).unwrap_or_default().force);
            eprintln!(
                "CHAIN t={t:5.2} gate {:5.1} mm (sand {:6.1} N) pan {pan:5.2} kg (load {:6.1} N) turn {:6.3} deg sluice {:5.1} mm (water {:6.1} N) out {out} wheel {:6.2} rad flag {:6.1} mm switches {:?} supplied {:.2} J",
                1e3 * gate,
                grip[0].x,
                grip[1].y,
                angle.to_degrees(),
                1e3 * sluice,
                push.x,
                self.turned,
                1e3 * self.finish.risen(&self.world),
                self.finish.closed,
                self.finish.supplied(),
            );
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (at, half, turn) in sand_box() {
            let pose = Transform::new(at, Quat::from_rotation_z(turn));
            canvas.cuboid(pose, half, palette::VIOLET);
        }
        if let Ok(pose) = self.world.scene.body_pose(self.gate) {
            canvas.cuboid(pose, GATE_HALF, palette::CORAL);
            for (at, half) in hook() {
                let at = pose.compose(&Transform::from_translation(at));
                canvas.cuboid(at, half, palette::CORAL);
            }
        }
        self.start.draw(&self.world, canvas);
        self.finish.draw(&self.world, self.wheel, canvas);
        self.draw_works(canvas);
        self.banner.draw(canvas);
        scenery::draw_posts(canvas);
        if let Ok(pose) = self.world.scene.body_pose(self.beam) {
            let pan = self.grip.links()[1].local.position;
            for (at, half) in pan_plates() {
                canvas.cuboid(
                    pose.compose(&Transform::from_translation(pan + at)),
                    half,
                    palette::TEAL,
                );
            }
            let neck = pan + Vec3::new(0.0, 0.5 * (PIVOT.y - PAN.y - PLATE), 0.0);
            let size = Vec3::new(0.05, 0.5 * (PAN.y - PIVOT.y - PLATE) + 0.01, 0.03);
            canvas.cuboid(
                pose.compose(&Transform::from_translation(neck)),
                size,
                palette::TEAL,
            );
            let com = PAN - pan;
            let place = |p: Vec3| pose.transform_point(p - com);
            canvas.capsule(
                place(Vec3::new(PAN.x, PIVOT.y, 0.0)),
                place(TIP),
                TIP_RADIUS,
                palette::TEAL,
            );
            let weight = place(Vec3::new(WEIGHT_AT, PIVOT.y, 0.0));
            canvas.ball(weight, 0.08, palette::GRAPHITE);
        }
        canvas.capsule(PIVOT - Vec3::Y * PIVOT.y, PIVOT, 0.02, palette::STEEL);
        if let Ok(pose) = self.world.scene.body_pose(self.sluice) {
            for (at, half) in yoke() {
                canvas.cuboid(
                    pose.compose(&Transform::from_translation(at)),
                    half,
                    palette::ROSE,
                );
            }
        }
        let view = sand::GrainView {
            colors: &sand::LAYERS,
            hidden: &[],
            solid: &[],
            clear: &[],
            detail: 1,
            mirror: false,
            apart: &[],
        };
        self.sand.draw_grains(canvas, view);
        let water = &self.fluid.water;
        water::draw_water(canvas, &LOOK, &water.positions, &water.velocities);
        let running = [0, 2, 6, 8]
            .iter()
            .filter(|&&event| self.events[event].is_some())
            .count();
        canvas.text("energy set free");
        for (k, (part, energy)) in PARTS.iter().zip(self.energies).enumerate() {
            let mark = if k == running { ">" } else { " " };
            canvas.text(format!("{mark} {part:9} {energy:6.1} J"));
        }
        canvas.text("half speed");
        canvas.camera = self.journey.now;
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.sand.finite() && self.banner.finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut checks: Vec<Check> = (1..EVENTS.len())
            .map(|k| {
                let [before, after] = [k - 1, k].map(|k| self.events[k].unwrap_or(f64::NAN));
                Check::at_least(EVENTS[k], after - before, 0.0, "s after the event before")
            })
            .collect();
        let sand = self.sand_parts();
        let stopped = self.finish.closed[0] && !self.finish.closed[1];
        checks.extend([
            Check::at_least("flag opened its own switch", f64::from(stopped), 1.0, ""),
            Check::at_least(
                "sand in the pan over what opened the sluice",
                self.sand_used[1] / self.sand_used[0],
                RESERVE,
                "",
            ),
            Check::at_least(
                "turn of the wheel over what closed the switch",
                self.turn_used[1] / self.turn_used[0],
                RESERVE,
                "",
            ),
            Check::at_most(
                "work of the wheel over what the water gave",
                self.wheel_work / self.energies[3],
                1.0,
                "",
            ),
            Check::at_most(
                "grains right under the closed floor of the sand box",
                self.slipped as f64,
                0.0,
                "",
            ),
            Check::at_most(
                "sand in box, pan, air and on the ground off the start",
                (sand.iter().sum::<f64>() / self.sand_mass - 1.0).abs() * 100.0,
                0.01,
                "%",
            ),
            Check::at_most(
                "edges of the banner through its cloth",
                self.banner.crossed as f64,
                0.0,
                "",
            ),
            Check::at_least(
                "smallest distance of the banner to a solid part",
                1e3 * self.banner.clearance,
                0.0,
                "mm",
            ),
            Check::at_most(
                "water particles past the closed sluice",
                self.leaked as f64,
                0.0,
                "",
            ),
            self.fluid.check(),
        ]);
        checks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With one link missing everything up to it happens and nothing after it.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_missing_link_stops_the_chain() {
        for (missing, last) in [
            (Missing::LastDomino, 0),
            (Missing::Tab, 4),
            (Missing::Finger, 7),
        ] {
            let mut scene = machine(missing).unwrap();
            for _ in 0..240 {
                scene.step(1.0 / 30.0).unwrap();
            }
            for (k, event) in scene.events.iter().enumerate() {
                assert_eq!(event.is_some(), k <= last, "{} {event:?}", EVENTS[k]);
            }
        }
    }

    /// A free plate runs into resting water while sand runs into it from behind, without gravity:
    /// it takes both pushes in the same exchanges, and sand, water and plate keep their momentum.
    #[test]
    #[ignore = "needs a GPU"]
    fn sand_and_water_on_one_plate_keep_the_momentum() {
        let mut world = RigidWorld::new().unwrap();
        world.scene.set_gravity(Vec3::ZERO).unwrap();
        let half = Vec3::new(0.03, 0.1, 0.1);
        let mass = 4.0;
        let plate = rigid::body(
            &mut world,
            Transform::IDENTITY,
            mass,
            rigid::box_inertia(mass, half),
        )
        .unwrap();
        let mut cfg = GranularConfig::new([-0.6, -0.4, -0.4], [0.6, 0.4, 0.4]);
        cfg.cell_size = CELL as f32;
        cfg.gravity = [0.0; 3];
        let spacing = cfg.particle_spacing();
        let mut sand = Sand::new(cfg, GranularMaterial::dry_sand()).unwrap();
        let mut grains = sand::seeds([-0.14, -0.05, -0.05], [-0.06, 0.05, 0.05], spacing, |_| {
            Some(0)
        });
        grains.iter_mut().for_each(|g| g.velocity = [2.0, 0.0, 0.0]);
        sand.world.spawn_particles(&grains).unwrap();
        let mut grip = GranularCoupling::new(
            &world,
            &mut sand.world,
            vec![GranularLink::new(
                plate,
                ColliderShape::Box {
                    half_extents: half3(half),
                },
            )],
            1,
        )
        .unwrap();
        let s = f64::from(S);
        let skin = SphRigidBody::new(molla_solvers::sph_scene::surface_box(half, s));
        let drop = water::lattice([0.06, -0.05, -0.05], [0.12, 0.05, 0.05], S, |_| true);
        let base = molla_solvers::sph_scene::SphConfig {
            gravity: [0.0; 3],
            ..molla_solvers::sph_scene::SphConfig::water()
        };
        let mut fluid = Fluid::tuned(
            base,
            S,
            [[-0.6, -0.4, -0.4], [0.6, 0.4, 0.4]],
            drop,
            &[],
            vec![skin],
        )
        .unwrap();
        let start = SpatialVector::new(Vec3::X, Vec3::ZERO);
        world.scene.set_body_velocity(plate, start).unwrap();
        let parts = |world: &RigidWorld, sand: &mut Sand, fluid: &mut Fluid| {
            sand.read().unwrap();
            fluid.read().unwrap();
            let add = |v: &[[f32; 3]], m: f64| v.iter().map(|v| f64::from(v[0]) * m).sum::<f64>();
            let grains: Vec<[f32; 3]> = sand.grains.iter().map(|g| g.velocity).collect();
            [
                add(&grains, sand.grain_mass()),
                add(&fluid.water.velocities, fluid.mass),
                mass * body_state(world, plate).unwrap().linear_velocity.x,
            ]
        };
        let before = parts(&world, &mut sand, &mut fluid);
        let h = 1.0 / 300.0;
        for _ in 0..45 {
            let state = body_state(&world, plate).unwrap();
            let body = fluid.sim.body_mut(0);
            body.pose = state.pose;
            body.com = state.com();
            body.linear_velocity = state.linear_velocity;
            body.angular_velocity = state.angular_velocity;
            let load = fluid
                .sim
                .step_fsi(&fluid.engine, (h / 4.0) as f32, 4)
                .unwrap()[0];
            add_wrench(&mut world, plate, load.force, load.torque).unwrap();
            grip.step(&mut world, &mut sand.world, h).unwrap();
            add_wrench(&mut world, plate, -load.force, -load.torque).unwrap();
        }
        let after = parts(&world, &mut sand, &mut fluid);
        println!("momentum of sand, water, plate (kg m/s): {before:?} then {after:?}");
        let sum = |p: [f64; 3]| p.iter().sum::<f64>();
        let scale = before.iter().map(|p| p.abs()).sum::<f64>();
        assert!((after[0] - before[0]).abs() > 0.3 * before[0].abs());
        assert!(after[1] > 0.05 * scale);
        assert!((sum(after) - sum(before)).abs() < 0.01 * scale);
    }
}
