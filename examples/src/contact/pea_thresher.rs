use super::pea_crop::{
    Crop, HOLD, PEA_RADIUS, PEA_YELLOW, PEAS, POD, Stuff, between_shots, draw_shell, driven, slab,
};
use crate::harness::prelude::*;
use crate::render::draw::Camera;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "pea_thresher",
    about: "Springy blades rub pea pods against a turning sieve until they open and the peas fall through.",
    look_for: "a pod is squeezed between a blade and the sieve, its two halves part, and the peas drop through the holes.",
    view: View::Fixed(SHOTS[0]),
    seconds: 12.0,
    limits: Limits {
        budget: 9000.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

/// How many times slower the film runs, and how many times while most pods open.
const SLOW: [f64; 2] = [7.0, 10.0];
/// Simulated time shown at the slower pace (s).
const CLOSE: [f64; 2] = [0.92, 1.42];
/// Solver step (s), short enough for a blade that springs back at a shell.
const STEP: f64 = 1.25e-5;
/// Simulated length of the film (s).
#[cfg(test)]
const RUN: f64 = 1.4952;
const CENTRE: Vec3 = Vec3::new(0.0, 0.40, 0.0);
const DRUM: f64 = 0.30;
const DEPTH: f64 = 0.040;
/// Distance of the clear walls from the middle (m).
const CLEAR: f64 = DEPTH + 0.001;
/// Half length of the turning parts, which run on through the clear walls (m).
const THROUGH: f64 = CLEAR + 0.002;
const BARS: usize = 78;
/// Places of the hoops along the axis; the outer ones leave no slot for a shell beside the clear walls.
const HOOPS: [f64; 5] = {
    let outer = THROUGH - HOOP.z;
    [-outer, -0.5 * outer, 0.0, 0.5 * outer, outer]
};
const BAR: Vec3 = Vec3::new(0.002, 0.004, THROUGH);
const HOOP: Vec3 = Vec3::new(0.002, 0.0082, 0.002);
/// Drum rate at which gravity and centrifugal load relate as in a 1.68 m drum at 28 rpm (rad/s).
const DRUM_RATE: f64 = 4.9;
const BEATER: f64 = 0.15;
/// Hub small enough that a pod standing on edge fits between it and the sieve (m).
const HUB: f64 = 0.090;
const BLADES: usize = 6;
/// Blade long enough that a pod standing on edge also fits between its hinge and the sieve (m).
const BLADE: Vec3 = Vec3::new(0.029, 0.0015, THROUGH);
/// Backward slant of a blade from the radius (rad).
const SLANT: f64 = 25.0 * PI / 180.0;
/// Hinge stiffness of a blade of 3 mm hard polyethylene (N m/rad), and the torque at which it folds back (N m).
const BLADE_SPRING: f64 = 12.0;
const BLADE_TORQUE: f64 = 5.0;
/// Share of the work of bending that a blade gives back when it springs open.
const BLADE_BACK: f64 = 0.60;
/// Rate at which a blade counts as fully on its way back (rad/s).
const TURNING_BACK: f64 = 5.0;
const TIP_SPEED: f64 = 3.7;
/// Mass of the hub, an aluminium tube with a wall of 2 mm (kg).
const HUB_MASS: f64 = 2700.0 * TAU * HUB * 2.0 * CLEAR * 0.002;
/// Longest time for which a jam may slow the beater down (s).
const RECOVERY: f64 = 0.050;
/// Share of the freed peas that may break (%), as found damaged and pressed in a harvester's tank.
const BROKEN: f64 = 13.0;
const GAP: f64 = 0.009;
/// Direction from the drum axis to the beater axis (rad).
const LEAN: f64 = -50.0 * PI / 180.0;
const STRENGTH: f64 = 41.5;
/// Work that breaks a fresh pea pressed slowly between plates, the lowest of the mean values (J).
const BREAKING_WORK: f64 = 0.061;
const PLATE_SPEED: f64 = 5e-4;
const TRAY: Vec3 = Vec3::new(0.37, 0.03, 0.05);
const SHELF: Vec3 = Vec3::new(0.136, 0.002, 0.030);
const SHELF_RISE: f64 = 41.0 * PI / 180.0;
/// Time between two pods (s).
const FEED: f64 = 0.05;
/// Where the layer on the sieve starts and the angle between its pods (rad).
const LAYER: [f64; 2] = [-80.0 * PI / 180.0, 5.1 * PI / 180.0];
const BROKEN_RED: Color32 = Color32::from_rgb(214, 0, 20);
/// The drum with the tray, and the gap where the blades rub.
const SHOTS: [Camera; 2] = [
    camera([-0.09, 0.42, 0.0], 1.27, -0.30, 0.14),
    camera([0.085, 0.185, 0.0], 0.50, -0.26, 0.16),
];
/// Film times in which the camera moves to the gap and back (s).
const MOVE: [[f64; 2]; 2] = [[4.5, 6.7], [10.1, 12.0]];
const STUFF: Stuff = Stuff {
    stiffness: 1.6e6,
    damping: 28.0,
    friction: 0.5,
};
const PEA: Stuff = Stuff {
    stiffness: 1e5,
    damping: 10.0,
    ..STUFF
};
const SLICK: Stuff = Stuff {
    friction: 0.1,
    ..STUFF
};

/// What one threshing run is made of.
#[derive(Clone, Copy)]
struct Setup {
    /// Pods waiting on the shelf, and pods that lie on the sieve from the start.
    pods: usize,
    layer: usize,
    gap: f64,
    tip: f64,
    /// Turn of the beater at the start (rad).
    phase: f64,
    timer: Option<f64>,
    /// Time over which the load on a seam is averaged (s).
    average: f64,
    /// Contact stiffness of shells and tools (N/m).
    stiffness: f64,
    /// Torque at which a blade folds back (N m).
    torque: f64,
    /// Share of a blade's mass that swings as on a stiff arm.
    blade: f64,
    /// Share of the work of bending that a blade gives back.
    back: f64,
    /// Hinge stiffness of a blade (N m/rad).
    spring: f64,
}

/// Turn of the beater from one start to the next (rad), a third of the angle between two blades.
const START: f64 = TAU / (3 * BLADES) as f64;
const SHOWN: Setup = Setup {
    pods: 10,
    layer: 21,
    gap: GAP,
    tip: TIP_SPEED,
    phase: 2.0 * START,
    timer: None,
    average: HOLD,
    stiffness: STUFF.stiffness,
    torque: BLADE_TORQUE,
    blade: 0.71,
    back: BLADE_BACK,
    spring: BLADE_SPRING,
};

/// The drum with its beater standing still, out of reach of the pods on the sieve.
const IDLE: Setup = Setup {
    layer: 0,
    phase: 0.0,
    gap: 0.060,
    tip: 0.0,
    ..SHOWN
};

struct Thresher {
    crop: Crop,
    /// Film time (s).
    clock: f64,
    /// Simulated time up to which the film has come (s).
    due: f64,
    sieve: BodyHandle,
    hub: BodyHandle,
    blades: Vec<Blade>,
    flex: [f64; 3],
    /// Set speed of the beater (rad/s), and the angle through which it has turned (rad).
    rate: f64,
    turned: f64,
    /// Time below 95 % of the set speed: all of it, the present stretch and the longest one (s).
    slow: [f64; 3],
    /// Plate load at which one pod pressed flat came open (N).
    plate_load: f64,
    /// Second drum, not drawn, in which the beater stands still.
    idle: Option<Box<Thresher>>,
}

fn build() -> Result<Box<dyn Scene>> {
    let plate_load = press_flat()?;
    Ok(Box::new(Thresher {
        plate_load,
        idle: Some(Box::new(thresher(IDLE)?)),
        ..thresher(SHOWN)?
    }))
}

/// A drum with three pods and no press trial, for the smoke test.
#[cfg(test)]
pub fn smoke() -> Result<Box<dyn Scene>> {
    let few = Setup {
        pods: 1,
        layer: 2,
        ..SHOWN
    };
    Ok(Box::new(thresher(few)?))
}

/// Seam load at which a pod lying between two closing plates opens (N).
fn press_flat() -> Result<f64> {
    let mut crop = Crop::new(STRENGTH)?;
    let half = Vec3::new(0.05, 0.005, 0.05);
    let low = driven(
        &mut crop.world,
        Transform::from_translation(Vec3::Y * -half.y),
        Vec3::ZERO,
        Vec3::ZERO,
    )?;
    let high = driven(
        &mut crop.world,
        Transform::from_translation(Vec3::Y * (2.0 * POD.y + 1e-4 + half.y)),
        Vec3::Y * -PLATE_SPEED,
        Vec3::ZERO,
    )?;
    for plate in [low, high] {
        slab(&mut crop.world, plate, Transform::IDENTITY, half, STUFF)?;
        crop.tool(plate, "plate");
    }
    crop.pod(Transform::from_translation(Vec3::Y * POD.y), STUFF, PEA)?;
    while crop.time < 0.4 && crop.opened() == 0 {
        crop.step(STEP)?;
    }
    Ok(crop.pods[0].opened.map_or(f64::NAN, |o| o.load))
}

fn thresher(setup: Setup) -> Result<Thresher> {
    let stuff = Stuff {
        stiffness: setup.stiffness,
        damping: STUFF.damping * (setup.stiffness / STUFF.stiffness).sqrt(),
        ..STUFF
    };
    let mut crop = Crop::new(STRENGTH)?;
    crop.timer = setup.timer;
    crop.average = setup.average;
    let world = &mut crop.world;
    rigid::ground(world, 0.5)?;
    let around = |t: f64, r: f64| CENTRE + Vec3::new(t.cos(), t.sin(), 0.0) * r;

    // Clear front and back of the housing, the tray, the feed shelf, and sides with a roof.
    let frame = rigid::fixed(world, Transform::IDENTITY)?;
    for s in [-1.0, 1.0] {
        let wall = Transform::from_translation(Vec3::new(0.0, 0.384, s * (CLEAR + 0.005)));
        slab(world, frame, wall, Vec3::new(TRAY.x, 0.376, 0.005), SLICK)?;
        for (at, half) in tray_sides(s) {
            let side = Transform::from_translation(at);
            slab(world, frame, side, half, STUFF)?;
        }
    }
    let floor = Transform::from_translation(Vec3::Y * 0.004);
    slab(world, frame, floor, TRAY.with_y(0.004), STUFF)?;
    slab(world, frame, shelf(), SHELF, SLICK)?;
    for (at, half) in housing() {
        slab(world, frame, Transform::from_translation(at), half, STUFF)?;
    }

    // Sieve drum of bars along the axis and short hoop pieces between them.
    let sieve = driven(
        world,
        Transform::from_translation(CENTRE),
        Vec3::ZERO,
        Vec3::Z * DRUM_RATE,
    )?;
    for (pose, half) in sieve_parts() {
        slab(world, sieve, pose, half, stuff)?;
    }

    // Beater with blades on spring hinges.
    let axis = around(LEAN, DRUM - setup.gap - BEATER);
    let rate = setup.tip / BEATER;
    let spin = HUB_MASS * HUB * HUB;
    let across = 0.5 * spin + HUB_MASS * CLEAR * CLEAR / 3.0;
    let place = Transform::from_translation(axis);
    let hub = rigid::body(world, place, HUB_MASS, Vec3::new(across, across, spin))?;
    let axle = rigid::joint(world, None, hub, JointType::Revolute, axis, Vec3::Z)?;
    let motor = JointMotor {
        mode: JointTargetMode::Velocity,
        target_velocity: rate,
        damping: 20.0,
        // The clutch slips when three blades fold back at once.
        max_force: 3.0 * setup.torque,
        ..Default::default()
    };
    world.scene.set_joint_motor(axle, JointAxis::AngX, motor)?;
    let drum = ColliderGeometry::Cylinder {
        half_height: THROUGH,
        radius: HUB,
    };
    let lying = Transform::new(Vec3::ZERO, Quat::from_rotation_x(0.5 * PI));
    super::pea_crop::fit(world, hub, drum, lying, stuff, true)?;
    let blades = (0..BLADES)
        .map(|i| {
            blade(
                world,
                hub,
                axis,
                setup.phase + i as f64 * TAU / BLADES as f64,
                [setup.blade, setup.spring, setup.torque],
                stuff,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    for body in blades.iter().map(|b| b.body).chain([hub]) {
        let arm = world.scene.body_pose(body)?.position - axis;
        let motion = SpatialVector::new((Vec3::Z * rate).cross(arm), Vec3::Z * rate);
        world.scene.set_body_velocity(body, motion)?;
    }

    crop.tool(sieve, "sieve");
    crop.tool(hub, "beater hub");
    for blade in &blades {
        crop.tool(blade.body, "blade");
    }
    for i in 0..setup.layer {
        let t = LAYER[0] - LAYER[1] * i as f64;
        let aside = 0.012 * (i as f64 * 0.618_034).fract() - 0.006;
        let at = around(t, DRUM - POD.y - 4e-4) + Vec3::Z * aside;
        let turn = Quat::from_rotation_z(t - 0.5 * PI) * Quat::from_rotation_y(0.5 * PI);
        crop.pod(Transform::new(at, turn), stuff, PEA)?;
        crop.carry(CENTRE, DRUM_RATE)?;
    }
    for i in 0..setup.pods {
        let up = 0.016 + 0.0262 * i as f64;
        let turn = Quat::from_rotation_z(SHELF_RISE);
        let aside = 0.012 * (i as f64 * 0.618_034).fract() - 0.006;
        let at = shelf().transform_point(Vec3::new(up - SHELF.x, SHELF.y + POD.y + 2e-4, aside));
        let pose = Transform::new(at, turn * Quat::from_rotation_y(0.5 * PI));
        crop.pod(pose, stuff, PEA)?;
        crop.hold(FEED * i as f64)?;
    }
    Ok(Thresher {
        crop,
        clock: 0.0,
        due: 0.0,
        sieve,
        hub,
        blades,
        flex: [setup.spring, setup.torque, setup.back],
        rate,
        turned: 0.0,
        slow: [0.0; 3],
        plate_load: f64::NAN,
        idle: None,
    })
}

/// Sides and roof of the housing around the drum, as centres and half extents.
fn housing() -> [(Vec3, Vec3); 3] {
    let (low, high) = (0.068, 0.760);
    let (mid, tall) = (0.5 * (low + high), 0.5 * (high - low));
    let side = |s: f64| {
        let at = Vec3::new(s * (TRAY.x + 0.003), mid, 0.0);
        (at, Vec3::new(0.003, tall, TRAY.z))
    };
    let roof = Vec3::new(0.0, high + 0.003, 0.0);
    [
        side(-1.0),
        side(1.0),
        (roof, Vec3::new(TRAY.x + 0.006, 0.003, TRAY.z)),
    ]
}

/// Pose of the shelf from which the pods slide into the drum.
fn shelf() -> Transform {
    let turn = Quat::from_rotation_z(SHELF_RISE);
    let foot = CENTRE + Vec3::new(-0.13, 0.0, 0.0);
    Transform::new(foot + turn * Vec3::X * SHELF.x, turn)
}

/// Centres and half extents of the long and the short tray side at `s`.
fn tray_sides(s: f64) -> [(Vec3, Vec3); 2] {
    let y = 0.008 + TRAY.y;
    [
        (
            Vec3::new(0.0, y, s * (TRAY.z + 0.003)),
            Vec3::new(TRAY.x + 0.006, TRAY.y, 0.003),
        ),
        (
            Vec3::new(s * (TRAY.x + 0.003), y, 0.0),
            Vec3::new(0.003, TRAY.y, TRAY.z),
        ),
    ]
}

/// Poses and half extents of the sieve's bars and hoop pieces in the drum frame.
fn sieve_parts() -> Vec<(Transform, Vec3)> {
    let mut parts = Vec::new();
    let pitch = TAU / BARS as f64;
    let place = |t: f64, z: f64| {
        let at = Vec3::new(t.cos(), t.sin(), 0.0) * (DRUM + BAR.x) + Vec3::Z * z;
        Transform::new(at, Quat::from_rotation_z(t))
    };
    for i in 0..BARS {
        let t = i as f64 * pitch;
        parts.push((place(t, 0.0), BAR));
        parts.extend(HOOPS.map(|z| (place(t + 0.5 * pitch, z), HOOP)));
    }
    parts
}

/// Distance of a blade's hinge from the beater axis (m).
fn blade_foot() -> f64 {
    let length = 2.0 * BLADE.x;
    (BEATER.powi(2) - (length * SLANT.sin()).powi(2)).sqrt() - length * SLANT.cos()
}

/// Blade at the angle `t` of the beater, slanted against the turning sense.
fn blade(
    world: &mut RigidWorld,
    hub: BodyHandle,
    axis: Vec3,
    t: f64,
    [share, spring, torque]: [f64; 3],
    stuff: Stuff,
) -> Result<Blade> {
    let length = 2.0 * BLADE.x;
    let foot = blade_foot();
    let hinge = axis + Vec3::new(t.cos(), t.sin(), 0.0) * foot;
    let turn = Quat::from_rotation_z(t - SLANT);
    let mass = share * 950.0 * 8.0 * BLADE.x * BLADE.y * CLEAR;
    let pose = Transform::new(hinge + turn * Vec3::X * BLADE.x, turn);
    let blade = rigid::body(world, pose, mass, rigid::box_inertia(mass, BLADE))?;
    let geometry = ColliderGeometry::Cuboid {
        half_extents: BLADE,
    };
    super::pea_crop::fit(world, blade, geometry, Transform::IDENTITY, stuff, true)?;
    let joint = rigid::joint(world, Some(hub), blade, JointType::Revolute, hinge, Vec3::Z)?;
    let motor = JointMotor {
        mode: JointTargetMode::Position,
        stiffness: spring,
        max_force: torque,
        damping: (spring * mass * length * length / 3.0).sqrt(),
        ..Default::default()
    };
    world.scene.set_joint_motor(joint, JointAxis::AngX, motor)?;
    Ok(Blade {
        body: blade,
        joint,
        rest: t - SLANT,
    })
}

/// Where the peas are: in the drum, on their way down, or anywhere else.
struct Blade {
    body: BodyHandle,
    joint: JointHandle,
    /// Angle of the unbent blade in the frame of the hub (rad).
    rest: f64,
}

/// Sets the hinges of the blades: a blade that springs open pushes with the share `back` of its torque.
fn flex(
    world: &mut RigidWorld,
    hub: BodyHandle,
    blades: &[Blade],
    [spring, torque, back]: [f64; 3],
) -> Result<()> {
    let base = world.scene.body_pose(hub)?.rotation.inverse();
    let turning = world.scene.body_velocity(hub)?.angular.z;
    for blade in blades {
        let q = base * world.scene.body_pose(blade.body)?.rotation;
        let bend = (2.0 * q.z.atan2(q.w) - blade.rest + PI).rem_euclid(TAU) - PI;
        let rate = world.scene.body_velocity(blade.body)?.angular.z - turning;
        let opening = (-rate * bend.signum() / TURNING_BACK).clamp(0.0, 1.0);
        let share = 1.0 - (1.0 - back) * opening;
        let motor = JointMotor {
            mode: JointTargetMode::Position,
            stiffness: spring * share,
            max_force: torque * share,
            ..Default::default()
        };
        world
            .scene
            .set_joint_motor(blade.joint, JointAxis::AngX, motor)?;
    }
    Ok(())
}

#[derive(Default)]
struct Tally {
    inside: usize,
    through: usize,
    lost: usize,
}

impl Thresher {
    /// One solver step of both drums.
    fn advance(&mut self, dt: f64) -> Result<()> {
        if let Some(idle) = &mut self.idle {
            idle.advance(dt)?;
        }
        flex(&mut self.crop.world, self.hub, &self.blades, self.flex)?;
        self.crop.step(dt)?;
        let speed = self.crop.world.scene.body_velocity(self.hub)?.angular.z;
        self.turned += dt * speed;
        let [all, present, longest] = &mut self.slow;
        if speed < 0.95 * self.rate {
            *all += dt;
            *present += dt;
            *longest = longest.max(*present);
        } else {
            *present = 0.0;
        }
        Ok(())
    }

    /// Peas pressed with more than the work that breaks one, and peas of opened pods.
    fn broken(&self) -> [usize; 2] {
        let works = self.crop.pea_works.iter();
        let broken = works.filter(|&&w| w > BREAKING_WORK).count();
        [broken, PEAS * self.crop.opened()]
    }

    /// Largest work that pressed any pea in one squeeze (J).
    fn hardest(&self) -> f64 {
        self.crop.pea_works.iter().copied().fold(0.0, f64::max)
    }

    fn pose(&self, body: BodyHandle) -> Transform {
        let pose = self.crop.world.scene.body_pose(body);
        pose.unwrap_or(Transform::IDENTITY)
    }

    fn tally(&self) -> Tally {
        let mut tally = Tally::default();
        for &pea in self.crop.pods.iter().flat_map(|p| &p.peas) {
            let at = self.pose(pea).position;
            let off = at - CENTRE;
            if off.x.hypot(off.y) < DRUM && off.z.abs() < DEPTH + 0.002 {
                tally.inside += 1;
            } else if at.x.abs() < TRAY.x + 0.002 && at.z.abs() < TRAY.z + 0.002 && at.y > 0.0 {
                tally.through += 1;
            } else {
                tally.lost += 1;
            }
        }
        tally
    }

    fn draw_sieve(&self, canvas: &mut Canvas) {
        let sieve = self.pose(self.sieve);
        for (pose, half) in sieve_parts() {
            canvas.cuboid(sieve.compose(&pose), half, palette::TEAL);
        }
    }

    fn draw_beater(&self, canvas: &mut Canvas) {
        let hub = self.pose(self.hub);
        let along = Vec3::Z * THROUGH;
        let (back, front) = (hub.position - along, hub.position + along);
        canvas.cylinder(back, front, HUB, palette::VIOLET);
        for blade in &self.blades {
            let blade = self.pose(blade.body);
            canvas.cuboid(blade, BLADE, palette::CORAL);
            // Holder from the hub to the hinge at the root of the blade.
            let arm = blade.transform_point(-Vec3::X * BLADE.x) - hub.position;
            let turn = Quat::from_rotation_z(arm.y.atan2(arm.x));
            let foot = arm.length();
            let bracket = hub.position + turn * Vec3::X * 0.5 * (HUB + foot);
            let half = Vec3::new(0.5 * (foot - HUB) + 0.004, 0.005, BLADE.z);
            canvas.cuboid(Transform::new(bracket, turn), half, palette::VIOLET);
        }
    }

    fn draw_crop(&self, canvas: &mut Canvas) {
        for (i, pod) in self.crop.pods.iter().enumerate() {
            let pale = if pod.opened.is_some() { 0.45 } else { 0.0 };
            let skin = palette::mix(palette::LIME, palette::IVORY, pale);
            for (half, s) in pod.halves.iter().zip([-1.0, 1.0]) {
                draw_shell(canvas, self.pose(*half), s, skin);
            }
            for (k, &pea) in pod.peas.iter().enumerate() {
                let whole = self.crop.pea_works[PEAS * i + k] <= BREAKING_WORK;
                let colour = if whole { PEA_YELLOW } else { BROKEN_RED };
                canvas.ball(self.pose(pea).position, PEA_RADIUS, colour);
            }
        }
    }

    /// Tray, the rim of the drum on its two rollers behind the crop, and the beater's post.
    fn draw_stand(&self, canvas: &mut Canvas) {
        let floor = Transform::from_translation(Vec3::Y * 0.004);
        canvas.cuboid(floor, TRAY.with_y(0.004), palette::SKY);
        for s in [-1.0, 1.0] {
            for (k, (mut at, mut half)) in tray_sides(s).into_iter().enumerate() {
                // The long side in front is cut down to a lip that leaves the peas in view.
                if k == 0 && s > 0.0 {
                    (at.y, half.y) = (0.010, 0.010);
                }
                canvas.cuboid(Transform::from_translation(at), half, palette::SKY);
            }
        }
        let sieve = self.pose(self.sieve);
        let behind = -Vec3::Z * (DEPTH + 0.02);
        let width = PI / BARS as f64 * (DRUM + 0.006);
        for i in 0..BARS {
            let turn = Quat::from_rotation_z(i as f64 * TAU / BARS as f64);
            let at = turn * Vec3::X * (DRUM + 0.004) + behind;
            let part = sieve.compose(&Transform::new(at, turn));
            canvas.cuboid(part, Vec3::new(0.004, width, 0.020), palette::AMBER);
        }
        for s in [-1.0, 1.0] {
            let radius = 0.03;
            let out = Vec3::new(s * 0.86, -0.51, 0.0).normalize();
            let at = CENTRE + out * (DRUM + 0.008 + radius) + behind;
            let along = Vec3::Z * 0.015;
            canvas.cylinder(at - along, at + along, radius, palette::ROSE);
            let post = at - along * 1.6;
            canvas.cylinder(post.with_y(0.0), post, 0.012, palette::GRAPHITE);
            canvas.cylinder(post, at, 0.008, palette::GRAPHITE);
        }
        for (at, half) in housing() {
            canvas.cuboid(Transform::from_translation(at), half, palette::SKY);
        }
        canvas.cuboid(shelf(), SHELF, palette::ROSE);
        for x in [-0.7, 0.7] {
            let at = shelf().transform_point(Vec3::new(x * SHELF.x, 0.0, -SHELF.z));
            let back = at - Vec3::Z * 0.06;
            canvas.cylinder(at, back, 0.005, palette::GRAPHITE);
            canvas.cylinder(back.with_y(0.0), back, 0.008, palette::GRAPHITE);
        }
        let hub = self.pose(self.hub).position;
        let head = hub - Vec3::Z * (DEPTH + 0.06);
        canvas.cylinder(head.with_y(0.0), head, 0.015, palette::GRAPHITE);
        canvas.cylinder(head, hub, 0.012, palette::GRAPHITE);
    }
}

impl Scene for Thresher {
    fn slowdown(&self) -> f64 {
        SLOW[usize::from((CLOSE[0]..CLOSE[1]).contains(&self.crop.time))]
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        self.clock += dt * self.slowdown();
        self.due += dt;
        while self.crop.time + 0.5 * STEP < self.due {
            self.advance(STEP)?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let [near, back] = MOVE;
        canvas.camera = Some(if self.clock < back[0] {
            between_shots(SHOTS, near, self.clock)
        } else {
            between_shots([SHOTS[1], SHOTS[0]], back, self.clock)
        });
        canvas.tile = Some(tile::ROBOT);
        self.draw_stand(canvas);
        self.draw_sieve(canvas);
        canvas.hero(|canvas| {
            self.draw_beater(canvas);
            self.draw_crop(canvas);
        });
        canvas.text(format!("shown at 1/{:.0} of real speed", self.slowdown()));
        canvas.text(format!(
            "pods open {} of {}, peas through the sieve {} of {}",
            self.crop.opened(),
            self.crop.pods.len(),
            self.tally().through,
            self.crop.pea_loads.len()
        ));
        let [broken, freed] = self.broken();
        canvas.text(format!(
            "broken peas {broken} of {freed}, hardest knock {:.0} of {:.0} mJ",
            1e3 * self.hardest(),
            1e3 * BREAKING_WORK
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.crop.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.crop.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.crop.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let openings: Vec<_> = self.crop.pods.iter().filter_map(|p| p.opened).collect();
        let weakest = openings
            .iter()
            .map(|o| o.load)
            .fold(f64::INFINITY, f64::min);
        let untouched = openings.iter().filter(|o| !o.touched).count();
        let idle = self.idle.as_ref();
        let idle = idle.map_or(f64::NAN, |drum| drum.crop.opened() as f64);
        let tally = self.tally();
        let pods = self.crop.pods.iter();
        let pieces = pods.flat_map(|p| p.halves.iter().chain(&p.peas));
        let outside = pieces.filter(|&&b| self.pose(b).position.z.abs() > CLEAR);
        let outside = outside.count();
        let [broken, freed] = self.broken();
        let time = self.crop.time;
        let [shell, pea] = self.crop.overlap;
        let place = "deepest overlap of a shell";
        let place = match &self.crop.deepest {
            Some((time, [a, b])) => format!("{place}, {a} and {b} at {time:.3} s"),
            None => place.into(),
        };
        vec![
            Check::within(
                "plate load at opening off the seam strength",
                100.0 * (self.plate_load / STRENGTH - 1.0),
                5.0,
                "%",
            ),
            Check::at_least("smallest seam load at an opening", weakest, STRENGTH, "N"),
            Check::at_most("pods opened while the beater stands still", idle, 0.0, ""),
            Check::at_most("pods opened without a push", untouched as f64, 0.0, ""),
            Check::at_most("peas lost", tally.lost as f64, 0.0, ""),
            Check::at_most(
                "shells and peas outside the clear walls",
                outside as f64,
                0.0,
                "",
            ),
            Check::at_least(
                "peas in the drum and below it",
                (tally.inside + tally.through) as f64,
                self.crop.pea_loads.len() as f64,
                "",
            ),
            Check::at_least("pods opened", openings.len() as f64, 1.0, ""),
            Check::at_most(place, shell * 1e3, 0.5, "mm"),
            Check::at_most(
                format!("broken peas, share of the {freed} freed"),
                100.0 * broken as f64 / freed as f64,
                BROKEN,
                "%",
            ),
            Check::at_least(
                "average speed of the beater",
                100.0 * self.turned / (self.rate * time),
                95.0,
                "%",
            ),
            Check::at_most(
                "time in which the beater is slowed",
                100.0 * self.slow[0] / time,
                5.0,
                "%",
            ),
            Check::at_most(
                "longest time in which it is slowed",
                1e3 * self.slow[2],
                1e3 * RECOVERY,
                "ms",
            ),
            Check::at_most(
                "deepest squash of a pea",
                pea * 1e3,
                200.0 * PEA_RADIUS,
                "mm",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failed(scene: &Thresher) -> Vec<String> {
        let checks = scene.checks();
        let red = checks.iter().filter(|c| !c.pass());
        red.map(|c| c.name.clone()).collect()
    }

    fn run(setup: Setup, seconds: f64) -> Thresher {
        let mut scene = thresher(setup).unwrap();
        for _ in 0..(seconds / STEP).round() as usize {
            scene.advance(STEP).unwrap();
        }
        scene
    }

    /// Three starts, and one of them with half and double the averaging time.
    /// Known result: the start at 20 deg fails here, a shell sinks in 0.506 mm where 0.5 mm is allowed.
    #[test]
    #[ignore = "takes hours"]
    fn series_of_runs() {
        let cases = [(0.0, 1.0), (1.0, 1.0), (2.0, 1.0), (0.0, 0.5), (0.0, 2.0)];
        let trial = |(turn, part): (f64, f64)| {
            let average = part * HOLD;
            let setup = Setup {
                phase: turn * START,
                average,
                ..SHOWN
            };
            let mut scene = thresher(setup).unwrap();
            scene.idle = Some(Box::new(thresher(Setup { average, ..IDLE }).unwrap()));
            while scene.crop.time < RUN {
                scene.advance(STEP).unwrap();
            }
            let idle = scene.idle.as_ref().map_or(0, |drum| drum.crop.opened());
            let [broken, freed] = scene.broken();
            let deepest = 1e3 * scene.crop.overlap[0];
            println!(
                "start {:.2} rad, average {:.2} ms: {} open, {idle} beside a beater at rest, {} peas through, {broken} of {freed} broken, hardest {:.1} mJ, overlap {deepest:.2} mm, beater {:.1} % of its speed, slowed {:.1} ms at most",
                setup.phase,
                1e3 * average,
                scene.crop.opened(),
                scene.tally().through,
                1e3 * scene.hardest(),
                100.0 * scene.turned / (scene.rate * scene.crop.time),
                1e3 * scene.slow[2],
            );
            (scene.crop.opened(), idle, [broken, freed], deepest)
        };
        let ends: Vec<_> = std::thread::scope(|s| {
            let runs = cases.map(|case| s.spawn(move || trial(case)));
            runs.map(|r| r.join().unwrap()).to_vec()
        });
        assert!(ends.iter().all(|e| e.0 > 0 && e.1 == 0), "{ends:?}");
        assert!(ends.iter().all(|e| e.3 <= 0.5), "{ends:?}");
        let [broken, freed] = [0, 1].map(|k| ends[..3].iter().map(|e| e.2[k]).sum::<usize>());
        assert!(100.0 * broken as f64 <= BROKEN * freed as f64, "{ends:?}");
    }

    /// A blade bent by hand and let go moves with the set share of the work of bending.
    #[test]
    fn a_blade_gives_back_its_share_of_the_work() {
        for (back, bent) in [
            (BLADE_BACK, 0.5),
            (BLADE_BACK, 0.9),
            (0.39, 0.67),
            (1.0, 0.67),
        ] {
            let mut world = RigidWorld::new().unwrap();
            world.solver.contact_impacts = false;
            let hub = driven(&mut world, Transform::IDENTITY, Vec3::ZERO, Vec3::ZERO).unwrap();
            let data = [SHOWN.blade, BLADE_SPRING, BLADE_TORQUE];
            let one = blade(&mut world, hub, Vec3::ZERO, 0.0, data, STUFF).unwrap();
            let mass = world.scene.body_mass_properties(one.body).unwrap();
            let about = mass.inertia.z_axis.z + mass.mass * BLADE.x * BLADE.x;
            let turn = Quat::from_rotation_z(one.rest - bent);
            let at = Vec3::X * blade_foot() + turn * Vec3::X * BLADE.x;
            world
                .scene
                .set_body_pose(one.body, Transform::new(at, turn))
                .unwrap();
            let mut fastest = 0.0_f64;
            for _ in 0..600 {
                let flexing = [BLADE_SPRING, BLADE_TORQUE, back];
                flex(&mut world, hub, std::slice::from_ref(&one), flexing).unwrap();
                world.step(STEP).unwrap();
                let motion = world.scene.body_velocity(one.body).unwrap();
                fastest = fastest.max(motion.angular.z.abs());
            }
            let edge = BLADE_TORQUE / BLADE_SPRING;
            let work = 0.5 * BLADE_TORQUE * edge + BLADE_TORQUE * (bent - edge);
            let share = 0.5 * about * fastest * fastest / work;
            assert!(
                (share - back).abs() < 0.05,
                "{share} instead of {back} at {bent} rad"
            );
        }
    }

    /// Averaged over 0.1 ms, the hits of a falling pod open it without any beater.
    #[test]
    fn a_short_average_opens_pods_beside_a_beater_at_rest() {
        let mut scene = thresher(Setup {
            layer: 0,
            pods: 0,
            ..SHOWN
        })
        .unwrap();
        let mut idle = thresher(Setup {
            pods: 2,
            average: 1e-4,
            ..IDLE
        })
        .unwrap();
        while idle.crop.time < 0.8 && idle.crop.opened() == 0 {
            idle.advance(STEP).unwrap();
        }
        scene.idle = Some(Box::new(idle));
        let red = failed(&scene);
        let name = "pods opened while the beater stands still";
        assert!(red.iter().any(|r| r == name), "{red:?}");
    }

    /// A pod on edge spans the free room everywhere around the beater without being wedged.
    #[test]
    fn a_standing_pod_fits_beside_the_beater() {
        let room = GAP + BEATER - HUB.max(blade_foot() + BLADE.y);
        let span = 2.0 * POD.x.hypot(POD.z);
        assert!(room > span, "{room} {span}");
        // No turning part leaves a slot at the clear walls.
        for reach in [HOOPS[4] + HOOP.z, BAR.z, BLADE.z, THROUGH] {
            assert!(reach > CLEAR, "{reach}");
        }
        // Between two hoops a closed pod passes on its side.
        let hole = HOOPS[4] - HOOPS[3] - 2.0 * HOOP.z;
        assert!(hole > 2.0 * POD.y, "{hole}");
        const { assert!(TRAY.x - DRUM - 2.0 * BAR.x > 2.0 * POD.x) };
    }

    #[test]
    fn a_flat_press_opens_a_pod_at_the_seam_strength() {
        let load = press_flat().unwrap();
        assert!((load / STRENGTH - 1.0).abs() < 0.05, "{load}");
    }

    #[test]
    fn a_pod_opened_by_a_clock_fails_two_checks() {
        let setup = Setup {
            pods: 1,
            layer: 0,
            timer: Some(1e-3),
            ..SHOWN
        };
        let red = failed(&run(setup, 1.5e-3));
        for name in [
            "smallest seam load at an opening",
            "pods opened without a push",
        ] {
            assert!(red.iter().any(|r| r == name), "{red:?}");
        }
    }
}
