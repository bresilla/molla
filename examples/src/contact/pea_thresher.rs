use super::pea_crop::{
    Crop, PEA_RADIUS, PEA_YELLOW, POD, Stuff, between_shots, draw_shell, driven, slab,
};
use crate::harness::prelude::*;
use crate::render::draw::Camera;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "pea_thresher",
    about: "Soft blades rub pea pods against a turning sieve until they open and the peas fall through.",
    look_for: "a pod is squeezed between a blade and the sieve, its two halves part, and the peas drop through the holes.",
    view: View::Fixed(SHOTS[0]),
    seconds: 12.0,
    limits: Limits {
        budget: 3600.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

/// How many times slower the film runs, and how many times while the first pods open.
const SLOW: [f64; 2] = [5.0, 10.0];
/// Simulated time shown at the slower pace (s).
const CLOSE: [f64; 2] = [0.90, 1.15];
/// Longest solver step (s).
const STEP: f64 = 2.5e-5;
const CENTRE: Vec3 = Vec3::new(0.0, 0.52, 0.0);
const DRUM: f64 = 0.30;
const DEPTH: f64 = 0.040;
const BARS: usize = 78;
const HOOPS: [f64; 4] = [-0.03, -0.01, 0.01, 0.03];
const BAR: Vec3 = Vec3::new(0.002, 0.004, DEPTH);
const HOOP: Vec3 = Vec3::new(0.002, 0.0082, 0.002);
/// Drum rate at which gravity and centrifugal load relate as in a 1.68 m drum at 28 rpm (rad/s).
const DRUM_RATE: f64 = 4.9;
const BEATER: f64 = 0.15;
/// Hub small enough that a pod standing on edge fits between it and the sieve (m).
const HUB: f64 = 0.090;
const BLADES: usize = 6;
const BLADE: Vec3 = Vec3::new(0.0225, 0.0015, DEPTH - 0.002);
/// Backward slant of a blade from the radius (rad).
const SLANT: f64 = 25.0 * PI / 180.0;
/// Hinge stiffness of a blade (N m/rad), and the torque at which it folds back (N m).
const BLADE_SPRING: f64 = 8.0;
const BLADE_TORQUE: f64 = 2.0;
const TIP_SPEED: f64 = 4.9;
const GAP: f64 = 0.009;
/// Direction from the drum axis to the beater axis (rad).
const LEAN: f64 = -50.0 * PI / 180.0;
const STRENGTH: f64 = 41.5;
const PLATE_SPEED: f64 = 0.02;
const TRAY: Vec3 = Vec3::new(0.35, 0.03, 0.05);
const SHELF: Vec3 = Vec3::new(0.136, 0.002, 0.030);
const SHELF_RISE: f64 = 41.0 * PI / 180.0;
/// Time between two pods (s).
const FEED: f64 = 0.14;
/// The whole machine, and the gap with the peas that fall below it.
const SHOTS: [Camera; 2] = [
    camera([-0.10, 0.45, 0.02], 1.50, -0.30, 0.10),
    camera([0.17, 0.230, 0.0], 0.75, -0.42, 0.14),
];
/// Film time in which the camera moves from the first shot to the second (s).
const MOVE: [f64; 2] = [0.8, 2.8];
const STUFF: Stuff = Stuff {
    stiffness: 2e5,
    damping: 10.0,
    friction: 0.5,
};
const PEA: Stuff = Stuff {
    stiffness: 1e5,
    ..STUFF
};
const SLICK: Stuff = Stuff {
    friction: 0.1,
    ..STUFF
};

/// What one threshing run is made of.
#[derive(Clone, Copy)]
struct Setup {
    pods: usize,
    gap: f64,
    tip: f64,
    /// Turn of the beater at the start (rad).
    phase: f64,
    timer: Option<f64>,
    /// Contact stiffness of shells and tools (N/m).
    stiffness: f64,
    /// Torque at which a blade folds back (N m).
    torque: f64,
    /// Mass of a blade over that of 3 mm rubber.
    blade: f64,
    /// Hinge stiffness of a blade (N m/rad).
    spring: f64,
}

const SHOWN: Setup = Setup {
    pods: 10,
    gap: GAP,
    tip: TIP_SPEED,
    phase: 0.0,
    timer: None,
    stiffness: STUFF.stiffness,
    torque: BLADE_TORQUE,
    blade: 0.5,
    spring: BLADE_SPRING,
};

struct Thresher {
    crop: Crop,
    /// Film time (s).
    clock: f64,
    sieve: BodyHandle,
    hub: BodyHandle,
    blades: Vec<BodyHandle>,
    /// Plate load at which one pod pressed flat came open (N).
    plate_load: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let plate_load = press_flat()?;
    Ok(Box::new(Thresher {
        plate_load,
        ..thresher(SHOWN)?
    }))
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
        crop.tool(plate);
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
    let world = &mut crop.world;
    rigid::ground(world, 0.5)?;
    let around = |t: f64, r: f64| CENTRE + Vec3::new(t.cos(), t.sin(), 0.0) * r;

    // Clear front and back of the housing, the tray, the feed shelf, and sides with a roof.
    let frame = rigid::fixed(world, Transform::IDENTITY)?;
    for s in [-1.0, 1.0] {
        let wall = Transform::from_translation(Vec3::new(0.0, 0.47, s * (DEPTH + 0.006)));
        slab(world, frame, wall, Vec3::new(TRAY.x, 0.41, 0.005), SLICK)?;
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
    let hub = driven(
        world,
        Transform::from_translation(axis),
        Vec3::ZERO,
        Vec3::Z * setup.tip / BEATER,
    )?;
    let drum = ColliderGeometry::Cylinder {
        half_height: BLADE.z,
        radius: HUB,
    };
    let lying = Transform::new(Vec3::ZERO, Quat::from_rotation_x(0.5 * PI));
    super::pea_crop::shape(world, hub, drum, lying, stuff)?;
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

    for &tool in blades.iter().chain([&sieve, &hub]) {
        crop.tool(tool);
    }
    for i in 0..setup.pods {
        let up = 0.016 + 0.0262 * i as f64;
        let turn = Quat::from_rotation_z(SHELF_RISE);
        let aside = 0.012 * (i as f64 * 0.618_034).fract() - 0.006;
        let at = shelf().transform_point(Vec3::new(up - SHELF.x, SHELF.y + POD.y + 2e-4, aside));
        let pose = Transform::new(at, turn * Quat::from_rotation_y(0.5 * PI));
        crop.pod(pose, stuff, PEA)?;
        crop.hold(0.05 + FEED * i as f64)?;
    }
    Ok(Thresher {
        crop,
        clock: 0.0,
        sieve,
        hub,
        blades,
        plate_load: f64::NAN,
    })
}

/// Sides and roof of the housing around the drum, as centres and half extents.
fn housing() -> [(Vec3, Vec3); 3] {
    let (low, high) = (0.068, 0.880);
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
) -> Result<BodyHandle> {
    let length = 2.0 * BLADE.x;
    let foot = blade_foot();
    let hinge = axis + Vec3::new(t.cos(), t.sin(), 0.0) * foot;
    let turn = Quat::from_rotation_z(t - SLANT);
    let mass = share * 1150.0 * 8.0 * BLADE.x * BLADE.y * BLADE.z;
    let pose = Transform::new(hinge + turn * Vec3::X * BLADE.x, turn);
    let blade = rigid::body(world, pose, mass, rigid::box_inertia(mass, BLADE))?;
    slab(world, blade, Transform::IDENTITY, BLADE, stuff)?;
    let joint = rigid::joint(world, Some(hub), blade, JointType::Revolute, hinge, Vec3::Z)?;
    let motor = JointMotor {
        mode: JointTargetMode::Position,
        stiffness: spring,
        max_force: torque,
        damping: (spring * mass * length * length / 3.0).sqrt(),
        ..Default::default()
    };
    world.scene.set_joint_motor(joint, JointAxis::AngX, motor)?;
    Ok(blade)
}

/// Where the peas are: in the drum, on their way down, or anywhere else.
#[derive(Default)]
struct Tally {
    inside: usize,
    through: usize,
    lost: usize,
}

impl Thresher {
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
        let along = Vec3::Z * BLADE.z;
        let (back, front) = (hub.position - along, hub.position + along);
        canvas.cylinder(back, front, HUB, palette::VIOLET);
        for i in 0..BLADES {
            let foot = blade_foot();
            let turn = hub.rotation * Quat::from_rotation_z(i as f64 * TAU / BLADES as f64);
            let bracket = hub.position + turn * Vec3::X * 0.5 * (HUB + foot);
            let half = Vec3::new(0.5 * (foot - HUB) + 0.004, 0.005, BLADE.z);
            canvas.cuboid(Transform::new(bracket, turn), half, palette::VIOLET);
        }
        for &blade in &self.blades {
            canvas.cuboid(self.pose(blade), BLADE, palette::CORAL);
        }
    }

    fn draw_crop(&self, canvas: &mut Canvas) {
        for pod in &self.crop.pods {
            let pale = if pod.opened.is_some() { 0.45 } else { 0.0 };
            let skin = palette::mix(palette::LIME, palette::IVORY, pale);
            for (half, s) in pod.halves.iter().zip([-1.0, 1.0]) {
                draw_shell(canvas, self.pose(*half), s, skin);
            }
            for &pea in &pod.peas {
                canvas.ball(self.pose(pea).position, PEA_RADIUS, PEA_YELLOW);
            }
        }
    }

    /// Tray, the rim of the drum on its two rollers behind the crop, and the beater's post.
    fn draw_stand(&self, canvas: &mut Canvas) {
        let floor = Transform::from_translation(Vec3::Y * 0.004);
        canvas.cuboid(floor, TRAY.with_y(0.004), palette::SKY);
        for s in [-1.0, 1.0] {
            for (at, half) in tray_sides(s) {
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
        let steps = (dt / STEP).ceil() as usize;
        for _ in 0..steps {
            self.crop.step(dt / steps as f64)?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.camera = Some(between_shots(SHOTS, MOVE, self.clock));
        canvas.tile = Some(tile::ROBOT);
        self.draw_stand(canvas);
        self.draw_sieve(canvas);
        canvas.hero(|canvas| {
            self.draw_beater(canvas);
            self.draw_crop(canvas);
        });
        canvas.text(format!("shown at 1/{:.0} of real speed", self.slowdown()));
        canvas.text(format!(
            "pods open               {:3} of {}",
            self.crop.opened(),
            self.crop.pods.len()
        ));
        canvas.text(format!(
            "peas through the sieve  {:3} of {}",
            self.tally().through,
            self.crop.pea_loads.len()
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
        let tally = self.tally();
        let [shell, pea] = self.crop.overlap;
        vec![
            Check::within(
                "plate load at opening off the seam strength",
                100.0 * (self.plate_load / STRENGTH - 1.0),
                5.0,
                "%",
            ),
            Check::at_least("smallest seam load at an opening", weakest, STRENGTH, "N"),
            Check::at_most("pods opened without a push", untouched as f64, 0.0, ""),
            Check::at_most("peas lost", tally.lost as f64, 0.0, ""),
            Check::at_least(
                "peas in the drum and below it",
                (tally.inside + tally.through) as f64,
                self.crop.pea_loads.len() as f64,
                "",
            ),
            Check::at_least("pods opened", openings.len() as f64, 1.0, ""),
            Check::at_most("deepest overlap of a shell", shell * 1e3, 0.5, "mm"),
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
            scene.crop.step(STEP).unwrap();
        }
        scene
    }

    /// Prints what other starts, blade speeds, gaps and steps do to the same ten pods.
    #[test]
    #[ignore = "takes minutes"]
    fn series_of_runs() {
        const RUN: f64 = 2.0;
        let shift = TAU / BLADES as f64 / 3.0;
        let mut cases = vec![(SHOWN, STEP), (SHOWN, 0.5 * STEP)];
        for i in 1..3 {
            let phase = i as f64 * shift;
            cases.push((Setup { phase, ..SHOWN }, STEP));
        }
        for tip in [0.4 * TIP_SPEED, 2.0 * TIP_SPEED] {
            cases.push((Setup { tip, ..SHOWN }, STEP));
        }
        let wide = Setup {
            gap: 0.030,
            ..SHOWN
        };
        let apart = Setup {
            gap: 0.060,
            tip: 0.0,
            ..SHOWN
        };
        cases.extend([(wide, STEP), (apart, STEP)]);
        let trial = |(setup, step): (Setup, f64)| {
            let mut scene = thresher(setup).unwrap();
            for _ in 0..(RUN / step).round() as usize {
                scene.crop.step(step).unwrap();
            }
            let pods: Vec<_> = scene.crop.pods.iter().map(|p| p.opened.is_some()).collect();
            let loads = &scene.crop.pea_loads;
            let line = format!(
                "gap {:.0} mm, tip {:.1} m/s, start {:.2} rad, step {:.4} ms: {} open {:?}, {} peas through, largest pea load {:.0} N, {} over 35 N, overlap {:.2} and {:.2} mm",
                setup.gap * 1e3,
                setup.tip,
                setup.phase,
                step * 1e3,
                scene.crop.opened(),
                pods.iter().map(|&o| u8::from(o)).collect::<Vec<_>>(),
                scene.tally().through,
                loads.iter().copied().fold(0.0, f64::max),
                loads.iter().filter(|&&f| f > 35.0).count(),
                scene.crop.overlap[0] * 1e3,
                scene.crop.overlap[1] * 1e3
            );
            println!("{line}");
            scene.crop.opened()
        };
        let ends: Vec<_> = std::thread::scope(|s| {
            let runs: Vec<_> = cases
                .iter()
                .map(|&case| s.spawn(move || trial(case)))
                .collect();
            runs.into_iter().map(|r| r.join().unwrap()).collect()
        });
        // The narrow gap opens pods, faster blades no fewer, and without a rub none opens.
        assert!(ends[..4].iter().all(|&opened| opened >= 1), "{ends:?}");
        assert!(ends[4] <= ends[0] && ends[0] <= ends[5], "{ends:?}");
        assert_eq!(ends[6..], [0, 0]);
    }

    #[test]
    #[ignore = "diagnosis"]
    fn diagnose() {
        let cases = [
            (2e5, 0.5, 8.0, 2.0, 1.0),
            (2e5, 0.25, 4.0, 2.5, 1.0),
            (4e5, 0.5, 8.0, 2.0, 1.0),
            (2e5, 0.5, 8.0, 2.0, 2.0),
        ];
        std::thread::scope(|s| {
            for (stiffness, blade, spring, torque, coarse) in cases {
                s.spawn(move || {
                    let name = format!("[{stiffness:.0e} {blade} {spring} {torque} x{coarse}]");
                    let mut scene = thresher(Setup {
                        stiffness,
                        blade,
                        spring,
                        torque,
                        ..SHOWN
                    })
                    .unwrap();
                    let mut level = std::collections::BTreeMap::new();
                    let mut opened = 0;
                    let mut out = 0;
                    for i in 0..(2.4 / STEP / coarse) as usize {
                        if scene.crop.opened() > opened {
                            opened = scene.crop.opened();
                            let last = scene
                                .crop
                                .pods
                                .iter()
                                .filter_map(|p| p.opened.map(|o| (o.load, p)))
                                .next_back();
                            let at = last.map(|(_, p)| scene.pose(p.halves[0]).position);
                            println!("{name} {:.3} s open {opened}, {at:.2?}", scene.crop.time);
                        }
                        if i % 400 == 0 && scene.tally().through > out {
                            out = scene.tally().through;
                            println!("{name} {:.3} s through {out}", scene.crop.time);
                        }
                        scene.crop.step(STEP * coarse).unwrap();
                        report_deep(&scene, &name, &mut level);
                    }
                    let tally = scene.tally();
                    println!(
                        "{name} END open {}, through {}, lost {}, overlap {:.2} and {:.2} mm",
                        scene.crop.opened(),
                        tally.through,
                        tally.lost,
                        scene.crop.overlap[0] * 1e3,
                        scene.crop.overlap[1] * 1e3,
                    );
                });
            }
        });
    }

    /// Prints every contact of a shell whose overlap reaches a new depth.
    fn report_deep(
        scene: &Thresher,
        name: &str,
        level: &mut std::collections::BTreeMap<BodyHandle, f64>,
    ) {
        let world = &scene.crop.world;
        let label = |b: Option<BodyHandle>| {
            let Some(b) = b else { return "ground".into() };
            if b == scene.sieve {
                return "sieve".into();
            }
            if b == scene.hub {
                return "hub".into();
            }
            if let Some(i) = scene.blades.iter().position(|&x| x == b) {
                let d = scene.pose(scene.hub).rotation.inverse() * scene.pose(b).rotation;
                let rest = Quat::from_rotation_z(i as f64 * TAU / BLADES as f64 - SLANT);
                let off = rest.inverse() * d;
                return format!(
                    "blade{i}({:.0}deg)",
                    (2.0 * off.z.atan2(off.w)).to_degrees()
                );
            }
            for (k, pod) in scene.crop.pods.iter().enumerate() {
                if let Some(h) = pod.halves.iter().position(|&x| x == b) {
                    return format!("shell{k}.{h}");
                }
                if pod.peas.contains(&b) {
                    return format!("pea of {k}");
                }
            }
            "frame".into()
        };
        let pairs = world.contact_pairs();
        for (k, pod) in scene.crop.pods.iter().enumerate() {
            for (h, &half) in pod.halves.iter().enumerate() {
                let mine = || pairs.iter().filter(|p| p.bodies.contains(&Some(half)));
                let deep = mine()
                    .flat_map(|p| &p.points)
                    .map(|p| p.penetration)
                    .fold(0.0, f64::max);
                let seen = level.entry(half).or_insert(4e-4);
                if deep < *seen * 1.25 {
                    continue;
                }
                *seen = deep;
                let pose = scene.pose(half);
                let off = pose.position - CENTRE;
                let mut text = format!(
                    "{name} {:.4} s shell{k}.{h} open {} {:.2} mm, r {:.3} at {:.0} deg z {:.3}, thin axis {:.2?}\n",
                    scene.crop.time,
                    pod.opened.is_some(),
                    deep * 1e3,
                    off.x.hypot(off.y),
                    off.y.atan2(off.x).to_degrees(),
                    off.z,
                    (pose.rotation * Vec3::Y).to_array()
                );
                for pair in mine() {
                    let other = usize::from(pair.bodies[0] == Some(half));
                    for p in pair.points.iter().filter(|p| p.normal_force > 0.0) {
                        let at = pose.inverse().transform_point(p.point) * 1e3;
                        let n = pose.rotation.inverse()
                            * p.normal
                            * if other == 0 { 1.0 } else { -1.0 };
                        text += &format!(
                            "    {} at {:.1?} push {:.2?} {:.2} mm {:.0} N\n",
                            label(pair.bodies[other]),
                            at.to_array(),
                            n.to_array(),
                            p.penetration * 1e3,
                            p.normal_force
                        );
                    }
                }
                print!("{text}");
            }
        }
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
