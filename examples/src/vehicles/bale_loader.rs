use super::tractor_hst::hst_driveline;
use super::tractor_pull::tractor_spec;
use crate::harness::car::{self, Machine};
use crate::harness::outdoor::{self, Chase};
use crate::harness::prelude::*;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::ColliderDesc;
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::Gear;

pub const SPEC: Spec = Spec {
    name: "bale_loader",
    about: "A tractor clamps, lifts and stacks three 260 kg straw bales, held by friction alone.",
    look_for: "it sets the first bale on the second, backs off, then lifts both at once onto the third; the front tyres take the weight as each load leaves the ground.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 9.0, 0.5, 0.2)),
    seconds: 20.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Simulated seconds per second of video.
const PACE: f64 = 2.05;
const SUBSTEPS: usize = 14;
const G: f64 = 9.81;
const BALE: Vec3 = Vec3::new(0.4, 0.45, 0.65);
const BALE_MASS: f64 = 260.0;
const BALES: [f64; 3] = [6.1, 8.05, 10.0];
/// Boom pivot in the chassis frame and its length to the clamp pin.
const PIVOT: Vec3 = Vec3::new(1.0, 0.75, 0.0);
const BOOM: f64 = 2.7;
const BOOM_MASS: f64 = 190.0;
const CLAMP_MASS: f64 = 130.0;
const JAW_MASS: f64 = 35.0;
/// Bale centre ahead of the clamp pin when seated.
const SEAT: f64 = 0.66;
const JAW: Vec3 = Vec3::new(0.36, 0.2, 0.035);
const OPEN: f64 = 0.17;
const SQUEEZE: f64 = 9000.0;
const GRIP: f64 = 0.6;
/// Contact spring and damper of pressed straw at each corner of a bale.
const STRAW_SPRING: f64 = 3.0e5;
const STRAW_DAMPING: f64 = 3.0e4;
const LIFT: f64 = 1.06;

/// One stage of the job: clamp pin position along the row, its height, jaws shut or open.
struct Stage {
    along: f64,
    height: f64,
    shut: bool,
    seconds: f64,
}

const fn stage(along: f64, height: f64, shut: bool, seconds: f64) -> Stage {
    Stage {
        along,
        height,
        shut,
        seconds,
    }
}

const LOW: f64 = 0.46;
const JOB: [Stage; 15] = [
    stage(BALES[0] - SEAT, LOW, false, 0.3),
    stage(BALES[0] - SEAT, LOW, true, 0.9),
    stage(BALES[0] - SEAT, LOW + LIFT, true, 1.0),
    stage(BALES[1] - SEAT, LOW + LIFT, true, 0.5),
    stage(BALES[1] - SEAT, LOW + 0.92, true, 0.4),
    stage(BALES[1] - SEAT, LOW + 0.92, false, 0.6),
    stage(BALES[1] - SEAT - 1.15, LOW + 0.92, false, 0.0),
    stage(BALES[1] - SEAT - 1.15, LOW, false, 0.0),
    stage(BALES[1] - SEAT, LOW, false, 0.3),
    stage(BALES[1] - SEAT, LOW, true, 0.9),
    stage(BALES[1] - SEAT, LOW + LIFT, true, 1.0),
    stage(BALES[2] - SEAT, LOW + LIFT, true, 0.5),
    stage(BALES[2] - SEAT, LOW + 0.92, true, 0.4),
    stage(BALES[2] - SEAT, LOW + 0.92, false, 0.6),
    stage(BALES[2] - SEAT - 1.6, LOW + 0.92, false, 1e9),
];

struct Stacking {
    world: RigidWorld,
    tractor: Machine,
    boom: BodyHandle,
    boom_joint: JointHandle,
    clamp: BodyHandle,
    clamp_joint: JointHandle,
    jaws: [(BodyHandle, JointHandle); 2],
    bales: [BodyHandle; 3],
    time: f64,
    stage: usize,
    /// Time since the present stage reached its targets.
    settled: f64,
    height: f64,
    speed: f64,
    /// Bale positions in the clamp frame when the present lift began.
    seats: Vec<(usize, Vec3)>,
    slip: f64,
    /// Front axle load with one and with two bales in the air: measured, from statics, samples.
    loads: [[f64; 3]; 2],
    tilt: f64,
    chase: Chase,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    car::wheel_ground(&mut world, Vec3::new(120.0, 0.0, 120.0), 0.8, None)?;
    let mut tractor = car::build(&mut world, tractor_spec(), Vec3::X * 0.2)?;
    tractor.vehicle =
        tractor
            .vehicle
            .clone()
            .with_driveline(hst_driveline(), Gear::Forward(1), false)?;
    let chassis = tractor.pose(&world);
    let pivot = chassis.transform_point(PIVOT);
    let drop = LOW - pivot.y;
    let pin = pivot + Vec3::new((BOOM * BOOM - drop * drop).sqrt(), drop, 0.0);
    let boom = rigid::body(
        &mut world,
        Transform::new(
            (pivot + pin) * 0.5,
            Quat::from_rotation_z((drop / BOOM).asin()),
        ),
        BOOM_MASS,
        rigid::box_inertia(BOOM_MASS, Vec3::new(0.5 * BOOM, 0.08, 0.6)),
    )?;
    let boom_joint = rigid::joint(
        &mut world,
        Some(tractor.chassis),
        boom,
        JointType::Revolute,
        pivot,
        Vec3::Z,
    )?;
    let clamp = rigid::body(
        &mut world,
        Transform::from_translation(pin + Vec3::X * 0.12),
        CLAMP_MASS,
        rigid::box_inertia(CLAMP_MASS, Vec3::new(0.06, 0.4, 0.85)),
    )?;
    let clamp_joint = rigid::joint(
        &mut world,
        Some(boom),
        clamp,
        JointType::Revolute,
        pin,
        Vec3::Z,
    )?;
    let mut jaws = Vec::new();
    for side in [-1.0, 1.0] {
        let at = pin + Vec3::new(SEAT, 0.0, side * (BALE.z + OPEN + JAW.z));
        let jaw = rigid::body(
            &mut world,
            Transform::from_translation(at),
            JAW_MASS,
            rigid::box_inertia(JAW_MASS, JAW),
        )?;
        let pad = ColliderGeometry::Cuboid { half_extents: JAW };
        rigid::collider(&mut world, jaw, pad, GRIP, 0.0)?;
        let slide = rigid::joint(
            &mut world,
            Some(clamp),
            jaw,
            JointType::Prismatic,
            at,
            Vec3::Z * -side,
        )?;
        jaws.push((jaw, slide));
    }
    let mut bales = Vec::new();
    for x in BALES {
        let bale = rigid::body(
            &mut world,
            Transform::from_translation(Vec3::new(x, BALE.y, 0.0)),
            BALE_MASS,
            rigid::box_inertia(BALE_MASS, BALE),
        )?;
        let shape = ColliderGeometry::Cuboid { half_extents: BALE };
        let mut straw = ColliderDesc::new(shape);
        straw.parent = Some(bale);
        straw.friction = GRIP;
        straw.contact_material.stiffness = STRAW_SPRING;
        straw.contact_material.damping = STRAW_DAMPING;
        world.scene.insert_collider(straw)?;
        bales.push(bale);
    }
    let mut scene = Stacking {
        world,
        boom,
        boom_joint,
        clamp,
        clamp_joint,
        jaws: jaws.try_into().map_err(|_| "two jaws")?,
        bales: bales.try_into().map_err(|_| "three bales")?,
        time: 0.0,
        stage: 0,
        settled: 0.0,
        height: LOW,
        speed: 0.0,
        seats: Vec::new(),
        slip: 0.0,
        loads: [[0.0; 3]; 2],
        tilt: 0.0,
        chase: Chase::new(Vec3::new(4.2, 1.25, 0.0), 1.4),
        tractor,
    };
    for _ in 0..240 {
        scene.advance(1.0 / 240.0, true)?;
    }
    scene.time = 0.0;
    scene.stage = 0;
    scene.settled = 0.0;
    Ok(Box::new(scene))
}

impl Stacking {
    fn pin(&self) -> Vec3 {
        rigid::joint_anchors(&self.world, self.clamp_joint).map_or(Vec3::NAN, |a| a.0)
    }

    fn body(&self, body: BodyHandle) -> Transform {
        self.world
            .scene
            .body_pose(body)
            .unwrap_or(Transform::IDENTITY)
    }

    /// Bales whose weight the clamp carries during the lift stages.
    fn carried(&self) -> &'static [usize] {
        match self.stage {
            2..=3 => &[0],
            10..=11 => &[0, 1],
            _ => &[],
        }
    }

    fn position_motor(target: f64, stiffness: f64, damping: f64, max_force: f64) -> JointMotor {
        JointMotor {
            mode: JointTargetMode::Position,
            target_position: target,
            stiffness,
            damping,
            max_force,
            ..Default::default()
        }
    }

    /// Boom and clamp angles that hold the pin at the wanted height with the clamp level.
    fn drive_loader(&mut self, h: f64) -> Result<()> {
        let goal = JOB[self.stage].height;
        self.height += (goal - self.height).clamp(-0.55 * h, 0.55 * h);
        let chassis = self.tractor.pose(&self.world);
        let pivot = chassis.transform_point(PIVOT);
        let ahead = chassis.rotation * Vec3::X;
        let pitch = ahead.y.atan2(ahead.x);
        let boom = ((self.height - pivot.y) / BOOM).clamp(-0.9, 0.9).asin();
        let start = ((LOW - (PIVOT.y + 1.1)) / BOOM).asin();
        let scene = &mut self.world.scene;
        scene.set_joint_motor(
            self.boom_joint,
            JointAxis::AngX,
            Self::position_motor(boom - pitch - start, 3.0e6, 1.6e5, 6.0e4),
        )?;
        scene.set_joint_motor(
            self.clamp_joint,
            JointAxis::AngX,
            Self::position_motor(start - boom, 8.0e5, 3.0e4, 2.0e4),
        )?;
        let squeeze = if JOB[self.stage].shut {
            SQUEEZE
        } else {
            -900.0
        };
        for (_, slide) in self.jaws {
            scene.set_joint_motor(
                slide,
                JointAxis::LinX,
                JointMotor {
                    mode: JointTargetMode::Velocity,
                    target_velocity: 0.25 * squeeze.signum(),
                    damping: 6.0e4,
                    max_force: squeeze.abs(),
                    ..Default::default()
                },
            )?;
            scene.set_joint_limits(slide, JointAxis::LinX, Some([0.0, OPEN + 0.1]))?;
        }
        Ok(())
    }

    /// Pump stroke for a pin speed that eases onto the stage's position.
    fn drive_tractor(&mut self, h: f64, hold: bool) -> VehicleInput {
        let left = if hold {
            0.0
        } else {
            JOB[self.stage].along - self.pin().x
        };
        let wanted = (1.7 * left).clamp(-1.0, 1.0);
        self.speed += (wanted - self.speed).clamp(-0.9 * h, 0.9 * h);
        let still = left.abs() < 0.012 && self.speed.abs() < 0.03;
        VehicleInput {
            throttle: 1.0,
            stroke: if still { 0.0 } else { 0.21 * self.speed },
            brake: if still { 0.6 } else { 0.0 },
            ..Default::default()
        }
    }

    fn advance(&mut self, h: f64, hold: bool) -> Result<()> {
        self.drive_loader(h)?;
        let input = self.drive_tractor(h, hold);
        self.tractor.vehicle.apply(&mut self.world, input, h)?;
        let vehicle = &mut self.tractor.vehicle;
        self.world.step_with_forces(
            h,
            |_, _| false,
            |_, state, h, wrenches| vehicle.drive(state, h, wrenches),
        )?;
        self.time += h;
        if hold {
            return Ok(());
        }
        let goal = &JOB[self.stage];
        let pin = self.pin();
        let near = (pin.x - goal.along).abs() < 0.025 && (pin.y - goal.height).abs() < 0.045;
        self.settled = if near { self.settled + h } else { 0.0 };
        if self.settled > goal.seconds && near && self.stage + 1 < JOB.len() {
            self.stage += 1;
            self.settled = 0.0;
            if matches!(self.stage, 2 | 10) {
                let clamp = self.body(self.clamp);
                let seat = |&k: &usize| {
                    let at = self.body(self.bales[k]).position;
                    (k, clamp.inverse_transform_point(at))
                };
                self.seats = self.carried().iter().map(seat).collect();
            } else if self.carried().is_empty() {
                self.seats.clear();
            }
        }
        self.measure();
        Ok(())
    }

    fn measure(&mut self) {
        let clamp = self.body(self.clamp);
        for &(k, seat) in &self.seats {
            let now = clamp.inverse_transform_point(self.body(self.bales[k]).position);
            self.slip = self.slip.max(now.distance(seat));
        }
        let steady = matches!(self.stage, 2 | 10) && self.settled > 0.4;
        if steady {
            let samples = self.world.wheels.samples(&self.world.scene);
            let front: f64 = self.tractor.vehicle.wheels[..2]
                .iter()
                .filter_map(|w| samples.iter().rfind(|s| s.wheel == w.body && s.dt > 0.0))
                .map(|s| s.output.force.dot(s.output.normal))
                .sum();
            let wanted = self.static_front_load();
            let slot = &mut self.loads[usize::from(self.stage == 10)];
            slot[0] += front;
            slot[1] += wanted;
            slot[2] += 1.0;
        }
        let up = (self.tractor.pose(&self.world).rotation * Vec3::Y).y;
        self.tilt = self.tilt.max(up.clamp(-1.0, 1.0).acos());
    }

    /// Front axle load that balances the moments of every weight about the rear contact line.
    fn static_front_load(&self) -> f64 {
        let wheels = &self.tractor.vehicle.wheels;
        let axle = |k: usize| self.body(wheels[k].body).position.x;
        let rear = 0.5 * (axle(2) + axle(3));
        let front = 0.5 * (axle(0) + axle(1));
        let mut carried = vec![self.tractor.chassis, self.boom, self.clamp];
        carried.extend(wheels.iter().map(|w| w.body));
        carried.extend(&self.tractor.knuckles);
        carried.extend(self.jaws.iter().map(|j| j.0));
        carried.extend(self.carried().iter().map(|&k| self.bales[k]));
        carried
            .into_iter()
            .map(|b| {
                let mass = self
                    .world
                    .scene
                    .body_mass_properties(b)
                    .map_or(f64::NAN, |m| m.mass);
                mass * G * (self.body(b).position.x - rear) / (front - rear)
            })
            .sum()
    }

    fn draw_tractor(&self, canvas: &mut Canvas) {
        let pose = self.tractor.pose(&self.world);
        let paint = Color32::from_rgb(196, 74, 42);
        let dark = palette::mix(paint, palette::GRAPHITE, 0.75);
        let hood = [
            [0.15, -0.35],
            [2.2, -0.35],
            [2.28, 0.1],
            [2.15, 0.5],
            [0.15, 0.62],
        ];
        outdoor::prism(canvas, pose, &hood, 0.4, paint);
        let grille = [[2.2, -0.28], [2.3, -0.28], [2.32, 0.1], [2.2, 0.4]];
        outdoor::prism(canvas, pose, &grille, 0.33, palette::GRAPHITE);
        let frame = [[-1.55, -0.45], [2.0, -0.45], [2.0, -0.2], [-1.55, -0.1]];
        outdoor::prism(canvas, pose, &frame, 0.3, dark);
        let cab = [
            [-1.3, 0.05],
            [0.2, 0.05],
            [0.28, 0.75],
            [0.05, 1.6],
            [-1.15, 1.6],
            [-1.4, 0.7],
        ];
        outdoor::prism(canvas, pose, &cab, 0.62, outdoor::GLASS);
        let roof = [[-1.3, 1.58], [0.18, 1.58], [0.1, 1.74], [-1.2, 1.74]];
        outdoor::prism(canvas, pose, &roof, 0.7, paint);
        for z in [-0.63, 0.63] {
            for [a, b] in [
                [[0.24, 0.05], [0.29, 0.75]],
                [[0.29, 0.75], [0.06, 1.6]],
                [[-1.32, 0.05], [-1.4, 0.7]],
                [[-1.4, 0.7], [-1.17, 1.6]],
                [[-0.6, 0.05], [-0.6, 1.6]],
            ] {
                canvas.capsule(
                    pose.transform_point(Vec3::new(a[0], a[1], z)),
                    pose.transform_point(Vec3::new(b[0], b[1], z)),
                    0.035,
                    dark,
                );
            }
            let arch = [
                [-2.05, 0.28],
                [-1.75, 0.55],
                [-1.2, 0.62],
                [-0.65, 0.5],
                [-0.4, 0.28],
                [-0.7, 0.42],
                [-1.2, 0.53],
                [-1.7, 0.46],
            ];
            for pair in arch[..5].windows(2) {
                let [a, b] = [pair[0], pair[1]];
                let mid = Vec3::new(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 1.55 * z);
                let turn = Quat::from_rotation_z((b[1] - a[1]).atan2(b[0] - a[0]));
                let length = (b[0] - a[0]).hypot(b[1] - a[1]);
                let at = pose.compose(&Transform::new(mid, turn));
                canvas.cuboid(at, Vec3::new(0.52 * length, 0.02, 0.29), paint);
            }
        }
        canvas.capsule(
            pose.transform_point(Vec3::new(1.2, 0.5, 0.28)),
            pose.transform_point(Vec3::new(1.2, 1.35, 0.28)),
            0.04,
            palette::GRAPHITE,
        );
        let spec = &self.tractor.spec;
        for wheel in &self.tractor.vehicle.wheels {
            let at = self.body(wheel.body);
            outdoor::wheel(canvas, at, spec.radius, spec.width, outdoor::STRAW);
            outdoor::lugs(canvas, at, spec.radius, spec.width, 18);
        }
    }

    fn draw_loader(&self, canvas: &mut Canvas) {
        let steel = Color32::from_rgb(74, 78, 86);
        let chassis = self.tractor.pose(&self.world);
        let boom = self.body(self.boom);
        for z in [-0.62, 0.62] {
            let arm = [
                [-0.5 * BOOM, -0.06],
                [0.1, 0.12],
                [0.5 * BOOM, -0.07],
                [0.5 * BOOM, 0.07],
                [0.15, 0.3],
                [-0.5 * BOOM, 0.09],
            ];
            for half in [[0, 1, 4, 5], [1, 2, 3, 4]] {
                let part = half.map(|k: usize| arm[k]);
                let at = boom.compose(&Transform::from_translation(Vec3::Z * z));
                outdoor::prism(canvas, at, &part, 0.05, steel);
            }
            let post = [[0.85, -0.4], [1.15, -0.4], [1.1, 0.85], [0.9, 0.85]];
            let at = chassis.compose(&Transform::from_translation(Vec3::Z * z));
            outdoor::prism(canvas, at, &post, 0.05, steel);
            let foot = at.transform_point(Vec3::new(1.1, -0.2, 0.0));
            let head = boom.transform_point(Vec3::new(0.12, 0.12, z));
            let middle = foot + (head - foot).normalize() * 0.85;
            canvas.cylinder(foot, middle, 0.055, palette::GRAPHITE);
            canvas.cylinder(middle, head, 0.03, palette::IVORY);
        }
        let clamp = self.body(self.clamp);
        for y in [-0.34, 0.0, 0.34] {
            let bar = Vec3::new(0.035, 0.045, 0.92);
            outdoor::block(canvas, clamp, Vec3::new(0.02, y, 0.0), bar, steel);
        }
        for z in [-0.6, 0.0, 0.6] {
            let bar = Vec3::new(0.03, 0.38, 0.04);
            outdoor::block(canvas, clamp, Vec3::new(0.0, 0.0, z), bar, steel);
        }
        for (k, side) in [-1.0, 1.0].into_iter().enumerate() {
            let jaw = self.body(self.jaws[k].0);
            outdoor::block(canvas, jaw, Vec3::ZERO, JAW, palette::AMBER);
            let arm = Vec3::new(-0.42, 0.0, side * 0.06);
            outdoor::block(canvas, jaw, arm, Vec3::new(0.24, 0.05, 0.03), steel);
        }
    }

    fn draw_bale(&self, canvas: &mut Canvas, k: usize) {
        let pose = self.body(self.bales[k]);
        let shade = palette::mix(outdoor::STRAW, outdoor::EARTH, 0.1 * k as f64);
        let flakes = 9;
        for i in 0..flakes {
            let width = BALE.z / flakes as f64;
            let z = -BALE.z + (2 * i + 1) as f64 * width;
            let tone = palette::mix(shade, palette::IVORY, if i % 2 == 0 { 0.0 } else { 0.12 });
            let half = BALE.with_z(width) - Vec3::new(1.0, 1.0, 0.0) * 0.004 * (i % 2) as f64;
            outdoor::block(canvas, pose, Vec3::Z * z, half, tone);
        }
        for x in [-0.2, 0.2] {
            let twine = Vec3::new(0.008, BALE.y + 0.004, BALE.z + 0.004);
            outdoor::block(canvas, pose, Vec3::X * x, twine, palette::GRAPHITE);
        }
    }

    /// Farthest bale centre from its place in the finished stack.
    fn stack_error(&self) -> f64 {
        [(2, 0.0), (1, 1.0), (0, 2.0)]
            .into_iter()
            .map(|(k, level)| {
                let want = Vec3::new(BALES[2], BALE.y * (1.0 + 2.0 * level), 0.0);
                self.body(self.bales[k]).position.distance(want)
            })
            .fold(0.0, f64::max)
    }

    fn load_error(&self, k: usize) -> f64 {
        let [measured, wanted, count] = self.loads[k];
        if count < 1.0 {
            return f64::NAN;
        }
        100.0 * (measured / wanted - 1.0).abs()
    }
}

impl Scene for Stacking {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..SUBSTEPS {
            self.advance(PACE * dt / SUBSTEPS as f64, false)?;
        }
        let x = 0.5 * (self.tractor.pose(&self.world).position.x + BALES[1]);
        self.chase.follow(Vec3::new(x, 1.25, 0.0), dt);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        outdoor::ground(
            canvas,
            Vec3::new(self.chase.at.x, 0.0, 0.0),
            90.0,
            palette::mix(outdoor::GRASS, outdoor::STRAW, 0.45),
        );
        self.draw_tractor(canvas);
        self.draw_loader(canvas);
        for k in 0..3 {
            self.draw_bale(canvas, k);
        }
        let samples = self.world.wheels.samples(&self.world.scene);
        let axle = |range: std::ops::Range<usize>| -> f64 {
            self.tractor.vehicle.wheels[range]
                .iter()
                .filter_map(|w| samples.iter().rfind(|s| s.wheel == w.body && s.dt > 0.0))
                .map(|s| s.output.force.dot(s.output.normal))
                .sum()
        };
        canvas.text(format!(
            "bales in the clamp  {}     clamp force {:4.1} kN a side",
            self.carried().len(),
            if JOB[self.stage].shut {
                SQUEEZE / 1e3
            } else {
                0.0
            }
        ));
        canvas.text(format!(
            "front axle load   {:5.1} kN   rear axle load {:5.1} kN",
            axle(0..2) / 1e3,
            axle(2..4) / 1e3
        ));
        for (k, name) in ["one bale up ", "two bales up"].into_iter().enumerate() {
            let [measured, wanted, count] = self.loads[k];
            if count > 0.0 {
                canvas.text(format!(
                    "{name}      {:5.1} kN on the front axle   moment balance {:5.1} kN",
                    measured / count / 1e3,
                    wanted / count / 1e3
                ));
            }
        }
        let View::Fixed(view) = SPEC.view else { return };
        outdoor::frame(
            canvas,
            crate::render::draw::Camera {
                target: self.chase.at,
                yaw: view.yaw - 0.012 * self.time,
                ..view
            },
        );
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let twist = self
            .bales
            .iter()
            .map(|b| (self.body(*b).rotation * Vec3::Y).y.clamp(-1.0, 1.0).acos())
            .fold(0.0, f64::max);
        let speed = self
            .bales
            .iter()
            .map(|b| {
                self.world
                    .scene
                    .body_velocity(*b)
                    .map_or(f64::NAN, |v| v.linear.length())
            })
            .fold(0.0, f64::max);
        vec![
            Check::at_most(
                "front axle load off the moment balance, one bale",
                self.load_error(0),
                2.0,
                "%",
            ),
            Check::at_most(
                "front axle load off the moment balance, two bales",
                self.load_error(1),
                2.0,
                "%",
            ),
            Check::at_most("bale slip in the clamp", self.slip * 1e3, 15.0, "mm"),
            Check::at_most(
                "bale centres off a straight stack of three",
                self.stack_error() * 1e3,
                80.0,
                "mm",
            ),
            Check::at_most("bale tilt in the stack", twist.to_degrees(), 1.0, "deg"),
            Check::at_most("stack speed at the end", speed * 1e3, 5.0, "mm/s"),
            Check::at_most("tractor tilt", self.tilt.to_degrees(), 3.0, "deg"),
        ]
    }
}
