use crate::harness::outdoor;
use crate::harness::prelude::*;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::{Heightfield, JointTargetMode};
use molla_solvers::wheel_forces::WheelDesc;
use molla_vehicle::BrushTire;
use std::f64::consts::TAU;
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "suspension_course",
    about: "A sprung car crosses speed bumps, a washboard and one-sided bumps, then flies off a ramp at 11 m/s.",
    look_for: "the wheels dance under a nearly level body on the washboard, as a quarter-car model predicts; one-sided bumps twist the axles, and all four wheels leave the ground at the jump.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 9.0, 0.75, 0.24)),
    seconds: 15.5,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const SPEED: f64 = 8.0;
const SUBSTEPS: usize = 16;
const RADIUS: f64 = 0.4;
const WIDTH: f64 = 0.28;
const WHEELBASE: f64 = 2.6;
const TRACK: f64 = 1.7;
const CHASSIS_MASS: f64 = 1200.0;
const CHASSIS_HALF: Vec3 = Vec3::new(1.7, 0.35, 0.8);
const WHEEL_MASS: f64 = 24.0;
const STRUT_MASS: f64 = 10.0;
const KNUCKLE_MASS: f64 = 4.0;
/// Undamped bounce frequency of the body on its springs alone.
const RIDE_HZ: f64 = 1.5;
const RIDE_DAMPING: f64 = 0.28;
const TYRE_STIFFNESS: f64 = 2.4e5;
const TYRE_DAMPING: f64 = 300.0;
/// Chassis centre above the hubs at ride height.
const HUB_DROP: f64 = 0.28;
const TRAVEL: [f64; 2] = [-0.17, 0.15];
/// Downward speed the body starts with.
const PUSH: f64 = 0.45;

const COURSE: f64 = 150.0;
const START: f64 = -66.0;
const CELL: f64 = 0.08;
const LANE: f64 = 9.0;
const BUMPS: [f64; 2] = [-45.0, -40.0];
const BUMP: (f64, f64) = (0.09, 1.0);
const WASHBOARD: f64 = -31.0;
/// One washboard wave per wheelbase, so all wheels ride it in phase.
const WAVE: f64 = WHEELBASE;
const WAVES: f64 = 11.0;
const RIPPLE: f64 = 0.03;
const TWIST: f64 = 5.0;
const TWISTS: usize = 6;
const TWIST_HEIGHT: f64 = 0.16;
const JUMP: f64 = 37.0;
/// Speed over the ramp, and where the car starts to build it.
const DASH: f64 = 11.0;
const DASH_FROM: f64 = 25.5;
/// Lengths of the take-off and landing ramps and the height between them.
const KICKER: f64 = 8.0;
const LANDING: f64 = 9.0;
const CREST: f64 = 0.8;
/// Stretch of the course (x, m) over which the camera turns from the front view to the side of the jump.
const SWING: [f64; 2] = [-2.0, 35.0];
/// Camera yaw beside the jump (rad).
const SIDE_YAW: f64 = 0.25;

/// Paint of the raised ground in each part of the course: speed bumps, washboard, one-sided
/// bumps and the jump.
fn section(x: f64) -> Color32 {
    if x < WASHBOARD - 1.0 {
        palette::CORAL
    } else if x < TWIST - 1.0 {
        palette::VIOLET
    } else if x < JUMP - 1.0 {
        palette::TEAL
    } else {
        palette::SKY
    }
}

fn hump(s: f64) -> f64 {
    if (0.0..1.0).contains(&s) {
        0.5 - 0.5 * (TAU * s).cos()
    } else {
        0.0
    }
}

fn terrain(x: f64, z: f64) -> f64 {
    let mut h = 0.0;
    for b in BUMPS {
        h += BUMP.0 * hump((x - b) / BUMP.1);
    }
    let s = (x - WASHBOARD) / WAVE;
    if (0.0..WAVES).contains(&s) {
        h += RIPPLE * (1.0 - (TAU * s).cos());
    }
    for k in 0..TWISTS {
        let side = if k % 2 == 0 { 1.0 } else { -1.0 };
        let across = ((z * side - 0.15) / 0.4).clamp(0.0, 1.0);
        h += TWIST_HEIGHT * hump((x - TWIST - k as f64 * 3.4) / 2.0) * across;
    }
    let j = x - JUMP;
    h + if (0.0..KICKER).contains(&j) {
        CREST * (j / KICKER).powi(2)
    } else if (KICKER..KICKER + LANDING).contains(&j) {
        CREST * (1.0 - (j - KICKER) / LANDING)
    } else {
        0.0
    }
}

/// Linear two-mass model of a quarter of the car on its strut and tyre.
struct QuarterCar {
    sprung: f64,
    unsprung: f64,
    spring: f64,
    damper: f64,
}

type Complex = [f64; 2];

fn mul(a: Complex, b: Complex) -> Complex {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn add(a: Complex, b: Complex) -> Complex {
    [a[0] + b[0], a[1] + b[1]]
}

fn div(a: Complex, b: Complex) -> Complex {
    let n = b[0] * b[0] + b[1] * b[1];
    let c = mul(a, [b[0], -b[1]]);
    [c[0] / n, c[1] / n]
}

impl QuarterCar {
    fn new() -> Self {
        let sprung = CHASSIS_MASS / 4.0;
        let spring = sprung * (TAU * RIDE_HZ).powi(2);
        Self {
            sprung,
            unsprung: WHEEL_MASS + STRUT_MASS,
            spring,
            damper: 2.0 * RIDE_DAMPING * (spring * sprung).sqrt(),
        }
    }

    /// Dynamic stiffnesses at the complex rate `s`: body, strut and wheel with tyre.
    fn stiffness(&self, s: Complex) -> [Complex; 3] {
        let s2 = mul(s, s);
        let strut = [self.spring + self.damper * s[0], self.damper * s[1]];
        let tyre = [TYRE_STIFFNESS + TYRE_DAMPING * s[0], TYRE_DAMPING * s[1]];
        let body = add([self.sprung * s2[0], self.sprung * s2[1]], strut);
        let wheel = add([self.unsprung * s2[0], self.unsprung * s2[1]], strut);
        [body, strut, add(wheel, tyre)]
    }

    fn characteristic(&self, s: Complex) -> Complex {
        let [body, strut, wheel] = self.stiffness(s);
        let c = mul(strut, strut);
        add(mul(body, wheel), [-c[0], -c[1]])
    }

    /// Damped bounce frequency from the characteristic root nearest the body mode (Hz).
    fn ride_frequency(&self) -> f64 {
        let w = TAU * RIDE_HZ;
        let mut s = [-RIDE_DAMPING * w, w];
        for _ in 0..50 {
            let f = self.characteristic(s);
            let d = 1e-6;
            let g = self.characteristic([s[0] + d, s[1]]);
            let slope = [(g[0] - f[0]) / d, (g[1] - f[1]) / d];
            let step = div(f, slope);
            s = [s[0] - step[0], s[1] - step[1]];
        }
        s[1] / TAU
    }

    /// Body motion and strut travel per unit of road amplitude at `hz`.
    fn gains(&self, hz: f64) -> (f64, f64) {
        let s = [0.0, TAU * hz];
        let [body, strut, _] = self.stiffness(s);
        let tyre = [TYRE_STIFFNESS, TYRE_DAMPING * s[1]];
        let denominator = self.characteristic(s);
        let zs = div(mul(tyre, strut), denominator);
        let zu = div(mul(tyre, body), denominator);
        (zs[0].hypot(zs[1]), (zs[0] - zu[0]).hypot(zs[1] - zu[1]))
    }
}

struct Wheel {
    body: BodyHandle,
    spin: JointHandle,
    carrier: BodyHandle,
    strut: BodyHandle,
    steer: Option<JointHandle>,
    /// Hub position in the chassis frame at ride height.
    mount: Vec3,
}

/// Fourier sums of one signal over the washboard phase.
#[derive(Default)]
struct Harmonic {
    sums: [f64; 2],
    count: usize,
}

impl Harmonic {
    fn add(&mut self, phase: f64, value: f64) {
        self.sums[0] += value * phase.cos();
        self.sums[1] += value * phase.sin();
        self.count += 1;
    }

    fn amplitude(&self) -> f64 {
        2.0 * self.sums[0].hypot(self.sums[1]) / self.count.max(1) as f64
    }
}

struct Course {
    world: RigidWorld,
    field: Heightfield,
    chassis: BodyHandle,
    wheels: Vec<Wheel>,
    time: f64,
    ride_height: f64,
    heave: f64,
    /// Times the body crossed its ride height during the opening bounce.
    crossings: Vec<f64>,
    body_wave: Harmonic,
    travel_wave: Harmonic,
    wave_speed: (f64, usize),
    travel: [f64; 2],
    lowest_up: f64,
    airborne: f64,
    widest_twist: f64,
    drift: f64,
}

fn tyre_load() -> f64 {
    (CHASSIS_MASS + 4.0 * (WHEEL_MASS + STRUT_MASS)) * 9.81 / 4.0
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let (nx, nz) = ((COURSE / CELL) as usize + 1, 37);
    let mut heights = Vec::with_capacity(nx * nz);
    for j in 0..nz {
        for i in 0..nx {
            let x = COURSE * (i as f64 / (nx - 1) as f64 - 0.5);
            let z = LANE * (j as f64 / (nz - 1) as f64 - 0.5);
            heights.push(terrain(x, z));
        }
    }
    let field = Heightfield::from_scaled(nz, nx, heights, Vec3::new(COURSE, 1.0, LANE))?;
    let mut ground =
        molla_sim::runtime::ColliderDesc::new(ColliderGeometry::Heightfield(field.clone()));
    ground.friction = 1.0;
    let ground = world.scene.insert_collider(ground)?;
    world.wheels.register_ground(&world.scene, ground, None)?;

    let quarter = QuarterCar::new();
    let hub_height = RADIUS - tyre_load() / TYRE_STIFFNESS;
    let ride_height = hub_height + HUB_DROP;
    let at = Vec3::new(START, ride_height, 0.0);
    let chassis = rigid::body(
        &mut world,
        Transform::from_translation(at),
        CHASSIS_MASS,
        rigid::box_inertia(CHASSIS_MASS, CHASSIS_HALF),
    )?;
    let mut wheels = Vec::new();
    for (front, side) in [(true, -1.0), (true, 1.0), (false, -1.0), (false, 1.0)] {
        let along = if front { 0.5 } else { -0.5 } * WHEELBASE;
        let mount = Vec3::new(along, -HUB_DROP, side * 0.5 * TRACK);
        let hub = at + mount;
        let pose = Transform::from_translation(hub);
        let unsprung = if front { KNUCKLE_MASS } else { 0.0 };
        let strut = rigid::body(&mut world, pose, STRUT_MASS - unsprung, Vec3::splat(0.12))?;
        let slide = rigid::joint(
            &mut world,
            Some(chassis),
            strut,
            JointType::Prismatic,
            hub,
            Vec3::Y,
        )?;
        world.scene.set_joint_motor(
            slide,
            JointAxis::LinX,
            JointMotor {
                mode: JointTargetMode::Position,
                target_position: -quarter.sprung * 9.81 / quarter.spring,
                stiffness: quarter.spring,
                damping: quarter.damper,
                ..Default::default()
            },
        )?;
        world
            .scene
            .set_joint_limits(slide, JointAxis::LinX, Some(TRAVEL))?;
        let (carrier, steer) = if front {
            let knuckle = rigid::body(&mut world, pose, KNUCKLE_MASS, Vec3::splat(0.06))?;
            let joint = rigid::joint(
                &mut world,
                Some(strut),
                knuckle,
                JointType::Revolute,
                hub,
                Vec3::Y,
            )?;
            (knuckle, Some(joint))
        } else {
            (strut, None)
        };
        let spin_inertia = WHEEL_MASS * RADIUS * RADIUS * Vec3::new(0.4, 0.4, 0.7);
        let body = rigid::body(&mut world, pose, WHEEL_MASS, spin_inertia)?;
        let spin = rigid::joint(
            &mut world,
            Some(carrier),
            body,
            JointType::Revolute,
            hub,
            -Vec3::Z,
        )?;
        world.wheels.insert(
            &world.scene,
            WheelDesc {
                body,
                spin_joint: spin,
                heading_body: carrier,
                local_heading: Vec3::X,
                local_hub: Vec3::ZERO,
                spin_sign: 1.0,
                radius: RADIUS,
                normal_stiffness: TYRE_STIFFNESS,
                normal_damping: TYRE_DAMPING,
                tire: Arc::new(BrushTire::from_slip_stiffness(
                    RADIUS,
                    tyre_load(),
                    0.2 * RADIUS,
                    12.0,
                    10.0,
                    1.0,
                )),
            },
        )?;
        wheels.push(Wheel {
            body,
            spin,
            carrier,
            strut,
            steer,
            mount,
        });
    }
    let roll = Vec3::X * SPEED;
    for w in &wheels {
        for (b, spin) in [(w.strut, 0.0), (w.carrier, 0.0), (w.body, SPEED / RADIUS)] {
            world
                .scene
                .set_body_velocity(b, SpatialVector::new(roll, -Vec3::Z * spin))?;
        }
    }
    let pushed = SpatialVector::new(roll - Vec3::Y * PUSH, Vec3::ZERO);
    world.scene.set_body_velocity(chassis, pushed)?;
    Ok(Box::new(Course {
        world,
        field,
        chassis,
        wheels,
        time: 0.0,
        ride_height,
        heave: 0.0,
        crossings: Vec::new(),
        body_wave: Harmonic::default(),
        travel_wave: Harmonic::default(),
        wave_speed: (0.0, 0),
        travel: [0.0; 2],
        lowest_up: 1.0,
        airborne: 0.0,
        widest_twist: 0.0,
        drift: 0.0,
    }))
}

impl Course {
    /// How far the camera has turned from the front-side view to the side view of the jump,
    /// from 0 to 1 over the one-sided bumps.
    fn side_on(&self) -> f64 {
        let at = self.pose(self.chassis).position;
        let s = ((at.x - SWING[0]) / (SWING[1] - SWING[0])).clamp(0.0, 1.0);
        s * s * (3.0 - 2.0 * s)
    }

    /// Point the camera follows: ahead of the car with a third of its heave, moving over to
    /// three tenths of the way from the car to the middle of the jump.
    fn aim(&self) -> Vec3 {
        let at = self.pose(self.chassis).position;
        let ahead = Vec3::new(at.x + 2.5, 0.55 + 0.35 * at.y, 0.0);
        let middle = JUMP + 0.5 * (KICKER + LANDING);
        let jump = Vec3::new(at.x + 0.3 * (middle - at.x), 0.9, 0.0);
        ahead.lerp(jump, self.side_on())
    }

    fn pose(&self, b: BodyHandle) -> Transform {
        self.world.scene.body_pose(b).unwrap_or(Transform::IDENTITY)
    }

    /// Strut compression of each wheel from ride height (m), positive when compressed.
    fn compression(&self) -> [f64; 4] {
        let chassis = self.pose(self.chassis);
        std::array::from_fn(|i| {
            let w = &self.wheels[i];
            chassis
                .inverse_transform_point(self.pose(w.body).position)
                .y
                - w.mount.y
        })
    }

    fn drive(&mut self) -> Result<()> {
        let pose = self.pose(self.chassis);
        let v = self.world.scene.body_velocity(self.chassis)?;
        let heading = pose.rotation * Vec3::X;
        let left = -pose.position.z;
        let yaw = (-heading.z).atan2(heading.x);
        let speed = if pose.position.x < DASH_FROM {
            SPEED
        } else {
            DASH
        };
        let steer = (-0.12 * left - 0.9 * yaw - 0.12 * v.angular.y).clamp(-0.4, 0.4);
        for w in &self.wheels {
            if let Some(joint) = w.steer {
                self.world.scene.set_joint_motor(
                    joint,
                    JointAxis::AngX,
                    JointMotor {
                        mode: JointTargetMode::Position,
                        target_position: steer,
                        stiffness: 9000.0,
                        damping: 300.0,
                        ..Default::default()
                    },
                )?;
            }
            self.world.scene.set_joint_motor(
                w.spin,
                JointAxis::AngX,
                JointMotor {
                    mode: JointTargetMode::Velocity,
                    target_velocity: speed / RADIUS,
                    damping: 160.0,
                    max_force: 500.0,
                    ..Default::default()
                },
            )?;
        }
        Ok(())
    }

    fn measure(&mut self, h: f64) {
        let pose = self.pose(self.chassis);
        let x = pose.position.x;
        let squeeze = self.compression();
        let heave = pose.position.y - self.ride_height;
        if x + 0.5 * WHEELBASE < BUMPS[0] - 0.5 {
            if (self.heave < 0.0) != (heave < 0.0) && self.time > 0.05 {
                let s = self.heave / (self.heave - heave);
                self.crossings.push(self.time - h * (1.0 - s));
            }
            self.heave = heave;
        }
        let phase = (x - 0.5 * WHEELBASE - WASHBOARD) / WAVE;
        if (4.0..WAVES - 2.0).contains(&phase) {
            let mean = squeeze.iter().sum::<f64>() / 4.0;
            self.body_wave.add(TAU * phase, heave - RIPPLE);
            self.travel_wave.add(TAU * phase, mean);
            let v = self
                .world
                .scene
                .body_velocity(self.chassis)
                .map_or(f64::NAN, |v| v.linear.x);
            self.wave_speed.0 += v;
            self.wave_speed.1 += 1;
        }
        for s in squeeze {
            self.travel = [self.travel[0].min(s), self.travel[1].max(s)];
        }
        let twist = 0.5 * ((squeeze[0] - squeeze[1]) - (squeeze[2] - squeeze[3])).abs();
        self.widest_twist = self.widest_twist.max(twist);
        let touching = self
            .world
            .wheels
            .samples(&self.world.scene)
            .iter()
            .filter(|s| s.dt > 0.0 && s.output.in_contact)
            .count();
        if touching == 0 {
            self.airborne += h;
        }
        self.lowest_up = self.lowest_up.min((pose.rotation * Vec3::Y).y);
        self.drift = self.drift.max(pose.position.z.abs());
    }

    fn wave_hz(&self) -> f64 {
        self.wave_speed.0 / self.wave_speed.1.max(1) as f64 / WAVE
    }

    /// Bounce frequency from the zero crossings half a period apart.
    fn bounce_hz(&self) -> f64 {
        match self.crossings.as_slice() {
            [first, second, ..] => 0.5 / (second - first),
            _ => f64::NAN,
        }
    }

    fn draw_track(&self, canvas: &mut Canvas) {
        let at = self.aim();
        let field = &self.field;
        let first = |x: f64| ((x + 0.5 * COURSE) / CELL).clamp(0.0, (field.nx - 1) as f64) as u32;
        for i in first(at.x - 26.0)..first(at.x + 26.0) {
            for j in 0..field.nz - 1 {
                let Some(cells) = field.cell_triangles(i, j) else {
                    continue;
                };
                for t in cells {
                    let top = t.iter().map(|p| p.y).fold(0.0, f64::max);
                    let colour = if top > 2e-3 {
                        section((t[0].x + t[1].x + t[2].x) / 3.0)
                    } else {
                        outdoor::TILE
                    };
                    outdoor::slab(canvas, t, colour);
                }
            }
        }
        let edge = |x: f64, z: f64| Vec3::new(x, terrain(x, z), z);
        outdoor::tiled(canvas, |canvas| {
            for i in first(at.x - 26.0)..first(at.x + 26.0) {
                let x = -0.5 * COURSE + f64::from(i) * CELL;
                for z in [-0.5 * LANE, 0.5 * LANE] {
                    let (p, q) = (edge(x, z), edge(x + CELL, z));
                    if p.y.max(q.y) > 1e-4 {
                        let bank = [p, q, q.with_y(0.0), p.with_y(0.0)];
                        canvas.quad(bank, Vec3::new(x, 0.0, 0.0), section(x));
                    }
                }
            }
        });
        for k in 0..40 {
            let x = -0.5 * COURSE + 4.0 * k as f64;
            if (x - at.x).abs() > 30.0 {
                continue;
            }
            let colour = if k % 2 == 0 {
                palette::LIME
            } else {
                palette::ROSE
            };
            let foot = Vec3::new(x, 0.0, -0.5 * LANE - 0.4);
            canvas.cylinder(foot, foot + Vec3::Y * 0.8, 0.06, colour);
        }
    }

    fn draw_car(&self, canvas: &mut Canvas) {
        let pose = self.pose(self.chassis);
        let paint = Color32::from_rgb(232, 146, 44);
        let dark = palette::GRAPHITE;
        let tub = [
            [-1.75, -0.12],
            [1.7, -0.12],
            [1.95, 0.08],
            [1.9, 0.26],
            [0.75, 0.42],
            [-1.75, 0.42],
        ];
        outdoor::prism(canvas, pose, &tub, 0.62, paint);
        outdoor::block(
            canvas,
            pose,
            Vec3::new(-0.1, -0.16, 0.0),
            Vec3::new(1.65, 0.05, 0.66),
            dark,
        );
        for side in [-1.0, 1.0] {
            let at = |x: f64, y: f64| pose.transform_point(Vec3::new(x, y, side * 0.6));
            for (a, b) in [
                ([0.75, 0.42], [0.25, 1.12]),
                ([0.25, 1.12], [-0.85, 1.12]),
                ([-0.85, 1.12], [-1.7, 0.42]),
                ([-0.85, 1.12], [-0.8, 0.42]),
            ] {
                canvas.capsule(at(a[0], a[1]), at(b[0], b[1]), 0.035, dark);
            }
            let lamp = pose.transform_point(Vec3::new(1.9, 0.17, side * 0.42));
            canvas.ball(lamp, 0.07, palette::IVORY);
        }
        for x in [0.25, -0.85] {
            let at = |z: f64| pose.transform_point(Vec3::new(x, 1.12, z));
            canvas.capsule(at(-0.6), at(0.6), 0.035, dark);
        }
        for x in [0.05, -0.75] {
            outdoor::block(
                canvas,
                pose,
                Vec3::new(x - 0.2, 0.6, 0.0),
                Vec3::new(0.06, 0.3, 0.45),
                dark,
            );
        }
        let spare = pose.compose(&Transform::from_translation(Vec3::new(-1.35, 0.62, 0.0)));
        let lying = Transform::new(
            spare.position,
            spare.rotation * Quat::from_rotation_x(0.25 * TAU),
        );
        outdoor::wheel(canvas, lying, 0.8 * RADIUS, 0.22, palette::STEEL);
        for (w, squeeze) in self.wheels.iter().zip(self.compression()) {
            let hub = self.pose(w.body);
            outdoor::wheel(canvas, hub, RADIUS, WIDTH, palette::STEEL);
            outdoor::lugs(canvas, hub, RADIUS, WIDTH, 18);
            self.draw_strut(canvas, pose, w, squeeze);
        }
    }

    /// Damper, coil and lower arm of one wheel; the coil reddens in compression.
    fn draw_strut(&self, canvas: &mut Canvas, chassis: Transform, w: &Wheel, squeeze: f64) {
        let inward = -w.mount.z.signum();
        let hub = self.pose(w.strut).position;
        let foot = hub + chassis.rotation * Vec3::new(0.0, 0.04, inward * 0.2);
        let head = chassis.transform_point(Vec3::new(w.mount.x, 0.38, w.mount.z + inward * 0.3));
        canvas.cylinder(foot, head, 0.03, palette::STEEL);
        let colour = palette::mix(
            palette::SKY,
            palette::CORAL,
            0.5 + squeeze / (TRAVEL[1] - TRAVEL[0]),
        );
        let axis = head - foot;
        let u = axis.cross(Vec3::X).normalize_or(Vec3::Z);
        let v = axis.cross(u).normalize_or(Vec3::X);
        let coil: Vec<Vec3> = (0..=72)
            .map(|k| {
                let s = k as f64 / 72.0;
                let a = TAU * 6.0 * s;
                foot + axis * (0.12 + 0.8 * s) + (u * a.cos() + v * a.sin()) * 0.08
            })
            .collect();
        for pair in coil.windows(2) {
            canvas.cylinder(pair[0], pair[1], 0.016, colour);
        }
        for x in [-0.25, 0.25] {
            let inner =
                chassis.transform_point(Vec3::new(w.mount.x + x, -0.1, w.mount.z + inward * 0.5));
            canvas.capsule(hub, inner, 0.028, palette::GRAPHITE);
        }
    }
}

impl Scene for Course {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.drive()?;
            self.world.step(h)?;
            self.time += h;
            self.measure(h);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        self.draw_track(canvas);
        canvas.hero(|canvas| self.draw_car(canvas));
        let squeeze = self.compression().map(|s| s * 1e3);
        canvas.text(format!(
            "springs pressed in (mm)   front {:+4.0} {:+4.0}   rear {:+4.0} {:+4.0}",
            squeeze[0], squeeze[1], squeeze[2], squeeze[3]
        ));
        let quarter = QuarterCar::new();
        let bounce = self.bounce_hz();
        let washboard = |[body, body_theory, wheels, wheels_theory]: [f64; 4]| {
            format!(
                "washboard: body {body:4.1} mm (theory {body_theory:4.1}), wheels {wheels:4.1} mm (theory {wheels_theory:4.1})"
            )
        };
        canvas.reserve(["", &washboard([0.0; 4])]);
        canvas.text(if self.airborne > 0.0 {
            format!("in the air    {:4.2} s", self.airborne)
        } else if self.wave_speed.1 > 0 {
            let (body, travel) = quarter.gains(self.wave_hz());
            let [moved, rode] = [&self.body_wave, &self.travel_wave].map(|w| w.amplitude());
            washboard([moved, body * RIPPLE, rode, travel * RIPPLE].map(|a| a * 1e3))
        } else {
            format!(
                "body bounce   {} Hz   predicted {:4.2} Hz",
                reading(Some(bounce).filter(|hz| hz.is_finite()), 4, 2),
                quarter.ride_frequency()
            )
        });
        canvas.focus = Some(self.aim());
        let View::Fixed(view) = SPEC.view else { return };
        let side = self.side_on();
        canvas.camera = Some(crate::render::draw::Camera {
            distance: view.distance + 6.0 * side,
            yaw: view.yaw + (SIDE_YAW - view.yaw) * side,
            pitch: view.pitch - 0.06 * side,
            ..view
        });
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let quarter = QuarterCar::new();
        let (body, travel) = quarter.gains(self.wave_hz());
        let off = |measured: f64, wanted: f64| 100.0 * (measured / wanted - 1.0).abs();
        vec![
            Check::at_most(
                "ride frequency off the quarter car",
                off(self.bounce_hz(), quarter.ride_frequency()),
                3.0,
                "%",
            ),
            Check::at_most(
                "washboard body motion off the quarter car",
                off(self.body_wave.amplitude(), body * RIPPLE),
                6.0,
                "%",
            ),
            Check::at_most(
                "washboard strut travel off the quarter car",
                off(self.travel_wave.amplitude(), travel * RIPPLE),
                6.0,
                "%",
            ),
            Check::at_least(
                "deepest strut compression",
                self.travel[1] * 1e3,
                60.0,
                "mm",
            ),
            Check::at_most(
                "strut past its stops",
                (self.travel[1] - TRAVEL[1]).max(TRAVEL[0] - self.travel[0]) * 1e3,
                2.0,
                "mm",
            ),
            Check::at_least(
                "axle twist on the one-sided bumps",
                self.widest_twist * 1e3,
                40.0,
                "mm",
            ),
            Check::at_least(
                "time with all wheels off the ground",
                self.airborne,
                0.1,
                "s",
            ),
            Check::at_least("lowest chassis up.y", self.lowest_up, 0.95, ""),
            Check::at_most("drift off the course line", self.drift, 0.4, "m"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarter_car_gains_have_their_static_and_resonant_limits() {
        let quarter = QuarterCar::new();
        let (body, travel) = quarter.gains(1e-3);
        assert!((body - 1.0).abs() < 1e-4 && travel < 1e-4);
        assert!(quarter.gains(1.4).0 > 1.5);
        assert!(quarter.gains(6.0).0 < 0.2);
        let hz = quarter.ride_frequency();
        assert!(hz > 1.2 && hz < RIDE_HZ);
    }
}
