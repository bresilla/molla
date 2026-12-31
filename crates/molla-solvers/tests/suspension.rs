//! Double wishbone linkage and its spring against plane geometry and oscillator theory.

use std::f64::consts::TAU;

use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::joint_control::{JointAxes, JointAxis};
use molla_sim::runtime::{
    BodyDesc, BodyHandle, BodyKind, ColliderDesc, ColliderGeometry, JointDesc,
};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::devices::SpringSpec;
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::suspension::{
    Arm, BumpRubber, Coil, Corner, Creep, DoubleWishbone, Linkage, Rack, RackSpec, Steer, WheelBody,
    WheelRates,
};

const STEP: Real = 1.0 / 960.0;
/// Step while a wheel comes to rest.
const REST_STEP: Real = 1.0 / 240.0;
const RADIUS: Real = 0.3;
const RATES: WheelRates = WheelRates {
    load: 3000.0,
    rate: 25_000.0,
    damping: 1500.0,
    travel: [0.08, 0.08],
};

/// Car-sized linkage with unequal, inclined arms, the wheel centre at the
/// chassis origin's height and the ground 0.3 m below it.
fn linkage() -> DoubleWishbone {
    let arm = |pivot: Vec3, joint: Vec3, mass: Real| Arm {
        pivot,
        axis: Vec3::X,
        span: 0.3,
        joint,
        mass,
    };
    DoubleWishbone {
        lower: arm(
            Vec3::new(0.0, -0.10, 0.35),
            Vec3::new(0.0, -0.13, 0.70),
            4.0,
        ),
        upper: arm(Vec3::new(0.0, 0.12, 0.42), Vec3::new(0.0, 0.16, 0.66), 2.5),
        toe_link: [Vec3::new(-0.12, -0.05, 0.37), Vec3::new(-0.12, -0.07, 0.69)],
        spring_body: Vec3::new(0.0, 0.40, 0.45),
        spring_arm: Vec3::new(0.0, -0.12, 0.56),
        coil: Coil {
            rate: 0.0,
            free_length: 0.0,
            bump: 0.0,
            rebound: 0.0,
            lengths: [0.0, Real::INFINITY],
            stop_rate: 0.0,
            stop_damping: 0.0,
        },
        steer: Steer::Fixed,
        upright_mass: 6.0,
        wheel: WheelBody {
            centre: Vec3::new(0.0, 0.0, 0.75),
            radius: RADIUS,
            width: 0.2,
            mass: 18.0,
            camber: 0.0,
            toe: 0.0,
            friction: None,
        },
    }
    .with_wheel_rates(RATES)
    .unwrap()
}

/// Four-bar linkage in the plane across the car, as `[z, y]` points.
struct Plane {
    lower: [[Real; 2]; 2],
    upper: [[Real; 2]; 2],
    hub: [Real; 2],
    spring: [[Real; 2]; 2],
}

fn sub(a: [Real; 2], b: [Real; 2]) -> [Real; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn turn(p: [Real; 2], angle: Real) -> [Real; 2] {
    let (s, c) = angle.sin_cos();
    [c * p[0] - s * p[1], s * p[0] + c * p[1]]
}

fn around(centre: [Real; 2], p: [Real; 2], angle: Real) -> [Real; 2] {
    let r = turn(sub(p, centre), angle);
    [centre[0] + r[0], centre[1] + r[1]]
}

fn length(v: [Real; 2]) -> Real {
    v[0].hypot(v[1])
}

/// Where the line through `a` and the line through `b` meet.
fn cross_point(a: [[Real; 2]; 2], b: [[Real; 2]; 2]) -> [Real; 2] {
    let (u, v, w) = (sub(a[1], a[0]), sub(b[1], b[0]), sub(b[0], a[0]));
    let s = (w[0] * v[1] - w[1] * v[0]) / (u[0] * v[1] - u[1] * v[0]);
    [a[0][0] + s * u[0], a[0][1] + s * u[1]]
}

impl Plane {
    fn new(l: &DoubleWishbone) -> Self {
        let p = |v: Vec3| [v.z, v.y];
        Self {
            lower: [p(l.lower.pivot), p(l.lower.joint)],
            upper: [p(l.upper.pivot), p(l.upper.joint)],
            hub: p(l.wheel.centre),
            spring: [p(l.spring_body), p(l.spring_arm)],
        }
    }

    /// Lean of the coupler with the lower arm turned by `angle`, by bisection
    /// on the length of the upper arm, and the hub it carries.
    fn turned(&self, angle: Real) -> (Real, [Real; 2]) {
        let ball = around(self.lower[0], self.lower[1], angle);
        let kingpin = sub(self.upper[1], self.lower[1]);
        let reach = length(sub(self.upper[1], self.upper[0]));
        let miss = |lean: Real| {
            let k = turn(kingpin, lean);
            length(sub([ball[0] + k[0], ball[1] + k[1]], self.upper[0])) - reach
        };
        let (mut low, mut high) = (-0.5, 0.5);
        assert!(miss(low) * miss(high) < 0.0);
        for _ in 0..80 {
            let middle = 0.5 * (low + high);
            if miss(low) * miss(middle) <= 0.0 {
                high = middle;
            } else {
                low = middle;
            }
        }
        let arm = turn(sub(self.hub, self.lower[1]), low);
        (low, [ball[0] + arm[0], ball[1] + arm[1]])
    }

    /// Lean and lower ball joint of the coupler at a wheel travel.
    fn at(&self, travel: Real) -> (Real, [Real; 2]) {
        let (mut low, mut high) = (-0.6, 0.6);
        for _ in 0..80 {
            let middle = 0.5 * (low + high);
            if self.turned(middle).1[1] - self.hub[1] < travel {
                low = middle;
            } else {
                high = middle;
            }
        }
        let ball = around(self.lower[0], self.lower[1], low);
        (self.turned(low).0, ball)
    }

    /// Camber at a wheel travel; a turn from Z toward Y leans the top inward. A
    /// wheel turned by `toe` about the leaning kingpin also leans and lifts, both
    /// with the square of that turn.
    fn camber(&self, travel: Real, toe: Real) -> Real {
        let kingpin = sub(self.upper[1], self.lower[1]);
        let kingpin = [kingpin[0], kingpin[1]].map(|v| v / length(kingpin));
        let half_square = 0.5 * (toe / kingpin[1]).powi(2);
        let (first, _) = self.at(travel);
        let (k, r) = (
            turn(kingpin, first),
            turn(sub(self.hub, self.lower[1]), first),
        );
        let lift = half_square * (k[1] * (k[0] * r[0] + k[1] * r[1]) - r[1]);
        let (lean, _) = self.at(travel - lift);
        let k = turn(kingpin, lean);
        let axle = [lean.cos(), lean.sin()];
        let along = k[0] * axle[0] + k[1] * axle[1];
        -(axle[1] + half_square * (k[1] * along - axle[1])).asin()
    }

    fn instant_centre(&self) -> [Real; 2] {
        cross_point(self.lower, self.upper)
    }

    /// Spring speed over wheel speed, from the lever of the spring about the
    /// lower pivot and the lever of the hub about the instant centre.
    fn motion_ratio(&self) -> Real {
        let centre = self.instant_centre();
        let [body, foot] = self.spring;
        let along = sub(body, foot);
        let r = sub(foot, self.lower[0]);
        let lever = (r[0] * along[1] - r[1] * along[0]) / length(along);
        let hub = (self.hub[0] - centre[0]).abs() / length(sub(self.lower[1], centre))
            * length(sub(self.lower[1], self.lower[0]));
        lever / hub
    }

    fn roll_centre(&self) -> Real {
        let ground = self.hub[1] - RADIUS;
        let patch = [self.hub[0], ground];
        let middle = [[0.0, 0.0], [0.0, 1.0]];
        cross_point([patch, self.instant_centre()], middle)[1] - ground
    }
}

fn body(world: &mut RigidWorld, kind: BodyKind, at: Vec3, mass: Real) -> BodyHandle {
    world
        .scene
        .insert_body(BodyDesc {
            kind,
            params: BodyParams::new().with_pose(Transform::from_translation(at)),
            additional_mass: (kind == BodyKind::Dynamic).then_some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(0.2 * mass)),
            }),
            ..Default::default()
        })
        .unwrap()
}

fn joint(
    parent: Option<BodyHandle>,
    child: BodyHandle,
    kind: JointType,
    at: Vec3,
    axis: Vec3,
) -> JointDesc {
    JointDesc {
        parent,
        child,
        kind,
        frame_parent: Transform::from_translation(at),
        frame_child: Transform::IDENTITY,
        axis,
    }
}

/// Chassis bolted to the world without gravity.
fn bench(linkage: &DoubleWishbone) -> (RigidWorld, Corner) {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    let chassis = body(&mut world, BodyKind::Fixed, Vec3::ZERO, 0.0);
    let corner = linkage.insert(&mut world, chassis).unwrap();
    (world, corner)
}

/// Presses the wheel up with `force` until it rests.
fn press(world: &mut RigidWorld, corner: &Corner, force: Real) {
    let up = SpatialVector::new(Vec3::Y * force, Vec3::ZERO);
    world.scene.reset_body_forces(corner.wheel).unwrap();
    world.scene.add_body_wrench(corner.wheel, up).unwrap();
    for _ in 0..800 {
        world.step(REST_STEP).unwrap();
    }
}

#[test]
fn camber_follows_the_plane_four_bar() {
    let linkage = linkage();
    let plane = Plane::new(&linkage);
    for k in -8..=8 {
        let travel = 0.01 * Real::from(k);
        let stance = linkage.at(travel).unwrap();
        let (exact, found) = (plane.camber(travel, stance.toe()), stance.camber());
        assert!((exact - found).abs() < 1e-6, "{travel}: {found} vs {exact}");
        let left = linkage.mirrored().at(travel).unwrap();
        assert!((left.camber() - found).abs() < 1e-12);
        assert!((left.toe() - stance.toe()).abs() < 1e-12);
    }
    let gain = (plane.camber(0.05, 0.0) - plane.camber(-0.05, 0.0)).to_degrees();
    assert!(gain < -0.5, "the wheel leans in as it rises: {gain} deg");
}

#[test]
fn toe_follows_the_toe_link() {
    let linkage = linkage();
    let plane = Plane::new(&linkage);
    let [inner, outer] = linkage.toe_link;
    let (bottom, top) = (linkage.lower.joint, linkage.upper.joint);
    for travel in [-0.05, -0.02, 0.02, 0.05] {
        // With the upright kept in the plane the rod's end misses the rod by
        // `short`; a small turn about the kingpin closes that along the rod.
        let (lean, ball) = plane.at(travel);
        let place = |p: Vec3| {
            let r = turn([p.z - bottom.z, p.y - bottom.y], lean);
            Vec3::new(p.x, ball[1] + r[1], ball[0] + r[0])
        };
        let kingpin = (place(top) - place(bottom)).normalize();
        let rod = place(outer) - inner;
        let short = inner.distance(outer) - rod.length();
        let lever = kingpin
            .cross(place(outer) - place(bottom))
            .dot(rod.normalize());
        let axle = Vec3::new(0.0, lean.sin(), lean.cos());
        let expected = kingpin.cross(axle).x / axle.z * short / lever;
        let toe = linkage.at(travel).unwrap().toe();
        assert!(
            (toe / expected - 1.0).abs() < 2e-3,
            "{travel}: toe {toe} vs {expected}"
        );
    }
}

#[test]
fn ratio_rate_and_roll_centre_match_the_hand_formulas() {
    let linkage = linkage();
    let plane = Plane::new(&linkage);
    let ratio = linkage.motion_ratio(0.0).unwrap();
    assert!((ratio / plane.motion_ratio() - 1.0).abs() < 1e-5);
    let height = linkage.roll_centre(0.0).unwrap();
    assert!((height - plane.roll_centre()).abs() < 1e-4);
    let rate = linkage.wheel_rate(&linkage.coil, 0.0).unwrap();
    assert!((rate / RATES.rate - 1.0).abs() < 1e-6);
    let [force, ..] = linkage
        .coil
        .forces(linkage.at(0.0).unwrap().spring_length, 0.0);
    assert!((force * ratio / RATES.load - 1.0).abs() < 1e-9);
    // The rate without the change of the ratio misses by more than the limit used below.
    let bare = linkage.coil.rate * ratio * ratio;
    assert!((bare / RATES.rate - 1.0).abs() > 0.02, "{bare}");
}

#[test]
fn a_pressed_wheel_stands_where_the_geometry_says() {
    let linkage = linkage();
    let plane = Plane::new(&linkage);
    let (mut world, corner) = bench(&linkage);
    let mut before: Option<[Real; 2]> = None;
    for force in [2000.0, 2900.0, 3100.0, 4000.0] {
        press(&mut world, &corner, force);
        let r = corner.reading(&world).unwrap();
        let stance = linkage.at(r.travel).unwrap();
        assert!((r.camber - plane.camber(r.travel, r.toe)).abs() < 2e-6);
        assert!((r.toe - stance.toe()).abs() < 2e-6);
        assert!((r.spring_length - stance.spring_length).abs() < 1e-6);
        let carried = r.spring_force * linkage.motion_ratio(r.travel).unwrap();
        assert!((carried / force - 1.0).abs() < 1e-3, "{carried} vs {force}");
        assert!(r.gap < 1e-6, "gap {}", r.gap);
        if let Some([f, z]) = before
            && force - f < 300.0
        {
            let rate = (force - f) / (r.travel - z);
            assert!((rate / RATES.rate - 1.0).abs() < 5e-3, "wheel rate {rate}");
        }
        before = Some([force, r.travel]);
    }
}

#[test]
fn stops_end_the_travel() {
    let linkage = linkage();
    let (mut world, corner) = bench(&linkage);
    press(&mut world, &corner, 9000.0);
    let up = corner.reading(&world).unwrap();
    assert!(up.travel > 0.08 && up.travel < 0.10, "{up:?}");
    assert!(up.stop_force > 0.0 && up.stop_energy > 0.0);
    press(&mut world, &corner, -3000.0);
    let down = corner.reading(&world).unwrap();
    assert!(down.travel < -0.08 && down.travel > -0.10, "{down:?}");
    assert!(down.stop_force < 0.0);
}

/// Sprung mass that slides upright over a wheel whose centre keeps its height.
fn quarter_car(linkage: &DoubleWishbone, mass: Real) -> (RigidWorld, Corner) {
    let mut world = RigidWorld::new().unwrap();
    let chassis = body(&mut world, BodyKind::Dynamic, Vec3::ZERO, mass);
    let slide = joint(None, chassis, JointType::Prismatic, Vec3::ZERO, Vec3::Y);
    world.scene.insert_joint(slide).unwrap();
    let corner = linkage.insert(&mut world, chassis).unwrap();
    let at = linkage.wheel.centre;
    let post = joint(None, corner.wheel, JointType::D6, at, Vec3::X);
    let post = world.scene.insert_rigid_loop_joint(post).unwrap();
    world
        .scene
        .set_joint_locked_axes(post, JointAxes::NONE.with(JointAxis::LinY))
        .unwrap();
    (world, corner)
}

/// Frequency (Hz) and damping ratio of the free ride of `linkage` over those
/// that theory gives for `intended`.
fn ride(linkage: &DoubleWishbone, intended: &DoubleWishbone) -> [Real; 2] {
    let mass = 310.0;
    let (mut world, corner) = quarter_car(linkage, mass);
    for _ in 0..1000 {
        world.step(REST_STEP).unwrap();
    }
    let rest = corner.reading(&world).unwrap().travel;
    // The arms carry half of their weight and move at half the body's speed.
    let arms = intended.lower.mass + intended.upper.mass;
    let moved = mass + 0.25 * arms;
    let kick = SpatialVector::new(Vec3::Y * 0.05, Vec3::ZERO);
    world.scene.set_body_velocity(corner.chassis, kick).unwrap();
    let mut peaks = Vec::new();
    let mut last = [0.0; 2];
    for step in 0..2500 {
        world.step(STEP).unwrap();
        let lift = rest - corner.reading(&world).unwrap().travel;
        let [a, b] = last;
        if (b - a) * (lift - b) < 0.0 {
            // Parabola through the three samples around the turning point.
            let bend = a - 2.0 * b + lift;
            let shift = 0.5 * (a - lift) / bend;
            let at = (Real::from(step) - 1.0 + shift) * STEP;
            peaks.push([at, (b - 0.25 * (a - lift) * shift).abs()]);
        }
        last = [b, lift];
        if peaks.len() == 3 {
            break;
        }
    }
    let rate = intended.wheel_rate(&intended.coil, rest).unwrap();
    let ratio = intended.motion_ratio(rest).unwrap();
    let natural = (rate / moved).sqrt();
    let damping = intended.coil.bump * ratio * ratio / (2.0 * moved * natural);
    let half = peaks[2][0] - peaks[1][0];
    let decay = (peaks[1][1] / peaks[2][1]).ln();
    let found = decay / (decay * decay + (0.5 * TAU).powi(2)).sqrt();
    let frequency = 0.5 / half;
    let expected = natural * (1.0 - damping * damping).sqrt() / TAU;
    println!("frequency {frequency} vs {expected} Hz, damping {found} vs {damping}");
    let r = corner.reading(&world).unwrap();
    assert_eq!(r.limited, 0.0);
    assert!(r.full_damping_substep > STEP);
    [frequency / expected, found / damping]
}

const DAMPING_LIMIT: Real = 0.01;

#[test]
fn a_quarter_car_rides_at_its_frequency_and_damping() {
    let linkage = linkage();
    let [frequency, damping] = ride(&linkage, &linkage);
    assert!((frequency - 1.0).abs() < 0.01, "{frequency}");
    assert!((damping - 1.0).abs() < DAMPING_LIMIT, "{damping}");
}

fn mechanical(world: &RigidWorld, bodies: &[BodyHandle]) -> Real {
    let scene = &world.scene;
    let mut total = 0.0;
    for &b in bodies {
        let mass = scene.body_mass_properties(b).unwrap();
        let v = scene.body_velocity(b).unwrap();
        let spin = scene.body_pose(b).unwrap().rotation.inverse() * v.angular;
        total += 0.5 * mass.mass * v.linear.length_squared() + 0.5 * spin.dot(mass.inertia * spin)
            - mass.mass * scene.gravity().dot(scene.body_world_com(b).unwrap());
    }
    total
}

#[test]
fn spring_damper_and_stops_account_for_the_energy() {
    let linkage = linkage();
    let (mut world, corner) = quarter_car(&linkage, 310.0);
    let fall = SpatialVector::new(Vec3::Y * -2.5, Vec3::ZERO);
    world.scene.set_body_velocity(corner.chassis, fall).unwrap();
    let mut bodies = corner.bodies().to_vec();
    bodies.push(corner.chassis);
    world.step(STEP).unwrap();
    let account = |world: &RigidWorld| {
        let r = corner.reading(world).unwrap();
        let kept = mechanical(world, &bodies) + r.spring_energy + r.stop_energy;
        [kept, r.damper_loss, r.stop_loss]
    };
    let start = account(&world);
    let (mut worst, mut gap): (Real, Real) = (0.0, 0.0);
    for _ in 0..1500 {
        world.step(STEP).unwrap();
        let now = account(&world);
        let error: Real = now.iter().zip(&start).map(|(a, b)| a - b).sum();
        worst = worst.max(error.abs());
        gap = gap.max(corner.reading(&world).unwrap().gap);
    }
    let end = account(&world);
    let turned = end[1] + end[2] - start[1] - start[2];
    println!(
        "lost {turned} J, stops {} J, off by {worst} J, gap {gap}",
        end[2]
    );
    assert!(end[2] > 1.0, "the stop is hit");
    assert!(worst < 0.01 * turned, "off by {worst} of {turned} J");
    assert!(gap < 5e-5, "gap {gap}");
}

#[test]
fn a_kingpin_motor_turns_the_wheel_past_a_right_angle() {
    let mut linkage = linkage();
    linkage.steer = Steer::Kingpin {
        stiffness: 8000.0,
        damping: 300.0,
        max_torque: 600.0,
    };
    for linkage in [linkage, linkage.mirrored()] {
        let (mut world, corner) = bench(&linkage);
        for degrees in [95.0_f64, -95.0] {
            let angle = degrees.to_radians();
            corner.set_steer(&mut world, angle).unwrap();
            press(&mut world, &corner, 3000.0);
            let r = corner.reading(&world).unwrap();
            // The load twists the wheel about the leaning kingpin against the motor.
            let points = corner.points(&world).unwrap();
            let [low, high] = points.kingpin;
            let load = (points.hub - low).cross(Vec3::Y * 3000.0);
            let twist = load.dot((high - low).normalize());
            let held = 8000.0 * (angle - r.steer);
            assert!(
                (held + twist).abs() < 0.01 * twist.abs(),
                "{held} vs {twist}"
            );
            assert!((r.steer_torque + twist).abs() < 0.01 * twist.abs());
            assert!((r.steer - angle).abs() < 5e-3);
            assert!(r.gap < 1e-6, "{r:?}");
            // The hub circles the kingpin at its rest height along it.
            let (bottom, top) = (linkage.lower.joint, linkage.upper.joint);
            let rest = (linkage.wheel.centre - bottom).dot((top - bottom).normalize());
            let height = (points.hub - low).dot((high - low).normalize());
            assert!((height - rest).abs() < 1e-6, "{height} vs {rest}");
            // Turned left, the wheel points to the left.
            let pose = world.scene.body_pose(corner.upright).unwrap();
            let heading = pose.rotation * Vec3::X;
            assert!(heading.z * angle < -0.9 * angle.abs(), "{heading}");
        }
    }
}

#[test]
fn a_rack_steers_both_wheels() {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    let chassis = body(&mut world, BodyKind::Fixed, Vec3::ZERO, 0.0);
    let rack = Rack::insert(
        &mut world,
        chassis,
        RackSpec {
            centre: Vec3::new(-0.12, -0.05, 0.0),
            length: 0.74,
            mass: 3.0,
            stiffness: 1e6,
            damping: 1e4,
            max_force: 1e4,
        },
    )
    .unwrap();
    let mut right = linkage();
    right.steer = Steer::Rack(rack);
    let sides = [right, right.mirrored()];
    let corners = sides.map(|s| s.insert(&mut world, chassis).unwrap());
    for shift in [0.03, -0.04] {
        rack.set_position(&mut world, shift).unwrap();
        let load = SpatialVector::new(Vec3::Y * RATES.load, Vec3::ZERO);
        for corner in &corners {
            world.scene.reset_body_forces(corner.wheel).unwrap();
            world.scene.add_body_wrench(corner.wheel, load).unwrap();
        }
        for _ in 0..800 {
            world.step(REST_STEP).unwrap();
        }
        let slid = world.scene.body_pose(rack.body).unwrap().position.z;
        assert!((slid - shift).abs() < 5e-4, "{slid} vs {shift}");
        for (corner, (side, sign)) in corners.iter().zip(sides.iter().zip([1.0, -1.0])) {
            let r = corner.reading(&world).unwrap();
            let expected = side.steered(r.travel, slid).unwrap().toe();
            assert!((r.toe - expected).abs() < 1e-5, "{} vs {expected}", r.toe);
            // The link behind the kingpin pushed right turns both wheels left.
            assert!(r.toe * shift * sign > 0.0, "{r:?}");
            assert!(r.gap < 1e-6);
        }
    }
}

#[test]
fn a_damper_far_above_the_step_limit_stays_calm() {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    let light = body(&mut world, BodyKind::Dynamic, Vec3::Y, 0.1);
    let push = SpatialVector::new(Vec3::Y * 2.0, Vec3::ZERO);
    world.scene.set_body_velocity(light, push).unwrap();
    let coil = Coil {
        rate: 100.0,
        free_length: 1.0,
        bump: 1e7,
        rebound: 1e7,
        lengths: [0.0, Real::INFINITY],
        stop_rate: 0.0,
        stop_damping: 0.0,
    };
    let spec = SpringSpec {
        bodies: [None, Some(light)],
        points: [Vec3::ZERO; 2],
        coil,
    };
    let spring = world.devices.springs.insert(&world.scene, spec).unwrap();
    for _ in 0..100 {
        world.step(STEP).unwrap();
        let speed = world.scene.body_velocity(light).unwrap().linear.y;
        assert!(speed.abs() <= 2.0, "{speed}");
    }
    assert!(world.scene.body_velocity(light).unwrap().linear.y.abs() < 1e-2);
    let lost = world.devices.springs.reading(spring).unwrap().damper_loss;
    assert!(lost > 0.0);
    let r = world.devices.springs.reading(spring).unwrap();
    assert!((r.limited - 1.0).abs() < 1e-9, "the limit is reported");
    // Free mass over damping.
    assert!((r.full_damping_substep / (0.1 / 1e7) - 1.0).abs() < 1e-6);
}

/// Relative squeeze and force (N) of bumper E1 in US 10,737,543 B2, 29.4 mm high.
const RUBBER: [[Real; 2]; 3] = [[0.5, 603.0], [0.6, 1117.0], [0.769, 1e4]];

fn rubber(height: Real) -> BumpRubber {
    BumpRubber::through(height, [RUBBER[0], RUBBER[2]]).unwrap()
}

#[test]
fn a_bump_rubber_follows_its_measured_curve() {
    let height = 0.0294;
    let rubber = rubber(height);
    for ([s, force], limit) in RUBBER.into_iter().zip([1e-9, 0.03, 1e-9]) {
        let off = rubber.force(s * height) / force - 1.0;
        println!("squeeze {s}: {:.2} % off", 100.0 * off);
        assert!(off.abs() <= limit, "{off} at {s}");
    }
    assert_eq!(rubber.force(-0.01), 0.0);
    // The energy is the area under the curve, also past the full squeeze.
    let end = 0.85 * height;
    let n = 20_000;
    let h = end / n as Real;
    let area: Real = (0..n)
        .map(|i| rubber.force((i as Real + 0.5) * h) * h)
        .sum();
    assert!((rubber.energy(end) / area - 1.0).abs() < 1e-5);
}

/// A free mass runs into a rubber without any damping: the squeeze follows from
/// its energy, and it leaves as fast as it came.
#[test]
fn a_bump_rubber_stops_a_mass_by_its_energy() {
    let (mass, speed) = (50.0, 0.9);
    let bounce = |height: Real| {
        let mut world = RigidWorld::new().unwrap();
        world.scene.set_gravity(Vec3::ZERO).unwrap();
        let block = body(&mut world, BodyKind::Dynamic, Vec3::Y, mass);
        let push = SpatialVector::new(Vec3::Y * -speed, Vec3::ZERO);
        world.scene.set_body_velocity(block, push).unwrap();
        let coil = Coil {
            rate: 0.0,
            free_length: 0.0,
            bump: 0.0,
            rebound: 0.0,
            lengths: [0.9, Real::INFINITY],
            stop_rate: 1e6,
            stop_damping: 0.0,
        };
        let spec = SpringSpec {
            bodies: [None, Some(block)],
            points: [Vec3::ZERO; 2],
            coil,
        };
        let spring = world.devices.springs.insert(&world.scene, spec).unwrap();
        let springs = &mut world.devices.springs;
        springs.set_rubber(spring, Some(rubber(height))).unwrap();
        let mut squeeze: Real = 0.0;
        for _ in 0..240 {
            world.step(1.0 / 960.0).unwrap();
            let length = world.scene.body_pose(block).unwrap().position.y;
            squeeze = squeeze.max(world.devices.springs.rubber(spring, length).unwrap().1);
        }
        (squeeze, world.scene.body_velocity(block).unwrap().linear.y)
    };
    let shape = rubber(0.0294);
    let wanted = 0.5 * mass * speed * speed;
    let (mut low, mut high) = (0.0, 0.0294);
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if shape.energy(middle) < wanted {
            low = middle;
        } else {
            high = middle;
        }
    }
    let (squeeze, back) = bounce(0.0294);
    println!("squeeze {squeeze} m, by hand {low} m; back at {back} m/s");
    assert!((squeeze / low - 1.0).abs() <= 0.01);
    assert!((back / speed - 1.0).abs() <= 0.01);
    // A rubber 5 % higher must miss the same limit.
    assert!((bounce(1.05 * 0.0294).0 / low - 1.0).abs() > 0.01);
}

/// Prints the closing gap over the step size; `--ignored --nocapture`.
#[test]
#[ignore = "table of the closing gap, not a check"]
fn closing_gap_over_step_size() {
    for rate in [120.0, 240.0, 480.0, 960.0] {
        let linkage = linkage();
        let (mut world, corner) = quarter_car(&linkage, 310.0);
        let fall = SpatialVector::new(Vec3::Y * -2.5, Vec3::ZERO);
        world.scene.set_body_velocity(corner.chassis, fall).unwrap();
        let mut gap: Real = 0.0;
        for _ in 0..(1.5 * rate) as usize {
            world.step(1.0 / rate).unwrap();
            gap = gap.max(corner.reading(&world).unwrap().gap);
        }
        println!("{rate:5} steps/s: gap {:.5} mm", gap * 1e3);
    }
}

/// Speed at which the axle rolls (m/s).
const ROLL: Real = 0.5;
/// Friction of the treads, and the width of a thin one and of a wide one (m).
const GRIP: Real = 3.0;
const THIN: Real = 0.02;
const WIDE: Real = 0.2;
/// Cornering stiffness and relaxation length of the creeping treads.
const CREEP: [Real; 2] = [36_000.0, 0.15];

/// One sprung axle that has landed with its springs extended and is towed on over `way`, its
/// chassis free to move up. An axle that is not `towed` rolls freely from the same speed. Gives way
/// rolled and travel, from the start of the rolling.
fn rolled(creep: Option<[Real; 2]>, width: Real, way: Real, towed: bool) -> Vec<[Real; 2]> {
    let mut right = linkage();
    right.wheel.friction = Some(GRIP);
    right.wheel.width = width;
    let left = right.mirrored();
    let mut world = RigidWorld::new().unwrap();
    let gravity = Vec3::NEG_Y * 9.81;
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    let mut floor = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(20.0, 0.5, 3.0),
    });
    floor.pose = Transform::from_translation(Vec3::NEG_Y * 0.5);
    floor.friction = GRIP;
    world.scene.insert_collider(floor).unwrap();
    let hanging = right.at(-RATES.travel[0]).unwrap().patch(RADIUS).y;
    let start = Vec3::Y * (0.004 - hanging);
    let mass = 2.0 * RATES.load / 9.81;
    let chassis = body(&mut world, BodyKind::Dynamic, start, mass);
    let rail = joint(None, chassis, JointType::D6, start, Vec3::X);
    let rail = world.scene.insert_joint(rail).unwrap();
    let locked = [
        JointAxis::LinZ,
        JointAxis::AngX,
        JointAxis::AngY,
        JointAxis::AngZ,
    ];
    let locked = locked
        .into_iter()
        .fold(JointAxes::NONE, |all, a| all.with(a));
    world.scene.set_joint_locked_axes(rail, locked).unwrap();
    let corners = [&left, &right].map(|l| l.insert(&mut world, chassis).unwrap());
    // Without weight the springs push the wheels down to their stops; then the axle lands.
    for _ in 0..960 {
        world.step(STEP).unwrap();
    }
    world.scene.set_gravity(gravity).unwrap();
    for _ in 0..1920 {
        world.step(STEP).unwrap();
    }
    let bodies: Vec<_> = world.scene.bodies().map(|(id, _)| id).collect();
    for id in bodies {
        let spin = if corners.iter().any(|c| c.wheel == id) {
            Vec3::NEG_Z * (ROLL / RADIUS)
        } else {
            Vec3::ZERO
        };
        let motion = SpatialVector::new(Vec3::X * ROLL, spin);
        world.scene.set_body_velocity(id, motion).unwrap();
    }
    let tow = molla_sim::joint_control::JointMotor {
        mode: molla_sim::JointTargetMode::Velocity,
        target_velocity: ROLL,
        damping: 1e6,
        max_force: 1e5,
        ..Default::default()
    };
    if towed {
        world
            .scene
            .set_joint_motor(rail, JointAxis::LinX, tow)
            .unwrap();
    }
    let mut creeps = creep.map(|[c, relax]| [Creep::new(c, relax).unwrap(); 2]);
    let from = world.scene.body_pose(chassis).unwrap().position.x;
    let mut out = Vec::new();
    for _ in 0..(way / ROLL / STEP) as usize {
        for (creep, corner) in creeps.iter_mut().flatten().zip(&corners) {
            creep.apply(&mut world, corner, STEP).unwrap();
        }
        world.step(STEP).unwrap();
        let x = world.scene.body_pose(chassis).unwrap().position.x - from;
        let r = corners[1].reading(&world).unwrap();
        out.push([x, r.travel]);
    }
    out
}

/// Travel over the way rolled from `travel` on, by hand. The tread moves sideways by its toe, as any
/// rolling wheel, and by its creep. The creep follows the ground's side force over the relaxation
/// length; that force is what the spring lacks against the load, over the sideways way of the tread
/// per travel.
fn by_hand(travel: Real, creep: Option<[Real; 2]>, way: Real) -> Vec<[Real; 2]> {
    let linkage = linkage();
    let (mut t, mut slope, mut x) = (travel, 0.0, 0.0);
    let dx = 1e-4;
    let mut out = vec![[x, t]];
    while x < way {
        let aside = |t: Real| linkage.at(t).unwrap().patch(RADIUS).z;
        let per_travel = (aside(t + 1e-5) - aside(t - 1e-5)) / 2e-5;
        let stance = linkage.at(t).unwrap();
        let back = (slope - stance.toe()) / per_travel;
        if let Some([stiffness, relaxation]) = creep {
            let [spring, _, stop] = linkage.coil.forces(stance.spring_length, 0.0);
            let carried = (spring + stop) * linkage.motion_ratio(t).unwrap();
            let side = (RATES.load - carried - RATES.damping * ROLL * back) / per_travel;
            slope += (side / stiffness - slope) * dx / relaxation;
        }
        t += back * dx;
        x += dx;
        out.push([x, t]);
    }
    out
}

/// Way after which the travel is within `near` of rest.
fn back_after(path: &[[Real; 2]], near: Real) -> Option<Real> {
    path.iter().find(|p| p[1] > -near).map(|p| p[0])
}

/// Whether the axle has rolled `way`, within one part in a hundred.
fn arrived(path: &[[Real; 2]], way: Real) -> bool {
    path.last().is_some_and(|p| (p[0] / way - 1.0).abs() < 0.01)
}

/// Largest distance in travel between two paths at the same way.
fn apart(path: &[[Real; 2]], hand: &[[Real; 2]]) -> Real {
    let mut k = 0;
    let gaps = path.iter().map(|[x, t]| {
        while k + 1 < hand.len() && hand[k][0] < *x {
            k += 1;
        }
        (t - hand[k][1]).abs()
    });
    gaps.fold(0.0, Real::max)
}

#[test]
fn a_creeping_tread_lets_an_extended_spring_come_back() {
    let (near, way) = (0.01, 3.0);
    let [stiffness, relaxation] = CREEP;
    let kinds = [(1.0, 1.0), (0.5, 1.0), (2.0, 1.0), (1.0, 0.5), (1.0, 2.0)];
    let (rigid, coasting, free) = std::thread::scope(|scope| {
        let rigid = scope.spawn(|| rolled(None, THIN, way, true));
        let coasting = scope.spawn(|| rolled(None, THIN, way, false));
        let free = kinds.map(|(c, r)| {
            let creep = Some([c * stiffness, r * relaxation]);
            (creep, scope.spawn(move || rolled(creep, THIN, way, true)))
        });
        let free = free.map(|(creep, run)| (creep, run.join().unwrap()));
        (rigid.join().unwrap(), coasting.join().unwrap(), free)
    });
    // The splayed wheels brake an axle that rolls freely to a standstill long before the end.
    assert!(!arrived(&coasting, way));
    let [first, last] = [rigid[0], rigid[rigid.len() - 1]];
    let hand = by_hand(first[1], None, way);
    let off = apart(&rigid, &hand);
    println!("a rigid tread: {first:.4?} to {last:.4?} m, off by hand at most {off:.4} m");
    assert!(first[1] < -0.03 && arrived(&rigid, way));
    assert!(off < 0.005, "{off}");
    // The earlier demand, a rigid tread still 30 mm extended at the end, came from an axle that had
    // stopped after 0.78 m; by hand 8 mm are left after 3 m.
    let slow = back_after(&hand, near).unwrap();
    let mut passed = Vec::new();
    for ((c, r), (creep, free)) in kinds.into_iter().zip(&free) {
        let hand = back_after(&by_hand(free[0][1], *creep, way), near);
        assert!(arrived(free, way));
        let back = back_after(free, near);
        let end = free.last().unwrap()[1];
        println!(
            "stiffness x{c}, relaxation x{r}: back after {back:.3?} m, by hand {hand:.3?} m, rigid {slow:.3} m; ends at {end:.4} m"
        );
        let (back, hand) = (back.unwrap(), hand.unwrap());
        let on_time = (back / hand - 1.0).abs() < 0.15 && back < 0.5 * slow;
        passed.push(on_time && end.abs() < 0.003);
    }
    assert!(passed.iter().all(|p| *p), "{passed:?}");
}

/// Travel at which a wide flat tread that creeps comes to rest, by hand, on the side of `travel`. Its two
/// edges roll at one speed although the camber would let them run in a curve, so the ground drags one
/// ahead and the other back. That yaw moment turns the wheel along its toe, away from rest. The spring
/// also carries half of the arms and the side force that belongs to the toe.
fn wide_by_hand(travel: Real, stiffness: Real) -> Real {
    let linkage = linkage();
    let slope = |of: &dyn Fn(Real) -> Real| (of(travel + 1e-4) - of(travel - 1e-4)) / 2e-4;
    let toe = slope(&|t| linkage.at(t).unwrap().toe());
    let aside = slope(&|t| linkage.at(t).unwrap().patch(RADIUS).z);
    let arms = 0.5 * (linkage.lower.mass + linkage.upper.mass) * 9.81;
    let unsprung = (linkage.upright_mass + linkage.wheel.mass) * 9.81;
    let yaw = GRIP * (RATES.load + 2.0 * arms + unsprung) * 0.5 * WIDE;
    let side = stiffness * linkage.at(travel).unwrap().toe() * aside;
    (arms + yaw * toe * travel.signum() - side) / RATES.rate
}

#[test]
fn a_wide_flat_tread_scrubs_against_its_spring() {
    let [stiffness, relaxation] = CREEP;
    let ends = std::thread::scope(|scope| {
        let runs = [stiffness, 2.0 * stiffness]
            .map(|c| scope.spawn(move || rolled(Some([c, relaxation]), WIDE, 2.0, true)));
        runs.map(|run| run.join().unwrap().last().unwrap()[1])
    });
    for (end, c) in ends.into_iter().zip([stiffness, 2.0 * stiffness]) {
        let hand = wide_by_hand(end, c);
        println!("a wide tread ends at {end:.4} m, by hand {hand:.4} m");
        assert!((end / hand - 1.0).abs() < 0.15, "{end} {hand}");
    }
    assert!(ends[0] > 0.0 && ends[1] < 0.0, "{ends:?}");
}

#[test]
fn a_tread_at_rest_does_not_creep() {
    let mut linkage = linkage();
    linkage.wheel.friction = Some(1.0);
    let (mut world, corner) = bench(&linkage);
    let mut creep = Creep::new(CREEP[0], CREEP[1]).unwrap();
    creep.slope = 0.1;
    creep.apply(&mut world, &corner, STEP).unwrap();
    let tread = world.scene.collider(corner.tread.unwrap()).unwrap();
    assert_eq!(tread.surface_velocity.length(), 0.0);
    assert!(Creep::new(0.0, 0.1).is_err() && Creep::new(1.0, 0.0).is_err());
    let bare = self::linkage().insert(&mut world, corner.chassis).unwrap();
    assert!(creep.apply(&mut world, &bare, STEP).is_err());
}

/// The limits above must catch a pivot 2 mm off, a wheel rate without its
/// geometric part and a damper 5 % too strong.
#[test]
fn planted_mistakes_are_caught() {
    let right = linkage();
    let plane = Plane::new(&right);
    let mut wrong = right;
    wrong.upper.pivot.y += 0.002;
    let (mut world, corner) = bench(&wrong);
    press(&mut world, &corner, 4000.0);
    let r = corner.reading(&world).unwrap();
    let off = (r.camber - plane.camber(r.travel, r.toe)).abs();
    assert!(off > 10.0 * 2e-6, "camber off by {off} only");
    let stance = right.at(r.travel).unwrap();
    assert!((r.toe - stance.toe()).abs() > 10.0 * 2e-6);

    let ratio = right.motion_ratio(0.0).unwrap();
    let bare = right.coil.rate * ratio * ratio;
    assert!((bare / RATES.rate - 1.0).abs() > 3.0 * 5e-3);

    let mut strong = right;
    strong.coil.bump *= 1.05;
    strong.coil.rebound *= 1.05;
    let [_, damping] = ride(&strong, &right);
    assert!((damping - 1.0).abs() > 3.0 * DAMPING_LIMIT, "{damping}");
}

/// Processor time of this thread (s), as Linux counts it.
fn thread_seconds() -> Real {
    let text = std::fs::read_to_string("/proc/thread-self/schedstat").unwrap();
    text.split(' ').next().unwrap().parse::<Real>().unwrap() * 1e-9
}

/// Prints the time one wheel costs per step; `--ignored --nocapture`.
#[test]
#[ignore = "table of run times, not a check"]
fn cost_of_one_wheel() {
    const STEPS: usize = 500;
    let time = |name: &str, build: &dyn Fn(&mut RigidWorld, BodyHandle, usize)| {
        for wheels in [1, 2, 4] {
            let mut world = RigidWorld::new().unwrap();
            let chassis = body(&mut world, BodyKind::Dynamic, Vec3::ZERO, 1200.0);
            let slide = joint(None, chassis, JointType::Prismatic, Vec3::ZERO, Vec3::Y);
            world.scene.insert_joint(slide).unwrap();
            for i in 0..wheels {
                build(&mut world, chassis, i);
            }
            world.step(STEP).unwrap();
            let start = thread_seconds();
            for _ in 0..STEPS {
                world.step(STEP).unwrap();
            }
            let each = (thread_seconds() - start) / (STEPS * wheels) as Real;
            println!(
                "{name}, {wheels} wheels: {:.1} us per wheel and step",
                each * 1e6
            );
        }
    };
    let place = |i: usize| {
        let mut l = linkage();
        let ahead = Vec3::X * (1.3 - 2.6 * (i / 2) as Real);
        for p in [
            &mut l.lower.pivot,
            &mut l.lower.joint,
            &mut l.upper.pivot,
            &mut l.upper.joint,
            &mut l.spring_body,
            &mut l.spring_arm,
            &mut l.wheel.centre,
        ] {
            *p += ahead;
        }
        l.toe_link = l.toe_link.map(|p| p + ahead);
        if i.is_multiple_of(2) { l } else { l.mirrored() }
    };
    time("vertical slider", &|world, chassis, i| {
        let at = place(i).wheel.centre;
        let strut = body(world, BodyKind::Dynamic, at, 10.0);
        let slide = joint(Some(chassis), strut, JointType::Prismatic, at, Vec3::Y);
        let slide = world.scene.insert_joint(slide).unwrap();
        let motor = molla_sim::joint_control::JointMotor {
            mode: molla_sim::JointTargetMode::Position,
            stiffness: RATES.rate,
            damping: RATES.damping,
            ..Default::default()
        };
        world
            .scene
            .set_joint_motor(slide, JointAxis::LinX, motor)
            .unwrap();
        let wheel = body(world, BodyKind::Dynamic, at, 18.0);
        let spin = joint(
            Some(strut),
            wheel,
            JointType::Revolute,
            Vec3::ZERO,
            -Vec3::Z,
        );
        world.scene.insert_joint(spin).unwrap();
    });
    time("double wishbone", &|world, chassis, i| {
        place(i).insert(world, chassis).unwrap();
    });
    time("double wishbone, kingpin motor", &|world, chassis, i| {
        let mut l = place(i);
        l.steer = Steer::Kingpin {
            stiffness: 8000.0,
            damping: 300.0,
            max_torque: 600.0,
        };
        l.insert(world, chassis).unwrap();
    });
}
