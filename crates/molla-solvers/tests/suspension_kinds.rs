//! Strut, trailing arm, solid axle and anti-roll bar against plane geometry and statics.

use molla_math::{Real, SpatialVector, Vec3};
use molla_sim::BodyParams;
use molla_sim::runtime::{BodyDesc, BodyHandle, BodyKind};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::suspension::{
    AntiRollBar, Arm, BumpRubber, Coil, Corner, DoubleWishbone, LeafAxle, Linkage, SolidAxle,
    Steer, Strut, TrailingArm, WheelBody, WheelRates,
};

const STEP: Real = 1.0 / 240.0;
const RADIUS: Real = 0.3;
const RATES: WheelRates = WheelRates {
    load: 3000.0,
    rate: 25_000.0,
    damping: 1500.0,
    travel: [0.08, 0.08],
};
const NO_COIL: Coil = Coil {
    rate: 0.0,
    free_length: 0.0,
    bump: 0.0,
    rebound: 0.0,
    lengths: [0.0, Real::INFINITY],
    stop_rate: 0.0,
    stop_damping: 0.0,
};
const WHEEL: WheelBody = WheelBody {
    centre: Vec3::new(0.0, 0.0, 0.75),
    radius: RADIUS,
    width: 0.2,
    mass: 18.0,
    camber: 0.0,
    toe: 0.0,
    friction: None,
};

fn arm(pivot: Vec3, joint: Vec3, mass: Real) -> Arm {
    Arm {
        pivot,
        axis: Vec3::X,
        span: 0.3,
        joint,
        mass,
    }
}

fn wishbone() -> DoubleWishbone {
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
        coil: NO_COIL,
        steer: Steer::Fixed,
        upright_mass: 6.0,
        wheel: WHEEL,
    }
    .with_wheel_rates(RATES)
    .unwrap()
}

fn strut() -> Strut {
    Strut {
        lower: arm(
            Vec3::new(0.0, -0.10, 0.35),
            Vec3::new(0.0, -0.14, 0.70),
            4.0,
        ),
        mount: Vec3::new(0.0, 0.50, 0.56),
        seat: Vec3::new(0.0, 0.18, 0.63),
        toe_link: [Vec3::new(-0.12, -0.06, 0.37), Vec3::new(-0.12, -0.09, 0.69)],
        coil: NO_COIL,
        steer: Steer::Fixed,
        upright_mass: 7.0,
        rod_mass: 1.5,
        wheel: WHEEL,
    }
    .with_wheel_rates(RATES)
    .unwrap()
}

fn trailing() -> TrailingArm {
    TrailingArm {
        arm: Arm {
            pivot: Vec3::new(0.45, 0.02, 0.5),
            axis: Vec3::Z,
            span: 0.3,
            joint: Vec3::new(0.0, 0.0, 0.62),
            mass: 9.0,
        },
        spring_body: Vec3::new(0.12, 0.42, 0.5),
        spring_arm: Vec3::new(0.12, 0.0, 0.5),
        coil: NO_COIL,
        wheel: WHEEL,
    }
    .with_wheel_rates(RATES)
    .unwrap()
}

/// Axle on two lower links, one upper link and a level side rod.
fn solid() -> SolidAxle {
    SolidAxle {
        rods: vec![
            [Vec3::new(0.6, -0.06, 0.45), Vec3::new(0.0, -0.06, 0.45)],
            [Vec3::new(0.6, -0.06, -0.45), Vec3::new(0.0, -0.06, -0.45)],
            [Vec3::new(0.5, 0.18, 0.0), Vec3::new(0.0, 0.18, 0.0)],
            [Vec3::new(-0.1, 0.05, -0.5), Vec3::new(-0.1, 0.05, 0.5)],
        ],
        spring_body: Vec3::new(0.0, 0.45, 0.48),
        spring_axle: Vec3::new(0.0, 0.08, 0.48),
        coil: NO_COIL,
        axle_mass: 60.0,
        wheel: WHEEL,
    }
    .with_wheel_rates(RATES)
    .unwrap()
}

fn bench() -> (RigidWorld, BodyHandle) {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    let chassis = BodyDesc {
        kind: BodyKind::Fixed,
        params: BodyParams::new(),
        ..Default::default()
    };
    let chassis = world.scene.insert_body(chassis).unwrap();
    (world, chassis)
}

/// Presses each wheel up with its force until all rest.
fn press(world: &mut RigidWorld, loads: &[(&Corner, Real)]) {
    for (corner, force) in loads {
        let up = SpatialVector::new(Vec3::Y * *force, Vec3::ZERO);
        world.scene.reset_body_forces(corner.wheel).unwrap();
        world.scene.add_body_wrench(corner.wheel, up).unwrap();
    }
    for _ in 0..1000 {
        world.step(STEP).unwrap();
    }
}

/// Force on the spring of a resting wheel, pose and gap against the geometry.
fn stands(world: &RigidWorld, corner: &Corner, linkage: &dyn Linkage, force: Real) {
    let r = corner.reading(world).unwrap();
    let stance = linkage.at(r.travel).unwrap();
    assert!((r.camber - stance.camber()).abs() < 2e-5, "{r:?}");
    assert!((r.toe - stance.toe()).abs() < 2e-5, "{r:?}");
    let carried = r.spring_force * linkage.motion_ratio(r.travel).unwrap();
    assert!((carried / force - 1.0).abs() < 1e-3, "{carried} vs {force}");
    assert!(r.gap < 1e-6, "gap {}", r.gap);
}

/// Where the line through `a` along `u` meets the line through `b` along `v`.
fn meet(a: [Real; 2], u: [Real; 2], b: [Real; 2], v: [Real; 2]) -> [Real; 2] {
    let w = [b[0] - a[0], b[1] - a[1]];
    let s = (w[0] * v[1] - w[1] * v[0]) / (u[0] * v[1] - u[1] * v[0]);
    [a[0] + s * u[0], a[1] + s * u[1]]
}

#[test]
fn a_strut_moves_about_its_instant_centre() {
    let strut = strut();
    let (pivot, joint) = (strut.lower.pivot, strut.lower.joint);
    // The rod turns about the mount across its own direction.
    let along = strut.mount - strut.seat;
    let centre = meet(
        [pivot.z, pivot.y],
        [joint.z - pivot.z, joint.y - pivot.y],
        [strut.mount.z, strut.mount.y],
        [along.y, -along.z],
    );
    let slope = (centre[1] + RADIUS) / (centre[0] - WHEEL.centre.z);
    let height = -WHEEL.centre.z * slope;
    let found = strut.roll_centre(0.0).unwrap();
    assert!((found - height).abs() < 1e-4, "{found} vs {height}");
    // Camber gain is one over the distance from the wheel to the instant centre.
    let gain = (strut.at(1e-4).unwrap().camber() - strut.at(-1e-4).unwrap().camber()) / 2e-4;
    let expected = 1.0 / (centre[0] - WHEEL.centre.z);
    assert!((gain / expected - 1.0).abs() < 5e-3, "{gain} vs {expected}");
}

#[test]
fn a_pressed_strut_stands_where_the_geometry_says() {
    let strut = strut();
    let (mut world, chassis) = bench();
    let corner = strut.insert(&mut world, chassis).unwrap();
    for force in [1800.0, 3000.0, 4200.0] {
        press(&mut world, &[(&corner, force)]);
        stands(&world, &corner, &strut, force);
    }
}

#[test]
fn a_trailing_arm_keeps_its_wheel_upright() {
    let trailing = trailing();
    for travel in [-0.06, 0.03, 0.06] {
        let stance = trailing.at(travel).unwrap();
        assert!(stance.camber().abs() < 1e-12 && stance.toe().abs() < 1e-12);
    }
    // Upright spring at 0.33 m and the wheel at 0.45 m from the hinge.
    let ratio = trailing.motion_ratio(0.0).unwrap();
    assert!((ratio - 0.33 / 0.45).abs() < 1e-6, "{ratio}");
    let (mut world, chassis) = bench();
    let corner = trailing.insert(&mut world, chassis).unwrap();
    for force in [1800.0, 4200.0] {
        press(&mut world, &[(&corner, force)]);
        stands(&world, &corner, &trailing, force);
    }
}

#[test]
fn a_solid_axle_rolls_about_its_side_rod() {
    let axle = solid();
    let roll = 0.03;
    let pose = axle.placed(0.0, roll).unwrap();
    // The point of the axle at the middle of the side rod stays in place.
    let middle = Vec3::new(-0.1, 0.05, 0.0);
    let moved = pose.transform_point(middle) - middle;
    assert!(moved.z.abs() < 2e-4, "{moved}");
    assert!(pose.transform_point(Vec3::ZERO).z.abs() > 1e-3);

    let (mut world, chassis) = bench();
    let [right, left] = axle.insert(&mut world, chassis).unwrap();
    press(&mut world, &[(&right, 3400.0), (&left, 3400.0)]);
    stands(&world, &right, &axle, 3400.0);
    stands(&world, &left, &axle, 3400.0);

    // One side up: both wheels lean by the same angle, which the springs,
    // closer together than the wheels, hold with their lever squared.
    let shift = 300.0;
    press(
        &mut world,
        &[(&right, 3000.0 + shift), (&left, 3000.0 - shift)],
    );
    let [a, b] = [&right, &left].map(|c| c.reading(&world).unwrap());
    assert!((a.camber + b.camber).abs() < 1e-6, "{a:?} {b:?}");
    let roll = (a.travel - b.travel) / (2.0 * WHEEL.centre.z);
    let lever = 0.48;
    // The loads act on the leaned axle: at the wheels below the side rod, and at
    // the feet of the springs above it, which also tilt.
    let centre = 0.05;
    let foot = axle.spring_axle.y - centre;
    let length = axle.spring_body.y - axle.spring_axle.y;
    let load = 3000.0;
    let wheels = WHEEL.centre.y - centre;
    let geometric = 2.0 * load * (wheels - foot - foot * foot / length);
    let stiffness = 2.0 * axle.coil.rate * lever * lever + geometric;
    let expected = 2.0 * shift * WHEEL.centre.z / stiffness;
    println!("roll {roll} vs {expected}");
    assert!(
        (roll / expected - 1.0).abs() < 0.005,
        "{roll} vs {expected}"
    );
    assert!((a.camber.abs() / roll - 1.0).abs() < 0.01);
}

#[test]
fn an_anti_roll_bar_adds_stiffness_only_in_roll() {
    let sides = [wishbone(), wishbone().mirrored()];
    let bar = AntiRollBar {
        bend: Vec3::new(-0.25, -0.02, 0.38),
        lever: Vec3::new(0.0, -0.02, 0.50),
        foot: Vec3::new(0.0, -0.115, 0.52),
        stiffness: 600.0,
        damping: 2.0,
        mass: 4.0,
    };
    let shift = 200.0;
    let mut opposite = Vec::new();
    for with in [false, true] {
        let (mut world, chassis) = bench();
        let corners = sides.map(|s| s.insert(&mut world, chassis).unwrap());
        let handle = with.then(|| {
            let ends = [&corners[0], &corners[1]];
            bar.insert(&mut world, ends).unwrap()
        });
        let travel = |world: &RigidWorld| {
            [&corners[0], &corners[1]].map(|c| c.reading(world).unwrap().travel)
        };
        press(&mut world, &[(&corners[0], 3200.0), (&corners[1], 3200.0)]);
        let together = travel(&world);
        let expected = 200.0 / RATES.rate;
        assert!((together[0] / expected - 1.0).abs() < 0.02, "{together:?}");
        assert!((together[0] - together[1]).abs() < 1e-7);
        if let Some(handle) = &handle {
            assert!(handle.reading(&world).unwrap().twist.abs() < 1e-5);
        }
        let [up, down] = [3000.0 + shift, 3000.0 - shift];
        press(&mut world, &[(&corners[0], up), (&corners[1], down)]);
        let [right, left] = travel(&world);
        let mut rate = 2.0 * shift / (right - left);
        if let Some(handle) = &handle {
            let r = handle.reading(&world).unwrap();
            assert!(r.gap < 1e-6);
            // Virtual work: what the bar adds at the wheels is its torque
            // times its twist per wheel travel.
            let ratio = r.twist.abs() / (0.5 * (right - left));
            let added = 0.5 * bar.stiffness * ratio * ratio;
            // Twist per travel by hand: the foot rises with the arm, 0.17 of its
            // 0.35 m, and the lever is 0.25 m long.
            let linkage = &sides[0];
            let lift = |z: Real| {
                let stance = linkage.at(z).unwrap();
                stance.upright.transform_point(linkage.lower.joint).y
            };
            let ball = (lift(1e-4) - lift(-1e-4)) / 2e-4;
            let hand = 2.0 * ball * (0.17 / 0.35) / 0.25;
            println!("twist per travel {ratio} vs {hand}, bar adds {added} N/m");
            assert!((ratio / hand - 1.0).abs() < 0.03, "{ratio} vs {hand}");
            rate -= added;
        }
        opposite.push(rate);
    }
    println!("wheel rate in roll without the bar's part: {opposite:?}");
    for rate in opposite {
        assert!((rate / RATES.rate - 1.0).abs() < 0.02, "{rate}");
    }
}

#[test]
fn mirrored_parts_stand_on_the_other_side() {
    let strut = strut();
    let [a, b] = [strut.at(0.04).unwrap(), strut.mirrored().at(0.04).unwrap()];
    assert!((a.camber() - b.camber()).abs() < 1e-12);
    assert!((a.centre - b.centre * Vec3::new(1.0, 1.0, -1.0)).length() < 1e-12);
}

/// Axle on leaf springs whose front half is a little shorter than the rear one.
fn leaf() -> LeafAxle {
    LeafAxle {
        eye: Vec3::new(0.55, 0.0, 0.45),
        seat: Vec3::new(0.0, 0.0, 0.45),
        shackle: [Vec3::new(-0.68, 0.12, 0.45), Vec3::new(-0.65, 0.0, 0.45)],
        bending: [1.0; 2],
        load: 0.0,
        twisting: 50.0,
        leaf_mass: 8.0,
        damper_body: Vec3::new(-0.1, 0.42, 0.35),
        damper_axle: Vec3::new(-0.05, -0.05, 0.4),
        damper: NO_COIL,
        axle_mass: 60.0,
        wheel: WHEEL,
    }
    .with_wheel_rates(RATES)
    .unwrap()
}

/// Ride, wind-up and roll stiffness of leaf springs: `k`, `k a b` a side with the
/// lengths `a` and `b` of the halves and the bending part of `k`, and `2 k s^2` with the springs `s` from the middle.
#[test]
fn leaf_springs_carry_and_hold_their_axle() {
    let spec = leaf();
    let (mut world, chassis) = bench();
    let axle = spec.insert(&mut world, chassis).unwrap();
    let [right, left] = &axle.corners;
    let travels = |world: &RigidWorld| [right, left].map(|c| c.reading(world).unwrap().travel);
    press(&mut world, &[(right, 3000.0), (left, 3000.0)]);
    let rest = travels(&world);
    println!("travel at rest {rest:?}");
    assert!(rest.iter().all(|z| z.abs() < 5e-4));

    press(&mut world, &[(right, 3400.0), (left, 3400.0)]);
    let [a, b] = travels(&world);
    println!("rate {} {}", 400.0 / (a - rest[0]), 400.0 / (b - rest[1]));
    assert!((400.0 / (a - rest[0]) / RATES.rate - 1.0).abs() < 0.02);
    assert!((a - b).abs() < 1e-5);

    press(&mut world, &[(right, 3200.0), (left, 2800.0)]);
    let [a, b] = travels(&world);
    let roll = (a - b) / (2.0 * WHEEL.centre.z);
    let stiffness = 2.0 * RATES.rate * 0.45 * 0.45 + spec.twisting;
    let expected = 2.0 * 200.0 * WHEEL.centre.z / stiffness;
    println!("roll {roll} vs {expected}");
    assert!((roll / expected - 1.0).abs() < 0.03);

    // A torque on the axle, as from braking.
    let torque = 400.0;
    let twist = SpatialVector::new(Vec3::ZERO, Vec3::Z * torque);
    world.scene.reset_body_forces(axle.axle).unwrap();
    world.scene.add_body_wrench(axle.axle, twist).unwrap();
    press(&mut world, &[(right, 3000.0), (left, 3000.0)]);
    let forward = world.scene.body_pose(axle.axle).unwrap().rotation * Vec3::X;
    let [front, rear] = spec.bending;
    let rate = RATES.rate + 3000.0 * (0.55 / 1.2) * (0.03 / 0.12) * (1.0 / 0.55 + 1.0 / 0.65);
    assert!(((front + rear) / (rate * 0.55 * 0.65) - 1.0).abs() < 1e-9);
    let expected = torque / (2.0 * (front + rear));
    println!("wind-up {} vs {expected}", forward.y.asin());
    assert!((forward.y.asin() / expected - 1.0).abs() < 0.03);
    for corner in &axle.corners {
        assert!(corner.reading(&world).unwrap().gap < 1e-6);
    }
}

/// Travel of a leaf spring under `load`, from the least energy of two stiff
/// halves with bending springs and a shackle of fixed length.
fn leaf_travel(spec: &LeafAxle, load: Real) -> Real {
    let front = spec.eye.x - spec.seat.x;
    let rear = spec.seat.x - spec.shackle[1].x;
    let hang = spec.shackle[0] - spec.shackle[1];
    let moment = spec.load * front * rear / (front + rear);
    let [soft, hard] = spec.bending;
    let bent = [-moment / soft, -moment / hard];
    let energy = |lift: Real| {
        let seat = [spec.eye.x - front * lift.cos(), front * lift.sin()];
        // Turn of the rear half that keeps the length of the shackle.
        let mut turn: Real = 0.0;
        for _ in 0..30 {
            let gap = |turn: Real| {
                let x = seat[0] - rear * turn.cos() - spec.shackle[0].x;
                let y = seat[1] - rear * turn.sin() - spec.shackle[0].y;
                x.hypot(y) - hang.length()
            };
            turn -= gap(turn) * 2e-6 / (gap(turn + 1e-6) - gap(turn - 1e-6));
        }
        // The axle takes the pitch that splits the bending.
        let pitch = (hard * (turn - bent[1]) + soft * (bent[0] - lift)) / (soft + hard);
        0.5 * soft * (pitch + lift - bent[0]).powi(2)
            + 0.5 * hard * (turn - pitch - bent[1]).powi(2)
            - load * seat[1]
    };
    let (mut low, mut high) = (-0.3, 0.3);
    for _ in 0..60 {
        let lift = 0.5 * (low + high);
        if energy(lift + 1e-5) > energy(lift - 1e-5) {
            high = lift;
        } else {
            low = lift;
        }
    }
    front * low.sin()
}

/// Half and one and a half times the load to which the spring was fitted.
#[test]
fn leaf_springs_keep_their_law_at_other_loads() {
    let spec = leaf();
    let (mut world, chassis) = bench();
    let axle = spec.insert(&mut world, chassis).unwrap();
    let [right, left] = &axle.corners;
    for load in [1500.0, 3000.0, 4500.0] {
        let mut found = [0.0; 2];
        let shifts = [-150.0, 150.0];
        for (z, shift) in found.iter_mut().zip(shifts) {
            press(&mut world, &[(right, load + shift), (left, load + shift)]);
            *z = right.reading(&world).unwrap().travel;
        }
        let expected = shifts.map(|shift| leaf_travel(&spec, load + shift));
        let [rate, wanted] = [found, expected].map(|z| 300.0 / (z[1] - z[0]));
        println!("load {load}: rate {rate:.0} vs {wanted:.0}, travel {found:?} vs {expected:?}");
        assert!((rate / wanted - 1.0).abs() < 0.01);
        assert!((found[0] - expected[0]).abs() < 5e-4);
    }
}

/// A swinging axle on leaf springs with bump rubbers goes on bit for bit from a saved state.
#[test]
fn a_saved_leaf_axle_goes_on_bit_for_bit() {
    let rubber = BumpRubber::through(0.06, [[0.3, 500.0], [0.7, 6000.0]]).unwrap();
    let spec = leaf();
    let build = || {
        let (mut world, chassis) = bench();
        let axle = spec.insert(&mut world, chassis).unwrap();
        for (corner, load) in axle.corners.iter().zip([9000.0, 2000.0]) {
            corner.set_rubber(&mut world, Some(rubber)).unwrap();
            let push = SpatialVector::new(Vec3::Y * load, Vec3::ZERO);
            world.scene.add_body_wrench(corner.wheel, push).unwrap();
        }
        (world, axle)
    };
    let (mut whole, axle) = build();
    let bits = |world: &RigidWorld| {
        let [q, qd] = [
            world.scene.state().joint_q.host(),
            world.scene.state().joint_qd.host(),
        ];
        let values = q.unwrap().iter().chain(qd.unwrap());
        values.map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    let force = |world: &RigidWorld| axle.corners[0].reading(world).unwrap().rubber_force;
    let mut largest: Real = 0.0;
    for _ in 0..6 {
        for _ in 0..20 {
            whole.step(STEP).unwrap();
            largest = largest.max(force(&whole));
        }
        let (mut again, _) = build();
        again.restore(&whole.save().unwrap()).unwrap();
        assert_eq!(bits(&again), bits(&whole));
        for _ in 0..20 {
            whole.step(STEP).unwrap();
            again.step(STEP).unwrap();
            largest = largest.max(force(&whole));
        }
        assert_eq!(bits(&again), bits(&whole));
        assert_eq!(force(&again), force(&whole));
    }
    assert!(largest > 500.0, "{largest}");
}
