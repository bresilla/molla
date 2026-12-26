use molla_math::{Mat3, Quat, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry};
use molla_sim::{BodyParams, ColliderMass, MassProperties};
use molla_solvers::rigid_world::RigidWorld;

const G: f64 = 9.81;
const RATE: f64 = 720.0;
const HALF: Vec3 = Vec3::new(0.16, 0.14, 0.24);
const MASS: f64 = 11.0;

fn world(restitution: f64, friction: f64) -> RigidWorld {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(-Vec3::Y * G).unwrap();
    world.solver.substeps = 1;
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(5.0, 0.5, 5.0),
    });
    ground.pose = Transform::from_translation(-Vec3::Y * 0.5);
    ground.friction = friction;
    ground.restitution = restitution;
    world.scene.insert_collider(ground).unwrap();
    world
}

fn body(
    world: &mut RigidWorld,
    geometry: ColliderGeometry,
    inertia: Mat3,
    pose: Transform,
    restitution: f64,
    friction: f64,
) -> BodyHandle {
    let b = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(pose),
            additional_mass: Some(MassProperties {
                mass: MASS,
                local_com: Vec3::ZERO,
                inertia,
            }),
            ..Default::default()
        })
        .unwrap();
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(b);
    desc.mass = ColliderMass::Mass(0.0);
    desc.friction = friction;
    desc.restitution = restitution;
    world.scene.insert_collider(desc).unwrap();
    b
}

fn solid_box() -> Mat3 {
    let s = HALF * 2.0;
    Mat3::from_diagonal(
        Vec3::new(
            s.y * s.y + s.z * s.z,
            s.x * s.x + s.z * s.z,
            s.x * s.x + s.y * s.y,
        ) * (MASS / 12.0),
    )
}

fn energy(world: &RigidWorld, b: BodyHandle, inertia: Mat3) -> f64 {
    let pose = world.scene.body_pose(b).unwrap();
    let v = world.scene.body_velocity(b).unwrap();
    let local = pose.rotation.inverse() * v.angular;
    0.5 * MASS * v.linear.length_squared()
        + 0.5 * local.dot(inertia * local)
        + MASS * G * pose.position.y
}

/// Height and vertical speed of each of `corners` of body `b`.
fn corners(world: &RigidWorld, b: BodyHandle, corners: &[Vec3]) -> Vec<(f64, f64)> {
    let pose = world.scene.body_pose(b).unwrap();
    let v = world.scene.body_velocity(b).unwrap();
    corners
        .iter()
        .map(|c| {
            let r = pose.rotation * *c;
            (pose.position.y + r.y, (v.linear + v.angular.cross(r)).y)
        })
        .collect()
}

fn box_corners() -> Vec<Vec3> {
    box_corners_of(HALF)
}

fn box_corners_of(half: Vec3) -> Vec<Vec3> {
    (0..8)
        .map(|i| {
            Vec3::new(
                if i & 1 == 0 { -half.x } else { half.x },
                if i & 2 == 0 { -half.y } else { half.y },
                if i & 4 == 0 { -half.z } else { half.z },
            )
        })
        .collect()
}

/// Landings of a box released at rest with its centre 0.8 m up: per corner that goes under
/// faster than the onset speed, its closing speed then and one substep later, and its depth then;
/// also the deepest any corner reaches and the largest energy rise over a landing.
struct Landing {
    hits: Vec<(f64, f64, f64)>,
    deepest: f64,
    rise: f64,
}

fn land(rotation: Quat, restitution: f64) -> Landing {
    let mut world = world(restitution, 0.6);
    let inertia = solid_box();
    let geometry = ColliderGeometry::Cuboid { half_extents: HALF };
    let pose = Transform::new(Vec3::Y * 0.8, rotation);
    let b = body(&mut world, geometry, inertia, pose, restitution, 0.6);
    let points = box_corners();
    let mut energies = vec![energy(&world, b, inertia)];
    let mut before = corners(&world, b, &points);
    let mut pending: Vec<(usize, f64, f64)> = Vec::new();
    let (mut hits, mut deepest, mut rise) = (Vec::new(), 0.0f64, f64::NEG_INFINITY);
    for _ in 0..(1.5 * RATE) as usize {
        world.step(1.0 / RATE).unwrap();
        energies.push(energy(&world, b, inertia));
        let now = corners(&world, b, &points);
        let n = energies.len();
        for (corner, close, depth) in pending.drain(..) {
            hits.push((close, -now[corner].1, depth));
            rise = rise.max(energies[n - 1] - energies[n - 3]);
        }
        for (corner, (&(y0, _), &(y, vy))) in before.iter().zip(&now).enumerate() {
            deepest = deepest.max(-y);
            if y <= 0.0 && y0 > 0.0 && vy < -0.2 {
                pending.push((corner, -vy, -y));
            }
        }
        before = now;
    }
    Landing {
        hits,
        deepest,
        rise,
    }
}

#[test]
fn a_box_tipping_onto_its_far_edge_meets_each_corner_with_an_impact() {
    let h = 1.0 / RATE;
    for rotation in [
        Quat::from_rotation_x(0.5),
        Quat::from_rotation_x(0.3) * Quat::from_rotation_z(0.02),
    ] {
        for restitution in [0.0, 0.5] {
            let landing = land(rotation, restitution);
            assert!(landing.hits.len() >= 3, "{:?}", landing.hits);
            for &(close, after, depth) in &landing.hits {
                assert!(
                    after < 0.2,
                    "{close} m/s left {after} m/s: {:?}",
                    landing.hits
                );
                assert!(
                    (-after - restitution * close).abs() <= 0.1 * close + 0.02,
                    "{close} m/s came back at {} m/s: {:?}",
                    -after,
                    landing.hits
                );
                assert!(depth <= close * h + 1e-4, "{depth} m at {close} m/s");
            }
            let fastest = landing.hits.iter().map(|h| h.0).fold(0.0, f64::max);
            assert!(
                landing.deepest <= fastest * h + 1e-4,
                "{} m",
                landing.deepest
            );
            let drift = 2.0 * MASS * G * G * h * h;
            assert!(
                landing.rise <= drift,
                "{restitution}: rose {} J",
                landing.rise
            );
        }
    }
}

#[test]
fn a_box_dropped_flat_lands_on_all_corners_at_once() {
    for restitution in [0.0, 0.5] {
        let landing = land(Quat::IDENTITY, restitution);
        assert!(!landing.hits.is_empty());
        for &(_, after, _) in &landing.hits {
            assert!(after < 0.02, "{:?}", landing.hits);
        }
        assert!(landing.rise <= 2.0 * MASS * G * G / (RATE * RATE));
    }
}

/// Regular prism of `sides` sides of circumradius `radius` and half width `width`, its axis along Z.
fn prism(sides: usize, radius: f64, width: f64) -> Vec<Vec3> {
    (0..sides)
        .flat_map(|k| {
            let a = std::f64::consts::TAU * (k as f64 + 0.5) / sides as f64;
            let (s, c) = a.sin_cos();
            [-width, width].map(|z| Vec3::new(radius * s, -radius * c, z))
        })
        .collect()
}

#[test]
fn a_rolling_prism_loses_the_rimless_wheel_share_at_each_corner() {
    let (sides, radius) = (8, 0.2);
    let mut world = world(0.0, 1.0);
    let points = prism(sides, radius, 0.1);
    let central = 0.5 * MASS * radius * radius;
    let inertia = Mat3::from_diagonal(Vec3::new(central, central, central));
    let apothem = radius * (std::f64::consts::PI / sides as f64).cos();
    let b = body(
        &mut world,
        ColliderGeometry::ConvexHull(points.clone()),
        inertia,
        Transform::from_translation(Vec3::Y * apothem),
        0.0,
        1.0,
    );
    let spin = 6.0;
    assert!(
        spin * spin * radius < G,
        "the prism must not leave the ground between corners"
    );
    world
        .scene
        .set_body_velocity(
            b,
            SpatialVector::new(Vec3::X * spin * apothem, -Vec3::Z * spin),
        )
        .unwrap();
    let mut before = corners(&world, b, &points);
    let mut last = energy(&world, b, inertia);
    let mut rates = Vec::new();
    let mut landed = None;
    for step in 0..(1.0 * RATE) as usize {
        let rate = world.scene.body_velocity(b).unwrap().angular.z;
        world.step(1.0 / RATE).unwrap();
        let now = corners(&world, b, &points);
        if let Some((at, previous)) = landed
            && step == at + 2
        {
            rates.push(world.scene.body_velocity(b).unwrap().angular.z / previous);
            landed = None;
        }
        if before
            .iter()
            .zip(&now)
            .any(|(&(y0, _), &(y, vy))| y <= 0.0 && y0 > 0.0 && vy < -0.2)
        {
            landed = Some((step, rate));
        }
        let e = energy(&world, b, inertia);
        assert!(
            e <= last + MASS * G * G / (RATE * RATE),
            "energy rose at {step}: {last} -> {e}"
        );
        last = e;
        before = now;
    }
    let turn = std::f64::consts::TAU / sides as f64;
    let expected =
        (central + MASS * radius * radius * turn.cos()) / (central + MASS * radius * radius);
    assert!(rates.len() >= 4, "{rates:?}");
    // Landings after the first, which starts from a face.
    for ratio in &rates[1..] {
        assert!(
            (ratio / expected - 1.0).abs() < 0.03,
            "{ratio} vs {expected}: {rates:?}"
        );
    }
}

#[test]
fn a_fine_prism_tipping_onto_its_cap_meets_the_far_rim_with_an_impact() {
    let (sides, radius, width) = (64, 0.2, 0.05);
    let mut world = world(0.0, 0.8);
    let points = prism(sides, radius, width);
    let inertia = Mat3::from_diagonal(Vec3::new(0.25, 0.25, 0.5) * (MASS * radius * radius));
    let tilt = Quat::from_rotation_x(-std::f64::consts::FRAC_PI_2 + 0.6);
    let low = points
        .iter()
        .map(|p| (tilt * *p).y)
        .fold(f64::INFINITY, f64::min);
    let b = body(
        &mut world,
        ColliderGeometry::ConvexHull(points.clone()),
        inertia,
        Transform::new(Vec3::Y * (1e-4 - low), tilt),
        0.0,
        0.8,
    );
    let mut before = corners(&world, b, &points);
    let mut pending: Vec<(usize, f64)> = Vec::new();
    let mut far = Vec::new();
    for _ in 0..RATE as usize {
        world.step(1.0 / RATE).unwrap();
        let now = corners(&world, b, &points);
        for (corner, close) in pending.drain(..) {
            far.push((close, -now[corner].1));
        }
        for (corner, (&(y0, _), &(y, vy))) in before.iter().zip(&now).enumerate() {
            if y <= 0.0 && y0 > 0.0 && vy < -0.2 {
                pending.push((corner, -vy));
            }
        }
        before = now;
    }
    assert!(!far.is_empty(), "the cap never landed");
    for &(close, after) in &far {
        assert!(after < 0.2, "{close} m/s left {after} m/s: {far:?}");
    }
}

#[test]
fn a_plank_landing_on_its_far_edge_keeps_the_near_edge_out_of_the_ground() {
    let half = Vec3::new(0.3, 0.05, 0.3);
    let s = half * 2.0;
    let inertia = Mat3::from_diagonal(
        Vec3::new(
            s.y * s.y + s.z * s.z,
            s.x * s.x + s.z * s.z,
            s.x * s.x + s.y * s.y,
        ) * (MASS / 12.0),
    );
    let tilt = Quat::from_rotation_z(0.005);
    let low = (tilt * Vec3::new(-half.x, -half.y, 0.0)).y;
    let points = box_corners_of(half);
    let near: Vec<usize> = (0..8)
        .filter(|&i| points[i].x < 0.0 && points[i].y < 0.0)
        .collect();
    let far: Vec<usize> = (0..8)
        .filter(|&i| points[i].x > 0.0 && points[i].y < 0.0)
        .collect();
    // Near edge 0.5 mm in the ground, then 0.5 mm above it.
    for sunk in [5e-4, -5e-4] {
        let mut world = world(0.0, 0.6);
        let b = body(
            &mut world,
            ColliderGeometry::Cuboid { half_extents: half },
            inertia,
            Transform::new(Vec3::Y * (sunk - low), tilt),
            0.0,
            0.6,
        );
        world.step(1.0 / RATE).unwrap();
        // Near edge rising at 0.05 m/s, far edge falling at 2 m/s.
        let spin = -2.05 / (2.0 * half.x);
        world
            .scene
            .set_body_velocity(
                b,
                SpatialVector::new(Vec3::Y * (0.05 + spin * half.x), Vec3::Z * spin),
            )
            .unwrap();
        let (mut landed, mut reached) = (false, false);
        for step in 0..12 {
            let before = corners(&world, b, &points);
            world.step(1.0 / RATE).unwrap();
            let now = corners(&world, b, &points);
            landed |= far.iter().any(|&i| now[i].0 <= 0.0 && before[i].0 > 0.0);
            if !landed {
                continue;
            }
            for &i in &near {
                reached |= now[i].0 <= 0.0;
                assert!(
                    before[i].0 > 0.0 || -now[i].1 < 0.2,
                    "{sunk}: near corner closes at {} m/s at {step}",
                    -now[i].1
                );
            }
        }
        assert!(landed, "{sunk}: the far edge never landed");
        assert!(reached, "{sunk}: the near edge stopped above the ground");
    }
}

/// Near-edge slip of a box on the floor struck low on its near face by a frictionless ball that
/// has its mass and stays with it, the near edge pressed and sliding, the far edge lifting.
#[allow(clippy::too_many_arguments)]
fn struck_slip(
    m: f64,
    inertia: f64,
    w: f64,
    h: f64,
    a: f64,
    mu: f64,
    u: f64,
    v0: SpatialVector,
) -> f64 {
    let (vx0, vy0, spin0) = (v0.linear.x, v0.linear.y, v0.angular.z);
    let lever = (w + mu * h) * m;
    let rows = [
        [2.0 * m, mu * m * w - m * a, m * vx0 + m * u + mu * m * vy0],
        [
            -a * m,
            inertia + a * a * m + lever * w,
            inertia * spin0 - a * m * u + lever * vy0,
        ],
    ];
    let det = rows[0][0] * rows[1][1] - rows[0][1] * rows[1][0];
    let vx = (rows[0][2] * rows[1][1] - rows[0][1] * rows[1][2]) / det;
    let spin = (rows[0][0] * rows[1][2] - rows[1][0] * rows[0][2]) / det;
    assert!(m * (w * spin - vy0) > 0.0, "the near edge must be pressed");
    vx + h * spin
}

#[test]
fn a_box_struck_low_slides_on_its_pressed_edge_with_friction_also_when_it_was_lifting() {
    let half = Vec3::splat(0.15);
    let inertia = MASS * (half.x * half.x + half.y * half.y) / 3.0;
    let (mu, radius, height, speed) = (0.9, 0.015, 0.02, 1.0);
    let near: Vec<Vec3> = box_corners_of(half)
        .into_iter()
        .filter(|c| c.x < 0.0 && c.y < 0.0)
        .collect();
    // Resting, then with the near edge lifting at 2 cm/s about the far edge.
    let mut slips = Vec::new();
    for lifting in [0.0, 0.02] {
        let mut world = world(0.0, mu);
        let b = body(
            &mut world,
            ColliderGeometry::Cuboid { half_extents: half },
            Mat3::from_diagonal(Vec3::splat(inertia)),
            Transform::from_translation(Vec3::Y * (half.y - 5e-4)),
            0.0,
            mu,
        );
        let ball = world
            .scene
            .insert_body(BodyDesc {
                params: BodyParams::new()
                    .with_pose(Transform::from_translation(Vec3::new(-1.0, radius, 0.0))),
                additional_mass: Some(MassProperties {
                    mass: MASS,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::from_diagonal(Vec3::splat(0.4 * MASS * radius * radius)),
                }),
                ..Default::default()
            })
            .unwrap();
        let mut desc = ColliderDesc::new(ColliderGeometry::Ball { radius });
        desc.parent = Some(ball);
        desc.mass = ColliderMass::Mass(0.0);
        desc.friction = 0.0;
        desc.restitution = 0.0;
        desc.contact_material.friction_combine = molla_sim::CoefficientCombineRule::Min;
        world.scene.insert_collider(desc).unwrap();
        for _ in 0..(RATE / 4.0) as usize {
            world.step(1.0 / RATE).unwrap();
        }
        let rest = world.scene.body_pose(b).unwrap();
        let spin = -lifting / (2.0 * half.x);
        let v0 = SpatialVector::new(
            Vec3::new(-spin * half.y, -spin * half.x, 0.0),
            Vec3::Z * spin,
        );
        world.scene.set_body_velocity(b, v0).unwrap();
        let at = Vec3::new(rest.position.x - half.x - radius + 1e-4, height, 0.0);
        world
            .scene
            .set_body_pose(ball, Transform::from_translation(at))
            .unwrap();
        world
            .scene
            .set_body_velocity(ball, SpatialVector::new(Vec3::X * speed, Vec3::ZERO))
            .unwrap();
        world.step(1.0 / RATE).unwrap();
        let (pose, v) = (
            world.scene.body_pose(b).unwrap(),
            world.scene.body_velocity(b).unwrap(),
        );
        let slip = near
            .iter()
            .map(|c| (v.linear + v.angular.cross(pose.rotation * *c)).x)
            .sum::<f64>()
            / near.len() as f64;
        let expected = struck_slip(
            MASS,
            inertia,
            half.x,
            half.y,
            height - rest.position.y,
            mu,
            speed,
            v0,
        );
        slips.push((lifting, slip, expected));
    }
    assert!(
        slips
            .iter()
            .all(|&(_, slip, expected)| (slip - expected).abs() <= 0.05 * expected),
        "near edge slip against the closed form, per lifting speed: {slips:?}"
    );
}
