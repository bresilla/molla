//! Strands coupled to rigid bodies: pins with reaction loads and fiber-collider contact.

use molla_geometry::convex_cut::ConvexCell;
use molla_math::{Mat3, Quat, Transform, Vec3};
use molla_sim::MassProperties;
use molla_sim::runtime::{BodyDesc, BodyHandle, BodyKind, ColliderDesc, ColliderGeometry};
use molla_solvers::coupling::{self, StrandRigid, box_cell};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::strands::{
    BodyPin, Bond, BondMaterial, Fiber, Pin, RigidCoupling, RigidProxy, StepConfig, StrandModel,
    step_coupled,
};

const DT: f64 = 1.0 / 240.0;
const G: f64 = 9.81;

fn rope_material() -> BondMaterial {
    BondMaterial {
        translation: Vec3::splat(1e-8),
        rotation: Vec3::splat(0.05),
        force_limit: Vec3::splat(1e7),
        torque_limit: Vec3::splat(1e7),
        damage_rate: 0.0,
        damping: 2.0,
    }
}

/// Rope of `count` prism fibers hanging straight down from `top`.
fn hanging_rope(top: Vec3, count: usize, length: f64) -> StrandModel {
    let down = Quat::from_rotation_arc(Vec3::Z, -Vec3::Y);
    let fibers: Vec<_> = (0..count)
        .map(|i| {
            let center = top - Vec3::Y * length * (i as f64 + 0.5);
            Fiber::new(
                i as u64,
                ConvexCell::prism(0.012, length, 8).unwrap(),
                1100.0,
                Transform::new(center, down),
            )
            .unwrap()
        })
        .collect();
    let bonds = (1..count)
        .map(|i| {
            let joint = top - Vec3::Y * length * i as f64;
            let anchors = [
                fibers[i - 1].rest.inverse_transform_point(joint),
                fibers[i].rest.inverse_transform_point(joint),
            ];
            Bond::new(
                i as u64,
                [&fibers[i - 1], &fibers[i]],
                anchors,
                rope_material(),
            )
            .unwrap()
        })
        .collect();
    StrandModel::new(fibers, bonds).unwrap()
}

fn rope_mass(model: &StrandModel) -> f64 {
    model.fibers().iter().map(|f| f.mass.mass).sum()
}

fn still_air() -> StepConfig {
    StepConfig {
        dt: DT,
        iterations: 24,
        air_damping: 0.0,
        ground_height: None,
        ..StepConfig::default()
    }
}

#[test]
fn rope_on_a_moving_body_pulls_with_its_weight_plus_inertia() {
    let top = Vec3::new(0.0, 2.0, 0.0);
    let mut model = hanging_rope(top, 6, 0.1);
    let mass = rope_mass(&model);
    let (amplitude, omega) = (0.05, std::f64::consts::TAU * 1.5);
    let at = |t: f64| {
        RigidProxy::kinematic(
            Transform::from_translation(top + Vec3::Y * amplitude * (omega * t).sin()),
            Vec3::Y * amplitude * omega * (omega * t).cos(),
            Vec3::ZERO,
            Vec::new(),
        )
    };
    let pin = BodyPin::at(&model.fibers()[0], 0, &at(0.0), top, 1e-8, None);
    let mut worst: f64 = 0.0;
    for step in 1..=480 {
        let t = step as f64 * DT;
        let mut coupling = RigidCoupling {
            bodies: vec![at(t)],
            pins: vec![pin],
            contact_margin: 0.0,
        };
        let report = step_coupled(&mut model, still_air(), &mut coupling).unwrap();
        if t > 0.5 {
            let accel = -amplitude * omega * omega * (omega * t).sin();
            let expected = -mass * (G + accel);
            let force = report.pins[0].force;
            worst = worst.max((force.y - expected).abs() / (mass * G));
            assert!(force.x.abs() + force.z.abs() < 1e-6 * mass * G, "{force:?}");
        }
    }
    println!(
        "moving body: worst pin force error {:.4}% of the rope weight",
        worst * 100.0
    );
    assert!(
        worst < 0.02,
        "pin force error {:.3}% of the rope weight",
        worst * 100.0
    );
}

fn free_body(world: &mut RigidWorld, pose: Transform, mass: f64, half: Vec3) -> BodyHandle {
    let s = half * 2.0;
    let inertia = Vec3::new(
        s.y * s.y + s.z * s.z,
        s.x * s.x + s.z * s.z,
        s.x * s.x + s.y * s.y,
    ) * (mass / 12.0);
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: molla_sim::BodyParams::new().with_pose(pose),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(inertia),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
    desc.parent = Some(body);
    desc.friction = 0.8;
    world.scene.insert_collider(desc).unwrap();
    body
}

#[test]
fn rope_and_dynamic_body_accelerate_together() {
    let mut world = RigidWorld::new().unwrap();
    let (body_mass, lift) = (2.0, 30.0);
    let half = Vec3::new(0.1, 0.05, 0.1);
    let top = Vec3::new(0.0, 2.0, 0.0);
    let body = free_body(
        &mut world,
        Transform::from_translation(top + Vec3::Y * half.y),
        body_mass,
        half,
    );
    assert_eq!(
        coupling::body_state(&world, body).unwrap().mass,
        body_mass,
        "the collider must not add mass"
    );
    coupling::add_wrench(&mut world, body, Vec3::Y * lift, Vec3::ZERO).unwrap();
    let mut model = hanging_rope(top, 6, 0.1);
    let mass = rope_mass(&model);
    let proxy = coupling::strand_proxy(&world, body).unwrap();
    let coupled = StrandRigid {
        bodies: vec![body],
        pins: vec![BodyPin::at(&model.fibers()[0], 0, &proxy, top, 1e-8, None)],
        contact_margin: 0.0,
        static_colliders: false,
    };
    let total = body_mass + mass;
    let accel = lift / total - G;
    let mut samples = Vec::new();
    for step in 1..=360 {
        let report = coupled.step(&mut world, &mut model, still_air()).unwrap();
        if step > 120 {
            let velocity = coupling::body_state(&world, body)
                .unwrap()
                .linear_velocity
                .y;
            samples.push((step as f64 * DT, velocity, report.pins[0].force.y));
        }
    }
    let (t0, v0, _) = samples[0];
    let (t1, v1, _) = *samples.last().unwrap();
    let measured = (v1 - v0) / (t1 - t0);
    let pull = samples.iter().map(|s| s.2).sum::<f64>() / samples.len() as f64;
    let expected = -mass * lift / total;
    println!(
        "two-way: body accel {measured:.4} vs {accel:.4} m/s^2, pin {pull:.5} vs {expected:.5} N"
    );
    assert!(
        (measured - accel).abs() < 0.01 * (accel + G),
        "body acceleration {measured:.4} vs {accel:.4} m/s^2"
    );
    assert!(
        (pull - expected).abs() < 0.01 * expected.abs(),
        "mean pin force {pull:.5} vs {expected:.5} N"
    );
}

const PLANKS: usize = 16;
const PITCH: f64 = 0.25;
const SPAN: f64 = 3.6;
const DECK_Y: f64 = 2.5;
const PLANK_HALF: Vec3 = Vec3::new(PITCH * 0.5, 0.01, 0.3);
const PLANK_DENSITY: f64 = 150.0;
const BOX_MASS: f64 = 5.0;
const BOX_HALF: Vec3 = Vec3::new(0.2, 0.1, 0.2);

/// Plank bridge pinned between two fixed decks, released from a V.
fn bridge() -> StrandModel {
    let half_span = SPAN * 0.5;
    let length = PLANKS as f64 * PITCH;
    let drop = ((length * 0.5).powi(2) - half_span.powi(2)).sqrt();
    let left = Vec3::new(-half_span, DECK_Y, 0.0);
    let right = Vec3::new(half_span, DECK_Y, 0.0);
    let bottom = Vec3::new(0.0, DECK_Y - drop, 0.0);
    let points: Vec<Vec3> = (0..=PLANKS)
        .map(|k| {
            let t = k as f64 / PLANKS as f64;
            if t <= 0.5 {
                left.lerp(bottom, 2.0 * t)
            } else {
                bottom.lerp(right, 2.0 * t - 1.0)
            }
        })
        .collect();
    let plank = box_cell(PLANK_HALF).unwrap();
    let deck = box_cell(Vec3::new(0.5, PLANK_HALF.y, PLANK_HALF.z)).unwrap();
    let decks = [left - Vec3::X * 0.5, right + Vec3::X * 0.5];
    let mut fibers = Vec::new();
    for (i, center) in decks.iter().enumerate() {
        let pose = Transform::from_translation(*center);
        let mut fiber = Fiber::new(i as u64, deck.clone(), PLANK_DENSITY, pose).unwrap();
        fiber.pin = Some(Pin {
            local_point: Vec3::ZERO,
            pose,
        });
        fibers.push(fiber);
    }
    for k in 0..PLANKS {
        let d = points[k + 1] - points[k];
        let pose = Transform::new(
            (points[k] + points[k + 1]) * 0.5,
            Quat::from_rotation_arc(Vec3::X, d.normalize()),
        );
        fibers.push(Fiber::new(2 + k as u64, plank.clone(), PLANK_DENSITY, pose).unwrap());
    }
    let material = BondMaterial {
        translation: Vec3::splat(1e-8),
        rotation: Vec3::new(1e-4, 1e-4, 1.0),
        force_limit: Vec3::splat(1e7),
        torque_limit: Vec3::splat(1e7),
        damage_rate: 0.0,
        damping: 1.5,
    };
    let chain: Vec<usize> = std::iter::once(0)
        .chain(2..2 + PLANKS)
        .chain(std::iter::once(1))
        .collect();
    let bonds = chain
        .windows(2)
        .enumerate()
        .map(|(n, pair)| {
            let (a, b) = (&fibers[pair[0]], &fibers[pair[1]]);
            let joint = points[n];
            let anchors = [
                a.rest.inverse_transform_point(joint),
                b.rest.inverse_transform_point(joint),
            ];
            Bond::new(n as u64, [a, b], anchors, material).unwrap()
        })
        .collect();
    StrandModel::new(fibers, bonds).unwrap()
}

/// Sag of an inextensible catenary of length `length` and weight `w` per metre between level
/// supports `span` apart, carrying the point load `load` at mid-span.
fn loaded_catenary_sag(span: f64, length: f64, w: f64, load: f64) -> f64 {
    let shape = |a: f64| {
        let u0 = (load / (2.0 * a * w)).asinh();
        (u0, span / (2.0 * a) + u0)
    };
    let (mut lo, mut hi) = (1e-6 * span, 1e6 * span);
    for _ in 0..300 {
        let a = (lo * hi).sqrt();
        let (u0, u1) = shape(a);
        if a * (u1.sinh() - u0.sinh()) > 0.5 * length {
            lo = a;
        } else {
            hi = a;
        }
    }
    let a = (lo * hi).sqrt();
    let (u0, u1) = shape(a);
    a * (u1.cosh() - u0.cosh())
}

fn hinges(model: &StrandModel) -> Vec<Vec3> {
    model
        .bonds()
        .iter()
        .map(|b| {
            model
                .fiber(b.fibers[0])
                .unwrap()
                .motion
                .pose
                .transform_point(b.anchors[0])
        })
        .collect()
}

#[test]
fn plank_bridge_carries_a_box_with_the_loaded_catenary_sag() {
    let mut world = RigidWorld::new().unwrap();
    let mut model = bridge();
    let config = StepConfig {
        dt: DT,
        iterations: 32,
        air_damping: 1.0,
        ground_height: None,
        ..StepConfig::default()
    };
    for _ in 0..480 {
        molla_solvers::strands::step_cpu(&mut model, config).unwrap();
    }
    let lowest = hinges(&model)
        .iter()
        .map(|p| p.y)
        .fold(f64::INFINITY, f64::min);
    let body = free_body(
        &mut world,
        Transform::from_translation(Vec3::new(0.0, lowest + BOX_HALF.y + 0.1, 0.0)),
        BOX_MASS,
        BOX_HALF,
    );
    let coupled = StrandRigid {
        bodies: vec![body],
        pins: Vec::new(),
        contact_margin: 0.005,
        static_colliders: false,
    };
    let steps = 2400;
    let mut support = Vec::new();
    for step in 0..steps {
        let report = coupled.step(&mut world, &mut model, config).unwrap();
        if step >= steps - 240 {
            support.push(report.bodies[0].linear_impulse.y / DT);
        }
    }
    let planks: f64 = model.fibers()[2..].iter().map(|f| f.mass.mass).sum();
    let length = PLANKS as f64 * PITCH;
    let expected = loaded_catenary_sag(SPAN, length, planks * G / length, BOX_MASS * G);
    let unloaded = loaded_catenary_sag(SPAN, length, planks * G / length, 0.0);
    assert!(
        expected / unloaded - 1.0 > 0.08,
        "the box must change the estimate: {expected} vs {unloaded}"
    );
    let lowest = hinges(&model)
        .iter()
        .map(|p| p.y)
        .fold(f64::INFINITY, f64::min);
    let sag = DECK_Y - lowest;
    let held = support.iter().sum::<f64>() / support.len() as f64;
    let speed = coupling::body_state(&world, body)
        .unwrap()
        .linear_velocity
        .length();
    let report = coupled.step(&mut world, &mut model, config).unwrap();
    let bonds = &report.step.bond_loads;
    let left = bonds.first().unwrap().1;
    let last_plank = model
        .fiber(model.bonds().last().unwrap().fibers[0])
        .unwrap();
    let right = -(last_plank.motion.pose.rotation * bonds.last().unwrap().1);
    let lift = left.y + right.y;
    println!(
        "bridge: sag {sag:.4} m, loaded catenary {expected:.4} m ({:+.2}%), unloaded {unloaded:.4} m; \
         box held {held:.3} of {:.3} N; decks {lift:.2} of {:.2} N; box speed {speed:.4} m/s",
        100.0 * (sag / expected - 1.0),
        BOX_MASS * G,
        (planks + BOX_MASS) * G
    );
    assert!(
        (sag / expected - 1.0).abs() < 0.05,
        "sag {sag:.4} m vs loaded catenary {expected:.4} m (unloaded {unloaded:.4} m)"
    );
    assert!(
        (held / (BOX_MASS * G) - 1.0).abs() < 0.02,
        "bridge holds {held:.3} N of the box's {:.3} N",
        BOX_MASS * G
    );
    assert!(speed < 0.05, "box still moves at {speed} m/s");
    assert!(
        (lift / ((planks + BOX_MASS) * G) - 1.0).abs() < 0.02,
        "decks carry {lift:.2} N of {:.2} N",
        (planks + BOX_MASS) * G
    );
}

#[test]
fn rope_drapes_over_a_static_cylinder_without_passing_through() {
    let mut world = RigidWorld::new().unwrap();
    let fixed = world
        .scene
        .insert_body(BodyDesc {
            kind: BodyKind::Fixed,
            params: molla_sim::BodyParams::new().with_pose(Transform::new(
                Vec3::new(0.0, 1.0, 0.0),
                Quat::from_rotation_x(std::f64::consts::FRAC_PI_2),
            )),
            ..Default::default()
        })
        .unwrap();
    let mut desc = ColliderDesc::new(ColliderGeometry::Cylinder {
        half_height: 0.3,
        radius: 0.15,
    });
    desc.parent = Some(fixed);
    desc.friction = 0.6;
    world.scene.insert_collider(desc).unwrap();
    let flat = Quat::from_rotation_arc(Vec3::Z, Vec3::X);
    let count = 16;
    let length = 0.06;
    let fibers: Vec<_> = (0..count)
        .map(|i| {
            let x = (i as f64 + 0.5 - count as f64 * 0.5) * length;
            Fiber::new(
                i as u64,
                ConvexCell::prism(0.01, length, 8).unwrap(),
                1100.0,
                Transform::new(Vec3::new(x, 1.25, 0.0), flat),
            )
            .unwrap()
        })
        .collect();
    let bonds = (1..count)
        .map(|i| {
            let joint = Vec3::new((i as f64 - count as f64 * 0.5) * length, 1.25, 0.0);
            let anchors = [
                fibers[i - 1].rest.inverse_transform_point(joint),
                fibers[i].rest.inverse_transform_point(joint),
            ];
            Bond::new(
                i as u64,
                [&fibers[i - 1], &fibers[i]],
                anchors,
                BondMaterial {
                    rotation: Vec3::splat(20.0),
                    ..rope_material()
                },
            )
            .unwrap()
        })
        .collect();
    let mut model = StrandModel::new(fibers, bonds).unwrap();
    let coupled = StrandRigid {
        bodies: Vec::new(),
        pins: Vec::new(),
        contact_margin: 0.005,
        static_colliders: true,
    };
    let config = StepConfig {
        air_damping: 0.5,
        ..still_air()
    };
    let mut deepest: f64 = 0.0;
    for _ in 0..480 {
        let report = coupled.step(&mut world, &mut model, config).unwrap();
        assert!(report.step.broken_bonds.is_empty());
        for fiber in model.fibers() {
            for v in fiber.shape.vertices() {
                let p = fiber.motion.pose.transform_point(*v);
                let radial = Vec3::new(p.x, p.y - 1.0, 0.0).length();
                if p.z.abs() < 0.29 {
                    deepest = deepest.max(0.15 - radial);
                }
            }
        }
    }
    let middle = &model.fibers()[count / 2];
    println!(
        "drape: deepest {:.3} mm, middle fiber at {:.4} m",
        deepest * 1e3,
        middle.center().y
    );
    assert!(
        deepest < 0.003,
        "rope sinks {:.2} mm into the cylinder",
        deepest * 1e3
    );
    assert!(
        (middle.center().y - (1.0 + 0.15 + 0.01)).abs() < 0.01,
        "rope rests at {:.4} m",
        middle.center().y
    );
    let ends = [&model.fibers()[0], &model.fibers()[count - 1]];
    assert!(
        ends.iter().all(|f| f.center().y < 1.05),
        "both ends hang down"
    );
}

#[test]
fn rope_dropped_on_a_plane_collider_rests_on_it() {
    let mut world = RigidWorld::new().unwrap();
    let mut desc = ColliderDesc::new(ColliderGeometry::Plane { normal: Vec3::Y });
    desc.pose = Transform::from_translation(Vec3::new(0.0, 0.2, 0.0));
    desc.friction = 0.8;
    world.scene.insert_collider(desc).unwrap();
    let flat = Quat::from_rotation_arc(Vec3::Z, Vec3::X);
    let (count, length, radius) = (10, 0.06, 0.012);
    let fibers: Vec<_> = (0..count)
        .map(|i| {
            let x = (i as f64 + 0.5) * length;
            Fiber::new(
                i as u64,
                ConvexCell::prism(radius, length, 8).unwrap(),
                1100.0,
                Transform::new(Vec3::new(x, 0.5, 0.0), flat),
            )
            .unwrap()
        })
        .collect();
    let bonds = (1..count)
        .map(|i| {
            let joint = Vec3::new(i as f64 * length, 0.5, 0.0);
            let anchors = [
                fibers[i - 1].rest.inverse_transform_point(joint),
                fibers[i].rest.inverse_transform_point(joint),
            ];
            Bond::new(
                i as u64,
                [&fibers[i - 1], &fibers[i]],
                anchors,
                rope_material(),
            )
            .unwrap()
        })
        .collect();
    let mut model = StrandModel::new(fibers, bonds).unwrap();
    let coupled = StrandRigid {
        bodies: Vec::new(),
        pins: Vec::new(),
        contact_margin: 0.005,
        static_colliders: true,
    };
    let mut lowest = f64::INFINITY;
    for _ in 0..480 {
        coupled.step(&mut world, &mut model, still_air()).unwrap();
        for fiber in model.fibers() {
            for v in fiber.shape.vertices() {
                lowest = lowest.min(fiber.motion.pose.transform_point(*v).y);
            }
        }
    }
    let rest: f64 = model.fibers().iter().map(|f| f.center().y).sum::<f64>() / count as f64;
    let speed = model
        .fibers()
        .iter()
        .map(|f| f.motion.linear_velocity.length())
        .fold(0.0, f64::max);
    println!("plane: lowest vertex {lowest:.5} m, rope centre {rest:.5} m, speed {speed:.2e} m/s");
    assert!(
        lowest > 0.2 - 1e-3,
        "rope sank to {lowest} below the plane at 0.2"
    );
    assert!((rest - (0.2 + radius)).abs() < 2e-3, "rope rests at {rest}");
    assert!(speed < 1e-2, "rope still moves at {speed} m/s");
}

#[test]
fn bodies_resting_on_a_pinned_plank_do_not_sink() {
    let mut world = RigidWorld::new().unwrap();
    let plank_half = Vec3::new(0.6, 0.025, 0.4);
    let pose = Transform::from_translation(Vec3::new(0.0, 1.0, 0.0));
    let mut plank = Fiber::new(0, box_cell(plank_half).unwrap(), 500.0, pose).unwrap();
    plank.pin = Some(Pin {
        local_point: Vec3::ZERO,
        pose,
    });
    let mut model = StrandModel::new(vec![plank], Vec::new()).unwrap();
    let top = 1.0 + plank_half.y;
    let half = Vec3::new(0.15, 0.1, 0.15);
    let block = free_body(
        &mut world,
        Transform::from_translation(Vec3::new(-0.3, top + half.y + 0.002, 0.0)),
        5.0,
        half,
    );
    let ball =
        world
            .scene
            .insert_body(BodyDesc {
                params: molla_sim::BodyParams::new().with_pose(Transform::from_translation(
                    Vec3::new(0.3, top + 0.122, 0.0),
                )),
                additional_mass: Some(MassProperties {
                    mass: 3.0,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::from_diagonal(Vec3::splat(0.4 * 3.0 * 0.12 * 0.12)),
                }),
                ..Default::default()
            })
            .unwrap();
    let mut desc = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.12 });
    desc.parent = Some(ball);
    world.scene.insert_collider(desc).unwrap();
    let coupled = StrandRigid {
        bodies: vec![block, ball],
        pins: Vec::new(),
        contact_margin: 0.005,
        static_colliders: false,
    };
    let config = StepConfig {
        dt: DT,
        iterations: 16,
        ground_height: None,
        ..StepConfig::default()
    };
    let heights =
        |world: &RigidWorld| [block, ball].map(|b| coupling::body_state(world, b).unwrap().com().y);
    let mut deepest: f64 = 0.0;
    let mut settled = [0.0; 2];
    for step in 0..480 {
        coupled.step(&mut world, &mut model, config).unwrap();
        let [block_y, ball_y] = heights(&world);
        deepest = deepest
            .max(top - (block_y - half.y))
            .max(top - (ball_y - 0.12));
        if step == 239 {
            settled = [block_y, ball_y];
        }
    }
    let now = heights(&world);
    let drift = (now[0] - settled[0]).abs().max((now[1] - settled[1]).abs());
    println!(
        "resting: deepest sink {:.3} mm, drift over the last second {:.4} mm",
        deepest * 1000.0,
        drift * 1000.0
    );
    assert!(
        deepest < 1e-3,
        "bodies sank {:.1} mm into the plank",
        deepest * 1000.0
    );
    assert!(drift < 1e-4, "bodies drift {:.3} mm", drift * 1000.0);
}
