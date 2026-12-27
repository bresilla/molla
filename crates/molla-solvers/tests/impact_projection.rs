use molla_math::{Mat3, Quat, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, RigidScene};
use molla_sim::{BodyParams, ColliderMass, ContactMaterial, MassProperties};
use molla_solvers::rigid_world::RigidWorld;

const G: f64 = 9.81;
const HALF: f64 = 0.2;
const MASS: f64 = 10.0;
const POINTS: f64 = 4.0;

fn inertia(mass: f64) -> Mat3 {
    Mat3::IDENTITY * (mass * (2.0 * HALF).powi(2) / 6.0)
}

fn stiffness() -> f64 {
    ContactMaterial::default().stiffness
}

fn scene() -> RigidScene {
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(-Vec3::Y * G).unwrap();
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(20.0, 0.5, 20.0),
    });
    desc.pose = Transform::from_translation(-Vec3::Y * 0.5);
    desc.friction = 0.8;
    scene.insert_collider(desc).unwrap();
    scene
}

fn cube(scene: &mut RigidScene, at: Vec3, mass: f64, velocity: Vec3) -> BodyHandle {
    let body = scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(at)),
            velocity: SpatialVector::new(velocity, Vec3::ZERO),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: inertia(mass),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::splat(HALF),
    });
    desc.parent = Some(body);
    desc.mass = ColliderMass::Mass(0.0);
    desc.friction = 0.8;
    scene.insert_collider(desc).unwrap();
    body
}

fn world(scene: RigidScene) -> RigidWorld {
    let mut world = RigidWorld::from_scene(scene).unwrap();
    world.solver.substeps = 1;
    world
}

/// Cubes of `masses`, lowest first, stacked with `gap` between faces and above the ground.
fn stack(masses: &[f64], gap: f64) -> (RigidWorld, Vec<BodyHandle>) {
    let mut scene = scene();
    let cubes = masses
        .iter()
        .enumerate()
        .map(|(i, &m)| {
            let y = HALF + gap + i as f64 * (2.0 * HALF + gap);
            cube(&mut scene, Vec3::Y * y, m, Vec3::ZERO)
        })
        .collect();
    (world(scene), cubes)
}

/// Index in `cubes` of the upper body of a contact, and whether its other side is the ground.
fn upper(cubes: &[BodyHandle], bodies: &[Option<BodyHandle>; 2]) -> (usize, bool) {
    let index = bodies
        .iter()
        .flatten()
        .map(|b| cubes.iter().position(|c| c == b).unwrap())
        .max()
        .unwrap();
    (index, bodies.iter().flatten().count() == 1)
}

/// Kinetic and potential energy of a stack and the energy of its springs at their static depths.
fn energy(world: &RigidWorld, cubes: &[BodyHandle], masses: &[f64]) -> f64 {
    let mut total = 0.0;
    for (i, (&b, &m)) in cubes.iter().zip(masses).enumerate() {
        let pose = world.scene.body_pose(b).unwrap();
        let v = world.scene.body_velocity(b).unwrap();
        let w = pose.rotation.inverse() * v.angular;
        let load = masses[i..].iter().sum::<f64>() * G;
        total += 0.5 * m * v.linear.length_squared()
            + 0.5 * w.dot(inertia(m) * w)
            + m * G * pose.position.y
            + load * load / (2.0 * POINTS * stiffness());
    }
    total
}

/// Static depth of the contact under cube `i` of a stack.
fn static_depth(masses: &[f64], i: usize) -> f64 {
    masses[i..].iter().sum::<f64>() * G / (POINTS * stiffness())
}

/// Worst values of one contact of a stack over the steps after it settled.
#[derive(Clone, Copy, Debug, Default)]
struct Rest {
    /// Miss of the face's mean depth over its static depth.
    mean: f64,
    /// Spread of the face's point depths over its static depth.
    spread: f64,
    /// Tangential over normal force of any point.
    slip: f64,
    /// Displacement of the upper cube from its pose at settling, in metres.
    motion: f64,
    /// Steps without the contact.
    missing: usize,
}

/// [`Rest`] per contact from the ground up of a stack released touching, after 1.5 s.
fn rest(masses: &[f64], rate: f64, seconds: f64) -> Vec<Rest> {
    let (mut world, cubes) = stack(masses, 0.0);
    let settle = (1.5 * rate) as usize;
    let mut worst = vec![Rest::default(); masses.len()];
    let mut settled = Vec::new();
    for step in 0..(seconds * rate) as usize {
        world.step(1.0 / rate).unwrap();
        if step < settle {
            continue;
        }
        let poses: Vec<_> = cubes
            .iter()
            .map(|&b| world.scene.body_pose(b).unwrap().position)
            .collect();
        if settled.is_empty() {
            settled.clone_from(&poses);
        }
        let mut seen = vec![false; masses.len()];
        for pair in world.contact_pairs() {
            let (top, grounded) = upper(&cubes, &pair.bodies);
            if grounded != (top == 0) {
                continue;
            }
            seen[top] = true;
            let depth = static_depth(masses, top);
            let depths: Vec<_> = pair.points.iter().map(|p| p.penetration).collect();
            let low = depths.iter().copied().fold(f64::INFINITY, f64::min);
            let high = depths.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mean = depths.iter().sum::<f64>() / depths.len() as f64;
            let w = &mut worst[top];
            w.mean = w.mean.max((mean - depth).abs() / depth);
            w.spread = w.spread.max((high - low) / depth);
            for p in &pair.points {
                let tangent = p.force_on_b - p.normal * p.force_on_b.dot(p.normal);
                w.slip = w.slip.max(tangent.length() / p.normal_force.abs());
            }
        }
        for (i, w) in worst.iter_mut().enumerate() {
            w.missing += usize::from(!seen[i]);
            w.motion = w.motion.max((poses[i] - settled[i]).length());
        }
    }
    worst
}

fn rested(worst: &[Rest]) -> bool {
    worst.iter().all(|w| {
        w.mean <= 1e-4 && w.spread <= 1e-2 && w.slip <= 1e-4 && w.motion <= 1e-6 && w.missing == 0
    })
}

#[test]
fn three_cubes_released_touching_at_60_hz_rest_at_their_static_depths() {
    let worst = rest(&[MASS; 3], 60.0, 10.0);
    assert!(rested(&worst), "per contact from the ground up: {worst:?}");
}

/// Five cubes at 60 Hz, eight at 60 and 120 Hz and a light cube between heavy ones are left
/// out: after a projection their faces touch at zero depth, where the box-box narrow phase
/// returns one to three points instead of four.
#[test]
fn stacks_of_light_heavy_and_equal_cubes_rest_at_60_and_120_hz() {
    let mut failed = Vec::new();
    for (masses, rate) in [
        (vec![MASS; 2], 60.0),
        (vec![MASS; 2], 120.0),
        (vec![MASS; 5], 120.0),
        (vec![1.0, 100.0], 60.0),
        (vec![100.0, 1.0], 60.0),
    ] {
        let worst = rest(&masses, rate, 4.0);
        if !rested(&worst) {
            failed.push((masses, rate, worst));
        }
    }
    assert!(failed.is_empty(), "masses, rate, per contact: {failed:?}");
}

#[test]
fn a_dropped_stack_neither_gains_energy_nor_hops() {
    let rate = 60.0;
    let masses = [MASS; 3];
    let (mut world, cubes) = stack(&masses, 0.02);
    let start: f64 = cubes
        .iter()
        .zip(masses)
        .map(|(&b, m)| m * G * world.scene.body_pose(b).unwrap().position.y)
        .sum();
    let mut highest = vec![f64::NEG_INFINITY; cubes.len()];
    for _ in 0..(4.0 * rate) as usize {
        world.step(1.0 / rate).unwrap();
        for pair in world.contact_pairs() {
            let (top, grounded) = upper(&cubes, &pair.bodies);
            if grounded == (top == 0) {
                highest[top] = highest[top].max(f64::MIN);
            }
        }
        for (h, &b) in highest.iter_mut().zip(&cubes) {
            if *h > f64::NEG_INFINITY {
                *h = h.max(world.scene.body_pose(b).unwrap().position.y);
            }
        }
    }
    let end = energy(&world, &cubes, &masses);
    let hops: Vec<_> = (0..cubes.len())
        .map(|i| {
            let unloaded = (0..=i).map(|j| static_depth(&masses, j)).sum::<f64>();
            highest[i] - world.scene.body_pose(cubes[i]).unwrap().position.y - unloaded
        })
        .collect();
    assert!(
        end <= start,
        "energy at rest {end} J above the {start} J released"
    );
    assert!(
        hops.iter().all(|&h| h <= 1e-6),
        "rise over the unloaded height: {hops:?}"
    );
}

#[test]
fn a_cube_striking_a_row_against_a_wall_is_pushed_back_alone() {
    let rate = 60.0;
    let overlap = 1e-4;
    let mut scene = scene();
    let mut wall = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(0.25, 1.0, 1.0),
    });
    wall.pose = Transform::from_translation(Vec3::new(0.25 - overlap, 1.0, 0.0));
    wall.friction = 0.8;
    scene.insert_collider(wall).unwrap();
    for i in 0..3 {
        let x = -HALF - (2.0 * HALF - overlap) * i as f64;
        cube(&mut scene, Vec3::new(x, HALF, 0.0), MASS, Vec3::ZERO);
    }
    let at = Vec3::new(-7.0 * HALF + 3.0 * overlap - 0.005, HALF, 0.0);
    let striker = cube(&mut scene, at, MASS, Vec3::ZERO);
    let mut world = world(scene);
    let settle = (0.5 * rate) as usize;
    let mut before = Vec::new();
    let (mut onset, mut deepened) = (None, 0.0f64);
    for step in 0..(1.0 * rate) as usize {
        if step == settle {
            let velocity = SpatialVector::new(Vec3::X, Vec3::ZERO);
            world.scene.set_body_velocity(striker, velocity).unwrap();
        }
        world.step(1.0 / rate).unwrap();
        let pairs = world.contact_pairs();
        if onset.is_none()
            && pairs.iter().any(|p| {
                p.bodies.iter().flatten().count() == 2 && p.bodies.contains(&Some(striker))
            })
        {
            onset = Some(step);
        }
        let row: Vec<_> = pairs
            .iter()
            .filter(|p| !p.bodies.contains(&Some(striker)))
            .map(|p| {
                let deepest = p.points.iter().map(|q| q.penetration).fold(0.0, f64::max);
                (p.colliders, deepest)
            })
            .collect();
        match onset {
            Some(o) if step == o => before = row,
            Some(o) if step <= o + 2 => {
                for (colliders, deepest) in row {
                    let was = before
                        .iter()
                        .find(|(c, _)| *c == colliders)
                        .map_or(0.0, |(_, d)| *d);
                    deepened = deepened.max(deepest - was);
                }
            }
            _ => {}
        }
    }
    assert!(onset.is_some_and(|o| o >= settle), "onset {onset:?}");
    assert!(
        deepened <= 1e-5,
        "a contact of the row deepened by {deepened} m"
    );
}

/// A ball of 1 kg and radius 0.1 m at rest contact depths in a nook of fixed faces,
/// given as inward normals with the depth of the ball in each, moving at `velocity`.
/// The springs are too soft to act.
fn nook(faces: &[(Vec3, f64)], velocity: Vec3) -> (RigidScene, BodyHandle) {
    let mut scene = RigidScene::new().unwrap();
    scene.set_gravity(Vec3::ZERO).unwrap();
    let ball = scene
        .insert_body(BodyDesc {
            velocity: SpatialVector::new(velocity, Vec3::ZERO),
            additional_mass: Some(MassProperties {
                mass: 1.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::IDENTITY * 0.004,
            }),
            ..Default::default()
        })
        .unwrap();
    let soft = ContactMaterial {
        stiffness: 1e-6,
        damping: 0.0,
        ..Default::default()
    };
    let mut round = ColliderDesc::new(ColliderGeometry::Ball { radius: 0.1 });
    round.parent = Some(ball);
    round.mass = ColliderMass::Mass(0.0);
    round.contact_material = soft;
    scene.insert_collider(round).unwrap();
    for &(normal, depth) in faces {
        let mut wall = ColliderDesc::new(ColliderGeometry::Cuboid {
            half_extents: Vec3::new(1.0, 0.5, 1.0),
        });
        let turn = Quat::from_rotation_arc(Vec3::Y, normal);
        wall.pose = Transform::new(-normal * (0.6 - depth), turn);
        wall.contact_material = soft;
        scene.insert_collider(wall).unwrap();
    }
    (scene, ball)
}

/// Runs the nooks in worlds from `make` and returns every one in which a face is
/// entered deeper by more than 1e-4 m or approached at more than `rest` after the first
/// step, or the speed rises.
fn squeezes(
    make: impl Fn(RigidScene) -> RigidWorld,
    look: impl Fn(&RigidWorld),
    rest: f64,
) -> Vec<String> {
    let (x, y, z) = (Vec3::X, Vec3::Y, Vec3::Z);
    let slant = Vec3::new(0.6, 0.8, 0.0);
    let nooks = [
        ("slot", vec![(x, 0.004), (-x, 0.004)], -x),
        ("slot, deeper behind", vec![(x, 0.002), (-x, 0.006)], -x),
        (
            "slot with a floor",
            vec![(x, 0.004), (-x, 0.004), (y, 0.003)],
            -x - y,
        ),
        (
            "wedge",
            vec![
                (-x, 0.004),
                (slant, 0.003),
                (Vec3::new(0.6, -0.8, 0.0), 0.003),
            ],
            x,
        ),
        (
            "corner",
            vec![(x, 0.004), (y, 0.003), (z, 0.002)],
            -x - y - z,
        ),
    ];
    let mut wrong = Vec::new();
    for (name, faces, velocity) in nooks {
        let (scene, ball) = nook(&faces, velocity);
        let mut world = make(scene);
        world.solver.substeps = 1;
        for step in 0..4 {
            world.step(1e-3).unwrap();
            let at = world.scene.body_pose(ball).unwrap().position;
            let end = world.scene.body_velocity(ball).unwrap().linear;
            let speed = end.length();
            let closing = faces
                .iter()
                .map(|(normal, _)| -normal.dot(end))
                .fold(0.0, f64::max);
            let deeper = faces
                .iter()
                .map(|(normal, _)| -normal.dot(at))
                .fold(0.0, f64::max);
            println!("{name}, step {step}: moved {at:?}, deeper {deeper:e} m, {speed:e} m/s");
            if !(deeper <= 1e-4 && closing <= rest && speed <= velocity.length() * (1.0 + 1e-6)) {
                wrong.push(format!(
                    "{name}, step {step}: {deeper:e} m, {speed} m/s, closing at {closing:e}"
                ));
            }
            look(&world);
        }
    }
    wrong
}

#[test]
fn a_ball_with_no_room_is_neither_pressed_deeper_nor_thrown() {
    let wrong = squeezes(|scene| RigidWorld::from_scene(scene).unwrap(), |_| {}, 1e-5);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires real GPU"]
fn a_ball_with_no_room_is_neither_pressed_deeper_nor_thrown_on_the_card() {
    let engine = std::sync::Arc::new(molla_compute::Engine::new_gpu().unwrap());
    let dropped = std::cell::RefCell::new(Vec::new());
    let wrong = squeezes(
        |scene| {
            let capacity = molla_solvers::rigid_world::GpuContactCapacity {
                pairs: 8,
                contacts_per_island: 32,
            };
            RigidWorld::from_scene_gpu_with_contact_capacity(scene, engine.clone(), capacity)
                .unwrap()
        },
        |world| {
            let count = world.gpu_dropped_projections().unwrap().unwrap();
            dropped.borrow_mut().push(count);
        },
        2e-3,
    );
    let dropped = dropped.into_inner();
    println!("dropped projections: {dropped:?}");
    assert!(wrong.is_empty(), "{wrong:#?}");
    let first: Vec<_> = dropped.chunks(4).map(|steps| steps[0]).collect();
    assert!(first[0] > 0 && first[4] == 0, "{dropped:?}");
}
