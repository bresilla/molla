use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::runtime::{
    BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, ColliderHandle, JointDesc,
};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::soil::{SoilBelt, SoilFootprint, SoilForces};
use molla_vehicle::soil::BekkerSoil;

const DT: Real = 1.0 / 120.0;
const G: Real = 9.81;
const SPACING: Real = 0.05;

fn world() -> RigidWorld {
    let mut w = RigidWorld::new().unwrap();
    w.scene.set_gravity(-Vec3::Y * G).unwrap();
    w
}

/// Body of `mass` with rotational inertia `mass * spin` about every axis.
fn body(w: &mut RigidWorld, mass: Real, spin: Real, at: Vec3, rotation: Quat) -> BodyHandle {
    w.scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::new(at, rotation)),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(mass * spin)),
            }),
            ..Default::default()
        })
        .unwrap()
}

fn collider(w: &mut RigidWorld, parent: BodyHandle, geometry: ColliderGeometry) -> ColliderHandle {
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(parent);
    desc.memberships = 0;
    desc.filter = 0;
    w.scene.insert_collider(desc).unwrap()
}

/// Soil grid with columns at the cell centres of a `spacing` lattice over `[-half, half]`.
fn field(soil: BekkerSoil, half: [Real; 2], spacing: Real) -> SoilForces {
    let n = half.map(|h| (2.0 * h / spacing).round() as usize);
    SoilForces::flat(
        soil,
        [-half[0] + 0.5 * spacing, -half[1] + 0.5 * spacing],
        spacing,
        n,
        0.0,
    )
    .unwrap()
}

/// Lowers `body` onto the soil quasi-statically: a support force eases from its
/// weight to zero over `ramp` seconds, then the body stands `hold` seconds.
fn settle(w: &mut RigidWorld, soil: &mut SoilForces, body: BodyHandle, ramp: Real, hold: Real) {
    let index = w.scene.body_index(body).unwrap().index();
    let weight = w.scene.body_mass_properties(body).unwrap().mass * G;
    let mut time = 0.0;
    for _ in 0..((ramp + hold) / DT) as usize {
        w.step_with_forces(
            DT,
            |_, _| false,
            |scene, state, h, f| {
                soil.apply(scene, state, h, f)?;
                time += h;
                let u = (time / ramp).min(1.0);
                f[index].linear += Vec3::Y * (weight * (1.0 - u * u * (3.0 - 2.0 * u)));
                Ok(())
            },
        )
        .unwrap();
    }
}

/// Holds `body` at the velocity `velocity(position)` with no spin for `seconds`,
/// calling `probe` after the soil forces of every substep.
fn drive(
    w: &mut RigidWorld,
    soil: &mut SoilForces,
    body: BodyHandle,
    seconds: Real,
    velocity: impl Fn(Vec3) -> Vec3,
    mut probe: impl FnMut(&SoilForces),
) {
    let index = w.scene.body_index(body).unwrap().index();
    let props = w.scene.body_mass_properties(body).unwrap();
    for _ in 0..(seconds / DT).round() as usize {
        w.step_with_forces(
            DT,
            |_, _| false,
            |scene, state, h, f| {
                soil.apply(scene, state, h, f)?;
                probe(soil);
                let q = state.body_q.host()?[index];
                let qd = state.body_qd.host()?[index];
                f[index].linear = props.mass * (velocity(q.position) - qd.linear) / h
                    + Vec3::Y * (props.mass * G);
                f[index].angular = props.inertia * -qd.angular / h;
                Ok(())
            },
        )
        .unwrap();
    }
}

const LENGTH: Real = 2.4;
const WIDTH: Real = 0.5;
const MASS: Real = 5000.0;

/// A 2.4 m by 0.5 m plate of 5 t resting without load on a loam field.
fn plate(width: Option<Real>) -> (RigidWorld, SoilForces, BodyHandle, ColliderHandle) {
    let mut w = world();
    let plate = body(&mut w, MASS, 0.5, Vec3::Y * 0.1, Quat::IDENTITY);
    let shape = collider(
        &mut w,
        plate,
        ColliderGeometry::Cuboid {
            half_extents: Vec3::new(0.5 * LENGTH, 0.1, 0.5 * WIDTH),
        },
    );
    let mut ground = field(BekkerSoil::loam(), [4.0, 2.0], SPACING);
    ground
        .insert(
            &w.scene,
            SoilFootprint {
                collider: shape,
                width,
                belt: None,
            },
        )
        .unwrap();
    (w, ground, plate, shape)
}

/// Bekker static sinkage of the plate on a contact of width `b`.
fn plate_sinkage(soil: &BekkerSoil, b: Real) -> Real {
    let pressure = MASS * G / (LENGTH * WIDTH);
    (pressure / (soil.k_c / b + soil.k_phi)).powf(1.0 / soil.n)
}

#[test]
fn plate_settles_at_bekker_static_sinkage() {
    let soil = BekkerSoil::loam();
    let (mut w, mut ground, plate, shape) = plate(Some(WIDTH));
    settle(&mut w, &mut ground, plate, 3.0, 1.0);
    let sample = ground.sample(shape).unwrap();
    let pressure = MASS * G / (LENGTH * WIDTH);
    let want = plate_sinkage(&soil, WIDTH);
    eprintln!(
        "plate sinkage {} vs {want}, columns {}, vertical force {}",
        sample.mean_sinkage, sample.columns, sample.force.y
    );
    assert_eq!(sample.columns, 480);
    assert!(
        (sample.mean_sinkage / want - 1.0).abs() < 0.005,
        "plate sinkage {} vs Bekker {want} m",
        sample.mean_sinkage
    );
    let rebound = pressure / soil.elastic_stiffness;
    let loaded = sample.mean_sinkage;
    assert!(
        (ground.rut(80, 40) - (loaded - rebound)).abs() < 1e-3 * rebound,
        "rut {} m vs sinkage less the elastic rebound {} m",
        ground.rut(80, 40),
        loaded - rebound
    );
    let rut = ground.rut(80, 40);
    let rise = |p: Vec3| Vec3::Y * if p.y - 0.1 < -0.5 * rut { 0.05 } else { 0.0 };
    drive(&mut w, &mut ground, plate, 0.5, rise, |_| {});
    let lifted = ground.sample(shape).unwrap();
    eprintln!(
        "lifted to half the rut: surface {} rut {} columns {}",
        ground.surface(80, 40),
        ground.rut(80, 40),
        lifted.columns
    );
    assert_eq!((lifted.columns, lifted.force), (0, Vec3::ZERO));
    assert_eq!(ground.rut(80, 40), rut);
    assert_eq!(ground.surface(80, 40), -rut);
}

#[test]
fn plate_slid_onto_fresh_soil_carries_bekker_without_impact_damping() {
    let soil = BekkerSoil::loam();
    let (mut w, mut ground, plate, shape) = plate(Some(WIDTH));
    drive(&mut w, &mut ground, plate, 0.2, |_| Vec3::Y * -0.05, |_| {});
    drive(&mut w, &mut ground, plate, 0.1, |_| Vec3::ZERO, |_| {});
    let mut worst: Real = 0.0;
    assert_eq!(ground.rut(106, 40), 0.0);
    drive(
        &mut w,
        &mut ground,
        plate,
        0.4,
        |_| Vec3::X * 0.5,
        |g| {
            let s = g.sample(shape).unwrap();
            let want = s.columns as Real * SPACING * SPACING * soil.pressure(s.max_sinkage, WIDTH);
            worst = worst.max((s.force.y / want - 1.0).abs());
        },
    );
    let sample = ground.sample(shape).unwrap();
    eprintln!(
        "slid: sinkage {} to {}, fresh rut {}, worst force error {worst:e}",
        sample.mean_sinkage,
        sample.max_sinkage,
        ground.rut(106, 40)
    );
    assert!(sample.mean_sinkage > 0.009);
    assert!(sample.max_sinkage - sample.mean_sinkage < 1e-9);
    assert!(ground.rut(106, 40) > 0.009);
    assert!(worst < 1e-9, "vertical soil force off Bekker by {worst:e}");
}

#[test]
fn plate_pushed_sideways_below_its_strength_holds_at_the_janosi_displacement() {
    let soil = BekkerSoil::loam();
    let (mut w, mut ground, plate, _) = plate(Some(WIDTH));
    settle(&mut w, &mut ground, plate, 3.0, 1.0);
    let index = w.scene.body_index(plate).unwrap().index();
    let start = w.scene.body_pose(plate).unwrap().position.x;
    let strength = LENGTH * WIDTH * soil.cohesion + MASS * G * soil.friction_angle.tan();
    let push = 0.5 * strength;
    let mut time = 0.0;
    for _ in 0..(6.0 / DT) as usize {
        w.step_with_forces(
            DT,
            |_, _| false,
            |scene, state, h, f| {
                ground.apply(scene, state, h, f)?;
                time += h;
                let u = (time / 4.0).min(1.0);
                f[index].linear += Vec3::X * (push * u * u * u * (10.0 - 15.0 * u + 6.0 * u * u));
                f[index].angular = state.body_qd.host()?[index].angular * (-0.5 * MASS / h);
                Ok(())
            },
        )
        .unwrap();
    }
    let shift = w.scene.body_pose(plate).unwrap().position.x - start;
    let speed = w.scene.body_velocity(plate).unwrap().linear.x;
    let want = -soil.shear_modulus * (1.0 - push / strength).ln();
    eprintln!("held at half strength: shift {shift} vs Janosi {want}, speed {speed}");
    assert!(
        (shift / want - 1.0).abs() < 0.01,
        "plate shifted {shift} m vs Janosi-Hanamoto displacement {want} m"
    );
    assert!(speed.abs() < 1e-3, "plate still slides at {speed} m/s");
}

#[test]
fn shear_on_a_tilted_belt_stays_in_the_contact_plane_and_alone_drives_the_belt() {
    const TILT: Real = 0.1;
    const SPIN: Real = 1.0;
    let soil = BekkerSoil::dry_sand();
    let mut w = world();
    let half = Vec3::new(0.5 / TILT.cos(), 0.001, 0.25);
    let rotation = Quat::from_rotation_z(TILT);
    let local_forward = rotation.inverse() * Vec3::X;
    let plate = body(&mut w, MASS, SPIN, rotation * (Vec3::Y * half.y), rotation);
    let pad = collider(
        &mut w,
        plate,
        ColliderGeometry::Cuboid { half_extents: half },
    );
    let mut ground = field(soil, [1.0, 0.5], SPACING);
    let belt = SoilBelt {
        carrier: plate,
        sprocket: plate,
        local_axle: Vec3::Z,
        local_forward,
        pitch_radius: 0.3,
    };
    ground
        .insert(
            &w.scene,
            SoilFootprint {
                collider: pad,
                width: Some(2.0 * half.z),
                belt: Some(belt),
            },
        )
        .unwrap();
    let index = w.scene.body_index(plate).unwrap().index();
    let (mut time, mut worst, mut rest, mut dragged) = (0.0, [0.0 as Real; 2], [0.0; 2], 0.0);
    for _ in 0..(0.5 / DT) as usize {
        w.step_with_forces(
            DT,
            |_, _| false,
            |scene, state, h, f| {
                ground.apply(scene, state, h, f)?;
                let pose = state.body_q.host()?[index];
                let s = ground.sample(pad).unwrap();
                let (up, forward) = (pose.rotation * Vec3::Y, pose.rotation * local_forward);
                if time == 0.0 {
                    rest = [s.traction, s.force.dot(forward) / s.force.length()];
                } else {
                    let scale = s.shear.length();
                    worst[0] = Real::max(worst[0], s.shear.dot(up).abs() / scale);
                    worst[1] =
                        Real::max(worst[1], (s.traction - s.shear.dot(forward)).abs() / scale);
                }
                time += h;
                let velocity = if time <= 0.3 {
                    Vec3::X * 0.05
                } else {
                    Vec3::ZERO
                };
                let spin = if time > 0.3 {
                    Vec3::Z * 0.25
                } else {
                    Vec3::ZERO
                };
                if (time - 0.3).abs() < 0.5 * h {
                    dragged = s.shear.length() / s.force.length();
                }
                let twist = state.body_qd.host()?[index];
                f[index].linear = (velocity - twist.linear) * (MASS / h) + Vec3::Y * (MASS * G);
                f[index].angular = (spin - twist.angular) * (MASS * SPIN / h);
                Ok(())
            },
        )
        .unwrap();
    }
    eprintln!(
        "tilted belt: at rest traction {} with force along the belt {}; dragged shear/force {dragged}; worst out of plane {} traction error {}",
        rest[0], rest[1], worst[0], worst[1]
    );
    assert!(
        rest[0] == 0.0 && rest[1].abs() > 0.05,
        "rest traction {rest:?}"
    );
    assert!(
        dragged > 0.1,
        "dragging mobilised shear {dragged} of the force"
    );
    assert!(
        worst[0] < 1e-9,
        "shear left the contact plane by {}",
        worst[0]
    );
    assert!(
        worst[1] < 1e-9,
        "belt traction off the shear by {}",
        worst[1]
    );
}

#[test]
fn overlapping_footprints_load_each_column_once_from_the_deepest() {
    const OFFSET: Real = 5e-5;
    let soil = BekkerSoil::loam();
    let (mut w, mut ground, plate, lower) = plate(Some(WIDTH));
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(0.5 * LENGTH, 0.1, 0.5 * WIDTH),
    });
    desc.parent = Some(plate);
    desc.pose = Transform::from_translation(Vec3::Y * OFFSET);
    desc.memberships = 0;
    desc.filter = 0;
    let upper = w.scene.insert_collider(desc).unwrap();
    let footprint = SoilFootprint {
        collider: upper,
        width: Some(WIDTH),
        belt: None,
    };
    ground.insert(&w.scene, footprint).unwrap();
    settle(&mut w, &mut ground, plate, 3.0, 1.0);
    let [low, high] = [lower, upper].map(|c| ground.sample(c).unwrap());
    let want = plate_sinkage(&soil, WIDTH);
    let rebound = MASS * G / (LENGTH * WIDTH) / soil.elastic_stiffness;
    eprintln!(
        "overlap: lower {} columns at {} m, upper {} columns, Bekker {want} m",
        low.columns, low.mean_sinkage, high.columns
    );
    assert!(OFFSET < 0.5 * rebound);
    assert_eq!((low.columns, high.columns), (480, 0));
    assert!((low.mean_sinkage / want - 1.0).abs() < 0.005);
}

#[test]
fn patch_width_is_twice_area_over_perimeter() {
    let soil = BekkerSoil::loam();
    let (mut w, mut ground, plate, shape) = plate(None);
    settle(&mut w, &mut ground, plate, 3.0, 1.0);
    let sample = ground.sample(shape).unwrap();
    let width = 2.0 * 480.0 * SPACING / (2.0 * (48.0 + 10.0));
    let want = plate_sinkage(&soil, width);
    eprintln!(
        "patch width {} vs {width}, sinkage {} vs {want}",
        sample.width, sample.mean_sinkage
    );
    assert!((sample.width - width).abs() < 1e-12);
    assert!(
        (sample.mean_sinkage / want - 1.0).abs() < 0.005,
        "plate sinkage {} vs Bekker {want} m at b = 2A/P",
        sample.mean_sinkage
    );
}

#[test]
fn plate_pushed_at_a_constant_rate_carries_bekker_plus_damping() {
    let soil = BekkerSoil::loam();
    let (mut w, mut ground, plate, shape) = plate(Some(WIDTH));
    let index = w.scene.body_index(plate).unwrap().index();
    let rate = 0.05;
    for _ in 0..(0.2 / DT) as usize {
        w.step_with_forces(
            DT,
            |_, _| false,
            |scene, state, h, f| {
                ground.apply(scene, state, h, f)?;
                let v = state.body_qd.host()?[index].linear.y;
                let push = MASS * (-rate - v) / h - f[index].linear.y + MASS * G;
                f[index].linear += Vec3::Y * push;
                Ok(())
            },
        )
        .unwrap();
    }
    let sample = ground.sample(shape).unwrap();
    let area = LENGTH * WIDTH;
    let want = area * (soil.pressure(sample.mean_sinkage, WIDTH) + soil.damping * rate);
    eprintln!(
        "pushed at {rate} m/s: soil force {} vs {want} at sinkage {}",
        sample.force.y, sample.mean_sinkage
    );
    assert!(sample.mean_sinkage > 0.005);
    assert!(
        (sample.force.y / want - 1.0).abs() < 1e-3,
        "soil force {} N vs Bekker plus damping {want} N",
        sample.force.y
    );
}

#[test]
fn invalid_grids_and_footprints_are_rejected() {
    let soil = BekkerSoil::loam();
    assert!(SoilForces::flat(soil, [0.0; 2], 0.0, [4, 4], 0.0).is_err());
    assert!(SoilForces::flat(soil, [0.0; 2], 0.1, [0, 4], 0.0).is_err());
    assert!(SoilForces::new(soil, [0.0; 2], 0.1, [2, 2], vec![0.0; 3]).is_err());
    assert!(SoilForces::flat(BekkerSoil { n: 0.0, ..soil }, [0.0; 2], 0.1, [2, 2], 0.0).is_err());
    let (mut w, mut ground, plate, shape) = plate(Some(WIDTH));
    let free = w
        .scene
        .insert_collider(ColliderDesc::new(ColliderGeometry::Ball { radius: 0.2 }))
        .unwrap();
    let capsule = collider(
        &mut w,
        plate,
        ColliderGeometry::Capsule {
            half_height: 0.2,
            radius: 0.1,
        },
    );
    for (collider, width) in [(free, None), (capsule, None), (shape, Some(0.0))] {
        let footprint = SoilFootprint {
            collider,
            width,
            belt: None,
        };
        assert!(ground.insert(&w.scene, footprint).is_err());
    }
    w.step_with_forces(
        DT,
        |_, _| false,
        |scene, state, h, f| ground.apply(scene, state, h, f),
    )
    .unwrap();
    assert!(ground.sample(shape).is_some());
    assert!(ground.remove(shape));
    assert!(!ground.remove(shape));
    assert!(ground.sample(shape).is_none());
}

/// Load of a rigid wheel at sinkage `z0` by quadrature of the Bekker pressure
/// under its arc, from `from` to 1 in units of the half chord (-1 is the rear).
fn arc_load(soil: &BekkerSoil, radius: Real, width: Real, z0: Real, from: Real) -> Real {
    let half = (2.0 * radius * z0 - z0 * z0).sqrt();
    let n = 20_000;
    let dx = (1.0 - from) * half / n as Real;
    (0..n)
        .map(|k| {
            let x = from * half + (k as Real + 0.5) * dx;
            let z = z0 - (radius - (radius * radius - x * x).sqrt());
            soil.pressure(z, width) * width * dx
        })
        .sum()
}

/// Sinkage at which the arc from `from` carries `load`.
fn arc_sinkage(soil: &BekkerSoil, radius: Real, width: Real, load: Real, from: Real) -> Real {
    let (mut lo, mut hi) = (1e-6, radius);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if arc_load(soil, radius, width, mid, from) < load {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Bekker's small-sinkage closed form for a wheel whose `arcs` (1 or 2 halves
/// of the chord) carry `load`.
fn bekker_sinkage(soil: &BekkerSoil, radius: Real, width: Real, load: Real, arcs: Real) -> Real {
    let k = soil.k_c + width * soil.k_phi;
    (3.0 * load / (arcs * (3.0 - soil.n) * k * (2.0 * radius).sqrt()))
        .powf(2.0 / (2.0 * soil.n + 1.0))
}

/// Rigid wheel of `radius` and `width` on its axle along z, resting on `ground`.
fn wheel(
    w: &mut RigidWorld,
    radius: Real,
    width: Real,
    mass: Real,
) -> (BodyHandle, ColliderHandle) {
    let wheel = body(
        w,
        mass,
        0.5 * radius * radius,
        Vec3::Y * radius,
        Quat::from_rotation_x(std::f64::consts::FRAC_PI_2),
    );
    let shape = collider(
        w,
        wheel,
        ColliderGeometry::Cylinder {
            half_height: 0.5 * width,
            radius,
        },
    );
    (wheel, shape)
}

#[test]
fn rigid_wheel_settles_at_bekker_sinkage() {
    let soil = BekkerSoil::dry_sand();
    let (radius, width, mass) = (0.6, 0.4, 1000.0);
    let mut w = world();
    let (body, shape) = wheel(&mut w, radius, width, mass);
    let mut ground = field(soil, [1.0, 0.5], 0.02);
    ground
        .insert(
            &w.scene,
            SoilFootprint {
                collider: shape,
                width: Some(width),
                belt: None,
            },
        )
        .unwrap();
    settle(&mut w, &mut ground, body, 3.0, 1.0);
    let sample = ground.sample(shape).unwrap();
    let load = mass * G;
    let exact = arc_sinkage(&soil, radius, width, load, -1.0);
    let bekker = bekker_sinkage(&soil, radius, width, load, 2.0);
    eprintln!(
        "wheel sinkage {} arc {exact} bekker {bekker}, vertical force {}",
        sample.max_sinkage, sample.force.y
    );
    assert!(
        (sample.force.y / load - 1.0).abs() < 0.01,
        "soil carries {} of {load} N",
        sample.force.y
    );
    assert!(
        (sample.max_sinkage / exact - 1.0).abs() < 0.01,
        "wheel sinkage {} vs Bekker pressure under the arc {exact} m",
        sample.max_sinkage
    );
    assert!(
        (sample.max_sinkage / bekker - 1.0).abs() < 0.03,
        "wheel sinkage {} vs Bekker closed form {bekker} m",
        sample.max_sinkage
    );
}

#[test]
fn belt_on_end_arcs_settles_at_the_bekker_balance() {
    let soil = BekkerSoil::dry_sand();
    let (length, width, radius, mass) = (2.4, 0.45, 0.3, 6000.0);
    let mut w = world();
    let belt = body(&mut w, mass, 1.0, Vec3::Y * 0.1, Quat::IDENTITY);
    let mut shape = |geometry, pose| {
        let mut desc = ColliderDesc::new(geometry);
        desc.parent = Some(belt);
        desc.pose = pose;
        desc.memberships = 0;
        desc.filter = 0;
        w.scene.insert_collider(desc).unwrap()
    };
    let run = ColliderGeometry::Cuboid {
        half_extents: Vec3::new(0.5 * length, 0.1, 0.5 * width),
    };
    let arc = ColliderGeometry::Cylinder {
        half_height: 0.5 * width,
        radius,
    };
    let mut shapes = vec![shape(run, Transform::IDENTITY)];
    for end in [1.0, -1.0] {
        let at = Vec3::new(end * 0.5 * length, radius - 0.1, 0.0);
        let turn = Quat::from_rotation_x(std::f64::consts::FRAC_PI_2);
        shapes.push(shape(arc.clone(), Transform::new(at, turn)));
    }
    let mut ground = SoilForces::flat(soil, [-3.025, -0.6], SPACING, [121, 25], 0.0).unwrap();
    for &collider in &shapes {
        let footprint = SoilFootprint {
            collider,
            width: Some(width),
            belt: None,
        };
        ground.insert(&w.scene, footprint).unwrap();
    }
    settle(&mut w, &mut ground, belt, 3.0, 1.0);
    let load = mass * G;
    let carried = |z: Real| {
        width * length * soil.pressure(z, width) + arc_load(&soil, radius, width, z, -1.0)
    };
    let (mut lo, mut hi) = (1e-6, radius);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        (lo, hi) = if carried(mid) < load {
            (mid, hi)
        } else {
            (lo, mid)
        };
    }
    let want = 0.5 * (lo + hi);
    let samples: Vec<_> = shapes.iter().map(|&c| ground.sample(c).unwrap()).collect();
    let force: Real = samples.iter().map(|s| s.force.y).sum();
    for s in &samples {
        eprintln!(
            "belt footprint: {} columns, mean {} max {}, force {}",
            s.columns, s.mean_sinkage, s.max_sinkage, s.force.y
        );
    }
    eprintln!(
        "belt run sinkage {} vs {want}, soil force {force} of {load}",
        samples[0].mean_sinkage
    );
    assert!(
        (force / load - 1.0).abs() < 1e-3,
        "soil carries {force} of {load} N"
    );
    assert!(
        (samples[0].mean_sinkage / want - 1.0).abs() < 0.005,
        "belt run sinkage {} vs Bekker over the run and both arcs {want} m",
        samples[0].mean_sinkage
    );
}

#[test]
fn towed_wheel_ploughs_a_bekker_rut_against_compaction_resistance() {
    let soil = BekkerSoil {
        cohesion: 0.0,
        friction_angle: 0.0,
        damping: 0.0,
        elastic_stiffness: 2e10,
        ..BekkerSoil::dry_sand()
    };
    let (radius, width, mass, speed) = (0.6, 0.4, 1000.0, 0.5);
    let mut w = world();
    let (body, shape) = wheel(&mut w, radius, width, mass);
    let index = w.scene.body_index(body).unwrap().index();
    let mut ground = field(soil, [4.5, 0.5], 0.02);
    ground
        .insert(
            &w.scene,
            SoilFootprint {
                collider: shape,
                width: Some(width),
                belt: None,
            },
        )
        .unwrap();
    settle(&mut w, &mut ground, body, 2.0, 0.5);
    let start = w.scene.body_pose(body).unwrap().position.x;
    let (stiffness, damping) = (1e5, 2e4);
    let (total, window) = (6.0, 2.0);
    let steps = (total / DT) as usize;
    let (mut time, mut pull, mut drag, mut sinkage) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..steps {
        w.step_with_forces(
            DT,
            |_, _| false,
            |scene, state, h, f| {
                ground.apply(scene, state, h, f)?;
                time += h;
                let x = state.body_q.host()?[index].position.x;
                let v = state.body_qd.host()?[index].linear.x;
                pull = stiffness * (start + speed * time - x) + damping * (speed - v);
                f[index].linear += Vec3::X * pull;
                Ok(())
            },
        )
        .unwrap();
        if (steps - i) as Real * DT <= window {
            drag += pull * DT / window;
            sinkage += ground.sample(shape).unwrap().max_sinkage * DT / window;
        }
    }
    let load = mass * G;
    let exact = arc_sinkage(&soil, radius, width, load, 0.0);
    let bekker = bekker_sinkage(&soil, radius, width, load, 1.0);
    let k = soil.k_c / width + soil.k_phi;
    let compaction = |z: Real| width * k * z.powf(soil.n + 1.0) / (soil.n + 1.0);
    let resistance = compaction(sinkage);
    let x = w.scene.body_pose(body).unwrap().position.x;
    let i = ((x - 1.0 + 4.5 - 0.01) / 0.02).round() as usize;
    let rut = ground.rut(i, 25);
    eprintln!(
        "towed wheel: sinkage {sinkage} front arc {exact} bekker {bekker}; drag {drag} compaction {resistance} closed {}; rut {rut}",
        compaction(bekker)
    );
    assert!(
        (sinkage / exact - 1.0).abs() < 0.01,
        "towed sinkage {sinkage} m vs Bekker pressure on the front arc {exact} m"
    );
    assert!(
        (sinkage / bekker - 1.0).abs() < 0.01,
        "towed sinkage {sinkage} m vs Bekker closed form {bekker} m"
    );
    assert!(
        (drag / resistance - 1.0).abs() < 0.02,
        "drag {drag} N vs compaction resistance {resistance} N"
    );
    assert!(
        (drag / compaction(bekker) - 1.0).abs() < 0.02,
        "drag {drag} N vs Bekker compaction resistance {} N",
        compaction(bekker)
    );
    assert!(
        (rut / sinkage - 1.0).abs() < 0.01,
        "rut {rut} m behind the wheel vs sinkage {sinkage} m"
    );
}

/// Mean drawbar pull, contact area and sprocket drive torque of a belt of
/// `length` by `width` towed at `speed` with its belt at `belt` m/s; a large
/// rotational inertia keeps the carrier level.
fn belt_pull(
    soil: BekkerSoil,
    length: Real,
    width: Real,
    mass: Real,
    speed: Real,
    belt: Real,
) -> (Real, Real, Real) {
    let pitch = 0.3;
    let rotor_inertia = 20.0;
    let mut w = world();
    let carrier = body(&mut w, mass, 1e4, Vec3::Y * 0.1, Quat::IDENTITY);
    let shape = collider(
        &mut w,
        carrier,
        ColliderGeometry::Cuboid {
            half_extents: Vec3::new(0.5 * length, 0.1, 0.5 * width),
        },
    );
    let rotor = w
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(Vec3::Y * 0.41)),
            additional_mass: Some(MassProperties {
                mass: 10.0,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::new(12.0, 12.0, rotor_inertia)),
            }),
            ..Default::default()
        })
        .unwrap();
    w.scene
        .insert_joint(JointDesc {
            parent: Some(carrier),
            child: rotor,
            kind: JointType::Revolute,
            frame_parent: Transform::from_translation(Vec3::Y * 0.3),
            frame_child: Transform::IDENTITY,
            axis: Vec3::Z,
        })
        .unwrap();
    let mut ground = field(soil, [12.0, 1.0], SPACING);
    ground
        .insert(
            &w.scene,
            SoilFootprint {
                collider: shape,
                width: Some(width),
                belt: Some(SoilBelt {
                    carrier,
                    sprocket: rotor,
                    local_axle: Vec3::Z,
                    local_forward: Vec3::X,
                    pitch_radius: pitch,
                }),
            },
        )
        .unwrap();
    settle(&mut w, &mut ground, carrier, 1.0, 0.5);
    let [c, r] = [carrier, rotor].map(|b| w.scene.body_index(b).unwrap().index());
    let start = w.scene.body_pose(carrier).unwrap().position;
    let bottom = Vec3::new(0.0, -0.1, 0.0);
    let (stiffness, damping) = (2e5, 6e4);
    let (total, window) = (10.0, 2.0);
    let steps = (total / DT) as usize;
    let (mut pull, mut mean, mut time) = (0.0, 0.0, 0.0);
    let (mut drive, mut torque_mean) = (0.0, 0.0);
    for i in 0..steps {
        w.step_with_forces(
            DT,
            |_, _| false,
            |scene, state, h, f| {
                ground.apply(scene, state, h, f)?;
                time += h;
                let pose = state.body_q.host()?[c];
                let twist = state.body_qd.host()?[c];
                let hitch = pose.transform_point(bottom);
                let arm = hitch - pose.transform_point(Vec3::ZERO);
                let velocity = twist.linear + twist.angular.cross(arm);
                let anchor = start.x + speed * time;
                let force =
                    Vec3::X * (-stiffness * (hitch.x - anchor) - damping * (velocity.x - speed));
                pull = -force.x;
                f[c].linear += force;
                f[c].angular += arm.cross(force);
                let axle = pose.rotation * Vec3::Z;
                let spin = (state.body_qd.host()?[r].angular - twist.angular).dot(axle);
                let load = f[r].angular.dot(axle);
                let torque = rotor_inertia * (belt / pitch - spin) / h - load;
                drive = torque;
                f[r].angular += axle * torque;
                f[c].angular -= axle * torque;
                Ok(())
            },
        )
        .unwrap();
        if (steps - i) as Real * DT <= window {
            mean += pull * DT / window;
            torque_mean += drive * DT / window;
        }
    }
    (
        mean,
        ground.sample(shape).unwrap().columns as Real * SPACING * SPACING,
        torque_mean,
    )
}

#[test]
fn belt_pull_follows_janosi_hanamoto_over_slip() {
    let soil = BekkerSoil::loam();
    let (length, width, mass, speed) = (2.4, 0.5, 2500.0, 0.5);
    let weight = (mass + 10.0) * G;
    let mut previous = 0.0;
    for slip in [0.05, 0.15, 0.3, 0.6] {
        let belt = speed / (1.0 - slip);
        let (pull, area, torque) = belt_pull(soil, length, width, mass, speed, belt);
        let strength = area * soil.cohesion + weight * soil.friction_angle.tan();
        let shape =
            |j: Real| 1.0 - soil.shear_modulus / j * (1.0 - (-j / soil.shear_modulus).exp());
        let want = strength * shape(length * slip / (1.0 - slip));
        let wong = strength * shape(length * slip);
        eprintln!("slip {slip}: pull {pull} closed {want} wong {wong} area {area} torque {torque}");
        assert!(
            (area / (length * width) - 1.0).abs() < 0.01,
            "contact area {area}"
        );
        assert!(
            (pull / want - 1.0).abs() < 0.02,
            "slip {slip}: pull {pull} N vs Janosi-Hanamoto {want} N"
        );
        assert!(
            (torque / (0.3 * pull) - 1.0).abs() < 0.01,
            "slip {slip}: sprocket torque {torque} N m vs pitch radius times pull"
        );
        assert!(pull > previous, "pull must rise with slip");
        previous = pull;
    }
}
