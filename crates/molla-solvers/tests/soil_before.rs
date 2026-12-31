//! `SoilForces` on a field against the dense grid it had before, bit for bit.

mod soil_dense;

use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry};
use molla_sim::{BodyParams, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::soil::{SoilBelt, SoilFootprint, SoilForces};
use molla_terrain::TILE;
use molla_vehicle::soil::BekkerSoil;

const DT: Real = 1.0 / 120.0;
const SPACING: Real = 0.05;
const MASS: Real = 1000.0;

fn body(w: &mut RigidWorld, at: Vec3) -> BodyHandle {
    w.scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(at)),
            additional_mass: Some(MassProperties {
                mass: MASS,
                local_com: Vec3::new(0.02, 0.05, -0.01),
                inertia: Mat3::from_diagonal(Vec3::splat(MASS)),
            }),
            ..Default::default()
        })
        .unwrap()
}

/// Velocities that lower a machine, sway it, turn it, lift it off and set it back into its own
/// ruts, driving to and fro.
fn motion(t: Real, at: Vec3) -> (Vec3, Vec3) {
    let dip = -0.045 + 0.03 * (1.7 * t).sin() + 0.012 * (23.0 * t).sin();
    let velocity = Vec3::new(
        1.1 * (0.9 * t).cos(),
        4.0 * (dip - at.y),
        0.2 * (0.7 * t).sin(),
    );
    let spin = Vec3::new(
        0.05 * (3.1 * t).cos(),
        0.25 * (0.5 * t).cos(),
        0.06 * (2.3 * t).sin(),
    );
    (velocity, spin)
}

fn same(a: Vec3, b: Vec3) -> bool {
    a.to_array().map(Real::to_bits) == b.to_array().map(Real::to_bits)
}

/// Drives a carrier with overlapping belts, a wheel and a ball for `seconds` on `surface` and
/// compares both soils in every substep. Returns the deepest rut and the ruts' tiles.
fn compare(soil: BekkerSoil, surface: Option<Vec<Real>>, seconds: Real) -> (Real, usize) {
    let size = [121, 90];
    let origin = [-3.01, -2.2];
    let mut w = RigidWorld::new().unwrap();
    w.scene.set_gravity(Vec3::ZERO).unwrap();
    let carrier = body(&mut w, Vec3::ZERO);
    let rotor = body(&mut w, Vec3::Y * 0.6);
    let mut shape = |parent, geometry, pose| {
        let mut desc = ColliderDesc::new(geometry);
        desc.parent = Some(parent);
        desc.pose = pose;
        desc.memberships = 0;
        desc.filter = 0;
        w.scene.insert_collider(desc).unwrap()
    };
    let lying = Quat::from_rotation_x(std::f64::consts::FRAC_PI_2);
    let pad = ColliderGeometry::Cuboid {
        half_extents: Vec3::new(0.6, 0.1, 0.2),
    };
    let arc = ColliderGeometry::Cylinder {
        half_height: 0.2,
        radius: 0.3,
    };
    let ball = ColliderGeometry::Ball { radius: 0.25 };
    let at = |x, y, z| Transform::new(Vec3::new(x, y, z), lying);
    let shapes = [
        (
            shape(
                carrier,
                pad,
                Transform::from_translation(Vec3::new(0.0, 0.1, -0.7)),
            ),
            true,
        ),
        (shape(carrier, arc.clone(), at(0.6, 0.3, -0.7)), true),
        (shape(carrier, arc.clone(), at(-0.6, 0.3, -0.7)), true),
        (shape(carrier, arc, at(0.3, 0.28, 0.6)), false),
        (shape(carrier, ball, at(-0.5, 0.24, 0.65)), false),
    ];
    let (mut new, mut old) = match surface {
        Some(rest) => (
            SoilForces::new(soil, origin, SPACING, size, rest.clone()).unwrap(),
            soil_dense::SoilForces::new(soil, origin, SPACING, size, rest).unwrap(),
        ),
        None => (
            SoilForces::flat(soil, origin, SPACING, size, 0.01).unwrap(),
            soil_dense::SoilForces::flat(soil, origin, SPACING, size, 0.01).unwrap(),
        ),
    };
    for (n, (collider, belted)) in shapes.into_iter().enumerate() {
        let width = (n % 2 == 0).then_some(0.4);
        let (local_axle, local_forward, pitch_radius) = (Vec3::Z, Vec3::X, 0.3);
        let belt = belted.then_some(SoilBelt {
            carrier,
            sprocket: rotor,
            local_axle,
            local_forward,
            pitch_radius,
        });
        new.insert(
            &w.scene,
            SoilFootprint {
                collider,
                width,
                belt,
            },
        )
        .unwrap();
        let belt = belted.then_some(soil_dense::SoilBelt {
            carrier,
            sprocket: rotor,
            local_axle,
            local_forward,
            pitch_radius,
        });
        old.insert(
            &w.scene,
            soil_dense::SoilFootprint {
                collider,
                width,
                belt,
            },
        )
        .unwrap();
    }
    let index = [carrier, rotor].map(|b| w.scene.body_index(b).unwrap().index());
    let (mut time, mut loads, mut deepest) = (0.0, 0usize, 0.0 as Real);
    for step in 0..(seconds / DT) as usize {
        w.step_with_forces(
            DT,
            |_, _| false,
            |scene, state, h, f| {
                let mut other: Vec<SpatialVector> = f.to_vec();
                new.apply(scene, state, h, f)?;
                old.apply(scene, state, h, &mut other)?;
                for (a, b) in f.iter().zip(&other) {
                    assert!(
                        same(a.linear, b.linear) && same(a.angular, b.angular),
                        "at {time} s"
                    );
                }
                for (collider, _) in shapes {
                    let (a, b) = (new.sample(collider).unwrap(), old.sample(collider).unwrap());
                    assert_eq!(format!("{a:?}"), format!("{b:?}"));
                    loads += a.columns;
                }
                time += h;
                for (n, i) in index.into_iter().enumerate() {
                    let q = state.body_q.host()?[i];
                    let qd = state.body_qd.host()?[i];
                    let (v, mut s) = motion(time, q.position - Vec3::Y * (0.6 * n as Real));
                    s.z += n as Real * (1.0 + 3.0 * (1.3 * time).sin());
                    f[i].linear = (v - qd.linear) * (MASS / h);
                    f[i].angular = (s - qd.angular) * (MASS / h);
                }
                Ok(())
            },
        )
        .unwrap();
        if step % 7 == 0 {
            for k in 0..size[1] {
                for i in 0..size[0] {
                    assert_eq!(new.surface(i, k).to_bits(), old.surface(i, k).to_bits());
                    assert_eq!(new.rut(i, k).to_bits(), old.rut(i, k).to_bits());
                    deepest = deepest.max(new.rut(i, k));
                }
            }
        }
    }
    assert!(loads > 1000 * seconds as usize, "{loads} loaded columns");
    assert_eq!(new.field().total(), {
        let fresh = SoilForces::flat(soil, origin, SPACING, size, 0.0).unwrap();
        fresh.field().total()
    });
    (deepest, new.field().touched_tiles())
}

#[test]
fn soil_on_a_field_is_the_dense_soil_bit_for_bit() {
    let rough: Vec<Real> = (0..121 * 90)
        .map(|c| {
            let (i, k) = ((c % 121) as Real, (c / 121) as Real);
            0.012 * (0.31 * i).sin() * (0.23 * k).cos() + 0.004 * (1.9 * i + 0.7 * k).sin()
        })
        .collect();
    for (soil, surface) in [
        (BekkerSoil::dry_sand(), None),
        (BekkerSoil::loam(), Some(rough)),
    ] {
        let (deepest, tiles) = compare(soil, surface, 8.0);
        println!("deepest rut {deepest} m on {tiles} tiles of {TILE} columns");
        assert!(deepest > 0.03);
    }
}

/// A larger field around the same work changes nothing.
#[test]
fn the_size_of_a_field_does_not_touch_the_forces() {
    let run = |size: [usize; 2]| {
        let mut w = RigidWorld::new().unwrap();
        w.scene.set_gravity(Vec3::ZERO).unwrap();
        let wheel = body(&mut w, Vec3::ZERO);
        let mut desc = ColliderDesc::new(ColliderGeometry::Cylinder {
            half_height: 0.2,
            radius: 0.5,
        });
        desc.parent = Some(wheel);
        desc.pose = Transform::new(
            Vec3::Y * 0.48,
            Quat::from_rotation_x(std::f64::consts::FRAC_PI_2),
        );
        desc.memberships = 0;
        desc.filter = 0;
        let collider = w.scene.insert_collider(desc).unwrap();
        let mut ground =
            SoilForces::flat(BekkerSoil::loam(), [-3.0, -2.0], SPACING, size, 0.0).unwrap();
        let footprint = SoilFootprint {
            collider,
            width: None,
            belt: None,
        };
        ground.insert(&w.scene, footprint).unwrap();
        let index = w.scene.body_index(wheel).unwrap().index();
        let (mut time, mut out) = (0.0, Vec::new());
        let mut spent = std::time::Duration::ZERO;
        for _ in 0..(3.0 / DT) as usize {
            w.step_with_forces(
                DT,
                |_, _| false,
                |scene, state, h, f| {
                    let start = std::time::Instant::now();
                    ground.apply(scene, state, h, f)?;
                    spent += start.elapsed();
                    out.push(f[index].linear.to_array().map(Real::to_bits));
                    time += h;
                    let (q, qd) = (state.body_q.host()?[index], state.body_qd.host()?[index]);
                    let (v, s) = motion(time, q.position);
                    f[index].linear = (v - qd.linear) * (MASS / h);
                    f[index].angular = (s - qd.angular) * (MASS / h);
                    Ok(())
                },
            )
            .unwrap();
        }
        let each = spent / out.len() as u32;
        println!(
            "{size:?}: {each:?} a call, {} bytes",
            ground.field().bytes()
        );
        out
    };
    assert_eq!(run([128, 80]), run([4000, 2000]));
}
