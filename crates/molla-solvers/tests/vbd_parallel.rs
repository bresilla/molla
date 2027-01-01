//! The colour-parallel CPU VBD sweep reproduces the serial sweep bit for bit.

use molla_core::{BodyId, WorldId};
use molla_math::{Real, Transform, Vec3};
use molla_sim::{ClothMaterial, Contacts, Model, ModelBuilder, TetMaterial};
use molla_solvers::{Solver, VbdSolver};

const DT: Real = 1.0 / 60.0;

struct Run {
    q: Vec<Vec3>,
    qd: Vec<Vec3>,
    contacts: usize,
}

fn run(model: &Model, parallel: bool, frames: usize) -> Run {
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(6)
        .with_substeps(2)
        .with_contact_stiffness(1.0e4)
        .with_vt_contact_margin(0.01)
        .with_parallel(parallel);
    let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(8));
    let mut most = 0;
    for _ in 0..frames {
        Solver::step(&mut solver, model, &a, &control, &contacts, DT, &mut b).unwrap();
        most = most.max(solver.last_vt_contact_count());
        std::mem::swap(&mut a, &mut b);
    }
    Run {
        q: a.particle_q.host().unwrap().to_vec(),
        qd: a.particle_qd.host().unwrap().to_vec(),
        contacts: most,
    }
}

fn bits(v: &[Vec3]) -> Vec<[u64; 3]> {
    v.iter()
        .map(|p| [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()])
        .collect()
}

/// Share of the particles in colours of more than 64 particles.
fn split_share(model: &Model) -> f64 {
    let offsets = model.particle_color_offsets.host().unwrap();
    let split: u32 = offsets
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&size| size > 64)
        .sum();
    f64::from(split) / model.particle_count as f64
}

fn assert_same(model: &Model, frames: usize) {
    let serial = run(model, false, frames);
    let parallel = run(model, true, frames);
    assert!(serial.q.iter().all(|p| p.is_finite()), "serial run blew up");
    assert!(serial.contacts > 0, "no soft contact pairs formed");
    let moved = serial
        .q
        .iter()
        .zip(model.initial_particle_q.host().unwrap())
        .map(|(a, b)| (*a - *b).length())
        .fold(0.0, Real::max);
    assert!(moved > 0.05, "particles moved only {moved} m");
    let differ = bits(&serial.q)
        .iter()
        .zip(bits(&parallel.q))
        .filter(|(a, b)| **a != *b)
        .count();
    assert_eq!(differ, 0, "{differ} positions differ from the serial sweep");
    assert_eq!(bits(&serial.qd), bits(&parallel.qd), "velocities differ");
    assert_eq!(serial.contacts, parallel.contacts);
}

fn cube(b: &mut ModelBuilder, origin: Vec3, n: u32, dx: Real, mass: Real) -> Vec<[u32; 4]> {
    let first = b.add_particle(origin, mass, 0.25 * dx, WorldId(0));
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                if i + j + k > 0 {
                    let at = origin + Vec3::new(i as Real, j as Real, k as Real) * dx;
                    b.add_particle(at, mass, 0.25 * dx, WorldId(0));
                }
            }
        }
    }
    let at = |i: u32, j: u32, k: u32| first + (k * n + j) * n + i;
    let mut tets = Vec::new();
    for k in 0..n - 1 {
        for j in 0..n - 1 {
            for i in 0..n - 1 {
                let c = [
                    at(i, j, k),
                    at(i + 1, j, k),
                    at(i, j + 1, k),
                    at(i + 1, j + 1, k),
                    at(i, j, k + 1),
                    at(i + 1, j, k + 1),
                    at(i, j + 1, k + 1),
                    at(i + 1, j + 1, k + 1),
                ];
                tets.extend_from_slice(&[
                    [c[0], c[1], c[3], c[7]],
                    [c[0], c[3], c[2], c[7]],
                    [c[0], c[2], c[6], c[7]],
                    [c[0], c[6], c[4], c[7]],
                    [c[0], c[4], c[5], c[7]],
                    [c[0], c[5], c[1], c[7]],
                ]);
            }
        }
    }
    tets
}

#[test]
fn draping_sheets_match_the_serial_sweep() {
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(1.0e5, 0.3, 5.0e-4, 0.2)
        .unwrap()
        .with_bending(1.0e-5)
        .with_max_stretch(0.05);
    for (k, y) in [0.6, 0.66].into_iter().enumerate() {
        let shift = 0.1 * k as Real;
        let grid = b
            .add_cloth_sheet(
                Vec3::new(-0.4 + shift, y, -0.4),
                Vec3::X * 0.8,
                Vec3::Z * 0.8,
                34,
                34,
                material,
                0.004,
                WorldId(0),
            )
            .unwrap();
        b.set_cloth_mesh_self_collision(grid.mesh.index(), true);
    }
    b.add_shape_sphere(
        BodyId::NONE,
        0.2,
        Transform::from_translation(Vec3::new(0.0, 0.3, 0.0)),
    )
    .unwrap();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let model = b.build().unwrap();
    assert!(split_share(&model) > 0.9, "colours too small to split");
    assert_same(&model, 45);
}

#[test]
fn colliding_tet_cubes_match_the_serial_sweep() {
    let mut b = ModelBuilder::new();
    let dx = 0.03;
    let material = [TetMaterial::neo_hookean(2.0e5, 0.3).unwrap()];
    for (origin, n) in [
        (Vec3::new(-0.15, 0.01, -0.15), 11),
        (Vec3::new(-0.1, 0.41, -0.1), 10),
    ] {
        let tets = cube(&mut b, origin, n, dx, 0.01);
        b.add_tet_mesh_per_material(&tets, &material, &vec![0; tets.len()], None)
            .unwrap();
    }
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let model = b.build().unwrap();
    assert!(split_share(&model) > 0.9, "colours too small to split");
    assert_same(&model, 40);
}
