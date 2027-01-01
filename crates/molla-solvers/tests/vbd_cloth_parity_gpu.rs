//! CPU and GPU VBD agree on FEM membranes, membrane viscosity, coupled plate bending,
//! stretch caps, compressed springs and lagged friction against moving shapes.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_core::{BodyId, WorldId};
use molla_math::{Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::{BodyFlags, BodyParams, ClothMaterial, Contacts, Model, ModelBuilder, State};
use molla_solvers::{Solver, VbdSolver};

const DT: Real = 1.0 / 60.0;
const TOLERANCE: Real = 1.0e-4;

struct Scene {
    model: Model,
    body_velocity: Option<SpatialVector>,
}

fn solver(solver: VbdSolver) -> VbdSolver {
    solver
        .with_iterations(10)
        .with_substeps(4)
        .with_contact_stiffness(2.0e4)
        .with_contact_damping(2.0)
        .with_friction_epsilon(2.0e-3)
}

fn initial_state(scene: &Scene) -> State {
    let mut state = scene.model.state().unwrap();
    if let Some(velocity) = scene.body_velocity {
        state.body_qd.host_mut().unwrap()[0] = velocity;
    }
    state
}

fn run_cpu(scene: &Scene, frames: usize) -> Vec<Vec3> {
    let model = &scene.model;
    let (mut a, mut b) = (initial_state(scene), initial_state(scene));
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    let mut vbd = solver(VbdSolver::new_cpu());
    for _ in 0..frames {
        vbd.step(model, &a, &control, &contacts, DT, &mut b)
            .unwrap();
        std::mem::swap(&mut a, &mut b);
    }
    a.particle_q.host().unwrap().to_vec()
}

fn run_gpu(scene: &mut Scene, frames: usize) -> Vec<Vec3> {
    let engine = Engine::new_gpu().expect("GPU adapter");
    let device = engine.device().unwrap().clone();
    let queue = engine.queue().unwrap().clone();
    scene.model.upload_to_device(&device, &queue).unwrap();
    let model = &scene.model;
    let (mut a, mut b) = (initial_state(scene), initial_state(scene));
    a.upload_to_device(&device, &queue).unwrap();
    b.upload_to_device(&device, &queue).unwrap();
    let mut control = model.control();
    let mut contacts = Contacts::with_capacity(1);
    control.upload_to_device(&device, &queue).unwrap();
    contacts.upload_to_device(&device, &queue).unwrap();
    let mut vbd = solver(VbdSolver::new_gpu(&engine, model).unwrap());
    for _ in 0..frames {
        vbd.step(model, &a, &control, &contacts, DT, &mut b)
            .unwrap();
        std::mem::swap(&mut a, &mut b);
    }
    a.particle_q.download(&device, &queue).unwrap();
    a.particle_q.host().unwrap().to_vec()
}

/// Largest particle separation between the CPU and GPU runs, and the largest CPU travel.
fn compare(build: impl Fn() -> Scene, frames: usize) -> (Real, Real) {
    let start = build().model.initial_particle_q.host().unwrap().to_vec();
    let cpu = run_cpu(&build(), frames);
    let gpu = run_gpu(&mut build(), frames);
    let gap = cpu
        .iter()
        .zip(&gpu)
        .map(|(c, g)| (*c - *g).length())
        .fold(0.0, Real::max);
    let travel = cpu
        .iter()
        .zip(&start)
        .map(|(c, s)| (*c - *s).length())
        .fold(0.0, Real::max);
    (gap, travel)
}

fn hanging_sheet() -> Scene {
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(5.0e5, 0.3, 5.0e-4, 0.2)
        .unwrap()
        .with_bending(2.0e-3)
        .with_viscosity(2.0e3);
    let grid = b
        .add_cloth_sheet(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::X * 0.4,
            Vec3::Z * 0.3,
            9,
            7,
            material,
            0.01,
            WorldId(0),
        )
        .unwrap();
    b.pin_particle(grid.particle(0, 0));
    b.pin_particle(grid.particle(0, 6));
    Scene {
        model: b.build().unwrap(),
        body_velocity: None,
    }
}

fn capped_sheet() -> Scene {
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(2.0e4, 0.3, 5.0e-4, 0.3)
        .unwrap()
        .with_max_stretch(0.02);
    let grid = b
        .add_cloth_sheet(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::X * 0.4,
            Vec3::Y * -0.4,
            9,
            9,
            material,
            0.01,
            WorldId(0),
        )
        .unwrap();
    for i in 0..9 {
        b.pin_particle(grid.particle(i, 0));
    }
    Scene {
        model: b.build().unwrap(),
        body_velocity: None,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Shapes {
    Ground,
    Belt,
    Table,
    Edges,
}

fn sheet_on_shapes(shapes: Shapes) -> Scene {
    let mut b = ModelBuilder::new();
    let table = b.add_body(
        BodyParams::new()
            .with_mass(0.0)
            .with_flags(BodyFlags::KINEMATIC)
            .with_pose(Transform::from_translation(Vec3::new(0.0, 0.2, 0.0))),
    );
    let half = if shapes == Shapes::Edges {
        Vec3::new(0.15, 0.02, 0.3)
    } else {
        Vec3::new(0.7, 0.02, 0.7)
    };
    if matches!(shapes, Shapes::Table | Shapes::Edges) {
        let top = b.add_shape_box(table, half, Transform::IDENTITY).unwrap();
        b.set_shape_material(top, 0.6, 0.0).unwrap();
    }
    if matches!(shapes, Shapes::Belt | Shapes::Edges) {
        let centre = if shapes == Shapes::Edges { 0.32 } else { 0.0 };
        let pose = Transform::new(Vec3::new(centre, 0.18, 0.0), Quat::from_rotation_z(0.15));
        let belt = b.add_shape_box(BodyId::NONE, half, pose).unwrap();
        b.set_shape_material(belt, 0.4, 0.0).unwrap();
        b.set_shape_surface_velocity(belt, Vec3::new(0.0, 0.0, 0.3))
            .unwrap();
    }
    let ground = b
        .add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    b.set_shape_material(ground, 0.5, 0.0).unwrap();
    let tilt = Quat::from_rotation_z(if shapes == Shapes::Belt { 0.15 } else { 0.0 });
    let origin = match shapes {
        Shapes::Ground => Vec3::new(-0.15, 0.05, -0.2),
        Shapes::Belt => Vec3::new(0.0, 0.18, 0.0) + tilt * Vec3::new(-0.3, 0.045, -0.2),
        _ => Vec3::new(-0.15, 0.25, -0.2),
    };
    let material = ClothMaterial::neo_hookean(1.0e5, 0.3, 5.0e-4, 0.2)
        .unwrap()
        .with_bending(1.0e-4);
    b.add_cloth_sheet(
        origin,
        tilt * Vec3::X * 0.6,
        Vec3::Z * 0.4,
        13,
        9,
        material,
        0.01,
        WorldId(0),
    )
    .unwrap();
    Scene {
        model: b.build().unwrap(),
        body_velocity: Some(SpatialVector {
            linear: Vec3::new(0.2, 0.0, 0.0),
            angular: Vec3::Y * 0.5,
        }),
    }
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-deformables-gpu"]
fn membranes_bending_and_viscosity_match_the_cpu() {
    let (gap, travel) = compare(hanging_sheet, 30);
    eprintln!("hanging sheet: CPU-GPU gap {gap:.3e} m over {travel:.3} m travel");
    assert!(travel > 0.05, "sheet barely moved: {travel}");
    assert!(gap < TOLERANCE, "CPU-GPU gap {gap}");
}

/// Two springs at half their rest length between pinned ends, stiffer (k = 1e5) than the
/// inertia of the middle particle (m / h² = 5760), so only the PSD clamp keeps the block convex.
fn compressed_pair() -> Scene {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    b.set_linear_damping(2.0);
    let a = b.add_particle(Vec3::new(-0.5, 1.0, 0.0), 0.1, 0.01, WorldId(0));
    let p = b.add_particle(Vec3::new(0.0, 1.01, 0.0), 0.1, 0.01, WorldId(0));
    let c = b.add_particle(Vec3::new(0.5, 1.0, 0.0), 0.1, 0.01, WorldId(0));
    b.pin_particle(a);
    b.pin_particle(c);
    b.add_distance_constraint(a, p, 1.0, 1.0e-5, 10.0);
    b.add_distance_constraint(p, c, 1.0, 1.0e-5, 10.0);
    Scene {
        model: b.build().unwrap(),
        body_velocity: None,
    }
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-deformables-gpu"]
fn compressed_springs_buckle_like_the_cpu() {
    let (gap, travel) = compare(compressed_pair, 120);
    eprintln!("compressed pair: CPU-GPU gap {gap:.3e} m over {travel:.3} m travel");
    assert!(travel > 0.8, "pair did not buckle: {travel}");
    assert!(gap < TOLERANCE, "CPU-GPU gap {gap}");
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-deformables-gpu"]
fn stretch_caps_match_the_cpu() {
    let (gap, travel) = compare(capped_sheet, 30);
    eprintln!("capped sheet: CPU-GPU gap {gap:.3e} m over {travel:.3} m travel");
    assert!(travel > 0.005, "sheet barely moved: {travel}");
    assert!(gap < TOLERANCE, "CPU-GPU gap {gap}");
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-deformables-gpu"]
fn lagged_friction_on_moving_shapes_matches_the_cpu() {
    for (shapes, name) in [
        (Shapes::Ground, "ground"),
        (Shapes::Belt, "belt"),
        (Shapes::Table, "table"),
    ] {
        let (gap, travel) = compare(|| sheet_on_shapes(shapes), 40);
        eprintln!("{name}: CPU-GPU gap {gap:.3e} m over {travel:.3} m travel");
        assert!(travel > 0.03, "{name}: sheet barely moved: {travel}");
        assert!(gap < TOLERANCE, "{name}: CPU-GPU gap {gap}");
    }
}

/// Over box edges the drape is chaotic (contact onsets amplify float differences), so the
/// GPU only has to follow the CPU drape and its centroid.
#[test]
#[ignore = "needs a real wgpu adapter — run via make test-deformables-gpu"]
fn edge_drape_follows_the_cpu() {
    let cpu = run_cpu(&sheet_on_shapes(Shapes::Edges), 40);
    let gpu = run_gpu(&mut sheet_on_shapes(Shapes::Edges), 40);
    let gap = cpu
        .iter()
        .zip(&gpu)
        .map(|(a, b)| (*a - *b).length())
        .fold(0.0, Real::max);
    let centroid = (cpu.iter().copied().sum::<Vec3>() - gpu.iter().copied().sum::<Vec3>()).length()
        / cpu.len() as Real;
    let lowest = cpu.iter().map(|p| p.y).fold(Real::INFINITY, Real::min);
    eprintln!(
        "edges: CPU-GPU gap {gap:.3e} m, centroid {centroid:.3e} m, lowest CPU node {lowest:.3} m"
    );
    assert!(lowest < 0.2, "sheet did not drape over the edges: {lowest}");
    assert!(gap < 0.03, "CPU-GPU gap {gap}");
    assert!(centroid < 0.005, "CPU-GPU centroid gap {centroid}");
}

#[test]
#[ignore = "needs a real wgpu adapter — run via make test-deformables-gpu"]
fn particle_beyond_the_gpu_hinge_cap_is_refused() {
    let spokes = 30u32;
    let mut vertices = vec![Vec3::new(0.0, 1.0, 0.0)];
    vertices.extend((0..spokes).map(|k| {
        let a = std::f64::consts::TAU * Real::from(k) / Real::from(spokes);
        Vec3::new(0.2 * a.cos(), 1.0, 0.2 * a.sin())
    }));
    let triangles: Vec<[u32; 3]> = (0..spokes)
        .map(|k| [0, 1 + k, 1 + (k + 1) % spokes])
        .collect();
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(1.0e5, 0.3, 5.0e-4, 0.2)
        .unwrap()
        .with_bending(1.0e-3);
    b.add_cloth_mesh(&vertices, &triangles, material, 0.01, WorldId(0))
        .unwrap();
    let mut scene = Scene {
        model: b.build().unwrap(),
        body_velocity: None,
    };
    let fan = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_gpu(&mut scene, 1)));
    let message = fan
        .err()
        .and_then(|e| e.downcast_ref::<String>().cloned())
        .expect("GPU step must refuse the fan");
    assert!(message.contains("bending hinges"), "{message}");
}
