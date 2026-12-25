//! VBD particles and rigid bodies exchanging contact forces.

use molla_core::BodyId;
use molla_core::WorldId;
use molla_math::{Mat3, Real, Transform, Vec3};
use molla_sim::{BodyParams, ClothGrid, ClothMaterial, Contacts, Model, ModelBuilder, State};
use molla_solvers::{Solver, VbdSolver};

const G: Real = molla_math::GRAVITY;
const HALF: Real = 0.1;
const BOX_MASS: Real = 1.0;

fn add_box(b: &mut ModelBuilder, centre: Vec3) -> BodyId {
    add_box_shape(b, centre).0
}

fn add_box_shape(b: &mut ModelBuilder, centre: Vec3) -> (BodyId, molla_core::ShapeId) {
    let i = BOX_MASS * (2.0 * HALF).powi(2) / 6.0;
    let body = b.add_body(
        BodyParams::new()
            .with_mass(BOX_MASS)
            .with_inertia(Mat3::from_diagonal(Vec3::splat(i)))
            .with_pose(Transform::from_translation(centre)),
    );
    let shape = b
        .add_shape_box(body, Vec3::splat(HALF), Transform::IDENTITY)
        .unwrap();
    (body, shape)
}

/// Horizontal sheet centred on the origin.
fn hammock(b: &mut ModelBuilder, size: Real, n: u32, youngs: Real, viscosity: Real) -> ClothGrid {
    let material = ClothMaterial::neo_hookean(youngs, 0.3, 1.0e-3, 0.5)
        .unwrap()
        .with_viscosity(viscosity);
    b.add_cloth_sheet(
        Vec3::new(-size / 2.0, 0.0, -size / 2.0),
        Vec3::X * size,
        Vec3::Z * size,
        n,
        n,
        material,
        0.01,
        WorldId(0),
    )
    .unwrap()
}

fn momentum(model: &Model, state: &State, body: BodyId) -> Vec3 {
    let inv_mass = model.particle_inv_mass.host().unwrap();
    let qd = state.particle_qd.host().unwrap();
    let cloth: Vec3 = qd
        .iter()
        .zip(inv_mass)
        .filter(|(_, w)| **w > 0.0)
        .map(|(v, w)| *v / *w)
        .sum();
    cloth + state.body_qd.host().unwrap()[body.index()].linear * BOX_MASS
}

#[test]
fn box_thrown_into_free_cloth_conserves_momentum() {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    hammock(&mut b, 0.6, 13, 2.0e5, 0.0);
    let body = add_box(&mut b, Vec3::new(0.0, HALF + 0.03, 0.0));
    let model = b.build().unwrap();
    let mut a = model.state().unwrap();
    let mut s = model.state().unwrap();
    a.body_qd.host_mut().unwrap()[body.index()].linear = Vec3::new(0.0, -1.0, 0.0);
    let start = momentum(&model, &a, body);
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(30)
        .with_substeps(10)
        .with_contact_stiffness(2.0e4);
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    let mut worst: Real = 0.0;
    let mut cloth_speed: Real = 0.0;
    for _ in 0..60 {
        Solver::step(
            &mut solver,
            &model,
            &a,
            &control,
            &contacts,
            1.0 / 60.0,
            &mut s,
        )
        .unwrap();
        std::mem::swap(&mut a, &mut s);
        worst = worst.max((momentum(&model, &a, body) - start).length() / start.length());
        let qd = a.particle_qd.host().unwrap();
        cloth_speed = cloth_speed.max(-qd.iter().map(|v| v.y).sum::<Real>() / qd.len() as Real);
    }
    let box_speed = -a.body_qd.host().unwrap()[body.index()].linear.y;
    eprintln!(
        "thrown box: momentum drift {:.4}%, box {box_speed:.4} m/s, cloth {cloth_speed:.4} m/s",
        100.0 * worst
    );
    assert!(
        cloth_speed > 0.3,
        "cloth must be carried along by the box: {cloth_speed}"
    );
    assert!(
        box_speed < 0.95,
        "box must lose momentum to the cloth: {box_speed}"
    );
    assert!(worst < 0.01, "momentum drift {worst}");
}

#[test]
fn hammock_catches_dropped_box() {
    let size = 0.6;
    let n = 13;
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.5);
    let grid = hammock(&mut b, size, n, 2.0e6, 0.0);
    for iy in 0..n {
        b.pin_particle(grid.particle(0, iy));
        b.pin_particle(grid.particle(n - 1, iy));
    }
    let body = add_box(&mut b, Vec3::new(0.0, 0.3, 0.0));
    let model = b.build().unwrap();
    let mut a = model.state().unwrap();
    let mut s = model.state().unwrap();
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(30)
        .with_substeps(10)
        .with_contact_stiffness(5.0e4)
        .with_contact_damping(20.0);
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    let mut lowest = Real::INFINITY;
    for _ in 0..120 {
        Solver::step(
            &mut solver,
            &model,
            &a,
            &control,
            &contacts,
            1.0 / 60.0,
            &mut s,
        )
        .unwrap();
        std::mem::swap(&mut a, &mut s);
        lowest = lowest.min(a.body_q.host().unwrap()[body.index()].position.y);
    }
    let q = a.particle_q.host().unwrap();
    let centre = q[grid.particle(n / 2, n / 2) as usize];
    let box_q = a.body_q.host().unwrap()[body.index()];
    let speed = a.body_qd.host().unwrap()[body.index()].linear.length();
    let gap = box_q.position.y - HALF - centre.y;
    eprintln!(
        "hammock: box y {:.4} lowest {lowest:.4}, cloth centre y {:.4}, gap {gap:.4}, speed {speed:.5}",
        box_q.position.y, centre.y
    );
    assert!(
        centre.y < -0.02,
        "cloth must sag under the box: {}",
        centre.y
    );
    assert!(
        gap > -0.02 && gap < 0.03,
        "box must rest on the cloth: gap {gap}"
    );
    assert!(
        lowest > centre.y - 0.05,
        "box must not fall through the cloth"
    );
}

#[test]
fn particle_sliding_on_ground_stops_at_coulomb_distance() {
    let mu = 0.4;
    let v0 = 2.0;
    let mut b = ModelBuilder::new();
    let p = b.add_particle(Vec3::new(0.0, 0.05, 0.0), 0.1, 0.05, WorldId(0));
    let ground = b
        .add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    b.set_shape_material(ground, mu, 0.0).unwrap();
    let model = b.build().unwrap();
    let mut a = model.state().unwrap();
    let mut s = model.state().unwrap();
    a.particle_qd.host_mut().unwrap()[p as usize] = Vec3::new(v0, 0.0, 0.0);
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(10)
        .with_substeps(4)
        .with_contact_stiffness(1.0e5)
        .with_friction_epsilon(1.0e-3);
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    for _ in 0..120 {
        Solver::step(
            &mut solver,
            &model,
            &a,
            &control,
            &contacts,
            1.0 / 60.0,
            &mut s,
        )
        .unwrap();
        std::mem::swap(&mut a, &mut s);
    }
    let travelled = a.particle_q.host().unwrap()[p as usize].x;
    let theory = v0 * v0 / (2.0 * mu * G);
    let error = (travelled - theory).abs() / theory;
    eprintln!(
        "sliding particle: {travelled:.4} m vs {theory:.4} m ({:.2}%)",
        100.0 * error
    );
    assert!(
        error < 0.03,
        "slide distance {travelled} vs Coulomb {theory}"
    );
}

#[test]
fn particle_on_moving_kinematic_board_is_dragged_by_friction() {
    let mut b = ModelBuilder::new();
    let p = b.add_particle(Vec3::new(0.0, 0.05, 0.0), 0.1, 0.05, WorldId(0));
    let board = b.add_body(
        BodyParams::new()
            .with_mass(0.0)
            .with_flags(molla_sim::BodyFlags::KINEMATIC)
            .with_pose(Transform::from_translation(Vec3::new(0.0, -0.05, 0.0))),
    );
    let shape = b
        .add_shape_box(board, Vec3::new(2.0, 0.05, 2.0), Transform::IDENTITY)
        .unwrap();
    b.set_shape_material(shape, 0.5, 0.0).unwrap();
    let model = b.build().unwrap();
    let mut a = model.state().unwrap();
    let mut s = model.state().unwrap();
    a.body_qd.host_mut().unwrap()[board.index()].linear = Vec3::new(0.5, 0.0, 0.0);
    let mut solver = VbdSolver::new_cpu().with_iterations(10).with_substeps(4);
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    for _ in 0..60 {
        Solver::step(
            &mut solver,
            &model,
            &a,
            &control,
            &contacts,
            1.0 / 60.0,
            &mut s,
        )
        .unwrap();
        std::mem::swap(&mut a, &mut s);
    }
    let v = a.particle_qd.host().unwrap()[p as usize];
    eprintln!("dragged particle velocity {v:?}");
    assert!(
        (v.x - 0.5).abs() < 0.01,
        "particle must move with the board: {v:?}"
    );
}

/// Box dropped on a ground plane with one free particle far away; `pipeline` selects whether
/// the collision pipeline's contacts reach the solver.
fn drop_box_on_ground(pipeline: bool) -> (Real, Real) {
    let mut b = ModelBuilder::new();
    b.add_particle(Vec3::new(5.0, 1.0, 0.0), 0.1, 0.01, WorldId(0));
    let ground = b
        .add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    b.set_shape_material(ground, 0.5, 0.0).unwrap();
    let (body, shape) = add_box_shape(&mut b, Vec3::new(0.0, 0.4, 0.0));
    b.set_shape_gap(shape, 0.06).unwrap();
    let model = b.build().unwrap();
    let mut a = model.state().unwrap();
    let mut s = model.state().unwrap();
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(10)
        .with_substeps(8)
        .with_contact_stiffness(1.0e5)
        .with_contact_damping(50.0);
    let control = model.control();
    let mut contacts = Contacts::with_capacity(64);
    let mut collision = molla_geometry::CollisionPipeline::new();
    let mut lowest = Real::INFINITY;
    for _ in 0..120 {
        if pipeline {
            collision.collide(&model, &a, &mut contacts).unwrap();
        }
        Solver::step(
            &mut solver,
            &model,
            &a,
            &control,
            &contacts,
            1.0 / 60.0,
            &mut s,
        )
        .unwrap();
        std::mem::swap(&mut a, &mut s);
        lowest = lowest.min(a.body_q.host().unwrap()[body.index()].position.y);
    }
    let speed = a.body_qd.host().unwrap()[body.index()].linear.length();
    eprintln!(
        "box on ground (pipeline {pipeline}): y {:.4} lowest {lowest:.4} speed {speed:.5}",
        a.body_q.host().unwrap()[body.index()].position.y
    );
    (lowest, speed)
}

#[test]
fn box_rests_on_ground_through_pipeline_contacts() {
    let (lowest, speed) = drop_box_on_ground(true);
    assert!(lowest > HALF - 0.01, "box sank into the ground: {lowest}");
    assert!(speed < 0.01, "box must come to rest: {speed}");
    let (lowest, _) = drop_box_on_ground(false);
    assert!(
        lowest < 0.0,
        "without pipeline contacts the box falls through: {lowest}"
    );
}

/// Largest upward box speed after a drop into a pinned hammock of membrane viscosity `eta`.
fn hammock_rebound(eta: Real) -> Real {
    let n = 13;
    let mut b = ModelBuilder::new();
    let grid = hammock(&mut b, 0.6, n, 2.0e6, eta);
    for iy in 0..n {
        b.pin_particle(grid.particle(0, iy));
        b.pin_particle(grid.particle(n - 1, iy));
    }
    let body = add_box(&mut b, Vec3::new(0.0, 0.3, 0.0));
    let model = b.build().unwrap();
    let mut a = model.state().unwrap();
    let mut s = model.state().unwrap();
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(20)
        .with_substeps(8)
        .with_contact_stiffness(5.0e4)
        .with_contact_damping(20.0);
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    let mut rebound: Real = 0.0;
    for _ in 0..45 {
        Solver::step(
            &mut solver,
            &model,
            &a,
            &control,
            &contacts,
            1.0 / 60.0,
            &mut s,
        )
        .unwrap();
        std::mem::swap(&mut a, &mut s);
        rebound = rebound.max(a.body_qd.host().unwrap()[body.index()].linear.y);
    }
    rebound
}

#[test]
fn membrane_viscosity_absorbs_the_hammock_rebound() {
    let (elastic, viscous) = (hammock_rebound(0.0), hammock_rebound(1.0e5));
    eprintln!("hammock rebound: elastic {elastic:.3} m/s, viscous {viscous:.3} m/s");
    assert!(
        elastic > 0.8,
        "an undamped membrane throws the box back: {elastic}"
    );
    assert!(
        viscous < 0.3 * elastic,
        "membrane viscosity must absorb the rebound: {viscous} vs {elastic}"
    );
}

/// Spring cloth laid 0.2 m off-centre over a static crate; returns the centre particle's
/// position at 2 s and at 6 s.
fn off_centre_crate_drape(friction: Real) -> (Vec3, Vec3) {
    let (crate_at, half) = (Vec3::new(0.0, 0.25, 0.0), Vec3::new(0.3, 0.25, 0.25));
    let (nodes, size) = (14u32, 1.2);
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.45);
    b.set_default_friction(friction).unwrap();
    let corner = Vec3::new(0.2 - size / 2.0, crate_at.y + half.y + 0.05, -size / 2.0);
    let (first, _, _) = b.add_cloth_grid(
        corner,
        Vec3::X * size,
        Vec3::Z * size,
        nodes,
        nodes,
        0.05,
        0.02,
        5.0e-6,
        0.1,
        WorldId(0),
    );
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    b.add_shape_box(BodyId::NONE, half, Transform::from_translation(crate_at))
        .unwrap();
    let model = b.build().unwrap();
    let mut a = model.state().unwrap();
    let mut s = model.state().unwrap();
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(12)
        .with_contact_stiffness(6.0e4);
    let (control, contacts) = (model.control(), Contacts::with_capacity(0));
    let centre = (first + 7 * nodes + 7) as usize;
    let mut early = Vec3::ZERO;
    for step in 1..=240 * 6 {
        Solver::step(
            &mut solver,
            &model,
            &a,
            &control,
            &contacts,
            1.0 / 240.0,
            &mut s,
        )
        .unwrap();
        std::mem::swap(&mut a, &mut s);
        if step == 480 {
            early = a.particle_q.host().unwrap()[centre];
        }
    }
    (early, a.particle_q.host().unwrap()[centre])
}

#[test]
fn spring_cloth_off_a_static_crate_is_held_by_friction() {
    let (held_early, held) = off_centre_crate_drape(0.5);
    let (_, slid) = off_centre_crate_drape(0.0);
    eprintln!("crate drape centre: friction 0.5 {held_early:?} -> {held:?}, friction 0 {slid:?}");
    assert!(
        slid.x > 0.3 && slid.y < 0.1,
        "without friction the heavier side pulls the cloth off the crate: {slid:?}"
    );
    assert!(
        held.y > 0.45 && held.x < 0.3,
        "friction keeps the cloth on the crate: {held:?}"
    );
    assert!(
        (held - held_early).length() < 0.005,
        "the held cloth must not creep: {held_early:?} -> {held:?}"
    );
}
