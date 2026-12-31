//! A ball of the rigid world on a cloth: it bounces as one the cloth solver carries itself, nothing
//! is gained or lost in the exchange, and without the cloth it falls through.

use molla_core::WorldId;
use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry};
use molla_sim::{BodyParams, ClothMaterial, ColliderMass, MassProperties, Model, ModelBuilder};
use molla_solvers::VbdSolver;
use molla_solvers::cloth_coupling::{ClothCoupling, ClothLink};
use molla_solvers::rigid_world::RigidWorld;

const DT: Real = 1.0 / 480.0;
/// Iterations a step: with 40 the solver loses a tenth of the exchanged momentum by itself.
const ITERATIONS: usize = 160;
const SIDE: Real = 1.0;
const NODES: u32 = 25;
const MASS: Real = 0.5;
const RADIUS: Real = 0.09;
const AREAL: Real = 0.4;
const STRETCH: Real = 0.04;

fn inertia() -> Mat3 {
    Mat3::from_diagonal(Vec3::splat(0.4 * MASS * RADIUS * RADIUS))
}

/// A sheet at height zero and a ball at `at`, both for the cloth solver.
fn sheet(at: Vec3, pinned: bool) -> (Model, usize) {
    let mut b = ModelBuilder::new();
    let thickness = 1.0e-3;
    let material = ClothMaterial::neo_hookean(1.6e3 / thickness, 0.3, thickness, AREAL)
        .unwrap()
        .with_bending(0.0);
    let corner = Vec3::new(-0.5 * SIDE, 0.0, -0.5 * SIDE);
    let grid = b
        .add_cloth_sheet(
            corner,
            Vec3::X * SIDE,
            Vec3::Z * SIDE,
            NODES,
            NODES,
            material,
            0.008,
            WorldId(0),
        )
        .unwrap();
    if pinned {
        for i in 0..NODES {
            for (x, y) in [(i, 0), (i, NODES - 1), (0, i), (NODES - 1, i)] {
                b.pin_particle(grid.particle(x, y));
            }
        }
    }
    let ball = b.add_body(
        BodyParams::new()
            .with_mass(MASS)
            .with_inertia(inertia())
            .with_pose(Transform::from_translation(at)),
    );
    let shape = b
        .add_shape_sphere(ball, RADIUS, Transform::IDENTITY)
        .unwrap();
    b.set_shape_material(shape, 0.3, 0.0).unwrap();
    (b.build().unwrap(), ball.index())
}

fn solver() -> VbdSolver {
    VbdSolver::new_cpu()
        .with_iterations(ITERATIONS)
        .with_contact_stiffness(2.0e4)
}

fn ball(at: Vec3) -> (RigidWorld, BodyHandle) {
    let mut world = RigidWorld::new().unwrap();
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(at)),
            additional_mass: Some(MassProperties {
                mass: MASS,
                local_com: Vec3::ZERO,
                inertia: inertia(),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut desc = ColliderDesc::new(ColliderGeometry::Ball { radius: RADIUS });
    desc.parent = Some(body);
    desc.mass = ColliderMass::Mass(0.0);
    world.scene.insert_collider(desc).unwrap();
    (world, body)
}

fn stretch(points: &mut [Vec3]) {
    for p in points {
        (p.x, p.z) = (p.x * (1.0 + STRETCH), p.z * (1.0 + STRETCH));
    }
}

fn coupled(at: Vec3, pinned: bool) -> (RigidWorld, BodyHandle, ClothCoupling) {
    let (world, body) = ball(at);
    let (model, stand_in) = sheet(at, pinned);
    let links = vec![ClothLink { body, stand_in }];
    let mut cloth = ClothCoupling::new(model, solver(), links).unwrap();
    if pinned {
        stretch(cloth.points_mut().unwrap());
    }
    (world, body, cloth)
}

const START: Vec3 = Vec3::new(0.03, 0.45, -0.02);

/// Height of the first bounce of a ball the cloth solver carries itself.
fn own_bounce(dt: Real) -> Real {
    use molla_geometry::CollisionPipeline;
    use molla_solvers::Solver;
    let (model, own) = sheet(START, true);
    let mut solver = solver();
    let (mut state, mut next) = (model.state().unwrap(), model.state().unwrap());
    stretch(state.particle_q.host_mut().unwrap());
    let control = model.control();
    let mut contacts = molla_sim::Contacts::with_capacity(1024);
    let mut pipeline = CollisionPipeline::new();
    let mut landed = false;
    loop {
        pipeline.collide(&model, &state, &mut contacts).unwrap();
        solver
            .step(&model, &state, &control, &contacts, dt, &mut next)
            .unwrap();
        std::mem::swap(&mut state, &mut next);
        let y = state.body_q.host().unwrap()[own].position.y;
        landed |= y < 0.5 * RADIUS;
        if landed && y > RADIUS && state.body_qd.host().unwrap()[own].linear.y < 0.0 {
            return y;
        }
    }
}

fn coupled_bounce(dt: Real) -> Real {
    let (mut world, body, mut cloth) = coupled(START, true);
    let mut landed = false;
    loop {
        cloth.step(&mut world, dt).unwrap();
        let y = world.scene.body_pose(body).unwrap().position.y;
        landed |= y < 0.5 * RADIUS;
        if landed && y > RADIUS && world.scene.body_velocity(body).unwrap().linear.y < 0.0 {
            return y;
        }
    }
}

/// The rigid world and the cloth solver move a body by different rules within a step, so both
/// bounces agree only as the steps get shorter. Limits set beforehand: the difference shrinks with
/// every halving, and at 1/1920 s it is under 2 % of the height.
#[test]
#[ignore = "takes two hours"]
fn a_common_ball_bounces_as_one_carried_by_the_cloth_solver() {
    let apart: Vec<Real> = [1.0, 2.0, 4.0]
        .iter()
        .map(|finer| {
            let [own, common] = [own_bounce(DT / finer), coupled_bounce(DT / finer)];
            println!(
                "step 1/{:.0} s: apart {:.2} % (carried by the cloth {:.1} mm, common {:.1} mm)",
                finer / DT,
                100.0 * (common / own - 1.0).abs(),
                1e3 * own,
                1e3 * common
            );
            (common / own - 1.0).abs()
        })
        .collect();
    assert!(apart[1] < apart[0] && apart[2] < apart[1] && apart[2] < 0.02);
}

/// A free sheet and a ball thrown at it: their momentum changes by gravity alone.
#[test]
fn the_exchange_keeps_the_momentum() {
    let (mut world, body, mut cloth) = coupled(Vec3::new(0.1, 0.12, 0.05), false);
    let push = SpatialVector::new(Vec3::new(0.4, -2.0, 0.1), Vec3::new(1.0, 0.0, 3.0));
    world.scene.set_body_velocity(body, push).unwrap();
    let node: Vec<Real> = {
        let inverse = cloth.model.particle_inv_mass.host().unwrap();
        inverse.iter().map(|w| 1.0 / w).collect()
    };
    let total = |world: &RigidWorld, cloth: &ClothCoupling| {
        let sheet: Vec3 = node
            .iter()
            .zip(cloth.velocities())
            .map(|(m, v)| *v * *m)
            .sum();
        sheet + world.scene.body_velocity(body).unwrap().linear * MASS
    };
    let weight = Vec3::NEG_Y * molla_math::GRAVITY * (MASS + node.iter().sum::<Real>());
    let (start, mut time, mut hit): (Vec3, Real, Real) = (total(&world, &cloth), 0.0, 0.0);
    let mut worst: Real = 0.0;
    for _ in 0..96 {
        cloth.step(&mut world, DT).unwrap();
        time += DT;
        hit += cloth.load_on(0).unwrap().linear.y * DT;
        worst = worst.max((total(&world, &cloth) - start - weight * time).length());
    }
    println!("the sheet gave the ball {hit:.3} N s, momentum off by {worst:.2e} N s");
    assert!(hit > 0.1, "the ball did not hit the sheet");
    assert!(worst < 0.01 * hit);
}

/// How far the cloth solver alone is off in the same throw, with `iterations` a step.
#[test]
fn the_cloth_solver_alone_keeps_the_momentum_with_enough_iterations() {
    use molla_geometry::CollisionPipeline;
    use molla_solvers::Solver;
    for iterations in [40, ITERATIONS] {
        let (model, own) = sheet(Vec3::new(0.1, 0.12, 0.05), false);
        let mut solver = solver().with_iterations(iterations);
        let (mut state, mut next) = (model.state().unwrap(), model.state().unwrap());
        state.body_qd.host_mut().unwrap()[own] =
            SpatialVector::new(Vec3::new(0.4, -2.0, 0.1), Vec3::new(1.0, 0.0, 3.0));
        let (control, mut contacts) = (model.control(), molla_sim::Contacts::with_capacity(1024));
        let mut pipeline = CollisionPipeline::new();
        let node: Vec<Real> = {
            let inverse = model.particle_inv_mass.host().unwrap();
            inverse.iter().map(|w| 1.0 / w).collect()
        };
        let total = |state: &molla_sim::State| {
            let v = state.particle_qd.host().unwrap();
            let sheet: Vec3 = node.iter().zip(v).map(|(m, v)| *v * *m).sum();
            sheet + state.body_qd.host().unwrap()[own].linear * MASS
        };
        let weight = Vec3::NEG_Y * molla_math::GRAVITY * (MASS + node.iter().sum::<Real>());
        let start = total(&state);
        let mut worst: Real = 0.0;
        for step in 1..=96 {
            pipeline.collide(&model, &state, &mut contacts).unwrap();
            solver
                .step(&model, &state, &control, &contacts, DT, &mut next)
                .unwrap();
            std::mem::swap(&mut state, &mut next);
            let off = total(&state) - start - weight * (f64::from(step) * DT);
            worst = worst.max(off.length());
        }
        println!("cloth solver alone, {iterations} iterations: momentum off by {worst:.2e} N s");
        assert!(iterations < ITERATIONS || worst < 1e-3);
    }
}

/// The counter-test: with no link the ball does not feel the sheet.
#[test]
fn without_the_link_the_ball_falls_through() {
    let (mut world, body) = ball(START);
    let (model, _) = sheet(Vec3::new(0.0, 5.0, 0.0), true);
    let mut cloth = ClothCoupling::new(model, solver(), Vec::new()).unwrap();
    for _ in 0..(0.5 / DT) as usize {
        cloth.step(&mut world, DT).unwrap();
    }
    assert!(world.scene.body_pose(body).unwrap().position.y < -0.5);
}

/// Saved in the middle of a landing, ball and sheet go on bit for bit.
#[test]
fn a_restored_landing_goes_on_bit_for_bit() {
    let (mut world, body, mut cloth) = coupled(START, true);
    let mut landed = 0;
    while landed < 12 {
        cloth.step(&mut world, DT).unwrap();
        landed += usize::from(cloth.load_on(0).unwrap().linear.y > 1.0);
    }
    let saved = (world.save().unwrap(), cloth.save().unwrap());
    let (mut again, same, mut sheet) = coupled(START, true);
    again.restore(&saved.0).unwrap();
    sheet.restore(&saved.1).unwrap();
    assert!(sheet.save().unwrap() == saved.1);
    for step in 0..120 {
        cloth.step(&mut world, DT).unwrap();
        sheet.step(&mut again, DT).unwrap();
        let (a, b) = (
            world.scene.body_pose(body).unwrap(),
            again.scene.body_pose(same).unwrap(),
        );
        assert!(a == b && cloth.points() == sheet.points(), "step {step}");
    }
}
