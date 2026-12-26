//! Implicit joint drives solved together through the articulation's joint-space response.

use molla_math::{Mat3, SpatialVector, Transform, Vec3};
use molla_sim::joint_control::{JointAxis, JointMotor, MotorModel};
use molla_sim::runtime::{BodyDesc, BodyHandle, JointDesc, JointHandle};
use molla_sim::{BodyParams, JointTargetMode, JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;

const H: f64 = 0.01;

fn world() -> RigidWorld {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    world.solver.substeps = 1;
    world
}

fn body(world: &mut RigidWorld, mass: f64, position: Vec3, com: Vec3) -> BodyHandle {
    world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(position)),
            additional_mass: Some(MassProperties {
                mass,
                local_com: com,
                inertia: Mat3::from_diagonal(Vec3::new(0.3, 0.5, 0.7) * mass),
            }),
            ..Default::default()
        })
        .unwrap()
}

fn dof(world: &RigidWorld, joint: JointHandle) -> usize {
    let j = world.scene.joint_index(joint).unwrap().index();
    world.scene.model().joint_dof_offset.host().unwrap()[j] as usize
}

fn coordinate(world: &RigidWorld, joint: JointHandle) -> usize {
    let j = world.scene.joint_index(joint).unwrap().index();
    world.scene.model().joint_coord_offset.host().unwrap()[j] as usize
}

#[test]
fn floating_parent_drive_meets_the_end_of_step_law() {
    let mut world = world();
    let mass = 0.001;
    let parent = body(&mut world, 0.25 * mass, Vec3::ZERO, Vec3::ZERO);
    let child = body(&mut world, mass, Vec3::ZERO, Vec3::ZERO);
    let joint = world
        .scene
        .insert_joint(JointDesc {
            parent: Some(parent),
            child,
            kind: JointType::Prismatic,
            axis: Vec3::Z,
            frame_parent: Transform::IDENTITY,
            frame_child: Transform::IDENTITY,
        })
        .unwrap();
    let motor = JointMotor {
        mode: JointTargetMode::Position,
        model: MotorModel::Force,
        target_position: 0.4,
        stiffness: 12.0,
        damping: 3.0,
        ..Default::default()
    };
    world
        .scene
        .set_joint_motor(joint, JointAxis::LinX, motor)
        .unwrap();
    world
        .scene
        .add_body_wrench(
            child,
            SpatialVector::new(Vec3::Z * (0.3 * mass), Vec3::ZERO),
        )
        .unwrap();
    world.step(H).unwrap();
    let d = dof(&world, joint);
    let tau = world.solver.joint_efforts()[d].drive;
    let q = world.scene.state().joint_q.host().unwrap()[coordinate(&world, joint)];
    let v = world.scene.state().joint_qd.host().unwrap()[d];
    let law = motor.stiffness * (motor.target_position - q) - motor.damping * v;
    let mobility = 1.0 / mass + 1.0 / (0.25 * mass);
    println!(
        "floating_prismatic tau={tau:.12e} law={law:.12e} residual={:e}",
        tau - law
    );
    assert!((tau - law).abs() <= 1e-12, "tau={tau} law={law}");
    assert!((v - H * (0.3 + mobility * tau)).abs() <= 1e-12 * (1.0 + v.abs()));
}

struct Chain {
    world: RigidWorld,
    joints: [JointHandle; 2],
}

fn chain(motors: [JointMotor; 2], brake: f64) -> Chain {
    let mut world = world();
    let links = [
        body(&mut world, 2.0, Vec3::ZERO, Vec3::new(0.5, 0.1, 0.0)),
        body(&mut world, 0.7, Vec3::X, Vec3::new(0.4, -0.05, 0.0)),
    ];
    let joints = [0, 1].map(|i| {
        world
            .scene
            .insert_joint(JointDesc {
                parent: (i == 1).then_some(links[0]),
                child: links[i],
                kind: JointType::Revolute,
                axis: Vec3::Z,
                frame_parent: Transform::from_translation(Vec3::X * i as f64),
                frame_child: Transform::IDENTITY,
            })
            .unwrap()
    });
    for (joint, motor) in joints.iter().zip(motors) {
        world
            .scene
            .set_joint_motor(*joint, JointAxis::AngX, motor)
            .unwrap();
    }
    world
        .scene
        .set_joint_brake(joints[1], JointAxis::AngX, brake)
        .unwrap();
    for (joint, force) in joints.iter().zip([0.4, -0.3]) {
        let d = dof(&world, *joint);
        world.scene.control_mut().joint_force.host_mut().unwrap()[d] = force;
    }
    Chain { world, joints }
}

fn motors(cap: f64) -> [JointMotor; 2] {
    [
        JointMotor {
            mode: JointTargetMode::PositionVelocity,
            model: MotorModel::Acceleration,
            target_position: 0.5,
            target_velocity: 0.2,
            stiffness: 20.0,
            damping: 4.0,
            max_force: cap,
        },
        JointMotor {
            mode: JointTargetMode::Velocity,
            model: MotorModel::Acceleration,
            target_velocity: -0.8,
            damping: 6.0,
            ..Default::default()
        },
    ]
}

/// The pre-step joint state, inverse mass, load acceleration and post-step rates of one step.
struct Step {
    q: [f64; 2],
    v: [f64; 2],
    inverse: [[f64; 2]; 2],
    load: [f64; 2],
    after: [f64; 2],
    efforts: [molla_solvers::JointEffort; 2],
}

fn solve_step(make: impl Fn() -> Chain) -> Step {
    let mut driven = make();
    let mut free = make();
    for _ in 0..6 {
        driven.world.step(H).unwrap();
        free.world.step(H).unwrap();
    }
    let dofs = driven.joints.map(|joint| dof(&driven.world, joint));
    let rates = |world: &RigidWorld| dofs.map(|d| world.scene.state().joint_qd.host().unwrap()[d]);
    let q = driven.joints.map(|joint| {
        driven.world.scene.state().joint_q.host().unwrap()[coordinate(&driven.world, joint)]
    });
    let v = rates(&driven.world);
    assert_eq!(v, rates(&free.world));
    let mass = molla_solvers::response_mass_matrix(
        driven.world.scene.model(),
        driven.world.scene.state(),
        0,
    )
    .unwrap();
    let m = |i: usize, j: usize| mass[dofs[i] * 2 + dofs[j]];
    let determinant = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
    let inverse = [
        [m(1, 1) / determinant, -m(0, 1) / determinant],
        [-m(1, 0) / determinant, m(0, 0) / determinant],
    ];
    for joint in free.joints {
        free.world
            .scene
            .set_joint_motor(joint, JointAxis::AngX, JointMotor::default())
            .unwrap();
        free.world
            .scene
            .set_joint_brake(joint, JointAxis::AngX, 0.0)
            .unwrap();
    }
    driven.world.step(H).unwrap();
    free.world.step(H).unwrap();
    let unloaded = rates(&free.world);
    let efforts = dofs.map(|d| driven.world.solver.joint_efforts()[d]);
    Step {
        q,
        v,
        inverse,
        load: [0, 1].map(|i| (unloaded[i] - v[i]) / H),
        after: rates(&driven.world),
        efforts,
    }
}

/// Gains `(kd + h·kp)/W_ii` and velocity targets of the two acceleration-model drives.
fn drive_rows(step: &Step, motors: &[JointMotor; 2]) -> ([f64; 2], [f64; 2]) {
    let gain = |i: usize| {
        let motor = motors[i];
        let stiffness = if motor.mode == JointTargetMode::Velocity {
            0.0
        } else {
            motor.stiffness
        };
        motor.damping + H * stiffness
    };
    let targets = [0, 1].map(|i| {
        let motor = motors[i];
        match motor.mode {
            JointTargetMode::Velocity => motor.target_velocity,
            _ => {
                (motor.stiffness * (motor.target_position - step.q[i])
                    + motor.damping * motor.target_velocity)
                    / gain(i)
            }
        }
    });
    ([0, 1].map(|i| gain(i) / step.inverse[i][i]), targets)
}

fn gauss(mut matrix: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Vec<f64> {
    let n = rhs.len();
    for c in 0..n {
        for r in c + 1..n {
            let factor = matrix[r][c] / matrix[c][c];
            for k in c..n {
                matrix[r][k] -= factor * matrix[c][k];
            }
            rhs[r] -= factor * rhs[c];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let tail: f64 = (r + 1..n).map(|k| matrix[r][k] * x[k]).sum();
        x[r] = (rhs[r] - tail) / matrix[r][r];
    }
    x
}

#[test]
fn coupled_acceleration_drives_match_the_dense_joint_solve() {
    let authored = motors(f64::INFINITY);
    let step = solve_step(|| chain(authored, 0.0));
    let (gains, targets) = drive_rows(&step, &authored);
    let matrix = (0..2)
        .map(|i| {
            (0..2)
                .map(|j| H * step.inverse[i][j] + if i == j { 1.0 / gains[i] } else { 0.0 })
                .collect()
        })
        .collect();
    let rhs = (0..2)
        .map(|i| targets[i] - step.v[i] - H * step.load[i])
        .collect();
    let expected = gauss(matrix, rhs);
    assert!(
        step.inverse[0][1].abs() > 0.1 * step.inverse[0][0],
        "chain must couple its drives: {:?}",
        step.inverse
    );
    for i in 0..2 {
        let tau = step.efforts[i].drive;
        let law = gains[i] * (targets[i] - step.after[i]);
        let rate = step.v[i]
            + H * (step.load[i]
                + step.inverse[i][0] * step.efforts[0].drive
                + step.inverse[i][1] * step.efforts[1].drive);
        println!(
            "coupled_acceleration dof={i} tau={tau:.12e} dense={:.12e} law={law:.12e}",
            expected[i]
        );
        assert!(
            (tau - expected[i]).abs() <= 1e-12 * (1.0 + expected[i].abs()),
            "dof={i} tau={tau} dense={}",
            expected[i]
        );
        assert!((tau - law).abs() <= 1e-12 * (1.0 + law.abs()));
        assert!((step.after[i] - rate).abs() <= 1e-12 * (1.0 + rate.abs()));
    }
}

#[test]
fn capped_drive_holds_its_bound_while_the_rest_solve_around_it() {
    let cap = 0.05;
    let brake = 1.5;
    let authored = motors(cap);
    let step = solve_step(|| chain(authored, brake));
    let (gains, targets) = drive_rows(&step, &authored);
    // Rows: capped drive on DOF 0, free drive and brake on DOF 1.
    let dofs = [0, 1, 1];
    let row_gains = [gains[0], gains[1], brake];
    let row_targets = [targets[0], targets[1], 0.0];
    let matrix: Vec<Vec<f64>> = (0..3)
        .map(|i| {
            (0..3)
                .map(|j| {
                    H * step.inverse[dofs[i]][dofs[j]]
                        + if i == j { 1.0 / row_gains[i] } else { 0.0 }
                })
                .collect()
        })
        .collect();
    let rhs: Vec<f64> = (0..3)
        .map(|i| row_targets[i] - step.v[dofs[i]] - H * step.load[dofs[i]])
        .collect();
    let free = gauss(matrix.clone(), rhs.clone());
    assert!(free[0].abs() > 2.0 * cap, "box must be active: {free:?}");
    let held = cap.copysign(free[0]);
    let rest = gauss(
        (1..3).map(|i| matrix[i][1..3].to_vec()).collect(),
        (1..3).map(|i| rhs[i] - matrix[i][0] * held).collect(),
    );
    let expected = [held, rest[0], rest[1]];
    let residual: f64 = (0..3).map(|j| matrix[0][j] * expected[j]).sum::<f64>() - rhs[0];
    assert!(
        residual * held.signum() <= 0.0,
        "bound must hold: {residual}"
    );
    let actual = [
        step.efforts[0].drive,
        step.efforts[1].drive,
        step.efforts[1].brake,
    ];
    println!("capped_drive free={free:?} expected={expected:?} actual={actual:?}");
    for i in 0..3 {
        assert!(
            (actual[i] - expected[i]).abs() <= 1e-12 * (1.0 + expected[i].abs()),
            "row={i} actual={} expected={}",
            actual[i],
            expected[i]
        );
    }
    assert_eq!(step.efforts[0].brake, 0.0);
}
