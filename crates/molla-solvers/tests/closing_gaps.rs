//! Contacts seen before they touch: a fast ball ends its step on the surface, and nothing is
//! felt at a distance.

use molla_core::{BodyId, WorldId};
use molla_math::{Mat3, Real, SpatialVector, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::Solver;
use molla_solvers::convex_constraints::{ConvexConstraintSolver, ConvexSolverConfig};

const G: Real = 9.81;
const RADIUS: Real = 0.1;
const DT: Real = 1.0 / 240.0;

struct Ball {
    model: Model,
    state: State,
    next: State,
    control: Control,
    solver: ConvexConstraintSolver,
    /// Contacts are listed from this distance on.
    ahead: Real,
}

impl Ball {
    fn new(height: Real, velocity: Vec3, closing_gaps: bool, ahead: Real) -> Self {
        let mut b = ModelBuilder::new();
        b.set_world_gravity(WorldId(0), Vec3::new(0.0, -G, 0.0));
        b.set_angular_damping(0.0);
        let body = b.add_body(
            BodyParams::new()
                .with_mass(2.0)
                .with_inertia(Mat3::IDENTITY * 0.008)
                .with_position(Vec3::new(0.0, RADIUS + height, 0.0)),
        );
        b.add_shape_sphere(body, RADIUS, Transform::IDENTITY)
            .unwrap();
        let model = b.build().unwrap();
        let mut state = model.state().unwrap();
        state.body_qd.host_mut().unwrap()[body.index()] = SpatialVector::new(velocity, Vec3::ZERO);
        Self {
            next: model.state().unwrap(),
            control: model.control(),
            solver: ConvexConstraintSolver::new(ConvexSolverConfig {
                closing_gaps,
                ..ConvexSolverConfig::default()
            }),
            model,
            state,
            ahead,
        }
    }

    fn height(&self) -> Real {
        self.state.body_q.host().unwrap()[0].position.y - RADIUS
    }

    fn velocity(&self) -> SpatialVector {
        self.state.body_qd.host().unwrap()[0]
    }

    fn energy(&self) -> Real {
        let v = self.velocity();
        v.linear.length_squared() + 0.004 * v.angular.length_squared() + 2.0 * G * self.height()
    }

    fn step(&mut self) {
        let mut contacts = Contacts::with_capacity(1);
        let height = self.height();
        if height < self.ahead {
            contacts.count = 1;
            contacts.a_index.host_mut().unwrap()[0] = u32::MAX;
            contacts.b_index.host_mut().unwrap()[0] = BodyId(0).0;
            contacts.point.host_mut().unwrap()[0] = self.state.body_q.host().unwrap()[0]
                .position
                .with_y(0.5 * height);
            contacts.normal.host_mut().unwrap()[0] = Vec3::Y;
            contacts.depth.host_mut().unwrap()[0] = -height;
            contacts.friction.host_mut().unwrap()[0] = 0.8;
        }
        self.solver
            .step(
                &self.model,
                &self.state,
                &self.control,
                &contacts,
                DT,
                &mut self.next,
            )
            .unwrap();
        std::mem::swap(&mut self.state, &mut self.next);
    }
}

#[test]
fn a_fast_ball_ends_its_step_in_light_touch_and_loses_no_speed_before() {
    for start in [0.03, 0.034, 0.041] {
        let mut ball = Ball::new(start, Vec3::new(0.0, -3.0, 0.0), true, 0.02);
        let mut landed = Real::INFINITY;
        for _ in 0..60 {
            let (height, speed, energy) = (ball.height(), ball.velocity().linear.y, ball.energy());
            ball.step();
            let free = speed - G * DT;
            if landed.is_infinite() && height + free * DT > 1.0e-6 {
                let now = ball.velocity().linear.y;
                assert!((now - free).abs() < 1.0e-9, "{now} for {free} at {height}");
            } else {
                if landed.is_infinite() {
                    landed = energy;
                    let end = ball.height();
                    assert!((-1.1e-4..1.0e-6).contains(&end), "{end}");
                }
                assert!(ball.energy() < landed);
            }
        }
        assert!(landed.is_finite());
        assert!(ball.energy() < 0.01, "{}", ball.energy());
    }
}

/// A sliding ball rolls at 5/7 of its speed once friction has done its work.
#[test]
fn friction_acts_after_the_landing() {
    for speed in [0.0, -0.3, -3.0] {
        let mut ball = Ball::new(0.005, Vec3::new(1.0, speed, 0.0), true, 0.02);
        for _ in 0..240 {
            ball.step();
        }
        let v = ball.velocity();
        assert!((v.linear.x - 5.0 / 7.0).abs() < 0.01, "{}", v.linear.x);
        assert!((v.angular.z * RADIUS + v.linear.x).abs() < 0.01);
    }
}

#[test]
fn the_same_ball_sinks_without_and_is_braked_in_the_air_by_soft_gaps() {
    let lowest = |mut ball: Ball| {
        let mut lowest: Real = 1.0;
        for _ in 0..30 {
            ball.step();
            lowest = lowest.min(ball.height());
        }
        lowest
    };
    let fall = Vec3::new(0.0, -3.0, 0.0);
    assert!(lowest(Ball::new(0.034, fall, false, 0.0)) < -4.0e-3);
    let mut soft = Ball::new(0.019, fall, false, 0.02);
    soft.step();
    assert!(soft.velocity().linear.y > -2.9);
}

#[test]
fn passing_close_by_costs_nothing() {
    let mut ball = Ball::new(0.003, Vec3::new(5.0, G * DT, 0.0), true, 0.02);
    ball.step();
    let v = ball.velocity();
    assert!((v.linear - Vec3::new(5.0, 0.0, 0.0)).length() < 1.0e-9);
    assert!(v.angular.length() < 1.0e-12);
}

#[test]
fn a_resting_ball_does_not_notice() {
    let (mut with, mut without) = (
        Ball::new(0.0, Vec3::ZERO, true, 0.02),
        Ball::new(0.0, Vec3::ZERO, false, 0.0),
    );
    for _ in 0..480 {
        with.step();
        without.step();
    }
    assert!((with.height() - without.height()).abs() < 1.0e-6);
    assert!(with.velocity().linear.length() < 1.0e-6);
}

/// A box on a slope of 20 degrees with friction 0.6, dropped from 2 mm: how far it goes down the
/// slope in the third second.
fn creep(closing_gaps: bool) -> Real {
    let half = 0.1;
    let mut b = ModelBuilder::new();
    let angle = (20.0 as Real).to_radians();
    b.set_world_gravity(
        WorldId(0),
        Vec3::new(G * angle.sin(), -G * angle.cos(), 0.0),
    );
    let body = b.add_body(
        BodyParams::new()
            .with_mass(5.0)
            .with_inertia(Mat3::IDENTITY * (5.0 * half * half * 2.0 / 3.0))
            .with_position(Vec3::new(0.0, half + 0.002, 0.0)),
    );
    let model = b.build().unwrap();
    let control = model.control();
    let mut state = model.state().unwrap();
    let mut next = model.state().unwrap();
    let mut solver = ConvexConstraintSolver::new(ConvexSolverConfig {
        closing_gaps,
        ..ConvexSolverConfig::default()
    });
    let mut from = 0.0;
    for k in 0..720 {
        let pose = state.body_q.host().unwrap()[body.index()];
        let mut contacts = Contacts::with_capacity(4);
        for (x, z) in [(-half, -half), (-half, half), (half, -half), (half, half)] {
            let at = pose.transform_point(Vec3::new(x, -half, z));
            if at.y < if closing_gaps { 0.005 } else { 0.0 } {
                let i = contacts.count as usize;
                contacts.count += 1;
                contacts.a_index.host_mut().unwrap()[i] = u32::MAX;
                contacts.b_index.host_mut().unwrap()[i] = body.0;
                contacts.point.host_mut().unwrap()[i] = at.with_y(0.5 * at.y);
                contacts.normal.host_mut().unwrap()[i] = Vec3::Y;
                contacts.depth.host_mut().unwrap()[i] = -at.y;
                contacts.friction.host_mut().unwrap()[i] = 0.6;
            }
        }
        solver
            .step(&model, &state, &control, &contacts, DT, &mut next)
            .unwrap();
        std::mem::swap(&mut state, &mut next);
        if k == 479 {
            from = state.body_q.host().unwrap()[body.index()].position.x;
        }
    }
    state.body_q.host().unwrap()[body.index()].position.x - from
}

#[test]
fn a_box_on_a_slope_creeps_no_more_than_without() {
    let (with, without) = (creep(true), creep(false));
    assert!(with < without + 1.0e-6, "{with} m, {without} m without");
    assert!(with.abs() < 2.0e-3, "{with} m, {without} m without");
}

/// The step in which a sliding ball lands takes from its slide what the friction of that landing
/// gives, no more, and a landing with little slide ends without any.
#[test]
fn a_landing_grips_in_the_same_step() {
    for speed in [0.05, 0.4, 4.0] {
        let mut ball = Ball::new(0.004, Vec3::new(speed, -2.0, 0.0), true, 0.02);
        ball.step();
        let v = ball.velocity();
        let push = v.linear.y + 2.0 + G * DT;
        let slowed = speed - v.linear.x;
        assert!(push > 0.5, "{push}");
        let slide = v.linear.x + (RADIUS + 0.002) * v.angular.z;
        if speed > 3.5 * 0.8 * push {
            assert!((slowed - 0.8 * push).abs() < 0.01 * push, "{slowed} {push}");
        } else {
            assert!(
                slowed > 0.0 && slowed < 0.8 * push * 1.01,
                "{slowed} {push}"
            );
            assert!(slide.abs() < 1.0e-3, "{slide}");
        }
        assert!(
            (-1.1e-4..1.0e-6).contains(&ball.height()),
            "{}",
            ball.height()
        );
    }
}
