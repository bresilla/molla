//! Collision pipeline contacts under the XPBD solver: resting manifolds,
//! contact identity, speculative contacts, contact margin and gap.

use molla_core::BodyId;
use molla_geometry::CollisionPipeline;
use molla_math::{Mat3, Quat, Real, SpatialInertia, Transform, Vec3};
use molla_sim::{BodyParams, Contacts, Model, ModelBuilder, State, TriMesh};
use molla_solvers::{Solver, XpbdSolver};

const DT: Real = 1.0 / 60.0;

fn box_si(mass: Real, h: Vec3) -> SpatialInertia {
    let s = mass / 3.0;
    SpatialInertia {
        mass,
        com: Vec3::ZERO,
        inertia: Mat3::from_diagonal(Vec3::new(
            s * (h.y * h.y + h.z * h.z),
            s * (h.x * h.x + h.z * h.z),
            s * (h.x * h.x + h.y * h.y),
        )),
    }
}

fn corners(lo: Vec3, hi: Vec3) -> Vec<Vec3> {
    (0..8)
        .map(|i| {
            Vec3::new(
                if i & 1 == 0 { lo.x } else { hi.x },
                if i & 2 == 0 { lo.y } else { hi.y },
                if i & 4 == 0 { lo.z } else { hi.z },
            )
        })
        .collect()
}

fn floor_mesh() -> TriMesh {
    TriMesh {
        vertices: vec![
            Vec3::new(-20.0, 0.0, -20.0),
            Vec3::new(20.0, 0.0, -20.0),
            Vec3::new(20.0, 0.0, 20.0),
            Vec3::new(-20.0, 0.0, 20.0),
        ],
        indices: vec![[0, 2, 1], [0, 3, 2]],
    }
}

struct Run {
    model: Model,
    state: State,
    next: State,
    contacts: Contacts,
    pipeline: CollisionPipeline,
    solver: XpbdSolver,
}

impl Run {
    fn new(model: Model) -> Self {
        let state = model.state().unwrap();
        let next = model.state().unwrap();
        Self {
            model,
            state,
            next,
            contacts: Contacts::with_capacity(64),
            pipeline: CollisionPipeline::new(),
            solver: XpbdSolver::new_cpu().with_iterations(8),
        }
    }

    fn step(&mut self, dt: Real) {
        self.pipeline
            .collide(&self.model, &self.state, &mut self.contacts)
            .unwrap();
        let control = self.model.control();
        self.solver
            .step(
                &self.model,
                &self.state,
                &control,
                &self.contacts,
                dt,
                &mut self.next,
            )
            .unwrap();
        std::mem::swap(&mut self.state, &mut self.next);
    }

    fn pose(&self, body: usize) -> Transform {
        self.state.body_q.host().unwrap()[body]
    }

    /// Ids of the contacts between shapes `a` and `b`, sorted.
    fn ids(&self, a: u32, b: u32) -> Vec<u32> {
        let n = self.contacts.count as usize;
        let (sa, sb) = (
            self.contacts.a_shape.host().unwrap(),
            self.contacts.b_shape.host().unwrap(),
        );
        let mut ids: Vec<u32> = (0..n)
            .filter(|&i| (sa[i], sb[i]) == (a, b) || (sa[i], sb[i]) == (b, a))
            .map(|i| self.contacts.id[i])
            .collect();
        ids.sort_unstable();
        ids
    }
}

#[test]
fn hull_rests_on_mesh() {
    let half = Vec3::new(0.3, 0.2, 0.25);
    let mut b = ModelBuilder::new();
    let floor = b.add_mesh(floor_mesh());
    b.add_shape_trimesh(BodyId::NONE, floor, Transform::IDENTITY)
        .unwrap();
    let body = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(box_si(2.0, half))
            .with_pose(Transform::new(
                Vec3::new(0.4, half.y, -0.3),
                Quat::from_rotation_y(0.7),
            )),
    );
    for (lo, hi) in [
        (-half, Vec3::new(half.x, 0.0, half.z)),
        (Vec3::new(-half.x, 0.0, -half.z), half),
    ] {
        let hull = b.add_hull(corners(lo, hi));
        b.add_shape_convex_hull(body, hull, Transform::IDENTITY)
            .unwrap();
    }
    let mut model = b.build().unwrap();
    model.default_friction = 0.8;
    model.default_restitution = 0.0;
    let mut run = Run::new(model);
    let start = run.pose(0).position;
    let mut settled = start;
    for step in 0..300 {
        run.step(DT);
        if step == 29 {
            settled = run.pose(0).position;
        }
    }
    let end = run.pose(0).position;
    assert_eq!(run.contacts.count, 4, "{} contacts", run.contacts.count);
    assert_eq!(run.ids(0, 1).len(), 4);
    assert!((end - settled).length() < 1e-4, "drift {:?}", end - settled);
    let slide = Vec3::new(end.x - start.x, 0.0, end.z - start.z).length();
    assert!(slide < 1e-4, "slid {slide}");
    assert!((end.y - half.y).abs() < 2e-3, "rests at {}", end.y);
}

/// A dynamic shape of the given kind resting on a static base of the same kind.
fn resting_pair(hulls: bool) -> Model {
    let base = Vec3::new(1.0, 0.25, 1.0);
    let top = Vec3::new(0.3, 0.2, 0.25);
    let mut b = ModelBuilder::new();
    let body = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(box_si(1.0, top))
            .with_pose(Transform::new(
                Vec3::new(0.1, top.y, 0.05),
                Quat::from_rotation_y(0.3),
            )),
    );
    let base_pose = Transform::from_translation(Vec3::new(0.0, -base.y, 0.0));
    if hulls {
        let hull = b.add_hull(corners(-top, top));
        b.add_shape_convex_hull(body, hull, Transform::IDENTITY)
            .unwrap();
        let hull = b.add_hull(corners(-base, base));
        b.add_shape_convex_hull(BodyId::NONE, hull, base_pose)
            .unwrap();
    } else {
        b.add_shape_box(body, top, Transform::IDENTITY).unwrap();
        b.add_shape_box(BodyId::NONE, base, base_pose).unwrap();
    }
    let mut model = b.build().unwrap();
    model.default_friction = 0.8;
    model.default_restitution = 0.0;
    model
}

#[test]
fn box_and_hull_stacks_keep_four_contact_ids_while_resting() {
    for hulls in [false, true] {
        let mut run = Run::new(resting_pair(hulls));
        run.step(DT);
        let first = run.ids(0, 1);
        assert_eq!(first.len(), 4, "hulls={hulls}");
        for step in 0..100 {
            run.step(DT);
            assert_eq!(run.ids(0, 1), first, "hulls={hulls} step={step}");
        }
    }
}

fn plate_and_ball(speculative: bool) -> Real {
    let radius = 0.005;
    let mut b = ModelBuilder::new();
    b.add_shape_box(
        BodyId::NONE,
        Vec3::new(1.0, 0.0005, 1.0),
        Transform::IDENTITY,
    )
    .unwrap();
    let ball = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia::sphere(0.004, radius))
            .with_position(Vec3::new(0.0, 0.3, 0.0)),
    );
    b.add_shape_sphere(ball, radius, Transform::IDENTITY)
        .unwrap();
    let mut model = b.build().unwrap();
    model.default_restitution = 0.0;
    let mut run = Run::new(model);
    run.state.body_qd.host_mut().unwrap()[0].linear = Vec3::new(0.0, -20.0, 0.0);
    if speculative {
        run.pipeline.set_speculative_time(DT);
    }
    let mut lowest = Real::INFINITY;
    for _ in 0..30 {
        run.step(DT);
        lowest = lowest.min(run.pose(0).position.y);
    }
    lowest
}

#[test]
fn speculative_contacts_stop_a_fast_small_ball_at_a_thin_plate() {
    let lowest = plate_and_ball(true);
    assert!(lowest > 0.0005 + 0.005 - 1e-3, "ball reached {lowest}");
    assert!(
        plate_and_ball(false) < -0.1,
        "the ball does not tunnel without look-ahead"
    );
}

fn box_on_plane(margin: Real) -> Real {
    let half = Vec3::splat(0.2);
    let mut b = ModelBuilder::new();
    let body = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(box_si(1.0, half))
            .with_position(Vec3::new(0.0, half.y + 0.05, 0.0)),
    );
    let shape = b.add_shape_box(body, half, Transform::IDENTITY).unwrap();
    b.set_shape_margin(shape, margin).unwrap();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let mut model = b.build().unwrap();
    model.default_restitution = 0.0;
    let mut run = Run::new(model);
    for _ in 0..240 {
        run.step(DT);
    }
    run.pose(0).position.y - half.y
}

#[test]
fn a_contact_margin_holds_a_resting_box_at_the_margin() {
    let without = box_on_plane(0.0);
    let with = box_on_plane(0.02);
    assert!(without.abs() < 2e-3, "rests {without} above the plane");
    assert!((with - 0.02).abs() < 2e-3, "rests {with} above the plane");
}

/// How far a box resting on a plane tilted by `slope` slides in 5 s at
/// 240 Hz, with friction `mu` and the given contact margin.
fn slide_on_slope(slope: Real, mu: Real, margin: Real) -> Real {
    let half = Vec3::new(0.2, 0.1, 0.15);
    let tilt = Quat::from_rotation_z(slope);
    let mut b = ModelBuilder::new();
    let body = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(box_si(1.0, half))
            .with_pose(Transform::new(
                tilt * Vec3::new(0.0, half.y + margin, 0.0),
                tilt,
            )),
    );
    let shape = b.add_shape_box(body, half, Transform::IDENTITY).unwrap();
    b.set_shape_margin(shape, margin).unwrap();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::from_rotation(tilt))
        .unwrap();
    let mut model = b.build().unwrap();
    model.default_friction = mu;
    model.default_restitution = 0.0;
    let mut run = Run::new(model);
    for _ in 0..60 {
        run.step(1.0 / 240.0);
    }
    let settled = run.pose(0).position;
    for _ in 0..1200 {
        run.step(1.0 / 240.0);
    }
    (run.pose(0).position - settled).length()
}

#[test]
fn static_friction_holds_a_box_on_a_slope_without_creep() {
    for margin in [0.0, 0.01] {
        let crept = slide_on_slope(6.5f64.to_radians(), 0.8, margin);
        assert!(crept < 1e-4, "margin {margin}: crept {crept} m in 5 s");
    }
    let slid = slide_on_slope(30f64.to_radians(), 0.3, 0.0);
    assert!(
        slid > 1.0,
        "a box on a slope steeper than its friction angle slides: {slid} m"
    );
}

fn falling_ball(gap: Real) -> (Vec<Real>, usize) {
    let mut b = ModelBuilder::new();
    let ball = b.add_body(
        BodyParams::new()
            .with_spatial_inertia(SpatialInertia::sphere(1.0, 0.1))
            .with_position(Vec3::new(0.0, 0.14, 0.0)),
    );
    let shape = b.add_shape_sphere(ball, 0.1, Transform::IDENTITY).unwrap();
    b.set_shape_gap(shape, gap).unwrap();
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let mut run = Run::new(b.build().unwrap());
    let mut heights = Vec::new();
    let mut gap_contacts = 0;
    for _ in 0..4 {
        run.step(1.0 / 240.0);
        heights.push(run.pose(0).position.y);
        for i in 0..run.contacts.count as usize {
            let depth = run.contacts.depth.host().unwrap()[i];
            assert!((depth + run.contacts.dist[i]).abs() < 1e-12);
            if depth < 0.0 {
                gap_contacts += 1;
            }
        }
    }
    (heights, gap_contacts)
}

#[test]
fn gap_contacts_are_reported_but_carry_no_force() {
    let (free, none) = falling_ball(0.0);
    let (gapped, reported) = falling_ball(0.05);
    assert_eq!(none, 0);
    assert_eq!(reported, 4);
    assert_eq!(free, gapped);
}
