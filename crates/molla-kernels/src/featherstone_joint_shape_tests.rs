use super::{FeatherstoneExecution, JointShape, program_source, shape_key};
use molla_core::{BodyId, JointId};
use molla_math::{Real, Transform, Vec3};
use molla_sim::{BodyParams, JointType, Model, ModelBuilder};
use std::collections::BTreeSet;

/// Joint `at`, its lower and upper limits per DOF.
type Limits<'a> = (usize, &'a [Real], &'a [Real]);

fn add_joint(builder: &mut ModelBuilder, kind: JointType, parent: BodyId, body: BodyId) -> JointId {
    let (xp, xc) = (Transform::IDENTITY, Transform::from_translation(Vec3::Y));
    match kind {
        JointType::Revolute => builder.add_joint_revolute(parent, body, xp, xc, Vec3::Z),
        JointType::Prismatic => builder.add_joint_prismatic(parent, body, xp, xc, Vec3::X),
        JointType::Fixed => builder.add_joint_fixed(parent, body, xp, xc),
        JointType::Ball => builder.add_joint_ball(parent, body, xp, xc),
        JointType::D6 => builder.add_joint_d6(parent, body, xp, xc),
        JointType::Free => builder.add_joint_free(parent, body, xp, xc),
        JointType::Distance => builder.add_joint_distance(parent, body, xp, xc),
        _ => unreachable!(),
    }
    .unwrap()
}

/// One world-rooted chain per entry, each with limits indexed within that chain.
fn articulations(chains: &[(&[JointType], &[Limits])]) -> Model {
    let mut builder = ModelBuilder::new();
    for &(kinds, limits) in chains {
        builder.begin_articulation();
        let mut parent = BodyId::NONE;
        let mut joints = Vec::new();
        for &kind in kinds {
            let body = builder.add_body(BodyParams::new());
            joints.push(add_joint(&mut builder, kind, parent, body));
            parent = body;
        }
        for &(at, lower, upper) in limits {
            builder.set_joint_limits(joints[at], lower, upper).unwrap();
        }
    }
    builder.build().unwrap()
}

fn chain(kinds: &[JointType], limits: &[Limits]) -> Model {
    articulations(&[(kinds, limits)])
}

fn with_one(kind: JointType, at: usize, limits: &[Limits]) -> Model {
    let mut kinds = vec![JointType::Revolute; 32];
    kinds[at] = kind;
    chain(&kinds, limits)
}

fn shape(free: bool, mixed_stops: bool, partial_locks: bool, isolated_roots: bool) -> JointShape {
    JointShape {
        free,
        mixed_stops,
        partial_locks,
        isolated_roots,
    }
}

fn every_shape() -> impl Iterator<Item = JointShape> {
    (0..16).map(|bits| shape(bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0))
}

fn union(a: JointShape, b: JointShape) -> JointShape {
    shape(
        a.free || b.free,
        a.mixed_stops || b.mixed_stops,
        a.partial_locks || b.partial_locks,
        a.isolated_roots || b.isolated_roots,
    )
}

fn bits(s: JointShape) -> (bool, bool, bool, bool) {
    (s.free, s.mixed_stops, s.partial_locks, s.isolated_roots)
}

const OPEN: Real = Real::INFINITY;
const KINDS: [JointType; 7] = [
    JointType::Revolute,
    JointType::Prismatic,
    JointType::Fixed,
    JointType::Ball,
    JointType::D6,
    JointType::Free,
    JointType::Distance,
];

#[test]
fn joint_shape_follows_free_mixed_stop_and_partial_lock_joints() {
    let mut scalar = vec![JointType::Revolute; 32];
    scalar[7] = JointType::Prismatic;
    scalar[9] = JointType::Fixed;
    let mut quadruped = vec![JointType::Revolute; 13];
    quadruped[0] = JointType::Free;
    let one_axis: &[Real] = &[0.0, -OPEN, -OPEN];
    let one_axis_upper: &[Real] = &[0.0, OPEN, OPEN];
    let d6_lower: &[Real] = &[0.0, 0.0, 0.0, 0.0, 0.0, -OPEN];
    let d6_upper: &[Real] = &[0.0, 0.0, 0.0, 0.0, 0.0, OPEN];
    let d6_linear_lower: &[Real] = &[0.0, 0.0, 0.0, -OPEN, -OPEN, -OPEN];
    let d6_linear_upper: &[Real] = &[0.0, 0.0, 0.0, OPEN, OPEN, OPEN];
    let cases = [
        (
            chain(&[JointType::Revolute; 32], &[]),
            shape(false, false, false, false),
        ),
        (chain(&scalar, &[]), shape(false, false, false, false)),
        (chain(&quadruped, &[]), shape(true, false, false, false)),
        (
            with_one(JointType::Free, 0, &[]),
            shape(true, false, false, false),
        ),
        (
            with_one(JointType::Ball, 15, &[]),
            shape(false, true, false, false),
        ),
        (
            with_one(JointType::D6, 31, &[]),
            shape(false, true, false, false),
        ),
        (
            with_one(JointType::Distance, 20, &[]),
            shape(false, true, false, false),
        ),
        (
            with_one(JointType::Ball, 15, &[(15, one_axis, one_axis_upper)]),
            shape(false, true, true, false),
        ),
        (
            with_one(JointType::Ball, 15, &[(15, &[0.0; 3], &[0.0; 3])]),
            shape(false, true, false, false),
        ),
        (
            with_one(JointType::D6, 31, &[(31, d6_lower, d6_upper)]),
            shape(false, true, true, false),
        ),
        (
            with_one(JointType::D6, 31, &[(31, d6_linear_lower, d6_linear_upper)]),
            shape(false, true, false, false),
        ),
    ];
    for (model, expected) in cases {
        assert_eq!(JointShape::of(&model), expected);
    }
    let mut mixed = vec![JointType::Revolute; 8];
    mixed[0] = JointType::Free;
    mixed[5] = JointType::Ball;
    let model = articulations(&[
        (&mixed, &[(5, one_axis, one_axis_upper)]),
        (&[JointType::Ball], &[]),
    ]);
    assert_eq!(JointShape::of(&model), JointShape::FULL);
}

#[test]
fn isolated_roots_need_a_lone_world_rooted_ball_or_six_dof_joint() {
    use JointType::{Ball, D6, Distance, Free, Prismatic, Revolute};
    for (kind, isolated) in [
        (Revolute, false),
        (Prismatic, false),
        (JointType::Fixed, false),
        (Ball, true),
        (D6, true),
        (Free, true),
        (Distance, true),
    ] {
        let lone = articulations(&[(&[Revolute, Revolute], &[]), (&[kind], &[])]);
        assert_eq!(JointShape::of(&lone).isolated_roots, isolated, "{kind:?}");
        let rooted = chain(&[kind, Revolute], &[]);
        assert!(!JointShape::of(&rooted).isolated_roots, "{kind:?}");
    }
    let mut builder = ModelBuilder::new();
    let base = builder.add_body(BodyParams::new());
    add_joint(&mut builder, Revolute, BodyId::NONE, base);
    builder.begin_articulation();
    let body = builder.add_body(BodyParams::new());
    add_joint(&mut builder, Ball, base, body);
    let hung = builder.build().unwrap();
    assert_eq!(hung.articulation_count, 2);
    assert!(!JointShape::of(&hung).isolated_roots);
}

/// Limits locking the DOFs set in `locked`, leaving the rest open.
fn lock_limits(kind: JointType, locked: u32) -> (Vec<Real>, Vec<Real>) {
    let dofs = match kind {
        JointType::Fixed => 0,
        JointType::Revolute | JointType::Prismatic => 1,
        JointType::Ball => 3,
        _ => 6,
    };
    let lower: Vec<Real> = (0..dofs)
        .map(|d| if locked & 1 << d != 0 { 0.0 } else { -OPEN })
        .collect();
    let upper = lower.iter().map(|&l: &Real| l.abs()).collect();
    (lower, upper)
}

/// One articulation: `kind` alone on the world, or rooted ahead of a revolute.
fn part(kind: JointType, lone: bool) -> &'static [JointType] {
    let kinds: &'static [JointType] = match kind {
        JointType::Revolute => &[JointType::Revolute, JointType::Revolute],
        JointType::Prismatic => &[JointType::Prismatic, JointType::Revolute],
        JointType::Fixed => &[JointType::Fixed, JointType::Revolute],
        JointType::Ball => &[JointType::Ball, JointType::Revolute],
        JointType::D6 => &[JointType::D6, JointType::Revolute],
        JointType::Free => &[JointType::Free, JointType::Revolute],
        _ => &[JointType::Distance, JointType::Revolute],
    };
    if lone { &kinds[..1] } else { kinds }
}

#[test]
fn every_reachable_joint_shape_is_a_union_of_articulation_shapes() {
    let mut parts = Vec::new();
    for kind in KINDS {
        let dofs = lock_limits(kind, 0).0.len();
        for locked in 0u32..1 << dofs {
            for lone in [false, true] {
                let (lower, upper) = lock_limits(kind, locked);
                let limits: &[Limits] = if dofs == 0 {
                    &[]
                } else {
                    &[(0, &lower, &upper)]
                };
                let found = JointShape::of(&chain(part(kind, lone), limits));
                assert!(
                    !found.partial_locks || found.mixed_stops,
                    "{kind:?} {locked:b}"
                );
                assert!(
                    !found.isolated_roots || found.free || found.mixed_stops,
                    "{kind:?} {locked:b}"
                );
                parts.push((bits(found), found, kind, locked, lone));
            }
        }
    }
    parts.sort_by_key(|p| p.0);
    parts.dedup_by_key(|p| p.0);
    let mut reached: BTreeSet<_> = parts.iter().map(|p| p.0).collect();
    for &(_, a, kind_a, locked_a, lone_a) in &parts {
        for &(_, b, kind_b, locked_b, lone_b) in &parts {
            let (lower_a, upper_a) = lock_limits(kind_a, locked_a);
            let (lower_b, upper_b) = lock_limits(kind_b, locked_b);
            let limits_a: &[Limits] = &[(0, &lower_a, &upper_a)];
            let limits_b: &[Limits] = &[(0, &lower_b, &upper_b)];
            let model = articulations(&[
                (
                    part(kind_a, lone_a),
                    if lower_a.is_empty() { &[] } else { limits_a },
                ),
                (
                    part(kind_b, lone_b),
                    if lower_b.is_empty() { &[] } else { limits_b },
                ),
            ]);
            assert_eq!(JointShape::of(&model), union(a, b), "{kind_a:?} {kind_b:?}");
            reached.insert(bits(union(a, b)));
        }
    }
    let closed = |set: &BTreeSet<_>| {
        set.iter().all(|&(f, m, p, i)| {
            set.iter()
                .all(|&(g, n, q, j)| set.contains(&(f || g, m || n, p || q, i || j)))
        })
    };
    while !closed(&reached) {
        let grown: Vec<_> = reached
            .iter()
            .flat_map(|&a| {
                reached
                    .iter()
                    .map(move |&b| (a.0 || b.0, a.1 || b.1, a.2 || b.2, a.3 || b.3))
            })
            .collect();
        reached.extend(grown);
    }
    let allowed: BTreeSet<_> = every_shape()
        .filter(|s| !s.partial_locks || s.mixed_stops)
        .filter(|s| !s.isolated_roots || s.free || s.mixed_stops)
        .map(bits)
        .collect();
    assert_eq!(reached, allowed);
    assert_eq!(allowed.len(), 11);
}

#[test]
fn module_text_carries_each_joint_shape_const_once() {
    for shape in every_shape() {
        let source = program_source(32, 1, false, shape);
        for (name, value) in [
            ("FREE_JOINTS", shape.free),
            ("MIXED_STOP_JOINTS", shape.mixed_stops),
            ("PARTIAL_LOCK_JOINTS", shape.partial_locks),
            ("ISOLATED_ROOT_JOINTS", shape.isolated_roots),
        ] {
            assert_eq!(source.matches(&format!("const {name}: bool = ")).count(), 1);
            assert!(
                source.contains(&format!("const {name}: bool = {value};")),
                "{shape:?}"
            );
        }
    }
}

#[test]
fn program_cache_key_separates_every_joint_shape() {
    for execution in [
        FeatherstoneExecution::Generic,
        FeatherstoneExecution::ExperimentalJointTypes,
    ] {
        for joints in [1, 4, 32] {
            let keys: BTreeSet<String> = every_shape()
                .map(|shape| shape_key(joints, 1, shape, execution))
                .collect();
            assert_eq!(keys.len(), 16);
            assert_ne!(
                shape_key(joints, 1, JointShape::FULL, execution),
                shape_key(joints, 2, JointShape::FULL, execution)
            );
        }
    }
    for (joints, execution) in [
        (33, FeatherstoneExecution::Generic),
        (4, FeatherstoneExecution::FlatScratch),
    ] {
        let keys: BTreeSet<String> = every_shape()
            .map(|shape| shape_key(joints, 1, shape, execution))
            .chain([shape_key(joints, 7, JointShape::FULL, execution)])
            .collect();
        assert_eq!(keys.len(), 1);
    }
}

#[test]
fn a_disabled_ball_with_a_locked_axis_needs_no_partial_locks() {
    let lower: &[Real] = &[0.0, -OPEN, -OPEN];
    let upper: &[Real] = &[0.0, OPEN, OPEN];
    let mut model = with_one(JointType::Ball, 15, &[(15, lower, upper)]);
    model.joint_enabled.host_mut().unwrap()[15] = 0;
    assert_eq!(JointShape::of(&model), shape(false, true, false, false));
}

#[test]
fn a_kernel_shape_covers_exactly_the_shapes_within_it() {
    for kernel in every_shape() {
        for model in every_shape() {
            let within = (kernel.free || !model.free)
                && (kernel.mixed_stops || !model.mixed_stops)
                && (kernel.partial_locks || !model.partial_locks)
                && (kernel.isolated_roots || !model.isolated_roots);
            assert_eq!(kernel.covers(model), within, "{kernel:?} {model:?}");
        }
    }
    assert!(every_shape().all(|model| JointShape::FULL.covers(model)));
    assert!(!shape(true, true, true, false).covers(shape(false, false, false, true)));
}
