//! Row passes of a capsule chain lying at rest across a flight of stairs.

use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc, ColliderGeometry, JointDesc};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;

const DT: Real = 1.0 / 240.0;
const FRICTION: Real = 0.6;
const HALF_HEIGHT: Real = 0.12;
const RADIUS: Real = 0.06;
const MASS: Real = 0.8;
const STAIRS: usize = 5;
const RISE: Real = 0.25;
const RUN: Real = 0.45;

/// Resting link poses as position and quaternion `[x, y, z, w]`.
const LINKS: [([Real; 3], [Real; 4]); 14] = [
    (
        [1.0413910965145705, 0.059959946097919166, -1.02795389944007],
        [
            -0.4585654125517545,
            0.6628536874770995,
            -0.5382439773227321,
            0.24624413147333546,
        ],
    ),
    (
        [
            1.0788886458331013,
            0.059960724865788455,
            -1.0468530787408974,
        ],
        [
            0.6844569196921136,
            0.5253947470741529,
            0.17756053933390661,
            0.4732349730355129,
        ],
    ),
    (
        [1.3546803050287197, 0.05996435997713645, -0.8617507205575484],
        [
            0.6641517062400552,
            0.6986308072362567,
            0.24265900668208623,
            -0.10924336480950833,
        ],
    ),
    (
        [1.5033100998253532, 0.05993931432477102, -0.6490233666825204],
        [
            -0.16385753532158256,
            0.7048991330973888,
            0.6879239761408189,
            -0.05503202092865811,
        ],
    ),
    (
        [
            1.4383268622723913,
            0.18489738685158183,
            -0.34708523059224927,
        ],
        [
            -0.03070099898783423,
            -0.8586232357482377,
            -0.38969603899856664,
            -0.3316030531873954,
        ],
    ),
    (
        [1.2395238326071358, 0.3099415555251034, -0.14403441997347896],
        [
            -0.48958017845097074,
            0.21640882602465336,
            -0.5100595864562172,
            -0.6732887101018846,
        ],
    ),
    (
        [1.253614954965633, 0.3099329320785768, -0.026736911664943984],
        [
            0.258771251947357,
            0.3929851051271451,
            0.6581883167572601,
            -0.5876974442670727,
        ],
    ),
    (
        [
            1.4187043942564568,
            0.18489454827794444,
            -0.11746156865090268,
        ],
        [
            0.2512333001497456,
            -0.3836807591566781,
            0.8854582156354727,
            -0.07506432116836881,
        ],
    ),
    (
        [1.534566322089761, 0.05994369540088501, -0.1186351355851114],
        [
            0.6734865638540245,
            0.3208686340996875,
            -0.215283831264423,
            0.6301682632084954,
        ],
    ),
    (
        [
            1.8040822764187494,
            0.059961666503893014,
            0.11876144507574272,
        ],
        [
            0.7017225185458092,
            0.6100270886774084,
            0.08720268080373716,
            0.3575585973041807,
        ],
    ),
    (
        [2.104908368247202, 0.05995890462337379, 0.3145699590981288],
        [
            0.666393835466901,
            0.6981660994056584,
            0.23644899527892338,
            0.11213931658427861,
        ],
    ),
    (
        [
            2.4250933751297974,
            0.059962401712923906,
            0.47886578926070955,
        ],
        [
            0.5485526010984514,
            0.6876879109939467,
            0.44619665885547033,
            -0.16457193724058838,
        ],
    ),
    (
        [2.763160035577046, 0.059959675971147534, 0.5953620084686354],
        [
            0.6287593228593158,
            0.6834312536233511,
            0.3235241426489946,
            -0.18142647163945688,
        ],
    ),
    (
        [3.0597834439622322, 0.05996173732536863, 0.7673417511065347],
        [
            -0.22516094253172983,
            0.3458440756789381,
            0.6702914791454565,
            -0.6167688045459175,
        ],
    ),
];

fn fixed_box(world: &mut RigidWorld, centre: Vec3, half: Vec3) {
    let body = world
        .scene
        .insert_body(BodyDesc {
            kind: BodyKind::Fixed,
            params: BodyParams::new().with_pose(Transform::from_translation(centre)),
            ..Default::default()
        })
        .unwrap();
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
    desc.parent = Some(body);
    desc.friction = FRICTION;
    world.scene.insert_collider(desc).unwrap();
}

/// Fourteen capsules on ball joints, still, draped over the edges of five
/// stairs and the ground.
fn draped_chain() -> RigidWorld {
    let mut world = RigidWorld::new().unwrap();
    fixed_box(
        &mut world,
        Vec3::new(0.0, -0.5, 0.0),
        Vec3::new(60.0, 0.5, 60.0),
    );
    for i in 0..STAIRS {
        let top = (STAIRS - i) as Real * RISE;
        fixed_box(
            &mut world,
            Vec3::new(-0.9 + (i as Real + 0.5) * RUN, top * 0.5, 0.0),
            Vec3::new(RUN * 0.5, top * 0.5, 0.8),
        );
    }
    let pitch = 2.0 * (HALF_HEIGHT + RADIUS);
    let inertia = Vec3::new(
        MASS * pitch * pitch / 12.0,
        0.5 * MASS * RADIUS * RADIUS,
        MASS * pitch * pitch / 12.0,
    );
    let mut previous = None;
    for (position, [x, y, z, w]) in LINKS {
        let pose = Transform::new(Vec3::from_array(position), Quat::from_xyzw(x, y, z, w));
        let link = world
            .scene
            .insert_body(BodyDesc {
                params: BodyParams::new().with_pose(pose),
                additional_mass: Some(MassProperties {
                    mass: MASS,
                    local_com: Vec3::ZERO,
                    inertia: Mat3::from_diagonal(inertia),
                }),
                ..Default::default()
            })
            .unwrap();
        let mut capsule = ColliderDesc::new(ColliderGeometry::Capsule {
            half_height: HALF_HEIGHT,
            radius: RADIUS,
        });
        capsule.parent = Some(link);
        capsule.friction = FRICTION;
        world.scene.insert_collider(capsule).unwrap();
        if let Some((parent, parent_pose)) = previous {
            let end = |pose: Transform, side: Real| {
                pose.transform_point(Vec3::new(0.0, side * 0.5 * pitch, 0.0))
            };
            let anchor =
                Transform::from_translation((end(parent_pose, 1.0) + end(pose, -1.0)) * 0.5);
            world
                .scene
                .insert_joint(JointDesc {
                    parent: Some(parent),
                    child: link,
                    kind: JointType::Ball,
                    frame_parent: parent_pose.inverse().compose(&anchor),
                    frame_child: pose.inverse().compose(&anchor),
                    axis: Vec3::X,
                })
                .unwrap();
        }
        previous = Some((link, pose));
    }
    world
}

#[test]
fn a_chain_draped_over_stairs_rests_in_few_row_passes() {
    let mut world = draped_chain();
    let (mut solves, mut passes, mut newton, mut unconverged) = (0, 0, 0, 0);
    let mut worst: Real = 0.0;
    let mut fastest: Real = 0.0;
    for step in 0..120 {
        world.step(DT).unwrap();
        let stats = world.row_stats();
        eprintln!(
            "step {step} solves {} passes {} residual {:e}",
            stats.solves, stats.passes, stats.residual
        );
        solves += stats.solves;
        passes += stats.passes;
        newton += stats.newton_iterations;
        unconverged += usize::from(!stats.converged());
        worst = worst.max(stats.residual);
    }
    for (handle, _) in world.scene.bodies() {
        fastest = fastest.max(world.scene.body_velocity(handle).unwrap().linear.length());
    }
    let mean = passes as Real / solves as Real;
    let iterations = newton as Real / passes as Real;
    eprintln!(
        "solves {solves} passes {passes} mean {mean} newton per pass {iterations} unconverged {unconverged} worst {worst:e} fastest {fastest:e}"
    );
    assert!(fastest < 1e-3, "a link moves at {fastest} m/s");
    assert_eq!(unconverged, 0);
    assert!(mean <= 6.0, "mean passes {mean}");
}
