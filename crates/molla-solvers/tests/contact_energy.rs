//! Contacts without restitution take energy out of a step, never in: a crate
//! caught between a wall and a second crate, at overlaps up to the deepest and
//! pushes up to the hardest seen in the `dam_break_boxes` example.

use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::MassProperties;
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry};
use molla_solvers::rigid_world::RigidWorld;

const HALF: Vec3 = Vec3::new(0.07, 0.05, 0.07);
const MASS: Real = 0.392;
const DT: Real = 1.0 / 960.0;
const WALL: Real = 1.6;

/// Numbers in -1..1 from a xorshift generator.
struct Random(u64);

impl Random {
    fn next(&mut self) -> Real {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as Real / (1u64 << 52) as Real - 1.0
    }

    fn vector(&mut self) -> Vec3 {
        Vec3::new(self.next(), self.next(), self.next())
    }
}

fn inertia() -> Vec3 {
    let s = HALF * HALF;
    Vec3::new(s.y + s.z, s.x + s.z, s.x + s.y) * (MASS / 3.0)
}

fn slab(world: &mut RigidWorld, half: Vec3, at: Vec3) {
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: half });
    desc.pose = Transform::from_translation(at);
    desc.restitution = 0.0;
    world.scene.insert_collider(desc).unwrap();
}

fn crate_at(
    world: &mut RigidWorld,
    pose: Transform,
    twist: SpatialVector,
    solid: bool,
) -> BodyHandle {
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: molla_sim::BodyParams::new().with_pose(pose),
            additional_mass: Some(MassProperties {
                mass: MASS,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(inertia()),
            }),
            ..Default::default()
        })
        .unwrap();
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents: HALF });
    desc.parent = Some(body);
    desc.sensor = !solid;
    desc.restitution = 0.0;
    world.scene.insert_collider(desc).unwrap();
    world.scene.set_body_velocity(body, twist).unwrap();
    body
}

/// Reach of a crate turned by `turn` along the unit `n`.
fn reach(turn: Quat, n: Vec3) -> Real {
    let u = turn.inverse() * n;
    HALF.x * u.x.abs() + HALF.y * u.y.abs() + HALF.z * u.z.abs()
}

fn kinetic(turn: Quat, twist: SpatialVector) -> Real {
    let spin = turn.inverse() * twist.angular;
    0.5 * MASS * twist.linear.length_squared() + 0.5 * spin.dot(inertia() * spin)
}

/// Energy (J) two crates, one caught at `overlap` between a wall and the
/// other and both pushed at random up to `push`, end one step with beyond
/// what weight and pushes alone give them in the same step without contacts;
/// and what those alone give them. A contact that only stops and rubs takes
/// energy out of that motion.
fn beyond_free(random: &mut Random, overlap: Real, push: Real) -> [Real; 2] {
    let mut again = Random(random.0);
    let ([_, free], turns) = step(random, overlap, push, false);
    let ([_, end], _) = step(&mut again, overlap, push, true);
    let energy =
        |twists: [SpatialVector; 2]| kinetic(turns[0], twists[0]) + kinetic(turns[1], twists[1]);
    [energy(end) - energy(free), energy(free)]
}

/// Twists of the two crates at the start and the end of the step, and their
/// turns at its start.
fn step(
    random: &mut Random,
    overlap: Real,
    push: Real,
    solid: bool,
) -> ([[SpatialVector; 2]; 2], [Quat; 2]) {
    let mut world = RigidWorld::new().unwrap();
    let floor = Vec3::new(1.0, 0.05, 0.4);
    slab(&mut world, floor, Vec3::new(0.8, -0.05, 0.3));
    let side = Vec3::new(0.05, 0.5, 0.4);
    slab(&mut world, side, Vec3::new(WALL + 0.05, 0.5, 0.3));
    let turns = [random.vector() * 0.3, random.vector() * 0.3]
        .map(|v| Quat::from_scaled_axis(Vec3::new(0.3 * v.x, v.y, 0.3 * v.z)));
    let outer = Vec3::new(WALL + overlap - reach(turns[1], Vec3::X), 0.15, 0.3);
    let gap = reach(turns[0], Vec3::X) + reach(turns[1], Vec3::X) - overlap;
    let inner = outer - Vec3::new(gap, 0.04 * random.next(), 0.05 * random.next());
    let start = [
        SpatialVector::new(Vec3::X * 0.8 + random.vector() * 0.6, random.vector() * 6.0),
        SpatialVector::new(random.vector() * 0.6, random.vector() * 6.0),
    ];
    let bodies = [
        crate_at(&mut world, Transform::new(inner, turns[0]), start[0], solid),
        crate_at(&mut world, Transform::new(outer, turns[1]), start[1], solid),
    ];
    let apart = random.vector() * push;
    let pushes = [
        SpatialVector::new(-apart, random.vector() * 0.05 * push),
        SpatialVector::new(apart, random.vector() * 0.05 * push),
    ];
    let mut coupled = world.begin_coupled_step(DT, &bodies).unwrap();
    let end = coupled.solve(&pushes).unwrap();
    ([start, [end[0], end[1]]], turns)
}

/// Share of the energy it may seem to gain: energies are taken at the turn a
/// crate starts with, and the hardest pushes turn it by up to 0.24 rad in the
/// step.
const TURNED: Real = 1e-3;

#[test]
fn a_pinched_crate_gains_no_energy_from_its_contacts() {
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    for (overlap, push) in [
        (0.0, 0.0),
        (2e-4, 0.0),
        (2e-4, 0.05),
        (2e-4, 3.0),
        (4e-4, 0.0),
    ] {
        let (mut worst, mut touched) = (f64::NEG_INFINITY, 0);
        for _ in 0..300 {
            let [added, alone] = beyond_free(&mut random, overlap, push);
            touched += usize::from(added != 0.0);
            worst = worst.max(added / alone);
        }
        println!(
            "overlap {overlap} push {push}: at most {worst:+.2e} of the energy without contacts added, {touched} of 300 touched"
        );
        assert!(touched > 100, "only {touched} steps met a contact");
        assert!(
            worst < TURNED,
            "contacts added {worst} of the energy without them"
        );
    }
}

/// One crate at the start of a recorded step, the water's impulse on it and
/// where the world's step left it.
struct Recorded {
    position: [Real; 3],
    rotation: [Real; 4],
    linear: [Real; 3],
    angular: [Real; 3],
    push: [Real; 3],
    twist: [Real; 3],
    end_linear: [Real; 3],
    end_angular: [Real; 3],
}

/// Substep 520 of a `dam_break_boxes` run: the density solve ended on an
/// impulse of 3.8 and 4.1 N s driving crates 1 and 3 apart, crate 3 against
/// the end wall.
#[rustfmt::skip]
const KICK: [Recorded; 4] = [
    Recorded {
        position: [1.3366534362099036, 0.23581829683392885, 0.15838897977357608],
        rotation: [0.010252211377389023, 0.10276632025024765, -0.24378725922664182, 0.9643141333729685],
        linear: [1.3768298847908373, 0.42899420523072623, -0.18649681962413803],
        angular: [0.2698264164975935, 0.6882406677934235, -1.393094379530844],
        push: [0.007283677386617449, 0.005650691623258486, 9.44166171416988e-5],
        twist: [-5.285868999300655e-5, 1.748167049427942e-5, 0.0003221218031320607],
        end_linear: [1.3793336231840618, 0.44465223741428944, -0.18920162747485197],
        end_angular: [0.27793138591300676, 0.7149272778450938, -1.372027803885511],
    },
    Recorded {
        position: [1.3813299275296542, 0.20583000301378634, 0.43295087128085924],
        rotation: [-0.017083239672494616, -0.05257232386916438, -0.18536708627317355, 0.9811133252646616],
        linear: [1.073962153135365, 0.629211032838727, 0.14728502807033733],
        angular: [2.000386353125213, 8.69247989155484, 5.662274657570452],
        push: [-3.4622194649851394, 1.4883192031660144, -0.4439860136206377],
        twist: [-0.02545593165237192, -0.06838511537301617, -0.014288456890438006],
        end_linear: [-7.758230359581824, 4.415724943443569, -0.9853323536149627],
        end_angular: [-17.557337948153062, -44.89781860085191, -9.38337253416255],
    },
    Recorded {
        position: [1.4689734118464581, 0.1499689766034011, 0.21430844220568718],
        rotation: [0.02613121105543527, 0.118502680443115, -0.2447564165471523, 0.9619607949888449],
        linear: [1.1267645978415286, 0.3328034109688566, 0.022631331555763634],
        angular: [-1.662365957208732, -2.656821707223468, -1.334972899385896],
        push: [-0.006217144656523621, 0.017556277304316747, -0.0019591216764513683],
        twist: [0.00012129461178600563, 0.0001868470936905245, -0.00035502052307111176],
        end_linear: [1.1269816062087477, 0.3559093290652502, 0.02057923874497341],
        end_angular: [-1.751904111925193, -2.671665508356461, -1.3356836795450053],
    },
    Recorded {
        position: [1.512681713644721, 0.1511539327398387, 0.4546950762121801],
        rotation: [-0.01613696255105671, -0.04402567520823784, -0.15750353279063764, 0.9864045699004811],
        linear: [0.12901833411915778, 0.40182691709589985, 0.3236756132706058],
        angular: [-0.9766576979717188, 3.448290946817379, -3.878365112463342],
        push: [3.868992036612525, -1.2803856723295155, 0.32428448895195316],
        twist: [0.017883303497570502, 0.04794352931988888, -0.00410561013645494],
        end_linear: [7.074350070679022, -2.845343124247539, 1.879702115310782],
        end_angular: [17.370782109193982, 80.78231253763293, 20.797347477911018],
    },
];

/// Twists of the recorded crates after their step, `water` times its impulses on them.
fn replay(water: Real) -> Vec<SpatialVector> {
    let mut world = RigidWorld::new().unwrap();
    let mut wall = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(0.05, 0.5, 0.4),
    });
    wall.pose = Transform::from_translation(Vec3::new(WALL + 0.05, 0.5, 0.3));
    wall.friction = 0.0;
    world.scene.insert_collider(wall).unwrap();
    let bodies: Vec<_> = KICK
        .iter()
        .map(|c| {
            let pose = Transform::new(c.position.into(), Quat::from_array(c.rotation));
            let twist = SpatialVector::new(c.linear.into(), c.angular.into());
            crate_at(&mut world, pose, twist, true)
        })
        .collect();
    let pushes: Vec<_> = KICK
        .iter()
        .map(|c| SpatialVector::new(c.push.into(), c.twist.into()) * water)
        .collect();
    let mut step = world.begin_coupled_step(DT_RECORDED, &bodies).unwrap();
    step.solve(&pushes).unwrap().to_vec()
}

/// Length of the recorded step (s), an `f32` in the fluid.
const DT_RECORDED: Real = 0.001_041_666_7_f32 as Real;

#[test]
fn a_recorded_kick_is_the_waters_impulse_and_not_the_contacts() {
    let (wet, dry) = (replay(1.0), replay(0.0));
    let weight = Vec3::new(0.0, -9.81, 0.0) * (MASS * DT_RECORDED);
    for (k, c) in KICK.iter().enumerate() {
        let off = (wet[k].linear - Vec3::from(c.end_linear)).length();
        println!("crate {k}: replay {off:.1e} m/s off the recorded step");
        assert!(off < 1e-3, "crate {k} left at {:?}", wet[k].linear);
        let spin = (wet[k].angular - Vec3::from(c.end_angular)).length();
        assert!(spin < 1e-2, "crate {k} left turning {:?}", wet[k].angular);
        let change = (dry[k].linear - Vec3::from(c.linear)).length();
        assert!(change < 0.05, "crate {k} without water: {change} m/s");
    }
    let work: Real = KICK
        .iter()
        .zip(&wet)
        .map(|(c, end)| {
            let start = Vec3::from(c.linear);
            let contacts = (end.linear - start) * MASS - Vec3::from(c.push) - weight;
            0.5 * contacts.dot(start + end.linear)
        })
        .sum();
    println!("contacts' work on the crates' travel {work:.3} J");
    assert!(work < 0.0, "contacts added {work} J");
}
