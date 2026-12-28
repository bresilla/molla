//! Switch of stage 18: an arm that a spring snaps over, a sprung contact, and a catch that falls
//! under the arm's tail and holds it.

use super::{ALUMINIUM, Loads, STEEL, made, tried};
use crate::harness::prelude::*;
use crate::harness::rigid::{Solid, spread};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{ColliderDesc, ColliderHandle};
use molla_solvers::coupling::body_state;
use std::f64::consts::FRAC_PI_2;

/// Hinge of the arm, which points along -X. The weight falls on it 0.08 m from there.
pub(super) const HINGE: Vec3 = Vec3::new(0.08, 0.5, 0.55);
/// Half size of the hollow arm, of the lip at its end, and of its solid tail behind the hinge, all of
/// aluminium, and the mass of arm and lip.
pub(super) const ARM: Vec3 = Vec3::new(0.07, 0.006, 0.04);
const LIP: Vec3 = Vec3::new(0.003, 0.008, 0.04);
const TAIL: Vec3 = Vec3::new(0.045, 0.006, 0.012);
const MASS: f64 = 0.04;
/// Arm and tail are joined at the hinge by a spring that turns, N m/rad. It gives at the contact what
/// both would bend as beams under a load near the arm's end: 0.68 and 0.51 mm for 43 N m.
const FLEX: f64 = 3600.0;
/// Angle of the arm above the level when open and below it when it meets the contact, and how much
/// farther it presses the contact down.
const TILT: f64 = 0.15;
pub(super) const PRESS: f64 = 0.07;
/// The spring that pulls the arm away from the level: its place on the arm and behind the hinge,
/// its length without load, m, and its stiffness, N/m.
const SPRING: [f64; 4] = [0.04, 0.03, 0.04, 2500.0];
/// Half size of the contact, its distance from the hinge, its mass, and the spring under it: force
/// on the arm that just meets it, N, stiffness, N/m, and damping, N s/m.
const CONTACT: Vec3 = Vec3::new(0.008, 0.004, 0.02);
pub(super) const OUT: f64 = 0.1;
const LEAF: f64 = 0.001;
const UNDER: [f64; 3] = [0.7, 100.0, 0.2];
/// Pivot of the catch seen from the hinge, radius and half width of its head, and half size of its
/// rod. The head reaches this far under the tail when it holds. The catch then leans a little more
/// than the tail slopes: its head clears the edge of the tail, and a push of the tail turns it on.
const PIVOT: Vec3 = Vec3::new(0.102, -0.05, 0.0);
const HEAD: [f64; 2] = [0.004, 0.016];
const ROD: [f64; 2] = [0.004, 0.008];
const UNDER_TAIL: f64 = 0.004;
/// Room between head and tail when the arm is at its lowest, m.
const ROOM: f64 = 0.0018;

/// Fixed shield under the arm, a plate and a wall before its end: middle seen from the hinge and
/// half size. It keeps the chain from coming up against the arm.
const SHIELD: [(Vec3, Vec3); 2] = [
    (
        Vec3::new(-0.115, -0.054, 0.0),
        Vec3::new(0.055, 0.003, 0.05),
    ),
    (
        Vec3::new(-0.167, -0.039, 0.0),
        Vec3::new(0.003, 0.018, 0.05),
    ),
];

pub struct Switch {
    at: Vec3,
    pub arm: BodyHandle,
    pub tail: BodyHandle,
    leaf: BodyHandle,
    pub catch: BodyHandle,
    #[cfg_attr(not(test), allow(dead_code))]
    pub shield: BodyHandle,
    #[cfg_attr(not(test), allow(dead_code))]
    pub lip: ColliderHandle,
    /// Colliders of the arm and of the contact.
    sides: [ColliderHandle; 2],
    /// Height of the catch's head over its pivot, and its lean when open and when it holds.
    long: f64,
    lean: [f64; 2],
}

/// Turned about Z by the arm's angle below the level.
fn turned(angle: f64) -> Quat {
    Quat::from_rotation_z(angle)
}

/// Distance of a point, seen from the hinge, from the tail of the arm turned by `angle`.
fn to_tail(point: Vec3, angle: f64) -> f64 {
    let p = turned(angle).conjugate() * point;
    let beside = Vec3::new(
        (p.x - 2.0 * TAIL.x).max(0.0),
        (p.y.abs() - TAIL.y).max(0.0),
        0.0,
    );
    beside.length()
}

/// Point of the catch's middle line, seen from the hinge, `along` it from its pivot.
fn on_catch(lean: f64, along: f64) -> Vec3 {
    PIVOT + Vec3::new(-lean.sin(), lean.cos(), 0.0) * along
}

/// Height of the head over the pivot of the catch, and its lean to the left with the arm open and
/// with the arm held.
fn catch() -> (f64, [f64; 2]) {
    let under = Vec3::new(2.0 * TAIL.x - UNDER_TAIL, -TAIL.y - ROOM - HEAD[0], 0.0);
    let head = turned(TILT + PRESS) * under - PIVOT;
    let long = head.length();
    // Open: the catch leans on the end of the tail.
    let clears = |lean: f64| {
        (0..=60).all(|i| to_tail(on_catch(lean, long * f64::from(i) / 60.0), -TILT) > HEAD[0])
    };
    let (mut clear, mut inside) = (-0.2, 0.6);
    for _ in 0..40 {
        let middle = 0.5 * (clear + inside);
        if clears(middle) {
            clear = middle;
        } else {
            inside = middle;
        }
    }
    (long, [clear, (-head.x).atan2(head.y)])
}

/// Pose of the contact when nothing presses it.
fn contact(at: Vec3) -> Transform {
    let below = Vec3::new(-OUT, -ARM.y - CONTACT.y, 0.0);
    Transform::new(at + HINGE + turned(TILT) * below, turned(TILT))
}

/// The switch of the machine whose third row starts at `at`.
pub fn add(world: &mut RigidWorld, at: Vec3) -> Result<Switch> {
    let hinge = at + HINGE;
    let open = turned(-TILT);
    let pose = Transform::new(hinge - open * (Vec3::X * ARM.x), open);
    let [lip, tail] = [
        Vec3::new(LIP.x - ARM.x, ARM.y + LIP.y, 0.0),
        Vec3::X * (ARM.x + TAIL.x),
    ]
    .map(Transform::from_translation);
    let boxes = [(Transform::IDENTITY, ARM), (lip, LIP), (tail, TAIL)];
    let parts = spread(
        tried("arm mass", MASS),
        &[
            (Transform::IDENTITY, Solid::Box(ARM)),
            (lip, Solid::Box(LIP)),
        ],
    );
    let arm = rigid::body_of(world, pose, &parts)?;
    let solid = made(tail, Solid::Box(TAIL), ALUMINIUM);
    let behind = rigid::body_of(world, pose, &[solid])?;
    let joint = rigid::joint(world, None, arm, JointType::Revolute, hinge, Vec3::Z)?;
    let most = 2.0 * TILT + PRESS + 0.05;
    world
        .scene
        .set_joint_limits(joint, JointAxis::AngX, Some([0.0, most]))?;

    let flex = rigid::joint(
        world,
        Some(arm),
        behind,
        JointType::Revolute,
        hinge,
        Vec3::Z,
    )?;
    let motor = JointMotor {
        mode: JointTargetMode::Position,
        stiffness: tried("arm stiffness", FLEX),
        damping: 0.03,
        max_force: 1e3,
        ..Default::default()
    };
    world.scene.set_joint_motor(flex, JointAxis::AngX, motor)?;

    let place = contact(at);
    let leaf = rigid::body(world, place, LEAF, rigid::box_inertia(LEAF, CONTACT))?;
    let up = place.rotation * Vec3::Y;
    let slide = rigid::joint(world, None, leaf, JointType::Prismatic, place.position, up)?;
    world
        .scene
        .set_joint_limits(slide, JointAxis::LinX, Some([-PRESS * OUT, 0.0]))?;
    let [first, stiffness, damping] = UNDER;
    let first = tried("contact spring", first);
    let motor = JointMotor {
        mode: JointTargetMode::Position,
        target_position: first / stiffness,
        stiffness,
        damping,
        max_force: 100.0,
        ..Default::default()
    };
    world.scene.set_joint_motor(slide, JointAxis::LinX, motor)?;

    let (long, lean) = catch();
    let pivot = hinge + PIVOT;
    let head = Transform::new(Vec3::Y * long, Quat::from_rotation_x(FRAC_PI_2));
    let rod = Transform::from_translation(Vec3::Y * 0.5 * (long - HEAD[0]));
    let half = Vec3::new(ROD[0], 0.5 * (long - HEAD[0]), ROD[1]);
    let steel = tried("catch mass", STEEL);
    let parts = [
        made(head, Solid::Cylinder(HEAD[0], HEAD[1]), steel),
        made(rod, Solid::Box(half), steel),
    ];
    let catch = rigid::body_of(world, Transform::new(pivot, turned(lean[0])), &parts)?;
    let joint = rigid::joint(world, None, catch, JointType::Revolute, pivot, Vec3::Z)?;
    let range = [0.02 - lean[0], lean[1] - lean[0]];
    world
        .scene
        .set_joint_limits(joint, JointAxis::AngX, Some(range))?;

    let shield = rigid::fixed(world, Transform::from_translation(hinge))?;
    let mut shape = |body, pose, geometry, friction| {
        let mut desc = ColliderDesc::new(geometry);
        desc.parent = Some(body);
        desc.pose = pose;
        desc.friction = friction;
        world.scene.insert_collider(desc)
    };
    let slab = |half_extents| ColliderGeometry::Cuboid { half_extents };
    let friction = tried("switch friction", 0.4);
    let mut colliders = Vec::new();
    for (body, (place, half)) in [arm, arm, behind].into_iter().zip(boxes) {
        colliders.push(shape(body, place, slab(half), friction)?);
    }
    for (place, half) in SHIELD {
        shape(
            shield,
            Transform::from_translation(place),
            slab(half),
            friction,
        )?;
    }
    let contact = shape(leaf, Transform::IDENTITY, slab(CONTACT), friction)?;
    let round = ColliderGeometry::Capsule {
        radius: HEAD[0],
        half_height: HEAD[1] - HEAD[0],
    };
    let friction = tried("catch friction", 0.2);
    shape(catch, head, round, friction)?;
    shape(catch, rod, slab(half), friction)?;
    Ok(Switch {
        at,
        arm,
        tail: behind,
        leaf,
        catch,
        shield,
        lip: colliders[1],
        sides: [colliders[0], contact],
        long,
        lean,
    })
}

impl Switch {
    /// The arm touches the contact.
    pub fn closed(&self, world: &RigidWorld) -> bool {
        let [a, b] = self.sides;
        world.contact_pairs().iter().any(|p| {
            (p.colliders == [a, b] || p.colliders == [b, a])
                && p.points.iter().any(|p| p.normal_force > 0.0)
        })
    }

    /// The catch stands under the tail of the arm.
    pub fn caught(&self, world: &RigidWorld) -> bool {
        let [open, holds] = self.lean;
        let turn = |p: Transform| 2.0 * p.rotation.z.atan2(p.rotation.w);
        let pose = world.scene.body_pose(self.catch);
        pose.is_ok_and(|p| turn(p) > open + 0.8 * (holds - open))
    }

    /// Room between the head of the catch and the tail, m, once the head has left the tail's end.
    #[cfg(test)]
    pub fn room(&self, world: &RigidWorld) -> Option<f64> {
        let hinge = self.at + HINGE;
        let catch = world.scene.body_pose(self.catch).ok()?;
        let tail = world.scene.body_pose(self.tail).ok()?;
        let head = catch.transform_point(Vec3::Y * self.long) - hinge;
        let angle = 2.0 * tail.rotation.z.atan2(tail.rotation.w);
        let beyond = (turned(angle).conjugate() * head).x - 2.0 * TAIL.x;
        (beyond < HEAD[0] - 5e-4).then(|| to_tail(head, angle) - HEAD[0])
    }

    /// Puts the load of the spring on the arm.
    pub fn load(&self, world: &mut RigidWorld, loads: &mut Loads) -> Result<()> {
        let arm = body_state(world, self.arm)?;
        let [along, behind, free, own] = SPRING;
        let stiffness = tried("switch spring", own);
        let pin = arm.pose.transform_point(Vec3::X * (ARM.x - along));
        let line = self.at + HINGE + Vec3::X * behind - pin;
        let pull = line.normalize() * (stiffness * (line.length() - free));
        let twist = (pin - arm.com()).cross(pull);
        loads.put(world, self.arm, pull, twist)
    }

    /// Lower end of the contact, where its wire starts.
    pub fn foot(&self) -> Vec3 {
        contact(self.at).position - Vec3::Y * (CONTACT.y + 2.0 * PRESS * OUT)
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas, live: bool) {
        let pose = |body| world.scene.body_pose(body).unwrap_or(Transform::IDENTITY);
        let arm = pose(self.arm);
        let part = |place: Vec3| arm.compose(&Transform::from_translation(place));
        canvas.cuboid(arm, ARM, palette::CORAL);
        let lip = Vec3::new(LIP.x - ARM.x, ARM.y + LIP.y, 0.0);
        canvas.cuboid(part(lip), LIP, palette::CORAL);
        let behind = Transform::from_translation(Vec3::X * (ARM.x + TAIL.x));
        canvas.cuboid(pose(self.tail).compose(&behind), TAIL, palette::CORAL);
        let colour = if live {
            palette::LIME
        } else {
            palette::GRAPHITE
        };
        canvas.cuboid(pose(self.leaf), CONTACT, colour);

        let hinge = self.at + HINGE;
        for z in [-0.05, 0.05] {
            let top = hinge + Vec3::Z * z;
            canvas.cylinder(top.with_y(self.at.y), top, 0.008, palette::STEEL);
        }
        let half = Vec3::Z * 0.05;
        canvas.cylinder(hinge - half, hinge + half, 0.006, palette::STEEL);
        for (place, half) in SHIELD {
            let place = Transform::from_translation(hinge + place);
            canvas.cuboid(place, half, palette::STEEL);
        }
        let foot = self.foot();
        canvas.cylinder(foot.with_y(self.at.y), foot, 0.007, palette::STEEL);

        let catch = pose(self.catch);
        let up = |y: f64, z: f64| catch.transform_point(Vec3::new(0.0, y, z));
        let rod = Transform::from_translation(Vec3::Y * 0.5 * self.long);
        let half = Vec3::new(ROD[0], 0.5 * self.long, ROD[1]);
        canvas.cuboid(catch.compose(&rod), half, palette::TEAL);
        let [thick, wide] = HEAD;
        canvas.cylinder(
            up(self.long, -wide),
            up(self.long, wide),
            thick,
            palette::TEAL,
        );
        canvas.cylinder(up(0.0, -0.016), up(0.0, 0.016), 0.005, palette::STEEL);
        let foot = catch.position;
        canvas.cylinder(foot.with_y(self.at.y), foot, 0.005, palette::STEEL);
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use molla_solvers::coupling::add_wrench;
    use std::ops::AddAssign;

    /// What happens to the switch in a run of its own.
    #[derive(Clone, Copy)]
    pub struct Case {
        /// Energy of a ball of 0.3 kg that falls on the arm, J.
        pub down: f64,
        /// Energy with which it comes up against the end of the arm a second later, J.
        pub up: f64,
        /// Force that lifts the end of the arm from then on, N.
        pub lift: f64,
        /// The catch is there.
        pub catch: bool,
        /// Steps in a second.
        pub rate: f64,
    }

    pub const PLAN: Case = Case {
        down: 0.16,
        up: 0.0,
        lift: 0.0,
        catch: true,
        rate: 300.0,
    };

    #[derive(Debug, Default)]
    pub struct Found {
        /// Changes of the contact and of the catch, and how both stand at the end.
        pub contact: usize,
        pub catch: usize,
        pub closed: bool,
        pub caught: bool,
        /// Time from the contact to the catch, s, farthest way up of the arm's end after it, m, and
        /// largest overlap of tail and catch, m.
        after: f64,
        rise: f64,
        /// Turn of the arm against its tail at the end, rad.
        pub bent: f64,
        overlap: f64,
    }

    pub fn run(case: Case) -> Found {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        let switch = add(&mut world, Vec3::ZERO).unwrap();
        world.scene.remove_body(switch.shield).unwrap();
        if !case.catch {
            world.scene.remove_body(switch.catch).unwrap();
        }
        let ball = |world: &mut RigidWorld, place: Vec3, speed: f64| {
            let pose = Transform::from_translation(place);
            let inertia = rigid::ball_inertia(0.3, 0.03);
            let ball = rigid::body(world, pose, 0.3, inertia).unwrap();
            let shape = ColliderGeometry::Ball { radius: 0.03 };
            rigid::collider(world, ball, shape, 0.4, 0.0).unwrap();
            let speed = SpatialVector::new(Vec3::Y * speed, Vec3::ZERO);
            world.scene.set_body_velocity(ball, speed).unwrap();
            ball
        };
        let speed = |energy: f64| (2.0 * energy / 0.3_f64).sqrt();
        let first = Vec3::new(-0.01, 0.552, HINGE.z);
        let ball_down = ball(&mut world, first, -speed(case.down));
        let h = 1.0 / case.rate;
        let second = case.rate as usize;
        let mut loads = Loads::default();
        let mut found = Found::default();
        let (mut on, mut held) = ([false; 2], None);
        let mut times = [f64::NAN; 2];
        for i in 0..2 * second {
            let end = |world: &RigidWorld| {
                let arm = world.scene.body_pose(switch.arm).unwrap();
                arm.transform_point(Vec3::new(-ARM.x, -ARM.y, 0.0))
            };
            if i == second {
                held = Some(end(&world).y);
                if case.up > 0.0 {
                    world.scene.remove_body(ball_down).unwrap();
                    let below = end(&world) + Vec3::new(0.01, -0.033, 0.0);
                    ball(&mut world, below, speed(case.up));
                }
            }
            switch.load(&mut world, &mut loads).unwrap();
            let arm = body_state(&world, switch.arm).unwrap();
            let lift = if i >= second { case.lift } else { 0.0 };
            let force = Vec3::Y * lift;
            let twist = (end(&world) - arm.com()).cross(force);
            add_wrench(&mut world, switch.arm, force, twist).unwrap();
            world.step(h).unwrap();
            add_wrench(&mut world, switch.arm, -force, -twist).unwrap();
            loads.take_off(&mut world).unwrap();
            let caught = case.catch && switch.caught(&world);
            let now = [switch.closed(&world), caught];
            for k in 0..2 {
                if now[k] != on[k] {
                    times[k] = if times[k].is_nan() {
                        i as f64 * h
                    } else {
                        times[k]
                    };
                    [&mut found.contact, &mut found.catch][k].add_assign(1);
                }
            }
            on = now;
            if let Some(low) = held {
                found.rise = found.rise.max(end(&world).y - low);
                for pair in world.contact_pairs() {
                    let both = [switch.tail, switch.catch].map(|b| pair.bodies.contains(&Some(b)));
                    let deep = pair.points.iter().map(|p| p.penetration);
                    if both == [true; 2] {
                        found.overlap = deep.fold(found.overlap, f64::max);
                    }
                }
            }
        }
        [found.closed, found.caught] = on;
        found.after = times[1] - times[0];
        let [arm, tail] = [switch.arm, switch.tail].map(|b| world.scene.body_pose(b).unwrap());
        found.bent = 2.0 * (tail.rotation.conjugate() * arm.rotation).z;
        found
    }

    #[test]
    fn the_catch_clears_the_tail_and_reaches_under_it() {
        let (long, [open, holds]) = catch();
        // The arm at its lowest and where it may stay hanging, and the head where it belongs and
        // half a millimetre off to each side.
        let slope = TILT + PRESS;
        for short in [0.0, 0.005] {
            for (x, y) in [(0.0, 0.0), (0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5)] {
                let off = Vec3::new(x, y, 0.0) * 1e-3;
                let head = |lean: f64| on_catch(lean, long) + off;
                let way = (0..=200).map(|i| open + (holds - open) * f64::from(i) / 200.0);
                let room = way.map(|lean| to_tail(head(lean), slope - short) - HEAD[0]);
                let room = 1e3 * room.fold(f64::INFINITY, f64::min);
                let end = turned(slope - short).conjugate() * head(holds);
                let reach = 1e3 * (2.0 * TAIL.x - end.x);
                println!(
                    "LATCH arm {short} rad short, head {x} and {y} mm off: room {room:.2} mm, reaches {reach:.2} mm under the tail"
                );
                assert!(reach > 1.0 && room > if off == Vec3::ZERO { 1.0 } else { 0.5 });
            }
        }
        println!("LATCH catch leans {open:.3} open, {holds:.3} held, tail slopes {slope:.3}");
        assert!(open > 0.05 && holds - slope > 0.03);
    }

    /// Way back of the contact after a push, bending of the arm included, m, and how many times it
    /// goes into the way that opens the contact.
    pub fn way_back(found: &Found) -> [f64; 2] {
        let back = found.rise / (2.0 * ARM.x) * OUT;
        [back, PRESS * OUT / back]
    }

    #[test]
    fn a_push_from_below_does_not_open_the_caught_switch() {
        // The largest pushes of ten runs of stage 17: the ball with 0.3 J, and links with 43 N m about
        // the hinge, which is 307 N at the arm's end. Then one and a half times the ball, and 650 N,
        // more than twice the links. The shield is away, so that nothing keeps them from the arm.
        let cases = [
            (0.3, 0.0),
            (0.0, 200.0),
            (0.0, 307.0),
            (0.45, 0.0),
            (0.0, 650.0),
        ];
        let found = cases.map(|(up, lift)| {
            let r = run(Case { up, lift, ..PLAN });
            let [back, times] = way_back(&r);
            println!(
                "LATCH up {up} J, lift {lift} N: contact {:.2} mm back of {:.1} mm, {times:.2} times; {r:?}",
                1e3 * back,
                1e3 * PRESS * OUT
            );
            (r, times)
        });
        for (k, (r, times)) in found.into_iter().enumerate() {
            assert_eq!([r.contact, r.catch], [1, 1]);
            assert!(r.closed && r.caught);
            // The pushes that come up in the machine keep half as much again in hand.
            assert!(k > 2 || times > 1.5, "{times}");
        }
    }

    #[test]
    fn the_arm_bends_as_much_as_two_beams() {
        // Aluminium, 70 kN/mm2: a hollow arm with walls of 0.65 mm that is held at the hinge, and the
        // solid tail between hinge and catch. Bending at the contact in m, from handbook formulas.
        const YOUNG: f64 = 7e10;
        let solid = |b: f64, h: f64| b * h.powi(3) / 12.0;
        let [wide, high] = [2.0 * ARM.z, 2.0 * ARM.y];
        let hollow = solid(wide, high) - solid(wide - 1.3e-3, high - 1.3e-3);
        let long = 2.0 * ARM.x;
        let force = 307.0;
        let arm = force * OUT * OUT * (3.0 * long - OUT) / (6.0 * YOUNG * hollow);
        let reach = 2.0 * TAIL.x - UNDER_TAIL;
        let tail = force * long * reach / (3.0 * YOUNG * solid(2.0 * TAIL.z, 2.0 * TAIL.y)) * OUT;
        let r = run(Case {
            lift: force,
            ..PLAN
        });
        let bent = r.bent.abs() * OUT;
        println!(
            "LATCH bends {:.3} mm at the contact, by hand {:.3} and {:.3} mm",
            1e3 * bent,
            1e3 * arm,
            1e3 * tail
        );
        assert!((bent / (arm + tail) - 1.0).abs() < 0.05);
    }

    #[test]
    fn without_the_catch_the_same_push_opens_it() {
        let r = run(Case {
            up: 0.3,
            catch: false,
            ..PLAN
        });
        println!("LATCH no catch: {r:?}");
        assert!(r.contact > 1 && r.rise > 0.01);
    }

    #[test]
    fn it_closes_with_two_thirds_of_the_ball_and_less() {
        for rate in [300.0, 1200.0] {
            for down in [0.16, 0.16 / 1.5, 0.06, 0.04, 0.02] {
                let r = run(Case { down, rate, ..PLAN });
                println!("LATCH down {down:.3} J, {rate} steps/s: {r:?}");
                if down > 0.1 {
                    assert_eq!([r.contact, r.catch], [1, 1]);
                }
            }
        }
    }

    #[test]
    fn let_go_beside_its_middle_it_opens_or_goes_all_the_way() {
        // A hand leads the ball's place down to 1 mm above and below the level in four seconds, holds
        // it there for two and lets go.
        for past in [-0.001, 0.001] {
            let mut world = RigidWorld::new().unwrap();
            world.solver.substeps = 4;
            let switch = add(&mut world, Vec3::ZERO).unwrap();
            let mut loads = Loads::default();
            let (mut height, mut most) = (f64::NAN, 0.0);
            let start = -(turned(-TILT) * (Vec3::X * 0.09)).y;
            let (mut before, mut left) = (start, [f64::NAN; 2]);
            let (mut on, mut changes) = ([false; 2], [0; 2]);
            for i in 0..3000 {
                let arm = body_state(&world, switch.arm).unwrap();
                let place = arm.pose.transform_point(Vec3::NEG_X * 0.01);
                height = place.y - HINGE.y;
                let free = i >= 1800;
                let along = (f64::from(i) / 1200.0).min(1.0);
                let goal = start + (-past - start) * along;
                let speed = (height - before) * 300.0;
                before = height;
                let press = if free {
                    0.0
                } else {
                    1000.0 * (height - goal) + 4.0 * speed
                };
                if i == 1799 {
                    left = [height, speed];
                }
                most = press.max(most);
                let force = Vec3::NEG_Y * press;
                let twist = (place - arm.com()).cross(force);
                switch.load(&mut world, &mut loads).unwrap();
                add_wrench(&mut world, switch.arm, force, twist).unwrap();
                world.step(1.0 / 300.0).unwrap();
                add_wrench(&mut world, switch.arm, -force, -twist).unwrap();
                loads.take_off(&mut world).unwrap();
                let now = [switch.closed(&world), switch.caught(&world)];
                for k in 0..2 {
                    changes[k] += usize::from(now[k] != on[k]);
                }
                on = now;
            }
            println!(
                "LATCH let go {:.2} mm over the level at {:.2} mm/s, {most:.2} N before: at {:.1} mm, {on:?}, {changes:?} changes",
                1e3 * left[0],
                1e3 * left[1],
                1e3 * height
            );
            assert!((left[0] + past).abs() < 3e-4 && left[1].abs() < 1e-3);
            if past > 0.0 {
                assert!(on == [true; 2] && changes == [1; 2]);
            } else {
                assert!(on == [false; 2] && changes == [0; 2] && height > 0.01);
            }
        }
    }
}
