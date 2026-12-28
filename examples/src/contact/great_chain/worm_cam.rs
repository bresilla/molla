//! The water wheel's shaft turns a worm through a pair of bevel gears; the worm slowly turns a
//! wheel with a cam, until the cam no longer carries the arm of the clock's pendulum.

use super::made;
use crate::harness::prelude::*;
use crate::harness::rigid::{Part, Solid};
use crate::joints::gears::{self, Bevel, band, prism, rough_teeth, spokes};
use crate::joints::worm_hoist::{CUT, FRICTION, HALF_LENGTH, Hoist, WHEEL, WORM, thread_piece};
use molla_sim::runtime::ColliderDesc;
use std::f64::consts::{FRAC_PI_2, PI};

/// Collision groups of the bevel gears, of worm and wheel, and of cam and arm.
const BEVELS: u32 = 1 << 8;
const MESH: u32 = 1 << 9;
pub const CAM: u32 = 1 << 10;

/// One shallow thread that turns 30 times for one turn of the wheel.
const DRIVE: Hoist = Hoist {
    name: "cam",
    starts: 1,
    facets: 48,
    slices: 4,
    x: 0.0,
    worm: palette::CORAL,
    wheel: palette::VIOLET,
};
const TEETH: usize = 16;
const REACH: [f64; 2] = [0.05, 0.08];
const PRESSURE: f64 = 25.0 * PI / 180.0;
const SLACK: f64 = 0.0004;

/// Radius of the cam, its middle in front of the wheel, half its thickness and its friction.
pub const RIM: f64 = 0.215;
pub const FRONT: f64 = 0.05;
const THIN: f64 = 0.006;
pub const RUB: f64 = 0.1;

/// Friction between the bevel gears, between worm and wheel, and between cam and arm.
#[derive(Clone, Copy)]
pub struct Rub {
    pub bevels: f64,
    pub worm: f64,
    pub cam: f64,
}

impl Rub {
    pub const USUAL: Self = Self {
        bevels: 0.0,
        worm: FRICTION,
        cam: RUB,
    };
}

/// Angle the cam turns until its edge is under the arm, and the angle its rim spans (rad).
pub const TURN: f64 = 0.15;
const SPAN: f64 = 150.0 * PI / 180.0;
/// Distance between the wheel's axis and the worm's.
const DROP: f64 = CUT.pitch(WHEEL) + WORM;

pub struct WormCam {
    pub worm: BodyHandle,
    pub wheel: BodyHandle,
    /// Body of the water wheel, which carries the first bevel gear.
    shaft: BodyHandle,
    place: Transform,
    reach: f64,
    parts: [Vec<Vec<Vec3>>; 4],
    cam: Vec<Vec3>,
}

fn bevel() -> Bevel {
    Bevel::pair([TEETH; 2], REACH, PRESSURE, SLACK)[0]
}

/// Point where the axis of the water wheel, along Z, meets the axis of the worm, seen from the
/// cam's axis. `reach` is how far it lies to the right.
pub fn crossing(reach: f64) -> Vec3 {
    Vec3::new(reach, -DROP, 0.0)
}

/// The cam about the wheel's axis: a rim from the edge that lets the arm go, clockwise round.
fn cam() -> Vec<Vec3> {
    let steps = 30;
    let from = FRAC_PI_2 + TURN;
    [FRONT - THIN, FRONT + THIN]
        .iter()
        .flat_map(|&z| {
            (0..=steps).map(move |i| {
                let a = from - SPAN * i as f64 / steps as f64;
                Vec3::new(RIM * a.cos(), RIM * a.sin(), z)
            })
        })
        .collect()
}

/// The wheel's disc, and the cam as strips along its straight edge.
fn wheel_parts() -> Vec<Part> {
    let lying = Transform::new(Vec3::ZERO, Quat::from_rotation_x(FRAC_PI_2));
    let disc = Solid::Cylinder(CUT.pitch(WHEEL), 0.03);
    let mut parts = vec![made(lying, disc, gears::DENSITY)];
    let strips = 40;
    let near = RIM * (0.5 * SPAN).cos();
    let wide = 0.5 * (RIM - near) / f64::from(strips);
    let turn = Quat::from_rotation_z(FRAC_PI_2 + TURN - 0.5 * SPAN);
    for i in 0..strips {
        let x = near + wide * f64::from(2 * i + 1);
        let half = Vec3::new(wide, (RIM * RIM - x * x).sqrt(), THIN);
        let pose = Transform::new(turn * Vec3::new(x, 0.0, FRONT), turn);
        parts.push(made(pose, Solid::Box(half), gears::DENSITY));
    }
    parts
}

/// Worm, wheel and cam with the cam's axis at `place`. The body `shaft` turns about Z through
/// [`crossing`] at `reach`; `spin` is 1 if it turns counter-clockwise and -1 if clockwise.
#[allow(dead_code)]
pub fn add(
    world: &mut RigidWorld,
    shaft: BodyHandle,
    place: Transform,
    reach: f64,
    spin: f64,
) -> Result<WormCam> {
    add_rubbing(world, shaft, place, reach, spin, Rub::USUAL)
}

/// [`add`] with frictions of its own.
pub fn add_rubbing(
    world: &mut RigidWorld,
    shaft: BodyHandle,
    place: Transform,
    reach: f64,
    spin: f64,
    rub: Rub,
) -> Result<WormCam> {
    let form = bevel();
    let meet = crossing(reach);
    let first = Transform::new(meet, gears::along(Vec3::Z * spin));
    let on_shaft = world.scene.body_pose(shaft)?.inverse().compose(&place);
    let phase = gears::phase(TEETH, Vec3::Z * spin, Vec3::NEG_X, false);
    let driver = form.prisms(phase, on_shaft.compose(&first));
    rough_teeth(world, shaft, &driver, BEVELS, rub.bevels)?;

    let middle = Vec3::NEG_Y * DROP;
    let lying = Transform::new(middle, gears::along(Vec3::X));
    let (mass, inertia) = gears::disc(WORM, 2.0 * HALF_LENGTH);
    let worm = rigid::body(
        world,
        place.compose(&lying),
        mass + 0.5,
        inertia + Vec3::splat(5.0e-4),
    )?;
    let thread = DRIVE.thread();
    rough_teeth(world, worm, &thread, MESH, rub.worm)?;
    let phase = gears::phase(TEETH, Vec3::NEG_X, Vec3::Z * spin, true);
    let second = Transform::new(meet, gears::along(Vec3::NEG_X));
    let driven = form.prisms(phase, lying.inverse().compose(&second));
    rough_teeth(world, worm, &driven, BEVELS, rub.bevels)?;

    let wheel = rigid::body_of(world, place, &wheel_parts())?;
    let cogs = DRIVE.wheel_teeth();
    rough_teeth(world, wheel, &cogs, MESH, rub.worm)?;
    let cam = cam();
    let mut desc = ColliderDesc::new(ColliderGeometry::ConvexParts(vec![cam.clone()]));
    desc.parent = Some(wheel);
    desc.memberships = CAM;
    desc.filter = CAM;
    desc.friction = rub.cam;
    world.scene.insert_collider(desc)?;

    for (body, at, axis) in [(worm, middle, Vec3::X), (wheel, Vec3::ZERO, Vec3::NEG_Z)] {
        let (at, axis) = (place.transform_point(at), place.rotation * axis);
        rigid::joint(world, None, body, JointType::Revolute, at, axis)?;
    }
    Ok(WormCam {
        worm,
        wheel,
        shaft,
        place,
        reach,
        parts: [driver, driven, thread, cogs],
        cam,
    })
}

impl WormCam {
    /// Angle the cam has turned (rad).
    pub fn turned(&self, world: &RigidWorld) -> f64 {
        let pose = world.scene.body_pose(self.wheel);
        pose.map_or(f64::NAN, |p| {
            -2.0 * (self.place.rotation.inverse() * p.rotation).z.asin()
        })
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        let at = |body: BodyHandle| world.scene.body_pose(body).unwrap_or(Transform::IDENTITY);
        let (shaft, worm, wheel) = (at(self.shaft), at(self.worm), at(self.wheel));
        for part in &self.parts[0] {
            prism(canvas, shaft, part, palette::AMBER);
        }
        for part in &self.parts[1] {
            prism(canvas, worm, part, palette::AMBER);
        }
        for part in &self.parts[2] {
            thread_piece(canvas, worm, part, DRIVE.worm);
        }
        for (k, part) in self.parts[3].iter().enumerate() {
            let color = if k < DRIVE.slices {
                palette::IVORY
            } else {
                DRIVE.wheel
            };
            prism(canvas, wheel, part, color);
        }
        let core = WORM - 1.2 * CUT.module;
        let along = |z: f64| worm.transform_point(Vec3::Z * z);
        canvas.cylinder(along(-HALF_LENGTH), along(HALF_LENGTH), core, DRIVE.worm);
        let root = CUT.pitch(WHEEL) - 1.2 * CUT.module;
        band(
            canvas,
            wheel,
            [root - 0.03, root],
            [0.0, CUT.face],
            DRIVE.wheel,
        );
        let colours = [DRIVE.wheel, palette::IVORY];
        spokes(
            canvas,
            wheel,
            5,
            [0.02, root - 0.025],
            [0.0, 0.014, 0.012],
            colours,
        );
        prism(canvas, wheel, &self.cam, palette::LIME);
        band(
            canvas,
            wheel,
            [0.0, 0.03],
            [0.5 * FRONT, 0.5 * FRONT],
            palette::LIME,
        );
        for a in [
            FRAC_PI_2 + TURN - 0.35 * SPAN,
            FRAC_PI_2 + TURN - 0.65 * SPAN,
        ] {
            let turn = Quat::from_rotation_z(a);
            let arm = Transform::new(turn * Vec3::new(0.07, 0.0, FRONT), turn);
            canvas.cuboid(
                wheel.compose(&arm),
                Vec3::new(0.06, 0.012, THIN),
                palette::LIME,
            );
        }
        let line =
            |a: Vec3, b: Vec3| (self.place.transform_point(a), self.place.transform_point(b));
        let seat = |x: f64, y: f64, z: f64| self.place.transform_point(Vec3::new(x, y, z));
        for (x, y) in [(0.0, 0.0), (-0.11, -DROP), (self.reach - 0.12, -DROP)] {
            let top = seat(x, y, -0.12);
            canvas.cylinder(top.with_y(0.0), top, 0.014, palette::STEEL);
            if y < 0.0 {
                canvas.cylinder(top, seat(x, y, 0.02), 0.02, palette::STEEL);
            }
        }
        let axis = |x: f64| Vec3::new(x, -DROP, 0.0);
        let (a, b) = line(axis(-0.13), axis(self.reach - 0.03));
        canvas.cylinder(a, b, 0.014, palette::IVORY);
        let (a, b) = line(Vec3::Z * -0.12, Vec3::Z * (FRONT + 0.012));
        canvas.cylinder(a, b, 0.012, palette::IVORY);
    }
}
