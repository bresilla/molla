use crate::harness::linkage;
use crate::harness::look::Tag;
use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc};
use molla_solvers::suspension::{
    Arm, Coil, Corner, DoubleWishbone, Linkage, Steer, Strut, TrailingArm, WheelBody, WheelRates,
};
use std::f64::consts::{FRAC_PI_2, TAU};

pub const SPEC: Spec = Spec {
    name: "suspension_rig",
    about: "Four kinds of wheel suspension on one roller that turns off its centre.",
    look_for: "all wheels rise and fall together, but each linkage leans its wheel differently; the panel compares the lean with plane geometry.",
    view: View::Fixed(camera([0.1, 0.72, -0.02], 5.1, FRAC_PI_2 - 0.1, 0.14)),
    seconds: 16.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const STEP: f64 = 1.0 / 480.0;
/// Roller radius and distance of its shaft from its centre (m).
const ROLLER: f64 = 0.24;
const THROW: f64 = 0.045;
/// Turns per second at first and at last, and the seconds in which the roller speeds up.
const TURNS: [f64; 2] = [0.4, 1.6];
const FASTER: [f64; 2] = [6.5, 8.5];
/// Height of the roller's shaft (m).
const SHAFT: f64 = 0.3;
const RADIUS: f64 = 0.3;
const WIDTH: f64 = 0.2;
/// Distance between two stands, and of a stand's origin from the middle of its place (m).
const PITCH: f64 = 0.98;
const ASIDE: f64 = 0.45;
const GRIP: f64 = 0.6;
/// Half length of the thin disk under the round tread (m).
const TREAD_CORE: f64 = 1e-4;
/// Thickness of the drawn tubes (m).
const TUBE: f64 = 0.034;
/// Time from which the wheels count as settled on the roller (s).
const SETTLED: f64 = 1.0;
/// Values at each wheel: 3000 N on its spring at rest and 25 N more per mm.
const RATES: WheelRates = WheelRates {
    load: 3000.0,
    rate: 25_000.0,
    damping: 1500.0,
    travel: [0.09, 0.09],
};
const NO_COIL: Coil = Coil {
    rate: 0.0,
    free_length: 0.0,
    bump: 0.0,
    rebound: 0.0,
    lengths: [0.0, f64::INFINITY],
    stop_rate: 0.0,
    stop_damping: 0.0,
};
const WHEEL: WheelBody = WheelBody {
    centre: Vec3::new(0.0, 0.0, 0.8),
    radius: RADIUS,
    width: WIDTH,
    mass: 18.0,
    camber: 0.0,
    toe: 0.0,
    friction: None,
};
const TOE_LINK: [Vec3; 2] = [Vec3::new(-0.13, -0.1, 0.27), Vec3::new(-0.13, -0.1, 0.68)];

struct Stand {
    name: &'static str,
    colour: Color32,
    linkage: Box<dyn Linkage>,
    corner: Corner,
    /// Origin of the fixed body, and the block and spring mount drawn on it.
    base: Vec3,
    block: Vec3,
    mount: Vec3,
    /// Travel, lean and force into the body of every frame.
    trace: Vec<[f64; 3]>,
    worst_lean: f64,
    leans: [f64; 2],
    /// Travel after the last step, largest damper force and its largest error.
    before: Option<f64>,
    damper: [f64; 2],
}

impl Stand {
    /// Damper force against damping times wheel speed times motion ratio.
    fn compare_damper(&mut self, world: &RigidWorld, time: f64, h: f64) -> Result<()> {
        let r = self.corner.reading(world)?;
        let Some(before) = self.before.replace(r.travel) else {
            return Ok(());
        };
        let Some(spec) = world.devices.springs.spec(self.corner.spring) else {
            return Ok(());
        };
        if time > SETTLED {
            let ratio = self.linkage.motion_ratio(0.5 * (before + r.travel))?;
            let expected = spec.coil.bump * ratio * (r.travel - before) / h;
            let [largest, error] = self.damper;
            self.damper = [
                largest.max(expected.abs()),
                error.max((r.damper_force - expected).abs()),
            ];
        }
        Ok(())
    }
}

struct Rig {
    world: RigidWorld,
    roller: BodyHandle,
    stands: Vec<Stand>,
    time: f64,
    gap: f64,
    lift_error: f64,
}

/// Arm along the car's cross direction between points given as height and distance.
fn arm(pivot: [f64; 2], joint: [f64; 2], mass: f64) -> Arm {
    Arm {
        pivot: Vec3::new(0.0, pivot[1], pivot[0]),
        axis: Vec3::X,
        span: 0.34,
        joint: Vec3::new(0.0, joint[1], joint[0]),
        mass,
    }
}

fn lower() -> Arm {
    arm([0.27, -0.12], [0.68, -0.12], 4.0)
}

fn wishbone(pivot: [f64; 2], joint: [f64; 2]) -> Result<DoubleWishbone> {
    let wishbone = DoubleWishbone {
        lower: lower(),
        upper: arm(pivot, joint, 2.5),
        toe_link: TOE_LINK,
        spring_body: Vec3::new(0.0, 0.42, 0.4),
        spring_arm: Vec3::new(0.0, -0.1, 0.53),
        coil: NO_COIL,
        steer: Steer::Fixed,
        upright_mass: 6.0,
        wheel: WHEEL,
    };
    Ok(wishbone.with_wheel_rates(RATES)?)
}

fn strut() -> Result<Strut> {
    let strut = Strut {
        lower: lower(),
        mount: Vec3::new(0.0, 0.52, 0.55),
        seat: Vec3::new(0.0, 0.16, 0.63),
        toe_link: TOE_LINK,
        coil: NO_COIL,
        steer: Steer::Fixed,
        upright_mass: 7.0,
        rod_mass: 1.5,
        wheel: WHEEL,
    };
    Ok(strut.with_wheel_rates(RATES)?)
}

fn trailing() -> Result<TrailingArm> {
    let trailing = TrailingArm {
        arm: Arm {
            pivot: Vec3::new(0.46, 0.02, 0.46),
            axis: Vec3::Z,
            span: 0.3,
            joint: Vec3::new(0.0, 0.0, 0.66),
            mass: 9.0,
        },
        spring_body: Vec3::new(0.12, 0.42, 0.52),
        spring_arm: Vec3::new(0.12, 0.0, 0.52),
        coil: NO_COIL,
        wheel: WHEEL,
    };
    Ok(trailing.with_wheel_rates(RATES)?)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let bones = [
        (
            "short upper arm",
            palette::CORAL,
            wishbone([0.4, 0.14], [0.66, 0.16])?,
        ),
        (
            "tilted arms",
            palette::VIOLET,
            wishbone([0.38, 0.06], [0.66, 0.17])?,
        ),
    ];
    let count = bones.len() + 2;
    let place = |i: usize| {
        let across = (i as f64 - 0.5 * (count - 1) as f64) * PITCH - ASIDE;
        Vec3::new(0.0, SHAFT + ROLLER + RADIUS, across)
    };
    let mut stands: Vec<Stand> = Vec::new();
    let fixed = |world: &mut RigidWorld, i: usize| {
        rigid::fixed(world, Transform::from_translation(place(i)))
    };
    let middle = Vec3::new(0.0, 0.02, 0.14);
    let stand = |name, colour, linkage, corner, i, block, mount| Stand {
        name,
        colour,
        linkage,
        corner,
        base: place(i),
        block,
        mount,
        trace: Vec::new(),
        worst_lean: 0.0,
        leans: [f64::INFINITY, f64::NEG_INFINITY],
        before: None,
        damper: [0.0; 2],
    };
    let link = trailing()?;
    let body = fixed(&mut world, 0)?;
    let corner = link.insert(&mut world, body)?;
    add_tread(&mut world, corner.wheel)?;
    let ahead = Vec3::new(link.arm.pivot.x, 0.02, 0.2);
    let mount = link.spring_body;
    let link = Box::new(link);
    stands.push(stand(
        "trailing arm",
        palette::LIME,
        link,
        corner,
        0,
        ahead,
        mount,
    ));
    for (k, (name, colour, link)) in bones.into_iter().enumerate() {
        let body = fixed(&mut world, 1 + k)?;
        let corner = link.insert(&mut world, body)?;
        add_tread(&mut world, corner.wheel)?;
        let mount = link.spring_body;
        let link = Box::new(link);
        stands.push(stand(name, colour, link, corner, 1 + k, middle, mount));
    }
    let link = strut()?;
    let body = fixed(&mut world, 3)?;
    let corner = link.insert(&mut world, body)?;
    add_tread(&mut world, corner.wheel)?;
    let mount = link.mount;
    let link = Box::new(link);
    stands.push(stand(
        "strut",
        palette::TEAL,
        link,
        corner,
        3,
        middle,
        mount,
    ));

    // The shaft turns at a steady speed; the roller sits off its centre.
    let roller = world.scene.insert_body(BodyDesc {
        kind: BodyKind::Kinematic,
        params: molla_sim::BodyParams::new()
            .with_pose(Transform::from_translation(Vec3::Y * SHAFT)),
        velocity: SpatialVector::new(Vec3::ZERO, Vec3::Z * (TAU * TURNS[0])),
        ..Default::default()
    })?;
    let mut drum = ColliderDesc::new(ColliderGeometry::Cylinder {
        radius: ROLLER,
        half_height: half_length(count),
    });
    drum.parent = Some(roller);
    drum.pose = Transform::new(Vec3::X * THROW, Quat::from_rotation_x(FRAC_PI_2));
    drum.friction = GRIP;
    // Contacts take the mean of both materials: 20 MN/m against the wheels.
    drum.contact_material.stiffness = 4e7;
    drum.contact_material.damping = 2.6e4;
    world.scene.insert_collider(drum)?;
    // The roller moves by itself within every step.
    world
        .scene
        .set_kinematic_acceleration(roller, Some(SpatialVector::ZERO))?;
    Ok(Box::new(Rig {
        world,
        roller,
        stands,
        time: 0.0,
        gap: 0.0,
        lift_error: 0.0,
    }))
}

/// Round tread: its cross section is half a circle as wide as the wheel.
fn add_tread(world: &mut RigidWorld, wheel: BodyHandle) -> Result<()> {
    let edge = 0.5 * WIDTH;
    let shape = ColliderGeometry::RoundCylinder {
        half_height: TREAD_CORE,
        radius: RADIUS - edge,
        border_radius: edge,
    };
    let mut tread = ColliderDesc::new(shape);
    tread.parent = Some(wheel);
    tread.pose = Transform::from_rotation(Quat::from_rotation_x(FRAC_PI_2));
    tread.friction = GRIP;
    world.scene.insert_collider(tread)?;
    Ok(())
}

/// Angular acceleration of the roller (rad/s2).
fn roller_gain(time: f64) -> f64 {
    if (FASTER[0]..FASTER[1]).contains(&time) {
        TAU * (TURNS[1] - TURNS[0]) / (FASTER[1] - FASTER[0])
    } else {
        0.0
    }
}

fn half_length(count: usize) -> f64 {
    0.5 * count as f64 * PITCH + 0.03
}

impl Rig {
    fn roller_pose(&self) -> Transform {
        let pose = self.world.scene.body_pose(self.roller);
        pose.unwrap_or(Transform::IDENTITY)
    }

    fn draw_roller(&self, canvas: &mut Canvas) {
        let pose = self.roller_pose();
        let half = half_length(self.stands.len());
        let along = Vec3::Z * half;
        let centre = pose.transform_point(Vec3::X * THROW);
        canvas.cylinder(centre - along, centre + along, ROLLER, palette::IVORY);
        // Bars along the roller; the wide red one marks its high side.
        for k in 0..8 {
            let angle = TAU * f64::from(k) / 8.0;
            let out = Vec3::new(angle.cos(), angle.sin(), 0.0);
            let (sunk, size, colour) = if k == 0 {
                (0.018, 0.022, palette::CORAL)
            } else {
                (0.005, 0.008, palette::STEEL)
            };
            let bar = pose.transform_point(Vec3::X * THROW + out * (ROLLER - sunk));
            canvas.cylinder(bar - along, bar + along, size, colour);
        }
        let shaft = Vec3::Z * (half + 0.14);
        let axis = pose.position;
        canvas.cylinder(axis - shaft, axis + shaft, 0.035, palette::GRAPHITE);
        for side in [-1.0, 1.0] {
            // Arm on the end face from the shaft to the high side.
            let face = Vec3::Z * (side * (half + 0.006));
            let tip = pose.transform_point(Vec3::X * (THROW + ROLLER - 0.03));
            canvas.capsule(axis + face, tip + face, 0.02, palette::CORAL);
            let at = axis + Vec3::Z * (side * (half + 0.11));
            let tall = 0.5 * SHAFT + 0.03;
            let block = Transform::from_translation(at.with_y(tall));
            canvas.cuboid(block, Vec3::new(0.08, tall, 0.025), palette::STEEL);
        }
    }

    /// Fixed body: a block that holds the arms, a bracket to the spring and a post.
    fn draw_stand(&self, canvas: &mut Canvas, stand: &Stand) {
        let at = |p: Vec3| stand.base + p;
        let half = Vec3::new(0.11, 0.17, 0.1);
        canvas.cuboid(
            Transform::from_translation(at(stand.block)),
            half,
            stand.colour,
        );
        // Brackets from the block to the pins of the arms and the rods.
        if let Ok(points) = stand.corner.points(&self.world) {
            let arms = points.arms.iter().flat_map(|[a, b, _]| [*a, *b]);
            let rods = points.rods.iter().map(|[a, _]| *a);
            let centre = at(stand.block);
            for pin in arms.chain(rods) {
                let inside = centre + (pin - centre).clamp(-half * 0.8, half * 0.8);
                canvas.capsule(inside, pin, 0.022, stand.colour);
            }
        }
        let elbow = stand.block.with_y(stand.mount.y);
        canvas.capsule(at(stand.block), at(elbow), 0.032, stand.colour);
        canvas.capsule(at(elbow), at(stand.mount), 0.032, stand.colour);
        canvas.tags.push(Tag {
            place: at(elbow.lerp(stand.mount, 0.4)) + Vec3::Y * 0.12,
            word: stand.name.into(),
            strength: 1.0,
        });
        // Posts stand clear of the roller, ahead of it or behind it.
        let foot = if stand.block.x > 0.3 {
            stand.block
        } else {
            stand.block - Vec3::X * 0.55
        };
        canvas.cylinder(at(foot).with_y(0.0), at(foot), 0.045, palette::STEEL);
        canvas.cylinder(at(foot), at(stand.block), 0.045, palette::STEEL);
    }

    fn sheet(&self) -> Panel {
        let (width, height) = (620, 960);
        let mut sheet = Sheet::new(width, height).with_letters(21.0);
        let lean = Area(62, 50, 530, 400);
        let load = Area(62, 656, 530, 190);
        let ticks = [-40.0, -20.0, 0.0, 20.0, 40.0];
        let map = sheet.axes(
            lean,
            &Axes {
                x: (-50.0, 50.0),
                y: (-3.5, 3.5),
                x_ticks: &ticks,
                y_ticks: &[-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
            },
        );
        for stand in &self.stands {
            let theory = (-50..=50).step_by(5).filter_map(|mm| {
                let stance = stand.linkage.at(f64::from(mm) * 1e-3).ok()?;
                Some((f64::from(mm), stance.camber().to_degrees()))
            });
            sheet.curve(lean, &map, theory, 10.0, stand.colour);
        }
        for stand in &self.stands {
            let points = stand.trace.iter().map(|p| (p[0] * 1e3, p[1].to_degrees()));
            sheet.curve(lean, &map, points, 3.0, stand.colour);
        }
        let map = sheet.axes(
            load,
            &Axes {
                x: (-50.0, 50.0),
                y: (0.0, 9.0),
                x_ticks: &ticks,
                y_ticks: &[0.0, 3.0, 6.0, 9.0],
            },
        );
        for stand in &self.stands {
            let points = stand.trace.iter().map(|p| (p[0] * 1e3, p[2] * 1e-3));
            sheet.curve(load, &map, points, 3.0, stand.colour);
        }
        sheet.text(62, 14, "lean of the wheel, degrees", tone::INK);
        sheet.text(62, 620, "spring and damper push the body, kN", tone::INK);
        sheet.text(330, 486, "wheel up or down, mm", tone::INK);
        sheet.text(330, 882, "wheel up or down, mm", tone::INK);
        for (i, stand) in self.stands.iter().enumerate() {
            let (x, y) = (62 + 270 * (i % 2), 524 + 32 * (i / 2));
            sheet.text(x, y, stand.name, stand.colour);
        }
        sheet.text(62, 926, "pale: geometry   dark: simulated", tone::INK);
        sheet.into_panel("How the wheels lean")
    }
}

impl Scene for Rig {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt / STEP).round().max(1.0) as usize;
        let h = dt / steps as f64;
        for _ in 0..steps {
            let gain = Vec3::Z * roller_gain(self.time + 0.5 * h);
            let push = SpatialVector::new(Vec3::ZERO, gain);
            self.world
                .scene
                .set_kinematic_acceleration(self.roller, Some(push))?;
            self.world.step(h)?;
            self.time += h;
            for stand in &mut self.stands {
                stand.compare_damper(&self.world, self.time, h)?;
            }
        }
        let drum = self.roller_pose().transform_point(Vec3::X * THROW);
        for stand in &mut self.stands {
            let r = stand.corner.reading(&self.world)?;
            self.gap = self.gap.max(r.gap);
            if self.time < SETTLED {
                continue;
            }
            let force = r.spring_force + r.damper_force + r.stop_force;
            stand.trace.push([r.travel, r.camber, force]);
            let theory = stand.linkage.at(r.travel)?.camber();
            stand.worst_lean = stand.worst_lean.max((r.camber - theory).abs());
            stand.leans = [stand.leans[0].min(r.camber), stand.leans[1].max(r.camber)];
            // The round tread carries a leaned wheel nearer to its middle.
            let (sin, cos) = r.camber.sin_cos();
            let edge = 0.5 * WIDTH;
            let reach = ROLLER + edge + (RADIUS - edge) * cos + TREAD_CORE * sin.abs();
            let hub = self.world.scene.body_pose(stand.corner.wheel)?.position;
            let above = (reach * reach - (hub.x - drum.x).powi(2)).sqrt();
            self.lift_error = self.lift_error.max((hub.y - drum.y - above).abs());
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        canvas.side = Some(0.34);
        self.draw_roller(canvas);
        for stand in &self.stands {
            self.draw_stand(canvas, stand);
        }
        canvas.hero(|canvas| {
            for stand in &self.stands {
                if let Ok(points) = stand.corner.points(&self.world) {
                    linkage::draw(canvas, &points, TUBE, linkage::Paint::default());
                }
                if let Ok(pose) = self.world.scene.body_pose(stand.corner.wheel) {
                    outdoor::wheel(canvas, pose, RADIUS, WIDTH, palette::STEEL);
                }
            }
        });
        canvas.panel_with(|| self.sheet());
        canvas.text(format!(
            "the roller lifts every wheel by {:2.0} mm",
            2e3 * THROW
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let lean = self.stands.iter().map(|s| s.worst_lean).fold(0.0, f64::max);
        let damper = self.stands.iter().map(|s| s.damper[1] / s.damper[0]);
        let damper = damper.fold(0.0, f64::max);
        let swing = |s: &Stand| (s.leans[1] - s.leans[0]).to_degrees();
        vec![
            Check::at_most(
                "lean off the plane geometry",
                lean.to_degrees(),
                0.02,
                "deg",
            ),
            Check::at_most("closing gap of the linkages", self.gap * 1e3, 0.05, "mm"),
            Check::at_most(
                "wheel height off the roller's surface",
                1e3 * self.lift_error,
                0.5,
                "mm",
            ),
            Check::at_most(
                "damper force off damping times wheel speed",
                100.0 * damper,
                2.0,
                "%",
            ),
            Check::at_most(
                "lean change of the trailing arm",
                swing(&self.stands[0]),
                0.05,
                "deg",
            ),
            Check::at_least(
                "lean change with tilted arms",
                swing(&self.stands[2]),
                4.0,
                "deg",
            ),
        ]
    }
}
