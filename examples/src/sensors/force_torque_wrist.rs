use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::render::video_capture::FPS;
use molla_core::BodyId;
use molla_sensors::rig::ContactMatch;
use molla_sensors::{Mount, SensorId, SensorKind, SensorRig};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_solvers::devices::WorldReadout;
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "force_torque_wrist",
    about: "An arm wipes a sprung table, holding a set force with its wrist force/torque sensor.",
    look_for: "the pad comes down, presses at 15, 30, 45 and 20 N and wipes the stains away, faster under more force; the wrist reading lies on the reading of the scale under the table, the drag on friction times load, and the point of pressure found from the wrist sensor stays inside the pad; the arrow shows the force on the pad averaged over about a tenth of a second.",
    view: View::Orbit {
        start: camera([0.42, 0.6, 0.0], 2.2, 0.75, 0.5),
        rate: 0.05,
    },
    seconds: 14.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const SUBSTEPS: usize = 16;
const SHOULDER: Vec3 = Vec3::new(0.0, 0.62, 0.0);
const UPPER: f64 = 0.5;
const FORE: f64 = 0.45;
const PAD: Vec3 = Vec3::new(0.06, 0.02, 0.08);
const PAD_MASS: f64 = 0.6;
/// Wrist axis above the pad centre (m).
const STEM: f64 = 0.12;
const FRICTION: f64 = 0.4;
/// Averaging time of the drawn arrow (s).
const ARROW: f64 = 0.12;
const TABLE: Vec3 = Vec3::new(0.24, 0.02, 0.36);
const TABLE_AT: Vec3 = Vec3::new(0.62, 0.40, 0.0);
const TABLE_MASS: f64 = 4.0;
const SPRING: f64 = 6000.0;
const DAMPER: f64 = 200.0;
/// Start of wiping and of the final lift (s).
const WIPE: f64 = 1.2;
const LIFT: f64 = 13.0;
/// Set force from each time on (s, N).
const SCHEDULE: [(f64, f64); 4] = [(0.0, 15.0), (4.0, 30.0), (7.5, 45.0), (10.5, 20.0)];
/// Stain cells along x and z.
const CELLS: (usize, usize) = (48, 72);
/// Wear per newton of load and metre of slip.
const WEAR: f64 = 0.16;

struct Channels {
    force: SensorId,
    torque: SensorId,
    accel: SensorId,
    contact: SensorId,
}

/// Load on the pad worked out from the wrist wrench, in tool axes at the wrist.
#[derive(Clone, Copy, Default)]
struct Load {
    force: Vec3,
    centre: Vec3,
}

#[derive(Clone, Copy)]
struct Record {
    time: f64,
    set: f64,
    normal: f64,
    scale: f64,
    drag: f64,
    slip: f64,
}

struct Wiper {
    world: RigidWorld,
    readout: WorldReadout,
    rig: SensorRig,
    channels: Channels,
    turret: BodyHandle,
    upper: BodyHandle,
    fore: BodyHandle,
    pad: BodyHandle,
    table: BodyHandle,
    joints: [JointHandle; 4],
    motors: [JointMotor; 4],
    home: [f64; 4],
    height: f64,
    touched: Option<f64>,
    time: f64,
    load: Load,
    /// The load averaged over about [`ARROW`], for the drawn arrow.
    shown: Load,
    stains: Vec<f64>,
    dirt: f64,
    history: Vec<Record>,
    trail: Vec<(Vec3, f64)>,
    samples: usize,
    load_error: f64,
    worst_centre: f64,
    ratio: (f64, f64, f64),
    tare: f64,
}

/// Joint angles (yaw, shoulder, elbow, wrist) that put a level pad's centre at `p`.
fn reach(p: Vec3) -> [f64; 4] {
    let (r, h) = (p.x.hypot(p.z), p.y + STEM - SHOULDER.y);
    let d2 = r * r + h * h;
    let bend = ((UPPER * UPPER + FORE * FORE - d2) / (2.0 * UPPER * FORE)).clamp(-1.0, 1.0);
    let rise = ((UPPER * UPPER + d2 - FORE * FORE) / (2.0 * UPPER * d2.sqrt())).clamp(-1.0, 1.0);
    let shoulder = h.atan2(r) + rise.acos();
    let elbow = bend.acos() - PI;
    [(-p.z).atan2(p.x), shoulder, elbow, -shoulder - elbow]
}

/// Pad centre over the table: a sine across it that creeps along and back.
fn path(t: f64) -> (f64, f64) {
    let s = (t - WIPE).max(0.0);
    let along = 0.62 - 0.14 * (PI * s / 5.9).cos();
    let soft = (s / 0.8).min(1.0);
    (
        along,
        0.24 * soft * soft * (3.0 - 2.0 * soft) * (2.0 * PI * s / 2.3).sin(),
    )
}

fn set_force(t: f64) -> f64 {
    let from = |s: &&(f64, f64)| t >= s.0;
    SCHEDULE.iter().rev().find(from).map_or(0.0, |s| s.1)
}

/// Stain strength in `[0, 1]` at a table cell.
fn stain(i: usize, j: usize) -> f64 {
    let (x, z) = (i as f64 / CELLS.0 as f64, j as f64 / CELLS.1 as f64 * 1.5);
    let blobs = [
        (0.30, 0.30, 0.22),
        (0.62, 0.52, 0.26),
        (0.35, 0.80, 0.20),
        (0.70, 1.08, 0.24),
        (0.32, 1.22, 0.18),
        (0.74, 0.20, 0.14),
    ];
    let ripple = 0.12 * (23.0 * x + 5.0 * (9.0 * z).sin()).sin();
    blobs
        .iter()
        .map(|&(a, b, r)| (1.6 * (1.0 + ripple - (x - a).hypot(z - b) / r)).clamp(0.0, 1.0))
        .fold(0.0, f64::max)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.6)?;
    let table = rigid::body(
        &mut world,
        Transform::from_translation(TABLE_AT),
        TABLE_MASS,
        rigid::box_inertia(TABLE_MASS, TABLE),
    )?;
    let slab = ColliderGeometry::Cuboid {
        half_extents: TABLE,
    };
    rigid::collider(&mut world, table, slab, FRICTION, 0.0)?;
    let slide = rigid::joint(
        &mut world,
        None,
        table,
        JointType::Prismatic,
        TABLE_AT,
        Vec3::Y,
    )?;
    let spring = JointMotor {
        mode: JointTargetMode::Position,
        target_position: TABLE_MASS * 9.81 / SPRING,
        stiffness: SPRING,
        damping: DAMPER,
        ..JointMotor::default()
    };
    world
        .scene
        .set_joint_motor(slide, JointAxis::LinX, spring)?;

    // Arm in its starting pose above the table
    let height = TABLE_AT.y + TABLE.y + PAD.y + 0.045;
    let (x, z) = path(0.0);
    let start = Vec3::new(x, height, z);
    let home = reach(start);
    let elbow = SHOULDER + Quat::from_rotation_z(home[1]) * Vec3::X * UPPER;
    let wrist = start + Vec3::Y * STEM;
    let mut link = |centre: Vec3, angle: f64, mass: f64, half: Vec3| {
        let pose = Transform::new(centre, Quat::from_rotation_z(angle));
        rigid::body(&mut world, pose, mass, rigid::box_inertia(mass, half))
    };
    let turret = link(
        SHOULDER - Vec3::Y * 0.06,
        0.0,
        3.0,
        Vec3::new(0.09, 0.06, 0.09),
    )?;
    let half = Vec3::new(0.5 * UPPER, 0.04, 0.04);
    let upper = link((SHOULDER + elbow) * 0.5, home[1], 2.0, half)?;
    let half = Vec3::new(0.5 * FORE, 0.035, 0.035);
    let fore = link((elbow + wrist) * 0.5, home[1] + home[2], 1.5, half)?;
    let pad = link(start, 0.0, PAD_MASS, PAD)?;
    let foam = ColliderGeometry::Cuboid { half_extents: PAD };
    rigid::collider(&mut world, pad, foam, FRICTION, 0.0)?;
    let hinge = JointType::Revolute;
    let base = SHOULDER - Vec3::Y * 0.12;
    let joints = [
        rigid::joint(&mut world, None, turret, hinge, base, Vec3::Y)?,
        rigid::joint(&mut world, Some(turret), upper, hinge, SHOULDER, Vec3::Z)?,
        rigid::joint(&mut world, Some(upper), fore, hinge, elbow, Vec3::Z)?,
        rigid::joint(&mut world, Some(fore), pad, hinge, wrist, Vec3::Z)?,
    ];
    let motors = [3000.0, 6000.0, 4000.0, 1500.0].map(|gain| JointMotor {
        mode: JointTargetMode::Position,
        stiffness: gain,
        damping: 0.05 * gain,
        max_force: 400.0,
        ..JointMotor::default()
    });

    let id = |b: BodyHandle| -> Result<BodyId> {
        world
            .scene
            .body_index(b)
            .ok_or_else(|| "missing body".into())
    };
    let model = world.scene.model();
    let mut rig = SensorRig::new(model, 5)?;
    let mount = Mount::at(id(pad)?, Vec3::Y * STEM);
    let channels = Channels {
        force: rig.add(model, SensorKind::Force(mount))?,
        torque: rig.add(model, SensorKind::Torque(mount))?,
        accel: rig.add(
            model,
            SensorKind::Accelerometer(Mount::at(id(pad)?, Vec3::ZERO)),
        )?,
        contact: rig.add(
            model,
            SensorKind::ContactForce {
                sensing: ContactMatch::Body(id(pad)?),
                counterpart: ContactMatch::Any,
            },
        )?,
    };
    let stains: Vec<f64> = (0..CELLS.0 * CELLS.1)
        .map(|k| stain(k % CELLS.0, k / CELLS.0))
        .collect();
    Ok(Box::new(Wiper {
        world,
        readout: WorldReadout::new(),
        rig,
        channels,
        turret,
        upper,
        fore,
        pad,
        table,
        joints,
        motors,
        home,
        height,
        touched: None,
        time: 0.0,
        load: Load::default(),
        shown: Load::default(),
        dirt: stains.iter().sum(),
        stains,
        history: Vec::new(),
        trail: Vec::new(),
        samples: 0,
        load_error: 0.0,
        worst_centre: 0.0,
        ratio: (0.0, f64::INFINITY, 0.0),
        tare: 0.0,
    }))
}

impl Wiper {
    fn pose(&self, body: BodyHandle) -> Transform {
        let pose = self.world.scene.body_pose(body);
        pose.unwrap_or(Transform::IDENTITY)
    }

    /// Joint targets for the path, with the pad height driven by the measured force.
    fn command(&mut self, h: f64) -> Result<()> {
        let normal = self.load.force.y;
        if self.time > LIFT {
            self.height += 0.12 * h;
        } else if self.touched.is_none() {
            self.height -= 0.07 * h;
            if normal > 3.0 {
                self.touched = Some(self.time);
            }
        } else {
            self.height += 0.0022 * (normal - set_force(self.time)) * h;
        }
        let (x, z) = path(self.time.min(LIFT));
        let angles = reach(Vec3::new(x, self.height, z));
        for (i, motor) in self.motors.iter_mut().enumerate() {
            let target = angles[i] - self.home[i];
            motor.target_velocity = if self.time > 0.0 {
                (target - motor.target_position) / h
            } else {
                0.0
            };
            motor.target_position = target;
            self.world
                .scene
                .set_joint_motor(self.joints[i], JointAxis::AngX, *motor)?;
        }
        Ok(())
    }

    /// Load on the pad: the wrist wrench less the pad's own weight and inertia.
    fn measure(&mut self) {
        let carried = self.rig.read_vec3(self.channels.accel) * PAD_MASS;
        let force = carried - self.rig.read_vec3(self.channels.force);
        let com = -Vec3::Y * STEM;
        let moment = com.cross(carried) - self.rig.read_vec3(self.channels.torque);
        let y = -STEM - PAD.y;
        let centre = if force.y > 1.0 {
            Vec3::new(
                (moment.z + y * force.x) / force.y,
                y,
                (y * force.z - moment.x) / force.y,
            )
        } else {
            Vec3::Y * y
        };
        self.load = Load { force, centre };
    }

    /// Load that compresses the table's spring and damper.
    fn scale(&self) -> f64 {
        let drop = TABLE_AT.y - self.pose(self.table).position.y;
        let speed = self
            .world
            .scene
            .body_velocity(self.table)
            .map_or(0.0, |v| v.linear.y);
        SPRING * drop - DAMPER * speed
    }

    /// Wear the stains under the pad and compare the wrench with the other readings.
    fn score(&mut self, h: f64) -> Result<()> {
        let pad = self.pose(self.pad);
        let velocity = self.world.scene.body_velocity(self.pad)?.linear;
        let slip = velocity.with_y(0.0).length();
        let (normal, scale) = (self.load.force.y, self.scale());
        let drag = self.load.force.x.hypot(self.load.force.z);
        if normal > 1.0 {
            for (k, stain) in self.stains.iter_mut().enumerate() {
                let q = pad.inverse_transform_point(cell(k));
                if *stain > 0.0 && q.x.abs() < PAD.x && q.z.abs() < PAD.z {
                    *stain = (*stain - WEAR * normal * slip * h).max(0.0);
                }
            }
        }
        if self.time > LIFT + 0.4 {
            self.tare = self.tare.max(self.load.force.length());
        }
        let settled = self.touched.is_some_and(|t| self.time > t + 0.5) && self.time < LIFT;
        if settled {
            self.samples += 1;
            self.load_error += (normal - scale).powi(2);
            let contact = self.rig.read(self.channels.contact);
            let world = Vec3::new(contact[6], contact[7], contact[8]);
            let centre = pad.inverse_transform_point(world) - Vec3::Y * STEM;
            let off = (centre - self.load.centre).with_y(0.0).length();
            self.worst_centre = self.worst_centre.max(off);
            if slip > 0.15 {
                let mu = drag / normal;
                self.ratio.0 = self.ratio.0.max(mu);
                self.ratio.1 = self.ratio.1.min(mu);
                self.ratio.2 = self.ratio.2.max(slip);
            }
        }
        Ok(())
    }

    fn cleaned(&self) -> f64 {
        1.0 - self.stains.iter().sum::<f64>() / self.dirt
    }

    /// Table seen from above, wrench read-outs and the two force plots.
    fn sheet(&self) -> Panel {
        let ink = Color32::from_rgb(196, 206, 222);
        let mut sheet = Sheet::default();
        let area = Area(0, 0, 600, 400);
        let (w, h) = (600, 400);
        let at = |px: usize, py: usize| {
            let z = ((px as f64 + 0.5) / w as f64 * 2.0 - 1.0) * TABLE.z;
            let x = ((py as f64 + 0.5) / h as f64 * 2.0 - 1.0) * TABLE.x;
            (x, z)
        };
        let pad = self.pose(self.pad);
        let touching = self.load.force.y > 1.0;
        let pixels: Vec<Color32> = (0..w * h)
            .map(|k| {
                let (x, z) = at(k % w, k / w);
                let i = ((x / TABLE.x + 1.0) * 0.5 * CELLS.0 as f64) as usize;
                let j = ((z / TABLE.z + 1.0) * 0.5 * CELLS.1 as f64) as usize;
                let dirt = self.stains[j.min(CELLS.1 - 1) * CELLS.0 + i.min(CELLS.0 - 1)];
                let base = palette::mix(tone::GROUND, palette::BRICK, dirt);
                let world = Vec3::new(TABLE_AT.x + x, pad.position.y, z);
                let q = pad.inverse_transform_point(world).abs() - PAD;
                let edge = q.x.max(q.z);
                if edge < 0.0 && edge > -0.003 && touching {
                    tone::INK
                } else {
                    base
                }
            })
            .collect();
        sheet.image(area, (w, h), &pixels);
        let place = |p: Vec3| {
            (
                (p.z / TABLE.z + 1.0) * 0.5 * w as f64,
                ((p.x - TABLE_AT.x) / TABLE.x + 1.0) * 0.5 * h as f64,
            )
        };
        for pair in self.trail.windows(2) {
            let force = panel::turbo(pair[1].1 / 50.0);
            let colour = tone::readable(force, tone::GROUND, tone::LINE);
            sheet.line(area, place(pair[0].0), place(pair[1].0), 3.0, colour);
        }
        sheet.outline(area, Color32::from_rgb(92, 104, 124));
        sheet.text(12, 10, "where the pad presses, felt at the wrist", ink);
        sheet.text(12, 372, "line colour = force, 0 to 50 N", ink);

        // Read-outs beside the map
        let f = self.load.force;
        let scale = self.scale();
        let rows = [
            ("set force", set_force(self.time), palette::ROSE),
            ("wrist, normal", f.y, palette::AMBER),
            ("scale", scale, palette::SKY),
            ("wrist, drag", f.x.hypot(f.z), palette::LIME),
        ];
        for (i, (name, value, colour)) in rows.into_iter().enumerate() {
            let y = 14 + 92 * i;
            sheet.text(624, y, name, ink);
            sheet.text(800, y, format!("{:5.1} N", tenths(value)), colour);
            sheet.fill(Area(624, y + 32, 280, 18), tone::GRID);
            let length = (value.clamp(0.0, 50.0) / 50.0 * 280.0) as usize;
            sheet.fill(Area(624, y + 32, length.max(1), 18), colour);
        }
        sheet.text(
            624,
            376,
            format!("cleaned  {:5.1} %", 100.0 * self.cleaned()),
            ink,
        );

        let ticks: Vec<f64> = (0..8).map(|i| 2.0 * f64::from(i)).collect();
        let area = Area(56, 460, 846, 220);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (0.0, 55.0),
            x_ticks: &ticks,
            y_ticks: &[0.0, 15.0, 30.0, 45.0],
        };
        let map = sheet.axes(area, &axes);
        let series =
            |value: fn(&Record) -> f64| self.history.iter().map(move |r| (r.time, value(r)));
        sheet.curve(
            area,
            &map,
            series(|r| r.scale),
            7.0,
            Color32::from_rgb(40, 92, 128),
        );
        sheet.curve(area, &map, series(|r| r.set), 1.5, palette::ROSE);
        sheet.curve(area, &map, series(|r| r.normal), 2.0, palette::AMBER);
        sheet.text(56, 428, "wrist, normal (N)", palette::AMBER);
        sheet.text(260, 428, "scale under the table", palette::SKY);
        sheet.text(520, 428, "set", palette::ROSE);

        let area = Area(56, 748, 846, 170);
        let axes = Axes {
            y: (0.0, 22.0),
            y_ticks: &[0.0, 5.0, 10.0, 15.0, 20.0],
            ..axes
        };
        let map = sheet.axes(area, &axes);
        let bound = series(|r| FRICTION * r.scale);
        sheet.curve(area, &map, bound, 7.0, Color32::from_rgb(74, 82, 98));
        sheet.curve(area, &map, series(|r| r.drag), 2.0, palette::LIME);
        sheet.text(56, 716, "wrist, drag (N)", palette::LIME);
        sheet.text(
            260,
            716,
            "friction 0.4 x scale",
            Color32::from_rgb(140, 152, 172),
        );
        sheet.into_panel("what the wrist sensor feels")
    }
}

/// `value` rounded to tenths for display, without a negative zero.
fn tenths(value: f64) -> f64 {
    (10.0 * value).round() / 10.0 + 0.0
}

/// World centre of stain cell `k` on the unloaded table top.
fn cell(k: usize) -> Vec3 {
    let at = |n: usize, count: usize| (n as f64 + 0.5) / count as f64 * 2.0 - 1.0;
    let (i, j) = (k % CELLS.0, k / CELLS.0);
    let offset = Vec3::new(at(i, CELLS.0) * TABLE.x, TABLE.y, at(j, CELLS.1) * TABLE.z);
    TABLE_AT + offset
}

impl Scene for Wiper {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.command(h)?;
            self.world.step(h)?;
            self.time += h;
            self.readout.capture(&self.world, h)?;
            self.rig.evaluate(self.readout.frame(&self.world))?;
            self.measure();
            self.score(h)?;
        }
        let f = self.load.force;
        let share = 1.0 - (-dt / ARROW).exp();
        self.shown.force = self.shown.force.lerp(f, share);
        if f.y > 1.0 {
            self.shown.centre = self.shown.centre.lerp(self.load.centre, share);
        }
        let slip = self.world.scene.body_velocity(self.pad)?.linear;
        self.history.push(Record {
            time: self.time,
            set: set_force(self.time) * f64::from(u8::from(self.time < LIFT)),
            normal: f.y,
            scale: self.scale(),
            drag: f.x.hypot(f.z),
            slip: slip.with_y(0.0).length(),
        });
        if f.y > 1.0 {
            let wrist = self
                .pose(self.pad)
                .transform_point(Vec3::Y * STEM + self.load.centre);
            self.trail.push((wrist, f.y));
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        // Sprung table and its stains
        let table = self.pose(self.table);
        canvas.cuboid(table, TABLE, palette::IVORY);
        let base = TABLE_AT.with_y(0.0);
        canvas.cylinder(base, base + Vec3::Y * 0.03, 0.16, palette::GRAPHITE);
        canvas.cylinder(base, base + Vec3::Y * 0.2, 0.028, palette::STEEL);
        let top = table.position.y - TABLE.y;
        let coil: Vec<Vec3> = (0..=120)
            .map(|i| {
                let s = f64::from(i) / 120.0;
                let a = 14.0 * PI * s;
                base + Vec3::new(0.055 * a.cos(), 0.03 + (top - 0.03) * s, 0.055 * a.sin())
            })
            .collect();
        for pair in coil.windows(2) {
            canvas.rod(pair[0], pair[1], 0.008, 8, palette::SKY);
        }
        let drop = Vec3::Y * (table.position.y - TABLE_AT.y + 0.0015);
        let half = Vec3::new(TABLE.x / CELLS.0 as f64, 0.0, TABLE.z / CELLS.1 as f64);
        for (k, &stain) in self.stains.iter().enumerate() {
            if stain > 0.02 {
                let p = cell(k) + drop;
                let corner = |x: f64, z: f64| p + Vec3::new(x * half.x, 0.0, z * half.z);
                let q = [
                    corner(-1.0, -1.0),
                    corner(1.0, -1.0),
                    corner(1.0, 1.0),
                    corner(-1.0, 1.0),
                ];
                let colour = palette::mix(palette::IVORY, palette::BRICK, stain);
                canvas.quad(q, p - Vec3::Y, colour);
            }
        }

        // Arm
        let (turret, upper, fore) = (
            self.pose(self.turret),
            self.pose(self.upper),
            self.pose(self.fore),
        );
        let pad = self.pose(self.pad);
        let shoulder = upper.transform_point(-Vec3::X * 0.5 * UPPER);
        let elbow = fore.transform_point(-Vec3::X * 0.5 * FORE);
        let wrist = fore.transform_point(Vec3::X * 0.5 * FORE);
        canvas.cylinder(Vec3::ZERO, Vec3::Y * 0.03, 0.14, palette::GRAPHITE);
        canvas.cylinder(Vec3::ZERO, Vec3::Y * 0.5, 0.08, palette::GRAPHITE);
        canvas.cuboid(turret, Vec3::new(0.09, 0.06, 0.075), palette::STEEL);
        canvas.capsule(shoulder, elbow, 0.045, palette::AMBER);
        canvas.capsule(elbow, wrist, 0.036, palette::AMBER);
        let across = turret.rotation * Vec3::Z;
        for (joint, r, w) in [
            (shoulder, 0.062, 0.085),
            (elbow, 0.055, 0.06),
            (wrist, 0.045, 0.05),
        ] {
            canvas.cylinder(joint - across * w, joint + across * w, r, palette::GRAPHITE);
        }
        let up = pad.rotation * Vec3::Y;
        canvas.cylinder(wrist - up * 0.06, wrist - up * 0.035, 0.048, palette::TEAL);
        canvas.cylinder(wrist - up * 0.1, wrist - up * 0.03, 0.024, palette::STEEL);
        canvas.cuboid(pad, PAD, palette::SKY);

        // Load on the pad, drawn at its centre of pressure
        let f = self.shown.force;
        if f.y > 1.0 {
            let at = pad.transform_point(Vec3::Y * STEM + self.shown.centre);
            let tip = at + pad.rotation * f * 0.012;
            let axis = (tip - at).normalize();
            canvas.cylinder(at, tip, 0.008, palette::CORAL);
            for i in 0..6 {
                let s = f64::from(i) / 6.0;
                let r = 0.022 * (1.0 - s);
                canvas.cylinder(
                    tip + axis * 0.05 * s,
                    tip + axis * 0.05 * (s + 0.17),
                    r,
                    palette::CORAL,
                );
            }
        }
        canvas.text(format!(
            "set {:4.0} N   wrist {:5.1} N",
            set_force(self.time),
            tenths(self.load.force.y)
        ));
        canvas.text(format!("scale under table {:5.1} N", tenths(self.scale())));
        canvas.text(format!("stains removed {:5.1} %", 100.0 * self.cleaned()));
        canvas.panel(self.sheet());
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.load.force.is_finite(),
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let load = (self.load_error / self.samples.max(1) as f64).sqrt();
        let held = self
            .history
            .iter()
            .filter(|r| {
                let since = SCHEDULE.iter().rev().find(|s| r.time >= s.0);
                since.is_some_and(|s| r.time > s.0.max(1.0) + 1.2) && r.time < LIFT
            })
            .map(|r| (r.normal - r.set).abs())
            .fold(0.0, f64::max);
        let friction = (self.ratio.0 - FRICTION).max(FRICTION - self.ratio.1);
        let sliding = self.history.iter().filter(|r| r.slip > 0.15).count() as f64 / f64::from(FPS);
        vec![
            Check::at_most("rms wrist load off the table scale", load, 0.3, "N"),
            Check::at_most(
                "worst drag / load off the friction coefficient",
                100.0 * friction / FRICTION,
                2.0,
                "%",
            ),
            Check::at_most(
                "worst pressure centre off the contact points",
                1000.0 * self.worst_centre,
                2.0,
                "mm",
            ),
            Check::at_most("worst load off the set force, settled", held, 3.0, "N"),
            Check::at_most("reading after lift-off", self.tare, 0.1, "N"),
            Check::at_least("time spent sliding", sliding, 8.0, "s"),
            Check::at_least("stains removed", 100.0 * self.cleaned(), 90.0, "%"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_kinematics_round_trips() {
        for (x, z) in [(0.48, 0.0), (0.62, 0.24), (0.76, -0.24)] {
            let p = Vec3::new(x, 0.44, z);
            let [yaw, shoulder, elbow, wrist] = reach(p);
            let bar = |angle: f64, length: f64| Quat::from_rotation_z(angle) * Vec3::X * length;
            let arm = bar(shoulder, UPPER) + bar(shoulder + elbow, FORE);
            let tip = SHOULDER + Quat::from_rotation_y(yaw) * arm - Vec3::Y * STEM;
            assert!((tip - p).length() < 1e-12);
            assert!((shoulder + elbow + wrist).abs() < 1e-12);
        }
    }
}
