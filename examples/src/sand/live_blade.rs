use std::time::Instant;

use super::field_blade::{Through, draw_columns, raked};
use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, Sand};
use crate::harness::sheet::{Area, Axes, Sheet};
use molla_granular::ground::{Disturber, Worked, WorkedConfig};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial};
use molla_sim::runtime::{BodyDesc, ColliderDesc};
use molla_sim::{BodyParams, MassProperties};
use molla_solvers::soil::{Reshape, SoilFootprint, SoilForces};
use molla_terrain::soil::BekkerSoil;
use molla_terrain::{Field, Slope};

pub const SPEC: Spec = Spec {
    name: "live_blade",
    about: "A wheel and a blade work a field with grains only around the blade.",
    look_for: "only the soil at the blade is made of grains; the rest is soil columns, and the grains turn back into columns once they lie still. The panel shows how long the computer takes for each second: everything counts except the drawing.",
    view: View::Orbit {
        start: camera([START + 0.5 * AHEAD, TOP, 0.0], 4.2, 3.95, 0.55),
        rate: 0.0,
    },
    seconds: 4.2,
    limits: Limits {
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const CELL: f32 = 0.04;
const SPACING: f32 = 0.08 / 3.0;
const WIDE: f64 = 0.08;
const COLUMNS: [usize; 2] = [81, 36];
/// Height of the soil's surface and of the floor of the grains (m).
const TOP: f64 = 0.4;
const FLOOR: f64 = 0.2;
const DEPTH: f64 = 0.1;
/// Five cells thick: grains go through thinner ones.
const BLADE: Vec3 = Vec3::new(0.1, 0.17, 0.2);
const TURN: f64 = 0.4;
/// Place of the blade across the lane: it takes one half of the rut.
const ASIDE: f64 = 0.14;
const START: f64 = 0.62;
/// Way from the blade to the axle of the wheel before it (m).
const AHEAD: f64 = 1.3;
const SPEED: f64 = 1.0;
/// Time over which the load comes on and the blade goes down (s).
const DOWN: f64 = 0.5;
const RADIUS: f64 = 0.36;
const HALF: f64 = 0.12;
const MASS: f64 = 300.0;
const LOAD: f64 = 3200.0;
const LIVE: Color32 = Color32::from_rgb(226, 74, 58);

struct LiveBlade {
    world: RigidWorld,
    wheel: BodyHandle,
    /// Owns the field that the wheel and the grains share.
    soil: SoilForces,
    sand: Sand,
    worked: Worked,
    total: u64,
    /// Most units that columns and grains together were off at any step.
    off: u64,
    push: f64,
    through: Through,
    time: f64,
    /// Simulated time and the wall time of every step without drawing, s.
    spent: Vec<(f64, f64)>,
}

fn length(axis: usize) -> f64 {
    COLUMNS[axis] as f64 * WIDE
}

fn turned() -> Quat {
    Quat::from_rotation_y(-TURN)
}

fn blade(t: f64) -> Collider {
    let down = (t / DOWN).min(1.0);
    let fall = if t < DOWN { (DEPTH + 0.03) / DOWN } else { 0.0 };
    let high = TOP + BLADE.y + 0.03 - (DEPTH + 0.03) * down;
    let float = |v: Vec3| v.to_array().map(|x| x as f32);
    let shape = ColliderShape::Box {
        half_extents: float(BLADE),
    };
    Collider::new(shape, float(Vec3::new(START + SPEED * t, high, ASIDE)))
        .with_rotation(turned().to_array().map(|x| x as f32))
        .with_velocity(float(Vec3::new(SPEED, -fall, 0.0)), [0.0; 3])
        .with_friction(0.4)
}

fn tools(t: f64) -> Result<[Disturber; 1]> {
    let blade = blade(t);
    let (min, max) = blade.bounds(&[]).ok_or("a blade without an end")?;
    Ok([Disturber {
        min: min.to_array(),
        max: max.to_array(),
        velocity: blade.linear_velocity,
        load: 0.0,
        load_rate: 0.0,
    }])
}

fn wheel(world: &mut RigidWorld, soil: &mut SoilForces) -> Result<BodyHandle> {
    let inertia = Mat3::from_diagonal(Vec3::splat(0.5 * MASS * RADIUS * RADIUS));
    let place = Vec3::new(START + AHEAD, TOP + RADIUS + 0.01, 0.0);
    let body = world.scene.insert_body(BodyDesc {
        params: BodyParams::new().with_pose(Transform::from_translation(place)),
        additional_mass: Some(MassProperties {
            mass: MASS,
            local_com: Vec3::ZERO,
            inertia,
        }),
        ..Default::default()
    })?;
    let mut desc = ColliderDesc::new(ColliderGeometry::Cylinder {
        half_height: HALF,
        radius: RADIUS,
    });
    desc.parent = Some(body);
    desc.pose = Transform::new(
        Vec3::ZERO,
        Quat::from_rotation_x(std::f64::consts::FRAC_PI_2),
    );
    desc.memberships = 0;
    desc.filter = 0;
    let collider = world.scene.insert_collider(desc)?;
    soil.insert(
        &world.scene,
        SoilFootprint {
            collider,
            width: Some(2.0 * HALF),
            belt: None,
        },
    )?;
    Ok(body)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.scene.set_gravity(Vec3::ZERO)?;
    let field = raked(COLUMNS, TOP, WIDE)?;
    let material = GranularMaterial::dry_sand();
    let mut config = WorkedConfig::new(CELL, SPACING, FLOOR);
    config.block = 3;
    config.margin = 0.12;
    config.reach = 0.4;
    config.walls = [true; 2];
    config.seed = 11;
    let worked = Worked::new(&field, config, &material)?;
    let total = worked.total(&field);
    let mut soil = SoilForces::on(BekkerSoil::dry_sand(), field)?;
    soil.set_reshape(Reshape {
        pushed: 0.5,
        slope: Some(Slope {
            angle: 0.55,
            wall: 0.0,
        }),
        passes: Some(5.6),
    })?;
    soil.set_slip_interval(1.0 / 30.0)?;
    let wheel = wheel(&mut world, &mut soil)?;
    let half = 0.5 * length(1) as f32;
    let mut cfg = GranularConfig::new([0.0, 0.0, -half], [length(0) as f32, 0.8, half])
        .with_grain_spacing(SPACING);
    cfg.cell_size = CELL;
    cfg.max_particles = 1 << 18;
    cfg.redo_steps = false;
    cfg.block_capacity = 2048;
    cfg.max_substep = 4e-3;
    Ok(Box::new(LiveBlade {
        world,
        wheel,
        soil,
        sand: Sand::new(cfg, material)?,
        worked,
        total,
        off: 0,
        push: 0.0,
        through: Through::default(),
        time: 0.0,
        spent: Vec::new(),
    }))
}

impl LiveBlade {
    fn field(&self) -> &Field {
        self.soil.field()
    }

    fn book(&mut self) {
        let now = self.worked.total(self.soil.field());
        self.off = self.off.max(now.abs_diff(self.total));
    }

    /// Rolls the wheel on without slip under its load.
    fn roll(&mut self, dt: f64) -> Result<()> {
        let index = self
            .world
            .scene
            .body_index(self.wheel)
            .ok_or("the wheel is gone")?
            .index();
        let soil = &mut self.soil;
        let mut time = self.time;
        for _ in 0..4 {
            self.world.step_with_forces(
                0.25 * dt,
                |_, _| false,
                |scene, state, h, f| {
                    soil.apply(scene, state, h, f)?;
                    time += h;
                    let v = state.body_qd.host()?[index];
                    let hold = |goal: f64, is: f64| (goal - is) * MASS / h;
                    f[index].linear.x = hold(SPEED, v.linear.x);
                    f[index].linear.y -= LOAD * (time / DOWN).min(1.0);
                    f[index].linear.z = hold(0.0, v.linear.z);
                    let spin = Vec3::new(0.0, 0.0, -SPEED / RADIUS);
                    f[index].angular = (spin - v.angular) * (0.5 * MASS * RADIUS * RADIUS / h);
                    Ok(())
                },
            )?;
        }
        Ok(())
    }

    /// Wall time for each simulated second over the last `back` seconds.
    fn factor(&self, back: f64) -> f64 {
        let last = self.spent.iter().filter(|s| s.0 > self.time - back);
        let (n, sum) = last.fold((0, 0.0), |(n, sum), s| (n + 1, sum + s.1));
        sum / f64::from(n.max(1))
    }

    fn panel(&self) -> Panel {
        let mut sheet = Sheet::default().with_letters(24.0);
        let area = Area(110, 130, 760, 560);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (0.0, 1.2),
            x_ticks: &[0.0, 1.0, 2.0, 3.0, 4.0],
            y_ticks: &[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
        };
        let map = sheet.axes(area, &axes);
        sheet.text(110, 40, "Computing one second takes, s", palette::GRAPHITE);
        sheet.text(440, 735, "simulated time, s", palette::GRAPHITE);
        let real = [(0.0, 1.0), (SPEC.seconds, 1.0)];
        sheet.curve(area, &map, real.into_iter(), 3.0, palette::GRAPHITE);
        let points = self.spent.windows(15).step_by(3).map(|w| {
            let mean = w.iter().map(|s| s.1).sum::<f64>() / w.len() as f64;
            (w[w.len() / 2].0, mean)
        });
        sheet.curve(area, &map, points, 4.0, palette::CORAL);
        sheet.text(130, 790, "real time", palette::GRAPHITE);
        sheet.text(130, 832, "wheel, blade, field and grains", palette::CORAL);
        sheet.text(
            130,
            890,
            &format!("1 s takes {:.2} s", self.factor(1.0)),
            palette::GRAPHITE,
        );
        sheet.into_panel("Time it takes")
    }
}

impl Scene for LiveBlade {
    fn step(&mut self, dt: f64) -> Result<()> {
        let start = Instant::now();
        self.roll(dt)?;
        self.book();
        let near = tools(self.time)?;
        self.worked
            .wake(self.soil.field_mut(), &mut self.sand.world, &near)?;
        self.book();
        self.sand.world.set_colliders(&[blade(self.time)])?;
        self.sand.world.step(dt as f32)?;
        self.push = -f64::from(self.sand.world.read_wrenches()?[0].force[0]);
        self.time += dt;
        let near = tools(self.time)?;
        self.worked.rest(
            self.soil.field_mut(),
            &mut self.sand.world,
            &near,
            dt as f32,
        )?;
        self.book();
        self.spent
            .push((self.time, start.elapsed().as_secs_f64() / dt));
        self.sand.read_after(dt)?;
        let cell = f64::from(CELL);
        self.through
            .look(&blade(self.time), BLADE, cell, &self.sand.grains);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let at = blade(self.time).position.map(f64::from);
        let at = Vec3::from_array(at);
        let Ok(wheel) = self.world.scene.body_pose(self.wheel) else {
            return;
        };
        canvas.focus = Some(Vec3::new(at.x + 0.45, TOP, 0.0));
        canvas.side = Some(0.38);
        canvas.cuboid(Transform::new(at, turned()), BLADE, palette::SKY);
        let axle = Vec3::Z * HALF;
        let hub = wheel.position;
        canvas.cylinder(hub - axle, hub + axle, RADIUS, palette::GRAPHITE);
        canvas.cylinder(
            hub - axle * 1.03,
            hub + axle * 1.03,
            0.6 * RADIUS,
            palette::CORAL,
        );
        for n in 0..5 {
            let turn = Quat::from_rotation_z(f64::from(n) * std::f64::consts::TAU / 5.0);
            let spoke = wheel.rotation * turn * Vec3::X * (0.56 * RADIUS);
            let side = axle * -1.06;
            canvas.cylinder(
                hub + side,
                hub + spoke + side,
                0.05 * RADIUS,
                palette::IVORY,
            );
        }
        // One beam carries both.
        let high = TOP + 0.8;
        let far = HALF + 0.1;
        let beam = |a: Vec3, b: Vec3, canvas: &mut Canvas| {
            let half = Vec3::splat(0.03).max(0.5 * (b - a).abs() + Vec3::splat(0.03));
            canvas.cuboid(
                Transform::from_translation(0.5 * (a + b)),
                half,
                palette::AMBER,
            );
        };
        let over = Vec3::new(at.x, high, far);
        beam(over, Vec3::new(hub.x, high, far), canvas);
        beam(Vec3::new(hub.x, high, far), hub.with_z(far), canvas);
        beam(hub.with_z(far), hub, canvas);
        beam(over, over.with_z(at.z), canvas);
        beam(over.with_z(at.z), at + Vec3::Y * 0.1, canvas);
        let wall = palette::mix(palette::STEEL, palette::IVORY, 0.4);
        let half = 0.5 * length(1);
        for side in [-1.0, 1.0] {
            canvas.cuboid(
                Transform::from_translation(Vec3::new(
                    0.5 * length(0),
                    0.5 * TOP,
                    side * (half + 0.05),
                )),
                Vec3::new(0.5 * length(0) + 0.1, 0.5 * TOP + 0.01, 0.05),
                wall,
            );
            let x = 0.5 * length(0) + side * (0.5 * length(0) + 0.05);
            canvas.cuboid(
                Transform::from_translation(Vec3::new(x, 0.5 * TOP, 0.0)),
                Vec3::new(0.05, 0.5 * TOP + 0.01, half),
                wall,
            );
        }
        draw_columns(canvas, self.field(), &self.worked, 0.0);
        let view = GrainView {
            colors: &[LIVE],
            hidden: &[[0, 0], [0, 1], [1, 0], [2, 0], [2, 1]],
            ..Default::default()
        };
        self.sand.draw_as(&self.sand.grains, canvas, view);
        canvas.panel_with(|| self.panel());
        canvas.text(format!("moving grains  {:6}", self.sand.grains.len()));
        canvas.text(format!("soil lost      {:6} units", self.off));
        canvas.text(format!("push on blade  {:6.0} N", self.push.round() + 0.0));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sand.finite(),
            energy: None,
            clearance: self.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let counts = self.worked.counts();
        vec![
            Check::at_most("soil off at any step", self.off as f64, 0.0, "units"),
            Check::at_least("blocks that became grains", counts.woken as f64, 40.0, ""),
            Check::at_least(
                "blocks that became columns again",
                counts.packed as f64,
                20.0,
                "",
            ),
            Check::at_most("blocks beyond the box", counts.outside as f64, 0.0, ""),
            Check::at_most(
                "grains through the blade",
                self.through.count as f64,
                0.0,
                "",
            ),
            Check::at_most("wall time of one second", self.factor(3.0), 1.0, "s"),
        ]
    }
}
