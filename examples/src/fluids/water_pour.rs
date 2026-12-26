use crate::harness::prelude::*;
use crate::harness::water::{self, Fluid, Look, point};
use molla_solvers::sph_scene::{BOUNDARY_INSET, SphRigidBody};
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "water_pour",
    about: "A driven jug pours 8.5 litres of water into a bowl, both cut open, simulated on the GPU.",
    look_for: "the stream starts as a thin sheet, thickens and thins again, the bowl swirls and settles flat, and its level reads the volume that left the jug: not a drop is lost.",
    view: View::Orbit {
        start: camera([-0.1, 0.46, 0.0], 1.22, 0.22, 0.16),
        rate: -0.024,
    },
    seconds: 11.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const S: f32 = 0.0085;
const JUG_RADIUS: f64 = 0.105;
const JUG_HEIGHT: f64 = 0.32;
const JUG_FILL: f64 = 0.27;
/// Lip the jug turns about.
const LIP: Vec3 = Vec3::new(-0.09, 0.58, 0.0);
const BOWL_RADIUS: f64 = 0.17;
const BOWL_HEIGHT: f64 = 0.2;
const BOWL: Vec3 = Vec3::new(0.03, 0.03, 0.0);
/// Start and end of the tipping (s) and the final tilt (rad).
const TIP: (f64, f64, f64) = (0.0, 7.0, 1.92);
const BATCHES: usize = 6;
const SUBSTEPS: u32 = 5;
/// The bowl's level is averaged from this time on (s).
const SETTLED: f64 = 10.0;
const MIN: [f32; 3] = [-0.52, 0.0, -0.22];
const MAX: [f32; 3] = [0.26, 1.0, 0.22];
const LOOK: Look = Look {
    spacing: S as f64,
    min: Vec3::new(MIN[0] as f64, MIN[1] as f64, MIN[2] as f64),
    max: Vec3::new(MAX[0] as f64, MAX[1] as f64, MAX[2] as f64),
    foam: [1.3, 3.2],
};

struct Pour {
    fluid: Fluid,
    time: f64,
    levels: Vec<f64>,
    /// Pour rate over the last frame (l/s).
    rate: f64,
}

/// Jug pose at `t`; its frame has the floor's centre at the origin and Y up the axis.
fn jug(t: f64) -> Transform {
    let s = ((t - TIP.0) / (TIP.1 - TIP.0)).clamp(0.0, 1.0);
    let tilt = TIP.2 * (0.45 * s + 0.55 * s * s * (3.0 - 2.0 * s));
    let turn = Quat::from_rotation_z(-tilt);
    Transform::new(LIP - turn * Vec3::new(JUG_RADIUS, JUG_HEIGHT, 0.0), turn)
}

/// Open can of inner `radius` and `height` with its floor at the origin, as fluid samples.
fn can(radius: f64, height: f64) -> Vec<Vec3> {
    let s = f64::from(S);
    let gap = BOUNDARY_INSET * s;
    let mut out = Vec::new();
    let mut ring = |r: f64, y: f64, phase: f64| {
        let n = (TAU * r / s).ceil().max(1.0) as usize;
        out.extend((0..n).map(|i| {
            let a = phase + TAU * i as f64 / n as f64;
            Vec3::new(r * a.cos(), y, r * a.sin())
        }));
    };
    let rows = ((height + gap) / s).ceil() as usize;
    for j in 0..=rows {
        let y = -gap + (height + gap) * j as f64 / rows as f64;
        ring(radius + gap, y, 0.5 * j as f64);
    }
    let rings = (radius / s).ceil() as usize;
    for j in 0..=rings {
        ring((radius + gap) * j as f64 / rings as f64 * 0.98, -gap, 0.0);
    }
    out
}

fn build() -> Result<Box<dyn Scene>> {
    let start = jug(0.0);
    let half = 0.45 * f64::from(S);
    let still = water::lattice(MIN, MAX, S, |p| {
        let q = start.inverse_transform_point(p);
        q.x.hypot(q.z) < JUG_RADIUS - half && q.y > half && q.y < JUG_FILL
    });
    let bowl: Vec<Vec3> = can(BOWL_RADIUS, BOWL_HEIGHT)
        .into_iter()
        .map(|p| p + BOWL)
        .collect();
    let mut body = SphRigidBody::new(can(JUG_RADIUS, JUG_HEIGHT));
    body.pose = start;
    body.com = start.position;
    let fluid = Fluid::new(S, MIN, MAX, still, &water::narrow(&bowl), vec![body])?;
    Ok(Box::new(Pour {
        fluid,
        time: 0.0,
        levels: Vec::new(),
        rate: 0.0,
    }))
}

impl Pour {
    fn litres(&self, count: usize) -> f64 {
        count as f64 * self.fluid.mass
    }

    /// Particles in the bowl, in the jug, and in neither.
    fn count(&self) -> [usize; 3] {
        let pose = jug(self.time);
        let slack = f64::from(S);
        let mut n = [0; 3];
        for p in &self.fluid.water.positions {
            let p = point(*p);
            let (b, j) = (p - BOWL, pose.inverse_transform_point(p));
            let within = |q: Vec3, r: f64, h: f64| {
                q.x.hypot(q.z) < r + slack && q.y > -slack && q.y < h + slack
            };
            let i = if within(b, BOWL_RADIUS, BOWL_HEIGHT) {
                0
            } else if within(j, JUG_RADIUS, JUG_HEIGHT) {
                1
            } else {
                2
            };
            n[i] += 1;
        }
        n
    }

    /// Height of the water in the bowl over its floor.
    fn level(&self) -> f64 {
        let r = 0.6 * BOWL_RADIUS;
        let water = &self.fluid.water;
        water.level(
            [BOWL.x - r, BOWL.x + r],
            [BOWL.z - r, BOWL.z + r],
            f64::from(S),
        ) - BOWL.y
    }
}

/// Draw the far half of a can and its rims; `far` turns the open side to the viewer.
fn draw_can(canvas: &mut Canvas, pose: Transform, radius: f64, height: f64, color: Color32) {
    let gap = 0.004;
    let (rows, columns) = (6, 36);
    let at = |a: f64, r: f64, y: f64| pose.transform_point(Vec3::new(r * a.cos(), y, r * a.sin()));
    let mut points = Vec::new();
    for j in 0..=rows {
        for i in 0..=columns {
            let a = PI + PI * i as f64 / columns as f64;
            points.push(at(a, radius + gap, height * j as f64 / rows as f64));
        }
    }
    let mut faces = Vec::new();
    for j in 0..rows {
        for i in 0..columns {
            let k = j * (columns + 1) + i;
            faces.push([k, k + 1, k + columns + 2]);
            faces.push([k, k + columns + 2, k + columns + 1]);
        }
    }
    canvas.surface(&points, &faces, color);
    let base = pose.transform_point(-Vec3::Y * 0.012);
    canvas.cylinder(
        base,
        pose.transform_point(-Vec3::Y * 0.004),
        radius + gap,
        color,
    );
    let rim = palette::mix(color, Color32::WHITE, 0.6);
    let ring: Vec<Vec3> = (0..=72)
        .map(|i| at(TAU * f64::from(i) / 72.0, radius + gap, height))
        .collect();
    canvas.polyline(&ring, 0.0035, rim);
    for a in [0.0, PI] {
        canvas.polyline(
            &[at(a, radius + gap, 0.0), at(a, radius + gap, height)],
            0.0035,
            rim,
        );
    }
}

impl Scene for Pour {
    fn step(&mut self, dt: f64) -> Result<()> {
        let before = self.count()[1];
        let part = dt / BATCHES as f64;
        for _ in 0..BATCHES {
            let (pose, next) = (jug(self.time), jug(self.time + part));
            let turn = (next.rotation * pose.rotation.inverse()).to_scaled_axis();
            let body = self.fluid.sim.body_mut(0);
            body.pose = pose;
            body.com = pose.position;
            body.linear_velocity = (next.position - pose.position) / part;
            body.angular_velocity = turn / part;
            let h = (part / f64::from(SUBSTEPS)) as f32;
            self.fluid.sim.step_fsi(&self.fluid.engine, h, SUBSTEPS)?;
            self.time += part;
        }
        self.fluid.read()?;
        self.rate = self.litres(before.saturating_sub(self.count()[1])) / dt;
        if self.time >= SETTLED {
            self.levels.push(self.level());
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::TABLE_TOP);
        let glass = palette::mix(palette::STEEL, palette::SKY, 0.35);
        let pose = jug(self.time);
        draw_can(canvas, pose, JUG_RADIUS, JUG_HEIGHT, glass);
        draw_can(
            canvas,
            Transform::from_translation(BOWL),
            BOWL_RADIUS,
            BOWL_HEIGHT,
            glass,
        );
        canvas.cylinder(
            Vec3::new(BOWL.x, 0.0, 0.0),
            Vec3::new(BOWL.x, 0.018, 0.0),
            BOWL_RADIUS + 0.03,
            palette::VIOLET,
        );
        let grip = |x: f64, y: f64| pose.transform_point(Vec3::new(x, y, 0.0));
        let r = JUG_RADIUS + 0.004;
        canvas.polyline(
            &[
                grip(-r, 0.26),
                grip(-r - 0.05, 0.25),
                grip(-r - 0.06, 0.2),
                grip(-r - 0.055, 0.12),
                grip(-r, 0.09),
            ],
            0.009,
            palette::AMBER,
        );
        let water = &self.fluid.water;
        water::draw_water(canvas, &LOOK, &water.positions, &water.velocities);
        let [bowl, left, _] = self.count();
        canvas.text(format!("in the jug   {:5.2} l", self.litres(left)));
        canvas.text(format!("in the bowl  {:5.2} l", self.litres(bowl)));
        canvas.text(format!("pouring      {:5.2} l/s", self.rate));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.fluid.water.finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let [bowl, left, lost] = self.count();
        let total = self.fluid.water.positions.len();
        let expected = 1e-3 * self.litres(bowl) / (PI * BOWL_RADIUS * BOWL_RADIUS);
        let level = self.levels.iter().sum::<f64>() / self.levels.len() as f64;
        vec![
            Check::at_most(
                "bowl level off poured volume over area",
                1e3 * (level - expected).abs(),
                0.5e3 * f64::from(S),
                "mm",
            ),
            Check::at_least(
                "poured into the bowl",
                100.0 * bowl as f64 / total as f64,
                98.0,
                "%",
            ),
            Check::at_most("left in the jug", 1e3 * self.litres(left), 150.0, "ml"),
            Check::at_most("spilled", 1e3 * self.litres(lost), 20.0, "ml"),
            self.fluid.check(),
        ]
    }
}
