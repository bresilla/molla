use super::kit;
use super::legged::{Command, LegPlan, Plan, Walker};
use crate::harness::outdoor;
use crate::harness::prelude::*;
use molla_sim::Heightfield;

pub const SPEC: Spec = Spec {
    name: "hexapod_terrain",
    about: "A 9 kg six-legged robot crosses rough ground in a tripod gait with eighteen torque-controlled joints.",
    look_for: "three feet always carry the robot while the other three reach ahead; the trunk stays \
               level over humps, and the centre of mass never leaves the glowing support polygon.",
    view: View::Fixed(camera([-1.7, 0.13, 0.0], 1.45, 0.55, 0.32)),
    seconds: 15.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Width of a group of four by four ground tiles (m).
const GROUP: f64 = 0.4;
const DT: f64 = 1.0 / 480.0;
const START: f64 = -1.75;
const SPEED: f64 = 0.27;
const STAND: f64 = 0.4;
const RAMP: f64 = 0.8;
const MU: f64 = 0.9;
const FOOT: f64 = 0.014;
const PERIOD: f64 = 0.80;
const LIMIT: [f64; 3] = [12.0, 14.0, 12.0];
const HEIGHT: f64 = 0.15;
/// Rough patch: ends along the path, half width and sample spacing (m).
const PATCH: (f64, f64) = (-1.25, 1.75);
const HALF_WIDTH: f64 = 0.7;
const CELL: f64 = 0.05;
/// Pieces of one drawn edge of the support outline.
const DRAPE: usize = 24;
/// Cells along each side of one collider tile.
const TILE: usize = 7;

/// Rough ground: three crossed waves that fade to the flat floor at the rim of the patch.
fn height(x: f64, z: f64) -> f64 {
    let rim = |d: f64| kit::blend(d / 0.35).0;
    let fade = rim(x - PATCH.0) * rim(PATCH.1 - x) * rim(HALF_WIDTH - z.abs());
    let waves = 0.020 * (7.1 * x + 1.3).sin() * (5.3 * z - 0.4).cos()
        + 0.014 * (11.3 * x - 7.9 * z).sin()
        + 0.010 * (4.1 * x + 13.7 * z + 2.0).sin()
        + 0.045;
    fade * waves
}

fn samples() -> (usize, usize) {
    (
        ((PATCH.1 - PATCH.0) / CELL).round() as usize + 1,
        (2.0 * HALF_WIDTH / CELL).round() as usize + 1,
    )
}

/// Samples `from_x..from_x + nx` by `from_z..from_z + nz` of the rough ground.
fn tile(from_x: usize, from_z: usize, nx: usize, nz: usize) -> Heightfield {
    let origin = Vec3::new(
        PATCH.0 + from_x as f64 * CELL,
        0.0,
        -HALF_WIDTH + from_z as f64 * CELL,
    );
    Heightfield {
        nx: nx as u32,
        nz: nz as u32,
        cell_size: CELL,
        cell_size_z: CELL,
        origin,
        heights: (0..nz)
            .flat_map(|j| (0..nx).map(move |i| (i, j)))
            .map(|(i, j)| height(origin.x + i as f64 * CELL, origin.z + j as f64 * CELL))
            .collect(),
    }
}

/// Surface point of the sampled ground: the triangle under `p`, or the floor off the patch.
fn foothold(p: Vec3) -> Vec3 {
    let (nx, nz) = samples();
    let u = (p.x - PATCH.0) / CELL;
    let v = (p.z + HALF_WIDTH) / CELL;
    if u < 0.0 || v < 0.0 || u >= (nx - 1) as f64 || v >= (nz - 1) as f64 {
        return p.with_y(0.0);
    }
    let (i, j) = (u.floor(), v.floor());
    let at = |di: f64, dj: f64| height(PATCH.0 + (i + di) * CELL, -HALF_WIDTH + (j + dj) * CELL);
    let (s, t) = (u - i, v - j);
    let low = at(0.0, 0.0) * (1.0 - s) + at(1.0, 0.0) * s;
    let high = at(0.0, 1.0) * (1.0 - s) + at(1.0, 1.0) * s;
    p.with_y(low * (1.0 - t) + high * t)
}

fn plan() -> Plan {
    let leg = |x: f64, side: f64, lean: f64, phase: f64| {
        let out = Vec3::new(lean.sin(), 0.0, side * lean.cos());
        let hinge = Vec3::Y.cross(out);
        let mount = Vec3::new(x, 0.0, side * (0.075 - 0.10 * x.abs()));
        let hip = mount + out * 0.050;
        let knee = hip + out * 0.085 + Vec3::Y * 0.075;
        LegPlan {
            points: [
                mount,
                hip,
                knee,
                knee + out * 0.060 - Vec3::Y * (0.075 + HEIGHT),
            ],
            axes: [Vec3::Y, hinge, hinge],
            masses: [0.18, 0.22, 0.10],
            phase,
        }
    };
    Plan {
        trunk_mass: 6.0,
        trunk_half: Vec3::new(0.17, 0.035, 0.07),
        legs: vec![
            leg(0.15, 1.0, 0.75, 0.0),
            leg(0.0, 1.0, 0.0, 0.5),
            leg(-0.15, 1.0, -0.75, 0.0),
            leg(0.15, -1.0, 0.75, 0.5),
            leg(0.0, -1.0, 0.0, 0.0),
            leg(-0.15, -1.0, -0.75, 0.5),
        ],
        foot_radius: FOOT,
        torque_limit: LIMIT,
        armature: 0.002,
        friction: MU,
        period: PERIOD,
        duty: 0.58,
        lift: 0.055,
        reach: 0.04,
        inertia: Vec3::new(0.055, 0.12, 0.085),
    }
}

struct Crossing {
    robot: Walker,
    field: Heightfield,
    path: Vec<(f64, f64)>,
    start: Option<(f64, f64, f64, f64)>,
    support: f64,
    speed: f64,
    tilt: f64,
    margin: f64,
    now: f64,
    fewest: usize,
    ground: [f64; 2],
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 2;
    rigid::ground(&mut world, MU)?;
    let (nx, nz) = samples();
    let field = tile(0, 0, nx, nz);
    let patch = rigid::fixed(&mut world, Transform::IDENTITY)?;
    for i in (0..nx - 1).step_by(TILE) {
        for j in (0..nz - 1).step_by(TILE) {
            let part = tile(i, j, (TILE + 1).min(nx - i), (TILE + 1).min(nz - j));
            rigid::collider(
                &mut world,
                patch,
                ColliderGeometry::Heightfield(part),
                MU,
                0.0,
            )?;
        }
    }
    let robot = Walker::new(
        world,
        plan(),
        Vec3::new(START, HEIGHT + FOOT, 0.0),
        foothold,
    )?;
    Ok(Box::new(Crossing {
        robot,
        field,
        path: Vec::new(),
        start: None,
        support: f64::NAN,
        speed: f64::NAN,
        tilt: 0.0,
        margin: f64::INFINITY,
        now: 0.0,
        fewest: usize::MAX,
        ground: [f64::INFINITY, f64::NEG_INFINITY],
    }))
}

/// Points of the loaded feet in order around their centre.
fn polygon(robot: &Walker) -> Vec<Vec3> {
    let mut points: Vec<Vec3> = robot
        .legs
        .iter()
        .filter(|l| l.force.y > 1.0)
        .map(|l| l.contact)
        .collect();
    let centre = points.iter().copied().sum::<Vec3>() / points.len().max(1) as f64;
    let angle = |p: &Vec3| (p.z - centre.z).atan2(p.x - centre.x);
    points.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
    points
}

/// Horizontal distance of `at` inside the convex `outline`; negative outside.
fn inside(outline: &[Vec3], at: Vec3) -> f64 {
    if outline.len() < 3 {
        return f64::NEG_INFINITY;
    }
    (0..outline.len())
        .map(|i| {
            let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
            let edge = (b - a).with_y(0.0);
            let to = (at - a).with_y(0.0);
            (edge.x * to.z - edge.z * to.x) / edge.length().max(1e-9)
        })
        .fold(f64::INFINITY, f64::min)
}

impl Crossing {
    fn command(&self) -> Command {
        let t = self.robot.time;
        Command {
            velocity: Vec3::X * SPEED * kit::blend((t - STAND) / RAMP).0,
            yaw: 0.0,
            stepping: t >= STAND,
        }
    }
}

impl Scene for Crossing {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            let command = self.command();
            self.robot.step(command, DT)?;
            let (com, velocity) = self.robot.centre()?;
            let t = self.robot.time;
            self.path.push((t, com.x));
            let up = self.robot.trunk_pose().rotation * Vec3::Y;
            self.tilt = self.tilt.max(up.angle_between(Vec3::Y));
            if t < 0.2 {
                continue;
            }
            let outline = polygon(&self.robot);
            self.now = inside(&outline, com);
            self.margin = self.margin.min(self.now);
            self.fewest = self.fewest.min(outline.len());
            for foot in &outline {
                self.ground[0] = self.ground[0].min(foot.y);
                self.ground[1] = self.ground[1].max(foot.y);
            }
            if t > STAND + RAMP + 0.4 {
                let (t0, x0, felt0, v0) =
                    *self
                        .start
                        .get_or_insert((t, com.x, self.robot.support_impulse, velocity.y));
                if t - t0 > PERIOD {
                    let mass = self.robot.mass;
                    let gained = mass * (velocity.y - v0);
                    let weight = mass * 9.81 * (t - t0);
                    self.support = (self.robot.support_impulse - felt0 - gained) / weight;
                    self.speed = (com.x - x0) / (t - t0);
                }
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(GROUP);
        draw_ground(canvas, &self.field);
        let trunk = self.robot.trunk_pose();
        draw_trunk(canvas, trunk);
        for i in 0..self.robot.legs.len() {
            draw_leg(canvas, &self.robot, i);
        }
        let outline = polygon(&self.robot);
        for i in 0..outline.len() {
            let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
            let point = |k: usize| foothold(a.lerp(b, k as f64 / DRAPE as f64)) + Vec3::Y * 0.004;
            let first = canvas.triangles.len();
            for k in 0..DRAPE {
                canvas.cylinder(point(k), point(k + 1), 0.0028, palette::LIME);
            }
            for t in &mut canvas.triangles[first..] {
                t.material = kit::GLOW;
            }
        }
        for leg in &self.robot.legs {
            if leg.force.y > 1.0 {
                kit::arrow(canvas, leg.contact, leg.force, 0.0028, 0.003, palette::SKY);
            }
        }
        canvas.focus = Some(Vec3::new(
            self.robot.trunk_pose().position.x + 0.04,
            0.13,
            0.0,
        ));
        canvas.text(format!(
            "speed           {:5.3} m/s   commanded {:5.3} m/s",
            self.speed.max(0.0),
            self.command().velocity.x
        ));
        canvas.text(format!(
            "feet on ground  {:5}       stability margin {:4.0} mm",
            outline.len(),
            self.now * 1e3
        ));
        canvas.text(format!(
            "trunk tilt      {:5.1} deg   ground felt {:3.0} mm high to low",
            (trunk.rotation * Vec3::Y)
                .angle_between(Vec3::Y)
                .to_degrees(),
            1e3 * (self.ground[1] - self.ground[0]).max(0.0)
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.robot.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.robot.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.robot.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let slip = self.robot.slips.iter().copied().fold(0.0, f64::max);
        vec![
            Check::at_least("fewest feet on the ground", self.fewest as f64, 3.0, ""),
            Check::at_least(
                "static stability margin of the support polygon",
                self.margin * 1e3,
                5.0,
                "mm",
            ),
            Check::at_most(
                "speed error over the rough ground",
                100.0 * (self.speed / SPEED - 1.0).abs(),
                4.0,
                "%",
            ),
            Check::at_most(
                "ground impulse against weight and momentum",
                100.0 * (self.support - 1.0).abs(),
                1.0,
                "%",
            ),
            Check::at_least(
                "ground relief under the feet",
                1e3 * (self.ground[1] - self.ground[0]),
                50.0,
                "mm",
            ),
            Check::at_most("worst trunk tilt", self.tilt.to_degrees(), 5.0, "deg"),
            Check::at_most("worst foot slip in one stance", slip * 1e3, 10.0, "mm"),
            Check::at_most(
                "peak demanded torque / motor limit",
                self.robot.demand,
                1.0,
                "",
            ),
        ]
    }
}

fn draw_ground(canvas: &mut Canvas, field: &Heightfield) {
    let (nx, nz) = (field.nx as usize, field.nz as usize);
    let at = |i: usize, j: usize| {
        field.origin
            + Vec3::new(
                i as f64 * field.cell_size,
                field.heights[j * nx + i] + 0.0005,
                j as f64 * field.cell_size_z,
            )
    };
    let below = Vec3::Y * -100.0;
    for j in 0..nz - 1 {
        for i in 0..nx - 1 {
            let corners = [at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1)];
            for t in [[0, 2, 1], [1, 2, 3]] {
                let p = t.map(|k| corners[k]);
                outdoor::tiled(canvas, |canvas| {
                    canvas.quad([p[0], p[1], p[2], p[2]], p[0] + below, outdoor::TILE);
                });
            }
        }
    }
}

fn draw_trunk(canvas: &mut Canvas, pose: Transform) {
    let deck = [
        kit::ring_at(-0.190, 0.000, 0.0, 0.014, 0.030),
        kit::ring_at(-0.180, 0.002, 0.0, 0.022, 0.044),
        kit::ring_at(-0.120, 0.006, 0.0, 0.030, 0.062),
        kit::ring_at(0.000, 0.008, 0.0, 0.034, 0.074),
        kit::ring_at(0.120, 0.006, 0.0, 0.030, 0.062),
        kit::ring_at(0.180, 0.002, 0.0, 0.022, 0.044),
        kit::ring_at(0.200, 0.000, 0.0, 0.012, 0.030),
    ];
    kit::loft(canvas, pose, &deck, 3.2, kit::PAINT, palette::AMBER);
    let keel = [
        kit::ring_at(-0.150, -0.022, 0.0, 0.012, 0.040),
        kit::ring_at(-0.140, -0.024, 0.0, 0.018, 0.052),
        kit::ring_at(0.140, -0.024, 0.0, 0.018, 0.052),
        kit::ring_at(0.150, -0.022, 0.0, 0.012, 0.040),
    ];
    kit::loft(canvas, pose, &keel, 5.0, kit::PAINT, kit::CARBON);
    let pack = Transform::new(
        pose.transform_point(Vec3::new(-0.045, 0.047, 0.0)),
        pose.rotation,
    );
    kit::rounded_box(
        canvas,
        pack,
        Vec3::new(0.060, 0.014, 0.036),
        0.006,
        kit::PAINT,
        kit::CARBON,
    );
    let up = pose.rotation * Vec3::Y;
    let dome = pose.transform_point(Vec3::new(0.085, 0.040, 0.0));
    kit::hub(canvas, dome, up, 0.010, 0.030, kit::PAINT, kit::CARBON);
    kit::hub(
        canvas,
        dome + up * 0.014,
        up,
        0.010,
        0.024,
        kit::METAL,
        kit::ALLOY,
    );
    for side in [-1.0, 1.0] {
        let eye = pose.transform_point(Vec3::new(0.196, 0.004, 0.014 * side));
        kit::lamp(canvas, eye, 0.006, palette::SKY);
    }
}

fn draw_leg(canvas: &mut Canvas, robot: &Walker, i: usize) {
    let leg = &robot.legs[i];
    let [mount, hip, knee, foot] = robot.points(i);
    let pose = |k: usize| {
        robot
            .world
            .scene
            .body_pose(leg.bodies[k])
            .unwrap_or(Transform::IDENTITY)
    };
    let up = pose(0).rotation * Vec3::Y;
    let side = pose(1).rotation * leg.plan.axes[1];
    kit::hub(canvas, mount, up, 0.030, 0.026, kit::PAINT, kit::CARBON);
    kit::link(
        canvas,
        mount,
        hip,
        side,
        (0.018, 0.018),
        (0.020, 0.022),
        kit::PAINT,
        kit::CARBON,
    );
    kit::hub(canvas, hip, side, 0.027, 0.021, kit::METAL, kit::ALLOY);
    kit::link(
        canvas,
        hip,
        knee,
        side,
        (0.021, 0.014),
        (0.017, 0.013),
        kit::PAINT,
        palette::TEAL,
    );
    kit::hub(canvas, knee, side, 0.021, 0.017, kit::PAINT, kit::CARBON);
    kit::hub(canvas, knee, side, 0.024, 0.008, kit::METAL, kit::ALLOY);
    let tip = foot + (knee - foot).normalize() * 0.010;
    kit::link(
        canvas,
        knee,
        tip,
        side,
        (0.016, 0.011),
        (0.0065, 0.0065),
        kit::PAINT,
        palette::AMBER,
    );
    canvas.ball(foot, FOOT, kit::RUBBER);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn margin_is_the_distance_to_the_nearest_edge() {
        let square = [
            Vec3::new(-1.0, 0.3, -1.0),
            Vec3::new(1.0, 0.0, -1.0),
            Vec3::new(1.0, 0.1, 1.0),
            Vec3::new(-1.0, 0.0, 1.0),
        ];
        assert!((inside(&square, Vec3::new(0.75, 5.0, 0.2)) - 0.25).abs() < 1e-12);
        assert!((inside(&square, Vec3::new(1.5, 0.0, 0.0)) + 0.5).abs() < 1e-12);
    }

    #[test]
    fn foothold_meets_the_samples_and_the_floor() {
        let at = Vec3::new(PATCH.0 + 20.0 * CELL, 9.0, -HALF_WIDTH + 9.0 * CELL);
        assert!((foothold(at).y - height(at.x, at.z)).abs() < 1e-9);
        assert_eq!(foothold(Vec3::new(PATCH.0 - 0.1, 1.0, 0.0)).y, 0.0);
    }
}
