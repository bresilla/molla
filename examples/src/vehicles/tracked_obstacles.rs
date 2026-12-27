use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::harness::tracked::{self, Tracked, TrackedSpec};
use molla_solvers::tracked::TrackedInput;
use molla_vehicle::Gear;
use std::f64::consts::FRAC_PI_2;

pub const SPEC: Spec = Spec {
    name: "tracked_obstacles",
    about: "A 5 t tracked carrier crosses logs, a ditch, a 14 degree side slope and a ramp.",
    look_for: "it pitches over each log and drops level again, bridges the ditch without dipping, holds its line along the side slope and then climbs the ramp, where at steady speed the sprocket torque equals the one its weight asks for.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 8.8, 0.62, 0.27)),
    seconds: 20.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Simulated seconds per second of video.
const PACE: f64 = 1.85;
const SUBSTEPS: usize = 9;
const START: f64 = -8.0;
const LOGS: [f64; 3] = [-4.4, -2.9, -1.4];
const LOG_RADIUS: f64 = 0.17;
const LOG_CENTRE: f64 = 0.04;
/// Narrower than the reach of the front road wheel past the centre of mass.
const DITCH: [f64; 2] = [1.6, 2.2];
const DITCH_DEPTH: f64 = 0.9;
const HALF_WIDTH: f64 = 1.9;
const TILT: f64 = 14.0 * std::f64::consts::PI / 180.0;
const SLOPE: [f64; 4] = [4.6, 7.6, 12.6, 15.6];
const RAMP: [f64; 2] = [17.8, 23.8];
const GRADE: f64 = 13.0 * std::f64::consts::PI / 180.0;
const TOP: f64 = 6.0;
const BODY: Color32 = palette::TEAL;
const DITCH_PAINT: Color32 = palette::VIOLET;
const SLOPE_PAINT: Color32 = palette::CORAL;
const RAMP_PAINT: Color32 = palette::SKY;
/// Run of a drawn bank per metre of height.
const BANK: f64 = 2.0;

struct Crossing {
    world: RigidWorld,
    carrier: Tracked,
    solids: Vec<Vec<Vec3>>,
    time: f64,
    spin: [f64; 2],
    log_pitch: f64,
    ditch_pitch: f64,
    slope_roll: Vec<f64>,
    slope_drift: f64,
    ramp_torque: (f64, usize),
}

/// Solids of the course as convex corner clouds: the banks, the side slope and the ramp.
fn solids() -> Vec<Vec<Vec3>> {
    let w = HALF_WIDTH;
    let bank = |x0: f64, x1: f64, wide: f64| -> Vec<Vec3> {
        let mut points = Vec::new();
        for x in [x0, x1] {
            for z in [-wide, wide] {
                points.extend([Vec3::new(x, -1.2, z), Vec3::new(x, 0.0, z)]);
            }
        }
        points
    };
    let rise = 2.0 * w * TILT.tan();
    let low = |x: f64| [Vec3::new(x, -0.3, -w), Vec3::new(x, -0.3, w)];
    let level = |x: f64| [Vec3::new(x, 0.0, -w), Vec3::new(x, 0.0, w)];
    let banked = |x: f64| [Vec3::new(x, rise, -w), Vec3::new(x, 0.0, w)];
    let [a, b, c, d] = SLOPE;
    let wedge = |ends: [[Vec3; 2]; 4]| ends.into_iter().flatten().collect::<Vec<_>>();
    let top = (RAMP[1] - RAMP[0]) * GRADE.tan();
    let lifted = |x: f64| [Vec3::new(x, top, -w), Vec3::new(x, top, w)];
    vec![
        bank(-60.0, DITCH[0], 30.0),
        bank(DITCH[1], 90.0, 30.0),
        wedge([low(a), level(a), low(b), banked(b)]),
        wedge([low(b), banked(b), low(c), banked(c)]),
        wedge([low(c), banked(c), low(d), level(d)]),
        wedge([low(RAMP[0]), level(RAMP[0]), low(RAMP[1]), lifted(RAMP[1])]),
        wedge([
            low(RAMP[1]),
            lifted(RAMP[1]),
            low(RAMP[1] + TOP),
            lifted(RAMP[1] + TOP),
        ]),
    ]
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let solids = solids();
    for points in &solids {
        let body = rigid::fixed(&mut world, Transform::IDENTITY)?;
        let hull = ColliderGeometry::ConvexHull(points.clone());
        rigid::collider(&mut world, body, hull, 1.0, 0.0)?;
    }
    for x in LOGS {
        let pose = Transform::new(
            Vec3::new(x, LOG_CENTRE, 0.0),
            Quat::from_rotation_x(FRAC_PI_2),
        );
        let log = rigid::fixed(&mut world, pose)?;
        let shape = ColliderGeometry::Capsule {
            half_height: HALF_WIDTH,
            radius: LOG_RADIUS,
        };
        rigid::collider(&mut world, log, shape, 1.0, 0.0)?;
    }
    let mut carrier = tracked::build(
        &mut world,
        TrackedSpec::default(),
        Vec3::X * START,
        Gear::Forward(2),
    )?;
    for _ in 0..60 {
        carrier
            .vehicle
            .step(&mut world, TrackedInput::default(), 1.0 / 120.0)?;
    }
    Ok(Box::new(Crossing {
        world,
        carrier,
        solids,
        time: 0.0,
        spin: [0.0; 2],
        log_pitch: 0.0,
        ditch_pitch: 0.0,
        slope_roll: Vec::new(),
        slope_drift: 0.0,
        ramp_torque: (0.0, 0),
    }))
}

impl Crossing {
    fn angles(&self) -> (f64, f64) {
        let pose = self.carrier.pose(&self.world);
        let forward = pose.rotation * Vec3::X;
        let side = pose.rotation * Vec3::Z;
        (forward.y.asin(), side.y.asin())
    }

    /// Whether both ends of the road-wheel rows lie between `from` and `to`.
    fn within(&self, from: f64, to: f64) -> bool {
        let x = self.carrier.pose(&self.world).position.x;
        let reach = 0.5 * self.carrier.spec.length;
        x - reach > from && x + reach < to
    }

    /// Whether the whole carrier is on the ramp, climbing at a steady speed.
    fn climbing(&self) -> bool {
        self.within(RAMP[0] + 0.4, RAMP[1] - 0.1)
    }

    /// Sprocket torque that balances the weight on the ramp.
    fn grade_torque(&self) -> f64 {
        self.carrier.spec.weight() * GRADE.sin() * self.carrier.spec.pitch_radius
    }

    fn control(&self) -> TrackedInput {
        let pose = self.carrier.pose(&self.world);
        let heading = pose.rotation * Vec3::X;
        let yaw = (-heading.z).atan2(heading.x);
        let left = -pose.position.z;
        let end = RAMP[1] + 0.5 * TOP;
        TrackedInput {
            throttle: if pose.position.x < end { 0.55 } else { 0.0 },
            turn: (-6.0 * yaw - 2.5 * left).clamp(-1.2, 1.2),
        }
    }

    fn draw_course(&self, canvas: &mut Canvas, at: Vec3) {
        let far = 70.0;
        for [x0, x1] in [[at.x - far, DITCH[0]], [DITCH[1], at.x + far]] {
            outdoor::patch(
                canvas,
                Vec3::new(x0, 0.0, -far),
                Vec3::new(x1, 0.0, far),
                outdoor::TILE,
            );
        }
        let [x0, x1] = DITCH;
        outdoor::patch(
            canvas,
            Vec3::new(x0, -DITCH_DEPTH, -far),
            Vec3::new(x1, -DITCH_DEPTH, far),
            DITCH_PAINT,
        );
        outdoor::tiled(canvas, |canvas| {
            for (x, out) in [(x0, -1.0), (x1, 1.0)] {
                canvas.quad(
                    [
                        Vec3::new(x, 0.0, -far),
                        Vec3::new(x, 0.0, far),
                        Vec3::new(x, -DITCH_DEPTH, far),
                        Vec3::new(x, -DITCH_DEPTH, -far),
                    ],
                    Vec3::new(x + out, -0.4, 0.0),
                    DITCH_PAINT,
                );
            }
        });
        for x in LOGS {
            let half = Vec3::Z * HALF_WIDTH;
            let centre = Vec3::new(x, LOG_CENTRE, 0.0);
            let bark = Color32::from_rgb(120, 86, 58);
            canvas.cylinder(centre - half, centre + half, LOG_RADIUS, bark);
            canvas.cylinder(
                centre - half * 1.006,
                centre + half * 1.006,
                0.8 * LOG_RADIUS,
                outdoor::STRAW,
            );
        }
        for points in &self.solids[2..5] {
            draw_top(canvas, points, SLOPE_PAINT);
        }
        for points in &self.solids[5..] {
            draw_top(canvas, points, RAMP_PAINT);
        }
        draw_banks(canvas);
    }

    fn draw_carrier(&self, canvas: &mut Canvas) {
        let pose = self.carrier.pose(&self.world);
        let spec = &self.carrier.spec;
        let hull = [
            [-1.55, 0.05],
            [-1.3, -0.35],
            [1.25, -0.35],
            [1.7, 0.02],
            [1.55, 0.3],
            [-1.55, 0.36],
        ];
        outdoor::prism(canvas, pose, &hull, 0.68, BODY);
        let cab = [
            [0.35, 0.32],
            [1.45, 0.3],
            [1.32, 0.72],
            [0.95, 1.2],
            [0.35, 1.2],
        ];
        outdoor::prism(
            canvas,
            pose,
            &cab,
            0.66,
            palette::mix(BODY, palette::IVORY, 0.25),
        );
        let screen = [[1.39, 0.66], [1.42, 0.68], [1.06, 1.13], [1.02, 1.12]];
        outdoor::prism(canvas, pose, &screen, 0.56, outdoor::GLASS);
        let door = [[0.5, 0.66], [1.22, 0.66], [0.92, 1.1], [0.5, 1.1]];
        outdoor::prism(canvas, pose, &door, 0.672, outdoor::GLASS);
        for (at, half) in [
            (Vec3::new(-0.65, 0.4, 0.0), Vec3::new(0.9, 0.05, 1.0)),
            (Vec3::new(-0.65, 0.6, 0.97), Vec3::new(0.9, 0.16, 0.03)),
            (Vec3::new(-0.65, 0.6, -0.97), Vec3::new(0.9, 0.16, 0.03)),
            (Vec3::new(-1.52, 0.6, 0.0), Vec3::new(0.03, 0.16, 1.0)),
        ] {
            outdoor::block(
                canvas,
                pose,
                at,
                half,
                palette::mix(BODY, palette::GRAPHITE, 0.35),
            );
        }
        for (x, z) in [(-1.05, 0.45), (-1.05, -0.45), (-0.3, 0.45), (-0.3, -0.45)] {
            outdoor::block(
                canvas,
                pose,
                Vec3::new(x, 0.68, z),
                Vec3::new(0.32, 0.23, 0.38),
                outdoor::STRAW,
            );
        }
        let sprocket = -0.5 * spec.length - 0.3;
        let belt = [
            ([sprocket, 0.0], spec.pitch_radius),
            ([0.5 * spec.length + 0.3, -0.22], 0.26),
            ([-1.0, -spec.roller_drop], spec.roller_radius - 0.03),
            ([1.0, -spec.roller_drop], spec.roller_radius - 0.03),
        ];
        for (k, side) in [-1.0, 1.0].into_iter().enumerate() {
            let z = side * 0.5 * spec.tread;
            outdoor::belt(
                canvas,
                pose,
                &belt,
                z,
                0.42,
                self.spin[k] * spec.pitch_radius,
            );
            for x in spec.roller_offsets() {
                let at = pose.transform_point(Vec3::new(x, -spec.roller_drop, z));
                let axle = pose.rotation * Vec3::Z * 0.17;
                canvas.cylinder(
                    at - axle,
                    at + axle,
                    0.82 * spec.roller_radius,
                    palette::STEEL,
                );
                canvas.cylinder(at - axle * 1.1, at + axle * 1.1, 0.05, palette::GRAPHITE);
            }
            for ((x, y), r, angle) in [
                ((sprocket, 0.0), 0.9 * spec.pitch_radius, self.spin[k]),
                ((1.5, -0.22), 0.22, self.spin[k] * 1.4),
            ] {
                let turned = pose.compose(&Transform::new(
                    Vec3::new(x, y, z),
                    Quat::from_rotation_z(-angle),
                ));
                outdoor::wheel(canvas, turned, r, 0.3, palette::STEEL);
            }
        }
    }
}

/// Driving surface of an eight-corner solid built from two end sections.
fn draw_top(canvas: &mut Canvas, points: &[Vec3], colour: Color32) {
    let [_, _, ua, va, _, _, ub, vb] = std::array::from_fn(|i| points[i]);
    if ua.y + vb.y >= va.y + ub.y {
        outdoor::slab(canvas, [ua, va, vb], colour);
        outdoor::slab(canvas, [ua, vb, ub], colour);
    } else {
        outdoor::slab(canvas, [ua, va, ub], colour);
        outdoor::slab(canvas, [va, vb, ub], colour);
    }
}

/// Banks from the raised edges of the side slope and the ramp down to the floor, drawn in
/// place of their side walls; nothing drives on them.
fn draw_banks(canvas: &mut Canvas) {
    let w = HALF_WIDTH;
    let rise = 2.0 * w * TILT.tan();
    let [a, b, c, d] = SLOPE;
    let slope_edge = [(a, 0.0), (b, rise), (c, rise), (d, 0.0)].map(|(x, y)| Vec3::new(x, y, -w));
    skirt(canvas, &slope_edge, -Vec3::Z, SLOPE_PAINT);
    let top = (RAMP[1] - RAMP[0]) * GRADE.tan();
    let end = RAMP[1] + TOP;
    for side in [-1.0, 1.0] {
        let z = side * w;
        let edge = [(RAMP[0], 0.0), (RAMP[1], top), (end, top)].map(|(x, y)| Vec3::new(x, y, z));
        skirt(canvas, &edge, Vec3::Z * side, RAMP_PAINT);
        let corner = [
            Vec3::new(end, top, z),
            Vec3::new(end, 0.0, z + side * BANK * top),
            Vec3::new(end + BANK * top, 0.0, z),
        ];
        outdoor::slab(canvas, corner, RAMP_PAINT);
    }
    let far = [Vec3::new(end, top, -w), Vec3::new(end, top, w)];
    skirt(canvas, &far, Vec3::X, RAMP_PAINT);
}

/// Bank falling `BANK` metres along `out` per metre of height, from the edge through `edge`.
fn skirt(canvas: &mut Canvas, edge: &[Vec3], out: Vec3, colour: Color32) {
    let foot = |p: Vec3| p.with_y(0.0) + out * (BANK * p.y);
    for pair in edge.windows(2) {
        let [p, q] = [pair[0], pair[1]];
        outdoor::slab(canvas, [p, q, foot(q)], colour);
        outdoor::slab(canvas, [p, foot(q), foot(p)], colour);
    }
}

impl Scene for Crossing {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = PACE * dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            let input = self.control();
            self.carrier.vehicle.step(&mut self.world, input, h)?;
            self.time += h;
            for (angle, r) in self.spin.iter_mut().zip(self.carrier.vehicle.readout()) {
                *angle += r.spin * h;
            }
            if self.climbing() {
                let torque: f64 = self
                    .carrier
                    .vehicle
                    .readout()
                    .iter()
                    .map(|r| r.torque)
                    .sum();
                self.ramp_torque.0 += torque;
                self.ramp_torque.1 += 1;
            }
        }
        let (pitch, roll) = self.angles();
        let at = self.carrier.pose(&self.world).position;
        if at.x < LOGS[2] + 1.0 {
            self.log_pitch = self.log_pitch.max(pitch.abs());
        }
        if at.x > DITCH[0] - 1.1 && at.x < DITCH[1] + 1.1 {
            self.ditch_pitch = self.ditch_pitch.max(pitch.abs());
        }
        if self.within(SLOPE[1], SLOPE[2]) {
            self.slope_roll.push(roll);
            self.slope_drift = self.slope_drift.max(at.z.abs());
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        canvas.relief = true;
        let at = self.carrier.pose(&self.world).position;
        self.draw_course(canvas, at);
        canvas.hero(|canvas| self.draw_carrier(canvas));
        let (pitch, roll) = self.angles();
        let speed = self.carrier.planar(&self.world)[0];
        let torque: f64 = self
            .carrier
            .vehicle
            .readout()
            .iter()
            .map(|r| r.torque)
            .sum();
        canvas.text(format!("speed            {speed:6.2} m/s"));
        canvas.text(format!(
            "pitch {:6.1} deg   roll {:6.1} deg",
            pitch.to_degrees(),
            -roll.to_degrees()
        ));
        let driven = format!("sprocket torque  {torque:6.0} N m");
        let needed = format!("{driven}, ramp needs {:5.0}", self.grade_torque());
        canvas.reserve([&*needed]);
        canvas.text(if self.climbing() { needed } else { driven });
        canvas.focus = Some(Vec3::new(at.x + 0.4, 0.4 + 0.6 * at.y, 0.0));
        let View::Fixed(view) = SPEC.view else { return };
        canvas.camera = Some(crate::render::draw::Camera {
            yaw: view.yaw - 0.02 * self.time,
            ..view
        });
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
        let n = self.slope_roll.len().max(1) as f64;
        let roll = self.slope_roll.iter().sum::<f64>() / n;
        let torque = self.ramp_torque.0 / self.ramp_torque.1.max(1) as f64;
        let end = self.carrier.pose(&self.world).position.x;
        vec![
            Check::at_least(
                "pitch over the logs",
                self.log_pitch.to_degrees(),
                5.0,
                "deg",
            ),
            Check::at_most(
                "pitch over the ditch",
                self.ditch_pitch.to_degrees(),
                1.0,
                "deg",
            ),
            Check::at_most(
                "roll off the side slope angle",
                (roll.abs() - TILT).abs().to_degrees(),
                0.3,
                "deg",
            ),
            Check::at_most("drift across the side slope", self.slope_drift, 0.3, "m"),
            Check::at_most(
                "ramp torque off W sin(grade) r",
                100.0 * (torque / self.grade_torque() - 1.0).abs(),
                5.0,
                "%",
            ),
            Check::at_least("reached the top of the ramp", end - RAMP[1], 1.5, "m"),
        ]
    }
}
