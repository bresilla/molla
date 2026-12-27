use crate::harness::car::{self, Machine, MachineSpec};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, FULL, Sheet};
use crate::harness::tone;
use crate::render::draw::Camera;
use molla_sensors::noise::Channel;
use molla_sensors::{
    CpuRaycaster, GeoReference, Geodetic, Gps, Mount, Noise, PhysicsFrame, RayFilter, RayQuery,
    RigidRays, Sensor, SensorId, SensorKind, SensorRig, SensorRng, Timing, WorldFrame,
};
use molla_sim::runtime::ColliderDesc;
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::{BrushTire, TireModel};
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "crop_row_way",
    about: "GPS, compass and wheels together; under the trees the GPS is gone.",
    look_for: "the dark line is the way that the robot really drives, the teal one is where it thinks it is, and the pink points are the GPS alone: a simple receiver without correction signal, like the one in a phone, not the RTK receiver of a tractor that knows its place to 2 cm; its points jump about and stop under the trees, where the crowns hide the satellites; the robot steers by the teal estimate between the rows; the panel also shows the brown way counted from the wheels alone, which starts well and bends away, because one tyre is 1.1 mm smaller than the robot believes.",
    view: View::Fixed(camera([ENDS.0, 1.5, LANE], VIEW.0, VIEW.1.0, VIEW.2)),
    seconds: 26.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const DT: f64 = 1.0 / 240.0;
/// Distance (m), yaw in the first and in the second lane, and pitch of the camera.
const VIEW: (f64, (f64, f64), f64) = (15.0, (0.7, 2.85), 0.3);
/// Distance between the crop rows, and of the two driven lanes from the middle (m).
const ROW: f64 = 1.6;
const LANE: f64 = 2.0 * ROW;
/// Ends of the driven rows along x (m).
const ENDS: (f64, f64) = (0.0, 26.0);
const PLANT: (f64, f64) = (0.12, 0.7);
const LOOKAHEAD: f64 = 1.6;
const DRAG: f64 = 350.0;
/// The centre of the body ahead of the rear axle, and the antenna above that axle (m).
const AHEAD: f64 = 0.6;
const ANTENNA: Vec3 = Vec3::new(-AHEAD, 0.75, 0.0);
/// Radius of the right rear tyre as the robot believes it, over the one it has.
const BELIEVED: f64 = 1.003;
/// Magnetic field in the Netherlands: strength (uT), dip and east declination (rad).
const FIELD: (f64, f64, f64) = (49.0, 1.17, 0.04);
const MAGNET_NOISE: f64 = 0.6;
const GYRO_NOISE: f64 = 2.0e-3;
const GYRO_BIAS: f64 = 8.0e-3;
/// Range error of one satellite from fix to fix, and its slow part (m).
const RANGE_NOISE: f64 = 0.45;
const RANGE_BIAS: f64 = 0.12;
/// Azimuth from north and elevation of the satellites (deg).
const SATELLITES: [(f64, f64); 10] = [
    (15.0, 24.0),
    (62.0, 48.0),
    (98.0, 22.0),
    (128.0, 63.0),
    (165.0, 35.0),
    (196.0, 74.0),
    (228.0, 41.0),
    (262.0, 26.0),
    (291.0, 57.0),
    (334.0, 33.0),
];
const FRAME: WorldFrame = WorldFrame::Y_UP_NEG_Z_NORTH;
/// Trunk positions and the height and radius of the crowns (m).
const TREES: [(f64, f64); 6] = [
    (7.5, 4.8),
    (10.5, 1.6),
    (13.0, 4.8),
    (15.5, 1.6),
    (18.0, 4.8),
    (20.5, 1.6),
];
const CROWN: (f64, f64) = (4.3, 2.1);
/// Height of the bare trunk (m).
const STEM: f64 = 2.6;

/// Position of the middle of the rear axle in the plane, heading about the vertical axis and gyro bias, with covariance.
struct Filter {
    x: [f64; 4],
    p: [[f64; 4]; 4],
}

impl Filter {
    fn new(position: Vec3, heading: f64) -> Self {
        let mut p = [[0.0; 4]; 4];
        for (i, spread) in [0.3, 0.3, 0.05, 0.02].into_iter().enumerate() {
            p[i][i] = spread * spread;
        }
        Self {
            x: [position.x, position.z, heading, 0.0],
            p,
        }
    }

    /// Move by `speed` ahead and `turn` as read from the gyro over `h`.
    fn advance(&mut self, speed: f64, turn: f64, h: f64) {
        let (s, c) = self.x[2].sin_cos();
        let d = speed * h;
        self.x[0] += d * c;
        self.x[1] -= d * s;
        self.x[2] += (turn - self.x[3]) * h;
        let mut f = [[0.0; 4]; 4];
        for (i, row) in f.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        f[0][2] = -d * s;
        f[1][2] = -d * c;
        f[2][3] = -h;
        let half = product(&f, &self.p);
        self.p = product(&half, &transposed(&f));
        let slip = 0.05_f64.powi(2) * d.abs();
        self.p[0][0] += slip;
        self.p[1][1] += slip;
        self.p[2][2] += GYRO_NOISE * GYRO_NOISE * h;
        self.p[3][3] += 1.0e-8 * h;
    }

    /// Correct with one reading of state `i` that is off by `error` and has variance `r`.
    fn correct(&mut self, i: usize, error: f64, r: f64) {
        let gain: [f64; 4] = std::array::from_fn(|k| self.p[k][i] / (self.p[i][i] + r));
        let row = self.p[i];
        for k in 0..4 {
            self.x[k] += gain[k] * error;
            for j in 0..4 {
                self.p[k][j] -= gain[k] * row[j];
            }
        }
    }

    fn position(&self) -> Vec3 {
        Vec3::new(self.x[0], 0.0, self.x[1])
    }
}

fn product(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..4).map(|k| a[i][k] * b[k][j]).sum()))
}

fn transposed(a: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

/// One moment of the graphs: distances from the true place (m) and satellites in view.
struct Moment {
    time: f64,
    wheels: f64,
    all: f64,
    satellites: usize,
}

struct Way {
    world: RigidWorld,
    caster: CpuRaycaster,
    robot: Machine,
    rig: SensorRig,
    gyro: SensorId,
    magnet: SensorId,
    gps: Gps,
    ranges: [Channel; SATELLITES.len()],
    fixes: Vec<(f64, Vec3, f64)>,
    filter: Filter,
    /// Place and heading counted from the wheels alone.
    wheels: (Vec3, f64),
    time: f64,
    steps: u64,
    satellites: usize,
    truth: Vec<Vec3>,
    counted: Vec<Vec3>,
    estimate: Vec<Vec3>,
    history: Vec<Moment>,
    off_row: f64,
    blind: f64,
}

fn tyre(radius: f64, load: f64) -> Arc<dyn TireModel> {
    Arc::new(BrushTire::from_slip_stiffness(
        radius,
        load,
        0.12 * radius,
        9.0,
        7.0,
        0.7,
    ))
}

fn spec() -> MachineSpec {
    MachineSpec {
        chassis_mass: 480.0,
        body_half: Vec3::new(0.85, 0.22, 0.32),
        cabin: false,
        wheel_mass: 18.0,
        wheel_inertia: 1.3,
        radius: 0.38,
        front_radius: None,
        width: 0.18,
        wheelbase: 1.3,
        com_ahead: AHEAD,
        com_height: 0.62,
        track: 1.0,
        tyre,
        brake_torque: 400.0,
    }
}

/// Length along the planned way: out in one lane, a half circle, and back in the other.
fn along(p: Vec3) -> f64 {
    let run = ENDS.1 - ENDS.0;
    if p.x > ENDS.1 {
        let turned = (p.x - ENDS.1).atan2(p.z).clamp(0.0, PI);
        return run + LANE * turned;
    }
    match p.z > 0.0 {
        true => p.x - ENDS.0,
        false => run + PI * LANE + ENDS.1 - p.x,
    }
}

fn planned(s: f64) -> Vec3 {
    let run = ENDS.1 - ENDS.0;
    let turn = PI * LANE;
    if s < run {
        return Vec3::new(ENDS.0 + s, 0.0, LANE);
    }
    if s < run + turn {
        let a = (s - run) / LANE;
        return Vec3::new(ENDS.1 + LANE * a.sin(), 0.0, LANE * a.cos());
    }
    Vec3::new(ENDS.1 - (s - run - turn), 0.0, -LANE)
}

fn satellite(i: usize) -> Vec3 {
    let (azimuth, elevation) = SATELLITES[i];
    let (sa, ca) = azimuth.to_radians().sin_cos();
    let (se, ce) = elevation.to_radians().sin_cos();
    let [east, north, up] = FRAME.enu();
    east * (sa * ce) + north * (ca * ce) + up * se
}

/// Angle about the vertical axis from +X to the level part of `v`.
fn bearing(v: Vec3) -> f64 {
    (-v.z).atan2(v.x)
}

fn magnetic_field() -> Vec3 {
    let (strength, dip, declination) = FIELD;
    let [east, north, up] = FRAME.enu();
    let level = east * declination.sin() + north * declination.cos();
    (level * dip.cos() - up * dip.sin()) * strength
}

fn wrapped(angle: f64) -> f64 {
    (angle + PI).rem_euclid(TAU) - PI
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    car::wheel_ground(&mut world, Vec3::new(80.0, 0.0, 80.0), 1.0, None)?;
    let mut robot = car::build(&mut world, spec(), Vec3::new(ENDS.0, 0.0, LANE))?;
    for (x, z) in TREES {
        for (shape, y) in [
            (
                ColliderGeometry::Cylinder {
                    half_height: 0.5 * STEM,
                    radius: 0.12,
                },
                0.5 * STEM,
            ),
            (ColliderGeometry::Ball { radius: CROWN.1 }, CROWN.0),
        ] {
            let mut desc = ColliderDesc::new(shape);
            desc.pose = Transform::from_translation(Vec3::new(x, y, z));
            world.scene.insert_collider(desc)?;
        }
    }
    robot.settle(&mut world, 0.5)?;
    let model = world.scene.model();
    let body = world.scene.body_index(robot.chassis).ok_or("robot body")?;
    let mut rig = SensorRig::new(model, 41)?;
    rig.magnetic_field = magnetic_field();
    let mount = Mount::at(body, Vec3::ZERO);
    let gyro = Sensor::from(SensorKind::Gyro(mount)).with_noise(Noise {
        density: GYRO_NOISE,
        bias: vec![GYRO_BIAS],
        ..Noise::default()
    });
    let magnet =
        Sensor::from(SensorKind::Magnetometer(mount)).with_noise(Noise::white(MAGNET_NOISE));
    let (gyro, magnet) = (rig.add(model, gyro)?, rig.add(model, magnet)?);
    let mut slow = SensorRng::new(5);
    let mut ranges = Vec::new();
    for i in 0..SATELLITES.len() {
        ranges.push(Channel::new(
            1,
            Noise {
                std: RANGE_NOISE,
                bias: vec![RANGE_BIAS * slow.normal()],
                bias_walk: 0.02,
                ..Noise::default()
            },
            Timing::every(0.2),
            None,
            SensorRng::stream(90, i as u64),
        )?);
    }
    let start = robot
        .pose(&world)
        .transform_point(Vec3::NEG_X * AHEAD)
        .with_y(0.0);
    let mut way = Way {
        world,
        caster: CpuRaycaster::default(),
        robot,
        rig,
        gyro,
        magnet,
        gps: Gps::new(
            FRAME,
            GeoReference {
                origin: Geodetic {
                    latitude_deg: 51.98,
                    longitude_deg: 5.66,
                    altitude_m: 10.0,
                },
            },
        ),
        ranges: ranges.try_into().map_err(|_| "satellite count")?,
        fixes: Vec::new(),
        filter: Filter::new(start, 0.0),
        wheels: (start, 0.0),
        time: 0.0,
        steps: 0,
        satellites: 0,
        truth: vec![start],
        counted: vec![start],
        estimate: vec![start],
        history: Vec::new(),
        off_row: 0.0,
        blind: 0.0,
    };
    way.remember();
    Ok(Box::new(way))
}

impl Way {
    /// Camera on the outer side of the lane, away from the trees: it swings around in the turn.
    fn view(&self) -> Camera {
        let (run, turn) = (ENDS.1 - ENDS.0, PI * LANE);
        let u = ((along(self.place()) - run + 8.0) / (turn + 18.0)).clamp(0.0, 1.0);
        let yaw = VIEW.1.0 + (VIEW.1.1 - VIEW.1.0) * u * u * (3.0 - 2.0 * u);
        camera([0.0; 3], VIEW.0, yaw, VIEW.2)
    }

    /// Middle of the rear axle on the ground: the point that every estimate stands for.
    fn place(&self) -> Vec3 {
        let pose = self.robot.pose(&self.world);
        pose.transform_point(Vec3::NEG_X * AHEAD).with_y(0.0)
    }

    /// Steering and wheel torque from the estimate alone.
    fn control(&self) -> (VehicleInput, f64) {
        let heading = self.filter.x[2];
        let rear = self.filter.position();
        let s = along(rear);
        let to = planned(s + LOOKAHEAD) - rear;
        let off = wrapped(bearing(to) - heading);
        let steer = (2.0 * self.robot.spec.wheelbase * off.sin() / to.length().max(0.5)).atan();
        let run = ENDS.1 - ENDS.0;
        let turning = (run - 3.0..run + PI * LANE).contains(&s);
        let wish: f64 = if turning { 2.0 } else { 3.2 };
        let stop = run + PI * LANE + run - s;
        let wish = wish.min((1.2 * stop.max(0.0)).sqrt());
        let torque = (420.0 * (wish - self.wheel_speed().0)).clamp(-160.0, 220.0);
        (
            VehicleInput {
                steer,
                ..Default::default()
            },
            torque,
        )
    }

    /// Speed and turn rate counted from the two rear wheels.
    fn wheel_speed(&self) -> (f64, f64) {
        let r = self.robot.vehicle.readout();
        let (left, right) = (r[2].spin, BELIEVED * r[3].spin);
        let radius = self.robot.spec.radius;
        (
            0.5 * (left + right) * radius,
            (right - left) * radius / self.robot.spec.track,
        )
    }

    /// One physics step with motors in the rear hubs and the pull of the hoe behind.
    fn drive(&mut self) -> Result<()> {
        let (input, torque) = self.control();
        self.robot.vehicle.apply(&mut self.world, input, DT)?;
        let index = |world: &RigidWorld, body| -> Result<usize> {
            Ok(world.scene.body_index(body).ok_or("body index")?.index())
        };
        let hubs = [2, 3].map(|i| self.robot.vehicle.wheels[i].body);
        let hubs = [index(&self.world, hubs[0])?, index(&self.world, hubs[1])?];
        let chassis = index(&self.world, self.robot.chassis)?;
        let pull = DRAG * (self.wheel_speed().0 / 0.5).clamp(-1.0, 1.0);
        self.world.step_with_forces(
            DT,
            |_, _| false,
            |_, state, _, wrenches| {
                let poses = state.body_q.host()?;
                for hub in hubs {
                    let axle = poses[hub].rotation * -Vec3::Z;
                    wrenches[hub].angular += axle * torque;
                    wrenches[chassis].angular -= axle * torque;
                }
                wrenches[chassis].linear -= poses[chassis].rotation * Vec3::X * pull;
                Ok(())
            },
        )?;
        self.time += DT;
        self.steps += 1;
        Ok(())
    }

    /// Read every sensor and bring the estimates up to date.
    fn navigate(&mut self) -> Result<()> {
        let scene = &self.world.scene;
        self.rig
            .evaluate(PhysicsFrame::new(scene.model(), scene.state(), self.time))?;
        let (speed, turn) = self.wheel_speed();
        let (at, heading) = &mut self.wheels;
        *at += Vec3::new(heading.cos(), 0.0, -heading.sin()) * (speed * DT);
        *heading += turn * DT;
        self.filter
            .advance(speed, self.rig.read_vec3(self.gyro).y, DT);
        if self.steps.is_multiple_of(24) {
            let north = self.rig.read_vec3(self.magnet);
            let seen = bearing(magnetic_field()) - bearing(north);
            let level = FIELD.0 * FIELD.1.cos();
            self.filter.correct(
                2,
                wrapped(seen - self.filter.x[2]),
                (MAGNET_NOISE / level).powi(2),
            );
        }
        if self.steps.is_multiple_of(48) {
            self.fix()?;
        }
        Ok(())
    }

    /// One GPS fix from the satellites that no crown hides, if they are enough.
    fn fix(&mut self) -> Result<()> {
        let pose = self.robot.pose(&self.world);
        let antenna = pose.transform_point(ANTENNA);
        let sky: Vec<Vec3> = (0..SATELLITES.len()).map(satellite).collect();
        let mut rays = RigidRays {
            scene: &self.world.scene,
            caster: &mut self.caster,
        };
        let hits = rays.cast_filtered(&vec![antenna; sky.len()], &sky, 60.0, RayFilter::ALL)?;
        let reading = self.gps.sample(antenna, self.time);
        let (mut normal, mut right) = ([[0.0; 4]; 4], [0.0; 4]);
        self.satellites = 0;
        for (i, hit) in hits.iter().enumerate() {
            self.ranges[i].advance(self.time, &[0.0]);
            if hit.t.is_finite() {
                continue;
            }
            self.satellites += 1;
            let error = self.ranges[i].output()[0];
            let row = [-sky[i].x, -sky[i].y, -sky[i].z, 1.0];
            for a in 0..4 {
                right[a] += row[a] * error;
                for b in 0..4 {
                    normal[a][b] += row[a] * row[b];
                }
            }
        }
        if self.satellites < 4 {
            return Ok(());
        }
        let Some(inverse) = inverted(normal) else {
            return Ok(());
        };
        let off: [f64; 4] = std::array::from_fn(|i| (0..4).map(|k| inverse[i][k] * right[k]).sum());
        let variance = RANGE_NOISE * RANGE_NOISE + RANGE_BIAS * RANGE_BIAS;
        let [east, north, _] = FRAME.enu();
        let measured =
            east * reading.enu.x + north * reading.enu.y + Vec3::new(off[0], 0.0, off[2]);
        let spread = (variance * (inverse[0][0] + inverse[2][2])).sqrt();
        if spread > 4.0 {
            return Ok(());
        }
        self.fixes
            .push((self.time, measured, measured.distance(self.place())));
        self.filter
            .correct(0, measured.x - self.filter.x[0], variance * inverse[0][0]);
        self.filter
            .correct(1, measured.z - self.filter.x[1], variance * inverse[2][2]);
        Ok(())
    }

    fn remember(&mut self) {
        let place = self.place();
        self.history.push(Moment {
            time: self.time,
            wheels: self.wheels.0.distance(place),
            all: self.filter.position().distance(place),
            satellites: self.satellites,
        });
        if place.x > ENDS.0 + 2.0 && place.x < ENDS.1 {
            self.off_row = self.off_row.max((place.z.abs() - LANE).abs());
        }
    }

    fn typical(values: impl Iterator<Item = f64>) -> f64 {
        let (sum, count) = values.fold((0.0, 0_usize), |(s, n), v| (s + v * v, n + 1));
        (sum / count.max(1) as f64).sqrt()
    }

    fn sheet(&self) -> Panel {
        let ink = Color32::from_rgb(196, 206, 222);
        let mut sheet = Sheet::default().with_letters(20.0);
        let map = Area(0, 34, FULL.0, 400);
        let scale = FULL.0 as f64 / 36.0;
        let at = |p: Vec3| {
            (
                (p.x + 3.5) * scale,
                map.1 as f64 + 0.5 * map.3 as f64 + p.z * scale,
            )
        };
        let on_chart = |c: Color32| tone::readable(c, tone::GROUND, tone::LINE);
        for (x, z) in TREES {
            let (px, py) = at(Vec3::new(x, 0.0, z));
            let pale = tone::band(palette::LIME);
            sheet.line(
                map,
                (px - 0.1, py),
                (px + 0.1, py),
                2.0 * CROWN.1 * scale,
                pale,
            );
        }
        for z in rows() {
            let (a, b) = (
                Vec3::new(ENDS.0 + 1.0, 0.0, z),
                Vec3::new(ENDS.1 - 0.5, 0.0, z),
            );
            sheet.line(map, at(a), at(b), 3.0, on_chart(palette::LIME));
        }
        for (_, fix, _) in &self.fixes {
            let (x, y) = at(*fix);
            sheet.line(
                map,
                (x - 0.1, y),
                (x + 0.1, y),
                6.0,
                on_chart(palette::ROSE),
            );
        }
        for (way, colour, width) in [
            (&self.truth, palette::GRAPHITE, 5.0),
            (&self.counted, on_chart(palette::AMBER), 3.0),
            (&self.estimate, on_chart(palette::TEAL), 3.0),
        ] {
            for pair in way.windows(2) {
                sheet.line(map, at(pair[0]), at(pair[1]), width, colour);
            }
        }
        sheet.outline(map, tone::FRAME);
        for (x, name, colour) in [
            (8, "GPS alone", palette::ROSE),
            (160, "wheels alone", palette::AMBER),
            (350, "all together", palette::TEAL),
            (545, "driven way", palette::STEEL),
            (715, "seen from above", ink),
        ] {
            sheet.text(x, 6, name, colour);
        }

        let area = Area(56, 492, 844, 226);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (0.0, 4.0),
            x_ticks: &[0.0, 5.0, 10.0, 15.0, 20.0, 25.0],
            y_ticks: &[0.0, 1.0, 2.0, 3.0, 4.0],
        };
        let to = sheet.axes(area, &axes);
        for (time, _, error) in &self.fixes {
            let (x, y) = to(*time, *error);
            sheet.line(
                area,
                (x - 0.1, y),
                (x + 0.1, y),
                6.0,
                on_chart(palette::ROSE),
            );
        }
        let line = self.history.iter().map(|m| (m.time, m.wheels));
        sheet.curve(area, &to, line, 3.0, palette::AMBER);
        let line = self.history.iter().map(|m| (m.time, m.all));
        sheet.curve(area, &to, line, 3.0, palette::TEAL);
        sheet.text(
            56,
            460,
            "distance from the true place (m) over time (s)",
            ink,
        );

        let area = Area(56, 790, 844, 126);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (0.0, 10.0),
            x_ticks: &[0.0, 5.0, 10.0, 15.0, 20.0, 25.0],
            y_ticks: &[0.0, 4.0, 10.0],
        };
        let to = sheet.axes(area, &axes);
        let line = self.history.iter().map(|m| (m.time, m.satellites as f64));
        sheet.curve(area, &to, line, 3.0, palette::VIOLET);
        sheet.text(
            56,
            758,
            "satellites in sight, a fix needs 4",
            palette::VIOLET,
        );
        sheet.into_panel("where the robot is, and where it thinks it is")
    }
}

/// Places of the crop rows across the field.
fn rows() -> impl Iterator<Item = f64> {
    (-4..=3).map(|i| (f64::from(i) + 0.5) * ROW)
}

/// Inverse of a symmetric positive matrix, or nothing if it is close to singular.
fn inverted(mut a: [[f64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let mut out: [[f64; 4]; 4] =
        std::array::from_fn(|i| std::array::from_fn(|j| f64::from(u8::from(i == j))));
    for i in 0..4 {
        let lead = a[i][i];
        if lead < 1e-6 {
            return None;
        }
        for j in 0..4 {
            a[i][j] /= lead;
            out[i][j] /= lead;
        }
        for k in (0..4).filter(|&k| k != i) {
            let factor = a[k][i];
            for j in 0..4 {
                a[k][j] -= factor * a[i][j];
                out[k][j] -= factor * out[i][j];
            }
        }
    }
    Some(out)
}

impl Scene for Way {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.drive()?;
            self.navigate()?;
        }
        if self.satellites < 4 {
            self.blind += dt;
        }
        self.remember();
        self.truth.push(self.place());
        self.counted.push(self.wheels.0);
        self.estimate.push(self.filter.position());
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let place = self.place();
        canvas.focus = Some(place.with_y(1.5));
        canvas.camera = Some(self.view());
        let count = ((ENDS.1 - ENDS.0 - 1.5) / PLANT.1) as i32;
        for z in rows() {
            for i in 0..=count {
                let at = Vec3::new(ENDS.0 + 1.0 + PLANT.1 * f64::from(i), 0.0, z);
                canvas.cylinder(at, at + Vec3::Y * 0.12, 0.03, palette::LIME);
                canvas.dot(at + Vec3::Y * 0.2, PLANT.0, palette::LIME);
            }
        }
        for (x, z) in TREES {
            let foot = Vec3::new(x, 0.0, z);
            canvas.cylinder(foot, foot.with_y(STEM), 0.12, palette::CORAL);
            canvas.ball(foot.with_y(CROWN.0), CROWN.1, palette::LIME);
        }
        let lift = |way: &[Vec3], y: f64| -> Vec<Vec3> {
            way.iter().step_by(3).map(|p| p.with_y(y)).collect()
        };
        canvas.polyline(&lift(&self.truth, 0.02), 0.09, palette::GRAPHITE);
        canvas.polyline(&lift(&self.estimate, 0.1), 0.05, palette::TEAL);
        for (_, fix, _) in &self.fixes {
            canvas.dot(fix.with_y(0.12), 0.12, palette::ROSE);
        }
        self.robot.draw(&self.world, canvas, palette::SKY);
        let pose = self.robot.pose(&self.world);
        let antenna = pose.transform_point(ANTENNA);
        canvas.cylinder(
            pose.transform_point(ANTENNA.with_y(0.2)),
            antenna,
            0.03,
            palette::STEEL,
        );
        canvas.cylinder(antenna, antenna + Vec3::Y * 0.06, 0.13, palette::IVORY);
        for z in [-0.3, 0.0, 0.3] {
            let top = pose.transform_point(Vec3::new(-1.0, -0.15, z));
            canvas.cylinder(top, top.with_y(0.0), 0.03, palette::STEEL);
        }
        canvas.text(format!("satellites in sight   {:4}", self.satellites));
        canvas.text(match self.satellites < 4 {
            true => "simple GPS receiver   none",
            false => "simple GPS receiver   fixed",
        });
        let last = self.history.last();
        canvas.text(format!(
            "all together off by   {:4.2} m",
            last.map_or(0.0, |m| m.all)
        ));
        canvas.panel(self.sheet());
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.filter.x.iter().all(|v| v.is_finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let settled = || self.history.iter().filter(|m| m.time > 2.0);
        let all = Self::typical(settled().map(|m| m.all));
        let gps = Self::typical(self.fixes.iter().map(|f| f.2));
        let wheels = self.history.last().map_or(0.0, |m| m.wheels);
        vec![
            Check::at_most("all together, rms error", all, 0.25, "m"),
            Check::at_least("GPS alone, rms error over all together", gps / all, 2.0, ""),
            Check::at_least("wheels alone, error at the end", wheels, 1.0, "m"),
            Check::at_most(
                "robot beside the middle of its lane",
                self.off_row,
                0.2,
                "m",
            ),
            Check::at_least("time without a GPS fix", self.blind, 2.0, "s"),
            Check::at_most("rows left at the end", self.place().x - ENDS.0, 4.0, "m"),
        ]
    }
}
