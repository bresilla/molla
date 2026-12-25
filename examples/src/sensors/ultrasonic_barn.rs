use crate::harness::prelude::*;
use molla_core::BodyId;
use molla_sensors::echo::{EchoSurfaces, MaterialClass, Medium};
use molla_sensors::sonar::{Ping, SingleBeam, SingleBeamSpec};
use molla_sensors::{CpuRaycaster, RigidRays};
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc};
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "ultrasonic_barn",
    about: "Farm robot in a barn aisle with four 40 kHz ultrasonic rangefinders (piston beams, physical-optics echoes, matched-filter envelope, first-echo threshold); it stops when the front sensor reads the wooden gate at the end of the aisle.",
    look_for: "each cone ends at its first echo above the threshold, or at 4 m with none; the left sensor reads the stall wall at 2.3 m, with gaps where the wall echo dips under the threshold as posts pass; the waterfalls show each stall post as an arc that sweeps in and out; the front range falls until the robot halts 1 m short of the wooden gate; a cow stands behind the gate.",
    view: View::Orbit {
        start: camera([5.0, 0.6, 0.0], 12.5, -0.6, 0.9),
        rate: 0.04,
    },
    seconds: 14.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const ROBOT_HALF: Vec3 = Vec3::new(0.45, 0.2, 0.3);
const CRUISE: f64 = 0.7;
const STOP: f64 = 1.0;
const SENSOR_YAWS: [f64; 4] = [0.0, 0.6, -0.6, 0.5 * PI];
const SENSOR_NAMES: [&str; 4] = ["front", "front-left", "front-right", "left"];
const HISTORY: usize = 140;
const BINS: usize = 200;

struct UltrasonicBarn {
    world: RigidWorld,
    robot: BodyHandle,
    sensors: Vec<SingleBeam>,
    caster: CpuRaycaster,
    surfaces: EchoSurfaces,
    pings: Vec<Ping>,
    history: Vec<Vec<Vec<f64>>>,
    colours: Vec<(BodyHandle, Color32)>,
    gate_x: f64,
    stopped_gap: Option<f64>,
    front_error: f64,
}

fn fixed_shape(
    world: &mut RigidWorld,
    surfaces: &mut EchoSurfaces,
    pose: Transform,
    geometry: ColliderGeometry,
    class: MaterialClass,
) -> Result<BodyHandle> {
    let body = rigid::fixed(world, pose)?;
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(body);
    let handle = world.scene.insert_collider(desc)?;
    let id = world
        .scene
        .collider_index(handle)
        .ok_or("missing collider")?
        .0;
    surfaces.set(id, class.material(Medium::AIR.wave(), 40e3));
    Ok(body)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.0)?;
    let mut surfaces = EchoSurfaces::of_class(MaterialClass::DrySoil, Medium::AIR.wave(), 40e3);
    let mut colours = Vec::new();
    let boxed = |half: Vec3| ColliderGeometry::Cuboid { half_extents: half };
    for z in [-2.7, 2.7] {
        let wall = fixed_shape(
            &mut world,
            &mut surfaces,
            Transform::from_translation(Vec3::new(6.0, 1.2, z)),
            boxed(Vec3::new(8.0, 1.2, 0.08)),
            MaterialClass::Wood,
        )?;
        colours.push((wall, palette::mix(palette::BRICK, palette::GRAPHITE, 0.4)));
    }
    for i in 0..7 {
        for z in [-1.9, 1.9] {
            let post = fixed_shape(
                &mut world,
                &mut surfaces,
                Transform::from_translation(Vec3::new(1.0 + 2.0 * i as f64, 1.0, z)),
                ColliderGeometry::Cylinder {
                    half_height: 1.0,
                    radius: 0.07,
                },
                MaterialClass::Wood,
            )?;
            colours.push((post, palette::SAND));
        }
    }
    for (x, z) in [(3.0, -2.25), (5.2, 2.25), (6.0, -2.25), (9.0, 2.25)] {
        let bale = fixed_shape(
            &mut world,
            &mut surfaces,
            Transform::from_translation(Vec3::new(x, 0.35, z)),
            boxed(Vec3::new(0.55, 0.35, 0.3)),
            MaterialClass::Foliage,
        )?;
        colours.push((bale, palette::mix(palette::SAND, palette::AMBER, 0.5)));
    }
    let gate_x = 9.6;
    let gate = fixed_shape(
        &mut world,
        &mut surfaces,
        Transform::from_translation(Vec3::new(gate_x + 0.04, 0.6, 0.0)),
        boxed(Vec3::new(0.04, 0.6, 1.8)),
        MaterialClass::Wood,
    )?;
    colours.push((gate, palette::mix(palette::BRICK, palette::SAND, 0.5)));
    let cow = fixed_shape(
        &mut world,
        &mut surfaces,
        Transform::from_translation(Vec3::new(gate_x + 1.2, 0.8, 0.1)),
        boxed(Vec3::new(0.75, 0.5, 0.3)),
        MaterialClass::Flesh,
    )?;
    colours.push((cow, palette::IVORY));
    let robot = world.scene.insert_body(BodyDesc {
        kind: BodyKind::Kinematic,
        params: molla_sim::BodyParams::new()
            .with_pose(Transform::from_translation(Vec3::new(0.0, 0.25, 0.0))),
        ..Default::default()
    })?;
    let mut desc = ColliderDesc::new(boxed(ROBOT_HALF));
    desc.parent = Some(robot);
    world.scene.insert_collider(desc)?;
    colours.push((robot, palette::TEAL));
    world
        .scene
        .set_body_velocity(robot, SpatialVector::new(Vec3::X * CRUISE, Vec3::ZERO))?;
    let sensors = (0..SENSOR_YAWS.len())
        .map(|i| {
            let spec = SingleBeamSpec {
                rays: [32, 32],
                ..SingleBeamSpec::ultrasonic()
            };
            SingleBeam::new(spec, 20 + i as u64)
        })
        .collect::<molla_core::Result<Vec<_>>>()?;
    Ok(Box::new(UltrasonicBarn {
        world,
        robot,
        sensors,
        caster: CpuRaycaster::default(),
        surfaces,
        pings: Vec::new(),
        history: vec![Vec::new(); SENSOR_YAWS.len()],
        colours,
        gate_x,
        stopped_gap: None,
        front_error: 0.0,
    }))
}

impl UltrasonicBarn {
    fn robot_pose(&self) -> Transform {
        self.world
            .scene
            .body_pose(self.robot)
            .unwrap_or(Transform::IDENTITY)
    }

    /// Sensor pose `i` on the robot: boresight along yaw, sensor up along world +Y.
    fn sensor_pose(&self, i: usize) -> Transform {
        let robot = self.robot_pose();
        let yaw = SENSOR_YAWS[i];
        let mount = Vec3::new(yaw.cos() * ROBOT_HALF.x, 0.1, -yaw.sin() * ROBOT_HALF.z);
        let facing = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-0.5 * PI);
        Transform::new(robot.transform_point(mount), robot.rotation * facing)
    }
}

impl Scene for UltrasonicBarn {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.world.step(dt)?;
        rigid::glide(&mut self.world, self.robot, dt)?;
        let mount = self
            .world
            .scene
            .body_index(self.robot)
            .ok_or("missing robot")?;
        let poses: Vec<Transform> = (0..self.sensors.len())
            .map(|i| self.sensor_pose(i))
            .collect();
        let mounts: Vec<(Transform, BodyId)> = poses.iter().map(|&pose| (pose, mount)).collect();
        let mut query = RigidRays {
            scene: &self.world.scene,
            caster: &mut self.caster,
        };
        let pings = SingleBeam::ping_many(&mut self.sensors, &mut query, &mounts, &self.surfaces)?;
        for (i, ping) in pings.iter().enumerate() {
            let source = self.sensors[i].spec().source_level_db;
            let reach = self.sensors[i].spec().max_range;
            let line: Vec<f64> = (0..BINS)
                .map(|b| {
                    let r = (b as f64 + 0.5) * reach / BINS as f64;
                    let k = ((r / ping.step).round() as usize).min(ping.envelope.len() - 1);
                    ping.level_db(k, source)
                })
                .collect();
            let rows = &mut self.history[i];
            rows.insert(0, line);
            rows.truncate(HISTORY);
        }
        let front = pings[0].first.map(|r| r.range);
        let gap = self.gate_x - poses[0].position.x;
        if let Some(r) = front
            && gap < 1.8
        {
            self.front_error = self.front_error.max((r - gap).abs());
        }
        let halt = front.is_some_and(|r| r < STOP);
        let speed = if halt { 0.0 } else { CRUISE };
        if halt && self.stopped_gap.is_none() {
            self.stopped_gap = Some(gap);
        }
        self.world
            .scene
            .set_body_velocity(self.robot, SpatialVector::new(Vec3::X * speed, Vec3::ZERO))?;
        self.pings = pings;
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let colours = &self.colours;
        rigid::draw_colliders(&self.world, canvas, |body| {
            colours.iter().find(|c| c.0 == body).map(|c| c.1)
        });
        for (i, ping) in self.pings.iter().enumerate() {
            let pose = self.sensor_pose(i);
            let spec = self.sensors[i].spec();
            let half = 0.5 * spec.beam.width[0];
            let reach = ping.first.map_or(spec.max_range, |r| r.range);
            let colour = palette::cycle(i);
            let rim: Vec<Vec3> = (0..=24)
                .map(|k| {
                    let a = k as f64 / 24.0 * 2.0 * PI;
                    let d = Vec3::new(half.cos(), half.sin() * a.cos(), half.sin() * a.sin());
                    pose.transform_point(d * reach)
                })
                .collect();
            canvas.polyline(&rim, 0.008, colour);
            for k in [0, 6, 12, 18] {
                canvas.polyline(&[pose.position, rim[k]], 0.006, colour);
            }
            if let Some(first) = ping.first {
                canvas.ball(pose.transform_point(Vec3::X * first.range), 0.05, colour);
            }
        }
        for (i, rows) in self.history.iter().enumerate() {
            let mut values = vec![f64::NAN; BINS * HISTORY];
            for (r, row) in rows.iter().enumerate() {
                values[r * BINS..(r + 1) * BINS].copy_from_slice(row);
            }
            canvas.panel(Panel::scalar(
                format!("{} envelope, 0-4 m right, newest top", SENSOR_NAMES[i]),
                BINS,
                HISTORY,
                &values,
                (40.0, 110.0),
                panel::turbo,
            ));
        }
        let read = |i: usize| {
            self.pings
                .get(i)
                .and_then(|p| p.first)
                .map_or("  none".to_string(), |r| format!("{:5.2} m", r.range))
        };
        canvas.text(format!(
            "front {}  front-left {}  front-right {}  left {}",
            read(0),
            read(1),
            read(2),
            read(3)
        ));
        canvas.text(format!(
            "40 kHz piston, -3 dB width {:.0} deg, air {:.1} m/s",
            self.sensors[0].spec().beam.width[0].to_degrees(),
            Medium::AIR.speed()
        ));
        match self.stopped_gap {
            Some(g) => canvas.text(format!("halted {g:.2} m from the gate")),
            None => canvas.text("cruising"),
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_most(
                "halt gap error",
                (self.stopped_gap.unwrap_or(f64::INFINITY) - STOP).abs(),
                0.05,
                "m",
            ),
            Check::at_most("front range vs gate gap", self.front_error, 0.02, "m"),
        ]
    }
}
