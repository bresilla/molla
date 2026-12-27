use super::marks::Marks;
use super::props::{car_trim, lanes};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Sheet};
use crate::harness::tone;
use molla_core::BodyId;
use molla_sensors::echo::{EchoSurfaces, MaterialClass, Wave};
use molla_sensors::radar::{Radar, RadarFrame, RadarSpec};
use molla_sensors::{CpuRaycaster, RigidRays};
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc};
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "radar_traffic",
    about: "A car radar picks out the car ahead and an oncoming car by their distance and speed.",
    look_for: "points sit on the back of the car ahead, and on the front of the oncoming car once it is in range, with echoes of the still ground close to the radar; red points move away, blue ones come closer, grey ones stand still, and a ball grows over five sweeps and shrinks again once its echo is gone; in the upper picture the car ahead sits above the line of still things, the oncoming car below it; the lower picture shows the radar points over the true outlines of the cars; the green car standing beside the lane gets no point, because its echo is lost in that of the still ground, as with a real radar.",
    view: View::Orbit {
        start: camera([8.0, 0.5, 1.0], 31.0, -1.25, 0.55),
        rate: 0.015,
    },
    seconds: 12.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const RADAR_AT: Vec3 = Vec3::new(2.35, 0.6, 0.0);
const CAR_HALF: Vec3 = Vec3::new(2.2, 0.7, 0.9);
const LEAD_SPEED: f64 = 1.5;
const ONCOMING_SPEED: f64 = 6.0;
const WALKER_SPEED: f64 = 1.1;
/// Radial speed drawn in full colour (m/s).
const FULL_COLOUR: f64 = 1.2;

struct RadarTraffic {
    world: RigidWorld,
    radar: Radar,
    caster: CpuRaycaster,
    surfaces: EchoSurfaces,
    frame: Option<RadarFrame>,
    /// The radar points as drawn in the scene.
    marks: Marks,
    /// Range and radial speed measured this frame: car ahead, oncoming car.
    seen: [Option<(f64, f64)>; 2],
    lead: BodyHandle,
    oncoming: BodyHandle,
    walker: BodyHandle,
    colours: Vec<(BodyHandle, Color32)>,
    frames: usize,
    lead_seen: usize,
    lead_range_error: f64,
    lead_speed_error: f64,
    oncoming_seen: usize,
    oncoming_speed_error: f64,
}

/// Body moving at a constant `velocity`, unaffected by gravity or contacts.
fn mover(world: &mut RigidWorld, pose: Transform, velocity: Vec3) -> Result<BodyHandle> {
    let body = world.scene.insert_body(BodyDesc {
        kind: BodyKind::Kinematic,
        params: molla_sim::BodyParams::new().with_pose(pose),
        ..Default::default()
    })?;
    world
        .scene
        .set_body_velocity(body, SpatialVector::new(velocity, Vec3::ZERO))?;
    Ok(body)
}

/// Collider on `body`; returns its shape index for the echo surface table.
fn shape(world: &mut RigidWorld, body: BodyHandle, geometry: ColliderGeometry) -> Result<u32> {
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(body);
    let handle = world.scene.insert_collider(desc)?;
    Ok(world
        .scene
        .collider_index(handle)
        .ok_or("missing collider")?
        .0)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.0)?;
    let radio = |class: MaterialClass| class.material(Wave::Radio, 77e9);
    let mut surfaces = EchoSurfaces::of_class(MaterialClass::Concrete, Wave::Radio, 77e9);
    let car = ColliderGeometry::Cuboid {
        half_extents: CAR_HALF,
    };
    let at = |x: f64, z: f64| Transform::from_translation(Vec3::new(x, CAR_HALF.y + 0.05, z));
    let ego = rigid::fixed(&mut world, at(0.0, 0.0))?;
    let lead = mover(&mut world, at(14.0, 0.0), Vec3::X * LEAD_SPEED)?;
    let oncoming = mover(&mut world, at(46.0, -3.6), -Vec3::X * ONCOMING_SPEED)?;
    let parked = rigid::fixed(&mut world, at(10.0, 3.4))?;
    for body in [ego, lead, oncoming, parked] {
        let id = shape(&mut world, body, car.clone())?;
        surfaces.set(id, radio(MaterialClass::Metal));
    }
    let walker = mover(
        &mut world,
        Transform::from_translation(Vec3::new(24.0, 0.9, 5.0)),
        -Vec3::Z * WALKER_SPEED,
    )?;
    let id = shape(
        &mut world,
        walker,
        ColliderGeometry::Cylinder {
            half_height: 0.85,
            radius: 0.25,
        },
    )?;
    surfaces.set(id, radio(MaterialClass::Flesh));
    let mut colours = vec![
        (ego, palette::VIOLET),
        (lead, palette::CORAL),
        (oncoming, palette::SKY),
        (parked, palette::LIME),
        (walker, palette::AMBER),
    ];
    for i in 0..10 {
        let post = rigid::fixed(
            &mut world,
            Transform::from_translation(Vec3::new(4.0 + 4.0 * i as f64, 0.5, 5.6)),
        )?;
        let id = shape(
            &mut world,
            post,
            ColliderGeometry::Cylinder {
                half_height: 0.5,
                radius: 0.06,
            },
        )?;
        surfaces.set(id, radio(MaterialClass::Metal));
        colours.push((post, palette::ROSE));
    }
    let radar = Radar::new(RadarSpec::default(), 11)?;
    Ok(Box::new(RadarTraffic {
        world,
        radar,
        caster: CpuRaycaster::default(),
        surfaces,
        frame: None,
        marks: Marks::default(),
        seen: [None; 2],
        lead,
        oncoming,
        walker,
        colours,
        frames: 0,
        lead_seen: 0,
        lead_range_error: 0.0,
        lead_speed_error: 0.0,
        oncoming_seen: 0,
        oncoming_speed_error: 0.0,
    }))
}

/// Radar pose: boresight +X, sensor left along world -Z, sensor up along world +Y.
fn radar_pose() -> Transform {
    Transform::new(RADAR_AT, Quat::from_rotation_x(-0.5 * PI))
}

/// Blue approaching, grey still, red receding.
fn speed_colour(v: f64) -> Color32 {
    let t = v / FULL_COLOUR;
    if t < 0.0 {
        palette::mix(palette::STEEL, palette::SKY, -t)
    } else {
        palette::mix(palette::STEEL, palette::CORAL, t)
    }
}

impl RadarTraffic {
    /// Sensor-frame range and azimuth of the face of `body` nearest the radar.
    fn truth(&self, body: BodyHandle, toward: f64) -> Option<(f64, f64)> {
        let pose = self.world.scene.body_pose(body).ok()?;
        let face = pose.position - Vec3::X * (toward * CAR_HALF.x);
        let rel = radar_pose().inverse().transform_point(face);
        Some((rel.length(), rel.y.atan2(rel.x)))
    }

    /// Range and radial speed of the strongest radar point on `car` or within half a metre of it.
    fn point_on(&self, car: BodyHandle) -> Option<(f64, f64)> {
        let car = self.world.scene.body_pose(car).ok()?.inverse();
        let near = |p: Vec3| {
            let q = car.transform_point(radar_pose().transform_point(p)).abs() - CAR_HALF;
            q.x.max(0.0).hypot(q.z.max(0.0)) < 0.5
        };
        let points = &self.frame.as_ref()?.detections;
        points
            .iter()
            .filter(|d| near(d.position))
            .max_by(|a, b| a.snr_db.total_cmp(&b.snr_db))
            .map(|d| (d.range, d.radial_velocity))
    }

    fn score(&mut self) {
        self.seen = [self.lead, self.oncoming].map(|car| self.point_on(car));
        let Some(frame) = &self.frame else { return };
        let strongest = |range: f64, azimuth: f64| {
            frame
                .detections
                .iter()
                .filter(|d| (d.azimuth - azimuth).abs() < 0.12 && (d.range - range).abs() < 1.0)
                .max_by(|a, b| a.snr_db.total_cmp(&b.snr_db))
                .copied()
        };
        if let Some((range, azimuth)) = self.truth(self.lead, 1.0)
            && range < 0.9 * self.radar.spec().max_range()
            && let Some(d) = strongest(range, azimuth)
        {
            self.lead_seen += 1;
            self.lead_range_error = self.lead_range_error.max((d.range - range).abs());
            let speed = LEAD_SPEED * d.azimuth.cos();
            self.lead_speed_error = self.lead_speed_error.max((d.radial_velocity - speed).abs());
        }
        if let Some((range, azimuth)) = self.truth(self.oncoming, 1.0)
            && range < 0.9 * self.radar.spec().max_range()
            && azimuth.abs() < 0.6
            && range > 8.0
            && let Some(d) = strongest(range, azimuth)
        {
            self.oncoming_seen += 1;
            let speed = -ONCOMING_SPEED * d.azimuth.cos();
            self.oncoming_speed_error = self
                .oncoming_speed_error
                .max((d.radial_velocity - speed).abs());
        }
    }

    /// The road from above, driving to the right: outlines of the cars where they really are and
    /// a dot for each radar point, over the same distances as the picture of echo strength.
    fn plan(&self, frame: &RadarFrame) -> Panel {
        const SIZE: (usize, usize) = (916, 450);
        const DOT: f64 = 13.0;
        let mut sheet = Sheet::new(SIZE.0, SIZE.1);
        let whole = Area(0, 0, SIZE.0, SIZE.1);
        let scale = SIZE.0 as f64 / self.radar.spec().max_range();
        let at = |p: Vec3| (p.x * scale, 0.5 * SIZE.1 as f64 - p.y * scale);
        let sensor = radar_pose().inverse();
        for &(body, colour) in &self.colours[..4] {
            let Ok(pose) = self.world.scene.body_pose(body) else {
                continue;
            };
            let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(x, z)| {
                let corner = Vec3::new(x * CAR_HALF.x, 0.0, z * CAR_HALF.z);
                at(sensor.transform_point(pose.transform_point(corner)))
            });
            for k in 0..4 {
                sheet.line(whole, corners[k], corners[(k + 1) % 4], 2.0, colour);
            }
        }
        for d in &frame.detections {
            let (x, y) = at(d.position);
            let colour = tone::readable(speed_colour(d.radial_velocity), tone::GROUND, tone::LINE);
            sheet.line(whole, (x, y), (x + 0.01, y), DOT, colour);
        }
        sheet.into_panel("radar points from above: red moves away, blue comes closer")
    }
}

impl Scene for RadarTraffic {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.world.step(dt)?;
        for body in [self.lead, self.oncoming, self.walker] {
            rigid::glide(&mut self.world, body, dt)?;
        }
        let mut query = RigidRays {
            scene: &self.world.scene,
            caster: &mut self.caster,
        };
        let frame = self
            .radar
            .scan(&mut query, radar_pose(), BodyId::NONE, &self.surfaces)?;
        let pose = radar_pose();
        let points = frame.detections.iter();
        self.marks
            .sweep(points.map(|d| (pose.transform_point(d.position), d.radial_velocity)));
        self.frame = Some(frame);
        self.frames += 1;
        self.score();
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        lanes(canvas, (-6.0, 46.0), (-5.5, 1.9), Some(-1.8));
        let colours = &self.colours;
        rigid::draw_colliders(&self.world, canvas, |body| {
            colours.iter().find(|c| c.0 == body).map(|c| c.1)
        });
        for &(body, _) in &colours[..4] {
            if let Ok(pose) = self.world.scene.body_pose(body) {
                car_trim(canvas, pose, CAR_HALF);
            }
        }
        let pose = radar_pose();
        let spec = self.radar.spec();
        let reach = spec.max_range();
        for side in [-0.5, 0.5] {
            let edge = pose.transform_point(
                molla_sensors::echo::beam::direction(side * spec.fov[0], 0.0) * reach,
            );
            canvas.polyline(
                &[pose.position, Vec3::new(edge.x, 0.03, edge.z)],
                0.03,
                palette::TEAL,
            );
        }
        canvas.ball(pose.position, 0.12, palette::TEAL);
        let Some(frame) = &self.frame else { return };
        for mark in self.marks.iter() {
            canvas.ball(mark.at, 0.2 * mark.size(), speed_colour(mark.speed));
        }
        let map = &frame.map;
        let floor = frame.noise_power * spec.channels() as f64;
        let values: Vec<f64> = map
            .power
            .iter()
            .map(|p| 10.0 * (p / floor).max(1e-12).log10())
            .collect();
        let mut speeds = Panel::scalar(
            "echo strength by distance (right, 0 to 38 m) and speed",
            map.range_bins,
            map.doppler_bins,
            &values,
            (0.0, 45.0),
            panel::turbo,
        );
        for (y, text) in [
            (1.0, "moving away"),
            (33.6, "still"),
            (59.8, "coming closer"),
        ] {
            speeds.labels.push(panel::Label {
                x: 1.0,
                y,
                text: text.to_string(),
                colour: palette::IVORY,
                size: 20.0,
            });
        }
        canvas.panel(speeds);
        canvas.panel(self.plan(frame));
        let line = |seen: Option<(f64, f64)>| match seen {
            Some((range, speed)) => {
                let way = if speed > 0.0 { "moving away" } else { "coming" };
                format!("{range:4.1} m, {way} at {:.1} m/s", speed.abs())
            }
            None => "not measured".to_string(),
        };
        canvas.text(format!("radar points   {:4}", frame.detections.len()));
        canvas.text(format!("car ahead      {}", line(self.seen[0])));
        canvas.text(format!("oncoming car   {}", line(self.seen[1])));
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
        vec![
            Check::at_least(
                "lead car detected",
                100.0 * self.lead_seen as f64 / self.frames.max(1) as f64,
                90.0,
                "% frames",
            ),
            Check::at_most("lead car range error", self.lead_range_error, 0.3, "m"),
            Check::at_most("lead car speed error", self.lead_speed_error, 0.25, "m/s"),
            Check::at_least(
                "oncoming car detected",
                self.oncoming_seen as f64,
                30.0,
                "frames",
            ),
            Check::at_most(
                "oncoming speed error",
                self.oncoming_speed_error,
                0.25,
                "m/s",
            ),
        ]
    }
}
