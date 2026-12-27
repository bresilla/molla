use super::gpu_clock::{GpuClock, timed_engine};
use super::solids::{Shape, Solid, nearest};
use crate::harness::cloud::CloudImage;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, FULL, Sheet};
use molla_compute::Engine;
use molla_core::BodyId;
use molla_sensors::SensorScene;
use molla_sensors::raycast::{RayHit, Raycaster};
use molla_sim::{BodyParams, Model, ModelBuilder, State};
use std::f64::consts::TAU;
use std::time::Instant;

pub const SPEC: Spec = Spec {
    name: "raycast_storm",
    about: "Four scanners fire a million rays a frame into a ring of moving solids (set orbits).",
    look_for: "thousands of blocks, balls and drums orbit a planet, inner lanes faster; on the right is the same instant drawn only from ray hits, one colour per scanner, with dark shadows where solids block the rays; the plot shows rays per second.",
    view: View::Orbit {
        start: camera([0.0, 1.5, 0.0], 17.5, 0.4, 0.42),
        rate: 0.04,
    },
    seconds: 14.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const SCANNERS: usize = 4;
/// Rays along each side of one scanner's square image.
const SIDE: usize = 512;
const RAYS: usize = SCANNERS * SIDE * SIDE;
/// Half width of the scan image at unit distance.
const SPREAD: f64 = 0.92;
const RANGE: f64 = 40.0;
const HUB: Vec3 = Vec3::new(0.0, 2.2, 0.0);
const PLANET: f64 = 1.15;
const LANES: usize = 14;
const LAYERS: usize = 3;
/// Slot spacing along and across lanes (m); every solid fits a ball of half this diameter.
const PITCH: f64 = 0.36;
/// Rays per frame compared with a brute-force search over every solid.
const PROBES: usize = 600;
const TINTS: [Color32; SCANNERS] = [palette::TEAL, palette::AMBER, palette::ROSE, palette::LIME];

struct Orbiter {
    radius: f64,
    phase: f64,
    rate: f64,
    height: f64,
    spin: Vec3,
    shape: Shape,
}

struct Storm {
    orbiters: Vec<Orbiter>,
    solids: Vec<Solid>,
    engine: Engine,
    clock: Option<GpuClock>,
    scene: SensorScene,
    model: Model,
    state: State,
    caster: Raycaster,
    time: f64,
    hits: Vec<RayHit>,
    probe: usize,
    /// Time, rays per second with readback, and on the GPU alone.
    history: Vec<(f64, f64, Option<f64>)>,
    probed: usize,
    wrong: usize,
    range_error: f64,
    hit_share: f64,
}

impl Orbiter {
    fn pose(&self, t: f64) -> Transform {
        let a = self.phase + self.rate * t;
        let at = Vec3::new(self.radius * a.cos(), self.height, self.radius * a.sin());
        let turn = Quat::from_scaled_axis(self.spin * t) * Quat::from_rotation_y(-a);
        Transform::new(HUB + at, turn)
    }
}

/// Concentric lanes in stacked layers, each lane turning rigidly at a Kepler rate.
fn orbiters() -> Vec<Orbiter> {
    let mut all = Vec::new();
    for layer in 0..LAYERS {
        for lane in 0..LANES {
            let radius = 2.0 + PITCH * lane as f64;
            let count = (TAU * radius / PITCH) as usize;
            for i in 0..count {
                let n = all.len() as f64;
                let noise = |k: f64| (n * k).sin();
                let size = 0.7 + 0.3 * noise(12.9898).abs();
                let shape = match (i + lane) % 5 {
                    0 => Shape::Ball(0.15 * size),
                    1 => Shape::Cylinder(0.09 * size, 0.13 * size),
                    _ => {
                        let long = 0.10 + 0.03 * noise(4.1);
                        Shape::Box(Vec3::new(long, 0.06 + 0.03 * noise(7.7), 0.10) * size)
                    }
                };
                all.push(Orbiter {
                    radius,
                    phase: TAU * i as f64 / count as f64,
                    rate: 1.5 / radius.powf(1.5),
                    height: PITCH * (layer as f64 - 1.0),
                    spin: Vec3::new(noise(3.3), noise(5.9), noise(9.1)) * 1.5,
                    shape,
                });
            }
        }
    }
    all
}

/// Scanner positions circle the ring from outside at different heights.
fn scanner(k: usize, t: f64) -> Vec3 {
    let a = TAU * k as f64 / SCANNERS as f64 + 0.18 * t;
    let height = [3.6, 2.1, 4.4, 2.6][k] + 0.7 * (0.5 * t + k as f64).sin();
    HUB + Vec3::new(8.4 * a.cos(), height - 0.6, 8.4 * a.sin())
}

fn build() -> Result<Box<dyn Scene>> {
    let orbiters = orbiters();
    let mut b = ModelBuilder::new();
    let mut solids = Vec::new();
    let mut fixed = |b: &mut ModelBuilder, pose: Transform, shape: Shape| -> Result<()> {
        let id = add(b, BodyId::NONE, pose, shape)?;
        solids.push(Solid {
            body: None,
            shape_id: id,
            pose,
            shape,
        });
        Ok(())
    };
    let floor = Transform::from_translation(-Vec3::Y * 0.5);
    fixed(&mut b, floor, Shape::Box(Vec3::new(14.0, 0.5, 14.0)))?;
    fixed(
        &mut b,
        Transform::from_translation(HUB),
        Shape::Ball(PLANET),
    )?;
    for o in &orbiters {
        let pose = o.pose(0.0);
        let body = b.add_body(BodyParams::new().with_pose(pose));
        let id = add(&mut b, body, Transform::IDENTITY, o.shape)?;
        solids.push(Solid {
            body: None,
            shape_id: id,
            pose,
            shape: o.shape,
        });
    }
    let model = b.build()?;
    let (engine, clock) = timed_engine()?;
    let scene = SensorScene::from_model(&engine, &model, Default::default())?;
    let state = model.state()?;
    let caster = Raycaster::new(&engine, RAYS as u32)?;
    let mut storm = Storm {
        orbiters,
        solids,
        engine,
        clock,
        scene,
        model,
        state,
        caster,
        time: 0.0,
        hits: Vec::new(),
        probe: 0,
        history: Vec::new(),
        probed: 0,
        wrong: 0,
        range_error: 0.0,
        hit_share: 0.0,
    };
    storm.fire()?;
    storm.history.clear();
    Ok(Box::new(storm))
}

fn add(b: &mut ModelBuilder, body: BodyId, pose: Transform, shape: Shape) -> Result<u32> {
    let id = match shape {
        Shape::Ball(r) => b.add_shape_sphere(body, r, pose)?,
        Shape::Box(h) => b.add_shape_box(body, h, pose)?,
        Shape::Cylinder(r, h) => b.add_shape_cylinder(body, h, r, pose)?,
    };
    Ok(id.index() as u32)
}

/// Square image of rays from each scanner towards the hub.
fn rays(t: f64) -> (Vec<Vec3>, Vec<Vec3>) {
    let mut origins = Vec::with_capacity(RAYS);
    let mut directions = Vec::with_capacity(RAYS);
    for k in 0..SCANNERS {
        let eye = scanner(k, t);
        let forward = (HUB - Vec3::Y * 0.4 - eye).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        for i in 0..SIDE * SIDE {
            let at = |n: usize| ((n as f64 + 0.5) / SIDE as f64 * 2.0 - 1.0) * SPREAD;
            let (u, v) = (at(i % SIDE), at(i / SIDE) * 0.62);
            origins.push(eye);
            directions.push((forward + right * u - up * v).normalize());
        }
    }
    (origins, directions)
}

impl Storm {
    /// Move the ring, cast every ray and compare a sample with the brute-force search.
    fn fire(&mut self) -> Result<()> {
        let bodies = self.state.body_q.host_mut()?;
        for (i, o) in self.orbiters.iter().enumerate() {
            let pose = o.pose(self.time);
            bodies[i] = pose;
            self.solids[i + 2].pose = pose;
        }
        let (device, queue) = (
            self.engine.device().expect("gpu engine"),
            self.engine.queue().expect("gpu engine"),
        );
        self.state.upload_to_device(device, queue)?;
        let (origins, directions) = rays(self.time);
        let mut gpu_rate = None;
        if let Some(clock) = &self.clock {
            clock.start(&self.engine)?;
            self.caster.dispatch_scene(
                &self.engine,
                &self.scene,
                &self.state,
                &origins,
                &directions,
                RANGE,
            )?;
            gpu_rate = Some(RAYS as f64 / clock.stop(&self.engine)?);
        }
        let start = Instant::now();
        self.hits = self.caster.cast_scene(
            &self.engine,
            &self.scene,
            &self.state,
            &origins,
            &directions,
            RANGE,
        )?;
        let rate = RAYS as f64 / start.elapsed().as_secs_f64();
        self.history.push((self.time, rate, gpu_rate));
        let found = self.hits.iter().filter(|h| h.shape_id.is_some()).count();
        self.hit_share = found as f64 / RAYS as f64;
        for _ in 0..PROBES {
            self.probe = (self.probe + 742_938_285) % RAYS;
            let (o, d) = (origins[self.probe], directions[self.probe]);
            let truth = nearest(&self.solids, o, d).filter(|(t, _)| *t < RANGE);
            let hit = &self.hits[self.probe];
            self.probed += 1;
            match (truth, hit.shape_id) {
                (None, None) => {}
                (Some((t, i)), Some(id)) if self.solids[i].shape_id == id => {
                    self.range_error = self.range_error.max((hit.t - t).abs());
                }
                _ => self.wrong += 1,
            }
        }
        Ok(())
    }

    /// Median million rays per second: with readback, and on the GPU alone.
    fn rates(&self) -> (f64, Option<f64>) {
        let median = |mut rates: Vec<f64>| {
            rates.sort_by(f64::total_cmp);
            rates.get(rates.len() / 2).map(|r| 1e-6 * r)
        };
        (
            median(self.history.iter().map(|h| h.1).collect()).unwrap_or(0.0),
            median(self.history.iter().filter_map(|h| h.2).collect()),
        )
    }

    fn sheet(&self) -> Panel {
        let ink = Color32::from_rgb(196, 206, 222);
        let mut sheet = Sheet::default();
        let rows = 700;
        let view = camera([0.0, 1.7, 0.0], 15.5, 0.4 + 0.04 * self.time, 0.55);
        let mut image = CloudImage::new(FULL.0, rows, &view, 1.0);
        for (i, hit) in self.hits.iter().enumerate() {
            let Some(id) = hit.shape_id else { continue };
            let k = i / (SIDE * SIDE);
            let toward = (scanner(k, self.time) - hit.point).normalize();
            let light = hit.normal.dot(toward).abs();
            let strength = if id == self.solids[0].shape_id {
                0.10 + 0.22 * light
            } else {
                0.30 + 0.70 * light
            };
            let colour = palette::mix(panel::EMPTY, TINTS[k], strength);
            image.dot(hit.point, 0.012, 1, colour);
        }
        for (k, tint) in TINTS.into_iter().enumerate() {
            image.dot(scanner(k, self.time), 0.3, 8, tint);
        }
        sheet.image(Area(0, 0, FULL.0, rows), (FULL.0, rows), &image.finish(6.0));
        let line = format!("{RAYS} rays per frame, {} solids", self.solids.len());
        sheet.text(12, 10, line, ink);

        let area = Area(70, 760, 828, 160);
        let highest = self.history.iter().map(|h| h.1.max(h.2.unwrap_or(0.0)));
        let top = 1e-6 * highest.fold(0.0, f64::max);
        let step = [5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0]
            .into_iter()
            .find(|s| 3.0 * s >= top)
            .unwrap_or(5000.0);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (0.0, 3.0 * step),
            x_ticks: &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
            y_ticks: &[0.0, step, 2.0 * step],
        };
        let map = sheet.axes(area, &axes);
        let gpu = self
            .history
            .iter()
            .filter_map(|&(t, _, r)| Some((t, 1e-6 * r?)));
        sheet.curve(area, &map, gpu, 2.0, palette::TEAL);
        let wall = self.history.iter().map(|&(t, r, _)| (t, 1e-6 * r));
        sheet.curve(area, &map, wall, 2.0, palette::AMBER);
        sheet.text(
            70,
            726,
            "million rays per second: on the GPU",
            palette::TEAL,
        );
        sheet.text(520, 726, "with upload and readback", palette::AMBER);
        sheet.into_panel("the scene as the rays see it")
    }
}

impl Scene for Storm {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.time += dt;
        self.fire()
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        canvas.ball(HUB, PLANET, palette::AMBER);
        for (i, solid) in self.solids[2..].iter().enumerate() {
            let colour = palette::mix(
                [palette::VIOLET, palette::CORAL, palette::SKY][i % 3],
                palette::GRAPHITE,
                0.08 * (i % 4) as f64,
            );
            match solid.shape {
                Shape::Box(half) => canvas.cuboid(solid.pose, half, colour),
                Shape::Ball(radius) => canvas.dot(solid.pose.position, radius, colour),
                Shape::Cylinder(radius, half) => {
                    let axis = solid.pose.rotation * Vec3::Y * half;
                    let at = solid.pose.position;
                    canvas.rod(at - axis, at + axis, radius, 10, colour);
                }
            }
        }
        for (k, tint) in TINTS.into_iter().enumerate() {
            let eye = scanner(k, self.time);
            canvas.ball(eye, 0.2, tint);
            canvas.glow(28 * 2 * 17);
            for n in 0..60 {
                let i = k * SIDE * SIDE + (n * 27_644_437) % (SIDE * SIDE);
                if let Some(hit) = self.hits.get(i).filter(|h| h.shape_id.is_some()) {
                    canvas.beam(
                        eye,
                        hit.point,
                        0.006,
                        palette::mix(tint, palette::GRAPHITE, 0.35),
                    );
                }
            }
        }
        let (wall, gpu) = self.rates();
        let gpu = gpu.map_or("not timed".to_string(), |r| format!("{r:8.1} million/s"));
        canvas.text(format!("solids         {:8}", self.solids.len()));
        canvas.text(format!("rays, GPU      {gpu}"));
        canvas.text(format!("with readback  {wall:8.1} million/s"));
        canvas.text(format!("hits           {:8.1} %", 100.0 * self.hit_share));
        canvas.text(format!(
            "checked        {:8} rays, {} wrong",
            self.probed, self.wrong
        ));
        canvas.panel(self.sheet());
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.hits.len() == RAYS && self.range_error.is_finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_least(
                "solids in the scene",
                self.model.shape_count as f64,
                3000.0,
                "",
            ),
            Check::at_least("rays checked by brute force", self.probed as f64, 2e5, ""),
            Check::at_most(
                "checked rays with another solid or a false hit",
                1e6 * self.wrong as f64 / self.probed.max(1) as f64,
                50.0,
                "per million",
            ),
            Check::at_most("worst range error", 1000.0 * self.range_error, 1.0, "mm"),
        ]
    }
}
