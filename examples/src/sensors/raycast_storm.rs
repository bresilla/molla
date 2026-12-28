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

pub const SPEC: Spec = Spec {
    name: "raycast_storm",
    about: "Four scanners fire a million rays a frame at solids that circle on fixed paths.",
    look_for: "thousands of blocks, balls and drums orbit a planet, inner lanes faster; on the right is the same instant drawn only from ray hits, one colour per scanner, with dark shadows where solids block the rays; the plot shows the work of one ray: a search tree of boxes spares it all but a few of the solids.",
    view: View::Orbit {
        start: camera([0.0, 1.5, 0.0], 22.5, 0.4, 0.42),
        rate: 0.04,
    },
    seconds: 12.0,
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
/// Every how many rays one counts the boxes and solids it is tested against.
const COUNTED: usize = 61;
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
    scene: SensorScene,
    model: Model,
    state: State,
    caster: Raycaster,
    time: f64,
    hits: Vec<RayHit>,
    probe: usize,
    /// Time, and boxes and solids tested per ray.
    history: Vec<[f64; 3]>,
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
    let engine = Engine::new_gpu()?;
    let scene = SensorScene::from_model(&engine, &model, Default::default())?;
    let state = model.state()?;
    let caster = Raycaster::new(&engine, RAYS as u32)?;
    let mut storm = Storm {
        orbiters,
        solids,
        engine,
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
        let some = |all: &[Vec3]| all.iter().copied().step_by(COUNTED).collect::<Vec<_>>();
        let tests = self.caster.count_scene_tests(
            &self.engine,
            &self.scene,
            &self.state,
            &some(&origins),
            &some(&directions),
            RANGE,
        )?;
        let mean =
            |k: usize| tests.iter().map(|t| f64::from(t[k])).sum::<f64>() / tests.len() as f64;
        self.history.push([self.time, mean(0), mean(1)]);
        self.hits = self.caster.cast_scene(
            &self.engine,
            &self.scene,
            &self.state,
            &origins,
            &directions,
            RANGE,
        )?;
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
    fn sheet(&self) -> Panel {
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

        let area = Area(70, 760, 828, 160);
        let top = self.history.iter().map(|h| h[1]).fold(0.0, f64::max);
        let step = [10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
            .into_iter()
            .find(|s| 2.8 * s >= top)
            .unwrap_or(1000.0);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (0.0, 3.0 * step),
            x_ticks: &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            y_ticks: &[0.0, step, 2.0 * step],
        };
        let map = sheet.axes(area, &axes);
        for (k, colour) in [(1, palette::TEAL), (2, palette::AMBER)] {
            let line = self.history.iter().map(|h| (h[0], h[k]));
            sheet.curve(area, &map, line, 3.0, colour);
        }
        sheet.text(
            70,
            726,
            "boxes of the search tree tested per ray",
            palette::TEAL,
        );
        sheet.text(560, 726, "solids tested per ray", palette::AMBER);
        sheet.into_panel("the scene as the rays see it, a million a frame")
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
        let [_, boxes, solids] = self.history.last().copied().unwrap_or_default();
        canvas.text(format!("solids                 {:8}", self.solids.len()));
        canvas.text(format!("rays a frame           {RAYS:8}"));
        canvas.text(format!("boxes tested per ray   {boxes:8.0}"));
        canvas.text(format!("solids tested per ray  {solids:8.1}"));
        canvas.text(format!(
            "hits                   {:8.0} %",
            100.0 * self.hit_share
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
            Check::at_most(
                "most boxes tested per ray, against testing every solid",
                self.history.iter().map(|h| h[1]).fold(0.0, f64::max),
                self.model.shape_count as f64,
                "",
            ),
            Check::at_most("worst range error", 1000.0 * self.range_error, 1.0, "mm"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use molla_sensors::{SceneRebuildPolicy, SceneTree};

    /// The planet, the ground and all orbiters as one model.
    fn storm(orbiters: &[Orbiter]) -> molla_sim::Model {
        let mut b = ModelBuilder::new();
        for (pose, shape) in [
            (
                Transform::from_translation(-Vec3::Y * 0.5),
                Shape::Box(Vec3::new(14.0, 0.5, 14.0)),
            ),
            (Transform::from_translation(HUB), Shape::Ball(PLANET)),
        ] {
            add(&mut b, BodyId::NONE, pose, shape).unwrap();
        }
        for o in orbiters {
            let body = b.add_body(BodyParams::new().with_pose(o.pose(0.0)));
            add(&mut b, body, Transform::IDENTITY, o.shape).unwrap();
        }
        b.build().unwrap()
    }

    /// Time per picture over the film, two queries a frame as in the scene, through the tree in
    /// halves and the one cut at gaps. Fixed before the first run: the new tree takes at most 1.05
    /// of the time, and every hit is the same bit for bit.
    #[test]
    #[ignore = "requires GPU; measures times"]
    fn time_per_picture_with_a_tree_cut_at_gaps() {
        let orbiters = orbiters();
        let model = storm(&orbiters);
        let engine = Engine::new_gpu().unwrap();
        let device = engine.device().unwrap();
        let wait = || {
            let poll = gpu_api::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(60)),
            };
            device.poll(poll).unwrap();
        };
        let mut state = model.state().unwrap();
        let scene = SensorScene::from_model(&engine, &model, Default::default()).unwrap();
        let mut casters = [SceneTree::Halves, SceneTree::Gaps].map(|tree| {
            let mut caster = Raycaster::new(&engine, RAYS as u32).unwrap();
            let policy = SceneRebuildPolicy {
                tree,
                ..Default::default()
            };
            caster.set_scene_rebuild_policy(policy).unwrap();
            caster
        });
        let mut times = [Vec::new(), Vec::new()];
        for frame in 0..=360 {
            let time = f64::from(frame) / 30.0;
            let bodies = state.body_q.host_mut().unwrap();
            for (body, o) in bodies.iter_mut().zip(&orbiters) {
                *body = o.pose(time);
            }
            state
                .upload_to_device(device, engine.queue().unwrap())
                .unwrap();
            wait();
            let (origins, directions) = rays(time);
            for turn in 0..2 {
                let k = (turn + frame as usize) % 2;
                let clock = std::time::Instant::now();
                for _ in 0..2 {
                    casters[k]
                        .dispatch_scene(&engine, &scene, &state, &origins, &directions, RANGE)
                        .unwrap();
                }
                wait();
                // The first frame also builds the pipelines.
                if frame > 0 {
                    times[k].push(clock.elapsed().as_secs_f64());
                }
            }
            if frame % 60 != 0 {
                continue;
            }
            let [today, new] = casters.each_mut().map(|c| {
                c.cast_scene(&engine, &scene, &state, &origins, &directions, RANGE)
                    .unwrap()
            });
            for (ray, (a, b)) in today.iter().zip(&new).enumerate() {
                let bits = |h: &molla_sensors::RayHit| {
                    let (p, n) = (h.point, h.normal);
                    [h.t, p.x, p.y, p.z, n.x, n.y, n.z].map(f64::to_bits)
                };
                assert_eq!(a.shape_id, b.shape_id, "frame {frame}, ray {ray}");
                assert_eq!(bits(a), bits(b), "frame {frame}, ray {ray}");
            }
        }
        let mean = |t: &[f64]| 1e3 * t.iter().sum::<f64>() / t.len() as f64;
        let (today, new) = (mean(&times[0]), mean(&times[1]));
        println!("raycast_storm: {today:.3} ms per picture in halves, {new:.3} cut at gaps");
        assert!(new <= 1.05 * today, "{:.2} of the time", new / today);
    }

    /// Tests per ray over the film for several ways to keep the hierarchy, two queries a frame as
    /// in the scene. Prints a table.
    #[test]
    #[ignore = "requires GPU; prints measurements"]
    fn tests_per_ray_over_time() {
        let orbiters = orbiters();
        let model = storm(&orbiters);
        let engine = Engine::new_gpu().unwrap();
        let every = |interval, quality_ratio_percent| SceneRebuildPolicy {
            interval,
            quality_ratio_percent,
            ..Default::default()
        };
        let gaps = |interval| SceneRebuildPolicy {
            tree: SceneTree::Gaps,
            ..every(interval, None)
        };
        println!("boxes per ray at 0, 0.5, 1, 1.5, 2, 6, 12 s | mean, most | shapes per ray, mean");
        for (name, policy) in [
            ("refit only", every(0, None)),
            ("once", every(u32::MAX, None)),
            ("every 64", every(64, None)),
            ("every 16", every(16, None)),
            ("every 4", every(4, None)),
            ("every query", every(1, None)),
            ("cost + 50 %", every(1, Some(150))),
            ("cost + 25 %", every(1, Some(125))),
            ("cost + 10 %", every(1, Some(110))),
            ("gaps, every 64", gaps(64)),
            ("gaps, every query", gaps(1)),
        ] {
            let mut state = model.state().unwrap();
            let scene = SensorScene::from_model(&engine, &model, Default::default()).unwrap();
            let mut caster = Raycaster::new(&engine, RAYS as u32 / 61 + 1).unwrap();
            caster.set_scene_rebuild_policy(policy).unwrap();
            let (mut boxes, mut shapes) = (Vec::new(), Vec::new());
            for frame in 0..=360 {
                let time = f64::from(frame) / 30.0;
                let bodies = state.body_q.host_mut().unwrap();
                for (i, o) in orbiters.iter().enumerate() {
                    bodies[i] = o.pose(time);
                }
                state
                    .upload_to_device(engine.device().unwrap(), engine.queue().unwrap())
                    .unwrap();
                let (origins, directions) = rays(time);
                let some = |all: Vec<Vec3>| all.into_iter().step_by(61).collect::<Vec<_>>();
                let (origins, directions) = (some(origins), some(directions));
                for _ in 0..2 {
                    let tests = caster
                        .count_scene_tests(&engine, &scene, &state, &origins, &directions, RANGE)
                        .unwrap();
                    let mean = |k: usize| {
                        tests.iter().map(|t| f64::from(t[k])).sum::<f64>() / tests.len() as f64
                    };
                    boxes.push(mean(0));
                    shapes.push(mean(1));
                }
            }
            let at: Vec<String> = [0, 15, 30, 45, 60, 180, 360]
                .map(|frame| format!("{:7.1}", boxes[2 * frame]))
                .to_vec();
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            let most = boxes.iter().copied().fold(0.0, f64::max);
            println!(
                "{name:12} {} | {:7.1} {most:7.1} | {:5.1}",
                at.join(" "),
                mean(&boxes),
                mean(&shapes)
            );
        }
    }
}
