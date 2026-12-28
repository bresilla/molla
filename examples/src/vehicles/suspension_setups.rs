use crate::harness::look::Tag;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::sprung_buggy as buggy;
use crate::harness::{outdoor, tone};
use molla_sim::Heightfield;
use molla_sim::runtime::ColliderDesc;
use molla_solvers::vehicle::{Ride, Vehicle, VehicleInput};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "suspension_setups",
    about: "The same car three times: with weak dampers, with well chosen ones and with far too strong ones.",
    look_for: "weak dampers let the body rock on after every bump, strong ones pass each ripple on to it; only the middle car stays calm. Weak dampers push the driver least on average, but then the springs hit their stops.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 8.82, 1.0, 0.34)),
    seconds: 18.6,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const STEP: f64 = 1.0 / 240.0;
const SPEED: f64 = 6.0;
const START: f64 = -4.0;
/// Middle of the lanes of the three cars (m).
const LANES: [f64; 3] = [-2.0, 0.0, 2.0];
const COURSE: f64 = 140.0;
const CELL: f64 = 0.08;
const LANE: f64 = 8.0;
/// Starts of the single bumps, with their height and length (m).
const BUMPS: [f64; 2] = [3.0, 10.0];
const BUMP: [f64; 2] = [0.08, 1.2];
/// Start, wave length, height and number of the ripples.
const RIPPLES: [f64; 4] = [19.0, 0.6, 0.024, 14.0];
/// Start, length and height of the ramp that ends in a drop.
const RAMP: [f64; 3] = [34.0, 3.5, 0.3];
const NAMES: [&str; 3] = ["weak", "well chosen", "too strong"];
const COLOURS: [Color32; 3] = [palette::CORAL, palette::LIME, palette::VIOLET];
const RATIOS: [f64; 3] = [0.06, 0.35, 2.2];

/// Seconds of the run that the film shows slowly: the first bump and the drop.
const SLOW: [[f64; 2]; 2] = [[0.8, 1.7], [6.5, 7.6]];
const SLOWER: f64 = 4.0;
/// Time over which the speed changes, half a second to a second of the film (s).
const EASE: f64 = 0.4;
/// End of the run (s).
const END: f64 = 10.6;
/// Seconds in which the camera draws back to all three cars, and in which it returns.
const PULL_BACK: [f64; 2] = [2.3, 3.7];
const COME_BACK: [f64; 2] = [4.7, 6.1];
const LEAVE: [f64; 2] = [8.0, 9.4];
/// Distance, yaw and pitch of the close camera.
const CLOSE: [f64; 3] = [8.295, 1.12, 0.2];

struct Car {
    vehicle: Vehicle,
    /// Time and height of the body over the front axle, against rest, for every frame.
    heights: Vec<[f64; 2]>,
    /// Time and vertical acceleration of the body.
    shakes: Vec<[f64; 2]>,
    /// Vertical acceleration in the last step.
    shake: f64,
    /// Largest and summed vertical acceleration, and the number of values.
    push: [f64; 3],
    /// Squared vertical acceleration over the ripples.
    ripple: [f64; 2],
    /// Greatest height of the nose off rest in the last second of the film.
    late: f64,
    /// Time at which a wheel last pressed its spring onto the upper stop.
    struck: Option<f64>,
    /// Largest force of an upper stop (N).
    blow: f64,
    gap: f64,
    lowest_up: f64,
}

struct Setups {
    world: RigidWorld,
    field: Heightfield,
    cars: Vec<Car>,
    time: f64,
}

/// From 0 to 1 over the stretch `ends`, without a jerk.
fn ease(x: f64, ends: [f64; 2]) -> f64 {
    let s = ((x - ends[0]) / (ends[1] - ends[0])).clamp(0.0, 1.0);
    s.powi(3) * (10.0 + s * (6.0 * s - 15.0))
}

fn terrain(x: f64) -> f64 {
    let hump = |s: f64| {
        if (0.0..1.0).contains(&s) {
            0.5 - 0.5 * (TAU * s).cos()
        } else {
            0.0
        }
    };
    let mut h = 0.0;
    for b in BUMPS {
        h += BUMP[0] * hump((x - b) / BUMP[1]);
    }
    let [start, wave, height, count] = RIPPLES;
    let s = (x - start) / wave;
    if (0.0..count).contains(&s) {
        h += height * hump(s.fract());
    }
    let [start, length, height] = RAMP;
    let s = (x - start) / length;
    if (0.0..1.0).contains(&s) {
        h += height * s;
    }
    h
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(setups()?))
}

fn setups() -> Result<Setups> {
    let mut world = RigidWorld::new()?;
    let (nx, nz) = ((COURSE / CELL) as usize + 1, 3);
    let row = |_| (0..nx).map(|i| terrain(COURSE * (i as f64 / (nx - 1) as f64 - 0.5)));
    let heights = (0..nz).flat_map(row).collect();
    let field = Heightfield::from_scaled(nz, nx, heights, Vec3::new(COURSE, 1.0, LANE))?;
    let mut ground = ColliderDesc::new(ColliderGeometry::Heightfield(field.clone()));
    ground.friction = 1.0;
    let ground = world.scene.insert_collider(ground)?;
    world.wheels.register_ground(&world.scene, ground, None)?;
    let mut cars = Vec::new();
    for (lane, damping_ratio) in LANES.into_iter().zip(RATIOS) {
        let ride = Ride {
            frequency: 1.4,
            damping_ratio,
            travel: [0.11, 0.11],
        };
        let spec = buggy::spec(ride, buggy::Rear::TrailingArms, None);
        let vehicle = buggy::insert(&mut world, &spec, Vec3::new(START, 0.0, lane))?;
        buggy::launch(&mut world, &vehicle, SPEED)?;
        cars.push(Car {
            vehicle,
            heights: Vec::new(),
            shakes: Vec::new(),
            shake: 0.0,
            push: [0.0; 3],
            ripple: [0.0; 2],
            late: 0.0,
            struck: None,
            blow: 0.0,
            gap: 0.0,
            lowest_up: 1.0,
        });
    }
    Ok(Setups {
        world,
        field,
        cars,
        time: 0.0,
    })
}

/// Pedals and steering that hold the speed and the lane.
fn driver(world: &RigidWorld, car: &Vehicle, lane: f64) -> Result<VehicleInput> {
    let pose = buggy::pose(world, car);
    let speed = match car.chassis() {
        Some(body) => world.scene.body_velocity(body)?.linear.x,
        None => 0.0,
    };
    let heading = pose.rotation * Vec3::X;
    let yaw = (-heading.z).atan2(heading.x);
    Ok(VehicleInput {
        throttle: (0.12 + 0.6 * (SPEED - speed)).clamp(0.0, 1.0),
        steer: (0.15 * (pose.position.z - lane) - 0.9 * yaw).clamp(-0.2, 0.2),
        ..Default::default()
    })
}

impl Setups {
    fn middle(&self) -> f64 {
        let at = |car: &Car| buggy::pose(&self.world, &car.vehicle).position.x;
        self.cars.iter().map(at).sum::<f64>() / self.cars.len() as f64
    }

    fn draw_ground(&self, canvas: &mut Canvas, middle: f64) {
        let first = |x: f64| ((x + 0.5 * COURSE) / CELL).max(0.0) as u32;
        let last = self.field.nx as u32 - 1;
        let shown = first(middle - 22.0)..first(middle + 22.0).min(last);
        for i in shown.clone() {
            for j in 0..self.field.nz as u32 - 1 {
                let Some(cells) = self.field.cell_triangles(i, j) else {
                    continue;
                };
                for t in cells {
                    let raised = t.iter().any(|p| p.y > 2e-3);
                    let colour = if raised {
                        palette::AMBER
                    } else {
                        outdoor::TILE
                    };
                    outdoor::slab(canvas, t, colour);
                }
            }
        }
        outdoor::tiled(canvas, |canvas| {
            for i in shown {
                let x = -0.5 * COURSE + f64::from(i) * CELL;
                let (a, b) = (terrain(x), terrain(x + CELL));
                if a.max(b) < 1e-4 {
                    continue;
                }
                for z in [-0.5 * LANE, 0.5 * LANE] {
                    let at = |x: f64, y: f64| Vec3::new(x, y, z);
                    let bank = [at(x, a), at(x + CELL, b), at(x + CELL, 0.0), at(x, 0.0)];
                    canvas.quad(bank, Vec3::new(x, 0.0, 0.0), palette::AMBER);
                }
            }
        });
    }

    fn sheet(&self) -> Panel {
        let (width, height) = (620, 990);
        let mut sheet = Sheet::new(width, height).with_letters(21.0);
        let areas = [Area(62, 50, 530, 290), Area(62, 456, 530, 290)];
        let from = (self.time - 6.0).max(0.0);
        let first = from.ceil() as usize;
        let seconds: Vec<f64> = (first..first + 7).map(|s| s as f64).collect();
        let shown = seconds.partition_point(|s| *s <= from + 6.0);
        let ranges: [(f64, f64, &[f64]); 2] = [
            (-200.0, 500.0, &[-200.0, 0.0, 200.0, 400.0]),
            (-30.0, 30.0, &[-30.0, -15.0, 0.0, 15.0, 30.0]),
        ];
        for (k, (area, (low, high, y_ticks))) in areas.into_iter().zip(ranges).enumerate() {
            let axes = Axes {
                x: (from, from + 6.0),
                y: (low, high),
                x_ticks: &seconds[..shown],
                y_ticks,
            };
            let map = sheet.axes(area, &axes);
            for (car, colour) in self.cars.iter().zip(COLOURS) {
                let trace = [&car.heights, &car.shakes][k];
                let start = trace.partition_point(|p| p[0] < from);
                let points = trace[start..].iter().map(|p| (p[0], p[1]));
                sheet.curve(area, &map, points, 3.5, colour);
            }
        }
        sheet.text(62, 14, "nose up or down, mm", tone::INK);
        sheet.text(62, 420, "push on the driver, m/s2", tone::INK);
        sheet.text(450, 372, "time, s", tone::INK);
        sheet.text(450, 778, "time, s", tone::INK);
        sheet.text(62, 812, "dampers", tone::INK);
        sheet.text(330, 812, "peak", tone::INK);
        sheet.text(470, 812, "mean", tone::INK);
        for (i, (car, colour)) in self.cars.iter().zip(COLOURS).enumerate() {
            let y = 844 + 32 * i;
            let [peak, sum, count] = car.push;
            sheet.text(62, y, NAMES[i], colour);
            sheet.text(330, y, format!("{peak:4.1}"), colour);
            sheet.text(470, y, format!("{:4.2}", sum / count.max(1.0)), colour);
            if car.struck.is_some_and(|t| self.time - t < 0.5) {
                let line = format!("{}: springs hit their stops", NAMES[i]);
                sheet.text(62, 948, line, colour);
            }
        }
        sheet.into_panel("One car, three set-ups")
    }

    fn shake(&self, i: usize) -> f64 {
        let [sum, count] = self.cars[i].ripple;
        (sum / count.max(1.0)).sqrt()
    }
}

impl Scene for Setups {
    fn slowdown(&self) -> f64 {
        let slow =
            SLOW.map(|[a, b]| ease(self.time, [a - EASE, a]) - ease(self.time, [b, b + EASE]));
        SLOWER.powf(slow.iter().sum())
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (dt / STEP).round().max(1.0) as usize;
        let h = dt / steps as f64;
        let climb = |world: &RigidWorld, car: &Car| match car.vehicle.chassis() {
            Some(body) => world.scene.body_velocity(body).map_or(0.0, |v| v.linear.y),
            None => 0.0,
        };
        let [start, wave, _, count] = RIPPLES;
        for _ in 0..steps {
            let before: Vec<f64> = self.cars.iter().map(|c| climb(&self.world, c)).collect();
            for (car, lane) in self.cars.iter_mut().zip(LANES) {
                let input = driver(&self.world, &car.vehicle, lane)?;
                car.vehicle.apply(&mut self.world, input, h)?;
            }
            let cars = &mut self.cars;
            self.world.step_with_forces(
                h,
                |_, _| false,
                |_, state, sub, wrenches| {
                    for car in cars.iter_mut() {
                        car.vehicle.drive(state, sub, wrenches)?;
                    }
                    Ok(())
                },
            )?;
            self.time += h;
            for (car, before) in self.cars.iter_mut().zip(before) {
                let shake = (climb(&self.world, car) - before) / h;
                let [peak, sum, values] = car.push;
                car.push = [peak.max(shake.abs()), sum + shake.abs(), values + 1.0];
                car.shake = shake;
                for corner in car.vehicle.axles().iter().flat_map(|a| &a.corners) {
                    let r = corner.reading(&self.world)?;
                    if r.stop_force > 0.0 {
                        car.struck = Some(self.time);
                        car.blow = car.blow.max(r.stop_force);
                    }
                }
                let x = buggy::pose(&self.world, &car.vehicle).position.x;
                if (start + 1.5..start + wave * count).contains(&x) {
                    car.ripple[0] += shake * shake;
                    car.ripple[1] += 1.0;
                }
            }
        }
        for car in &mut self.cars {
            let pose = buggy::pose(&self.world, &car.vehicle);
            let nose = pose.transform_point(Vec3::X * buggy::FRONT);
            let height = nose.y - buggy::rest_height();
            car.heights.push([self.time, 1e3 * height]);
            car.shakes.push([self.time, car.shake]);
            if self.time > END - 1.0 {
                car.late = car.late.max(height.abs());
            }
            car.lowest_up = car.lowest_up.min((pose.rotation * Vec3::Y).y);
            for axle in car.vehicle.axles() {
                for corner in &axle.corners {
                    car.gap = car.gap.max(corner.reading(&self.world)?.gap);
                }
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        canvas.side = Some(0.34);
        let middle = self.middle();
        self.draw_ground(canvas, middle);
        canvas.hero(|canvas| {
            for (car, colour) in self.cars.iter().zip(COLOURS) {
                buggy::draw(canvas, &self.world, &car.vehicle, colour);
            }
        });
        for (car, word) in self.cars.iter().zip(NAMES) {
            let pose = buggy::pose(&self.world, &car.vehicle);
            canvas.tags.push(Tag {
                place: pose.transform_point(Vec3::new(-0.55, 0.95, 0.0)),
                word: word.into(),
                strength: 1.0,
            });
        }
        let wide = ease(self.time, PULL_BACK) - ease(self.time, COME_BACK) + ease(self.time, LEAVE);
        canvas.focus = Some(Vec3::new(middle + 1.0, 0.4, 0.0));
        if let View::Fixed(view) = SPEC.view {
            let [distance, yaw, pitch] = CLOSE;
            canvas.camera = Some(crate::render::draw::Camera {
                distance: distance + (view.distance - distance) * wide,
                yaw: yaw + (view.yaw - yaw) * wide,
                pitch: pitch + (view.pitch - pitch) * wide,
                ..view
            });
        }
        canvas.panel_with(|| self.sheet());
        canvas.reserve(["four times slower"]);
        canvas.text(if self.slowdown() > 0.5 * SLOWER {
            "four times slower"
        } else {
            "real speed"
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
        let worst = |f: fn(&Car) -> f64| self.cars.iter().map(f).fold(0.0, f64::max);
        let right = self.shake(1);
        vec![
            Check::at_most(
                "closing gap of the linkages",
                1e3 * worst(|c| c.gap),
                0.05,
                "mm",
            ),
            Check::at_most(
                "lean or pitch of a car",
                worst(|c| c.lowest_up.clamp(-1.0, 1.0).acos()).to_degrees(),
                15.0,
                "deg",
            ),
            Check::at_least(
                "blow of a stop with weak dampers",
                1e-3 * self.cars[0].blow,
                3.0,
                "kN",
            ),
            Check::at_most(
                "blow of a stop with well chosen dampers",
                1e-3 * self.cars[1].blow,
                0.0,
                "kN",
            ),
            Check::at_least(
                "shaking on ripples, too strong over well chosen",
                self.shake(2) / right.max(1e-9),
                1.5,
                "",
            ),
            Check::at_least(
                "body motion at the end, weak over well chosen",
                self.cars[0].late / self.cars[1].late.max(1e-9),
                3.0,
                "",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::run::rehearse;
    use eframe::egui::{Pos2, Rect, pos2, vec2};

    #[test]
    fn the_camera_glides_and_shows_all_cars_and_words() {
        let mut scene = setups().unwrap();
        let mut margin = (f32::INFINITY, 0.0);
        let mut covered: Vec<f64> = Vec::new();
        let path = rehearse(&SPEC, &mut scene, |_, canvas, camera, time| {
            let picture = pos2(1920.0 * canvas.view_share(), 1080.0);
            let picture = Rect::from_min_max(Pos2::ZERO, picture);
            let words = canvas.tags.iter().map(|tag| {
                let size = vec2(19.0 * tag.word.len() as f32, 40.0);
                Rect::from_center_size(camera.project(tag.place, picture).0, size)
            });
            let words: Vec<Rect> = words.collect();
            let corners = canvas.heroes.iter().cloned().flatten();
            for p in corners.flat_map(|i| canvas.triangles[i].p) {
                let at = camera.project(p, picture).0;
                let low = at.x.min(at.y - 145.0);
                let high = (picture.max.x - at.x).min(picture.max.y - at.y);
                if low.min(high) < margin.0 {
                    margin = (low.min(high), time);
                }
                if words.iter().any(|w| w.contains(at)) && covered.last() != Some(&time) {
                    covered.push(time);
                }
            }
        });
        println!("{}", path.report());
        println!("least margin {:.0} px at {:.2} s", margin.0, margin.1);
        println!("words on cars in {} frames: {covered:?}", covered.len());
        println!("run ends at {:.2} s", scene.time);
        assert!(!path.report().contains("WARNING"), "{}", path.report());
        assert!(margin.0 > 0.0, "{margin:?}");
        assert!(covered.is_empty());
        assert!((scene.time - END).abs() < 0.1);
    }
}
