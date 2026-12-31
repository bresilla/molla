use crate::harness::buggy::{self, Build, Car, Cargo, Engine, Offroad, Pedals};
use crate::harness::follow::Film;
use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, Sand, seeds};
use crate::render::draw::Camera;
use crate::render::studio::WET;
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, Variation};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "mud_stuck",
    about: "Two equal cars drive into wet clay. The empty one gets through, the loaded one digs in.",
    look_for: "the loaded car sinks onto its belly and stands still while its rear wheels keep turning. At full gas they throw some mud, then turn in the hollow they have cut.",
    view: View::Fixed(camera([1.1, 0.5, 2.9], 6.2, 0.3, 0.33)),
    seconds: 11.0,
    limits: Limits {
        budget: 2400.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const LENGTH: f64 = 7.4;
const WIDTH: f64 = 4.4;
const CELL: f32 = 0.04;
const BED: f64 = 0.54;
/// Strength of the wet clay (Pa), chosen within what is called very soft, not measured.
const STRENGTH: f32 = 5000.0;
/// Density of the wet clay (kg/m^3).
const DENSITY: f32 = 1750.0;
const SLAB: f64 = 6.0;
/// Slope of the pit's ends (rad).
const SLOPE: f64 = 0.35;
/// Rim speeds the drivers ask for (m/s): on the slab, the empty car in the pit, and the loaded one
/// at full gas.
const CRAWL: f64 = 3.0;
const DRIVE: f64 = 8.0;
const FULL: f64 = 11.0;
/// What the driver of the loaded car asks for until it is stuck, and between bursts of full gas (m/s).
const EASY: [f64; 2] = [4.0, 1.0];
/// First burst, length of each and time from one to the next (s).
const BURSTS: [f64; 3] = [5.0, 1.2, 2.2];
/// Height of the belly above firm ground (m): wheels dug in deeper no longer carry the car.
const CLEARANCE: f64 = 0.2;
/// Thickness of the side walls (m).
const WALL: f64 = 0.15;
const LANES: [f64; 2] = [1.1, 3.3];
/// Colours of the top 8 cm and of the same clay below, to show what is dug up.
const MUD: [Color32; 2] = [
    Color32::from_rgb(66, 44, 30),
    Color32::from_rgb(122, 74, 42),
];
const EMPTY: Build = Build {
    mass: 560.0,
    centre: Vec3::new(0.0, 0.05, 0.0),
    cargo: None,
    driven: [false, true],
    differentials: true,
    engine: Engine {
        torque: 200.0,
        power: 110e3,
        ratio: 16.7,
    },
    lugs: Some((10, 0.045)),
    ride: 0.1,
    travel: [-0.12, 0.1],
    paint: Color32::from_rgb(150, 222, 96),
};

/// What the loaded car did after it stopped.
#[derive(Default)]
struct Stuck {
    /// Time and place where it stopped (s, m), and how deep the rear wheels stood (m).
    at: Option<(f64, f64, f64)>,
    /// Path of the rear rims against the mud since then (m).
    turned: f64,
    /// Path of one rear rim against the other since then (m).
    apart: f64,
    /// Share of the weight on the belly over the last frame.
    belly: f64,
    /// Torque of the clay on the rear wheels since then over time (N m s), before and during full gas:
    /// measured, from its strength and from its inertia.
    churning: [[f64; 3]; 2],
    /// Mud that flew back behind the left and the right rear wheel in the first second of full gas (kg).
    thrown: [f64; 2],
    /// The same in every tenth of a second since it stopped.
    sides: Vec<[f64; 2]>,
}

struct Mud {
    ride: Offroad,
    stuck: Stuck,
    /// Times, places of the loaded car and depths of its front wheels, which are not driven (s, m).
    past: Vec<(f64, f64, [f64; 2])>,
    /// Times and rim speeds of its left and right rear wheel (s, m/s).
    turning: Vec<(f64, [f64; 2])>,
    /// Mean torque of the clay on each rear wheel over the last frame (N m).
    mean: [Vec3; 2],
    film: Film,
    camera: Camera,
}

/// Very soft saturated clay, sheared too fast to drain: its strength does not grow with pressure.
fn clay() -> GranularMaterial {
    let strength = STRENGTH;
    GranularMaterial {
        density: DENSITY,
        youngs: 200.0 * strength,
        poisson: 0.42,
        friction_angle: 0.0,
        cohesion: strength,
        tensile_strength: strength,
        variation: Some(Variation::natural(0)),
        ..GranularMaterial::dry_sand()
    }
}

/// Slabs before and behind the pit, the slopes at its ends and its side walls: poses and half extents.
fn basin() -> Vec<(Transform, Vec3)> {
    let at = |x: f64, y: f64, z: f64| Transform::from_translation(Vec3::new(x, y, z));
    let middle = 0.5 * WIDTH;
    let slab = Vec3::new(0.5 * SLAB, 0.5 * BED, middle + WALL);
    let ramp = Vec3::new(0.5 * BED / SLOPE.sin(), 0.15, middle);
    let side = Vec3::new(0.5 * LENGTH, 0.5 * BED, 0.5 * WALL);
    let mut boxes = Vec::new();
    for (edge, way) in [(0.0, 1.0), (LENGTH, -1.0)] {
        boxes.push((at(edge - way * slab.x, slab.y, middle), slab));
        let turn = Quat::from_rotation_z(-way * SLOPE);
        let centre = Vec3::new(edge, BED, middle) + turn * Vec3::new(way * ramp.x, -ramp.y, 0.0);
        boxes.push((Transform::new(centre, turn), ramp));
    }
    for z in [-side.z, WIDTH + side.z] {
        boxes.push((at(0.5 * LENGTH, side.y, z), side));
    }
    boxes
}

fn build() -> Result<Box<dyn Scene>> {
    let (x, y, z) = (LENGTH as f32, BED as f32, WIDTH as f32);
    let low = [-1.2, 0.0, -0.6f32];
    let size = [x + 2.4, 2.0, z + 1.2].map(|s| (s / CELL).ceil() * CELL);
    let mut cfg = GranularConfig::new(low, std::array::from_fn(|a| low[a] + size[a]));
    cfg.cell_size = CELL;
    cfg.floor_friction = 0.8;
    cfg.wall_friction = 0.0;
    let spacing = cfg.particle_spacing();
    cfg.max_particles = (x * y * z / spacing.powi(3) * 1.05) as u32 + 4096;
    let mut sand = Sand::new(cfg, clay())?;
    let rise = SLOPE.tan();
    let grains = seeds([0.0; 3], [x, y, z], spacing, |p| {
        let floor = (BED - rise * p.x.min(LENGTH - p.x)) as f32;
        (p.y as f32 > floor + 0.25 * spacing).then_some(u32::from(p.y < BED - 0.08))
    });
    sand.world.spawn_particles(&grains)?;
    let boxes = basin();
    let walls: Vec<Collider> = boxes
        .iter()
        .map(|(pose, half)| {
            let half_extents = half.to_array().map(|v| v as f32);
            let at = pose.position.to_array().map(|v| v as f32);
            Collider::new(ColliderShape::Box { half_extents }, at)
                .with_rotation(pose.rotation.to_array().map(|v| v as f32))
                .with_friction(0.6)
        })
        .collect();
    sand.world.set_colliders(&walls)?;
    for _ in 0..15 {
        sand.world.step(1.0 / 60.0)?;
    }
    sand.read()?;
    let mut world = RigidWorld::new()?;
    let under = Transform::from_translation(Vec3::Y * -0.5);
    buggy::block(&mut world, under, Vec3::new(20.0, 0.5, 20.0))?;
    for (pose, half) in boxes {
        buggy::block(&mut world, pose, half)?;
    }
    let loaded = Build {
        cargo: Some(Cargo {
            mass: 900.0,
            at: Vec3::new(-0.75, 0.5, 0.0),
            half: Vec3::new(0.34, 0.22, 0.46),
        }),
        paint: Color32::from_rgb(255, 184, 91),
        ..EMPTY
    };
    let mut cars = Vec::new();
    for (build, lane) in [(loaded, LANES[1]), (EMPTY, LANES[0])] {
        let car = Car::new(&mut world, build, Vec3::new(-1.4, BED, lane))?;
        car.launch(&mut world, CRAWL)?;
        cars.push(car);
    }
    Ok(Box::new(Mud {
        ride: Offroad::new(sand, world, cars)?,
        stuck: Stuck::default(),
        past: Vec::new(),
        turning: Vec::new(),
        mean: [Vec3::ZERO; 2],
        film: Film::default(),
        camera: SPEC.view.at(0.0),
    }))
}

/// Torque on a wheel that turns in the clay while its lowest point is `deep`: the
/// strength over the buried part of tread and sides, as on the drum a shear vane cuts
/// out.
fn churning(deep: f64) -> f64 {
    let (rings, spokes) = (30, 120);
    let (dr, turn) = (buggy::RADIUS / f64::from(rings), TAU / f64::from(spokes));
    let around = |r: f64| {
        let depths = (0..spokes).map(|a| deep - buggy::RADIUS - r * (f64::from(a) * turn).cos());
        depths.filter(|&d| d > 0.0).count() as f64 * turn * r * r
    };
    let sides = (0..rings).map(|i| around((f64::from(i) + 0.5) * dr) * dr);
    f64::from(STRENGTH) * (around(buggy::RADIUS) * buggy::WIDTH + 2.0 * sides.sum::<f64>())
}

/// Torque that sets the mud between the lugs moving at the speed of the rim: its momentum per time.
/// That only a layer as high as the lugs is carried along is an assumption.
fn hurling(rim: f64) -> f64 {
    let (_, height) = EMPTY.lugs.unwrap_or_default();
    f64::from(DENSITY) * buggy::WIDTH * height * rim * rim * buggy::RADIUS
}

/// Whether the driver of the loaded car gives full gas: `None` in the pauses between bursts.
fn phase(time: f64) -> Option<bool> {
    let [first, length, every] = BURSTS;
    let since = time - first;
    if since < 0.0 {
        return Some(false);
    }
    (since % every < length).then_some(true)
}

impl Mud {
    fn rear(&self) -> f64 {
        let feet = self.ride.cars[0].feet(&self.ride.world);
        BED - 0.5 * (feet[2] + feet[3])
    }

    fn rim(&self) -> f64 {
        let [left, right] = self.rims();
        0.5 * (left + right)
    }

    /// Mud in flight through a gate behind the left and the right rear wheel of the loaded car (kg/s).
    fn flying(&self) -> [f64; 2] {
        let (car, world) = (&self.ride.cars[0], &self.ride.world);
        let gate = car.pose(world).position.x - 1.6;
        let long = 0.4;
        let sand = &self.ride.sand;
        let mut sum = [0.0; 2];
        for g in &sand.grains {
            let [x, y, z] = g.position.map(f64::from);
            let here = (x - gate).abs() < 0.5 * long && (z - LANES[1]).abs() < 1.2;
            if here && y > BED + 0.12 {
                sum[usize::from(z > LANES[1])] += f64::from(-g.velocity[0]).max(0.0);
            }
        }
        sum.map(|v| v * sand.grain_mass() / long)
    }

    /// Share of the thrown mud that one side threw while the other did not, 0 for twins.
    fn uneven(&self) -> f64 {
        let sides = &self.stuck.sides;
        let apart: f64 = sides.iter().map(|[a, b]| (a - b).abs()).sum();
        apart / sides.iter().flatten().sum::<f64>()
    }

    /// Rim speeds of the left and the right rear wheel of the loaded car (m/s).
    fn rims(&self) -> [f64; 2] {
        let (car, world) = (&self.ride.cars[0], &self.ride.world);
        [2, 3].map(|i| buggy::RADIUS * car.spin(world, &car.wheels[i]))
    }

    /// Room the loaded car took up along its way over the last four seconds (m).
    fn strayed(&self) -> f64 {
        let end = self.ride.time;
        let late = self.past.iter().filter(|(t, ..)| *t > end - 4.0);
        let (low, high) = late.fold((f64::MAX, f64::MIN), |(a, b), (_, x, _)| {
            (a.min(*x), b.max(*x))
        });
        high - low
    }

    /// How fast the front wheel that sinks most went down over the last second (m/s).
    fn sinking(&self) -> f64 {
        let Some((end, _, last)) = self.past.last() else {
            return f64::NAN;
        };
        let before = self.past.iter().find(|(t, ..)| *t > end - 1.0);
        let (start, _, first) = before.unwrap_or(&self.past[0]);
        let down = first.iter().zip(last).map(|(a, b)| (b - a) / (end - start));
        down.fold(f64::MIN, f64::max)
    }

    /// Rim speeds of the left and the right rear wheel, averaged over the last half second (m/s).
    fn steady_rims(&self) -> [f64; 2] {
        if self.turning.is_empty() {
            return self.rims();
        }
        let late = self.turning.iter().rev();
        let late: Vec<_> = late
            .take_while(|(t, _)| *t > self.ride.time - 0.5)
            .collect();
        [0, 1].map(|i| late.iter().map(|(_, v)| v[i]).sum::<f64>() / late.len() as f64)
    }

    fn watch(&mut self, dt: f64) {
        self.turning.push((self.ride.time, self.rims()));
        let flying = self.flying();
        let feet = self.ride.cars[0].feet(&self.ride.world);
        let (car, world) = (&self.ride.cars[0], &self.ride.world);
        let x = car.pose(world).position.x;
        self.past
            .push((self.ride.time, x, [BED - feet[0], BED - feet[1]]));
        let up = |i| self.ride.load(0, i).force.y;
        let (deep, rim) = (self.rear(), self.rim());
        let axle = car.pose(world).rotation * Vec3::Z;
        let drag = axle.dot(self.mean[0] + self.mean[1]);
        self.stuck.belly = up(4) / (9.81 * car.build.total_mass());
        if let Some((since, ..)) = self.stuck.at {
            let slot = ((self.ride.time - since) * 10.0) as usize;
            let sides = &mut self.stuck.sides;
            sides.resize(sides.len().max(slot + 1), [0.0; 2]);
            for (sum, flow) in sides[slot].iter_mut().zip(flying) {
                *sum += flow * dt;
            }
            self.stuck.apart += (self.rims()[0] - self.rims()[1]).abs() * dt;
            self.stuck.turned += rim * dt;
            if self.ride.time - dt < BURSTS[0] + 1.0 {
                for (sum, flow) in self.stuck.thrown.iter_mut().zip(flying) {
                    *sum += flow * dt;
                }
            }
            if let Some(fast) = phase(self.ride.time - dt) {
                let sum = &mut self.stuck.churning[usize::from(fast)];
                sum[0] += dt * drag;
                sum[1] += dt * 2.0 * churning(deep);
                sum[2] += dt * 2.0 * hurling(rim);
            }
        } else if x > 1.0 && car.velocity(world).x < 0.05 {
            self.stuck.at = Some((self.ride.time, x, deep));
        }
    }

    /// Camera the film goes to: both cars from the side, then from behind at an angle to the right
    /// rear wheel of the loaded one.
    fn view(&self) -> Camera {
        let p = self.ride.cars[0].pose(&self.ride.world).position;
        let ease = |from: f64, to: f64| {
            let u = ((self.ride.time - from) / (to - from)).clamp(0.0, 1.0);
            u * u * (3.0 - 2.0 * u)
        };
        let (behind, near) = (ease(0.0, 4.5), ease(3.8, 7.5));
        let mix = |v: [f64; 3]| {
            let far = v[0] + behind * (v[1] - v[0]);
            far + near * (v[2] - far)
        };
        let x = p.x.max(0.6);
        let aim = [
            x + mix([0.5, -0.5, -0.85]),
            mix([0.5, BED + 0.2, BED + 0.34]),
            p.z + mix([-0.4, 0.4, 0.65]),
        ];
        let distance = mix([6.2f64, 3.8, 3.3].map(f64::ln)).exp();
        camera(
            aim,
            distance,
            mix([0.3, -0.5, -0.5]),
            mix([0.33, 0.4, 0.36]),
        )
    }
}

impl Scene for Mud {
    fn step(&mut self, dt: f64) -> Result<()> {
        let mean = &mut self.mean;
        *mean = [Vec3::ZERO; 2];
        self.ride.step(
            dt,
            |ride, i| {
                let x = ride.cars[i].pose(&ride.world).position.x;
                let there = x > LENGTH + 1.3;
                let rim = match i {
                    _ if x < 0.0 => CRAWL,
                    0 => match phase(ride.time) {
                        Some(true) => FULL,
                        Some(false) => EASY[0],
                        None => EASY[1],
                    },
                    _ => DRIVE,
                };
                Pedals {
                    gas: (!there).then_some(rim),
                    brake: if there { [300.0; 2] } else { [0.0; 2] },
                    steer: 0.0,
                }
            },
            |ride, h| {
                for (i, mean) in mean.iter_mut().enumerate() {
                    *mean += ride.load(0, 2 + i).torque * h / dt;
                }
            },
        )?;
        self.watch(dt);
        self.camera = self.film.step(0, self.view(), dt);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        canvas.camera = Some(self.camera);
        let world = &self.ride.world;
        let mut solid = basin();
        solid.extend(self.ride.cars.iter().map(|c| c.belly_box(world)));
        canvas.ground(|canvas| {
            let mut slab = |a: Vec3, b: Vec3, color| {
                let at = Transform::from_translation(0.5 * (a + b));
                canvas.cuboid(at, 0.5 * (b - a), color);
            };
            for z in [-WALL, WIDTH] {
                slab(
                    Vec3::new(0.0, 0.0, z),
                    Vec3::new(LENGTH, BED, z + WALL),
                    palette::SKY,
                );
            }
            outdoor::tiled(canvas, |canvas| {
                for x in [-SLAB, LENGTH] {
                    let half = Vec3::new(0.5 * SLAB, 0.5 * BED, 0.5 * WIDTH + WALL);
                    let at = Vec3::new(x + half.x, half.y, 0.5 * WIDTH);
                    canvas.cuboid(Transform::from_translation(at), half, outdoor::TILE);
                }
            });
            let first = canvas.grains.len();
            self.ride.sand.draw_grains(
                canvas,
                GrainView {
                    colors: &MUD,
                    hidden: &[[1, 0]],
                    solid: &solid,
                    detail: 8,
                    ..Default::default()
                },
            );
            for grain in &mut canvas.grains[first..] {
                grain.sides |= WET;
            }
        });
        canvas.hero(|canvas| {
            for car in &self.ride.cars {
                car.draw(world, canvas);
            }
        });
        let car = &self.ride.cars[0];
        let v = car.velocity(world).x;
        let [left, right] = self.steady_rims();
        let round = |v: f64| (v * 10.0).round() / 10.0 + 0.0;
        canvas.text(format!("loaded car drives  {:4.1} m/s", round(v)));
        canvas.text(format!("right rear wheel   {:4.1} m/s", round(right)));
        canvas.text(format!("left rear wheel    {:4.1} m/s", round(left)));
        canvas.text(format!(
            "rear wheels deep   {:4.0} cm",
            (100.0 * self.rear()).max(0.0)
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.ride.sand.finite(),
            energy: None,
            clearance: self.ride.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let (cars, world) = (&self.ride.cars, &self.ride.world);
        let x = cars[0].pose(world).position.x;
        let (since, place, deep) = self.stuck.at.unwrap_or((f64::NAN, f64::NAN, f64::NAN));
        let stuck_for = self.ride.time - since;
        let moved = x - place;
        let [fast, strength, inertia] = self.stuck.churning[1];
        vec![
            Check::at_least("time stuck", stuck_for, 5.0, "s"),
            Check::at_least(
                "rim speed while stuck",
                self.stuck.turned / stuck_for,
                1.5,
                "m/s",
            ),
            Check::at_least(
                "slip while stuck",
                1.0 - moved.abs() / self.stuck.turned,
                0.97,
                "",
            ),
            Check::at_most("moved in the last 4 s", self.strayed(), 0.01, "m"),
            Check::at_least("rear wheels dug in", self.rear(), CLEARANCE, "m"),
            Check::note("deeper than when it stopped", self.rear() - deep, "m"),
            Check::note(
                "mud thrown back in a second, left",
                self.stuck.thrown[0],
                "kg",
            ),
            Check::note(
                "mud thrown back in a second, right",
                self.stuck.thrown[1],
                "kg",
            ),
            Check::note("mud thrown by one side only", self.uneven(), ""),
            Check::note("rear rims run apart", self.stuck.apart / stuck_for, "m/s"),
            Check::at_most("front wheels sinking", self.sinking(), 1e-3, "m/s"),
            Check::at_least("weight on the belly", self.stuck.belly, 0.05, ""),
            Check::within(
                "slow churning torque by vane theory",
                self.stuck.churning[0][0] / self.stuck.churning[0][1] - 1.0,
                0.35,
                "",
            ),
            Check::note(
                "fast churning torque with inertia",
                fast / (strength + inertia) - 1.0,
                "",
            ),
            Check::at_least("clay left under the wheels", BED - self.rear(), 0.02, "m"),
            Check::at_least(
                "empty car gets to",
                cars[1].pose(world).position.x,
                LENGTH,
                "m",
            ),
        ]
    }
}
