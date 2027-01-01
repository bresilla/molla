use crate::harness::buggy::{self, Build, Car, Engine, Offroad, Pedals};
use crate::harness::follow::Film;
use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand, draw_tray};
use crate::render::draw::Camera;
use molla_granular::{GranularConfig, GranularMaterial, MaterialId};

pub const SPEC: Spec = Spec {
    name: "sand_drift",
    about: "A car comes fast into loose sand, breaks away at the rear and slides sideways to a halt.",
    look_for: "nothing sets the car's path: brakes and steering act on the wheels, and only the ground pushes back. The sliding wheels push up a wave of sand, plough furrows down to the brown layer and leave a bank on the outside.",
    view: View::Fixed(camera([0.6, 0.72, 3.4], 4.0, 1.2, 0.12)),
    seconds: 12.0,
    limits: Limits {
        budget: 2400.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const LENGTH: f64 = 6.0;
const WIDTH: f64 = 5.6;
const CELL: f32 = 0.035;
const BED: f64 = 0.32;
/// Thickness of the pale layer on top (m).
const PALE: f64 = 0.06;
const SLAB: f64 = 13.0;
const START: Vec3 = Vec3::new(-9.5, BED, 4.4);
const SPEED: f64 = 13.0;
const STEER: f64 = 0.4;
/// Torque of the hand brake on each rear wheel and of the foot brake on each front one (N m).
const BRAKES: [f64; 2] = [700.0, 500.0];
/// Times of the turn-in, the hand brake and the foot brake (s).
const TURN_IN: f64 = 0.05;
const HAND_BRAKE: f64 = 0.1;
const FOOT_BRAKE: f64 = 0.9;
/// Slowest film speed, and when it starts and stops (s).
const SLOW: f64 = 4.0;
const SLOWED: [f64; 2] = [0.7, 1.9];
/// Times at which the camera goes to the side and above the track (s).
const VIEWS: [f64; 2] = [1.75, 3.6];
const BUGGY: Build = Build {
    mass: 480.0,
    centre: Vec3::new(-0.12, 0.05, 0.0),
    cargo: None,
    driven: [false, true],
    differentials: false,
    engine: Engine {
        torque: 75.0,
        power: 45e3,
        ratio: 11.2,
    },
    lugs: None,
    ride: 0.16,
    travel: [-0.12, 0.1],
    paint: Color32::from_rgb(255, 112, 102),
};

/// What the sand did to the car from the moment all four wheels ran on it.
#[derive(Default)]
struct Slide {
    from: Option<Vec3>,
    /// Sum of the sand's push and the weight over time (N s).
    given: Vec3,
    /// Drag against the way the car goes, measured and by theory, over time (N s).
    drag: [f64; 2],
    /// Largest angle between nose and path (deg) and largest sideways speed (m/s).
    angle: f64,
    sideways: f64,
}

struct Drift {
    ride: Offroad,
    slide: Slide,
    film: Film,
    camera: Camera,
    /// Load of the sand over the last frame, as a share of the weight.
    carried: f64,
    /// Times and heights of the lowest points of the wheels after each frame (s, m).
    stand: Vec<(f64, [f64; 4])>,
}

fn build() -> Result<Box<dyn Scene>> {
    let (x, y, z) = (LENGTH as f32, BED as f32, WIDTH as f32);
    let mut cfg = GranularConfig::new([0.0; 3], [x, 1.8, z]);
    cfg.cell_size = CELL;
    cfg.floor_friction = 0.6;
    let spacing = cfg.particle_spacing();
    cfg.max_particles = (x * y * z / spacing.powi(3) * 1.05) as u32 + 4096;
    let mut sand = Sand::new(cfg, GranularMaterial::dry_sand())?;
    let top = y - PALE as f32;
    sand.world
        .spawn_box([0.0; 3], [x, top, z], MaterialId(0), 1, [0.0; 3])?;
    sand.world
        .spawn_box([0.0, top, 0.0], [x, y, z], MaterialId(0), 0, [0.0; 3])?;
    for _ in 0..15 {
        sand.world.step(1.0 / 60.0)?;
    }
    sand.read()?;
    let mut world = RigidWorld::new()?;
    let flat = |x: f64, y: f64| Transform::from_translation(Vec3::new(x, y, 0.5 * WIDTH));
    buggy::block(&mut world, flat(0.0, -0.5), Vec3::new(20.0, 0.5, 20.0))?;
    buggy::block(
        &mut world,
        flat(-0.5 * SLAB, 0.5 * BED),
        Vec3::new(0.5 * SLAB, 0.5 * BED, 0.5 * WIDTH),
    )?;
    let car = Car::new(&mut world, BUGGY, START)?;
    car.launch(&mut world, SPEED)?;
    Ok(Box::new(Drift {
        ride: Offroad::new(sand, world, vec![car])?,
        slide: Slide::default(),
        film: Film::default(),
        camera: SPEC.view.at(0.0),
        carried: 0.0,
        stand: Vec::new(),
    }))
}

fn driver(time: f64) -> Pedals {
    let after = |start: f64, value: f64| if time > start { value } else { 0.0 };
    let steer = after(TURN_IN, STEER) - after(HAND_BRAKE, STEER);
    Pedals {
        gas: None,
        brake: [after(FOOT_BRAKE, BRAKES[1]), after(HAND_BRAKE, BRAKES[0])],
        steer,
    }
}

/// Sideways force of the sand on a wheel that sinks `deep` and slides at `speed` under `load`:
/// friction below it, the passive pressure of the sand ahead and the push that sets it moving.
fn ploughing(load: f64, deep: f64, speed: f64) -> f64 {
    let sand = GranularMaterial::dry_sand();
    let phi = f64::from(sand.friction_angle).to_radians();
    let density = f64::from(sand.density);
    let deep = deep.clamp(0.0, buggy::RADIUS);
    let length = 2.0 * (deep * (2.0 * buggy::RADIUS - deep)).sqrt();
    let passive = (std::f64::consts::FRAC_PI_4 + 0.5 * phi).tan().powi(2);
    let pressure = 0.5 * 9.81 * deep * deep * passive + deep * speed * speed;
    load.max(0.0) * phi.tan() + density * length * pressure
}

impl Slide {
    fn add(&mut self, ride: &Offroad, h: f64) {
        let (car, world) = (&ride.cars[0], &ride.world);
        let mass = car.build.total_mass();
        if self.from.is_none() {
            let on_sand = |w: &buggy::Wheel| buggy::pose(world, w.body).position.x > buggy::RADIUS;
            if car.wheels.iter().all(on_sand) {
                self.from = Some(car.momentum(world));
            }
            return;
        }
        let push: Vec3 = (0..5).map(|i| ride.load(0, i).force).sum();
        self.given += (push - Vec3::Y * 9.81 * mass) * h;
        let way = (car.momentum(world) / mass).with_y(0.0);
        let speed = way.length();
        if speed < 1.0 {
            return;
        }
        let v = car.velocity(world);
        self.angle = self.angle.max(v.z.atan2(v.x).abs().to_degrees());
        self.sideways = self.sideways.max(v.z.abs());
        let feet = car.feet(world);
        let theory: f64 = (0..4)
            .map(|i| ploughing(ride.load(0, i).force.y, BED - feet[i], speed))
            .sum();
        self.drag[0] -= push.dot(way) / speed * h;
        self.drag[1] += theory * h;
    }
}

impl Drift {
    /// How fast the wheel that sinks most went down over the last second (m/s).
    fn sinking(&self) -> f64 {
        let Some((end, last)) = self.stand.last() else {
            return f64::NAN;
        };
        let before = self.stand.iter().find(|(t, _)| *t > end - 1.0);
        let (start, first) = before.unwrap_or(&self.stand[0]);
        let down = first.iter().zip(last).map(|(a, b)| (a - b) / (end - start));
        down.fold(f64::MIN, f64::max)
    }

    /// Camera the film goes to: low before the wave, beside the track, above it.
    fn view(&self) -> (u32, Camera) {
        let p = self.ride.cars[0].pose(&self.ride.world).position;
        let side = camera([p.x - 0.5, 0.25, p.z], 4.8, 0.9, 0.48);
        let above = camera([p.x - 0.8, 0.2, p.z], 5.8, 0.7, 0.92);
        match self.ride.time {
            t if t < VIEWS[0] => (
                0,
                camera([p.x.max(0.6), 0.72, p.z.min(3.4)], 4.0, 1.2, 0.12),
            ),
            t if t < VIEWS[1] => (1, side),
            _ => (2, above),
        }
    }

    /// Highest and lowest place of the sand above and below the flat bed, over squares of 10 cm.
    fn relief(&self) -> [f64; 2] {
        let count = |length: f64| (length / 0.1).round() as usize;
        let (nx, nz) = (count(LENGTH), count(WIDTH));
        let mut top = vec![0.0f64; nx * nz];
        for p in self.ride.sand.points() {
            let i = ((f64::from(p[0]) / 0.1) as usize).min(nx - 1);
            let k = ((f64::from(p[2]) / 0.1) as usize).min(nz - 1);
            top[k * nx + i] = top[k * nx + i].max(f64::from(p[1]));
        }
        let high = top.iter().fold(0.0f64, |a, b| a.max(*b));
        let low = top.iter().fold(f64::MAX, |a, b| a.min(*b));
        [high - BED, BED - low]
    }
}

impl Scene for Drift {
    fn slowdown(&self) -> f64 {
        let t = self.ride.time;
        let ease = |from: f64, to: f64| ((t - from) / (to - from)).clamp(0.0, 1.0);
        let slow = ease(SLOWED[0] - 0.25, SLOWED[0]) - ease(SLOWED[1], SLOWED[1] + 0.3);
        SLOW.powf(slow)
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        let video = dt * self.slowdown();
        let (slide, carried) = (&mut self.slide, &mut self.carried);
        *carried = 0.0;
        let weight = 9.81 * BUGGY.total_mass();
        self.ride.step(
            dt,
            |ride, _| driver(ride.time),
            |ride, h| {
                slide.add(ride, h);
                let up: f64 = (0..5).map(|i| ride.load(0, i).force.y).sum();
                *carried += up / weight * h / dt;
            },
        )?;
        let feet = self.ride.cars[0].feet(&self.ride.world);
        self.stand.push((self.ride.time, feet));
        let (number, wanted) = self.view();
        self.camera = self.film.step(number, wanted, video);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        canvas.camera = Some(self.camera);
        let car = &self.ride.cars[0];
        canvas.ground(|canvas| {
            draw_tray(
                canvas,
                (0.0, LENGTH),
                (0.0, WIDTH),
                BED,
                false,
                palette::TEAL,
            );
            outdoor::tiled(canvas, |canvas| {
                canvas.cuboid(
                    Transform::from_translation(Vec3::new(
                        -0.5 * SLAB - 0.06,
                        0.5 * BED,
                        0.5 * WIDTH,
                    )),
                    Vec3::new(0.5 * SLAB, 0.5 * BED, 0.5 * WIDTH + 0.06),
                    outdoor::TILE,
                );
            });
            self.ride.sand.draw_grains(
                canvas,
                GrainView {
                    colors: &LAYERS,
                    hidden: &[[1, 0], [0, 0], [0, 1], [2, 0], [2, 1]],
                    solid: &[car.belly_box(&self.ride.world)],
                    detail: 8,
                    ..Default::default()
                },
            );
        });
        canvas.hero(|canvas| car.draw(&self.ride.world, canvas));
        let v = car.velocity(&self.ride.world);
        let speed = |v: f64| (v.abs() * 10.0).round() / 10.0;
        let slow = format!("{SLOW} times slower");
        canvas.text(format!("ahead     {:4.1} m/s", speed(v.x)));
        canvas.text(format!("sideways  {:4.1} m/s", speed(v.z)));
        if self.slowdown() > 0.6 * SLOW {
            canvas.text(slow.clone());
        }
        canvas.reserve(["ahead     14.0 m/s", "sideways  14.0 m/s", &slow]);
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.ride.world.row_totals())
    }
    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.ride.sand.finite(),
            energy: None,
            clearance: self.ride.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let (car, world) = (&self.ride.cars[0], &self.ride.world);
        let slide = &self.slide;
        let start = slide.from.unwrap_or(Vec3::NAN);
        let change = car.momentum(world) - start;
        let [bank, furrow] = self.relief();
        vec![
            Check::at_least("slide angle", slide.angle, 60.0, "deg"),
            Check::at_least("sideways speed in sand", slide.sideways, 4.0, "m/s"),
            Check::within(
                "drag by friction and ploughing",
                slide.drag[0] / slide.drag[1] - 1.0,
                0.35,
                "",
            ),
            Check::at_most(
                "momentum not from sand",
                (change - slide.given).length() / start.length(),
                0.01,
                "",
            ),
            Check::within("weight on sand at rest", self.carried - 1.0, 0.02, ""),
            Check::at_most(
                "speed at the end",
                car.velocity(world).length(),
                0.02,
                "m/s",
            ),
            Check::at_most("sinking at the end", self.sinking(), 1e-3, "m/s"),
            Check::at_least("bank above bed", bank, 0.05, "m"),
            Check::at_least("furrow below bed", furrow, 0.05, "m"),
        ]
    }
}
