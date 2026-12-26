use crate::harness::prelude::*;
use crate::harness::water::{self, Fluid, Look};
use molla_solvers::sph_scene::{BOUNDARY_INSET, SphRigidBody, surface_cylinder};
use molla_solvers::{SphConfig, box_tank_walls};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "wave_tank",
    about: "A driven paddle sends 1.1 s waves through a row of posts and up a beach.",
    look_for: "crests leave the paddle in step, run at the speed the dispersion relation gives for this depth, wrap round the posts and wash up the beach. They come out about 18 % lower than theory.",
    view: View::Orbit {
        start: camera([1.66, 0.24, 0.18], 3.15, 0.3, 0.34),
        rate: -0.02,
    },
    seconds: 12.0,
    limits: Limits {
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const S: f32 = 0.015;
const TANK: [f32; 3] = [3.4, 0.6, 0.36];
const DEPTH: f64 = 0.3;
/// Artificial viscosity coefficient of the water.
const VISCOSITY: f32 = 0.01;
const PERIOD: f64 = 1.1;
const STROKE: f64 = 0.075;
/// Mean paddle position (m); the tank behind it is dry.
const PADDLE: f64 = 0.12;
const POSTS: f64 = 1.75;
const POST_RADIUS: f64 = 0.035;
/// Foot of the beach, and its height at the far wall (m).
const BEACH: (f64, f64) = (1.95, 0.38);
/// Three gauges about a quarter wavelength apart, so reflected waves can be told from the paddle's.
const GAUGES: [f64; 3] = [0.75, 1.1, 1.45];
/// Time span the gauges are read over, once the waves are steady (s).
const WINDOW: (f64, f64) = (5.0, 11.9);
/// Stretch between paddle and posts over which the surface is compared with its water (m).
const OPEN: [f64; 2] = [0.4, 1.6];
const BATCHES: usize = 4;
const SUBSTEPS: u32 = 7;
const LOOK: Look = Look {
    spacing: S as f64,
    min: Vec3::ZERO,
    max: Vec3::new(TANK[0] as f64, TANK[1] as f64, TANK[2] as f64),
    foam: [0.75, 1.9],
};

struct WaveTank {
    fluid: Fluid,
    time: f64,
    /// Time and surface height at the gauges.
    gauge: Vec<(f64, [f64; 3])>,
    /// Surface over the height its water fills, once a frame while the gauges are read (m).
    swell: Vec<f64>,
    posts: f64,
    leaked: usize,
}

/// Wavenumber of linear waves of angular frequency `w` on depth `h`.
pub fn wavenumber(w: f64, h: f64) -> f64 {
    let deep = w * w / 9.81;
    (0..200).fold(deep, |k, _| 0.5 * (k + deep / (k * h).tanh()))
}

/// Height of the waves a piston of `stroke` makes (Biesel's transfer function).
pub fn piston_height(stroke: f64, k: f64, h: f64) -> f64 {
    let d = 2.0 * k * h;
    stroke * 2.0 * (d.cosh() - 1.0) / (d.sinh() + d)
}

/// Paddle position and speed at `t`, its amplitude ramped up over one period.
fn paddle(t: f64) -> (f64, f64) {
    let w = TAU / PERIOD;
    let at = |t: f64| {
        let ramp = (t / PERIOD).clamp(0.0, 1.0);
        PADDLE - 0.5 * STROKE * ramp * ramp * (3.0 - 2.0 * ramp) * (w * t).cos()
    };
    (at(t), (at(t + 1e-4) - at(t - 1e-4)) / 2e-4)
}

fn beach(x: f64) -> f64 {
    BEACH.1 * (x - BEACH.0) / (f64::from(TANK[0]) - BEACH.0)
}

fn posts() -> impl Iterator<Item = Vec3> {
    [0.09, 0.27].into_iter().map(|z| Vec3::new(POSTS, 0.0, z))
}

fn build() -> Result<Box<dyn Scene>> {
    let s = f64::from(S);
    let [length, height, width] = TANK.map(f64::from);
    let mut walls = box_tank_walls([0.0; 3], TANK, S);
    walls.extend(water::tank_lid(TANK, S));
    let slope = Vec3::new(length - BEACH.0, BEACH.1, 0.0);
    let sink = Vec3::new(-slope.y, slope.x, 0.0).normalize() * (BOUNDARY_INSET * s);
    walls.extend(water::narrow(&water::sheet(
        Vec3::new(BEACH.0, 0.0, 0.0) - sink,
        slope,
        Vec3::Z * width,
        s,
    )));
    let half = 0.5 * height;
    let mut row = Vec::new();
    for post in posts() {
        for p in surface_cylinder(POST_RADIUS - BOUNDARY_INSET * s, half, s) {
            row.push(post + Vec3::Y * half + p);
        }
    }
    let blade = water::sheet(
        Vec3::new(-BOUNDARY_INSET * s, 0.0, 0.0),
        Vec3::Y * height,
        Vec3::Z * width,
        s,
    );
    let mut blade = SphRigidBody::new(blade);
    let start = paddle(0.0).0;
    blade.pose = Transform::from_translation(Vec3::X * start);
    blade.com = blade.pose.position;
    let still = water::lattice([start as f32, 0.0, 0.0], TANK, S, |p| {
        p.y < DEPTH
            && p.y > beach(p.x) + 0.4 * s
            && posts().all(|c| (p.x - c.x).hypot(p.z - c.z) > POST_RADIUS + 0.4 * s)
    });
    let bodies = vec![blade, SphRigidBody::new(row)];
    let base = SphConfig {
        viscosity: VISCOSITY,
        boundary_viscosity: 0.0,
        ..SphConfig::water()
    };
    let fluid = Fluid::tuned(base, S, [[0.0; 3], TANK], still, &walls, bodies)?;
    Ok(Box::new(WaveTank {
        fluid,
        time: 0.0,
        gauge: Vec::new(),
        swell: Vec::new(),
        posts: 0.0,
        leaked: 0,
    }))
}

type Complex = [f64; 2];

fn mul(a: Complex, b: Complex) -> Complex {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn turn(phase: f64) -> Complex {
    [phase.cos(), phase.sin()]
}

/// What three gauges say about waves running both ways.
struct Waves {
    /// Phase speed (m/s).
    speed: f64,
    /// Height of the waves the paddle makes, its reflections of returning waves taken out (m).
    made: f64,
    /// Amplitude of the returning over the outgoing wave.
    reflected: f64,
}

/// Split the harmonics `c` of gauges `d` apart, the middle one `x` from the paddle, into
/// `A exp(ikx) + B exp(-ikx)`: `c0 + c2 = 2 cos(kd) c1` gives `k`, and a paddle in linear
/// theory makes the wave `A - B` read at its own face.
fn split(c: [Complex; 3], d: f64, x: f64) -> Waves {
    let add = |a: Complex, b: Complex, f: f64| [a[0] + f * b[0], a[1] + f * b[1]];
    let sum = add(c[0], c[2], 1.0);
    let norm = c[1][0] * c[1][0] + c[1][1] * c[1][1];
    let cos = (sum[0] * c[1][0] + sum[1] * c[1][1]) / (2.0 * norm);
    let phase = cos.clamp(-1.0, 1.0).acos();
    let k = phase / d;
    let difference = mul(add(c[2], c[0], -1.0), [0.0, -0.5 / phase.sin()]);
    let out = add(c[1], difference, 1.0).map(|v| 0.5 * v);
    let back = add(c[1], difference, -1.0).map(|v| 0.5 * v);
    let size = |a: Complex| a[0].hypot(a[1]);
    let made = add(mul(out, turn(-k * x)), mul(back, turn(k * x)), -1.0);
    Waves {
        speed: TAU / PERIOD / k,
        made: 2.0 * size(made),
        reflected: size(back) / size(out),
    }
}

impl WaveTank {
    /// First harmonic of each gauge at the paddle's period, over whole periods.
    fn harmonics(&self) -> Option<[Complex; 3]> {
        let end = self.gauge.last()?.0.min(WINDOW.1);
        let cycles = ((end - WINDOW.0) / PERIOD).floor();
        if cycles < 1.0 {
            return None;
        }
        let from = end - cycles * PERIOD;
        let used: Vec<_> = self
            .gauge
            .iter()
            .filter(|g| g.0 > from && g.0 <= end)
            .collect();
        let n = used.len() as f64;
        Some(std::array::from_fn(|i| {
            let mean = used.iter().map(|g| g.1[i]).sum::<f64>() / n;
            used.iter().fold([0.0; 2], |c, (t, h)| {
                let (sin, cos) = (TAU / PERIOD * t).sin_cos();
                let a = (h[i] - mean) * 2.0 / n;
                [c[0] + a * cos, c[1] + a * sin]
            })
        }))
    }

    fn waves(&self) -> Option<Waves> {
        let c = self.harmonics()?;
        Some(split(c, GAUGES[1] - GAUGES[0], GAUGES[1] - PADDLE))
    }
}

impl Scene for WaveTank {
    fn step(&mut self, dt: f64) -> Result<()> {
        let part = dt / BATCHES as f64;
        self.posts = 0.0;
        for _ in 0..BATCHES {
            let (x, _) = paddle(self.time);
            let (next, _) = paddle(self.time + part);
            let blade = self.fluid.sim.body_mut(0);
            blade.pose = Transform::from_translation(Vec3::X * x);
            blade.com = blade.pose.position;
            blade.linear_velocity = Vec3::X * ((next - x) / part);
            let h = (part / f64::from(SUBSTEPS)) as f32;
            let loads = self.fluid.sim.step_fsi(&self.fluid.engine, h, SUBSTEPS)?;
            self.posts += loads[1].force.x / BATCHES as f64;
            self.time += part;
        }
        self.fluid.read()?;
        let water = &self.fluid.water;
        self.leaked = self.leaked.max(water.outside([0.0; 3], TANK, S));
        let z = [0.0, f64::from(TANK[2])];
        let read = GAUGES.map(|x| water.level([x - 0.04, x + 0.04], z, f64::from(S)));
        self.gauge.push((self.time, read));
        if (WINDOW.0..WINDOW.1).contains(&self.time) {
            let swell = water.swell(OPEN, z, 0.0, f64::from(S), self.fluid.mass);
            self.swell.push(swell);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        water::draw_tank(canvas, TANK);
        let [length, height, width] = TANK.map(f64::from);
        let x = paddle(self.time).0;
        canvas.cuboid(
            Transform::from_translation(Vec3::new(x - 0.02, 0.5 * height, 0.5 * width)),
            Vec3::new(0.018, 0.5 * height - 0.01, 0.5 * width - 0.004),
            palette::CORAL,
        );
        canvas.cylinder(
            Vec3::new(-0.25, 0.45, 0.5 * width),
            Vec3::new(x - 0.02, 0.45, 0.5 * width),
            0.02,
            palette::STEEL,
        );
        for c in posts() {
            canvas.cylinder(
                c,
                c + Vec3::Y * (height - 0.06),
                POST_RADIUS,
                palette::AMBER,
            );
        }
        let (foot, top) = (Vec3::X * BEACH.0, Vec3::new(length, BEACH.1, 0.0));
        let deep = Vec3::Z * width;
        let inside = Vec3::new(length - 0.1, 0.05, 0.5 * width);
        let corner = Vec3::X * length;
        canvas.quad([foot, top, top + deep, foot + deep], inside, palette::LIME);
        canvas.sheet([foot + deep, corner + deep, top + deep], palette::LIME);
        canvas.quad(
            [corner, top, top + deep, corner + deep],
            inside,
            palette::LIME,
        );
        let water = &self.fluid.water;
        water::draw_water(canvas, &LOOK, &water.positions, &water.velocities);
        let k = wavenumber(TAU / PERIOD, DEPTH);
        canvas.text(format!("speed in theory     {:5.2} m/s", TAU / PERIOD / k));
        if self.time > WINDOW.0 + 2.0 * PERIOD
            && let Some(waves) = self.waves()
        {
            canvas.text(format!("speed measured      {:5.2} m/s", waves.speed));
            canvas.text(format!(
                "wave height         {:5.0} mm ({:.0} in theory)",
                1e3 * waves.made,
                1e3 * piston_height(STROKE, k, DEPTH)
            ));
        }
        canvas.text(format!("push on the posts   {:5.0} N", self.posts));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.fluid.water.finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let k = wavenumber(TAU / PERIOD, DEPTH);
        let speed = TAU / PERIOD / k;
        let (c, height, reflected) = self.waves().map_or((f64::NAN, f64::NAN, f64::NAN), |w| {
            (w.speed, w.made, w.reflected)
        });
        vec![
            Check::at_most(
                "wave speed off the dispersion relation",
                100.0 * (c / speed - 1.0).abs(),
                8.0,
                "%",
            ),
            Check::at_most(
                "wave height off piston theory",
                100.0 * (height / piston_height(STROKE, k, DEPTH) - 1.0).abs(),
                20.0,
                "%",
            ),
            Check::at_most(
                "wave sent back by posts and beach",
                100.0 * reflected,
                50.0,
                "%",
            ),
            Check::at_most(
                "water level off its volume",
                1e3 * (self.swell.iter().sum::<f64>() / self.swell.len() as f64).abs(),
                0.5e3 * f64::from(S),
                "mm",
            ),
            Check::at_most("particles outside the tank", self.leaked as f64, 0.0, ""),
            self.fluid.check(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauges_tell_the_paddle_wave_from_its_reflection() {
        let (k, made, d, x) = (3.9, 0.06, 0.35, 0.98);
        let back = mul([0.012, 0.0], turn(1.1));
        let paddle = mul(back, turn(k * x));
        let start = [0.5 * made + paddle[0], paddle[1]];
        let out = mul(start, turn(k * x));
        let at = |s: f64| {
            let (a, b) = (mul(out, turn(k * s)), mul(back, turn(-k * s)));
            [a[0] + b[0], a[1] + b[1]]
        };
        let waves = split([at(-d), at(0.0), at(d)], d, x);
        assert!((waves.speed - TAU / PERIOD / k).abs() < 1e-9);
        assert!((waves.made - made).abs() < 1e-9);
        assert!((waves.reflected - 0.012 / out[0].hypot(out[1])).abs() < 1e-9);
    }

    #[test]
    fn dispersion_meets_its_deep_and_shallow_limits() {
        let deep = wavenumber(10.0, 5.0);
        assert!((deep - 100.0 / 9.81).abs() < 1e-9);
        let shallow = wavenumber(0.1, 0.1);
        assert!((0.1 / shallow - (9.81f64 * 0.1).sqrt()).abs() < 1e-3);
        assert!((piston_height(1.0, deep, 5.0) - 2.0).abs() < 1e-6);
    }
}
