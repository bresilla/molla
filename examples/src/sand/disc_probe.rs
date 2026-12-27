use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, Sand};
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, MaterialId, SdfGrid, SdfId,
    Variation, YieldSurface,
};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "disc_probe",
    about: "One disc of a tiller between two mirror walls.",
    look_for: "each blade cuts one bite.",
    view: View::Fixed(camera([1.0, 0.25, 0.1], 2.6, 0.5, 0.35)),
    seconds: 1.6,
    limits: Limits {
        budget: 6000.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const LENGTH: f64 = 2.0;
const BED: f64 = 0.24;
const RADIUS: f64 = 0.25;
const STEP: f64 = 1.0 / 960.0;

fn set(name: &str, usual: f64) -> f64 {
    let given = std::env::var(name).ok();
    given.and_then(|v| v.parse().ok()).unwrap_or(usual)
}

fn wide() -> f64 {
    set("DISC_WIDTH", 0.26)
}

fn cell() -> f64 {
    set("DISC_CELL", 0.01)
}

fn single(v: Vec3) -> [f32; 3] {
    v.to_array().map(|x| x as f32)
}

struct Disc {
    sand: Sand,
    sdf: SdfId,
    level: f64,
    time: f64,
    turn: f64,
    /// Way driven, power in W, pull along and across the way in N.
    log: Vec<[f64; 4]>,
}

/// Distance to a disc with three blades on each side, 4 cm thick, whose feet reach the walls.
fn disc(p: Vec3) -> f64 {
    let thick = 0.5 * set("DISC_BLADE", 0.04);
    let (out, side) = (p.x.hypot(p.y) - 0.12, p.z.abs() - 0.02);
    let round = out.max(0.0).hypot(side.max(0.0)) + out.max(side).min(0.0);
    let reach = 0.5 * wide() - 0.01;
    (0..6).fold(round, |near, i| {
        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        let q = Quat::from_rotation_z(-TAU * f64::from(i) / 6.0) * p.with_z(p.z * side);
        let shank = [Vec3::new(0.165, 0.0, thick), Vec3::new(0.085, thick, thick)];
        let foot = [
            Vec3::new(RADIUS - thick, 0.0, 0.5 * reach),
            Vec3::new(thick, 1.5 * thick, 0.5 * reach),
        ];
        [shank, foot].into_iter().fold(near, |near, [at, half]| {
            let d = (q - at).abs() - half;
            near.min(d.max(Vec3::ZERO).length() + d.max_element().min(0.0))
        })
    })
}

fn build() -> Result<Box<dyn Scene>> {
    let (long, high, wide) = (LENGTH as f32, BED as f32, wide() as f32);
    let mut cfg = GranularConfig::new([0.0; 3], [long, 0.9, wide]);
    cfg.cell_size = cell() as f32;
    cfg.floor_friction = 0.6;
    cfg.wall_friction = 0.0;
    cfg.max_particles = (long * high * wide / cfg.particle_spacing().powi(3) * 1.05) as u32 + 4096;
    let cohesion = 1e3 * set("DISC_C", 12.0) as f32;
    let soil = GranularMaterial {
        density: 1700.0,
        youngs: 15e6,
        cohesion,
        tensile_strength: 0.3 * cohesion,
        tear_strain: Some((0.02 / cell()) as f32),
        tear_pressure: Some(48.4e3),
        yield_surface: YieldSurface::MohrCoulomb,
        variation: Some(Variation {
            cohesion: 0.0,
            friction: 0.0,
            density: 0.0,
            ..Variation::natural(0)
        }),
        ..GranularMaterial::dry_sand()
    };
    let mut sand = Sand::new(cfg, soil)?;
    for i in 0..6u8 {
        let edge = |i: u8| high * f32::from(i) / 6.0;
        let top = [long, edge(i + 1), wide];
        let tag = u32::from(i % 2 == 0);
        sand.world
            .spawn_box([0.0, edge(i), 0.0], top, MaterialId(0), tag, [0.0; 3])?;
    }
    for _ in 0..8 {
        sand.world.step(1.0 / 60.0)?;
    }
    sand.read()?;
    let mut top: Vec<f32> = sand.grains.iter().map(|g| g.position[1]).collect();
    let k = top.len() - top.len() / 100;
    let level = f64::from(*top.select_nth_unstable_by(k, f32::total_cmp).1) + 0.25 * cell();
    let reach = single(Vec3::new(RADIUS + 0.04, RADIUS + 0.04, 0.17));
    let grid = SdfGrid::from_fn(reach.map(|x| -x), reach, 0.5 * cell() as f32, |p| {
        disc(Vec3::from_array(p.to_array().map(f64::from))) as f32
    });
    let sdf = sand.world.add_sdf(grid)?;
    println!("grains {}, level {level:.3}", sand.grains.len());
    Ok(Box::new(Disc {
        sand,
        sdf,
        level,
        time: 0.0,
        turn: 0.0,
        log: Vec::new(),
    }))
}

impl Disc {
    /// Place of the hub and its velocity.
    fn hub(&self) -> [Vec3; 2] {
        let (deep, speed) = (set("DISC_DEPTH", 0.10) + 0.02, set("DISC_SPEED", 1.08));
        let way = speed * self.time;
        let u = (way / 0.45).min(1.0);
        let down = deep * u * u * (3.0 - 2.0 * u);
        let rate = deep * 6.0 * u * (1.0 - u) / 0.45 * speed;
        let high = self.level + RADIUS + 0.02 - down;
        [
            Vec3::new(0.3 + way, high, 0.5 * wide()),
            Vec3::new(speed, -rate, 0.0),
        ]
    }

    fn pose(&self) -> Transform {
        Transform::new(self.hub()[0], Quat::from_rotation_z(-self.turn))
    }

    /// What was read while the disc ran at depth and away from both ends.
    fn steady(&self) -> Vec<[f64; 4]> {
        let inside = |l: &&[f64; 4]| (0.65..LENGTH - 0.6).contains(&l[0]);
        self.log.iter().filter(inside).copied().collect()
    }
}

impl Scene for Disc {
    fn step(&mut self, dt: f64) -> Result<()> {
        let spin = set("DISC_SPIN", 16.0);
        let steps = (dt / STEP).ceil();
        let h = dt / steps;
        for _ in 0..steps as usize {
            let [at, moves] = self.hub();
            if at.x > LENGTH - 0.3 {
                break;
            }
            let turn = self.pose().rotation.to_array().map(|x| x as f32);
            let part = Collider::new(ColliderShape::Grid { sdf: self.sdf }, single(at))
                .with_rotation(turn)
                .with_velocity(single(moves), [0.0, 0.0, -spin as f32])
                .with_friction(0.4);
            self.sand.world.set_colliders(&[part])?;
            self.sand.world.step(h as f32)?;
            let load = self.sand.world.read_wrenches()?[0];
            let force = Vec3::new(
                load.force[0].into(),
                load.force[1].into(),
                load.force[2].into(),
            );
            let power = f64::from(load.torque[2]) * spin - force.dot(moves);
            self.time += h;
            self.turn += spin * h;
            self.log.push([at.x - 0.3, power, force.x, force.y]);
        }
        self.sand.read()
    }

    fn draw(&self, canvas: &mut Canvas) {
        let view = GrainView {
            hidden: &[[1, 0], [0, 0], [0, 1], [2, 0]],
            ..Default::default()
        };
        self.sand.draw_grains(canvas, view);
        let pose = self.pose();
        for i in 0..6 {
            let turn = pose.rotation * Quat::from_rotation_z(TAU * f64::from(i) / 6.0);
            let side = if i % 2 == 0 { 0.05 } else { -0.05 };
            let at = pose.position + turn * Vec3::new(0.165, 0.0, side);
            let half = Vec3::new(0.085, 0.02, 0.05);
            canvas.cuboid(Transform::new(at, turn), half, palette::CORAL);
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sand.finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let steady = self.steady();
        let n = steady.len() as f64;
        let mean = |k: usize| steady.iter().map(|l| l[k]).sum::<f64>() / n;
        let volume = wide() * set("DISC_DEPTH", 0.10) * set("DISC_SPEED", 1.08);
        println!(
            "disc: {:.2} kW, {:.0} kJ/m3 over {n} steps; along the way {:.0} N, up {:.0} N",
            1e-3 * mean(1),
            1e-3 * mean(1) / volume,
            mean(2),
            mean(3)
        );
        vec![Check::at_least("steps at depth", n, 1.0, "")]
    }
}
