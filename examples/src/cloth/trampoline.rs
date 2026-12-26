use crate::harness::prelude::*;
use crate::harness::soft::{Fabric, SoftWorld, membrane_energy};
use molla_core::WorldId;
use molla_sim::{BodyParams, ClothGrid, ClothMaterial, ModelBuilder};
use molla_solvers::VbdSolver;

pub const SPEC: Spec = Spec {
    name: "trampoline",
    about: "Balls of 0.6, 1 and 1.6 kg on a pre-stretched rubber sheet. Energy only passes between them or fades.",
    look_for: "each landing sinks a deep dimple and sends a ripple to the frame; the balls bounce lower every time, drift together and never gain energy.",
    view: View::Orbit {
        start: camera([0.0, 1.15, 0.0], 4.6, 0.45, 0.24),
        rate: 0.03,
    },
    seconds: 8.0,
    limits: Limits {
        budget: 1500.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const SIDE: f64 = 2.4;
const NODES: u32 = 65;
const HEIGHT: f64 = 0.85;
const AREAL: f64 = 0.4;
const THICKNESS: f64 = 1.0e-3;
const MEMBRANE: f64 = 1.6e3;
const PRESTRETCH: f64 = 0.04;
const NODE: f64 = 0.008;
/// Mass, radius and start of each ball.
const BALLS: [(f64, f64, Vec3); 3] = [
    (0.6, 0.13, Vec3::new(-0.35, 2.09, 0.21)),
    (1.0, 0.17, Vec3::new(0.336, 1.74, 0.238)),
    (1.6, 0.21, Vec3::new(0.028, 1.39, -0.336)),
];
const CONTACT: f64 = 2.0e4;
const DT: f64 = 1.0 / 480.0;

struct Trampoline {
    world: SoftWorld,
    grid: ClothGrid,
    material: ClothMaterial,
    bodies: Vec<usize>,
    start: f64,
    lowest: f64,
    gain: f64,
    energy: f64,
    rising: [bool; 3],
    peaks: [Vec<f64>; 3],
    dip: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    let material =
        ClothMaterial::neo_hookean(MEMBRANE / THICKNESS, 0.3, THICKNESS, AREAL)?.with_bending(0.0);
    let grid = b.add_cloth_sheet(
        Vec3::new(-0.5 * SIDE, HEIGHT, -0.5 * SIDE),
        Vec3::X * SIDE,
        Vec3::Z * SIDE,
        NODES,
        NODES,
        material,
        NODE,
        WorldId(0),
    )?;
    for i in 0..NODES {
        for (x, y) in [(i, 0), (i, NODES - 1), (0, i), (NODES - 1, i)] {
            b.pin_particle(grid.particle(x, y));
        }
    }
    let mut bodies = Vec::new();
    for (mass, radius, at) in BALLS {
        let body = b.add_body(
            BodyParams::new()
                .with_mass(mass)
                .with_inertia(Mat3::from_diagonal(rigid::ball_inertia(mass, radius)))
                .with_pose(Transform::from_translation(at)),
        );
        let shape = b.add_shape_sphere(body, radius, Transform::IDENTITY)?;
        b.set_shape_material(shape, 0.3, 0.0)?;
        bodies.push(body.index());
    }
    let solver = VbdSolver::new_cpu()
        .with_iterations(40)
        .with_contact_stiffness(CONTACT);
    let mut world = SoftWorld::new(b.build()?, solver)?;
    for p in world.points_mut()? {
        (p.x, p.z) = (p.x * (1.0 + PRESTRETCH), p.z * (1.0 + PRESTRETCH));
    }
    let mut scene = Trampoline {
        world,
        grid,
        material,
        bodies,
        start: 0.0,
        lowest: f64::INFINITY,
        gain: 0.0,
        energy: 0.0,
        rising: [false; 3],
        peaks: Default::default(),
        dip: 0.0,
    };
    scene.energy = scene.total()?;
    scene.start = scene.energy;
    scene.lowest = scene.energy;
    Ok(Box::new(scene))
}

impl Trampoline {
    /// Kinetic, gravitational, elastic and contact spring energy of the balls and the sheet over
    /// the frame height (J).
    fn total(&self) -> Result<f64> {
        let taut = AREAL * SIDE * SIDE * 9.81 * HEIGHT;
        let mut total = self.world.mechanical_energy() - taut
            + membrane_energy(&self.world.model, self.world.points(), &self.material)?;
        for (&body, (mass, radius, _)) in self.bodies.iter().zip(BALLS) {
            let v = self.world.body_velocity(body);
            total += 0.5 * mass * v.linear.length_squared()
                + 0.2 * mass * radius * radius * v.angular.length_squared()
                + mass * 9.81 * (self.world.pose(body).position.y - HEIGHT);
            let centre = self.world.pose(body).position;
            total += self
                .world
                .points()
                .iter()
                .map(|p| (radius + NODE - (*p - centre).length()).max(0.0))
                .map(|depth| 0.5 * CONTACT * depth * depth)
                .sum::<f64>();
        }
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let centre = |k: usize| self.world.pose(self.bodies[k]).position;
            let depth = BALLS[i].1 + BALLS[j].1 - (centre(i) - centre(j)).length();
            total += 0.5 * CONTACT * depth.max(0.0).powi(2);
        }
        Ok(total)
    }
}

/// Potential energy of the balls over the sheet at the start (J).
fn drop_energy() -> f64 {
    BALLS
        .iter()
        .map(|(m, r, at)| m * 9.81 * (at.y - r - HEIGHT))
        .sum()
}

impl Scene for Trampoline {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.world.step(DT)?;
            self.energy = self.total()?;
            self.gain = self.gain.max(self.energy - self.lowest);
            self.lowest = self.lowest.min(self.energy);
            for k in 0..3 {
                let body = self.bodies[k];
                let up = self.world.body_velocity(body).linear.y > 0.0;
                if self.rising[k] && !up {
                    let height = self.world.pose(body).position.y - BALLS[k].1 - HEIGHT;
                    self.peaks[k].push(height);
                }
                self.rising[k] = up;
            }
        }
        let low = self
            .world
            .points()
            .iter()
            .map(|p| p.y)
            .fold(f64::INFINITY, f64::min);
        self.dip = self.dip.max(HEIGHT - low);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let look = Fabric {
            refine: 4,
            thickness: 0.006,
            colour: &|u, v, _| {
                let r = 2.0 * ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
                let lane = |x: f64| ((x - 0.5).abs() - 0.42).abs() < 0.012;
                if (r - 0.3).abs() < 0.02 || lane(u) || lane(v) {
                    palette::IVORY
                } else {
                    palette::mix(palette::SKY, palette::GRAPHITE, 0.35)
                }
            },
        };
        canvas.cloth_grid(&self.grid, self.world.points(), &look);
        let half = 0.5 * SIDE * (1.0 + PRESTRETCH) + 0.03;
        let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .map(|(x, z)| Vec3::new(x * half, HEIGHT, z * half));
        for i in 0..4 {
            canvas.capsule(corners[i], corners[(i + 1) % 4], 0.04, palette::AMBER);
            let foot = Vec3::new(corners[i].x * 1.06, 0.0, corners[i].z * 1.06);
            canvas.cylinder(corners[i], foot, 0.025, palette::STEEL);
        }
        let colours = [palette::LIME, palette::VIOLET, palette::CORAL];
        for ((&body, (_, radius, _)), colour) in self.bodies.iter().zip(BALLS).zip(colours) {
            canvas.striped_ball(self.world.pose(body), radius, colour, palette::IVORY);
        }
        canvas.text(format!("energy of balls and sheet {:6.1} J", self.energy));
        canvas.text(format!("largest gain so far       {:6.2} J", self.gain));
        canvas.text(format!(
            "deepest dimple            {:6.0} mm",
            1e3 * self.dip
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.world.finite(),
            energy: Some(Energy {
                total: self.energy,
                scale: drop_energy(),
            }),
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let bounces = self.peaks.iter().map(Vec::len).min().unwrap_or(0);
        let escaped = self
            .bodies
            .iter()
            .filter(|&&b| self.world.pose(b).position.y < HEIGHT - self.dip - 0.05)
            .count();
        vec![
            Check::at_most(
                "energy gain over the lowest so far",
                1e2 * self.gain / drop_energy(),
                1.0,
                "%",
            ),
            Check::at_least("bounces of every ball", bounces as f64, 3.0, ""),
            Check::at_most("balls through the sheet", escaped as f64, 0.0, ""),
        ]
    }
}
