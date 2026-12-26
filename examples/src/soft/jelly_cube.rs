use crate::harness::prelude::*;
use molla_core::{BodyId, WorldId};
use molla_sim::{Contacts, Control, Model, ModelBuilder, State, TetMaterial};
use molla_solvers::{Solver, VbdSolver};

pub const SPEC: Spec = Spec {
    name: "jelly_cube",
    about: "A soft jelly cube drops 1.2 m, squashes, bounces and wobbles to rest.",
    look_for: "the cube squashes on impact, bounces, wobbles and settles; it keeps its volume and never sinks into the floor.",
    view: View::Orbit {
        start: camera([ASIDE[0], VIEW_Y[0], ASIDE[1]], 2.5, 0.6, 0.15),
        rate: 0.04,
    },
    seconds: 6.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Point the camera looks at: x and z, and its height at the start and after `PAN` seconds.
const ASIDE: [f64; 2] = [-0.165, 0.113];
const VIEW_Y: [f64; 2] = [0.95, 0.42];
const PAN: f64 = 1.1;
const NODES: u32 = 6;
const SIDE: f64 = 0.5;
const DROP: f64 = 1.2;
const DENSITY: f64 = 1000.0;
const YOUNG: f64 = 3.0e4;
const POISSON: f64 = 0.49;
const RADIUS: f64 = 0.01;
const DT: f64 = 1.0 / 240.0;

struct JellyCube {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: VbdSolver,
    tets: Vec<[u32; 4]>,
    surface: Vec<[usize; 3]>,
    rest_volume: f64,
    volume_error: f64,
    lowest: f64,
    first_contact: Option<f64>,
    peak_after_contact: f64,
    time: f64,
}

fn bulk_modulus() -> f64 {
    YOUNG / (3.0 * (1.0 - 2.0 * POISSON))
}

fn index(i: u32, j: u32, k: u32) -> u32 {
    (k * NODES + j) * NODES + i
}

fn cube_to_six_tets(c: [u32; 8]) -> [[u32; 4]; 6] {
    [
        [c[0], c[1], c[3], c[7]],
        [c[0], c[3], c[2], c[7]],
        [c[0], c[2], c[6], c[7]],
        [c[0], c[6], c[4], c[7]],
        [c[0], c[4], c[5], c[7]],
        [c[0], c[5], c[1], c[7]],
    ]
}

fn tet_volume(p: &[Vec3], t: [u32; 4]) -> f64 {
    let [a, b, c, d] = t.map(|i| p[i as usize]);
    (b - a).dot((c - a).cross(d - a)) / 6.0
}

/// Boundary faces of the node grid as triangles.
fn surface() -> Vec<[usize; 3]> {
    let n = NODES;
    let mut faces = Vec::new();
    let mut quad = |a: u32, b: u32, c: u32, d: u32| {
        faces.push([a as usize, b as usize, c as usize]);
        faces.push([a as usize, c as usize, d as usize]);
    };
    for u in 0..n - 1 {
        for v in 0..n - 1 {
            for side in [0, n - 1] {
                quad(
                    index(side, u, v),
                    index(side, u + 1, v),
                    index(side, u + 1, v + 1),
                    index(side, u, v + 1),
                );
                quad(
                    index(u, side, v),
                    index(u + 1, side, v),
                    index(u + 1, side, v + 1),
                    index(u, side, v + 1),
                );
                quad(
                    index(u, v, side),
                    index(u + 1, v, side),
                    index(u + 1, v + 1, side),
                    index(u, v + 1, side),
                );
            }
        }
    }
    faces
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.1);
    let dx = SIDE / f64::from(NODES - 1);
    let mass = DENSITY * SIDE.powi(3) / f64::from(NODES.pow(3));
    let tilt = Quat::from_rotation_z(0.25) * Quat::from_rotation_x(0.18);
    let centre = Vec3::new(0.0, DROP + SIDE * 0.5, 0.0);
    for k in 0..NODES {
        for j in 0..NODES {
            for i in 0..NODES {
                let local = Vec3::new(f64::from(i), f64::from(j), f64::from(k)) * dx
                    - Vec3::splat(SIDE * 0.5);
                b.add_particle(centre + tilt * local, mass, RADIUS, WorldId(0));
            }
        }
    }
    let mut tets = Vec::new();
    for k in 0..NODES - 1 {
        for j in 0..NODES - 1 {
            for i in 0..NODES - 1 {
                tets.extend_from_slice(&cube_to_six_tets([
                    index(i, j, k),
                    index(i + 1, j, k),
                    index(i, j + 1, k),
                    index(i + 1, j + 1, k),
                    index(i, j, k + 1),
                    index(i + 1, j, k + 1),
                    index(i, j + 1, k + 1),
                    index(i + 1, j + 1, k + 1),
                ]));
            }
        }
    }
    let materials = [TetMaterial::neo_hookean(YOUNG, POISSON)?];
    b.add_tet_mesh_per_material(&tets, &materials, &vec![0; tets.len()], None)?;
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)?;
    let model = b.build()?;
    let state = model.state()?;
    let next = model.state()?;
    let points = state.particle_q.host()?.to_vec();
    let rest_volume = tets.iter().map(|&t| tet_volume(&points, t)).sum();
    let control = model.control();
    Ok(Box::new(JellyCube {
        model,
        state,
        next,
        control,
        contacts: Contacts::with_capacity(64),
        solver: VbdSolver::new_cpu()
            .with_iterations(12)
            .with_contact_stiffness(1.0e6),
        tets,
        surface: surface(),
        rest_volume,
        volume_error: 0.0,
        lowest: f64::INFINITY,
        first_contact: None,
        peak_after_contact: 0.0,
        time: 0.0,
    }))
}

impl JellyCube {
    fn points(&self) -> Vec<Vec3> {
        self.state
            .particle_q
            .host()
            .map(<[Vec3]>::to_vec)
            .unwrap_or_default()
    }

    fn volume(&self, points: &[Vec3]) -> f64 {
        self.tets.iter().map(|&t| tet_volume(points, t)).sum()
    }

    fn centre(points: &[Vec3]) -> Vec3 {
        points.iter().copied().sum::<Vec3>() / points.len() as f64
    }

    fn fastest(&self) -> f64 {
        self.state.particle_qd.host().map_or(f64::NAN, |v| {
            v.iter().map(|v| v.length()).fold(0.0, f64::max)
        })
    }
}

impl Scene for JellyCube {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            Solver::step(
                &mut self.solver,
                &self.model,
                &self.state,
                &self.control,
                &self.contacts,
                DT,
                &mut self.next,
            )?;
            std::mem::swap(&mut self.state, &mut self.next);
            self.time += DT;
        }
        let points = self.points();
        let volume = self.volume(&points);
        self.volume_error = self
            .volume_error
            .max((volume / self.rest_volume - 1.0).abs());
        let low = points.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        self.lowest = self.lowest.min(low);
        if self.first_contact.is_none() && low < RADIUS + 0.005 {
            self.first_contact = Some(self.time);
        }
        if self.first_contact.is_some_and(|t| self.time > t + 0.15) {
            self.peak_after_contact = self.peak_after_contact.max(Self::centre(&points).y);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let s = (self.time / PAN).min(1.0);
        let height = VIEW_Y[0] + (VIEW_Y[1] - VIEW_Y[0]) * s * s * (3.0 - 2.0 * s);
        canvas.focus = Some(Vec3::new(ASIDE[0], height, ASIDE[1]));
        let points = self.points();
        canvas.surface(
            &points,
            &self.surface,
            palette::mix(palette::LIME, palette::TEAL, 0.35),
        );
        let volume = self.volume(&points);
        canvas.text(format!(
            "volume of rest  {:8.2} %",
            100.0 * volume / self.rest_volume
        ));
        canvas.text(format!("centre height   {:8.3} m", Self::centre(&points).y));
        canvas.text(format!("lowest node     {:8.2} mm", self.lowest * 1e3));
        canvas.text(format!(
            "largest change  {:8.2} %",
            100.0 * self.volume_error
        ));
    }

    fn sample(&self) -> Result<Sample> {
        let finite = self.state.particle_q.host()?.iter().all(|p| p.is_finite())
            && self.state.particle_qd.host()?.iter().all(|v| v.is_finite());
        let low = self
            .points()
            .iter()
            .map(|p| p.y)
            .fold(f64::INFINITY, f64::min);
        Ok(Sample {
            finite,
            energy: None,
            clearance: Some(low - RADIUS),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let points = self.points();
        let resting = Self::centre(&points).y;
        let low = points.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        let settled = self.volume(&points) / self.rest_volume - 1.0;
        let predicted = DENSITY * 9.81 * SIDE / (2.0 * bulk_modulus());
        vec![
            Check::at_most(
                "settled volume change",
                100.0 * settled.abs(),
                100.0 * 2.0 * predicted,
                "%",
            ),
            Check::at_least(
                "rebound of centre after impact",
                (self.peak_after_contact - resting) * 1e3,
                20.0,
                "mm",
            ),
            Check::at_most("fastest node at the end", self.fastest(), 0.1, "m/s"),
            Check::at_most(
                "resting gap to floor",
                (low - RADIUS).abs() * 1e3,
                5.0,
                "mm",
            ),
        ]
    }
}
