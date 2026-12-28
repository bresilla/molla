//! Cloth flag on a post, in the wind at its middle.

use crate::harness::prelude::*;
use molla_core::WorldId;
use molla_sim::{ClothMaterial, Contacts, Control, Model, ModelBuilder, State};
use molla_solvers::vbd_air::Air;
use molla_solvers::{Solver, VbdSolver};
use molla_wind::Wind;

const LENGTH: f64 = 0.75;
const HOIST: f64 = 0.47;
const NX: u32 = 17;
const NY: u32 = 11;
/// Cotton bunting: areal density (kg/m²), thickness (m), bending rigidity (N m).
const DENSITY: f64 = 0.15;
const THICKNESS: f64 = 4.0e-4;
const BENDING: f64 = 1.0e-5;
const MEMBRANE: f64 = 825.0;
const RADIUS: f64 = 0.004;

pub struct Flag {
    foot: Vec3,
    top: f64,
    colour: Color32,
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: VbdSolver,
    triangles: Vec<[usize; 3]>,
    /// Way of the wind the cloth felt last (m/s).
    air: Vec3,
}

impl Flag {
    /// Flag at the top of a post of height `top` on `foot`, flying along x.
    pub fn new(foot: Vec3, top: f64, colour: Color32) -> Result<Self> {
        let mut b = ModelBuilder::new();
        let material = ClothMaterial::neo_hookean(MEMBRANE / THICKNESS, 0.35, THICKNESS, DENSITY)?
            .with_bending(BENDING)
            .with_max_stretch(0.03);
        let corner = foot + Vec3::Y * top;
        let along = Vec3::new(0.98, 0.0, 0.2) * LENGTH;
        let down = Vec3::NEG_Y * HOIST;
        let grid = b.add_cloth_sheet(corner, along, down, NX, NY, material, RADIUS, WorldId(0))?;
        for j in 0..NY {
            b.pin_particle(grid.particle(0, j));
        }
        let mut triangles = Vec::new();
        for j in 0..NY - 1 {
            for i in 0..NX - 1 {
                let [p, q, r, s] = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                    .map(|(x, y)| grid.particle(x, y) as usize);
                triangles.extend([[p, q, r], [p, r, s]]);
            }
        }
        let model = b.build()?;
        Ok(Self {
            foot,
            top,
            colour,
            state: model.state()?,
            next: model.state()?,
            control: model.control(),
            model,
            contacts: Contacts::with_capacity(1),
            solver: VbdSolver::new_cpu()
                .with_iterations(8)
                .with_substeps(4)
                .with_air(Air::new(Vec3::ZERO)),
            triangles,
            air: Vec3::ZERO,
        })
    }

    pub fn advance(&mut self, wind: &Wind, time: f64, dt: f64) -> Result<()> {
        let middle = Vec3::new(0.5 * LENGTH, self.top - 0.5 * HOIST, 0.0);
        self.air = wind.at(self.foot + middle, time);
        self.solver.set_wind(self.air);
        Solver::step(
            &mut self.solver,
            &self.model,
            &self.state,
            &self.control,
            &self.contacts,
            dt,
            &mut self.next,
        )?;
        std::mem::swap(&mut self.state, &mut self.next);
        Ok(())
    }

    /// Height of the middle of the free edge under that of the held edge (m).
    pub fn sag(&self) -> Result<f64> {
        let points = self.state.particle_q.host()?;
        let nx = NX as usize;
        let free = points.iter().skip(nx - 1).step_by(nx);
        let mean = free.map(|p| p.y).sum::<f64>() / f64::from(NY);
        Ok(self.top - 0.5 * HOIST - mean)
    }

    pub fn is_finite(&self) -> Result<bool> {
        Ok(self.state.particle_q.host()?.iter().all(|p| p.is_finite()))
    }

    pub fn draw(&self, canvas: &mut Canvas) {
        let tip = self.foot + Vec3::Y * (self.top + 0.03);
        canvas.capsule(self.foot, tip, 0.016, palette::IVORY);
        canvas.ball(tip, 0.035, self.colour);
        if let Ok(points) = self.state.particle_q.host() {
            canvas.fabric(points, &self.triangles, self.colour);
        }
    }
}
