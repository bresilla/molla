use crate::grid::{Faces, Grid, Side, build, largest, total};
use crate::invalid;
use crate::poisson::{Poisson, Solve};
use crate::transport::Field;
use molla_core::Result;
use molla_math::{Real, Vec3};

/// Share of the new pressure and friction in a step. A half is second order in time but lets
/// the pressure swing from step to step for ever; this share damps the swing by a fifth per step.
const NEW_SHARE: Real = 0.55;
/// Largest `viscosity dt / spacing^2` of the explicit friction.
const FRICTION_LIMIT: Real = 1.0 / 12.0;
const MOST_ITERATIONS: usize = 200;

/// What a [`GasBox`] is built from.
#[derive(Clone, Debug, PartialEq)]
pub struct GasConfig {
    pub grid: Grid,
    /// Lower and upper side across X, Y and Z.
    pub sides: [[Side; 2]; 3],
    /// Density (kg/m^3).
    pub density: Real,
    /// Kinematic viscosity (m^2/s).
    pub viscosity: Real,
    /// Largest net flow out of a cell over the largest flow through a face.
    pub tolerance: Real,
}

impl GasConfig {
    /// Air at 20 °C between six openings.
    pub fn new(grid: Grid) -> Self {
        Self {
            grid,
            sides: [[Side::Open; 2]; 3],
            density: 1.204,
            viscosity: 1.516e-5,
            tolerance: 1e-6,
        }
    }

    fn check(&self) -> Result<()> {
        let positive = [self.density, self.tolerance];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0))
            || !(self.viscosity.is_finite() && self.viscosity >= 0.0)
        {
            return Err(invalid("density, viscosity and tolerance out of range"));
        }
        for (axis, pair) in self.sides.iter().enumerate() {
            for side in pair {
                let sound = match side {
                    Side::NoSlip(v) => v.is_finite() && v[axis] == 0.0,
                    Side::Flow(v) => v.is_finite(),
                    Side::Slip | Side::Open => true,
                };
                if !sound {
                    return Err(invalid("a wall can only move within its plane"));
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Diagnostics {
    /// Largest net flow out of a cell, as a velocity through one of its faces (m/s).
    pub leak: Real,
    /// Largest velocity through a face (m/s).
    pub speed: Real,
    /// Kinetic energy of the air (J).
    pub energy: Real,
}

/// Rates of the last step, for the next one.
#[derive(Clone, Debug)]
struct Past {
    dt: Real,
    velocity: Faces,
    friction: Faces,
    /// Acceleration by the pressure.
    push: Faces,
}

/// A box of moving air on the processor.
#[derive(Clone, Debug)]
pub struct GasBox {
    config: GasConfig,
    velocity: Faces,
    pressure: Vec<Real>,
    poisson: Poisson,
    past: Option<Past>,
    solve: Solve,
    time: Real,
}

impl GasBox {
    /// Air at rest, apart from what the sides prescribe.
    pub fn new(config: GasConfig) -> Result<Self> {
        config.check()?;
        let grid = config.grid;
        let k = grid.faces(|axis, _, p| match grid.side(axis, p) {
            None => 1.0 / config.density,
            Some(s) if config.sides[axis][s] == Side::Open => 2.0 / config.density,
            Some(_) => 0.0,
        });
        let mut gas = Self {
            velocity: grid.faces(|_, _, _| 0.0),
            pressure: vec![0.0; grid.cell_count()],
            poisson: Poisson::new(grid.cells, k),
            past: None,
            solve: Solve::default(),
            time: 0.0,
            config,
        };
        gas.set_velocity(|_| Vec3::ZERO)?;
        Ok(gas)
    }

    pub fn config(&self) -> &GasConfig {
        &self.config
    }

    pub fn time(&self) -> Real {
        self.time
    }

    /// Velocity through the faces (m/s).
    pub fn face_velocity(&self) -> &Faces {
        &self.velocity
    }

    /// Pressure in the cells over that beyond the openings (Pa), or over the mean of a closed
    /// box.
    pub fn pressure(&self) -> &[Real] {
        &self.pressure
    }

    /// The last pressure solve.
    pub fn solve(&self) -> Solve {
        self.solve
    }

    /// Air velocity at `point`; outside the box that at the nearest side.
    pub fn velocity_at(&self, point: Vec3) -> Vec3 {
        let grid = &self.config.grid;
        self.field(&self.velocity)
            .velocity((point - grid.origin) / grid.spacing)
    }

    /// Start again from this velocity, freed of its divergence.
    pub fn set_velocity(&mut self, f: impl Fn(Vec3) -> Vec3 + Sync) -> Result<()> {
        let grid = self.config.grid;
        let wished = grid.faces(|axis, _, p| f(grid.face_position(axis, p))[axis]);
        if wished.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("velocity must be finite"));
        }
        let mut potential = vec![0.0; grid.cell_count()];
        self.velocity = self.freed(wished, &mut potential)?.0;
        self.pressure.fill(0.0);
        self.past = None;
        Ok(())
    }

    fn field<'a>(&'a self, faces: &'a Faces) -> Field<'a> {
        Field {
            grid: &self.config.grid,
            sides: &self.config.sides,
            faces,
        }
    }

    /// Velocity through a face that no pressure changes.
    fn fixed(&self, axis: usize, p: [usize; 3]) -> Option<Real> {
        let side = self.config.grid.side(axis, p)?;
        self.config.sides[axis][side].through(axis)
    }

    /// `velocity` without divergence, and what the gradient of `potential` took from it.
    fn freed(&mut self, mut velocity: Faces, potential: &mut [Real]) -> Result<(Faces, Faces)> {
        let grid = self.config.grid;
        for axis in 0..3 {
            let n = grid.face_cells(axis);
            for (i, v) in velocity[axis].iter_mut().enumerate() {
                let p = [i % n[0], i / n[0] % n[1], i / (n[0] * n[1])];
                if let Some(fixed) = self.fixed(axis, p) {
                    *v = fixed;
                }
            }
        }
        let b = build(grid.cells, |_, p| -outflow(&grid, &velocity, p));
        let speed = (0..3)
            .map(|a| largest(velocity[a].len(), |i| velocity[a][i]))
            .fold(0.0, |a: Real, b| if b.is_nan() { b } else { a.max(b) });
        if !speed.is_finite() {
            return Err(invalid("the air left the range of numbers"));
        }
        let limit = self.config.tolerance * speed;
        self.solve = self.poisson.solve(&b, potential, limit, MOST_ITERATIONS);
        if self.solve.residual > limit {
            return Err(invalid("the pressure solve did not converge"));
        }
        let change = grid.faces(|axis, _, p| {
            if self.fixed(axis, p).is_some() {
                return 0.0;
            }
            let value = |on: bool, q: [usize; 3]| {
                if on {
                    potential[grid.cell_index(q)]
                } else {
                    0.0
                }
            };
            let mut below = p;
            below[axis] = below[axis].saturating_sub(1);
            let (low, high) = (p[axis] > 0, p[axis] < grid.cells[axis]);
            let weight = if low && high { 1.0 } else { 2.0 };
            (value(high, p) - value(low, below)) * weight / self.config.density
        });
        for axis in 0..3 {
            for (v, c) in velocity[axis].iter_mut().zip(&change[axis]) {
                *v -= c;
            }
        }
        Ok((velocity, change))
    }

    /// Advance by `dt` (s).
    pub fn step(&mut self, dt: Real) -> Result<()> {
        let (grid, viscosity) = (self.config.grid, self.config.viscosity);
        let h = grid.spacing;
        if !(dt.is_finite() && dt > 0.0) || viscosity * dt / (h * h) > FRICTION_LIMIT {
            return Err(invalid(
                "the step must be positive and short enough for friction",
            ));
        }
        let now = self.field(&self.velocity);
        let friction = grid.faces(|a, _, p| viscosity / (h * h) * now.spread(a, p));

        // The first step has no earlier rates and takes the new pressure alone.
        let share = if self.past.is_some() { NEW_SHARE } else { 1.0 };
        let past = self.past.as_ref();
        let ahead = |now: Real, before: Option<Real>, steps: Real| match (before, past) {
            (Some(before), Some(past)) => now + (now - before) * steps * dt / past.dt,
            _ => now,
        };
        let old = (1.0 - share) * dt;
        let start = grid.faces(|a, i, _| {
            let push = past.map_or(0.0, |p| p.push[a][i]);
            self.velocity[a][i] + old * (friction[a][i] - push)
        });
        let halfway =
            grid.faces(|a, i, _| ahead(self.velocity[a][i], past.map(|p| p.velocity[a][i]), 0.5));
        let mut next = self.field(&start).carried(&self.field(&halfway), dt);
        for a in 0..3 {
            for (i, v) in next[a].iter_mut().enumerate() {
                let friction = ahead(friction[a][i], past.map(|p| p.friction[a][i]), 1.0);
                *v += share * dt * friction;
            }
        }

        // The potential is the pressure times the time it acts, over the cell width.
        let scale = share * dt / h;
        let mut potential: Vec<Real> = self.pressure.iter().map(|p| p * scale).collect();
        let (velocity, mut push) = self.freed(next, &mut potential)?;
        push.iter_mut().flatten().for_each(|v| *v /= share * dt);
        for (p, v) in self.pressure.iter_mut().zip(&potential) {
            *p = v / scale;
        }
        self.past = Some(Past {
            dt,
            velocity: std::mem::replace(&mut self.velocity, velocity),
            friction,
            push,
        });
        self.time += dt;
        Ok(())
    }

    pub fn diagnostics(&self) -> Diagnostics {
        let grid = &self.config.grid;
        let leak = build(grid.cells, |_, p| outflow(grid, &self.velocity, p));
        let speed = |a: usize| largest(self.velocity[a].len(), |i| self.velocity[a][i]);
        // Faces on the sides of the box carry half a cell of air.
        let energy = build(grid.cells, |_, p| {
            let squares = |a: usize| {
                let mut q = p;
                q[a] += 1;
                let [low, high] = [p, q].map(|p| self.velocity[a][grid.face_index(a, p)]);
                0.5 * (low * low + high * high)
            };
            0.5 * self.config.density * (squares(0) + squares(1) + squares(2))
        });
        Diagnostics {
            leak: largest(leak.len(), |i| leak[i]),
            speed: speed(0).max(speed(1)).max(speed(2)),
            energy: total(energy.len(), |i| energy[i]) * grid.spacing.powi(3),
        }
    }
}

/// Sum of the velocities out of a cell.
fn outflow(grid: &Grid, velocity: &Faces, p: [usize; 3]) -> Real {
    (0..3)
        .map(|a| {
            let mut q = p;
            q[a] += 1;
            velocity[a][grid.face_index(a, q)] - velocity[a][grid.face_index(a, p)]
        })
        .sum()
}
