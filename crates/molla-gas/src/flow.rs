use crate::contents::{AIR, Contents, SMOKE, VOLUME};
use crate::grid::{Faces, Grid, Side, build, index, largest, total};
use crate::invalid;
use crate::particles::{Gas, Surface};
use crate::poisson::{Poisson, Solve};
use crate::solids::{Cut, Load, Push, Solid, Within, nearest};
use crate::transport::Field;
use molla_core::Result;
use molla_granular::{SdfGrid, SdfId};
use molla_math::{Real, Vec3};

/// Share of the new pressure and friction in a step. A half is second order in time but lets
/// the pressure swing from step to step for ever; this share damps the swing by a fifth per step.
const NEW_SHARE: Real = 0.55;
/// Largest `viscosity dt / spacing^2` of the explicit friction.
const FRICTION_LIMIT: Real = 1.0 / 12.0;
/// Steps after a start or a move of a solid that take nothing from the step before: its pressure
/// can be that of a blow.
const CALM: usize = 2;
const MOST_ITERATIONS: usize = 200;
/// Specific heat of air at constant pressure (J/(kg K)).
const HEAT_CAPACITY: Real = 1006.0;

/// What a [`GasBox`] is built from.
#[derive(Clone, Debug, PartialEq)]
pub struct GasConfig {
    pub grid: Grid,
    /// Lower and upper side across X, Y and Z.
    pub sides: [[Side; 2]; 3],
    /// Density (kg/m^3) and temperature (K) of the air around the box.
    pub density: Real,
    pub temperature: Real,
    /// Kinematic viscosity (m^2/s).
    pub viscosity: Real,
    pub gravity: Vec3,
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
            temperature: 293.15,
            viscosity: 1.516e-5,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            tolerance: 1e-6,
        }
    }

    fn check(&self) -> Result<()> {
        let positive = [self.density, self.temperature, self.tolerance];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0))
            || !(self.viscosity.is_finite() && self.viscosity >= 0.0)
            || !self.gravity.is_finite()
        {
            return Err(invalid(
                "density, temperature, viscosity, gravity or tolerance out of range",
            ));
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

/// A ball in which gas, smoke or heat is added, strongest in its middle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Source {
    pub centre: Vec3,
    pub radius: Real,
    /// Added gas (m^3/s) and its temperature (K).
    pub flow: Real,
    pub temperature: Real,
    /// Added smoke (kg/s).
    pub smoke: Real,
    /// Heat given to the air in the ball (W).
    pub heat: Real,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Diagnostics {
    /// Largest net flow out of a cell that no source feeds, as a velocity through one of its
    /// faces (m/s).
    pub leak: Real,
    /// Largest velocity through a face (m/s).
    pub speed: Real,
    /// Kinetic energy of the air (J).
    pub energy: Real,
    /// Momentum of the air (N s).
    pub momentum: Vec3,
    /// Mass of the smoke, and of the part shut into solids where no air reaches it (kg).
    pub smoke: Real,
    pub buried_smoke: Real,
    /// Largest difference between the volume of what a cell holds and the free volume of the
    /// cell, in cells. Moving solids cause it; it tells how far concentrations can be off.
    pub strain: Real,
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
    /// Mean pressure over the last step.
    felt: Vec<Real>,
    poisson: Poisson,
    past: Option<Past>,
    /// Steps still to go without the past.
    unsettled: usize,
    solve: Solve,
    time: Real,
    solids: Vec<Solid>,
    /// Solids at the end of the next step, if they move.
    ahead: Option<Vec<Solid>>,
    shapes: Vec<SdfGrid>,
    cut: Cut,
    loads: Vec<Load>,
    /// What the air in the box does to each solid, whether its load comes from it or not.
    pushes: Vec<Load>,
    contents: Contents,
    /// Whether temperature or smoke differ anywhere.
    mixed: bool,
    sources: Vec<Source>,
    /// One over the density at the faces.
    lightness: Faces,
}

impl GasBox {
    /// Air at rest, apart from what the sides prescribe.
    pub fn new(config: GasConfig) -> Result<Self> {
        config.check()?;
        let grid = config.grid;
        let cut = Cut::new(&grid, &[], &[]);
        let empty = grid.faces(|_, _, _| 0.0);
        let mut gas = Self {
            pressure: vec![0.0; grid.cell_count()],
            felt: vec![0.0; grid.cell_count()],
            poisson: Poisson::new(grid.cells, empty.clone()),
            past: None,
            unsettled: CALM,
            solve: Solve::default(),
            time: 0.0,
            solids: Vec::new(),
            ahead: None,
            shapes: Vec::new(),
            loads: Vec::new(),
            pushes: Vec::new(),
            contents: Contents::new(&cut, config.density),
            mixed: false,
            sources: Vec::new(),
            lightness: empty.clone(),
            velocity: empty,
            cut,
            config,
        };
        gas.weigh();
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

    /// Density of air and smoke at `point` (kg/m^3).
    pub fn density_at(&self, point: Vec3) -> Real {
        self.cell_value(point, |i| self.contents.density(i))
            .unwrap_or(self.config.density)
    }

    /// Smoke at `point` (kg/m^3).
    pub fn smoke_at(&self, point: Vec3) -> Real {
        self.cell_value(point, |i| self.contents.per_volume(SMOKE, i))
            .unwrap_or(0.0)
    }

    /// Temperature at `point` (K).
    pub fn temperature_at(&self, point: Vec3) -> Real {
        let air = self.cell_value(point, |i| self.contents.per_volume(AIR, i));
        self.config.temperature * self.config.density / air.unwrap_or(self.config.density)
    }

    /// Mean over the open cells around a point in the box, weighted by nearness.
    fn cell_value(&self, point: Vec3, value: impl Fn(usize) -> Real) -> Option<Real> {
        let grid = &self.config.grid;
        let x = (point - grid.origin) / grid.spacing;
        let n = grid.cells;
        if !(0..3).all(|a| x[a] >= 0.0 && x[a] <= n[a] as Real) {
            return None;
        }
        let (mut sum, mut weights) = (0.0, 0.0);
        for c in 0..8 {
            let mut p = [0; 3];
            let mut w = 1.0;
            for a in 0..3 {
                let s = x[a] - 0.5;
                let low = s.floor();
                let up = c >> a & 1;
                w *= if up == 1 { s - low } else { 1.0 - s + low };
                p[a] = (low + up as Real).clamp(0.0, n[a] as Real - 1.0) as usize;
            }
            let i = index(n, p);
            if self.cut.free[i] > 0.0 {
                sum += w * value(i);
                weights += w;
            }
        }
        (weights > 1e-9).then(|| sum / weights)
    }

    /// Start again from this velocity, freed of its divergence.
    pub fn set_velocity(&mut self, f: impl Fn(Vec3) -> Vec3 + Sync) -> Result<()> {
        let grid = self.config.grid;
        let wished = grid.faces(|axis, _, p| f(grid.face_position(axis, p))[axis]);
        if wished.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("velocity must be finite"));
        }
        self.arrive();
        let mut potential = vec![0.0; grid.cell_count()];
        self.velocity = self.freed(wished, &mut potential, &[])?.0;
        self.continue_into_solids(Within::Closed);
        self.pressure.fill(0.0);
        self.past = None;
        self.unsettled = CALM;
        Ok(())
    }

    /// Set temperature (K) and smoke (kg/m^3) everywhere.
    pub fn set_contents(&mut self, f: impl Fn(Vec3) -> (Real, Real)) -> Result<()> {
        let grid = self.config.grid;
        self.arrive();
        let mut contents = Contents::new(&self.cut, self.config.density);
        for i in 0..grid.cell_count() {
            let p = [
                i % grid.cells[0],
                i / grid.cells[0] % grid.cells[1],
                i / (grid.cells[0] * grid.cells[1]),
            ];
            let (kelvin, smoke) = f(grid.cell_position(p));
            if !(kelvin.is_finite() && kelvin > 0.0 && smoke.is_finite() && smoke >= 0.0) {
                return Err(invalid(
                    "temperature must be positive and smoke not negative",
                ));
            }
            contents.parts[AIR][i] *= self.config.temperature / kelvin;
            contents.parts[SMOKE][i] = smoke * self.cut.free[i];
        }
        self.contents = contents;
        self.mixed = true;
        self.weigh();
        Ok(())
    }

    /// Sources of gas, smoke and heat from the next step on.
    pub fn set_sources(&mut self, sources: &[Source]) -> Result<()> {
        for s in sources {
            let amounts = [s.flow, s.smoke, s.heat];
            let positive = [s.radius, s.temperature];
            if !s.centre.is_finite()
                || positive.iter().any(|v| !(v.is_finite() && *v > 0.0))
                || amounts.iter().any(|v| !(v.is_finite() && *v >= 0.0))
            {
                return Err(invalid("source out of range"));
            }
        }
        let closed = self.config.sides.iter().flatten().all(|s| *s != Side::Open);
        if closed && sources.iter().any(|s| s.flow > 0.0 || s.heat > 0.0) {
            return Err(invalid("a source needs an open side"));
        }
        self.mixed |= !sources.is_empty();
        self.sources = sources.to_vec();
        Ok(())
    }

    /// Register a shape given by distances, for [`ColliderShape::Grid`](molla_granular::ColliderShape::Grid).
    pub fn add_shape(&mut self, shape: SdfGrid) -> SdfId {
        self.shapes.push(shape);
        SdfId(self.shapes.len() as u32 - 1)
    }

    /// The solids at their places at the end of the next step. A solid must not move further
    /// than a cell or two between steps.
    pub fn set_solids(&mut self, solids: &[Solid]) {
        self.ahead = None;
        if self.solids == solids {
            return;
        }
        self.unsettled = CALM;
        if self.solids.len() == solids.len() {
            self.ahead = Some(solids.to_vec());
        } else {
            self.place(solids);
            self.continue_into_solids(Within::Closed);
        }
    }

    /// Put solids to a waiting place now.
    fn arrive(&mut self) {
        if let Some(solids) = self.ahead.take() {
            self.place(&solids);
        }
    }

    fn place(&mut self, solids: &[Solid]) {
        let grid = self.config.grid;
        self.solids = solids.to_vec();
        let before = std::mem::replace(&mut self.cut, Cut::new(&grid, solids, &self.shapes));
        if self.mixed {
            self.contents.squeeze(&grid, &self.cut);
        } else {
            self.contents = Contents::new(&self.cut, self.config.density);
        }
        // Cells that were shut start with the pressure around them.
        let n = grid.cells;
        let known = |i: usize| before.free[i] > 0.0;
        for i in 0..grid.cell_count() {
            if known(i) || self.cut.free[i] == 0.0 {
                continue;
            }
            let p = [i % n[0], i / n[0] % n[1], i / (n[0] * n[1])];
            let (mut sum, mut count) = (0.0, 0.0);
            for a in 0..3 {
                for up in [false, true] {
                    let mut q = p;
                    if up && p[a] + 1 < n[a] {
                        q[a] += 1;
                    } else if !up && p[a] > 0 {
                        q[a] -= 1;
                    }
                    if known(index(n, q)) {
                        sum += self.pressure[index(n, q)];
                        count += 1.0;
                    }
                }
            }
            self.pressure[i] = if count > 0.0 { sum / count } else { 0.0 };
        }
        self.loads = vec![Load::default(); solids.len()];
        self.pushes = self.loads.clone();
        self.weigh();
    }

    pub fn solids(&self) -> &[Solid] {
        &self.solids
    }

    /// Mean load on each solid over the last step, to be put on its body. Zero for a solid with
    /// [`Push::Formula`].
    pub fn loads(&self) -> &[Load] {
        &self.loads
    }

    /// Mean load of the air in the box on each solid over the last step, also on those with
    /// [`Push::Formula`]: for comparison and for the balance of momentum, not for a body.
    pub fn pushes(&self) -> &[Load] {
        &self.pushes
    }

    fn handed_out(&self, loads: &[Load]) -> Vec<Load> {
        let hand_out = |(solid, load): (&Solid, &Load)| match solid.push {
            Push::Air => *load,
            Push::Formula => Load::default(),
        };
        self.solids.iter().zip(loads).map(hand_out).collect()
    }

    /// Mean force of the air on a side of the box over the last step by pressure (N), outwards.
    pub fn side_force(&self, axis: usize, upper: bool) -> Real {
        let grid = &self.config.grid;
        let n = grid.cells;
        let at = if upper { n[axis] - 1 } else { 0 };
        let area = grid.spacing * grid.spacing;
        total(grid.cell_count(), |i| {
            let p = [i % n[0], i / n[0] % n[1], i / (n[0] * n[1])];
            if p[axis] == at { self.felt[i] } else { 0.0 }
        }) * area
    }

    /// Nearest surface of the solids, for particles.
    pub fn surface(&self, point: Vec3) -> Option<Surface> {
        let (s, distance, normal) = nearest(&self.solids, &self.shapes, point)?;
        Some(Surface {
            distance,
            normal,
            velocity: self.solids[s].velocity(point),
        })
    }

    fn field<'a>(&'a self, faces: &'a Faces) -> Field<'a> {
        Field {
            grid: &self.config.grid,
            sides: &self.config.sides,
            faces,
        }
    }

    /// Mass of the air that moves with a face between two cells (kg).
    fn air_mass(&self, axis: usize, i: usize) -> Real {
        self.cut.open[axis][i] / self.lightness[axis][i] * self.config.grid.spacing.powi(3)
    }

    fn continue_into_solids(&mut self, within: Within) {
        let values = self.cut.extend(&self.field(&self.velocity), within);
        for set in values {
            self.velocity[set.axis][set.face] = set.value;
        }
    }

    /// Bring the pressure equation up to date with solids and density.
    fn weigh(&mut self) {
        let grid = self.config.grid;
        let ambient = self.config.density;
        self.lightness = if self.mixed {
            let density = build(grid.cells, |i, _| self.contents.density(i));
            grid.faces(|axis, _, p| {
                let mut below = p;
                below[axis] = below[axis].saturating_sub(1);
                let mut above = p;
                above[axis] = above[axis].min(grid.cells[axis] - 1);
                let pair = [below, above].map(|q| grid.cell_index(q));
                let open = pair.iter().filter(|i| self.cut.free[**i] > 0.0);
                let count = open.clone().count();
                let sum: Real = open.map(|i| density[*i]).sum();
                if count == 0 {
                    1.0 / ambient
                } else {
                    count as Real / sum
                }
            })
        } else {
            grid.faces(|_, _, _| 1.0 / ambient)
        };
        let k = grid.faces(|axis, i, p| {
            let weight = match grid.side(axis, p) {
                None => 1.0,
                Some(s) if self.config.sides[axis][s] == Side::Open => 2.0,
                Some(_) => 0.0,
            };
            weight * self.cut.open[axis][i] * self.lightness[axis][i]
        });
        self.poisson = Poisson::new(grid.cells, k);
    }

    /// Velocity through a face that no pressure changes.
    fn fixed(&self, axis: usize, p: [usize; 3]) -> Option<Real> {
        let side = self.config.grid.side(axis, p)?;
        self.config.sides[axis][side].through(axis)
    }

    /// Flow out of a cell through the open parts of its faces and with its solids (m/s).
    fn outflow(&self, velocity: &Faces, p: [usize; 3]) -> Real {
        let grid = &self.config.grid;
        let through = |axis: usize, p: [usize; 3]| {
            let i = grid.face_index(axis, p);
            let open = self.cut.open[axis][i];
            open * velocity[axis][i] + (1.0 - open) * self.cut.drift[axis][i]
        };
        (0..3)
            .map(|a| {
                let mut q = p;
                q[a] += 1;
                through(a, q) - through(a, p)
            })
            .sum()
    }

    /// `velocity` without divergence apart from the `supply` of the cells (m/s through a face),
    /// and what the gradient of `potential` took from it.
    fn freed(
        &mut self,
        mut velocity: Faces,
        potential: &mut [Real],
        supply: &[Real],
    ) -> Result<(Faces, Faces)> {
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
        let b = build(grid.cells, |i, p| {
            if self.cut.free[i] == 0.0 {
                0.0
            } else {
                supply.get(i).unwrap_or(&0.0) - self.outflow(&velocity, p)
            }
        });
        let mut speed = largest(supply.len(), |i| supply[i]);
        for faces in velocity.iter().chain(&self.cut.drift) {
            let most = largest(faces.len(), |i| faces[i]);
            speed = if most.is_nan() { most } else { speed.max(most) };
            if !speed.is_finite() {
                return Err(invalid("the air left the range of numbers"));
            }
        }
        let limit = self.config.tolerance * speed;
        self.solve = self.poisson.solve(&b, potential, limit, MOST_ITERATIONS);
        if self.solve.residual > limit {
            return Err(invalid("the pressure solve did not converge"));
        }
        let change = grid.faces(|axis, i, p| {
            if self.cut.open[axis][i] == 0.0 || self.fixed(axis, p).is_some() {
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
            (value(high, p) - value(low, below)) * weight * self.lightness[axis][i]
        });
        for axis in 0..3 {
            for (v, c) in velocity[axis].iter_mut().zip(&change[axis]) {
                *v -= c;
            }
        }
        Ok((velocity, change))
    }

    /// Add what the sources give in `dt` to the cells. Returns the added volume of every cell as
    /// a velocity through one of its faces.
    fn supply(&mut self, dt: Real) -> Result<Vec<Real>> {
        let grid = self.config.grid;
        let n = grid.cells;
        let mut supply = Vec::new();
        for s in &self.sources {
            supply.resize(grid.cell_count(), 0.0);
            let weight = build(n, |i, p| {
                let r = grid.cell_position(p).distance(s.centre) / s.radius;
                let inside = self.cut.free[i] > 0.0 && r < 1.0;
                if inside {
                    (1.0 - r * r) * self.cut.free[i]
                } else {
                    0.0
                }
            });
            let all = total(weight.len(), |i| weight[i]);
            if all <= 0.0 {
                return Err(invalid(
                    "a source lies in a solid, outside, or is under a cell wide",
                ));
            }
            let cell = grid.spacing.powi(3);
            let ambient = self.config.density * self.config.temperature;
            // Air of constant pressure swells with the heat it takes up.
            let volume = s.flow + s.heat / (HEAT_CAPACITY * ambient);
            let gains = [volume, s.flow * ambient / s.temperature, s.smoke];
            for (i, w) in weight.iter().enumerate().filter(|(_, w)| **w > 0.0) {
                for (part, gain) in [VOLUME, AIR, SMOKE].into_iter().zip(gains) {
                    self.contents.parts[part][i] += gain * dt * w / (all * cell);
                }
                supply[i] += volume * w / (all * grid.spacing * grid.spacing);
            }
        }
        Ok(supply)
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

        let past = self.past.as_ref().filter(|_| self.unsettled == 0);
        let share = if past.is_some() { NEW_SHARE } else { 1.0 };
        let ahead = |now: Real, before: Option<Real>, steps: Real| match (before, past) {
            (Some(before), Some(past)) => now + (now - before) * steps * dt / past.dt,
            _ => now,
        };
        // Weight less the lift of the air around the box.
        let ambient = self.config.density;
        let weight =
            |a: usize, i: usize| self.config.gravity[a] * (1.0 - ambient * self.lightness[a][i]);
        let old = (1.0 - share) * dt;
        let start = grid.faces(|a, i, _| {
            let push = past.map_or(0.0, |p| p.push[a][i]);
            self.velocity[a][i] + old * (friction[a][i] - push + weight(a, i))
        });
        let halfway =
            grid.faces(|a, i, _| ahead(self.velocity[a][i], past.map(|p| p.velocity[a][i]), 0.5));
        let mut next = self.field(&start).carried(&self.field(&halfway), dt);
        for a in 0..3 {
            for (i, v) in next[a].iter_mut().enumerate() {
                let friction = ahead(friction[a][i], past.map(|p| p.friction[a][i]), 1.0);
                *v += share * dt * (friction + weight(a, i));
            }
        }
        let mut loads = vec![Load::default(); self.solids.len()];
        self.cut.rub(
            &self.solids,
            &self.field(&self.velocity),
            |a, i| self.air_mass(a, i),
            viscosity / (h * h),
            &mut loads,
        );
        // The air was carried around the solids at their old places. Only now they move on.
        self.arrive();
        let values = self.cut.extend(&self.field(&next), Within::All);
        for set in values {
            let (a, i) = (set.axis, set.face);
            // What makes the air stick to a surface pushes back on it.
            let mut force = Vec3::ZERO;
            force[a] = self.air_mass(a, i) * (next[a][i] - set.value) / dt;
            let n = grid.face_cells(a);
            let p = [i % n[0], i / n[0] % n[1], i / (n[0] * n[1])];
            let arm = grid.face_position(a, p) - self.solids[set.solid].centre();
            loads[set.solid].friction += force;
            loads[set.solid].torque += arm.cross(force);
            next[a][i] = set.value;
        }

        // The potential is the pressure times the time it acts, over the cell width.
        let supply = self.supply(dt)?;
        let scale = share * dt / h;
        let mut potential: Vec<Real> = self.pressure.iter().map(|p| p * scale).collect();
        let (velocity, mut push) = self.freed(next, &mut potential, &supply)?;
        push.iter_mut().flatten().for_each(|v| *v /= share * dt);
        for ((p, v), felt) in self.pressure.iter_mut().zip(&potential).zip(&mut self.felt) {
            let new = v / scale;
            *felt = (1.0 - share) * *p + share * new;
            *p = new;
        }
        self.past = Some(Past {
            dt,
            velocity: std::mem::replace(&mut self.velocity, velocity),
            friction,
            push,
        });
        self.continue_into_solids(Within::Closed);
        self.cut
            .press(&self.solids, &self.shapes, &grid, &self.felt, &mut loads);
        self.loads = self.handed_out(&loads);
        self.pushes = loads;
        if self.mixed {
            self.contents.carry(&grid, &self.cut, &self.velocity, dt);
            self.weigh();
        }
        self.unsettled = self.unsettled.saturating_sub(1);
        self.time += dt;
        Ok(())
    }

    pub fn diagnostics(&self) -> Diagnostics {
        let grid = &self.config.grid;
        let cell = grid.spacing.powi(3);
        let leak = build(grid.cells, |i, p| {
            let fed = self.sources.iter().any(|s| {
                (s.flow > 0.0 || s.heat > 0.0)
                    && grid.cell_position(p).distance(s.centre) < s.radius
            });
            if self.cut.free[i] == 0.0 || fed {
                0.0
            } else {
                self.outflow(&self.velocity, p)
            }
        });
        let speed = |a: usize| largest(self.velocity[a].len(), |i| self.velocity[a][i]);
        // Faces on the sides of the box carry half a cell of air.
        let mass = |a: usize, i: usize| {
            let n = grid.face_cells(a);
            let p = [i % n[0], i / n[0] % n[1], i / (n[0] * n[1])];
            let half = if grid.side(a, p).is_some() { 0.5 } else { 1.0 };
            half * self.cut.open[a][i] / self.lightness[a][i]
        };
        let energy = |a: usize| {
            total(self.velocity[a].len(), |i| {
                0.5 * mass(a, i) * self.velocity[a][i].powi(2)
            })
        };
        let momentum =
            |a: usize| total(self.velocity[a].len(), |i| mass(a, i) * self.velocity[a][i]);
        Diagnostics {
            leak: largest(leak.len(), |i| leak[i]),
            speed: speed(0).max(speed(1)).max(speed(2)),
            energy: (energy(0) + energy(1) + energy(2)) * cell,
            momentum: Vec3::from_array([0, 1, 2].map(momentum)) * cell,
            smoke: self.contents.sum(SMOKE) * cell,
            buried_smoke: self.contents.buried(&self.cut, SMOKE) * cell,
            strain: self.contents.strain(&self.cut),
        }
    }
}

impl Gas for GasBox {
    fn velocity(&self, point: Vec3, _: Real) -> Vec3 {
        self.velocity_at(point)
    }
    fn density(&self, point: Vec3, _: Real) -> Real {
        self.density_at(point)
    }
    fn temperature(&self, point: Vec3, _: Real) -> Real {
        self.temperature_at(point)
    }
}
