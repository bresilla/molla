//! Waves of gas in a straight pipe.
//!
//! The pipe is a row of cells that hold mass, momentum and energy. Between them the gas flows
//! as in a one-dimensional pipe without viscosity (second order in space and time, with the
//! HLLC flux); friction and heat loss act at the wall. Mass and energy are conserved exactly.

use crate::engine::Volume;
use crate::flow::orifice;
use crate::gas::{Contents, Gas, Thermo};
use molla_core::{Pack, Result, Unpack};
use molla_math::Real;
use std::f64::consts::PI;

/// Share of a cell that a wave may cross in one step.
const COURANT: Real = 0.8;
/// Relative change over a cell at an end of the pipe up to which the gas there has a slope.
const STEEP: Real = 0.2;

/// Resolved pipes in place of plain volumes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Waves {
    /// Longest cell, m.
    pub cell: Real,
    /// Length of the tail pipe of each collector, m.
    pub tail: Real,
    /// Wall shear over the dynamic pressure.
    pub friction: Real,
    /// Heat transfer over that of a steady flow with this friction.
    pub cooling: Real,
    /// Wall temperature, K.
    pub temperature: Real,
}

impl Default for Waves {
    fn default() -> Self {
        Self {
            cell: 0.05,
            tail: 1.5,
            friction: 0.006,
            cooling: 1.0,
            temperature: 650.0,
        }
    }
}

impl Waves {
    /// Length of a tail pipe of section `area` with the air that swings with it at its mouth.
    pub fn sounding(&self, area: Real) -> Real {
        self.tail + 0.6133 * (area / PI).sqrt()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Cell {
    /// Mass and the total energy, with that of the motion.
    held: Contents,
    momentum: Real,
    thermo: Thermo,
}

/// Local state: density, velocity, pressure, heat capacity ratio, the part of the internal
/// energy per mass that does not follow the pressure, and the mass fractions.
#[derive(Clone, Copy, Default)]
struct Local {
    rho: Real,
    u: Real,
    p: Real,
    gamma: Real,
    base: Real,
    share: [Real; 3],
}

impl Local {
    fn sound(&self) -> Real {
        (self.gamma * self.p / self.rho).sqrt()
    }

    /// Total energy per volume.
    fn energy(&self) -> Real {
        self.p / (self.gamma - 1.0) + self.rho * (self.base + 0.5 * self.u * self.u)
    }

    /// Total enthalpy per mass.
    fn enthalpy(&self) -> Real {
        (self.energy() + self.p) / self.rho
    }

    fn mirrored(&self) -> Self {
        Self {
            u: -self.u,
            ..*self
        }
    }
}

/// Flow through a section: mass and energy, and momentum with the pressure force.
#[derive(Clone, Copy, Default)]
struct Flux {
    held: Contents,
    momentum: Real,
}

/// What lies behind an end of the pipe.
#[derive(Clone, Copy)]
pub enum Edge<'a> {
    /// This much flows in.
    Flow(Contents),
    /// The whole section opens into this gas at rest.
    Open(&'a Volume),
}

/// A pipe filled with moving gas.
#[derive(Clone, Debug, PartialEq)]
pub struct Duct {
    pub area: Real,
    pub length: Real,
    cells: Vec<Cell>,
}

impl Duct {
    pub(crate) fn pack(&self, pack: &mut Pack) {
        pack.reals(&[self.area, self.length]);
        pack.whole(self.cells.len() as u64);
        for cell in &self.cells {
            pack.reals(&cell.held.numbers());
            pack.reals(&[cell.momentum]);
            pack.reals(&cell.thermo.numbers());
        }
    }

    pub(crate) fn unpack(from: &mut Unpack) -> Result<Self> {
        let [area, length] = from.reals()?;
        let mut cells = Vec::new();
        for _ in 0..from.count()? {
            let held = Contents::of_numbers(from.reals()?);
            let [momentum] = from.reals()?;
            let thermo = Thermo::of_numbers(from.reals()?);
            cells.push(Cell {
                held,
                momentum,
                thermo,
            });
        }
        Ok(Self {
            area,
            length,
            cells,
        })
    }
}

fn limited(a: Real, b: Real) -> Real {
    if a * b <= 0.0 {
        return 0.0;
    }
    let middle = 0.5 * (a + b);
    middle.signum() * middle.abs().min(2.0 * a.abs()).min(2.0 * b.abs())
}

/// HLLC flux per area from `l` to `r`.
fn between(l: &Local, r: &Local) -> Flux {
    let (cl, cr) = (l.sound(), r.sound());
    let (sl, sr) = ((l.u - cl).min(r.u - cr), (l.u + cl).max(r.u + cr));
    let (ml, mr) = (l.rho * (sl - l.u), r.rho * (sr - r.u));
    let middle = (r.p - l.p + ml * l.u - mr * r.u) / (ml - mr);
    let (s, m, side) = if middle >= 0.0 {
        (sl.min(0.0), ml, l)
    } else {
        (sr.max(0.0), mr, r)
    };
    let edge = if middle >= 0.0 { sl } else { sr };
    let mass = side.rho * side.u;
    let energy = side.energy();
    let mut flux = [mass, mass * side.u + side.p, (energy + side.p) * side.u];
    if s != 0.0 {
        let rho = m / (edge - middle);
        let star = energy / side.rho + (middle - side.u) * (middle + side.p / m);
        flux[0] += edge * (rho - side.rho);
        flux[1] += edge * (rho * middle - mass);
        flux[2] += edge * (rho * star - energy);
    }
    Flux {
        held: Contents {
            mass: side.share.map(|y| y * flux[0]),
            energy: flux[2],
        },
        momentum: flux[1],
    }
}

impl Duct {
    /// Pipe filled with gas at rest like that in `still`.
    pub fn new(area: Real, length: Real, cell: Real, still: &Volume) -> Self {
        let count = (length / cell).ceil().max(3.0);
        let share = area * length / count / still.size;
        let one = Cell {
            held: Contents::default().plus(&still.contents, share),
            momentum: 0.0,
            thermo: still.thermo,
        };
        Self {
            area,
            length,
            cells: vec![one; count as usize],
        }
    }

    fn cell_length(&self) -> Real {
        self.length / self.cells.len() as Real
    }

    fn local(&self, k: usize) -> Local {
        let (cell, size) = (&self.cells[k], self.area * self.cell_length());
        let total = cell.held.total();
        let (rho, u, p) = (total / size, cell.momentum / total, cell.thermo.pressure);
        let gamma = cell.thermo.gamma;
        let internal = cell.held.energy / total - 0.5 * u * u;
        Local {
            rho,
            u,
            p,
            gamma,
            base: internal - p / (rho * (gamma - 1.0)),
            share: cell.held.mass.map(|m| m / total),
        }
    }

    /// Mass and total energy of the gas.
    pub fn held(&self) -> Contents {
        let add = |sum: Contents, c: &Cell| sum.plus(&c.held, 1.0);
        self.cells.iter().fold(Contents::default(), add)
    }

    /// All gas mixed at rest, for a caller that wants one temperature of the pipe.
    pub fn mixed(&self, gas: &Gas) -> Volume {
        let (contents, size) = (self.held(), self.area * self.length);
        Volume {
            size,
            contents,
            thermo: contents.state(gas, size, &self.cells[0].thermo),
        }
    }

    /// Pressure along the pipe, Pa.
    pub fn pressures(&self) -> impl Iterator<Item = Real> + '_ {
        self.cells.iter().map(|c| c.thermo.pressure)
    }

    /// Velocity along the pipe, m/s.
    pub fn velocities(&self) -> impl Iterator<Item = Real> + '_ {
        self.cells.iter().map(|c| c.momentum / c.held.total())
    }

    /// Flow from `other` through a valve of effective area `valve` into the start of the pipe,
    /// with the pressure there that the wave leaving through the pipe asks for.
    pub fn through(&self, other: &Volume, valve: Real) -> Contents {
        if valve <= 0.0 {
            return Contents::default();
        }
        let (here, area, t) = (self.local(0), self.area, &other.thermo);
        let (c, inside) = (here.sound(), &self.cells[0].thermo);
        let flow = |p: Real| area * (here.rho * here.u + (p - here.p) / c);
        let excess = |p: Real| {
            let m = flow(p);
            if p <= t.pressure {
                return m - orifice(valve, t.pressure, t.temperature, t.r, t.gamma, p);
            }
            let u = m.min(0.0) / (here.rho * area);
            let rest = p + 0.5 * here.rho * u * u;
            m + orifice(
                valve,
                rest,
                inside.temperature,
                inside.r,
                inside.gamma,
                t.pressure,
            )
        };
        let mut low = 0.2 * here.p.min(t.pressure);
        let mut high = 1.5 * here.p.max(t.pressure) + here.rho * c * here.u.abs();
        let (mut below, mut above) = (excess(low), excess(high));
        let mut p = here.p;
        for _ in 0..40 {
            let value = excess(p);
            if value.abs() < 1e-7 * area * here.rho * c || high - low < 1e-9 * high {
                break;
            }
            if value < 0.0 {
                (low, below) = (p, value);
                above *= 0.7;
            } else {
                (high, above) = (p, value);
                below *= 0.7;
            }
            p = (low * above - high * below) / (above - below);
        }
        let m = flow(p);
        if m >= 0.0 {
            return other.contents.outflow(m, t.pressure, other.size);
        }
        Contents {
            mass: here.share.map(|y| y * m),
            energy: m * here.enthalpy(),
        }
    }

    /// Flux per area into the pipe through an end next to `here`, whose velocity points inward.
    fn end(&self, here: &Local, edge: &Edge) -> Flux {
        let (c, carried) = (here.sound(), here.rho * here.u);
        let pressure = |m: Real| here.p + c * (m - carried);
        let (m, p, held) = match edge {
            Edge::Flow(flow) => {
                let m = flow.total() / self.area;
                let held = Contents::default().plus(flow, 1.0 / self.area);
                (m, pressure(m), held)
            }
            Edge::Open(other) => {
                let t = &other.thermo;
                let m = carried + (t.pressure - here.p) / c;
                if m > 0.0 {
                    // The gas outside speeds up from rest into the pipe.
                    let scale = other.contents.total() / other.size * c;
                    let m = scale * ((1.0 + 2.0 * m / scale).sqrt() - 1.0);
                    let held = other.contents.outflow(m, t.pressure, other.size);
                    (m, pressure(m), held)
                } else {
                    let m = m.max(-here.rho * c);
                    let held = Contents {
                        mass: here.share.map(|y| y * m),
                        energy: m * here.enthalpy(),
                    };
                    (m, pressure(m), held)
                }
            }
        };
        Flux {
            held,
            momentum: p + m * m / here.rho,
        }
    }

    /// Moves the gas on by `time` and returns what came in through both ends and the heat that
    /// went into the wall.
    pub fn advance(
        &mut self,
        gas: &Gas,
        waves: &Waves,
        edges: [Edge; 2],
        time: Real,
    ) -> ([Contents; 2], Real) {
        let (n, dx) = (self.cells.len(), self.cell_length());
        let (mut came, mut lost) = ([Contents::default(); 2], 0.0);
        let (mut locals, mut faces) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut fluxes = Vec::with_capacity(n + 1);
        let mut left = time;
        while left > 1e-9 * time {
            locals.clear();
            locals.extend((0..n).map(|k| self.local(k)));
            let fastest = locals
                .iter()
                .fold(0.0, |m: Real, l| m.max(l.u.abs() + l.sound()));
            let steps = (left * fastest / (COURANT * dx)).ceil().max(1.0);
            let h = left / steps;
            left -= h;
            // States at both faces of each cell after half a step.
            faces.clear();
            faces.extend((0..n).map(|k| {
                let here = locals[k];
                // An end cell takes the slopes of the two next differences inward.
                let at = k.clamp(1, n - 2);
                let [a, middle, b] = [at - 1, at, at + 1].map(|i| &locals[i]);
                let slope = |f: fn(&Local) -> Real| limited(f(middle) - f(a), f(b) - f(middle));
                let (dr, du, dp) = (slope(|l| l.rho), slope(|l| l.u), slope(|l| l.p));
                // A steep front has no slope to carry on to the end of the pipe.
                let steep = dr.abs() > STEEP * here.rho
                    || dp.abs() > STEEP * here.p
                    || du.abs() > STEEP * here.sound();
                if at != k && steep {
                    return [here; 2];
                }
                let shares: [Real; 3] = [0, 1, 2]
                    .map(|i| limited(middle.share[i] - a.share[i], b.share[i] - middle.share[i]));
                let base = slope(|l| l.base);
                let half = 0.5 * h / dx;
                let c = here.sound();
                let rho = here.rho - half * (here.u * dr + here.rho * du);
                let u = here.u - half * (here.u * du + dp / here.rho);
                let p = here.p - half * (here.u * dp + here.rho * c * c * du);
                [-0.5, 0.5].map(|s| Local {
                    rho: rho + s * dr,
                    u: u + s * du,
                    p: p + s * dp,
                    gamma: here.gamma,
                    base: here.base + (s - half * here.u) * base,
                    share: [0, 1, 2].map(|i| here.share[i] + (s - half * here.u) * shares[i]),
                })
            }));
            let first = self.end(&faces[0][0], &edges[0]);
            let last = self.end(&faces[n - 1][1].mirrored(), &edges[1]);
            fluxes.clear();
            fluxes.push(first);
            fluxes.extend(
                faces
                    .windows(2)
                    .map(|f: &[[Local; 2]]| between(&f[0][1], &f[1][0])),
            );
            fluxes.push(Flux {
                held: Contents::default().plus(&last.held, -1.0),
                momentum: last.momentum,
            });
            let scale = h * self.area;
            came[0] = came[0].plus(&first.held, scale);
            came[1] = came[1].plus(&last.held, scale);
            let around = (4.0 * PI * self.area).sqrt() * dx;
            let size = self.area * dx;
            for (k, cell) in self.cells.iter_mut().enumerate() {
                let (a, b) = (&fluxes[k], &fluxes[k + 1]);
                cell.held = cell.held.plus(&a.held, scale).plus(&b.held, -scale);
                cell.momentum += scale * (a.momentum - b.momentum);
                let here = &locals[k];
                let t = &cell.thermo;
                let shear = 0.5 * waves.friction * here.rho * here.u.abs() * around;
                cell.momentum /= 1.0 + h * shear / cell.held.total();
                let capacity = t.gamma * t.r / (t.gamma - 1.0);
                let heat =
                    h * waves.cooling * shear * capacity * (t.temperature - waves.temperature);
                cell.held.energy -= heat;
                lost += heat;
                let moving = 0.5 * cell.momentum * cell.momentum / cell.held.total();
                let rest = Contents {
                    energy: cell.held.energy - moving,
                    ..cell.held
                };
                cell.thermo = rest.follow(gas, size, t);
            }
        }
        (came, lost)
    }
}

#[cfg(test)]
#[path = "duct_tests.rs"]
mod tests;
