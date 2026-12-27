//! Mechanisms that turn chamber pressure into shaft torque: any arrangement of
//! pistons on one crankshaft, and the rotary piston.
//!
//! Directions about the shaft are angles from upright in the sense the shaft
//! turns. In the plane across the shaft the first axis points upright and the
//! second a quarter turn further.

use molla_math::Real;
use std::f64::consts::{PI, TAU};

type Plane = [Real; 2];

/// Unit vector at an angle, and its derivative over the angle.
fn unit(angle: Real) -> [Plane; 2] {
    let (s, c) = angle.sin_cos();
    [[c, s], [-s, c]]
}

fn dot(a: Plane, b: Plane) -> Real {
    a[0] * b[0] + a[1] * b[1]
}

/// `a + k b`.
fn add(a: Plane, k: Real, b: Plane) -> Plane {
    [a[0] + k * b[0], a[1] + k * b[1]]
}

/// Bore, stroke and connecting rod length between pin centres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slider {
    pub bore: Real,
    pub stroke: Real,
    pub rod: Real,
}

impl Slider {
    pub fn area(&self) -> Real {
        0.25 * PI * self.bore * self.bore
    }

    /// Displacement of one cylinder, m³.
    pub fn displacement(&self) -> Real {
        self.area() * self.stroke
    }
}

/// Masses of one cylinder that move with the crank.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MovingMasses {
    /// Piston with pin and rings, kg.
    pub piston: Real,
    pub rod: Real,
    /// Rod inertia about its mass centre, kg·m².
    pub rod_inertia: Real,
    /// Mass centre of the rod from its big end, over the rod length.
    pub rod_centre: Real,
}

/// What the big end of a connecting rod turns on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BigEnd {
    CrankPin,
    /// Knuckle pin on the rod of another cylinder, `radius` from its crank pin
    /// and `angle` from its axis, with a rod of its own length.
    Knuckle {
        master: usize,
        radius: Real,
        angle: Real,
        rod: Real,
    },
}

/// One cylinder of a crankshaft.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrankCylinder {
    /// Direction of the cylinder axis.
    pub bank: Real,
    /// Direction of its crank pin at shaft angle zero.
    pub pin: Real,
    /// Shaft turn of the cycle in which it fires.
    pub turn: usize,
    pub big_end: BigEnd,
    /// Position along the shaft, m.
    pub along: Real,
}

impl CrankCylinder {
    /// Cylinder on `bank` whose crank pin is placed to fire at shaft angle `fires`.
    pub fn firing(bank: Real, fires: Real, along: Real) -> Self {
        Self {
            bank,
            pin: (bank - fires).rem_euclid(TAU),
            turn: (fires / TAU + 1e-9) as usize,
            big_end: BigEnd::CrankPin,
            along,
        }
    }

    /// Cylinder on `bank` with a given crank pin and firing turn.
    pub fn on_pin(bank: Real, pin: Real, turn: usize, along: Real) -> Self {
        Self {
            bank,
            pin,
            turn,
            big_end: BigEnd::CrankPin,
            along,
        }
    }

    /// Upright cylinders `pitch` apart that fire at even intervals in `order`.
    pub fn inline(order: &[usize], pitch: Real) -> Vec<Self> {
        Self::banks(&[0.0], order, pitch)
    }

    /// Cylinders in turn on two banks `angle` apart, neighbours `pitch` apart in
    /// pairs, that fire at even intervals in `order`. Flat engines have an angle of π.
    pub fn vee(angle: Real, order: &[usize], pitch: Real) -> Vec<Self> {
        Self::banks(&[-0.5 * angle, 0.5 * angle], order, pitch)
    }

    fn banks(banks: &[Real], order: &[usize], pitch: Real) -> Vec<Self> {
        let (n, rows) = (order.len(), banks.len());
        let middle = 0.5 * (n.div_ceil(rows) - 1) as Real;
        (0..n)
            .map(|i| {
                let place = order.iter().position(|&o| o == i).unwrap_or(0);
                let fires = 2.0 * TAU * place as Real / n as Real;
                let along = ((i / rows) as Real - middle) * pitch;
                Self::firing(banks[i % rows], fires, along)
            })
            .collect()
    }

    /// An odd number of cylinders around one crank pin: the first has the master
    /// rod of length `rod`, the others hang on knuckle pins at `radius` on it.
    pub fn radial(count: usize, rod: Real, radius: Real) -> Vec<Self> {
        (0..count)
            .map(|i| {
                let bank = TAU * i as Real / count as Real;
                let big_end = match i {
                    0 => BigEnd::CrankPin,
                    _ => BigEnd::Knuckle {
                        master: 0,
                        radius,
                        angle: bank,
                        rod: rod - radius,
                    },
                };
                Self {
                    bank,
                    pin: 0.0,
                    turn: i % 2,
                    big_end,
                    along: 0.0,
                }
            })
            .collect()
    }
}

/// Position of the moving parts of one cylinder in the plane across the shaft
/// and their change over the shaft angle.
#[derive(Clone, Copy, Debug)]
pub struct Linkage {
    pub big_end: Plane,
    pub big_end_rate: Plane,
    /// Piston pin from the shaft centre along the cylinder axis.
    pub height: Real,
    pub height_rate: Real,
}

/// Unbalanced inertia load of the reciprocating masses over the shaft speed
/// squared: force in kg·m and moment about the middle of the shaft in kg·m².
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Shake {
    pub force: [Real; 2],
    pub moment: [Real; 2],
}

/// Pistons on one crankshaft.
#[derive(Clone, Debug, PartialEq)]
pub struct Crankshaft {
    slider: Slider,
    masses: MovingMasses,
    cylinders: Vec<CrankCylinder>,
    cycle: Real,
    /// Shaft angle where each cylinder fires and the piston height there.
    tops: Vec<[Real; 2]>,
}

impl Crankshaft {
    /// Four-stroke crankshaft: each cylinder fires every second turn.
    pub fn new(
        slider: Slider,
        masses: MovingMasses,
        cylinders: Vec<CrankCylinder>,
    ) -> Result<Self, &'static str> {
        Self::with_strokes(slider, masses, cylinders, 4)
    }

    /// Crankshaft whose cylinders complete a cycle in 2 or 4 strokes.
    pub fn with_strokes(
        slider: Slider,
        masses: MovingMasses,
        cylinders: Vec<CrankCylinder>,
        strokes: usize,
    ) -> Result<Self, &'static str> {
        let half = 0.5 * slider.stroke;
        if !(slider.bore > 0.0 && half > 0.0 && slider.rod > half && slider.rod.is_finite()) {
            return Err("bore and stroke must be positive and the rod longer than the crank");
        }
        if !matches!(strokes, 2 | 4) || cylinders.is_empty() {
            return Err("a crankshaft needs cylinders with 2 or 4 strokes");
        }
        let turns = strokes / 2;
        for c in &cylinders {
            if !(c.bank.is_finite() && c.pin.is_finite() && c.along.is_finite()) || c.turn >= turns
            {
                return Err("cylinder directions must be finite and its turn within the cycle");
            }
            if let BigEnd::Knuckle {
                master,
                radius,
                rod,
                ..
            } = c.big_end
            {
                let direct = cylinders
                    .get(master)
                    .is_some_and(|m| m.big_end == BigEnd::CrankPin && m.pin == c.pin);
                if !(direct && radius >= 0.0 && rod > half + radius) {
                    return Err("an articulated rod needs a master on the same crank pin");
                }
            }
        }
        let mut shaft = Self {
            slider,
            masses,
            cylinders,
            cycle: PI * strokes as Real,
            tops: Vec::new(),
        };
        shaft.tops = (0..shaft.cylinders.len()).map(|i| shaft.top(i)).collect();
        Ok(shaft)
    }

    /// Firing angle and highest piston position, by bisection on the piston speed.
    fn top(&self, i: usize) -> [Real; 2] {
        let c = &self.cylinders[i];
        let near = c.bank - c.pin;
        let (mut lo, mut hi) = (near - 0.5, near + 0.5);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if self.linkage(i, mid).height_rate > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let found = 0.5 * (lo + hi);
        let within = (found + 1e-9).rem_euclid(TAU) - 1e-9;
        [within + TAU * c.turn as Real, self.linkage(i, found).height]
    }

    pub fn slider(&self) -> &Slider {
        &self.slider
    }

    pub fn masses(&self) -> &MovingMasses {
        &self.masses
    }

    pub fn cylinders(&self) -> &[CrankCylinder] {
        &self.cylinders
    }

    /// Position of the moving parts of cylinder `i` at a shaft angle.
    pub fn linkage(&self, i: usize, angle: Real) -> Linkage {
        let c = &self.cylinders[i];
        let [pin, turned] = unit(angle + c.pin);
        let r = 0.5 * self.slider.stroke;
        let (mut q, mut dq) = ([r * pin[0], r * pin[1]], [r * turned[0], r * turned[1]]);
        let mut rod = self.slider.rod;
        if let BigEnd::Knuckle {
            master,
            radius,
            angle: offset,
            rod: own,
        } = c.big_end
        {
            let m = self.linkage(master, angle);
            let [axis, _] = unit(self.cylinders[master].bank);
            let [turn, side] = unit(offset);
            let place = |along: Plane| {
                let k = radius / self.slider.rod;
                [
                    k * dot([turn[0], side[0]], along),
                    k * dot([turn[1], side[1]], along),
                ]
            };
            let d = place(add([m.height * axis[0], m.height * axis[1]], -1.0, q));
            let rate = [m.height_rate * axis[0], m.height_rate * axis[1]];
            let dd = place(add(rate, -1.0, dq));
            q = add(q, 1.0, d);
            dq = add(dq, 1.0, dd);
            rod = own;
        }
        let [axis, across] = unit(c.bank);
        let side = dot(q, across);
        let reach = (rod * rod - side * side).sqrt();
        Linkage {
            big_end: q,
            big_end_rate: dq,
            height: dot(q, axis) + reach,
            height_rate: dot(dq, axis) - side * dot(dq, across) / reach,
        }
    }

    /// Piston travel below its highest position.
    pub fn travel(&self, i: usize, angle: Real) -> Real {
        self.tops[i][1] - self.linkage(i, angle).height
    }

    /// Inertia of pistons and rods felt at the shaft.
    pub fn inertia(&self, angle: Real) -> Real {
        let m = &self.masses;
        let mut sum = 0.0;
        for (i, c) in self.cylinders.iter().enumerate() {
            let l = self.linkage(i, angle);
            let [axis, _] = unit(c.bank);
            let rod = add([l.height * axis[0], l.height * axis[1]], -1.0, l.big_end);
            let end = [l.height_rate * axis[0], l.height_rate * axis[1]];
            let rate = add(end, -1.0, l.big_end_rate);
            let centre = add(l.big_end_rate, m.rod_centre, rate);
            let turn = (rod[0] * rate[1] - rod[1] * rate[0]) / dot(rod, rod);
            sum += m.piston * l.height_rate * l.height_rate
                + m.rod * dot(centre, centre)
                + m.rod_inertia * turn * turn;
        }
        sum
    }

    /// Unbalanced load of the pistons and the piston share of the rods at a
    /// steady shaft speed. The rotating share of the rods counts as balanced
    /// on the crank webs.
    pub fn shake(&self, angle: Real) -> Shake {
        const STEP: Real = 1e-4;
        let mass = self.masses.piston + self.masses.rod_centre * self.masses.rod;
        let mut out = Shake::default();
        for (i, c) in self.cylinders.iter().enumerate() {
            let rate = |a: Real| self.linkage(i, a).height_rate;
            let load = -mass * (rate(angle + STEP) - rate(angle - STEP)) / (2.0 * STEP);
            let [axis, _] = unit(c.bank);
            out.force = add(out.force, load, axis);
            out.moment = add(out.moment, load * c.along, axis);
        }
        out
    }
}

/// Three-cornered rotors on one eccentric shaft, each turning at a third of the
/// shaft speed in a two-lobed housing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rotary {
    pub eccentricity: Real,
    /// Rotor centre to corner.
    pub radius: Real,
    pub width: Real,
    /// Rotors, their eccentrics spread evenly around the shaft.
    pub rotors: usize,
    pub mass: Real,
    /// Inertia of one rotor about its own centre, kg·m².
    pub inertia: Real,
}

impl Rotary {
    /// Point of the housing the rotor corners slide on, at a parameter in
    /// [0, 2π). The firing side is upright.
    pub fn housing(&self, t: Real) -> [Real; 2] {
        let [near, _] = unit(3.0 * t + PI);
        let [far, _] = unit(t);
        add(
            [self.radius * far[0], self.radius * far[1]],
            self.eccentricity,
            near,
        )
    }

    /// Corner `k` of a rotor whose first chamber is at chamber angle `angle`.
    pub fn corner(&self, k: usize, angle: Real) -> [Real; 2] {
        self.housing(angle / 3.0 + (2 * k + 1) as Real * PI / 3.0 - TAU / 3.0)
    }

    /// Centre of a rotor whose first chamber is at chamber angle `angle`.
    pub fn centre(&self, angle: Real) -> [Real; 2] {
        let [out, _] = unit(angle);
        [self.eccentricity * out[0], self.eccentricity * out[1]]
    }

    /// Displacement of one chamber, m³.
    pub fn displacement(&self) -> Real {
        3.0 * 3.0_f64.sqrt() * self.eccentricity * self.radius * self.width
    }
}

/// How the pressure of the working chambers acts on the shaft.
#[derive(Clone, Debug, PartialEq)]
pub enum Mechanism {
    Crank(Crankshaft),
    Rotary(Rotary),
}

impl Mechanism {
    pub fn chambers(&self) -> usize {
        match self {
            Self::Crank(c) => c.cylinders.len(),
            Self::Rotary(r) => 3 * r.rotors,
        }
    }

    /// Shaft angle of one full cycle of a chamber.
    pub fn cycle(&self) -> Real {
        match self {
            Self::Crank(c) => c.cycle,
            Self::Rotary(_) => 3.0 * TAU,
        }
    }

    /// Displacement of one chamber, m³.
    pub fn displacement(&self) -> Real {
        match self {
            Self::Crank(c) => c.slider.displacement(),
            Self::Rotary(r) => r.displacement(),
        }
    }

    /// Shaft angle in `[0, cycle)` where a chamber fires.
    pub fn fires(&self, chamber: usize) -> Real {
        match self {
            Self::Crank(c) => c.tops[chamber][0],
            Self::Rotary(r) => {
                let (rotor, face) = (chamber / 3, chamber % 3);
                let offset = rotor as Real / r.rotors as Real;
                (TAU * (face as Real + offset)).rem_euclid(3.0 * TAU)
            }
        }
    }

    /// Volume of a chamber above its smallest one and its change over the shaft angle.
    pub fn swept(&self, chamber: usize, angle: Real) -> [Real; 2] {
        match self {
            Self::Crank(c) => {
                let l = c.linkage(chamber, angle);
                let area = c.slider.area();
                [
                    area * (c.tops[chamber][1] - l.height),
                    -area * l.height_rate,
                ]
            }
            Self::Rotary(r) => {
                let turned = 2.0 / 3.0 * (angle - self.fires(chamber));
                let half = 0.5 * r.displacement();
                [half * (1.0 - turned.cos()), half * turned.sin() * 2.0 / 3.0]
            }
        }
    }

    /// Wall area around a chamber of `volume`: twice the bore area and the
    /// cylinder wall, or both flanks and both sides of the rotary chamber.
    pub fn wall_area(&self, volume: Real) -> Real {
        match self {
            Self::Crank(c) => 2.0 * c.slider.area() + 4.0 * volume / c.slider.bore,
            Self::Rotary(r) => {
                let flank = 3.0_f64.sqrt() * r.radius;
                2.0 * flank * r.width + 2.0 * volume / r.width
            }
        }
    }

    /// Length scale and mean speed of the gas at a shaft speed: bore and mean
    /// piston speed, or for the rotary the bore of equal face area and the mean
    /// speed of that face.
    pub fn gas_motion(&self, speed: Real) -> [Real; 2] {
        match self {
            Self::Crank(c) => [c.slider.bore, c.slider.stroke * speed / PI],
            Self::Rotary(r) => {
                let face = 3.0_f64.sqrt() * r.radius * r.width;
                let stroke = r.displacement() / face;
                [(4.0 * face / PI).sqrt(), stroke * speed / (1.5 * PI)]
            }
        }
    }

    /// Inertia of the moving parts felt at the shaft.
    pub fn inertia(&self, angle: Real) -> Real {
        match self {
            Self::Crank(c) => c.inertia(angle),
            Self::Rotary(r) => {
                let orbit = r.mass * r.eccentricity * r.eccentricity;
                r.rotors as Real * (orbit + r.inertia / 9.0)
            }
        }
    }

    /// Chambers that share a sliding seal;
    /// `None` stands for the crankcase.
    pub fn seals(&self) -> Vec<(usize, Option<usize>)> {
        match self {
            Self::Crank(c) => (0..c.cylinders.len()).map(|i| (i, None)).collect(),
            Self::Rotary(r) => (0..3 * r.rotors)
                .map(|i| (i, Some(i / 3 * 3 + (i + 1) % 3)))
                .collect(),
        }
    }

    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        if let Self::Rotary(r) = self {
            let positive = [r.eccentricity, r.radius, r.width].iter().all(|v| *v > 0.0);
            if !positive || r.rotors == 0 || r.radius < 4.0 * r.eccentricity {
                return Err("a rotary piston needs a radius over four times its eccentricity");
            }
        }
        Ok(())
    }
}
