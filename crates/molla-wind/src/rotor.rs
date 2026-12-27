//! The rotor of a wind turbine from its blade sections: lift and drag of each section against the
//! momentum that the air loses there, with the loss at tip and root (Glauert, Prandtl, Buhl).

use molla_math::{Real, Vec3};
use std::f64::consts::{PI, TAU};

/// Lift and drag of a blade section over its angle of attack.
#[derive(Clone, Debug, PartialEq)]
pub struct Polar {
    /// Angle (rad), lift and drag coefficient, by rising angle.
    rows: Vec<[Real; 3]>,
    /// Angle of the largest lift before the first fall, rad.
    stall: Real,
}

impl Polar {
    /// From rows of angle in degrees, lift and drag.
    pub fn from_degrees(rows: &[[Real; 3]]) -> Result<Self, &'static str> {
        if rows.len() < 2 || rows.windows(2).any(|w| w[0][0] >= w[1][0]) {
            return Err("a polar needs at least two rows of rising angle");
        }
        let last = rows[rows.len() - 1];
        if !(last[0] > 0.0 && last[0] < 80.0) || rows.iter().flatten().any(|v| !v.is_finite()) {
            return Err("a polar must be finite and end between 0 and 80 degrees");
        }
        let best = (rows.iter()).fold(
            rows[0],
            |best, row| if row[1] > best[1] { *row } else { best },
        );
        Ok(Self {
            rows: rows
                .iter()
                .map(|[a, l, d]| [a.to_radians(), *l, *d])
                .collect(),
            stall: best[0].to_radians(),
        })
    }

    pub fn stall(&self) -> Real {
        self.stall
    }

    /// Lift and drag at an angle of attack. Beyond the last row the section goes over into a flat
    /// plate, after Viterna and Corrigan (1982), for a blade of this length over its chord.
    pub fn at(&self, angle: Real, slenderness: Real) -> [Real; 2] {
        let n = self.rows.len();
        let [end, lift, drag] = self.rows[n - 1];
        if angle > end {
            let most = 1.11 + 0.018 * slenderness;
            let (s, c) = end.sin_cos();
            let k = (lift - most * s * c) * s / (c * c);
            let q = (drag - most * s * s) / c;
            let (s, c) = angle.min(0.5 * PI - 1e-3).sin_cos();
            return [most * s * c + k * c * c / s, most * s * s + q * c];
        }
        let i = self.rows.partition_point(|r| r[0] < angle).clamp(1, n - 1);
        let (a, b) = (self.rows[i - 1], self.rows[i]);
        let t = ((angle - a[0]) / (b[0] - a[0])).max(0.0);
        [1, 2].map(|k| a[k] + t * (b[k] - a[k]))
    }
}

/// A place along the blade.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Station {
    pub radius: Real,
    pub chord: Real,
    /// Nose of the section into the wind, rad.
    pub twist: Real,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Turbine {
    pub blades: usize,
    /// Radius of the hub, m. The blade profile may begin further out, at the first station.
    pub hub: Real,
    pub tip: Real,
    pub stations: Vec<Station>,
    pub polar: Polar,
    /// Sections along each blade.
    pub sections: usize,
}

/// Where the rotor is and how it moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurbinePose {
    pub centre: Vec3,
    /// Unit vector along the shaft, with the wind. The rotor turns right-handed about it.
    pub axis: Vec3,
    /// Unit vector along the first blade.
    pub blade: Vec3,
    /// rad/s.
    pub speed: Real,
    /// Added to the twist of every section, rad. A quarter turn feathers the blades.
    pub pitch: Real,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TurbineLoads {
    /// Of the air on the shaft, along the turning, N m.
    pub torque: Real,
    /// Of the air on the rotor along the axis, N.
    pub thrust: Real,
    /// Power of the undisturbed wind through the circle of the rotor, W.
    pub wind: Real,
    /// Share of the blade length whose angle of attack is beyond the largest lift.
    pub stalled: Real,
    /// Force on each blade section, blade after blade, and where it acts.
    pub forces: Vec<[Vec3; 2]>,
}

/// Air at one section, seen from the turning blade.
struct Flow {
    axial: Real,
    around: Real,
}

impl Turbine {
    pub fn validate(&self) -> Result<(), &'static str> {
        let rising = self.stations.windows(2).all(|w| w[0].radius < w[1].radius);
        if self.blades == 0 || self.sections == 0 || self.stations.is_empty() || !rising {
            return Err("a turbine needs blades, sections and stations of rising radius");
        }
        let first = self.stations[0].radius;
        if !(self.hub > 0.0 && self.hub <= first && first < self.tip) {
            return Err("the stations of a turbine must begin between hub and tip");
        }
        if self
            .stations
            .iter()
            .any(|s| !(s.chord > 0.0 && s.twist.is_finite()))
        {
            return Err("the chords of a turbine must be positive");
        }
        Ok(())
    }

    /// Chord and twist at a radius.
    pub fn section(&self, radius: Real) -> Station {
        let s = &self.stations;
        let i = s.partition_point(|s| s.radius < radius);
        if i == 0 || i == s.len() {
            return Station {
                radius,
                ..s[i.min(s.len() - 1)]
            };
        }
        let (a, b) = (s[i - 1], s[i]);
        let t = (radius - a.radius) / (b.radius - a.radius);
        Station {
            radius,
            chord: a.chord + t * (b.chord - a.chord),
            twist: a.twist + t * (b.twist - a.twist),
        }
    }

    /// Loads of air with this density whose velocity at a place is `air`.
    pub fn loads(
        &self,
        pose: &TurbinePose,
        density: Real,
        air: impl Fn(Vec3) -> Vec3,
    ) -> TurbineLoads {
        let first = self.stations[0].radius;
        let width = (self.tip - first) / self.sections as Real;
        let side = pose.axis.cross(pose.blade);
        let mut loads = TurbineLoads::default();
        let mut cubes = 0.0;
        for blade in 0..self.blades {
            let (s, c) = (TAU * blade as Real / self.blades as Real).sin_cos();
            let along = pose.blade * c + side * s;
            let ahead = pose.axis.cross(along);
            for k in 0..self.sections {
                let station = self.section(first + (k as Real + 0.5) * width);
                let r = station.radius;
                let place = pose.centre + along * r;
                let wind = air(place);
                let flow = Flow {
                    axial: wind.dot(pose.axis).max(1e-3),
                    around: (pose.speed * r - wind.dot(ahead)).max(1e-3),
                };
                let (force, attack) = self.balance(&station, &flow, pose.pitch, density);
                let [push, pull] = force.map(|f| f * width);
                loads.torque += pull * r;
                loads.thrust += push;
                loads.stalled += Real::from(u8::from(attack > self.polar.stall));
                cubes += r * flow.axial.powi(3);
                loads.forces.push([place, pose.axis * push + ahead * pull]);
            }
        }
        let count = (self.blades * self.sections) as Real;
        loads.stalled /= count;
        // Mean cube over the circle; the sections stand for rings of their radius.
        let weight: Real = (0..self.sections)
            .map(|k| first + (k as Real + 0.5) * width)
            .sum();
        let mean = cubes / (weight * self.blades as Real);
        loads.wind = 0.5 * density * PI * self.tip * self.tip * mean;
        loads
    }

    /// Force on a metre of blade along the axis and along its motion, and the angle of attack.
    fn balance(&self, at: &Station, flow: &Flow, pitch: Real, density: Real) -> ([Real; 2], Real) {
        let blades = self.blades as Real;
        let r = at.radius;
        let solid = blades * at.chord / (TAU * r);
        let slender = (self.tip - self.hub) / at.chord;
        // Slowing of the air, its swirl, and the coefficients along axis and motion.
        let state = |angle: Real| {
            let (s, c) = angle.sin_cos();
            let [lift, drag] = self.polar.at(angle - at.twist - pitch, slender);
            let (push, pull) = (lift * c + drag * s, lift * s - drag * c);
            let edge = |gap: Real, from: Real| {
                2.0 / PI * (-0.5 * blades * gap / (from * s)).exp().min(1.0).acos()
            };
            let loss = (edge(self.tip - r, r) * edge(r - self.hub, self.hub)).max(1e-4);
            let k = solid * push / (4.0 * loss * s * s);
            let slowed = if k <= 2.0 / 3.0 {
                k / (1.0 + k)
            } else {
                let g = [
                    2.0 * loss * k - (10.0 / 9.0 - loss),
                    2.0 * loss * k - loss * (4.0 / 3.0 - loss),
                    2.0 * loss * k - (25.0 / 9.0 - 2.0 * loss),
                ];
                if g[2].abs() < 1e-6 {
                    1.0 - 0.5 / g[1].max(1e-9).sqrt()
                } else {
                    (g[0] - g[1].max(0.0).sqrt()) / g[2]
                }
            };
            let swirl = solid * pull / (4.0 * loss * s * c);
            (slowed, swirl / (1.0 - swirl), push, pull)
        };
        // The angle at which blade and momentum agree (Ning, 2014), by halving.
        let (mut low, mut high) = (1e-3, 0.5 * PI - 1e-3);
        for _ in 0..40 {
            let angle = 0.5 * (low + high);
            let (slowed, swirl, ..) = state(angle);
            let (s, c) = angle.sin_cos();
            let off = s / (1.0 - slowed) - flow.axial / flow.around * c / (1.0 + swirl);
            if off > 0.0 { high = angle } else { low = angle }
        }
        let angle = 0.5 * (low + high);
        let (slowed, swirl, push, pull) = state(angle);
        let square = (flow.axial * (1.0 - slowed)).powi(2) + (flow.around * (1.0 + swirl)).powi(2);
        let press = 0.5 * density * square * at.chord;
        ([press * push, press * pull], angle - at.twist - pitch)
    }
}
