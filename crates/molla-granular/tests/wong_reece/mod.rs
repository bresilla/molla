//! Wong-Reece rigid-wheel reference for the wheel lane, kept as a test
//! oracle: Bekker pressure-sinkage for the normal stress, Janosi-Hanamoto
//! shear and the two-zone stress distribution around the contact arc,
//! integrated into load, drawbar pull and torque.
//!
//! Angles are measured from the bottom of the wheel, positive towards the
//! direction of travel. The wheel enters the soil at `theta_f`, peaks at
//! `theta_m = (a0 + a1 s) theta_f` and leaves at `theta_r = (b0 + b1 s) theta_f`.
//! Slip is `1 - v / (r w)` when driving and `r w / v - 1` when braking.

use std::f64::consts::FRAC_PI_2;

/// Bekker-Wong soil parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WongReeceSoil {
    /// Bulk density, kg/m^3.
    pub density: f64,
    /// Sinkage exponent `n`.
    pub exponent: f64,
    /// Cohesive modulus `k_c`, N/m^(n+1).
    pub cohesive_modulus: f64,
    /// Frictional modulus `k_phi`, N/m^(n+2).
    pub frictional_modulus: f64,
    /// Cohesion `c`, Pa.
    pub cohesion: f64,
    /// Internal friction angle, degrees.
    pub friction_angle: f64,
    /// Shear deformation modulus `K`, m.
    pub shear_modulus: f64,
    /// `[a0, a1]` placing the peak stress at `(a0 + a1 s) theta_f`.
    pub peak_angle: [f64; 2],
    /// `[b0, b1]` placing the exit at `(b0 + b1 s) theta_f`.
    pub exit_angle: [f64; 2],
}

impl WongReeceSoil {
    /// Dry sand as tuned against drawbar-pull tests in arXiv:2606.06790, table 2.
    pub fn dry_sand() -> Self {
        Self {
            density: 1600.0,
            exponent: 1.9,
            cohesive_modulus: 10.3e3,
            frictional_modulus: 5309.4e3,
            cohesion: 1200.0,
            friction_angle: 33.3,
            shear_modulus: 0.015,
            peak_angle: [0.43, 0.32],
            exit_angle: [-0.16, 0.0],
        }
    }

    /// Bekker plate pressure `(k_c / b + k_phi) z^n`, Pa, under a plate `width` wide.
    pub fn pressure(&self, width: f64, sinkage: f64) -> f64 {
        (self.cohesive_modulus / width + self.frictional_modulus)
            * sinkage.max(0.0).powf(self.exponent)
    }
}

/// Rigid cylindrical wheel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WongReeceWheel {
    pub radius: f64,
    pub width: f64,
}

/// Steady contact resultants of a wheel at one entry angle and slip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelForces {
    /// Entry angle `theta_f`, rad.
    pub entry_angle: f64,
    /// Sinkage `r (1 - cos theta_f)`, m.
    pub sinkage: f64,
    /// Vertical load the soil carries, N.
    pub normal_load: f64,
    /// Net horizontal force along the travel direction, N.
    pub drawbar_pull: f64,
    /// Torque the drive must supply to hold the spin, N m.
    pub driving_torque: f64,
}

const PANELS: usize = 400;

impl WongReeceWheel {
    pub fn new(radius: f64, width: f64) -> Self {
        Self { radius, width }
    }

    fn angles(soil: &WongReeceSoil, entry: f64, slip: f64) -> (f64, f64) {
        let peak = (soil.peak_angle[0] + soil.peak_angle[1] * slip) * entry;
        let exit = (soil.exit_angle[0] + soil.exit_angle[1] * slip) * entry;
        (peak.clamp(exit, entry), exit.min(peak))
    }

    /// Normal stress at `theta` on the contact arc, Pa.
    pub fn normal_stress(&self, soil: &WongReeceSoil, entry: f64, slip: f64, theta: f64) -> f64 {
        let (peak, exit) = Self::angles(soil, entry, slip);
        if theta > entry || theta < exit {
            return 0.0;
        }
        let mapped = if theta >= peak || peak <= exit {
            theta
        } else {
            entry - (theta - exit) / (peak - exit) * (entry - peak)
        };
        let k = soil.cohesive_modulus / self.width + soil.frictional_modulus;
        k * (self.radius * (mapped.cos() - entry.cos()))
            .max(0.0)
            .powf(soil.exponent)
    }

    /// Shear stress at `theta`, Pa, positive when it drives the wheel forward.
    pub fn shear_stress(&self, soil: &WongReeceSoil, entry: f64, slip: f64, theta: f64) -> f64 {
        let sigma = self.normal_stress(soil, entry, slip, theta);
        if sigma <= 0.0 && soil.cohesion <= 0.0 {
            return 0.0;
        }
        let j = self.radius * ((entry - theta) - (1.0 - slip) * (entry.sin() - theta.sin()));
        let strength = soil.cohesion + sigma * soil.friction_angle.to_radians().tan();
        j.signum() * strength * (1.0 - (-j.abs() / soil.shear_modulus).exp())
    }

    /// Load, drawbar pull and torque for entry angle `entry` and `slip`.
    pub fn forces(&self, soil: &WongReeceSoil, entry: f64, slip: f64) -> WheelForces {
        let (peak, exit) = Self::angles(soil, entry, slip);
        let (r, b) = (self.radius, self.width);
        let mut sums = [0.0; 3];
        for (lo, hi) in [(exit, peak), (peak, entry)] {
            let h = (hi - lo) / PANELS as f64;
            if h <= 0.0 {
                continue;
            }
            for i in 0..=PANELS {
                let w = if i == 0 || i == PANELS {
                    1.0
                } else if i % 2 == 1 {
                    4.0
                } else {
                    2.0
                } * h
                    / 3.0;
                let t = lo + i as f64 * h;
                let sigma = self.normal_stress(soil, entry, slip, t);
                let tau = self.shear_stress(soil, entry, slip, t);
                sums[0] += w * (sigma * t.cos() + tau * t.sin());
                sums[1] += w * (tau * t.cos() - sigma * t.sin());
                sums[2] += w * tau;
            }
        }
        WheelForces {
            entry_angle: entry,
            sinkage: r * (1.0 - entry.cos()),
            normal_load: r * b * sums[0],
            drawbar_pull: r * b * sums[1],
            driving_torque: r * r * b * sums[2],
        }
    }

    /// Steady state under a vertical `load` at `slip`: the entry angle is
    /// bisected until the soil carries the load. `None` past a quarter turn.
    pub fn settle(&self, soil: &WongReeceSoil, load: f64, slip: f64) -> Option<WheelForces> {
        let (mut lo, mut hi) = (1e-6, FRAC_PI_2);
        if self.forces(soil, hi, slip).normal_load < load {
            return None;
        }
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if self.forces(soil, mid, slip).normal_load < load {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(self.forces(soil, 0.5 * (lo + hi), slip))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frictionless(n: f64) -> WongReeceSoil {
        WongReeceSoil {
            exponent: n,
            cohesion: 0.0,
            friction_angle: 0.0,
            peak_angle: [0.0, 0.0],
            exit_angle: [0.0, 0.0],
            ..WongReeceSoil::dry_sand()
        }
    }

    #[test]
    fn shallow_load_matches_the_bekker_closed_form() {
        let soil = frictionless(2.0);
        let wheel = WongReeceWheel::new(0.1, 0.05);
        let f = wheel.forces(&soil, 0.05, 0.0);
        let closed = soil.pressure(wheel.width, f.sinkage)
            * wheel.width
            * (2.0 * wheel.radius * f.sinkage).sqrt()
            * 8.0
            / 15.0;
        assert!(
            (f.normal_load / closed - 1.0).abs() < 0.01,
            "{} vs {closed}",
            f.normal_load
        );
        assert!(f.drawbar_pull < 0.0 && f.driving_torque == 0.0);
    }

    #[test]
    fn uniform_shear_integrates_in_closed_form() {
        let soil = WongReeceSoil {
            cohesive_modulus: 0.0,
            frictional_modulus: 0.0,
            shear_modulus: 1e-9,
            ..WongReeceSoil::dry_sand()
        };
        let wheel = WongReeceWheel::new(0.1, 0.05);
        let (entry, slip) = (0.6, 0.3);
        let exit = soil.exit_angle[0] * entry;
        let f = wheel.forces(&soil, entry, slip);
        let rbc = wheel.radius * wheel.width * soil.cohesion;
        let close = |a: f64, b: f64| (a / b - 1.0).abs() < 1e-2;
        assert!(
            close(f.normal_load, rbc * (exit.cos() - entry.cos())),
            "{f:?}"
        );
        assert!(
            close(f.drawbar_pull, rbc * (entry.sin() - exit.sin())),
            "{f:?}"
        );
        assert!(
            close(f.driving_torque, rbc * wheel.radius * (entry - exit)),
            "{f:?}"
        );
    }

    #[test]
    fn normal_stress_peaks_at_theta_m_and_vanishes_at_the_exit() {
        let soil = WongReeceSoil::dry_sand();
        let wheel = WongReeceWheel::new(0.1, 0.05);
        let (entry, slip) = (0.5, 0.3);
        let peak = (soil.peak_angle[0] + soil.peak_angle[1] * slip) * entry;
        let exit = soil.exit_angle[0] * entry;
        let sigma = |t: f64| wheel.normal_stress(&soil, entry, slip, t);
        let top = sigma(peak);
        assert!(top > 0.0 && sigma(exit) < 1e-9 * top && sigma(entry) < 1e-9 * top);
        for i in 0..=200 {
            let t = exit + (entry - exit) * i as f64 / 200.0;
            assert!(sigma(t) <= top * (1.0 + 1e-12), "sigma({t}) above the peak");
        }
        let gap = (sigma(peak - 1e-6) - sigma(peak + 1e-6)).abs();
        assert!(gap < 1e-3 * top, "stress jumps by {gap} Pa at the peak");
    }

    #[test]
    fn settle_carries_the_load() {
        let soil = WongReeceSoil::dry_sand();
        let wheel = WongReeceWheel::new(0.1, 0.05);
        for slip in [0.0, 0.2, 0.5] {
            let f = wheel.settle(&soil, 20.0, slip).unwrap();
            assert!((f.normal_load / 20.0 - 1.0).abs() < 1e-6, "{f:?}");
            assert!((f.sinkage - 0.1 * (1.0 - f.entry_angle.cos())).abs() < 1e-12);
        }
        assert!(wheel.settle(&soil, 1e6, 0.0).is_none());
    }

    #[test]
    fn traction_rises_with_slip() {
        let soil = WongReeceSoil::dry_sand();
        let wheel = WongReeceWheel::new(0.1, 0.05);
        let runs: Vec<WheelForces> = [0.0, 0.1, 0.2, 0.3, 0.4]
            .iter()
            .map(|&s| wheel.settle(&soil, 20.0, s).unwrap())
            .collect();
        for pair in runs.windows(2) {
            assert!(pair[1].drawbar_pull > pair[0].drawbar_pull, "{runs:?}");
            assert!(pair[1].driving_torque > pair[0].driving_torque, "{runs:?}");
        }
        assert!(
            runs[0].drawbar_pull < 0.5 * runs[4].drawbar_pull,
            "{runs:?}"
        );
        assert!(
            runs[4].drawbar_pull < 20.0,
            "pull exceeds the load: {runs:?}"
        );
    }

    #[test]
    fn braking_reverses_the_shear() {
        let soil = WongReeceSoil::dry_sand();
        let wheel = WongReeceWheel::new(0.1, 0.05);
        let free = wheel.settle(&soil, 20.0, 0.0).unwrap();
        let braked = wheel.settle(&soil, 20.0, -0.3).unwrap();
        assert!(braked.driving_torque < 0.0, "{braked:?}");
        assert!(
            braked.drawbar_pull < free.drawbar_pull,
            "{braked:?} vs {free:?}"
        );
    }

    #[test]
    fn sinkage_grows_with_load() {
        let soil = WongReeceSoil::dry_sand();
        let wheel = WongReeceWheel::new(0.1, 0.05);
        let z: Vec<f64> = [5.0, 10.0, 20.0, 40.0]
            .iter()
            .map(|&w| wheel.settle(&soil, w, 0.2).unwrap().sinkage)
            .collect();
        assert!(z.windows(2).all(|p| p[1] > p[0]), "{z:?}");
    }
}
