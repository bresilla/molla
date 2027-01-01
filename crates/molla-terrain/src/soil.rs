//! Bekker-Wong pressure-sinkage and Janosi-Hanamoto shear for soft soil,
//! with an elastic unloading branch, as used by soil contact models on a
//! heightfield.

use molla_math::Vec3;

/// Terramechanics parameters of one soil.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BekkerSoil {
    /// Pressure-sinkage exponent `n`.
    pub n: f64,
    /// Cohesive modulus `k_c`, N/m^(n+1).
    pub k_c: f64,
    /// Frictional modulus `k_phi`, N/m^(n+2).
    pub k_phi: f64,
    /// Mohr-Coulomb cohesion `c`, Pa.
    pub cohesion: f64,
    /// Mohr-Coulomb internal friction angle `phi`, rad.
    pub friction_angle: f64,
    /// Janosi-Hanamoto shear deformation modulus `K`, m.
    pub shear_modulus: f64,
    /// Elastic unloading and reloading stiffness, Pa/m.
    pub elastic_stiffness: f64,
    /// Damping of the normal pressure against the sinkage rate, Pa·s/m.
    pub damping: f64,
}

impl BekkerSoil {
    /// Loose dry sand.
    pub fn dry_sand() -> Self {
        Self {
            n: 1.1,
            k_c: 0.99e3,
            k_phi: 1528.43e3,
            cohesion: 1.04e3,
            friction_angle: 28.0_f64.to_radians(),
            shear_modulus: 0.01,
            elastic_stiffness: 2e8,
            damping: 3e4,
        }
    }

    /// Wet cultivated loam.
    pub fn loam() -> Self {
        Self {
            n: 0.8,
            k_c: 15.0e3,
            k_phi: 1260.0e3,
            cohesion: 4.0e3,
            friction_angle: 30.0_f64.to_radians(),
            shear_modulus: 0.025,
            elastic_stiffness: 2e8,
            damping: 3e4,
        }
    }

    pub fn is_valid(&self) -> bool {
        let values = [
            self.n,
            self.k_c,
            self.k_phi,
            self.cohesion,
            self.friction_angle,
            self.shear_modulus,
            self.elastic_stiffness,
            self.damping,
        ];
        values.iter().all(|v| v.is_finite())
            && self.n > 0.0
            && self.k_c >= 0.0
            && self.k_phi >= 0.0
            && self.cohesion >= 0.0
            && (0.0..std::f64::consts::FRAC_PI_2).contains(&self.friction_angle)
            && self.shear_modulus > 0.0
            && self.elastic_stiffness > 0.0
            && self.damping >= 0.0
    }

    /// Plastic loading pressure `(k_c / b + k_phi) z^n` at sinkage `z` under a
    /// contact of width `b`.
    pub fn pressure(&self, sinkage: f64, width: f64) -> f64 {
        (self.k_c / width.max(f64::MIN_POSITIVE) + self.k_phi) * sinkage.max(0.0).powf(self.n)
    }

    /// Sinkage at which plastic loading reaches `pressure`, the inverse of [`Self::pressure`].
    pub fn sinkage(&self, pressure: f64, width: f64) -> f64 {
        let k = self.k_c / width.max(f64::MIN_POSITIVE) + self.k_phi;
        if k > 0.0 {
            (pressure.max(0.0) / k).powf(1.0 / self.n)
        } else {
            0.0
        }
    }

    /// Mohr-Coulomb shear strength `c + sigma tan(phi)`.
    pub fn shear_strength(&self, pressure: f64) -> f64 {
        self.cohesion + pressure.max(0.0) * self.friction_angle.tan()
    }
}

/// Loading state of one soil column.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SoilColumn {
    /// Sinkage below the undisturbed surface that stays after unloading.
    pub plastic: f64,
    /// Mobilised shear: the fraction of the shear strength the column carries,
    /// along the slip it resists, at most 1 long.
    pub shear: Vec3,
    /// Total sinkage of the last update.
    pub sinkage: f64,
    /// Normal pressure of the last update, Pa.
    pub pressure: f64,
    /// Sinkage that earlier passes have added to what the pressure alone gives.
    pub creep: f64,
    /// Highest pressure of this pass without damping, Pa.
    pub peak: f64,
}

impl SoilColumn {
    /// Normal pressure for a body surface at `sinkage` below the undisturbed
    /// surface, sinking at `rate`, under a contact of `width`: the lesser of the
    /// elastic pressure over the plastic rut and the Bekker plastic flow pressure.
    pub fn load(&mut self, soil: &BekkerSoil, sinkage: f64, rate: f64, width: f64) -> f64 {
        self.sinkage = sinkage;
        let elastic = soil.elastic_stiffness * (sinkage - self.plastic);
        if elastic <= 0.0 {
            self.pressure = 0.0;
            return 0.0;
        }
        let plastic = soil.pressure(sinkage - self.creep, width);
        let pressure = if plastic < elastic {
            self.plastic = sinkage - plastic / soil.elastic_stiffness;
            plastic
        } else {
            elastic
        };
        self.peak = self.peak.max(pressure);
        self.pressure = (pressure + soil.damping * rate).max(0.0);
        self.pressure
    }

    /// Mobilises shear under a surface slip `step` across the column: the
    /// mobilised shear relaxes toward the slip direction over the shear modulus,
    /// exactly for a straight step, which is Janosi-Hanamoto under monotonic slip.
    pub fn slip(&mut self, soil: &BekkerSoil, step: Vec3) {
        let length = step.length();
        if length > 0.0 {
            let keep = (-length / soil.shear_modulus).exp();
            self.shear = self.shear * keep + step * ((1.0 - keep) / length);
        }
    }

    /// Ends a pass: the next one with the same load sinks deeper, to `N^(1/exponent)` times the
    /// first sinkage on pass `N`. A light pass after heavy ones adds next to nothing, and no
    /// passes are counted: the depth added so far stands for them.
    pub fn end_pass(&mut self, soil: &BekkerSoil, width: f64, exponent: f64) {
        let first = soil.sinkage(self.peak, width);
        if first > 0.0 {
            let passes = (1.0 + self.creep / first).powf(exponent) + 1.0;
            self.creep = self.creep.max(first * (passes.powf(1.0 / exponent) - 1.0));
        }
        self.peak = 0.0;
    }

    /// Clears the contact-local state once the body has left the column.
    pub fn release(&mut self) {
        self.shear = Vec3::ZERO;
        self.pressure = 0.0;
        self.sinkage = self.plastic;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loading_follows_bekker_and_unloading_keeps_the_plastic_rut() {
        let soil = BekkerSoil::loam();
        let mut column = SoilColumn::default();
        let width = 0.5;
        let mut z: f64 = 0.0;
        while z < 0.05 {
            z += 1e-4;
            column.load(&soil, z, 0.0, width);
        }
        let want = soil.pressure(column.sinkage, width);
        assert!((column.pressure / want - 1.0).abs() < 1e-12);
        assert!((column.plastic - (z - want / soil.elastic_stiffness)).abs() < 1e-12);
        let rut = column.plastic;
        assert_eq!(column.load(&soil, rut - 1e-4, 0.0, width), 0.0);
        let back = column.load(&soil, rut + 1e-5, 0.0, width);
        assert!((back - soil.elastic_stiffness * 1e-5).abs() < 1e-6);
        assert!(back < want);
        column.shear = Vec3::X * 0.3;
        column.release();
        assert_eq!(column.plastic, rut);
        assert_eq!(column.sinkage, rut);
        assert_eq!((column.shear, column.pressure), (Vec3::ZERO, 0.0));
    }

    /// Presses a column until it carries `load`, lets go and ends the pass. Returns the sinkage.
    fn pass(column: &mut SoilColumn, soil: &BekkerSoil, load: f64, width: f64) -> f64 {
        let mut z = column.plastic;
        while column.load(soil, z, 0.0, width) < load {
            z += 1e-6;
        }
        column.release();
        column.end_pass(soil, width, 5.6);
        z
    }

    #[test]
    fn equal_passes_sink_by_the_root_of_their_number() {
        let soil = BekkerSoil::loam();
        let (load, width) = (4e4, 0.4);
        let mut column = SoilColumn::default();
        let first = soil.sinkage(load, width);
        assert!((soil.pressure(first, width) / load - 1.0).abs() < 1e-12);
        for n in 1..=8 {
            let z = pass(&mut column, &soil, load, width);
            let want = first * f64::from(n).powf(1.0 / 5.6);
            assert!((z / want - 1.0).abs() < 1e-3, "pass {n}: {z} m, not {want}");
        }
    }

    #[test]
    fn a_light_pass_after_heavy_ones_adds_next_to_nothing() {
        let soil = BekkerSoil::loam();
        let mut column = SoilColumn::default();
        pass(&mut column, &soil, 4e4, 0.4);
        let heavy = pass(&mut column, &soil, 4e4, 0.4);
        let creep = column.creep;
        for _ in 0..10 {
            pass(&mut column, &soil, 4e3, 0.4);
        }
        assert!(column.creep >= creep && column.creep < creep + 1e-3 * heavy);
        let mut fresh = SoilColumn::default();
        for _ in 0..10 {
            pass(&mut fresh, &soil, 4e3, 0.4);
        }
        let after = pass(&mut fresh, &soil, 4e4, 0.4);
        assert!(after / soil.sinkage(4e4, 0.4) < 1.1, "{after}");
    }

    #[test]
    fn a_wider_contact_yields_at_its_own_bekker_pressure() {
        let soil = BekkerSoil::loam();
        let mut column = SoilColumn::default();
        let z = 0.03;
        let narrow = column.load(&soil, z, 0.0, 0.1);
        assert!((narrow / soil.pressure(z, 0.1) - 1.0).abs() < 1e-12);
        let wide = column.load(&soil, z, 0.0, 1.0);
        let want = soil.pressure(z, 1.0);
        assert!(want < narrow);
        assert!((wide / want - 1.0).abs() < 1e-12);
        assert!((column.plastic - (z - want / soil.elastic_stiffness)).abs() < 1e-15);
    }

    #[test]
    fn slip_mobilises_janosi_hanamoto_shear_and_holds_it_at_rest() {
        let soil = BekkerSoil::dry_sand();
        let sigma = 2e4;
        let strength = soil.cohesion + sigma * soil.friction_angle.tan();
        assert!((soil.shear_strength(sigma) / strength - 1.0).abs() < 1e-12);
        let k = soil.shear_modulus;
        let mut column = SoilColumn::default();
        for _ in 0..1000 {
            column.slip(&soil, Vec3::X * (k / 1000.0));
        }
        let janosi = 1.0 - (-1.0f64).exp();
        assert!((column.shear - Vec3::X * janosi).length() < 1e-12);
        let held = column.shear;
        column.slip(&soil, Vec3::ZERO);
        assert_eq!(column.shear, held);
        column.slip(&soil, Vec3::X * -k);
        let back = janosi * (-1.0f64).exp() - janosi;
        assert!((column.shear - Vec3::X * back).length() < 1e-12);
        column.slip(&soil, Vec3::Z * (100.0 * k));
        assert!((column.shear - Vec3::Z).length() < 1e-12);
        assert!(soil.is_valid() && BekkerSoil::loam().is_valid());
    }
}
