//! Soil that a gas blows away from its surface.
//!
//! The rate follows Metzger (2024), "Erosion rate of lunar soil under a landing rocket", parts 1
//! and 2: a small part of the energy that the gas brings down to the grains lifts them clear of
//! their neighbours, against their weight and against the bonds between them.

/// Soil that gets denser and firmer with depth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErodibleSoil {
    /// Bulk density at the surface, kg/m³.
    pub surface_density: f64,
    /// Bulk density far down, kg/m³.
    pub deep_density: f64,
    /// Depth over which the density changes, m.
    pub depth_scale: f64,
    /// Height a grain is lifted before the gas carries it off, m.
    pub lift: f64,
    /// Energy that parts the grains at the surface, J/m³.
    pub cohesion: f64,
    /// Rise of the density that makes the cohesion e times larger, kg/m³.
    pub firming: f64,
    /// Share of the energy that lifts grains.
    pub efficiency: f64,
    /// Energy flux at which the surface starts to erode, W/m².
    pub threshold: f64,
}

impl ErodibleSoil {
    /// Soil model 3 of Metzger's part 2, table 1, for a pit 6 cm deep under a lander of 7.5 t.
    pub const LUNAR: Self = Self {
        surface_density: 1300.0,
        deep_density: 1800.0,
        depth_scale: 0.08,
        lift: 3.0e-4,
        cohesion: 0.376,
        firming: 37.4,
        efficiency: 0.0035,
        threshold: 0.123,
    };

    /// Bulk density at `depth`, kg/m³.
    pub fn density(&self, depth: f64) -> f64 {
        let looser = self.deep_density - self.surface_density;
        self.deep_density - looser * (-depth / self.depth_scale).exp()
    }

    /// Energy that lifts the grains of one cubic metre at `depth`, J/m³.
    pub fn resistance(&self, depth: f64, gravity: f64) -> f64 {
        let density = self.density(depth);
        let firmer = ((density - self.surface_density) / self.firming).exp();
        density * gravity * self.lift + self.cohesion * firmer
    }

    /// Mass that leaves a ground dug down to `depth`, kg/(m² s), under the energy flux `energy`.
    pub fn rate(&self, energy: f64, depth: f64, gravity: f64) -> f64 {
        let resistance = self.resistance(depth, gravity);
        let onset = self.threshold * self.resistance(0.0, gravity) / resistance;
        self.density(depth) * self.efficiency * (energy - onset).max(0.0) / resistance
    }
}
