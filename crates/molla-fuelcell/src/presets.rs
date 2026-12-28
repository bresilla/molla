//! Cells, stacks and tanks of ordinary proportions.

use crate::cell::{Cell, Electrode, Porous};
use crate::membrane::Membrane;
use crate::split::Split;
use crate::stack::{Air, Compressor, Converter, Cooling, FuelLoop, Stack};
use crate::tank::Tank;
use molla_combustion::Ambient;
use molla_math::Real;

impl Membrane {
    /// Perfluorinated membrane of a thickness in m.
    pub fn thin(thickness: Real) -> Self {
        Self {
            thickness,
            equivalent: 1.02,
            density: 1970.0,
            nodes: 6,
        }
    }
}

impl Electrode {
    /// Oxidation of hydrogen on platinum.
    pub fn hydrogen(roughness: Real) -> Self {
        Self {
            roughness,
            exchange: 2700.0,
            order: 0.0,
            activation: 16e3,
            thickness: 3e-6,
            ionomer: 0.3,
            film: 0.0,
        }
    }

    /// Reduction of oxygen on platinum.
    pub fn oxygen(roughness: Real) -> Self {
        Self {
            roughness,
            exchange: 2.47e-4,
            order: 0.54,
            activation: 67e3,
            thickness: 10e-6,
            ionomer: 0.3,
            film: 1680.0,
        }
    }
}

impl Porous {
    /// Carbon paper pressed to 0.16 mm, with an eighth of its pores under water, in hydrogen.
    pub fn hydrogen() -> Self {
        Self {
            thickness: 160e-6,
            openness: 0.20,
            gas: 1.24e-4,
            vapour: 1.24e-4,
        }
    }

    /// The same in air.
    pub fn air() -> Self {
        Self {
            gas: 0.28e-4,
            vapour: 0.36e-4,
            ..Self::hydrogen()
        }
    }
}

impl Cell {
    /// Laboratory cell with a membrane of 25 µm.
    pub fn laboratory(area: Real) -> Self {
        Self {
            area,
            segments: 8,
            membrane: Membrane::thin(25e-6),
            electrodes: [Electrode::hydrogen(50.0), Electrode::oxygen(240.0)],
            porous: [Porous::hydrogen(), Porous::air()],
            film: 200.2,
            contact: 1.226e-5,
            depth: [0.3e-3, 0.4e-3],
            heat: 6.0e3,
            counter: false,
        }
    }

    /// Cell of a car: a thin membrane, an alloy of platinum in an ionomer that lets more oxygen
    /// through, hydrogen against the air. Contact, activity and pores are fitted to the stack of
    /// Takahashi et al.; the activity comes out sixteen times that of plain platinum.
    pub fn road(area: Real) -> Self {
        let plain = Electrode::oxygen(93.5);
        let alloy = Electrode {
            exchange: 3.917e-3,
            film: plain.film / 3.0,
            ..plain
        };
        Self {
            membrane: Membrane::thin(10e-6),
            electrodes: [Electrode::hydrogen(14.0), alloy],
            film: 46.5,
            contact: 3.354e-6,
            heat: 2.6e3,
            counter: true,
            ..Self::laboratory(area)
        }
    }
}

impl Stack {
    /// Stack of a car: `cells` cells of 0.0268 m², about 0.3 kW each at full load.
    pub fn road(cells: usize) -> Self {
        let size = cells as Real / 370.0;
        Self {
            cell: Cell::road(0.0268),
            cells,
            air: Air {
                ratio: 1.6,
                reserve: 1.25,
                full: 460.0,
                idle: 0.02,
                rise: 1.2e5,
                humidity: 0.5,
                temperature: 338.15,
            },
            compressor: Compressor {
                efficiency: 0.45,
                lag: 0.4,
            },
            fuel: FuelLoop {
                ratio: 1.4,
                purge: 0.02,
                over: 0.2e5,
                lift: 0.2e5,
                efficiency: 0.3,
            },
            cooling: Cooling {
                conductance: 3000.0 * size,
                power: 1200.0 * size,
                standby: 60.0 * size,
                target: 338.15,
                band: 10.0,
            },
            converter: Converter {
                drop: 0.012 * cells as Real,
                resistance: 1.3e-2 * size,
            },
            ambient: Ambient {
                pressure: 101_325.0,
                temperature: 298.15,
            },
        }
    }
}

impl Split {
    /// For a [`Stack::road`] of `cells` cells beside the battery of a car.
    pub fn road(cells: usize) -> Self {
        let size = cells as Real / 370.0;
        Self {
            least: 1.5e3 * size,
            most: 90e3 * size,
            rate: 20e3 * size,
            smooth: 25.0,
            charge: 0.6,
            gain: 80e3 * size,
        }
    }
}

impl Tank {
    /// Wound tank with a plastic liner for `volume` m³ at 700 bar.
    pub fn wound(volume: Real) -> Self {
        let size = volume / 0.122;
        Self {
            volume,
            wall: 85e3 * size,
            inside: 25.0 * size.powf(2.0 / 3.0),
            outside: 12.0 * size.powf(2.0 / 3.0),
        }
    }
}
