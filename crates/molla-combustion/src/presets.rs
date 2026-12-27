//! Complete engines of ordinary proportions, sized from their mechanism.

use crate::burn::{Diesel, Spark, SparkTiming, Wiebe};
use crate::engine::{Ambient, Charge, CombustionEngine, Manifolds, Throttle};
use crate::flow::{Opening, Passage};
use crate::gas::Gas;
use crate::mechanism::{Crankshaft, Mechanism, MovingMasses, Rotary, Slider};
use crate::wall::{Friction, HeatTransfer, Wall};
use molla_math::Real;
use std::f64::consts::PI;

const AIR: Ambient = Ambient {
    pressure: 101_325.0,
    temperature: 298.15,
};

const fn degrees(angle: Real) -> Real {
    angle * PI / 180.0
}

impl MovingMasses {
    /// Light alloy piston and steel rod for petrol engines.
    pub fn light(slider: &Slider) -> Self {
        Self::scaled(slider, 0.40, 0.55)
    }

    /// Heavier piston and rod for diesel engines.
    pub fn heavy(slider: &Slider) -> Self {
        Self::scaled(slider, 0.70, 0.95)
    }

    /// Masses in kg of a bore of 86 mm, scaled with its cube.
    fn scaled(slider: &Slider, piston: Real, rod: Real) -> Self {
        let scale = (slider.bore / 0.086).powi(3);
        Self {
            piston: piston * scale,
            rod: rod * scale,
            rod_inertia: 0.13 * rod * scale * slider.rod * slider.rod,
            rod_centre: 0.3,
        }
    }
}

/// Separate exhaust pipes of one length into one collector, for a displacement.
fn manifolds(chambers: usize, chamber: Real, pipe: Real, throttle: Option<Throttle>) -> Manifolds {
    let total = chambers as Real * chamber;
    let bore = (chamber / 0.5e-3).powf(2.0 / 3.0);
    Manifolds {
        intake: 1.2 * total.max(2.0 * chamber),
        throttle,
        inlet: 3.2e-3 * bore * (chambers as Real).max(2.0).sqrt(),
        pipes: vec![pipe; chambers],
        pipe_area: 9.0e-4 * bore,
        joins: vec![0; chambers],
        collector: 2.0 * total.max(2.0 * chamber),
        outlet: 1.1e-3 * bore * (chambers as Real).max(2.0).sqrt(),
        waves: None,
    }
}

impl CombustionEngine {
    /// Petrol engine with four valves per cylinder and port injection.
    pub fn petrol(crank: Crankshaft) -> Self {
        let slider = *crank.slider();
        let count = crank.cylinders().len();
        let turned = 0.012 * (slider.bore / 0.086).powi(4) * (count as Real + 6.0);
        let area = 1.1e-3 * (slider.displacement() / 0.5e-3).powf(2.0 / 3.0);
        Self {
            compression: 9.5,
            intake: Passage {
                open: degrees(-370.0),
                close: degrees(-130.0),
                opening: Opening::Poppet {
                    lift: 0.110 * slider.bore,
                    diameter: 0.38 * slider.bore,
                    count: 2,
                },
                discharge: 0.55,
            },
            exhaust: Passage {
                open: degrees(130.0),
                close: degrees(370.0),
                opening: Opening::Poppet {
                    lift: 0.105 * slider.bore,
                    diameter: 0.33 * slider.bore,
                    count: 2,
                },
                discharge: 0.55,
            },
            gas: Gas::petrol(),
            charge: Charge::Spark(Spark {
                timing: SparkTiming::Half(degrees(9.0)),
                wiebe: Wiebe { a: 5.0, m: 2.0 },
                duration: degrees(63.0),
                reference: Self::from_rpm(3000.0),
                exponent: 0.25,
                thinning: 0.0,
                excess_air: 1.0,
                completeness: 0.95,
            }),
            manifolds: manifolds(
                count,
                slider.displacement(),
                0.5,
                Some(Throttle {
                    area: area * (count as Real).max(2.0).sqrt(),
                    idle: 0.08,
                    gain: 0.2,
                }),
            ),
            ambient: AIR,
            wall: Wall {
                law: HeatTransfer::Woschni,
                temperature: 420.0,
                scale: 1.4,
            },
            friction: Friction {
                constant: 0.75e5,
                peak: 0.005,
                linear: 0.05e5,
                square: 0.0009e5,
            },
            leak: 1.0e-7,
            flywheel: turned,
            idle: Self::from_rpm(850.0),
            redline: Self::from_rpm(6500.0),
            resolution: degrees(0.5),
            mechanism: Mechanism::Crank(crank),
        }
    }

    /// The petrol engine with hydrogen blown into its intake port. The flame is faster and needs
    /// more air than it can burn, as richer mixtures light on hot parts of the port.
    /// Against a published trace at 2.75 times the air the pressure at the top of the stroke is
    /// about 30 percent too high, beyond the limit of 20 set for it; the peak is 6 percent too high.
    pub fn hydrogen(crank: Crankshaft) -> Self {
        Self {
            gas: Gas::hydrogen(),
            charge: Charge::Spark(Spark {
                timing: SparkTiming::Half(degrees(9.0)),
                wiebe: Wiebe { a: 5.0, m: 1.4 },
                duration: degrees(28.0),
                reference: Self::from_rpm(2000.0),
                exponent: 0.3,
                thinning: 0.43,
                excess_air: 1.6,
                completeness: 0.97,
            }),
            ..Self::petrol(crank)
        }
    }

    /// Naturally aspirated direct-injection diesel engine with a droop governor.
    pub fn diesel(crank: Crankshaft) -> Self {
        let slider = *crank.slider();
        let count = crank.cylinders().len();
        let swept = slider.displacement();
        let air = swept * 1.18;
        let gas = Gas::diesel();
        Self {
            compression: 17.5,
            intake: Passage {
                open: degrees(-372.0),
                close: degrees(-140.0),
                opening: Opening::Poppet {
                    lift: 0.105 * slider.bore,
                    diameter: 0.42 * slider.bore,
                    count: 1,
                },
                discharge: 0.70,
            },
            exhaust: Passage {
                open: degrees(135.0),
                close: degrees(372.0),
                opening: Opening::Poppet {
                    lift: 0.105 * slider.bore,
                    diameter: 0.36 * slider.bore,
                    count: 1,
                },
                discharge: 0.70,
            },
            charge: Charge::Diesel(Diesel {
                injection: degrees(-12.0),
                full: 0.62 * air / gas.air_fuel,
                duration: degrees(22.0),
                smoke_limit: 0.70,
                rated: Self::from_rpm(2200.0),
                droop: 0.08,
                completeness: 0.985,
            }),
            gas,
            manifolds: manifolds(count, swept, 0.45, None),
            ambient: AIR,
            wall: Wall {
                law: HeatTransfer::Hohenberg,
                temperature: 450.0,
                scale: 1.0,
            },
            friction: Friction {
                constant: 0.50e5,
                peak: 0.005,
                linear: 0.06e5,
                square: 0.0009e5,
            },
            leak: 1.5e-7,
            flywheel: 0.055 * (slider.bore / 0.105).powi(4) * (count as Real + 12.0),
            idle: Self::from_rpm(800.0),
            redline: Self::from_rpm(2700.0),
            resolution: degrees(0.5),
            mechanism: Mechanism::Crank(crank),
        }
    }

    /// Petrol engine with rotary pistons and ports in the housing.
    pub fn rotary(rotary: Rotary) -> Self {
        let swept = rotary.displacement();
        let chambers = 3 * rotary.rotors;
        let size = (swept / 0.65e-3).powf(2.0 / 3.0);
        let mut volumes = manifolds(chambers, swept, 0.5, None);
        volumes.intake = 1.5 * swept * rotary.rotors as Real;
        volumes.collector = 3.0 * swept * rotary.rotors as Real;
        volumes.inlet = 4.0e-3 * size * rotary.rotors as Real;
        volumes.outlet = 2.0e-3 * size * rotary.rotors as Real;
        volumes.pipe_area = 1.4e-3 * size;
        volumes.throttle = Some(Throttle {
            area: 2.2e-3 * size * rotary.rotors as Real,
            idle: 0.08,
            gain: 0.2,
        });
        Self {
            compression: 9.4,
            intake: Passage {
                open: degrees(-508.0),
                close: degrees(-230.0),
                opening: Opening::Port {
                    area: 1.7e-3 * size,
                    ramp: degrees(70.0),
                },
                discharge: 0.7,
            },
            exhaust: Passage {
                open: degrees(200.0),
                close: degrees(588.0),
                opening: Opening::Port {
                    area: 1.3e-3 * size,
                    ramp: degrees(60.0),
                },
                discharge: 0.7,
            },
            gas: Gas::petrol(),
            charge: Charge::Spark(Spark {
                timing: SparkTiming::Half(degrees(25.0)),
                wiebe: Wiebe { a: 5.0, m: 1.6 },
                duration: degrees(105.0),
                reference: Self::from_rpm(3000.0),
                exponent: 0.2,
                thinning: 0.0,
                excess_air: 1.0,
                completeness: 0.94,
            }),
            manifolds: volumes,
            ambient: AIR,
            wall: Wall {
                law: HeatTransfer::Woschni,
                temperature: 430.0,
                scale: 1.0,
            },
            friction: Friction {
                constant: 0.35e5,
                peak: 0.004,
                linear: 0.06e5,
                square: 0.0012e5,
            },
            leak: 1.7e-6,
            flywheel: 0.09,
            idle: Self::from_rpm(900.0),
            redline: Self::from_rpm(8000.0),
            resolution: degrees(0.75),
            mechanism: Mechanism::Rotary(rotary),
        }
    }
}
