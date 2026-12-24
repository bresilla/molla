//! Propagation media: wave speed and absorption of radio waves, sound in air and sound in water.

use super::Wave;
use molla_math::Real;

/// Speed of light in vacuum (m/s).
pub const LIGHT_SPEED: Real = 299_792_458.0;

/// What a wave travels through.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Medium {
    /// Radio waves with a constant one-way attenuation (dB/km), e.g. rain or oxygen.
    Radio { attenuation_db_per_km: Real },
    /// Sound in humid air.
    Air {
        temperature_c: Real,
        relative_humidity: Real,
        pressure_kpa: Real,
    },
    /// Sound in water; fresh water has zero salinity.
    Water {
        temperature_c: Real,
        salinity_ppt: Real,
        depth_m: Real,
        ph: Real,
    },
}

impl Medium {
    pub const RADIO: Self = Self::Radio {
        attenuation_db_per_km: 0.0,
    };

    /// Air at 20 C, 50 % relative humidity, one standard atmosphere.
    pub const AIR: Self = Self::Air {
        temperature_c: 20.0,
        relative_humidity: 50.0,
        pressure_kpa: 101.325,
    };

    /// Sea water at 10 C, 35 ppt, 10 m deep, pH 8.
    pub const SEA: Self = Self::Water {
        temperature_c: 10.0,
        salinity_ppt: 35.0,
        depth_m: 10.0,
        ph: 8.0,
    };

    /// Fresh water at 15 C, 2 m deep.
    pub const FRESH: Self = Self::Water {
        temperature_c: 15.0,
        salinity_ppt: 0.0,
        depth_m: 2.0,
        ph: 7.0,
    };

    /// Wave speed (m/s).
    pub fn speed(&self) -> Real {
        match *self {
            Self::Radio { .. } => LIGHT_SPEED,
            Self::Air { temperature_c, .. } => air_sound_speed(temperature_c),
            Self::Water {
                temperature_c,
                salinity_ppt,
                depth_m,
                ..
            } => mackenzie_sound_speed(temperature_c, salinity_ppt, depth_m),
        }
    }

    /// Density times speed (Pa s / m) of an acoustic medium; zero for radio.
    pub fn impedance(&self) -> Real {
        match *self {
            Self::Radio { .. } => 0.0,
            Self::Air {
                temperature_c,
                pressure_kpa,
                ..
            } => {
                let density = pressure_kpa * 1e3 / (287.05 * (temperature_c + 273.15));
                density * self.speed()
            }
            Self::Water {
                temperature_c,
                salinity_ppt,
                ..
            } => {
                let density = 999.8 + 0.8 * salinity_ppt - 0.0055 * temperature_c.powi(2);
                density * self.speed()
            }
        }
    }

    pub fn wave(&self) -> Wave {
        match self {
            Self::Radio { .. } => Wave::Radio,
            _ => Wave::Sound {
                impedance: self.impedance(),
            },
        }
    }

    pub fn wavelength(&self, frequency: Real) -> Real {
        self.speed() / frequency
    }

    /// One-way absorption (dB/m) at `frequency` (Hz).
    pub fn absorption(&self, frequency: Real) -> Real {
        match *self {
            Self::Radio {
                attenuation_db_per_km,
            } => attenuation_db_per_km * 1e-3,
            Self::Air {
                temperature_c,
                relative_humidity,
                pressure_kpa,
            } => iso9613_absorption(frequency, temperature_c, relative_humidity, pressure_kpa),
            Self::Water {
                temperature_c,
                salinity_ppt,
                depth_m,
                ph,
            } => {
                francois_garrison_absorption(frequency, temperature_c, salinity_ppt, depth_m, ph)
                    * 1e-3
            }
        }
    }

    /// One-way transmission loss (dB) over `range` (m): spherical spreading plus absorption.
    pub fn transmission_loss(&self, range: Real, frequency: Real) -> Real {
        20.0 * range.max(1e-9).log10() + self.absorption(frequency) * range
    }
}

/// Speed of sound in dry air (m/s) from the ideal-gas law, `331.3 sqrt(1 + T / 273.15)`.
pub fn air_sound_speed(temperature_c: Real) -> Real {
    331.3 * (1.0 + temperature_c / 273.15).sqrt()
}

/// Mackenzie (1981) nine-term sound speed in sea water (m/s); temperature in
/// C (2 to 30), salinity in ppt (25 to 40), depth in m (0 to 8000).
pub fn mackenzie_sound_speed(t: Real, s: Real, d: Real) -> Real {
    1448.96 + 4.591 * t - 5.304e-2 * t * t
        + 2.374e-4 * t * t * t
        + 1.340 * (s - 35.0)
        + 1.630e-2 * d
        + 1.675e-7 * d * d
        - 1.025e-2 * t * (s - 35.0)
        - 7.139e-13 * t * d * d * d
}

/// Francois and Garrison (1982) absorption of sound in sea water (dB/km):
/// boric acid, magnesium sulphate and pure water relaxations.
pub fn francois_garrison_absorption(frequency: Real, t: Real, s: Real, z: Real, ph: Real) -> Real {
    let f = frequency * 1e-3;
    let kelvin = t + 273.0;
    let c = 1412.0 + 3.21 * t + 1.19 * s + 0.0167 * z;
    let a1 = 8.86 / c * 10f64.powf(0.78 * ph - 5.0);
    let f1 = 2.8 * (s / 35.0).sqrt() * 10f64.powf(4.0 - 1245.0 / kelvin);
    let a2 = 21.44 * s / c * (1.0 + 0.025 * t);
    let p2 = 1.0 - 1.37e-4 * z + 6.2e-9 * z * z;
    let f2 = 8.17 * 10f64.powf(8.0 - 1990.0 / kelvin) / (1.0 + 0.0018 * (s - 35.0));
    let a3 = if t <= 20.0 {
        4.937e-4 - 2.59e-5 * t + 9.11e-7 * t * t - 1.50e-8 * t * t * t
    } else {
        3.964e-4 - 1.146e-5 * t + 1.45e-7 * t * t - 6.5e-10 * t * t * t
    };
    let p3 = 1.0 - 3.83e-5 * z + 4.9e-10 * z * z;
    let f_sq = f * f;
    let boric = if f1 > 0.0 {
        a1 * f1 * f_sq / (f1 * f1 + f_sq)
    } else {
        0.0
    };
    boric + a2 * p2 * f2 * f_sq / (f2 * f2 + f_sq) + a3 * p3 * f_sq
}

/// ISO 9613-1 atmospheric absorption of sound (dB/m) at `frequency` (Hz),
/// temperature (C), relative humidity (%) and pressure (kPa).
pub fn iso9613_absorption(frequency: Real, temperature_c: Real, humidity: Real, kpa: Real) -> Real {
    let t = temperature_c + 273.15;
    let (t0, t01, pr) = (293.15, 273.16, 101.325);
    let pa = kpa / pr;
    let c_sat = -6.8346 * (t01 / t).powf(1.261) + 4.6151;
    let h = humidity * 10f64.powf(c_sat) / pa;
    let fr_o = pa * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h));
    let fr_n = pa
        * (t / t0).powf(-0.5)
        * (9.0 + 280.0 * h * (-4.170 * ((t / t0).powf(-1.0 / 3.0) - 1.0)).exp());
    let f2 = frequency * frequency;
    8.686
        * f2
        * (1.84e-11 / pa * (t / t0).sqrt()
            + (t / t0).powf(-2.5)
                * (0.01275 * (-2239.1 / t).exp() / (fr_o + f2 / fr_o)
                    + 0.1068 * (-3352.0 / t).exp() / (fr_n + f2 / fr_n)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mackenzie_reproduces_its_check_values() {
        assert!((mackenzie_sound_speed(25.0, 35.0, 1000.0) - 1550.744).abs() < 1e-3);
        assert!((mackenzie_sound_speed(40.0, 40.0, 10000.0) - 1718.774).abs() < 1e-3);
    }

    #[test]
    fn sea_water_absorption_follows_francois_garrison() {
        let alpha = |khz: Real| francois_garrison_absorption(khz * 1e3, 10.0, 35.0, 0.0, 8.0);
        assert!((alpha(10.0) - 0.96).abs() < 0.02, "{}", alpha(10.0));
        assert!((alpha(100.0) - 33.6).abs() < 0.3, "{}", alpha(100.0));
        assert!((alpha(900.0) - 300.0).abs() < 5.0, "{}", alpha(900.0));
    }

    #[test]
    fn air_absorption_follows_iso_9613() {
        assert!((iso9613_absorption(40e3, 20.0, 50.0, 101.325) - 1.32).abs() < 0.01);
        assert!((iso9613_absorption(58e3, 20.0, 50.0, 101.325) - 1.92).abs() < 0.01);
        assert!((iso9613_absorption(1e3, 20.0, 50.0, 101.325) - 4.66e-3).abs() < 1e-4);
    }

    #[test]
    fn media_speeds_and_losses() {
        assert!((Medium::AIR.speed() - 343.2).abs() < 0.2);
        assert_eq!(Medium::RADIO.speed(), LIGHT_SPEED);
        let tl = Medium::SEA.transmission_loss(100.0, 100e3);
        let alpha = Medium::SEA.absorption(100e3);
        assert!((tl - (40.0 + alpha * 100.0)).abs() < 1e-12);
        assert!((Medium::SEA.impedance() - 1.58e6).abs() < 0.05e6);
        assert!((Medium::AIR.impedance() - 413.0).abs() < 5.0);
    }
}
