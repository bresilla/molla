//! Rain and fog between a sensor and its target: extinction and false returns of laser scanners,
//! attenuation of radar.
//!
//! Sources:
//! - fog extinction from the meteorological optical range, the distance over which light keeps
//!   5 % of its strength (Koschmieder's law with the 5 % contrast of the WMO definition);
//! - rain extinction at 905 nm and single drops as false targets: Kilic et al. 2021, "Lidar light
//!   scattering augmentation (LISA)", with the drop sizes of Marshall and Palmer 1948;
//! - fog as a soft target of the laser pulse: Rasshofer et al. 2011, in the form of Hahner et al.
//!   2021, "Fog simulation on real LiDAR point clouds for 3D object detection in adverse weather";
//! - radio attenuation by rain: ITU-R P.838-3; by fog: ITU-R P.840-8.

use crate::echo::Medium;
use crate::noise::SensorRng;
use molla_core::{Error, Result};
use molla_math::Real;
use std::f64::consts::PI;

/// Decibels per neper of power.
const DB: Real = 4.342_944_819_032_518;
/// Marshall-Palmer drop count per volume and diameter (1/(m^3 mm)).
const DROPS: Real = 8000.0;
/// Smallest and largest drops that are placed one by one (mm).
const DROP_SIZES: (Real, Real) = (0.2, 6.0);
/// Share of the light that a water drop returns at normal incidence, `((n - 1) / (n + 1))^2`.
const DROP_REFLECTIVITY: Real = 0.0201;
/// Fog backscatter (1/(m sr)) times the meteorological optical range (m).
const FOG_BACKSCATTER: Real = 0.046;
const LIGHT_SPEED: Real = crate::echo::medium::LIGHT_SPEED;

/// Rain and fog, the same everywhere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weather {
    pub rain_mm_per_h: Real,
    /// Meteorological optical range in the fog alone (m); infinite without fog.
    pub visibility: Real,
    pub temperature_c: Real,
}

impl Default for Weather {
    fn default() -> Self {
        Self::CLEAR
    }
}

impl Weather {
    pub const CLEAR: Self = Self {
        rain_mm_per_h: 0.0,
        visibility: Real::INFINITY,
        temperature_c: 10.0,
    };

    pub fn validate(&self) -> Result<()> {
        let rain = self.rain_mm_per_h;
        if !(rain.is_finite() && rain >= 0.0)
            || self.visibility.is_nan()
            || self.visibility <= 0.0
            || !(-40.0..=60.0).contains(&self.temperature_c)
        {
            return Err(Error::Build(
                "weather: rain must be non-negative, visibility positive, -40 to 60 C".into(),
            ));
        }
        Ok(())
    }

    /// One-way extinction of near-infrared light (1/m).
    pub fn light_extinction(&self) -> Real {
        1.45 * self.rain_mm_per_h.powf(0.64) * 1e-3 / DB + 20.0_f64.ln() / self.visibility
    }

    /// Liquid water in the fog (g/m^3): a power law through the two fogs of ITU-R P.840,
    /// 0.05 g/m^3 at 300 m and 0.5 g/m^3 at 50 m visibility.
    pub fn fog_water(&self) -> Real {
        0.05 * (300.0 / self.visibility).powf(10.0_f64.ln() / 6.0_f64.ln())
    }

    /// One-way attenuation (dB/km) of a level radio beam of `frequency` (Hz, 1 to 200 GHz).
    pub fn radio_attenuation(&self, frequency: Real, polarization: Polarization) -> Real {
        let ghz = frequency * 1e-9;
        let (k, alpha) = rain_coefficients(ghz, polarization);
        let rain = k * self.rain_mm_per_h.powf(alpha);
        rain + fog_coefficient(ghz, self.temperature_c + 273.15) * self.fog_water()
    }

    /// Medium of a radar at `frequency` (Hz) in this weather.
    pub fn radio_medium(&self, frequency: Real, polarization: Polarization) -> Medium {
        Medium::Radio {
            attenuation_db_per_km: self.radio_attenuation(frequency, polarization),
        }
    }

    /// Slope (1/mm) of the Marshall-Palmer drop sizes.
    fn drop_slope(&self) -> Real {
        4.1 * self.rain_mm_per_h.powf(-0.21)
    }

    /// Drops per cubic metre with a diameter over `diameter` (mm).
    pub fn drops_over(&self, diameter: Real) -> Real {
        if self.rain_mm_per_h <= 0.0 {
            return 0.0;
        }
        let slope = self.drop_slope();
        DROPS / slope * (-slope * diameter).exp()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Polarization {
    Horizontal,
    Vertical,
}

/// `k` and `alpha` of `k R^alpha` (dB/km, `R` in mm/h) of ITU-R P.838-3 at `ghz` (1 to 1000).
pub fn rain_coefficients(ghz: Real, polarization: Polarization) -> (Real, Real) {
    type Terms = &'static [[Real; 3]];
    let (k, alpha): ((Terms, [Real; 2]), (Terms, [Real; 2])) = match polarization {
        Polarization::Horizontal => (
            (
                &[
                    [-5.33980, -0.10008, 1.13098],
                    [-0.35351, 1.26970, 0.45400],
                    [-0.23789, 0.86036, 0.15354],
                    [-0.94158, 0.64552, 0.16817],
                ],
                [-0.18961, 0.71147],
            ),
            (
                &[
                    [-0.14318, 1.82442, -0.55187],
                    [0.29591, 0.77564, 0.19822],
                    [0.32177, 0.63773, 0.13164],
                    [-5.37610, -0.96230, 1.47828],
                    [16.1721, -3.29980, 3.43990],
                ],
                [0.67849, -1.95537],
            ),
        ),
        Polarization::Vertical => (
            (
                &[
                    [-3.80595, 0.56934, 0.81061],
                    [-3.44965, -0.22911, 0.51059],
                    [-0.39902, 0.73042, 0.11899],
                    [0.50167, 1.07319, 0.27195],
                ],
                [-0.16398, 0.63297],
            ),
            (
                &[
                    [-0.07771, 2.33840, -0.76284],
                    [0.56727, 0.95545, 0.54039],
                    [-0.20238, 1.14520, 0.26809],
                    [-48.2991, 0.791669, 0.116226],
                    [48.5833, 0.791459, 0.116479],
                ],
                [-0.053739, 0.83433],
            ),
        ),
    };
    let x = ghz.log10();
    let fit = |(terms, [m, c]): (Terms, [Real; 2])| {
        let bumps = terms
            .iter()
            .map(|[a, b, c]| a * (-((x - b) / c).powi(2)).exp());
        bumps.sum::<Real>() + m * x + c
    };
    (10.0_f64.powf(fit(k)), fit(alpha))
}

/// Attenuation of fog per liquid water ((dB/km)/(g/m^3)) of ITU-R P.840-8 at `ghz` (up to 200)
/// and water temperature `kelvin`.
pub fn fog_coefficient(ghz: Real, kelvin: Real) -> Real {
    let theta = 300.0 / kelvin - 1.0;
    let e0 = 77.66 + 103.3 * theta;
    let (e1, e2) = (0.0671 * e0, 3.52);
    let fp = 20.20 - 146.0 * theta + 316.0 * theta * theta;
    let fs = 39.8 * fp;
    let (p, s) = (ghz / fp, ghz / fs);
    let loss = p * (e0 - e1) / (1.0 + p * p) + s * (e1 - e2) / (1.0 + s * s);
    let real = (e0 - e1) / (1.0 + p * p) + (e1 - e2) / (1.0 + s * s) + e2;
    let eta = (2.0 + real) / loss;
    0.819 * ghz / (loss * (1.0 + eta * eta))
}

/// Beam, pulse and detection limit of a laser scanner channel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaserOptics {
    /// Beam diameter at the window (m).
    pub aperture: Real,
    /// Full opening angle of the beam (rad).
    pub divergence: Real,
    /// Half-power width of the pulse (s).
    pub pulse: Real,
    /// Range up to which the receiver sees none of the beam, and from which it sees all of it (m).
    /// Hahner et al. call the values of real scanners unknown and below 2 m, so the share of near
    /// false returns is uncertain.
    pub overlap: (Real, Real),
    /// A facing target of this reflectivity is found half of the time at this range in clear
    /// air (m).
    pub limit: (Real, Real),
    /// Detection limit over the standard deviation of the receiver noise; infinite without noise.
    pub margin: Real,
}

impl Default for LaserOptics {
    /// 10 mm window, 3 mrad beam, 10 ns pulse, 10 % target found to 60 m, limit
    /// five deviations over the noise.
    fn default() -> Self {
        Self {
            aperture: 0.01,
            divergence: 0.003,
            pulse: 10e-9,
            overlap: (0.9, 1.0),
            limit: (0.1, 60.0),
            margin: 5.0,
        }
    }
}

impl LaserOptics {
    pub fn validate(&self) -> Result<()> {
        let (none, all) = self.overlap;
        let positive = [
            self.divergence,
            self.pulse,
            self.limit.0,
            self.limit.1,
            none,
        ];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0))
            || !(self.aperture.is_finite() && self.aperture >= 0.0)
            || !(all.is_finite() && all > none)
            || self.margin.is_nan()
            || self.margin < 1.0
        {
            return Err(Error::Build("laser optics: values out of range".into()));
        }
        Ok(())
    }

    /// Weakest received power that counts as a return, in units of reflectivity over range squared.
    pub fn threshold(&self) -> Real {
        self.limit.0 / (self.limit.1 * self.limit.1)
    }

    fn beam_width(&self, range: Real) -> Real {
        self.aperture + self.divergence * range
    }

    /// Volume of the beam out to `range` (m^3).
    fn beam_volume(&self, range: Real) -> Real {
        let cube = |r: Real| self.beam_width(r).powi(3);
        PI / 12.0 * (cube(range) - cube(0.0)) / self.divergence
    }

    /// Share of the light at `range` that the receiver sees.
    fn seen(&self, range: Real) -> Real {
        let (none, all) = self.overlap;
        ((range - none) / (all - none)).clamp(0.0, 1.0)
    }
}

/// The strongest return of one laser pulse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LaserReturn {
    /// Nothing above the detection limit.
    Lost,
    Target {
        power: Real,
    },
    Drop {
        range: Real,
        power: Real,
    },
    Fog {
        range: Real,
        power: Real,
    },
}

/// Range steps of the fog table.
const FOG_STEPS: usize = 96;

/// What a laser scanner receives in one weather. Powers are reflectivity times the cosine of
/// incidence over range squared, after losses.
#[derive(Debug, Clone)]
pub struct WeatherLaser {
    weather: Weather,
    optics: LaserOptics,
    seed: u64,
    extinction: Real,
    /// Farthest range at which the largest drop is found, and the mean drop count up to there.
    drops: (Real, Real),
    /// Strongest fog return and its range for targets at equal steps of range up to `fog_reach`.
    fog: Vec<(Real, Real)>,
    fog_reach: Real,
}

impl WeatherLaser {
    pub fn new(weather: Weather, optics: LaserOptics, seed: u64) -> Result<Self> {
        weather.validate()?;
        optics.validate()?;
        let extinction = weather.light_extinction();
        let mut laser = Self {
            weather,
            optics,
            seed,
            extinction,
            drops: (0.0, 0.0),
            fog: Vec::new(),
            fog_reach: optics.overlap.1 + 1.5 * LIGHT_SPEED * optics.pulse,
        };
        if weather.rain_mm_per_h > 0.0 {
            let (mut near, mut far) = (optics.overlap.1, optics.limit.1);
            for _ in 0..50 {
                let middle = 0.5 * (near + far);
                match laser.drop_power(middle, DROP_SIZES.1) > optics.threshold() {
                    true => near = middle,
                    false => far = middle,
                }
            }
            let count = weather.drops_over(DROP_SIZES.0) * optics.beam_volume(near);
            laser.drops = (near, count);
        }
        if weather.visibility.is_finite() {
            laser.fog = (0..=FOG_STEPS)
                .map(|i| laser.fog_peak(laser.fog_reach * i as Real / FOG_STEPS as Real))
                .collect();
        }
        Ok(laser)
    }

    pub fn weather(&self) -> Weather {
        self.weather
    }

    fn losses(&self, range: Real) -> Real {
        (-2.0 * self.extinction * range).exp() / (range * range)
    }

    /// Received power of a target of `reflectivity` (times the cosine of incidence) at `range`.
    pub fn target_power(&self, range: Real, reflectivity: Real) -> Real {
        reflectivity * self.losses(range)
    }

    /// Received power of a drop of `diameter` (mm) in the beam at `range`.
    fn drop_power(&self, range: Real, diameter: Real) -> Real {
        let cover = 1e-3 * diameter / self.optics.beam_width(range);
        let seen = self.optics.seen(range);
        DROP_REFLECTIVITY * seen * self.losses(range) * (cover * cover).min(1.0)
    }

    /// Peak power of the fog in front of a target at `end`, and the range where it appears.
    fn fog_peak(&self, end: Real) -> (Real, Real) {
        let length = LIGHT_SPEED * self.optics.pulse;
        let first = self.optics.overlap.0;
        let backscatter = PI * FOG_BACKSCATTER / self.weather.visibility;
        let mut best = (0.0, first);
        let steps = 60;
        for i in 1..=steps {
            let range = first + (end + length - first) * i as Real / steps as Real;
            let (from, to) = ((range - length).max(first), range.min(end));
            if to <= from {
                continue;
            }
            let n = 120;
            let h = (to - from) / n as Real;
            let sum: Real = (0..n)
                .map(|j| {
                    let r = from + (j as Real + 0.5) * h;
                    let pulse = (PI * (range - r) / length).sin().powi(2);
                    pulse * self.optics.seen(r) * self.losses(r)
                })
                .sum();
            let power = backscatter * sum * h;
            if power > best.0 {
                best = (power, range);
            }
        }
        best
    }

    /// Strongest fog return in front of a target at `end` (m), as power and range.
    pub fn fog_return(&self, end: Real) -> (Real, Real) {
        if self.fog.is_empty() {
            return (0.0, 0.0);
        }
        let x = (end / self.fog_reach).clamp(0.0, 1.0) * FOG_STEPS as Real;
        let i = (x as usize).min(FOG_STEPS - 1);
        let (a, b, t) = (self.fog[i], self.fog[i + 1], x - i as Real);
        (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
    }

    /// Strongest return of `pulse`, whose beam ends on `target`: range (m) and reflectivity times
    /// the cosine of incidence, or nothing within reach. The same pulse draws the same drops.
    pub fn receive(&self, pulse: u64, target: Option<(Real, Real)>) -> LaserReturn {
        let end = target.map_or(Real::INFINITY, |(range, _)| range);
        let mut rng = SensorRng::stream(self.seed, pulse);
        let limit = self.optics.threshold();
        let noise = limit / self.optics.margin;
        let mut best = (limit, LaserReturn::Lost);
        if let Some((range, reflectivity)) = target {
            let power = self.target_power(range, reflectivity) + noise * rng.normal();
            if power >= best.0 {
                best = (power, LaserReturn::Target { power });
            }
        }
        let (mean, peak) = self.fog_return(end);
        let power = mean + noise * rng.normal();
        if mean > 0.0 && power > best.0 {
            let range = (peak * 2.0_f64.powf(2.0 * rng.uniform() - 1.0)).min(end);
            best = (power, LaserReturn::Fog { range, power });
        }
        let (reach, mean) = self.drops;
        let mut waited = -rng.uniform().ln();
        while waited < mean {
            waited -= rng.uniform().ln();
            let start = self.optics.beam_width(0.0).powi(3);
            let stop = self.optics.beam_width(reach).powi(3);
            let width = (start + (stop - start) * rng.uniform()).cbrt();
            let range = (width - self.optics.aperture) / self.optics.divergence;
            let diameter = DROP_SIZES.0 - rng.uniform().ln() / self.weather.drop_slope();
            let power = self.drop_power(range, diameter.min(DROP_SIZES.1)) + noise * rng.normal();
            if range < end && power > best.0 {
                best = (power, LaserReturn::Drop { range, power });
            }
        }
        best.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rain(rate: Real) -> Weather {
        Weather {
            rain_mm_per_h: rate,
            ..Weather::CLEAR
        }
    }

    fn fog(visibility: Real) -> Weather {
        Weather {
            visibility,
            ..Weather::CLEAR
        }
    }

    fn silent() -> LaserOptics {
        LaserOptics {
            margin: Real::INFINITY,
            ..LaserOptics::default()
        }
    }

    #[test]
    fn receiver_noise_makes_the_range_limit_gradual() {
        let laser = WeatherLaser::new(Weather::CLEAR, LaserOptics::default(), 4).unwrap();
        let share = |range: Real| {
            let found = |p: &u64| laser.receive(*p, Some((range, 0.1))) != LaserReturn::Lost;
            (0..4000).filter(found).count() as Real / 4000.0
        };
        assert!((share(60.0) - 0.5).abs() < 0.04);
        assert!(share(45.0) > 0.99 && share(90.0) < 0.01);
        assert_eq!(laser.receive(7, None), LaserReturn::Lost);
    }

    #[test]
    fn light_keeps_five_percent_over_the_visibility() {
        let left = (-fog(120.0).light_extinction() * 120.0).exp();
        assert!((left - 0.05).abs() < 1e-12);
        assert_eq!(Weather::CLEAR.light_extinction(), 0.0);
    }

    #[test]
    fn rain_extinction_agrees_with_the_shadow_of_its_drops() {
        for rate in [5.0, 25.0, 50.0] {
            let slope = rain(rate).drop_slope();
            let shadow = PI * DROPS / slope.powi(3) * 1e-6;
            let ratio = rain(rate).light_extinction() / shadow;
            assert!((ratio - 1.0).abs() < 0.25, "{rate} mm/h: {ratio}");
        }
    }

    #[test]
    fn rain_attenuation_follows_the_itu_table() {
        for (ghz, kh, ah, kv, av) in [
            (70.0, 1.0315, 0.7345, 1.0253, 0.7215),
            (75.0, 1.1048, 0.7221, 1.1000, 0.7110),
            (80.0, 1.1704, 0.7115, 1.1668, 0.7021),
        ] {
            let (k, a) = rain_coefficients(ghz, Polarization::Horizontal);
            assert!((k - kh).abs() < 1e-3 && (a - ah).abs() < 1e-3, "{k} {a}");
            let (k, a) = rain_coefficients(ghz, Polarization::Vertical);
            assert!((k - kv).abs() < 1e-3 && (a - av).abs() < 1e-3, "{k} {a}");
        }
    }

    #[test]
    fn fog_water_and_attenuation_follow_the_itu_values() {
        assert!((fog(300.0).fog_water() - 0.05).abs() < 1e-12);
        assert!((fog(50.0).fog_water() - 0.5).abs() < 1e-12);
        assert_eq!(Weather::CLEAR.fog_water(), 0.0);
        let low = fog_coefficient(10.0, 273.15);
        let rayleigh = fog_coefficient(20.0, 273.15) / low;
        assert!((rayleigh - 4.0).abs() < 0.5, "{rayleigh}");
        let thick = fog(50.0).radio_attenuation(77e9, Polarization::Vertical);
        assert!((1.5..3.5).contains(&thick), "{thick}");
    }

    #[test]
    fn a_target_is_lost_at_the_datasheet_range_in_clear_air() {
        let laser = WeatherLaser::new(Weather::CLEAR, silent(), 1).unwrap();
        let at = |range| laser.receive(0, Some((range, 0.1)));
        assert!(matches!(at(59.9), LaserReturn::Target { .. }));
        assert_eq!(at(60.1), LaserReturn::Lost);
        assert_eq!(laser.receive(0, None), LaserReturn::Lost);
    }

    #[test]
    fn drops_in_the_beam_follow_the_expected_count() {
        let laser = WeatherLaser::new(rain(30.0), silent(), 5).unwrap();
        let pulses = 40_000;
        let found = (0..pulses)
            .filter(|&p| matches!(laser.receive(p, None), LaserReturn::Drop { .. }))
            .count() as Real;
        let (reach, _) = laser.drops;
        let steps = 4000;
        let h = reach / steps as Real;
        let mean: Real = (0..steps)
            .map(|i| {
                let r = (i as Real + 0.5) * h;
                let full = laser.drop_power(r, 1e6);
                let share = laser.optics.threshold() / full;
                if share >= 1.0 {
                    return 0.0;
                }
                let smallest = 1e3 * laser.optics.beam_width(r) * share.sqrt();
                let count = laser.weather.drops_over(smallest.max(DROP_SIZES.0));
                count * PI / 4.0 * laser.optics.beam_width(r).powi(2) * h
            })
            .sum();
        let expected = pulses as Real * (1.0 - (-mean).exp());
        let spread = expected.sqrt();
        assert!(
            (found - expected).abs() < 5.0 * spread,
            "{found} {expected}"
        );
    }

    #[test]
    fn thick_fog_hides_a_far_target_and_answers_itself() {
        let laser = WeatherLaser::new(fog(50.0), LaserOptics::default(), 9).unwrap();
        assert!(matches!(
            laser.receive(3, Some((3.0, 0.5))),
            LaserReturn::Target { .. }
        ));
        let LaserReturn::Fog { range, .. } = laser.receive(3, Some((40.0, 0.5))) else {
            panic!("no fog return");
        };
        assert!((0.5..12.0).contains(&range), "{range}");
        let light = WeatherLaser::new(fog(5000.0), LaserOptics::default(), 9).unwrap();
        assert!(matches!(
            light.receive(3, Some((40.0, 0.5))),
            LaserReturn::Target { .. }
        ));
    }

    #[test]
    fn weather_out_of_range_is_refused() {
        assert!(rain(-1.0).validate().is_err());
        assert!(fog(0.0).validate().is_err());
        assert!(fog(Real::NAN).validate().is_err());
        assert!(Weather::CLEAR.validate().is_ok());
    }
}
