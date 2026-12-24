//! How a surface returns radio and sound waves, per shape.
//!
//! A surface splits the echo into a coherent part (physical optics over the
//! ray tube, scaled by the normal-incidence reflectance and the Ament
//! roughness loss) and a diffuse part (Lambert's law, `sigma0 = mu cos^2`).

use super::Wave;
use molla_math::Real;
use std::collections::HashMap;

/// Echo response of one surface at one sensor band.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EchoMaterial {
    /// Coherent power reflection coefficient at normal incidence, `|Gamma|^2`.
    pub reflectance: Real,
    /// RMS surface height (m); scales the coherent power by `exp(-(4 pi h cos / lambda)^2)`.
    pub roughness: Real,
    /// Lambert backscatter parameter `mu` (linear, per unit area).
    pub diffuse: Real,
}

impl EchoMaterial {
    pub const ABSORBER: Self = Self {
        reflectance: 0.0,
        roughness: 0.0,
        diffuse: 0.0,
    };

    /// Perfect smooth mirror: the physical-optics conductor.
    pub const MIRROR: Self = Self {
        reflectance: 1.0,
        roughness: 0.0,
        diffuse: 0.0,
    };

    /// Pure Lambert scatterer with parameter `mu`.
    pub fn lambert(mu: Real) -> Self {
        Self {
            reflectance: 0.0,
            roughness: 0.0,
            diffuse: mu,
        }
    }
}

/// Classes of real surfaces with tabulated electrical and acoustic properties.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaterialClass {
    Metal,
    Concrete,
    Brick,
    Glass,
    Wood,
    Plastic,
    Rubber,
    Flesh,
    Fabric,
    Foliage,
    DrySoil,
    WetSoil,
    Sand,
    Mud,
    Rock,
    Ice,
    Water,
}

/// Tabulated properties behind a class.
struct ClassData {
    /// ITU-R P.2040 `(a, b, c, d)`: `eps' = a f^b`, `sigma = c f^d` (f in GHz).
    itu: [Real; 4],
    /// Characteristic acoustic impedance (Pa s / m).
    impedance: Real,
    /// Fraction of incident sound a porous surface swallows.
    porous: Real,
    roughness: Real,
    /// Lambert `mu` in dB for radio and for sound.
    mu_db: [Real; 2],
}

impl MaterialClass {
    pub const ALL: [Self; 17] = [
        Self::Metal,
        Self::Concrete,
        Self::Brick,
        Self::Glass,
        Self::Wood,
        Self::Plastic,
        Self::Rubber,
        Self::Flesh,
        Self::Fabric,
        Self::Foliage,
        Self::DrySoil,
        Self::WetSoil,
        Self::Sand,
        Self::Mud,
        Self::Rock,
        Self::Ice,
        Self::Water,
    ];

    fn data(self) -> ClassData {
        let d = |itu, impedance, porous, roughness, mu_db| ClassData {
            itu,
            impedance,
            porous,
            roughness,
            mu_db,
        };
        match self {
            Self::Metal => d([1.0, 0.0, 1e7, 0.0], 45.7e6, 0.0, 2e-5, [-25.0, -35.0]),
            Self::Concrete => d(
                [5.24, 0.0, 0.0462, 0.7822],
                8.0e6,
                0.0,
                1e-3,
                [-12.0, -25.0],
            ),
            Self::Brick => d([3.91, 0.0, 0.0238, 0.16], 7.4e6, 0.0, 2e-3, [-12.0, -22.0]),
            Self::Glass => d(
                [6.31, 0.0, 0.0036, 1.3394],
                13.0e6,
                0.0,
                1e-6,
                [-40.0, -45.0],
            ),
            Self::Wood => d(
                [1.99, 0.0, 0.0047, 1.0718],
                2.5e6,
                0.0,
                5e-4,
                [-15.0, -25.0],
            ),
            Self::Plastic => d([2.5, 0.0, 0.005, 1.0], 2.8e6, 0.0, 1e-5, [-30.0, -35.0]),
            Self::Rubber => d([3.0, 0.0, 0.01, 1.0], 1.6e6, 0.0, 2e-4, [-20.0, -30.0]),
            Self::Flesh => d([30.0, -0.4, 1.0, 0.8], 1.63e6, 0.1, 3e-3, [-6.0, -20.0]),
            Self::Fabric => d([1.6, 0.0, 0.003, 1.0], 0.5e6, 0.6, 2e-3, [-10.0, -20.0]),
            Self::Foliage => d([10.0, -0.3, 0.3, 0.8], 1.0e6, 0.5, 2e-2, [-8.0, -15.0]),
            Self::DrySoil => d([3.0, 0.0, 0.00015, 2.52], 0.6e6, 0.2, 1e-2, [-12.0, -20.0]),
            Self::WetSoil => d([30.0, -0.4, 0.15, 1.30], 2.4e6, 0.0, 1e-2, [-10.0, -27.0]),
            Self::Sand => d([3.0, 0.0, 0.00015, 2.52], 3.1e6, 0.1, 5e-3, [-15.0, -30.0]),
            Self::Mud => d([30.0, -0.4, 0.15, 1.30], 2.2e6, 0.0, 2e-3, [-12.0, -40.0]),
            Self::Rock => d([7.0, 0.0, 0.01, 1.0], 10.0e6, 0.0, 1e-2, [-10.0, -20.0]),
            Self::Ice => d([3.17, 0.0, 0.0001, 1.0], 3.5e6, 0.0, 1e-4, [-25.0, -30.0]),
            Self::Water => d([80.0, -0.7, 0.6, 1.4], 1.5e6, 0.0, 1e-3, [-25.0, -30.0]),
        }
    }

    /// Relative complex permittivity `(eps', eps'')` at `frequency` (Hz).
    pub fn permittivity(self, frequency: Real) -> (Real, Real) {
        let [a, b, c, d] = self.data().itu;
        let ghz = (frequency * 1e-9).max(1e-6);
        let sigma = c * ghz.powf(d);
        (a * ghz.powf(b), 17.98 * sigma / ghz)
    }

    /// Echo response of this class to `wave` at `frequency` (Hz).
    pub fn material(self, wave: Wave, frequency: Real) -> EchoMaterial {
        let data = self.data();
        match wave {
            Wave::Radio => {
                let (re, im) = self.permittivity(frequency);
                EchoMaterial {
                    reflectance: fresnel_reflectance(re, im),
                    roughness: data.roughness,
                    diffuse: db_to_linear(data.mu_db[0]),
                }
            }
            Wave::Sound { impedance } => {
                let gamma = (data.impedance - impedance) / (data.impedance + impedance);
                EchoMaterial {
                    reflectance: gamma * gamma * (1.0 - data.porous),
                    roughness: data.roughness,
                    diffuse: db_to_linear(data.mu_db[1]) * (1.0 - data.porous),
                }
            }
        }
    }
}

pub fn db_to_linear(db: Real) -> Real {
    10f64.powf(0.1 * db)
}

pub fn linear_to_db(value: Real) -> Real {
    10.0 * value.max(1e-300).log10()
}

/// Normal-incidence power reflectance `|(1 - sqrt(eps)) / (1 + sqrt(eps))|^2`
/// of a half space with relative permittivity `eps' - j eps''`.
pub fn fresnel_reflectance(re: Real, im: Real) -> Real {
    let modulus = re.hypot(im).sqrt();
    let phase = -0.5 * im.atan2(re);
    let (nr, ni) = (modulus * phase.cos(), modulus * phase.sin());
    ((1.0 - nr).powi(2) + ni * ni) / ((1.0 + nr).powi(2) + ni * ni)
}

/// Per-shape echo responses with a default for every shape not set.
#[derive(Debug, Clone, PartialEq)]
pub struct EchoSurfaces {
    pub default: EchoMaterial,
    shapes: HashMap<u32, EchoMaterial>,
    layers: EchoMaterial,
}

impl EchoSurfaces {
    pub fn uniform(default: EchoMaterial) -> Self {
        Self {
            default,
            shapes: HashMap::new(),
            layers: default,
        }
    }

    /// Every shape as `class` at the band of `wave` and `frequency`.
    pub fn of_class(class: MaterialClass, wave: Wave, frequency: Real) -> Self {
        Self::uniform(class.material(wave, frequency))
    }

    pub fn set(&mut self, shape: u32, material: EchoMaterial) -> &mut Self {
        self.shapes.insert(shape, material);
        self
    }

    pub fn with(mut self, shape: u32, material: EchoMaterial) -> Self {
        self.set(shape, material);
        self
    }

    /// Response of hits whose shape id lies past the model's shapes (particles, cloth, soft bodies).
    pub fn set_layers(&mut self, material: EchoMaterial) -> &mut Self {
        self.layers = material;
        self
    }

    pub fn get(&self, shape: Option<u32>, shape_count: usize) -> EchoMaterial {
        match shape {
            Some(s) if s as usize >= shape_count => self.layers,
            Some(s) => self.shapes.get(&s).copied().unwrap_or(self.default),
            None => EchoMaterial::ABSORBER,
        }
    }

    /// Dense table for shapes `0..shape_count`, followed by the layer response.
    pub fn dense(&self, shape_count: usize) -> Vec<EchoMaterial> {
        (0..shape_count as u32)
            .map(|s| self.get(Some(s), shape_count))
            .chain(std::iter::once(self.layers))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresnel_reflectance_of_lossless_and_conducting_half_spaces() {
        assert!((fresnel_reflectance(4.0, 0.0) - 1.0 / 9.0).abs() < 1e-12);
        assert!(fresnel_reflectance(1.0, 1e12) > 0.999);
        assert!(fresnel_reflectance(1.0, 0.0).abs() < 1e-12);
    }

    #[test]
    fn classes_order_like_their_impedance_and_permittivity() {
        let radar = |c: MaterialClass| c.material(Wave::Radio, 77e9).reflectance;
        assert!(radar(MaterialClass::Metal) > 0.99);
        assert!(radar(MaterialClass::Concrete) > radar(MaterialClass::Wood));
        let water = Wave::Sound { impedance: 1.5e6 };
        let air = Wave::Sound { impedance: 413.0 };
        let sound = |c: MaterialClass, w| c.material(w, 40e3).reflectance;
        assert!(sound(MaterialClass::Concrete, air) > 0.999);
        assert!(sound(MaterialClass::Rock, water) > sound(MaterialClass::Sand, water));
        assert!(sound(MaterialClass::Sand, water) > sound(MaterialClass::Mud, water));
        assert!(sound(MaterialClass::Rubber, water) < 0.01);
    }

    #[test]
    fn table_falls_back_to_default_and_layers() {
        let mut surfaces = EchoSurfaces::uniform(EchoMaterial::MIRROR);
        surfaces.set(2, EchoMaterial::lambert(0.1));
        surfaces.set_layers(EchoMaterial::lambert(0.5));
        assert_eq!(surfaces.get(Some(0), 3), EchoMaterial::MIRROR);
        assert_eq!(surfaces.get(Some(2), 3), EchoMaterial::lambert(0.1));
        assert_eq!(surfaces.get(Some(7), 3), EchoMaterial::lambert(0.5));
        assert_eq!(surfaces.get(None, 3), EchoMaterial::ABSORBER);
        assert_eq!(surfaces.dense(3).len(), 4);
    }
}
