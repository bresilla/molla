use crate::wave::{Draught, Waves};
use crate::{Gust, MAX_GUSTS, MAX_WAVES};
use molla_core::{Error, Result};
use molla_math::{Real, Vec3};
use std::sync::Arc;

/// What a wind field is built from.
#[derive(Clone, Debug, PartialEq)]
pub struct WindSpec {
    /// Mean wind at the reference height (m/s), along the ground.
    pub mean: Vec3,
    /// Unit vector away from the ground.
    pub up: Vec3,
    /// Place of the ground along `up` (m).
    pub ground: Real,
    /// Height over the ground at which `mean` blows (m).
    pub reference_height: Real,
    /// Roughness length of the ground (m), about a tenth of what grows on it: 0.03 for short
    /// grass. Zero gives the same mean wind at every height.
    pub roughness: Real,
    /// Strength of the turbulence far from the ground: standard deviation along the wind over
    /// the mean at the reference height. At the ground it is 6 % larger along the wind and
    /// 13 % across it, and nothing moves up or down.
    pub turbulence: Real,
    /// Length of the eddies that carry most energy (m).
    pub eddy_length: Real,
    /// How far the shear of the wind stretches the eddies; zero gives the same strength in all
    /// directions.
    pub shear: Real,
    /// Number of waves, at most [`MAX_WAVES`].
    pub waves: usize,
    pub seed: u64,
    /// Single gusts, at most [`MAX_GUSTS`].
    pub gusts: Vec<Gust>,
}

impl WindSpec {
    /// Wind over open grassland with `mean` at 10 m and a turbulence of 15 %, with the eddies
    /// of the wind turbine standard IEC 61400-1.
    pub fn new(mean: Vec3, up: Vec3) -> Self {
        Self {
            mean,
            up,
            ground: 0.0,
            reference_height: 10.0,
            roughness: 0.03,
            turbulence: 0.15,
            eddy_length: 5.6,
            shear: 3.9,
            waves: 128,
            seed: 1,
            gusts: Vec::new(),
        }
    }

    fn check(&self) -> Result<()> {
        let fail = |what: &str| Err(Error::Build(format!("wind: {what}")));
        if !self.mean.is_finite() || !self.up.is_finite() || !self.ground.is_finite() {
            return fail("mean, up and ground must be finite");
        }
        if (self.up.length_squared() - 1.0).abs() > 1e-9 {
            return fail("up must have unit length");
        }
        if self.mean.dot(self.up).abs() > 1e-9 * self.mean.length() {
            return fail("the mean wind must blow along the ground");
        }
        let positive = [self.reference_height, self.eddy_length];
        if positive.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return fail("reference height and eddy length must be positive");
        }
        let others = [self.roughness, self.turbulence, self.shear];
        if others.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return fail("roughness, turbulence and shear must not be negative");
        }
        if self.waves > MAX_WAVES || (self.turbulence > 0.0 && self.waves == 0) {
            return fail("turbulence needs 1 to 256 waves");
        }
        if self.gusts.len() > MAX_GUSTS {
            return fail("at most 4 gusts");
        }
        self.gusts.iter().try_for_each(|g| g.check(self.up))
    }
}

#[derive(Debug, PartialEq)]
pub(crate) struct Field {
    pub spec: WindSpec,
    pub waves: Waves,
}

/// Air velocity at every position and time. Cloning is cheap.
#[derive(Clone, Debug, PartialEq)]
pub struct Wind(pub(crate) Kind);

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Kind {
    Uniform(Vec3),
    Field(Arc<Field>),
}

impl Default for Wind {
    fn default() -> Self {
        Self::uniform(Vec3::ZERO)
    }
}

impl From<Vec3> for Wind {
    fn from(velocity: Vec3) -> Self {
        Self::uniform(velocity)
    }
}

impl Wind {
    /// The same velocity everywhere, always.
    pub const fn uniform(velocity: Vec3) -> Self {
        Self(Kind::Uniform(velocity))
    }

    pub fn new(spec: WindSpec) -> Result<Self> {
        spec.check()?;
        let speed = spec.mean.length();
        let waves = if spec.turbulence > 0.0 && speed > 0.0 {
            Waves::draw(&Draught {
                along: spec.mean / speed,
                up: spec.up,
                speed,
                strength: spec.turbulence * speed,
                length: spec.eddy_length,
                shear: spec.shear,
                count: spec.waves,
                seed: spec.seed,
            })
        } else {
            Waves::default()
        };
        Ok(Self(Kind::Field(Arc::new(Field { spec, waves }))))
    }

    /// The velocity of a uniform wind.
    pub fn as_uniform(&self) -> Option<Vec3> {
        match &self.0 {
            Kind::Uniform(velocity) => Some(*velocity),
            Kind::Field(_) => None,
        }
    }

    pub fn is_finite(&self) -> bool {
        self.as_uniform().is_none_or(Vec3::is_finite)
    }

    /// Mean wind at `point`, without turbulence and gusts.
    pub fn mean(&self, point: Vec3) -> Vec3 {
        match &self.0 {
            Kind::Uniform(velocity) => *velocity,
            Kind::Field(field) => field.spec.mean * field.shape(field.height(point))[0],
        }
    }

    /// Air velocity at `point` and `time` (m/s). Below the ground it is that at the ground.
    pub fn at(&self, point: Vec3, time: Real) -> Vec3 {
        let field = match &self.0 {
            Kind::Uniform(velocity) => return *velocity,
            Kind::Field(field) => field,
        };
        let (spec, height) = (&field.spec, field.height(point));
        let mut velocity = spec.mean * field.shape(height)[0];
        if field.waves.len() > 0 {
            velocity += field.waves.sum(point, height, time, spec.up);
        }
        for gust in &spec.gusts {
            velocity += gust.at(point, time, spec.up, field.shape(height));
        }
        velocity
    }
}

impl Field {
    fn height(&self, point: Vec3) -> Real {
        (point.dot(self.spec.up) - self.spec.ground).max(0.0)
    }

    /// Mean wind at `height` over that at the reference height, and the integral of that from
    /// the ground (m).
    fn shape(&self, height: Real) -> [Real; 2] {
        let (z0, reference) = (self.spec.roughness, self.spec.reference_height);
        if z0 == 0.0 {
            [1.0, height]
        } else {
            let log = (reference / z0).ln_1p();
            let here = (height / z0).ln_1p();
            [here / log, ((height + z0) * here - height) / log]
        }
    }
}
