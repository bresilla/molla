//! Quasi-steady load of one wing strip in a medium, over the whole range of angles of attack.
//!
//! The strip frame has X toward the leading edge, Y along the normal and Z along the span, with
//! its origin at mid chord. A still strip carries its load at a pressure centre that moves from a
//! quarter chord in front of mid chord to mid chord at 90 degrees. Of that moment, the part
//! that the added mass gives (Munk's moment of a plate) is kept apart, together with its pair,
//! the chordwise force on a turning plate: the two do no work together. Every lift stands at
//! right angles to the velocity of the point it acts on, so only drag changes the energy.

use std::f64::consts::PI;

use molla_math::{Real, Vec3};

/// Skin friction coefficient of both faces of a laminar plate times the root of its Reynolds
/// number (Blasius).
const BLASIUS: Real = 2.0 * 1.328;
/// Reynolds number below which the friction stops growing.
const LOWEST_REYNOLDS: Real = 100.0;

/// Force coefficients of a strip, per chord times span.
///
/// Attached flow gives `C_L = slope sin a cos a` and an induced drag `induced C_L^2`. Separated
/// flow gives `C_L = lift sin 2a` and `C_D = drag sin^2 a`. The share of separated flow rises
/// around `stall` over about `stall_width`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WingLaw {
    pub slope: Real,
    pub induced: Real,
    /// Angle of attack at half separation and its width (rad); a zero width is separated flow
    /// at every angle.
    pub stall: Real,
    pub stall_width: Real,
    pub lift: Real,
    pub drag: Real,
    /// Drag coefficient at zero angle, without the friction.
    pub profile_drag: Real,
    /// Share of a laminar plate's skin friction.
    pub friction: Real,
    /// Circulation from a turn about a quarter chord, per `rho c^2 omega`.
    pub rotation: Real,
}

impl WingLaw {
    /// A wing that revolves or flaps about its root and keeps its leading-edge swirl. The peaks
    /// are those Dickinson, Lehmann and Sane (1999) measured,
    /// `C_L = 0.225 + 1.58 sin(2.13 a - 7.2)` and `C_D = 1.92 - 1.55 cos(2.04 a - 9.82)` in
    /// degrees, in the `sin a cos a` and `sin^2 a` form of Dickson and Dickinson (2004). The
    /// rotation is that of Sane and Dickinson (2002) for a turn about a quarter chord.
    pub const REVOLVING: Self = Self {
        slope: 3.61,
        induced: 0.0,
        stall: 0.0,
        stall_width: 0.0,
        lift: 1.805,
        drag: 3.10,
        profile_drag: 0.37,
        friction: 0.0,
        rotation: 0.5 * PI,
    };

    /// A thin flapping wing of `aspect_ratio` in forward flight: lifting-line slope while the
    /// flow is attached and [`Self::REVOLVING`] past the stall at 15 degrees.
    #[must_use]
    pub fn flapping(aspect_ratio: Real) -> Self {
        Self {
            slope: 2.0 * PI * aspect_ratio / (aspect_ratio + 2.0),
            induced: 1.0 / (PI * 0.8 * aspect_ratio),
            stall: 15f64.to_radians(),
            stall_width: 4f64.to_radians(),
            profile_drag: 0.01,
            friction: 1.0,
            ..Self::REVOLVING
        }
    }

    /// A fixed plate of `aspect_ratio` whose stalled force is normal to it, `C_N = 2 sin a`
    /// (Beard and McLain 2012).
    #[must_use]
    pub fn plate(aspect_ratio: Real) -> Self {
        Self {
            lift: 1.0,
            drag: 2.0,
            ..Self::flapping(aspect_ratio)
        }
    }

    pub(crate) fn is_valid(&self) -> bool {
        [
            self.slope,
            self.induced,
            self.stall,
            self.stall_width,
            self.lift,
            self.drag,
            self.profile_drag,
            self.friction,
            self.rotation,
        ]
        .iter()
        .all(|v| v.is_finite() && *v >= 0.0)
    }

    /// Lift and drag coefficients at an angle of attack given by its sine and cosine.
    #[must_use]
    pub fn coefficients(&self, sin: Real, cos: Real, friction: Real) -> [Real; 2] {
        let separated = if self.stall_width > 0.0 {
            let angle = sin.abs().min(1.0).asin();
            0.5 + 0.5 * ((angle - self.stall) / self.stall_width).tanh()
        } else {
            1.0
        };
        let attached = self.slope * sin * cos;
        let lift = (1.0 - separated) * attached + separated * 2.0 * self.lift * sin * cos;
        let drag = (1.0 - separated) * self.induced * attached * attached
            + separated * self.drag * sin * sin;
        [lift, drag + self.profile_drag + friction]
    }

    /// Load of a strip of `chord` and `span` that moves with `velocity` at mid chord and turns
    /// with `spin`, both in the strip frame and relative to the medium.
    #[must_use]
    pub fn load(
        &self,
        chord: Real,
        span: Real,
        velocity: Vec3,
        spin: Vec3,
        density: Real,
        viscosity: Real,
    ) -> StripLoad {
        let area = chord * span;
        let (along, down) = direction(velocity.x, velocity.y);
        let reynolds = density * velocity.length() * chord / viscosity.max(1e-12);
        let friction = self.friction * BLASIUS / reynolds.max(LOWEST_REYNOLDS).sqrt();
        let [lift, drag] = self.coefficients(down, along, friction);
        // Munk's moment as an arm of the normal force, and the arm that remains.
        let normal = lift * along + drag * down;
        let munk = if normal.abs() > 1e-9 {
            0.5 * PI * down * along / normal
        } else {
            0.5 * PI * along / (self.slope + drag)
        };
        let arm = 0.25 * along - munk;
        let centre = chord * arm;

        // Coefficients and circulation from turning at the quarter chord, each load at right
        // angles to the motion of its own point.
        let quarter = 0.25 * chord * along;
        let ahead = velocity.y + quarter * spin.z;
        let (cos, sin) = direction(velocity.x, ahead);
        let [lift, drag] = self.coefficients(sin, cos, friction);
        let pressure = 0.5 * density * area * velocity.x.hypot(ahead);
        let up = pressure * lift;
        let turning = self.rotation * density * chord * area * spin.z * cos.abs();
        let (vx, vy) = (velocity.x, velocity.y + spin.z * centre);
        let added = density * plate_added_mass(chord, span)[0] * velocity.y;
        let force = Vec3::new(
            -up * vy - pressure * drag * vx,
            up * vx - pressure * drag * vy,
            -0.5 * density * area * friction * velocity.length() * velocity.z,
        );
        let turned = Vec3::new(-turning * ahead, turning * velocity.x, 0.0);
        let broad = self.drag + self.profile_drag;
        let swirl = 0.5 * density * broad * chord.powi(3) * area / 32.0 * spin.z.abs();
        StripLoad {
            force: force + turned + Vec3::X * added * spin.z,
            moment: centre * force.y + quarter * turned.y - swirl * spin.z - added * velocity.x,
            centre,
            angle: sin.atan2(cos),
            damping: [
                pressure * drag,
                pressure * (self.slope.max(2.0 * self.lift) + broad),
                swirl,
            ],
        }
    }
}

/// Cosine and sine of the angle of attack of a strip that moves with `vx` and `vy`.
fn direction(vx: Real, vy: Real) -> (Real, Real) {
    let speed = vx.hypot(vy);
    if speed > 1e-9 {
        (vx / speed, -vy / speed)
    } else {
        (0.0, 0.0)
    }
}

/// Load of one strip in its own frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StripLoad {
    /// Force (N).
    pub force: Vec3,
    /// Moment about the span axis at mid chord (N m), nose up.
    pub moment: Real,
    /// Point the lift and drag act on, in front of mid chord (m).
    pub centre: Real,
    /// Angle of attack (rad).
    pub angle: Real,
    /// Bounds on the damping of the load: along the chord, along the normal at the pressure
    /// centre (N s/m) and about the span (N m s).
    pub damping: [Real; 3],
}

/// Added mass of a strip along its normal and added inertia about its span at mid chord, per
/// density (Sedov's flat plate).
#[must_use]
pub fn plate_added_mass(chord: Real, span: Real) -> [Real; 2] {
    [
        0.25 * PI * chord * chord * span,
        PI / 128.0 * chord.powi(4) * span,
    ]
}
