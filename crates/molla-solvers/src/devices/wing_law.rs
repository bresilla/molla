//! Load of one wing strip in a medium, over the whole range of angles of attack, with the memory
//! of its wake and with flow that separates late.
//!
//! The strip frame has X toward the leading edge, Y along the normal and Z along the span, with
//! its origin at mid chord. A still strip carries its load at a pressure centre that moves from a
//! quarter chord in front of mid chord to mid chord at 90 degrees. Of that moment, the part
//! that the added mass gives (Munk's moment of a plate) is kept apart, together with its pair,
//! the chordwise force on a turning plate: the two do no work together.
//!
//! The wake a strip has shed blows against the change of its lift. Lift stands at right angles to
//! the flow with the wake in it, so what the wing gives the wake it can get back, never more.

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
    /// Angle of attack at half separation and its width (rad).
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
    /// Share and rate per half chord of travel of the two parts of the lift that come late.
    pub wake: [[Real; 2]; 2],
    /// Chords of travel over which the flow separates and attaches again.
    pub delay: Real,
}

/// What the flow around a strip remembers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WingFlow {
    /// Downwash the two parts of the wake have caught up with (m/s).
    pub caught: [Real; 2],
    /// Share of separated flow, positive on the upper face and negative on the lower one.
    pub separated: Real,
}

/// Late parts of the lift after a sudden change, `1 - a exp(-b s)` with `s` in half chords, for
/// the inverse aspect ratios 0, 1/6 and 1/3 (R. T. Jones 1940).
const WAKES: [[[Real; 2]; 2]; 3] = [
    [[0.335, 0.3], [0.165, 0.0455]],
    [[0.361, 0.381], [0.0, 0.0455]],
    [[0.283, 0.54], [0.0, 0.0455]],
];

fn wake(aspect_ratio: Real) -> [[Real; 2]; 2] {
    let at = (6.0 / aspect_ratio).clamp(0.0, 2.0);
    let low = (at as usize).min(1);
    let (a, b, share) = (WAKES[low], WAKES[low + 1], at - low as Real);
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + share * (b[i][j] - a[i][j])))
}

impl WingFlow {
    /// The same push of the wake in a medium `ratio` times as dense.
    pub(crate) fn thicken(&mut self, ratio: Real) {
        for caught in &mut self.caught {
            *caught /= ratio.max(1.0);
        }
    }
}

impl WingLaw {
    /// A thin flapping wing of `aspect_ratio`: lifting-line slope while the flow is attached and,
    /// past a stall at 15 degrees, a wing that keeps its leading-edge swirl. Its peaks are those
    /// Dickinson, Lehmann and Sane (1999) measured, `C_L = 0.225 + 1.58 sin(2.13 a - 7.2)` and
    /// `C_D = 1.92 - 1.55 cos(2.04 a - 9.82)` in degrees, in the `sin a cos a` and `sin^2 a` form
    /// of Dickson and Dickinson (2004). The rotation is that of Sane and Dickinson (2002) for a
    /// turn about a quarter chord, the delay that of Ayancik and Mulleners (2022).
    #[must_use]
    pub fn flapping(aspect_ratio: Real) -> Self {
        Self {
            slope: 2.0 * PI * aspect_ratio / (aspect_ratio + 2.0),
            induced: 1.0 / (PI * 0.8 * aspect_ratio),
            stall: 15f64.to_radians(),
            stall_width: 4f64.to_radians(),
            lift: 1.805,
            drag: 3.10,
            profile_drag: 0.01,
            friction: 1.0,
            rotation: 0.5 * PI,
            wake: wake(aspect_ratio),
            delay: 4.24,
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
        .chain(self.wake.iter().flatten())
        .all(|v| v.is_finite() && *v >= 0.0)
            && self.slope > 0.0
            && self.stall_width > 0.0
            && self.delay > 0.0
    }

    /// Energy that a strip has put into its wake and can get back (J).
    #[must_use]
    pub fn wake_energy(&self, size: [Real; 2], density: Real, flow: &WingFlow) -> Real {
        let [chord, span] = size;
        let late = self.wake.iter().zip(flow.caught);
        let sum: Real = late
            .filter(|([share, rate], _)| share * rate > 0.0)
            .map(|([share, rate], caught)| caught * caught / (share * rate))
            .sum();
        0.125 * self.slope * density * span * chord * chord * sum
    }

    /// Share of separated flow that a steady angle of attack (rad) settles at.
    #[must_use]
    pub fn separation(&self, angle: Real) -> Real {
        0.5 + 0.5 * ((angle.abs() - self.stall) / self.stall_width).tanh()
    }

    /// Lift and drag coefficients at an angle of attack given by its sine and cosine, with a
    /// `separated` share and without induced drag.
    #[must_use]
    pub fn coefficients(&self, sin: Real, cos: Real, separated: Real, friction: Real) -> [Real; 2] {
        let slope = self.slope + separated * (2.0 * self.lift - self.slope);
        let drag = separated * self.drag * sin * sin + self.profile_drag + friction;
        [slope * sin * cos, drag]
    }

    /// Load of a strip of a `size`, chord and span, in a `medium` of a density and viscosity.
    /// `flow` is brought on by the time of the motion.
    #[must_use]
    pub fn load(
        &self,
        size: [Real; 2],
        motion: StripMotion,
        medium: [Real; 2],
        flow: &mut WingFlow,
    ) -> StripLoad {
        let ([chord, span], [density, viscosity]) = (size, medium);
        let StripMotion {
            velocity,
            spin,
            dt,
            carried,
        } = motion;
        let area = chord * span;
        let (along, down) = direction(velocity.x, velocity.y);
        let reynolds = density * velocity.length() * chord / viscosity.max(1e-12);
        // Each face separates on its own, over the chords travelled.
        let speed = velocity.length();
        let goal = self.separation(down.clamp(-1.0, 1.0).asin()) * down.signum();
        flow.separated +=
            (goal - flow.separated) * (1.0 - (-dt * speed / (self.delay * chord)).exp());
        let separated = flow.separated.abs();
        let friction = self.friction * BLASIUS / reynolds.max(LOWEST_REYNOLDS).sqrt();
        let [lift, drag] = self.coefficients(down, along, separated, friction);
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
        let [lift, drag] = self.coefficients(sin, cos, separated, friction);
        let pace = velocity.x.hypot(ahead);
        let pressure = 0.5 * density * area * pace;
        // Downwash that makes the circulation, the part that turning adds, and what the wake
        // still holds back.
        let gain = 0.5 * self.slope * density * area;
        let steady = lift * pace / self.slope;
        let turned = 2.0 * self.rotation * chord * spin.z * cos.abs() / self.slope;
        let mut held = 0.0;
        for ([share, rate], caught) in self.wake.into_iter().zip(&mut flow.caught) {
            let goal = share * (steady + turned);
            *caught = goal + (*caught - goal) * (-2.0 * rate * pace * dt / chord).exp();
            held += goal - *caught;
        }
        let up = gain * (steady - held);
        let turning = gain * turned;
        let late = (steady - held) * self.slope / pace.max(1e-9);
        let late = late.clamp(-self.slope, self.slope);
        let drag = drag + (1.0 - separated) * self.induced * late * late;
        let (vx, vy) = (velocity.x, velocity.y + spin.z * centre);
        let added = carried * plate_added_mass(chord, span)[0] * velocity.y;
        let force = Vec3::new(
            -up * vy - pressure * drag * vx,
            up * vx - pressure * drag * vy,
            -0.5 * density * area * friction * velocity.length() * velocity.z,
        );
        let back = (up + turning) * held;
        let swung = Vec3::new(
            -turning * ahead - back * cos,
            turning * velocity.x + back * sin,
            0.0,
        );
        let broad = self.drag + self.profile_drag;
        let swirl = 0.5 * density * broad * chord.powi(3) * area / 32.0 * spin.z.abs();
        StripLoad {
            force: force + swung + Vec3::X * added * spin.z,
            moment: centre * force.y + quarter * swung.y - swirl * spin.z - added * velocity.x,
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

/// Motion of a strip at mid chord in its own frame, relative to the medium, over `dt`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StripMotion {
    pub velocity: Vec3,
    pub spin: Vec3,
    pub dt: Real,
    /// Density of the medium whose added mass is in the mass matrix (kg/m^3).
    pub carried: Real,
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
