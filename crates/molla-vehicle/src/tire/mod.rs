//! Tyre force models and the wheel-ground force element.
//!
//! A tyre is a force element: each step the wheel queries the [`Terrain`] under
//! its hub, derives the normal load, the slip ratio, slip angle and camber in
//! the ISO-W contact frame (x forward, y left, z along the ground normal), and a
//! [`TireModel`] maps them to contact forces and moments.

mod brush;
mod magic_formula;

pub use brush::BrushTire;
pub use magic_formula::{MagicFormula, MfCoefficients};

use crate::terrain::Terrain;
use molla_math::{Real, Vec3};
use std::f64::consts::PI;

/// Operating point of a tyre in the ISO-W contact frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TireSlip {
    /// Longitudinal slip ratio `(omega Re - Vx) / |Vx|`.
    pub kappa: Real,
    /// Slip angle (rad), positive when the contact centre moves to the left.
    pub alpha: Real,
    /// Inclination angle (rad), positive when the wheel top leans to the right.
    pub gamma: Real,
    /// Normal load (N).
    pub fz: Real,
    /// Forward speed of the contact centre over the ground (m/s).
    pub vx: Real,
    /// Surface friction relative to the surface the tyre data describes.
    pub friction: Real,
    /// Inflation pressure (Pa); `None` uses the model's own.
    pub pressure: Option<Real>,
}

impl TireSlip {
    /// Free rolling at `vx` under load `fz` on the reference surface.
    pub fn rolling(fz: Real, vx: Real) -> Self {
        Self {
            kappa: 0.0,
            alpha: 0.0,
            gamma: 0.0,
            fz,
            vx,
            friction: 1.0,
            pressure: None,
        }
    }
}

/// Contact-frame forces and moments of a tyre.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TireForces {
    /// Longitudinal force (N), positive forward.
    pub fx: Real,
    /// Lateral force (N), positive to the left.
    pub fy: Real,
    /// Aligning moment about the ground normal (N m).
    pub mz: Real,
    /// Rolling-resistance moment about the left-pointing axle (N m); opposes forward rolling.
    pub my: Real,
}

/// Small-slip stiffness, relaxation lengths and friction capacity at an operating point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TireCompliance {
    /// Longitudinal slip stiffness `dFx/dkappa` and cornering stiffness `|dFy/dalpha|` (N).
    pub slip_stiffness: [Real; 2],
    /// Longitudinal and lateral relaxation lengths (m).
    pub relaxation_length: [Real; 2],
    /// Largest tangential force the contact can carry (N).
    pub grip: Real,
}

impl TireCompliance {
    /// Carcass stiffness `slip stiffness / relaxation length` (N/m), longitudinal and lateral.
    pub fn carcass_stiffness(&self) -> [Real; 2] {
        [0, 1].map(|i| self.slip_stiffness[i] / self.relaxation_length[i].max(1.0e-6))
    }
}

/// Steady-state slip-to-force law of a tyre.
pub trait TireModel: Send + Sync {
    /// Forces at an operating point.
    fn forces(&self, slip: &TireSlip) -> TireForces;
    /// Slip stiffness, relaxation lengths and grip at an operating point.
    fn compliance(&self, slip: &TireSlip) -> TireCompliance;
    /// Speed below which slip is carried by the contact deflection alone (m/s).
    fn low_speed(&self) -> Real {
        1.0
    }
    /// Parameters of a built-in model; `None` for any other model.
    fn params(&self) -> Option<TireParams> {
        None
    }
}

/// Parameter set of a built-in tyre model.
#[derive(Clone, Debug, PartialEq)]
pub enum TireParams {
    Brush(BrushTire),
    MagicFormula(Box<MfCoefficients>),
}

/// Lagged contact-patch slip of one wheel (first-order relaxation-length model).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TireTransient {
    /// Relaxed slip ratio.
    pub kappa: Real,
    /// Tangent of the relaxed slip angle.
    pub tan_alpha: Real,
}

impl TireTransient {
    /// Advance `sigma dk/dt + V k = -Vs` by implicit Euler for both directions, where
    /// `V` is the speed the tread is transported through the contact. Past
    /// `|kappa| = 2` or `|tan alpha| = 3` both are scaled by one factor, which
    /// keeps the slip direction.
    pub fn advance(
        &mut self,
        slip_velocity: [Real; 2],
        vx: Real,
        relaxation_length: [Real; 2],
        dt: Real,
    ) {
        let relax = |state: Real, vs: Real, sigma: Real| {
            let sigma = sigma.max(1.0e-4);
            (sigma * state - dt * vs) / (sigma + dt * vx.abs())
        };
        let kappa = relax(self.kappa, slip_velocity[0], relaxation_length[0]);
        let tan_alpha = relax(self.tan_alpha, -slip_velocity[1], relaxation_length[1]);
        let scale = (2.0 / kappa.abs()).min(3.0 / tan_alpha.abs()).min(1.0);
        self.kappa = scale * kappa;
        self.tan_alpha = scale * tan_alpha;
    }
}

/// Kinematic state of one wheel this step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelContact {
    /// World position of the hub.
    pub hub: Vec3,
    /// World velocity of the hub.
    pub hub_velocity: Vec3,
    /// Forward rolling direction, including steer.
    pub heading: Vec3,
    /// Unit axle; positive `spin` about it rolls the wheel forward.
    pub axle: Vec3,
    /// Spin rate about `axle` (rad/s).
    pub spin: Real,
    /// Free radius (m).
    pub radius: Real,
    /// Radial penalty stiffness (N/m).
    pub normal_stiffness: Real,
    /// Radial penalty damping (N s/m).
    pub normal_damping: Real,
    /// Effective mass of the contact point in the ground plane (kg); zero disables low-speed damping.
    pub contact_mass: Real,
}

/// Ground wrench of a tyre this step, in world axes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TireOutput {
    pub in_contact: bool,
    /// Ground force on the wheel, normal load included.
    pub force: Vec3,
    /// Contact point on the tyre.
    pub contact_point: Vec3,
    /// Ground normal.
    pub normal: Vec3,
    /// Left-pointing axle the rolling moment acts about.
    pub axle: Vec3,
    /// Aligning moment about the normal (N m).
    pub aligning_moment: Real,
    /// Rolling-resistance moment about `axle` (N m).
    pub rolling_moment: Real,
    /// Normal load (N).
    pub fz: Real,
    /// Slip ratio fed to the tyre model.
    pub slip_ratio: Real,
    /// Slip angle fed to the tyre model (rad).
    pub slip_angle: Real,
    /// Inclination angle (rad).
    pub camber: Real,
    /// Contact-centre speed along the heading (m/s).
    pub speed: Real,
}

impl TireOutput {
    /// World torque on the wheel about `center` from this output.
    pub fn torque_about(&self, center: Vec3) -> Vec3 {
        (self.contact_point - center).cross(self.force)
            + self.normal * self.aligning_moment
            + self.axle * self.rolling_moment
    }
}

/// Smallest forward speed the steady-state slip is normalised by (m/s).
const STEADY_SPEED_FLOOR: Real = 0.3;

/// Ground wrench of a wheel: terrain query, normal load, slip kinematics and the
/// tyre model. With `transient` the slips relax through the contact deflection
/// and hold a parked wheel, floored so the contact spring stays stable over `dt`
/// against `contact_mass`; without it they are the steady-state kinematic slips.
pub fn wheel_ground_wrench(
    w: &WheelContact,
    terrain: &dyn Terrain,
    tire: &dyn TireModel,
    transient: Option<(&mut TireTransient, Real)>,
) -> TireOutput {
    let (distance, normal) = terrain.signed_distance_and_normal(w.hub.to_array());
    let n = Vec3::from_array(normal).normalize_or(Vec3::Y);
    let penetration = w.radius - distance;
    if penetration <= 0.0 {
        if let Some((state, _)) = transient {
            *state = TireTransient::default();
        }
        return TireOutput::default();
    }
    let ground = Vec3::from_array(terrain.surface_velocity(w.hub.x, w.hub.z));
    let velocity = w.hub_velocity - ground;
    let fz = (w.normal_stiffness * penetration - w.normal_damping * velocity.dot(n)).max(0.0);
    let long = (w.heading - n * w.heading.dot(n)).normalize_or(Vec3::X);
    let lat = n.cross(long);
    let mut axle = w.axle.normalize_or(lat);
    if axle.dot(lat) < 0.0 {
        axle = -axle;
    }
    let spin = if w.axle.dot(lat) < 0.0 {
        -w.spin
    } else {
        w.spin
    };
    let gamma = axle.dot(n).clamp(-1.0, 1.0).asin();
    let v_long = velocity.dot(long);
    let v_lat = velocity.dot(lat);
    let rolling_radius = w.radius - penetration / 3.0;
    let vsx = v_long - spin * rolling_radius;
    let friction = terrain.friction_at(w.hub.x, w.hub.z);
    let mut slip = TireSlip {
        kappa: 0.0,
        alpha: 0.0,
        gamma,
        fz,
        vx: v_long.abs(),
        friction,
        pressure: None,
    };
    let low = tire.low_speed().max(1.0e-3);
    let standstill = 0.5 * (1.0 + (PI * (v_long.abs() / low).min(1.0)).cos());
    let mut compliance = tire.compliance(&slip);
    let step = transient.as_ref().map(|(_, dt)| *dt);
    if let Some(dt) = step
        && w.contact_mass > 0.0
    {
        for i in 0..2 {
            let stable = 2.0 * compliance.slip_stiffness[i] * dt * dt / w.contact_mass;
            compliance.relaxation_length[i] = compliance.relaxation_length[i].max(stable);
        }
    }
    let (kappa, tan_alpha) = match transient {
        Some((state, dt)) => {
            let rolling = (spin * rolling_radius).abs().min(v_long.abs());
            let transport = v_long.abs() + standstill * (rolling - v_long.abs());
            state.advance([vsx, v_lat], transport, compliance.relaxation_length, dt);
            (state.kappa, state.tan_alpha)
        }
        None => {
            let speed = v_long.abs().max(STEADY_SPEED_FLOOR);
            (-vsx / speed, v_lat / speed)
        }
    };
    // Forces of the slip read in the travel direction, blended at standstill
    // toward the mean of both directions so that they are continuous at rest.
    // The rolling moment opposes the travel and fades at rest on its own.
    slip.alpha = tan_alpha.atan();
    let mut read = |direction: Real| {
        slip.kappa = direction * kappa;
        let f = tire.forces(&slip);
        TireForces {
            fx: direction * f.fx,
            fy: f.fy,
            mz: direction * f.mz,
            my: direction * f.my,
        }
    };
    let direction = if v_long < 0.0 { -1.0 } else { 1.0 };
    let travel = read(direction);
    let f = if standstill > 0.0 {
        let other = read(-direction);
        let blend = |a: Real, b: Real| a + standstill * (0.5 * (a + b) - a);
        TireForces {
            fx: blend(travel.fx, other.fx),
            fy: blend(travel.fy, other.fy),
            mz: blend(travel.mz, other.mz),
            my: travel.my,
        }
    } else {
        travel
    };
    let mut tangent = long * f.fx + lat * f.fy;
    let sinkage = terrain.sinkage(w.hub.x, w.hub.z);
    if sinkage > 0.0 {
        let fade = (0.5 * PI * (v_long / low).clamp(-1.0, 1.0)).sin();
        tangent -= long * (fz * sinkage / w.radius * fade);
    }
    if let Some(dt) = step
        && w.contact_mass > 0.0
        && v_long.abs() < low
    {
        let limit = 0.5 * w.contact_mass / dt;
        let damping = compliance
            .carcass_stiffness()
            .map(|k| standstill * (2.0 * (k * w.contact_mass).sqrt()).min(limit));
        tangent -= long * (damping[0] * vsx) + lat * (damping[1] * v_lat);
        let magnitude = tangent.length();
        if magnitude > compliance.grip && magnitude > 0.0 {
            tangent *= compliance.grip / magnitude;
        }
    }
    TireOutput {
        in_contact: true,
        force: tangent + n * fz,
        contact_point: w.hub - n * w.radius,
        normal: n,
        axle,
        aligning_moment: f.mz,
        rolling_moment: f.my,
        fz,
        slip_ratio: kappa,
        slip_angle: slip.alpha,
        camber: gamma,
        speed: v_long,
    }
}

#[cfg(test)]
mod tests;
