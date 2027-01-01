//! Motion of a wheel from the geometry of its linkage alone.

use super::*;

/// Travel steps of the first and second numerical derivatives (m).
const STEP: Real = 1e-5;
const WIDE_STEP: Real = 1e-3;

/// Stiffness and damping of a travel stop over those of its spring and damper.
pub(super) const STOP_RATE: Real = 20.0;
pub(super) const STOP_DAMPING: Real = 4.0;

/// A linkage at one wheel travel, in the chassis frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stance {
    /// Motion of the upright from rest; turns its rest points into its points
    /// at this travel.
    pub upright: Transform,
    pub centre: Vec3,
    /// Wheel axle, pointing away from the car.
    pub axle: Vec3,
    pub spring_length: Real,
}

impl Stance {
    pub(super) fn new(upright: Transform, wheel: &WheelBody, spring_length: Real) -> Self {
        Self {
            upright,
            centre: upright.transform_point(wheel.centre),
            axle: upright.rotation * (wheel.rotation() * Vec3::Z * wheel.side()),
            spring_length,
        }
    }

    /// Lean of the wheel (rad), positive with the top outward.
    pub fn camber(&self) -> Real {
        camber(self.axle)
    }

    /// Turn of the wheel (rad), positive with the front inward.
    pub fn toe(&self) -> Real {
        toe(self.axle, self.centre.z)
    }

    /// Lowest point of a wheel of `radius`.
    pub fn patch(&self, radius: Real) -> Vec3 {
        let down = self.axle * self.axle.y - Vec3::Y;
        self.centre + down.normalize_or_zero() * radius
    }
}

pub(super) fn camber(axle: Vec3) -> Real {
    (-axle.y).clamp(-1.0, 1.0).asin()
}

pub(super) fn toe(axle: Vec3, side: Real) -> Real {
    axle.x.atan2(axle.z * side.signum())
}

/// Linkage of one independently sprung wheel.
pub trait Linkage {
    fn wheel(&self) -> &WheelBody;

    /// Where the linkage stands with the wheel centre `travel` above rest.
    fn at(&self, travel: Real) -> Result<Stance>;

    /// Shortening of the spring per wheel travel.
    fn motion_ratio(&self, travel: Real) -> Result<Real> {
        let low = self.at(travel - STEP)?.spring_length;
        let high = self.at(travel + STEP)?.spring_length;
        Ok((low - high) / (2.0 * STEP))
    }

    /// Change of the motion ratio per travel (1/m).
    fn ratio_slope(&self, travel: Real) -> Result<Real> {
        let low = self.at(travel - WIDE_STEP)?.spring_length;
        let middle = self.at(travel)?.spring_length;
        let high = self.at(travel + WIDE_STEP)?.spring_length;
        Ok((2.0 * middle - low - high) / (WIDE_STEP * WIDE_STEP))
    }

    /// Vertical stiffness at the wheel from `coil`: its rate through the motion
    /// ratio squared and its force through the change of that ratio.
    fn wheel_rate(&self, coil: &Coil, travel: Real) -> Result<Real> {
        let ratio = self.motion_ratio(travel)?;
        let [force, ..] = coil.forces(self.at(travel)?.spring_length, 0.0);
        Ok(coil.rate * ratio * ratio + force * self.ratio_slope(travel)?)
    }

    /// Height of the roll centre above the ground: where the line from the
    /// contact patch to the instant centre of the wheel meets the middle plane.
    fn roll_centre(&self, travel: Real) -> Result<Real> {
        let now = self.at(travel)?;
        let patch = now.patch(self.wheel().radius);
        let point = now.upright.inverse_transform_point(patch);
        let low = self.at(travel - STEP)?.upright.transform_point(point);
        let high = self.at(travel + STEP)?.upright.transform_point(point);
        let moved = high - low;
        Ok(patch.z * moved.z / moved.y)
    }

    /// Coil that gives the wheel `rates` at rest.
    fn coil_for(&self, rates: WheelRates) -> Result<Coil> {
        let ratio = self.motion_ratio(0.0)?;
        let force = rates.load / ratio;
        let rate = (rates.rate - force * self.ratio_slope(0.0)?) / (ratio * ratio);
        if !(rate > 0.0 && ratio > 0.0) {
            return Err(Error::Build(
                "the spring cannot give this rate at the wheel".into(),
            ));
        }
        let damping = rates.damping / (ratio * ratio);
        let [down, up] = rates.travel;
        let coil = Coil {
            rate,
            free_length: self.at(0.0)?.spring_length + force / rate,
            bump: damping,
            rebound: damping,
            lengths: [self.at(up)?.spring_length, self.at(-down)?.spring_length],
            stop_rate: STOP_RATE * rate,
            stop_damping: STOP_DAMPING * damping,
        };
        coil.validate()?;
        Ok(coil)
    }
}

/// Stance of a linkage turned by the angle that puts the wheel centre at `height`.
pub(super) fn solve_height(
    height: Real,
    stance: impl Fn(Real) -> Result<Stance>,
) -> Result<Stance> {
    let step = 1e-6;
    let mut angle = 0.0;
    for _ in 0..40 {
        let now = stance(angle)?;
        let miss = now.centre.y - height;
        if miss.abs() < 1e-13 {
            return Ok(now);
        }
        let rise = stance(angle + step)?.centre.y - stance(angle - step)?.centre.y;
        angle -= (miss * 2.0 * step / rise).clamp(-0.2, 0.2);
    }
    let now = stance(angle)?;
    if (now.centre.y - height).abs() < 1e-9 {
        Ok(now)
    } else {
        Err(out_of_reach())
    }
}

fn out_of_reach() -> Error {
    Error::Build("the suspension does not reach this travel".into())
}

/// Angle by which `arm` turns to bring its joint `distance` from `target`,
/// on the branch nearest to rest.
pub(super) fn reach(arm: &Arm, target: Vec3, distance: Real) -> Result<Real> {
    let axis = arm.axis.normalize();
    let centre = arm.pivot + axis * (arm.joint - arm.pivot).dot(axis);
    let spoke = arm.joint - centre;
    let radius = spoke.length();
    let along = spoke / radius;
    let w = target - centre;
    let (a, b) = (w.dot(along), w.dot(axis.cross(along)));
    let c = (radius * radius + w.length_squared() - distance * distance) / (2.0 * radius);
    let cosine = c / a.hypot(b);
    if cosine.is_nan() || cosine.abs() > 1.0 {
        return Err(out_of_reach());
    }
    let wrap = |angle: Real| angle.sin().atan2(angle.cos());
    let [p, q] = [1.0, -1.0].map(|s| wrap(b.atan2(a) + s * cosine.acos()));
    Ok(if p.abs() < q.abs() { p } else { q })
}

/// Point at the given distances from three centres, on the side of their
/// plane named by the sign of `side`.
pub(super) fn trilaterate(centres: [Vec3; 3], distances: [Real; 3], side: Real) -> Result<Vec3> {
    let [p, q, r] = centres;
    let ex = (q - p).normalize();
    let i = ex.dot(r - p);
    let ey = (r - p - ex * i).normalize();
    let j = ey.dot(r - p);
    let d = p.distance(q);
    let [a, b, c] = distances.map(|v| v * v);
    let x = (a - b + d * d) / (2.0 * d);
    let y = (a - c + i * i + j * j) / (2.0 * j) - x * i / j;
    let square = a - x * x - y * y;
    if square.is_nan() || square < 0.0 {
        return Err(out_of_reach());
    }
    Ok(p + ex * x + ey * y + ex.cross(ey) * (square.sqrt() * side.signum()))
}

/// Side of the plane through three centres on which `point` lies.
pub(super) fn plane_side(centres: [Vec3; 3], point: Vec3) -> Real {
    let [p, q, r] = centres;
    (q - p).cross(r - p).dot(point - p)
}

/// Rigid motion that takes the first three points to the second three.
pub(super) fn motion(from: [Vec3; 3], to: [Vec3; 3]) -> Transform {
    let frame = |[p, q, r]: [Vec3; 3]| {
        let x = (q - p).normalize();
        let z = x.cross(r - p).normalize();
        Mat3::from_cols(x, z.cross(x), z)
    };
    let rotation = Quat::from_mat3(&(frame(to) * frame(from).transpose())).normalize();
    Transform::new(to[0] - rotation * from[0], rotation)
}
