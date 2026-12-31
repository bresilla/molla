//! Solid axle: one body carries both wheels and is held by rods.

use super::corner::Rest;
use super::*;

/// Solid axle on rods with ball joints and a coil spring at each side.
///
/// Four rods leave the axle its two motions, up and down and in roll: usually
/// two lower and one upper trailing link, and a side rod across the car.
#[derive(Clone, Debug, PartialEq)]
pub struct SolidAxle {
    /// Rods from the body to the axle.
    pub rods: Vec<[Vec3; 2]>,
    /// Ends of the right spring on the body and on the axle; the left one is
    /// its mirror image.
    pub spring_body: Vec3,
    pub spring_axle: Vec3,
    pub coil: Coil,
    pub axle_mass: Real,
    /// Right wheel; the left one is its mirror image.
    pub wheel: WheelBody,
}

impl SolidAxle {
    /// The same with every point moved by `by`.
    pub fn moved(self, by: Vec3) -> Self {
        Self {
            rods: self.rods.iter().map(|rod| rod.map(|p| p + by)).collect(),
            spring_body: self.spring_body + by,
            spring_axle: self.spring_axle + by,
            wheel: self.wheel.moved(by),
            ..self
        }
    }

    /// Takes the coils that give each wheel `rates` while both move together.
    pub fn with_wheel_rates(mut self, rates: WheelRates) -> Result<Self> {
        self.coil = self.coil_for(rates)?;
        Ok(self)
    }

    /// Motion of the axle from rest with its middle `travel` above rest and
    /// turned by `roll` about the forward axis, from the lengths of its rods.
    pub fn placed(&self, travel: Real, roll: Real) -> Result<Transform> {
        if self.rods.len() != 4 {
            return Err(Error::Build("a solid axle needs four rods".into()));
        }
        let middle = self.wheel.centre * Vec3::new(1.0, 1.0, 0.0);
        let pose = |x: &[Real; 4]| {
            let turn = Quat::from_rotation_y(x[2])
                * Quat::from_rotation_z(x[3])
                * Quat::from_rotation_x(roll);
            let at = middle + Vec3::new(x[0], travel, x[1]);
            Transform::new(at - turn * middle, turn)
        };
        let miss = |x: &[Real; 4]| {
            let pose = pose(x);
            std::array::from_fn::<Real, 4, _>(|i| {
                let [body, axle] = self.rods[i];
                pose.transform_point(axle).distance(body) - axle.distance(body)
            })
        };
        // Newton's method on the four rod lengths.
        let step = 1e-6;
        let mut x = [0.0; 4];
        for _ in 0..40 {
            let now = miss(&x);
            if now.iter().all(|m| m.abs() < 1e-13) {
                return Ok(pose(&x));
            }
            let mut rows = [[0.0; 5]; 4];
            for k in 0..4 {
                let (mut low, mut high) = (x, x);
                low[k] -= step;
                high[k] += step;
                let (low, high) = (miss(&low), miss(&high));
                for i in 0..4 {
                    rows[i][k] = (high[i] - low[i]) / (2.0 * step);
                    rows[i][4] = -now[i];
                }
            }
            let change = solve(rows)
                .ok_or_else(|| Error::Build("the rods of the solid axle do not hold it".into()))?;
            for (v, d) in x.iter_mut().zip(change) {
                *v += d.clamp(-0.1, 0.1);
            }
        }
        if miss(&x).iter().all(|m| m.abs() < 1e-9) {
            Ok(pose(&x))
        } else {
            Err(Error::Build(
                "the suspension does not reach this travel".into(),
            ))
        }
    }

    /// Adds the axle, both wheels and springs to `chassis` in their rest
    /// position and gives its right and its left wheel.
    pub fn insert(&self, world: &mut RigidWorld, chassis: BodyHandle) -> Result<[Corner; 2]> {
        self.coil.validate()?;
        self.at(0.0)?;
        let base = Base::new(world, chassis)?;
        let ends = [self.wheel.centre, flip(self.wheel.centre)];
        let axle = Link::insert(world, base, &[Rod::new(ends[0], ends[1], self.axle_mass)])?;
        let mut rods = Vec::new();
        for &ends in &self.rods {
            rods.push(add_rod(&mut world.scene, [&base.link(), &axle], ends)?);
        }
        let mut corner = |right: bool| -> Result<Corner> {
            let place = |v: Vec3| if right { v } else { flip(v) };
            let wheel = if right {
                self.wheel
            } else {
                self.wheel.mirrored()
            };
            let (body, spin, tread) = add_wheel(world, base, &axle, &wheel)?;
            let ends = [self.spring_body, self.spring_axle].map(place);
            let spring = add_spring(world, base, &axle, ends, self.coil)?;
            Ok(Corner {
                chassis,
                arms: Vec::new(),
                parts: if right {
                    vec![axle.body, body]
                } else {
                    vec![body]
                },
                carrier: axle.body,
                upright: axle.body,
                wheel: body,
                steer: None,
                spin,
                spring,
                tread,
                rest: Rest {
                    wheel,
                    arms: Vec::new(),
                    kingpin: [Vec3::ZERO, axle.local(wheel.centre)],
                    closures: Vec::new(),
                    rods: if right { rods.clone() } else { Vec::new() },
                },
            })
        };
        Ok([corner(true)?, corner(false)?])
    }
}

/// Solution of four linear equations by elimination with row exchange.
fn solve(mut rows: [[Real; 5]; 4]) -> Option<[Real; 4]> {
    for k in 0..4 {
        let pivot = (k..4).max_by(|&a, &b| rows[a][k].abs().total_cmp(&rows[b][k].abs()))?;
        rows.swap(k, pivot);
        if rows[k][k].abs() < 1e-9 {
            return None;
        }
        for i in 0..4 {
            if i != k {
                let factor = rows[i][k] / rows[k][k];
                let from = rows[k];
                for (v, w) in rows[i].iter_mut().zip(from) {
                    *v -= factor * w;
                }
            }
        }
    }
    Some(std::array::from_fn(|k| rows[k][4] / rows[k][k]))
}

/// Both wheels moving together.
impl Linkage for SolidAxle {
    fn wheel(&self) -> &WheelBody {
        &self.wheel
    }

    fn at(&self, travel: Real) -> Result<Stance> {
        let axle = self.placed(travel, 0.0)?;
        let foot = axle.transform_point(self.spring_axle);
        Ok(Stance::new(
            axle,
            &self.wheel,
            foot.distance(self.spring_body),
        ))
    }
}
