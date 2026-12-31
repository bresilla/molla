//! Coil springs with dampers and travel stops between two points on two bodies.

use std::collections::BTreeMap;

use molla_core::{Error, Pack, Result, Unpack};
use molla_math::{Real, SpatialVector, Vec3};
use molla_sim::runtime::{BodyHandle, BodyKind, RigidScene};

use crate::articulated_response::ArticulatedResponse;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpringId(pub u64);

/// A coil spring with its damper and the stops at both ends of its travel.
///
/// Damping is limited to `1 / (h * w)` in a substep `h`, where `w` is the speed
/// a unit impulse gives the ends in the joint tree, so any damper is stable. The
/// spring and the stops need `h * sqrt(rate * w) < 2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coil {
    /// Spring rate along its axis (N/m).
    pub rate: Real,
    /// Length without load (m).
    pub free_length: Real,
    /// Damping while closing (N·s/m).
    pub bump: Real,
    /// Damping while opening (N·s/m).
    pub rebound: Real,
    /// Shortest and longest length before a stop touches (m).
    pub lengths: [Real; 2],
    /// Stiffness (N/m) and damping (N·s/m) of both stops.
    pub stop_rate: Real,
    pub stop_damping: Real,
}

impl Coil {
    pub fn validate(&self) -> Result<()> {
        let amounts = [
            self.rate,
            self.free_length,
            self.bump,
            self.rebound,
            self.stop_rate,
            self.stop_damping,
        ];
        if amounts.iter().any(|v| !v.is_finite() || *v < 0.0)
            || self.lengths.iter().any(|v| v.is_nan() || *v < 0.0)
            || self.lengths[0] > self.lengths[1]
        {
            return Err(Error::Build(
                "coil values must be nonnegative and its lengths ordered".into(),
            ));
        }
        Ok(())
    }

    /// Spring, damper and stop force at `length` opening at `speed`; positive
    /// pushes the ends apart. The coil goes slack past its free length and a
    /// stop only pushes back.
    pub fn forces(&self, length: Real, speed: Real) -> [Real; 3] {
        self.limited(length, speed, Real::INFINITY)
    }

    /// [`Self::forces`] with the damper and stop damping scaled down together
    /// to at most `limit`.
    fn limited(&self, length: Real, speed: Real, limit: Real) -> [Real; 3] {
        let spring = self.rate * (self.free_length - length).max(0.0);
        let damping = if speed < 0.0 { self.bump } else { self.rebound };
        let elastic = self.stop_force(length);
        let stopped = if elastic != 0.0 {
            self.stop_damping
        } else {
            0.0
        };
        let share = (limit / (damping + stopped)).min(1.0);
        let stop = elastic - share * stopped * speed;
        let stop = if elastic > 0.0 {
            stop.max(0.0)
        } else {
            stop.min(0.0)
        };
        [spring, -share * damping * speed, stop]
    }

    /// Largest damping at `length`, with that of a stop that touches.
    fn damping(&self, length: Real) -> Real {
        let stop = if self.stop_force(length) != 0.0 {
            self.stop_damping
        } else {
            0.0
        };
        self.bump.max(self.rebound) + stop
    }

    /// Force of the stops without their damping.
    fn stop_force(&self, length: Real) -> Real {
        let [low, high] = self.lengths;
        self.stop_rate * ((low - length).max(0.0) - (length - high).max(0.0))
    }

    /// Energy in the spring and in the stops at `length` (J).
    pub fn energies(&self, length: Real) -> [Real; 2] {
        let [low, high] = self.lengths;
        let past = (low - length).max(length - high).max(0.0);
        let pressed = (self.free_length - length).max(0.0);
        [
            0.5 * self.rate * pressed * pressed,
            0.5 * self.stop_rate * past * past,
        ]
    }
}

/// A bump rubber on the damper rod. It takes up the last part of the travel with
/// `F = k s / (1 - s / m)`, where `s` is its squeeze over its free height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BumpRubber {
    /// Free height (m).
    pub height: Real,
    /// Force per relative squeeze while soft (N), `k` above.
    pub soft: Real,
    /// Relative squeeze the force grows toward without end, `m` above.
    pub limit: Real,
    /// Relative squeeze at which it counts as fully squeezed. The coil's shortest
    /// length lies there; past it the force goes on along its tangent.
    pub full: Real,
}

impl BumpRubber {
    /// Rubber through two measured points of relative squeeze and force (N), the
    /// second one fully squeezed.
    pub fn through(height: Real, [a, b]: [[Real; 2]; 2]) -> Result<Self> {
        // F (1 - s / m) = k s at both points.
        let (p, q) = (a[1] / a[0], b[1] / b[0]);
        let limit = (b[1] - a[1]) / (q - p);
        let rubber = Self {
            height,
            soft: p * (1.0 - a[0] / limit),
            limit,
            full: b[0],
        };
        rubber.validate()?;
        Ok(rubber)
    }

    pub fn validate(&self) -> Result<()> {
        let ordered = 0.0 < self.full && self.full < self.limit && self.limit <= 1.0;
        let sized = self.height > 0.0 && self.height.is_finite();
        if ordered && sized && self.soft > 0.0 && self.soft.is_finite() {
            return Ok(());
        }
        Err(Error::Build(
            "a bump rubber needs a height, a force and 0 < full < limit <= 1".into(),
        ))
    }

    /// Travel from the first touch until it is fully squeezed (m).
    pub fn travel(&self) -> Real {
        self.full * self.height
    }

    /// Force (N) at `squeeze` (m).
    pub fn force(&self, squeeze: Real) -> Real {
        let s = (squeeze / self.height).max(0.0);
        let t = s.min(self.full);
        let open = 1.0 - t / self.limit;
        self.soft * (t / open + (s - t) / (open * open))
    }

    /// Energy (J) taken up at `squeeze` (m).
    pub fn energy(&self, squeeze: Real) -> Real {
        let s = (squeeze / self.height).max(0.0);
        let t = s.min(self.full);
        let m = self.limit;
        let open = 1.0 - t / m;
        let over = s - t;
        let curve = -m * t - m * m * open.ln();
        self.height * self.soft * (curve + over * t / open + 0.5 * over * over / (open * open))
    }
}

/// A coil between `points[0]` on `bodies[0]` and `points[1]` on `bodies[1]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringSpec {
    /// `None` fixes that end to the world.
    pub bodies: [Option<BodyHandle>; 2],
    /// Ends in their body frames (world for `None`).
    pub points: [Vec3; 2],
    pub coil: Coil,
}

/// Forces averaged over the last step, positive pushing the ends apart, and
/// energies summed since the spring was made.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpringReading {
    /// Length and opening speed at the start of the last substep.
    pub length: Real,
    pub speed: Real,
    pub spring_force: Real,
    pub damper_force: Real,
    pub stop_force: Real,
    pub rubber_force: Real,
    /// Energy lost in the damper and in the stops (J).
    pub damper_loss: Real,
    pub stop_loss: Real,
    /// Part of the last step in which the step size limited the damping, 0 to 1.
    pub limited: Real,
    /// Longest substep (s) at which the damper and a touching stop keep their full damping.
    pub full_damping_substep: Real,
}

impl SpringReading {
    pub fn force(&self) -> Real {
        self.spring_force + self.damper_force + self.stop_force + self.rubber_force
    }
}

#[derive(Clone)]
struct Spring {
    spec: SpringSpec,
    rubber: Option<BumpRubber>,
    reading: SpringReading,
}

impl Spring {
    /// Squeeze of the rubber (m) at `length`; negative while it is free.
    fn squeeze(&self, length: Real) -> Option<(BumpRubber, Real)> {
        let rubber = self.rubber?;
        let touch = self.spec.coil.lengths[0] + rubber.travel();
        Some((rubber, touch - length))
    }
}

/// The numbers that describe a rubber, all zero for none.
fn numbers(rubber: &Option<BumpRubber>) -> [Real; 4] {
    rubber.map_or([0.0; 4], |b| [b.height, b.soft, b.limit, b.full])
}

/// One end of a spring in a substep.
#[derive(Clone, Copy, Default)]
struct End {
    at: Vec3,
    velocity: Vec3,
    /// From the centre of mass of its body.
    lever: Vec3,
    /// Index of its body, if that can move.
    body: Option<usize>,
}

/// Springs of a rigid world.
#[derive(Clone, Default)]
pub struct Springs {
    next: u64,
    springs: BTreeMap<SpringId, Spring>,
}

impl Springs {
    pub(super) fn is_empty(&self) -> bool {
        self.springs.is_empty()
    }

    /// Whether a spring needs its force this step.
    pub(super) fn active(&self) -> bool {
        !self.springs.is_empty()
    }

    pub fn insert(&mut self, scene: &RigidScene, spec: SpringSpec) -> Result<SpringId> {
        spec.coil.validate()?;
        let mut bodies = spec.bodies.iter().flatten();
        if bodies.any(|&b| scene.body(b).is_none()) {
            return Err(Error::Build("spring body is missing".into()));
        }
        if spec.bodies[0] == spec.bodies[1] || spec.points.iter().any(|p| !p.is_finite()) {
            return Err(Error::Build(
                "a spring needs two bodies and finite ends".into(),
            ));
        }
        self.next += 1;
        let id = SpringId(self.next);
        let reading = SpringReading::default();
        let rubber = None;
        self.springs.insert(
            id,
            Spring {
                spec,
                rubber,
                reading,
            },
        );
        Ok(id)
    }

    pub fn remove(&mut self, id: SpringId) -> bool {
        self.springs.remove(&id).is_some()
    }

    pub fn spec(&self, id: SpringId) -> Option<&SpringSpec> {
        self.springs.get(&id).map(|s| &s.spec)
    }

    /// Replaces the coil and keeps the energies counted so far.
    pub fn set_coil(&mut self, id: SpringId, coil: Coil) -> Result<()> {
        coil.validate()?;
        let spring = self
            .springs
            .get_mut(&id)
            .ok_or_else(|| Error::Build("no such spring".into()))?;
        spring.spec.coil = coil;
        Ok(())
    }

    /// Puts a bump rubber on the rod or takes it off. It is fully squeezed at the
    /// coil's shortest length.
    pub fn set_rubber(&mut self, id: SpringId, rubber: Option<BumpRubber>) -> Result<()> {
        if let Some(rubber) = &rubber {
            rubber.validate()?;
        }
        let spring = self
            .springs
            .get_mut(&id)
            .ok_or_else(|| Error::Build("no such spring".into()))?;
        spring.rubber = rubber;
        Ok(())
    }

    /// The rubber of a spring and its squeeze (m) at `length`, negative while it is free.
    pub fn rubber(&self, id: SpringId, length: Real) -> Option<(BumpRubber, Real)> {
        self.springs.get(&id)?.squeeze(length)
    }

    pub fn reading(&self, id: SpringId) -> Option<SpringReading> {
        self.springs.get(&id).map(|s| s.reading)
    }

    /// World positions of both ends.
    pub fn ends(&self, scene: &RigidScene, id: SpringId) -> Result<[Vec3; 2]> {
        let spec = self
            .spec(id)
            .ok_or_else(|| Error::Build("no such spring".into()))?;
        let mut ends = spec.points;
        for (end, body) in ends.iter_mut().zip(spec.bodies) {
            if let Some(body) = body {
                *end = scene.body_pose(body)?.transform_point(*end);
            }
        }
        Ok(ends)
    }

    pub(crate) fn save(&self, pack: &mut Pack) {
        for Spring {
            rubber, reading: r, ..
        } in self.springs.values()
        {
            pack.reals(&numbers(rubber));
            pack.reals(&[r.length, r.speed, r.spring_force, r.damper_force]);
            pack.reals(&[r.stop_force, r.damper_loss, r.stop_loss]);
            pack.reals(&[r.limited, r.full_damping_substep, r.rubber_force]);
        }
    }

    pub(crate) fn restore(&mut self, unpack: &mut Unpack<'_>) -> Result<()> {
        for spring in self.springs.values_mut() {
            if unpack.reals()? != numbers(&spring.rubber) {
                return Err(Error::Build(
                    "saved state: a spring has another bump rubber".into(),
                ));
            }
            let [length, speed, spring_force, damper_force] = unpack.reals()?;
            let [stop_force, damper_loss, stop_loss] = unpack.reals()?;
            let [limited, full_damping_substep, rubber_force] = unpack.reals()?;
            spring.reading = SpringReading {
                length,
                speed,
                spring_force,
                damper_force,
                stop_force,
                rubber_force,
                damper_loss,
                stop_loss,
                limited,
                full_damping_substep,
            };
        }
        Ok(())
    }

    pub(super) fn before_step(&mut self) {
        for spring in self.springs.values_mut() {
            spring.reading = SpringReading {
                damper_loss: spring.reading.damper_loss,
                stop_loss: spring.reading.stop_loss,
                full_damping_substep: Real::INFINITY,
                ..SpringReading::default()
            };
        }
    }

    pub(super) fn apply(
        &mut self,
        scene: &RigidScene,
        response: &mut ArticulatedResponse<'_>,
        wrenches: &mut [SpatialVector],
        sub_dt: Real,
        weight: Real,
    ) -> Result<()> {
        for entry in self.springs.values_mut() {
            let spec = &entry.spec;
            let Some(ends) = ends(scene, response, spec)? else {
                continue;
            };
            let span = ends[1].at - ends[0].at;
            let length = span.length();
            if length <= 0.0 {
                continue;
            }
            let axis = span / length;
            let speed = (ends[1].velocity - ends[0].velocity).dot(axis);
            // Wrench of a unit force on each end.
            let mut unit = Vec::with_capacity(2);
            for (end, push) in ends.iter().zip([-axis, axis]) {
                if let Some(body) = end.body {
                    unit.push((body, SpatialVector::new(push, end.lever.cross(push))));
                }
            }
            let give = response.joint_quadratic(&unit)?;
            let limit = if give > 0.0 {
                1.0 / (sub_dt * give)
            } else {
                Real::INFINITY
            };
            let damping = spec.coil.damping(length);
            let [spring, damper, stop] = spec.coil.limited(length, speed, limit);
            let rubber = entry
                .squeeze(length)
                .map_or(0.0, |(rubber, squeeze)| rubber.force(squeeze));
            let force = spring + damper + stop + rubber;
            let reading = &mut entry.reading;
            if damping > limit {
                reading.limited += weight;
            }
            reading.full_damping_substep =
                reading.full_damping_substep.min(limit * sub_dt / damping);
            for (body, wrench) in unit {
                wrenches[body].linear += wrench.linear * force;
                wrenches[body].angular += wrench.angular * force;
            }
            reading.length = length;
            reading.speed = speed;
            reading.spring_force += spring * weight;
            reading.damper_force += damper * weight;
            reading.stop_force += stop * weight;
            reading.rubber_force += rubber * weight;
            reading.damper_loss -= damper * speed * sub_dt;
            reading.stop_loss -= (stop - spec.coil.stop_force(length)) * speed * sub_dt;
        }
        Ok(())
    }
}

/// Both ends of a spring, or `None` while one of its bodies is missing or disabled.
fn ends(
    scene: &RigidScene,
    response: &ArticulatedResponse<'_>,
    spec: &SpringSpec,
) -> Result<Option<[End; 2]>> {
    let state = response.state();
    let poses = state.body_q.host()?;
    let velocities = state.body_qd.host()?;
    let centers = scene.model().body_com.host()?;
    let mut ends = [End::default(); 2];
    for ((end, body), &point) in ends.iter_mut().zip(spec.bodies).zip(&spec.points) {
        let Some(body) = body else {
            end.at = point;
            continue;
        };
        let (Some(index), Some(desc)) = (scene.body_index(body), scene.body(body)) else {
            return Ok(None);
        };
        if !desc.enabled {
            return Ok(None);
        }
        let i = index.index();
        end.at = poses[i].transform_point(point);
        end.lever = end.at - poses[i].transform_point(centers[i]);
        end.velocity = velocities[i].linear + velocities[i].angular.cross(end.lever);
        end.body = (desc.kind == BodyKind::Dynamic).then_some(i);
    }
    Ok(Some(ends))
}
