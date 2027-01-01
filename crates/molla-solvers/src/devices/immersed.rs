//! Wings and hulls of bodies that move through air and water.
//!
//! A wing is a row of strips and a hull is an ellipsoid. Each part feels the medium of its wet
//! share: air above the water of [`Aero`], water below it. The load is taken from the motion at
//! every substep. The added mass and a bound on the damping go into the mass matrix, so a wing
//! lighter than the water it moves stays stable. While a part sinks in, its growing added mass
//! takes momentum from the body; while it comes out, the water keeps its energy.
//!
//! Water turns a light plate broadside at a rate of about 5.6 times its speed over its chord.
//! Substeps longer than about a fortieth of the time in which it travels one chord gain energy.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use molla_core::{Error, Result};
use molla_math::{Mat3, Real, SpatialMatrix6, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyHandle, BodyKind, RigidScene};
use molla_sim::{FluidMedium, MediumInertia, ShapeFluid, State};

use super::aero::Aero;
use super::wing_law::{StripMotion, WingFlow, WingLaw, plate_added_mass};
use crate::passive::ellipsoid_fluid;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StripId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HullId(pub u64);

/// One strip of a wing on `body`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripSpec {
    pub body: BodyHandle,
    /// Strip frame in the body frame: origin at mid chord, X toward the leading edge, Y along
    /// the normal, Z along the span.
    pub frame: Transform,
    /// Chord, span and mean thickness (m).
    pub chord: Real,
    pub span: Real,
    pub thickness: Real,
    pub law: WingLaw,
}

/// An ellipsoid of a hull on `body`, with buoyancy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HullSpec {
    pub body: BodyHandle,
    /// Ellipsoid frame in the body frame.
    pub pose: Transform,
    pub shape: ShapeFluid,
    /// Drag coefficient along each axis on the area the ellipsoid shows there, on top of the
    /// coefficients of `shape`.
    pub drag: Vec3,
}

/// Load on a strip or hull over the last step, world axes, about its centre.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImmersedReading {
    /// Force with buoyancy and entry load, without added mass (N), averaged over the step.
    pub force: Vec3,
    pub torque: Vec3,
    /// Work of the medium on the part over the step, with buoyancy, without added mass (J). It
    /// takes the speed at the start of each substep, so an entry load counts too high.
    pub work: Real,
    /// Share of the part below the water at the end of the step, from its velocity at the start.
    pub wet: Real,
    /// Angle of attack of a strip (rad).
    pub angle: Real,
    /// Energy that a strip has in its wake at the end of the step (J).
    pub wake: Real,
}

#[derive(Clone, Copy)]
struct Part<S> {
    spec: S,
    reading: ImmersedReading,
    wet: Option<Real>,
    /// Growth of the added inertia in the frame of the part. The first substep takes its
    /// momentum from the body, as the mass matrix holds the grown inertia from there on.
    growth: SpatialMatrix6,
    /// Wake and separation of a strip, and the density they were last in.
    flow: WingFlow,
    density: Option<Real>,
}

impl<S> Part<S> {
    fn new(spec: S) -> Self {
        Self {
            spec,
            reading: ImmersedReading::default(),
            wet: None,
            growth: SpatialMatrix6::ZERO,
            flow: WingFlow::default(),
            density: None,
        }
    }
}

/// Wings and hulls of a rigid world.
#[derive(Clone, Default)]
pub struct Immersed {
    next: u64,
    strips: BTreeMap<StripId, Part<StripSpec>>,
    hulls: BTreeMap<HullId, Part<HullSpec>>,
    written: bool,
}

/// Where a part is and how it moves, about the centre of mass of its body.
struct Motion {
    index: usize,
    place: Transform,
    arm: Vec3,
    velocity: Vec3,
    spin: Vec3,
}

impl Motion {
    /// Where the part is after `dt` at its present velocity.
    fn after(&self, dt: Real) -> Transform {
        Transform::new(
            self.place.position + self.velocity * dt,
            self.place.rotation,
        )
    }
}

fn motion(
    scene: &RigidScene,
    state: &State,
    body: BodyHandle,
    frame: &Transform,
) -> Result<Option<Motion>> {
    let (Some(id), Some(desc)) = (scene.body_index(body), scene.body(body)) else {
        return Ok(None);
    };
    if !desc.enabled || desc.kind != BodyKind::Dynamic {
        return Ok(None);
    }
    let index = id.index();
    let pose = state.body_q.host()?[index];
    let twist = state.body_qd.host()?[index];
    let place = pose.compose(frame);
    let arm = place.position - pose.transform_point(scene.model().body_com.host()?[index]);
    Ok(Some(Motion {
        index,
        place,
        arm,
        velocity: twist.linear + twist.angular.cross(arm),
        spin: twist.angular,
    }))
}

/// Share of a strip below `level`, linear over the height the strip spans.
fn strip_wet(spec: &StripSpec, place: &Transform, level: Real) -> Real {
    let half = 0.5
        * (spec.chord * (place.rotation * Vec3::X).y.abs()
            + spec.span * (place.rotation * Vec3::Z).y.abs()
            + spec.thickness)
            .max(0.05 * spec.chord);
    (0.5 * (1.0 + (level - place.position.y) / half)).clamp(0.0, 1.0)
}

/// Share of an ellipsoid below `level` and the offset of the centre of that share.
fn hull_wet(axes: Vec3, place: &Transform, level: Real) -> (Real, Vec3) {
    let up = place.rotation.conjugate() * Vec3::Y;
    let half = (axes * up).length();
    let s = ((level - place.position.y) / half).clamp(-1.0, 1.0);
    let share = (2.0 + 3.0 * s - s.powi(3)) / 4.0;
    let depth = 0.75 * (1.0 - s).powi(2) / (2.0 - s);
    (share, place.rotation * (axes * axes * up) * (-depth / half))
}

/// Bounds on the damping of a hull: drag and lift on each axis, and turning.
fn hull_damping(spec: &HullSpec, density: Real, speed: Real, spin: Real) -> SpatialMatrix6 {
    let (a, c) = (spec.shape.semi_axes, &spec.shape.coefficients);
    let faces = Vec3::new(a.y * a.z, a.z * a.x, a.x * a.y) * PI;
    let linear = faces * (spec.drag * 0.5 + Vec3::splat(c.blunt_drag + c.slender_drag))
        + Vec3::splat(faces.max_element() * c.kutta_lift);
    let arms = Vec3::new(a.y.max(a.z), a.z.max(a.x), a.x.max(a.y));
    let angular = arms.powf(5.0) * (c.angular_drag + c.blunt_drag);
    SpatialMatrix6::diagonal(linear * density * speed, angular * density * spin)
}

impl Immersed {
    pub fn insert_strip(&mut self, scene: &RigidScene, spec: StripSpec) -> Result<StripId> {
        if scene.body(spec.body).is_none() {
            return Err(Error::Build("wing strip body is missing".into()));
        }
        let sizes = [spec.chord, spec.span, spec.thickness];
        if sizes.iter().any(|v| !v.is_finite() || *v <= 0.0) || !spec.law.is_valid() {
            return Err(Error::Build(
                "a wing strip needs positive sizes and nonnegative coefficients".into(),
            ));
        }
        self.next += 1;
        let id = StripId(self.next);
        self.strips.insert(id, Part::new(spec));
        Ok(id)
    }

    pub fn insert_hull(&mut self, scene: &RigidScene, spec: HullSpec) -> Result<HullId> {
        if scene.body(spec.body).is_none() {
            return Err(Error::Build("hull body is missing".into()));
        }
        if !spec.drag.is_finite() || spec.drag.min_element() < 0.0 {
            return Err(Error::Build("hull drag must not be negative".into()));
        }
        self.next += 1;
        let id = HullId(self.next);
        self.hulls.insert(id, Part::new(spec));
        Ok(id)
    }

    pub fn remove_strip(&mut self, id: StripId) -> bool {
        self.strips.remove(&id).is_some()
    }

    pub fn remove_hull(&mut self, id: HullId) -> bool {
        self.hulls.remove(&id).is_some()
    }

    pub fn strip(&self, id: StripId) -> Option<(&StripSpec, ImmersedReading)> {
        self.strips.get(&id).map(|p| (&p.spec, p.reading))
    }

    pub fn hull(&self, id: HullId) -> Option<(&HullSpec, ImmersedReading)> {
        self.hulls.get(&id).map(|p| (&p.spec, p.reading))
    }

    pub fn active(&self) -> bool {
        !self.strips.is_empty() || !self.hulls.is_empty()
    }

    /// Writes the added mass and damping of the coming step into the scene.
    pub(crate) fn before_step(
        &mut self,
        scene: &mut RigidScene,
        aero: &Aero,
        dt: Real,
    ) -> Result<()> {
        if !self.active() {
            if std::mem::take(&mut self.written) {
                scene.set_body_medium(Vec::new())?;
            }
            return Ok(());
        }
        let mut medium = vec![MediumInertia::ZERO; scene.model().body_count];
        let state = scene.state();
        let level = aero.water().map_or(Real::NEG_INFINITY, |w| w.level);
        let mut add =
            |body: BodyHandle, frame: &Transform, parts: [SpatialMatrix6; 2]| -> Result<()> {
                if let Some(i) = scene.body_index(body) {
                    let center = scene.model().body_com.host()?[i.index()];
                    let seen = SpatialMatrix6::twist_at(
                        Mat3::from_quat(frame.rotation),
                        frame.position - center,
                    );
                    let total = &mut medium[i.index()];
                    total.inertia = total.inertia.add(&parts[0].congruent(&seen));
                    total.damping = total.damping.add(&parts[1].congruent(&seen));
                }
                Ok(())
            };
        for part in self.strips.values_mut() {
            let spec = &part.spec;
            part.reading = ImmersedReading::default();
            let Some(m) = motion(scene, state, spec.body, &spec.frame)? else {
                continue;
            };
            let wet = strip_wet(spec, &m.after(dt), level);
            let [density, viscosity] = aero.medium(wet);
            let [mass, turning] = plate_added_mass(spec.chord, spec.span);
            let plate = SpatialMatrix6::diagonal(Vec3::Y * mass, Vec3::Z * turning);
            let to = m.place.rotation.conjugate();
            let air = aero.wind_at(spec.body, m.place.position) * (1.0 - wet);
            let moving = StripMotion {
                velocity: to * (m.velocity - air),
                spin: to * m.spin,
                dt: 0.0,
                carried: density,
            };
            let size = [spec.chord, spec.span];
            let load = (spec.law).load(size, moving, [density, viscosity], &mut part.flow);
            let [along, normal, swirl] = load.damping;
            let bound =
                SpatialMatrix6::diagonal(Vec3::new(along, normal, 0.0), Vec3::Z * swirl).congruent(
                    &SpatialMatrix6::twist_at(Mat3::IDENTITY, Vec3::X * load.centre),
                );
            add(spec.body, &spec.frame, [plate.scale(density), bound])?;
            let before = aero.medium(part.wet.unwrap_or(wet))[0];
            part.growth = plate.scale((density - before).max(0.0));
            part.wet = Some(wet);
            part.reading.wet = wet;
            part.reading.angle = load.angle;
        }
        for part in self.hulls.values_mut() {
            let spec = &part.spec;
            part.reading = ImmersedReading::default();
            let Some(m) = motion(scene, state, spec.body, &spec.pose)? else {
                continue;
            };
            let (wet, _) = hull_wet(spec.shape.semi_axes, &m.after(dt), level);
            let density = aero.medium(wet)[0];
            let added =
                SpatialMatrix6::diagonal(spec.shape.virtual_mass, spec.shape.virtual_inertia);
            let air = aero.wind_at(spec.body, m.place.position) * (1.0 - wet);
            let bound = hull_damping(spec, density, (m.velocity - air).length(), m.spin.length());
            add(spec.body, &spec.pose, [added.scale(density), bound])?;
            let before = aero.medium(part.wet.unwrap_or(wet))[0];
            part.growth = added.scale((density - before).max(0.0));
            part.wet = Some(wet);
            part.reading.wet = wet;
        }
        self.written = true;
        scene.set_body_medium(medium)
    }

    /// Adds the load of every part at `state`.
    pub(crate) fn apply(
        &mut self,
        scene: &RigidScene,
        aero: &Aero,
        state: &State,
        wrenches: &mut [SpatialVector],
        sub_dt: Real,
        weight: Real,
    ) -> Result<()> {
        if !self.active() {
            return Ok(());
        }
        let level = aero.water().map_or(Real::NEG_INFINITY, |w| w.level);
        let gravity = scene.model().gravity.host()?;
        let worlds = scene.model().body_world.host()?;
        let mut push = |m: &Motion, load: SpatialVector, lift: Vec3, at: Vec3| {
            let force = load.linear + lift;
            let torque = load.angular + at.cross(lift);
            wrenches[m.index].linear += force;
            wrenches[m.index].angular += torque + m.arm.cross(force);
            (force * weight, torque * weight)
        };
        for part in self.strips.values_mut() {
            // No denser than the mass matrix of this step knows: a faster entry waits a step.
            let held = part.wet.unwrap_or(1.0);
            let spec = &part.spec;
            let Some(m) = motion(scene, state, spec.body, &spec.frame)? else {
                continue;
            };
            let wet = strip_wet(spec, &m.place, level).min(held);
            let [density, viscosity] = aero.medium(wet);
            let to = m.place.rotation.conjugate();
            let air = aero.wind_at(spec.body, m.place.position) * (1.0 - wet);
            let twist = SpatialVector::new(to * (m.velocity - air), to * m.spin);
            // The entry load slows the strip only after this substep, so its wake waits.
            let sinking = part.growth != SpatialMatrix6::ZERO;
            let moving = StripMotion {
                velocity: twist.linear,
                spin: twist.angular,
                dt: if sinking { 0.0 } else { sub_dt },
                carried: aero.medium(held)[0],
            };
            let size = [spec.chord, spec.span];
            // The wake a strip drags into the water keeps its push, not its speed.
            let before = part.density.replace(density).unwrap_or(density);
            part.flow.thicken(density / before.max(1e-9));
            let load = (spec.law).load(size, moving, [density, viscosity], &mut part.flow);
            part.reading.wake = spec.law.wake_energy(size, density, &part.flow);
            let growth = std::mem::replace(&mut part.growth, SpatialMatrix6::ZERO);
            let entry = growth.mul_sv(twist).scale(1.0 / sub_dt);
            let moment = Vec3::Z * load.moment;
            let local = SpatialVector::new(load.force - entry.linear, moment - entry.angular);
            let power = local.linear.dot(twist.linear) + local.angular.dot(twist.angular);
            let world = SpatialVector::new(
                m.place.rotation * local.linear,
                m.place.rotation * local.angular,
            );
            let volume = spec.chord * spec.span * spec.thickness;
            let lift = -gravity[worlds[m.index].max(0) as usize] * density * volume;
            let (force, torque) = push(&m, world, lift, Vec3::ZERO);
            part.reading.force += force;
            part.reading.torque += torque;
            part.reading.work += (power + lift.dot(m.velocity)) * sub_dt;
        }
        for part in self.hulls.values_mut() {
            let held = part.wet.unwrap_or(1.0);
            let spec = &part.spec;
            let Some(m) = motion(scene, state, spec.body, &spec.pose)? else {
                continue;
            };
            let axes = spec.shape.semi_axes;
            let (wet, at) = hull_wet(axes, &m.place, level);
            let wet = wet.min(held);
            let [density, viscosity] = aero.medium(wet);
            let wind = aero.wind_at(spec.body, m.place.position) * (1.0 - wet);
            let flow = FluidMedium {
                density,
                viscosity,
                wind,
            };
            let load = ellipsoid_fluid(&spec.shape, m.place.rotation, m.velocity, m.spin, &flow);
            let to = m.place.rotation.conjugate();
            let through = to * (m.velocity - wind);
            let faces = Vec3::new(axes.y * axes.z, axes.z * axes.x, axes.x * axes.y) * PI;
            let drag = spec.drag * faces * through * (-0.5 * density * through.length());
            let growth = std::mem::replace(&mut part.growth, SpatialMatrix6::ZERO);
            let entry = growth
                .mul_sv(SpatialVector::new(to * (m.velocity - wind), to * m.spin))
                .scale(1.0 / sub_dt);
            let load = SpatialVector::new(
                load.linear + m.place.rotation * (drag - entry.linear),
                load.angular - m.place.rotation * entry.angular,
            );
            let power = load.linear.dot(m.velocity - wind) + load.angular.dot(m.spin);
            let volume = 4.0 / 3.0 * PI * axes.x * axes.y * axes.z;
            let lift = -gravity[worlds[m.index].max(0) as usize] * density * volume;
            let (force, torque) = push(&m, load, lift, at);
            part.reading.force += force;
            part.reading.torque += torque;
            part.reading.work += (power + lift.dot(m.velocity + m.spin.cross(at))) * sub_dt;
        }
        Ok(())
    }
}
