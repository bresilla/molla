//! Rigid bodies owned by another solver, solved inside the strand step as proxies.
//!
//! The owning solver steps first; the proxies enter the strand step at that solver's end
//! pose and velocity with their own mass and inertia. Fiber pins and fiber-collider contacts
//! move both sides, and the impulse the strands put on each proxy is returned so the owning
//! solver can apply it to the real body.

use super::{
    Fiber, StepConfig, StepReport, StrandModel,
    cpu::{ConstraintRow, Frame, frame_rows, rotate, rotation_vector, step_inner},
    invalid,
};
use molla_core::Result;
use molla_geometry::{
    cell_contact::{cell_manifold, face_normal},
    convex_cut::ConvexCell,
};
use molla_math::{Mat3, Quat, Real, Transform, Vec3};

/// Contact shape of a proxy collider in the collider frame.
#[derive(Clone, Debug)]
pub enum ProxyShape {
    Ball {
        radius: Real,
    },
    /// Capsule along the collider's local Y axis.
    Capsule {
        half_height: Real,
        radius: Real,
    },
    Polytope(ConvexCell),
    /// Solid behind the plane through the collider origin; unit `normal` points out of it.
    HalfSpace {
        normal: Vec3,
    },
}

#[derive(Clone, Debug)]
pub struct ProxyCollider {
    pub shape: ProxyShape,
    /// Collider frame relative to the body frame.
    pub local: Transform,
    pub friction: Real,
}

/// A rigid body owned by another solver, as the strand step sees it.
#[derive(Clone, Debug)]
pub struct RigidProxy {
    /// Body frame in world coordinates.
    pub pose: Transform,
    /// Centre of mass in the body frame.
    pub local_com: Vec3,
    /// Centre-of-mass velocity.
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    /// Zero for kinematic and fixed bodies.
    pub inverse_mass: Real,
    /// Inverse inertia about the centre of mass in the body frame; zero for kinematic bodies.
    pub inverse_inertia: Mat3,
    pub colliders: Vec<ProxyCollider>,
}

impl RigidProxy {
    /// Body that the strands cannot move, following `pose` at the given velocities.
    pub fn kinematic(
        pose: Transform,
        linear_velocity: Vec3,
        angular_velocity: Vec3,
        colliders: Vec<ProxyCollider>,
    ) -> Self {
        Self {
            pose,
            local_com: Vec3::ZERO,
            linear_velocity,
            angular_velocity,
            inverse_mass: 0.0,
            inverse_inertia: Mat3::ZERO,
            colliders,
        }
    }

    pub fn center(&self) -> Vec3 {
        self.pose.transform_point(self.local_com)
    }

    fn world_inverse_inertia(&self) -> Mat3 {
        let r = self.pose.rotation_matrix();
        r * self.inverse_inertia * r.transpose()
    }

    fn validate(&self) -> Result<()> {
        let pose = self.pose;
        if !pose.position.is_finite()
            || !pose.rotation.is_finite()
            || (pose.rotation.length_squared() - 1.0).abs() > 1e-8
            || !self.local_com.is_finite()
            || !self.linear_velocity.is_finite()
            || !self.angular_velocity.is_finite()
            || !self.inverse_mass.is_finite()
            || self.inverse_mass < 0.0
            || !self.inverse_inertia.is_finite()
        {
            return Err(invalid("invalid rigid proxy state"));
        }
        for collider in &self.colliders {
            let valid = match &collider.shape {
                ProxyShape::Ball { radius } => radius.is_finite() && *radius > 0.0,
                ProxyShape::Capsule {
                    half_height,
                    radius,
                } => {
                    half_height.is_finite()
                        && *half_height >= 0.0
                        && radius.is_finite()
                        && *radius > 0.0
                }
                ProxyShape::Polytope(cell) => cell.validate().is_ok(),
                ProxyShape::HalfSpace { normal } => {
                    normal.is_finite() && (normal.length() - 1.0).abs() < 1e-9
                }
            };
            if !valid
                || !collider.local.position.is_finite()
                || !collider.local.rotation.is_finite()
                || !collider.friction.is_finite()
                || collider.friction < 0.0
            {
                return Err(invalid("invalid rigid proxy collider"));
            }
        }
        Ok(())
    }
}

/// A fiber attached to a rigid proxy at a shared point.
#[derive(Clone, Copy, Debug)]
pub struct BodyPin {
    pub fiber: u64,
    /// Index into [`RigidCoupling::bodies`].
    pub body: usize,
    /// Anchor in the fiber's pose frame.
    pub fiber_anchor: Vec3,
    /// Anchor in the body frame.
    pub body_anchor: Vec3,
    /// Body rotation relative to the fiber held by a welded pin, `fiber^-1 * body`.
    pub rest_rotation: Quat,
    /// Point compliance in m/N.
    pub translation_compliance: Real,
    /// Rotation compliance in rad/(N m) about the fiber axes; `None` leaves rotation free.
    pub rotation_compliance: Option<Vec3>,
}

impl BodyPin {
    /// Pin holding the world point `anchor` and the current relative rotation.
    pub fn at(
        fiber: &Fiber,
        body: usize,
        proxy: &RigidProxy,
        anchor: Vec3,
        translation_compliance: Real,
        rotation_compliance: Option<Vec3>,
    ) -> Self {
        Self {
            fiber: fiber.id,
            body,
            fiber_anchor: fiber.motion.pose.inverse_transform_point(anchor),
            body_anchor: proxy.pose.inverse_transform_point(anchor),
            rest_rotation: (fiber.motion.pose.rotation.conjugate() * proxy.pose.rotation)
                .normalize(),
            translation_compliance,
            rotation_compliance,
        }
    }
}

/// Rigid proxies, pins and contact settings of one coupled strand step.
#[derive(Clone, Debug, Default)]
pub struct RigidCoupling {
    pub bodies: Vec<RigidProxy>,
    pub pins: Vec<BodyPin>,
    /// Detection margin of fiber-collider contacts in metres.
    pub contact_margin: Real,
}

/// Impulse the strands put on one body over a step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BodyFeedback {
    pub linear_impulse: Vec3,
    /// About the body's centre of mass at the end of the step.
    pub angular_impulse: Vec3,
}

/// Mean load a pin carries over a step, acting on the body.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PinLoad {
    pub force: Vec3,
    /// About the body's centre of mass.
    pub torque: Vec3,
}

#[derive(Clone, Debug, Default)]
pub struct CoupledReport {
    pub step: StepReport,
    pub bodies: Vec<BodyFeedback>,
    pub pins: Vec<PinLoad>,
    /// Fiber-collider contact points found this step.
    pub contacts: usize,
}

/// Strand step with rigid proxies; on success the proxies hold their end-of-step state.
///
/// Errors leave the model and the coupling unchanged.
pub fn step_coupled(
    model: &mut StrandModel,
    config: StepConfig,
    coupling: &mut RigidCoupling,
) -> Result<CoupledReport> {
    let mut coupled = Coupled::new(model, coupling)?;
    let step = step_inner(model, config, Some(&mut coupled))?;
    let report = coupled.report(model, config.dt, step);
    coupling.bodies = coupled.bodies;
    Ok(report)
}

struct BodyContact {
    fiber: usize,
    body: usize,
    normal: Vec3,
    /// Fiber pose frame and body frame witnesses.
    anchors: [Vec3; 2],
    friction: Real,
    lambda: Real,
}

pub(super) struct Coupled {
    bodies: Vec<RigidProxy>,
    pins: Vec<BodyPin>,
    pin_fibers: Vec<usize>,
    pin_lambdas: Vec<[Real; 6]>,
    margin: Real,
    start: Vec<(Vec3, Quat)>,
    contacts: Vec<BodyContact>,
    feedback: Vec<BodyFeedback>,
}

fn weight(row: &ConstraintRow, fiber: &Fiber, proxy: &RigidProxy) -> Result<(Real, [Mat3; 2])> {
    let inertia = [
        fiber.world_inverse_inertia()?,
        proxy.world_inverse_inertia(),
    ];
    let w = fiber.inverse_mass() * row.linear[0].length_squared()
        + proxy.inverse_mass * row.linear[1].length_squared()
        + row.angular[0].dot(inertia[0] * row.angular[0])
        + row.angular[1].dot(inertia[1] * row.angular[1]);
    Ok((w, inertia))
}

fn shift(
    row: &ConstraintRow,
    inertia: [Mat3; 2],
    dl: Real,
    fiber: &mut Fiber,
    proxy: &mut RigidProxy,
) {
    if fiber.pin.is_none() {
        let center = fiber.center() + row.linear[0] * (fiber.inverse_mass() * dl);
        rotate(fiber, inertia[0] * row.angular[0] * dl, center);
    }
    let center = proxy.center() + row.linear[1] * (proxy.inverse_mass * dl);
    proxy.pose.rotation = (Quat::from_scaled_axis(inertia[1] * row.angular[1] * dl)
        * proxy.pose.rotation)
        .normalize();
    proxy.pose.position = center - proxy.pose.rotation * proxy.local_com;
}

fn kick(
    row: &ConstraintRow,
    inertia: [Mat3; 2],
    impulse: Real,
    fiber: &mut Fiber,
    proxy: &mut RigidProxy,
) {
    if fiber.pin.is_none() {
        fiber.motion.linear_velocity += row.linear[0] * (fiber.inverse_mass() * impulse);
        fiber.motion.angular_velocity += inertia[0] * row.angular[0] * impulse;
    }
    proxy.linear_velocity += row.linear[1] * (proxy.inverse_mass * impulse);
    proxy.angular_velocity += inertia[1] * row.angular[1] * impulse;
}

fn add_feedback(feedback: &mut BodyFeedback, row: &ConstraintRow, impulse: Real) {
    feedback.linear_impulse += row.linear[1] * impulse;
    feedback.angular_impulse += row.angular[1] * impulse;
}

fn pin_rows(pin: &BodyPin, fiber: &Fiber, proxy: &RigidProxy) -> [ConstraintRow; 6] {
    frame_rows(
        Frame {
            rotation: fiber.motion.pose.rotation,
            center: fiber.center(),
            arm: fiber.motion.pose.rotation * (pin.fiber_anchor - fiber.mass.local_com),
        },
        Frame {
            rotation: proxy.pose.rotation,
            center: proxy.center(),
            arm: proxy.pose.rotation * (pin.body_anchor - proxy.local_com),
        },
        Vec3::ZERO,
        pin.rest_rotation,
        Vec3::splat(pin.translation_compliance),
        pin.rotation_compliance.unwrap_or(Vec3::ONE),
    )
}

fn contact_row(contact: &BodyContact, fiber: &Fiber, proxy: &RigidProxy) -> ConstraintRow {
    let n = contact.normal;
    let ra = fiber.motion.pose.rotation * (contact.anchors[0] - fiber.mass.local_com);
    let rb = proxy.pose.rotation * (contact.anchors[1] - proxy.local_com);
    ConstraintRow {
        value: ((proxy.center() + rb) - (fiber.center() + ra)).dot(n),
        linear: [-n, n],
        angular: [-ra.cross(n), rb.cross(n)],
        compliance: 0.0,
    }
}

/// Closest point to `p` on the convex polygon `polygon` lying in the plane of `normal`.
fn closest_on_polygon(p: Vec3, polygon: &[Vec3], normal: Vec3) -> Vec3 {
    let q = p - normal * normal.dot(p - polygon[0]);
    let inside = (0..polygon.len()).all(|i| {
        let a = polygon[i];
        let b = polygon[(i + 1) % polygon.len()];
        (b - a).cross(q - a).dot(normal) >= 0.0
    });
    if inside {
        return q;
    }
    (0..polygon.len())
        .map(|i| {
            let a = polygon[i];
            let b = polygon[(i + 1) % polygon.len()];
            let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
            a + (b - a) * t
        })
        .min_by(|x, y| x.distance_squared(p).total_cmp(&y.distance_squared(p)))
        .unwrap_or(q)
}

/// Sphere against a convex cell at `pose`: unit normal from the cell to the sphere, the
/// cell witness and the sphere witness, when the gap is within `margin`.
pub(super) fn sphere_cell(
    cell: &ConvexCell,
    pose: Transform,
    center: Vec3,
    radius: Real,
    margin: Real,
) -> Option<(Vec3, Vec3, Vec3)> {
    let c = pose.inverse_transform_point(center);
    let vertices = cell.vertices();
    let mut deepest = (Real::NEG_INFINITY, Vec3::Y);
    let mut closest: Option<(Real, Vec3)> = None;
    for (index, face) in cell.faces().iter().enumerate() {
        let n = face_normal(cell, index);
        let d = n.dot(c - vertices[face.vertices[0] as usize]);
        if d > deepest.0 {
            deepest = (d, n);
        }
        if d > 0.0 {
            let polygon: Vec<_> = face
                .vertices
                .iter()
                .map(|&i| vertices[i as usize])
                .collect();
            let q = closest_on_polygon(c, &polygon, n);
            let distance = q.distance(c);
            if closest.is_none_or(|(best, _)| distance < best) {
                closest = Some((distance, q));
            }
        }
    }
    let (distance, normal, witness) = match closest {
        Some((distance, q)) if distance > 1e-12 => (distance, (c - q) / distance, q),
        _ => (deepest.0, deepest.1, c - deepest.1 * deepest.0),
    };
    if distance - radius > margin {
        return None;
    }
    let normal = pose.rotation * normal;
    Some((
        normal,
        pose.transform_point(witness),
        center - normal * radius,
    ))
}

fn bounds(points: impl Iterator<Item = Vec3>) -> (Vec3, Vec3) {
    points.fold(
        (Vec3::splat(Real::INFINITY), Vec3::splat(Real::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(p), hi.max(p)),
    )
}

fn collider_bounds(collider: &ProxyCollider, pose: Transform) -> (Vec3, Vec3) {
    match &collider.shape {
        ProxyShape::Ball { radius } => (
            pose.position - Vec3::splat(*radius),
            pose.position + Vec3::splat(*radius),
        ),
        ProxyShape::Capsule {
            half_height,
            radius,
        } => {
            let axis = pose.rotation * Vec3::Y * *half_height;
            let (lo, hi) = bounds([pose.position - axis, pose.position + axis].into_iter());
            (lo - Vec3::splat(*radius), hi + Vec3::splat(*radius))
        }
        ProxyShape::Polytope(cell) => {
            bounds(cell.vertices().iter().map(|&v| pose.transform_point(v)))
        }
        ProxyShape::HalfSpace { .. } => {
            (Vec3::splat(Real::NEG_INFINITY), Vec3::splat(Real::INFINITY))
        }
    }
}

/// Validate the margin, proxies and pins of `coupling`; returns each pin's fiber index.
pub(super) fn checked_pins(model: &StrandModel, coupling: &RigidCoupling) -> Result<Vec<usize>> {
    if !coupling.contact_margin.is_finite() || coupling.contact_margin < 0.0 {
        return Err(invalid("invalid rigid contact margin"));
    }
    for body in &coupling.bodies {
        body.validate()?;
    }
    let mut pin_fibers = Vec::with_capacity(coupling.pins.len());
    for pin in &coupling.pins {
        let index = *model
            .indices
            .get(&pin.fiber)
            .ok_or_else(|| invalid("pin on unknown fiber"))?;
        if pin.body >= coupling.bodies.len()
            || !pin.fiber_anchor.is_finite()
            || !pin.body_anchor.is_finite()
            || !pin.rest_rotation.is_finite()
            || (pin.rest_rotation.length_squared() - 1.0).abs() > 1e-8
            || !pin.translation_compliance.is_finite()
            || pin.translation_compliance <= 0.0
            || pin
                .rotation_compliance
                .is_some_and(|c| !c.is_finite() || c.min_element() <= 0.0)
        {
            return Err(invalid("invalid body pin"));
        }
        pin_fibers.push(index);
    }
    Ok(pin_fibers)
}

/// Spheres along a capsule of `half_height` and `radius` for fiber contact.
pub(super) fn sphere_count(half_height: Real, radius: Real) -> usize {
    ((2.0 * half_height / radius).ceil() as usize + 1).clamp(2, 9)
}

impl Coupled {
    fn new(model: &StrandModel, coupling: &RigidCoupling) -> Result<Self> {
        let pin_fibers = checked_pins(model, coupling)?;
        Ok(Self {
            bodies: coupling.bodies.clone(),
            pins: coupling.pins.clone(),
            pin_fibers,
            pin_lambdas: vec![[0.0; 6]; coupling.pins.len()],
            margin: coupling.contact_margin,
            start: coupling
                .bodies
                .iter()
                .map(|b| (b.center(), b.pose.rotation))
                .collect(),
            contacts: Vec::new(),
            feedback: vec![BodyFeedback::default(); coupling.bodies.len()],
        })
    }

    /// Fiber-collider contacts at the predicted fiber poses.
    pub(super) fn detect(&mut self, model: &StrandModel) -> Result<()> {
        self.contacts.clear();
        let margin = self.margin;
        for (fi, fiber) in model.fibers.iter().enumerate() {
            let pose = fiber.motion.pose;
            let (flo, fhi) = bounds(
                fiber
                    .shape
                    .vertices()
                    .iter()
                    .map(|&v| pose.transform_point(v)),
            );
            let local_fiber = |p: Vec3| pose.rotation.conjugate() * (p - pose.position);
            for (bi, body) in self.bodies.iter().enumerate() {
                let local_body =
                    |p: Vec3| body.pose.rotation.conjugate() * (p - body.pose.position);
                for collider in &body.colliders {
                    let world = body.pose.compose(&collider.local);
                    let (clo, chi) = collider_bounds(collider, world);
                    if (clo - fhi).max_element() > margin || (flo - chi).max_element() > margin {
                        continue;
                    }
                    let mut push = |normal: Vec3, a: Vec3, b: Vec3| {
                        self.contacts.push(BodyContact {
                            fiber: fi,
                            body: bi,
                            normal,
                            anchors: [local_fiber(a), local_body(b)],
                            friction: collider.friction,
                            lambda: 0.0,
                        });
                    };
                    match &collider.shape {
                        ProxyShape::Polytope(cell) => {
                            if let Some(manifold) =
                                cell_manifold(&fiber.shape, pose, cell, world, margin)?
                            {
                                for p in manifold.points {
                                    push(manifold.normal, p.a, p.b);
                                }
                            }
                        }
                        ProxyShape::Ball { radius } => {
                            if let Some((n, a, b)) =
                                sphere_cell(&fiber.shape, pose, world.position, *radius, margin)
                            {
                                push(n, a, b);
                            }
                        }
                        ProxyShape::Capsule {
                            half_height,
                            radius,
                        } => {
                            let count = sphere_count(*half_height, *radius);
                            for k in 0..count {
                                let t = k as Real / (count - 1) as Real * 2.0 - 1.0;
                                let center = world.transform_point(Vec3::Y * (t * half_height));
                                if let Some((n, a, b)) =
                                    sphere_cell(&fiber.shape, pose, center, *radius, margin)
                                {
                                    push(n, a, b);
                                }
                            }
                        }
                        ProxyShape::HalfSpace { normal } => {
                            let n = world.rotation * *normal;
                            for &v in fiber.shape.vertices() {
                                let a = pose.transform_point(v);
                                let height = n.dot(a - world.position);
                                if height <= margin {
                                    push(-n, a, a - n * height);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// One Gauss-Seidel sweep over pins and contacts.
    pub(super) fn project(&mut self, model: &mut StrandModel, dt: Real) -> Result<()> {
        for (p, pin) in self.pins.iter().enumerate() {
            let fiber = &mut model.fibers[self.pin_fibers[p]];
            let proxy = &mut self.bodies[pin.body];
            let rows = if pin.rotation_compliance.is_some() {
                6
            } else {
                3
            };
            for axis in 0..rows {
                let row = pin_rows(pin, fiber, proxy)[axis];
                let (w, inertia) = weight(&row, fiber, proxy)?;
                if w == 0.0 {
                    continue;
                }
                let alpha = row.compliance / (dt * dt);
                let lambda = &mut self.pin_lambdas[p][axis];
                let dl = (-row.value - alpha * *lambda) / (w + alpha);
                if !dl.is_finite() {
                    return Err(invalid("body pin projection overflow"));
                }
                *lambda += dl;
                shift(&row, inertia, dl, fiber, proxy);
                add_feedback(&mut self.feedback[pin.body], &row, dl / dt);
            }
        }
        for contact in &mut self.contacts {
            let fiber = &mut model.fibers[contact.fiber];
            let proxy = &mut self.bodies[contact.body];
            let row = contact_row(contact, fiber, proxy);
            let (w, inertia) = weight(&row, fiber, proxy)?;
            if w == 0.0 {
                continue;
            }
            let mut dl = (contact.lambda - row.value / w).max(0.0) - contact.lambda;
            let angle = (inertia[0] * row.angular[0])
                .length()
                .max((inertia[1] * row.angular[1]).length())
                * dl.abs();
            if angle > 0.2 {
                dl *= 0.2 / angle;
            }
            if !dl.is_finite() {
                return Err(invalid("body contact projection overflow"));
            }
            contact.lambda += dl;
            shift(&row, inertia, dl, fiber, proxy);
            add_feedback(&mut self.feedback[contact.body], &row, dl / dt);
        }
        Ok(())
    }

    /// Proxy velocities from the position change of the solve.
    pub(super) fn finish_positions(&mut self, dt: Real) {
        for (body, (center, rotation)) in self.bodies.iter_mut().zip(&self.start) {
            body.linear_velocity += (body.center() - *center) / dt;
            body.angular_velocity +=
                rotation_vector(body.pose.rotation * rotation.conjugate()) / dt;
        }
    }

    /// Inelastic normal and Coulomb friction impulses of active contacts.
    pub(super) fn velocities(&mut self, model: &mut StrandModel, dt: Real) -> Result<()> {
        for contact in &self.contacts {
            if contact.lambda == 0.0 {
                continue;
            }
            let fiber = &mut model.fibers[contact.fiber];
            let proxy = &mut self.bodies[contact.body];
            let ra = fiber.motion.pose.rotation * (contact.anchors[0] - fiber.mass.local_com);
            let rb = proxy.pose.rotation * (contact.anchors[1] - proxy.local_com);
            let relative = |fiber: &Fiber, proxy: &RigidProxy| {
                proxy.linear_velocity + proxy.angular_velocity.cross(rb)
                    - fiber.motion.linear_velocity
                    - fiber.motion.angular_velocity.cross(ra)
            };
            let normal_row = contact_row(contact, fiber, proxy);
            let (w, inertia) = weight(&normal_row, fiber, proxy)?;
            if w == 0.0 {
                continue;
            }
            let normal_impulse = -relative(fiber, proxy).dot(contact.normal) / w;
            kick(&normal_row, inertia, normal_impulse, fiber, proxy);
            add_feedback(
                &mut self.feedback[contact.body],
                &normal_row,
                normal_impulse,
            );
            let velocity = relative(fiber, proxy);
            let tangent = velocity - contact.normal * velocity.dot(contact.normal);
            let speed = tangent.length();
            if speed == 0.0 || contact.friction == 0.0 {
                continue;
            }
            let t = tangent / speed;
            let row = ConstraintRow {
                value: 0.0,
                linear: [-t, t],
                angular: [-ra.cross(t), rb.cross(t)],
                compliance: 0.0,
            };
            let (w, inertia) = weight(&row, fiber, proxy)?;
            if w == 0.0 {
                continue;
            }
            let impulse = -(speed / w)
                .min(contact.friction * (contact.lambda / dt + normal_impulse).max(0.0));
            kick(&row, inertia, impulse, fiber, proxy);
            add_feedback(&mut self.feedback[contact.body], &row, impulse);
        }
        Ok(())
    }

    fn report(&self, model: &StrandModel, dt: Real, step: StepReport) -> CoupledReport {
        let pins = self
            .pins
            .iter()
            .enumerate()
            .map(|(p, pin)| {
                let fiber = &model.fibers[self.pin_fibers[p]];
                let proxy = &self.bodies[pin.body];
                let rows = pin_rows(pin, fiber, proxy);
                let count = if pin.rotation_compliance.is_some() {
                    6
                } else {
                    3
                };
                let mut load = PinLoad::default();
                for (row, lambda) in rows.iter().zip(self.pin_lambdas[p]).take(count) {
                    load.force += row.linear[1] * lambda / (dt * dt);
                    load.torque += row.angular[1] * lambda / (dt * dt);
                }
                load
            })
            .collect();
        CoupledReport {
            step,
            bodies: self.feedback.clone(),
            pins,
            contacts: self.contacts.len(),
        }
    }
}
