//! Narrow adapter through which strands, SPH and airflow read and push [`RigidWorld`] bodies.
//!
//! Coupled solvers read a body's pose, velocity and inertia here, turn its colliders into
//! their own shapes, and hand impulses and wrenches back through the world's public force
//! and impulse application.

use crate::rigid_world::RigidWorld;
use crate::strands::{
    BodyFeedback, CoupledReport, ProxyCollider, ProxyShape, RigidCoupling, RigidProxy, StepConfig,
    StrandModel,
};
use molla_core::{Error, Result};
use molla_geometry::convex_cut::{CellFace, ConvexCell, FaceOrigin};
use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyHandle, BodyKind, ColliderGeometry};

fn invalid(message: &str) -> Error {
    Error::Solver(format!("coupling: {message}"))
}

/// Pose, velocity and inertia of one rigid body.
#[derive(Clone, Copy, Debug)]
pub struct BodyState {
    pub pose: Transform,
    /// Centre of mass in the body frame.
    pub local_com: Vec3,
    /// Centre-of-mass velocity.
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub mass: Real,
    /// Zero unless the body is dynamic.
    pub inverse_mass: Real,
    /// Body-frame inverse inertia about the centre of mass; zero unless dynamic.
    pub inverse_inertia: Mat3,
}

impl BodyState {
    pub fn com(&self) -> Vec3 {
        self.pose.transform_point(self.local_com)
    }

    pub fn velocity_at(&self, point: Vec3) -> Vec3 {
        self.linear_velocity + self.angular_velocity.cross(point - self.com())
    }
}

/// One collider of a body, posed in the body frame.
#[derive(Clone, Debug)]
pub struct BodyCollider {
    pub geometry: ColliderGeometry,
    pub local: Transform,
    pub friction: Real,
}

pub fn body_state(world: &RigidWorld, body: BodyHandle) -> Result<BodyState> {
    let scene = &world.scene;
    let desc = scene.body(body).ok_or_else(|| invalid("unknown body"))?;
    let mass = scene.body_mass_properties(body)?;
    let velocity = scene.body_velocity(body)?;
    let dynamic = desc.kind == BodyKind::Dynamic && desc.enabled && mass.mass > 0.0;
    Ok(BodyState {
        pose: scene.body_pose(body)?,
        local_com: mass.local_com,
        linear_velocity: velocity.linear,
        angular_velocity: velocity.angular,
        mass: mass.mass,
        inverse_mass: if dynamic { mass.mass.recip() } else { 0.0 },
        inverse_inertia: if dynamic {
            mass.inverse_inertia()?
        } else {
            Mat3::ZERO
        },
    })
}

/// Enabled, non-sensor colliders of `body` in the body frame.
pub fn body_colliders(world: &RigidWorld, body: BodyHandle) -> Result<Vec<BodyCollider>> {
    let scene = &world.scene;
    let mut colliders = Vec::new();
    for handle in scene.body_colliders(body) {
        let desc = scene
            .collider(handle)
            .ok_or_else(|| invalid("unknown collider"))?;
        if desc.enabled && !desc.sensor {
            colliders.push(BodyCollider {
                geometry: desc.geometry.clone(),
                local: desc.pose,
                friction: desc.friction,
            });
        }
    }
    Ok(colliders)
}

/// Colliders that never move: those without a parent and those on fixed bodies, in world
/// coordinates.
pub fn static_colliders(world: &RigidWorld) -> Result<Vec<BodyCollider>> {
    let scene = &world.scene;
    let mut colliders = Vec::new();
    for (handle, desc) in scene.colliders() {
        let fixed = desc
            .parent
            .is_none_or(|b| scene.body(b).is_some_and(|b| b.kind == BodyKind::Fixed));
        if fixed && desc.enabled && !desc.sensor {
            colliders.push(BodyCollider {
                geometry: desc.geometry.clone(),
                local: scene.collider_world_pose(handle)?,
                friction: desc.friction,
            });
        }
    }
    Ok(colliders)
}

/// Apply an impulse and an angular impulse about the centre of mass now.
pub fn apply_impulse(
    world: &mut RigidWorld,
    body: BodyHandle,
    linear: Vec3,
    angular: Vec3,
) -> Result<()> {
    world.apply_body_impulse(body, SpatialVector::new(linear, angular))
}

/// Add a force and a torque about the centre of mass to the body's accumulated wrench.
pub fn add_wrench(
    world: &mut RigidWorld,
    body: BodyHandle,
    force: Vec3,
    torque: Vec3,
) -> Result<()> {
    world
        .scene
        .add_body_wrench(body, SpatialVector::new(force, torque))
}

/// Clear the body's accumulated wrench.
pub fn clear_wrench(world: &mut RigidWorld, body: BodyHandle) -> Result<()> {
    world.scene.reset_body_forces(body)
}

/// Closed box cell with outward faces.
pub fn box_cell(half: Vec3) -> Result<ConvexCell> {
    let vertices = (0..8)
        .map(|i| {
            Vec3::new(
                if i & 1 == 0 { -half.x } else { half.x },
                if i & 2 == 0 { -half.y } else { half.y },
                if i & 4 == 0 { -half.z } else { half.z },
            )
        })
        .collect();
    let faces = [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ]
    .into_iter()
    .map(|v| CellFace {
        vertices: v.to_vec(),
        origin: FaceOrigin::Exterior,
    })
    .collect();
    ConvexCell::new(vertices, faces)
}

/// Prism of `sides` faces along the local Y axis.
fn cylinder_cell(half_height: Real, radius: Real, sides: usize) -> Result<ConvexCell> {
    let prism = ConvexCell::prism(radius, 2.0 * half_height, sides)?;
    let turn = Quat::from_rotation_x(-std::f64::consts::FRAC_PI_2);
    ConvexCell::new(
        prism.vertices().iter().map(|&v| turn * v).collect(),
        prism.faces().to_vec(),
    )
}

fn hull_cell(points: &[Vec3]) -> Result<ConvexCell> {
    let hull = molla_geometry::hull::convex_hull(points);
    ConvexCell::new(
        hull.vertices,
        hull.faces
            .into_iter()
            .map(|f| CellFace {
                vertices: f.to_vec(),
                origin: FaceOrigin::Exterior,
            })
            .collect(),
    )
}

/// Strand contact shapes of a collider, each posed in the collider frame.
pub fn proxy_shapes(geometry: &ColliderGeometry) -> Result<Vec<(ProxyShape, Transform)>> {
    const SIDES: usize = 32;
    Ok(match geometry {
        ColliderGeometry::Ball { radius } => {
            vec![(ProxyShape::Ball { radius: *radius }, Transform::IDENTITY)]
        }
        ColliderGeometry::Cuboid { half_extents } => {
            vec![(
                ProxyShape::Polytope(box_cell(*half_extents)?),
                Transform::IDENTITY,
            )]
        }
        ColliderGeometry::Capsule {
            half_height,
            radius,
        } => vec![(
            ProxyShape::Capsule {
                half_height: *half_height,
                radius: *radius,
            },
            Transform::IDENTITY,
        )],
        ColliderGeometry::CapsuleEndpoints { a, b, radius } => vec![(
            ProxyShape::Capsule {
                half_height: 0.5 * a.distance(*b),
                radius: *radius,
            },
            geometry.geometry_transform()?,
        )],
        ColliderGeometry::Cylinder {
            half_height,
            radius,
        } => vec![(
            ProxyShape::Polytope(cylinder_cell(*half_height, *radius, SIDES)?),
            Transform::IDENTITY,
        )],
        ColliderGeometry::RoundCylinder {
            half_height,
            radius,
            border_radius,
        } => vec![(
            ProxyShape::Polytope(cylinder_cell(
                half_height + border_radius,
                radius + border_radius,
                SIDES,
            )?),
            Transform::IDENTITY,
        )],
        ColliderGeometry::ConvexHull(points) => {
            vec![(
                ProxyShape::Polytope(hull_cell(points)?),
                Transform::IDENTITY,
            )]
        }
        ColliderGeometry::ConvexParts(parts) => parts
            .iter()
            .map(|p| Ok((ProxyShape::Polytope(hull_cell(p)?), Transform::IDENTITY)))
            .collect::<Result<_>>()?,
        ColliderGeometry::Cone {
            half_height,
            radius,
        } => {
            let mut points = ring_points(-*half_height, *radius, SIDES);
            points.push(Vec3::Y * *half_height);
            vec![(
                ProxyShape::Polytope(hull_cell(&points)?),
                Transform::IDENTITY,
            )]
        }
        ColliderGeometry::Ellipsoid { half_axes } => {
            let bands = SIDES / 4;
            let mut points = vec![Vec3::Y * half_axes.y, -Vec3::Y * half_axes.y];
            for k in 1..bands {
                let polar = std::f64::consts::PI * k as Real / bands as Real;
                let ring = ring_points(polar.cos(), polar.sin(), SIDES / 2);
                points.extend(ring.into_iter().map(|p| p * *half_axes));
            }
            vec![(
                ProxyShape::Polytope(hull_cell(&points)?),
                Transform::IDENTITY,
            )]
        }
        ColliderGeometry::Plane { normal } => {
            if !normal.is_finite() || normal.length() == 0.0 {
                return Err(invalid("plane collider needs a non-zero normal"));
            }
            vec![(
                ProxyShape::HalfSpace {
                    normal: normal.normalize(),
                },
                Transform::IDENTITY,
            )]
        }
        ColliderGeometry::Triangle { v0, v1, v2 } => {
            let n = (*v1 - *v0).cross(*v2 - *v0).normalize_or_zero() * 1e-3;
            if n == Vec3::ZERO {
                return Err(invalid("degenerate triangle collider"));
            }
            let points: Vec<Vec3> = [*v0, *v1, *v2]
                .iter()
                .flat_map(|v| [*v + n, *v - n])
                .collect();
            vec![(
                ProxyShape::Polytope(hull_cell(&points)?),
                Transform::IDENTITY,
            )]
        }
        ColliderGeometry::TriMesh(_)
        | ColliderGeometry::Heightfield(_)
        | ColliderGeometry::Sdf(_) => {
            return Err(invalid(
                "strand contact supports primitive, plane and convex colliders only",
            ));
        }
    })
}

/// `count` points on the circle of `radius` at height `y` around Y.
fn ring_points(y: Real, radius: Real, count: usize) -> Vec<Vec3> {
    (0..count)
        .map(|k| {
            let a = std::f64::consts::TAU * k as Real / count as Real;
            Vec3::new(radius * a.cos(), y, radius * a.sin())
        })
        .collect()
}

fn proxy_colliders(colliders: &[BodyCollider]) -> Result<Vec<ProxyCollider>> {
    let mut out = Vec::new();
    for collider in colliders {
        for (shape, local) in proxy_shapes(&collider.geometry)? {
            out.push(ProxyCollider {
                shape,
                local: collider.local.compose(&local),
                friction: collider.friction,
            });
        }
    }
    Ok(out)
}

/// Strand proxy of `body` with its colliders, mass and current velocity.
pub fn strand_proxy(world: &RigidWorld, body: BodyHandle) -> Result<RigidProxy> {
    let state = body_state(world, body)?;
    Ok(RigidProxy {
        pose: state.pose,
        local_com: state.local_com,
        linear_velocity: state.linear_velocity,
        angular_velocity: state.angular_velocity,
        inverse_mass: state.inverse_mass,
        inverse_inertia: state.inverse_inertia,
        colliders: proxy_colliders(&body_colliders(world, body)?)?,
    })
}

/// One immovable proxy holding every static collider of the world, or none if there are none.
pub fn strand_static_proxy(world: &RigidWorld) -> Result<Option<RigidProxy>> {
    let colliders = proxy_colliders(&static_colliders(world)?)?;
    Ok((!colliders.is_empty())
        .then(|| RigidProxy::kinematic(Transform::IDENTITY, Vec3::ZERO, Vec3::ZERO, colliders)))
}

/// Strands coupled to rigid bodies of a [`RigidWorld`].
///
/// Each [`StrandRigid::step`] steps the world first, solves the strands against proxies of
/// `bodies` (and of the static colliders, appended last) at the world's end state, then
/// moves every dynamic body to its corrected proxy pose and applies the strands' impulse.
#[derive(Clone, Debug)]
pub struct StrandRigid {
    pub bodies: Vec<BodyHandle>,
    pub pins: Vec<crate::strands::BodyPin>,
    pub contact_margin: Real,
    pub static_colliders: bool,
}

impl StrandRigid {
    /// Proxies of the coupled bodies at the world's current state.
    pub fn coupling(&self, world: &RigidWorld) -> Result<RigidCoupling> {
        let mut bodies = self
            .bodies
            .iter()
            .map(|&b| strand_proxy(world, b))
            .collect::<Result<Vec<_>>>()?;
        if self.static_colliders
            && let Some(proxy) = strand_static_proxy(world)?
        {
            bodies.push(proxy);
        }
        Ok(RigidCoupling {
            bodies,
            pins: self.pins.clone(),
            contact_margin: self.contact_margin,
        })
    }

    pub fn step(
        &self,
        world: &mut RigidWorld,
        model: &mut StrandModel,
        config: StepConfig,
    ) -> Result<CoupledReport> {
        world.step(config.dt)?;
        self.after_step(world, model, config)
    }

    /// The strands' part of [`StrandRigid::step`], for a caller that has just stepped `world` by
    /// `config.dt` itself.
    pub fn after_step(
        &self,
        world: &mut RigidWorld,
        model: &mut StrandModel,
        config: StepConfig,
    ) -> Result<CoupledReport> {
        let mut coupling = self.coupling(world)?;
        let report = crate::strands::step_coupled(model, config, &mut coupling)?;
        self.apply(world, &report, &coupling)?;
        Ok(report)
    }

    /// [`StrandRigid::after_step`] through [`crate::strands::step_coupled_exact`]: a heavy body on a
    /// stiff bundle does not sink into it.
    pub fn after_step_exact(
        &self,
        world: &mut RigidWorld,
        model: &mut StrandModel,
        config: StepConfig,
    ) -> Result<CoupledReport> {
        let mut coupling = self.coupling(world)?;
        let report = crate::strands::step_coupled_exact(model, config, &mut coupling)?;
        self.apply(world, &report, &coupling)?;
        Ok(report)
    }

    /// [`StrandRigid::step`] with the strands resident on the GPU.
    #[cfg(feature = "gpu")]
    pub fn step_gpu(
        &self,
        world: &mut RigidWorld,
        strands: &mut crate::strands::GpuStrands,
        engine: &molla_compute::Engine,
        config: StepConfig,
    ) -> Result<CoupledReport> {
        world.step(config.dt)?;
        let mut coupling = self.coupling(world)?;
        let report = strands.step_coupled(engine, config, &mut coupling)?;
        self.apply(world, &report, &coupling)?;
        Ok(report)
    }

    /// Move every dynamic body to its corrected proxy pose and apply the strands' impulse.
    fn apply(
        &self,
        world: &mut RigidWorld,
        report: &CoupledReport,
        coupling: &RigidCoupling,
    ) -> Result<()> {
        for ((&body, feedback), proxy) in
            self.bodies.iter().zip(&report.bodies).zip(&coupling.bodies)
        {
            if proxy.inverse_mass > 0.0 {
                world.scene.set_body_pose(body, proxy.pose)?;
            }
            let BodyFeedback {
                linear_impulse,
                angular_impulse,
            } = *feedback;
            apply_impulse(world, body, linear_impulse, angular_impulse)?;
        }
        Ok(())
    }
}

/// Fluid boundary samples of one collider in its own frame, sunk
/// [`crate::sph_scene::BOUNDARY_INSET`] spacings below the surface.
pub fn fluid_samples(geometry: &ColliderGeometry, spacing: Real) -> Result<Vec<Vec3>> {
    use crate::sph_scene::{
        BOUNDARY_INSET, surface_box, surface_capsule, surface_cylinder, surface_sphere,
    };
    let inset = BOUNDARY_INSET * spacing;
    let shrink = |r: Real| {
        if r > inset {
            Ok(r - inset)
        } else {
            Err(invalid("collider is thinner than the fluid boundary inset"))
        }
    };
    Ok(match geometry {
        ColliderGeometry::Ball { radius } => surface_sphere(shrink(*radius)?, spacing),
        ColliderGeometry::Cuboid { half_extents } => surface_box(
            Vec3::new(
                shrink(half_extents.x)?,
                shrink(half_extents.y)?,
                shrink(half_extents.z)?,
            ),
            spacing,
        ),
        ColliderGeometry::Capsule {
            half_height,
            radius,
        } => surface_capsule(shrink(*radius)?, *half_height, spacing),
        ColliderGeometry::CapsuleEndpoints { a, b, radius } => {
            let pose = geometry.geometry_transform()?;
            surface_capsule(shrink(*radius)?, 0.5 * a.distance(*b), spacing)
                .into_iter()
                .map(|p| pose.transform_point(p))
                .collect()
        }
        ColliderGeometry::Cylinder {
            half_height,
            radius,
        } => surface_cylinder(shrink(*radius)?, shrink(*half_height)?, spacing),
        ColliderGeometry::RoundCylinder {
            half_height,
            radius,
            border_radius,
        } => surface_cylinder(
            shrink(radius + border_radius)?,
            shrink(half_height + border_radius)?,
            spacing,
        ),
        _ => {
            return Err(invalid(
                "fluid boundaries support ball, cuboid, capsule and cylinder colliders",
            ));
        }
    })
}

/// Body-frame fluid boundary samples of every collider on `body`.
pub fn body_fluid_samples(
    world: &RigidWorld,
    body: BodyHandle,
    spacing: Real,
) -> Result<Vec<Vec3>> {
    let mut out = Vec::new();
    for collider in body_colliders(world, body)? {
        for p in fluid_samples(&collider.geometry, spacing)? {
            out.push(collider.local.transform_point(p));
        }
    }
    Ok(out)
}

/// World-space fluid boundary samples of every static collider.
pub fn static_fluid_samples(world: &RigidWorld, spacing: Real) -> Result<Vec<[f32; 3]>> {
    let mut out = Vec::new();
    for collider in static_colliders(world)? {
        for p in fluid_samples(&collider.geometry, spacing)? {
            let p = collider.local.transform_point(p);
            out.push([p.x as f32, p.y as f32, p.z as f32]);
        }
    }
    Ok(out)
}

/// Couples [`crate::sph::SphSimulation`] rigid bodies to [`RigidWorld`] bodies:
/// body `i` of the simulation follows `bodies[i]`. Under the DFSPH solver
/// each fluid substep of [`Self::step`] is one [`RigidWorld::begin_coupled_step`]
/// of the world, which solves the world's step, its contacts and joints
/// included, under the fluid's impulse whenever the density solve asks
/// (see [`crate::sph::SphSimulation::step_coupled`]); the fluid moves the
/// bodies on the world's answers and its prediction from them, and the
/// world commits the last answer. Under
/// WCSPH the fluid runs on the bodies' current state and the world then
/// steps once under the mean fluid wrench.
#[cfg(feature = "gpu")]
#[derive(Clone, Debug)]
pub struct SphRigid {
    pub bodies: Vec<BodyHandle>,
}

#[cfg(feature = "gpu")]
impl SphRigid {
    /// Fluid-side bodies sampled from the colliders of `bodies` at `spacing`, at their current state.
    pub fn sample(
        world: &RigidWorld,
        bodies: Vec<BodyHandle>,
        spacing: Real,
    ) -> Result<(Self, Vec<crate::sph::SphRigidBody>)> {
        let coupled = Self { bodies };
        let samples = coupled
            .bodies
            .iter()
            .map(|&b| {
                let mut body =
                    crate::sph::SphRigidBody::new(body_fluid_samples(world, b, spacing)?);
                set_fluid_body(&mut body, &body_state(world, b)?);
                Ok(body)
            })
            .collect::<Result<_>>()?;
        Ok((coupled, samples))
    }

    /// Copy every body's pose and velocity into the simulation.
    pub fn sync(&self, world: &RigidWorld, sim: &mut crate::sph::SphSimulation) -> Result<()> {
        if sim.body_count() != self.bodies.len() {
            return Err(invalid(
                "simulation and coupling disagree on the body count",
            ));
        }
        for (i, &body) in self.bodies.iter().enumerate() {
            set_fluid_body(sim.body_mut(i), &body_state(world, body)?);
        }
        Ok(())
    }

    /// `substeps` fluid substeps of `dt` with the world; returns the mean
    /// fluid wrench on each body over them.
    pub fn step(
        &self,
        world: &mut RigidWorld,
        sim: &mut crate::sph::SphSimulation,
        engine: &crate::compute::Engine,
        dt: f32,
        substeps: u32,
    ) -> Result<Vec<crate::sph::SphWrench>> {
        if matches!(sim.pressure_solver(), crate::sph::PressureSolver::Dfsph(_)) {
            return self.step_coupled(world, sim, engine, dt, substeps);
        }
        self.sync(world, sim)?;
        let wrenches = sim.step_fsi(engine, dt, substeps)?;
        for (&body, w) in self.bodies.iter().zip(&wrenches) {
            add_wrench(world, body, w.force, w.torque)?;
        }
        world.step(dt as Real * substeps as Real)?;
        for (&body, w) in self.bodies.iter().zip(&wrenches) {
            add_wrench(world, body, -w.force, -w.torque)?;
        }
        Ok(wrenches)
    }

    /// [`Self::step`] under DFSPH: one coupled world step per fluid substep.
    fn step_coupled(
        &self,
        world: &mut RigidWorld,
        sim: &mut crate::sph::SphSimulation,
        engine: &crate::compute::Engine,
        dt: f32,
        substeps: u32,
    ) -> Result<Vec<crate::sph::SphWrench>> {
        let mut mean = vec![crate::sph::SphWrench::default(); self.bodies.len()];
        for _ in 0..substeps {
            self.sync(world, sim)?;
            let mut held = Vec::with_capacity(self.bodies.len());
            let mut pushed = Vec::new();
            for (i, &body) in self.bodies.iter().enumerate() {
                let desc = world
                    .scene
                    .body(body)
                    .ok_or_else(|| invalid("unknown coupled body"))?;
                held.push(world.scene.body_velocity(body)?);
                if desc.enabled && desc.kind == molla_sim::runtime::BodyKind::Dynamic {
                    pushed.push(i);
                }
            }
            let handles: Vec<_> = pushed.iter().map(|&i| self.bodies[i]).collect();
            let mut step = world.begin_coupled_step(Real::from(dt), &handles)?;
            let wrenches = sim.step_coupled(engine, dt, &mut |impulses| {
                let mine: Vec<_> = pushed.iter().map(|&i| impulses[i]).collect();
                let mut twists = held.clone();
                for (&i, &t) in pushed.iter().zip(step.solve(&mine)?) {
                    twists[i] = t;
                }
                Ok(twists)
            })?;
            step.commit()?;
            for (m, w) in mean.iter_mut().zip(&wrenches) {
                m.force += w.force / Real::from(substeps);
                m.torque += w.torque / Real::from(substeps);
            }
        }
        Ok(mean)
    }
}

#[cfg(feature = "gpu")]
fn set_fluid_body(body: &mut crate::sph::SphRigidBody, state: &BodyState) {
    body.pose = state.pose;
    body.com = state.com();
    body.linear_velocity = state.linear_velocity;
    body.angular_velocity = state.angular_velocity;
    body.inverse_mass = state.inverse_mass;
    body.inverse_inertia = state.inverse_inertia;
}

/// Area of `geometry` projected on the plane normal to the unit `direction`,
/// both in the collider frame.
pub fn projected_area(geometry: &ColliderGeometry, direction: Vec3) -> Result<Real> {
    let pi = std::f64::consts::PI;
    let axial = |radius: Real, half_height: Real, capped: bool| {
        let side = (1.0 - direction.y * direction.y).max(0.0).sqrt();
        let caps = if capped {
            pi * radius * radius
        } else {
            direction.y.abs() * pi * radius * radius
        };
        caps + side * 4.0 * radius * half_height
    };
    Ok(match geometry {
        ColliderGeometry::Ball { radius } => pi * radius * radius,
        ColliderGeometry::Cuboid { half_extents: h } => {
            4.0 * (direction.x.abs() * h.y * h.z
                + direction.y.abs() * h.x * h.z
                + direction.z.abs() * h.x * h.y)
        }
        ColliderGeometry::Capsule {
            half_height,
            radius,
        } => axial(*radius, *half_height, true),
        ColliderGeometry::CapsuleEndpoints { a, b, radius } => {
            let along = geometry.geometry_transform()?.rotation.inverse() * direction;
            let side = (1.0 - along.y * along.y).max(0.0).sqrt();
            pi * radius * radius + side * 2.0 * radius * a.distance(*b)
        }
        ColliderGeometry::Cylinder {
            half_height,
            radius,
        } => axial(*radius, *half_height, false),
        ColliderGeometry::RoundCylinder {
            half_height,
            radius,
            border_radius,
        } => axial(radius + border_radius, half_height + border_radius, false),
        ColliderGeometry::Ellipsoid { half_axes: h } => {
            let scaled = Vec3::new(
                h.y * h.z * direction.x,
                h.x * h.z * direction.y,
                h.x * h.y * direction.z,
            );
            pi * scaled.length()
        }
        ColliderGeometry::Cone {
            half_height,
            radius,
        } => {
            let along = radius * direction.y.abs();
            let apex = 2.0 * half_height * (1.0 - direction.y * direction.y).max(0.0).sqrt();
            if apex <= along {
                pi * radius * along
            } else {
                let wedge = (apex * apex - along * along).sqrt() * radius;
                pi * radius * along + wedge - radius * along * (along / apex).acos()
            }
        }
        _ => {
            return Err(invalid(
                "air drag supports ball, cuboid, capsule, cylinder, ellipsoid and cone colliders",
            ));
        }
    })
}

/// Drag force on a body at `point`; the air receives `-force` there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DragLoad {
    pub body: BodyHandle,
    pub point: Vec3,
    pub force: Vec3,
}

/// Quadratic air drag `F = rho Cd A |u| u / 2` on every collider of `bodies`,
/// with `u` the air velocity relative to the collider centre and `A` the
/// area projected across `u`. Air velocity is sampled at [`Self::sample_points`].
#[derive(Clone, Debug)]
pub struct AirDrag {
    pub bodies: Vec<BodyHandle>,
    pub coefficient: Real,
}

impl AirDrag {
    fn colliders(&self, world: &RigidWorld) -> Result<Vec<(BodyHandle, BodyState, BodyCollider)>> {
        let mut out = Vec::new();
        for &body in &self.bodies {
            let state = body_state(world, body)?;
            for collider in body_colliders(world, body)? {
                out.push((body, state, collider));
            }
        }
        Ok(out)
    }

    /// World centre of every collider, in the order [`Self::loads`] expects air velocities.
    pub fn sample_points(&self, world: &RigidWorld) -> Result<Vec<Vec3>> {
        Ok(self
            .colliders(world)?
            .iter()
            .map(|(_, state, c)| state.pose.transform_point(c.local.position))
            .collect())
    }

    /// Drag on each collider over a step of `dt`, given the air velocity at each sample point.
    /// The force is semi-implicit in the body's own velocity, so light bodies do not overshoot.
    pub fn loads(
        &self,
        world: &RigidWorld,
        air: &[Vec3],
        density: Real,
        dt: Real,
    ) -> Result<Vec<DragLoad>> {
        let colliders = self.colliders(world)?;
        if air.len() != colliders.len() {
            return Err(invalid("one air velocity per collider is required"));
        }
        if !(density >= 0.0 && self.coefficient >= 0.0 && dt > 0.0) {
            return Err(invalid("drag needs non-negative density and coefficient"));
        }
        let mut loads = Vec::with_capacity(air.len());
        for ((body, state, collider), wind) in colliders.iter().zip(air) {
            let point = state.pose.transform_point(collider.local.position);
            let relative = *wind - state.velocity_at(point);
            let speed = relative.length();
            if !speed.is_finite() {
                return Err(invalid("non-finite air velocity"));
            }
            let mut force = Vec3::ZERO;
            if speed > 0.0 {
                let local =
                    (state.pose.rotation * collider.local.rotation).inverse() * (relative / speed);
                let gain = 0.5
                    * density
                    * self.coefficient
                    * projected_area(&collider.geometry, local)?
                    * speed;
                force = relative * gain / (1.0 + dt * gain * state.inverse_mass);
            }
            loads.push(DragLoad {
                body: *body,
                point,
                force,
            });
        }
        Ok(loads)
    }

    /// Step the world by `dt` under the drag of `air`, then deposit the
    /// reactions inside the grid of `reactions`, if given.
    pub fn step(
        &self,
        world: &mut RigidWorld,
        air: &[Vec3],
        density: Real,
        dt: Real,
        reactions: Option<&mut crate::airflow::AirForces>,
    ) -> Result<Vec<DragLoad>> {
        let loads = self.loads(world, air, density, dt)?;
        let mut wrenches = Vec::with_capacity(self.bodies.len());
        for &body in &self.bodies {
            let com = body_state(world, body)?.com();
            let (force, torque) = loads
                .iter()
                .filter(|l| l.body == body)
                .fold((Vec3::ZERO, Vec3::ZERO), |(f, t), l| {
                    (f + l.force, t + (l.point - com).cross(l.force))
                });
            add_wrench(world, body, force, torque)?;
            wrenches.push((body, force, torque));
        }
        world.step(dt)?;
        for (body, force, torque) in wrenches {
            add_wrench(world, body, -force, -torque)?;
        }
        if let Some(reactions) = reactions {
            for load in &loads {
                if reactions.covers(load.point) {
                    reactions.add(load.point, -load.force)?;
                }
            }
        }
        Ok(loads)
    }
}
