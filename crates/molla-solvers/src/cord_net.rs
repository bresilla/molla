//! Nets and lines of tension-only cords between point masses, coupled to a [`RigidWorld`].
//!
//! Every cord is a spring with a parallel damper that pulls when it is longer than its rest
//! length and does nothing when slack. Nodes touch round obstacles fixed to rigid bodies with a
//! penalty normal force and regularised Coulomb friction. The nodes advance by symplectic Euler
//! in substeps of the world step, and the bodies take the summed contact impulses about their
//! centres of mass, so nodes and bodies together keep their linear and angular momentum to
//! rounding.
//!
//! Lumped-parameter model of tether nets: Boonrath & Botta (2024), *Validation of Models for Net
//! Deployment and Capture Simulation with Experimental Data*, doi:10.2514/1.A35798.

use molla_core::{Error, Result};
use molla_math::{Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::runtime::BodyHandle;

use crate::rigid_world::RigidWorld;

/// Stiffness and damping of a cord, for a piece of any length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CordMaterial {
    /// Pull per unit strain (N).
    pub stiffness: Real,
    /// Pull per unit strain rate (N s).
    pub damping: Real,
    /// Mass per metre (kg/m).
    pub density: Real,
}

/// Contact of nodes with obstacles and of large nodes with the others.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CordContact {
    /// Normal stiffness (N/m).
    pub stiffness: Real,
    /// Damping of the normal motion as a share of the critical one for the mass of the node.
    pub damping_ratio: Real,
    pub friction: Real,
    /// Sliding speed at which friction reaches its Coulomb value (m/s).
    pub slip_speed: Real,
}

/// Round obstacle on a rigid body: capsules between two points in the body frame.
#[derive(Clone, Debug, PartialEq)]
pub struct CordObstacle {
    pub body: BodyHandle,
    pub capsules: Vec<(Vec3, Vec3, Real)>,
}

/// A cord between two nodes; its pull is `stiffness * (length - rest)` plus damping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cord {
    pub nodes: [usize; 2],
    pub rest: Real,
    /// Force per metre of stretch (N/m) and per stretching speed (N s/m).
    pub stiffness: Real,
    pub damping: Real,
}

#[derive(Clone, Debug)]
pub struct CordNet {
    pub contact: CordContact,
    pub obstacles: Vec<CordObstacle>,
    points: Vec<Vec3>,
    velocities: Vec<Vec3>,
    masses: Vec<Real>,
    radii: Vec<Real>,
    cords: Vec<Cord>,
    /// Nodes that also touch every other node, each with the nodes it is tied to.
    solid: Vec<(usize, Vec<usize>)>,
    forces: Vec<Vec3>,
}

/// Motion of an obstacle over one world step.
struct Moving {
    start: Transform,
    /// Centre of mass at the start of the step.
    centre: Vec3,
    velocity: SpatialVector,
    impulse: SpatialVector,
}

impl Moving {
    /// Pose after `t`, turning about the centre of mass.
    fn pose(&self, t: Real) -> Transform {
        let turn = Quat::from_scaled_axis(self.velocity.angular * t);
        let arm = turn * (self.start.position - self.centre);
        Transform::new(
            self.centre + self.velocity.linear * t + arm,
            (turn * self.start.rotation).normalize(),
        )
    }

    fn velocity_at(&self, point: Vec3, t: Real) -> Vec3 {
        let centre = self.centre + self.velocity.linear * t;
        self.velocity.linear + self.velocity.angular.cross(point - centre)
    }
}

impl CordNet {
    pub fn new(contact: CordContact) -> Self {
        Self {
            contact,
            obstacles: Vec::new(),
            points: Vec::new(),
            velocities: Vec::new(),
            masses: Vec::new(),
            radii: Vec::new(),
            cords: Vec::new(),
            solid: Vec::new(),
            forces: Vec::new(),
        }
    }

    /// Add a node that carries `mass` besides the cords tied to it. A `solid` node touches the
    /// other nodes, the rest only touch obstacles.
    pub fn add_node(
        &mut self,
        at: Vec3,
        velocity: Vec3,
        mass: Real,
        radius: Real,
        solid: bool,
    ) -> Result<usize> {
        let valid = at.is_finite() && velocity.is_finite() && mass >= 0.0 && radius >= 0.0;
        if !valid || !mass.is_finite() || !radius.is_finite() {
            return Err(Error::Build("invalid cord node".into()));
        }
        let id = self.points.len();
        self.points.push(at);
        self.velocities.push(velocity);
        self.masses.push(mass);
        self.radii.push(radius);
        if solid {
            self.solid.push((id, Vec::new()));
        }
        Ok(id)
    }

    /// Tie nodes `a` and `b` with a cord of length `rest`, whose mass goes to both in halves.
    pub fn add_cord(
        &mut self,
        a: usize,
        b: usize,
        rest: Real,
        material: CordMaterial,
    ) -> Result<usize> {
        let CordMaterial {
            stiffness,
            damping,
            density,
        } = material;
        let numbers = [stiffness, damping, density];
        if a == b
            || a.max(b) >= self.points.len()
            || !(rest.is_finite() && rest > 0.0)
            || numbers.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(Error::Build("invalid cord".into()));
        }
        for node in [a, b] {
            self.masses[node] += 0.5 * density * rest;
        }
        for (solid, tied) in &mut self.solid {
            if [a, b].contains(solid) {
                tied.push(if a == *solid { b } else { a });
            }
        }
        self.cords.push(Cord {
            nodes: [a, b],
            rest,
            stiffness: stiffness / rest,
            damping: damping / rest,
        });
        Ok(self.cords.len() - 1)
    }

    /// Reel a cord in or out to a new rest length; its stiffness stays.
    pub fn set_rest(&mut self, cord: usize, rest: Real) -> Result<()> {
        if !rest.is_finite() || rest < 0.0 {
            return Err(Error::Build("invalid cord length".into()));
        }
        self.cords
            .get_mut(cord)
            .ok_or_else(|| Error::Build("unknown cord".into()))?
            .rest = rest;
        Ok(())
    }

    /// Give one node an impulse (N s).
    pub fn kick(&mut self, node: usize, impulse: Vec3) -> Result<()> {
        if node >= self.points.len() || !impulse.is_finite() {
            return Err(Error::Build("invalid cord node impulse".into()));
        }
        self.velocities[node] += impulse / self.masses[node];
        Ok(())
    }

    pub fn points(&self) -> &[Vec3] {
        &self.points
    }

    pub fn velocities(&self) -> &[Vec3] {
        &self.velocities
    }

    pub fn masses(&self) -> &[Real] {
        &self.masses
    }

    pub fn cords(&self) -> &[Cord] {
        &self.cords
    }

    pub fn mass(&self) -> Real {
        self.masses.iter().sum()
    }

    /// Pull of a cord now (N).
    pub fn pull(&self, cord: usize) -> Real {
        let cord = &self.cords[cord];
        tension(cord, &self.points, &self.velocities).length()
    }

    /// Linear momentum of the nodes and their angular momentum about the world origin.
    pub fn momentum(&self) -> SpatialVector {
        let mut total = SpatialVector::ZERO;
        for ((p, v), m) in self.points.iter().zip(&self.velocities).zip(&self.masses) {
            total.linear += *v * *m;
            total.angular += p.cross(*v * *m);
        }
        total
    }

    /// Kinetic energy of the nodes and elastic energy of the stretched cords (J).
    pub fn energy(&self) -> Real {
        let moving = self.velocities.iter().zip(&self.masses);
        let kinetic: Real = moving.map(|(v, m)| 0.5 * m * v.length_squared()).sum();
        let elastic: Real = self
            .cords
            .iter()
            .map(|c| {
                let length = self.points[c.nodes[0]].distance(self.points[c.nodes[1]]);
                0.5 * c.stiffness * (length - c.rest).max(0.0).powi(2)
            })
            .sum();
        kinetic + elastic
    }

    /// Fewest substeps with which a step of `dt` stays stable, by the largest rate that the cords,
    /// all taut, and one contact give a node.
    pub fn substeps_for(&self, dt: Real) -> usize {
        let mut sums = vec![[0.0; 2]; self.points.len()];
        for cord in &self.cords {
            for node in cord.nodes {
                sums[node][0] += 2.0 * cord.stiffness;
                sums[node][1] += 2.0 * cord.damping;
            }
        }
        let law = self.contact;
        let touching = !self.obstacles.is_empty() || !self.solid.is_empty();
        // The scheme is stable while h²k/m + 2hc/m <= 4; friction may use up to 1 of that.
        let room = if touching && law.friction > 0.0 {
            3.0
        } else {
            4.0
        };
        let mut fewest = 1.0_f64;
        for ([mut k, mut c], m) in sums.into_iter().zip(&self.masses) {
            if touching {
                k += law.stiffness;
                c += 2.0 * law.damping_ratio * (law.stiffness * m).sqrt();
            }
            let (k, c) = (k / m, c / m);
            fewest = fewest.max(dt * (c + (c * c + k * room).sqrt()) / room);
        }
        (fewest - 1e-9).ceil() as usize
    }

    /// Advance the net by `dt` in `substeps` and give the obstacles their contact impulses. The
    /// world itself is not stepped: call its `step` with the same `dt` afterwards.
    pub fn step(&mut self, world: &mut RigidWorld, dt: Real, substeps: usize) -> Result<()> {
        if self.masses.iter().any(|m| *m <= 0.0) {
            return Err(Error::Solver("cord node without mass".into()));
        }
        let needed = self.substeps_for(dt);
        if substeps < needed {
            return Err(Error::Solver(format!(
                "cord net needs at least {needed} substeps for a step of {dt} s, not {substeps}"
            )));
        }
        let mut moving = Vec::with_capacity(self.obstacles.len());
        for obstacle in &self.obstacles {
            moving.push(Moving {
                start: world.scene.body_pose(obstacle.body)?,
                centre: world.scene.body_world_com(obstacle.body)?,
                velocity: world.scene.body_velocity(obstacle.body)?,
                impulse: SpatialVector::ZERO,
            });
        }
        let h = dt / substeps as Real;
        for i in 0..substeps {
            self.forces.clear();
            self.forces.resize(self.points.len(), Vec3::ZERO);
            for cord in &self.cords {
                let pull = tension(cord, &self.points, &self.velocities);
                self.forces[cord.nodes[0]] += pull;
                self.forces[cord.nodes[1]] -= pull;
            }
            self.touch_nodes(h);
            self.touch_obstacles(&mut moving, h * i as Real, h);
            for (((p, v), m), f) in self
                .points
                .iter_mut()
                .zip(&mut self.velocities)
                .zip(&self.masses)
                .zip(&self.forces)
            {
                *v += *f * (h / *m);
                *p += *v * h;
            }
        }
        if self.points.iter().any(|p| !p.is_finite()) {
            return Err(Error::Solver("cord net lost a node".into()));
        }
        for (obstacle, moving) in self.obstacles.iter().zip(&moving) {
            world.apply_body_impulse(obstacle.body, moving.impulse)?;
        }
        Ok(())
    }

    /// Contact force on a node of mass `mass` at depth `depth`, moving at `slide` against the
    /// surface with normal `normal`.
    fn push(&self, mass: Real, depth: Real, normal: Vec3, slide: Vec3, h: Real) -> Vec3 {
        let law = self.contact;
        let closing = slide.dot(normal);
        let damping = 2.0 * law.damping_ratio * (law.stiffness * mass).sqrt();
        let press = (law.stiffness * depth - damping * closing).max(0.0);
        let along = slide - normal * closing;
        let speed = along.length().max(law.slip_speed);
        let grip = (law.friction * press / speed).min(0.5 * mass / h);
        normal * press - along * grip
    }

    fn touch_nodes(&mut self, h: Real) {
        for (a, tied) in &self.solid {
            let a = *a;
            for b in 0..self.points.len() {
                if a == b || (b < a && self.solid.iter().any(|(s, _)| *s == b)) {
                    continue;
                }
                let gap = self.points[a] - self.points[b];
                let reach = self.radii[a] + self.radii[b];
                let distance = gap.length();
                if distance >= reach || distance == 0.0 {
                    continue;
                }
                if tied.contains(&b) {
                    continue;
                }
                let slide = self.velocities[a] - self.velocities[b];
                let light = self.masses[a].min(self.masses[b]);
                let normal = gap / distance;
                let closing = normal * slide.dot(normal);
                let force = self.push(light, reach - distance, normal, closing, h);
                self.forces[a] += force;
                self.forces[b] -= force;
            }
        }
    }

    fn touch_obstacles(&mut self, moving: &mut [Moving], t: Real, h: Real) {
        for (obstacle, moving) in self.obstacles.iter().zip(moving) {
            let pose = moving.pose(t);
            for i in 0..self.points.len() {
                let point = self.points[i];
                let local = pose.inverse_transform_point(point);
                let nearest = obstacle
                    .capsules
                    .iter()
                    .map(|&(a, b, radius)| {
                        let along = b - a;
                        let s = (local - a).dot(along) / along.length_squared().max(1e-30);
                        let off = local - (a + along * s.clamp(0.0, 1.0));
                        (off.length() - radius, off)
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                let Some((distance, off)) = nearest else {
                    continue;
                };
                let depth = self.radii[i] - distance;
                if depth <= 0.0 {
                    continue;
                }
                let normal = pose.rotation * off.normalize_or(Vec3::Y);
                let slide = self.velocities[i] - moving.velocity_at(point, t);
                let force = self.push(self.masses[i], depth, normal, slide, h);
                self.forces[i] += force;
                moving.impulse.linear -= force * h;
                moving.impulse.angular -= (point - moving.centre).cross(force) * h;
            }
        }
    }
}

/// Pull of `cord` on its first node, towards the second.
fn tension(cord: &Cord, points: &[Vec3], velocities: &[Vec3]) -> Vec3 {
    let [a, b] = cord.nodes;
    let along = points[b] - points[a];
    let length = along.length();
    if length <= cord.rest || length == 0.0 {
        return Vec3::ZERO;
    }
    let rate = (velocities[b] - velocities[a]).dot(along) / length;
    let pull = cord.stiffness * (length - cord.rest) + cord.damping * rate;
    along * (pull.max(0.0) / length)
}
