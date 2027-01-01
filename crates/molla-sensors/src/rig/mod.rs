//! A sensor rig evaluated on the physics state: MuJoCo's sensor list on molla's model.
//!
//! A [`SensorRig`] holds sensors added with [`SensorRig::add`] and evaluates
//! all of them from one [`PhysicsFrame`] (model, state, contacts with forces,
//! actuator forces, a ray caster). Each sensor writes `dim` numbers into one
//! flat array, like MuJoCo's `sensordata`, after its noise, sampling period and
//! delay ([`crate::noise`]); [`SensorRig::truth`] keeps the noise-free values.

mod bodies;
mod contact;
mod eval;
mod frame;
mod geom;

pub use bodies::specific_force;
pub use frame::{ContactSample, PhysicsFrame};

use molla_core::{BodyId, Error, JointId, Result, ShapeId};
use molla_math::{Quat, Real, Transform, Vec3};
use molla_sim::{JointType, Model};

use crate::noise::{Channel, Noise, SensorRng, Timing};

/// A frame bolted to a body, where most sensors sit (MuJoCo puts them on sites).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mount {
    pub body: BodyId,
    /// Pose in the body frame.
    pub local: Transform,
}

impl Mount {
    pub fn new(body: BodyId, local: Transform) -> Self {
        Self { body, local }
    }

    pub fn at(body: BodyId, position: Vec3) -> Self {
        Self::new(body, Transform::from_translation(position))
    }
}

/// Object whose spatial frame a frame sensor reads (MuJoCo `objtype`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FrameRef {
    /// Inertial frame: centre of mass with the body's orientation.
    Body(BodyId),
    /// Body frame.
    XBody(BodyId),
    /// Collision shape frame.
    Shape(ShapeId),
    Mount(Mount),
}

/// Which contacts a contact sensor matches on one side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ContactMatch {
    Any,
    /// Static geometry with no body.
    World,
    Shape(ShapeId),
    Body(BodyId),
    /// The body and all its descendants.
    Subtree(BodyId),
}

/// Fields a contact sensor writes per slot, in this order (MuJoCo `data`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContactData(pub u16);

impl ContactData {
    pub const FOUND: Self = Self(1);
    pub const FORCE: Self = Self(1 << 1);
    pub const TORQUE: Self = Self(1 << 2);
    pub const DIST: Self = Self(1 << 3);
    pub const POS: Self = Self(1 << 4);
    pub const NORMAL: Self = Self(1 << 5);
    pub const TANGENT: Self = Self(1 << 6);
    pub const LINVEL: Self = Self(1 << 7);
    pub const ANGVEL: Self = Self(1 << 8);
    const WIDTHS: [usize; 9] = [1, 3, 3, 1, 3, 3, 3, 3, 3];

    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Numbers per slot.
    pub fn width(self) -> usize {
        (0..9)
            .filter(|&i| self.0 & (1 << i) != 0)
            .map(|i| Self::WIDTHS[i])
            .sum()
    }
}

impl std::ops::BitOr for ContactData {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

/// How a contact sensor picks its slots (MuJoCo `reduce`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContactReduce {
    /// First matches in contact order.
    None,
    /// Smallest signed distance first.
    MinDist,
    /// Largest force first.
    MaxForce,
    /// One synthetic contact carrying the net wrench at the force-weighted centroid.
    NetForce,
}

/// One side of a geom distance sensor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GeomSet {
    Shape(ShapeId),
    /// Closest pair over all the body's shapes.
    Body(BodyId),
}

/// Pinhole camera for `CamProjection`; it looks down its mount's -Z with +Y up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub mount: Mount,
    /// Vertical field of view in radians.
    pub fovy: Real,
    pub width: u32,
    pub height: u32,
}

/// Volume in body coordinates where a touch sensor counts contacts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Zone {
    Sphere { center: Vec3, radius: Real },
    Box { pose: Transform, half_extents: Vec3 },
}

/// One drive axis: `axis` is the DOF index inside `joint`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Actuator {
    pub joint: JointId,
    pub axis: usize,
}

/// What a sensor measures; sizes and frames follow MuJoCo's sensor elements.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SensorKind {
    /// Sum of normal contact forces on the body (inside `zone` when given). 1
    Touch { body: BodyId, zone: Option<Zone> },
    /// Fixed-size slots of matched contacts. `num * data.width()`
    Contact {
        first: ContactMatch,
        second: ContactMatch,
        num: usize,
        data: ContactData,
        reduce: ContactReduce,
    },
    /// Newton force-matrix entry on `sensing` from `counterpart`: total force,
    /// friction force (world axes) and force-weighted contact position. 9
    ContactForce {
        sensing: ContactMatch,
        counterpart: ContactMatch,
    },
    /// Linear acceleration minus gravity, mount axes. 3
    Accelerometer(Mount),
    /// Linear velocity, mount axes. 3
    Velocimeter(Mount),
    /// Angular velocity, mount axes. 3
    Gyro(Mount),
    /// Force from the parent body on the mount's body subtree, mount axes. 3
    Force(Mount),
    /// Torque from the parent about the mount origin, mount axes. 3
    Torque(Mount),
    /// The rig's magnetic field, mount axes. 3
    Magnetometer(Mount),
    /// Distance along the mount's +Z to the nearest shape of another body, -1 on a miss. 1
    Rangefinder(Mount),
    /// Pixel coordinates of the target origin in the camera image. 2
    CamProjection { target: FrameRef, camera: Camera },
    /// Joint coordinates (quaternions as x, y, z, w). coord count
    JointPos(JointId),
    /// Joint velocities. dof count
    JointVel(JointId),
    /// Ball joint quaternion (x, y, z, w). 4
    BallQuat(JointId),
    /// Ball joint angular velocity. 3
    BallAngVel(JointId),
    /// Signed distance past an active scalar limit, 0 when inactive. 1
    JointLimitPos(JointId),
    /// Velocity into an active scalar limit's constraint, 0 when inactive. 1
    JointLimitVel(JointId),
    /// Force of an active scalar limit, 0 when inactive. 1
    JointLimitFrc(JointId),
    /// Drive axis coordinate. 1
    ActuatorPos(Actuator),
    /// Drive axis velocity. 1
    ActuatorVel(Actuator),
    /// Drive axis force. 1
    ActuatorFrc(Actuator),
    /// Generalized actuator force on every DOF of the joint. dof count
    JointActuatorFrc(JointId),
    /// Position, in world or in `reference`. 3
    FramePos {
        obj: FrameRef,
        reference: Option<FrameRef>,
    },
    /// Orientation (x, y, z, w). 4
    FrameQuat {
        obj: FrameRef,
        reference: Option<FrameRef>,
    },
    /// Unit X axis. 3
    FrameXAxis {
        obj: FrameRef,
        reference: Option<FrameRef>,
    },
    /// Unit Y axis. 3
    FrameYAxis {
        obj: FrameRef,
        reference: Option<FrameRef>,
    },
    /// Unit Z axis. 3
    FrameZAxis {
        obj: FrameRef,
        reference: Option<FrameRef>,
    },
    /// Linear velocity of the frame origin. 3
    FrameLinVel {
        obj: FrameRef,
        reference: Option<FrameRef>,
    },
    /// Angular velocity. 3
    FrameAngVel {
        obj: FrameRef,
        reference: Option<FrameRef>,
    },
    /// Linear acceleration of the frame origin minus gravity, world axes. 3
    FrameLinAcc(FrameRef),
    /// Angular acceleration, world axes. 3
    FrameAngAcc(FrameRef),
    /// Centre of mass of the body's subtree. 3
    SubtreeCom(BodyId),
    /// Velocity of the subtree's centre of mass. 3
    SubtreeLinVel(BodyId),
    /// Angular momentum of the subtree about its centre of mass. 3
    SubtreeAngMom(BodyId),
    /// Smallest signed distance between the two sets, capped at `cutoff`. 1
    Distance {
        a: GeomSet,
        b: GeomSet,
        cutoff: Real,
    },
    /// Unit normal of that distance from `a` to `b`, zero past `cutoff`. 3
    Normal {
        a: GeomSet,
        b: GeomSet,
        cutoff: Real,
    },
    /// Closest points on `a` then `b`, zero past `cutoff`. 6
    FromTo {
        a: GeomSet,
        b: GeomSet,
        cutoff: Real,
    },
    /// Gravitational and spring potential energy. 1
    EPotential,
    /// Kinetic energy of bodies and particles. 1
    EKinetic,
    /// Simulation time. 1
    Clock,
}

/// A sensor: what it measures plus its measurement error and timing.
#[derive(Clone, Debug, PartialEq)]
pub struct Sensor {
    pub kind: SensorKind,
    pub noise: Noise,
    pub timing: Timing,
    /// Positive values clamp the output magnitude (MuJoCo `cutoff`).
    pub cutoff: Real,
}

impl From<SensorKind> for Sensor {
    fn from(kind: SensorKind) -> Self {
        Self {
            kind,
            noise: Noise::default(),
            timing: Timing::default(),
            cutoff: 0.0,
        }
    }
}

impl Sensor {
    pub fn with_noise(mut self, noise: Noise) -> Self {
        self.noise = noise;
        self
    }

    pub fn with_timing(mut self, timing: Timing) -> Self {
        self.timing = timing;
        self
    }

    pub fn with_cutoff(mut self, cutoff: Real) -> Self {
        self.cutoff = cutoff;
        self
    }
}

/// Handle of a sensor in its rig.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SensorId(pub u32);

struct Slot {
    sensor: Sensor,
    adr: usize,
    dim: usize,
    channel: Channel,
}

/// Sensors evaluated together from one physics frame.
pub struct SensorRig {
    seed: u64,
    slots: Vec<Slot>,
    truth: Vec<Real>,
    data: Vec<Real>,
    topology: bodies::Topology,
    history: Option<bodies::History>,
    /// Magnetic field in world axes (MuJoCo's default).
    pub magnetic_field: Vec3,
    /// A scalar limit is active within this distance of its bound (MuJoCo `margin`).
    pub limit_margin: Real,
    /// Bodies and joints the rig was built for.
    body_count: usize,
    joint_count: usize,
    shape_count: usize,
}

impl SensorRig {
    /// An empty rig for `model`; `seed` drives every sensor's noise.
    pub fn new(model: &Model, seed: u64) -> Result<Self> {
        Ok(Self {
            seed,
            slots: Vec::new(),
            truth: Vec::new(),
            data: Vec::new(),
            topology: bodies::Topology::new(model)?,
            history: None,
            magnetic_field: Vec3::new(0.0, -0.5, 0.0),
            limit_margin: 1e-6,
            body_count: model.body_count,
            joint_count: model.joint_count,
            shape_count: model.shape_count,
        })
    }

    /// Adds a sensor after checking it against the model.
    pub fn add(&mut self, model: &Model, sensor: impl Into<Sensor>) -> Result<SensorId> {
        let sensor = sensor.into();
        self.check_model(model)?;
        let dim = self.dimension(model, &sensor.kind)?;
        if !sensor.cutoff.is_finite() || sensor.cutoff < 0.0 {
            return Err(Error::Build("sensor cutoff must be finite and >= 0".into()));
        }
        let cutoff = (sensor.cutoff > 0.0 && clamps(&sensor.kind)).then(|| {
            if matches!(sensor.kind, SensorKind::Touch { .. }) {
                (0.0, sensor.cutoff)
            } else {
                (-sensor.cutoff, sensor.cutoff)
            }
        });
        let index = self.slots.len();
        let channel = Channel::new(
            dim,
            sensor.noise.clone(),
            sensor.timing,
            cutoff,
            SensorRng::stream(self.seed, index as u64),
        )?;
        let adr = self.data.len();
        self.data.resize(adr + dim, 0.0);
        self.truth.resize(adr + dim, 0.0);
        self.slots.push(Slot {
            sensor,
            adr,
            dim,
            channel,
        });
        Ok(SensorId(index as u32))
    }

    /// Adds one [`SensorKind::ContactForce`] per sensing/counterpart pair; rows follow `sensing`.
    pub fn add_contact_matrix(
        &mut self,
        model: &Model,
        sensing: &[ContactMatch],
        counterparts: &[ContactMatch],
    ) -> Result<Vec<Vec<SensorId>>> {
        sensing
            .iter()
            .map(|&s| {
                counterparts
                    .iter()
                    .map(|&c| {
                        self.add(
                            model,
                            SensorKind::ContactForce {
                                sensing: s,
                                counterpart: c,
                            },
                        )
                    })
                    .collect()
            })
            .collect()
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn sensor(&self, id: SensorId) -> Option<&Sensor> {
        self.slots.get(id.0 as usize).map(|s| &s.sensor)
    }

    /// Delivered reading of `id` (after noise and delay).
    pub fn read(&self, id: SensorId) -> &[Real] {
        let slot = &self.slots[id.0 as usize];
        &self.data[slot.adr..slot.adr + slot.dim]
    }

    /// Noise-free value of `id` at the latest evaluation.
    pub fn truth(&self, id: SensorId) -> &[Real] {
        let slot = &self.slots[id.0 as usize];
        &self.truth[slot.adr..slot.adr + slot.dim]
    }

    /// Reading of a three-component sensor as a vector.
    pub fn read_vec3(&self, id: SensorId) -> Vec3 {
        let v = self.read(id);
        Vec3::new(v[0], v[1], v[2])
    }

    /// Reading of a quaternion sensor.
    pub fn read_quat(&self, id: SensorId) -> Quat {
        let v = self.read(id);
        Quat::from_xyzw(v[0], v[1], v[2], v[3])
    }

    /// Whether `id` delivered a new sample at the latest evaluation.
    pub fn fresh(&self, id: SensorId) -> bool {
        self.slots[id.0 as usize].channel.fresh()
    }

    /// Whether `id` has delivered any sample yet.
    pub fn available(&self, id: SensorId) -> bool {
        self.slots[id.0 as usize].channel.available()
    }

    /// Every reading, concatenated in sensor order (MuJoCo `sensordata`).
    pub fn data(&self) -> &[Real] {
        &self.data
    }

    /// Current bias of `id` per component.
    pub fn bias(&self, id: SensorId) -> &[Real] {
        self.slots[id.0 as usize].channel.bias()
    }

    /// Forget the velocity history used for accelerations (after a teleport or reset).
    pub fn reset_history(&mut self) {
        self.history = None;
    }

    /// Evaluates every sensor on `frame`.
    pub fn evaluate(&mut self, mut frame: PhysicsFrame<'_>) -> Result<()> {
        self.check_model(frame.model)?;
        if !frame.time.is_finite() {
            return Err(Error::Solver("sensor time must be finite".into()));
        }
        let mut rays = frame.rays.take();
        self.topology = bodies::Topology::new(frame.model)?;
        let kin = bodies::Kinematics::new(
            frame.model,
            frame.state,
            frame.time,
            frame.body_acceleration,
            &mut self.history,
        )?;
        let mut ctx = eval::Context::new(
            &frame,
            &kin,
            &self.topology,
            self.magnetic_field,
            self.limit_margin,
        )?;
        for slot in &self.slots {
            let out = &mut self.truth[slot.adr..slot.adr + slot.dim];
            ctx.evaluate(&slot.sensor.kind, out, rays.as_deref_mut())?;
        }
        for slot in &mut self.slots {
            let truth = &self.truth[slot.adr..slot.adr + slot.dim];
            slot.channel.advance(frame.time, truth);
            self.data[slot.adr..slot.adr + slot.dim].copy_from_slice(slot.channel.output());
        }
        Ok(())
    }

    fn check_model(&self, model: &Model) -> Result<()> {
        if model.body_count != self.body_count
            || model.joint_count != self.joint_count
            || model.shape_count != self.shape_count
        {
            return Err(Error::Build(
                "sensor rig: the model's bodies, joints or shapes changed; rebuild the rig".into(),
            ));
        }
        Ok(())
    }

    fn dimension(&self, model: &Model, kind: &SensorKind) -> Result<usize> {
        use SensorKind as K;
        let body = |b: BodyId| -> Result<()> {
            if b.index() < model.body_count {
                Ok(())
            } else {
                Err(Error::Build(format!("sensor: no body {}", b.index())))
            }
        };
        let shape = |s: ShapeId| -> Result<()> {
            if s.index() < model.shape_count {
                Ok(())
            } else {
                Err(Error::Build(format!("sensor: no shape {}", s.index())))
            }
        };
        let joint = |j: JointId| -> Result<JointType> {
            if j.index() >= model.joint_count {
                return Err(Error::Build(format!("sensor: no joint {}", j.index())));
            }
            joint_type(model.joint_type.host()?[j.index()])
        };
        let frame_ref = |f: FrameRef| match f {
            FrameRef::Body(b) | FrameRef::XBody(b) => body(b),
            FrameRef::Shape(s) => shape(s),
            FrameRef::Mount(m) => mount(model, m),
        };
        let matcher = |m: ContactMatch| match m {
            ContactMatch::Shape(s) => shape(s),
            ContactMatch::Body(b) | ContactMatch::Subtree(b) => body(b),
            ContactMatch::Any | ContactMatch::World => Ok(()),
        };
        let geoms = |g: GeomSet| -> Result<()> {
            match g {
                GeomSet::Shape(s) => shape(s),
                GeomSet::Body(b) => {
                    body(b)?;
                    if self.topology.shapes_of(b).is_empty() {
                        Err(Error::Build("distance sensor body has no shapes".into()))
                    } else {
                        Ok(())
                    }
                }
            }
        };
        let cutoff = |c: Real| -> Result<()> {
            if c.is_finite() && c >= 0.0 {
                Ok(())
            } else {
                Err(Error::Build(
                    "distance cutoff must be finite and >= 0".into(),
                ))
            }
        };
        let scalar = |j: JointId| -> Result<()> {
            match joint(j)? {
                JointType::Revolute | JointType::Prismatic => Ok(()),
                _ => Err(Error::Build(
                    "joint limit sensors need a scalar joint".into(),
                )),
            }
        };
        let actuator = |a: Actuator| -> Result<()> {
            let (_, dofs) = joint(a.joint)?.coord_dof();
            if a.axis < dofs {
                Ok(())
            } else {
                Err(Error::Build("actuator axis outside its joint".into()))
            }
        };
        Ok(match *kind {
            K::Touch { body: b, zone } => {
                body(b)?;
                if let Some(zone) = zone {
                    check_zone(zone)?;
                }
                1
            }
            K::Contact {
                first,
                second,
                num,
                data,
                reduce,
            } => {
                matcher(first)?;
                matcher(second)?;
                if num == 0 || data.0 == 0 || data.0 >= 1 << 9 {
                    return Err(Error::Build("contact sensor needs num > 0 and data".into()));
                }
                if reduce == ContactReduce::NetForce
                    && (num != 1
                        || data.contains(ContactData::LINVEL)
                        || data.contains(ContactData::ANGVEL))
                {
                    return Err(Error::Build(
                        "netforce reduces to one contact without velocities".into(),
                    ));
                }
                num * data.width()
            }
            K::ContactForce {
                sensing,
                counterpart,
            } => {
                matcher(sensing)?;
                matcher(counterpart)?;
                if sensing == ContactMatch::Any {
                    return Err(Error::Build("contact force needs a sensing object".into()));
                }
                9
            }
            K::Accelerometer(m)
            | K::Velocimeter(m)
            | K::Gyro(m)
            | K::Force(m)
            | K::Torque(m)
            | K::Magnetometer(m) => {
                mount(model, m)?;
                3
            }
            K::Rangefinder(m) => {
                mount(model, m)?;
                1
            }
            K::CamProjection { target, camera } => {
                frame_ref(target)?;
                mount(model, camera.mount)?;
                if !(camera.fovy > 0.0 && camera.fovy < std::f64::consts::PI)
                    || camera.width == 0
                    || camera.height == 0
                {
                    return Err(Error::Build(
                        "camera needs a fovy in (0, pi) and pixels".into(),
                    ));
                }
                2
            }
            K::JointPos(j) => nonzero(joint(j)?.coord_count())?,
            K::JointVel(j) | K::JointActuatorFrc(j) => nonzero(joint(j)?.dof_count())?,
            K::BallQuat(j) | K::BallAngVel(j) => {
                if joint(j)? != JointType::Ball {
                    return Err(Error::Build("ball sensors need a ball joint".into()));
                }
                if matches!(kind, K::BallQuat(_)) { 4 } else { 3 }
            }
            K::JointLimitPos(j) | K::JointLimitVel(j) | K::JointLimitFrc(j) => {
                scalar(j)?;
                1
            }
            K::ActuatorPos(a) | K::ActuatorVel(a) | K::ActuatorFrc(a) => {
                actuator(a)?;
                1
            }
            K::FramePos { obj, reference }
            | K::FrameXAxis { obj, reference }
            | K::FrameYAxis { obj, reference }
            | K::FrameZAxis { obj, reference }
            | K::FrameLinVel { obj, reference }
            | K::FrameAngVel { obj, reference } => {
                frame_ref(obj)?;
                if let Some(r) = reference {
                    frame_ref(r)?;
                }
                3
            }
            K::FrameQuat { obj, reference } => {
                frame_ref(obj)?;
                if let Some(r) = reference {
                    frame_ref(r)?;
                }
                4
            }
            K::FrameLinAcc(f) | K::FrameAngAcc(f) => {
                frame_ref(f)?;
                3
            }
            K::SubtreeCom(b) | K::SubtreeLinVel(b) | K::SubtreeAngMom(b) => {
                body(b)?;
                3
            }
            K::Distance { a, b, cutoff: c } => {
                geoms(a)?;
                geoms(b)?;
                cutoff(c)?;
                1
            }
            K::Normal { a, b, cutoff: c } => {
                geoms(a)?;
                geoms(b)?;
                cutoff(c)?;
                3
            }
            K::FromTo { a, b, cutoff: c } => {
                geoms(a)?;
                geoms(b)?;
                cutoff(c)?;
                6
            }
            K::EPotential | K::EKinetic | K::Clock => 1,
        })
    }
}

fn nonzero(n: usize) -> Result<usize> {
    if n == 0 {
        Err(Error::Build("sensor on a joint without coordinates".into()))
    } else {
        Ok(n)
    }
}

fn mount(model: &Model, m: Mount) -> Result<()> {
    if m.body.index() >= model.body_count {
        return Err(Error::Build(format!("sensor: no body {}", m.body.index())));
    }
    if !m.local.position.is_finite()
        || !m.local.rotation.is_finite()
        || (m.local.rotation.length_squared() - 1.0).abs() > 1e-6
    {
        return Err(Error::Build("sensor mount pose is invalid".into()));
    }
    Ok(())
}

fn check_zone(zone: Zone) -> Result<()> {
    let ok = match zone {
        Zone::Sphere { center, radius } => center.is_finite() && radius > 0.0,
        Zone::Box { pose, half_extents } => {
            pose.position.is_finite()
                && (pose.rotation.length_squared() - 1.0).abs() < 1e-6
                && half_extents.min_element() > 0.0
                && half_extents.is_finite()
        }
    };
    if ok {
        Ok(())
    } else {
        Err(Error::Build("touch zone is invalid".into()))
    }
}

/// Kinds whose components are plain reals that `cutoff` may clamp.
fn clamps(kind: &SensorKind) -> bool {
    !matches!(
        kind,
        SensorKind::Contact { .. }
            | SensorKind::BallQuat(_)
            | SensorKind::FrameQuat { .. }
            | SensorKind::FrameXAxis { .. }
            | SensorKind::FrameYAxis { .. }
            | SensorKind::FrameZAxis { .. }
            | SensorKind::JointPos(_)
            | SensorKind::Distance { .. }
            | SensorKind::Normal { .. }
            | SensorKind::FromTo { .. }
    )
}

pub(crate) fn joint_type(raw: u32) -> Result<JointType> {
    Ok(match raw {
        0 => JointType::Prismatic,
        1 => JointType::Revolute,
        2 => JointType::Ball,
        3 => JointType::Fixed,
        4 => JointType::Free,
        5 => JointType::Distance,
        6 => JointType::D6,
        7 => JointType::Cable,
        _ => return Err(Error::Build(format!("unknown joint type {raw}"))),
    })
}
