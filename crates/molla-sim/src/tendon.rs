//! Fixed and spatial tendons (MuJoCo `tendon/fixed`, `tendon/spatial`).
//!
//! A fixed tendon is a linear combination of scalar joint coordinates. A
//! spatial tendon is the shortest path through a sequence of sites, wrapping
//! around spheres and cylinders on the way, with pulleys splitting the path
//! into branches whose lengths are divided by the pulley divisor.
//!
//! [`tendon_kinematics`] evaluates length, velocity and the Jacobian of one
//! tendon. The Jacobian is kept as a list of terms (joint dofs for fixed
//! tendons, body points with directions for spatial tendons) that a solver
//! projects onto its own generalized coordinates.

use molla_core::{BodyId, Error, JointId, Result, SiteId, TendonId, WorldId};
use molla_math::{Mat3, Real, Vec3};

use crate::kinematics::{GeneralizedForce, PointKinematics, joint_type_from_u32};
use crate::tendon_wrap::{WrapKind, wrap_span};
use crate::{JointType, Model, ModelBuilder, State};

/// One element of a spatial tendon path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TendonWaypoint {
    /// Path passes through the site origin.
    Site(SiteId),
    /// Wrap around a cylinder along the local Z axis of `center_site`.
    WrapCylinder {
        /// Site whose frame is the cylinder frame.
        center_site: SiteId,
        /// Cylinder radius (m).
        radius: Real,
        /// Optional site selecting the side of the wrap.
        side_site: Option<SiteId>,
    },
    /// Wrap around a sphere centred on `center_site`.
    WrapSphere {
        /// Site at the sphere centre.
        center_site: SiteId,
        /// Sphere radius (m).
        radius: Real,
        /// Optional site selecting the side of the wrap.
        side_site: Option<SiteId>,
    },
    /// Start a new branch; lengths after it are divided by `divisor`.
    Pulley {
        /// Branch divisor (positive).
        divisor: Real,
    },
}

/// Passive and limit properties shared by both tendon kinds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TendonProperties {
    /// Spring stiffness (N/m).
    pub stiffness: Real,
    /// Spring dead band `[low, high]`; the spring is slack inside it.
    /// A negative pair means "the length in the model's initial configuration".
    pub spring_length: [Real; 2],
    /// Viscous damping (N s/m).
    pub damping: Real,
    /// Dry friction loss (N), enforced by the constraint solver.
    pub frictionloss: Real,
    /// Armature: inertia added along the tendon (kg).
    pub armature: Real,
    /// Length limits `[low, high]`, enforced by the constraint solver.
    pub range: Option<[Real; 2]>,
    /// Limit margin (m).
    pub margin: Real,
}

impl Default for TendonProperties {
    fn default() -> Self {
        Self {
            stiffness: 0.0,
            spring_length: [-1.0, -1.0],
            damping: 0.0,
            frictionloss: 0.0,
            armature: 0.0,
            range: None,
            margin: 0.0,
        }
    }
}

macro_rules! tendon_builders {
    () => {
        /// Spring with rest length, stiffness and damping.
        #[must_use]
        pub fn with_spring(mut self, rest_length: Real, stiffness: Real, damping: Real) -> Self {
            self.properties.spring_length = [rest_length, rest_length];
            self.properties.stiffness = stiffness;
            self.properties.damping = damping;
            self
        }

        /// Spring that is slack between `low` and `high`.
        #[must_use]
        pub fn with_spring_band(mut self, low: Real, high: Real, stiffness: Real) -> Self {
            self.properties.spring_length = [low, high];
            self.properties.stiffness = stiffness;
            self
        }

        /// Viscous damping.
        #[must_use]
        pub fn with_damping(mut self, damping: Real) -> Self {
            self.properties.damping = damping;
            self
        }

        /// Length limits.
        #[must_use]
        pub fn with_limits(mut self, low: Real, high: Real) -> Self {
            self.properties.range = Some([low, high]);
            self
        }

        /// Limit margin.
        #[must_use]
        pub fn with_margin(mut self, margin: Real) -> Self {
            self.properties.margin = margin;
            self
        }

        /// Dry friction loss.
        #[must_use]
        pub fn with_frictionloss(mut self, frictionloss: Real) -> Self {
            self.properties.frictionloss = frictionloss;
            self
        }

        /// Armature.
        #[must_use]
        pub fn with_armature(mut self, armature: Real) -> Self {
            self.properties.armature = armature;
            self
        }
    };
}

/// Linear combination of joint coordinates: `L = Σ coef_i q_i`.
#[derive(Clone, Debug, PartialEq)]
pub struct FixedTendon {
    /// Unique tendon name.
    pub name: String,
    /// `(joint, coefficient)` pairs over revolute or prismatic joints.
    pub joints: Vec<(JointId, Real)>,
    /// World the tendon belongs to.
    pub world: WorldId,
    /// Passive and limit properties.
    pub properties: TendonProperties,
}

impl FixedTendon {
    /// Fixed tendon over `(joint, coefficient)` pairs.
    #[must_use]
    pub fn new(name: &str, joints: Vec<(JointId, Real)>, world: WorldId) -> Self {
        Self {
            name: name.to_owned(),
            joints,
            world,
            properties: TendonProperties::default(),
        }
    }

    tendon_builders!();
}

/// Path through sites with sphere and cylinder wraps and pulleys.
#[derive(Clone, Debug, PartialEq)]
pub struct SpatialTendon {
    /// Unique tendon name.
    pub name: String,
    /// Path elements in order.
    pub path: Vec<TendonWaypoint>,
    /// World the tendon belongs to.
    pub world: WorldId,
    /// Passive and limit properties.
    pub properties: TendonProperties,
}

impl SpatialTendon {
    /// Spatial tendon along `path`.
    #[must_use]
    pub fn new(name: &str, path: Vec<TendonWaypoint>, world: WorldId) -> Self {
        Self {
            name: name.to_owned(),
            path,
            world,
            properties: TendonProperties::default(),
        }
    }

    tendon_builders!();
}

/// A tendon of either kind.
#[derive(Clone, Debug, PartialEq)]
pub enum Tendon {
    /// Joint-space tendon.
    Fixed(FixedTendon),
    /// Site path tendon.
    Spatial(SpatialTendon),
}

impl Tendon {
    /// Tendon name.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Fixed(t) => &t.name,
            Self::Spatial(t) => &t.name,
        }
    }

    /// Passive and limit properties.
    #[must_use]
    pub fn properties(&self) -> &TendonProperties {
        match self {
            Self::Fixed(t) => &t.properties,
            Self::Spatial(t) => &t.properties,
        }
    }

    fn properties_mut(&mut self) -> &mut TendonProperties {
        match self {
            Self::Fixed(t) => &mut t.properties,
            Self::Spatial(t) => &mut t.properties,
        }
    }

    /// World the tendon belongs to.
    #[must_use]
    pub fn world(&self) -> WorldId {
        match self {
            Self::Fixed(t) => t.world,
            Self::Spatial(t) => t.world,
        }
    }
}

/// Length and rate of one tendon.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TendonState {
    /// Tendon length (m, or rad-weighted for fixed tendons).
    pub length: Real,
    /// Rate of change of the length.
    pub velocity: Real,
    /// Tendon force along increasing length (MuJoCo sign: tension is negative).
    pub force: Real,
}

/// One term of a tendon Jacobian.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TendonTerm {
    /// `dL/dq̇_dof = coef`.
    Dof {
        /// Model dof index.
        dof: usize,
        /// Coefficient.
        coef: Real,
    },
    /// `dL/dt += dir · v(point)` for `point` rigidly attached to `body`.
    Point {
        /// Body carrying the point (`NONE` is the world and contributes nothing).
        body: BodyId,
        /// World point.
        point: Vec3,
        /// World direction scaled by the branch weight.
        dir: Vec3,
    },
}

/// Surface arc of a wrapped span, for drawing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TendonArc {
    /// Wrap object shape.
    pub kind: WrapKind,
    /// Object centre (world).
    pub center: Vec3,
    /// Object orientation (cylinder axis is the third column).
    pub frame: Mat3,
    /// Object radius.
    pub radius: Real,
    /// Tangent point entering the arc.
    pub first: Vec3,
    /// Tangent point leaving the arc.
    pub second: Vec3,
}

/// Length, rate and Jacobian of one tendon at one state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TendonKinematics {
    /// Length of the tendon.
    pub length: Real,
    /// Rate of change of the length.
    pub velocity: Real,
    /// Jacobian terms.
    pub terms: Vec<TendonTerm>,
    /// Path polyline per branch: sites and tangent points (spatial tendons only).
    pub branches: Vec<Vec<Vec3>>,
    /// Wrapped arcs (spatial tendons only).
    pub arcs: Vec<TendonArc>,
}

impl TendonKinematics {
    /// Generalized force `Jᵀ f` of a tendon force `f` along increasing length.
    pub fn generalized_force(
        &self,
        kin: &PointKinematics<'_>,
        force: Real,
        out: &mut GeneralizedForce,
    ) {
        for term in &self.terms {
            match *term {
                TendonTerm::Dof { dof, coef } => out.joint[dof] += coef * force,
                TendonTerm::Point { body, point, dir } => {
                    kin.add_wrench(body, point, dir * force, Vec3::ZERO, out);
                }
            }
        }
    }

    /// Path sampled as a polyline with `per_arc` points along each wrapped arc.
    #[must_use]
    pub fn polyline(&self, per_arc: usize) -> Vec<Vec<Vec3>> {
        let mut out = Vec::with_capacity(self.branches.len());
        for branch in &self.branches {
            let mut line = Vec::with_capacity(branch.len());
            for (i, p) in branch.iter().enumerate() {
                if i > 0
                    && let Some(arc) = self
                        .arcs
                        .iter()
                        .find(|a| a.second == *p && a.first == branch[i - 1])
                {
                    for k in 1..per_arc.max(1) {
                        line.push(arc_point(arc, k as Real / per_arc.max(1) as Real));
                    }
                }
                line.push(*p);
            }
            out.push(line);
        }
        out
    }
}

fn arc_point(arc: &TendonArc, t: Real) -> Vec3 {
    let ft = arc.frame.transpose();
    let a = ft * (arc.first - arc.center);
    let b = ft * (arc.second - arc.center);
    match arc.kind {
        WrapKind::Cylinder => {
            let a0 = a.y.atan2(a.x);
            let mut d = b.y.atan2(b.x) - a0;
            if d > std::f64::consts::PI {
                d -= std::f64::consts::TAU;
            } else if d < -std::f64::consts::PI {
                d += std::f64::consts::TAU;
            }
            let ang = a0 + d * t;
            let local = Vec3::new(
                arc.radius * ang.cos(),
                arc.radius * ang.sin(),
                a.z + (b.z - a.z) * t,
            );
            arc.frame * local + arc.center
        }
        WrapKind::Sphere => {
            let (ua, ub) = (a.normalize(), b.normalize());
            let omega = ua.dot(ub).clamp(-1.0, 1.0).acos();
            let dir = if omega < 1e-9 {
                ua
            } else {
                (ua * ((1.0 - t) * omega).sin() + ub * (t * omega).sin()) / omega.sin()
            };
            arc.frame * (dir * arc.radius) + arc.center
        }
    }
}

impl ModelBuilder {
    /// Register a fixed tendon; joints are checked at build.
    pub fn add_fixed_tendon(&mut self, tendon: FixedTendon) -> Result<TendonId> {
        if tendon.joints.is_empty() {
            return Err(Error::Build(format!(
                "fixed tendon '{}' has no joints",
                tendon.name
            )));
        }
        if tendon.joints.iter().any(|(_, c)| !c.is_finite()) {
            return Err(Error::Build(format!(
                "fixed tendon '{}' has a non-finite coefficient",
                tendon.name
            )));
        }
        self.push_tendon(Tendon::Fixed(tendon))
    }

    /// Register a spatial tendon; the path grammar is checked here, sites at build.
    pub fn add_spatial_tendon(&mut self, tendon: SpatialTendon) -> Result<TendonId> {
        validate_path(&tendon)?;
        self.push_tendon(Tendon::Spatial(tendon))
    }

    fn push_tendon(&mut self, tendon: Tendon) -> Result<TendonId> {
        validate_properties(&tendon)?;
        if self.layer.tendons.iter().any(|t| t.name() == tendon.name()) {
            return Err(Error::Build(format!(
                "duplicate tendon '{}'",
                tendon.name()
            )));
        }
        self.layer.tendons.push(tendon);
        Ok(TendonId::from_index(self.layer.tendons.len() - 1))
    }
}

fn validate_properties(tendon: &Tendon) -> Result<()> {
    let p = tendon.properties();
    let bad = |m: &str| Err(Error::Build(format!("tendon '{}': {m}", tendon.name())));
    if !(p.stiffness >= 0.0 && p.damping >= 0.0 && p.frictionloss >= 0.0 && p.armature >= 0.0) {
        return bad("stiffness, damping, frictionloss and armature must be nonnegative");
    }
    if !p.margin.is_finite() || p.margin < 0.0 || !p.spring_length.iter().all(|v| v.is_finite()) {
        return bad("margin and spring length must be finite");
    }
    if p.spring_length[0] >= 0.0 && p.spring_length[1] < p.spring_length[0] {
        return bad("spring dead band must have low <= high");
    }
    if let Some([lo, hi]) = p.range
        && !(lo.is_finite() && hi.is_finite() && lo < hi)
    {
        return bad("limits must be finite with low < high");
    }
    Ok(())
}

fn validate_path(tendon: &SpatialTendon) -> Result<()> {
    let bad = |m: String| {
        Err(Error::Build(format!(
            "spatial tendon '{}': {m}",
            tendon.name
        )))
    };
    let path = &tendon.path;
    if path.len() < 2 {
        return bad("path needs at least two sites".into());
    }
    let is_site = |w: &TendonWaypoint| matches!(w, TendonWaypoint::Site(_));
    let is_wrap = |w: &TendonWaypoint| {
        matches!(
            w,
            TendonWaypoint::WrapCylinder { .. } | TendonWaypoint::WrapSphere { .. }
        )
    };
    if !is_site(&path[0]) || !is_site(&path[path.len() - 1]) {
        return bad("path must start and end at a site".into());
    }
    for (i, w) in path.iter().enumerate() {
        match *w {
            TendonWaypoint::Pulley { divisor } => {
                if !(divisor.is_finite() && divisor > 0.0) {
                    return bad(format!("pulley {i} divisor must be positive"));
                }
                if !is_site(&path[i + 1]) || !is_site(&path[i - 1]) {
                    return bad(format!("pulley {i} must sit between two sites"));
                }
            }
            TendonWaypoint::WrapCylinder { radius, .. }
            | TendonWaypoint::WrapSphere { radius, .. } => {
                if !(radius.is_finite() && radius > 0.0) {
                    return bad(format!("wrap {i} radius must be positive"));
                }
                if !is_site(&path[i - 1]) || !is_site(&path[i + 1]) {
                    return bad(format!("wrap {i} must sit between two sites"));
                }
            }
            TendonWaypoint::Site(_) => {}
        }
        if i > 0 && is_wrap(w) && is_wrap(&path[i - 1]) {
            return bad("consecutive wraps need a site between them".into());
        }
    }
    Ok(())
}

pub(crate) fn validate_tendons(model: &Model, tendons: &[Tendon]) -> Result<()> {
    let types = model.joint_type.host()?;
    let site_ok = |s: SiteId| s.index() < model.layer.sites.len();
    for tendon in tendons {
        let bad = |m: String| Err(Error::Build(format!("tendon '{}': {m}", tendon.name())));
        match tendon {
            Tendon::Fixed(t) => {
                for (j, _) in &t.joints {
                    if j.index() >= model.joint_count {
                        return bad(format!("unknown joint {}", j.0));
                    }
                    if !matches!(
                        joint_type_from_u32(types[j.index()]),
                        JointType::Revolute | JointType::Prismatic
                    ) {
                        return bad(format!("joint {} is not revolute or prismatic", j.0));
                    }
                }
            }
            Tendon::Spatial(t) => {
                for w in &t.path {
                    let sites = match *w {
                        TendonWaypoint::Site(s) => [Some(s), None],
                        TendonWaypoint::WrapCylinder {
                            center_site,
                            side_site,
                            ..
                        }
                        | TendonWaypoint::WrapSphere {
                            center_site,
                            side_site,
                            ..
                        } => [Some(center_site), side_site],
                        TendonWaypoint::Pulley { .. } => [None, None],
                    };
                    if let Some(s) = sites.into_iter().flatten().find(|s| !site_ok(*s)) {
                        return bad(format!("unknown site {}", s.0));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Resolve negative spring lengths to the tendon length at the model's initial state.
pub(crate) fn resolve_spring_lengths(model: &Model, tendons: &mut [Tendon]) -> Result<()> {
    if !tendons
        .iter()
        .any(|t| t.properties().spring_length[0] < 0.0)
    {
        return Ok(());
    }
    let mut state = model.state()?;
    crate::eval_fk(model, &mut state)?;
    let kin = PointKinematics::new(model, &state)?;
    for tendon in tendons.iter_mut() {
        if tendon.properties().spring_length[0] < 0.0 {
            let length = evaluate(model, &kin, tendon)?.length;
            tendon.properties_mut().spring_length = [length, length];
        }
    }
    Ok(())
}

impl Model {
    /// Tendons in id order.
    #[must_use]
    pub fn tendons(&self) -> &[Tendon] {
        &self.layer.tendons
    }

    /// Tendon by id.
    pub fn tendon(&self, id: TendonId) -> Result<&Tendon> {
        self.layer
            .tendons
            .get(id.index())
            .ok_or_else(|| Error::Solver(format!("unknown tendon {}", id.0)))
    }

    /// Id of the tendon called `name`.
    #[must_use]
    pub fn tendon_id(&self, name: &str) -> Option<TendonId> {
        self.layer
            .tendons
            .iter()
            .position(|t| t.name() == name)
            .map(TendonId::from_index)
    }
}

/// Length, velocity and Jacobian of `tendon` in `state`.
pub fn tendon_kinematics(
    model: &Model,
    state: &State,
    tendon: TendonId,
) -> Result<TendonKinematics> {
    let kin = PointKinematics::new(model, state)?;
    evaluate(model, &kin, model.tendon(tendon)?)
}

/// Kinematics of every tendon, in id order.
pub fn all_tendon_kinematics(
    model: &Model,
    kin: &PointKinematics<'_>,
) -> Result<Vec<TendonKinematics>> {
    model
        .layer
        .tendons
        .iter()
        .map(|t| evaluate(model, kin, t))
        .collect()
}

/// Kinematics of one tendon description against a borrowed kinematic view.
pub fn evaluate(
    model: &Model,
    kin: &PointKinematics<'_>,
    tendon: &Tendon,
) -> Result<TendonKinematics> {
    match tendon {
        Tendon::Fixed(t) => fixed(model, kin, t),
        Tendon::Spatial(t) => spatial(model, kin, t),
    }
}

fn fixed(model: &Model, kin: &PointKinematics<'_>, t: &FixedTendon) -> Result<TendonKinematics> {
    let coord = model.joint_coord_offset.host()?;
    let dof = model.joint_dof_offset.host()?;
    let (q, qd) = (kin.joint_q(), kin.joint_qd());
    let mut out = TendonKinematics::default();
    for &(j, coef) in &t.joints {
        let (c, v) = (coord[j.index()] as usize, dof[j.index()] as usize);
        out.length += coef * q[c];
        out.velocity += coef * qd[v];
        out.terms.push(TendonTerm::Dof { dof: v, coef });
    }
    Ok(out)
}

struct SitePoint {
    body: BodyId,
    pos: Vec3,
    frame: Mat3,
}

fn site_point(model: &Model, kin: &PointKinematics<'_>, site: SiteId) -> Result<SitePoint> {
    let s = model.site(site)?;
    let pose = kin.body_pose(s.body).compose(&s.local);
    Ok(SitePoint {
        body: s.body,
        pos: pose.position,
        frame: Mat3::from_quat(pose.rotation),
    })
}

/// Straight segment `a -> b`: adds both Jacobian terms, returns its length.
fn segment(out: &mut TendonKinematics, a: &SitePoint, b_body: BodyId, b: Vec3, w: Real) -> Real {
    let d = b - a.pos;
    let len = d.length();
    if len > 1e-15 {
        let dir = d / len * w;
        out.terms.push(TendonTerm::Point {
            body: b_body,
            point: b,
            dir,
        });
        out.terms.push(TendonTerm::Point {
            body: a.body,
            point: a.pos,
            dir: -dir,
        });
    }
    len
}

fn spatial(
    model: &Model,
    kin: &PointKinematics<'_>,
    t: &SpatialTendon,
) -> Result<TendonKinematics> {
    let mut out = TendonKinematics::default();
    let mut branch: Vec<Vec3> = Vec::new();
    let mut weight = 1.0;
    let path = &t.path;
    let mut j = 0;
    while j + 1 < path.len() {
        let (w0, w1) = (path[j], path[j + 1]);
        if let TendonWaypoint::Pulley { divisor } = w0 {
            if !branch.is_empty() {
                out.branches.push(std::mem::take(&mut branch));
            }
            weight = 1.0 / divisor;
            j += 1;
            continue;
        }
        if matches!(w1, TendonWaypoint::Pulley { .. }) {
            j += 1;
            continue;
        }
        let TendonWaypoint::Site(s0) = w0 else {
            return Err(Error::Solver(format!(
                "spatial tendon '{}': malformed path",
                t.name
            )));
        };
        let p0 = site_point(model, kin, s0)?;
        if branch.is_empty() {
            branch.push(p0.pos);
        }
        let wrap = match w1 {
            TendonWaypoint::WrapCylinder {
                center_site,
                radius,
                side_site,
            } => Some((WrapKind::Cylinder, center_site, radius, side_site)),
            TendonWaypoint::WrapSphere {
                center_site,
                radius,
                side_site,
            } => Some((WrapKind::Sphere, center_site, radius, side_site)),
            _ => None,
        };
        let next = if wrap.is_some() { path[j + 2] } else { w1 };
        let TendonWaypoint::Site(s1) = next else {
            return Err(Error::Solver(format!(
                "spatial tendon '{}': malformed path",
                t.name
            )));
        };
        let p1 = site_point(model, kin, s1)?;
        let mut wrapped = None;
        if let Some((kind, center, radius, side)) = wrap {
            let c = site_point(model, kin, center)?;
            let side_pos = match side {
                Some(s) => Some(site_point(model, kin, s)?.pos),
                None => None,
            };
            if let Some(w) = wrap_span(p0.pos, p1.pos, c.pos, c.frame, radius, kind, side_pos) {
                wrapped = Some((w, c, kind, radius));
            }
        }
        match wrapped {
            None => {
                out.length += segment(&mut out, &p0, p1.body, p1.pos, weight) * weight;
            }
            Some((w, c, kind, radius)) => {
                let l0 = segment(&mut out, &p0, c.body, w.first, weight);
                let second = SitePoint {
                    body: c.body,
                    pos: w.second,
                    frame: c.frame,
                };
                let l1 = segment(&mut out, &second, p1.body, p1.pos, weight);
                out.length += (l0 + w.length + l1) * weight;
                branch.push(w.first);
                branch.push(w.second);
                out.arcs.push(TendonArc {
                    kind,
                    center: c.pos,
                    frame: c.frame,
                    radius,
                    first: w.first,
                    second: w.second,
                });
            }
        }
        branch.push(p1.pos);
        j += if wrap.is_some() { 2 } else { 1 };
    }
    if !branch.is_empty() {
        out.branches.push(branch);
    }
    out.velocity = out
        .terms
        .iter()
        .map(|term| match *term {
            TendonTerm::Point { body, point, dir } => dir.dot(kin.point_velocity(body, point)),
            TendonTerm::Dof { .. } => 0.0,
        })
        .sum();
    Ok(out)
}
