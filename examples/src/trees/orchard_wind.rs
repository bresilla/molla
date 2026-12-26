use crate::harness::prelude::*;
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointBreakLimits, JointMotor};
use molla_solvers::airflow::{AirConfig, CylinderDrag, Grid};
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "orchard_wind",
    about: "Wind bends five young apple trees; when it drops, they whip back and throw off their fruit.",
    look_for: "the trees bow one after another as the front passes and hold their apples; where the wind drops, each tree whips back and its ripe apples tear off and fall; then the wood of each tree shivers at 3 to 4 Hz, as its stiffness and mass give, while the apples left on it swing slower on their stems.",
    view: View::Orbit {
        start: camera([0.0, 1.15, 0.0], 9.4, 0.34, 0.08),
        rate: -0.022,
    },
    seconds: 19.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const DT: f64 = 1.0 / 480.0;
const TREES: usize = 5;
const SPACING: f64 = 2.15;
/// Bending modulus and density of green apple wood.
const MODULUS: f64 = 8.0e9;
const WOOD: f64 = 850.0;
const DAMPING: f64 = 0.03;
const APPLE_RADIUS: f64 = 0.045;
const APPLE_MASS: f64 = 0.19;
const STEM: f64 = 0.03;
const APPLES: usize = 7;
/// Upwind arrival time of the front at the origin, its speed, and when the wind stops there.
const ARRIVE: f64 = 2.0;
const FRONT_SPEED: f64 = 6.0;
const STOP: f64 = 12.0;
/// Time in which the wind dies.
const LULL: f64 = 0.15;
const MEAN: f64 = 10.0;
const PEAK: f64 = 7.0;
const GUST_PERIOD: f64 = 2.6;
/// Calm time before the free sway is timed.
const REST: f64 = 0.15;
/// Time over which the free sway is watched.
const WATCH: f64 = 4.0;
/// Lowest and highest frequency searched for the sway.
const BAND: [f64; 2] = [0.3, 20.0];
/// Height at which the speed of a falling apple is taken.
const LANDED: f64 = 0.25;
const TRACERS: usize = 90;
const APPLE: Color32 = Color32::from_rgb(214, 52, 44);

struct Segment {
    body: BodyHandle,
    joint: JointHandle,
    /// Point of its joint when built.
    base: Vec3,
    parent: Option<usize>,
    length: f64,
    radius: f64,
    mass: f64,
    inertia: Vec3,
    stiffness: f64,
    /// Drag area of the leaves on this segment.
    leaves: f64,
    apple: bool,
    stem_limit: f64,
}

/// Sway mode of one tree along the wind and the free oscillation measured along it.
struct Sway {
    frequency: f64,
    /// Frequency of the matching mode across the wind.
    across: f64,
    /// Apples on the tree when the watch began.
    hanging: usize,
    /// Position of the trunk top along the wind at every step watched.
    track: Vec<f64>,
    measured: Option<f64>,
}

struct Tree {
    segments: Vec<Segment>,
    /// Topmost trunk segment.
    top: usize,
    /// Pose of every segment at rest in still air.
    rest: Vec<Transform>,
    sway: Option<Sway>,
}

struct Fall {
    tree: usize,
    apple: usize,
    /// Position and velocity of a lone apple falling through the same wind.
    lone: (Vec3, Vec3),
    /// Whether anything touched the apple on its way down.
    touched: bool,
    /// Speed just above the ground, and that of the lone apple.
    landing: Option<[f64; 2]>,
}

struct Orchard {
    world: RigidWorld,
    trees: Vec<Tree>,
    air: AirConfig,
    time: f64,
    falls: Vec<Fall>,
    /// Largest stem force over stem strength of the apples still hanging, and its sample count.
    overload: f64,
    weighed: usize,
    early: usize,
    lean: f64,
    tracers: Vec<(Vec3, Vec3)>,
}

fn noise(seed: usize) -> f64 {
    let x = (seed as f64 * 12.9898 + 4.1).sin() * 43758.5453;
    x - x.floor()
}

fn insert(
    world: &mut RigidWorld,
    segments: &mut Vec<Segment>,
    parent: Option<usize>,
    base: Vec3,
    tip: Vec3,
    radius: f64,
    leaves: f64,
) -> Result<usize> {
    let length = base.distance(tip);
    let wood = WOOD * PI * radius * radius * length;
    let foliage = 0.55 * leaves;
    let mass = wood + foliage;
    let spread = 0.16f64;
    let across = mass * length * length / 12.0 + 0.5 * foliage * spread * spread;
    let along = 0.5 * wood * radius * radius + foliage * spread * spread;
    let inertia = Vec3::new(across, along, across);
    let pose = Transform::new(
        (base + tip) * 0.5,
        Quat::from_rotation_arc(Vec3::Y, (tip - base) / length),
    );
    let body = rigid::body(world, pose, mass, inertia)?;
    let area = 0.25 * PI * radius.powi(4);
    let stiffness = MODULUS * area / length;
    let damping = 2.0 * DAMPING * stiffness / (TAU * 1.2);
    let holder = parent.map(|p| segments[p].body);
    segments.push(Segment {
        body,
        joint: link(world, holder, body, base, stiffness, damping)?,
        base,
        parent,
        length,
        radius,
        mass,
        inertia,
        stiffness,
        leaves,
        apple: false,
        stem_limit: f64::INFINITY,
    });
    Ok(segments.len() - 1)
}

/// Ball joint at `base` with an isotropic bending spring.
fn link(
    world: &mut RigidWorld,
    parent: Option<BodyHandle>,
    body: BodyHandle,
    base: Vec3,
    stiffness: f64,
    damping: f64,
) -> Result<JointHandle> {
    let joint = rigid::joint(world, parent, body, JointType::Ball, base, Vec3::Y)?;
    for axis in [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ] {
        world.scene.set_joint_motor(
            joint,
            axis,
            JointMotor {
                mode: JointTargetMode::Position,
                stiffness,
                damping,
                ..Default::default()
            },
        )?;
    }
    Ok(joint)
}

/// Turns the rest angle of every bending spring against the weight it carries, so that the tree
/// stands still in the shape it was built in.
fn balance(world: &mut RigidWorld, segments: &[Segment]) -> Result<()> {
    let mut carried = vec![(0.0, Vec3::ZERO); segments.len()];
    for (k, segment) in segments.iter().enumerate().rev() {
        let centre = world.scene.body_pose(segment.body)?.position;
        carried[k].0 += segment.mass;
        carried[k].1 += centre * segment.mass;
        let (mass, first) = carried[k];
        if let Some(p) = segment.parent {
            carried[p].0 += mass;
            carried[p].1 += first;
        }
        if segment.apple {
            continue;
        }
        let moment = (first - segment.base * mass).cross(-Vec3::Y * 9.81);
        let rest = -moment / segment.stiffness;
        let axes = [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ];
        for (axis, angle) in axes.into_iter().zip(rest.to_array()) {
            let settings = world.scene.joint_axis_settings(segment.joint, axis)?;
            let motor = settings.motor.ok_or("a limb without its spring")?;
            let motor = JointMotor {
                target_position: angle,
                ..motor
            };
            world.scene.set_joint_motor(segment.joint, axis, motor)?;
        }
    }
    Ok(())
}

fn grow(world: &mut RigidWorld, tree: usize, at: Vec3) -> Result<Tree> {
    let mut segments = Vec::new();
    let mut tips = Vec::new();
    let mut parent = None;
    let mut base = at;
    let vigour = 0.94 + 0.12 * noise(tree + 71);
    for k in 0..4 {
        let sway = Vec3::new(
            noise(tree * 9 + k) - 0.5,
            0.0,
            noise(tree * 7 + k + 40) - 0.5,
        );
        let tip = base + Vec3::Y * 0.52 * vigour + sway * 0.07;
        let radius = (0.031 - 0.0045 * k as f64) * vigour;
        let leaves = if k == 3 { 0.16 } else { 0.0 };
        let index = insert(world, &mut segments, parent, base, tip, radius, leaves)?;
        if k > 0 {
            for side in 0..3 {
                let seed = tree * 101 + k * 13 + side;
                let turn = TAU * (side as f64 / 3.0 + 0.31 * k as f64 + 0.12 * noise(seed));
                let rise = 0.32 + 0.3 * noise(seed + 5) + 0.12 * k as f64;
                let out = Vec3::new(turn.cos(), rise, turn.sin()).normalize();
                let reach = (0.42 - 0.075 * k as f64) * (0.85 + 0.3 * noise(seed + 9));
                let elbow = tip + out * reach;
                let bent = (out - Vec3::Y * 0.22).normalize();
                let end = elbow + bent * reach * 0.9;
                let a = insert(world, &mut segments, Some(index), tip, elbow, 0.0105, 0.07)?;
                let b = insert(world, &mut segments, Some(a), elbow, end, 0.0075, 0.09)?;
                tips.push((a, elbow));
                tips.push((b, end));
            }
        }
        parent = Some(index);
        base = tip;
    }
    for k in 0..APPLES {
        let (limb, at) = tips[(k * 5 + tree * 3 + 1) % tips.len()];
        let centre = at - Vec3::Y * (STEM + APPLE_RADIUS);
        let inertia = rigid::ball_inertia(APPLE_MASS, APPLE_RADIUS);
        let body = rigid::body(
            world,
            Transform::from_translation(centre),
            APPLE_MASS,
            inertia,
        )?;
        let ball = ColliderGeometry::Ball {
            radius: APPLE_RADIUS,
        };
        rigid::collider(world, body, ball, 0.7, 0.2)?;
        let limit = APPLE_MASS * 9.81 * (1.12 + 0.9 * noise(tree * 31 + k * 17 + 3));
        let joint = link(world, Some(segments[limb].body), body, at, 0.0, 2e-4)?;
        segments.push(Segment {
            body,
            joint,
            base: at,
            parent: Some(limb),
            length: STEM + APPLE_RADIUS,
            radius: APPLE_RADIUS,
            mass: APPLE_MASS,
            inertia,
            stiffness: 0.0,
            leaves: 0.0,
            apple: true,
            stem_limit: limit,
        });
    }
    balance(world, &segments)?;
    Ok(Tree {
        top: parent.ok_or("a tree without a trunk")?,
        segments,
        rest: Vec::new(),
        sway: None,
    })
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(plant()?))
}

/// The trees at rest in still air.
fn plant() -> Result<Orchard> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.8)?;
    world.solver.substeps = 1;
    world.set_reaction_readout(true)?;
    let mut trees = Vec::new();
    for k in 0..TREES {
        let x = (k as f64 - 0.5 * (TREES - 1) as f64) * SPACING;
        trees.push(grow(&mut world, k, Vec3::X * x)?);
    }
    let mut air = AirConfig::new(Grid::new([8, 8, 8], 1.0, Vec3::new(-4.0, 0.0, -4.0))?);
    air.gust_strength = 1.6;
    let tracers = (0..TRACERS)
        .map(|k| {
            let p = Vec3::new(
                16.0 * noise(k + 900) - 8.0,
                0.25 + 2.7 * noise(k + 300),
                7.0 * noise(k + 600) - 4.5,
            );
            (p, Vec3::ZERO)
        })
        .collect();
    let mut orchard = Orchard {
        world,
        trees,
        air,
        time: 0.0,
        falls: Vec::new(),
        overload: 0.0,
        weighed: 0,
        early: 0,
        lean: 0.0,
        tracers,
    };
    for segment in orchard.trees.iter().flat_map(|t| &t.segments) {
        if segment.apple {
            let limits = JointBreakLimits {
                force: Some(segment.stem_limit),
                torque: None,
            };
            orchard
                .world
                .scene
                .set_joint_break_limits(segment.joint, limits)?;
        }
    }
    for k in 0..TREES {
        orchard.trees[k].rest = orchard.poses(k);
    }
    Ok(orchard)
}

/// Mean wind at a point: the front travels along +X, carries gusts, and leaves calm air behind.
fn front(point: Vec3, time: f64) -> f64 {
    let t = time - point.x / FRONT_SPEED;
    let ease = |s: f64| {
        let s = s.clamp(0.0, 1.0);
        s * s * (3.0 - 2.0 * s)
    };
    let on = ease((t - ARRIVE) / 0.8) * (1.0 - ease((t - STOP) / LULL));
    let gust = (0.5 - 0.5 * (TAU * (t - ARRIVE) / GUST_PERIOD).cos()).powi(2);
    on * (MEAN + PEAK * gust)
}

/// Solves `a x = b` for a symmetric positive definite matrix by Cholesky factorisation.
fn factor(mut a: Vec<Vec<f64>>) -> Option<Vec<Vec<f64>>> {
    for j in 0..a.len() {
        for i in j..a.len() {
            let s: f64 = (0..j).map(|k| a[i][k] * a[j][k]).sum();
            let v = a[i][j] - s;
            if i == j {
                if v <= 0.0 {
                    return None;
                }
                a[j][j] = v.sqrt();
            } else {
                a[i][j] = v / a[j][j];
            }
        }
    }
    Some(a)
}

fn solve(l: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut x = b.to_vec();
    for i in 0..n {
        let s: f64 = (0..i).map(|k| l[i][k] * x[k]).sum();
        x[i] = (x[i] - s) / l[i][i];
    }
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| l[k][i] * x[k]).sum();
        x[i] = (x[i] - s) / l[i][i];
    }
    x
}

fn multiply(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

/// One turning axis of a linearised tree.
struct Hinge {
    segment: usize,
    axis: Vec3,
    at: Vec3,
    stiffness: f64,
}

/// Rigid piece of a linearised tree with its world inertia and the segments that carry it.
struct Piece {
    mass: f64,
    inertia: Mat3,
    centre: Vec3,
    carriers: Vec<bool>,
}

/// Sway mode: its frequency (Hz) and the mass-weighted motion of every piece.
struct Mode {
    frequency: f64,
    shape: Vec<Vec3>,
}

/// The `count` lowest modes of the linearised tree, by inverse iteration on its joint stiffness
/// and mass matrices.
fn lowest_modes(hinges: &[Hinge], pieces: &[Piece], count: usize) -> Option<Vec<Mode>> {
    let n = hinges.len();
    let mut mass = vec![vec![0.0; n]; n];
    let mut stiffness = vec![vec![0.0; n]; n];
    for (j, hinge) in hinges.iter().enumerate() {
        stiffness[j][j] = hinge.stiffness;
    }
    for piece in pieces {
        let moved: Vec<usize> = (0..n)
            .filter(|&j| piece.carriers[hinges[j].segment])
            .collect();
        for &j in &moved {
            for &k in &moved {
                let (a, b) = (&hinges[j], &hinges[k]);
                let velocity = |h: &Hinge| h.axis.cross(piece.centre - h.at);
                mass[j][k] +=
                    piece.mass * velocity(a).dot(velocity(b)) + a.axis.dot(piece.inertia * b.axis);
                let (outer, inner) = if a.segment <= b.segment {
                    (a, b)
                } else {
                    (b, a)
                };
                let arm = piece.centre - inner.at;
                let mut lift = outer.axis.cross(inner.axis.cross(arm)).y;
                if a.segment == b.segment {
                    lift = 0.5 * (lift + inner.axis.cross(outer.axis.cross(arm)).y);
                }
                stiffness[j][k] += piece.mass * 9.81 * lift;
            }
        }
    }
    let l = factor(stiffness.clone())?;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let mut found: Vec<[Vec<f64>; 2]> = Vec::new();
    let mut modes = Vec::new();
    for _ in 0..count {
        let mut x: Vec<f64> = hinges.iter().map(|h| h.axis.z + 0.3 * h.axis.x).collect();
        let mut square = 0.0;
        for _ in 0..400 {
            // Mass-orthogonal to the modes already found, and of unit modal mass.
            for [held, weighted] in &found {
                let share = dot(&x, weighted);
                x.iter_mut().zip(held).for_each(|(v, h)| *v -= share * h);
            }
            let norm = dot(&x, &multiply(&mass, &x)).sqrt();
            x.iter_mut().for_each(|v| *v /= norm);
            square = dot(&x, &multiply(&stiffness, &x));
            x = solve(&l, &multiply(&mass, &x));
        }
        let norm = dot(&x, &multiply(&mass, &x)).sqrt();
        x.iter_mut().for_each(|v| *v /= norm);
        let shape = pieces
            .iter()
            .map(|piece| {
                let motion: Vec3 = hinges
                    .iter()
                    .zip(&x)
                    .filter(|(h, _)| piece.carriers[h.segment])
                    .map(|(h, q)| h.axis.cross(piece.centre - h.at) * *q)
                    .sum();
                motion * piece.mass
            })
            .collect();
        let weighted = multiply(&mass, &x);
        found.push([x, weighted]);
        modes.push(Mode {
            frequency: square.sqrt() / TAU,
            shape,
        });
    }
    Some(modes)
}

impl Orchard {
    fn pose(&self, segment: &Segment) -> Transform {
        self.world
            .scene
            .body_pose(segment.body)
            .unwrap_or(Transform::IDENTITY)
    }

    fn poses(&self, tree: usize) -> Vec<Transform> {
        self.trees[tree]
            .segments
            .iter()
            .map(|s| self.pose(s))
            .collect()
    }

    fn hanging(&self, segment: &Segment) -> bool {
        !self.world.scene.joint_broken(segment.joint).unwrap_or(true)
    }

    fn wind(&self, point: Vec3) -> Vec3 {
        let mean = front(point, self.time);
        let mut air = self.air;
        air.time = self.time.max(0.0);
        air.ambient = Vec3::ZERO;
        air.background(point) * (mean / MEAN) + Vec3::X * mean
    }

    /// Drag of every limb with its leaves and of every apple in the local wind.
    fn blow(&mut self) -> Result<()> {
        let mut loads = Vec::new();
        for segment in self.trees.iter().flat_map(|t| &t.segments) {
            let pose = self.pose(segment);
            let velocity = self.world.scene.body_velocity(segment.body)?.linear;
            let relative = self.wind(pose.position) - velocity;
            let (area, coefficient) = if segment.apple {
                (PI * APPLE_RADIUS * APPLE_RADIUS, 0.47)
            } else {
                (
                    2.0 * segment.radius * segment.length + 0.5 * segment.leaves,
                    1.0,
                )
            };
            let drag = CylinderDrag {
                radius: 0.5 * area / segment.length,
                length: segment.length,
                density: self.air.density,
                transverse_coefficient: coefficient,
                axial_coefficient: 0.0,
            };
            let across = if relative.length() > 1e-9 {
                relative.normalize().any_orthonormal_vector()
            } else {
                Vec3::Y
            };
            let force = drag.sample_force(relative, across, 1.0 / segment.mass, DT, 1.0)?;
            loads.push((segment.body, force));
        }
        for (body, force) in loads {
            let wrench = SpatialVector::new(force, Vec3::ZERO);
            self.world.scene.reset_body_forces(body)?;
            self.world.scene.add_body_wrench(body, wrench)?;
        }
        Ok(())
    }

    fn advance(&mut self) -> Result<()> {
        self.blow()?;
        self.world.step(DT)?;
        self.time += DT;
        self.follow_falls()?;
        for event in self.world.drain_joint_break_events() {
            let found = self.trees.iter().enumerate().find_map(|(t, tree)| {
                let k = tree.segments.iter().position(|s| s.joint == event.joint)?;
                Some((t, k))
            });
            let Some((tree, apple)) = found else { continue };
            if self.time < ARRIVE - 0.9 {
                self.early += 1;
            }
            let body = self.trees[tree].segments[apple].body;
            self.falls.push(Fall {
                tree,
                apple,
                lone: (
                    self.world.scene.body_pose(body)?.position,
                    self.world.scene.body_velocity(body)?.linear,
                ),
                touched: false,
                landing: None,
            });
        }
        for segment in self.trees.iter().flat_map(|t| &t.segments) {
            if segment.apple
                && self.hanging(segment)
                && let Some(load) = self.world.joint_reaction(segment.joint)
            {
                self.overload = self.overload.max(load.peak_force / segment.stem_limit);
                self.weighed += 1;
            }
        }
        Ok(())
    }

    /// Moves the lone apples on by a step and takes the speeds of the apples that land.
    fn follow_falls(&mut self) -> Result<()> {
        if self.falls.iter().all(|f| f.landing.is_some()) {
            return Ok(());
        }
        let pairs = self.world.contact_pairs();
        let mut falls = std::mem::take(&mut self.falls);
        for fall in falls.iter_mut().filter(|f| f.landing.is_none()) {
            let (p, v) = fall.lone;
            let pull = |v: Vec3| {
                let relative = self.wind(p) - v;
                let area = PI * APPLE_RADIUS * APPLE_RADIUS;
                let drag = 0.5 * self.air.density * 0.47 * area * relative.length();
                relative * (drag / APPLE_MASS) - Vec3::Y * 9.81
            };
            let half = v + pull(v) * (0.5 * DT);
            fall.lone = (p + half * DT, v + pull(half) * DT);
            let body = self.trees[fall.tree].segments[fall.apple].body;
            if self.world.scene.body_pose(body)?.position.y > LANDED {
                fall.touched |= pairs.iter().any(|p| p.bodies.contains(&Some(body)));
            } else {
                let speed = self.world.scene.body_velocity(body)?.linear.length();
                fall.landing = Some([speed, fall.lone.1.length()]);
            }
        }
        self.falls = falls;
        Ok(())
    }

    /// Starts timing the free sway of a tree about its rest shape, in the mode that moves its wood
    /// most along the wind. An apple's spin about its own
    /// stem has no stiffness and moves no centre, so it is left out of the modes.
    fn release(&self, k: usize) -> Option<Sway> {
        let tree = &self.trees[k];
        let parts: Vec<usize> = (0..tree.segments.len())
            .filter(|&i| self.hanging(&tree.segments[i]))
            .collect();
        let mut hinges = Vec::new();
        let mut pieces = Vec::new();
        for &i in &parts {
            let segment = &tree.segments[i];
            let (now, pose) = (self.pose(segment), tree.rest[i]);
            let anchor = rigid::joint_anchors(&self.world, segment.joint).ok()?.1;
            let at = pose.transform_point(now.inverse_transform_point(anchor));
            for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                if segment.apple && axis == Vec3::Y {
                    continue;
                }
                hinges.push(Hinge {
                    segment: i,
                    axis,
                    at,
                    stiffness: segment.stiffness.max(1e-3),
                });
            }
            let mut carriers = vec![false; tree.segments.len()];
            let mut up = Some(i);
            while let Some(j) = up {
                carriers[j] = true;
                up = tree.segments[j].parent;
            }
            let turn = Mat3::from_quat(pose.rotation);
            pieces.push(Piece {
                mass: segment.mass,
                inertia: turn * Mat3::from_diagonal(segment.inertia) * turn.transpose(),
                centre: pose.position,
                carriers,
            });
        }
        let apples = parts.iter().filter(|&&i| tree.segments[i].apple).count();
        let along = |m: &Mode| {
            let wood = parts.iter().zip(&m.shape);
            let wood = wood.filter(|(i, _)| !tree.segments[**i].apple);
            wood.map(|(_, s)| *s).sum::<Vec3>()
        };
        let mut modes = lowest_modes(&hinges, &pieces, 2 * apples + 4)?;
        modes.sort_by(|a, b| along(a).x.abs().total_cmp(&along(b).x.abs()));
        let mode = modes.pop()?;
        modes.sort_by(|a, b| along(a).z.abs().total_cmp(&along(b).z.abs()));
        let across = modes.pop()?.frequency;
        Some(Sway {
            frequency: mode.frequency,
            across,
            hanging: apples,
            track: Vec::new(),
            measured: None,
        })
    }

    /// Watches the trunk top of each calm tree and takes the strongest frequency of its velocity
    /// along the wind. The watch starts again when an apple drops.
    fn time_sway(&mut self) {
        for k in 0..TREES {
            let x = self.trees[k].rest[0].position.x;
            if self.time < STOP + LULL + x / FRONT_SPEED + REST {
                continue;
            }
            let tree = &self.trees[k];
            let on = |s: &&Segment| s.apple && self.hanging(s);
            let hanging = tree.segments.iter().filter(on).count();
            if tree.sway.as_ref().is_none_or(|s| s.hanging != hanging) {
                self.trees[k].sway = self.release(k);
                continue;
            }
            let top = self.pose(&tree.segments[tree.top]).position.x;
            let Some(sway) = &mut self.trees[k].sway else {
                continue;
            };
            if sway.measured.is_some() {
                continue;
            }
            sway.track.push(top);
            if sway.track.len() as f64 * DT >= WATCH {
                sway.measured = Some(strongest(&sway.track));
            }
        }
    }
}

/// Strongest frequency in the rate of change of a signal sampled every `DT`.
fn strongest(track: &[f64]) -> f64 {
    let count = track.len() as f64 - 1.0;
    let rates: Vec<f64> = track
        .windows(2)
        .enumerate()
        .map(|(i, w)| (w[1] - w[0]) * (PI * i as f64 / count).sin().powi(2))
        .collect();
    let power = |f: f64| {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, r) in rates.iter().enumerate() {
            let (sin, cos) = (TAU * f * DT * i as f64).sin_cos();
            re += r * cos;
            im += r * sin;
        }
        re * re + im * im
    };
    let steps = ((BAND[1] - BAND[0]) / 0.01) as usize;
    (0..=steps)
        .map(|i| BAND[0] + 0.01 * i as f64)
        .map(|f| (power(f), f))
        .fold((0.0, f64::NAN), |a, b| if b.0 > a.0 { b } else { a })
        .1
}

impl Scene for Orchard {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.advance()?;
            self.time_sway();
        }
        for tree in &self.trees {
            let top = &tree.segments[tree.top];
            let up = self.pose(top).rotation * Vec3::Y;
            self.lean = self.lean.max(up.y.clamp(-1.0, 1.0).acos());
        }
        for k in 0..self.tracers.len() {
            let wind = self.wind(self.tracers[k].0);
            let (p, v) = &mut self.tracers[k];
            *v = wind;
            *p += wind * dt;
            if p.x > 8.5 {
                p.x -= 17.0;
            }
            p.y = p.y.clamp(0.15, 3.2);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (t, tree) in self.trees.iter().enumerate() {
            for (i, segment) in tree.segments.iter().enumerate() {
                let pose = self.pose(segment);
                if segment.apple {
                    draw_apple(canvas, pose, self.hanging(segment));
                    continue;
                }
                let half = Vec3::Y * 0.5 * segment.length;
                canvas.capsule(
                    pose.transform_point(-half),
                    pose.transform_point(half),
                    segment.radius,
                    Color32::from_rgb(150, 106, 72),
                );
                draw_leaves(canvas, pose, segment, t * 1000 + i * 50);
            }
        }
        for (p, v) in &self.tracers {
            if v.length() > 1.0 {
                canvas.capsule(*p - *v * 0.035, *p, 0.004, palette::SKY);
            }
        }
        let wind = self.wind(Vec3::new(0.0, 1.6, 0.0)).length();
        canvas.text(format!("wind at the middle tree  {wind:5.1} m/s"));
        canvas.text(format!("apples torn off          {:3}", self.falls.len()));
        let timed = |s: &&Sway| s.measured.is_some();
        let sways: Vec<&Sway> = self
            .trees
            .iter()
            .filter_map(|t| t.sway.as_ref().filter(timed))
            .collect();
        if !sways.is_empty() {
            let list = |value: &dyn Fn(&Sway) -> f64| -> String {
                sways.iter().map(|s| format!(" {:5.3}", value(s))).collect()
            };
            canvas.text(format!(
                "free sway                {} Hz",
                list(&|s| s.measured.unwrap_or(f64::NAN))
            ));
            canvas.text(format!(
                "model, along the wind    {} Hz",
                list(&|s| s.frequency)
            ));
            canvas.text(format!(
                "model, across the wind   {} Hz",
                list(&|s| s.across)
            ));
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let off = self
            .trees
            .iter()
            .map(|t| {
                t.sway.as_ref().map_or(f64::NAN, |s| {
                    100.0 * (s.measured.unwrap_or(f64::NAN) / s.frequency - 1.0).abs()
                })
            })
            .fold(0.0, |a: f64, b| if b.is_nan() { b } else { a.max(b) });
        let landed: Vec<f64> = self
            .falls
            .iter()
            .filter(|f| !f.touched)
            .filter_map(|f| f.landing)
            .map(|[speed, lone]| 100.0 * (speed / lone - 1.0).abs())
            .collect();
        vec![
            Check::at_most(
                "trunk top's sway frequency off the modal analysis",
                off,
                3.0,
                "%",
            ),
            Check::at_least("apples torn off", self.falls.len() as f64, 5.0, ""),
            Check::at_least(
                "apples still hanging",
                (TREES * APPLES - self.falls.len()) as f64,
                5.0,
                "",
            ),
            Check::at_most("apples lost before the wind", self.early as f64, 0.0, ""),
            Check::at_most(
                "landing speed off a lone apple in the same wind",
                landed.iter().copied().fold(0.0, f64::max),
                1.0,
                "%",
            ),
            Check::at_least(
                "apples that touched nothing on the way down",
                landed.len() as f64,
                5.0,
                "",
            ),
            Check::at_most(
                "stem force of a hanging apple over its strength",
                if self.weighed > 0 {
                    self.overload
                } else {
                    f64::NAN
                },
                1.0,
                "",
            ),
            Check::at_least(
                "peak lean of a tree top",
                self.lean.to_degrees(),
                8.0,
                "deg",
            ),
        ]
    }
}

fn draw_apple(canvas: &mut Canvas, pose: Transform, hanging: bool) {
    canvas.ball(pose.position, APPLE_RADIUS, APPLE);
    let top = pose.transform_point(Vec3::Y * 0.9 * APPLE_RADIUS);
    let end = if hanging {
        STEM + APPLE_RADIUS
    } else {
        APPLE_RADIUS + 0.02
    };
    canvas.capsule(
        top,
        pose.transform_point(Vec3::Y * end),
        0.0035,
        palette::mix(palette::BRICK, palette::GRAPHITE, 0.5),
    );
}

/// Folded leaves fixed to a limb segment, spread around and along it.
fn draw_leaves(canvas: &mut Canvas, pose: Transform, segment: &Segment, seed: usize) {
    let count = (segment.leaves * 520.0) as usize;
    for k in 0..count {
        let r = |salt: usize| noise(seed * 7 + k * 5 + salt);
        let turn = TAU * r(0);
        let out = Vec3::new(turn.cos(), 0.5 * r(1) - 0.1, turn.sin()).normalize();
        let base = Vec3::Y * segment.length * (r(2) - 0.45) + out * (0.02 + 0.13 * r(3));
        let side = out.cross(Vec3::Y).normalize_or(Vec3::X);
        let (length, width) = (0.07 + 0.035 * r(4), 0.022 + 0.008 * r(5));
        let droop = Vec3::Y * -0.02;
        let mid = base + out * 0.5 * length;
        let tip = base + out * length + droop;
        let fold = out.cross(side) * 0.008;
        let green = palette::mix(
            Color32::from_rgb(64, 130, 52),
            Color32::from_rgb(140, 182, 74),
            r(6),
        );
        for s in [-1.0, 1.0] {
            let edge = mid + side * s * width + fold;
            let [a, b, c, d] = [base, mid, tip, edge].map(|p| pose.transform_point(p));
            canvas.sheet([a, b, d], green);
            canvas.sheet([b, c, d], green);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apples_cut_loose_in_still_air_fall_freely() {
        let mut orchard = plant().unwrap();
        let mut starts = std::collections::HashMap::new();
        for (t, tree) in orchard.trees.iter().enumerate() {
            for (k, segment) in tree.segments.iter().enumerate().filter(|(_, s)| s.apple) {
                starts.insert((t, k), orchard.pose(segment).position.y);
                let limits = JointBreakLimits {
                    force: Some(0.1),
                    torque: None,
                };
                let scene = &mut orchard.world.scene;
                scene.set_joint_break_limits(segment.joint, limits).unwrap();
            }
        }
        while orchard.time < 1.0 {
            orchard.advance().unwrap();
        }
        assert_eq!(orchard.falls.len(), TREES * APPLES);
        let mut worst: f64 = 0.0;
        for fall in &orchard.falls {
            let [speed, _] = fall.landing.unwrap();
            let free = (2.0 * 9.81 * (starts[&(fall.tree, fall.apple)] - LANDED)).sqrt();
            worst = worst.max((speed / free - 1.0).abs());
        }
        println!(
            "still air: worst landing speed {:.3} % off free fall",
            100.0 * worst
        );
        assert!(worst < 0.03);
    }

    #[test]
    fn trees_stand_still_in_still_air() {
        let mut orchard = plant().unwrap();
        let mut worst: f64 = 0.0;
        for _ in 0..240 {
            orchard.advance().unwrap();
            for (tree, rest) in (0..TREES).map(|k| (k, &orchard.trees[k].rest)) {
                for (now, rest) in orchard.poses(tree).iter().zip(rest) {
                    worst = worst.max(now.position.distance(rest.position));
                }
            }
        }
        assert!(worst < 1e-4, "a tree moved by {worst:.2e} m on its own");
    }

    #[test]
    fn strongest_frequency_ignores_weaker_ones() {
        let track: Vec<f64> = (0..1920)
            .map(|i| i as f64 * DT)
            .map(|t| {
                let wave = |f: f64, a: f64| a * (-0.6 * t).exp() * (TAU * f * t).sin();
                wave(3.5, 1.0) + wave(1.4, 1.2) + wave(7.0, 0.3)
            })
            .collect();
        assert!((strongest(&track) - 3.5).abs() < 0.03);
    }

    #[test]
    fn mode_solver_gives_the_compound_pendulum_frequency() {
        let (mass, arm, inertia, stiffness) = (3.0, 0.8, 0.4, 50.0);
        let hinge = Hinge {
            segment: 0,
            axis: Vec3::Z,
            at: Vec3::ZERO,
            stiffness,
        };
        let piece = Piece {
            mass,
            inertia: Mat3::from_diagonal(Vec3::splat(inertia)),
            centre: Vec3::Y * arm,
            carriers: vec![true],
        };
        let frequency = lowest_modes(&[hinge], &[piece], 1).unwrap()[0].frequency;
        let wanted = ((stiffness - mass * 9.81 * arm) / (inertia + mass * arm * arm)).sqrt() / TAU;
        assert!((frequency / wanted - 1.0).abs() < 1e-9);
    }

    #[test]
    fn mode_solver_separates_the_two_sideways_modes() {
        let (mass, arm, inertia) = (3.0, 0.8, Vec3::new(0.2, 0.1, 0.6));
        let hinge = |axis| Hinge {
            segment: 0,
            axis,
            at: Vec3::ZERO,
            stiffness: 50.0,
        };
        let piece = Piece {
            mass,
            inertia: Mat3::from_diagonal(inertia),
            centre: Vec3::Y * arm,
            carriers: vec![true],
        };
        let modes = lowest_modes(&[hinge(Vec3::X), hinge(Vec3::Z)], &[piece], 2).unwrap();
        let wanted = |i: f64| ((50.0 - mass * 9.81 * arm) / (i + mass * arm * arm)).sqrt() / TAU;
        assert!((modes[0].frequency / wanted(inertia.z) - 1.0).abs() < 1e-9);
        assert!((modes[1].frequency / wanted(inertia.x) - 1.0).abs() < 1e-9);
        assert!(modes[0].shape[0].x.abs() > 1e3 * modes[0].shape[0].z.abs());
    }
}
