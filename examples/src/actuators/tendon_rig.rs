use crate::harness::look::z_up;
use crate::harness::prelude::*;
use molla_core::{BodyId, JointId, ShapeId, SiteId, TendonId, WorldId};
use molla_geometry::CollisionPipeline;
use molla_sim::{
    ActuatorDynamics, ActuatorState, AdhesionActuator, BodyParams, ContactMaterial, Contacts,
    Control, FixedTendon, GeneralActuator, GeneralActuatorBank, Keyframe, Model, ModelBuilder,
    SpatialTendon, State, TendonState, TendonWaypoint, Transmission, tendon_kinematics,
};
use molla_solvers::{FeatherstoneSolver, apply_passive_forces_cpu, apply_tendon_forces_cpu};

pub const SPEC: Spec = Spec {
    name: "tendon_rig",
    about: "MuJoCo modelling layer on Featherstone: a cable arm wrapping a cylinder and a sphere, \
            a tendon-coupled finger, and a suction gripper moving two boxes.",
    look_for: "the cable hugs the shoulder pulley and the elbow ball as the arm lifts; the finger \
               curls when its flexor tendon pulls; the pad turns green, lifts each box and sets it \
               on its marker.",
    view: View::Orbit {
        start: camera([0.1, 0.55, 0.0], 3.6, 0.42, 0.22),
        rate: 0.018,
    },
    seconds: 16.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const DT: f64 = 1.0 / 960.0;
const ARM: [f64; 2] = [0.45, 0.35];
const BASE: Vec3 = Vec3::new(-1.3, 0.0, 0.8);
const PULLEY_R: f64 = 0.085;
const KNUCKLE_R: f64 = 0.065;
const MAST: Vec3 = Vec3::new(0.0, 0.0, 0.28);
const ANCHOR: Vec3 = Vec3::new(-0.35, 0.0, -0.25);
const FINGER: [f64; 3] = [0.24, 0.21, 0.18];
const FINGER_BASE: Vec3 = Vec3::new(-0.15, 0.0, 0.25);
const RAIL: Vec3 = Vec3::new(0.55, 0.0, 0.9);
const PAD: Vec3 = Vec3::new(0.07, 0.07, 0.015);
const BOX: f64 = 0.06;
const PICK: [f64; 2] = [0.3, 0.6];
const PLACE: [f64; 2] = [1.05, 1.25];
const GRIP_Z: f64 = -0.767;
const CARRY_Z: f64 = -0.45;
const SUCTION: f64 = 60.0;

struct Rig {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    stepped: Contacts,
    pipeline: CollisionPipeline,
    solver: FeatherstoneSolver,
    actuators: GeneralActuatorBank,
    suction: AdhesionActuator,
    links: [BodyId; 2],
    finger: [BodyId; 3],
    pad: BodyId,
    boxes: [BodyId; 2],
    cable: TendonId,
    pulley: SiteId,
    knuckle: SiteId,
    time: f64,
    fixed: Vec<TendonState>,
    forces: Vec<ActuatorState>,
    spatial: Vec<TendonState>,
    grip: f64,
    held: usize,
    wraps: usize,
    tip_range: [f64; 2],
    curl: f64,
    lift: f64,
}

struct Handles {
    links: [BodyId; 2],
    finger: [BodyId; 3],
    pad: BodyId,
    pad_shape: ShapeId,
    boxes: [BodyId; 2],
    cable: TendonId,
    pulley: SiteId,
    knuckle: SiteId,
}

fn link(b: &mut ModelBuilder, mass: f64, length: f64, along: Vec3) -> BodyId {
    b.add_body(
        BodyParams::new()
            .with_world(WorldId(0))
            .with_mass(mass)
            .with_com(along * (0.5 * length))
            .with_inertia(Mat3::from_diagonal(Vec3::splat(
                0.08 * mass * length * length + 1e-4,
            ))),
    )
}

fn cable_arm(
    b: &mut ModelBuilder,
) -> Result<([BodyId; 2], [JointId; 2], TendonId, SiteId, SiteId)> {
    b.begin_articulation();
    let l1 = link(b, 0.6, ARM[0], Vec3::X);
    let j1 = b.add_joint_revolute(
        BodyId::NONE,
        l1,
        Transform::from_translation(BASE),
        Transform::IDENTITY,
        Vec3::Y,
    )?;
    let l2 = link(b, 0.4, ARM[1], Vec3::X);
    let j2 = b.add_joint_revolute(
        l1,
        l2,
        Transform::from_translation(Vec3::X * ARM[0]),
        Transform::IDENTITY,
        Vec3::Y,
    )?;
    b.set_joint_limits(j1, &[-0.9], &[1.2])?;
    b.set_joint_limits(j2, &[-1.0], &[1.3])?;
    b.set_joint_stiffness(j1, 8.0)?;
    b.set_joint_stiffness(j2, 4.0)?;
    let anchor = b.add_site(
        "anchor",
        BodyId::NONE,
        Transform::from_translation(BASE + ANCHOR),
    )?;
    let pulley = b.add_site(
        "pulley",
        BodyId::NONE,
        Transform::new(
            BASE + MAST,
            Quat::from_rotation_x(-std::f64::consts::FRAC_PI_2),
        ),
    )?;
    let over = b.add_site(
        "over_pulley",
        BodyId::NONE,
        Transform::from_translation(BASE + MAST + Vec3::Z * 0.2),
    )?;
    let mid = b.add_site(
        "mid",
        l1,
        Transform::from_translation(Vec3::new(0.3, 0.0, 0.03)),
    )?;
    let knuckle = b.add_site("knuckle", l1, Transform::from_translation(Vec3::X * ARM[0]))?;
    let tip = b.add_site(
        "tip",
        l2,
        Transform::from_translation(Vec3::new(0.3, 0.0, 0.04)),
    )?;
    let cable = b.add_spatial_tendon(
        SpatialTendon::new(
            "arm_cable",
            vec![
                TendonWaypoint::Site(anchor),
                TendonWaypoint::WrapCylinder {
                    center_site: pulley,
                    radius: PULLEY_R,
                    side_site: Some(over),
                },
                TendonWaypoint::Site(mid),
                TendonWaypoint::WrapSphere {
                    center_site: knuckle,
                    radius: KNUCKLE_R,
                    side_site: None,
                },
                TendonWaypoint::Site(tip),
            ],
            WorldId(0),
        )
        .with_damping(2.0),
    )?;
    let mut puller =
        GeneralActuator::motor("cable_motor", Transmission::Tendon(cable)).with_gear(-1.0);
    puller.dynamics = ActuatorDynamics::FilterExact { tau: 0.08 };
    b.add_actuator(puller.with_ctrl_range(0.0, 60.0))?;
    Ok(([l1, l2], [j1, j2], cable, pulley, knuckle))
}

fn finger(b: &mut ModelBuilder) -> Result<([BodyId; 3], [JointId; 3])> {
    b.begin_articulation();
    let (mut bodies, mut joints) = ([BodyId::NONE; 3], [JointId::NONE; 3]);
    let mut parent = BodyId::NONE;
    for i in 0..3 {
        let body = link(b, 0.15 - 0.03 * i as f64, FINGER[i], Vec3::Z);
        let at = if i == 0 {
            FINGER_BASE
        } else {
            Vec3::Z * FINGER[i - 1]
        };
        let j = b.add_joint_revolute(
            parent,
            body,
            Transform::from_translation(at),
            Transform::IDENTITY,
            Vec3::Y,
        )?;
        b.set_joint_limits(j, &[-0.25], &[1.35])?;
        b.set_joint_stiffness(j, [1.5, 1.0, 0.6][i])?;
        (bodies[i], joints[i], parent) = (body, j, body);
    }
    let flexor = b.add_fixed_tendon(
        FixedTendon::new(
            "finger_flexor",
            vec![(joints[0], 1.0), (joints[1], 0.85), (joints[2], 0.65)],
            WorldId(0),
        )
        .with_spring(0.0, 1.0, 0.2),
    )?;
    let mut pull = GeneralActuator::motor("flexor_motor", Transmission::Tendon(flexor));
    pull.dynamics = ActuatorDynamics::FilterExact { tau: 0.15 };
    b.add_actuator(pull.with_ctrl_range(0.0, 2.5))?;
    Ok((bodies, joints))
}

fn gantry(b: &mut ModelBuilder) -> Result<(BodyId, ShapeId)> {
    b.begin_articulation();
    let carriage = link(b, 2.0, 0.2, Vec3::ZERO);
    let rail = b.add_joint_prismatic(
        BodyId::NONE,
        carriage,
        Transform::from_translation(RAIL),
        Transform::IDENTITY,
        Vec3::X,
    )?;
    let pad = link(b, 0.5, 0.1, Vec3::ZERO);
    let lift = b.add_joint_prismatic(
        carriage,
        pad,
        Transform::IDENTITY,
        Transform::IDENTITY,
        Vec3::Z,
    )?;
    b.set_joint_limits(rail, &[-0.1], &[1.4])?;
    b.set_joint_limits(lift, &[-0.8], &[0.0])?;
    b.set_body_gravcomp(carriage, 1.0)?;
    b.set_body_gravcomp(pad, 1.0)?;
    let shape = b.add_shape_box(pad, PAD, Transform::IDENTITY)?;
    b.add_actuator(
        GeneralActuator::position("rail_servo", Transmission::Joint(rail), 900.0, 120.0)
            .with_force_range(-250.0, 250.0),
    )?;
    b.add_actuator(
        GeneralActuator::position("lift_servo", Transmission::Joint(lift), 1500.0, 140.0)
            .with_force_range(-250.0, 250.0),
    )?;
    Ok((pad, shape))
}

/// Penalty contact soft enough for 1 kg boxes at the 960 Hz step.
fn soft_contact() -> ContactMaterial {
    ContactMaterial {
        stiffness: 2.0e4,
        damping: 30.0,
        friction_stiffness: 50.0,
        ..ContactMaterial::default()
    }
}

fn build_model() -> Result<(Model, Handles)> {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::new(0.0, 0.0, -9.81));
    let (links, _, cable, pulley, knuckle) = cable_arm(&mut b)?;
    let (finger, _) = finger(&mut b)?;
    let (pad, pad_shape) = gantry(&mut b)?;
    let floor = b.add_shape_plane(BodyId::NONE, Vec3::Z, Transform::IDENTITY)?;
    b.set_shape_contact_material(floor, soft_contact())?;
    let mut boxes = [BodyId::NONE; 2];
    for (i, x) in PICK.iter().enumerate() {
        b.begin_articulation();
        let body = b.add_body(
            BodyParams::new()
                .with_world(WorldId(0))
                .with_mass(1.0)
                .with_inertia(Mat3::from_diagonal(Vec3::splat(2.0 / 3.0 * BOX * BOX))),
        );
        let at = Transform::from_translation(Vec3::new(RAIL.x + x, 0.0, BOX));
        b.add_joint_free(BodyId::NONE, body, at, Transform::IDENTITY)?;
        let shape = b.add_shape_box(body, Vec3::splat(BOX), Transform::IDENTITY)?;
        b.set_shape_contact_material(shape, soft_contact())?;
        boxes[i] = body;
    }
    b.set_shape_contact_material(pad_shape, soft_contact())?;
    let mut rest = vec![0.2, 0.3, 0.0, 0.0, 0.0, PICK[0], CARRY_Z];
    for _ in boxes {
        rest.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    }
    b.add_keyframe(Keyframe::from_joint_q("rest", rest))?;
    let model = b.build()?;
    Ok((
        model,
        Handles {
            links,
            finger,
            pad,
            pad_shape,
            boxes,
            cable,
            pulley,
            knuckle,
        },
    ))
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(Rig::new()?))
}

impl Rig {
    fn new() -> Result<Self> {
        let (model, h) = build_model()?;
        let mut state = model.state()?;
        model.apply_keyframe("rest", &mut state)?;
        let next = state.clone_host()?;
        let mut control = model.control();
        let damping = [0.4, 0.3, 0.04, 0.03, 0.02, 0.0, 0.0];
        control.joint_damping.host_mut()?[..damping.len()].copy_from_slice(&damping);
        let actuators = GeneralActuatorBank::from_model(&model);
        Ok(Rig {
            suction: AdhesionActuator::new("cup", h.pad, SUCTION).with_shape(h.pad_shape),
            model,
            state,
            next,
            control,
            contacts: Contacts::with_capacity(256),
            stepped: Contacts::with_capacity(256),
            pipeline: CollisionPipeline::new(),
            solver: FeatherstoneSolver::new_cpu().with_stable_motor_feedback(true),
            actuators,
            links: h.links,
            finger: h.finger,
            pad: h.pad,
            boxes: h.boxes,
            cable: h.cable,
            pulley: h.pulley,
            knuckle: h.knuckle,
            time: 0.0,
            fixed: Vec::new(),
            forces: Vec::new(),
            spatial: Vec::new(),
            grip: 0.0,
            held: 0,
            wraps: 0,
            tip_range: [f64::INFINITY, f64::NEG_INFINITY],
            curl: 0.0,
            lift: 0.0,
        })
    }
}

/// Gantry plan: rail and lift targets and suction command at time `t`.
fn plan(t: f64) -> (f64, f64, f64) {
    const LEG: [(f64, usize); 8] = [
        (1.0, 0),
        (0.9, 1),
        (0.35, 2),
        (0.9, 3),
        (1.1, 4),
        (0.9, 5),
        (0.4, 6),
        (0.7, 7),
    ];
    let ease = |s: f64| {
        let s = s.clamp(0.0, 1.0);
        s * s * (3.0 - 2.0 * s)
    };
    let mut start = 0.4;
    let (mut x, mut z, mut u) = (PICK[0], CARRY_Z, 0.0);
    for i in 0..2 {
        for &(len, leg) in &LEG {
            let s = ease((t - start) / len);
            if t < start {
                return (x, z, u);
            }
            match leg {
                0 => x = PICK[i] + (x - PICK[i]) * (1.0 - s),
                1 => z = CARRY_Z + (GRIP_Z - CARRY_Z) * s,
                2 => u = s.min(1.0).ceil(),
                3 => z = GRIP_Z + (CARRY_Z - GRIP_Z) * s,
                4 => x = PICK[i] + (PLACE[i] - PICK[i]) * s,
                5 => z = CARRY_Z + (GRIP_Z - CARRY_Z) * s,
                6 => u = 1.0 - s.min(1.0).ceil(),
                _ => z = GRIP_Z + (CARRY_Z - GRIP_Z) * s,
            }
            start += len;
        }
    }
    (x, z, u)
}

impl Rig {
    fn poses(&self) -> Vec<Transform> {
        self.state
            .body_q
            .host()
            .map(<[Transform]>::to_vec)
            .unwrap_or_default()
    }

    fn pose(&self, body: BodyId) -> Transform {
        self.poses()
            .get(body.index())
            .copied()
            .unwrap_or(Transform::IDENTITY)
    }

    fn substep(&mut self, rail: f64, lift: f64, suction: f64) -> Result<()> {
        let pull = 19.0 + 9.0 * (std::f64::consts::TAU * self.time / 4.0).sin();
        let curl = 1.0 - 1.0 * (std::f64::consts::TAU * self.time / 3.0).cos();
        self.control.joint_force.host_mut()?.fill(0.0);
        let (fixed, spatial) =
            apply_tendon_forces_cpu(&self.model, &mut self.state, &[], &[], &mut self.control)?;
        apply_passive_forces_cpu(&self.model, &self.state, &mut self.control)?;
        let ctrl = [pull, curl, rail, lift];
        let (model, state) = (&self.model, &self.state);
        self.forces = self
            .actuators
            .apply(model, state, &ctrl, DT, &mut self.control)?;
        self.pipeline
            .collide(&self.model, &self.state, &mut self.contacts)?;
        self.state.body_f.host_mut()?.fill(SpatialVector::ZERO);
        self.held = self
            .suction
            .apply(&self.model, &self.contacts, suction, &mut self.state)?;
        let (model, state, control) = (&self.model, &self.state, &self.control);
        let scratch = &mut self.stepped;
        self.solver.step_with_collision(
            model,
            state,
            control,
            &mut self.pipeline,
            scratch,
            DT,
            &mut self.next,
            |_, _| false,
        )?;
        std::mem::swap(&mut self.state, &mut self.next);
        (self.fixed, self.spatial, self.grip) = (fixed, spatial, suction);
        self.time += DT;
        Ok(())
    }

    fn arm_tip(&self) -> Vec3 {
        let p = self.pose(self.links[1]);
        p.transform_point(Vec3::X * ARM[1])
    }
}

impl Scene for Rig {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            let (rail, lift, suction) = plan(self.time);
            self.substep(rail, lift, suction)?;
        }
        let k = tendon_kinematics(&self.model, &self.state, self.cable)?;
        self.wraps = self.wraps.max(k.arcs.len());
        let z = self.arm_tip().z;
        self.tip_range = [self.tip_range[0].min(z), self.tip_range[1].max(z)];
        let q = self.state.joint_q.host()?;
        self.curl = self.curl.max(q[2] + q[3] + q[4]);
        for b in self.boxes {
            self.lift = self.lift.max(self.pose(b).position.z - BOX);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.cuboid(
            Transform::from_translation(z_up(Vec3::new(0.1, 0.0, -0.02))),
            Vec3::new(1.9, 0.02, 0.6),
            palette::GRAPHITE,
        );
        let site = |s: SiteId| {
            self.model
                .site_world_pose(s, &self.state)
                .unwrap_or(Transform::IDENTITY)
        };
        let back = Vec3::Y * -0.07;
        let mast = BASE + MAST + back;
        canvas.cylinder(
            z_up(Vec3::new(BASE.x, back.y, 0.0)),
            z_up(mast),
            0.025,
            palette::STEEL,
        );
        for joint in [BASE, BASE + MAST] {
            canvas.cylinder(
                z_up(joint + back),
                z_up(joint + Vec3::Y * 0.03),
                0.012,
                palette::STEEL,
            );
        }
        let anchor = BASE + ANCHOR;
        canvas.cylinder(
            z_up(Vec3::new(anchor.x, 0.0, 0.0)),
            z_up(anchor),
            0.015,
            palette::STEEL,
        );
        canvas.cuboid(
            Transform::from_translation(z_up(anchor)),
            Vec3::splat(0.025),
            palette::GRAPHITE,
        );
        let pulley = site(self.pulley);
        let axis = pulley.rotation * Vec3::Z * 0.03;
        canvas.cylinder(
            z_up(pulley.position - axis),
            z_up(pulley.position + axis),
            PULLEY_R,
            palette::SKY,
        );
        for (i, body) in self.links.iter().enumerate() {
            let p = self.pose(*body);
            canvas.capsule(
                z_up(p.position),
                z_up(p.transform_point(Vec3::X * ARM[i])),
                0.028,
                palette::IVORY,
            );
        }
        canvas.ball(
            z_up(site(self.knuckle).position),
            KNUCKLE_R,
            palette::VIOLET,
        );
        if let Ok(k) = tendon_kinematics(&self.model, &self.state, self.cable) {
            for branch in k.polyline(16) {
                let pts: Vec<Vec3> = branch.into_iter().map(z_up).collect();
                canvas.polyline(&pts, 0.008, palette::CORAL);
            }
        }
        for (i, body) in self.finger.iter().enumerate() {
            let p = self.pose(*body);
            canvas.capsule(
                z_up(p.position),
                z_up(p.transform_point(Vec3::Z * FINGER[i])),
                0.03 - 0.004 * i as f64,
                palette::AMBER,
            );
        }
        canvas.cuboid(
            Transform::from_translation(z_up(FINGER_BASE - Vec3::Z * 0.12)),
            Vec3::new(0.06, 0.12, 0.06),
            palette::GRAPHITE,
        );
        canvas.cuboid(
            Transform::from_translation(z_up(RAIL + Vec3::new(0.65, 0.0, 0.08))),
            Vec3::new(0.85, 0.03, 0.03),
            palette::STEEL,
        );
        let pad = self.pose(self.pad);
        canvas.cylinder(
            z_up(pad.position),
            z_up(Vec3::new(pad.position.x, 0.0, RAIL.z + 0.08)),
            0.018,
            palette::STEEL,
        );
        let cup = if self.grip > 0.5 {
            palette::LIME
        } else {
            palette::GRAPHITE
        };
        canvas.cuboid(
            Transform::from_translation(z_up(pad.position)),
            Vec3::new(PAD.x, PAD.z, PAD.y),
            cup,
        );
        for x in PLACE {
            canvas.cuboid(
                Transform::from_translation(z_up(Vec3::new(RAIL.x + x, 0.0, 0.002))),
                Vec3::new(BOX + 0.02, 0.002, BOX + 0.02),
                palette::mix(palette::TEAL, palette::GRAPHITE, 0.5),
            );
        }
        for b in self.boxes {
            let p = self.pose(b);
            let pose = Transform::new(
                z_up(p.position),
                Quat::from_rotation_x(-std::f64::consts::FRAC_PI_2) * p.rotation,
            );
            canvas.cuboid(pose, Vec3::splat(BOX), palette::BRICK);
        }
        let force = |i: usize| self.forces.get(i).map_or(0.0, |s| s.force);
        if let Some(s) = self.spatial.first() {
            canvas.text(format!(
                "cable length {:6.3} m  motor pull {:6.1} N  damping {:6.2} N",
                s.length,
                force(0),
                s.force
            ));
        }
        if let Some(f) = self.fixed.first() {
            canvas.text(format!(
                "flexor tendon {:6.3} rad  motor {:5.2} N m  spring {:6.2} N m",
                f.length,
                force(1),
                f.force
            ));
        }
        canvas.text(format!(
            "gantry servos  rail {:7.1} N  lift {:7.1} N",
            force(2),
            force(3)
        ));
        canvas.text(format!(
            "suction {:>3}  contacts held {}",
            if self.grip > 0.5 { "on" } else { "off" },
            self.held
        ));
        let [a, b] = self.boxes.map(|b| self.pose(b).position);
        canvas.text(format!(
            "boxes at x {:5.2} {:5.2} m, height {:5.3} {:5.3} m",
            a.x,
            b.x,
            a.z - BOX,
            b.z - BOX
        ));
        canvas.text(format!("peak box lift {:6.3} m", self.lift));
    }

    fn sample(&self) -> Result<Sample> {
        let finite = self.state.joint_q.host()?.iter().all(|q| q.is_finite())
            && self
                .state
                .body_q
                .host()?
                .iter()
                .all(|p| p.position.is_finite());
        let low = self
            .boxes
            .iter()
            .map(|b| self.pose(*b).position.z - BOX)
            .fold(f64::INFINITY, f64::min);
        Ok(Sample {
            finite,
            energy: None,
            clearance: Some(low),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let placed = self
            .boxes
            .iter()
            .zip(PLACE)
            .filter(|(b, x)| {
                (self.pose(**b).position - Vec3::new(RAIL.x + x, 0.0, BOX)).length() < 0.05
            })
            .count();
        vec![
            Check::at_least("cable wraps engaged at once", self.wraps as f64, 2.0, ""),
            Check::at_least(
                "arm tip lift range",
                self.tip_range[1] - self.tip_range[0],
                0.1,
                "m",
            ),
            Check::at_least("finger curl (sum of joints)", self.curl, 0.6, "rad"),
            Check::at_least("peak box lift", self.lift, 0.2, "m"),
            Check::at_least("boxes set on their markers", placed as f64, 2.0, ""),
        ]
    }
}
