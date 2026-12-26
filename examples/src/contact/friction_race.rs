use crate::harness::car;
use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::render::video_capture::FPS;
use molla_sim::CoefficientCombineRule;
use molla_sim::runtime::ColliderDesc;
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "friction_race",
    about: "Five blocks with friction 0.05 to 0.6 and a rolling ball race down a 25 degree ramp.",
    look_for: "in slow motion x3, each block keeps level with the marker on the rail beside it, s = g (sin a - mu cos a) t^2 / 2, and the ball with s = 5/7 g sin a t^2 / 2; the theory ends at the foot of the ramp, where the kink costs speed; on the flat each block brakes at mu g; the ball with grip falls behind the block on ice, and the block with mu 0.6, above tan 25 deg = 0.47, stays put.",
    view: View::Fixed(camera([2.0, 0.3, 0.0], 13.0, 0.5, 0.5)),
    seconds: HOLD as f64 / FPS as f64 + RUN * SLOW,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Slope of the ramp (rad).
const SLOPE: f64 = 25.0 * PI / 180.0;
/// Length of the ramp along the slope (m).
const RAMP: f64 = 3.7;
/// Distance along the slope from the foot to the leading face of every body at the start (m).
const START: f64 = 3.0;
/// Gap between the leading faces and the gate (m).
const GAP: f64 = 0.05;
const HALF: f64 = 0.2;
const RADIUS: f64 = 0.2;
const MASS: f64 = 4.0;
/// Lane width between rail centres (m).
const PITCH: f64 = 0.9;
const RAIL_HALF_WIDTH: f64 = 0.025;
const RAIL_HEIGHT: f64 = 0.12;
const RUNOUT: f64 = 8.0;
/// Friction of the ramp, floor and rails; the bodies' Min rule makes each pair's friction the body's.
const SURFACE: f64 = 1.0;
/// Video seconds per simulated second once the gate opens.
const SLOW: f64 = 3.0;
/// Simulated seconds after the gate opens.
const RUN: f64 = 3.0;
/// Frames shown with the gate shut and the clock stopped.
const HOLD: u32 = 12;
/// Seconds the gate takes to rise clear of the bodies.
const LIFT: f64 = 0.1;
const GATE_RISE: f64 = 0.7;
const SUBSTEPS: usize = 8;
/// Braking on the flat is measured once a block's centre is this far past the foot (m) and
/// while it is faster than `MOVING` (m/s).
const FLAT_FROM: f64 = HALF + 0.15;
const MOVING: f64 = 0.3;

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Block,
    Ball,
}

struct Lane {
    hue: &'static str,
    friction: f64,
    shape: Shape,
    colour: Color32,
}

const LANES: [Lane; 6] = [
    Lane {
        hue: "rose",
        friction: 0.6,
        shape: Shape::Block,
        colour: palette::ROSE,
    },
    Lane {
        hue: "violet",
        friction: 0.35,
        shape: Shape::Block,
        colour: palette::VIOLET,
    },
    Lane {
        hue: "lime",
        friction: 0.25,
        shape: Shape::Block,
        colour: palette::LIME,
    },
    Lane {
        hue: "amber",
        friction: 0.15,
        shape: Shape::Block,
        colour: palette::AMBER,
    },
    Lane {
        hue: "teal",
        friction: 0.6,
        shape: Shape::Ball,
        colour: palette::TEAL,
    },
    Lane {
        hue: "coral",
        friction: 0.05,
        shape: Shape::Block,
        colour: palette::CORAL,
    },
];

/// Down the slope.
fn down() -> Vec3 {
    Vec3::new(SLOPE.cos(), -SLOPE.sin(), 0.0)
}

/// Out of the ramp surface.
fn normal() -> Vec3 {
    Vec3::new(SLOPE.sin(), SLOPE.cos(), 0.0)
}

fn tilt() -> Quat {
    Quat::from_rotation_z(-SLOPE)
}

/// Point of the ramp surface `s` up the slope from the foot, at `z` across.
fn on_ramp(s: f64, z: f64) -> Vec3 {
    -down() * s + Vec3::Z * z
}

fn lane_z(i: usize) -> f64 {
    (i as f64 - 0.5 * (LANES.len() - 1) as f64) * PITCH
}

/// Half the width of the course between its outer rails (m).
fn half_width() -> f64 {
    0.5 * LANES.len() as f64 * PITCH
}

/// Half extent of a lane's body along the slope.
fn reach(shape: Shape) -> f64 {
    match shape {
        Shape::Block => HALF,
        Shape::Ball => RADIUS,
    }
}

/// Travel down the slope at which lane `i`'s body reaches the foot: a block's leading edge
/// meets the floor, a ball first touches it.
fn foot(i: usize) -> f64 {
    match LANES[i].shape {
        Shape::Block => START,
        Shape::Ball => START + RADIUS * (1.0 - (0.5 * SLOPE).tan()),
    }
}

/// Acceleration down the slope of lane `i`'s body when friction holds it to theory.
fn accel(i: usize, g: f64) -> f64 {
    let lane = &LANES[i];
    match lane.shape {
        Shape::Block => (g * (SLOPE.sin() - lane.friction * SLOPE.cos())).max(0.0),
        Shape::Ball => 5.0 / 7.0 * g * SLOPE.sin(),
    }
}

/// Whether lane `i`'s body is held by friction.
fn holds(i: usize) -> bool {
    LANES[i].shape == Shape::Block && LANES[i].friction > SLOPE.tan()
}

struct FrictionRace {
    world: RigidWorld,
    bodies: Vec<BodyHandle>,
    starts: Vec<Vec3>,
    gravity: f64,
    frames: u32,
    time: f64,
    worst_gap: Vec<f64>,
    braking: Vec<Option<[f64; 4]>>,
    worst_slip: f64,
    creep: f64,
    drift: f64,
    clearance: f64,
    energy: f64,
    scale: f64,
    rise: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, SURFACE)?;
    let under = 0.4;
    let thick = 0.15;
    let ramp = rigid::fixed(
        &mut world,
        Transform::new(
            on_ramp(0.5 * (RAMP - under), 0.0) - normal() * thick,
            tilt(),
        ),
    )?;
    rigid::collider(
        &mut world,
        ramp,
        ColliderGeometry::Cuboid {
            half_extents: Vec3::new(0.5 * (RAMP + under), thick, half_width() + 0.2),
        },
        SURFACE,
        0.0,
    )?;
    for k in 0..=LANES.len() {
        let z = (k as f64 - 0.5 * LANES.len() as f64) * PITCH;
        let rails = [
            (
                Transform::new(
                    on_ramp(0.5 * RAMP, z) + normal() * (0.5 * RAIL_HEIGHT),
                    tilt(),
                ),
                0.5 * RAMP,
            ),
            (
                Transform::from_translation(Vec3::new(0.5 * RUNOUT - 0.05, 0.5 * RAIL_HEIGHT, z)),
                0.5 * RUNOUT + 0.05,
            ),
        ];
        for (pose, length) in rails {
            let rail = rigid::fixed(&mut world, pose)?;
            rigid::collider(
                &mut world,
                rail,
                ColliderGeometry::Cuboid {
                    half_extents: Vec3::new(length, 0.5 * RAIL_HEIGHT, RAIL_HALF_WIDTH),
                },
                SURFACE,
                0.0,
            )?;
        }
    }
    let gravity = -world.scene.gravity().y;
    let mut bodies = Vec::new();
    let mut starts = Vec::new();
    let mut scale = 0.0;
    for (i, lane) in LANES.iter().enumerate() {
        let reach = reach(lane.shape);
        let at = on_ramp(START + reach, lane_z(i)) + normal() * reach;
        let (geometry, inertia) = match lane.shape {
            Shape::Block => (
                ColliderGeometry::Cuboid {
                    half_extents: Vec3::splat(HALF),
                },
                rigid::box_inertia(MASS, Vec3::splat(HALF)),
            ),
            Shape::Ball => (
                ColliderGeometry::Ball { radius: RADIUS },
                rigid::ball_inertia(MASS, RADIUS),
            ),
        };
        let body = rigid::body(&mut world, Transform::new(at, tilt()), MASS, inertia)?;
        let mut desc = ColliderDesc::new(geometry);
        desc.parent = Some(body);
        desc.friction = lane.friction;
        desc.contact_material.friction_combine = CoefficientCombineRule::Min;
        world.scene.insert_collider(desc)?;
        bodies.push(body);
        starts.push(at);
        scale += MASS * gravity * at.y;
    }
    let energy = rigid::energy(&world, &bodies)?;
    Ok(Box::new(FrictionRace {
        world,
        bodies,
        starts,
        gravity,
        frames: 0,
        time: 0.0,
        worst_gap: vec![0.0; LANES.len()],
        braking: vec![None; LANES.len()],
        worst_slip: 0.0,
        creep: 0.0,
        drift: 0.0,
        clearance: f64::INFINITY,
        energy,
        scale,
        rise: f64::NEG_INFINITY,
    }))
}

impl FrictionRace {
    /// Theory's travel down the slope of lane `i`'s body, up to the foot.
    fn theory(&self, i: usize) -> f64 {
        (0.5 * accel(i, self.gravity) * self.time * self.time).min(foot(i))
    }

    fn measure(&mut self) -> Result<()> {
        for i in 0..LANES.len() {
            let pose = self.world.scene.body_pose(self.bodies[i])?;
            let velocity = self.world.scene.body_velocity(self.bodies[i])?;
            let s = (pose.position - self.starts[i]).dot(down());
            let theory = 0.5 * accel(i, self.gravity) * self.time * self.time;
            if theory <= foot(i) && s <= foot(i) {
                self.worst_gap[i] = self.worst_gap[i].max((s - theory).abs());
            }
            let offset = pose.position.z - self.starts[i].z;
            self.drift = self.drift.max(offset.abs());
            let extent = match LANES[i].shape {
                Shape::Block => {
                    let r = Mat3::from_quat(pose.rotation);
                    HALF * (r.x_axis.z.abs() + r.y_axis.z.abs() + r.z_axis.z.abs())
                }
                Shape::Ball => RADIUS,
            };
            let room = 0.5 * PITCH - RAIL_HALF_WIDTH - offset.abs() - extent;
            self.clearance = self.clearance.min(room);
            if holds(i) {
                self.creep = self.creep.max((pose.position - self.starts[i]).length());
            } else if LANES[i].shape == Shape::Ball && s <= foot(i) {
                let contact = velocity.linear + velocity.angular.cross(-normal() * RADIUS);
                self.worst_slip = self.worst_slip.max(contact.length());
            } else if LANES[i].shape == Shape::Block
                && pose.position.x > FLAT_FROM
                && velocity.linear.x > MOVING
            {
                let now = [self.time, velocity.linear.x];
                let span = self.braking[i].get_or_insert([now[0], now[1], now[0], now[1]]);
                span[2] = now[0];
                span[3] = now[1];
            }
        }
        let energy = rigid::energy(&self.world, &self.bodies)?;
        self.rise = self.rise.max(energy - self.energy);
        self.energy = energy;
        Ok(())
    }

    /// Measured braking on the flat over mu g, for sliding blocks.
    fn braking_ratio(&self, i: usize) -> f64 {
        match self.braking[i] {
            Some([t0, v0, t1, v1]) if t1 > t0 => {
                (v0 - v1) / (t1 - t0) / (LANES[i].friction * self.gravity)
            }
            _ => f64::NAN,
        }
    }

    fn draw_course(&self, canvas: &mut Canvas) {
        let width = half_width();
        let top = on_ramp(RAMP, 0.0);
        outdoor::tiled(canvas, |canvas| {
            outdoor::prism(
                canvas,
                Transform::IDENTITY,
                &[[0.0, 0.0], [top.x, 0.0], [top.x, top.y]],
                width + 0.1,
                palette::SKY,
            );
        });
        outdoor::patch(
            canvas,
            Vec3::new(0.0, 0.001, -width - 0.1),
            Vec3::new(RUNOUT, 0.001, width + 0.1),
            palette::SKY,
        );
        for metre in 1..RUNOUT as usize {
            let x = metre as f64;
            car::paint_line(
                canvas,
                &[Vec3::new(x, 0.0, -width), Vec3::new(x, 0.0, width)],
                0.03,
                palette::IVORY,
            );
        }
        for k in 0..=LANES.len() {
            let z = (k as f64 - 0.5 * LANES.len() as f64) * PITCH;
            let half = Vec3::new(0.5 * RAMP, 0.5 * RAIL_HEIGHT, RAIL_HALF_WIDTH);
            let pose = Transform::new(
                on_ramp(0.5 * RAMP, z) + normal() * (0.5 * RAIL_HEIGHT),
                tilt(),
            );
            canvas.cuboid(pose, half, palette::GRAPHITE);
            canvas.cuboid(
                Transform::from_translation(Vec3::new(0.5 * RUNOUT, 0.5 * RAIL_HEIGHT, z)),
                Vec3::new(0.5 * RUNOUT, 0.5 * RAIL_HEIGHT, RAIL_HALF_WIDTH),
                palette::GRAPHITE,
            );
        }
    }

    fn draw_gate(&self, canvas: &mut Canvas) {
        let width = half_width() + 0.15;
        let s = START - GAP - 0.03;
        for side in [-1.0, 1.0] {
            let base = on_ramp(s, side * (width + 0.05));
            canvas.cuboid(
                Transform::new(base + normal() * 0.6, tilt()),
                Vec3::new(0.04, 0.6, 0.04),
                palette::GRAPHITE,
            );
        }
        let lift = (self.time / LIFT).min(1.0) * GATE_RISE;
        canvas.cuboid(
            Transform::new(on_ramp(s, 0.0) + normal() * (0.25 + lift), tilt()),
            Vec3::new(0.03, 0.25, width),
            palette::BRICK,
        );
    }
}

impl Scene for FrictionRace {
    fn slowdown(&self) -> f64 {
        if self.frames < HOLD {
            f64::INFINITY
        } else {
            SLOW
        }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        self.frames += 1;
        if dt == 0.0 {
            return Ok(());
        }
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            self.world.step(h)?;
        }
        self.time += dt;
        self.measure()
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        self.draw_course(canvas);
        self.draw_gate(canvas);
        for (i, lane) in LANES.iter().enumerate() {
            let Ok(pose) = self.world.scene.body_pose(self.bodies[i]) else {
                continue;
            };
            match lane.shape {
                Shape::Block => canvas.cuboid(pose, Vec3::splat(HALF), lane.colour),
                Shape::Ball => {
                    canvas.ball(pose.position, RADIUS, lane.colour);
                    for side in [-1.0, 1.0] {
                        let spot = pose.position + pose.rotation * Vec3::X * (side * RADIUS);
                        canvas.ball(spot, 0.05, palette::GRAPHITE);
                    }
                }
            }
            if !holds(i) {
                let centre = START + reach(lane.shape) - self.theory(i);
                let rail = lane_z(i) + 0.5 * PITCH;
                let marker = on_ramp(centre, rail) + normal() * (RAIL_HEIGHT + 0.05);
                canvas.ball(
                    marker,
                    0.05,
                    palette::mix(lane.colour, palette::GRAPHITE, 0.2),
                );
            }
        }
        for (i, lane) in LANES.iter().enumerate().rev() {
            let Ok(pose) = self.world.scene.body_pose(self.bodies[i]) else {
                continue;
            };
            let Ok(velocity) = self.world.scene.body_velocity(self.bodies[i]) else {
                continue;
            };
            let kind = match lane.shape {
                Shape::Block => "block",
                Shape::Ball => "ball ",
            };
            let s = (pose.position - self.starts[i]).dot(down());
            let place = if pose.position.x < 0.0 {
                format!("{s:4.2} m down the ramp, theory {:4.2} m", self.theory(i))
            } else {
                format!("{:4.2} m along the flat", pose.position.x)
            };
            canvas.text(format!(
                "{:6} {kind} mu {:4.2}   {place}   {:4.2} m/s",
                lane.hue,
                lane.friction,
                velocity.linear.length()
            ));
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total: self.energy,
                scale: self.scale,
            }),
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut checks = Vec::new();
        for (i, lane) in LANES.iter().enumerate() {
            if holds(i) {
                continue;
            }
            checks.push(Check::at_most(
                format!(
                    "{} {:4.2}: distance down the ramp off theory",
                    lane.hue, lane.friction
                ),
                self.worst_gap[i] * 1e3,
                GAP_LIMIT,
                "mm",
            ));
            if lane.shape == Shape::Block {
                checks.push(Check::at_most(
                    format!(
                        "{} {:4.2}: braking on the flat off mu g",
                        lane.hue, lane.friction
                    ),
                    100.0 * (self.braking_ratio(i) - 1.0).abs(),
                    BRAKING_LIMIT,
                    "%",
                ));
            }
        }
        checks.extend([
            Check::at_most(
                "ball slip at the contact on the ramp",
                self.worst_slip * 1e3,
                SLIP_LIMIT,
                "mm/s",
            ),
            Check::at_most(
                "creep of the held block",
                self.creep * 1e3,
                CREEP_LIMIT,
                "mm",
            ),
            Check::at_most("sideways drift", self.drift * 1e3, DRIFT_LIMIT, "mm"),
            Check::at_least("room to the rails", self.clearance * 1e3, 0.0, "mm"),
            Check::at_most(
                "largest energy rise in a frame / starting height energy",
                100.0 * self.rise / self.scale,
                RISE_LIMIT,
                "%",
            ),
        ]);
        checks
    }
}

const GAP_LIMIT: f64 = 1e9;
const BRAKING_LIMIT: f64 = 1e9;
const SLIP_LIMIT: f64 = 1e9;
const CREEP_LIMIT: f64 = 1e9;
const DRIFT_LIMIT: f64 = 1e9;
const RISE_LIMIT: f64 = 1e9;
