//! Wheeled machines for gallery scenes: chassis, steered knuckles and wheels on
//! `RigidWorld`, driven through `molla_solvers::vehicle`, and their drawing.

use super::Result;
use super::look::{Canvas, palette};
use eframe::egui::Color32;
use molla_core::WorldId;
use molla_math::{Mat3, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry, JointDesc};
use molla_sim::{BodyParams, JointType, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::vehicle::{SteerJoint, SteeringMotor, Vehicle, VehicleWheel};
use molla_solvers::wheel_forces::{FrictionGrid, WheelDesc};
use molla_vehicle::TireModel;
use std::sync::Arc;

pub const G: f64 = 9.81;

/// Height of tyre and track marks over the ground markings they cross (m).
pub const MARK: f64 = 0.005;

/// Seconds of film a drawn ground force is averaged over.
pub const ARROW_MEAN: f64 = 0.1;

/// Length below which a force arrow is drawn thinner, in proportion (m).
pub const ARROW_FULL: f64 = 0.2;

/// A wheel's ground force and slip as drawn: running means over [`ARROW_MEAN`] of film.
#[derive(Clone, Copy, Default)]
pub struct WheelArrow {
    /// Force in the ground plane (N).
    pub force: Vec3,
    pub slip: f64,
    /// Point the arrow starts from.
    pub point: Vec3,
}

impl WheelArrow {
    /// Moves the means toward `force` and `slip` over a step `film_dt` seconds of film long;
    /// the exponential mean with time constant `ARROW_MEAN / 2` weighs the past as a window
    /// `ARROW_MEAN` long does on average.
    pub fn update(&mut self, force: Vec3, slip: f64, point: Vec3, film_dt: f64) {
        let rate = 1.0 - (-2.0 * film_dt / ARROW_MEAN).exp();
        self.force += (force - self.force) * rate;
        self.slip += (slip - self.slip) * rate;
        self.point = point;
    }

    /// Tip of the arrow drawn at `per_newton` metres per newton.
    pub fn tip(&self, per_newton: f64) -> Vec3 {
        self.start() + self.force * per_newton
    }

    fn start(&self) -> Vec3 {
        self.point + Vec3::Y * 0.02
    }

    /// Arrow coloured from grip (green) to sliding (red), thinner in proportion below
    /// [`ARROW_FULL`] so it shrinks to nothing with the force.
    pub fn draw(&self, canvas: &mut Canvas, per_newton: f64) {
        let (start, tip) = (self.start(), self.tip(per_newton));
        let size = ((tip - start).length() / ARROW_FULL).min(1.0);
        if size <= 0.0 {
            return;
        }
        let colour = palette::mix(
            palette::LIME,
            palette::CORAL,
            (self.slip / 0.12).clamp(0.0, 1.0),
        );
        canvas.cylinder(start, tip, 0.035 * size, colour);
        canvas.ball(tip, 0.07 * size, colour);
    }
}

/// Tyre for a wheel of `radius` under a static `load`.
pub type Tyre = fn(f64, f64) -> Arc<dyn TireModel>;

#[derive(Clone)]
pub struct MachineSpec {
    pub chassis_mass: f64,
    /// Half extents of the drawn body.
    pub body_half: Vec3,
    /// Draws a cabin on top of the body.
    pub cabin: bool,
    pub wheel_mass: f64,
    pub wheel_inertia: f64,
    pub radius: f64,
    /// Radius of the front wheels, if it is another one.
    pub front_radius: Option<f64>,
    pub width: f64,
    pub wheelbase: f64,
    /// Chassis centre of mass ahead of the rear axle.
    pub com_ahead: f64,
    pub com_height: f64,
    pub track: f64,
    pub tyre: Tyre,
    pub brake_torque: f64,
}

impl MachineSpec {
    pub fn total_mass(&self) -> f64 {
        self.chassis_mass + 4.0 * self.wheel_mass
    }

    /// Radius of the wheels of the front or rear axle.
    pub fn wheel_radius(&self, front: bool) -> f64 {
        self.front_radius.filter(|_| front).unwrap_or(self.radius)
    }

    /// Static load on one wheel of the front or rear axle.
    pub fn wheel_load(&self, front: bool) -> f64 {
        let share = if front {
            self.com_ahead / self.wheelbase
        } else {
            1.0 - self.com_ahead / self.wheelbase
        };
        0.5 * self.chassis_mass * G * share + self.wheel_mass * G
    }
}

pub struct Machine {
    pub chassis: BodyHandle,
    pub vehicle: Vehicle,
    pub spec: MachineSpec,
    pub knuckles: Vec<BodyHandle>,
    /// Drawn ground force of each of `vehicle`'s wheels, in order.
    pub arrows: Vec<WheelArrow>,
}

/// Flat static ground with its top face at y = 0, registered as wheel ground.
pub fn wheel_ground(
    world: &mut RigidWorld,
    half: Vec3,
    friction: f64,
    grid: Option<FrictionGrid>,
) -> Result<()> {
    let mut ground = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(half.x, 0.5, half.z),
    });
    ground.pose = Transform::from_translation(Vec3::new(0.0, -0.5, 0.0));
    ground.friction = friction;
    let ground = world.scene.insert_collider(ground)?;
    world.wheels.register_ground(&world.scene, ground, grid)?;
    Ok(())
}

fn body(
    world: &mut RigidWorld,
    id: WorldId,
    at: Vec3,
    mass: f64,
    inertia: Mat3,
) -> Result<BodyHandle> {
    Ok(world.scene.insert_body(BodyDesc {
        params: BodyParams::new()
            .with_pose(Transform::from_translation(at))
            .with_world(id),
        additional_mass: Some(MassProperties {
            mass,
            local_com: Vec3::ZERO,
            inertia,
        }),
        ..Default::default()
    })?)
}

/// Four-wheeled machine facing +X with its rear axle centre above `rear_axle`.
pub fn build(world: &mut RigidWorld, spec: MachineSpec, rear_axle: Vec3) -> Result<Machine> {
    build_in(world, WorldId(0), spec, rear_axle)
}

/// [`build`] with every body of the machine in world `id` of the scene.
pub fn build_in(
    world: &mut RigidWorld,
    id: WorldId,
    spec: MachineSpec,
    rear_axle: Vec3,
) -> Result<Machine> {
    let com = rear_axle + Vec3::new(spec.com_ahead, spec.com_height, 0.0);
    let h = spec.body_half;
    let m = spec.chassis_mass;
    let chassis = body(
        world,
        id,
        com,
        m,
        Mat3::from_diagonal(Vec3::new(
            m * (h.y * h.y + h.z * h.z) / 3.0,
            m * (h.x * h.x + h.z * h.z) / 3.0,
            m * (h.x * h.x + h.y * h.y) / 3.0,
        )),
    )?;
    let spin_inertia = Mat3::from_diagonal(Vec3::new(0.6, 0.6, 1.0) * spec.wheel_inertia);
    let mut wheels = Vec::new();
    let mut knuckles = Vec::new();
    for (front, z) in [(true, -1.0), (true, 1.0), (false, -1.0), (false, 1.0)] {
        let load = spec.wheel_load(front);
        let radius = spec.wheel_radius(front);
        let normal_stiffness = load / (0.015 * radius);
        let along = if front { spec.wheelbase } else { 0.0 };
        let hub = rear_axle
            + Vec3::new(
                along,
                radius - load / normal_stiffness,
                z * 0.5 * spec.track,
            );
        let wheel_mass = if front {
            spec.wheel_mass - 2.0
        } else {
            spec.wheel_mass
        };
        let wheel = body(world, id, hub, wheel_mass, spin_inertia)?;
        let (carrier, steer, frame) = if front {
            let knuckle = body(world, id, hub, 2.0, Mat3::IDENTITY * 0.05)?;
            let joint = world.scene.insert_joint(JointDesc {
                parent: Some(chassis),
                child: knuckle,
                kind: JointType::Revolute,
                frame_parent: Transform::from_translation(hub - com),
                frame_child: Transform::IDENTITY,
                axis: Vec3::Y,
            })?;
            knuckles.push(knuckle);
            let steer = SteerJoint {
                joint,
                sign: 1.0,
                along,
                lateral: -z * 0.5 * spec.track,
            };
            (knuckle, Some(steer), Transform::IDENTITY)
        } else {
            (chassis, None, Transform::from_translation(hub - com))
        };
        let spin = world.scene.insert_joint(JointDesc {
            parent: Some(carrier),
            child: wheel,
            kind: JointType::Revolute,
            frame_parent: frame,
            frame_child: Transform::IDENTITY,
            axis: -Vec3::Z,
        })?;
        world.wheels.insert(
            &world.scene,
            WheelDesc {
                body: wheel,
                spin_joint: spin,
                heading_body: carrier,
                local_heading: Vec3::X,
                local_hub: Vec3::ZERO,
                spin_sign: 1.0,
                radius,
                normal_stiffness,
                normal_damping: 0.4 * (normal_stiffness * load / G).sqrt(),
                tire: (spec.tyre)(radius, load),
            },
        )?;
        wheels.push(VehicleWheel {
            body: wheel,
            steer,
            brake_torque: spec.brake_torque,
            handbrake_torque: 0.0,
        });
    }
    let steering = SteeringMotor {
        stiffness: 40.0 * spec.chassis_mass,
        damping: 0.8 * spec.chassis_mass,
        max_torque: 4.0 * spec.chassis_mass,
        max_angle: 0.6,
    };
    Ok(Machine {
        chassis,
        arrows: vec![WheelArrow::default(); wheels.len()],
        vehicle: Vehicle::new(wheels, spec.wheelbase, steering),
        spec,
        knuckles,
    })
}

impl Machine {
    pub fn pose(&self, world: &RigidWorld) -> Transform {
        world
            .scene
            .body_pose(self.chassis)
            .unwrap_or(Transform::IDENTITY)
    }

    pub fn velocity(&self, world: &RigidWorld) -> SpatialVector {
        world
            .scene
            .body_velocity(self.chassis)
            .unwrap_or(SpatialVector::ZERO)
    }

    pub fn heading(&self, world: &RigidWorld) -> Vec3 {
        self.pose(world).rotation * Vec3::X
    }

    /// Sets every body to move at `speed` along +X with rolling wheels.
    pub fn launch(&self, world: &mut RigidWorld, speed: f64) -> Result<()> {
        let v = Vec3::X * speed;
        for b in std::iter::once(self.chassis).chain(self.knuckles.iter().copied()) {
            world
                .scene
                .set_body_velocity(b, SpatialVector::new(v, Vec3::ZERO))?;
        }
        for w in &self.vehicle.wheels {
            let spin = world.scene.body_pose(w.body)?.rotation * -Vec3::Z;
            world.scene.set_body_velocity(
                w.body,
                SpatialVector::new(
                    v,
                    spin * (speed / self.spec.wheel_radius(w.steer.is_some())),
                ),
            )?;
        }
        Ok(())
    }

    /// Body with a bonnet, lamps and a glazed cabin, and the wheels.
    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas, colour: Color32) {
        let h = self.spec.body_half;
        let body_centre = Vec3::new(0.5 * self.spec.wheelbase - self.spec.com_ahead, 0.1, 0.0);
        let body = self
            .pose(world)
            .compose(&Transform::from_translation(body_centre));
        let on_body = |x, y, z| body.compose(&Transform::from_translation(Vec3::new(x, y, z)));
        let waist = 0.3 * h.y;
        canvas.cuboid(
            on_body(0.0, 0.5 * (waist - h.y), 0.0),
            Vec3::new(h.x, 0.5 * (waist + h.y), h.z),
            colour,
        );
        let shoulder = [0.96 * h.x, 0.88 * h.z];
        taper(
            canvas,
            on_body(0.0, waist, 0.0),
            [h.x, h.z],
            shoulder,
            h.y - waist,
            colour,
        );
        for side in [-0.7, 0.7] {
            for (x, lamp) in [(h.x, palette::IVORY), (-h.x, palette::BRICK)] {
                canvas.cuboid(
                    on_body(x, -0.05 * h.y, side * h.z),
                    Vec3::new(0.01 * h.x, 0.17 * h.y, 0.16 * h.z),
                    lamp,
                );
            }
        }
        if self.spec.cabin {
            let (x, height) = (-0.15 * h.x, 1.3 * h.y);
            let roof = [0.3 * h.x, 0.68 * h.z];
            taper(
                canvas,
                on_body(x, h.y, 0.0),
                [0.52 * h.x, 0.84 * h.z],
                roof,
                height,
                palette::GRAPHITE,
            );
            canvas.cuboid(
                on_body(x, h.y + height, 0.0),
                Vec3::new(1.04 * roof[0], 0.09 * h.y, 1.04 * roof[1]),
                colour,
            );
        }
        self.draw_wheels(world, canvas);
    }

    pub fn draw_wheels(&self, world: &RigidWorld, canvas: &mut Canvas) {
        for wheel in &self.vehicle.wheels {
            let Ok(w) = world.scene.body_pose(wheel.body) else {
                continue;
            };
            let radius = self.spec.wheel_radius(wheel.steer.is_some());
            let axle = w.rotation * Vec3::Z * (0.5 * self.spec.width);
            canvas.cylinder(
                w.position - axle,
                w.position + axle,
                radius,
                palette::GRAPHITE,
            );
            canvas.cylinder(
                w.position - axle * 1.02,
                w.position + axle * 1.02,
                0.55 * radius,
                palette::STEEL,
            );
            let spoke = w.rotation * Vec3::X * (0.8 * radius);
            canvas.cylinder(
                w.position - spoke + axle * 1.05,
                w.position + spoke + axle * 1.05,
                0.05 * radius,
                palette::AMBER,
            );
        }
    }

    /// Latest slip ratio and slip angle of each wheel, in vehicle wheel order.
    pub fn wheel_slips(&self, world: &RigidWorld) -> Vec<(f64, f64)> {
        let samples = world.wheels.samples(&world.scene);
        self.vehicle
            .wheels
            .iter()
            .map(|w| {
                samples
                    .iter()
                    .rfind(|s| s.wheel == w.body && s.dt > 0.0)
                    .map_or((0.0, 0.0), |s| (s.output.slip_ratio, s.output.slip_angle))
            })
            .collect()
    }

    /// Settles the machine on its tyres with the steering held straight.
    pub fn settle(&mut self, world: &mut RigidWorld, seconds: f64) -> Result<()> {
        let dt = 1.0 / 120.0;
        for _ in 0..(seconds / dt) as usize {
            self.vehicle.step(world, Default::default(), dt)?;
        }
        Ok(())
    }

    /// Moves each wheel's drawn force toward its mean ground force over the solver substeps
    /// of the last world step, which lasted `film_dt` seconds of film; substeps off the
    /// ground count as no force.
    pub fn track_forces(&mut self, world: &RigidWorld, film_dt: f64) {
        let samples = world.wheels.samples(&world.scene);
        for (wheel, arrow) in self.vehicle.wheels.iter().zip(&mut self.arrows) {
            let (mut force, mut slid, mut time, mut point) = (Vec3::ZERO, 0.0, 0.0, None);
            for s in samples
                .iter()
                .filter(|s| s.wheel == wheel.body && s.dt > 0.0)
            {
                let o = &s.output;
                if o.in_contact {
                    force += (o.force - o.normal * o.force.dot(o.normal)) * s.dt;
                    slid += slip(o.slip_ratio, o.slip_angle) * s.dt;
                    point = Some(o.contact_point);
                }
                time += s.dt;
            }
            let under = world.scene.body_pose(wheel.body).map(|pose| {
                pose.position - Vec3::Y * self.spec.wheel_radius(wheel.steer.is_some())
            });
            let Some(point) = point.or(under.ok()) else {
                continue;
            };
            let (force, slid) = if time > 0.0 {
                (force / time, slid / time)
            } else {
                (Vec3::ZERO, 0.0)
            };
            arrow.update(force, slid, point, film_dt);
        }
    }

    /// Ground force arrows of the wheels as [`Machine::track_forces`] averaged them.
    pub fn draw_forces(&self, canvas: &mut Canvas, per_newton: f64) {
        for arrow in &self.arrows {
            arrow.draw(canvas, per_newton);
        }
    }
}

/// Box narrowing from `base` to `top` half sizes (x, z) over `height`; `pose` is at the base centre.
pub fn taper(
    canvas: &mut Canvas,
    pose: Transform,
    base: [f64; 2],
    top: [f64; 2],
    height: f64,
    colour: Color32,
) {
    let ring = |half: [f64; 2], y: f64| {
        [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
            .map(|(x, z)| pose.transform_point(Vec3::new(x * half[0], y, z * half[1])))
    };
    let (low, high) = (ring(base, 0.0), ring(top, height));
    let inside = pose.transform_point(Vec3::Y * 0.5 * height);
    for i in 0..4 {
        let j = (i + 1) % 4;
        canvas.quad([low[i], low[j], high[j], high[i]], inside, colour);
    }
    canvas.quad(low, inside, colour);
    canvas.quad(high, inside, colour);
}

/// Height of painted lines and strips, under the tyre marks (m).
pub const PAINT: f64 = 0.6 * MARK;

/// Painted line on the ground through `points`, `width` wide.
pub fn paint_line(canvas: &mut Canvas, points: &[Vec3], width: f64, colour: Color32) {
    for pair in points.windows(2) {
        let (a, b) = (pair[0].with_y(PAINT), pair[1].with_y(PAINT));
        let side = Vec3::Y.cross(b - a).normalize_or_zero() * (0.5 * width);
        if side == Vec3::ZERO {
            continue;
        }
        let ends = [a - side, a + side, b + side, b - side];
        canvas.quad(ends, 0.5 * (a + b) - Vec3::Y, colour);
    }
}

/// Painted rectangle on the ground between the corners `a` and `b`.
pub fn paint_strip(canvas: &mut Canvas, a: Vec3, b: Vec3, colour: Color32) {
    let corners = [
        Vec3::new(a.x, PAINT, a.z),
        Vec3::new(b.x, PAINT, a.z),
        Vec3::new(b.x, PAINT, b.z),
        Vec3::new(a.x, PAINT, b.z),
    ];
    canvas.quad(corners, 0.5 * (a + b).with_y(-2.0), colour);
}

/// Combined slip of a tyre.
pub fn slip(ratio: f64, angle: f64) -> f64 {
    ratio.hypot(angle.tan())
}

/// Tyre marks: the paths of sliding tyres, drawn as dark strips on the ground.
#[derive(Default)]
pub struct SkidMarks {
    trails: Vec<Trail>,
    /// Wheels that slid at the last record, with the trail each one is laying.
    last: Vec<(u64, usize)>,
}

/// Path of one wheel through one slide: its points, the combined slip at each, and its
/// rolling direction where it started.
struct Trail {
    points: Vec<Vec3>,
    slips: Vec<f64>,
    along: Vec3,
}

/// Length of a lone mark and least step between points of a trail, and the longest step
/// that still continues a trail (m).
const PATCH: f64 = 0.24;
const JOIN: f64 = 3.0;

impl SkidMarks {
    /// Records the contacts of `world` whose combined slip exceeds `threshold`.
    pub fn record(&mut self, world: &RigidWorld, threshold: f64) {
        let sliding = world
            .wheels
            .samples(&world.scene)
            .into_iter()
            .filter_map(|sample| {
                let o = &sample.output;
                let s = slip(o.slip_ratio, o.slip_angle);
                let along = o.normal.cross(o.axle).normalize_or(Vec3::X);
                (o.in_contact && sample.dt > 0.0 && s > threshold).then_some((
                    sample.wheel.to_bits(),
                    o.contact_point,
                    along,
                    s,
                ))
            });
        self.lay(sliding);
    }

    /// Adds the sliding contacts of one record. A wheel that slid at the record before
    /// continues its trail once it is `PATCH` past the trail's last point; any other starts a
    /// trail.
    fn lay(&mut self, sliding: impl Iterator<Item = (u64, Vec3, Vec3, f64)>) {
        let mut seen: Vec<(u64, usize)> = Vec::new();
        for (wheel, point, along, s) in sliding {
            let p = point.with_y(MARK);
            let mut before = seen.iter().rev().chain(self.last.iter().rev());
            let open = before
                .find(|(w, _)| *w == wheel)
                .map(|&(_, k)| k)
                .filter(|&k| self.trails[k].end().distance(p) < JOIN);
            let k = match open {
                Some(k) => {
                    let trail = &mut self.trails[k];
                    if trail.end().distance(p) >= PATCH {
                        trail.points.push(p);
                        trail.slips.push(s);
                    }
                    k
                }
                None => {
                    self.trails.push(Trail {
                        points: vec![p],
                        slips: vec![s],
                        along,
                    });
                    self.trails.len() - 1
                }
            };
            seen.push((wheel, k));
        }
        self.last = seen;
    }

    pub fn draw(&self, canvas: &mut Canvas, width: f64) {
        let shade = |s: f64| {
            palette::mix(
                palette::mix(palette::GRAPHITE, palette::STEEL, 0.1),
                Color32::from_rgb(24, 26, 30),
                (s / 0.5).clamp(0.3, 1.0),
            )
        };
        let half = 0.5 * width;
        for trail in &self.trails {
            let points = &trail.points;
            if let [p] = points.as_slice() {
                let (a, b) = (
                    *p - trail.along * (0.5 * PATCH),
                    *p + trail.along * (0.5 * PATCH),
                );
                let side = Vec3::Y.cross(trail.along).normalize_or(Vec3::Z) * half;
                let corners = [a - side, a + side, b + side, b - side];
                canvas.quad(corners, *p - Vec3::Y, shade(trail.slips[0]));
                continue;
            }
            let steps: Vec<Vec3> = points
                .windows(2)
                .map(|w| (w[1] - w[0]).with_y(0.0).normalize_or(Vec3::X))
                .collect();
            let sides: Vec<Vec3> = (0..points.len())
                .map(|i| {
                    let (before, after) = (steps.get(i.wrapping_sub(1)), steps.get(i));
                    let heading = before.into_iter().chain(after).copied().sum::<Vec3>();
                    Vec3::Y.cross(heading).normalize_or(Vec3::Z) * half
                })
                .collect();
            for i in 0..points.len() - 1 {
                let (a, b) = (points[i], points[i + 1]);
                let corners = [
                    a - sides[i],
                    a + sides[i],
                    b + sides[i + 1],
                    b - sides[i + 1],
                ];
                canvas.quad(corners, 0.5 * (a + b) - Vec3::Y, shade(trail.slips[i + 1]));
            }
        }
    }
}

impl Trail {
    fn end(&self) -> Vec3 {
        self.points[self.points.len() - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tapered_box_is_closed_and_faces_outward() {
        let mut canvas = Canvas::default();
        let (base, top, height) = ([2.0, 1.0], [1.2, 0.6], 0.5);
        taper(
            &mut canvas,
            Transform::from_translation(Vec3::X * 3.0),
            base,
            top,
            height,
            palette::SKY,
        );
        // Divergence theorem: the outward faces enclose the volume of the frustum.
        let volume: f64 = canvas
            .triangles
            .iter()
            .map(|t| t.p[0].dot(t.p[1].cross(t.p[2])) / 6.0)
            .sum();
        let area =
            |s: f64| 4.0 * (base[0] + (top[0] - base[0]) * s) * (base[1] + (top[1] - base[1]) * s);
        let exact = height * (area(0.0) + 4.0 * area(0.5) + area(1.0)) / 6.0;
        assert!((volume - exact).abs() < 1e-12, "{volume} {exact}");
    }

    /// Area of the canvas's triangles, and whether all face up at paint height.
    fn painted(canvas: &Canvas) -> (f64, bool) {
        let area = |t: &[Vec3; 3]| 0.5 * (t[1] - t[0]).cross(t[2] - t[0]).length();
        let up = |t: &[Vec3; 3]| {
            (t[1] - t[0]).cross(t[2] - t[0]).y > 0.0 && t.iter().all(|p| p.y == PAINT)
        };
        let triangles = canvas.triangles.iter().map(|t| t.p);
        (
            triangles.clone().map(|t| area(&t)).sum(),
            triangles.clone().all(|t| up(&t)),
        )
    }

    #[test]
    fn paint_covers_its_strip_and_line_facing_up() {
        let mut canvas = Canvas::default();
        let (a, b) = (Vec3::new(1.0, 0.4, -2.0), Vec3::new(4.0, 0.0, 0.5));
        paint_strip(&mut canvas, a, b, palette::SKY);
        let (area, up) = painted(&canvas);
        assert!((area - 3.0 * 2.5).abs() < 1e-12 && up, "{area} {up}");
        let mut canvas = Canvas::default();
        let points = [
            Vec3::ZERO,
            Vec3::new(3.0, 0.2, 4.0),
            Vec3::new(3.0, 0.0, 4.0),
        ];
        paint_line(&mut canvas, &points, 0.2, palette::SKY);
        let (area, up) = painted(&canvas);
        assert!((area - 5.0 * 0.2).abs() < 1e-12 && up, "{area} {up}");
    }

    /// Points of each trail of `marks`, across and along.
    fn trails(marks: &SkidMarks) -> Vec<Vec<[f64; 2]>> {
        let trails = marks.trails.iter();
        trails
            .map(|t| t.points.iter().map(|p| [p.x, p.z]).collect())
            .collect()
    }

    /// Area of the canvas's triangles.
    fn area(canvas: &Canvas) -> f64 {
        let triangles = canvas.triangles.iter();
        triangles
            .map(|t| 0.5 * (t.p[1] - t.p[0]).cross(t.p[2] - t.p[0]).length())
            .sum()
    }

    #[test]
    fn marks_follow_a_sliding_wheel_and_break_when_it_grips() {
        let mut marks = SkidMarks::default();
        let slide = |wheel: u64, x: f64, z: f64| (wheel, Vec3::new(x, 0.3, z), Vec3::Z, 0.5);
        marks.lay([slide(1, 0.0, 0.0), slide(2, 0.0, 2.0)].into_iter());
        marks.lay([slide(1, 0.5, 0.0)].into_iter());
        marks.lay([slide(1, 0.6, 0.0), slide(2, 1.0, 2.0)].into_iter());
        marks.lay([slide(1, 9.0, 0.0)].into_iter());
        let expected = vec![
            vec![[0.0, 0.0], [0.5, 0.0]],
            vec![[0.0, 2.0]],
            vec![[1.0, 2.0]],
            vec![[9.0, 0.0]],
        ];
        assert_eq!(trails(&marks), expected);
        let mut points = marks.trails.iter().flat_map(|t| &t.points);
        assert!(points.all(|p| p.y == MARK));
        let mut canvas = Canvas::default();
        marks.draw(&mut canvas, 0.2);
        let area = area(&canvas);
        assert!((area - 0.2 * (3.0 * PATCH + 0.5)).abs() < 1e-12, "{area}");
    }

    #[test]
    fn marks_run_along_the_path_not_the_wheel() {
        let mut marks = SkidMarks::default();
        let path = Vec3::new(40_f64.to_radians().cos(), 0.0, 40_f64.to_radians().sin());
        for k in 0..=20 {
            marks.lay([(1, path * (0.1 * f64::from(k)), Vec3::X, 0.5)].into_iter());
        }
        let mut canvas = Canvas::default();
        marks.draw(&mut canvas, 0.2);
        let off = |p: Vec3| p.with_y(0.0).cross(path).length();
        let widest = canvas.triangles.iter().flat_map(|t| t.p).map(off);
        let widest = widest.fold(0.0, f64::max);
        assert!((widest - 0.1).abs() < 1e-9, "{widest}");
        assert!(
            (area(&canvas) - 0.2 * 1.8).abs() < 1e-9,
            "{}",
            area(&canvas)
        );

        let mut marks = SkidMarks::default();
        for p in [[0.0, 0.0], [1.0, 0.0], [2.0, 1.0]] {
            marks.lay([(1, Vec3::new(p[0], 0.0, p[1]), Vec3::X, 0.5)].into_iter());
        }
        let mut canvas = Canvas::default();
        marks.draw(&mut canvas, 0.2);
        let joint = Vec3::new(1.0, MARK, 0.0);
        let bisector = Vec3::new(1.0 + 0.5_f64.sqrt(), 0.0, 0.5_f64.sqrt());
        let side = Vec3::Y.cross(bisector).normalize() * 0.1;
        let near: Vec<Vec3> = canvas
            .triangles
            .iter()
            .flat_map(|t| t.p)
            .filter(|p| p.distance(joint) < 0.15)
            .collect();
        let at = |c: Vec3| near.iter().filter(|p| p.distance(c) < 1e-12).count();
        assert_eq!(at(joint + side) + at(joint - side), near.len(), "{near:?}");
        assert!(at(joint + side) >= 2 && at(joint - side) >= 2, "{near:?}");
    }

    /// Film step of car_abs and car_converter: four world steps a frame at 30 frames a second.
    const FILM_STEP: f64 = 1.0 / 120.0;

    #[test]
    fn a_force_flipping_every_step_barely_moves_the_arrow() {
        let (force, per_newton) = (Vec3::X * 2500.0, 1.0 / 2500.0);
        let rate = 1.0 - (-2.0 * FILM_STEP / ARROW_MEAN).exp();
        let swing = 2.0 * rate / (2.0 - rate) * force.length() * per_newton;
        let mut arrow = WheelArrow::default();
        let mut last = arrow.tip(per_newton);
        for n in 0..240 {
            let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
            arrow.update(force * sign, 0.0, Vec3::ZERO, FILM_STEP);
            let tip = arrow.tip(per_newton);
            let moved = (tip - last).length();
            assert!(moved <= 2.0 * rate * force.length() * per_newton * (1.0 + 1e-12));
            if n >= 120 {
                assert!(moved <= swing * (1.0 + 1e-6), "{n}: {moved} > {swing}");
            }
            last = tip;
        }
    }

    #[test]
    fn a_steady_force_is_drawn_at_full_length_and_fades_to_nothing() {
        let (force, per_newton) = (Vec3::new(1800.0, 0.0, -600.0), 1.0 / 2500.0);
        let mut arrow = WheelArrow::default();
        let window = (ARROW_MEAN / FILM_STEP).round() as usize;
        for _ in 0..window {
            arrow.update(force, 0.2, Vec3::ZERO, FILM_STEP);
        }
        let share = arrow.force.dot(force) / force.length_squared();
        assert!((share - (1.0 - (-2.0_f64).exp())).abs() < 1e-9, "{share}");
        for _ in window..120 {
            arrow.update(force, 0.2, Vec3::ZERO, FILM_STEP);
        }
        let drawn = arrow.tip(per_newton) - arrow.start();
        assert!((drawn - force * per_newton).length() < 1e-6, "{drawn:?}");
        assert!((arrow.slip - 0.2).abs() < 1e-9);
        for _ in 0..120 {
            arrow.update(Vec3::ZERO, 0.0, Vec3::ZERO, FILM_STEP);
        }
        assert!((arrow.tip(per_newton) - arrow.start()).length() < 1e-6);
    }

    #[test]
    fn a_short_arrow_is_drawn_small_not_hidden() {
        let per_newton = 1.0 / 2500.0;
        let arrow = WheelArrow {
            force: Vec3::X * 25.0,
            ..Default::default()
        };
        let length = 25.0 * per_newton;
        let mut canvas = Canvas::default();
        arrow.draw(&mut canvas, per_newton);
        assert!(!canvas.triangles.is_empty());
        let start = arrow.start();
        let reach = canvas
            .triangles
            .iter()
            .flat_map(|t| t.p)
            .map(|p| p.distance(start))
            .fold(0.0, f64::max);
        let ball = 0.07 * length / ARROW_FULL;
        assert!(reach <= length + ball + 1e-9, "{reach}");
        assert!(reach >= length, "{reach}");
    }
}
