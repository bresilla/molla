//! Shared parts of the robot scenes: joint readouts, small dense solves and lofted shells.

use crate::harness::prelude::*;
use crate::render::draw::{Surface, Triangle};
use molla_sim::JointTargetMode;
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::runtime::{ColliderDesc, ColliderHandle};

/// Satin paint, bare metal and glowing materials of the studio shader.
pub const PAINT: f32 = 10.0;
pub const METAL: f32 = 12.0;
pub const GLOW: f32 = 14.0;

pub const RUBBER: Color32 = Color32::from_rgb(54, 58, 66);
pub const CARBON: Color32 = Color32::from_rgb(74, 82, 98);
pub const SHELL: Color32 = Color32::from_rgb(226, 229, 234);
pub const ALLOY: Color32 = Color32::from_rgb(168, 176, 188);

/// Joint coordinate and rate offsets of a one-axis tree joint in the compiled model.
#[derive(Clone, Copy, Debug)]
pub struct Slot {
    pub q: usize,
    pub v: usize,
}

pub fn slot(world: &RigidWorld, joint: JointHandle) -> Result<Slot> {
    let index = world
        .scene
        .joint_index(joint)
        .ok_or("joint is not in the compiled tree")?
        .index();
    let model = world.scene.model();
    Ok(Slot {
        q: model.joint_coord_offset.host()?[index] as usize,
        v: model.joint_dof_offset.host()?[index] as usize,
    })
}

/// Position and rate of a one-axis joint.
pub fn reading(world: &RigidWorld, at: Slot) -> Result<(f64, f64)> {
    let state = world.scene.state();
    Ok((state.joint_q.host()?[at.q], state.joint_qd.host()?[at.v]))
}

/// Axis of the single freedom of a revolute or prismatic joint.
pub fn axis_of(world: &RigidWorld, joint: JointHandle) -> JointAxis {
    match world.scene.joint(joint).map(|j| j.kind) {
        Some(JointType::Prismatic) => JointAxis::LinX,
        _ => JointAxis::AngX,
    }
}

/// Position servo with a force limit on a one-axis joint.
pub fn servo(
    world: &mut RigidWorld,
    joint: JointHandle,
    target: (f64, f64),
    gains: (f64, f64),
    limit: f64,
) -> Result<()> {
    let axis = axis_of(world, joint);
    world.scene.set_joint_motor(
        joint,
        axis,
        JointMotor {
            mode: JointTargetMode::PositionVelocity,
            target_position: target.0,
            target_velocity: target.1,
            stiffness: gains.0,
            damping: gains.1,
            max_force: limit,
            ..Default::default()
        },
    )?;
    Ok(())
}

/// Direct torque or force on a one-axis joint.
pub fn effort(world: &mut RigidWorld, joint: JointHandle, value: f64) -> Result<()> {
    let axis = axis_of(world, joint);
    world.scene.set_joint_feedforward(joint, axis, value)?;
    Ok(())
}

/// Collider placed at `pose` on `body`, with its mass left to the body and a filter group.
pub fn part(
    world: &mut RigidWorld,
    body: Option<BodyHandle>,
    pose: Transform,
    geometry: ColliderGeometry,
    friction: f64,
    groups: (u32, u32),
) -> Result<ColliderHandle> {
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = body;
    desc.pose = pose;
    desc.friction = friction;
    desc.mass = molla_sim::ColliderMass::Mass(0.0);
    (desc.memberships, desc.filter) = groups;
    Ok(world.scene.insert_collider(desc)?)
}

/// Force from the ground side on `body`, summed over its contacts and averaged over the last
/// world step, with the force-weighted contact point.
pub fn contact_load(world: &RigidWorld, body: BodyHandle) -> (Vec3, Vec3) {
    let substeps = world.solver.substeps.max(1) as f64;
    let (mut force, mut at, mut weight) = (Vec3::ZERO, Vec3::ZERO, 0.0);
    for pair in world.contact_pairs() {
        let sign = match pair.bodies {
            [_, Some(b)] if b == body => 1.0,
            [Some(a), _] if a == body => -1.0,
            _ => continue,
        };
        for point in &pair.points {
            force += point.force_on_b * (sign / substeps);
            at += point.point * point.normal_force;
            weight += point.normal_force;
        }
    }
    (force, if weight > 0.0 { at / weight } else { at })
}

/// Solve the square row-major system `a x = b` by elimination with partial pivoting.
pub fn solve(mut a: Vec<f64>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for k in 0..n {
        let pivot = (k..n)
            .max_by(|&i, &j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()))
            .unwrap_or(k);
        if pivot != k {
            for c in 0..n {
                a.swap(k * n + c, pivot * n + c);
            }
            b.swap(k, pivot);
        }
        for i in k + 1..n {
            let f = a[i * n + k] / a[k * n + k];
            for c in k..n {
                a[i * n + c] -= f * a[k * n + c];
            }
            b[i] -= f * b[k];
        }
    }
    for k in (0..n).rev() {
        for c in k + 1..n {
            b[k] -= a[k * n + c] * b[c];
        }
        b[k] /= a[k * n + k];
    }
    b
}

/// Quintic blend from 0 to 1 over `u` in 0..1 with its first and second derivatives.
pub fn blend(u: f64) -> (f64, f64, f64) {
    let u = u.clamp(0.0, 1.0);
    (
        u * u * u * (10.0 + u * (6.0 * u - 15.0)),
        30.0 * u * u * (1.0 - u) * (1.0 - u),
        60.0 * u * (1.0 - u) * (1.0 - 2.0 * u),
    )
}

/// Rotation vector taking `from` to `to`, in world axes.
pub fn rotation_error(to: Quat, from: Quat) -> Vec3 {
    let mut d = (to * from.inverse()).normalize();
    if d.w < 0.0 {
        d = -d;
    }
    d.to_scaled_axis()
}

/// One cross-section of a loft: centre in the loft frame and half sizes along its Y and Z.
#[derive(Clone, Copy)]
pub struct Ring {
    pub at: Vec3,
    pub y: f64,
    pub z: f64,
}

pub const fn ring(x: f64, y: f64, z: f64) -> Ring {
    Ring {
        at: Vec3::new(x, 0.0, 0.0),
        y,
        z,
    }
}

/// Ring moved off the loft axis by `up` along Y and `side` along Z.
pub const fn ring_at(x: f64, up: f64, side: f64, y: f64, z: f64) -> Ring {
    Ring {
        at: Vec3::new(x, up, side),
        y,
        z,
    }
}

/// Smooth closed shell through `rings` along local X. Each ring is a superellipse of the
/// given `power`: 2 is an ellipse, 4 to 8 a rounded rectangle.
pub fn loft(
    canvas: &mut Canvas,
    pose: Transform,
    rings: &[Ring],
    power: f64,
    material: f32,
    color: Color32,
) {
    const AROUND: usize = 32;
    let point = |r: &Ring, j: usize| {
        let (s, c) = (std::f64::consts::TAU * j as f64 / AROUND as f64).sin_cos();
        let shape = |v: f64| v.signum() * v.abs().powf(2.0 / power);
        r.at + Vec3::new(0.0, r.y * shape(c), r.z * shape(s))
    };
    let grid: Vec<Vec3> = rings
        .iter()
        .flat_map(|r| (0..AROUND).map(move |j| point(r, j)))
        .collect();
    let id = |i: usize, j: usize| i * AROUND + j % AROUND;
    let normal = |i: usize, j: usize| {
        let along = grid[id((i + 1).min(rings.len() - 1), j)] - grid[id(i.saturating_sub(1), j)];
        let around = grid[id(i, j + 1)] - grid[id(i, j + AROUND - 1)];
        let n = around.cross(along).normalize_or_zero();
        let out = grid[id(i, j)] - rings[i].at;
        if n.dot(out) < 0.0 { -n } else { n }
    };
    let mut push = |mut p: [Vec3; 3], mut n: [Vec3; 3], out: Vec3| {
        if (p[1] - p[0]).cross(p[2] - p[0]).dot(out) < 0.0 {
            p.swap(1, 2);
            n.swap(1, 2);
        }
        canvas.triangles.push(Triangle {
            p: p.map(|v| pose.transform_point(v)),
            color,
            material,
            surface: Some(Surface {
                normals: n.map(|v| pose.rotation * v),
                uv: [[0.0; 2]; 3],
            }),
        });
    };
    for i in 0..rings.len() - 1 {
        for j in 0..AROUND {
            let corner = |a: usize, b: usize| (grid[id(a, b)], normal(a, b));
            let q = [
                corner(i, j),
                corner(i + 1, j),
                corner(i + 1, j + 1),
                corner(i, j + 1),
            ];
            let out = q.iter().map(|c| c.1).sum::<Vec3>();
            push([q[0].0, q[1].0, q[2].0], [q[0].1, q[1].1, q[2].1], out);
            push([q[0].0, q[2].0, q[3].0], [q[0].1, q[2].1, q[3].1], out);
        }
    }
    for (i, face) in [(0, -Vec3::X), (rings.len() - 1, Vec3::X)] {
        for j in 0..AROUND {
            push(
                [rings[i].at, grid[id(i, j)], grid[id(i, j + 1)]],
                [face; 3],
                face,
            );
        }
    }
}

/// Frame at `a` whose X axis points to `b` and whose Z axis is nearest to `side`.
pub fn along(a: Vec3, b: Vec3, side: Vec3) -> Transform {
    let x = (b - a).normalize_or(Vec3::X);
    let z = (side - x * side.dot(x)).normalize_or(x.any_orthonormal_vector());
    let y = z.cross(x);
    Transform::new(a, Quat::from_mat3(&Mat3::from_cols(x, y, z)).normalize())
}

/// Link shell between two points: rounded ends, half sizes `(in plane, along side)` at each.
#[allow(clippy::too_many_arguments)]
pub fn link(
    canvas: &mut Canvas,
    a: Vec3,
    b: Vec3,
    side: Vec3,
    from: (f64, f64),
    to: (f64, f64),
    material: f32,
    color: Color32,
) {
    let length = (b - a).length();
    let (r0, r1) = (from.0, to.0);
    let mut rings = Vec::new();
    for k in 0..=5 {
        let t = std::f64::consts::FRAC_PI_2 * f64::from(k) / 5.0;
        let grow = t.sin().max(0.12);
        rings.push(ring(
            -r0 * t.cos(),
            r0 * grow,
            from.1 * (0.6 + 0.4 * t.sin()),
        ));
    }
    for k in 0..=5 {
        let t = std::f64::consts::FRAC_PI_2 * f64::from(k) / 5.0;
        let grow = t.cos().max(0.12);
        rings.push(ring(
            length + r1 * t.sin(),
            r1 * grow,
            to.1 * (0.6 + 0.4 * t.cos()),
        ));
    }
    loft(canvas, along(a, b, side), &rings, 3.2, material, color);
}

/// Short housing of radius `radius` centred at `at` along `axis`, with chamfered rims.
pub fn hub(
    canvas: &mut Canvas,
    at: Vec3,
    axis: Vec3,
    half: f64,
    radius: f64,
    material: f32,
    color: Color32,
) {
    let axis = axis.normalize();
    let c = (0.22 * radius).min(0.5 * half);
    loft(
        canvas,
        along(at, at + axis, axis.any_orthonormal_vector()),
        &[
            ring(-half, radius - c, radius - c),
            ring(-half + 0.4 * c, radius - 0.3 * c, radius - 0.3 * c),
            ring(-half + c, radius, radius),
            ring(half - c, radius, radius),
            ring(half - 0.4 * c, radius - 0.3 * c, radius - 0.3 * c),
            ring(half, radius - c, radius - c),
        ],
        2.0,
        material,
        color,
    );
}

/// Box with rounded edges of radius `edge`.
pub fn rounded_box(
    canvas: &mut Canvas,
    pose: Transform,
    half: Vec3,
    edge: f64,
    material: f32,
    color: Color32,
) {
    let mut rings = Vec::new();
    for k in 0..=4 {
        let t = std::f64::consts::FRAC_PI_2 * f64::from(k) / 4.0;
        let inset = edge * (1.0 - t.sin());
        rings.push(ring(
            -half.x + edge * (1.0 - t.cos()),
            half.y - inset,
            half.z - inset,
        ));
    }
    for k in (0..rings.len()).rev() {
        let r = rings[k];
        rings.push(ring(-r.at.x, r.y, r.z));
    }
    loft(canvas, pose, &rings, 10.0, material, color);
}

/// Small glowing ball.
pub fn lamp(canvas: &mut Canvas, at: Vec3, radius: f64, color: Color32) {
    let first = canvas.triangles.len();
    canvas.ball(at, radius, color);
    for t in &mut canvas.triangles[first..] {
        t.material = GLOW;
    }
}

/// Force arrow from `at` along `force`, `scale` metres per newton.
pub fn arrow(canvas: &mut Canvas, at: Vec3, force: Vec3, scale: f64, radius: f64, color: Color32) {
    let tip = at + force * scale;
    if (tip - at).length() < 4.0 * radius {
        return;
    }
    let back = tip - (tip - at).normalize() * 4.0 * radius;
    let first = canvas.triangles.len();
    canvas.cylinder(at, back, radius, color);
    for t in &mut canvas.triangles[first..] {
        t.material = GLOW;
    }
    loft(
        canvas,
        along(back, tip, Vec3::Z),
        &[
            ring(0.0, 2.4 * radius, 2.4 * radius),
            ring(4.0 * radius, 0.05 * radius, 0.05 * radius),
        ],
        2.0,
        GLOW,
        color,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_inverts_a_pivoting_system() {
        let a = vec![0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 3.0, 0.0, 1.0];
        let x = [1.0, -2.0, 0.5];
        let b: Vec<f64> = (0..3)
            .map(|r| (0..3).map(|c| a[3 * r + c] * x[c]).sum())
            .collect();
        for (got, want) in solve(a, b).iter().zip(x) {
            assert!((got - want).abs() < 1e-12);
        }
    }

    #[test]
    fn rotation_error_turns_one_frame_into_the_other() {
        let a = Quat::from_rotation_y(0.4);
        let b = Quat::from_rotation_x(-0.7) * a;
        let e = rotation_error(b, a);
        assert!((e - Vec3::X * -0.7).length() < 1e-12);
    }
}
