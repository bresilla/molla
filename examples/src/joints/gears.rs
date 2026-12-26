//! Toothed wheels that drive each other by contact: involute spur teeth, their colliders and
//! their drawing.

use crate::harness::prelude::*;
use molla_sim::runtime::ColliderDesc;
use molla_sim::{CoefficientCombineRule, FrictionCoefficients};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Spring (N/m) and damper (N s/m) of one contact point between teeth.
pub const STIFFNESS: f64 = 5.0e5;
pub const DAMPING: f64 = 100.0;
/// Density a gear blank is weighed with (kg/m^3).
pub const DENSITY: f64 = 300.0;

/// Cut shared by the spur gears of one train: module, pressure angle, arc taken off each flank
/// at the pitch circle, half width along the shaft and fineness of the flanks.
#[derive(Clone, Copy)]
pub struct Spur {
    pub module: f64,
    pub pressure: f64,
    pub slack: f64,
    pub face: f64,
    /// Facets along the flank of an external tooth, and slices of an internal one.
    pub steps: [usize; 2],
}

impl Spur {
    pub fn pitch(&self, teeth: usize) -> f64 {
        0.5 * self.module * teeth as f64
    }

    /// Half angle of an external involute tooth at radius `rho`, thinned by `slack` metres of
    /// arc on each flank at the pitch circle.
    pub fn half_angle(&self, teeth: usize, rho: f64, slack: f64) -> f64 {
        let involute = |a: f64| a.tan() - a;
        let r = self.pitch(teeth);
        let base = r * self.pressure.cos();
        let at = (base / rho.max(base)).acos();
        0.5 * PI / teeth as f64 - slack / r + involute(self.pressure) - involute(at)
    }

    /// Outline of a tooth as radius and half-angle pairs, cut into convex slices.
    pub fn slices(&self, teeth: usize, internal: bool) -> Vec<Vec<(f64, f64)>> {
        let [steps, rings] = self.steps;
        let r = self.pitch(teeth);
        if internal {
            let (tip, root) = (r - 0.9 * self.module, r + 1.3 * self.module);
            let at = |i: usize| {
                let rho = tip + (root - tip) * i as f64 / rings as f64;
                let gap = self.half_angle(teeth, rho, -self.slack);
                (rho, PI / teeth as f64 - gap)
            };
            (0..rings).map(|i| vec![at(i), at(i + 1)]).collect()
        } else {
            let (root, tip) = (r - 1.25 * self.module, r + self.module);
            let at = |i: usize| {
                let rho = root + (tip - root) * i as f64 / steps as f64;
                (rho, self.half_angle(teeth, rho, self.slack))
            };
            vec![(0..=steps).map(at).collect()]
        }
    }

    /// Convex prisms of every tooth of a gear about the Z axis in the layer `z`, tooth 0
    /// centred on the angle `phase`.
    pub fn prisms(&self, teeth: usize, phase: f64, z: f64, internal: bool) -> Vec<Vec<Vec3>> {
        let slices = self.slices(teeth, internal);
        let mut parts = Vec::new();
        for k in 0..teeth {
            let middle = phase + TAU * k as f64 / teeth as f64;
            for slice in &slices {
                let at = |rho: f64, a: f64| Vec3::new(a.cos() * rho, a.sin() * rho, 0.0);
                let outline = outline(slice, middle, at);
                parts.push(
                    [z - self.face, z + self.face]
                        .iter()
                        .flat_map(|&z| outline.iter().map(move |p| p.with_z(z)))
                        .collect(),
                );
            }
        }
        parts
    }
}

/// Points along one flank of a tooth and back along the other.
pub fn outline(slice: &[(f64, f64)], middle: f64, at: impl Fn(f64, f64) -> Vec3) -> Vec<Vec3> {
    let up = slice.iter().map(|&(rho, half)| at(rho, middle - half));
    let down = slice
        .iter()
        .rev()
        .map(|&(rho, half)| at(rho, middle + half));
    up.chain(down).collect()
}

/// Collider of the convex `parts` on `body`, frictionless, touching only its own `group`.
pub fn teeth(
    world: &mut RigidWorld,
    body: BodyHandle,
    parts: &[Vec<Vec3>],
    group: u32,
) -> Result<()> {
    let mut desc = ColliderDesc::new(ColliderGeometry::ConvexParts(parts.to_vec()));
    desc.parent = Some(body);
    desc.memberships = group;
    desc.filter = group;
    desc.contact_material.stiffness = STIFFNESS;
    desc.contact_material.damping = DAMPING;
    desc.contact_material.friction = Some(FrictionCoefficients::uniform(0.0));
    desc.contact_material.friction_combine = CoefficientCombineRule::Max;
    world.scene.insert_collider(desc)?;
    Ok(())
}

/// Body with its first half of points on one face and the rest on the other.
pub fn prism(canvas: &mut Canvas, pose: Transform, points: &[Vec3], color: Color32) {
    let world: Vec<Vec3> = points.iter().map(|&p| pose.transform_point(p)).collect();
    let (a, b) = world.split_at(world.len() / 2);
    let inside = world.iter().copied().sum::<Vec3>() / world.len() as f64;
    let n = a.len();
    for i in 0..n {
        let j = (i + 1) % n;
        canvas.quad([a[i], a[j], b[j], b[i]], inside, color);
    }
    for i in 0..n / 2 - 1 {
        let (p, q) = (n - 1 - i, n - 2 - i);
        canvas.quad([a[i], a[i + 1], a[q], a[p]], inside, color);
        canvas.quad([b[i], b[i + 1], b[q], b[p]], inside, color);
    }
    if n % 2 == 1 {
        let m = n / 2;
        for face in [a, b] {
            let [p, q, r] = [m - 1, m, m + 1].map(|i| face[i]);
            canvas.quad([p, q, q.midpoint(r), r], inside, color);
        }
    }
}

/// Ring about the Z axis of `pose` with a convex section of radius and height pairs.
pub fn lathe(canvas: &mut Canvas, pose: Transform, section: &[[f64; 2]], color: Color32) {
    let sides = 72;
    let n = section.len();
    let at = |[r, z]: [f64; 2], k: usize| {
        let a = TAU * k as f64 / sides as f64 + FRAC_PI_2;
        pose.transform_point(Vec3::new(a.cos() * r, a.sin() * r, z))
    };
    let mean = section
        .iter()
        .fold([0.0; 2], |m, p| [m[0] + p[0], m[1] + p[1]])
        .map(|v| v / n as f64);
    for i in 0..sides {
        let inside = (at(mean, i) + at(mean, i + 1)) * 0.5;
        for k in 0..n {
            let (p, q) = (section[k], section[(k + 1) % n]);
            canvas.quad(
                [at(p, i), at(p, i + 1), at(q, i + 1), at(q, i)],
                inside,
                color,
            );
        }
    }
}

/// Flat ring between two radii in the layer `z` +- `half` of `pose`.
pub fn band(
    canvas: &mut Canvas,
    pose: Transform,
    [inner, outer]: [f64; 2],
    [z, half]: [f64; 2],
    color: Color32,
) {
    let (low, high) = (z - half, z + half);
    let section = [[inner, low], [outer, low], [outer, high], [inner, high]];
    lathe(canvas, pose, &section, color);
}
