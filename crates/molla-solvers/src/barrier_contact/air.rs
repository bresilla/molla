//! Implicit air drag on triangles.
//!
//! A triangle of area `A` whose centroid moves at `u` relative to the wind dissipates at the
//! potential
//!
//! ```text
//!   D(u) = ρA/6 · (C_n |u_n|³ + C_t |u_t|³)
//! ```
//!
//! whose negative gradient is the drag `-½ρA (C_n |u_n| u_n n + C_t |u_t| u_t)`. The step adds
//! `h³·D((c(x) − c₀)/h − wind)` to the incremental potential, with the normal, the area and the
//! centroid `c₀` taken at the start of the step; it is convex in `x`.

use super::*;

/// One triangle's drag over a step.
#[derive(Copy, Clone, Debug)]
pub(super) struct AirFace {
    ids: [u32; 3],
    /// Unit normal at the start of the step.
    n: Vec3,
    /// Centroid at the start of the step.
    start: Vec3,
    /// `½ρA`.
    scale: Real,
}

impl AirFace {
    fn velocity(&self, x: &[Vec3], h: Real, wind: Vec3) -> Vec3 {
        let [a, b, c] = self.ids.map(|i| x[i as usize]);
        ((a + b + c) / 3.0 - self.start) / h - wind
    }

    /// Symmetric derivative of the drag by the relative velocity, `∂²D/∂u²`, applied to `d`.
    fn rate(&self, air: &Air, u: Vec3, d: Vec3) -> Vec3 {
        let un = u.dot(self.n);
        let ut = u - self.n * un;
        let speed = ut.length();
        let dn = d.dot(self.n);
        let dt = d - self.n * dn;
        let mut along = dt * speed;
        if speed > 0.0 {
            along += ut * (ut.dot(dt) / speed);
        }
        (self.n * (2.0 * air.normal_drag * un.abs() * dn) + along * air.skin_friction) * self.scale
    }
}

impl BarrierShell {
    /// Triangles the air drags on.
    pub fn with_air_triangles(mut self, triangles: Vec<[u32; 3]>) -> Self {
        self.air_triangles = triangles;
        self
    }

    /// Takes the drag's normals, areas and centroids at the current positions.
    pub fn rebuild_air_faces(&mut self) {
        self.air_faces.clear();
        if self.air.is_still() {
            return;
        }
        for &ids in &self.air_triangles {
            let [a, b, c] = ids.map(|i| self.positions[i as usize]);
            let cross = (b - a).cross(c - a);
            let twice_area = cross.length();
            if twice_area > 0.0 {
                self.air_faces.push(AirFace {
                    ids,
                    n: cross / twice_area,
                    start: (a + b + c) / 3.0,
                    scale: 0.25 * self.air.density * twice_area,
                });
            }
        }
    }

    pub(super) fn air_energy(&self, x: &[Vec3], h: Real) -> Real {
        self.air_faces
            .iter()
            .map(|face| {
                let u = face.velocity(x, h, self.air.wind);
                let un = u.dot(face.n);
                let ut = (u - face.n * un).length();
                let cubes =
                    self.air.normal_drag * un.abs().powi(3) + self.air.skin_friction * ut.powi(3);
                h * h * h * face.scale * cubes / 3.0
            })
            .sum()
    }

    pub(super) fn air_gradient(&self, x: &[Vec3], h: Real, out: &mut [Vec3]) {
        for face in &self.air_faces {
            let u = face.velocity(x, h, self.air.wind);
            let un = u.dot(face.n);
            let ut = u - face.n * un;
            let drag = (face.n * (self.air.normal_drag * un.abs() * un)
                + ut * (self.air.skin_friction * ut.length()))
                * face.scale;
            for i in face.ids {
                out[i as usize] += drag * (h * h / 3.0);
            }
        }
    }

    pub(super) fn air_hessian_mul(&self, x: &[Vec3], h: Real, v: &[Vec3], y: &mut [Vec3]) {
        for face in &self.air_faces {
            let u = face.velocity(x, h, self.air.wind);
            let [a, b, c] = face.ids.map(|i| v[i as usize]);
            let moved = face.rate(&self.air, u, a + b + c) * (h / 9.0);
            for i in face.ids {
                y[i as usize] += moved;
            }
        }
    }

    pub(super) fn air_blocks(&self, x: &[Vec3], h: Real, blocks: &mut [Mat3]) {
        for face in &self.air_faces {
            let u = face.velocity(x, h, self.air.wind);
            let column = |axis: Vec3| face.rate(&self.air, u, axis) * (h / 9.0);
            let block = Mat3::from_cols(column(Vec3::X), column(Vec3::Y), column(Vec3::Z));
            for i in face.ids {
                blocks[i as usize] += block;
            }
        }
    }
}
