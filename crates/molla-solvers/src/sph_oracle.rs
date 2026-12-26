//! CPU reference for the WCSPH kernels in `shaders/sph.wgsl`.
//!
//! A brute-force `O(N²)` `f64` stepper with the same math as the GPU
//! solver: cubic-spline WCSPH, Tait pressure, physical and Monaghan viscosity, the
//! granular Drucker-Prager stress, and Akinci rigid boundaries. It has
//! no neighbour grid; it exists for parity tests and small checks.

use crate::math::{Transform, Vec3};
use crate::sph_scene::{BOUNDARY_INSET, SphConfig, SphWrench};

/// Cubic-spline kernel (Monaghan), 3-D normalisation, support `q < 2`.
pub fn kernel_w(r: f64, h: f64) -> f64 {
    let q = r / h;
    let sigma = 1.0 / (std::f64::consts::PI * h * h * h);
    if q < 1.0 {
        sigma * (1.0 - 1.5 * q * q + 0.75 * q * q * q)
    } else if q < 2.0 {
        let t = 2.0 - q;
        sigma * 0.25 * t * t * t
    } else {
        0.0
    }
}

/// `∇_i W(r_i - r_j)` for separation vector `rvec` of length `r`.
pub fn kernel_grad_w(rvec: [f64; 3], r: f64, h: f64) -> [f64; 3] {
    if r < 1e-7 {
        return [0.0; 3];
    }
    let q = r / h;
    let sigma = 1.0 / (std::f64::consts::PI * h * h * h);
    let dwdq = if q < 1.0 {
        sigma * (-3.0 * q + 2.25 * q * q)
    } else if q < 2.0 {
        let t = 2.0 - q;
        sigma * (-0.75 * t * t)
    } else {
        0.0
    };
    let s = (dwdq / h) / r;
    [s * rvec[0], s * rvec[1], s * rvec[2]]
}

/// Tait equation of state on the density clamped to at least `rest_density`.
pub fn tait_pressure(density: f64, rest_density: f64, b: f64, gamma: f64) -> f64 {
    (b * ((density.max(rest_density) / rest_density).powf(gamma) - 1.0)).max(0.0)
}

const STRESS_STAB_K: f64 = 16.0;
/// Pair factor of the SPH Laplacian of the velocity from the kernel's radial derivative.
const VISCOUS_PAIR: f64 = 2.0;
/// Wall pair factor: each sample stands for a mirrored particle moving at `2 v_b - v_i`.
const WALL_PAIR: f64 = 4.0;

/// Brute-force `f64` WCSPH stepper mirroring `shaders/sph.wgsl`.
///
/// Particles `[0, n_fluid)` are fluid; the rest are boundary samples.
/// For a boundary sample `density` holds its Akinci mass `psi`, and
/// `force` the force it received in the last [`Self::step`].
#[derive(Clone, Debug)]
pub struct SphOracle {
    /// Particle positions: fluid, then boundary samples.
    pub pos: Vec<[f64; 3]>,
    /// Particle velocities; boundary samples advect with theirs.
    pub vel: Vec<[f64; 3]>,
    /// Number of fluid particles.
    pub n_fluid: usize,
    /// Fluid density, or boundary `psi`.
    pub density: Vec<f64>,
    /// Fluid pressure (zero for boundary samples).
    pub pressure: Vec<f64>,
    /// Granular deviatoric stress `[xx, yy, zz, xy, xz, yz]`.
    pub stress: Vec<[f64; 6]>,
    /// Force on each boundary sample from the last step.
    pub force: Vec<[f64; 3]>,
    /// Moment about each boundary sample of its pair forces from the last step.
    pub couple: Vec<[f64; 3]>,
    /// Angular velocity of the body each boundary sample belongs to; zero for walls.
    pub spin: Vec<[f64; 3]>,
    /// Smoothing length.
    pub h: f64,
    /// Fluid particle mass.
    pub mass: f64,
    /// Rest density.
    pub rest_density: f64,
    /// Tait stiffness `B`.
    pub stiffness_b: f64,
    /// Tait exponent.
    pub gamma: f64,
    /// Kinematic viscosity of the fluid.
    pub viscosity: f64,
    /// Kinematic viscosity at the boundary samples.
    pub boundary_viscosity: f64,
    /// Monaghan artificial-viscosity coefficient.
    pub artificial_viscosity: f64,
    /// Gravity vector.
    pub gravity: [f64; 3],
    /// Domain box minimum corner.
    pub domain_min: [f64; 3],
    /// Domain box maximum corner.
    pub domain_max: [f64; 3],
    /// Wall bounce coefficient.
    pub wall_restitution: f64,
    /// Granular Coulomb friction coefficient. `0` = ordinary fluid.
    pub friction: f64,
}

fn f64x3(p: [f32; 3]) -> [f64; 3] {
    [p[0] as f64, p[1] as f64, p[2] as f64]
}

impl SphOracle {
    /// Oracle with the parameters of `cfg`, the given fluid and static boundary samples at rest.
    pub fn from_config(cfg: &SphConfig, fluid: &[[f64; 3]], boundary: &[[f64; 3]]) -> Self {
        let n = fluid.len() + boundary.len();
        let mut pos = fluid.to_vec();
        pos.extend_from_slice(boundary);
        Self {
            pos,
            vel: vec![[0.0; 3]; n],
            n_fluid: fluid.len(),
            density: vec![cfg.rest_density as f64; n],
            pressure: vec![0.0; n],
            stress: vec![[0.0; 6]; n],
            force: vec![[0.0; 3]; n],
            couple: vec![[0.0; 3]; n],
            spin: vec![[0.0; 3]; n],
            h: cfg.h as f64,
            mass: cfg.particle_mass as f64,
            rest_density: cfg.rest_density as f64,
            stiffness_b: cfg.stiffness_b as f64,
            gamma: cfg.gamma as f64,
            viscosity: cfg.viscosity as f64,
            boundary_viscosity: cfg.boundary_viscosity as f64,
            artificial_viscosity: cfg.wcsph_artificial_viscosity as f64,
            gravity: f64x3(cfg.gravity),
            domain_min: f64x3(cfg.domain_min),
            domain_max: f64x3(cfg.domain_max),
            wall_restitution: cfg.wall_restitution as f64,
            friction: cfg.friction as f64,
        }
    }

    /// Number of particles.
    pub fn len(&self) -> usize {
        self.pos.len()
    }

    /// Whether the particle set is empty.
    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    /// Sound speed `sqrt(B * gamma / rho0)`.
    pub fn sound_speed(&self) -> f64 {
        (self.stiffness_b * self.gamma / self.rest_density).sqrt()
    }

    /// Boundary `psi`, then fluid density and pressure.
    pub fn compute_density(&mut self) {
        let n = self.len();
        self.density.resize(n, self.rest_density);
        self.pressure = vec![0.0; n];
        for b in self.n_fluid..n {
            let sum: f64 = (self.n_fluid..n)
                .map(|k| kernel_w(dist(self.pos[b], self.pos[k]), self.h))
                .sum();
            self.density[b] = self.rest_density / sum.max(1e-6);
        }
        for i in 0..self.n_fluid {
            let mut rho = 0.0;
            for j in 0..n {
                let w = kernel_w(dist(self.pos[i], self.pos[j]), self.h);
                rho += if j < self.n_fluid {
                    self.mass * w
                } else {
                    self.density[j] * w
                };
            }
            rho = rho.max(1e-6);
            self.density[i] = rho;
            self.pressure[i] = tait_pressure(rho, self.rest_density, self.stiffness_b, self.gamma);
        }
    }

    /// Regularised Drucker-Prager deviatoric stress per fluid particle.
    pub fn update_stress(&mut self, dt: f64) {
        let n = self.len();
        self.stress = vec![[0.0; 6]; n];
        if self.friction <= 0.0 {
            return;
        }
        for i in 0..self.n_fluid {
            let xi = self.pos[i];
            let vi = self.vel[i];
            let mut l = [[0.0_f64; 3]; 3];
            let voli = self.mass / self.density[i].max(1e-6);
            let w0 = kernel_w(0.0, self.h);
            let mut psum = voli * self.pressure[i].max(0.0) * w0;
            let mut wsum = voli * w0;
            for j in 0..n {
                if j == i {
                    continue;
                }
                let rvec = sub(xi, self.pos[j]);
                let r = norm(rvec);
                if r >= 2.0 * self.h || r < 1e-7 {
                    continue;
                }
                let gw = kernel_grad_w(rvec, r, self.h);
                let dv = sub(self.vel[j], vi);
                let vol = if j < self.n_fluid {
                    let vol = self.mass / self.density[j].max(1e-6);
                    let wj = kernel_w(r, self.h);
                    psum += vol * self.pressure[j].max(0.0) * wj;
                    wsum += vol * wj;
                    vol
                } else {
                    self.density[j] / self.rest_density
                };
                for a in 0..3 {
                    for b in 0..3 {
                        l[a][b] += vol * dv[a] * gw[b];
                    }
                }
            }
            let (dxx, dyy, dzz) = (l[0][0], l[1][1], l[2][2]);
            let dxy = 0.5 * (l[0][1] + l[1][0]);
            let dxz = 0.5 * (l[0][2] + l[2][0]);
            let dyz = 0.5 * (l[1][2] + l[2][1]);
            let tr = (dxx + dyy + dzz) / 3.0;
            let dprime = [dxx - tr, dyy - tr, dzz - tr, dxy, dxz, dyz];
            let dnorm = (dprime[0] * dprime[0]
                + dprime[1] * dprime[1]
                + dprime[2] * dprime[2]
                + 2.0 * (dprime[3] * dprime[3] + dprime[4] * dprime[4] + dprime[5] * dprime[5]))
                .sqrt();
            let p_yield = psum / wsum.max(1e-6);
            let tau_y = self.friction * p_yield.max(0.0);
            let reg = (tau_y * STRESS_STAB_K * dt / (2.0 * self.rest_density * self.h * self.h))
                .max(1.0e-4);
            let scale = tau_y / (dnorm + reg);
            self.stress[i] = dprime.map(|d| scale * d);
        }
    }

    /// Acceleration of fluid particle `i` from boundary sample `b`.
    fn boundary_accel(&self, i: usize, b: usize) -> [f64; 3] {
        let rvec = sub(self.pos[i], self.pos[b]);
        let r = norm(rvec);
        if r >= 2.0 * self.h || r < 1e-7 {
            return [0.0; 3];
        }
        let (rho_i, p_i, psi) = (self.density[i], self.pressure[i], self.density[b]);
        let gw = kernel_grad_w(rvec, r, self.h);
        let p_b = (p_i - rho_i * dot(self.gravity, rvec)).max(0.0);
        let dp = p_i / (rho_i * rho_i) + p_b / (self.rest_density * self.rest_density);
        let laplacian = dot(rvec, gw) / (dot(rvec, rvec) + 0.01 * self.h * self.h);
        let visc = WALL_PAIR * self.boundary_viscosity * (psi / rho_i) * laplacian;
        let reach = BOUNDARY_INSET * self.h / r;
        let turn = cross(self.spin[b], rvec.map(|x| reach * x));
        let surface: [f64; 3] = std::array::from_fn(|k| self.vel[b][k] + turn[k]);
        let vib = sub(self.vel[i], surface);
        std::array::from_fn(|k| -psi * dp * gw[k] + visc * vib[k])
    }

    /// Moment about every boundary sample of the forces its fluid
    /// neighbours put on it, each acting at the neighbour.
    pub fn compute_couples(&self) -> Vec<[f64; 3]> {
        let mut couple = vec![[0.0; 3]; self.len()];
        for (b, c) in couple.iter_mut().enumerate().skip(self.n_fluid) {
            for i in 0..self.n_fluid {
                let f = self.boundary_accel(i, b).map(|a| -self.mass * a);
                let m = cross(sub(self.pos[i], self.pos[b]), f);
                for k in 0..3 {
                    c[k] += m[k];
                }
            }
        }
        couple
    }

    /// Fluid accelerations, and the reaction force on every boundary sample.
    pub fn compute_accels(&self) -> Vec<[f64; 3]> {
        let n = self.len();
        let c = self.sound_speed();
        let mut accel = vec![[0.0; 3]; n];
        for i in 0..self.n_fluid {
            let mut a = self.gravity;
            let (xi, vi) = (self.pos[i], self.vel[i]);
            let (rho_i, p_i) = (self.density[i], self.pressure[i]);
            for j in 0..n {
                if j == i {
                    continue;
                }
                if j >= self.n_fluid {
                    let ab = self.boundary_accel(i, j);
                    for k in 0..3 {
                        a[k] += ab[k];
                        accel[j][k] -= self.mass * ab[k];
                    }
                    continue;
                }
                let rvec = sub(xi, self.pos[j]);
                let r = norm(rvec);
                if r >= 2.0 * self.h || r < 1e-7 {
                    continue;
                }
                let (rho_j, p_j) = (self.density[j], self.pressure[j]);
                let gw = kernel_grad_w(rvec, r, self.h);
                let pterm = p_i / (rho_i * rho_i) + p_j / (rho_j * rho_j);
                for k in 0..3 {
                    a[k] -= self.mass * pterm * gw[k];
                }
                let vij = sub(vi, self.vel[j]);
                let den = dot(rvec, rvec) + 0.01 * self.h * self.h;
                let m_rho = self.mass / (0.5 * (rho_i + rho_j));
                let visc = m_rho * VISCOUS_PAIR * self.viscosity * dot(rvec, gw) / den;
                let vr = dot(vij, rvec);
                let av = if vr < 0.0 {
                    m_rho * self.artificial_viscosity * c * self.h * vr / den
                } else {
                    0.0
                };
                for k in 0..3 {
                    a[k] += visc * vij[k] + av * gw[k];
                }
                if self.friction > 0.0 {
                    let wi = 1.0 / (rho_i * rho_i);
                    let wj = 1.0 / (rho_j * rho_j);
                    let (si, sj) = (self.stress[i], self.stress[j]);
                    let m: [f64; 6] = std::array::from_fn(|k| si[k] * wi + sj[k] * wj);
                    a[0] += self.mass * (m[0] * gw[0] + m[3] * gw[1] + m[4] * gw[2]);
                    a[1] += self.mass * (m[3] * gw[0] + m[1] * gw[1] + m[5] * gw[2]);
                    a[2] += self.mass * (m[4] * gw[0] + m[5] * gw[1] + m[2] * gw[2]);
                }
            }
            accel[i] = a;
        }
        accel
    }

    /// Symplectic Euler for the fluid with the domain clamp and granular
    /// floor friction; boundary samples advect with their velocity.
    pub fn integrate(&mut self, accel: &[[f64; 3]], dt: f64) {
        let e = self.wall_restitution;
        for b in self.n_fluid..self.len() {
            for k in 0..3 {
                self.pos[b][k] += self.vel[b][k] * dt;
            }
        }
        for i in 0..self.n_fluid {
            let v: [f64; 3] = std::array::from_fn(|k| self.vel[i][k] + accel[i][k] * dt);
            let x: [f64; 3] = std::array::from_fn(|k| self.pos[i][k] + v[k] * dt);
            let (mut x, mut v) = (x, v);
            for k in [0, 2] {
                if x[k] < self.domain_min[k] || x[k] > self.domain_max[k] {
                    x[k] = x[k].clamp(self.domain_min[k], self.domain_max[k]);
                    v[k] *= -e;
                }
            }
            if x[1] < self.domain_min[1] {
                let vy_in = v[1];
                x[1] = self.domain_min[1];
                v[1] = -e * vy_in;
                if self.friction > 0.0 {
                    let dvn = (vy_in.abs() * (1.0 + e)).max(self.gravity[1].abs() * dt);
                    let vt = (v[0] * v[0] + v[2] * v[2]).sqrt();
                    if vt > 1.0e-8 {
                        let factor = (1.0 - self.friction * dvn / vt).max(0.0);
                        v[0] *= factor;
                        v[2] *= factor;
                    }
                }
            }
            if x[1] > self.domain_max[1] {
                x[1] = self.domain_max[1];
                v[1] *= -e;
            }
            self.vel[i] = v;
            self.pos[i] = x;
        }
    }

    /// One substep: density, stress, forces, integration.
    pub fn step(&mut self, dt: f64) {
        if self.is_empty() {
            return;
        }
        self.compute_density();
        self.update_stress(dt);
        let accel = self.compute_accels();
        self.force = accel.clone();
        self.couple = self.compute_couples();
        self.integrate(&accel, dt);
    }
}

/// A kinematic rigid body made of boundary samples, mirroring
/// [`crate::sph_scene::SphRigidBody`].
#[derive(Clone, Debug)]
pub struct SphOracleBody {
    /// Sample positions in the body frame.
    pub samples: Vec<Vec3>,
    /// Body pose.
    pub pose: Transform,
    /// World centre of mass, the torque reference.
    pub com: Vec3,
    /// Linear velocity of the centre of mass.
    pub linear_velocity: Vec3,
    /// Angular velocity (world frame).
    pub angular_velocity: Vec3,
    /// Index of the first sample in the oracle particle arrays.
    pub start: usize,
}

/// [`SphOracle`] with kinematic rigid bodies; mirrors `SphSimulation::step_fsi`.
#[derive(Clone, Debug)]
pub struct SphFsiOracle {
    /// Particle state; body samples sit after the static boundary.
    pub sph: SphOracle,
    /// Coupled bodies.
    pub bodies: Vec<SphOracleBody>,
}

impl SphFsiOracle {
    /// Oracle over `sph` with `bodies` appended as boundary samples.
    pub fn new(mut sph: SphOracle, bodies: Vec<SphOracleBody>) -> Self {
        let mut bodies = bodies;
        for body in &mut bodies {
            body.start = sph.len();
            for _ in &body.samples {
                sph.pos.push([0.0; 3]);
                sph.vel.push([0.0; 3]);
            }
        }
        let n = sph.len();
        sph.density.resize(n, sph.rest_density);
        sph.pressure.resize(n, 0.0);
        sph.stress.resize(n, [0.0; 6]);
        sph.force.resize(n, [0.0; 3]);
        sph.couple.resize(n, [0.0; 3]);
        sph.spin.resize(n, [0.0; 3]);
        Self { sph, bodies }
    }

    /// Place the body samples, run `substeps` steps, and return the mean
    /// wrench on each body about its centre of mass.
    pub fn step_fsi(&mut self, dt: f64, substeps: u32) -> Vec<SphWrench> {
        let mut wrenches = vec![SphWrench::default(); self.bodies.len()];
        for body in &self.bodies {
            for (k, local) in body.samples.iter().enumerate() {
                let p = body.pose.transform_point(*local);
                let v = body.linear_velocity + body.angular_velocity.cross(p - body.com);
                self.sph.pos[body.start + k] = p.to_array();
                self.sph.vel[body.start + k] = v.to_array();
                self.sph.spin[body.start + k] = body.angular_velocity.to_array();
            }
        }
        let anchors: Vec<Vec<Vec3>> = self
            .bodies
            .iter()
            .map(|b| {
                (0..b.samples.len())
                    .map(|k| Vec3::from_array(self.sph.pos[b.start + k]))
                    .collect()
            })
            .collect();
        for _ in 0..substeps {
            self.sph.step(dt);
            for ((body, wrench), anchor) in self.bodies.iter().zip(&mut wrenches).zip(&anchors) {
                for (k, x) in anchor.iter().enumerate() {
                    let f = Vec3::from_array(self.sph.force[body.start + k]);
                    let couple = Vec3::from_array(self.sph.couple[body.start + k]);
                    wrench.force += f;
                    wrench.torque += (*x - body.com).cross(f) + couple;
                }
            }
        }
        let scale = 1.0 / substeps.max(1) as f64;
        for wrench in &mut wrenches {
            wrench.force *= scale;
            wrench.torque *= scale;
        }
        wrenches
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm(sub(a, b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sph_scene::{box_tank_walls, surface_box};

    fn water(h: f32) -> SphConfig {
        SphConfig {
            h,
            particle_mass: 1000.0 * h * h * h,
            stiffness_b: 5.0e4,
            wcsph_artificial_viscosity: 0.3,
            domain_min: [-100.0; 3],
            domain_max: [100.0; 3],
            ..SphConfig::water()
        }
    }

    fn lattice(min: [f64; 3], count: [i32; 3], spacing: f64) -> Vec<[f64; 3]> {
        let mut out = Vec::new();
        for ix in 0..count[0] {
            for iy in 0..count[1] {
                for iz in 0..count[2] {
                    out.push([
                        min[0] + ix as f64 * spacing,
                        min[1] + iy as f64 * spacing,
                        min[2] + iz as f64 * spacing,
                    ]);
                }
            }
        }
        out
    }

    #[test]
    fn kernel_peaks_at_origin_and_vanishes_past_support() {
        let h = 0.05;
        assert!(kernel_w(0.0, h) > kernel_w(h, h));
        assert!(kernel_w(h, h) > kernel_w(1.9 * h, h));
        assert_eq!(kernel_w(2.0 * h, h), 0.0);
        assert_eq!(kernel_w(3.0 * h, h), 0.0);
    }

    #[test]
    fn kernel_gradient_points_toward_the_neighbour() {
        let h = 0.05;
        assert_eq!(kernel_grad_w([0.0; 3], 0.0, h), [0.0; 3]);
        assert!(kernel_grad_w([h, 0.0, 0.0], h, h)[0] < 0.0);
    }

    #[test]
    fn tait_pressure_is_zero_at_or_below_rest_and_rises_under_compression() {
        assert!(tait_pressure(1000.0, 1000.0, 5.0e4, 7.0).abs() < 1e-6);
        assert!(tait_pressure(1050.0, 1000.0, 5.0e4, 7.0) > 0.0);
        assert_eq!(tait_pressure(900.0, 1000.0, 5.0e4, 7.0), 0.0);
    }

    /// Largest relative error of the viscous term against the exact
    /// Laplacian, for every flow, on a cubic lattice at spacing `h`.
    const LATTICE_TOLERANCE: f64 = 0.03;

    #[test]
    fn the_viscous_term_is_the_laplacian_of_the_velocity_in_every_direction() {
        let (h, nu) = (0.05, 1e-3);
        let cfg = SphConfig {
            gravity: [0.0; 3],
            viscosity: nu as f32,
            wcsph_artificial_viscosity: 0.0,
            ..water(h as f32)
        };
        let pos = lattice([0.0; 3], [13; 3], h);
        let mut oracle = SphOracle::from_config(&cfg, &pos, &[]);
        let centre = 6 * 169 + 6 * 13 + 6;
        let mut flow = |field: &dyn Fn([f64; 3]) -> [f64; 3]| {
            for (v, p) in oracle.vel.iter_mut().zip(&pos) {
                *v = field(*p);
            }
            oracle.compute_density();
            oracle.pressure.iter_mut().for_each(|p| *p = 0.0);
            oracle.compute_accels()[centre]
        };
        let k = 2.0;
        let vortex = |p: [f64; 3]| {
            let (x, y) = (k * (p[0] - 0.3) + 0.7, k * (p[1] - 0.3) + 0.4);
            [x.sin() * y.cos(), -x.cos() * y.sin(), 0.0]
        };
        let flows: [(&str, &dyn Fn([f64; 3]) -> [f64; 3], [f64; 3]); 3] = [
            (
                "shear u = y^2 x",
                &|p| [(p[1] - 0.3).powi(2), 0.0, 0.0],
                [2.0, 0.0, 0.0],
            ),
            (
                "stretch u = x^2 x",
                &|p| [(p[0] - 0.3).powi(2), 0.0, 0.0],
                [2.0, 0.0, 0.0],
            ),
            (
                "Taylor-Green",
                &vortex,
                vortex([0.3; 3]).map(|c| -2.0 * k * k * c),
            ),
        ];
        for (name, field, laplacian) in flows {
            let a = flow(field);
            let exact = laplacian.map(|c| nu * c);
            let scale = exact.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
            let off = (0..3).fold(0.0_f64, |m, i| m.max((a[i] - exact[i]).abs()));
            assert!(
                off <= LATTICE_TOLERANCE * scale,
                "{name}: the term gives {a:?} against nu times the Laplacian {exact:?}"
            );
        }
        let straight = flow(&|p| [p[1] - 0.3, 0.0, 0.0]);
        assert!(
            straight.iter().all(|a| a.abs() < 1e-3 * nu),
            "a uniform shear has no Laplacian, got {straight:?}"
        );
    }

    /// Largest viscous pull left on the first fluid layer of a linear shear
    /// over a wall, against the pull of the fluid above it alone.
    const WALL_TOLERANCE: f64 = 0.05;

    #[test]
    fn a_wall_holds_a_linear_shear_over_it_steady() {
        let h = 0.05;
        let wall = |nu: f64| SphConfig {
            gravity: [0.0; 3],
            viscosity: 1e-3,
            boundary_viscosity: nu as f32,
            wcsph_artificial_viscosity: 0.0,
            ..water(h as f32)
        };
        let fluid = lattice([0.0, 0.0, 0.5 * h], [13, 13, 6], h);
        let samples = lattice([0.0, 0.0, -BOUNDARY_INSET * h], [13, 13, 1], h);
        let centre = 6 * 13 * 6 + 6 * 6;
        let pull = |cfg: &SphConfig| {
            let mut oracle = SphOracle::from_config(cfg, &fluid, &samples);
            for (v, p) in oracle.vel.iter_mut().zip(&fluid) {
                *v = [p[2], 0.0, 0.0];
            }
            oracle.compute_density();
            oracle.pressure.iter_mut().for_each(|p| *p = 0.0);
            oracle.compute_accels()[centre]
        };
        let above = pull(&wall(0.0));
        let held = pull(&wall(1e-3));
        assert!(above[0] > 0.0, "the fluid above pulls {above:?}");
        assert!(
            held[0].abs() <= WALL_TOLERANCE * above[0],
            "the first layer keeps {held:?} of the pull {above:?}"
        );
    }

    #[test]
    fn the_viscous_terms_keep_the_momentum_of_fluid_and_wall() {
        let h = 0.05;
        let cfg = SphConfig {
            gravity: [0.0; 3],
            viscosity: 1e-2,
            boundary_viscosity: 1e-2,
            wcsph_artificial_viscosity: 0.25,
            ..water(h as f32)
        };
        let pos = lattice([0.0, 0.0, 0.5 * h], [9; 3], h);
        let wall = lattice([0.0, 0.0, -BOUNDARY_INSET * h], [9, 9, 1], h);
        let mut oracle = SphOracle::from_config(&cfg, &pos, &wall);
        for (v, p) in oracle.vel.iter_mut().zip(&pos) {
            *v = [
                (17.0 * p[0] + 3.0 * p[1]).sin(),
                (11.0 * p[1] - 5.0 * p[2]).cos(),
                (7.0 * p[2] + 13.0 * p[0]).sin(),
            ];
        }
        oracle.vel[pos.len()..].fill([0.3, -0.2, 0.1]);
        oracle.compute_density();
        oracle.pressure.iter_mut().for_each(|p| *p = 0.0);
        let accel = oracle.compute_accels();
        let mass = oracle.mass;
        let force = |i: usize| -> [f64; 3] {
            if i < pos.len() {
                accel[i].map(|a| mass * a)
            } else {
                accel[i]
            }
        };
        let total: [f64; 3] = std::array::from_fn(|k| (0..accel.len()).map(|i| force(i)[k]).sum());
        let scale: f64 = (0..accel.len()).map(|i| norm(force(i))).sum();
        assert!(scale > 0.0, "the flow has no viscous forces");
        assert!(
            norm(total) <= 1e-9 * scale,
            "viscous forces on fluid and wall sum to {total:?} N against {scale:.3e} N in all"
        );
    }

    #[test]
    fn a_spinning_wall_drags_the_fluid_at_its_surface_velocity() {
        let h = 0.05;
        let cfg = SphConfig {
            gravity: [0.0; 3],
            boundary_viscosity: 1e-2,
            ..water(h as f32)
        };
        let gap = (1.1 * h, 0.4 * h);
        let mut oracle = SphOracle::from_config(&cfg, &[[gap.1, gap.0, 0.0]], &[[0.0; 3]]);
        oracle.compute_density();
        oracle.pressure.iter_mut().for_each(|p| *p = 0.0);
        oracle.vel[1] = [0.1, -0.05, 0.02];
        oracle.spin[1] = [0.4, -1.0, 2.0];
        let r = norm(oracle.pos[0]);
        let reach = oracle.pos[0].map(|x| BOUNDARY_INSET * f64::from(cfg.h) * x / r);
        let turn = cross(oracle.spin[1], reach);
        oracle.vel[0] = std::array::from_fn(|k| oracle.vel[1][k] + turn[k]);
        let along = norm(oracle.compute_accels()[0]);
        oracle.vel[0] = oracle.vel[1];
        let still = norm(oracle.compute_accels()[0]);
        assert!(still > 0.0, "the wall exerts no viscous force");
        assert!(
            along <= 1e-12 * still,
            "fluid moving with the wall's surface feels {along:.3e} m/s² against {still:.3e} moving with the sample"
        );
    }

    #[test]
    fn the_wall_terms_keep_the_angular_momentum_of_fluid_and_body() {
        let h = 0.05;
        let cfg = SphConfig {
            gravity: [0.0; 3],
            viscosity: 1e-2,
            boundary_viscosity: 1e-2,
            ..water(h as f32)
        };
        let pos = lattice([0.0, 0.0, 0.5 * h], [4, 4, 1], 2.2 * h);
        let wall = lattice([0.0, 0.0, -BOUNDARY_INSET * h], [16, 16, 1], 0.6 * h);
        let mut oracle = SphOracle::from_config(&cfg, &pos, &wall);
        for (v, p) in oracle.vel.iter_mut().zip(&pos) {
            *v = [
                (17.0 * p[0]).sin(),
                (11.0 * p[1] + 1.0).cos(),
                (7.0 * p[0] + 13.0 * p[1]).sin(),
            ];
        }
        let centre = [0.2, 0.15, -0.3];
        let spin = [0.7, -1.3, 2.1];
        for b in pos.len()..oracle.len() {
            let arm = sub(oracle.pos[b], centre);
            oracle.vel[b] = cross(spin, arm);
            oracle.spin[b] = spin;
        }
        oracle.compute_density();
        for (k, p) in oracle.pressure.iter_mut().take(pos.len()).enumerate() {
            *p = 50.0 + 10.0 * k as f64;
        }
        let accel = oracle.compute_accels();
        let couple = oracle.compute_couples();
        let o = [0.13, -0.07, 0.21];
        let mut total = [0.0; 3];
        let mut scale = 0.0;
        for (i, a) in accel.iter().enumerate() {
            let f = if i < pos.len() {
                a.map(|x| oracle.mass * x)
            } else {
                *a
            };
            let m = cross(sub(oracle.pos[i], o), f);
            scale += norm(m);
            for k in 0..3 {
                total[k] += m[k] + couple[i][k];
            }
        }
        assert!(scale > 0.0, "the wall exerts no force");
        assert!(
            norm(total) <= 1e-9 * scale,
            "the pair forces' moments sum to {total:?} N m against {scale:.3e} N m in all"
        );
    }

    #[test]
    fn the_viscous_step_limit_follows_h_squared_over_the_larger_viscosity() {
        let cfg = SphConfig {
            viscosity: 1e-2,
            boundary_viscosity: 1e-3,
            ..SphConfig::water().with_spacing(0.01)
        };
        assert!((cfg.viscous_dt() - 0.125e-4 / 1e-2).abs() < 1e-9);
        let walls = SphConfig {
            boundary_viscosity: 2e-2,
            ..cfg
        };
        assert!((walls.viscous_dt() - 0.125e-4 / 2e-2).abs() < 1e-9);
        let free = SphConfig {
            viscosity: 0.0,
            boundary_viscosity: 0.0,
            ..cfg
        };
        assert!(free.viscous_dt().is_infinite());
    }

    #[test]
    fn packed_lattice_density_is_near_rest_density() {
        let h = 0.05;
        let mut oracle =
            SphOracle::from_config(&water(h as f32), &lattice([0.0; 3], [8; 3], h), &[]);
        oracle.compute_density();
        let rho = oracle.density[4 * 64 + 4 * 8 + 4];
        assert!(
            (rho - 1000.0).abs() / 1000.0 < 0.15,
            "interior density {rho}"
        );
    }

    #[test]
    fn boundary_density_does_not_depend_on_the_sampling_spacing() {
        let h = 0.05;
        let wall = |spacing: f64| {
            let count = (0.6 / spacing).round() as i32 + 1;
            lattice([-0.3, 0.0, -0.3], [count, 1, count], spacing)
        };
        for height in [0.3 * h, 0.7 * h, 1.2 * h] {
            let contribution = |spacing: f64| {
                let mut oracle = SphOracle::from_config(
                    &water(h as f32),
                    &[[0.013, height, 0.007]],
                    &wall(spacing),
                );
                oracle.compute_density();
                oracle.density[0] - oracle.mass * kernel_w(0.0, h)
            };
            let (coarse, fine) = (contribution(h), contribution(0.5 * h));
            assert!(
                (coarse / fine - 1.0).abs() < 0.05,
                "wall density at {height}: {coarse:.1} (spacing h) vs {fine:.1} (spacing h/2)"
            );
        }
    }

    #[test]
    fn step_keeps_particles_finite_and_in_domain() {
        let h = 0.05;
        let cfg = SphConfig {
            domain_min: [-1.0, 0.0, -1.0],
            domain_max: [1.0, 1.0, 1.0],
            ..water(h as f32)
        };
        let mut oracle = SphOracle::from_config(&cfg, &lattice([0.0, 0.2, 0.0], [5; 3], h), &[]);
        for _ in 0..200 {
            oracle.step(1.0e-4);
        }
        for p in &oracle.pos {
            for (k, &c) in p.iter().enumerate() {
                assert!(c.is_finite(), "non-finite position");
                assert!(
                    c >= oracle.domain_min[k] - 1e-9 && c <= oracle.domain_max[k] + 1e-9,
                    "particle left the domain on axis {k}: {c}"
                );
            }
        }
    }

    #[test]
    fn fluid_rests_in_a_tank_and_loads_it_with_its_weight() {
        let h = 0.05;
        let fluid = lattice([0.5 * h, 0.5 * h, 0.5 * h], [4, 4, 4], h);
        let walls: Vec<[f64; 3]> = box_tank_walls([0.0; 3], [0.2, 0.3, 0.2], h as f32)
            .iter()
            .map(|p| f64x3(*p))
            .collect();
        let mut oracle = SphOracle::from_config(&water(h as f32), &fluid, &walls);
        let mut load = 0.0;
        let (settle, window) = (1000, 1000);
        for step in 0..settle + window {
            oracle.step(5.0e-4);
            if step >= settle {
                let fy: f64 = oracle.force[oracle.n_fluid..].iter().map(|f| f[1]).sum();
                load += fy / window as f64;
            }
        }
        for p in &oracle.pos[..oracle.n_fluid] {
            let inside = (0..3).all(|k| p[k] > 0.0 && p[k] < 0.2 + if k == 1 { 0.1 } else { 0.0 });
            assert!(inside, "fluid left the tank: {p:?}");
        }
        assert_eq!(
            oracle.pos[oracle.n_fluid..],
            walls[..],
            "a static sample moved"
        );
        let weight = oracle.n_fluid as f64 * oracle.mass * -oracle.gravity[1];
        println!(
            "tank: walls carry {:.3} N of the fluid weight {weight:.3} N",
            -load
        );
        assert!(
            (load / -weight - 1.0).abs() < 0.03,
            "walls carry {load:.3} N of the fluid weight {weight:.3} N"
        );
    }

    #[test]
    fn a_kinematic_body_receives_the_reaction_of_the_fluid() {
        let h = 0.05;
        let fluid = lattice([-0.1, 0.1, -0.1], [5, 3, 5], h);
        let sph = SphOracle::from_config(&water(h as f32), &fluid, &[]);
        let plate = surface_box(Vec3::new(0.2, 0.0, 0.2), h);
        let body = SphOracleBody {
            samples: plate,
            pose: Transform::from_translation(Vec3::new(0.0, 0.05, 0.0)),
            com: Vec3::new(0.0, 0.05, 0.0),
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            start: 0,
        };
        let mut fsi = SphFsiOracle::new(sph, vec![body]);
        let mut total = Vec3::ZERO;
        for _ in 0..60 {
            let w = fsi.step_fsi(2.5e-4, 10)[0];
            total += w.force;
        }
        let fluid_momentum: f64 = fsi.sph.vel[..fsi.sph.n_fluid]
            .iter()
            .map(|v| v[1] * fsi.sph.mass)
            .sum();
        let gravity_impulse =
            fsi.sph.gravity[1] * fsi.sph.n_fluid as f64 * fsi.sph.mass * 600.0 * 2.5e-4;
        let plate_impulse = total.y * 10.0 * 2.5e-4;
        assert!(total.y < 0.0, "the fluid must push the plate down");
        assert!(
            (fluid_momentum - (gravity_impulse - plate_impulse)).abs()
                < 1e-9 * gravity_impulse.abs().max(1.0),
            "momentum: fluid {fluid_momentum} vs gravity {gravity_impulse} - plate {plate_impulse}"
        );
    }

    #[test]
    fn granular_stress_obeys_drucker_prager_yield() {
        let h = 0.05;
        let pos = lattice([0.0; 3], [5; 3], 0.95 * h);
        let n = pos.len();
        let make = |friction: f32| {
            let cfg = SphConfig {
                gravity: [0.0; 3],
                wcsph_artificial_viscosity: 0.25,
                friction,
                ..water(h as f32)
            };
            SphOracle::from_config(&cfg, &pos, &[])
        };
        let interior = 2 * 25 + 2 * 5 + 2;
        let snorm = |s: [f64; 6]| {
            (s[0] * s[0]
                + s[1] * s[1]
                + s[2] * s[2]
                + 2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]))
                .sqrt()
        };
        let sheared_stress = |friction: f32, shear: f64| -> ([f64; 6], f64) {
            let mut sand = make(friction);
            sand.compute_density();
            for i in 0..n {
                sand.vel[i] = [shear * sand.pos[i][1], 0.0, 0.0];
            }
            sand.update_stress(2.0e-4);
            (sand.stress[interior], sand.pressure[interior])
        };
        let (s_lo, p) = sheared_stress(0.6, 50.0);
        let (s_hi, _) = sheared_stress(0.6, 500.0);
        assert!(
            p > 0.0,
            "compressed block carries no confining pressure: p={p}"
        );
        let tau_y = 0.6 * p;
        let (lo, hi) = (snorm(s_lo), snorm(s_hi));
        assert!(
            lo <= tau_y * 1.001 && hi <= tau_y * 1.001,
            "deviatoric stress exceeds the yield {tau_y}: lo={lo} hi={hi}"
        );
        assert!(
            s_lo[3] > 0.0 && s_hi[3] > 0.0,
            "shear stress is not dissipative"
        );
        assert!(
            hi > lo && hi > 0.6 * tau_y && lo > 0.0,
            "stress is not monotone toward the yield: lo={lo} hi={hi} tau_y={tau_y}"
        );
        let (water_s, _) = sheared_stress(0.0, 500.0);
        assert_eq!(
            water_s, [0.0; 6],
            "frictionless material carries no shear stress"
        );
    }
}
