//! Single-threaded host implementation of the GPU substep, for small reference runs.

use std::collections::HashMap;

use glam::{Mat3, Vec3};

use crate::collider::Collider;
use crate::config::GranularConfig;
use crate::emitter::box_lattice;
use crate::material::GranularMaterial;
use crate::plasticity::{
    Cone, hencky_kirchhoff, kirchhoff_tensor, project, returned_gradient, svd3,
};
use crate::sdf::SdfGrid;

/// Host-side material point state.
#[derive(Clone, Copy, Debug)]
pub struct CpuParticle {
    pub x: Vec3,
    pub v: Vec3,
    pub c: Mat3,
    pub f: Mat3,
    pub tau: Mat3,
    pub volume_correction: f32,
    pub plastic: f32,
    pub material: u32,
    /// Code of its material's variation, zero for none.
    pub variation: u16,
}

/// Reference solver with the same transfers, boundaries and return mapping as the GPU world.
pub struct CpuGranular {
    pub config: GranularConfig,
    pub materials: Vec<GranularMaterial>,
    pub colliders: Vec<Collider>,
    /// Grids for [`ColliderShape::Grid`](crate::ColliderShape::Grid) colliders, by [`SdfId`](crate::SdfId).
    pub grids: Vec<SdfGrid>,
    pub particles: Vec<CpuParticle>,
    grid: HashMap<u64, [f32; 4]>,
}

fn bspline(fx: Vec3) -> [Vec3; 3] {
    let a = Vec3::splat(1.5) - fx;
    let b = fx - Vec3::ONE;
    let c = fx - Vec3::splat(0.5);
    [0.5 * a * a, Vec3::splat(0.75) - b * b, 0.5 * c * c]
}

fn friction_project(v: Vec3, n: Vec3, mu: f32) -> Vec3 {
    let vn = v.dot(n);
    if vn >= 0.0 {
        return v;
    }
    let vt = v - vn * n;
    let lt = vt.length();
    if lt <= -mu * vn {
        return Vec3::ZERO;
    }
    vt * (1.0 + mu * vn / lt)
}

/// Velocity on the `side` face of `axis` with inward normal `n`: a mirror
/// zeroes the normal component, a wall projects it with Coulomb friction.
fn face_project(cfg: &GranularConfig, v: Vec3, n: Vec3, axis: usize, side: usize) -> Vec3 {
    if cfg.mirror[axis][side] {
        v - v.dot(n) * n
    } else {
        friction_project(v, n, cfg.face_friction(axis, side))
    }
}

impl CpuGranular {
    pub fn new(config: GranularConfig, material: GranularMaterial) -> Self {
        Self {
            grid: HashMap::new(),
            config,
            materials: vec![material],
            colliders: Vec::new(),
            grids: Vec::new(),
            particles: Vec::new(),
        }
    }

    pub fn spawn_box(&mut self, min: [f32; 3], max: [f32; 3], velocity: [f32; 3]) {
        for x in box_lattice(
            Vec3::from(min),
            Vec3::from(max),
            self.config.particle_spacing(),
        ) {
            self.particles.push(CpuParticle {
                x,
                v: Vec3::from(velocity),
                c: Mat3::ZERO,
                f: Mat3::IDENTITY,
                tau: Mat3::ZERO,
                volume_correction: 0.0,
                plastic: 0.0,
                material: 0,
                variation: self.materials[0]
                    .variation
                    .map_or(0, |v| v.code_at(x.as_dvec3().to_array())),
            });
        }
    }

    fn node(&self, c: [i32; 3]) -> u64 {
        let d = self.config.grid_dims().map(u64::from);
        c[0] as u64 + d[0] * (c[1] as u64 + d[1] * c[2] as u64)
    }

    /// One substep at time `time` within the current step.
    pub fn substep(&mut self, dt: f32, time: f32) {
        let cfg = self.config;
        let dx = cfg.cell_size;
        let inv_dx = 1.0 / dx;
        let origin = Vec3::from(cfg.grid_origin());
        let volume = cfg.particle_volume();
        self.grid.clear();

        for p in &self.particles {
            let mass = self.materials[p.material as usize]
                .varied(p.variation)
                .density
                * volume;
            let xp = (p.x - origin) * inv_dx;
            let base = (xp - Vec3::splat(0.5)).floor();
            let fx = xp - base;
            let w = bspline(fx);
            let affine = p.tau * (-dt * volume * 4.0 * inv_dx * inv_dx) + p.c * mass;
            let b = base.as_ivec3();
            for i in 0..3 {
                for j in 0..3 {
                    for k in 0..3 {
                        let weight = w[i].x * w[j].y * w[k].z;
                        let dpos = (Vec3::new(i as f32, j as f32, k as f32) - fx) * dx;
                        let m = weight * (p.v * mass + affine * dpos);
                        let n = self.node([b.x + i as i32, b.y + j as i32, b.z + k as i32]);
                        let g = self.grid.entry(n).or_insert([0.0; 4]);
                        g[0] += m.x;
                        g[1] += m.y;
                        g[2] += m.z;
                        g[3] += weight * mass;
                    }
                }
            }
        }

        let dims = cfg.grid_dims().map(u64::from);
        let eps = 1e-4 * dx;
        for (&idx, g) in self.grid.iter_mut() {
            let mass = g[3];
            if mass <= 0.0 {
                *g = [0.0; 4];
                continue;
            }
            let mut v = Vec3::new(g[0], g[1], g[2]) / mass + dt * Vec3::from(cfg.gravity);
            let c = [
                idx % dims[0],
                (idx / dims[0]) % dims[1],
                idx / (dims[0] * dims[1]),
            ];
            let x = origin + Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32) * dx;
            for a in 0..3 {
                let mut n = Vec3::ZERO;
                n[a] = 1.0;
                if x[a] <= cfg.domain_min[a] + eps {
                    v = face_project(&cfg, v, n, a, 0);
                }
                if x[a] >= cfg.domain_max[a] - eps {
                    v = face_project(&cfg, v, -n, a, 1);
                }
            }
            for col in &self.colliders {
                let mut moved = *col;
                moved.position =
                    (Vec3::from(col.position) + Vec3::from(col.linear_velocity) * time).to_array();
                let spin = glam::Quat::from_scaled_axis(Vec3::from(col.angular_velocity) * time);
                moved.rotation = (spin * glam::Quat::from_array(col.rotation)).to_array();
                let (d, n) = moved.distance_in(&self.grids, x);
                if d > 0.0 {
                    continue;
                }
                let vb = moved.velocity_at(x);
                v = vb + friction_project(v - vb, n, col.friction);
            }
            *g = [v.x, v.y, v.z, mass];
        }

        for idx in 0..self.particles.len() {
            let p = self.particles[idx];
            let xp = (p.x - origin) * inv_dx;
            let base = (xp - Vec3::splat(0.5)).floor();
            let fx = xp - base;
            let w = bspline(fx);
            let b = base.as_ivec3();
            let mut vel = Vec3::ZERO;
            let mut bm = Mat3::ZERO;
            for i in 0..3 {
                for j in 0..3 {
                    for k in 0..3 {
                        let weight = w[i].x * w[j].y * w[k].z;
                        let dpos = (Vec3::new(i as f32, j as f32, k as f32) - fx) * dx;
                        let n = self.node([b.x + i as i32, b.y + j as i32, b.z + k as i32]);
                        let g =
                            Vec3::from_slice(&self.grid.get(&n).copied().unwrap_or_default()[..3])
                                * weight;
                        vel += g;
                        bm += Mat3::from_cols(g * dpos.x, g * dpos.y, g * dpos.z);
                    }
                }
            }
            let c = bm * (4.0 * inv_dx * inv_dx);
            let mut x = p.x + dt * vel;
            for a in 0..3 {
                if x[a] < cfg.domain_min[a] {
                    x[a] = cfg.domain_min[a];
                    vel[a] = vel[a].max(0.0);
                }
                if x[a] > cfg.domain_max[a] {
                    x[a] = cfg.domain_max[a];
                    vel[a] = vel[a].min(0.0);
                }
            }
            let f_trial = (Mat3::IDENTITY + dt * c) * p.f;
            let m = self.materials[p.material as usize].varied(p.variation);
            let (mu, lambda) = m.lame();
            let phi = m
                .hardening
                .map_or(m.friction_angle, |h| h.friction_angle(p.plastic));
            let s = svd3(f_trial);
            let pr = project(s.sigma, p.volume_correction, Cone::new(&m, phi));
            let e = pr.log_strain;
            let f = returned_gradient(f_trial, &s, e);
            let tau = kirchhoff_tensor(s.u, hencky_kirchhoff(e, mu, lambda));
            self.particles[idx] = CpuParticle {
                x,
                v: vel,
                c,
                f,
                tau,
                volume_correction: pr.volume_correction,
                plastic: p.plastic + pr.plastic,
                material: p.material,
                variation: p.variation,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror_face_holds_normal_velocity_both_ways() {
        let cfg = GranularConfig::new([0.0; 3], [1.0; 3]).with_mirror(0, 1);
        let minus = Vec3::new(-0.3, 0.2, 0.1);
        let plus = Vec3::new(0.3, 0.2, 0.1);
        for v in [minus, plus] {
            assert_eq!(
                face_project(&cfg, v, -Vec3::X, 0, 1),
                Vec3::new(0.0, 0.2, 0.1)
            );
        }
        assert_eq!(face_project(&cfg, plus, Vec3::X, 0, 0), plus);
        let slid = face_project(&cfg, minus, Vec3::X, 0, 0);
        assert_eq!(slid, friction_project(minus, Vec3::X, cfg.wall_friction));
        assert!(slid.length() < minus.length());
    }

    #[test]
    fn free_fall_matches_gravity() {
        let cfg = GranularConfig::new([0.0, 0.0, 0.0], [0.2, 0.6, 0.2]);
        let mut sim = CpuGranular::new(cfg, GranularMaterial::dry_sand());
        sim.spawn_box([0.08, 0.4, 0.08], [0.12, 0.44, 0.12], [0.0; 3]);
        let dt = 1e-3;
        for k in 0..100 {
            sim.substep(dt, k as f32 * dt);
        }
        for p in &sim.particles {
            assert!((p.v.y + 9.81 * 0.1).abs() < 1e-3, "{}", p.v.y);
        }
    }

    #[test]
    fn block_settles_on_floor_without_sinking() {
        let mut cfg = GranularConfig::new([0.0, 0.0, 0.0], [0.2, 0.2, 0.2]);
        cfg.cell_size = 0.02;
        let mut sim = CpuGranular::new(cfg, GranularMaterial::dry_sand());
        sim.spawn_box([0.06, 0.0, 0.06], [0.14, 0.04, 0.14], [0.0; 3]);
        let n = sim.particles.len();
        let dt = 2e-4;
        for k in 0..1000 {
            sim.substep(dt, k as f32 * dt);
        }
        assert_eq!(sim.particles.len(), n);
        let min_y = sim.particles.iter().map(|p| p.x.y).fold(f32::MAX, f32::min);
        let max_speed = sim
            .particles
            .iter()
            .map(|p| p.v.length())
            .fold(0.0, f32::max);
        assert!(min_y >= 0.0);
        assert!(max_speed < 0.05, "{max_speed}");
    }
}
