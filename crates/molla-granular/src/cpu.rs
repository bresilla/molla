//! Single-threaded host implementation of the GPU substep, for small reference runs.

use std::collections::BTreeMap;

use glam::{Mat3, Vec3};
use molla_core::{Error, Result};

use crate::collider::{Collider, Sunk};
use crate::config::GranularConfig;
use crate::emitter::box_lattice;
use crate::ground::{
    Activity, BLOCK, Grain, GrainHost, HeldGround, Look, Owners, TileKey, stretch_of_stress,
};
use crate::material::GranularMaterial;
use crate::plasticity::{
    Cone, hencky_kirchhoff, kirchhoff_tensor, project, returned_gradient, svd3,
};
use crate::sdf::SdfGrid;
use crate::thin::{Blade, Sides, cut, cut_arms, mark};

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
    /// Thin blades within reach and the face of each the grain is on.
    pub sides: Sides,
    /// Tight body it is in.
    pub sunk: Option<Sunk>,
    pub tag: u32,
    pub id: u32,
    /// Place it belongs to and for how long it has been away, for ground that rests.
    pub place: Option<(Vec3, f32)>,
    /// Movement that its place has rounded away so far, m.
    pub carried: Vec3,
}

/// Reference solver with the same transfers, boundaries and return mapping as the GPU world.
#[derive(Clone)]
pub struct CpuGranular {
    pub config: GranularConfig,
    pub materials: Vec<GranularMaterial>,
    pub colliders: Vec<Collider>,
    /// Grids for [`ColliderShape::Grid`](crate::ColliderShape::Grid) colliders, by [`SdfId`](crate::SdfId).
    pub grids: Vec<SdfGrid>,
    pub particles: Vec<CpuParticle>,
    /// Resting ground whose grid nodes stand still.
    pub held: Option<HeldGround>,
    /// Grains beyond the solid ground at the last look.
    strays: usize,
    /// Grains at the edge of resting ground: they weigh and press on the grid but do not move.
    pub edge: Vec<CpuParticle>,
    /// Impulse the medium gave each collider in the last substep, N s.
    pub impulses: Vec<Vec3>,
    /// Angular impulse about the world origin the medium gave each thin or tight body in the last
    /// substep.
    pub turns: Vec<Vec3>,
    /// Grains put back on the face of a thin blade in all substeps so far.
    pub returned: u64,
    /// Times a grain ended a substep with a speed, shape or opening that was no number.
    pub broken: u64,
    /// Impulse the medium gave the resting ground in the last substep, N s.
    pub held_impulse: Vec3,
    grid: Vec<[f32; 4]>,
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

/// Least weight of the nodes outside bodies from which a grain tells the density around it; less than
/// this is a few nodes at the rim.
const LEAST_SEEN: f32 = 0.01;

/// Share of a node's surroundings that no body fills from which its mass tells a density.
const LEAST_FREE: f32 = 0.25;

/// Share of the soil around a node, weighted as the grains are, on its side of a face `s` cells away.
fn inside(s: f32) -> f32 {
    let s = s.clamp(-1.5, 1.5);
    let far = 1.5 - s.abs();
    match s {
        _ if s > 0.5 => 1.0 - far * far * far / 6.0,
        _ if s < -0.5 => far * far * far / 6.0,
        _ => 0.5 + 0.75 * s - s * s * s / 3.0,
    }
}

/// Share of a grain's surroundings that lies inside the domain, for its weights `w` on the nodes from
/// `first` on.
fn room(cfg: &GranularConfig, first: Vec3, w: [Vec3; 3]) -> f32 {
    let axis = |a: usize| {
        let part = |i: usize| {
            let x = first[a] + i as f32 * cfg.cell_size;
            let low = inside((x - cfg.domain_min[a]) / cfg.cell_size);
            w[i][a] * (low + inside((cfg.domain_max[a] - x) / cfg.cell_size) - 1.0)
        };
        part(0) + part(1) + part(2)
    };
    axis(0) * axis(1) * axis(2)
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

impl CpuParticle {
    /// State that survives rest.
    pub fn grain(&self) -> Grain {
        Grain {
            position: self.x,
            stress: self.tau,
            volume_gain: self.volume_correction,
            plastic: self.plastic,
            material: self.material,
            variation: self.variation,
            tag: self.tag,
            id: self.id,
        }
    }
}

impl CpuGranular {
    pub fn new(config: GranularConfig, material: GranularMaterial) -> Self {
        Self {
            grid: Vec::new(),
            held: None,
            strays: 0,
            edge: Vec::new(),
            impulses: Vec::new(),
            turns: Vec::new(),
            returned: 0,
            broken: 0,
            held_impulse: Vec3::ZERO,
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
                sides: Sides::default(),
                sunk: None,
                tag: 0,
                id: self.particles.len() as u32,
                place: None,
                carried: Vec3::ZERO,
            });
        }
    }

    /// Grain `g` standing still, with the stretch that carries its stress.
    pub fn grain_particle(&self, g: &Grain) -> CpuParticle {
        CpuParticle {
            x: g.position,
            v: Vec3::ZERO,
            c: Mat3::ZERO,
            f: stretch_of_stress(g.stress, &self.materials[g.material as usize]),
            tau: g.stress,
            volume_correction: g.volume_gain,
            plastic: g.plastic,
            material: g.material,
            variation: g.variation,
            sides: Sides::default(),
            sunk: None,
            tag: g.tag,
            id: g.id,
            place: None,
            carried: Vec3::ZERO,
        }
    }

    fn node(&self, c: [i32; 3]) -> usize {
        let d = self.config.grid_dims().map(|n| n as usize);
        c[0] as usize + d[0] * (c[1] as usize + d[1] * c[2] as usize)
    }

    /// One substep at time `time` within the current step.
    pub fn substep(&mut self, dt: f32, time: f32) {
        let cfg = self.config;
        let dx = cfg.cell_size;
        let inv_dx = 1.0 / dx;
        let origin = Vec3::from(cfg.grid_origin());
        let volume = cfg.particle_volume();
        let dims = cfg.grid_dims().map(|n| n as usize);
        self.grid.clear();
        self.grid.resize(dims[0] * dims[1] * dims[2], [0.0; 4]);
        self.impulses.clear();
        self.impulses.resize(self.colliders.len(), Vec3::ZERO);
        self.turns.clear();
        self.turns.resize(self.colliders.len(), Vec3::ZERO);
        self.held_impulse = Vec3::ZERO;
        let at = |t: f32| -> Vec<Blade> {
            let all = self.colliders.iter().enumerate();
            all.filter_map(|(i, c)| Blade::at(i, c, t)).collect()
        };
        let (blades, moved_blades) = (at(time), at(time + dt));
        let tight = self.colliders.iter().enumerate().filter(|(_, c)| c.tight);
        let tight: Vec<_> = tight
            .map(|(i, c)| (i, c.advanced(time), c.advanced(time + dt)))
            .collect();
        let deepest: Vec<f32> = self.grids.iter().map(SdfGrid::deepest).collect();
        let limits: Vec<f32> = (self.colliders.iter())
            .map(|c| c.sink_limit(&deepest, dx))
            .collect();
        for p in self.particles.iter_mut().chain(&mut self.edge) {
            p.sides = mark(&blades, p.sides, p.x, dx);
        }

        for p in self.particles.iter().chain(&self.edge) {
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
                        if !p.sides.is_empty() && cut(&blades, p.sides, p.x + dpos).is_some() {
                            continue;
                        }
                        let m = weight * (p.v * mass + affine * dpos);
                        let n = self.node([b.x + i as i32, b.y + j as i32, b.z + k as i32]);
                        let g = &mut self.grid[n];
                        g[0] += m.x;
                        g[1] += m.y;
                        g[2] += m.z;
                        g[3] += weight * mass;
                    }
                }
            }
        }

        let eps = 1e-4 * dx;
        for (idx, g) in self.grid.iter_mut().enumerate() {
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
            let mut free = 1.0;
            let given = self.impulses.iter_mut().zip(&mut self.turns);
            for (col, (impulse, turn)) in self.colliders.iter().zip(given) {
                if col.thin {
                    continue;
                }
                let mut moved = *col;
                moved.position =
                    (Vec3::from(col.position) + Vec3::from(col.linear_velocity) * time).to_array();
                let spin = glam::Quat::from_scaled_axis(Vec3::from(col.angular_velocity) * time);
                moved.rotation = (spin * glam::Quat::from_array(col.rotation)).to_array();
                let (d, n) = moved.distance_in(&self.grids, x);
                free *= inside(d * inv_dx);
                if d > 0.0 {
                    continue;
                }
                let vb = moved.velocity_at(x);
                let before = v;
                v = vb + friction_project(v - vb, n, col.friction);
                *impulse += mass * (before - v);
                if col.tight {
                    *turn += x.cross(mass * (before - v));
                }
            }
            for b in &blades {
                let Some(n) = b.holds(x, 0.5 * dx) else {
                    continue;
                };
                let before = v;
                let vb = b.velocity_at(x);
                v = vb + friction_project(v - vb, n, b.friction());
                self.impulses[b.index] += mass * (before - v);
                self.turns[b.index] += x.cross(mass * (before - v));
            }
            if self.held.as_ref().is_some_and(|h| h.holds(x)) {
                self.held_impulse += mass * v;
                v = Vec3::ZERO;
            }
            // what the soil weighs where no body is; too little of it is left to tell inside one
            let weighs = if free < LEAST_FREE { -1.0 } else { mass / free };
            *g = [v.x, v.y, v.z, weighs];
        }

        for idx in 0..self.particles.len() {
            let p = self.particles[idx];
            let xp = (p.x - origin) * inv_dx;
            let base = (xp - Vec3::splat(0.5)).floor();
            let fx = xp - base;
            let w = bspline(fx);
            let b = base.as_ivec3();
            let mass = self.materials[p.material as usize]
                .varied(p.variation)
                .density
                * volume;
            let push = p.tau * (-dt * volume * 4.0 * inv_dx * inv_dx / mass);
            let arms = cut_arms(&blades, p.sides, p.x, w, fx, dx);
            let mut vel = Vec3::ZERO;
            let (mut around, mut seen) = (0.0, 0.0);
            let mut bm = Mat3::ZERO;
            for i in 0..3 {
                for j in 0..3 {
                    for k in 0..3 {
                        let weight = w[i].x * w[j].y * w[k].z;
                        let dpos = (Vec3::new(i as f32, j as f32, k as f32) - fx) * dx;
                        let n = self.node([b.x + i as i32, b.y + j as i32, b.z + k as i32]);
                        let blade = if p.sides.is_empty() {
                            None
                        } else {
                            cut(&blades, p.sides, p.x + dpos)
                        };
                        let v = if let Some((b, side)) = blade {
                            let arm = arms.iter().find(|a| a.0 == b.index).map_or(dpos, |a| a.1);
                            let free = p.v + p.c * dpos + push * arm + dt * Vec3::from(cfg.gravity);
                            let vb = b.velocity_at(p.x + dpos);
                            let held =
                                vb + friction_project(free - vb, b.normal(side), b.friction());
                            let blow = weight * mass * (free - held);
                            self.impulses[b.index] += blow;
                            self.turns[b.index] += (p.x + dpos).cross(blow)
                                + weight * mass * dpos.cross(push * (dpos - arm));
                            held
                        } else {
                            Vec3::from_slice(&self.grid[n][..3])
                        };
                        if self.grid[n][3] >= 0.0 {
                            around += weight * self.grid[n][3];
                            seen += weight;
                        }
                        let g = v * weight;
                        vel += g;
                        bm += Mat3::from_cols(g * dpos.x, g * dpos.y, g * dpos.z);
                    }
                }
            }
            let c = bm * (4.0 * inv_dx * inv_dx);
            // what the rule for tight bodies adds to the strain of the grain
            let mut pressed = Mat3::ZERO;
            let mut sunk = p.sunk;
            for (i, body, _) in &tight {
                let Some(s) = sunk.filter(|s| s.body == *i) else {
                    continue;
                };
                let (slowed, more) = body.slow(&s, limits[*i], p.x, vel, c);
                self.impulses[*i] += mass * (vel - slowed);
                self.turns[*i] += mass * p.x.cross(vel - slowed);
                vel = slowed;
                pressed += more;
            }
            let mut way = dt * vel;
            if cfg.exact_places {
                way += p.carried;
            }
            let mut x = p.x + way;
            let mut carried = if cfg.exact_places {
                way - (x - p.x)
            } else {
                Vec3::ZERO
            };
            for (b, after) in blades.iter().zip(&moved_blades) {
                let Some(side) = p.sides.of(b.index) else {
                    continue;
                };
                if let Some(face) = b.put_back(after, side, p.x, x) {
                    self.turns[b.index] -= mass * (face - x).cross(vel);
                    x = face;
                    carried = Vec3::ZERO;
                    self.returned += 1;
                }
            }
            sunk = tight.iter().find_map(|(i, before, after)| {
                let s = sunk.filter(|s| s.body == *i);
                before.sink(after, &self.grids, *i, s, p.x, x)
            });
            for a in 0..3 {
                if x[a] < cfg.domain_min[a] {
                    x[a] = cfg.domain_min[a];
                    vel[a] = vel[a].max(0.0);
                    carried[a] = 0.0;
                }
                if x[a] > cfg.domain_max[a] {
                    x[a] = cfg.domain_max[a];
                    vel[a] = vel[a].min(0.0);
                    carried[a] = 0.0;
                }
            }
            if let Some(s) = p.sunk.filter(|_| seen > LEAST_SEEN) {
                let first = origin + base * dx;
                let density = around * inv_dx.powi(3) / (seen * room(&cfg, first, w));
                let own = p.f.determinant() * p.volume_correction.exp();
                let full = density * volume / mass * own;
                let body = tight.iter().find(|t| t.0 == s.body);
                pressed += body.map_or(Mat3::ZERO, |t| {
                    t.1.settle(&s, limits[s.body], full, p.x, dx)
                });
            }
            let f_trial = (Mat3::IDENTITY + dt * (c + pressed)) * p.f;
            let m = self.materials[p.material as usize].varied(p.variation);
            let (mu, lambda) = m.lame();
            let phi = m
                .hardening
                .map_or(m.friction_angle, |h| h.friction_angle(p.plastic));
            let s = svd3(f_trial);
            let opening = if m.settles(p.plastic) && seen > LEAST_SEEN {
                let first = origin + base * dx;
                let density = around * inv_dx.powi(3) / (seen * room(&cfg, first, w));
                let mean = &self.materials[p.material as usize];
                mean.loose_opening(p.volume_correction, density, cfg.density_noise())
            } else {
                p.volume_correction
            };
            let pr = project(s.sigma, opening, Cone::new(&m.torn(p.plastic), phi));
            let e = pr.log_strain;
            let f = returned_gradient(f_trial, &s, e);
            let stress = hencky_kirchhoff(e, mu, lambda);
            let tau = kirchhoff_tensor(s.u, stress);
            let torn = p.plastic + pr.plastic * m.tearing(stress, phi);
            if !(vel.is_finite()
                && f.is_finite()
                && pr.volume_correction.is_finite()
                && torn.is_finite())
            {
                self.broken += 1;
            }
            self.particles[idx] = CpuParticle {
                x,
                v: vel,
                c,
                f,
                tau,
                volume_correction: pr.volume_correction,
                plastic: torn,
                material: p.material,
                variation: p.variation,
                sides: p.sides,
                sunk,
                tag: p.tag,
                id: p.id,
                place: p.place,
                carried,
            };
        }
    }
}

impl GrainHost for CpuGranular {
    fn capacity(&self) -> usize {
        self.config.max_particles as usize
    }

    fn extent(&self) -> [[f32; 2]; 2] {
        [self.config.domain_min, self.config.domain_max].map(|p| [p[0], p[2]])
    }

    fn strays(&self) -> usize {
        self.strays
    }

    fn materials(&self) -> &[GranularMaterial] {
        &self.materials
    }

    fn add(&mut self, grains: &[Grain]) -> Result<()> {
        let lo = Vec3::from(self.config.domain_min);
        let hi = Vec3::from(self.config.domain_max);
        if let Some(g) = grains
            .iter()
            .find(|g| g.position.cmplt(lo).any() || g.position.cmpgt(hi).any())
        {
            return Err(Error::Build(format!(
                "grain at {} lies outside the solver's domain",
                g.position
            )));
        }
        let woken: Vec<_> = grains.iter().map(|g| self.grain_particle(g)).collect();
        self.particles.extend(woken);
        Ok(())
    }

    fn activity(&mut self, owners: &Owners, look: Look) -> Result<Vec<(TileKey, Activity)>> {
        let mut tiles: BTreeMap<TileKey, Activity> = BTreeMap::new();
        let cell = self.config.cell_size;
        self.strays = 0;
        let column = |x: Vec3| [x.z, x.x].map(|v| (v / cell).floor() as i32);
        let mut tops: BTreeMap<[i32; 2], f32> = BTreeMap::new();
        for p in &self.particles {
            let top = tops.entry(column(p.x)).or_insert(p.x.y);
            *top = top.max(p.x.y);
        }
        // grains in the two topmost cells of every block of a tile
        let many = ((owners.side / f64::from(cell)).round() as usize).div_ceil(BLOCK);
        let mut upper: BTreeMap<TileKey, Vec<u32>> = BTreeMap::new();
        for p in &mut self.particles {
            let new = p.place.is_none();
            let (place, away) = p.place.unwrap_or((p.x, 0.0));
            let far = (p.x - place).length() / cell;
            let away = if far > look.limit {
                away + look.dt
            } else {
                0.0
            };
            let left = far.max(p.v.length() * look.dt / cell) > 0.4
                || (far > look.limit && away >= look.swing);
            p.place = Some(if left || look.renew {
                (p.x, 0.0)
            } else {
                (place, away)
            });
            let key = owners.owner(p.x);
            let rests = |k: &TileKey| owners.awake.binary_search(k).is_err();
            if let Some(held) = self.held.as_ref().filter(|_| rests(&key)) {
                let Some(top) = held.top(p.x.x, p.x.z) else {
                    self.strays += 1;
                    continue;
                };
                // in the air it wakes nothing, but where it lands within two looks
                // or two cells the ground wakes now; one look would only see the
                // underside of a clod, and too small a blow
                if p.x.y > top + 2.0 * cell {
                    // time in which it stops
                    let stop = look.dt.max(cell / p.v.length().max(1e-6));
                    let ahead = p.x + p.v * 2.0 * stop;
                    let landing = TileKey::of(ahead, owners.side);
                    let lands = held
                        .top(ahead.x, ahead.z)
                        .is_some_and(|t| ahead.y <= t + 2.0 * cell);
                    if lands && rests(&landing) {
                        let tile = tiles.entry(landing).or_default();
                        tile.grains += 1;
                        tile.left += (-p.v.y / stop).max(0.0) as u32;
                    }
                    continue;
                }
            }
            let corner = key.corner(owners.side);
            let local = p.x - Vec3::new(corner[0], 0.0, corner[1]);
            let tile = tiles.entry(key).or_default();
            // one that is higher over the ground beyond a side does not touch it
            let side = owners.side as f32;
            let touches = |x: f32, z: f32| {
                let top = self.held.as_ref().and_then(|h| h.top(x, z));
                top.is_none_or(|t| p.x.y <= t + 2.0 * cell)
            };
            let near = [
                touches(corner[0] - 0.5 * cell, p.x.z),
                touches(corner[0] + side + 0.5 * cell, p.x.z),
                touches(p.x.x, corner[1] - 0.5 * cell),
                touches(p.x.x, corner[1] + side + 0.5 * cell),
            ];
            tile.count(local, side, look.strip, left, new, near);
            tile.fast += u32::from(p.v.length() > look.fast);
            tile.press(local, side, look.strip, p.grain().stress);
            if !left && !new {
                let way = (p.x - place) / cell;
                tile.way.resize(1 + many * many, Vec3::ZERO);
                tile.way[0] += way;
                if tops[&column(p.x)] - p.x.y <= 2.0 * cell {
                    let [i, k] =
                        [local.x, local.z].map(|v| ((v / cell) as usize / BLOCK).min(many - 1));
                    tile.way[1 + k * many + i] += way;
                    upper.entry(key).or_insert_with(|| vec![0; many * many])[k * many + i] += 1;
                }
            }
        }
        for (key, tile) in &mut tiles {
            if let Some((whole, blocks)) = tile.way.split_first_mut() {
                *whole /= tile.grains.saturating_sub(tile.left).max(1) as f32;
                for (way, n) in blocks.iter_mut().zip(upper.get(key).into_iter().flatten()) {
                    *way /= (*n).max(1) as f32;
                }
            }
        }
        Ok(tiles.into_iter().collect())
    }

    fn moving(&self) -> usize {
        self.particles.len()
    }

    fn take(&mut self, owners: &Owners, tiles: &[TileKey]) -> Result<Vec<Vec<Grain>>> {
        let mut out = vec![Vec::new(); tiles.len()];
        self.particles
            .retain(|p| match tiles.binary_search(&owners.owner(p.x)) {
                Ok(i) => {
                    out[i].push(p.grain());
                    false
                }
                Err(_) => true,
            });
        Ok(out)
    }

    fn stresses(&self) -> Result<Vec<Grain>> {
        Ok(self.particles.iter().map(CpuParticle::grain).collect())
    }

    fn set_border(&mut self, solid: HeldGround, edge: &[Grain]) -> Result<()> {
        self.edge = edge.iter().map(|g| self.grain_particle(g)).collect();
        self.held = (!solid.tops.is_empty()).then_some(solid);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::Hardening;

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
    fn opened_sand_at_rest_does_not_harden() {
        let mut cfg = GranularConfig::new([0.0; 3], [0.2; 3]);
        cfg.gravity = [0.0; 3];
        let hardening = Hardening::klar();
        let sand = GranularMaterial {
            hardening: Some(hardening),
            ..GranularMaterial::dry_sand()
        };
        let mut sim = CpuGranular::new(cfg, sand);
        sim.spawn_box([0.08; 3], [0.12; 3], [0.0; 3]);
        for p in &mut sim.particles {
            p.volume_correction = 0.01;
        }
        for _ in 0..1000 {
            sim.substep(2e-4, 0.0);
        }
        for p in &sim.particles {
            assert!((p.volume_correction - 0.01).abs() < 1e-4);
            let gained = hardening.friction_angle(p.plastic) - hardening.friction_angle(0.0);
            assert!(
                gained.abs() < 0.01,
                "standing still changed the friction angle by {gained} degrees"
            );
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
