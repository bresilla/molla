//! Living ground on the card: grains join and leave a running world.

use bytemuck::Zeroable;
use glam::{Mat3, Vec3};
use molla_core::{Error, Result};
use rayon::prelude::*;

use super::{CODES, GranularWorld, MAX_COLLIDERS, SORT_BUCKET, WG, dispatch_groups, storage};
use crate::ground::{
    Activity, BLOCK, Grain, GrainHost, HeldGround, Look, Owners, TileKey, stretch_of_stress,
};
use crate::material::GranularMaterial;

const HEAD: usize = 11;
/// Words of a tile ahead of those of its blocks.
const TILE_HEAD: usize = 18;
const TOTALS: usize = 3;
/// Pressure of one count, Pa; the same in the shader.
const PRESS_UNIT: f32 = 4.0;
const AWAKE: u32 = 1;
const LEAVING: u32 = 2;
/// Height that stands for no solid ground.
const NOTHING: f32 = -1.0e30;

/// Ground at rest around the grains as the shaders see it.
pub(super) struct CardGround {
    pub solid: HeldGround,
    pub words: wgpu::Buffer,
    pub tiles: wgpu::Buffer,
    /// Frozen edge grains among the particles.
    pub frozen: u32,
    /// Way of a grain from its place in cells, and the time since the last look
    /// over the cell size, s/m, and in 63rds of a swing.
    pub look: ([f32; 3], u32),
    /// Grains beyond the solid ground at the last look.
    pub strays: usize,
    /// Counters of a tile on the card.
    pub tile_words: usize,
}

impl CardGround {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            solid: HeldGround::new([0.0; 2], 1.0, [0, 0]),
            words: storage(device, "granular ground", (HEAD * 4) as u64),
            tiles: storage(device, "granular tiles", (TOTALS * 4) as u64),
            frozen: 0,
            look: ([1.0, 0.0, f32::INFINITY], 63),
            strays: 0,
            tile_words: TILE_HEAD + 4,
        }
    }
}

fn columns(m: Mat3) -> [f32; 12] {
    let [a, b, c] = m.to_cols_array_2d();
    [
        a[0], a[1], a[2], 0.0, b[0], b[1], b[2], 0.0, c[0], c[1], c[2], 0.0,
    ]
}

impl GranularWorld {
    /// Starts to add up the upward impulse on colliders and bodies.
    pub(crate) fn watch_pushes(&mut self) {
        self.pushes = Some((Vec::new(), 0.0));
    }

    /// Adds the impulse of the last step to the sum.
    pub(crate) fn add_pushes(&mut self) -> Result<()> {
        let n = self.colliders.len() + self.bodies.len();
        if self.pushes.is_none() || n == 0 {
            return Ok(());
        }
        let raw = self.read_range(&self.wrench, 0, 32 * n as u64)?;
        let raw: &[[f32; 8]] = bytemuck::cast_slice(&raw);
        let Some((sum, time)) = &mut self.pushes else {
            return Ok(());
        };
        if sum.len() != n {
            *sum = vec![0.0; n];
            *time = 0.0;
        }
        for (s, w) in sum.iter_mut().zip(raw) {
            *s += w[1];
        }
        *time += self.wrench_time;
        Ok(())
    }

    /// Upward force on every collider, then every body, averaged over all steps
    /// since the last call, and the length of that time; `None` without a step.
    pub(crate) fn take_pushes(&mut self) -> Option<(Vec<f32>, f32)> {
        let (sum, time) = self.pushes.as_mut()?;
        if *time <= 0.0 {
            return None;
        }
        let mean = sum.iter().map(|s| s / *time).collect();
        let over = *time;
        sum.fill(0.0);
        *time = 0.0;
        Some((mean, over))
    }

    /// Impulse the medium gave the ground at rest over the last step, divided
    /// by its length: the force on it, N.
    pub fn resting_ground_force(&self) -> Result<[f32; 3]> {
        let first = (MAX_COLLIDERS * 32) as u64;
        let raw = self.read_range(&self.wrench, first, 16)?;
        let raw: &[f32] = bytemuck::cast_slice(&raw);
        let inv = if self.wrench_time > 0.0 {
            1.0 / self.wrench_time
        } else {
            0.0
        };
        Ok([raw[0] * inv, raw[1] * inv, raw[2] * inv])
    }

    /// Appends `grains` with their stress; frozen ones carry a negative
    /// plastic strain.
    pub(super) fn append_grains(&mut self, grains: &[Grain], frozen: bool) -> Result<()> {
        let n = grains.len();
        let room = (self.config.max_particles - self.count) as usize;
        if n > room {
            return Err(Error::Build(format!(
                "{n} grains wake but the granular world has room for {room} of {}",
                self.config.max_particles
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let lo = Vec3::from(self.config.domain_min);
        let hi = Vec3::from(self.config.domain_max);
        let mut x = Vec::with_capacity(n);
        let mut v = Vec::with_capacity(n);
        let mut s = Vec::with_capacity(n);
        let mut ids = Vec::with_capacity(n);
        for g in grains {
            let p = g.position;
            if p.cmplt(lo).any() || p.cmpgt(hi).any() {
                return Err(Error::Build(format!(
                    "grain at {p} lies outside the granular domain"
                )));
            }
            if g.material as usize >= self.materials.len() {
                return Err(Error::Build(format!(
                    "grain of unknown material {}",
                    g.material
                )));
            }
            let t = g.stress;
            let plastic = if frozen { -1.0 - g.plastic } else { g.plastic };
            x.push([p.x, p.y, p.z, g.tag as f32]);
            v.push([0.0, 0.0, 0.0, g.volume_gain]);
            s.push([
                t.x_axis.x,
                t.y_axis.y,
                t.z_axis.z,
                plastic,
                t.x_axis.y,
                t.x_axis.z,
                t.y_axis.z,
                (g.material + CODES * u32::from(g.variation)) as f32,
            ]);
            ids.push(g.id);
        }
        let materials = &self.materials;
        let f: Vec<[f32; 12]> = grains
            .par_iter()
            .map(|g| columns(stretch_of_stress(g.stress, &materials[g.material as usize])))
            .collect();
        let c = vec![<[f32; 12]>::zeroed(); n];
        let set = &self.grains;
        let at = u64::from(self.count);
        let q = &self.queue;
        molla_core::gpu_write_buffer!(q, &set.x, at * 16, bytemuck::cast_slice(&x));
        molla_core::gpu_write_buffer!(q, &set.v, at * 16, bytemuck::cast_slice(&v));
        molla_core::gpu_write_buffer!(q, set.c(), at * 48, bytemuck::cast_slice(&c));
        molla_core::gpu_write_buffer!(q, set.f(), at * 48, bytemuck::cast_slice(&f));
        molla_core::gpu_write_buffer!(q, &set.s, at * 32, bytemuck::cast_slice(&s));
        molla_core::gpu_write_buffer!(q, &set.id, at * 4, bytemuck::cast_slice(&ids));
        self.count += n as u32;
        self.blocks_stale = true;
        Ok(())
    }

    /// First tile and tiles along x and z of the ground around the grains.
    fn tile_window(&self, side: f64) -> ([i32; 2], [usize; 2], usize) {
        let solid = &self.ground.solid;
        let cells = (side / f64::from(solid.cell)).round() as usize;
        let first = solid.origin.map(|v| (f64::from(v) / side).round() as i32);
        (first, solid.size.map(|n| n / cells), cells)
    }

    /// Sends the solid columns and the tile marks to the card and clears the
    /// tile counters.
    fn write_ground(&mut self, owners: Option<&Owners>, leaving: &[TileKey]) {
        let solid = &self.ground.solid;
        let grid = self.config.grid_origin();
        let node = |a: usize, v: f32| ((v - grid[a]) / self.config.cell_size).round() as i32;
        let mut words = vec![0u32; HEAD];
        words[0] = node(0, solid.origin[0]) as u32;
        words[1] = node(2, solid.origin[1]) as u32;
        words[2] = solid.size[0] as u32;
        words[3] = solid.size[1] as u32;
        words[4] = 1;
        words[7] = self.ground.look.0[0].to_bits();
        words[8] = self.ground.look.0[1].to_bits();
        words[9] = self.ground.look.1;
        words[10] = self.ground.look.0[2].to_bits();
        words.extend(solid.tops.iter().map(|t| t.max(NOTHING).to_bits()));
        let (mut tiles, mut columns) = (0, 0);
        if let Some(o) = owners.filter(|_| !solid.tops.is_empty()) {
            let (first, size, cells) = self.tile_window(o.side);
            words[4] = cells as u32;
            self.ground.tile_words = TILE_HEAD + 4 * cells.div_ceil(BLOCK).pow(2);
            words[5] = size[0] as u32;
            words[6] = size[1] as u32;
            tiles = size[0] * size[1];
            columns = tiles * cells * cells;
            let mut marks = vec![0u32; tiles];
            let marked = o.awake.iter().map(|k| (k, AWAKE));
            for (k, mark) in marked.chain(leaving.iter().map(|k| (k, LEAVING))) {
                let (i, j) = (k.x - first[0], k.z - first[1]);
                if i >= 0 && j >= 0 && (i as usize) < size[0] && (j as usize) < size[1] {
                    marks[j as usize * size[0] + i as usize] = mark;
                }
            }
            words.extend(marks);
        }
        let counters = tiles * self.ground.tile_words + TOTALS + columns;
        let grown = |b: &wgpu::Buffer, n: usize| {
            ((n * 4) as u64 > b.size()).then(|| (n * 4).next_power_of_two() as u64)
        };
        let mut rebind = false;
        if let Some(size) = grown(&self.ground.words, words.len()) {
            self.ground.words = storage(&self.device, "granular ground", size);
            rebind = true;
        }
        if let Some(size) = grown(&self.ground.tiles, counters) {
            self.ground.tiles = storage(&self.device, "granular tiles", size);
            rebind = true;
        }
        if rebind {
            self.rebind_params();
        }
        let q = &self.queue;
        molla_core::gpu_write_buffer!(q, &self.ground.words, 0, bytemuck::cast_slice(&words));
        let zeros = vec![0u32; counters];
        molla_core::gpu_write_buffer!(q, &self.ground.tiles, 0, bytemuck::cast_slice(&zeros));
    }

    fn write_still_params(&self) -> u32 {
        let sort_len = self.count.div_ceil(SORT_BUCKET).max(1) * SORT_BUCKET;
        let sort_len = sort_len.min(self.config.max_particles);
        let p = self.params_at(self.config.max_substep, 0.0, sort_len);
        molla_core::gpu_write_buffer!(self.queue, &self.params, 0, bytemuck::bytes_of(&p));
        sort_len
    }

    fn ground_encoder(&self) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("granular ground"),
            })
    }

    /// Moves the grains of the marked tiles and all frozen grains behind the
    /// others and drops them from the count; returns the range of the former.
    fn split_leaving(&mut self, tiles: usize) -> Result<std::ops::Range<u32>> {
        if self.count == 0 {
            return Ok(0..0);
        }
        let sort_len = self.write_still_params();
        let mut encoder = self.ground_encoder();
        let keys = self.pipelines.leaving.clone();
        self.encode_sort_by(&mut encoder, 0, sort_len, None, &keys)?;
        self.queue.submit(Some(encoder.finish()));
        let at = (tiles * self.ground.tile_words * 4) as u64;
        let raw = self.read_range(&self.ground.tiles, at, 12)?;
        let [_, leaving, frozen]: [u32; 3] = bytemuck::pod_read_unaligned(&raw);
        let stay = self.count - leaving - frozen;
        self.count = stay;
        self.ground.frozen = 0;
        self.blocks_stale = true;
        Ok(stay..stay + leaving)
    }

    /// Grains `range` of the current particles, without their motion.
    fn read_grains(&self, range: std::ops::Range<u32>) -> Result<Vec<Grain>> {
        let (at, n) = (u64::from(range.start), u64::from(range.end - range.start));
        if n == 0 {
            return Ok(Vec::new());
        }
        let set = &self.grains;
        let all = self.read_ranges(&[
            (&set.x, at * 16, n * 16),
            (&set.v, at * 16, n * 16),
            (&set.s, at * 32, n * 32),
            (&set.id, at * 4, n * 4),
        ])?;
        let [x, v, s, id] = [0, 1, 2, 3].map(|i| &all[i]);
        let x: &[[f32; 4]] = bytemuck::cast_slice(x);
        let v: &[[f32; 4]] = bytemuck::cast_slice(v);
        let s: &[[f32; 8]] = bytemuck::cast_slice(s);
        let id: &[u32] = bytemuck::cast_slice(id);
        Ok((0..n as usize)
            .map(|i| {
                let t = s[i];
                Grain {
                    position: Vec3::new(x[i][0], x[i][1], x[i][2]),
                    stress: Mat3::from_cols(
                        Vec3::new(t[0], t[4], t[5]),
                        Vec3::new(t[4], t[1], t[6]),
                        Vec3::new(t[5], t[6], t[2]),
                    ),
                    volume_gain: v[i][3],
                    plastic: t[3],
                    material: t[7] as u32 % CODES,
                    variation: (t[7] as u32 / CODES) as u16,
                    tag: x[i][3] as u32,
                    id: id[i],
                }
            })
            .collect())
    }

    /// Grains that move, with their stress, in order of their ids.
    pub fn read_grain_states(&self) -> Result<Vec<Grain>> {
        let mut all = self.read_grains(0..self.count)?;
        all.retain(|g| g.plastic >= 0.0 || g.plastic.is_nan());
        all.sort_unstable_by_key(|g| g.id);
        Ok(all)
    }
}

/// The `grains` of tiles that lie one after the other, `counts` in each, tile by tile
/// and in the order of their numbers. No tile holds room for more than its own grains.
fn grains_by_tile(grains: &[Grain], counts: impl Iterator<Item = usize>) -> Vec<Vec<Grain>> {
    let mut left = grains;
    counts
        .map(|n| {
            let (now, later) = left.split_at(n.min(left.len()));
            left = later;
            let mut tile = now.to_vec();
            tile.sort_unstable_by_key(|g| g.id);
            tile
        })
        .collect()
}

impl GrainHost for GranularWorld {
    fn capacity(&self) -> usize {
        self.config.max_particles as usize
    }

    fn extent(&self) -> [[f32; 2]; 2] {
        [self.config.domain_min, self.config.domain_max].map(|p| [p[0], p[2]])
    }

    fn strays(&self) -> usize {
        self.ground.strays
    }

    fn materials(&self) -> &[GranularMaterial] {
        &self.materials
    }

    fn add(&mut self, grains: &[Grain]) -> Result<()> {
        self.append_grains(grains, false)?;
        let last = grains.iter().map(|g| g.id.wrapping_add(1)).max();
        self.next_id = self.next_id.max(last.unwrap_or(0));
        Ok(())
    }

    fn activity(&mut self, owners: &Owners, look: Look) -> Result<Vec<(TileKey, Activity)>> {
        if self.count == 0 || self.ground.solid.tops.is_empty() {
            return Ok(Vec::new());
        }
        let share = (63.0 * look.dt / look.swing.max(f32::MIN_POSITIVE)).round();
        self.ground.look = (
            [look.limit, look.dt / self.config.cell_size, look.fast],
            share.clamp(1.0, 63.0) as u32 | (u32::from(look.renew) << 6),
        );
        self.write_ground(Some(owners), &[]);
        self.write_still_params();
        let mut encoder = self.ground_encoder();
        {
            let mut pass = super::begin_pass(&mut encoder, "granular activity", None);
            self.bind(&mut pass, 0);
            pass.set_pipeline(&self.pipelines.tops);
            dispatch_groups(&mut pass, self.count.div_ceil(WG));
            pass.set_pipeline(&self.pipelines.activity);
            dispatch_groups(&mut pass, self.count.div_ceil(WG));
        }
        self.queue.submit(Some(encoder.finish()));
        let (first, size, _) = self.tile_window(owners.side);
        let tiles = size[0] * size[1];
        let bytes = ((tiles * self.ground.tile_words + TOTALS) * 4) as u64;
        let raw = self.read_range(&self.ground.tiles, 0, bytes)?;
        let raw: &[u32] = bytemuck::cast_slice(&raw);
        self.ground.strays = raw[tiles * self.ground.tile_words] as usize;
        let sides = |w: &[u32]| std::array::from_fn(|i| w[2 + i] != 0);
        let way = |w: &[u32]| {
            let of = |n: u32, first: usize| {
                let sum = [0, 1, 2].map(|i| w[first + i] as i32 as f32 / 65536.0);
                Vec3::from(sum) / n.max(1) as f32
            };
            let whole = of(w[0].saturating_sub(w[1]), 6);
            let blocks = (TILE_HEAD..w.len()).step_by(4).map(|b| of(w[b], b + 1));
            std::iter::once(whole).chain(blocks).collect()
        };
        Ok(raw[..tiles * self.ground.tile_words]
            .chunks_exact(self.ground.tile_words)
            .enumerate()
            .filter(|(_, w)| w[0] > 0)
            .map(|(t, w)| {
                let key = TileKey {
                    z: first[1] + (t / size[0]) as i32,
                    x: first[0] + (t % size[0]) as i32,
                };
                let activity = Activity {
                    grains: w[0],
                    left: w[1],
                    sides: sides(w),
                    fast: w[17],
                    press: std::array::from_fn(|i| {
                        [0, 1].map(|n| w[9 + 2 * i + n] as i32 as f32 * PRESS_UNIT)
                    }),
                    way: way(w),
                };
                (key, activity)
            })
            .collect())
    }

    fn moving(&self) -> usize {
        (self.count - self.ground.frozen) as usize
    }

    fn take(&mut self, owners: &Owners, tiles: &[TileKey]) -> Result<Vec<Vec<Grain>>> {
        self.write_ground(Some(owners), tiles);
        let (first, size, _) = self.tile_window(owners.side);
        let window = size[0] * size[1];
        let range = self.split_leaving(window)?;
        let bytes = (window * self.ground.tile_words * 4) as u64;
        let raw = self.read_range(&self.ground.tiles, 0, bytes)?;
        let counts: &[u32] = bytemuck::cast_slice(&raw);
        let grains = self.read_grains(range)?;
        let count = |k: &TileKey| {
            let (i, j) = (k.x - first[0], k.z - first[1]);
            let inside = i >= 0 && j >= 0 && (i as usize) < size[0] && (j as usize) < size[1];
            if inside {
                counts[self.ground.tile_words * (j as usize * size[0] + i as usize)] as usize
            } else {
                0
            }
        };
        Ok(grains_by_tile(&grains, tiles.iter().map(count)))
    }

    fn stresses(&self) -> Result<Vec<Grain>> {
        self.read_grain_states()
    }

    fn set_border(&mut self, solid: HeldGround, edge: &[Grain]) -> Result<()> {
        if self.ground.frozen > 0 {
            self.write_ground(None, &[]);
            self.split_leaving(0)?;
        }
        self.ground.solid = solid;
        self.write_ground(None, &[]);
        self.append_grains(edge, true)?;
        self.ground.frozen = edge.len() as u32;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat3;

    /// Hundreds of tiles rest at once when a machine stops.
    #[test]
    fn tiles_that_rest_together_take_room_for_their_grains_only() {
        let counts: Vec<usize> = (0..400)
            .map(|t| if t % 7 == 0 { 0 } else { 50 + t })
            .collect();
        let all: usize = counts.iter().sum();
        let grain = |i: usize| Grain {
            variation: 0,
            position: Vec3::new(i as f32, 0.5, -0.25),
            stress: Mat3::from_diagonal(Vec3::splat(-(i as f32))),
            volume_gain: 1e-3 * i as f32,
            plastic: 0.5,
            material: (i % 3) as u32,
            tag: 1,
            // out of order within every tile
            id: (i as u32) ^ 5,
        };
        let grains: Vec<Grain> = (0..all).map(grain).collect();
        let tiles = grains_by_tile(&grains, counts.iter().copied());
        let room: usize = tiles.iter().map(Vec::capacity).sum();
        assert!(
            room <= all + all / 10,
            "room for {room} grains, {all} there"
        );
        let mut from = 0;
        for (tile, n) in tiles.iter().zip(&counts) {
            let mut same = grains[from..from + n].to_vec();
            same.sort_by_key(|g| g.id);
            assert_eq!(*tile, same);
            from += n;
        }
        assert_eq!((tiles.len(), from), (counts.len(), all));
    }
}
