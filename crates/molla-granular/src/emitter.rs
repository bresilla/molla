//! Particle sources: lattice fills and pouring nozzles.

use glam::Vec3;

use crate::MaterialId;

/// A circular nozzle that releases a continuous stream of grains.
///
/// Particles leave in disc-shaped layers spaced one particle spacing apart, so
/// the volume flow is `pi * radius^2 * speed`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Emitter {
    pub position: [f32; 3],
    /// Stream direction; normalised internally.
    pub direction: [f32; 3],
    pub radius: f32,
    /// Exit speed, m/s.
    pub speed: f32,
    pub material: MaterialId,
    /// User tag stored with every particle (24 bits).
    pub tag: u32,
    pub enabled: bool,
    /// Seed jitter per axis as a fraction of the particle spacing: 0 keeps the
    /// lattice, 1 places each seed anywhere in its lattice cell.
    pub jitter: f32,
}

impl Emitter {
    pub fn new(position: [f32; 3], direction: [f32; 3], radius: f32, speed: f32) -> Self {
        Self {
            position,
            direction,
            radius,
            speed,
            material: MaterialId(0),
            tag: 0,
            enabled: true,
            jitter: 0.15,
        }
    }

    /// Volume flow rate, m^3/s.
    pub fn volume_rate(&self) -> f32 {
        std::f32::consts::PI * self.radius * self.radius * self.speed
    }
}

/// Emission progress of one nozzle.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EmitterState {
    pub travelled: f64,
    pub layers: u64,
}

/// Seed positions of one nozzle layer: a square lattice moved by a hashed
/// in-plane shift of up to one cell per layer, clipped to the disc, jittered by
/// `jitter` with a deterministic hash of `(layer, index)`, and shifted by `offset`.
pub(crate) fn nozzle_layer(e: &Emitter, spacing: f32, layer: u64, offset: Vec3) -> Vec<Vec3> {
    let d = Vec3::from(e.direction).normalize_or(Vec3::NEG_Y);
    let a = d.any_orthonormal_vector();
    let b = d.cross(a);
    let n = (e.radius / spacing).floor() as i32;
    let s = hash3(layer as u32, 0x9e37_79b9, (layer >> 32) as u32);
    let (su, sv) = (unit(s) + 0.5, unit(s >> 8) + 0.5);
    let mut out = Vec::new();
    for i in -n - 1..=n {
        for j in -n - 1..=n {
            let u = (i as f32 + su) * spacing;
            let v = (j as f32 + sv) * spacing;
            if u * u + v * v > e.radius * e.radius {
                continue;
            }
            let h = hash3(layer as u32, i as u32, j as u32);
            let jitter = Vec3::new(unit(h), unit(h >> 8), unit(h >> 16)) * (e.jitter * spacing);
            out.push(Vec3::from(e.position) + a * u + b * v + offset + jitter);
        }
    }
    out
}

/// Points filling the box `[min, max]`, one placed anywhere in each lattice cell
/// of size `spacing`; the placement hashes the cell index in world lattice units.
pub(crate) fn box_lattice(min: Vec3, max: Vec3, spacing: f32) -> Vec<Vec3> {
    let n = ((max - min) / spacing + 1e-3).floor();
    let (nx, ny, nz) = (n.x as u32, n.y as u32, n.z as u32);
    let o = (min / spacing).round();
    let (ox, oy, oz) = (o.x as i32 as u32, o.y as i32 as u32, o.z as i32 as u32);
    let mut out = Vec::with_capacity((nx * ny * nz) as usize);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let h = hash3(i.wrapping_add(ox), j.wrapping_add(oy), k.wrapping_add(oz));
                let jitter = Vec3::new(unit(h), unit(h >> 8), unit(h >> 16)) * spacing;
                out.push(min + (Vec3::new(i as f32, j as f32, k as f32) + 0.5) * spacing + jitter);
            }
        }
    }
    out
}

pub(crate) fn hash3(a: u32, b: u32, c: u32) -> u32 {
    let mut h =
        a.wrapping_mul(0x8da6_b343) ^ b.wrapping_mul(0xd816_3841) ^ c.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

pub(crate) fn unit(h: u32) -> f32 {
    (h & 0xff) as f32 / 255.0 - 0.5
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_fills_disc_at_lattice_density() {
        let e = Emitter::new([0.0, 1.0, 0.0], [0.0, -1.0, 0.0], 0.05, 1.0);
        let s = 0.005;
        let pts = nozzle_layer(&e, s, 0, Vec3::ZERO);
        let area = std::f32::consts::PI * 0.05 * 0.05;
        let expected = area / (s * s);
        assert!(
            ((pts.len() as f32) - expected).abs() / expected < 0.08,
            "{}",
            pts.len()
        );
        for p in &pts {
            assert!((p.y - 1.0).abs() <= (0.5 * e.jitter + 0.001) * s, "{}", p.y);
            assert!((p.x * p.x + p.z * p.z).sqrt() < 0.05 + 0.71 * e.jitter * s);
        }
    }

    #[test]
    fn successive_layers_do_not_stack_into_rows() {
        let e = Emitter::new([0.0, 1.0, 0.0], [0.0, -1.0, 0.0], 0.05, 1.0);
        let s = 0.005;
        let layers: Vec<Vec<Vec3>> = (0..16)
            .map(|k| nozzle_layer(&e, s, k, Vec3::ZERO))
            .collect();
        let mut gap = 0.0;
        for pair in layers.windows(2) {
            let near = |p: &Vec3| {
                pair[0]
                    .iter()
                    .map(|q| ((p.x - q.x).powi(2) + (p.z - q.z).powi(2)).sqrt())
                    .fold(f32::MAX, f32::min)
            };
            gap += pair[1].iter().map(near).sum::<f32>() / pair[1].len() as f32 / 15.0;
        }
        assert!(
            gap > 0.25 * s,
            "seeds repeat across layers: mean in-plane gap {gap}"
        );
    }

    #[test]
    fn layer_seeds_keep_apart() {
        let e = Emitter::new([0.0, 1.0, 0.0], [0.0, -1.0, 0.0], 0.05, 1.0);
        let s = 0.005;
        for k in 0..8 {
            let pts = nozzle_layer(&e, s, k, Vec3::ZERO);
            let closest = pts
                .iter()
                .enumerate()
                .flat_map(|(i, p)| pts[i + 1..].iter().map(move |q| (*p - *q).length()))
                .fold(f32::MAX, f32::min);
            assert!(closest > 0.6 * s, "layer {k}: seeds {closest} apart");
        }
    }

    #[test]
    fn box_lattice_counts() {
        let pts = box_lattice(Vec3::ZERO, Vec3::new(0.1, 0.05, 0.02), 0.005);
        assert_eq!(pts.len(), 20 * 10 * 4);
    }

    #[test]
    fn box_seeds_fill_their_cells_and_differ_between_boxes() {
        let s = 0.005;
        let a = box_lattice(Vec3::ZERO, Vec3::new(0.1, 0.05, 0.02), s);
        let b = box_lattice(Vec3::new(0.0, 0.05, 0.0), Vec3::new(0.1, 0.1, 0.02), s);
        let mut widest = 0.0f32;
        for (n, p) in a.iter().enumerate() {
            let cell = Vec3::new((n % 20) as f32, ((n / 20) % 10) as f32, (n / 200) as f32);
            let off = *p / s - cell - Vec3::splat(0.5);
            assert!(off.abs().max_element() <= 0.5 + 1e-4, "{off}");
            widest = widest.max(off.abs().max_element());
        }
        assert!(
            widest > 0.45,
            "seeds stay near the lattice: widest offset {widest}"
        );
        let same = a
            .iter()
            .zip(&b)
            .filter(|(p, q)| ((**q - **p) - Vec3::new(0.0, 0.05, 0.0)).length() < 1e-5)
            .count();
        assert!(
            same < a.len() / 10,
            "{same} of {} seeds repeat between stacked boxes",
            a.len()
        );
    }
}
