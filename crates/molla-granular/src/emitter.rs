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
            jitter: 1.0,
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

/// Seed positions of one nozzle layer: a square lattice clipped to the disc,
/// jittered by `jitter` with a deterministic hash of `(layer, index)`,
/// and shifted by `offset`.
pub(crate) fn nozzle_layer(e: &Emitter, spacing: f32, layer: u64, offset: Vec3) -> Vec<Vec3> {
    let d = Vec3::from(e.direction).normalize_or(Vec3::NEG_Y);
    let a = d.any_orthonormal_vector();
    let b = d.cross(a);
    let n = (e.radius / spacing).floor() as i32;
    let shift = if layer.is_multiple_of(2) { 0.0 } else { 0.5 };
    let mut out = Vec::new();
    for i in -n - 1..=n {
        for j in -n - 1..=n {
            let u = (i as f32 + shift) * spacing;
            let v = (j as f32 + shift) * spacing;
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

/// Lattice points of spacing `spacing` filling the box `[min, max]`.
pub(crate) fn box_lattice(min: Vec3, max: Vec3, spacing: f32) -> Vec<Vec3> {
    let n = ((max - min) / spacing + 1e-3).floor();
    let (nx, ny, nz) = (n.x as u32, n.y as u32, n.z as u32);
    let mut out = Vec::with_capacity((nx * ny * nz) as usize);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let h = hash3(i, j, k);
                let jitter = Vec3::new(unit(h), unit(h >> 8), unit(h >> 16)) * (0.15 * spacing);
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

fn unit(h: u32) -> f32 {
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
        let a = nozzle_layer(&e, s, 4, Vec3::ZERO);
        let b = nozzle_layer(&e, s, 6, Vec3::ZERO);
        assert_eq!(a.len(), b.len());
        let shift = a
            .iter()
            .zip(&b)
            .map(|(p, q)| ((p.x - q.x).powi(2) + (p.z - q.z).powi(2)).sqrt())
            .sum::<f32>()
            / a.len() as f32;
        assert!(
            shift > 0.4 * s,
            "seeds repeat across layers: mean shift {shift}"
        );
    }

    #[test]
    fn box_lattice_counts() {
        let pts = box_lattice(Vec3::ZERO, Vec3::new(0.1, 0.05, 0.02), 0.005);
        assert_eq!(pts.len(), 20 * 10 * 4);
    }
}
