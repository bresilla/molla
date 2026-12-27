//! Full and packed state of one grain at rest.

use glam::{Mat3, Vec3};

use crate::material::GranularMaterial;
use crate::plasticity::{hencky_kirchhoff, kirchhoff_tensor, svd3};

/// Material point state that survives rest: everything but its motion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grain {
    pub position: Vec3,
    /// Kirchhoff stress, Pa.
    pub stress: Mat3,
    /// Volume gained by separation and not yet closed.
    pub volume_gain: f32,
    pub plastic: f32,
    pub material: u32,
    /// Code of its material's variation, zero for none.
    pub variation: u16,
    pub tag: u32,
    pub id: u32,
}

/// Symmetric stretch whose Hencky stress in `material` is `stress`.
pub fn stretch_of_stress(stress: Mat3, material: &GranularMaterial) -> Mat3 {
    let (mu, lambda) = material.lame();
    let reach = stress
        .to_cols_array()
        .iter()
        .fold(0.0f32, |m, v| m.max(v.abs()));
    if reach == 0.0 {
        return Mat3::IDENTITY;
    }
    let shift = 4.0 * reach;
    let s = svd3(stress + Mat3::from_diagonal(Vec3::splat(shift)));
    let t = s.sigma - Vec3::splat(shift);
    let mean = lambda / (3.0 * lambda + 2.0 * mu) * (t.x + t.y + t.z);
    let strain = (t - Vec3::splat(mean)) / (2.0 * mu);
    let grow = Vec3::new(strain.x.exp_m1(), strain.y.exp_m1(), strain.z.exp_m1());
    Mat3::IDENTITY + s.u * Mat3::from_diagonal(grow) * s.u.transpose()
}

/// Hencky stress of a stretch or deformation gradient `f` in `material`.
pub fn stress_of_stretch(f: Mat3, material: &GranularMaterial) -> Mat3 {
    let (mu, lambda) = material.lame();
    let s = svd3(f);
    let strain = Vec3::new(s.sigma.x.ln(), s.sigma.y.ln(), s.sigma.z.ln());
    kirchhoff_tensor(s.u, hencky_kirchhoff(strain, mu, lambda))
}

/// Box and stress range that the packed grains of one tile refer to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeptScale {
    pub min: Vec3,
    pub size: Vec3,
    pub stress: f32,
}

/// Grain packed into 30 bytes relative to a [`KeptScale`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeptGrain {
    position: [u16; 3],
    stress: [i16; 6],
    volume_gain: u16,
    plastic: u16,
    /// Entry of the tile's list of material and tag pairs.
    pub kind: u16,
    variation: u16,
    id: [u16; 2],
}

const STEPS: f32 = 65535.0;
const HALF_STEPS: f32 = 32767.0;
/// Volume gain and plastic strain are packed as `v / (1 + v)`.
fn pack_strain(v: f32) -> u16 {
    let v = v.max(0.0);
    (v / (1.0 + v) * STEPS).round() as u16
}

fn unpack_strain(q: u16) -> f32 {
    let r = f32::from(q) / STEPS;
    r / (1.0 - r).max(1.0 / STEPS)
}

impl KeptScale {
    /// Smallest box and stress range holding `grains`.
    pub fn of(grains: &[Grain]) -> Self {
        let mut min = Vec3::INFINITY;
        let mut max = Vec3::NEG_INFINITY;
        let mut stress = 0.0f32;
        for g in grains {
            min = min.min(g.position);
            max = max.max(g.position);
            for v in g.stress.to_cols_array() {
                stress = stress.max(v.abs());
            }
        }
        if grains.is_empty() {
            (min, max) = (Vec3::ZERO, Vec3::ZERO);
        }
        Self {
            min,
            size: (max - min).max(Vec3::splat(f32::MIN_POSITIVE)),
            stress: stress.max(f32::MIN_POSITIVE),
        }
    }

    pub fn pack(&self, g: &Grain, kind: u16) -> KeptGrain {
        let p = ((g.position - self.min) / self.size).clamp(Vec3::ZERO, Vec3::ONE) * STEPS;
        let t = g.stress;
        let s = [
            t.x_axis.x, t.y_axis.y, t.z_axis.z, t.x_axis.y, t.x_axis.z, t.y_axis.z,
        ];
        KeptGrain {
            position: [p.x, p.y, p.z].map(|v| v.round() as u16),
            stress: s.map(|v| (v / self.stress * HALF_STEPS).round() as i16),
            volume_gain: pack_strain(g.volume_gain),
            plastic: pack_strain(g.plastic),
            kind,
            variation: g.variation,
            id: [g.id as u16, (g.id >> 16) as u16],
        }
    }

    pub fn unpack(&self, k: &KeptGrain, material: u32, tag: u32) -> Grain {
        let q = k.position.map(|v| f32::from(v) / STEPS);
        let s = k.stress.map(|v| f32::from(v) / HALF_STEPS * self.stress);
        Grain {
            position: self.min + Vec3::from(q) * self.size,
            stress: Mat3::from_cols(
                Vec3::new(s[0], s[3], s[4]),
                Vec3::new(s[3], s[1], s[5]),
                Vec3::new(s[4], s[5], s[2]),
            ),
            volume_gain: unpack_strain(k.volume_gain),
            plastic: unpack_strain(k.plastic),
            variation: k.variation,
            material,
            tag,
            id: u32::from(k.id[0]) | u32::from(k.id[1]) << 16,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grain(k: u32) -> Grain {
        let a = k as f32 * 0.37;
        Grain {
            position: Vec3::new(0.24 * a.sin().abs(), 0.5 * a.cos().abs(), 0.01 * k as f32),
            stress: Mat3::from_cols(
                Vec3::new(-900.0 - k as f32, 120.0, -35.0),
                Vec3::new(120.0, -2500.0, 60.0),
                Vec3::new(-35.0, 60.0, -1100.0),
            ),
            volume_gain: 0.003 * k as f32,
            plastic: 0.2 * k as f32,
            material: 1,
            variation: 40_000 + k as u16,
            tag: 7,
            id: k << 14,
        }
    }

    #[test]
    fn stretch_and_stress_invert_each_other() {
        for youngs in [3.5e5, 1.5e7] {
            let m = GranularMaterial {
                youngs,
                ..GranularMaterial::dry_sand()
            };
            for k in 0..20 {
                let want = grain(k).stress;
                let got = stress_of_stretch(stretch_of_stress(want, &m), &m);
                let off = (got - want).to_cols_array();
                let worst = off.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                assert!(worst < 2e-6 * youngs, "{youngs}: {worst} Pa");
            }
        }
    }

    #[test]
    fn packed_grain_is_30_bytes_and_keeps_its_state() {
        assert_eq!(std::mem::size_of::<KeptGrain>(), 30);
        let grains: Vec<Grain> = (0..24).map(grain).collect();
        let scale = KeptScale::of(&grains);
        for g in &grains {
            let b = scale.unpack(&scale.pack(g, 0), g.material, g.tag);
            assert!((b.position - g.position).abs().max_element() < 5e-6);
            let off = (b.stress - g.stress).to_cols_array();
            assert!(off.iter().all(|v| v.abs() < 1e-4 * scale.stress));
            assert!((b.volume_gain - g.volume_gain).abs() < 2e-5);
            assert!((b.plastic - g.plastic).abs() < 1e-3 * (1.0 + g.plastic));
            assert_eq!((b.material, b.tag, b.id), (g.material, g.tag, g.id));
            assert_eq!(b.variation, g.variation);
        }
    }

    #[test]
    fn packing_again_changes_nothing() {
        let grains: Vec<Grain> = (0..24).map(grain).collect();
        let scale = KeptScale::of(&grains);
        for g in &grains {
            let once = scale.pack(g, 0);
            let mut k = once;
            for _ in 0..20 {
                k = scale.pack(&scale.unpack(&k, 1, 7), 0);
            }
            assert_eq!(k, once);
        }
    }
}
