//! Ground that nothing has touched: a supplied surface over even layers.

use glam::Vec3;
use molla_core::{Error, Result};

use super::given::{Bedding, GivenColumn, fill_column};
use super::grain::Grain;
use super::store::TileKey;
use crate::MaterialId;
use crate::material::GranularMaterial;

/// Height of the ground before anything touched it.
#[derive(Clone, Debug, PartialEq)]
pub enum GivenSurface {
    Flat(f64),
    /// Heights on a regular grid, row-major `[z][x]`, joined bilinearly and
    /// held constant outside it.
    Heights {
        origin: [f64; 2],
        spacing: f64,
        size: [usize; 2],
        heights: Vec<f32>,
    },
}

impl GivenSurface {
    pub fn height(&self, x: f64, z: f64) -> f64 {
        match self {
            Self::Flat(h) => *h,
            Self::Heights {
                origin,
                spacing,
                size,
                heights,
            } => {
                let axis = |v: f64, o: f64, n: usize| {
                    let u = ((v - o) / spacing).clamp(0.0, (n - 1) as f64);
                    let i = (u.floor() as usize).min(n.saturating_sub(2));
                    (i, (i + 1).min(n - 1), u - i as f64)
                };
                let (i, i1, a) = axis(x, origin[0], size[0]);
                let (k, k1, b) = axis(z, origin[1], size[1]);
                let at = |i: usize, k: usize| f64::from(heights[k * size[0] + i]);
                let low = at(i, k) * (1.0 - a) + at(i1, k) * a;
                let high = at(i, k1) * (1.0 - a) + at(i1, k1) * a;
                low * (1.0 - b) + high * b
            }
        }
    }

    fn validate(&self) -> Result<()> {
        let ok = match self {
            Self::Flat(h) => h.is_finite(),
            Self::Heights {
                origin,
                spacing,
                size,
                heights,
            } => {
                origin.iter().all(|v| v.is_finite())
                    && spacing.is_finite()
                    && *spacing > 0.0
                    && size[0] > 0
                    && size[1] > 0
                    && heights.len() == size[0] * size[1]
                    && heights.iter().all(|v| v.is_finite())
            }
        };
        if ok {
            Ok(())
        } else {
            Err(Error::Build("invalid surface of given ground".into()))
        }
    }
}

/// One layer of given ground, counted from the surface down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundLayer {
    pub thickness: f32,
    pub material: MaterialId,
    pub tag: u32,
}

/// Untouched ground cut into tiles of whole grain columns.
#[derive(Clone, Debug, PartialEq)]
pub struct GivenGround {
    pub surface: GivenSurface,
    /// Layers from the surface down; the last one reaches to the bottom.
    pub layers: Vec<GroundLayer>,
    /// Grain spacing, m.
    pub spacing: f32,
    /// Grain columns along one side of a tile.
    pub columns: u32,
    /// Grains in a column: the depth of ground that can turn into grains.
    pub grains: u32,
    pub seed: u32,
}

impl GivenGround {
    pub fn validate(&self, materials: usize) -> Result<()> {
        self.surface.validate()?;
        let layers = self.layers.iter().all(|l| {
            l.thickness > 0.0 && (l.material.0 as usize) < materials && l.tag <= crate::MAX_TAG
        });
        if layers
            && !self.layers.is_empty()
            && self.spacing > 0.0
            && self.columns > 0
            && self.grains > 0
        {
            Ok(())
        } else {
            Err(Error::Build(
                "invalid layers or size of given ground".into(),
            ))
        }
    }

    /// Length of a tile's side, m.
    pub fn side(&self) -> f64 {
        f64::from(self.spacing) * f64::from(self.columns)
    }

    pub fn tile_of(&self, x: f64, z: f64) -> TileKey {
        TileKey {
            z: (z / self.side()).floor() as i32,
            x: (x / self.side()).floor() as i32,
        }
    }

    pub fn grains_per_tile(&self) -> usize {
        self.columns as usize * self.columns as usize * self.grains as usize
    }

    /// Height below which the column of grains over `(x, z)` ends.
    pub fn bottom(&self, x: f64, z: f64) -> f64 {
        self.surface.height(x, z) - f64::from(self.spacing) * f64::from(self.grains)
    }

    /// Grains of an untouched tile relative to its corner, with ids from
    /// `first_id` on; their places depend only on the seed and the tile.
    pub fn tile(
        &self,
        key: TileKey,
        first_id: u32,
        materials: &[GranularMaterial],
        gravity: f32,
    ) -> Vec<Grain> {
        let mut out = self.slice(key, 0..self.grains, materials, gravity);
        for (n, g) in out.iter_mut().enumerate() {
            g.id = first_id.wrapping_add(n as u32);
        }
        out
    }

    /// Grains just below an untouched tile, `layers` deep.
    pub fn footing(
        &self,
        key: TileKey,
        layers: u32,
        materials: &[GranularMaterial],
        gravity: f32,
    ) -> Vec<Grain> {
        self.slice(key, self.grains..self.grains + layers, materials, gravity)
    }

    fn slice(
        &self,
        key: TileKey,
        depth: std::ops::Range<u32>,
        materials: &[GranularMaterial],
        gravity: f32,
    ) -> Vec<Grain> {
        let s = f64::from(self.spacing);
        let n = self.columns as i32;
        let bedding = Bedding {
            layers: &self.layers,
            materials,
            spacing: self.spacing,
            seed: self.seed,
            gravity,
        };
        let mut out = Vec::with_capacity(depth.len() * (n * n) as usize);
        for k in 0..n {
            for i in 0..n {
                let index = [key.x * n + i, key.z * n + k];
                let at = |a: f64, b: f64| {
                    self.surface.height(
                        (f64::from(index[0]) + 0.5 + a) * s,
                        (f64::from(index[1]) + 0.5 + b) * s,
                    )
                };
                let column = GivenColumn {
                    index,
                    corner: [i as f32 * self.spacing, k as f32 * self.spacing],
                    top: at(0.0, 0.0) as f32,
                    slope: [
                        ((at(0.5, 0.0) - at(-0.5, 0.0)) / s) as f32,
                        ((at(0.0, 0.5) - at(0.0, -0.5)) / s) as f32,
                    ],
                };
                fill_column(&column, depth.clone(), &bedding, &mut out);
            }
        }
        out
    }

    /// Unit normal of the surface.
    pub fn normal(&self, x: f64, z: f64) -> Vec3 {
        let h = 0.5 * f64::from(self.spacing);
        let along = |a: [f64; 2]| {
            (self.surface.height(x + a[0], z + a[1]) - self.surface.height(x - a[0], z - a[1]))
                / (2.0 * h)
        };
        Vec3::new(-along([h, 0.0]) as f32, 1.0, -along([0.0, h]) as f32).normalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slope() -> GivenGround {
        GivenGround {
            surface: GivenSurface::Heights {
                origin: [-10.0, -10.0],
                spacing: 20.0,
                size: [2, 2],
                heights: vec![-1.0, 1.0, -1.0, 1.0],
            },
            layers: vec![
                GroundLayer {
                    thickness: 0.03,
                    material: MaterialId(0),
                    tag: 1,
                },
                GroundLayer {
                    thickness: 0.03,
                    material: MaterialId(1),
                    tag: 2,
                },
            ],
            spacing: 0.01,
            columns: 16,
            grains: 12,
            seed: 3,
        }
    }

    #[test]
    fn heights_join_bilinearly_and_hold_outside() {
        let g = slope();
        assert!((g.surface.height(0.0, 3.0)).abs() < 1e-9);
        assert!((g.surface.height(5.0, -4.0) - 0.5).abs() < 1e-6);
        assert!((g.surface.height(50.0, 0.0) - 1.0).abs() < 1e-9);
        let n = g.normal(1.0, 1.0);
        assert!((n.x + 0.1 * n.y).abs() < 1e-4 && n.z.abs() < 1e-6);
    }

    #[test]
    fn tile_follows_the_surface_and_its_layers() {
        let g = slope();
        let m = [GranularMaterial::dry_sand(), GranularMaterial::damp_sand()];
        g.validate(2).unwrap();
        let key = g.tile_of(-0.2, 0.5);
        assert_eq!(key, TileKey { z: 3, x: -2 });
        let grains = g.tile(key, 100, &m, 9.81);
        assert_eq!(grains.len(), g.grains_per_tile());
        let corner = [f64::from(key.x) * g.side(), f64::from(key.z) * g.side()];
        for (n, p) in grains.iter().enumerate() {
            assert_eq!(p.id, 100 + n as u32);
            let x = corner[0] + f64::from(p.position.x);
            let z = corner[1] + f64::from(p.position.z);
            assert!(p.position.x > -1e-4 && p.position.x < 0.1601);
            let depth = g.surface.height(x, z) as f32 - p.position.y;
            assert!(depth > -1e-4 && depth < 0.1201, "{depth}");
            if depth < 0.0249 {
                assert_eq!((p.material, p.tag), (0, 1));
            } else if depth > 0.0351 {
                assert_eq!((p.material, p.tag), (1, 2));
            }
        }
        assert_eq!(grains, g.tile(key, 100, &m, 9.81));
        assert_eq!(g.footing(key, 3, &m, 9.81).len(), 3 * 256);
    }

    #[test]
    fn bad_ground_is_rejected() {
        assert!(slope().validate(1).is_err());
        let mut g = slope();
        g.layers.clear();
        assert!(g.validate(2).is_err());
        g = slope();
        g.surface = GivenSurface::Flat(f64::NAN);
        assert!(g.validate(2).is_err());
    }
}
