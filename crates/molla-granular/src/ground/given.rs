//! Grains of ground that nothing has touched yet.

use glam::{Mat3, Vec3};

use crate::emitter::{hash3, unit};
use crate::material::GranularMaterial;
use crate::plasticity::{Cone, project, svd3};

use super::grain::{Grain, stress_of_stretch, stretch_of_stress};
use super::surface::GroundLayer;

/// One column of undisturbed ground, one grain spacing wide.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GivenColumn {
    /// World index of the column, in grain spacings.
    pub index: [i32; 2],
    /// Corner of the column in the frame of its grains, x and z.
    pub corner: [f32; 2],
    /// Height of the surface over the column centre.
    pub top: f32,
    /// Slope of the surface along x and z.
    pub slope: [f32; 2],
}

/// What the grains of given ground are made of and how they are placed.
#[derive(Clone, Copy, Debug)]
pub struct Bedding<'a> {
    pub layers: &'a [GroundLayer],
    pub materials: &'a [GranularMaterial],
    pub spacing: f32,
    pub seed: u32,
    pub gravity: f32,
}

/// Kirchhoff stress under a surface of even `slope` below ground that weighs
/// `weight` per level square metre: in balance everywhere, with the sideways
/// share of the elastic medium at rest, raised or lowered until the material
/// can bear it.
pub fn weight_stress(weight: f32, slope: [f32; 2], material: &GranularMaterial) -> Mat3 {
    let [a, b] = slope;
    let shape = |k: f32| {
        Mat3::from_cols(
            Vec3::new(k, a * k, 0.0),
            Vec3::new(a * k, 1.0 + (a * a + b * b) * k, b * k),
            Vec3::new(0.0, b * k, k),
        ) * -weight
    };
    let rest = material.poisson / (1.0 - material.poisson);
    let phi = material
        .hardening
        .map_or(material.friction_angle, |h| h.friction_angle(0.0));
    let cone = Cone::new(material, phi);
    let excess = |k: f32| {
        let s = svd3(stretch_of_stress(shape(k), material));
        project(s.sigma, 0.0, cone).plastic
    };
    let mut best = (excess(rest), rest);
    for step in 1..=24 {
        if best.0 == 0.0 {
            break;
        }
        for k in [rest + 0.05 * step as f32, rest - 0.015 * step as f32] {
            let e = excess(k);
            if k > 0.0 && e < best.0 {
                best = (e, k);
            }
        }
    }
    if best.0 == 0.0 {
        return shape(best.1);
    }
    let s = svd3(stretch_of_stress(shape(best.1), material));
    let e = project(s.sigma, 0.0, cone).log_strain;
    let grow = Vec3::new(e.x.exp(), e.y.exp(), e.z.exp());
    stress_of_stretch(s.u * Mat3::from_diagonal(grow) * s.u.transpose(), material)
}

/// Appends the grains `depth` of `column`, counted from the surface down, with
/// the stress of the ground's own weight. The place of a grain in its cell
/// depends only on the seed and the cell.
pub fn fill_column(
    column: &GivenColumn,
    depth: std::ops::Range<u32>,
    bedding: &Bedding<'_>,
    out: &mut Vec<Grain>,
) {
    let s = bedding.spacing;
    let [i, k] = column.index;
    let salt = bedding.seed.wrapping_mul(0x9e37_79b9);
    let deepest = depth.end as f32 * s;
    let mut upper = 0.0f32;
    let mut above = 0.0f32;
    for (n, layer) in bedding.layers.iter().enumerate() {
        let last = n + 1 == bedding.layers.len();
        let lower = if last {
            f32::INFINITY
        } else {
            upper + layer.thickness
        };
        let material = &bedding.materials[layer.material.0 as usize];
        let heavy = material.density * bedding.gravity;
        let load = above + heavy * (lower.min(deepest) - upper).max(s);
        let shape = weight_stress(load, column.slope, material) * (1.0 / load);
        for j in depth.clone() {
            let middle = (j as f32 + 0.5) * s;
            if middle < upper || middle >= lower {
                continue;
            }
            let h = hash3(i as u32 ^ salt, j, k as u32);
            let off = Vec3::new(unit(h), unit(h >> 8), unit(h >> 16)) * s;
            let below = (middle - off.y).clamp(0.0, deepest);
            let lean = column.slope[0] * off.x + column.slope[1] * off.z;
            // The column's index tells its place in the world, its corner only that in the tile.
            let cell = [i64::from(i), i64::from(j), i64::from(k)];
            let [x, y, z] = cell.map(|c| (c as f64 + 0.5) * f64::from(s));
            let place = [x, f64::from(column.top) - y, z];
            let position = Vec3::new(
                column.corner[0] + 0.5 * s + off.x,
                column.top + lean - below,
                column.corner[1] + 0.5 * s + off.z,
            );
            out.push(Grain {
                position,
                stress: shape * (above + heavy * (below - upper)).max(0.0),
                volume_gain: 0.0,
                plastic: 0.0,
                material: layer.material.0,
                variation: material.variation.map_or(0, |v| v.code(place, cell)),
                tag: layer.tag,
                id: 0,
            });
        }
        above += heavy * (lower - upper);
        upper = lower;
        if upper >= deepest {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::YieldSurface;

    #[test]
    fn weight_stress_balances_gravity_on_a_slope() {
        let m = GranularMaterial::dry_sand();
        let slope = [0.3f32, -0.2];
        let at = |p: Vec3| {
            let depth = 1.0 + slope[0] * p.x + slope[1] * p.z - p.y;
            weight_stress(depth * m.density * 9.81, slope, &m)
        };
        let p = Vec3::new(0.1, 0.4, -0.2);
        let h = 0.05;
        let mut force = Vec3::ZERO;
        for a in 0..3 {
            let mut e = Vec3::ZERO;
            e[a] = h;
            force += ((at(p + e) - at(p - e)) * (0.5 / h)).col(a);
        }
        let want = Vec3::new(0.0, m.density * 9.81, 0.0);
        assert!((force - want).length() < 2e-3 * want.y, "{force}");
    }

    #[test]
    fn weight_stress_is_bearable_up_to_the_friction_angle() {
        for yield_surface in [YieldSurface::DruckerPrager, YieldSurface::MohrCoulomb] {
            let m = GranularMaterial {
                yield_surface,
                ..GranularMaterial::dry_sand()
            };
            for degrees in [0.0f32, 10.0, 20.0, 30.0] {
                let t = weight_stress(4700.0, [degrees.to_radians().tan(), 0.0], &m);
                let s = svd3(stretch_of_stress(t, &m));
                let cone = Cone::new(&m, m.friction_angle);
                let p = project(s.sigma, 0.0, cone).plastic;
                assert!(p < 1e-6, "{yield_surface:?}, {degrees}: plastic step {p}");
            }
        }
    }

    #[test]
    fn column_grains_stay_in_their_cells_and_repeat() {
        let m = [GranularMaterial::dry_sand()];
        let layers = [GroundLayer {
            thickness: 1.0,
            material: crate::MaterialId(0),
            tag: 4,
        }];
        let c = GivenColumn {
            index: [-3, 12],
            corner: [-0.03, 0.12],
            top: 0.4,
            slope: [0.0; 2],
        };
        let fill = |seed| {
            let bedding = Bedding {
                layers: &layers,
                materials: &m,
                spacing: 0.01,
                seed,
                gravity: 9.81,
            };
            let mut out = Vec::new();
            fill_column(&c, 0..30, &bedding, &mut out);
            out
        };
        let a = fill(5);
        assert_eq!(a, fill(5));
        assert_ne!(a, fill(6));
        for (j, g) in a.iter().enumerate() {
            assert!((g.position.x + 0.025).abs() <= 0.00501);
            let depth = 0.4 - g.position.y;
            assert!((depth - (j as f32 + 0.5) * 0.01).abs() <= 0.00501);
            let want = m[0].density * 9.81 * depth;
            assert!((g.stress.y_axis.y + want).abs() < 1e-3 * want + 0.01);
        }
    }

    /// The same corner in a neighbouring tile holds other soil, the same tile always its own.
    #[test]
    fn tiles_do_not_repeat_the_variation() {
        let m = [GranularMaterial {
            variation: Some(crate::Variation::natural(4)),
            ..GranularMaterial::dry_sand()
        }];
        let layers = [GroundLayer {
            thickness: 1.0,
            material: crate::MaterialId(0),
            tag: 0,
        }];
        let bedding = Bedding {
            layers: &layers,
            materials: &m,
            spacing: 0.02,
            seed: 1,
            gravity: 9.81,
        };
        let tile = |first: i32| -> Vec<u16> {
            let mut out = Vec::new();
            for i in 0..8 {
                let column = GivenColumn {
                    index: [first + i, 3],
                    corner: [i as f32 * 0.02, 0.06],
                    top: 0.4,
                    slope: [0.0; 2],
                };
                fill_column(&column, 0..10, &bedding, &mut out);
            }
            out.iter().map(|g| g.variation).collect()
        };
        assert_eq!(tile(0), tile(0));
        let same = tile(0)
            .iter()
            .zip(tile(8))
            .filter(|(a, b)| **a == *b)
            .count();
        assert!(same < 4, "{same} of 80 grains repeat");
    }
}
