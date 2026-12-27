//! Terrain of square columns with flat tops and vertical sides, and its contacts with spheres
//! and capsules.
//!
//! A height field joins its samples by slopes; a [`BlockField`] keeps every column level and
//! lets the height jump at the column borders, as on stairs, kerbs and terraces. Neighbouring
//! columns of equal height form one seamless surface: the borders between them carry no contacts.

use molla_core::{Error, Result};
use molla_math::{Real, Vec3};

/// Heights closer than this count as level (m).
const LEVEL: Real = 1.0e-9;

/// Contact of a round shape with the terrain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockContact {
    /// Midway between the two surfaces.
    pub point: Vec3,
    /// Unit normal out of the terrain.
    pub normal: Vec3,
    /// Distance between the surfaces, negative while they overlap (m).
    pub separation: Real,
}

/// Regular grid of columns along X and Z, solid from their tops downwards (Y up). The border
/// columns extend outwards without end.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockField {
    nx: usize,
    nz: usize,
    cell: Real,
    origin: [Real; 2],
    heights: Vec<Real>,
    /// Highest top among each column and its eight neighbours.
    crest: Vec<Real>,
}

impl BlockField {
    /// `nx * nz` columns of width `cell`, row by row along X, with the lowest corner of the
    /// first one at `origin` (x, z).
    pub fn new(
        nx: usize,
        nz: usize,
        cell: Real,
        origin: [Real; 2],
        heights: Vec<Real>,
    ) -> Result<Self> {
        let sound = nx > 0
            && nz > 0
            && nx.checked_mul(nz) == Some(heights.len())
            && cell.is_finite()
            && cell > 0.0
            && origin.iter().chain(&heights).all(|v| v.is_finite());
        if !sound {
            return Err(Error::Build("invalid block field".into()));
        }
        let mut field = Self {
            nx,
            nz,
            cell,
            origin,
            heights,
            crest: Vec::new(),
        };
        field.crest = (0..nz as i64)
            .flat_map(|j| (0..nx as i64).map(move |i| (i, j)))
            .map(|(i, j)| {
                (-1..=1)
                    .flat_map(|dj| (-1..=1).map(move |di| (di, dj)))
                    .map(|(di, dj)| field.top(i + di, j + dj))
                    .fold(Real::NEG_INFINITY, Real::max)
            })
            .collect();
        Ok(field)
    }

    /// Columns along X and along Z.
    #[must_use]
    pub fn size(&self) -> [usize; 2] {
        [self.nx, self.nz]
    }

    /// Width of a column (m).
    #[must_use]
    pub fn cell(&self) -> Real {
        self.cell
    }

    /// Lowest corner of the first column (x, z).
    #[must_use]
    pub fn origin(&self) -> [Real; 2] {
        self.origin
    }

    fn index(&self, i: i64, j: i64) -> usize {
        let clamp = |v: i64, n: usize| v.clamp(0, n as i64 - 1) as usize;
        clamp(j, self.nz) * self.nx + clamp(i, self.nx)
    }

    /// Top of column `(i, j)`; outside the grid, that of the nearest border column.
    #[must_use]
    pub fn top(&self, i: i64, j: i64) -> Real {
        self.heights[self.index(i, j)]
    }

    /// Column over which the point `(x, z)` lies.
    #[must_use]
    pub fn column(&self, x: Real, z: Real) -> (i64, i64) {
        (
            ((x - self.origin[0]) / self.cell).floor() as i64,
            ((z - self.origin[1]) / self.cell).floor() as i64,
        )
    }

    /// Height of the terrain at `(x, z)`.
    #[must_use]
    pub fn height(&self, x: Real, z: Real) -> Real {
        let (i, j) = self.column(x, z);
        self.top(i, j)
    }

    /// Lower and upper border of column `(i, j)` along X and Z.
    fn borders(&self, i: i64, j: i64) -> [Real; 4] {
        let x = self.origin[0] + i as Real * self.cell;
        let z = self.origin[1] + j as Real * self.cell;
        [x, x + self.cell, z, z + self.cell]
    }

    /// Whether a shape in the box `lo..hi` can come near the terrain. Boxes wider than two
    /// columns are always reported.
    fn near(&self, lo: Vec3, hi: Vec3) -> bool {
        let middle = (lo + hi) * 0.5;
        let wide = (hi.x - lo.x).max(hi.z - lo.z) > 2.0 * self.cell;
        let (i, j) = self.column(middle.x, middle.z);
        wide || lo.y <= self.crest[self.index(i, j)]
    }

    /// Report the contacts of a sphere whose surface is within `margin` of the terrain: one per
    /// face, edge or corner that faces its centre.
    pub fn sphere(
        &self,
        centre: Vec3,
        radius: Real,
        margin: Real,
        out: &mut impl FnMut(BlockContact),
    ) {
        let reach = Vec3::splat(radius + margin);
        if !centre.is_finite() || !self.near(centre - reach, centre + reach) {
            return;
        }
        let mut emit = |normal: Vec3, distance: Real| {
            let separation = distance - radius;
            if separation <= margin {
                out(BlockContact {
                    point: centre - normal * (0.5 * (distance + radius)),
                    normal,
                    separation,
                });
            }
        };
        let (hi, hj) = self.column(centre.x, centre.z);
        let top = self.top(hi, hj);
        if centre.y < top {
            let [x0, x1, z0, z1] = self.borders(hi, hj);
            let sides = [
                (-1, 0, centre.x - x0),
                (1, 0, x1 - centre.x),
                (0, -1, centre.z - z0),
                (0, 1, z1 - centre.z),
            ];
            let mut best = (Vec3::Y, top - centre.y);
            for (di, dj, depth) in sides {
                if depth < best.1 && self.top(hi + di, hj + dj) < centre.y {
                    best = (Vec3::new(di as Real, 0.0, dj as Real), depth);
                }
            }
            emit(best.0, -best.1);
            return;
        }
        let (i0, j0) = self.column(centre.x - reach.x, centre.z - reach.z);
        let (i1, j1) = self.column(centre.x + reach.x, centre.z + reach.z);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let h = self.top(i, j);
                if centre.y - reach.y > h {
                    continue;
                }
                if (i, j) == (hi, hj) {
                    emit(Vec3::Y, centre.y - h);
                    continue;
                }
                let [x0, x1, z0, z1] = self.borders(i, j);
                let foot = Vec3::new(
                    centre.x.clamp(x0, x1),
                    centre.y.min(h),
                    centre.z.clamp(z0, z1),
                );
                let away = centre - foot;
                let side = |v: Real| i64::from(v > 0.0) - i64::from(v < 0.0);
                let (di, dj) = (side(away.x), side(away.z));
                if (di, dj) == (0, 0) {
                    continue;
                }
                let open = |di: i64, dj: i64| {
                    (di, dj) == (0, 0) || self.top(i + di, j + dj) < foot.y - LEVEL
                };
                let distance = away.length();
                if distance > LEVEL && open(di, 0) && open(0, dj) && open(di, dj) {
                    emit(away / distance, distance);
                }
            }
        }
    }

    /// Report the contacts of a capsule between `a` and `b`: those of its two end spheres, and
    /// one for every convex edge and corner of the terrain in between.
    pub fn capsule(
        &self,
        a: Vec3,
        b: Vec3,
        radius: Real,
        margin: Real,
        out: &mut impl FnMut(BlockContact),
    ) {
        let reach = Vec3::splat(radius + margin);
        let (lo, hi) = (a.min(b) - reach, a.max(b) + reach);
        if !(a + b).is_finite() || !self.near(lo, hi) {
            return;
        }
        self.sphere(a, radius, margin, out);
        self.sphere(b, radius, margin, out);
        let (i0, j0) = self.column(lo.x, lo.z);
        let (i1, j1) = self.column(hi.x, hi.z);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let h = self.top(i, j);
                if lo.y > h {
                    continue;
                }
                let sides = [(-1, 0), (1, 0), (0, -1), (0, 1)];
                let low = sides.map(|(di, dj)| self.top(i + di, j + dj));
                if low.iter().all(|&l| l >= h - LEVEL) {
                    continue;
                }
                let face = |k: usize| Vec3::new(sides[k].0 as Real, 0.0, sides[k].1 as Real);
                let [x0, x1, z0, z1] = self.borders(i, j);
                let rims = [
                    ([x0, z0], [x0, z1]),
                    ([x1, z0], [x1, z1]),
                    ([x0, z0], [x1, z0]),
                    ([x0, z1], [x1, z1]),
                ];
                for (k, (p, q)) in rims.into_iter().enumerate() {
                    if low[k] < h - LEVEL {
                        let edge = [Vec3::new(p[0], h, p[1]), Vec3::new(q[0], h, q[1])];
                        crossing([a, b], edge, [Vec3::Y, face(k)], radius, margin, out);
                    }
                }
                for (kx, x) in [(0, x0), (1, x1)] {
                    for (kz, z) in [(2, z0), (3, z1)] {
                        let beyond = self.top(i + sides[kx].0, j + sides[kz].1);
                        let floor = low[kx].max(low[kz]).max(beyond);
                        if floor < h - LEVEL {
                            let tip = Vec3::new(x, h, z);
                            let edge = [tip.with_y(floor), tip];
                            let faces = [face(kx), face(kz)];
                            crossing([a, b], edge, faces, radius, margin, out);
                            passing([a, b], tip, faces, radius, margin, out);
                        }
                    }
                }
            }
        }
    }
}

/// Contact of the inner part of the `axis` of a capsule with a convex terrain `edge` between
/// faces of normals `faces`.
fn crossing(
    axis: [Vec3; 2],
    edge: [Vec3; 2],
    faces: [Vec3; 2],
    radius: Real,
    margin: Real,
    out: &mut impl FnMut(BlockContact),
) {
    let (u, v, w) = (axis[1] - axis[0], edge[1] - edge[0], axis[0] - edge[0]);
    let (uu, uv, vv) = (u.dot(u), u.dot(v), v.dot(v));
    let spread = uu * vv - uv * uv;
    if spread <= 1.0e-6 * uu * vv {
        return;
    }
    let (uw, vw) = (u.dot(w), v.dot(w));
    let s = (uv * vw - vv * uw) / spread;
    let t = (uu * vw - uv * uw) / spread;
    if s <= 0.0 || s >= 1.0 || !(0.0..1.0).contains(&t) {
        return;
    }
    let on_edge = edge[0] + v * t;
    let away = axis[0] + u * s - on_edge;
    let distance = away.length();
    if distance <= LEVEL || distance > radius + margin {
        return;
    }
    let sides = faces.map(|f| away.dot(f));
    let (normal, distance) = if sides.iter().all(|&d| d >= -LEVEL) {
        (away / distance, distance)
    } else if sides.iter().all(|&d| d <= LEVEL) {
        (away / -distance, -distance)
    } else {
        return;
    };
    out(BlockContact {
        point: on_edge + normal * (0.5 * (distance - radius)),
        normal,
        separation: distance - radius,
    });
}

/// Contact of the inner part of the `axis` of a capsule with the terrain corner `tip` between
/// two sides of normals `faces` and a top.
fn passing(
    axis: [Vec3; 2],
    tip: Vec3,
    faces: [Vec3; 2],
    radius: Real,
    margin: Real,
    out: &mut impl FnMut(BlockContact),
) {
    let u = axis[1] - axis[0];
    let s = (tip - axis[0]).dot(u) / u.length_squared();
    let away = axis[0] + u * s - tip;
    let distance = away.length();
    let outside = away.y > 0.0 && faces.iter().all(|f| away.dot(*f) > 0.0);
    if s > 0.0 && s < 1.0 && outside && distance > LEVEL && distance <= radius + margin {
        let normal = away / distance;
        out(BlockContact {
            point: tip + normal * (0.5 * (distance - radius)),
            normal,
            separation: distance - radius,
        });
    }
}
