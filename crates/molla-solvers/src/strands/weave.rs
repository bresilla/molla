use super::{Bond, BondMaterial, Fiber, Pin, StrandModel, Strength, invalid};
use molla_core::Result;
use molla_geometry::convex_cut::{CellFace, ConvexCell, FaceOrigin};
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use std::collections::HashMap;

/// Material of straight-grained wood, in SI units.
#[derive(Clone, Copy, Debug)]
pub struct Grain {
    pub density: Real,
    /// Young's modulus along and across the grain.
    pub young: Real,
    pub young_across: Real,
    /// Shear modulus along the grain.
    pub shear: Real,
    /// Tensile strength along the grain.
    pub tension: Real,
    /// Crushing strength along the grain.
    pub compression: Real,
    /// Bending strength of a single strand.
    pub rupture: Real,
    /// Tensile strength across the grain.
    pub splitting: Real,
    /// Shear strength along the grain.
    pub shear_strength: Real,
    /// Coefficient of variation of the strength from bond to bond.
    pub scatter: Real,
    /// Damage per second and unit overload.
    pub damage_rate: Real,
}

/// Station of a strand: centre, direction of a hexagon corner and corner radius.
#[derive(Clone, Copy, Debug)]
pub struct StrandPoint {
    pub position: Vec3,
    pub corner: Vec3,
    pub radius: Real,
    /// End a cell here, so that all strands with a joint at one height share a plane.
    pub joint: bool,
    /// Mass of leaves and thin twigs carried along the strand (kg/m).
    pub carried: Real,
    /// Young's modulus along the grain over that of the grain.
    pub stiffness: Real,
}

/// Hexagonal strands along given paths, joined end to end and to every neighbour they touch.
#[derive(Clone, Debug)]
pub struct WeaveDesc {
    pub paths: Vec<Vec<StrandPoint>>,
    /// Longest cell (m), at most some five strand widths. Joints are shifted from strand to strand,
    /// and the rigid cells beside a joint bridge it; the joint gives way more by as much.
    pub cell_length: Real,
    pub grain: Grain,
    /// Pin the first cell of every strand whose path starts at or below this height.
    pub pin_below: Option<Real>,
    pub seed: u64,
}

pub struct Weave {
    pub model: StrandModel,
    /// Cell IDs of every strand from its first point on.
    pub strands: Vec<Vec<u64>>,
    /// Distance of the middle of every cell along its path (m).
    pub arcs: Vec<Real>,
    /// Number of end-to-end bonds; they come first in the model.
    pub end_bonds: usize,
}

/// Common stretch of two cells side by side.
struct Touch {
    cells: [usize; 2],
    /// Middle of the stretch along each cell, from its centre (m).
    at: [Real; 2],
    /// Direction from the first to the second, square to the first, and the distance between them.
    normal: Vec3,
    distance: Real,
    overlap: Real,
    radii: [Real; 2],
    /// Distance of the centres along the grain (m).
    offset: Real,
}

impl Touch {
    /// Stiffness against sliding along the grain (N/m).
    fn slide(&self, shear: Real) -> Real {
        let width = 0.5 * (self.radii[0] + self.radii[1]);
        shear * self.overlap * width / (0.75_f64.sqrt() * (self.radii[0] + self.radii[1]))
    }
}

/// Smallest share of its own stiffness that the bridging cells may leave to a joint.
const LEFT: Real = 0.3;

/// Uniform number in 0..1 for `index` of the series `seed`.
fn uniform(seed: u64, index: u64) -> Real {
    let mut x =
        seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ index.wrapping_mul(0xd1b5_4a32_d192_ed03);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 11) as Real / (1u64 << 53) as Real
}

fn hexagon(radii: [Real; 2], length: Real) -> Result<ConvexCell> {
    let vertices = (0..12)
        .map(|i| {
            let angle = (i % 6) as Real * std::f64::consts::TAU / 6.0;
            let radius = radii[i / 6];
            let z = if i < 6 { -0.5 } else { 0.5 } * length;
            Vec3::new(radius * angle.cos(), radius * angle.sin(), z)
        })
        .collect();
    let face = |vertices| CellFace {
        vertices,
        origin: FaceOrigin::Exterior,
    };
    let mut faces = vec![face((0..6).rev().collect()), face((6..12).collect())];
    faces.extend((0..6).map(|i| face(vec![i, (i + 1) % 6, (i + 1) % 6 + 6, i + 6])));
    ConvexCell::new(vertices, faces)
}

/// Point of a path at arc length `at`, given the arc length of every station.
fn sample(path: &[StrandPoint], arcs: &[Real], at: Real) -> StrandPoint {
    let i = arcs.partition_point(|&a| a < at).clamp(1, path.len() - 1);
    let t = ((at - arcs[i - 1]) / (arcs[i] - arcs[i - 1])).clamp(0.0, 1.0);
    let (a, b) = (path[i - 1], path[i]);
    StrandPoint {
        position: a.position.lerp(b.position, t),
        corner: a.corner.lerp(b.corner, t),
        radius: a.radius + (b.radius - a.radius) * t,
        joint: false,
        carried: a.carried + (b.carried - a.carried) * t,
        stiffness: a.stiffness + (b.stiffness - a.stiffness) * t,
    }
}

impl WeaveDesc {
    pub fn build(&self) -> Result<Weave> {
        self.build_where(&|_, _| true)
    }

    /// Like [`Self::build`], but strands `[i, j]` grow together only where `join` says so for the
    /// distances (m) along their paths.
    pub fn build_where(&self, join: &dyn Fn([usize; 2], [Real; 2]) -> bool) -> Result<Weave> {
        let g = self.grain;
        let positive = [
            g.density,
            g.young,
            g.young_across,
            g.shear,
            g.tension,
            g.compression,
            g.rupture,
            g.splitting,
            g.shear_strength,
            self.cell_length,
        ];
        if self.paths.is_empty()
            || positive.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || g.shear > 0.5 * g.young
            || !(0.0..0.5).contains(&g.scatter)
            || !g.damage_rate.is_finite()
            || g.damage_rate < 0.0
        {
            return Err(invalid("invalid weave description"));
        }
        let mut fibers: Vec<Fiber> = Vec::new();
        let mut spans: Vec<(usize, Real, Real)> = Vec::new();
        let mut stiffness = Vec::new();
        let mut arcs_along = Vec::new();
        let mut strands = Vec::new();
        for (index, path) in self.paths.iter().enumerate() {
            let mut arcs = vec![0.0];
            for pair in path.windows(2) {
                arcs.push(arcs[arcs.len() - 1] + pair[0].position.distance(pair[1].position));
            }
            let total = arcs[arcs.len() - 1];
            if path.len() < 2
                || arcs.windows(2).any(|a| a[1] - a[0] <= 1e-9)
                || path.iter().any(|p| {
                    !(p.radius > 0.0
                        && p.radius.is_finite()
                        && p.carried >= 0.0
                        && p.stiffness > 0.0)
                })
            {
                return Err(invalid("invalid strand path"));
            }
            let phase = 0.3 + 0.7 * uniform(self.seed ^ 0x51, index as u64);
            let mut cuts = vec![0.0];
            let mut next = phase * self.cell_length;
            let stops = (1..path.len() - 1)
                .filter(|&i| path[i].joint)
                .map(|i| arcs[i]);
            for stop in stops.chain([total]) {
                while next < stop - 0.3 * self.cell_length {
                    cuts.push(next);
                    next += self.cell_length;
                }
                cuts.push(stop);
                next = stop + phase * self.cell_length;
            }
            let mut ids = Vec::new();
            for pair in cuts.windows(2) {
                let [a, b] = [pair[0], pair[1]].map(|at| sample(path, &arcs, at));
                let along = b.position - a.position;
                let length = along.length();
                let z = along / length;
                let corner = a.corner.lerp(b.corner, 0.5);
                let x = (corner - z * corner.dot(z)).try_normalize();
                let x = x.unwrap_or_else(|| z.any_orthonormal_vector());
                let rotation = Quat::from_mat3(&Mat3::from_cols(x, z.cross(x), z)).normalize();
                let pose = Transform::new((a.position + b.position) * 0.5, rotation);
                let shape = hexagon([a.radius, b.radius], length)?;
                let section = 1.5 * 3.0_f64.sqrt() * (0.5 * (a.radius + b.radius)).powi(2);
                let density = g.density + 0.5 * (a.carried + b.carried) / section;
                let mut fiber = Fiber::new(fibers.len() as u64, shape, density, pose)?;
                if pair[0] == 0.0 && self.pin_below.is_some_and(|h| a.position.y <= h) {
                    fiber.pin = Some(Pin {
                        local_point: -Vec3::Z * (0.5 * length),
                        pose,
                    });
                }
                ids.push(fiber.id);
                spans.push((index, a.radius, b.radius));
                stiffness.push(b.stiffness);
                arcs_along.push(0.5 * (pair[0] + pair[1]));
                fibers.push(fiber);
            }
            strands.push(ids);
        }
        let half = |i: usize| fibers[i].shape.vertices()[6].z;
        let span = 2.1
            * (0..fibers.len())
                .map(|i| half(i) + spans[i].1.max(spans[i].2))
                .fold(0.0, Real::max);
        let key = |p: Vec3| (p / span).to_array().map(|v| v.floor() as i64);
        let mut touches = Vec::new();
        let mut boxes: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        for (i, fiber) in fibers.iter().enumerate() {
            boxes.entry(key(fiber.rest.position)).or_default().push(i);
        }
        for a in 0..fibers.len() {
            let [x, y, z] = key(fibers[a].rest.position);
            let mut near: Vec<usize> = (0..27)
                .filter_map(|k| boxes.get(&[x + k % 3 - 1, y + k / 3 % 3 - 1, z + k / 9 - 1]))
                .flatten()
                .copied()
                .filter(|&b| b > a && spans[b].0 != spans[a].0)
                .filter(|&b| join([a, b].map(|i| spans[i].0), [a, b].map(|i| arcs_along[i])))
                .collect();
            near.sort_unstable();
            for b in near {
                touches.extend(self.touch(&fibers, &spans, [a, b]));
            }
        }
        // The joints resist shear as strongly as a pull, or the strands would shear twice in a row:
        // sliding along each other and at the joints. What that leaves over is taken off here.
        let shear = g.shear / (1.0 - g.shear / g.young);
        // Strands at the rim have open sides. The bonds along the rim stand for the shear of that wood
        // as well.
        let mut covered = vec![0.0; fibers.len()];
        for touch in &touches {
            for i in touch.cells {
                covered[i] += touch.overlap / (2.0 * half(i));
            }
        }
        let share = |i: usize| (6.0 / covered[i].max(1e-9)).clamp(1.0, 3.0);
        let weights: Vec<Real> = touches
            .iter()
            .map(|t| share(t.cells[0]).min(share(t.cells[1])))
            .collect();
        // Tension stiffness (N) that sliding against shifted neighbours adds to every cell.
        let mut bridged = vec![0.0; fibers.len()];
        for (touch, weight) in touches.iter().zip(&weights) {
            for i in touch.cells {
                let slide = weight * touch.slide(shear);
                bridged[i] += 0.5 * slide * touch.offset.powi(2) / (2.0 * half(i));
            }
        }
        let mut bonds = Vec::new();
        let mut sum = 0.0;
        for ids in &strands {
            for pair in ids.windows(2) {
                let [a, b] = [pair[0], pair[1]].map(|id| id as usize);
                let radius = spans[a].2;
                let young = g.young * stiffness[a];
                let whole = young * 1.5 * 3.0_f64.sqrt() * radius * radius;
                let left = 1.0 - 0.5 * (bridged[a] + bridged[b]) / whole;
                sum += left;
                let left = left.max(LEFT);
                bonds.push(self.end_bond(bonds.len(), &fibers, [radius, young, left], [a, b])?);
            }
        }
        let end_bonds = bonds.len();
        if sum < LEFT * end_bonds as Real {
            return Err(invalid("cells too long for the width of their strands"));
        }
        for (touch, weight) in touches.iter().zip(weights) {
            bonds.push(self.side_bond(bonds.len(), &fibers, touch, [weight, shear])?);
        }
        Ok(Weave {
            model: StrandModel::new(fibers, bonds)?,
            strands,
            arcs: arcs_along,
            end_bonds,
        })
    }

    /// Strength factor of bond `index`: normally distributed about one, cut off at a third.
    fn factor(&self, index: usize) -> Real {
        let draw = |k: u64| uniform(self.seed ^ 0xb0d, 2 * index as u64 + k).max(1e-12);
        let normal = (-2.0 * draw(0).ln()).sqrt() * (std::f64::consts::TAU * draw(1)).cos();
        (1.0 + self.grain.scatter * normal).clamp(0.33, 1.67)
    }

    fn end_bond(
        &self,
        index: usize,
        fibers: &[Fiber],
        [radius, young, left]: [Real; 3],
        [a, b]: [usize; 2],
    ) -> Result<Bond> {
        let g = self.grain;
        let half = [a, b].map(|i| fibers[i].shape.vertices()[6].z);
        let length = half[0] + half[1];
        let area = 1.5 * 3.0_f64.sqrt() * radius * radius;
        let moment = 5.0 * 3.0_f64.sqrt() / 16.0 * radius.powi(4);
        let (across, along) = (length / (young * area), length / (left * young * area));
        let (bend, twist) = (length / (young * moment), length / (g.shear * 2.0 * moment));
        let factor = self.factor(index);
        let strength = Strength {
            normal: Vec3::Z,
            tension: left * factor * g.tension * area,
            compression: left * factor * g.compression * area,
            shear: factor * g.shear_strength * area,
            bending: factor * g.rupture * moment / radius,
            twist: factor * g.shear_strength * 2.0 * moment / radius,
        };
        let material = BondMaterial {
            translation: Vec3::new(across, across, along),
            rotation: Vec3::new(bend, bend, twist),
            force_limit: Vec3::new(strength.shear, strength.shear, strength.tension),
            torque_limit: Vec3::new(strength.bending, strength.bending, strength.twist),
            damage_rate: g.damage_rate,
            damping: 0.0,
        };
        Bond::new(
            index as u64,
            [&fibers[a], &fibers[b]],
            [Vec3::Z * half[0], -Vec3::Z * half[1]],
            material,
        )?
        .with_strength(strength)
    }

    /// Common stretch of two strands lying side by side, if they do.
    fn touch(
        &self,
        fibers: &[Fiber],
        spans: &[(usize, Real, Real)],
        [a, b]: [usize; 2],
    ) -> Option<Touch> {
        let half = [a, b].map(|i| fibers[i].shape.vertices()[6].z);
        let axes = [a, b].map(|i| fibers[i].rest.rotation * Vec3::Z);
        let slope = axes[0].dot(axes[1]);
        let gap = fibers[b].rest.position - fibers[a].rest.position;
        if slope.abs() < 0.8 || gap.length() > half[0] + half[1] + 0.1 {
            return None;
        }
        let (centre, reach) = (gap.dot(axes[0]), half[1] * slope.abs());
        let (low, high) = (
            (centre - reach).max(-half[0]),
            (centre + reach).min(half[0]),
        );
        let overlap = high - low;
        if overlap < 0.12 * self.cell_length {
            return None;
        }
        let at = 0.5 * (low + high);
        let on_b = ((at - centre) / slope).clamp(-half[1], half[1]);
        let between = gap + axes[1] * on_b - axes[0] * at;
        let across = between - axes[0] * between.dot(axes[0]);
        let distance = across.length();
        let inner = 0.75_f64.sqrt();
        let radii = [(a, at / half[0]), (b, on_b / half[1])].map(|(i, s)| {
            let (r0, r1) = (spans[i].1, spans[i].2);
            r0 + (r1 - r0) * 0.5 * (s + 1.0)
        });
        let pitch = inner * (radii[0] + radii[1]);
        if distance > 1.3 * pitch || distance < 1e-9 {
            return None;
        }
        Some(Touch {
            cells: [a, b],
            at: [at, on_b],
            normal: across / distance,
            distance,
            overlap,
            radii,
            offset: centre,
        })
    }

    /// Bond along the common stretch of two strands. It stands for `weight` times its own shear.
    fn side_bond(
        &self,
        index: usize,
        fibers: &[Fiber],
        touch: &Touch,
        [weight, shear]: [Real; 2],
    ) -> Result<Bond> {
        let g = self.grain;
        let &Touch {
            cells: [a, b],
            at: [at, on_b],
            normal: n,
            distance,
            overlap,
            radii,
            ..
        } = touch;
        let inner = 0.75_f64.sqrt();
        let pitch = inner * (radii[0] + radii[1]);
        let width = 0.5 * (radii[0] + radii[1]);
        let area = overlap * width;
        let anchor = |i: usize, along: Real, side: Real, radius: Real| {
            let push = (0.5 * distance).min(0.98 * inner * radius);
            let local = fibers[i].rest.rotation.conjugate() * (n * side);
            Vec3::new(local.x, local.y, 0.0).normalize_or_zero() * push + Vec3::Z * along
        };
        let anchors = [
            anchor(a, at, 1.0, radii[0]),
            anchor(b, on_b, -1.0, radii[1]),
        ];
        let per_length = pitch / area;
        let factor = self.factor(index);
        let strength = Strength {
            normal: (fibers[a].rest.rotation.conjugate() * n).normalize(),
            tension: factor * g.splitting * area,
            compression: 1e30,
            shear: weight * factor * g.shear_strength * area,
            bending: factor * g.splitting * area * overlap / 6.0,
            twist: factor * g.shear_strength * area * overlap / 4.0,
        };
        let material = BondMaterial {
            translation: Vec3::new(
                per_length / g.young_across,
                per_length / g.young_across,
                1.0 / (weight * touch.slide(shear)),
            ),
            // Real strands twist and bend within the length of a cell and so stay flat against each
            // other. Between rigid cells only the width of the strip holds them parallel.
            rotation: Vec3::splat(pitch / (g.young_across * area * width * width / 12.0)),
            force_limit: Vec3::splat(strength.tension),
            torque_limit: Vec3::splat(strength.bending),
            damage_rate: g.damage_rate,
            damping: 0.0,
        };
        Bond::new(index as u64, [&fibers[a], &fibers[b]], anchors, material)?
            .with_strength(strength)
    }
}
