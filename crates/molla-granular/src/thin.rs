//! Thin blades: sand on either face of a flat body keeps apart although the body is thinner
//! than a grid cell.

use glam::{Quat, Vec3};

use crate::collider::{Collider, ColliderShape};

/// Blades a grain can be marked against at once.
pub(crate) const MARKS: usize = 4;

/// The blades within reach of a grain and the face of each it is on: per blade
/// `2 (index + 1) + side`, 0 where unused.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sides([u16; MARKS]);

impl Sides {
    /// Sign of the face of blade `index` the grain is on, if it is marked.
    pub fn of(self, index: usize) -> Option<f32> {
        self.0
            .iter()
            .find(|&&m| m != 0 && usize::from(m >> 1) == index + 1)
            .map(|m| if m & 1 == 1 { 1.0 } else { -1.0 })
    }

    pub fn is_empty(self) -> bool {
        self.0 == [0; MARKS]
    }
}

/// A thin box at one instant.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Blade {
    pub index: usize,
    centre: Vec3,
    q: Quat,
    half: Vec3,
    /// Local axis across the blade.
    axis: usize,
    collider: Collider,
}

fn sign(x: f32) -> f32 {
    if x >= 0.0 { 1.0 } else { -1.0 }
}

impl Blade {
    /// Collider `index` after moving for `time`, or `None` when it is not a thin box.
    pub fn at(index: usize, collider: &Collider, time: f32) -> Option<Self> {
        let ColliderShape::Box { half_extents } = collider.shape else {
            return None;
        };
        if !collider.thin {
            return None;
        }
        let half = Vec3::from(half_extents);
        let axis = (0..3).min_by(|&a, &b| half[a].total_cmp(&half[b]))?;
        let spin = Quat::from_scaled_axis(Vec3::from(collider.angular_velocity) * time);
        let centre = Vec3::from(collider.position) + Vec3::from(collider.linear_velocity) * time;
        let q = spin * Quat::from_array(collider.rotation).normalize();
        let mut moved = *collider;
        moved.position = centre.to_array();
        moved.rotation = q.to_array();
        Some(Self {
            index,
            centre,
            q,
            half,
            axis,
            collider: moved,
        })
    }

    fn local(&self, x: Vec3) -> Vec3 {
        self.q.inverse() * (x - self.centre)
    }

    /// Whether the local point lies over a face, short of the blade's edges.
    fn over(&self, l: Vec3) -> bool {
        (0..3).all(|a| a == self.axis || l[a].abs() <= self.half[a])
    }

    /// Outward normal of the face on `side`.
    pub fn normal(&self, side: f32) -> Vec3 {
        let mut n = Vec3::ZERO;
        n[self.axis] = side;
        self.q * n
    }

    pub fn velocity_at(&self, x: Vec3) -> Vec3 {
        self.collider.velocity_at(x)
    }

    pub fn friction(&self) -> f32 {
        self.collider.friction
    }

    /// Distance of `x` from the middle plane when a grid node there is cut off from a grain on
    /// `side`: it lies over the other face.
    pub fn cuts(&self, side: f32, x: Vec3) -> Option<f32> {
        let l = self.local(x);
        (self.over(l) && sign(l[self.axis]) != side).then(|| l[self.axis].abs())
    }

    /// Normal of the face a grid node belongs to that lies inside the blade or at most `margin`
    /// above the face, so that a grain on it finds at least half of its weight on held nodes.
    pub fn holds(&self, x: Vec3, margin: f32) -> Option<Vec3> {
        let l = self.local(x);
        (self.over(l) && l[self.axis].abs() <= self.half[self.axis] + margin)
            .then(|| self.normal(sign(l[self.axis])))
    }

    /// Where a grain on `side` that moved from `start` to `end` while the blade moved from `self`
    /// to `after` is put back, or `None` when it stayed on its face or went round an edge.
    pub fn put_back(&self, after: &Blade, side: f32, start: Vec3, end: Vec3) -> Option<Vec3> {
        let a = self.axis;
        let (l0, l1) = (self.local(start), after.local(end));
        let (d0, d1) = (side * l0[a], side * l1[a]);
        if d1 >= self.half[a] {
            return None;
        }
        let crossing = if d0 > 0.0 && d1 < 0.0 {
            l0.lerp(l1, d0 / (d0 - d1))
        } else {
            l1
        };
        if !self.over(crossing) {
            return None;
        }
        let mut l = l1;
        l[a] = side * self.half[a];
        Some(after.q * l + after.centre)
    }
}

/// Marks of a grain at `x` that carried `old`: over a face a mark stays, past an edge the side is
/// read anew. A grain in reach of more than [`MARKS`] blades keeps the nearest.
pub(crate) fn mark(blades: &[Blade], old: Sides, x: Vec3, dx: f32) -> Sides {
    let reach = 2.6 * dx;
    let mut near: Vec<(f32, u16)> = blades
        .iter()
        .filter_map(|b| {
            let l = b.local(x);
            if (0..3).any(|a| l[a].abs() > b.half[a] + reach) {
                return None;
            }
            let here = sign(l[b.axis]);
            let side = if b.over(l) {
                old.of(b.index).unwrap_or(here)
            } else {
                here
            };
            let bits = 2 * (b.index as u16 + 1) + u16::from(side > 0.0);
            Some((l[b.axis].abs(), bits))
        })
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut sides = Sides::default();
    for (slot, (_, bits)) in sides.0.iter_mut().zip(near) {
        *slot = bits;
    }
    sides
}

/// The blade that cuts a grid node at `x` off from a grain marked `sides`, nearest first, with
/// the grain's side of it.
pub(crate) fn cut(blades: &[Blade], sides: Sides, x: Vec3) -> Option<(&Blade, f32)> {
    blades
        .iter()
        .filter_map(|b| {
            let side = sides.of(b.index)?;
            Some((b.cuts(side, x)?, b, side))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, b, side)| (b, side))
}

/// Mean offset, by stencil weight, of the nodes each blade cuts off from a grain at `x`. The
/// grain's stress pushes all of them alike with it: the same traction as node by node, without
/// the sideways spread that only neighbouring grains would balance.
pub(crate) fn cut_arms(
    blades: &[Blade],
    sides: Sides,
    x: Vec3,
    w: [Vec3; 3],
    fx: Vec3,
    dx: f32,
) -> Vec<(usize, Vec3)> {
    let mut sums: Vec<(usize, f32, Vec3)> = Vec::new();
    if sides.is_empty() {
        return Vec::new();
    }
    for n in 0..27 {
        let (i, j, k) = (n / 9, (n / 3) % 3, n % 3);
        let arm = (Vec3::new(i as f32, j as f32, k as f32) - fx) * dx;
        let Some((b, _)) = cut(blades, sides, x + arm) else {
            continue;
        };
        let weight = w[i].x * w[j].y * w[k].z;
        match sums.iter_mut().find(|s| s.0 == b.index) {
            Some(s) => {
                s.1 += weight;
                s.2 += weight * arm;
            }
            None => sums.push((b.index, weight, weight * arm)),
        }
    }
    sums.iter()
        .filter(|s| s.1 > 0.0)
        .map(|s| (s.0, s.2 / s.1))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const DX: f32 = 0.02;

    fn blade(velocity: [f32; 3]) -> Collider {
        Collider::new(
            ColliderShape::Box {
                half_extents: [0.004, 0.1, 0.1],
            },
            [0.0; 3],
        )
        .with_velocity(velocity, [0.0; 3])
        .with_thin(true)
    }

    #[test]
    fn only_thin_boxes_make_blades() {
        assert!(Blade::at(0, &blade([0.0; 3]), 0.0).is_some());
        assert!(Blade::at(0, &blade([0.0; 3]).with_thin(false), 0.0).is_none());
        let ball = Collider::new(ColliderShape::Sphere { radius: 0.1 }, [0.0; 3]).with_thin(true);
        assert!(Blade::at(0, &ball, 0.0).is_none());
    }

    #[test]
    fn a_mark_stays_over_a_face_and_is_read_anew_past_an_edge() {
        let b = [Blade::at(3, &blade([0.0; 3]), 0.0).unwrap()];
        let right = mark(&b, Sides::default(), Vec3::X * 0.01, DX);
        assert_eq!(right.of(3), Some(1.0));
        assert_eq!(right.of(2), None);
        assert_eq!(mark(&b, right, Vec3::X * -0.01, DX), right);
        let past = Vec3::new(-0.01, 0.11, 0.0);
        assert_eq!(mark(&b, right, past, DX).of(3), Some(-1.0));
        assert!(mark(&b, right, Vec3::X * 0.06, DX).is_empty());
    }

    #[test]
    fn nodes_over_the_other_face_are_cut_and_those_past_the_edge_are_not() {
        let b = [Blade::at(0, &blade([0.0; 3]), 0.0).unwrap()];
        let sides = mark(&b, Sides::default(), Vec3::X * 0.01, DX);
        assert!(cut(&b, sides, Vec3::X * -0.01).is_some_and(|(_, side)| side == 1.0));
        assert!(cut(&b, sides, Vec3::X * 0.02).is_none());
        assert!(cut(&b, sides, Vec3::new(-0.01, 0.12, 0.0)).is_none());
        assert!(cut(&b, Sides::default(), Vec3::X * -0.01).is_none());
    }

    #[test]
    fn a_grain_that_crosses_a_moving_blade_returns_to_its_face() {
        let c = blade([6.0, 0.0, 0.0]);
        let dt = 1e-3;
        let (b0, b1) = (
            Blade::at(0, &c, 0.0).unwrap(),
            Blade::at(0, &c, dt).unwrap(),
        );
        let start = Vec3::X * 0.0045;
        let back = b0.put_back(&b1, 1.0, start, start).unwrap();
        assert!((back - Vec3::X * 0.01).length() < 1e-6, "{back}");
        assert_eq!(b0.put_back(&b1, 1.0, start, Vec3::X * 0.02), None);
        let round = Vec3::new(0.02, 0.101, 0.0);
        assert_eq!(b0.put_back(&b1, 1.0, round, round - Vec3::X * 0.04), None);
    }
}
