//! Neighbouring triangles that meet a shape at one place give one contact there, and two only
//! when they push in different directions.

use molla_core::BodyId;
use molla_geometry::{ContactManifold, ShapePair, pair_contact};
use molla_math::{Quat, Real, Transform, Vec3};
use molla_sim::{Heightfield, Model, ModelBuilder, TriMesh};
use std::f64::consts::{FRAC_PI_2, TAU};

/// Slope of both sides of the crest and of the groove.
const SLOPE: Real = 0.24;
/// Poses per test, and small moves about each.
const POSES: usize = 400;
const MOVES: usize = 12;
/// Longest small move, as a share of the body's size.
const MOVE: Real = 1e-8;

struct Dice(u64);

impl Dice {
    fn within(&mut self, reach: Real) -> Real {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        reach * (2.0 * (self.0 >> 11) as Real / (1u64 << 53) as Real - 1.0)
    }
}

/// Terrain with cells of half a `radius` that falls off on both sides of the line x = 0.
fn crest(b: &mut ModelBuilder, radius: Real) {
    let cell = 0.5 * radius;
    let heights = (0..81).map(|k| -SLOPE * cell * ((k % 9) as Real - 4.0).abs());
    let field = b.add_heightfield(Heightfield {
        nx: 9,
        nz: 9,
        cell_size: cell,
        cell_size_z: cell,
        origin: Vec3::new(-4.0 * cell, 0.0, -4.0 * cell),
        heights: heights.collect(),
    });
    b.add_shape_heightfield(BodyId::NONE, field, Transform::IDENTITY)
        .unwrap();
}

/// The same surface as a mesh.
fn crest_mesh(b: &mut ModelBuilder, radius: Real) {
    let cell = 0.5 * radius;
    let vertices = (0..81).map(|k| {
        let [x, z] = [k % 9, k / 9].map(|n| n as Real - 4.0);
        Vec3::new(x, -SLOPE * x.abs(), z) * cell
    });
    let mut indices = Vec::new();
    for j in 0..8 {
        for i in 0..8 {
            let at = |i: u32, j: u32| 9 * j + i;
            indices.push([at(i, j), at(i, j + 1), at(i + 1, j)]);
            indices.push([at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)]);
        }
    }
    let mesh = b.add_mesh(TriMesh {
        vertices: vertices.collect(),
        indices,
    });
    b.add_shape_trimesh(BodyId::NONE, mesh, Transform::IDENTITY)
        .unwrap();
}

fn contacts(model: &Model, pair: ShapePair) -> Vec<ContactManifold> {
    let mut out = Vec::new();
    pair_contact(model, &model.state().unwrap(), pair, 0.5, 0.0, &mut out);
    out
}

/// Poses, of `POSES`, in which moves of up to `MOVE` change how many contacts a wheel of `radius`
/// on the crest has or how deep they are together, by more than 1 %.
fn restless(radius: Real, ground: fn(&mut ModelBuilder, Real)) -> usize {
    let mut dice = Dice(7);
    let lay = Quat::from_rotation_x(FRAC_PI_2);
    let mut restless = 0;
    for _ in 0..POSES {
        let lean = dice.within(0.15);
        let turn =
            Quat::from_rotation_x(dice.within(0.02)) * Quat::from_rotation_y(dice.within(0.02));
        let up = Vec3::new(lean.sin(), lean.cos(), 0.0);
        let at = up * (0.994 * radius) + Vec3::Z * dice.within(0.4 * radius);
        let mut seen: Option<(usize, Real)> = None;
        let mut changed = false;
        for _ in 0..MOVES {
            let step = Vec3::new(dice.within(1.0), dice.within(1.0), dice.within(1.0));
            let mut b = ModelBuilder::new();
            ground(&mut b, radius);
            let pose = Transform::new(at + step * MOVE * radius, turn * lay);
            b.add_shape_cylinder(BodyId::NONE, 0.25 * radius, radius, pose)
                .unwrap();
            let model = b.build().unwrap();
            let found = contacts(&model, ShapePair { a: 0, b: 1 });
            let depth: Real = found.iter().map(|c| c.depth).sum();
            let (count, first) = *seen.get_or_insert((found.len(), depth));
            changed |= count != found.len() || (depth - first).abs() > 0.01 * first.abs();
        }
        assert!(seen.is_some_and(|(count, _)| count > 0));
        restless += usize::from(changed);
    }
    restless
}

#[test]
fn a_wheel_on_a_terrain_edge_keeps_its_contacts_through_tiny_moves() {
    assert_eq!(restless(0.12, crest), 0);
}

#[test]
fn a_wheel_on_a_mesh_edge_keeps_its_contacts_through_tiny_moves() {
    assert_eq!(restless(0.12, crest_mesh), 0);
}

#[test]
fn a_wheel_of_a_millimetre_on_a_mesh_edge_keeps_its_contacts_through_tiny_moves() {
    assert_eq!(restless(1e-3, crest_mesh), 0);
}

/// The lowest edge of a bar lies in the bottom of a groove: both walls carry it at the same
/// places, one leaning each way.
#[test]
fn a_bar_in_a_groove_is_carried_by_both_walls() {
    for radius in [0.12, 1e-3] {
        for slope in [0.5, 0.1, 1e-3] {
            let mut b = ModelBuilder::new();
            let long = 4.0 * radius;
            let wall = |side: Real| {
                let out = Vec3::new(side * long, slope * long, 0.0);
                let ends = [-Vec3::Z * long, Vec3::Z * long];
                if side > 0.0 {
                    [ends[0], ends[1], out]
                } else {
                    [ends[1], ends[0], out]
                }
            };
            let vertices = [-1.0, 1.0].into_iter().flat_map(wall).collect();
            let mesh = b.add_mesh(TriMesh {
                vertices,
                indices: vec![[0, 1, 2], [3, 4, 5]],
            });
            b.add_shape_trimesh(BodyId::NONE, mesh, Transform::IDENTITY)
                .unwrap();
            let up = Vec3::Y * radius * (Real::sqrt(2.0) - 1e-6);
            let pose = Transform::new(up, Quat::from_rotation_z(TAU / 8.0));
            let half = Vec3::new(radius, radius, 0.5 * radius);
            b.add_shape_box(BodyId::NONE, half, pose).unwrap();
            let model = b.build().unwrap();
            let found = contacts(&model, ShapePair { a: 0, b: 1 });
            for side in [-1.0, 1.0] {
                let lean = |c: &&ContactManifold| side * c.normal.x > 1e-4;
                assert_eq!(
                    found.iter().filter(lean).count(),
                    2,
                    "size {radius} slope {slope} side {side}: {found:?}"
                );
            }
        }
    }
}
