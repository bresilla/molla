//! Contacts of spheres and capsules with terrain of level columns.

use molla_geometry::block_field::{BlockContact, BlockField};
use molla_math::{Real, Vec3};

fn sphere(field: &BlockField, centre: Vec3, radius: Real, margin: Real) -> Vec<BlockContact> {
    let mut out = Vec::new();
    field.sphere(centre, radius, margin, &mut |c| out.push(c));
    out
}

fn capsule(field: &BlockField, a: Vec3, b: Vec3, radius: Real, margin: Real) -> Vec<BlockContact> {
    let mut out = Vec::new();
    field.capsule(a, b, radius, margin, &mut |c| out.push(c));
    out
}

/// One step of height 0.15 at x = 0, on columns of 0.1.
fn step() -> BlockField {
    let heights = (0..400)
        .map(|k| if k % 20 >= 10 { 0.15 } else { 0.0 })
        .collect();
    BlockField::new(20, 20, 0.1, [-1.0, -1.0], heights).unwrap()
}

/// Repeatable numbers in 0..1.
fn numbers(seed: u64) -> impl FnMut() -> Real {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as Real / (1_u64 << 31) as Real
    }
}

/// Uneven columns between 0 and 0.4.
fn rubble() -> BlockField {
    let mut next = numbers(7);
    let heights = (0..144).map(|_| (next() * 5.0).floor() * 0.1).collect();
    BlockField::new(12, 12, 0.25, [-1.5, -1.5], heights).unwrap()
}

/// Distance from `p`, outside the terrain, to the nearest column.
fn gap(field: &BlockField, p: Vec3) -> Real {
    let (i, j) = field.column(p.x, p.z);
    let mut best = Real::INFINITY;
    for dj in -4..=4 {
        for di in -4..=4 {
            let x0 = field.origin()[0] + (i + di) as Real * field.cell();
            let z0 = field.origin()[1] + (j + dj) as Real * field.cell();
            let q = Vec3::new(
                p.x.clamp(x0, x0 + field.cell()),
                p.y.min(field.top(i + di, j + dj)),
                p.z.clamp(z0, z0 + field.cell()),
            );
            best = best.min(p.distance(q));
        }
    }
    best
}

#[test]
fn level_columns_form_one_seamless_surface() {
    let field = BlockField::new(20, 20, 0.1, [-1.0, -1.0], vec![0.3; 400]).unwrap();
    for k in 0..200 {
        let at = Vec3::new(-0.7 + 0.007 * k as Real, 0.317, 0.6 - 0.005 * k as Real);
        let found = sphere(&field, at, 0.02, 0.0);
        assert_eq!(found.len(), 1, "{at}");
        assert_eq!(found[0].normal, Vec3::Y);
        assert!((found[0].separation + 0.003).abs() < 1e-12);
        assert!((found[0].point.y - 0.2985).abs() < 1e-12);
        let found = capsule(&field, at, at + Vec3::new(0.21, 0.0, 0.05), 0.02, 0.0);
        assert_eq!(found.len(), 2, "{at}");
        assert!(found.iter().all(|c| c.normal == Vec3::Y));
    }
    let high = Vec3::new(0.0, 0.33, 0.0);
    assert!(sphere(&field, high, 0.02, 0.005).is_empty());
    assert_eq!(sphere(&field, high, 0.02, 0.011).len(), 1);
}

#[test]
fn a_ball_in_the_corner_of_a_step_meets_tread_and_riser() {
    let found = sphere(&step(), Vec3::new(-0.019, 0.018, 0.033), 0.02, 0.0);
    assert_eq!(found.len(), 2);
    let tread = found.iter().find(|c| c.normal == Vec3::Y).unwrap();
    let riser = found.iter().find(|c| c.normal == -Vec3::X).unwrap();
    assert!((tread.separation + 0.002).abs() < 1e-12);
    assert!((riser.separation + 0.001).abs() < 1e-12);
}

#[test]
fn a_ball_inside_a_step_leaves_by_the_nearest_open_face() {
    let field = step();
    let found = sphere(&field, Vec3::new(0.004, 0.10, 0.03), 0.02, 0.0);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].normal, -Vec3::X);
    assert!((found[0].separation + 0.024).abs() < 1e-12);
    let found = sphere(&field, Vec3::new(0.104, 0.145, 0.03), 0.02, 0.0);
    assert_eq!(found[0].normal, Vec3::Y);
    assert!((found[0].separation + 0.025).abs() < 1e-12);
}

#[test]
fn a_sole_across_the_nose_of_a_step_rests_on_it() {
    let field = step();
    let (heel, toe) = (Vec3::new(-0.12, 0.12, 0.02), Vec3::new(0.08, 0.20, 0.02));
    let found = capsule(&field, heel, toe, 0.025, 0.0);
    assert_eq!(found.len(), 1);
    let along = (toe - heel).normalize();
    let up = Vec3::new(-along.y, along.x, 0.0);
    let height = (heel - Vec3::new(0.0, 0.15, 0.02)).dot(up);
    assert!(found[0].normal.distance(up) < 1e-12);
    assert!((found[0].separation - (height - 0.025)).abs() < 1e-12);
}

#[test]
fn nearest_contact_is_the_distance_to_the_columns() {
    let field = rubble();
    let mut next = numbers(3);
    let (mut spheres, mut capsules) = (0, 0);
    for _ in 0..40_000 {
        let mut place = || {
            let (x, z) = (1.8 * next() - 0.9, 1.8 * next() - 0.9);
            Vec3::new(x, 0.55 * next(), z)
        };
        let a = place();
        let b = a + (place() - a) * 0.3;
        let clear = |p: Vec3| p.y > field.height(p.x, p.z);
        let nearest = |found: &[BlockContact]| {
            found
                .iter()
                .map(|c| c.separation)
                .fold(Real::INFINITY, Real::min)
        };
        if clear(a) {
            let found = sphere(&field, a, 0.05, 0.05);
            let want = gap(&field, a) - 0.05;
            if want < 0.05 - 1e-9 {
                spheres += 1;
                assert!(
                    (nearest(&found) - want).abs() < 1e-9,
                    "{a}: {found:?} {want}"
                );
            } else {
                assert!(nearest(&found) > 0.05 - 1e-9);
            }
        }
        let inner = |k: usize| a + (b - a) * (k as Real / 400.0);
        if (0..=400).all(|k| clear(inner(k))) {
            let want = (0..=400)
                .map(|k| gap(&field, inner(k)))
                .fold(Real::INFINITY, Real::min);
            let found = capsule(&field, a, b, 0.05, 0.05);
            if (0.002..0.0999).contains(&want) {
                capsules += 1;
                let error = nearest(&found) - (want - 0.05);
                assert!((-2e-3..1e-6).contains(&error), "{a} {b}: {found:?} {want}");
            }
        }
    }
    assert!(spheres > 5_000 && capsules > 1_000, "{spheres} {capsules}");
}

/// A sole pressed down by its weight and pushed along at an even speed, by explicit steps.
#[test]
fn a_sole_slides_over_level_seams_without_catching() {
    let field = BlockField::new(40, 40, 0.1, [-2.0, -2.0], vec![0.0; 1600]).unwrap();
    for turn in [0.0_f64, 0.3, 0.8, 1.57] {
        let along = Vec3::new(turn.cos(), 0.0, -turn.sin());
        let (mut place, mut speed) = (Vec3::new(-0.8, 0.0245, 0.0), Vec3::X * 0.6);
        for _ in 0..8000 {
            let mut force = Vec3::ZERO;
            for z in [-0.02, 0.02] {
                let side = along.cross(Vec3::Y) * z;
                let (a, b) = (place + side - along * 0.09, place + side + along * 0.09);
                field.capsule(a, b, 0.025, 0.0, &mut |c| {
                    force += c.normal * (-2.0e5 * c.separation);
                });
            }
            speed += (force / 5.0 - Vec3::Y * (9.81 + 20.0 * speed.y)) * 2.0e-4;
            place += speed * 2.0e-4;
        }
        assert!(
            (speed.x - 0.6).abs() < 1e-12 && speed.z == 0.0,
            "{turn}: {speed}"
        );
        assert!((place.x - 0.16).abs() < 1e-9, "{place}");
        assert!((0.0245..0.025).contains(&place.y), "{place}");
    }
}

#[test]
fn a_foot_pressed_against_a_riser_is_pushed_straight_back() {
    let field = step();
    for depth in [0.001, 0.010, 0.030] {
        let toe = Vec3::new(-0.025 + depth, 0.08, 0.013);
        let found = capsule(&field, toe - Vec3::X * 0.18, toe, 0.025, 0.0);
        assert_eq!(found.len(), 1, "{depth}");
        assert!(found[0].normal.distance(-Vec3::X) < 1e-12);
        assert!((found[0].separation + depth).abs() < 1e-12);
    }
}

#[test]
fn a_foot_half_on_a_step_is_held_up_from_the_step_alone() {
    let (heel, toe) = (Vec3::new(-0.09, 0.174, 0.02), Vec3::new(0.09, 0.174, 0.02));
    let found = capsule(&step(), heel, toe, 0.025, 0.0);
    assert_eq!(found.len(), 2);
    for c in &found {
        assert!(c.normal.distance(Vec3::Y) < 1e-12, "{c:?}");
        assert!((c.separation + 0.001).abs() < 1e-12 && c.point.x > -1e-12);
    }
}

#[test]
fn unsound_fields_are_refused() {
    assert!(BlockField::new(2, 2, 0.1, [0.0; 2], vec![0.0; 3]).is_err());
    assert!(BlockField::new(1, 1, 0.0, [0.0; 2], vec![0.0]).is_err());
    assert!(BlockField::new(1, 1, 0.1, [0.0; 2], vec![Real::NAN]).is_err());
}
