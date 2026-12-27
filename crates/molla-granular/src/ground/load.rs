//! How far a load on the surface reaches into the ground.

/// Distance from the middle of a load of `force` newtons inside which it adds
/// more than `share` of the ground's own vertical stress somewhere down to
/// `depth`. `unit_weight` is the weight of the ground, N/m^3. The stress is
/// that of a point load on an elastic half-space, `3 P z^3 / (2 pi R^5)`.
pub fn load_radius(force: f32, unit_weight: f32, depth: f32, share: f32) -> f32 {
    let a = 3.0 * force.max(0.0) / (2.0 * std::f32::consts::PI * share * unit_weight);
    let widest = (0.4 * a.powf(0.4)).powf(1.0 / 1.2);
    let z = widest.min(depth);
    (a.powf(0.4) * z.powf(0.8) - z * z).max(0.0).sqrt()
}

/// The same distance for a load of `force` newtons per metre along a line,
/// with the stress `2 q z^3 / (pi R^4)`.
pub fn line_load_radius(force: f32, unit_weight: f32, depth: f32, share: f32) -> f32 {
    let a = (2.0 * force.max(0.0) / (std::f32::consts::PI * share * unit_weight)).sqrt();
    let z = (0.5 * a).min(depth);
    (z * (a - z)).max(0.0).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    const WEIGHT: f32 = 16_677.0;

    /// Farthest distance at which `added(r, z)` still exceeds a tenth of the own stress.
    fn searched(added: impl Fn(f32, f32) -> f32, depth: f32) -> f32 {
        let mut far = 0.0f32;
        for i in 1..=200 {
            let z = depth * i as f32 / 200.0;
            for j in 0..4000 {
                let r = j as f32 * 1e-3;
                if added(r, z) > 0.1 * WEIGHT * z {
                    far = far.max(r);
                }
            }
        }
        far
    }

    #[test]
    fn radii_match_a_search_through_the_stress_field() {
        let pi = std::f32::consts::PI;
        for (force, depth) in [(300.0f32, 0.3f32), (2.0e4, 0.5), (50.0, 1.0)] {
            let point =
                |r: f32, z: f32| 3.0 * force * z.powi(3) / (2.0 * pi * (r * r + z * z).powf(2.5));
            let r = load_radius(force, WEIGHT, depth, 0.1);
            assert!((r - searched(point, depth)).abs() < 3e-3, "{force} N: {r}");
            let line = |r: f32, z: f32| 2.0 * force * z.powi(3) / (pi * (r * r + z * z).powi(2));
            let r = line_load_radius(force, WEIGHT, depth, 0.1);
            let want = searched(line, depth);
            assert!(
                want > 3.99 || (r - want).abs() < 3e-3,
                "{force} N/m: {r} {want}"
            );
        }
        assert_eq!(load_radius(0.0, WEIGHT, 0.5, 0.1), 0.0);
    }
}
