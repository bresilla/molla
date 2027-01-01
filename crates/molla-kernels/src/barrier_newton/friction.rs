//! Coulomb coefficients of GPU barrier contacts, a mirror of the CPU oracle's friction groups.

use molla_core::{Error, Result};

/// Kinetic Coulomb coefficients between friction groups. The default has no groups and no
/// friction.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BarrierGpuFriction {
    /// Number of groups.
    pub groups: usize,
    /// Coefficient of each group pair, row-major `groups × groups` and symmetric.
    pub mu: Vec<f32>,
    /// Group of each vertex; empty puts every vertex in group 0.
    pub vertex_groups: Vec<u32>,
    /// Group of each obstacle; empty puts every obstacle in group 0.
    pub obstacle_groups: Vec<u32>,
}

impl BarrierGpuFriction {
    /// One coefficient for every contact.
    #[must_use]
    pub fn uniform(mu: f32) -> Self {
        Self {
            groups: 1,
            mu: vec![mu],
            ..Self::default()
        }
    }

    /// Whether any group pair has friction.
    #[must_use]
    pub fn any(&self) -> bool {
        self.mu.iter().any(|&mu| mu > 0.0)
    }

    /// Checks the table and that it covers `vertices` and `obstacles`.
    pub fn validate(&self, vertices: usize, obstacles: usize) -> Result<()> {
        let fail = |detail: &str| Err(Error::Solver(format!("barrier_newton friction: {detail}")));
        if self.groups.checked_mul(self.groups) != Some(self.mu.len()) {
            return fail("the table must hold groups × groups coefficients");
        }
        if self.mu.iter().any(|mu| !mu.is_finite() || *mu < 0.0) {
            return fail("coefficients must be finite and >= 0");
        }
        let g = self.groups;
        if (0..g).any(|a| (0..a).any(|b| self.mu[a * g + b] != self.mu[b * g + a])) {
            return fail("the table must be symmetric");
        }
        for (name, ids, count) in [
            ("vertex", &self.vertex_groups, vertices),
            ("obstacle", &self.obstacle_groups, obstacles),
        ] {
            if !ids.is_empty() && ids.len() != count {
                return fail(&format!("{name} groups must cover every {name}"));
            }
            if ids.iter().any(|&id| id as usize >= g) {
                return fail(&format!("{name} group out of range"));
            }
        }
        Ok(())
    }

    /// The shader's layout: the group count, the table as `f32` bits, then the group of every
    /// vertex and of every obstacle.
    pub(super) fn packed(&self, vertices: usize, obstacles: usize) -> Vec<u32> {
        let mut words = Vec::with_capacity(1 + self.mu.len() + vertices + obstacles);
        words.push(self.groups as u32);
        words.extend(self.mu.iter().map(|mu| mu.to_bits()));
        for (ids, count) in [
            (&self.vertex_groups, vertices),
            (&self.obstacle_groups, obstacles),
        ] {
            if ids.is_empty() {
                words.extend(std::iter::repeat_n(0, count));
            } else {
                words.extend_from_slice(ids);
            }
        }
        words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_packs_after_its_group_count_and_bad_tables_are_refused() {
        let friction = BarrierGpuFriction {
            groups: 2,
            mu: vec![0.0, 0.5, 0.5, 0.25],
            vertex_groups: vec![1, 0],
            obstacle_groups: Vec::new(),
        };
        friction.validate(2, 3).unwrap();
        assert_eq!(
            friction.packed(2, 3),
            vec![
                2,
                0,
                0.5f32.to_bits(),
                0.5f32.to_bits(),
                0.25f32.to_bits(),
                1,
                0,
                0,
                0,
                0
            ]
        );
        assert!(
            BarrierGpuFriction::uniform(f32::NAN)
                .validate(1, 1)
                .is_err()
        );
        assert!(
            BarrierGpuFriction {
                mu: vec![0.0, 0.5, 0.4, 0.25],
                ..friction.clone()
            }
            .validate(2, 3)
            .is_err()
        );
        assert!(
            BarrierGpuFriction {
                vertex_groups: vec![2, 0],
                ..friction
            }
            .validate(2, 3)
            .is_err()
        );
    }
}
