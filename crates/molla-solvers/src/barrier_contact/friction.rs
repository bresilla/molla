//! Coulomb coefficients of barrier contacts: every shell vertex and every obstacle belongs to a
//! friction group, and a contact takes the kinetic coefficient of its two groups.

use crate::core::{Error, Result};
use crate::math::Real;

/// Kinetic Coulomb coefficients between friction groups. The default has no groups and no
/// friction.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BarrierFriction {
    /// Number of groups.
    pub groups: usize,
    /// Coefficient of each group pair, row-major `groups × groups` and symmetric.
    pub mu: Vec<Real>,
    /// Group of each shell vertex; empty puts every vertex in group 0.
    pub vertex_groups: Vec<u32>,
    /// Group of each obstacle; empty puts every obstacle in group 0.
    pub obstacle_groups: Vec<u32>,
}

impl BarrierFriction {
    /// One coefficient for every contact.
    #[must_use]
    pub fn uniform(mu: Real) -> Self {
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

    pub(crate) fn vertex(&self, v: usize) -> u32 {
        self.vertex_groups.get(v).copied().unwrap_or(0)
    }

    pub(crate) fn obstacle(&self, o: usize) -> u32 {
        self.obstacle_groups.get(o).copied().unwrap_or(0)
    }

    /// Coefficient between groups `a` and `b`.
    pub(crate) fn between(&self, a: u32, b: u32) -> Real {
        if self.groups == 0 {
            return 0.0;
        }
        self.mu[a as usize * self.groups + b as usize]
    }

    /// Checks the table and that it covers `vertices` shell vertices and `obstacles`.
    pub fn validate(&self, vertices: usize, obstacles: usize) -> Result<()> {
        let fail = |detail: &str| Err(Error::Solver(format!("barrier friction: {detail}")));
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_pick_their_coefficient_and_bad_tables_are_refused() {
        let friction = BarrierFriction {
            groups: 2,
            mu: vec![0.0, 0.5, 0.5, 0.2],
            vertex_groups: vec![0, 1, 1],
            obstacle_groups: vec![1],
        };
        friction.validate(3, 1).unwrap();
        assert_eq!(
            friction.between(friction.vertex(0), friction.obstacle(0)),
            0.5
        );
        assert_eq!(
            friction.between(friction.vertex(1), friction.vertex(2)),
            0.2
        );
        assert!(friction.any());
        assert!(!BarrierFriction::default().any());
        assert_eq!(BarrierFriction::uniform(0.3).between(0, 0), 0.3);
        BarrierFriction::uniform(0.3).validate(5, 2).unwrap();
        let bad = [
            BarrierFriction {
                mu: vec![0.0, 0.5, 0.4, 0.2],
                ..friction.clone()
            },
            BarrierFriction {
                mu: vec![0.0, 0.5, 0.5, -0.1],
                ..friction.clone()
            },
            BarrierFriction {
                mu: vec![0.0; 3],
                ..friction.clone()
            },
            BarrierFriction {
                vertex_groups: vec![0, 2, 1],
                ..friction.clone()
            },
            BarrierFriction {
                obstacle_groups: vec![0, 1],
                ..friction.clone()
            },
            BarrierFriction::uniform(Real::NAN),
        ];
        for table in bad {
            assert!(table.validate(3, 1).is_err(), "{table:?} passed");
        }
    }
}
