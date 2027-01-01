//! Work of the contact forces, added up over the solver's small steps.

use super::Result;
use molla_math::{SpatialVector, Vec3};
use molla_sim::runtime::BodyHandle;
use molla_solvers::penalty_contact::ContactForce;
use molla_solvers::rigid_world::RigidWorld;

/// Centre of mass and motion of the followed bodies at the start of every small step of one step, and
/// at its end.
#[derive(Clone, Debug, Default)]
pub struct SmallSteps {
    bodies: Vec<BodyHandle>,
    at: Vec<Vec<(Vec3, SpatialVector)>>,
}

/// One contact point in one small step.
pub struct Touch {
    pub bodies: [Option<BodyHandle>; 2],
    /// Velocity of the second collider's surface over the first one's.
    pub slip: Vec3,
    pub contact: ContactForce,
}

impl Touch {
    /// Energy that the contact takes out of the motion (J).
    pub fn loss(&self) -> f64 {
        -self.contact.force_on_b.dot(self.slip) * self.contact.sample_dt
    }
}

impl SmallSteps {
    /// Steps `world` by `h` and keeps how `bodies` move meanwhile.
    pub fn take(world: &mut RigidWorld, bodies: &[BodyHandle], h: f64) -> Result<Self> {
        let mut parts = Vec::with_capacity(bodies.len());
        for &body in bodies {
            let index = world.scene.body_index(body).ok_or("no such body")?.index();
            parts.push((index, world.scene.body_mass_properties(body)?.local_com));
        }
        let mut at = Vec::new();
        world.step_with_forces(
            h,
            |_, _| false,
            |_, state, _, _| {
                let (poses, motions) = (state.body_q.host()?, state.body_qd.host()?);
                let now = parts
                    .iter()
                    .map(|&(i, com)| (poses[i].transform_point(com), motions[i]));
                at.push(now.collect());
                Ok(())
            },
        )?;
        let mut end = Vec::with_capacity(bodies.len());
        for &body in bodies {
            let motion = world.scene.body_velocity(body)?;
            end.push((world.scene.body_world_com(body)?, motion));
        }
        at.push(end);
        Ok(Self {
            bodies: bodies.to_vec(),
            at,
        })
    }

    /// Whether the contacts of the last step can be told apart by small step.
    pub fn splits(&self, world: &RigidWorld) -> bool {
        let contacts = world.solver.contact_forces();
        let pairs: Vec<_> = contacts.iter().map(|c| c.colliders).collect();
        small_steps(&pairs, self.at.len().saturating_sub(1).max(1)).is_some()
    }

    /// Every contact point of the step with the slip at it. Contacts that cannot be told apart by
    /// small step are shared out evenly.
    pub fn touches(&self, world: &RigidWorld) -> Vec<Touch> {
        let contacts = world.solver.contact_forces();
        let count = self.at.len().saturating_sub(1).max(1);
        let pairs: Vec<_> = contacts.iter().map(|c| c.colliders).collect();
        let all = contacts.len().max(1);
        let small = small_steps(&pairs, count)
            .unwrap_or_else(|| (0..contacts.len()).map(|i| i * count / all).collect());
        let each = contacts.iter().zip(small).map(|(contact, k)| {
            let bodies = contact
                .bodies
                .map(|b| b.and_then(|b| world.scene.body_handle(b)));
            let mut slip = Vec3::ZERO;
            for (body, sign) in bodies.iter().zip([-1.0, 1.0]) {
                let place = self.bodies.iter().position(|b| Some(*b) == *body);
                let Some(place) = place else { continue };
                let (centre, old) = self.at[k][place];
                let (_, new) = self.at[k + 1][place];
                let turn = (old.angular + new.angular) * 0.5;
                let mean = (old.linear + new.linear) * 0.5;
                slip += (mean + turn.cross(contact.point - centre)) * sign;
            }
            Touch {
                bodies,
                slip,
                contact: contact.clone(),
            }
        });
        each.collect()
    }
}

/// Small step of every contact, from the collider pairs in the solver's order. The contacts of one
/// small step follow those of the other, so a new one begins where a pair comes round again. `None`
/// when that does not give `count` small steps.
fn small_steps<P: PartialEq + Copy>(pairs: &[P], count: usize) -> Option<Vec<usize>> {
    let mut out = Vec::with_capacity(pairs.len());
    let mut seen: Vec<P> = Vec::new();
    let mut k = 0;
    for pair in pairs {
        if seen.last() != Some(pair) {
            if seen.contains(pair) {
                seen.clear();
                k += 1;
            }
            seen.push(*pair);
        }
        out.push(k);
    }
    (pairs.is_empty() || k + 1 == count).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::small_steps;

    #[test]
    fn small_steps_begin_where_a_pair_comes_round_again() {
        let whole = small_steps(&["a", "a", "b", "a", "a", "b"], 2);
        assert_eq!(whole, Some(vec![0, 0, 0, 1, 1, 1]));
        let lifted = small_steps(&["a", "b", "c", "b", "c"], 2);
        assert_eq!(lifted, Some(vec![0, 0, 0, 1, 1]));
        assert_eq!(small_steps(&["a", "a", "a", "a"], 2), None);
        assert_eq!(small_steps::<&str>(&[], 2), Some(vec![]));
    }
}
