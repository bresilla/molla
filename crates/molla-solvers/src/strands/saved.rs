//! The state of a strand model as bytes, to go on later in a model built the same way.

use super::{StrandModel, invalid};
use molla_core::{Pack, Result, Unpack};
use molla_math::{Quat, Vec3};

impl StrandModel {
    /// Motion of every fiber and damage of every bond, for [`Self::restore`].
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        pack.whole(self.fibers.len() as u64);
        for fiber in &self.fibers {
            let motion = &fiber.motion;
            pack.whole(fiber.id);
            pack.reals(&motion.pose.position.to_array());
            pack.reals(&motion.pose.rotation.to_array());
            pack.reals(&motion.linear_velocity.to_array());
            pack.reals(&motion.angular_velocity.to_array());
        }
        pack.whole(self.bonds.len() as u64);
        for bond in &self.bonds {
            pack.whole(bond.id);
            pack.reals(&[bond.damage]);
        }
        pack.finish()
    }

    /// Go on from what [`Self::save`] took of a model with the same fibers and bonds. A model that was
    /// cut or splintered in between is refused. An error leaves the model unchanged.
    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let other = || invalid("the saved state belongs to other strands");
        let mut next = self.clone();
        let mut unpack = Unpack::new(saved);
        if unpack.whole()? != next.fibers.len() as u64 {
            return Err(other());
        }
        for fiber in &mut next.fibers {
            if unpack.whole()? != fiber.id {
                return Err(other());
            }
            let motion = &mut fiber.motion;
            motion.pose.position = Vec3::from_array(unpack.reals()?);
            motion.pose.rotation = Quat::from_array(unpack.reals()?);
            motion.linear_velocity = Vec3::from_array(unpack.reals()?);
            motion.angular_velocity = Vec3::from_array(unpack.reals()?);
            fiber.validate()?;
        }
        if unpack.whole()? != next.bonds.len() as u64 {
            return Err(other());
        }
        for bond in &mut next.bonds {
            if unpack.whole()? != bond.id {
                return Err(other());
            }
            [bond.damage] = unpack.reals()?;
            if !(0.0..=1.0).contains(&bond.damage) {
                return Err(invalid("saved damage outside 0 to 1"));
            }
        }
        unpack.end()?;
        next.advance_revision()?;
        *self = next;
        Ok(())
    }
}
