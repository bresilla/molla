//! What a big tree looks like in every picture of a film, so that the film can be drawn anew without
//! computing the wood again.
use super::big_tree_sim::TreeSim;
use crate::harness::Result;
use molla_math::{Quat, Vec3};
use std::path::PathBuf;

/// With `TREE_PICTURES=folder` a scene writes one file a picture; with `TREE_REDRAW=folder` it reads
/// them in place of stepping the tree.
#[derive(Default)]
pub struct Pictures {
    folder: Option<PathBuf>,
    pub redraw: bool,
}

impl Pictures {
    pub fn from_env() -> Self {
        let read = std::env::var_os("TREE_REDRAW").map(PathBuf::from);
        Self {
            redraw: read.is_some(),
            folder: read.or_else(|| std::env::var_os("TREE_PICTURES").map(PathBuf::from)),
        }
    }

    pub fn path(&self, name: &str) -> Option<PathBuf> {
        self.folder.as_ref().map(|f| f.join(name))
    }
}

impl TreeSim {
    /// Poses of the cells, the leaves that are drawn, and which bonds are torn.
    pub fn picture(&self) -> Vec<u8> {
        let mut numbers = Vec::new();
        for m in &self.state.motions {
            numbers.extend(m.pose.position.to_array().map(|x| x as f32));
            numbers.extend(m.pose.rotation.to_array().map(|x| x as f32));
        }
        self.shown().picture(&mut numbers);
        let mut bytes: Vec<u8> = numbers.iter().flat_map(|x| x.to_le_bytes()).collect();
        bytes.extend(self.state.damage.iter().map(|&d| u8::from(d >= 1.0)));
        bytes
    }

    /// Put the tree as it was in a picture. The speeds stay what they were.
    pub fn show(&mut self, picture: &[u8]) -> Result<()> {
        let bonds = self.state.damage.len();
        let end = picture.len().checked_sub(bonds).ok_or("short picture")?;
        let mut numbers = picture[..end]
            .chunks_exact(4)
            .map(|b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
        let mut take = || numbers.next().unwrap_or(f64::NAN);
        for m in &mut self.state.motions {
            m.pose.position = Vec3::from_array([0; 3].map(|_| take()));
            m.pose.rotation = Quat::from_array([0; 4].map(|_| take())).normalize();
        }
        self.others
            .first_mut()
            .unwrap_or(&mut self.foliage)
            .show(&mut || Vec3::from_array([0; 3].map(|_| take())));
        if !take().is_nan() || self.state.motions.iter().any(|m| m.pose.position.is_nan()) {
            return Err("the picture belongs to another tree".into());
        }
        for (damage, &torn) in self.state.damage.iter_mut().zip(&picture[end..]) {
            *damage = f64::from(torn);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trees::big_tree_model::BEECH;
    use crate::trees::trunk_snap::{SHAPE, config};

    /// A second set of leaves is drawn, written and read, and the leaves on the wood stay as they are.
    #[test]
    #[ignore = "requires a GPU or a software driver"]
    fn the_second_set_of_leaves_is_the_one_in_the_pictures() {
        let new = || TreeSim::new(SHAPE.grow(BEECH).unwrap(), config()).unwrap();
        let mut sim = new();
        let still = sim.picture();
        sim.compare_leaves(&[0.5]);
        let motions = sim.state.motions.clone();
        for k in 0..200 {
            let time = 0.008 * f64::from(k);
            sim.others[0]
                .step([&motions, &motions], 0.008, time, &|_| Vec3::X * 60.0)
                .unwrap();
        }
        let loose = sim.others[0].loose();
        assert!(loose > 0.1 && sim.foliage.loose() == 0.0, "{loose}");
        let blown = sim.picture();
        assert!(blown != still && sim.shown().loose() == loose);
        let mut other = new();
        other.compare_leaves(&[0.5]);
        other.show(&blown).unwrap();
        assert_eq!(other.shown().loose(), loose);
        assert_eq!(other.foliage.loose(), 0.0);
        other.others.clear();
        assert_eq!(other.shown().loose(), 0.0);
    }
}
