//! State of the air and of the forces gathered for its next step as bytes.

use super::{AirForces, AirState, invalid};
use crate::rigid_world::saved::{put_vec, vec};
use molla_core::{Pack, Result, Unpack};
use molla_math::Vec3;

/// Vectors for every place of a grid, from a state with as many places.
fn field(from: &mut Unpack<'_>, places: usize) -> Result<Vec<Vec3>> {
    if from.whole()? != places as u64 {
        return Err(invalid("the saved air has a grid of another size"));
    }
    (0..places).map(|_| vec(from)).collect()
}

fn put_field(pack: &mut Pack, values: &[Vec3]) {
    pack.whole(values.len() as u64);
    values.iter().for_each(|v| put_vec(pack, *v));
}

impl AirState {
    /// Everything the steps and [`Self::set_background`] have changed, for [`Self::restore`].
    #[must_use]
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        put_vec(&mut pack, self.config.ambient);
        pack.reals(&[self.config.gust_strength, self.config.time]);
        put_vec(&mut pack, self.drive);
        put_field(&mut pack, &self.velocity);
        pack.reals(&self.pressure);
        pack.finish()
    }

    /// Takes over a saved state. The air must have been made with the same settings; only another
    /// number of cells is noticed.
    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut from = Unpack::new(saved);
        let ambient = vec(&mut from)?;
        let [gust_strength, time] = from.reals()?;
        let drive = vec(&mut from)?;
        let velocity = field(&mut from, self.velocity.len())?;
        let mut pressure = Vec::with_capacity(self.pressure.len());
        for _ in 0..self.pressure.len() {
            let [value] = from.reals()?;
            pressure.push(value);
        }
        from.end()?;
        self.config.ambient = ambient;
        self.config.gust_strength = gust_strength;
        self.config.time = time;
        self.drive = drive;
        self.velocity = velocity;
        self.pressure = pressure;
        Ok(())
    }
}

impl AirForces {
    #[must_use]
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        put_field(&mut pack, &self.values);
        pack.finish()
    }

    /// Takes over saved forces on a grid of the same size.
    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut from = Unpack::new(saved);
        let values = field(&mut from, self.values.len())?;
        from.end()?;
        self.values = values;
        Ok(())
    }
}
