//! State of a cloth or cable scene and what the solver remembers of it, as bytes.

use std::collections::HashMap;

use molla_core::{Error, Pack, Result, Unpack};

use super::VbdSolver;
use super::bodies::FrictionLoads;
use crate::math::{Quat, Real, SpatialVector, Transform};
use crate::rigid_world::saved::{put_vec, vec};
use crate::sim::{Model, State};
use crate::vbd_soft_pairs::{PairKey, PairMemory};

fn invalid(what: &str) -> Error {
    Error::Solver(format!("saved cloth: {what}"))
}

fn put_reals(pack: &mut Pack, values: &[Real]) {
    pack.whole(values.len() as u64);
    pack.reals(values);
}

fn reals(unpack: &mut Unpack<'_>) -> Result<Vec<Real>> {
    let mut out = Vec::new();
    for _ in 0..unpack.whole()? {
        let [value] = unpack.reals()?;
        out.push(value);
    }
    Ok(out)
}

fn small(unpack: &mut Unpack<'_>) -> Result<u32> {
    u32::try_from(unpack.whole()?).map_err(|_| invalid("bad index"))
}

impl VbdSolver {
    fn check_savable(&self, model: &Model) -> Result<()> {
        if self.is_gpu() {
            return Err(invalid("the GPU backend is not supported"));
        }
        if model.tet_count > 0 || self.energy_projection {
            return Err(invalid(
                "solids and the energy projection are not supported",
            ));
        }
        Ok(())
    }

    /// Points, bodies and their speeds in `state`, with the forces and tensions this solver starts
    /// its next step from and the time of its wind, for [`Self::restore`]. Without self-contact the
    /// steps after a restore are those of the saved scene bit for bit; with it the pairs may come in
    /// another order.
    pub fn save(&self, model: &Model, state: &State) -> Result<Vec<u8>> {
        self.check_savable(model)?;
        let mut pack = Pack::new();
        pack.whole(model.particle_count as u64);
        pack.whole(model.body_count as u64);
        pack.reals(&[self.air.time]);
        for &v in state
            .particle_q
            .host()?
            .iter()
            .chain(state.particle_qd.host()?)
        {
            put_vec(&mut pack, v);
        }
        for (pose, twist) in state.body_q.host()?.iter().zip(state.body_qd.host()?) {
            put_vec(&mut pack, pose.position);
            pack.reals(&pose.rotation.to_array());
            put_vec(&mut pack, twist.linear);
            put_vec(&mut pack, twist.angular);
        }
        pack.whole(self.seed_accel.len() as u64);
        self.seed_accel.iter().for_each(|&a| put_vec(&mut pack, a));
        let rubbed = self.friction_loads.as_ref().map(FrictionLoads::used);
        pack.whole(rubbed.map_or(0, <[_]>::len) as u64);
        for &(shape, load) in rubbed.into_iter().flatten().flatten() {
            pack.whole(u64::from(shape));
            pack.reals(&[load]);
        }
        for [tension, penalty] in [self.cable_stretch.duals(), self.stretch_cap.duals()] {
            put_reals(&mut pack, tension);
            put_reals(&mut pack, penalty);
        }
        let mut pairs: Vec<_> = self
            .vt_loads
            .iter()
            .map(|(key, memory)| {
                let (edges, a, b) = match *key {
                    PairKey::Vt { vertex, tri } => (false, vertex, tri),
                    PairKey::Ee { a, b } => (true, a, b),
                };
                ((edges, a, b), memory)
            })
            .collect();
        pairs.sort_unstable_by_key(|(key, _)| *key);
        pack.whole(pairs.len() as u64);
        for ((edges, a, b), memory) in pairs {
            pack.flag(edges);
            pack.whole(u64::from(a));
            pack.whole(u64::from(b));
            pack.reals(&[memory.load, memory.stiffness]);
        }
        Ok(pack.finish())
    }

    /// The state [`Self::save`] took of a scene built the same way; this solver goes on from it.
    pub fn restore(&mut self, model: &Model, saved: &[u8]) -> Result<State> {
        self.check_savable(model)?;
        let mut unpack = Unpack::new(saved);
        for count in [model.particle_count, model.body_count] {
            if unpack.whole()? != count as u64 {
                return Err(invalid("belongs to another scene"));
            }
        }
        let [air_time] = unpack.reals()?;
        let mut state = model.state()?;
        for q in state.particle_q.host_mut()? {
            *q = vec(&mut unpack)?;
        }
        for qd in state.particle_qd.host_mut()? {
            *qd = vec(&mut unpack)?;
        }
        for i in 0..model.body_count {
            let position = vec(&mut unpack)?;
            let turn = Quat::from_array(unpack.reals()?);
            state.body_q.host_mut()?[i] = Transform::new(position, turn);
            state.body_qd.host_mut()?[i] = SpatialVector::new(vec(&mut unpack)?, vec(&mut unpack)?);
        }
        let mut accel = Vec::new();
        for _ in 0..unpack.whole()? {
            accel.push(vec(&mut unpack)?);
        }
        let rubbed = unpack.whole()?;
        if rubbed != 0 && rubbed != model.particle_count as u64 {
            return Err(invalid("friction of another scene"));
        }
        let mut loads = (rubbed > 0).then(|| FrictionLoads::new(model.particle_count));
        for entry in loads.iter_mut().flat_map(|l| l.used_mut()).flatten() {
            let shape = small(&mut unpack)?;
            let [load] = unpack.reals()?;
            *entry = (shape, load);
        }
        let mut duals =
            || -> Result<[Vec<Real>; 2]> { Ok([reals(&mut unpack)?, reals(&mut unpack)?]) };
        let (cables, caps) = (duals()?, duals()?);
        let mut pairs = HashMap::new();
        for _ in 0..unpack.whole()? {
            let edges = unpack.flag()?;
            let (a, b) = (small(&mut unpack)?, small(&mut unpack)?);
            let key = if edges {
                PairKey::Ee { a, b }
            } else {
                PairKey::Vt { vertex: a, tri: b }
            };
            let [load, stiffness] = unpack.reals()?;
            pairs.insert(key, PairMemory { load, stiffness });
        }
        unpack.end()?;
        self.cable_stretch = crate::vbd_cable_stretch::CableStretch::new(model)?;
        self.stretch_cap = crate::vbd_stretch_cap::StretchCap::new(model)?;
        // A scene saved before its first step has none yet.
        if !(cables[0].is_empty() || self.cable_stretch.set_duals(cables)) {
            return Err(invalid("cables of another scene"));
        }
        if !(caps[0].is_empty() || self.stretch_cap.set_duals(caps)) {
            return Err(invalid("stretch caps of another scene"));
        }
        self.air.time = air_time;
        self.seed_accel = accel;
        self.friction_loads = loads;
        self.vt_loads = pairs;
        self.soft_bvh = None;
        Ok(state)
    }
}
