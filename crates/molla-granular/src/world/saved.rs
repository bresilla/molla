//! State of a granular world as bytes.

use molla_core::{Error, Pack, Result, Unpack};

use super::GranularWorld;
use super::grains::STRIDES;
use crate::collider::{Collider, Wrench};
use crate::emitter::EmitterState;

fn invalid(what: &str) -> Error {
    Error::Solver(format!("saved granular world: {what}"))
}

fn put<const N: usize>(pack: &mut Pack, values: [f32; N]) {
    pack.reals(&values.map(f64::from));
}

fn take<const N: usize>(unpack: &mut Unpack<'_>) -> Result<[f32; N]> {
    Ok(unpack.reals::<N>()?.map(|v| v as f32))
}

fn put_motion(pack: &mut Pack, c: &Collider) {
    put(pack, c.position);
    put(pack, c.rotation);
    put(pack, c.linear_velocity);
    put(pack, c.angular_velocity);
}

fn take_motion(unpack: &mut Unpack<'_>, c: &mut Collider) -> Result<()> {
    c.position = take(unpack)?;
    c.rotation = take(unpack)?;
    c.linear_velocity = take(unpack)?;
    c.angular_velocity = take(unpack)?;
    Ok(())
}

impl GranularWorld {
    fn parts(&self) -> [u64; 3] {
        [
            self.colliders.len() as u64,
            self.bodies.len() as u64,
            self.emitters.len() as u64,
        ]
    }

    /// Everything the steps have changed, for [`Self::restore`]: the particles with their stress
    /// and deformation, where colliders and bodies are, and how far the emitters have come. The
    /// configuration, the materials and the shapes are not part of it. A world that a step has
    /// stopped holds no usable state and is refused.
    pub fn save(&self) -> Result<Vec<u8>> {
        if let Some(why) = &self.stopped {
            return Err(Error::Solver(why.clone()));
        }
        let mut pack = Pack::new();
        self.parts().iter().for_each(|&n| pack.whole(n));
        pack.whole(u64::from(self.count));
        pack.whole(u64::from(self.next_id));
        pack.whole(self.substeps);
        pack.reals(&[self.time, f64::from(self.wrench_time)]);
        self.colliders.iter().for_each(|c| put_motion(&mut pack, c));
        for (body, load) in self.bodies.iter().zip(&self.body_loads) {
            put_motion(&mut pack, &body.collider);
            put(&mut pack, body.applied_force);
            put(&mut pack, body.applied_torque);
            put(&mut pack, load.force);
            put(&mut pack, load.torque);
        }
        for (emitter, state) in &self.emitters {
            put(&mut pack, emitter.position);
            put(&mut pack, emitter.direction);
            put(&mut pack, [emitter.speed]);
            pack.flag(emitter.enabled);
            pack.reals(&[state.travelled]);
            pack.whole(state.layers);
        }
        let felt = (self.colliders.len() + self.bodies.len()) as u64 * 32;
        pack.bytes(&self.read_buffer(&self.wrench, felt)?);
        for (buffer, stride) in self.grains.buffers().into_iter().zip(STRIDES) {
            pack.bytes(&self.read_buffer(buffer, u64::from(self.count) * stride)?);
        }
        Ok(pack.finish())
    }

    /// Go on from a state that [`Self::save`] took of a world built the same way.
    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut unpack = Unpack::new(saved);
        for count in self.parts() {
            if unpack.whole()? != count {
                return Err(invalid("belongs to another scene"));
            }
        }
        let count = unpack.whole()?;
        if count > u64::from(self.config.max_particles) {
            return Err(invalid("more particles than this world holds"));
        }
        let next_id = u32::try_from(unpack.whole()?).map_err(|_| invalid("bad particle number"))?;
        let substeps = unpack.whole()?;
        let [time, wrench_time] = unpack.reals()?;
        let mut colliders = self.colliders.clone();
        for collider in &mut colliders {
            take_motion(&mut unpack, collider)?;
        }
        let mut bodies = self.bodies.clone();
        let mut loads = Vec::with_capacity(bodies.len());
        for body in &mut bodies {
            take_motion(&mut unpack, &mut body.collider)?;
            body.applied_force = take(&mut unpack)?;
            body.applied_torque = take(&mut unpack)?;
            loads.push(Wrench {
                force: take(&mut unpack)?,
                torque: take(&mut unpack)?,
            });
        }
        let mut emitters = self.emitters.clone();
        for (emitter, state) in &mut emitters {
            emitter.position = take(&mut unpack)?;
            emitter.direction = take(&mut unpack)?;
            [emitter.speed] = take(&mut unpack)?;
            emitter.enabled = unpack.flag()?;
            let [travelled] = unpack.reals()?;
            *state = EmitterState {
                travelled,
                layers: unpack.whole()?,
            };
        }
        let felt = unpack.bytes()?;
        if felt.len() != (colliders.len() + bodies.len()) * 32 {
            return Err(invalid("loads of another scene"));
        }
        let mut particles = Vec::with_capacity(STRIDES.len());
        for stride in STRIDES {
            let bytes = unpack.bytes()?;
            if bytes.len() as u64 != count * stride {
                return Err(invalid("particle data of the wrong length"));
            }
            particles.push(bytes);
        }
        unpack.end()?;
        if !self.come_back()? {
            return Err(Error::Gpu(
                "no memory on the card for the grains of a saved state".into(),
            ));
        }
        for (buffer, bytes) in self.grains.buffers().into_iter().zip(&particles) {
            if buffer.size() < bytes.len() as u64 {
                return Err(invalid("more particles than this world has room for"));
            }
        }
        if !felt.is_empty() {
            molla_core::gpu_write_buffer!(self.queue, &self.wrench, 0, felt);
        }
        for (buffer, bytes) in self.grains.buffers().into_iter().zip(particles) {
            if !bytes.is_empty() {
                molla_core::gpu_write_buffer!(self.queue, buffer, 0, bytes);
            }
        }
        self.count = count as u32;
        self.next_id = next_id;
        self.substeps = substeps;
        self.time = time;
        self.wrench_time = wrench_time as f32;
        self.colliders = colliders;
        self.bodies = bodies;
        self.body_loads = loads;
        self.emitters = emitters;
        self.blocks_stale = true;
        self.stopped = None;
        Ok(())
    }
}
