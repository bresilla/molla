//! State of a particle fluid as bytes.

use molla_compute::Engine;
use molla_core::{Error, Pack, Result, Unpack};
use molla_math::{Quat, SpatialVector};

use super::{BodyCoupling, CTRL_WORDS, SphSimulation, map_blocking};
use crate::rigid_world::saved::{put_vec, vec};

fn invalid(what: &str) -> Error {
    Error::Solver(format!("saved fluid: {what}"))
}

impl SphSimulation {
    /// What each particle carries from step to step, with its bytes per particle.
    fn carried_buffers(&self) -> [(&wgpu::Buffer, u64); 9] {
        [
            (&self.p_pos, 16),
            (&self.p_vel, 16),
            (&self.p_accel, 16),
            (&self.p_force, 16),
            (&self.p_density, 4),
            (&self.p_pressure, 4),
            (&self.p_stress, 24),
            (&self.d_kappa, 4),
            (&self.d_kappa_v, 4),
        ]
    }

    /// Everything the steps have changed, for [`Self::restore`]: the particles, the pressures the
    /// next solve starts from, and each body's motion and learned response.
    pub fn save(&self, engine: &Engine) -> Result<Vec<u8>> {
        let (device, queue) = self.engine_handles(engine)?;
        let mut pack = Pack::new();
        pack.whole(u64::from(self.n_fluid));
        pack.whole(u64::from(self.particle_count));
        pack.whole(self.bodies.len() as u64);
        pack.whole(u64::from(self.chunk));
        for (body, held) in self.bodies.iter().zip(&self.coupling) {
            put_vec(&mut pack, body.pose.position);
            pack.reals(&body.pose.rotation.to_array());
            for v in [
                body.com,
                body.linear_velocity,
                body.angular_velocity,
                held.last.linear,
                held.last.angular,
            ] {
                put_vec(&mut pack, v);
            }
            held.correction.iter().for_each(|row| pack.reals(row));
        }
        let ctrl = (&self.d_ctrl, (CTRL_WORDS * 4) as u64);
        let count = u64::from(self.particle_count);
        let sized = self
            .carried_buffers()
            .map(|(b, stride)| (b, stride * count));
        for (buffer, bytes) in sized.into_iter().chain([ctrl]) {
            if bytes == 0 {
                pack.bytes(&[]);
                continue;
            }
            let stage = molla_core::gpu_create_buffer!(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("sph.saved"),
                    size: bytes,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }
            );
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("molla::sph save"),
            });
            encoder.copy_buffer_to_buffer(buffer, 0, &stage, 0, bytes);
            queue.submit(std::iter::once(encoder.finish()));
            pack.bytes(&map_blocking(&device, &stage, bytes)?);
            stage.unmap();
        }
        Ok(pack.finish())
    }

    /// Go on from a state that [`Self::save`] took of a fluid built the same way.
    pub fn restore(&mut self, engine: &Engine, saved: &[u8]) -> Result<()> {
        let (_, queue) = self.engine_handles(engine)?;
        let mut unpack = Unpack::new(saved);
        for count in [
            u64::from(self.n_fluid),
            u64::from(self.particle_count),
            self.bodies.len() as u64,
        ] {
            if unpack.whole()? != count {
                return Err(invalid("belongs to another scene"));
            }
        }
        let chunk = u32::try_from(unpack.whole()?).map_err(|_| invalid("bad solve length"))?;
        let mut bodies = self.bodies.clone();
        let mut coupling = Vec::with_capacity(bodies.len());
        for body in &mut bodies {
            body.pose.position = vec(&mut unpack)?;
            body.pose.rotation = Quat::from_array(unpack.reals()?);
            body.com = vec(&mut unpack)?;
            body.linear_velocity = vec(&mut unpack)?;
            body.angular_velocity = vec(&mut unpack)?;
            let last = SpatialVector::new(vec(&mut unpack)?, vec(&mut unpack)?);
            let mut held = BodyCoupling {
                last,
                ..Default::default()
            };
            for row in &mut held.correction {
                *row = unpack.reals()?;
            }
            coupling.push(held);
        }
        let count = u64::from(self.particle_count);
        let mut writes = Vec::new();
        for (buffer, stride) in self.carried_buffers() {
            writes.push((buffer, unpack.bytes()?, stride * count));
        }
        writes.push((&self.d_ctrl, unpack.bytes()?, (CTRL_WORDS * 4) as u64));
        unpack.end()?;
        if writes
            .iter()
            .any(|(_, data, len)| data.len() as u64 != *len)
        {
            return Err(invalid("particle data of the wrong length"));
        }
        for (buffer, data, _) in writes {
            if !data.is_empty() {
                molla_core::gpu_write_buffer!(queue, buffer, 0, data);
            }
        }
        self.chunk = chunk;
        self.bodies = bodies;
        self.coupling = coupling;
        Ok(())
    }
}
