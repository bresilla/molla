//! Taking the grains off the card for a while, so that others can use its memory.

use super::grains::STRIDES;
use super::*;

/// Bytes sent to the card at once.
const PIECE: usize = 64 << 20;

impl GranularWorld {
    /// Copies the grains to the host, frees their memory and that of the grid on the card, calls
    /// `while_away` and puts everything back, every bit as it was. Without room on the card for
    /// that, `while_away` is called again; its error ends the wait and the world.
    pub fn off_card(&mut self, mut while_away: impl FnMut() -> Result<()>) -> Result<()> {
        if let Some(why) = &self.stopped {
            return Err(Error::Solver(why.clone()));
        }
        let n = u64::from(self.count);
        let mut kept = Vec::with_capacity(STRIDES.len());
        for (buffer, stride) in self.grains.buffers().into_iter().zip(STRIDES) {
            kept.push(self.read_buffer(buffer, n * stride)?);
        }
        let (room, blocks) = (u64::from(self.config.max_particles), self.grid.capacity);
        self.away = Some((room, blocks));
        self.backup = None;
        self.hold(1, 1)?;
        self.wait()?;
        loop {
            if let Err(e) = while_away() {
                self.stopped = Some("the grains were taken off the card and not put back".into());
                return Err(e);
            }
            if self.come_back()? {
                break;
            }
        }
        for (buffer, bytes) in self.grains.buffers().into_iter().zip(&kept) {
            for (i, piece) in bytes.chunks(PIECE).enumerate() {
                molla_core::gpu_write_buffer!(self.queue, buffer, (i * PIECE) as u64, piece);
                self.queue.submit(None);
                self.wait()?;
            }
        }
        self.blocks_stale = true;
        Ok(())
    }

    /// Makes room again for grains that were taken off the card; false if the card has none.
    pub(super) fn come_back(&mut self) -> Result<bool> {
        let Some((room, blocks)) = self.away else {
            return Ok(true);
        };
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let made = self.hold(room, blocks);
        let full = pollster::block_on(scope.pop());
        made?;
        if full.is_some() {
            self.hold(1, 1)?;
            self.wait()?;
            return Ok(false);
        }
        self.away = None;
        Ok(true)
    }

    /// Makes the buffers of the grains, of their sort and of the grid anew and empty.
    fn hold(&mut self, room: u64, blocks: u32) -> Result<()> {
        self.grains = Grains::new(&self.device, room);
        self.sorter.keys = storage(&self.device, "granular sort keys", room * 4);
        self.sorter.ids = storage(&self.device, "granular sort ids", room * 4);
        self.sorter.prepared = None;
        self.bg_particles = particle_groups(&self.device, &self.layout_particles, &self.grains);
        let sort = [&self.sorter.keys, &self.sorter.ids];
        self.bg_sort = bind_group(&self.device, &self.layout_sort, &sort);
        self.reorder.bind(&self.device, &self.grains, sort[1]);
        self.grow_grid(blocks)
    }
}
