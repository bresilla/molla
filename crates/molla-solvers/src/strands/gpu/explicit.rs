use super::super::explicit::{
    BOND_DAMPING, CONTACT_DAMPING, CONTACT_STIFFNESS, CellLoad, CellState, ExplicitConfig, Lattice,
    LinkState, NEIGHBORS, check_loads, motion, start_links, start_states,
};
use super::{StrandModel, buffer, finite, invalid, m4, v4, vec3};
use molla_compute::Engine;
use molla_core::{Error, Result};
use molla_geometry::convex_cut::RigidCellMotion;
use molla_kernels::strands_explicit::{
    CellRecord, ExplicitDispatch, ExplicitParams, ExplicitProgram, LINK_LOAD_BYTES, LinkRecord,
    LinkStateRecord, LoadRecord, StateRecord,
};
use molla_math::{Quat, Real, Vec3};
use std::sync::Arc;

/// Cells and bonds of a lattice at one moment, in the order of the model.
#[derive(Clone, Debug)]
pub struct ExplicitState {
    pub motions: Vec<RigidCellMotion>,
    /// Lost fraction of every bond.
    pub damage: Vec<Real>,
    /// Most cells that a search has found for one cell; it keeps the 48 closest of them.
    pub fullest: u32,
    /// Greatest speed any cell has had in any step (m/s).
    pub fastest: Real,
    /// Deepest contact (m) that a search found without the search before having listed the two
    /// cells, and the speed (m/s) between them.
    pub missed: [Real; 2],
}

impl ExplicitState {
    /// Whether a search has found more cells for one cell than its list holds.
    pub fn lists_cut(&self) -> bool {
        self.fullest as usize > NEIGHBORS
    }
}

/// Explicit stepping on the GPU; the state stays there until [`Self::read`].
pub struct GpuExplicitStrands {
    owner: Arc<wgpu::Device>,
    lattice: Lattice,
    config: ExplicitConfig,
    dispatch: ExplicitDispatch,
    params: wgpu::Buffer,
    loads: wgpu::Buffer,
    states: [wgpu::Buffer; 2],
    links: wgpu::Buffer,
    status: wgpu::Buffer,
    staging: wgpu::Buffer,
    mask: u32,
    side: usize,
    steps: u64,
    /// Steps from one search to the next and the speed any cell may be given meanwhile, from the
    /// last state that was read.
    pace: (usize, Real),
    /// Whether the lists of the search before are there.
    searched: bool,
}

fn with(v: Vec3, w: Real) -> [f32; 4] {
    let [x, y, z, _] = v4(v);
    [x, y, z, w as f32]
}

/// A number as the sum of two single-precision ones.
fn split(v: [Real; 4]) -> [[f32; 4]; 2] {
    let high = v.map(|x| x as f32);
    [
        high,
        std::array::from_fn(|i| (v[i] - f64::from(high[i])) as f32),
    ]
}

fn state_record(s: &CellState) -> StateRecord {
    let [center, center_low] = split(s.center.extend(0.0).to_array());
    let [rotation, rotation_low] = split(s.rotation.to_array());
    StateRecord {
        center,
        center_low,
        rotation,
        rotation_low,
        velocity: v4(s.velocity),
        momentum: v4(s.momentum),
        omega: v4(s.omega),
        slip: [0.0; 4],
    }
}

impl GpuExplicitStrands {
    pub fn new(engine: &Engine, model: &StrandModel, config: ExplicitConfig) -> Result<Self> {
        engine.check_device()?;
        let lattice = Lattice::new(model, config)?;
        let cells: Vec<_> = lattice
            .cells
            .iter()
            .map(|c| {
                let mut inverse = m4(c.inverse);
                inverse[0][3] = c.inverse_mass as f32;
                inverse[1][3] = c.radius as f32;
                inverse[2][3] = c.half as f32;
                CellRecord {
                    inverse,
                    more: [c.reach as f32, 0.0, 0.0, 0.0],
                }
            })
            .collect();
        let limit = |v: Real| v.min(1e30);
        let links: Vec<_> = lattice
            .links
            .iter()
            .map(|l| LinkRecord {
                cells: [l.cells[0] as u32, l.cells[1] as u32, 0, 0],
                anchor0: with(l.anchors[0], l.damage_rate),
                anchor1: with(l.anchors[1], l.touch),
                rest_offset: with(l.rest_offset, limit(l.strength.tension)),
                rest_rotation: l.rest_rotation.to_array().map(|v| v as f32),
                translation: with(
                    l.translation,
                    limit(l.section.map_or(l.strength.compression, |s| s.crush)),
                ),
                rotation: with(l.rotation, limit(l.strength.shear)),
                normal: with(l.strength.normal, limit(l.strength.bending)),
                more: [
                    limit(l.strength.twist) as f32,
                    l.section.map_or(0.0, |s| s.corner) as f32,
                    l.section.map_or(0.0, |s| 1.0 / s.edge) as f32,
                    0.0,
                ],
            })
            .collect();
        let starts = start_states(model, &lattice);
        let pace = lattice.pace(starts.iter().map(|s| s.velocity.length()));
        let states: Vec<_> = starts.iter().map(state_record).collect();
        let link_states: Vec<_> = start_links(model)
            .iter()
            .map(|l| LinkStateRecord {
                slip: [0.0, 0.0, 0.0, l.damage as f32],
                turn: [0.0; 4],
                crushed: [[0.0; 4]; 5],
            })
            .collect();
        finite(bytemuck::cast_slice(&cells))?;
        finite(bytemuck::cast_slice(&states))?;
        for link in &links {
            finite(&bytemuck::cast_slice(std::slice::from_ref(link))[4..])?;
        }
        let edges: Vec<u32> = lattice
            .starts
            .iter()
            .chain(&lattice.edges)
            .copied()
            .collect();
        let count = cells.len();
        let table = (2 * count).next_power_of_two().max(64) as u32;
        let program = engine.cached_gpu_program("strands-explicit-v10", ExplicitProgram::new)?;
        engine.checked_gpu_setup(|device| {
            let storage = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST;
            let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
            let make =
                |label: &str, data: &[u8], least: u64| buffer(device, label, data, least, storage);
            let state_bytes: &[u8] = bytemuck::cast_slice(&states);
            let params = buffer(
                device,
                "explicit params",
                &[],
                std::mem::size_of::<ExplicitParams>() as u64,
                uniform,
            )?;
            let cells = make("explicit cells", bytemuck::cast_slice(&cells), 64)?;
            let link_buffer = make("explicit links", bytemuck::cast_slice(&links), 144)?;
            let edges = make("explicit edges", bytemuck::cast_slice(&edges), 16)?;
            let empty = vec![LoadRecord::default(); count];
            let loads = make("explicit loads", bytemuck::cast_slice(&empty), 32)?;
            let state_pair = [
                make("explicit states a", state_bytes, 128)?,
                make("explicit states b", state_bytes, 128)?,
            ];
            let link_state = make(
                "explicit link states",
                bytemuck::cast_slice(&link_states),
                32,
            )?;
            let link_loads = make(
                "explicit link loads",
                &[],
                links.len() as u64 * LINK_LOAD_BYTES,
            )?;
            let grid = make("explicit grid", &[], 4 * (u64::from(table) + count as u64))?;
            let pairs = make("explicit pairs", &[], 4 * (count * (NEIGHBORS + 1)) as u64)?;
            let status = make("explicit status", &[], 16)?;
            let dispatch = ExplicitDispatch::new(
                device,
                program,
                [
                    &params,
                    &cells,
                    &link_buffer,
                    &edges,
                    &loads,
                    &state_pair[0],
                    &state_pair[1],
                    &link_state,
                    &link_loads,
                    &grid,
                    &pairs,
                    &status,
                ],
                [count as u32, links.len() as u32, table],
            )?;
            let staging = buffer(
                device,
                "explicit readback",
                &[],
                state_bytes.len() as u64 + link_state.size() + 16,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            )?;
            Ok(Self {
                owner: engine.device().unwrap().clone(),
                config,
                dispatch,
                params,
                loads,
                states: state_pair,
                links: link_state,
                status,
                staging,
                mask: table - 1,
                side: 0,
                steps: 0,
                pace,
                searched: false,
                lattice,
            })
        })
    }

    /// Length of one step (s).
    pub fn step_size(&self) -> Real {
        self.lattice.step
    }

    pub fn time(&self) -> Real {
        self.steps as Real * self.lattice.step
    }

    fn queue<'a>(&self, engine: &'a Engine) -> Result<&'a wgpu::Queue> {
        engine.check_device()?;
        if !Arc::ptr_eq(&self.owner, engine.device().unwrap()) {
            return Err(invalid("strand solver belongs to another device"));
        }
        Ok(engine.queue().unwrap())
    }

    pub fn set_loads(&mut self, engine: &Engine, loads: &[CellLoad]) -> Result<()> {
        check_loads(loads, self.lattice.cells.len())?;
        let records: Vec<_> = loads
            .iter()
            .map(|l| LoadRecord {
                air: with(l.air, l.drag),
                force: v4(l.force),
            })
            .collect();
        finite(bytemuck::cast_slice(&records))?;
        let queue = self.queue(engine)?;
        molla_core::gpu_write_buffer!(queue, &self.loads, 0, bytemuck::cast_slice(&records));
        Ok(())
    }

    /// Take all motion out of the cells. Repeated while a structure settles under its loads, it
    /// brings it to rest much sooner than its own damping.
    pub fn halt(&mut self, engine: &Engine) -> Result<()> {
        let queue = self.queue(engine)?;
        let mut encoder = self.owner.create_command_encoder(&Default::default());
        self.side = self.dispatch.encode_halt(&mut encoder, self.side);
        queue.submit([encoder.finish()]);
        Ok(())
    }

    /// Break the bonds with these indices, as a saw does.
    pub fn sever(&mut self, engine: &Engine, bonds: &[usize]) -> Result<()> {
        let queue = self.queue(engine)?;
        if bonds.iter().any(|&i| i >= self.lattice.links.len()) {
            return Err(invalid("no such bond"));
        }
        let broken = LinkStateRecord {
            slip: [0.0, 0.0, 0.0, 1.0],
            turn: [0.0; 4],
            crushed: [[0.0; 4]; 5],
        };
        for &i in bonds {
            let at = (i * std::mem::size_of::<LinkStateRecord>()) as u64;
            molla_core::gpu_write_buffer!(queue, &self.links, at, bytemuck::bytes_of(&broken));
        }
        Ok(())
    }

    /// Queue `steps` steps. Pairs of cells that may touch are searched at the start, and again as often
    /// as the speeds of the state that was read last ask for.
    pub fn advance(&mut self, engine: &Engine, steps: usize) -> Result<()> {
        let queue = self.queue(engine)?;
        let (c, dt) = (&self.config, self.lattice.step);
        let batch = steps.min(self.pace.0);
        let on = |v: bool| if v { 1.0 } else { 0.0 };
        let params = ExplicitParams {
            gravity: with(c.gravity, dt),
            ground: [
                c.ground_height.unwrap_or(0.0) as f32,
                on(c.ground_height.is_some()),
                c.friction as f32,
                c.rolling as f32,
            ],
            relax: [
                c.relaxation.ratio as f32,
                (1.0 - (-dt / c.relaxation.time).exp()) as f32,
                (BOND_DAMPING * dt) as f32,
                on(c.contacts),
            ],
            contact: [
                (CONTACT_STIFFNESS / (dt * dt)) as f32,
                (CONTACT_DAMPING / dt) as f32,
                (1.25 * self.lattice.span) as f32,
                (batch as Real * dt) as f32,
            ],
            counts: [
                self.lattice.cells.len() as u32,
                self.lattice.links.len() as u32,
                self.mask,
                NEIGHBORS as u32,
            ],
            more: [
                c.rebound.map_or(0.0, |v| 1.0 / v) as f32,
                on(self.searched),
                self.pace.1 as f32,
                0.0,
            ],
        };
        molla_core::gpu_write_buffer!(queue, &self.params, 0, bytemuck::bytes_of(&params));
        let mut encoder = self
            .owner
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("explicit strands"),
            });
        let mut left = steps;
        while left > 0 {
            let some = left.min(batch);
            self.side = self
                .dispatch
                .encode(&mut encoder, self.side, some, c.contacts);
            left -= some;
        }
        self.searched |= steps > 0 && c.contacts;
        self.steps += steps as u64;
        queue.submit([encoder.finish()]);
        Ok(())
    }

    /// Everything the steps have changed, for [`Self::restore`].
    pub fn save(&mut self, engine: &Engine) -> Result<Vec<u8>> {
        let mut saved = self.fetch(engine)?;
        saved.extend(self.steps.to_le_bytes());
        Ok(saved)
    }

    /// Go on from a state that [`Self::save`] took of the same model with the same configuration.
    /// The loads are not part of it.
    pub fn restore(&mut self, engine: &Engine, saved: &[u8]) -> Result<()> {
        let queue = self.queue(engine)?;
        let cells = self.states[0].size() as usize;
        let links = cells + self.links.size() as usize;
        let status = links + self.status.size() as usize;
        if saved.len() != status + 8 {
            return Err(invalid("saved strands belong to another model"));
        }
        molla_core::gpu_write_buffer!(queue, &self.states[0], 0, &saved[..cells]);
        molla_core::gpu_write_buffer!(queue, &self.links, 0, &saved[cells..links]);
        molla_core::gpu_write_buffer!(queue, &self.status, 0, &saved[links..status]);
        self.set_pace(saved);
        self.searched = false;
        self.side = 0;
        self.steps = u64::from_le_bytes(saved[status..].try_into().unwrap());
        Ok(())
    }

    /// Set the time between two searches from the speeds in a copy of the states.
    fn set_pace(&mut self, bytes: &[u8]) {
        let bytes = &bytes[..self.states[0].size() as usize];
        let states: Vec<StateRecord> = bytemuck::pod_collect_to_vec(bytes);
        let speeds = states.iter().map(|s| vec3(s.velocity).length());
        self.pace = self.lattice.pace(speeds);
    }

    /// Wait for the queued steps and copy the states of cells and bonds and the status.
    fn fetch(&mut self, engine: &Engine) -> Result<Vec<u8>> {
        let queue = self.queue(engine)?;
        let mut encoder = self.owner.create_command_encoder(&Default::default());
        let state = &self.states[self.side];
        let state_bytes = state.size();
        let link_bytes = self.links.size();
        encoder.copy_buffer_to_buffer(state, 0, &self.staging, 0, state_bytes);
        encoder.copy_buffer_to_buffer(&self.links, 0, &self.staging, state_bytes, link_bytes);
        let end = state_bytes + link_bytes;
        encoder.copy_buffer_to_buffer(&self.status, 0, &self.staging, end, 16);
        queue.submit([encoder.finish()]);
        let slice = self.staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.owner
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::Gpu(format!("explicit strand readback: {e}")))?;
        rx.recv()
            .map_err(|e| Error::Gpu(e.to_string()))?
            .map_err(|e| Error::Gpu(e.to_string()))?;
        let bytes = molla_core::gpu_readback!(slice).to_vec();
        self.staging.unmap();
        engine.check_device()?;
        self.set_pace(&bytes);
        Ok(bytes)
    }

    /// Wait for the queued steps and read the state back.
    pub fn read(&mut self, engine: &Engine) -> Result<ExplicitState> {
        let bytes = self.fetch(engine)?;
        let (states, rest) = bytes.split_at(self.states[0].size() as usize);
        let (links, status) = rest.split_at(self.links.size() as usize);
        let states: Vec<StateRecord> = bytemuck::pod_collect_to_vec(states);
        let links: Vec<LinkStateRecord> = bytemuck::pod_collect_to_vec(links);
        let status: Vec<u32> = bytemuck::pod_collect_to_vec(status);
        let motions = states
            .iter()
            .zip(&self.lattice.cells)
            .map(|(s, c)| {
                let both = |a: [f32; 4], b: [f32; 4]| {
                    std::array::from_fn(|i| f64::from(a[i]) + f64::from(b[i]))
                };
                let [x, y, z, _] = both(s.center, s.center_low);
                let q = Quat::from_array(both(s.rotation, s.rotation_low));
                let state = CellState {
                    center: Vec3::new(x, y, z),
                    rotation: q.normalize(),
                    velocity: vec3(s.velocity),
                    momentum: vec3(s.momentum),
                    omega: vec3(s.omega),
                    slip: [[0.0; 2]; 2],
                };
                motion(&state, c)
            })
            .collect();
        let damage = links[..self.lattice.links.len()]
            .iter()
            .map(|l| f64::from(l.slip[3]))
            .collect();
        if status[0] != 0 {
            return Err(invalid("explicit step diverged on the GPU"));
        }
        Ok(ExplicitState {
            motions,
            damage,
            fullest: status[1],
            fastest: f32::from_bits(status[2]).into(),
            missed: [
                1e-6 * f64::from(status[3] >> 16),
                1e-2 * f64::from(status[3] & 0xffff),
            ],
        })
    }
}

/// Put a saved state into the arrays of the CPU solver. Returns how many cells touch each cell.
pub(in crate::strands) fn decode(
    saved: &[u8],
    cells: &mut [CellState],
    links: &mut [LinkState],
) -> Vec<usize> {
    let (states, rest) = saved.split_at(size_of::<StateRecord>() * cells.len());
    let states: Vec<StateRecord> = bytemuck::pod_collect_to_vec(states);
    let rest: Vec<LinkStateRecord> =
        bytemuck::pod_collect_to_vec(&rest[..size_of::<LinkStateRecord>() * links.len()]);
    for (s, cell) in states.iter().zip(cells) {
        let both =
            |a: [f32; 4], b: [f32; 4]| std::array::from_fn(|i| f64::from(a[i]) + f64::from(b[i]));
        let [x, y, z, _] = both(s.center, s.center_low);
        cell.center = Vec3::new(x, y, z);
        cell.rotation = Quat::from_array(both(s.rotation, s.rotation_low)).normalize();
        (cell.velocity, cell.momentum, cell.omega) =
            (vec3(s.velocity), vec3(s.momentum), vec3(s.omega));
        let [a, b, c, d] = s.slip.map(f64::from);
        cell.slip = [[a, b], [c, d]];
    }
    for (l, link) in rest.iter().zip(links) {
        link.damage = l.slip[3].into();
        (link.slip, link.turn) = (vec3(l.slip), vec3(l.turn));
        if link.damage >= 1.0 {
            link.width = l.turn[3].into();
        } else {
            link.plastic = l.turn[3].into();
        }
        for (k, crushed) in link.crushed.iter_mut().enumerate() {
            *crushed = l.crushed[k / 4][k % 4].into();
        }
    }
    states.iter().map(|s| s.omega[3] as usize).collect()
}
