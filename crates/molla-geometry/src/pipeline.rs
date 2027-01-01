//! End-to-end CPU collision pipeline. `collide` runs broad + narrow
//! phase against the current state and writes the contact set into
//! `Contacts`.

use std::collections::HashMap;

use molla_core::Result;
use molla_math::{Real, Vec3};
use molla_sim::{Contacts, Model, ShapeGeometry, State};
use molla_storage::{Buffer, BufferUsage};

use super::broad_phase::{BroadPhase, ShapePair, brute_force_pairs};
use super::mesh_cache::ShapeCache;
use super::narrow_phase::{ContactManifold, pair_contact, pair_contact_cached};
use super::shape_world::{shape_world_aabb, shape_world_transform};

/// Largest distance, in the first shape's frame, a contact may move
/// between queries and keep its identifier.
const MATCH_DISTANCE: Real = 5e-4;
/// Smallest cosine between old and new normals for a contact to keep
/// its identifier.
const MATCH_NORMAL_DOT: Real = 0.9;

/// Stateful CPU collision pipeline: keeps the broad-phase scratch, the
/// mesh and hull data the narrow phase searches, and the contact
/// identifiers of the previous query.
///
/// Each shape pair reports contacts out to the larger margin plus the
/// larger gap of its shapes. With [`Self::set_speculative_time`], the
/// distance each pair can close within that time is added on top, so
/// fast bodies meet their contacts before they pass through.
#[derive(Default)]
pub struct CollisionPipeline {
    extra_shape_exclusions: std::collections::BTreeSet<(u32, u32)>,
    include_sensor_overlaps: bool,
    broad: BroadPhase,
    pair_buf: Vec<ShapePair>,
    /// The pairs the narrow phase takes, kept for its storage.
    narrow_pairs: Vec<ShapePair>,
    manifolds: Vec<ContactManifold>,
    shapes: ShapeCache,
    ids: ContactIds,
    speculative_time: Real,
    shape_speed: Vec<Real>,
    /// GPU LBVH broad phase. When set, replaces the CPU SAP pair
    /// generator.
    #[cfg(feature = "gpu")]
    gpu_broad: Option<GpuBroadPhaseState>,
    last_narrow_pairs: usize,
    last_broad_phase_pairs: usize,
}

#[cfg(feature = "gpu")]
struct GpuBroadPhaseState {
    lbvh: crate::LbvhBroadPhase,
    /// Reuse the previous frame's tree topology and only refit.
    refit_only: bool,
}

impl CollisionPipeline {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Axis the broad phase sweeps along, chosen from the poses of the first query of a scene. It
    /// decides the order of the contacts, so a resumed run takes it over with
    /// [`Self::resume_sweep_axis`].
    #[must_use]
    pub fn sweep_axis(&self) -> Option<usize> {
        self.broad.sweep_axis()
    }

    /// Sweep along `axis` (0 to 2) from the next query on; `None` chooses one again.
    pub fn resume_sweep_axis(&mut self, axis: Option<usize>) {
        self.broad.resume_sweep_axis(axis.filter(|&a| a < 3));
    }

    /// Number of triangle-mesh BVHs built by this pipeline since construction.
    pub fn mesh_bvh_build_count(&self) -> usize {
        self.shapes.builds()
    }

    /// Include sensor geometry for overlap queries or solvers that suppress sensor forces.
    pub fn with_sensor_overlaps(mut self, include: bool) -> Self {
        self.include_sensor_overlaps = include;
        self
    }

    /// Look ahead `time` seconds: each pair also reports contacts out to
    /// the distance its shapes can close in that time at their current
    /// velocities plus what gravity adds. Zero (the default) disables it.
    pub fn set_speculative_time(&mut self, time: Real) {
        self.speculative_time = if time.is_finite() { time.max(0.0) } else { 0.0 };
    }

    /// Shape pairs the narrow phase examined on the most recent query.
    #[must_use]
    pub fn last_narrow_phase_pairs(&self) -> usize {
        self.last_narrow_pairs
    }

    /// Enable the GPU LBVH broad phase in place of CPU SAP. Set
    /// `refit_only` for scenes whose shape topology is fixed so each
    /// frame only refits the tree.
    #[cfg(feature = "gpu")]
    pub fn enable_full_gpu_broad_phase(
        &mut self,
        engine: &molla_compute::Engine,
        initial_prim_capacity: usize,
        initial_pair_capacity: usize,
        refit_only: bool,
    ) -> Result<()> {
        let device = engine
            .device()
            .ok_or_else(|| molla_core::Error::Gpu("no GPU device".into()))?
            .clone();
        let queue = engine
            .queue()
            .ok_or_else(|| molla_core::Error::Gpu("no GPU queue".into()))?
            .clone();
        let lbvh = crate::LbvhBroadPhase::new(
            device,
            queue,
            initial_prim_capacity,
            initial_pair_capacity,
        )?;
        self.gpu_broad = Some(GpuBroadPhaseState { lbvh, refit_only });
        Ok(())
    }

    /// Toggle the cached LBVH refit-only flag at runtime. No-op when
    /// the GPU broad phase isn't enabled.
    #[cfg(feature = "gpu")]
    pub fn set_lbvh_refit_only(&mut self, refit_only: bool) {
        if let Some(state) = self.gpu_broad.as_mut() {
            state.refit_only = refit_only;
        }
    }

    /// Number of pairs returned by the broad phase on the most recent
    /// query, after filtering.
    #[must_use]
    pub fn last_broad_phase_pair_count(&self) -> usize {
        self.last_broad_phase_pairs
    }

    /// Run the broad and narrow phase and write into `contacts`.
    /// Returns the contact count.
    pub fn collide(
        &mut self,
        model: &Model,
        state: &State,
        contacts: &mut Contacts,
    ) -> Result<usize> {
        self.collide_filtered(model, state, contacts, |_, _| false)
    }

    /// Replace supplemental dense shape exclusions; rebuild these after topology edits.
    pub fn set_extra_shape_exclusions(
        &mut self,
        pairs: impl IntoIterator<Item = (molla_core::ShapeId, molla_core::ShapeId)>,
    ) {
        self.extra_shape_exclusions = pairs
            .into_iter()
            .map(|(a, b)| (a.0.min(b.0), a.0.max(b.0)))
            .collect();
    }

    /// Drop all shape pairs whose body pair is excluded; `None` denotes the world.
    pub fn collide_filtered(
        &mut self,
        model: &Model,
        state: &State,
        contacts: &mut Contacts,
        excluded: impl FnMut(Option<molla_core::BodyId>, Option<molla_core::BodyId>) -> bool,
    ) -> Result<usize> {
        self.collide_filtered_inner(model, state, contacts, excluded, None)
    }

    /// Refresh contacts using bounds prepared for this immutably borrowed model.
    pub fn collide_prepared(
        &mut self,
        bounds: &crate::shape_world::PreparedShapeBounds<'_>,
        state: &State,
        contacts: &mut Contacts,
        excluded: impl FnMut(Option<molla_core::BodyId>, Option<molla_core::BodyId>) -> bool,
    ) -> Result<usize> {
        self.collide_filtered_inner(bounds.model(), state, contacts, excluded, Some(bounds))
    }

    fn collide_filtered_inner(
        &mut self,
        model: &Model,
        state: &State,
        contacts: &mut Contacts,
        mut excluded: impl FnMut(Option<molla_core::BodyId>, Option<molla_core::BodyId>) -> bool,
        bounds: Option<&crate::shape_world::PreparedShapeBounds<'_>>,
    ) -> Result<usize> {
        contacts.clear();
        self.last_narrow_pairs = 0;
        self.last_broad_phase_pairs = 0;
        self.manifolds.clear();
        self.shapes.begin_query(
            model.meshes.len(),
            model.hulls.len(),
            bounds.and_then(|bounds| bounds.stamp()),
        );
        if model.shape_count < 2 {
            // Solvers bind the body CSR unconditionally, so size it anyway.
            self.ids.assign(model, state, &[]);
            push_contacts_into(contacts, &[], &[], model)?;
            return Ok(0);
        }
        self.measure_shape_speeds(model, state, bounds)?;
        let reach = broad_reach(model, self.speculative_time, &self.shape_speed);

        let broad_span = tracing::debug_span!("collision_broad_phase").entered();
        #[cfg(feature = "gpu")]
        let used_gpu_broad = self.run_gpu_broad_phase(model, state, reach)?;
        #[cfg(not(feature = "gpu"))]
        let used_gpu_broad = false;
        if !used_gpu_broad {
            if let Some(bounds) = bounds {
                self.broad
                    .sap_pairs_prepared(bounds, state, reach, &mut self.pair_buf);
            } else {
                self.broad
                    .sap_pairs(model, state, reach, &mut self.pair_buf);
            }
        }
        drop(broad_span);
        let filter_span = tracing::debug_span!("collision_pair_filter").entered();
        let bodies = model.shape_body.host()?;
        let body_id = |s: u32| {
            let b = bodies[s as usize];
            (b >= 0).then_some(molla_core::BodyId(b as u32))
        };
        let flags = model.shape_flags.host()?;
        self.pair_buf.retain(|p| {
            (self.include_sensor_overlaps
                || (flags[p.a as usize] | flags[p.b as usize]) & molla_sim::ShapeFlags::SENSOR == 0)
                && !excluded(body_id(p.a), body_id(p.b))
                && !self
                    .extra_shape_exclusions
                    .contains(&(p.a.min(p.b), p.a.max(p.b)))
        });
        self.last_broad_phase_pairs = self.pair_buf.len();
        drop(filter_span);
        for pair in &self.pair_buf {
            model.combined_shape_friction_coefficients(pair.a as usize, pair.b as usize)?;
        }

        let mut pairs = std::mem::take(&mut self.narrow_pairs);
        pairs.clear();
        for &pair in &self.pair_buf {
            if !used_gpu_broad
                && bounds.is_some_and(|bounds| {
                    !bounds.heightfield_may_contact(
                        state,
                        pair.a as usize,
                        self.broad.shape_aabb(pair.b as usize),
                    ) || !bounds.heightfield_may_contact(
                        state,
                        pair.b as usize,
                        self.broad.shape_aabb(pair.a as usize),
                    )
                })
            {
                continue;
            }
            pairs.push(pair);
        }
        prepare_shapes(&mut self.shapes, model, &pairs);
        let (cache, time, speed) = (&self.shapes, self.speculative_time, &self.shape_speed);
        let parts = crate::parallel::map_chunks(&pairs, |_, chunk| {
            let mut out = Vec::new();
            for &pair in chunk {
                let _span =
                    tracing::debug_span!("collision_pair", a = pair.a, b = pair.b).entered();
                let ahead = speculative_distance(time, speed, pair);
                pair_contact_cached(
                    model,
                    state,
                    pair,
                    model.default_restitution,
                    ahead,
                    &mut out,
                    Some(cache),
                );
            }
            out
        });
        for out in parts {
            self.manifolds.extend(out);
        }
        self.last_narrow_pairs = pairs.len();
        self.narrow_pairs = pairs;

        let _span = tracing::debug_span!("collision_contact_output").entered();
        let ids = self.ids.assign(model, state, &self.manifolds);
        push_contacts_into(contacts, &self.manifolds, &ids, model)?;
        Ok(self.manifolds.len())
    }

    /// Upper bound on each shape's surface speed over the look-ahead: its
    /// body's linear speed, plus angular speed times the reach of the
    /// shape from the body's centre of mass, plus the speed gravity adds
    /// in that time. Left empty without a speculative time.
    fn measure_shape_speeds(
        &mut self,
        model: &Model,
        state: &State,
        bounds: Option<&crate::shape_world::PreparedShapeBounds<'_>>,
    ) -> Result<()> {
        self.shape_speed.clear();
        if !(self.speculative_time > 0.0) {
            return Ok(());
        }
        let shape_body = model.shape_body.host()?;
        let body_q = state.body_q.host()?;
        let body_qd = state.body_qd.host()?;
        let body_com = model.body_com.host()?;
        let body_world = model.body_world.host()?;
        let gravity = model.gravity.host()?;
        for shape in 0..model.shape_count {
            let body = shape_body[shape];
            let speed = if body < 0 || body as usize >= body_qd.len() {
                0.0
            } else {
                let b = body as usize;
                let world = body_world.get(b).copied().unwrap_or(0).max(0) as usize;
                let fall = gravity.get(world).map_or(0.0, |g| g.length()) * self.speculative_time;
                let twist = body_qd[b];
                let com = body_q[b].transform_point(body_com.get(b).copied().unwrap_or(Vec3::ZERO));
                let aabb = match bounds {
                    Some(bounds) => bounds.world_aabb(state, shape, 0.0),
                    None => shape_world_aabb(model, state, shape, 0.0),
                };
                let reach = (aabb.min - com).abs().max((aabb.max - com).abs()).length();
                let reach = if reach.is_finite() { reach } else { 0.0 };
                let speed = twist.linear.length() + twist.angular.length() * reach + fall;
                if speed.is_finite() { speed } else { 0.0 }
            };
            self.shape_speed.push(speed);
        }
        Ok(())
    }

    /// GPU LBVH broad phase: build (or refit) and find pairs, then apply
    /// the same pair filters as SAP. True when it ran.
    #[cfg(feature = "gpu")]
    fn run_gpu_broad_phase(&mut self, model: &Model, state: &State, reach: Real) -> Result<bool> {
        let bp = match self.gpu_broad.as_mut() {
            Some(b) => b,
            None => return Ok(false),
        };
        let pairs = if bp.refit_only {
            bp.lbvh.refit_from_model(model, state, reach)?
        } else {
            bp.lbvh.dispatch_from_model(model, state, reach)?
        };
        self.pair_buf.clear();
        let shape_body = model.shape_body.host()?;
        let body_world = model.body_world.host()?;
        for k in 0..pairs.a.len() {
            let i = pairs.a[k];
            let j = pairs.b[k];
            let (a, b) = if i < j { (i, j) } else { (j, i) };
            if !super::broad_phase::pair_passes_filters(
                model, shape_body, body_world, a as usize, b as usize,
            ) {
                continue;
            }
            self.pair_buf.push(ShapePair { a, b });
        }
        Ok(true)
    }
}

/// Broad-phase slack covering every pair's detection distance.
fn broad_reach(model: &Model, time: Real, speed: &[Real]) -> Real {
    let widest = |values: &[Real]| values.iter().copied().fold(0.0, Real::max);
    let fastest = widest(speed);
    model.contact_margin.max(0.0)
        + widest(&model.shape_margin)
        + widest(&model.shape_gap)
        + 2.0 * time * fastest
}

/// Distance the shapes of `pair` can close within `time`.
fn speculative_distance(time: Real, speed: &[Real], pair: ShapePair) -> Real {
    let of = |shape: u32| speed.get(shape as usize).copied().unwrap_or(0.0);
    time * (of(pair.a) + of(pair.b))
}

/// Identifiers carried from one query to the next by matching each
/// pair's contacts against its previous ones.
#[derive(Default)]
struct ContactIds {
    previous: HashMap<(u32, u32), Vec<Anchor>>,
    next: u32,
}

/// A contact seen in the frame of the pair's first shape.
#[derive(Copy, Clone)]
struct Anchor {
    point: Vec3,
    normal: Vec3,
    id: u32,
}

impl ContactIds {
    fn assign(&mut self, model: &Model, state: &State, manifolds: &[ContactManifold]) -> Vec<u32> {
        let mut current: HashMap<(u32, u32), Vec<Anchor>> = HashMap::new();
        let mut ids = Vec::with_capacity(manifolds.len());
        let mut start = 0;
        while start < manifolds.len() {
            let key = (manifolds[start].a_shape, manifolds[start].b_shape);
            let end = start
                + manifolds[start..]
                    .iter()
                    .take_while(|m| (m.a_shape, m.b_shape) == key)
                    .count();
            let frame = shape_world_transform(model, state, key.0 as usize);
            let previous = self.previous.get(&key).map_or(&[][..], Vec::as_slice);
            let mut used = vec![false; previous.len()];
            let anchors = current.entry(key).or_default();
            for m in &manifolds[start..end] {
                let point = frame.inverse_transform_point(m.point);
                let normal = frame.rotation.conjugate() * m.normal;
                let matched = previous
                    .iter()
                    .enumerate()
                    .filter(|(k, old)| {
                        !used[*k]
                            && old.normal.dot(normal) > MATCH_NORMAL_DOT
                            && (old.point - point).length() < MATCH_DISTANCE
                    })
                    .min_by(|(_, x), (_, y)| {
                        (x.point - point)
                            .length_squared()
                            .total_cmp(&(y.point - point).length_squared())
                    })
                    .map(|(k, old)| (k, old.id));
                let id = match matched {
                    Some((k, id)) => {
                        used[k] = true;
                        id
                    }
                    None => {
                        let id = self.next;
                        self.next = self.next.wrapping_add(1);
                        id
                    }
                };
                anchors.push(Anchor { point, normal, id });
                ids.push(id);
            }
            start = end;
        }
        self.previous = current;
        ids
    }
}

/// Bring the mesh BVHs and hull faces the narrow phase will search for
/// `pairs` up to date for this query.
fn prepare_shapes(cache: &mut ShapeCache, model: &Model, pairs: &[ShapePair]) {
    for pair in pairs {
        let ga = model.shape_geometry[pair.a as usize];
        let gb = model.shape_geometry[pair.b as usize];
        for (geom, other) in [(ga, gb), (gb, ga)] {
            match geom {
                ShapeGeometry::TriMesh { mesh_id }
                    if !matches!(
                        other,
                        ShapeGeometry::Plane { .. } | ShapeGeometry::Sdf { .. }
                    ) =>
                {
                    if let Some(mesh) = model.meshes.get(mesh_id as usize) {
                        cache.prepare(mesh_id as usize, mesh);
                    }
                }
                ShapeGeometry::ConvexHull { hull_id } => {
                    if let Some(points) = model.hulls.get(hull_id as usize) {
                        cache.prepare_hull(hull_id as usize, points);
                    }
                }
                _ => {}
            }
        }
    }
}

/// Stateless brute-force pipeline: every pair against every other.
/// Mutates `contacts` in place and returns the number of contacts.
///
/// `pair_buf` is a scratch vector reused across calls.
pub fn collide(
    model: &Model,
    state: &State,
    contacts: &mut Contacts,
    pair_buf: &mut Vec<ShapePair>,
) -> Result<usize> {
    contacts.clear();
    if model.shape_count < 2 {
        push_contacts_into(contacts, &[], &[], model)?;
        return Ok(0);
    }
    brute_force_pairs(model, state, broad_reach(model, 0.0, &[]), pair_buf);
    let flags = model.shape_flags.host()?;
    pair_buf.retain(|p| {
        (flags[p.a as usize] | flags[p.b as usize]) & molla_sim::ShapeFlags::SENSOR == 0
    });
    let mut manifolds: Vec<ContactManifold> = Vec::with_capacity(pair_buf.len());
    for &pair in pair_buf.iter() {
        model.combined_shape_friction_coefficients(pair.a as usize, pair.b as usize)?;
        pair_contact(
            model,
            state,
            pair,
            model.default_friction,
            model.default_restitution,
            &mut manifolds,
        );
    }
    let ids: Vec<u32> = (0..manifolds.len() as u32).collect();
    push_contacts_into(contacts, &manifolds, &ids, model)?;
    Ok(manifolds.len())
}

fn push_contacts_into(
    contacts: &mut Contacts,
    manifolds: &[ContactManifold],
    ids: &[u32],
    model: &Model,
) -> Result<()> {
    let n = manifolds.len();
    if n > contacts.capacity {
        let cap = (n.max(64)).next_power_of_two();
        let rw = BufferUsage::StorageReadWrite;
        contacts.capacity = cap;
        contacts.a_index = Buffer::from_vec(vec![0u32; cap], rw);
        contacts.b_index = Buffer::from_vec(vec![0u32; cap], rw);
        contacts.a_shape = Buffer::from_vec(vec![u32::MAX; cap], rw);
        contacts.b_shape = Buffer::from_vec(vec![u32::MAX; cap], rw);
        contacts.point = Buffer::from_vec(vec![Vec3::ZERO; cap], rw);
        contacts.normal = Buffer::from_vec(vec![Vec3::ZERO; cap], rw);
        contacts.depth = Buffer::from_vec(vec![0.0; cap], rw);
        contacts.friction = Buffer::from_vec(vec![0.0; cap], rw);
        contacts.static_friction = Buffer::from_vec(vec![Real::NAN; cap], rw);
        contacts.rolling_friction = Buffer::from_vec(vec![0.0; cap], rw);
        contacts.torsional_friction = Buffer::from_vec(vec![0.0; cap], rw);
        contacts.restitution = Buffer::from_vec(vec![0.0; cap], rw);
    }

    let shape_body = model.shape_body.host()?;
    let a_index = contacts.a_index.host_mut()?;
    let b_index = contacts.b_index.host_mut()?;
    let a_shape = contacts.a_shape.host_mut()?;
    let b_shape = contacts.b_shape.host_mut()?;
    for (i, m) in manifolds.iter().enumerate() {
        a_index[i] = body_or_static(shape_body[m.a_shape as usize]);
        b_index[i] = body_or_static(shape_body[m.b_shape as usize]);
        a_shape[i] = m.a_shape;
        b_shape[i] = m.b_shape;
    }
    let point = contacts.point.host_mut()?;
    for (i, m) in manifolds.iter().enumerate() {
        point[i] = m.point;
    }
    let normal = contacts.normal.host_mut()?;
    for (i, m) in manifolds.iter().enumerate() {
        normal[i] = m.normal;
    }
    let depth = contacts.depth.host_mut()?;
    for (i, m) in manifolds.iter().enumerate() {
        depth[i] = m.depth;
    }
    let fric = contacts.friction.host_mut()?;
    for (i, m) in manifolds.iter().enumerate() {
        fric[i] = model.combined_shape_friction(m.a_shape as usize, m.b_shape as usize)?;
    }
    let stat = contacts.static_friction.host_mut()?;
    for (i, m) in manifolds.iter().enumerate() {
        stat[i] = model
            .combined_shape_friction_coefficients(m.a_shape as usize, m.b_shape as usize)?
            .mu_static;
    }
    let roll = contacts.rolling_friction.host_mut()?;
    for (i, m) in manifolds.iter().enumerate() {
        roll[i] = m.rolling_friction;
    }
    let tors = contacts.torsional_friction.host_mut()?;
    for (i, m) in manifolds.iter().enumerate() {
        tors[i] = m.torsional_friction;
    }
    let rest = contacts.restitution.host_mut()?;
    for (i, m) in manifolds.iter().enumerate() {
        rest[i] = m.restitution;
    }
    contacts.dist.clear();
    contacts.dist.extend(manifolds.iter().map(|m| m.separation));
    contacts.id.clear();
    contacts.id.extend_from_slice(ids);
    contacts.law_force.clear();
    contacts.impacting.clear();
    contacts.count = n as u32;

    build_body_contact_csr(contacts, model)?;
    Ok(())
}

/// Per-body CSR of contact indices for the GPU XPBD solver: count, then scatter.
fn build_body_contact_csr(contacts: &mut Contacts, model: &Model) -> Result<()> {
    let body_count = model.body_count;
    let n = contacts.count as usize;
    let mut counts = vec![0u32; body_count];
    {
        let a = contacts.a_index.host()?;
        let b = contacts.b_index.host()?;
        for c in 0..n {
            for body in [a[c], b[c]] {
                if body != STATIC_BODY && (body as usize) < body_count {
                    counts[body as usize] += 1;
                }
            }
        }
    }
    let mut offsets = Vec::with_capacity(body_count + 1);
    offsets.push(0u32);
    let mut acc = 0u32;
    for &c in &counts {
        acc += c;
        offsets.push(acc);
    }
    let total = acc as usize;
    let mut indices = vec![0u32; total];
    let mut cursor = vec![0u32; body_count];
    {
        let a = contacts.a_index.host()?;
        let b = contacts.b_index.host()?;
        for c in 0..n {
            for (body, tag) in [(a[c], 0), (b[c], Contacts::B_SIDE_BIT)] {
                if body != STATIC_BODY && (body as usize) < body_count {
                    let ix = offsets[body as usize] + cursor[body as usize];
                    indices[ix as usize] = c as u32 | tag;
                    cursor[body as usize] += 1;
                }
            }
        }
    }
    let need_offsets = body_count + 1;
    if contacts.body_contact_offsets.len() != need_offsets {
        contacts.body_contact_offsets = Buffer::from_vec(offsets, BufferUsage::StorageReadWrite);
    } else {
        contacts
            .body_contact_offsets
            .host_mut()?
            .copy_from_slice(&offsets);
    }
    if contacts.body_contact_indices.len() < total.max(1) {
        let cap = total.max(1).next_power_of_two();
        let mut buf = vec![0u32; cap];
        buf[..total].copy_from_slice(&indices);
        contacts.body_contact_indices = Buffer::from_vec(buf, BufferUsage::StorageReadWrite);
    } else {
        let dst = contacts.body_contact_indices.host_mut()?;
        dst[..total].copy_from_slice(&indices);
    }
    Ok(())
}

fn body_or_static(idx: i32) -> u32 {
    if idx < 0 { u32::MAX } else { idx as u32 }
}

/// Sentinel value written into `Contacts.a_index` / `b_index` when
/// the shape has no owning body (static-world). Solvers check this
/// to know they should skip updating that side.
pub const STATIC_BODY: u32 = u32::MAX;

#[cfg(test)]
mod tests {
    use super::*;
    use molla_math::Transform;

    fn manifold(a: u32, b: u32, point: Vec3) -> ContactManifold {
        ContactManifold {
            a_shape: a,
            b_shape: b,
            point,
            normal: Vec3::Y,
            depth: 0.0,
            separation: 0.0,
            friction: 0.0,
            rolling_friction: 0.0,
            torsional_friction: 0.0,
            restitution: 0.0,
        }
    }

    #[test]
    fn contact_ids_follow_points_that_stay_and_renew_those_that_move() {
        let mut model = Model::empty();
        model.shape_count = 2;
        model.shape_body = Buffer::from_vec(vec![-1, -1], BufferUsage::Storage);
        model.shape_transform =
            Buffer::from_vec(vec![Transform::IDENTITY; 2], BufferUsage::Storage);
        model.shape_geometry = vec![ShapeGeometry::Sphere { radius: 1.0 }; 2];
        let state = model.state().unwrap();
        let mut ids = ContactIds::default();
        let first = ids.assign(
            &model,
            &state,
            &[manifold(0, 1, Vec3::X), manifold(0, 1, Vec3::Z)],
        );
        assert_eq!(first, vec![0, 1]);
        let near = Vec3::Z + Vec3::splat(1e-4);
        let second = ids.assign(
            &model,
            &state,
            &[manifold(0, 1, near), manifold(0, 1, Vec3::X * 2.0)],
        );
        assert_eq!(second, vec![1, 2]);
        let swapped = ids.assign(&model, &state, &[manifold(1, 0, near)]);
        assert_eq!(swapped, vec![3]);
    }

    /// A box ridge crossing a box ridge 1 mm deep, the upper box turned about
    /// the vertical through the crossing from square to 0.5 degrees short of
    /// parallel in steps of 0.05 degrees: the manifold keeps the crossing at
    /// the exact depth, no point carrying a fifth of it enters or leaves the
    /// manifold or changes its identifier between steps, and the total push
    /// moves by less than a fifth of the depth per step.
    #[test]
    fn crossing_box_ridges_turning_toward_parallel_keep_their_loaded_contacts() {
        use crate::manifold::{Convex, convex_manifold};
        use molla_math::Quat;
        use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, SQRT_2};
        let half = Vec3::new(0.2, 0.2, 0.3);
        let depth = 1e-3;
        let reach = (half.x + half.y) * SQRT_2 - depth;
        let geometry = ShapeGeometry::Box { half_extents: half };
        let lower = Transform::new(Vec3::ZERO, Quat::from_rotation_z(FRAC_PI_4));
        let a = Convex::new(geometry, lower, &[], None);
        let mut model = Model::empty();
        model.shape_count = 2;
        model.shape_body = Buffer::from_vec(vec![-1, -1], BufferUsage::Storage);
        model.shape_transform = Buffer::from_vec(vec![lower; 2], BufferUsage::Storage);
        model.shape_geometry = vec![geometry; 2];
        let state = model.state().unwrap();
        let mut ids = ContactIds::default();
        let (mut before, mut problems) = (None::<(Vec<(u32, Real)>, Vec3)>, Vec::new());
        for step in 0..=1790 {
            let turn = (step as Real * 0.05).to_radians();
            let rotation =
                Quat::from_rotation_y(FRAC_PI_2 + turn) * Quat::from_rotation_z(FRAC_PI_4);
            let upper = Transform::new(Vec3::Y * reach, rotation);
            let b = Convex::new(geometry, upper, &[], None);
            let mut points = Vec::new();
            convex_manifold(&a, &b, 2e-3, &mut points);
            let deepest = points
                .iter()
                .map(|c| -c.separation)
                .fold(Real::MIN, Real::max);
            if (deepest - depth).abs() > 1e-9 {
                problems.push(format!("{step}: deepest {deepest}"));
            }
            let manifolds: Vec<ContactManifold> = points
                .iter()
                .map(|c| ContactManifold {
                    normal: c.normal,
                    depth: -c.separation,
                    separation: c.separation,
                    ..manifold(0, 1, c.midpoint())
                })
                .collect();
            let now: Vec<(u32, Real)> = ids
                .assign(&model, &state, &manifolds)
                .into_iter()
                .zip(points.iter().map(|c| c.separation))
                .collect();
            let push = points
                .iter()
                .filter(|c| c.separation < 0.0)
                .fold(Vec3::ZERO, |sum, c| sum + c.normal * -c.separation);
            if let Some((last, last_push)) = &before {
                let held = |set: &[(u32, Real)], id: u32| set.iter().any(|&(k, _)| k == id);
                let loaded = |set: &[(u32, Real)]| -> Vec<u32> {
                    set.iter()
                        .filter(|&&(_, s)| s < -0.2 * depth)
                        .map(|&(k, _)| k)
                        .collect()
                };
                let entered: Vec<u32> = loaded(&now)
                    .into_iter()
                    .filter(|&k| !held(last, k))
                    .collect();
                let left: Vec<u32> = loaded(last)
                    .into_iter()
                    .filter(|&k| !held(&now, k))
                    .collect();
                if !entered.is_empty()
                    || !left.is_empty()
                    || (push - *last_push).length() > 0.2 * depth
                {
                    problems.push(format!(
                        "{step}: entered {entered:?} left {left:?} push {push} from {last_push}"
                    ));
                }
            }
            before = Some((now, push));
        }
        assert!(
            problems.is_empty(),
            "{} steps: {problems:?}",
            problems.len()
        );
    }
}
