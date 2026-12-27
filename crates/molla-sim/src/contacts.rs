//! `Contacts` — collision pipeline output, consumed by solvers.

use molla_math::{Real, Vec3};
use molla_storage::Buffer;

/// Active contact set produced by the collision pipeline. Reset each step.
///
/// `count` is the number of valid entries; the per-contact arrays are
/// sized to `capacity` and only entries `0..count` are meaningful.
///
/// **Per-body indexing**: the GPU XPBD solver iterates contacts
/// per-body — each thread processes the contacts that involve its
/// body without writing to anyone else's. The CSR layout
/// `body_contact_offsets` (length `body_count + 1`) +
/// `body_contact_indices` (length `2 * count` because every contact
/// shows up under both endpoints) is built by the collision pipeline
/// after each broad+narrow pass. Static-world peers (`STATIC_BODY`)
/// are deliberately excluded from the index — there's no body slot
/// to update for them.
#[derive(Debug)]
pub struct Contacts {
    /// Number of currently active contacts.
    pub count: u32,
    /// Allocated capacity. `count <= capacity`.
    pub capacity: usize,
    /// First body index, or `u32::MAX` for the static world.
    pub a_index: Buffer<u32>,
    /// Second body index, or `u32::MAX` for the static world.
    pub b_index: Buffer<u32>,
    /// First collider index, or `u32::MAX` for manually authored body-only contacts.
    pub a_shape: Buffer<u32>,
    /// Second collider index, or `u32::MAX` for manually authored body-only contacts.
    pub b_shape: Buffer<u32>,
    /// World-space contact point.
    pub point: Buffer<Vec3>,
    /// Contact normal pointing from `a` to `b`.
    pub normal: Buffer<Vec3>,
    /// Penetration depth (m).
    pub depth: Buffer<Real>,
    /// Friction coefficient at this contact.
    pub friction: Buffer<Real>,
    /// Static coefficient; NaN maps legacy manually authored contacts to `friction`.
    pub static_friction: Buffer<Real>,
    /// Rolling friction (μ_rolling) at this contact — opposes the
    /// angular velocity component perpendicular to the normal.
    pub rolling_friction: Buffer<Real>,
    /// Torsional friction (μ_torsional) at this contact — opposes
    /// the angular velocity component ALONG the normal (spinning).
    pub torsional_friction: Buffer<Real>,
    /// Restitution coefficient at this contact.
    pub restitution: Buffer<Real>,
    /// Signed distance between the surfaces (m), negative while they
    /// overlap. Host-side, one entry per contact the collision pipeline
    /// wrote; contacts with `depth < 0` lie in the gap and carry no force.
    pub dist: Vec<Real>,
    /// Identifier that a contact keeps across steps while its shapes stay
    /// in touch at the same place. Host-side, alongside `dist`.
    pub id: Vec<u32>,
    /// Owner flag of contacts whose force a force law outside the contact
    /// solve applies (track belts), holding that force on `b`; the contact
    /// solve skips them. Host-side; empty or `None` for unowned contacts.
    pub law_force: Vec<Option<Vec3>>,
    /// Rows an impact of the substep takes, so that no contact force acts on
    /// them. Empty when there is none.
    pub impacting: Vec<bool>,
    /// Rows whose pair touched in the previous substep and that no impact takes,
    /// which carry load from zero depth on. Empty when there is none.
    pub resting: Vec<bool>,

    /// CSR offsets into `body_contact_indices`, length `body_count + 1`.
    /// Body `i` owns entries `body_contact_indices[offsets[i]..offsets[i+1]]`.
    pub body_contact_offsets: Buffer<u32>,
    /// Packed contact indices, with the **sign bit reused** to encode
    /// which side of the contact the body is on:
    /// - top bit clear (`< 0x8000_0000`): body is the `a` side
    /// - top bit set: body is the `b` side, real index =
    ///   `value & 0x7fff_ffff`
    ///
    /// Decode helper: see [`Contacts::decode_index`].
    pub body_contact_indices: Buffer<u32>,
}

impl Contacts {
    /// Bit set in [`Contacts::body_contact_indices`] when the body is
    /// the `b` side of the contact.
    pub const B_SIDE_BIT: u32 = 0x8000_0000;

    /// Decode an entry from `body_contact_indices` into `(contact_idx, is_b_side)`.
    #[must_use]
    pub fn decode_index(packed: u32) -> (u32, bool) {
        (packed & !Self::B_SIDE_BIT, packed & Self::B_SIDE_BIT != 0)
    }

    /// Allocate a `Contacts` set with the given capacity. All entries are
    /// initialised to zero; `count` starts at 0.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        use molla_storage::BufferUsage::StorageReadWrite;
        Self {
            count: 0,
            capacity,
            a_index: Buffer::from_vec(vec![0; capacity], StorageReadWrite),
            b_index: Buffer::from_vec(vec![0; capacity], StorageReadWrite),
            a_shape: Buffer::from_vec(vec![u32::MAX; capacity], StorageReadWrite),
            b_shape: Buffer::from_vec(vec![u32::MAX; capacity], StorageReadWrite),
            point: Buffer::from_vec(vec![Vec3::ZERO; capacity], StorageReadWrite),
            normal: Buffer::from_vec(vec![Vec3::ZERO; capacity], StorageReadWrite),
            depth: Buffer::from_vec(vec![0.0; capacity], StorageReadWrite),
            friction: Buffer::from_vec(vec![0.0; capacity], StorageReadWrite),
            static_friction: Buffer::from_vec(vec![Real::NAN; capacity], StorageReadWrite),
            rolling_friction: Buffer::from_vec(vec![0.0; capacity], StorageReadWrite),
            torsional_friction: Buffer::from_vec(vec![0.0; capacity], StorageReadWrite),
            restitution: Buffer::from_vec(vec![0.0; capacity], StorageReadWrite),
            dist: Vec::new(),
            id: Vec::new(),
            law_force: Vec::new(),
            impacting: Vec::new(),
            resting: Vec::new(),
            body_contact_offsets: Buffer::from_vec(Vec::new(), StorageReadWrite),
            body_contact_indices: Buffer::from_vec(Vec::new(), StorageReadWrite),
        }
    }

    /// Mark all contacts as inactive (sets `count = 0`). Per-entry buffers
    /// are not zeroed — the solver should only consume `0..count`.
    pub fn clear(&mut self) {
        self.count = 0;
        self.dist.clear();
        self.id.clear();
        self.law_force.clear();
        self.impacting.clear();
        self.resting.clear();
    }

    /// Allocate device buffers and upload host data. Re-uploads every
    /// frame (the contact set turns over completely each step).
    #[cfg(feature = "gpu")]
    pub fn upload_to_device<D: molla_storage::BufferDevice + ?Sized>(
        &mut self,
        device: &D,
        queue: &wgpu::Queue,
    ) -> molla_core::Result<()> {
        macro_rules! up {
            ($field:ident) => {{
                self.$field.ensure_device(device)?;
                self.$field.upload(queue)?;
            }};
        }
        up!(a_index);
        up!(b_index);
        up!(point);
        up!(normal);
        up!(depth);
        up!(friction);
        up!(static_friction);
        up!(rolling_friction);
        up!(torsional_friction);
        up!(restitution);
        up!(body_contact_offsets);
        up!(body_contact_indices);
        Ok(())
    }
}
