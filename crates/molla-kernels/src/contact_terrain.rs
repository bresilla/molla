//! Terrain rasters for tread contact and the GPU tread contact-feedback kernel:
//! heightfield, sinkage, friction and surface-velocity maps plus SDF primitives
//! and triangles, sampled by per-node bristle contact.

use bytemuck::{Pod, Zeroable};
use molla_core::{Error, Result};

const WORKGROUP_SIZE: u32 = 64;

#[path = "contact_terrain_feedback.rs"]
mod terrain_feedback;
pub use terrain_feedback::PreparedContactFeedback;
#[path = "soil_terrain_queries.rs"]
mod terrain_queries;
pub use terrain_queries::{PreparedSoilTerrainQueries, SoilTerrainSample};

/// Optional regular heightfield/material data for GPU tread contact feedback.
#[derive(Clone, Debug)]
pub struct ContactTerrain {
    pub origin: [f32; 2],
    pub spacing: f32,
    pub nx: u32,
    pub nz: u32,
    pub heights: Vec<f32>,
    pub friction: f32,
    pub friction_map: Option<Vec<f32>>,
    /// Optional row-major water/film depth samples in metres.
    pub water_film_map: Option<Vec<f32>>,
    /// Optional row-major plastic sinkage samples in metres for deformable
    /// terrain. This is sampled by GPU tread contact feedback so a
    /// CPU-updated Bekker heightfield can feed rut depth and rolling
    /// resistance into GPU tread contact.
    pub sinkage_map: Option<Vec<f32>>,
    /// Multiplier for Bekker-style rolling resistance from sampled sinkage:
    /// `F_rr = scale · Fz · sinkage / rolling_radius`.
    pub soil_rolling_resistance_scale: f32,
    /// World-space fallback terrain velocity in metres/second for moving belts
    /// or deformable surface flow.
    pub surface_velocity: [f32; 3],
    /// Optional row-major world-space terrain velocity samples in metres/second.
    ///
    /// When present, GPU tread contact feedback samples this field per tread node
    /// instead of applying the uniform `surface_velocity` everywhere. This lets
    /// moving belts, flowing soil/ruts, and deformable terrain expose local
    /// contact velocity without turning it into a viewer-only slip hack.
    pub surface_velocity_map: Option<Vec<[f32; 4]>>,
    /// Optional native SDF primitives for GPU tire-node contact.
    ///
    /// These are simple built-in primitives, not file/import formats. When
    /// present, tread contact kernels use closest signed distance/normal against
    /// them in addition to the flat/heightfield surface.
    pub sdf_primitives: Vec<ContactTerrainSdf>,
    /// Optional native triangle mesh patches for GPU tire-node contact.
    ///
    /// Each triangle is sampled by finite-triangle closest point, not vertical
    /// projection. This is the first GPU-side counterpart to
    /// `TriangleMeshTerrain::signed_distance_and_normal` for ramps, plates and
    /// mesh-edge contact.
    pub triangles: Vec<ContactTerrainTriangle>,
}

/// Simple GPU-side SDF primitive for tread contact.
#[derive(Clone, Copy, Debug)]
pub enum ContactTerrainSdf {
    Sphere {
        center: [f32; 3],
        radius: f32,
        friction: f32,
    },
    Box {
        center: [f32; 3],
        half_extents: [f32; 3],
        friction: f32,
    },
}

impl ContactTerrainSdf {
    pub fn sphere(center: [f32; 3], radius: f32, friction: f32) -> Self {
        Self::Sphere {
            center,
            radius: radius.max(1.0e-6),
            friction: friction.max(0.0),
        }
    }

    pub fn aabb(min: [f32; 3], max: [f32; 3], friction: f32) -> Self {
        let center = [
            0.5 * (min[0] + max[0]),
            0.5 * (min[1] + max[1]),
            0.5 * (min[2] + max[2]),
        ];
        let half_extents = [
            0.5 * (max[0] - min[0]).abs(),
            0.5 * (max[1] - min[1]).abs(),
            0.5 * (max[2] - min[2]).abs(),
        ];
        Self::Box {
            center,
            half_extents,
            friction: friction.max(0.0),
        }
    }

    fn gpu_rows(self) -> [[f32; 4]; 2] {
        match self {
            Self::Sphere {
                center,
                radius,
                friction,
            } => [
                [center[0], center[1], center[2], 1.0],
                [radius.max(1.0e-6), 0.0, 0.0, friction.max(0.0)],
            ],
            Self::Box {
                center,
                half_extents,
                friction,
            } => [
                [center[0], center[1], center[2], 2.0],
                [
                    half_extents[0].max(1.0e-6),
                    half_extents[1].max(1.0e-6),
                    half_extents[2].max(1.0e-6),
                    friction.max(0.0),
                ],
            ],
        }
    }
}

/// Simple GPU-side finite triangle for tread contact.
#[derive(Clone, Copy, Debug)]
pub struct ContactTerrainTriangle {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub c: [f32; 3],
    pub friction: f32,
}

impl ContactTerrainTriangle {
    pub fn new(a: [f32; 3], b: [f32; 3], c: [f32; 3], friction: f32) -> Self {
        Self {
            a,
            b,
            c,
            friction: friction.max(0.0),
        }
    }

    /// XZ-plane bounding sphere used by GPU finite-triangle contact kernels
    /// as the first cheap broadphase before closest-point triangle math.
    pub fn horizontal_bounding_sphere(&self) -> ([f32; 2], f32) {
        let center = [
            (self.a[0] + self.b[0] + self.c[0]) / 3.0,
            (self.a[2] + self.b[2] + self.c[2]) / 3.0,
        ];
        let radius = [self.a, self.b, self.c]
            .iter()
            .map(|p| {
                let dx = p[0] - center[0];
                let dz = p[2] - center[1];
                (dx * dx + dz * dz).sqrt()
            })
            .fold(1.0e-6_f32, f32::max);
        (center, radius)
    }

    fn gpu_rows(self) -> [[f32; 4]; 4] {
        let (center_xz, radius_xz) = self.horizontal_bounding_sphere();
        [
            [self.a[0], self.a[1], self.a[2], 0.0],
            [self.b[0], self.b[1], self.b[2], 0.0],
            [self.c[0], self.c[1], self.c[2], 0.0],
            [
                self.friction.max(0.0),
                center_xz[0],
                center_xz[1],
                radius_xz,
            ],
        ]
    }
}

#[derive(Clone, Copy, Debug)]
struct ContactTriangleBounds {
    min: [f32; 3],
    max: [f32; 3],
}

impl ContactTriangleBounds {
    fn from_triangle(tri: ContactTerrainTriangle) -> Self {
        Self {
            min: [
                tri.a[0].min(tri.b[0]).min(tri.c[0]),
                tri.a[1].min(tri.b[1]).min(tri.c[1]),
                tri.a[2].min(tri.b[2]).min(tri.c[2]),
            ],
            max: [
                tri.a[0].max(tri.b[0]).max(tri.c[0]),
                tri.a[1].max(tri.b[1]).max(tri.c[1]),
                tri.a[2].max(tri.b[2]).max(tri.c[2]),
            ],
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
            ],
        }
    }

    fn centroid(self) -> [f32; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }
}

#[derive(Clone, Copy, Debug)]
struct ContactTriangleBvhNode {
    bounds: ContactTriangleBounds,
    left: Option<usize>,
    right: Option<usize>,
    start: usize,
    count: usize,
}

/// Build a compact vec4 atlas for GPU finite-triangle BVH traversal.
///
/// Layout appended after the existing SDF and triangle rows:
/// - 3 vec4 rows per BVH node:
///   - row0: min.xyz, max.x
///   - row1: max.y, max.z, is_leaf, left_or_index_start
///   - row2: right_or_index_count, reserved, reserved, reserved
/// - packed triangle-index rows, four indices per vec4.
pub fn contact_terrain_bvh_rows(triangles: &[ContactTerrainTriangle]) -> (Vec<[f32; 4]>, u32, u32) {
    let bounds = triangles
        .iter()
        .copied()
        .map(ContactTriangleBounds::from_triangle)
        .collect::<Vec<_>>();
    let (nodes, indices) = build_contact_triangle_bvh(&bounds);
    let mut rows = Vec::with_capacity(nodes.len() * 3 + indices.len().div_ceil(4));
    for node in &nodes {
        let is_leaf = (node.count > 0) as u32 as f32;
        let left_or_start = node.left.unwrap_or(node.start) as f32;
        let right_or_count = node.right.unwrap_or(node.count) as f32;
        rows.push([
            node.bounds.min[0],
            node.bounds.min[1],
            node.bounds.min[2],
            node.bounds.max[0],
        ]);
        rows.push([
            node.bounds.max[1],
            node.bounds.max[2],
            is_leaf,
            left_or_start,
        ]);
        rows.push([right_or_count, 0.0, 0.0, 0.0]);
    }
    for chunk in indices.chunks(4) {
        let mut row = [0.0; 4];
        for (dst, &idx) in chunk.iter().enumerate() {
            row[dst] = idx as f32;
        }
        rows.push(row);
    }
    (rows, nodes.len() as u32, indices.len().div_ceil(4) as u32)
}

fn contact_primitive_rows(terrain: &ContactTerrain) -> (Vec<[f32; 4]>, u32, u32) {
    let mut rows = terrain
        .sdf_primitives
        .iter()
        .flat_map(|p| p.gpu_rows())
        .collect::<Vec<_>>();
    rows.extend(terrain.triangles.iter().flat_map(|tri| tri.gpu_rows()));
    let (bvh_rows, bvh_node_count, bvh_index_row_count) =
        contact_terrain_bvh_rows(&terrain.triangles);
    rows.extend(bvh_rows);
    (rows, bvh_node_count, bvh_index_row_count)
}

fn build_contact_triangle_bvh(
    bounds: &[ContactTriangleBounds],
) -> (Vec<ContactTriangleBvhNode>, Vec<usize>) {
    let mut indices: Vec<usize> = (0..bounds.len()).collect();
    let mut nodes = Vec::new();
    if !indices.is_empty() {
        build_contact_triangle_bvh_node(bounds, &mut indices, 0, bounds.len(), &mut nodes);
    }
    (nodes, indices)
}

fn build_contact_triangle_bvh_node(
    bounds: &[ContactTriangleBounds],
    indices: &mut [usize],
    start: usize,
    end: usize,
    nodes: &mut Vec<ContactTriangleBvhNode>,
) -> usize {
    const LEAF_SIZE: usize = 8;
    let mut node_bounds = bounds[indices[start]];
    for &ti in &indices[start + 1..end] {
        node_bounds = node_bounds.union(bounds[ti]);
    }
    let node_id = nodes.len();
    nodes.push(ContactTriangleBvhNode {
        bounds: node_bounds,
        left: None,
        right: None,
        start,
        count: end - start,
    });
    if end - start <= LEAF_SIZE {
        return node_id;
    }
    let mut centroid_min = bounds[indices[start]].centroid();
    let mut centroid_max = centroid_min;
    for &ti in &indices[start + 1..end] {
        let c = bounds[ti].centroid();
        for axis in 0..3 {
            centroid_min[axis] = centroid_min[axis].min(c[axis]);
            centroid_max[axis] = centroid_max[axis].max(c[axis]);
        }
    }
    let extents = [
        centroid_max[0] - centroid_min[0],
        centroid_max[1] - centroid_min[1],
        centroid_max[2] - centroid_min[2],
    ];
    let axis = if extents[0] >= extents[1] && extents[0] >= extents[2] {
        0
    } else if extents[2] >= extents[1] {
        2
    } else {
        1
    };
    if extents[axis] <= 1.0e-6 {
        return node_id;
    }
    indices[start..end].sort_by(|&a, &b| {
        bounds[a].centroid()[axis]
            .partial_cmp(&bounds[b].centroid()[axis])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mid = start + (end - start) / 2;
    let left = build_contact_triangle_bvh_node(bounds, indices, start, mid, nodes);
    let right = build_contact_triangle_bvh_node(bounds, indices, mid, end, nodes);
    nodes[node_id].left = Some(left);
    nodes[node_id].right = Some(right);
    nodes[node_id].start = 0;
    nodes[node_id].count = 0;
    nodes[node_id].bounds = nodes[left].bounds.union(nodes[right].bounds);
    node_id
}

#[derive(Clone, Debug)]
pub struct ContactFeedbackInput {
    pub positions: Vec<[f32; 4]>,
    pub velocities: Vec<[f32; 4]>,
    pub masses: Vec<f32>,
    pub tread_ids: Vec<u32>,
    /// Persistent bristle state, one entry per `tread_ids` slot.
    pub bristles: Vec<[f32; 4]>,
    /// Optional regular heightfield/material data for GPU contact feedback.
    pub terrain: Option<ContactTerrain>,
    pub params: ContactFeedbackParams,
}

/// GPU-resident regular terrain buffers for tread contact feedback.
///
/// This lets deformable-terrain owners such as the tire-MPM raster path feed
/// height/sinkage maps directly into tread contact kernels without CPU-side
/// terrain rasterization/upload.
pub struct ContactTerrainGpu<'a> {
    pub origin: [f32; 2],
    pub spacing: f32,
    pub nx: u32,
    pub nz: u32,
    pub heights: &'a wgpu::Buffer,
    pub friction: f32,
    pub friction_map: Option<&'a wgpu::Buffer>,
    pub water_film_map: Option<&'a wgpu::Buffer>,
    pub sinkage_map: Option<&'a wgpu::Buffer>,
    pub surface_velocity_map: Option<&'a wgpu::Buffer>,
    pub soil_rolling_resistance_scale: f32,
    pub surface_velocity: [f32; 3],
}

/// Scalar parameters for the first GPU tread contact feedback pass.
#[derive(Clone, Copy, Debug)]
pub struct ContactFeedbackParams {
    pub dt: f32,
    pub contact_band: f32,
    pub ground_y: f32,
    pub omega: f32,
    pub hub: [f32; 3],
    pub hub_vel: [f32; 3],
    pub heading: [f32; 3],
    pub rolling_radius: f32,
    pub normal_load_per_tread: f32,
    pub area_per_tread: f32,
    pub tread_shear_stiffness: f32,
    pub mu_static: f32,
    pub mu_dynamic: f32,
    pub bristle_damping: f32,
    pub cohesion: f32,
    pub bristle_relax_rate: f32,
}

impl Default for ContactFeedbackParams {
    fn default() -> Self {
        Self {
            dt: 1.0 / 240.0,
            contact_band: 0.05,
            ground_y: 0.0,
            omega: 0.0,
            hub: [0.0, 0.32, 0.0],
            hub_vel: [0.0; 3],
            heading: [1.0, 0.0, 0.0],
            rolling_radius: 0.32,
            normal_load_per_tread: 0.0,
            area_per_tread: 1.0e-3,
            tread_shear_stiffness: 2.6e6,
            mu_static: 1.0,
            mu_dynamic: 0.85,
            bristle_damping: 4.0e4,
            cohesion: 0.0,
            bristle_relax_rate: 25.0,
        }
    }
}

/// `(vx, vy, vz, count)` rows with `tire_dem_raster_surface_velocity_map`.
/// tread contact feedback consumes the same shape as `surface_velocity_map`.
/// This helper is intentionally strict about grid layout so a DEM velocity
/// map cannot be silently sampled against a different height/sinkage terrain.
pub fn contact_terrain_with_dem_surface_velocity(
    mut terrain: ContactTerrain,
    dem_velocity: &crate::tire_dem::TireDemSurfaceVelocityMap,
) -> Result<ContactTerrain> {
    let expected_len = terrain.nx as usize * terrain.nz as usize;
    if dem_velocity.nx != terrain.nx || dem_velocity.nz != terrain.nz {
        return Err(Error::Solver(
            "contact_terrain_dem_velocity: DEM velocity-map dimensions must match contact terrain"
                .into(),
        ));
    }
    if dem_velocity.rows.len() != expected_len {
        return Err(Error::Solver(
            "contact_terrain_dem_velocity: DEM velocity-map row count must match contact terrain"
                .into(),
        ));
    }
    let origin_ok = (dem_velocity.origin[0] - terrain.origin[0]).abs() <= 1.0e-5
        && (dem_velocity.origin[1] - terrain.origin[1]).abs() <= 1.0e-5;
    let spacing_ok = (dem_velocity.spacing - terrain.spacing).abs() <= 1.0e-6;
    if !origin_ok || !spacing_ok {
        return Err(Error::Solver(
            "contact_terrain_dem_velocity: DEM velocity-map grid must match contact terrain origin/spacing"
                .into(),
        ));
    }
    if dem_velocity.rows.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::Solver(
            "contact_terrain_dem_velocity: DEM velocity-map rows must be finite".into(),
        ));
    }
    terrain.surface_velocity_map = Some(dem_velocity.rows.clone());
    Ok(terrain)
}

/// Output from GPU tread contact force feedback.
#[derive(Clone, Debug)]
pub struct ContactFeedbackOutput {
    pub velocities: Vec<[f32; 4]>,
    pub bristles: Vec<[f32; 4]>,
    pub forces: Vec<[f32; 4]>,
}

/// GPU-resident output buffers from tread contact feedback.
///
/// This is the no-readback path for scene/solver pipelines that want the
/// feedback kernel to write updated node velocities, persistent bristles, and
/// per-node forces directly into GPU buffers for the next GPU stage. Use the
/// blocking `ContactFeedbackOutput` path only when CPU diagnostics or
/// tests need to inspect rows.
pub struct ContactFeedbackResidentOutput {
    pub node_count: usize,
    pub bristle_count: usize,
    pub velocities: wgpu::Buffer,
    pub bristles: wgpu::Buffer,
    pub forces: wgpu::Buffer,
}

/// Reusable per-patch accounting for GPU tread contact feedback output.
///
/// This intentionally summarizes the raw per-node force/bristle rows rather
/// than replacing them. Viewer overlays and rig reports can use it to spot
/// seam/triangle-contact regressions where the total force looks plausible
/// but bristle state collapses into one invisible row.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContactFeedbackPatchAccounting {
    pub force_row_count: usize,
    pub bristle_row_count: usize,
    pub total_force: [f32; 3],
    pub mean_force_n: f32,
    pub max_force_n: f32,
    pub mean_bristle_deflection_m: f32,
    pub max_bristle_deflection_m: f32,
}

impl ContactFeedbackPatchAccounting {
    pub fn is_finite(self) -> bool {
        self.total_force.iter().all(|v| v.is_finite())
            && self.mean_force_n.is_finite()
            && self.max_force_n.is_finite()
            && self.mean_bristle_deflection_m.is_finite()
            && self.max_bristle_deflection_m.is_finite()
    }
}

impl ContactFeedbackOutput {
    /// Summarize per-node force/bristle rows for contact-patch diagnostics.
    pub fn patch_accounting(&self) -> ContactFeedbackPatchAccounting {
        let mut force_row_count = 0usize;
        let mut total_force = [0.0_f32; 3];
        let mut force_sum = 0.0_f32;
        let mut max_force_n = 0.0_f32;
        for force in &self.forces {
            let f = [
                finite_f32_or(force[0], 0.0),
                finite_f32_or(force[1], 0.0),
                finite_f32_or(force[2], 0.0),
            ];
            let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
            if mag > 1.0e-6 {
                force_row_count += 1;
                total_force[0] += f[0];
                total_force[1] += f[1];
                total_force[2] += f[2];
                force_sum += mag;
                max_force_n = max_force_n.max(mag);
            }
        }

        let mut bristle_row_count = 0usize;
        let mut bristle_sum = 0.0_f32;
        let mut max_bristle_deflection_m = 0.0_f32;
        for bristle in &self.bristles {
            let bx = finite_f32_or(bristle[0], 0.0);
            let bz = finite_f32_or(bristle[1], 0.0);
            let mag = (bx * bx + bz * bz).sqrt();
            if mag > 1.0e-9 {
                bristle_row_count += 1;
                bristle_sum += mag;
                max_bristle_deflection_m = max_bristle_deflection_m.max(mag);
            }
        }

        ContactFeedbackPatchAccounting {
            force_row_count,
            bristle_row_count,
            total_force,
            mean_force_n: if force_row_count > 0 {
                force_sum / force_row_count as f32
            } else {
                0.0
            },
            max_force_n,
            mean_bristle_deflection_m: if bristle_row_count > 0 {
                bristle_sum / bristle_row_count as f32
            } else {
                0.0
            },
            max_bristle_deflection_m,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct ContactFeedbackUniforms {
    counts: [u32; 4],
    phys0: [f32; 4],
    hub: [f32; 4],
    hub_vel: [f32; 4],
    heading: [f32; 4],
    material0: [f32; 4],
    material1: [f32; 4],
    terrain_velocity: [f32; 4],
    terrain_origin: [f32; 4],
    terrain_dims: [u32; 4],
    soil0: [f32; 4],
}

/// GPU tread contact feedback: applies bristle brush forces to tread node
/// velocities and keeps the per-node bristle state.
pub struct ContactFeedbackKernel {
    device: wgpu::Device,
    identity: std::sync::Arc<()>,
    pipeline: wgpu::ComputePipeline,
    layout_io: wgpu::BindGroupLayout,
    layout_uniforms: wgpu::BindGroupLayout,
}

impl ContactFeedbackKernel {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("molla::contact_feedback"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/contact_feedback.wgsl").into(),
            ),
        });
        let layout_io = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::contact_feedback io"),
            entries: &[
                storage_entry(0, true),  // positions
                storage_entry(1, true),  // velocities
                storage_entry(2, true),  // masses
                storage_entry(3, true),  // tread ids
                storage_entry(4, true),  // bristle in
                storage_entry(5, false), // velocity out
                storage_entry(6, false), // bristle out
                storage_entry(7, false), // force out
                storage_entry(8, true),  // terrain heights
                storage_entry(9, true),  // terrain friction map
                storage_entry(10, true), // terrain water-film map
                storage_entry(11, true), // SDF primitive rows
                storage_entry(12, true), // terrain sinkage map
                storage_entry(13, true), // terrain surface velocity map
                storage_entry(14, true), // persistent hub state (F2a; dummy on blocking paths)
            ],
        });
        let layout_uniforms = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("molla::contact_feedback uniforms"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("molla::contact_feedback layout"),
            bind_group_layouts: &[Some(&layout_io), Some(&layout_uniforms)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("molla::contact_feedback pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("contact_feedback"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            device: device.clone(),
            identity: std::sync::Arc::new(()),
            pipeline,
            layout_io,
            layout_uniforms,
        }
    }

    pub fn dispatch_blocking(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ContactFeedbackInput,
    ) -> Result<ContactFeedbackOutput> {
        let n = input.positions.len();
        if n == 0 {
            return Err(Error::Solver(
                "contact_feedback: positions must not be empty".into(),
            ));
        }
        if input.velocities.len() != n || input.masses.len() != n {
            return Err(Error::Solver(
                "contact_feedback: position/velocity/mass lengths must match".into(),
            ));
        }
        if input.bristles.len() != input.tread_ids.len() {
            return Err(Error::Solver(
                "contact_feedback: bristle count must match tread_ids".into(),
            ));
        }
        if let Some(terrain) = &input.terrain {
            let expected = terrain.nx as usize * terrain.nz as usize;
            if terrain.nx == 0 || terrain.nz == 0 || terrain.heights.len() != expected {
                return Err(Error::Solver(
                    "contact_feedback: heightfield dimensions must match heights".into(),
                ));
            }
            if let Some(map) = &terrain.friction_map
                && map.len() != expected
            {
                return Err(Error::Solver(
                    "contact_feedback: friction_map dimensions must match heights".into(),
                ));
            }
            if let Some(map) = &terrain.water_film_map
                && map.len() != expected
            {
                return Err(Error::Solver(
                    "contact_feedback: water_film_map dimensions must match heights".into(),
                ));
            }
            if let Some(map) = &terrain.sinkage_map
                && map.len() != expected
            {
                return Err(Error::Solver(
                    "contact_feedback: sinkage_map dimensions must match heights".into(),
                ));
            }
            if let Some(map) = &terrain.surface_velocity_map
                && map.len() != expected
            {
                return Err(Error::Solver(
                    "contact_feedback: surface_velocity_map dimensions must match heights".into(),
                ));
            }
        }

        let usage_ro = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let usage_rw = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let vec4_bytes = |len: usize| (len.max(1) * core::mem::size_of::<[f32; 4]>()) as u64;
        let f32_bytes = |len: usize| (len.max(1) * core::mem::size_of::<f32>()) as u64;
        let u32_bytes = |len: usize| (len.max(1) * core::mem::size_of::<u32>()) as u64;
        let mk_buf = |label: &str, bytes: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(4),
                usage,
                mapped_at_creation: false,
            })
        };

        let pos_buf = mk_buf("contact_feedback positions", vec4_bytes(n), usage_ro);
        let vel_buf = mk_buf("contact_feedback velocities", vec4_bytes(n), usage_ro);
        let mass_buf = mk_buf("contact_feedback masses", f32_bytes(n), usage_ro);
        let tread_buf = mk_buf(
            "contact_feedback tread_ids",
            u32_bytes(input.tread_ids.len()),
            usage_ro,
        );
        let bristle_in_buf = mk_buf(
            "contact_feedback bristle_in",
            vec4_bytes(input.bristles.len()),
            usage_ro,
        );
        let vel_out_buf = mk_buf("contact_feedback vel_out", vec4_bytes(n), usage_rw);
        let bristle_out_buf = mk_buf(
            "contact_feedback bristle_out",
            vec4_bytes(input.bristles.len()),
            usage_rw,
        );
        let force_out_buf = mk_buf("contact_feedback force_out", vec4_bytes(n), usage_rw);
        let terrain_len = input
            .terrain
            .as_ref()
            .map(|t| t.heights.len())
            .unwrap_or(1)
            .max(1);
        let terrain_buf = mk_buf(
            "contact_feedback terrain_heights",
            f32_bytes(terrain_len),
            usage_ro,
        );
        let friction_buf = mk_buf(
            "contact_feedback terrain_friction",
            f32_bytes(terrain_len),
            usage_ro,
        );
        let water_buf = mk_buf(
            "contact_feedback terrain_water_film",
            f32_bytes(terrain_len),
            usage_ro,
        );
        let sinkage_buf = mk_buf(
            "contact_feedback terrain_sinkage",
            f32_bytes(terrain_len),
            usage_ro,
        );
        let velocity_map_buf = mk_buf(
            "contact_feedback terrain_surface_velocity",
            vec4_bytes(terrain_len),
            usage_ro,
        );
        let (primitive_rows, triangle_bvh_node_count, triangle_bvh_index_row_count): (
            Vec<[f32; 4]>,
            u32,
            u32,
        ) = input
            .terrain
            .as_ref()
            .map(contact_primitive_rows)
            .unwrap_or_default();
        let sdf_buf = mk_buf(
            "contact_feedback contact_primitives",
            vec4_bytes(primitive_rows.len()),
            usage_ro,
        );
        let uniform_buf = mk_buf(
            "contact_feedback uniforms",
            core::mem::size_of::<ContactFeedbackUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        queue.write_buffer(&pos_buf, 0, bytemuck::cast_slice(&input.positions));
        queue.write_buffer(&vel_buf, 0, bytemuck::cast_slice(&input.velocities));
        queue.write_buffer(&mass_buf, 0, bytemuck::cast_slice(&input.masses));
        if !input.tread_ids.is_empty() {
            queue.write_buffer(&tread_buf, 0, bytemuck::cast_slice(&input.tread_ids));
            queue.write_buffer(&bristle_in_buf, 0, bytemuck::cast_slice(&input.bristles));
            // Default output to input state so airborne tread slots remain defined.
            queue.write_buffer(&bristle_out_buf, 0, bytemuck::cast_slice(&input.bristles));
        }
        let (terrain_origin, terrain_dims): ([f32; 4], [u32; 4]) =
            if let Some(terrain) = &input.terrain {
                let material_flags = (terrain.friction_map.is_some() as u32)
                    | ((terrain.water_film_map.is_some() as u32) << 1)
                    | ((terrain.sinkage_map.is_some() as u32) << 2)
                    | ((terrain.surface_velocity_map.is_some() as u32) << 3);
                queue.write_buffer(&terrain_buf, 0, bytemuck::cast_slice(&terrain.heights));
                if let Some(map) = &terrain.friction_map {
                    queue.write_buffer(&friction_buf, 0, bytemuck::cast_slice(map));
                } else {
                    let flat = vec![terrain.friction; terrain_len];
                    queue.write_buffer(&friction_buf, 0, bytemuck::cast_slice(&flat));
                }
                if let Some(map) = &terrain.water_film_map {
                    queue.write_buffer(&water_buf, 0, bytemuck::cast_slice(map));
                } else {
                    let dry = vec![0.0_f32; terrain_len];
                    queue.write_buffer(&water_buf, 0, bytemuck::cast_slice(&dry));
                }
                if let Some(map) = &terrain.sinkage_map {
                    queue.write_buffer(&sinkage_buf, 0, bytemuck::cast_slice(map));
                } else {
                    let hard = vec![0.0_f32; terrain_len];
                    queue.write_buffer(&sinkage_buf, 0, bytemuck::cast_slice(&hard));
                }
                if let Some(map) = &terrain.surface_velocity_map {
                    queue.write_buffer(&velocity_map_buf, 0, bytemuck::cast_slice(map));
                } else {
                    let uniform_velocity = vec![
                        [
                            terrain.surface_velocity[0],
                            terrain.surface_velocity[1],
                            terrain.surface_velocity[2],
                            0.0,
                        ];
                        terrain_len
                    ];
                    queue.write_buffer(
                        &velocity_map_buf,
                        0,
                        bytemuck::cast_slice(&uniform_velocity),
                    );
                }
                if primitive_rows.is_empty() {
                    queue.write_buffer(&sdf_buf, 0, bytemuck::cast_slice(&[[0.0_f32; 4]]));
                } else {
                    queue.write_buffer(&sdf_buf, 0, bytemuck::cast_slice(&primitive_rows));
                }
                (
                    [
                        terrain.origin[0],
                        terrain.origin[1],
                        terrain.spacing,
                        terrain.friction,
                    ],
                    [terrain.nx, terrain.nz, 1, material_flags],
                )
            } else {
                queue.write_buffer(&terrain_buf, 0, bytemuck::cast_slice(&[0.0_f32]));
                queue.write_buffer(
                    &friction_buf,
                    0,
                    bytemuck::cast_slice(&[input.params.mu_static]),
                );
                queue.write_buffer(&water_buf, 0, bytemuck::cast_slice(&[0.0_f32]));
                queue.write_buffer(&sinkage_buf, 0, bytemuck::cast_slice(&[0.0_f32]));
                queue.write_buffer(&velocity_map_buf, 0, bytemuck::cast_slice(&[[0.0_f32; 4]]));
                queue.write_buffer(&sdf_buf, 0, bytemuck::cast_slice(&[[0.0_f32; 4]]));
                ([0.0, 0.0, 1.0, input.params.mu_static], [1, 1, 0, 0])
            };

        let p = input.params;
        let uniforms = ContactFeedbackUniforms {
            counts: [
                n as u32,
                input.tread_ids.len() as u32,
                input
                    .terrain
                    .as_ref()
                    .map(|t| t.sdf_primitives.len() as u32)
                    .unwrap_or(0),
                input
                    .terrain
                    .as_ref()
                    .map(|t| t.triangles.len() as u32)
                    .unwrap_or(0),
            ],
            phys0: [p.dt, p.contact_band, p.ground_y, p.omega],
            hub: [p.hub[0], p.hub[1], p.hub[2], p.rolling_radius],
            hub_vel: [
                p.hub_vel[0],
                p.hub_vel[1],
                p.hub_vel[2],
                p.normal_load_per_tread,
            ],
            heading: [p.heading[0], p.heading[1], p.heading[2], p.area_per_tread],
            material0: [
                p.tread_shear_stiffness,
                p.mu_static,
                p.mu_dynamic,
                p.bristle_damping,
            ],
            material1: [p.cohesion, p.bristle_relax_rate, 0.0, 0.0],
            terrain_velocity: input
                .terrain
                .as_ref()
                .map(|t| {
                    [
                        t.surface_velocity[0],
                        t.surface_velocity[1],
                        t.surface_velocity[2],
                        0.0,
                    ]
                })
                .unwrap_or([0.0; 4]),
            terrain_origin,
            terrain_dims,
            soil0: [
                input
                    .terrain
                    .as_ref()
                    .map(|t| t.soil_rolling_resistance_scale.max(0.0))
                    .unwrap_or(0.0),
                triangle_bvh_node_count as f32,
                triangle_bvh_index_row_count as f32,
                0.0,
            ],
        };
        queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let hub_state_dummy = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("contact_feedback hub-state dummy"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bg_io = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::contact_feedback io bg"),
            layout: &self.layout_io,
            entries: &[
                entry(0, &pos_buf),
                entry(1, &vel_buf),
                entry(2, &mass_buf),
                entry(3, &tread_buf),
                entry(4, &bristle_in_buf),
                entry(5, &vel_out_buf),
                entry(6, &bristle_out_buf),
                entry(7, &force_out_buf),
                entry(8, &terrain_buf),
                entry(9, &friction_buf),
                entry(10, &water_buf),
                entry(11, &sdf_buf),
                entry(12, &sinkage_buf),
                entry(13, &velocity_map_buf),
                entry(14, &hub_state_dummy),
            ],
        });
        let bg_uniforms = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::contact_feedback uniforms bg"),
            layout: &self.layout_uniforms,
            entries: &[entry(0, &uniform_buf)],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::contact_feedback encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("molla::contact_feedback pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg_io, &[]);
            pass.set_bind_group(1, &bg_uniforms, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
        }

        let stage_vel = stage_vec4(device, "contact_feedback stage vel", n);
        let stage_bristle = stage_vec4(
            device,
            "contact_feedback stage bristle",
            input.bristles.len(),
        );
        let stage_force = stage_vec4(device, "contact_feedback stage force", n);
        encoder.copy_buffer_to_buffer(&vel_out_buf, 0, &stage_vel, 0, vec4_bytes(n));
        encoder.copy_buffer_to_buffer(
            &bristle_out_buf,
            0,
            &stage_bristle,
            0,
            vec4_bytes(input.bristles.len()),
        );
        encoder.copy_buffer_to_buffer(&force_out_buf, 0, &stage_force, 0, vec4_bytes(n));
        queue.submit(std::iter::once(encoder.finish()));

        Ok(ContactFeedbackOutput {
            velocities: read_vec4(device, &stage_vel, "contact_feedback velocities")?,
            bristles: read_vec4(device, &stage_bristle, "contact_feedback bristles")?,
            forces: read_vec4(device, &stage_force, "contact_feedback forces")?,
        })
    }
    pub fn dispatch_blocking_with_gpu_terrain(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ContactFeedbackInput,
        terrain: &ContactTerrainGpu<'_>,
    ) -> Result<ContactFeedbackOutput> {
        let n = input.positions.len();
        if n == 0 {
            return Err(Error::Solver(
                "contact_feedback: positions must not be empty".into(),
            ));
        }
        if input.velocities.len() != n || input.masses.len() != n {
            return Err(Error::Solver(
                "contact_feedback: position/velocity/mass lengths must match".into(),
            ));
        }
        if input.bristles.len() != input.tread_ids.len() {
            return Err(Error::Solver(
                "contact_feedback: bristle count must match tread_ids".into(),
            ));
        }
        let terrain_len = terrain.nx as usize * terrain.nz as usize;
        if terrain.nx == 0
            || terrain.nz == 0
            || !terrain.spacing.is_finite()
            || terrain.spacing <= 0.0
        {
            return Err(Error::Solver(
                "contact_feedback: GPU terrain dimensions/spacing invalid".into(),
            ));
        }

        let usage_ro = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let usage_rw = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let vec4_bytes = |len: usize| (len.max(1) * core::mem::size_of::<[f32; 4]>()) as u64;
        let f32_bytes = |len: usize| (len.max(1) * core::mem::size_of::<f32>()) as u64;
        let u32_bytes = |len: usize| (len.max(1) * core::mem::size_of::<u32>()) as u64;
        let mk_buf = |label: &str, bytes: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(4),
                usage,
                mapped_at_creation: false,
            })
        };

        let pos_buf = mk_buf(
            "contact_feedback gpu-terrain positions",
            vec4_bytes(n),
            usage_ro,
        );
        let vel_buf = mk_buf(
            "contact_feedback gpu-terrain velocities",
            vec4_bytes(n),
            usage_ro,
        );
        let mass_buf = mk_buf(
            "contact_feedback gpu-terrain masses",
            f32_bytes(n),
            usage_ro,
        );
        let tread_buf = mk_buf(
            "contact_feedback gpu-terrain tread_ids",
            u32_bytes(input.tread_ids.len()),
            usage_ro,
        );
        let bristle_in_buf = mk_buf(
            "contact_feedback gpu-terrain bristle_in",
            vec4_bytes(input.bristles.len()),
            usage_ro,
        );
        let vel_out_buf = mk_buf(
            "contact_feedback gpu-terrain vel_out",
            vec4_bytes(n),
            usage_rw,
        );
        let bristle_out_buf = mk_buf(
            "contact_feedback gpu-terrain bristle_out",
            vec4_bytes(input.bristles.len()),
            usage_rw,
        );
        let force_out_buf = mk_buf(
            "contact_feedback gpu-terrain force_out",
            vec4_bytes(n),
            usage_rw,
        );
        let friction_default = mk_buf(
            "contact_feedback gpu-terrain friction default",
            f32_bytes(terrain_len),
            usage_ro,
        );
        let water_default = mk_buf(
            "contact_feedback gpu-terrain water default",
            f32_bytes(terrain_len),
            usage_ro,
        );
        let sinkage_default = mk_buf(
            "contact_feedback gpu-terrain sinkage default",
            f32_bytes(terrain_len),
            usage_ro,
        );
        let velocity_default = mk_buf(
            "contact_feedback gpu-terrain velocity default",
            vec4_bytes(terrain_len),
            usage_ro,
        );
        let sdf_buf = mk_buf(
            "contact_feedback gpu-terrain contact_primitives",
            vec4_bytes(1),
            usage_ro,
        );
        let uniform_buf = mk_buf(
            "contact_feedback gpu-terrain uniforms",
            core::mem::size_of::<ContactFeedbackUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        queue.write_buffer(&pos_buf, 0, bytemuck::cast_slice(&input.positions));
        queue.write_buffer(&vel_buf, 0, bytemuck::cast_slice(&input.velocities));
        queue.write_buffer(&mass_buf, 0, bytemuck::cast_slice(&input.masses));
        if !input.tread_ids.is_empty() {
            queue.write_buffer(&tread_buf, 0, bytemuck::cast_slice(&input.tread_ids));
            queue.write_buffer(&bristle_in_buf, 0, bytemuck::cast_slice(&input.bristles));
            queue.write_buffer(&bristle_out_buf, 0, bytemuck::cast_slice(&input.bristles));
        }
        if terrain.friction_map.is_none() {
            let flat = vec![terrain.friction; terrain_len];
            queue.write_buffer(&friction_default, 0, bytemuck::cast_slice(&flat));
        }
        if terrain.water_film_map.is_none() {
            let dry = vec![0.0_f32; terrain_len];
            queue.write_buffer(&water_default, 0, bytemuck::cast_slice(&dry));
        }
        if terrain.sinkage_map.is_none() {
            let hard = vec![0.0_f32; terrain_len];
            queue.write_buffer(&sinkage_default, 0, bytemuck::cast_slice(&hard));
        }
        if terrain.surface_velocity_map.is_none() {
            let uniform_velocity = vec![
                [
                    terrain.surface_velocity[0],
                    terrain.surface_velocity[1],
                    terrain.surface_velocity[2],
                    0.0,
                ];
                terrain_len
            ];
            queue.write_buffer(
                &velocity_default,
                0,
                bytemuck::cast_slice(&uniform_velocity),
            );
        }
        queue.write_buffer(&sdf_buf, 0, bytemuck::cast_slice(&[[0.0_f32; 4]]));

        let p = input.params;
        let material_flags = (terrain.friction_map.is_some() as u32)
            | ((terrain.water_film_map.is_some() as u32) << 1)
            | ((terrain.sinkage_map.is_some() as u32) << 2)
            | ((terrain.surface_velocity_map.is_some() as u32) << 3);
        let uniforms = ContactFeedbackUniforms {
            counts: [n as u32, input.tread_ids.len() as u32, 0, 0],
            phys0: [p.dt, p.contact_band, p.ground_y, p.omega],
            hub: [p.hub[0], p.hub[1], p.hub[2], p.rolling_radius],
            hub_vel: [
                p.hub_vel[0],
                p.hub_vel[1],
                p.hub_vel[2],
                p.normal_load_per_tread,
            ],
            heading: [p.heading[0], p.heading[1], p.heading[2], p.area_per_tread],
            material0: [
                p.tread_shear_stiffness,
                p.mu_static,
                p.mu_dynamic,
                p.bristle_damping,
            ],
            material1: [p.cohesion, p.bristle_relax_rate, 0.0, 0.0],
            terrain_velocity: [
                terrain.surface_velocity[0],
                terrain.surface_velocity[1],
                terrain.surface_velocity[2],
                0.0,
            ],
            terrain_origin: [
                terrain.origin[0],
                terrain.origin[1],
                terrain.spacing,
                terrain.friction,
            ],
            terrain_dims: [terrain.nx, terrain.nz, 1, material_flags],
            soil0: [
                terrain.soil_rolling_resistance_scale.max(0.0),
                0.0,
                0.0,
                0.0,
            ],
        };
        queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let friction_buf = terrain.friction_map.unwrap_or(&friction_default);
        let water_buf = terrain.water_film_map.unwrap_or(&water_default);
        let sinkage_buf = terrain.sinkage_map.unwrap_or(&sinkage_default);
        let velocity_map_buf = terrain.surface_velocity_map.unwrap_or(&velocity_default);
        let hub_state_dummy = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("contact_feedback hub-state dummy"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bg_io = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::contact_feedback gpu-terrain io bg"),
            layout: &self.layout_io,
            entries: &[
                entry(0, &pos_buf),
                entry(1, &vel_buf),
                entry(2, &mass_buf),
                entry(3, &tread_buf),
                entry(4, &bristle_in_buf),
                entry(5, &vel_out_buf),
                entry(6, &bristle_out_buf),
                entry(7, &force_out_buf),
                entry(8, terrain.heights),
                entry(9, friction_buf),
                entry(10, water_buf),
                entry(11, &sdf_buf),
                entry(12, sinkage_buf),
                entry(13, velocity_map_buf),
                entry(14, &hub_state_dummy),
            ],
        });
        let bg_uniforms = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::contact_feedback gpu-terrain uniforms bg"),
            layout: &self.layout_uniforms,
            entries: &[entry(0, &uniform_buf)],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::contact_feedback gpu-terrain encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("molla::contact_feedback gpu-terrain pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg_io, &[]);
            pass.set_bind_group(1, &bg_uniforms, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        let bytes_nodes = vec4_bytes(n);
        let bytes_bristles = vec4_bytes(input.bristles.len());
        let stage_vel = stage_vec4(device, "contact_feedback gpu-terrain stage vel", n);
        let stage_bristle = stage_vec4(
            device,
            "contact_feedback gpu-terrain stage bristle",
            input.bristles.len(),
        );
        let stage_force = stage_vec4(device, "contact_feedback gpu-terrain stage force", n);
        encoder.copy_buffer_to_buffer(&vel_out_buf, 0, &stage_vel, 0, bytes_nodes);
        encoder.copy_buffer_to_buffer(&bristle_out_buf, 0, &stage_bristle, 0, bytes_bristles);
        encoder.copy_buffer_to_buffer(&force_out_buf, 0, &stage_force, 0, bytes_nodes);
        queue.submit(std::iter::once(encoder.finish()));

        Ok(ContactFeedbackOutput {
            velocities: read_vec4(device, &stage_vel, "contact_feedback gpu vel")?,
            bristles: read_vec4(device, &stage_bristle, "contact_feedback gpu bristles")?,
            forces: read_vec4(device, &stage_force, "contact_feedback gpu forces")?,
        })
    }

    /// Read GPU-resident contact-feedback buffers back to typed host rows.
    ///
    /// The preferred scene/solver path is to pass
    /// [`ContactFeedbackResidentOutput`] buffers directly into the next
    /// GPU stage. CPU-driven viewer mirrors still need a single explicit seam
    /// for drawing, telemetry, or legacy state updates; keeping that seam here
    /// avoids each caller inventing its own staging-buffer copy layout.
    pub fn readback_resident_feedback_output(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output: &ContactFeedbackResidentOutput,
    ) -> Result<ContactFeedbackOutput> {
        let node_bytes = (output.node_count * core::mem::size_of::<[f32; 4]>()) as u64;
        let bristle_bytes = (output.bristle_count * core::mem::size_of::<[f32; 4]>()) as u64;
        if output.node_count == 0 {
            return Err(Error::Solver(
                "contact_feedback: resident readback has no node rows".into(),
            ));
        }
        let stage_vel = stage_vec4(
            device,
            "contact_feedback resident readback vel",
            output.node_count,
        );
        let stage_force = stage_vec4(
            device,
            "contact_feedback resident readback force",
            output.node_count,
        );
        let stage_bristle = if output.bristle_count > 0 {
            Some(stage_vec4(
                device,
                "contact_feedback resident readback bristle",
                output.bristle_count,
            ))
        } else {
            None
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::contact_feedback resident readback encoder"),
        });
        encoder.copy_buffer_to_buffer(&output.velocities, 0, &stage_vel, 0, node_bytes);
        encoder.copy_buffer_to_buffer(&output.forces, 0, &stage_force, 0, node_bytes);
        if let Some(stage) = stage_bristle.as_ref() {
            encoder.copy_buffer_to_buffer(&output.bristles, 0, stage, 0, bristle_bytes);
        }
        queue.submit(std::iter::once(encoder.finish()));

        Ok(ContactFeedbackOutput {
            velocities: read_vec4(device, &stage_vel, "contact_feedback resident velocities")?,
            bristles: if let Some(stage) = stage_bristle.as_ref() {
                read_vec4(device, stage, "contact_feedback resident bristles")?
            } else {
                Vec::new()
            },
            forces: read_vec4(device, &stage_force, "contact_feedback resident forces")?,
        })
    }

    pub fn dispatch_resident_with_gpu_terrain(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ContactFeedbackInput,
        terrain: &ContactTerrainGpu<'_>,
    ) -> Result<ContactFeedbackResidentOutput> {
        let n = input.positions.len();
        if n == 0 {
            return Err(Error::Solver(
                "contact_feedback: positions must not be empty".into(),
            ));
        }
        if input.velocities.len() != n || input.masses.len() != n {
            return Err(Error::Solver(
                "contact_feedback: position/velocity/mass lengths must match".into(),
            ));
        }
        if input.bristles.len() != input.tread_ids.len() {
            return Err(Error::Solver(
                "contact_feedback: bristle count must match tread_ids".into(),
            ));
        }
        let terrain_len = terrain.nx as usize * terrain.nz as usize;
        if terrain.nx == 0
            || terrain.nz == 0
            || !terrain.spacing.is_finite()
            || terrain.spacing <= 0.0
        {
            return Err(Error::Solver(
                "contact_feedback: GPU terrain dimensions/spacing invalid".into(),
            ));
        }

        let usage_ro = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let usage_rw = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let vec4_bytes = |len: usize| (len.max(1) * core::mem::size_of::<[f32; 4]>()) as u64;
        let f32_bytes = |len: usize| (len.max(1) * core::mem::size_of::<f32>()) as u64;
        let u32_bytes = |len: usize| (len.max(1) * core::mem::size_of::<u32>()) as u64;
        let mk_buf = |label: &str, bytes: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.max(4),
                usage,
                mapped_at_creation: false,
            })
        };

        let pos_buf = mk_buf(
            "contact_feedback resident positions",
            vec4_bytes(n),
            usage_ro,
        );
        let vel_buf = mk_buf(
            "contact_feedback resident velocities",
            vec4_bytes(n),
            usage_ro,
        );
        let mass_buf = mk_buf("contact_feedback resident masses", f32_bytes(n), usage_ro);
        let tread_buf = mk_buf(
            "contact_feedback resident tread_ids",
            u32_bytes(input.tread_ids.len()),
            usage_ro,
        );
        let bristle_in_buf = mk_buf(
            "contact_feedback resident bristle_in",
            vec4_bytes(input.bristles.len()),
            usage_ro,
        );
        let vel_out_buf = mk_buf("contact_feedback resident vel_out", vec4_bytes(n), usage_rw);
        let bristle_out_buf = mk_buf(
            "contact_feedback resident bristle_out",
            vec4_bytes(input.bristles.len()),
            usage_rw,
        );
        let force_out_buf = mk_buf(
            "contact_feedback resident force_out",
            vec4_bytes(n),
            usage_rw,
        );
        let friction_default = mk_buf(
            "contact_feedback resident friction default",
            f32_bytes(terrain_len),
            usage_ro,
        );
        let water_default = mk_buf(
            "contact_feedback resident water default",
            f32_bytes(terrain_len),
            usage_ro,
        );
        let sinkage_default = mk_buf(
            "contact_feedback resident sinkage default",
            f32_bytes(terrain_len),
            usage_ro,
        );
        let velocity_default = mk_buf(
            "contact_feedback resident velocity default",
            vec4_bytes(terrain_len),
            usage_ro,
        );
        let sdf_buf = mk_buf(
            "contact_feedback resident contact_primitives",
            vec4_bytes(1),
            usage_ro,
        );
        let uniform_buf = mk_buf(
            "contact_feedback resident uniforms",
            core::mem::size_of::<ContactFeedbackUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        queue.write_buffer(&pos_buf, 0, bytemuck::cast_slice(&input.positions));
        queue.write_buffer(&vel_buf, 0, bytemuck::cast_slice(&input.velocities));
        queue.write_buffer(&mass_buf, 0, bytemuck::cast_slice(&input.masses));
        if !input.tread_ids.is_empty() {
            queue.write_buffer(&tread_buf, 0, bytemuck::cast_slice(&input.tread_ids));
            queue.write_buffer(&bristle_in_buf, 0, bytemuck::cast_slice(&input.bristles));
            queue.write_buffer(&bristle_out_buf, 0, bytemuck::cast_slice(&input.bristles));
        }
        if terrain.friction_map.is_none() {
            let flat = vec![terrain.friction; terrain_len];
            queue.write_buffer(&friction_default, 0, bytemuck::cast_slice(&flat));
        }
        if terrain.water_film_map.is_none() {
            let dry = vec![0.0_f32; terrain_len];
            queue.write_buffer(&water_default, 0, bytemuck::cast_slice(&dry));
        }
        if terrain.sinkage_map.is_none() {
            let hard = vec![0.0_f32; terrain_len];
            queue.write_buffer(&sinkage_default, 0, bytemuck::cast_slice(&hard));
        }
        if terrain.surface_velocity_map.is_none() {
            let uniform_velocity = vec![
                [
                    terrain.surface_velocity[0],
                    terrain.surface_velocity[1],
                    terrain.surface_velocity[2],
                    0.0,
                ];
                terrain_len
            ];
            queue.write_buffer(
                &velocity_default,
                0,
                bytemuck::cast_slice(&uniform_velocity),
            );
        }
        queue.write_buffer(&sdf_buf, 0, bytemuck::cast_slice(&[[0.0_f32; 4]]));

        let p = input.params;
        let material_flags = (terrain.friction_map.is_some() as u32)
            | ((terrain.water_film_map.is_some() as u32) << 1)
            | ((terrain.sinkage_map.is_some() as u32) << 2)
            | ((terrain.surface_velocity_map.is_some() as u32) << 3);
        let uniforms = ContactFeedbackUniforms {
            counts: [n as u32, input.tread_ids.len() as u32, 0, 0],
            phys0: [p.dt, p.contact_band, p.ground_y, p.omega],
            hub: [p.hub[0], p.hub[1], p.hub[2], p.rolling_radius],
            hub_vel: [
                p.hub_vel[0],
                p.hub_vel[1],
                p.hub_vel[2],
                p.normal_load_per_tread,
            ],
            heading: [p.heading[0], p.heading[1], p.heading[2], p.area_per_tread],
            material0: [
                p.tread_shear_stiffness,
                p.mu_static,
                p.mu_dynamic,
                p.bristle_damping,
            ],
            material1: [p.cohesion, p.bristle_relax_rate, 0.0, 0.0],
            terrain_velocity: [
                terrain.surface_velocity[0],
                terrain.surface_velocity[1],
                terrain.surface_velocity[2],
                0.0,
            ],
            terrain_origin: [
                terrain.origin[0],
                terrain.origin[1],
                terrain.spacing,
                terrain.friction,
            ],
            terrain_dims: [terrain.nx, terrain.nz, 1, material_flags],
            soil0: [
                terrain.soil_rolling_resistance_scale.max(0.0),
                0.0,
                0.0,
                0.0,
            ],
        };
        queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let friction_buf = terrain.friction_map.unwrap_or(&friction_default);
        let water_buf = terrain.water_film_map.unwrap_or(&water_default);
        let sinkage_buf = terrain.sinkage_map.unwrap_or(&sinkage_default);
        let velocity_map_buf = terrain.surface_velocity_map.unwrap_or(&velocity_default);
        let hub_state_dummy = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("contact_feedback hub-state dummy"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bg_io = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::contact_feedback resident io bg"),
            layout: &self.layout_io,
            entries: &[
                entry(0, &pos_buf),
                entry(1, &vel_buf),
                entry(2, &mass_buf),
                entry(3, &tread_buf),
                entry(4, &bristle_in_buf),
                entry(5, &vel_out_buf),
                entry(6, &bristle_out_buf),
                entry(7, &force_out_buf),
                entry(8, terrain.heights),
                entry(9, friction_buf),
                entry(10, water_buf),
                entry(11, &sdf_buf),
                entry(12, sinkage_buf),
                entry(13, velocity_map_buf),
                entry(14, &hub_state_dummy),
            ],
        });
        let bg_uniforms = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("molla::contact_feedback resident uniforms bg"),
            layout: &self.layout_uniforms,
            entries: &[entry(0, &uniform_buf)],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("molla::contact_feedback resident encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("molla::contact_feedback resident pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg_io, &[]);
            pass.set_bind_group(1, &bg_uniforms, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(WORKGROUP_SIZE), 1, 1);
        }
        queue.submit(std::iter::once(encoder.finish()));

        Ok(ContactFeedbackResidentOutput {
            node_count: n,
            bristle_count: input.bristles.len(),
            velocities: vel_out_buf,
            bristles: bristle_out_buf,
            forces: force_out_buf,
        })
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn finite_f32_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

fn stage_vec4(device: &wgpu::Device, label: &str, len: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (len * core::mem::size_of::<[f32; 4]>()) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

fn read_vec4(device: &wgpu::Device, buf: &wgpu::Buffer, label: &str) -> Result<Vec<[f32; 4]>> {
    let slice = buf.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel::<Result<()>>();
    let label = label.to_string();
    let callback_label = label.clone();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        sender
            .send(r.map_err(|e| Error::Gpu(format!("{callback_label} readback: {e:?}"))))
            .ok();
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| Error::Gpu(format!("{label} readback poll: {e:?}")))?;
    receiver
        .recv()
        .map_err(|e| Error::Gpu(format!("{label} readback recv: {e:?}")))??;
    let data = slice.get_mapped_range().expect("mapped GPU buffer range");
    let out: Vec<[f32; 4]> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    buf.unmap();
    Ok(out)
}
