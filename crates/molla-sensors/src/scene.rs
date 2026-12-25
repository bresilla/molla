//! Owned, revisioned geometry/color snapshots with shared local-space mesh BVHs.

use crate::SceneRebuildPolicy;
use crate::readback::DeviceBuffer;
use crate::scene_deformable::{DeformableGeometry, DeformableShapes, ParticleCloud};
use crate::scene_geometry::{DEFAULT_QUERY_BYTES, SceneGeometry};
pub use crate::scene_identity::{
    SceneIdentitySnapshot, SensorBodyHandle, SensorSceneRemap, SensorShapeHandle,
};
use crate::scene_trace::SceneTrace;
use crate::texture::{LidarReflectivity, ShapeTexture, Texture};
use molla_compute::Engine;
use molla_core::{BodyId, Error, Result};
use molla_math::{Real, Transform, Vec3};
use molla_sim::{Model, SdfShape, ShapeGeometry, State, TriMesh};
use molla_storage::{Buffer, BufferUsage};
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};
use wgpu::util::DeviceExt;

/// A closest-hit hierarchy over a scene, shared by every query of one policy.
pub(crate) type SharedTrace = Arc<Mutex<SceneTrace>>;

static NEXT_SCENE: AtomicU64 = AtomicU64::new(1);

/// Owned-scene ray shape and LiDAR first/last index when any included geometry has an invalid pose.
pub const INVALID_SCENE_INDEX: i32 = -2;
/// Owned-scene ray distance and camera radial depth when the scene pose is invalid.
pub const INVALID_SCENE_DISTANCE: Real = -2.0;
/// Owned-scene camera shape ID when the scene pose is invalid; distinct from u32::MAX misses.
pub const INVALID_SCENE_SHAPE_ID: u32 = u32::MAX - 1;
/// Initial albedo of soft surfaces and particles in a sensor scene.
pub const DEFORMABLE_COLOR: Vec3 = Vec3::new(0.8, 0.8, 0.8);

/// Shape indices are scoped to this scene identity and geometry revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SceneStamp {
    pub scene_id: u64,
    pub geometry_revision: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsupportedGeometryPolicy {
    Reject,
    ReportAndSkip,
}

#[derive(Debug, Clone, Copy)]
pub struct SensorSceneOptions {
    pub unsupported: UnsupportedGeometryPolicy,
    pub max_vertices: usize,
    pub max_triangles: usize,
    /// Particle-cloud slots, each with one shape id after the deformable ids.
    pub particle_clouds: u32,
}

impl Default for SensorSceneOptions {
    fn default() -> Self {
        Self {
            unsupported: UnsupportedGeometryPolicy::Reject,
            max_vertices: 1_000_000,
            max_triangles: 1_000_000,
            particle_clouds: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct UnsupportedShape {
    pub shape_index: u32,
    pub kind: &'static str,
}

/// Immutable geometry/colors; queries consume live body poses from the caller's State.
/// Replacing the snapshot invalidates all previous revision-scoped shape indices.
pub struct SensorScene {
    pub(crate) device: Arc<wgpu::Device>,
    pub(crate) model: Model,
    pub(crate) geometry: SceneGeometry,
    pub(crate) deformable: Option<DeformableGeometry>,
    clouds: Vec<Option<ParticleCloud>>,
    colors: Vec<Vec3>,
    appearance: wgpu::Buffer,
    textures: Vec<Texture>,
    shape_textures: Vec<Option<ShapeTexture>>,
    reflectivity: Vec<Option<LidarReflectivity>>,
    mesh_uvs: Vec<Vec<[f32; 2]>>,
    source_meshes: HashMap<u32, u32>,
    masks: Buffer<u32>,
    max_query_bytes: u64,
    stamp: SceneStamp,
    options: SensorSceneOptions,
    unsupported: Vec<UnsupportedShape>,
    identities: SceneIdentitySnapshot,
    traces: Mutex<Vec<(SceneRebuildPolicy, SharedTrace)>>,
}

impl SensorScene {
    /// `vec4` words of the appearance buffer per shape id, ahead of the texels.
    pub const APPEARANCE_WORDS_PER_SHAPE: usize = 6;
    /// Bytes of one appearance `vec4` word.
    pub const APPEARANCE_WORD_BYTES: u64 = 16;

    pub fn from_model(
        engine: &Engine,
        source: &Model,
        options: SensorSceneOptions,
    ) -> Result<Self> {
        Self::from_model_with_query_budget(engine, source, options, DEFAULT_QUERY_BYTES)
    }

    /// Limit packed shape/mesh GPU payload; excludes model copies, host trees and refit/ray storage.
    pub fn from_model_with_query_budget(
        engine: &Engine,
        source: &Model,
        options: SensorSceneOptions,
        max_query_bytes: u64,
    ) -> Result<Self> {
        let scene_id = NEXT_SCENE
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| Error::Build("sensor scene identity exhausted".into()))?;
        let stamp = SceneStamp {
            scene_id,
            geometry_revision: 1,
        };
        Self::compile(engine, source, options, max_query_bytes, stamp, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn compile(
        engine: &Engine,
        source: &Model,
        options: SensorSceneOptions,
        max_query_bytes: u64,
        stamp: SceneStamp,
        previous: Option<&SceneIdentitySnapshot>,
        remap: Option<SensorSceneRemap<'_>>,
    ) -> Result<Self> {
        engine.check_device()?;
        let device = engine
            .device()
            .ok_or_else(|| Error::Gpu("sensor scene requires GPU".into()))?
            .clone();
        let n = source.shape_count;
        if [n, source.body_count].into_iter().any(|count| {
            (count as u64).checked_mul(32).is_none_or(|bytes| {
                bytes > device.limits().max_storage_buffer_binding_size
                    || bytes > device.limits().max_buffer_size
            })
        }) {
            return Err(Error::Build(
                "sensor scene: shape/body capacity exceeds GPU limits".into(),
            ));
        }
        if n > i32::MAX as usize
            || source.shape_geometry.len() != n
            || source.shape_body.len() != n
            || source.shape_transform.len() != n
            || source.shape_color.len() != n
        {
            return Err(Error::Build(
                "sensor scene: inconsistent shape arrays".into(),
            ));
        }
        let bodies = source.shape_body.host()?;
        SceneGeometry::check_source_budget(source, options, max_query_bytes, &device.limits())?;
        let transforms = source.shape_transform.host()?;
        let colors = source.shape_color.host()?;
        if colors
            .iter()
            .any(|color| !color.is_finite() || !color.as_vec3().is_finite())
        {
            return Err(Error::Build("sensor scene: non-finite shape color".into()));
        }
        for (&body, &pose) in bodies.iter().zip(transforms) {
            if body < -1 || body >= 0 && body as usize >= source.body_count {
                return Err(Error::Build(
                    "sensor scene: invalid shape body index".into(),
                ));
            }
            validate_pose(pose)?;
        }
        let identities =
            SceneIdentitySnapshot::build(stamp, source.body_count, bodies, previous, remap)?;
        let mut model = Model::empty();
        model.body_count = source.body_count;
        model.shape_count = n;
        model.shape_geometry = source.shape_geometry.clone();
        let mut kinds = Vec::with_capacity(n);
        let mut data = Vec::with_capacity(n);
        let mut remap = HashMap::new();
        let mut unsupported = Vec::new();
        let mut vertices = 0usize;
        let mut triangles = 0usize;
        for (shape, geometry) in source.shape_geometry.iter().copied().enumerate() {
            let mut mesh_source = None;
            let primitive = match geometry {
                ShapeGeometry::Sphere { radius } => Some((0, positive(Vec3::splat(radius))?)),
                ShapeGeometry::Plane { normal } => {
                    if !normal.is_finite() || normal.length_squared() < 1e-24 {
                        return Err(Error::Build("sensor scene: invalid plane".into()));
                    }
                    Some((1, (normal / normal.abs().max_element()).normalize()))
                }
                ShapeGeometry::Box { half_extents } => Some((2, positive(half_extents)?)),
                ShapeGeometry::Capsule {
                    half_height,
                    radius,
                } => Some((3, radial(half_height, radius, true)?)),
                ShapeGeometry::Cylinder {
                    half_height,
                    radius,
                } => Some((4, radial(half_height, radius, false)?)),
                ShapeGeometry::Cone {
                    half_height,
                    radius,
                } => Some((5, radial(half_height, radius, false)?)),
                ShapeGeometry::Ellipsoid { half_axes } => Some((6, positive(half_axes)?)),
                ShapeGeometry::TriMesh { mesh_id } => {
                    mesh_source = Some((0, mesh_id));
                    None
                }
                ShapeGeometry::Triangle { .. } => {
                    mesh_source = Some((1, shape as u32));
                    None
                }
                ShapeGeometry::Heightfield { field_id } => {
                    mesh_source = Some((2, field_id));
                    None
                }
                ShapeGeometry::ConvexHull { hull_id }
                    if source
                        .hulls
                        .get(hull_id as usize)
                        .is_some_and(|points| points.len() >= 4) =>
                {
                    mesh_source = Some((3, hull_id));
                    None
                }
                ShapeGeometry::Sdf { sdf_id } if (sdf_id as usize) < source.sdfs.len() => {
                    mesh_source = Some((4, sdf_id));
                    None
                }
                ShapeGeometry::RoundCylinder {
                    half_height,
                    radius,
                    border_radius,
                } => {
                    if !(border_radius as f32).is_finite() || border_radius < 0.0 {
                        return Err(Error::Build(
                            "sensor scene: invalid round cylinder border".into(),
                        ));
                    }
                    let dilated = ShapeGeometry::Cylinder {
                        half_height: half_height + border_radius,
                        radius: radius + border_radius,
                    };
                    model.shape_geometry[shape] = dilated;
                    Some((
                        4,
                        radial(half_height + border_radius, radius + border_radius, false)?,
                    ))
                }
                ShapeGeometry::ConvexHull { .. } | ShapeGeometry::Sdf { .. } => {
                    let kind = match geometry {
                        ShapeGeometry::ConvexHull { .. } => "ConvexHull",
                        _ => "Sdf",
                    };
                    if options.unsupported == UnsupportedGeometryPolicy::Reject {
                        return Err(Error::Build(format!(
                            "sensor scene: unsupported {kind} at shape {shape}"
                        )));
                    }
                    unsupported.push(UnsupportedShape {
                        shape_index: shape as u32,
                        kind,
                    });
                    None
                }
            };
            if let Some((kind, parameters)) = primitive {
                kinds.push(kind);
                data.push(parameters);
                continue;
            }
            kinds.push(0xff);
            data.push(Vec3::ZERO);
            if let Some(key) = mesh_source {
                let id = if let Some(&id) = remap.get(&key) {
                    id
                } else {
                    let mesh = match geometry {
                        ShapeGeometry::TriMesh { mesh_id } => {
                            let mesh = source.meshes.get(mesh_id as usize).ok_or_else(|| {
                                Error::Build("sensor scene: invalid mesh id".into())
                            })?;
                            check_budget(
                                vertices,
                                triangles,
                                mesh.vertices.len(),
                                mesh.indices.len(),
                                options,
                            )?;
                            mesh.clone()
                        }
                        ShapeGeometry::Triangle { v0, v1, v2 } => {
                            check_budget(vertices, triangles, 3, 1, options)?;
                            TriMesh {
                                vertices: vec![v0, v1, v2],
                                indices: vec![[0, 1, 2]],
                            }
                        }
                        ShapeGeometry::Heightfield { field_id } => {
                            let field =
                                source.heightfields.get(field_id as usize).ok_or_else(|| {
                                    Error::Build("sensor scene: invalid heightfield id".into())
                                })?;
                            field.validate()?;
                            let count = (field.nx as usize - 1)
                                .checked_mul(field.nz as usize - 1)
                                .and_then(|n| n.checked_mul(2))
                                .ok_or_else(|| {
                                    Error::Build("sensor scene: terrain triangle overflow".into())
                                })?;
                            check_budget(vertices, triangles, field.heights.len(), count, options)?;
                            let mut mesh = TriMesh {
                                vertices: Vec::with_capacity(field.heights.len()),
                                indices: Vec::with_capacity(count),
                            };
                            for z in 0..field.nz {
                                for x in 0..field.nx {
                                    mesh.vertices.push(
                                        field.origin
                                            + Vec3::new(
                                                x as Real * field.cell_size,
                                                field.sample(x, z),
                                                z as Real * field.cell_size_z,
                                            ),
                                    );
                                }
                            }
                            for z in 0..field.nz - 1 {
                                for x in 0..field.nx - 1 {
                                    let a = z * field.nx + x;
                                    mesh.indices.push([a, a + field.nx, a + 1]);
                                    mesh.indices.push([a + 1, a + field.nx, a + field.nx + 1]);
                                }
                            }
                            mesh
                        }
                        ShapeGeometry::ConvexHull { hull_id } => {
                            let points = &source.hulls[hull_id as usize];
                            if points.iter().any(|p| !p.is_finite()) {
                                return Err(Error::Build(
                                    "sensor scene: non-finite convex hull".into(),
                                ));
                            }
                            let hull = molla_geometry::convex_hull(points);
                            if hull.faces.is_empty() {
                                if options.unsupported == UnsupportedGeometryPolicy::Reject {
                                    return Err(Error::Build(format!(
                                        "sensor scene: degenerate ConvexHull at shape {shape}"
                                    )));
                                }
                                unsupported.push(UnsupportedShape {
                                    shape_index: shape as u32,
                                    kind: "ConvexHull",
                                });
                                continue;
                            }
                            check_budget(
                                vertices,
                                triangles,
                                hull.vertices.len(),
                                hull.faces.len(),
                                options,
                            )?;
                            TriMesh {
                                vertices: hull.vertices,
                                indices: hull.faces,
                            }
                        }
                        ShapeGeometry::Sdf { sdf_id } => {
                            let mesh = sdf_mesh(source.sdfs[sdf_id as usize])?;
                            check_budget(
                                vertices,
                                triangles,
                                mesh.vertices.len(),
                                mesh.indices.len(),
                                options,
                            )?;
                            mesh
                        }
                        _ => unreachable!(),
                    };
                    vertices += mesh.vertices.len();
                    triangles += mesh.indices.len();
                    let id = u32::try_from(model.meshes.len())
                        .map_err(|_| Error::Build("sensor scene: too many meshes".into()))?;
                    model.meshes.push(mesh);
                    remap.insert(key, id);
                    id
                };
                model.shape_geometry[shape] = ShapeGeometry::TriMesh { mesh_id: id };
            }
        }
        SceneGeometry::check_model_budget(&model, max_query_bytes, &device.limits())?;
        model.shape_body = uploaded(engine, bodies.to_vec())?;
        model.shape_transform = uploaded(engine, transforms.to_vec())?;
        model.shape_geom_kind = uploaded(engine, kinds)?;
        model.shape_geom_data = uploaded(engine, data)?;
        model.shape_color = uploaded(engine, colors.to_vec())?;
        let worlds = source.body_world.host()?;
        if !worlds.is_empty() && worlds.len() != source.body_count {
            return Err(Error::Build(
                "sensor scene: body world count differs from body count".into(),
            ));
        }
        model.body_world = Buffer::from_vec(worlds.to_vec(), BufferUsage::Storage);
        let mut mesh_uvs = vec![Vec::new(); model.meshes.len()];
        let mut source_meshes = HashMap::new();
        for (&(tag, source_id), &id) in &remap {
            if tag == 0 {
                source_meshes.insert(source_id, id);
            } else if tag == 2 {
                let field = &source.heightfields[source_id as usize];
                let (nx, nz) = (field.nx, field.nz);
                mesh_uvs[id as usize] = (0..nz)
                    .flat_map(|z| (0..nx).map(move |x| [x, z]))
                    .map(|[x, z]| [x as f32 / (nx - 1) as f32, z as f32 / (nz - 1) as f32])
                    .collect();
            }
        }
        let geometry = SceneGeometry::new(&device, &model, max_query_bytes, &mesh_uvs)?;
        let deformable = DeformableGeometry::new(&device, source, n as u32)?;
        let layer = deformable
            .as_ref()
            .map_or(0, |d| d.shapes.id_count() as usize);
        let all_colors: Vec<Vec3> = colors
            .iter()
            .copied()
            .chain(std::iter::repeat_n(
                DEFORMABLE_COLOR,
                layer + options.particle_clouds as usize,
            ))
            .collect();
        let shape_textures = vec![None; all_colors.len()];
        let reflectivity = vec![None; all_colors.len()];
        let appearance =
            appearance_buffer(&device, &all_colors, &shape_textures, &reflectivity, &[])?;
        Ok(Self {
            device,
            model,
            geometry,
            deformable,
            clouds: vec![None; options.particle_clouds as usize],
            colors: all_colors,
            appearance,
            textures: Vec::new(),
            shape_textures,
            reflectivity,
            mesh_uvs,
            source_meshes,
            masks: uploaded(
                engine,
                vec![u32::MAX; n + layer + options.particle_clouds as usize],
            )?,
            max_query_bytes,
            stamp,
            options,
            unsupported,
            identities,
            traces: Mutex::new(Vec::new()),
        })
    }

    pub fn stamp(&self) -> SceneStamp {
        self.stamp
    }

    /// The hierarchy queries of `policy` trace this scene through, built on
    /// the first such query from its poses; true when this call built it.
    pub(crate) fn shared_trace(
        &self,
        engine: &Engine,
        state: &State,
        policy: SceneRebuildPolicy,
    ) -> Result<(SharedTrace, bool)> {
        let mut traces = self
            .traces
            .lock()
            .map_err(|_| Error::Solver("sensor scene: trace cache poisoned".into()))?;
        if let Some((_, trace)) = traces.iter().find(|(p, _)| *p == policy) {
            return Ok((trace.clone(), false));
        }
        let trace = Arc::new(Mutex::new(SceneTrace::new(engine, self, state, policy)?));
        traces.push((policy, trace.clone()));
        Ok((trace, true))
    }

    /// Retain a cheap immutable identity snapshot alongside asynchronous results.
    pub fn identities(&self) -> SceneIdentitySnapshot {
        self.identities.clone()
    }
    pub fn mesh_count(&self) -> usize {
        self.model.meshes.len()
    }
    /// Allocated immutable query-atlas payload, including empty buffer padding.
    pub fn query_device_bytes(&self) -> u64 {
        self.geometry.device_bytes
            + self
                .deformable
                .as_ref()
                .map_or(0, DeformableGeometry::device_bytes)
    }
    /// Shape ids of soft surfaces and free particles, after the model shapes.
    pub fn deformable_shapes(&self) -> Option<DeformableShapes> {
        self.deformable.as_ref().map(|d| d.shapes)
    }
    /// Model shapes, deformable ids and particle-cloud ids: the length of `set_shape_colors`
    /// and the id range of hits.
    pub fn shape_id_count(&self) -> usize {
        self.colors.len()
    }
    /// Number of particle-cloud slots of `SensorSceneOptions::particle_clouds`.
    pub fn particle_cloud_slots(&self) -> u32 {
        self.clouds.len() as u32
    }
    /// Shape id that hits on cloud `slot` report; the last ids of the scene.
    pub fn particle_cloud_shape(&self, slot: u32) -> Option<u32> {
        (slot < self.particle_cloud_slots())
            .then(|| (self.colors.len() - self.clouds.len()) as u32 + slot)
    }
    pub fn particle_cloud(&self, slot: u32) -> Option<&ParticleCloud> {
        self.clouds.get(slot as usize)?.as_ref()
    }
    /// Trace `cloud` in `slot` from the next query on, or stop tracing the slot with `None`.
    /// The positions are read when a query is encoded, so set the cloud again whenever its
    /// buffer or count changes, for example after every granular step.
    pub fn set_particle_cloud(&mut self, slot: u32, cloud: Option<ParticleCloud>) -> Result<()> {
        let entry = self
            .clouds
            .get_mut(slot as usize)
            .ok_or_else(|| Error::Build(format!("sensor scene: no particle cloud slot {slot}")))?;
        if let Some(cloud) = &cloud {
            cloud.validate()?;
        }
        *entry = cloud;
        Ok(())
    }
    /// Albedo per shape id and the id count.
    pub(crate) fn colors(&self) -> (u32, &wgpu::Buffer) {
        (self.colors.len() as u32, &self.appearance)
    }
    pub(crate) fn masks(&self) -> &Buffer<u32> {
        &self.masks
    }
    /// Sensor visibility bits of every shape id, all set by default and after a model
    /// replacement. A query sees a shape only when its view mask shares a bit with them.
    pub fn shape_sensor_masks(&self) -> Result<&[u32]> {
        self.masks.host()
    }
    /// Replace the sensor masks of every shape id, in [`Self::set_shape_colors`] order.
    pub fn set_shape_sensor_masks(&mut self, engine: &Engine, masks: &[u32]) -> Result<()> {
        self.check_engine(engine)?;
        if masks.len() != self.masks.len() {
            return Err(Error::Build(format!(
                "sensor scene: {} sensor masks for {} shape ids",
                masks.len(),
                self.masks.len()
            )));
        }
        self.masks.host_mut()?.copy_from_slice(masks);
        self.masks.upload(engine.queue().expect("checked engine"))?;
        Ok(())
    }
    pub fn unsupported_shapes(&self) -> &[UnsupportedShape] {
        &self.unsupported
    }

    /// Replace the albedo cameras shade with and LiDAR returns scale by: model shapes in source
    /// order, then the deformable ids and the particle-cloud ids, written into the existing
    /// device buffers.
    pub fn set_shape_colors(&mut self, engine: &Engine, colors: &[Vec3]) -> Result<()> {
        engine.check_device()?;
        if !Arc::ptr_eq(engine.device().expect("checked engine"), &self.device) {
            return Err(Error::Gpu("sensor scene: foreign engine".into()));
        }
        if colors.len() != self.colors.len() {
            return Err(Error::Build(format!(
                "sensor scene: {} shape colors for {} shape ids",
                colors.len(),
                self.colors.len()
            )));
        }
        if colors
            .iter()
            .any(|color| !color.is_finite() || !color.as_vec3().is_finite())
        {
            return Err(Error::Build("sensor scene: non-finite shape color".into()));
        }
        let queue = engine.queue().expect("checked engine");
        let shapes = self.model.shape_color.len();
        self.model
            .shape_color
            .host_mut()?
            .copy_from_slice(&colors[..shapes]);
        self.model.shape_color.upload(queue)?;
        self.colors.copy_from_slice(colors);
        self.write_shape_appearance(queue);
        Ok(())
    }

    /// Store `texture` as texture `id`: an existing id is replaced, `texture_count()` appends.
    /// Cameras sample it on shapes bound with [`Self::set_shape_texture`], and LiDAR reads
    /// its luminance there or through [`Self::set_shape_reflectivity`].
    pub fn set_texture(&mut self, engine: &Engine, id: u32, texture: Texture) -> Result<()> {
        self.check_engine(engine)?;
        let mut textures = self.textures.clone();
        match (id as usize).cmp(&textures.len()) {
            std::cmp::Ordering::Less => textures[id as usize] = texture,
            std::cmp::Ordering::Equal => textures.push(texture),
            std::cmp::Ordering::Greater => {
                return Err(Error::Build(format!(
                    "sensor scene: texture {id} after {} textures",
                    textures.len()
                )));
            }
        }
        self.appearance = appearance_buffer(
            &self.device,
            &self.colors,
            &self.shape_textures,
            &self.reflectivity,
            &textures,
        )?;
        self.textures = textures;
        Ok(())
    }

    pub fn texture(&self, id: u32) -> Option<&Texture> {
        self.textures.get(id as usize)
    }

    pub fn texture_count(&self) -> u32 {
        self.textures.len() as u32
    }

    /// Bind a texture to model shape `shape`, or unbind it with `None`. Deformable and
    /// particle-cloud ids stay untextured.
    pub fn set_shape_texture(
        &mut self,
        engine: &Engine,
        shape: u32,
        binding: Option<ShapeTexture>,
    ) -> Result<()> {
        self.check_engine(engine)?;
        if shape as usize >= self.model.shape_count {
            return Err(Error::Build(format!(
                "sensor scene: shape {shape} is not a model shape"
            )));
        }
        if let Some(binding) = &binding {
            binding.validate()?;
            if binding.texture as usize >= self.textures.len() {
                return Err(Error::Build(format!(
                    "sensor scene: no texture {}",
                    binding.texture
                )));
            }
        }
        self.shape_textures[shape as usize] = binding;
        self.write_shape_appearance(engine.queue().expect("checked engine"));
        Ok(())
    }

    pub fn shape_texture(&self, shape: u32) -> Option<ShapeTexture> {
        self.shape_textures.get(shape as usize).copied().flatten()
    }

    /// Set the LiDAR reflectivity of shape id `shape`, or return it to the luminance of its
    /// camera albedo with `None`. Deformable and particle-cloud ids take a value only.
    pub fn set_shape_reflectivity(
        &mut self,
        engine: &Engine,
        shape: u32,
        reflectivity: Option<LidarReflectivity>,
    ) -> Result<()> {
        self.check_engine(engine)?;
        if shape as usize >= self.colors.len() {
            return Err(Error::Build(format!("sensor scene: no shape id {shape}")));
        }
        if let Some(r) = &reflectivity {
            r.validate()?;
            match r.texture {
                Some(_) if shape as usize >= self.model.shape_count => {
                    return Err(Error::Build(format!(
                        "sensor scene: shape {shape} has no UVs for a reflectivity texture"
                    )));
                }
                Some(t) if t.texture as usize >= self.textures.len() => {
                    return Err(Error::Build(format!(
                        "sensor scene: no texture {}",
                        t.texture
                    )));
                }
                _ => {}
            }
        }
        self.reflectivity[shape as usize] = reflectivity;
        self.write_shape_appearance(engine.queue().expect("checked engine"));
        Ok(())
    }

    pub fn shape_reflectivity(&self, shape: u32) -> Option<LidarReflectivity> {
        self.reflectivity.get(shape as usize).copied().flatten()
    }

    /// Replace the vertex UVs of model mesh `mesh`, one per vertex. Meshes start at zero UVs,
    /// heightfields at `(x / (nx - 1), z / (nz - 1))` of their grid.
    pub fn set_mesh_uvs(&mut self, engine: &Engine, mesh: u32, uvs: &[[f32; 2]]) -> Result<()> {
        self.check_engine(engine)?;
        let id = *self
            .source_meshes
            .get(&mesh)
            .ok_or_else(|| Error::Build(format!("sensor scene: mesh {mesh} is not traced")))?;
        let vertices = self.model.meshes[id as usize].vertices.len();
        if uvs.len() != vertices {
            return Err(Error::Build(format!(
                "sensor scene: {} UVs for {vertices} vertices",
                uvs.len()
            )));
        }
        if uvs.iter().flatten().any(|c| !c.is_finite()) {
            return Err(Error::Build("sensor scene: non-finite mesh UV".into()));
        }
        let words: Vec<u32> = uvs.iter().flatten().map(|c| c.to_bits()).collect();
        let offset = u64::from(self.geometry.uv_offsets[id as usize]) * 4;
        let queue = engine.queue().expect("checked engine");
        queue.write_buffer(&self.geometry.meshes, offset, bytemuck::cast_slice(&words));
        self.mesh_uvs[id as usize] = uvs.to_vec();
        Ok(())
    }

    /// Vertex UVs of model mesh `mesh`; empty while still all zero.
    pub fn mesh_uvs(&self, mesh: u32) -> Option<&[[f32; 2]]> {
        let id = *self.source_meshes.get(&mesh)?;
        Some(&self.mesh_uvs[id as usize])
    }

    /// Device bytes of colors, texture bindings and texels.
    pub fn appearance_device_bytes(&self) -> u64 {
        self.appearance.size()
    }

    fn write_shape_appearance(&self, queue: &wgpu::Queue) {
        let entries = shape_entries(
            &self.colors,
            &self.shape_textures,
            &self.reflectivity,
            &self.textures,
        );
        queue.write_buffer(&self.appearance, 0, bytemuck::cast_slice(&entries));
    }

    /// Compile a replacement with new handles; failures preserve geometry, revision and identities.
    pub fn replace_model(&mut self, engine: &Engine, source: &Model) -> Result<()> {
        self.replace(engine, source, None)
    }

    /// Preserve explicitly mapped handles; omitted old handles are retired, None entries are new.
    pub fn replace_model_with_remap(
        &mut self,
        engine: &Engine,
        source: &Model,
        remap: SensorSceneRemap<'_>,
    ) -> Result<()> {
        self.replace(engine, source, Some(remap))
    }

    fn replace(
        &mut self,
        engine: &Engine,
        source: &Model,
        remap: Option<SensorSceneRemap<'_>>,
    ) -> Result<()> {
        self.check_engine(engine)?;
        let revision = self
            .stamp
            .geometry_revision
            .checked_add(1)
            .ok_or_else(|| Error::Build("sensor scene revision exhausted".into()))?;
        let stamp = SceneStamp {
            scene_id: self.stamp.scene_id,
            geometry_revision: revision,
        };
        let replacement = Self::compile(
            engine,
            source,
            self.options,
            self.max_query_bytes,
            stamp,
            Some(&self.identities),
            remap,
        )?;
        let clouds = std::mem::take(&mut self.clouds);
        *self = replacement;
        self.clouds = clouds;
        Ok(())
    }

    pub fn resolve_body(&self, stamp: SceneStamp, shape_index: u32) -> Result<BodyId> {
        if stamp != self.stamp {
            return Err(Error::Solver(
                "sensor result belongs to another scene revision".into(),
            ));
        }
        let body = self
            .model
            .shape_body
            .host()?
            .get(shape_index as usize)
            .copied()
            .or_else(|| ((shape_index as usize) < self.shape_id_count()).then_some(-1))
            .ok_or_else(|| Error::Solver("sensor shape index out of range".into()))?;
        Ok(if body < 0 {
            BodyId::NONE
        } else {
            BodyId::from_index(body as usize)
        })
    }

    pub(crate) fn check_engine(&self, engine: &Engine) -> Result<()> {
        engine.check_device()?;
        if engine
            .device()
            .is_none_or(|d| !Arc::ptr_eq(d, &self.device))
        {
            return Err(Error::Gpu("sensor scene: foreign engine".into()));
        }
        Ok(())
    }
}

/// Shape entries of the appearance buffer, in `vec4` words.
///
/// - Entry `k < n` is `[r, g, b, record]` of shape id `k`; record 0 is untextured.
/// - Camera records start at `n + 2k`: `[scale, offset]`, then `[first texel, width, height,
///   sampler]`.
/// - Entry `3n + k` is `[reflectivity, record, 0, 0]`, a negative reflectivity reading the
///   albedo luminance; its texture record starts at `4n + 2k`.
/// - Texels follow at `APPEARANCE_WORDS_PER_SHAPE * n`, texture after texture, one linear
///   `[r, g, b, 0]` each.
fn shape_entries(
    colors: &[Vec3],
    bindings: &[Option<ShapeTexture>],
    reflectivity: &[Option<LidarReflectivity>],
    textures: &[Texture],
) -> Vec<[u32; 4]> {
    let n = colors.len();
    let mut first = Vec::with_capacity(textures.len());
    let mut next = (SensorScene::APPEARANCE_WORDS_PER_SHAPE * n) as u64;
    for texture in textures {
        first.push(next as u32);
        next += u64::from(texture.width()) * u64::from(texture.height());
    }
    let record = |b: &ShapeTexture| {
        let t = &textures[b.texture as usize];
        [
            [b.scale[0], b.scale[1], b.offset[0], b.offset[1]].map(f32::to_bits),
            [
                first[b.texture as usize],
                t.width(),
                t.height(),
                t.sampler.bits(),
            ],
        ]
    };
    let mut out = vec![[0u32; 4]; SensorScene::APPEARANCE_WORDS_PER_SHAPE * n];
    for (k, color) in colors.iter().enumerate() {
        let c = color.as_vec3();
        let camera = bindings[k].map_or(0, |_| (n + 2 * k) as u32);
        out[k] = [c.x.to_bits(), c.y.to_bits(), c.z.to_bits(), camera];
        if let Some(b) = &bindings[k] {
            out[n + 2 * k..n + 2 * k + 2].copy_from_slice(&record(b));
        }
        let lidar = reflectivity[k];
        let texture = lidar.and_then(|r| r.texture);
        out[3 * n + k] = [
            lidar.map_or(-1.0f32, |r| r.value).to_bits(),
            texture.map_or(0, |_| (4 * n + 2 * k) as u32),
            0,
            0,
        ];
        if let Some(b) = &texture {
            out[4 * n + 2 * k..4 * n + 2 * k + 2].copy_from_slice(&record(b));
        }
    }
    out
}

fn appearance_buffer(
    device: &wgpu::Device,
    colors: &[Vec3],
    bindings: &[Option<ShapeTexture>],
    reflectivity: &[Option<LidarReflectivity>],
    textures: &[Texture],
) -> Result<wgpu::Buffer> {
    let mut words = shape_entries(colors, bindings, reflectivity, textures);
    for texture in textures {
        words.extend(
            texture
                .texels()
                .iter()
                .map(|c| [c[0].to_bits(), c[1].to_bits(), c[2].to_bits(), 0]),
        );
    }
    if words.is_empty() {
        words.push([0; 4]);
    }
    let bytes = words.len() as u64 * SensorScene::APPEARANCE_WORD_BYTES;
    let limits = device.limits();
    if bytes > limits.max_storage_buffer_binding_size || bytes > limits.max_buffer_size {
        return Err(Error::Build(
            "sensor scene: textures exceed GPU buffer limits".into(),
        ));
    }
    Ok(
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("molla::scene appearance"),
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        }),
    )
}

fn uploaded<T: molla_storage::BufferElement>(engine: &Engine, values: Vec<T>) -> Result<Buffer<T>> {
    Ok(DeviceBuffer::from_host(engine, values, BufferUsage::Storage)?.buffer)
}

pub(crate) fn check_budget(
    v: usize,
    t: usize,
    more_v: usize,
    more_t: usize,
    options: SensorSceneOptions,
) -> Result<()> {
    if v.checked_add(more_v)
        .is_none_or(|n| n > options.max_vertices || n > u32::MAX as usize)
        || t.checked_add(more_t)
            .is_none_or(|n| n > options.max_triangles || n > i32::MAX as usize / 3)
    {
        return Err(Error::Build("sensor scene geometry budget exceeded".into()));
    }
    Ok(())
}

fn validate_pose(pose: Transform) -> Result<()> {
    if !pose.position.as_vec3().is_finite()
        || !pose.rotation.is_finite()
        || (pose.rotation.length_squared() - 1.0).abs() > 1e-6
    {
        return Err(Error::Build(
            "sensor scene requires finite rigid unit-quaternion transforms".into(),
        ));
    }
    Ok(())
}

fn positive(v: Vec3) -> Result<Vec3> {
    if !v.as_vec3().is_finite() || v.as_vec3().min_element() <= 0.0 {
        return Err(Error::Build(
            "sensor scene requires positive finite f32 dimensions".into(),
        ));
    }
    Ok(v)
}

fn radial(height: Real, radius: Real, zero_height: bool) -> Result<Vec3> {
    positive(Vec3::splat(radius))?;
    if !(height as f32).is_finite() || height < 0.0 || !zero_height && height as f32 <= 0.0 {
        return Err(Error::Build(
            "sensor scene: invalid radial shape height".into(),
        ));
    }
    Ok(Vec3::new(height, radius, 0.0))
}

/// Cells along the longest axis when an SDF shape is meshed for ray casting.
const SDF_CELLS: Real = 48.0;

/// Local half extents of an analytic SDF shape.
fn sdf_half_extents(sdf: SdfShape) -> Vec3 {
    match sdf {
        SdfShape::Torus { major, minor } => Vec3::new(major + minor, minor, major + minor),
        SdfShape::Sphere { r } => Vec3::splat(r),
        SdfShape::HelicalThread {
            major,
            minor,
            half_height,
            ..
        } => Vec3::new(major + minor, half_height + minor, major + minor),
    }
}

/// Zero level set of an analytic SDF shape as a triangle mesh in its local frame.
fn sdf_mesh(sdf: SdfShape) -> Result<TriMesh> {
    let half = sdf_half_extents(sdf);
    if !half.is_finite() || half.min_element() <= 0.0 {
        return Err(Error::Build("sensor scene: invalid SDF shape".into()));
    }
    let cell = 2.0 * half.max_element() / SDF_CELLS;
    let origin = -half - Vec3::splat(2.0 * cell);
    let count = |h: Real| (2.0 * h / cell).ceil() as u32 + 5;
    let (nx, ny, nz) = (count(half.x), count(half.y), count(half.z));
    let mut data = Vec::with_capacity((nx * ny * nz) as usize);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let p = origin + Vec3::new(x as Real, y as Real, z as Real) * cell;
                data.push(sdf.signed_distance(p));
            }
        }
    }
    let grid = molla_geometry::sdf_bake::SdfGrid {
        nx,
        ny,
        nz,
        origin,
        cell_size: cell,
        data,
    };
    let mesh = molla_geometry::marching_cubes::marching_cubes(&grid, 0.0);
    if mesh.indices.is_empty() {
        return Err(Error::Build(
            "sensor scene: SDF shape has no surface".into(),
        ));
    }
    Ok(mesh)
}
