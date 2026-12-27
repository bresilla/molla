use std::ops::Range;

use super::*;
use crate::{EqualityType, ShapeGeometry, eval_body_velocities, eval_fk};

/// Scene handles of an imported Model's rows: index `i` is Model row `i`.
#[derive(Clone, Debug)]
pub struct ModelImport {
    pub bodies: Vec<BodyHandle>,
    pub colliders: Vec<ColliderHandle>,
    pub joints: Vec<JointHandle>,
    /// The loop joint of a Connect or Weld row, the driven joint of a Joint row.
    pub equalities: Vec<JointHandle>,
    rows: Vec<JointRow>,
}

/// A Model joint row's geometry and its coordinate and rate ranges in that Model's state.
#[derive(Clone, Debug)]
struct JointRow {
    link: JointLink,
    coords: Range<usize>,
    dofs: Range<usize>,
}

fn unsupported(what: &str) -> Error {
    Error::Build(format!("RigidScene cannot import {what}"))
}

fn reject_unsupported(model: &Model) -> Result<()> {
    for (count, what) in [
        (model.particle_count, "particles"),
        (model.spring_count, "springs"),
        (model.tri_count, "cloth triangles"),
        (model.tet_count, "tetrahedra"),
        (model.cable_count, "particle cables"),
        (model.muscle_count, "muscles"),
        (model.soft_surfaces.len(), "soft surfaces"),
    ] {
        if count > 0 {
            return Err(unsupported(what));
        }
    }
    if !model.elastic_elements().is_empty() {
        return Err(unsupported("elastic elements"));
    }
    // Model layer items the scene does not author.
    let layer = &model.layer;
    let passive = &layer.passive;
    for (present, what) in [
        (!layer.sites.is_empty(), "sites"),
        (!layer.keyframes.is_empty(), "keyframes"),
        (!layer.tendons.is_empty(), "tendons"),
        (!layer.actuators.is_empty(), "general actuators"),
        (!passive.medium.is_inert(), "a fluid medium"),
        (
            passive.body_gravcomp.iter().any(|&g| g != 0.0),
            "gravity compensation",
        ),
        (
            passive.shape_fluid.iter().any(Option::is_some),
            "shape fluid models",
        ),
        (
            passive.joint_stiffness.iter().any(|&k| k != 0.0),
            "joint springs",
        ),
    ] {
        if present {
            return Err(unsupported(what));
        }
    }
    Ok(())
}

fn body_at(handles: &[BodyHandle], index: i32) -> Result<Option<BodyHandle>> {
    if index < 0 {
        return Ok(None);
    }
    handles
        .get(index as usize)
        .copied()
        .map(Some)
        .ok_or_else(|| Error::Build("model row references a missing body".into()))
}

fn collider_geometry(model: &Model, shape: usize) -> Result<ColliderGeometry> {
    let missing_asset = || Error::Build("model shape references a missing asset".into());
    Ok(match &model.shape_geometry[shape] {
        ShapeGeometry::Sphere { radius } => ColliderGeometry::Ball { radius: *radius },
        ShapeGeometry::Box { half_extents } => ColliderGeometry::Cuboid {
            half_extents: *half_extents,
        },
        ShapeGeometry::Capsule {
            half_height,
            radius,
        } => ColliderGeometry::Capsule {
            half_height: *half_height,
            radius: *radius,
        },
        ShapeGeometry::Cylinder {
            half_height,
            radius,
        } => ColliderGeometry::Cylinder {
            half_height: *half_height,
            radius: *radius,
        },
        ShapeGeometry::RoundCylinder {
            half_height,
            radius,
            border_radius,
        } => ColliderGeometry::RoundCylinder {
            half_height: *half_height,
            radius: *radius,
            border_radius: *border_radius,
        },
        ShapeGeometry::ConvexHull { hull_id } => ColliderGeometry::ConvexHull(
            model
                .hulls
                .get(*hull_id as usize)
                .ok_or_else(missing_asset)?
                .clone(),
        ),
        ShapeGeometry::TriMesh { mesh_id } => ColliderGeometry::TriMesh(
            model
                .meshes
                .get(*mesh_id as usize)
                .ok_or_else(missing_asset)?
                .clone(),
        ),
        ShapeGeometry::Heightfield { field_id } => ColliderGeometry::Heightfield(
            model
                .heightfields
                .get(*field_id as usize)
                .ok_or_else(missing_asset)?
                .clone(),
        ),
        ShapeGeometry::Plane { normal } => ColliderGeometry::Plane { normal: *normal },
        ShapeGeometry::Cone {
            half_height,
            radius,
        } => ColliderGeometry::Cone {
            half_height: *half_height,
            radius: *radius,
        },
        ShapeGeometry::Ellipsoid { half_axes } => ColliderGeometry::Ellipsoid {
            half_axes: *half_axes,
        },
        ShapeGeometry::Sdf { sdf_id } => {
            ColliderGeometry::Sdf(*model.sdfs.get(*sdf_id as usize).ok_or_else(missing_asset)?)
        }
        ShapeGeometry::Triangle { v0, v1, v2 } => ColliderGeometry::Triangle {
            v0: *v0,
            v1: *v1,
            v2: *v2,
        },
    })
}

/// Per-axis limits, locks, armature and speed caps of tree joint `j`.
fn import_axes(model: &Model, j: usize, kind: JointType) -> Result<[JointAxisSettings; 6]> {
    let offset = model.joint_dof_offset.host()?[j] as usize;
    let lower = model.joint_limit_lower.host()?;
    let upper = model.joint_limit_upper.host()?;
    let armature = model.joint_armature.host()?;
    let speed = model.joint_velocity_limit.host()?;
    let friction = model.joint_friction.host()?;
    let effort = model.joint_effort_limit.host()?;
    let compliance = model.joint_compliance.host()?;
    let mut axes = [JointAxisSettings::default(); 6];
    for axis in JointAxis::ALL {
        let Ok(dof) = axis.dof(kind) else {
            continue;
        };
        let k = offset + dof;
        if friction[k] != 0.0 {
            return Err(unsupported("joint friction"));
        }
        if effort[k].is_finite() {
            return Err(unsupported("joint effort limits"));
        }
        if compliance[k].enabled != 0 {
            return Err(unsupported("joint compliance"));
        }
        let setting = &mut axes[axis as usize];
        let (lo, hi) = (lower[k], upper[k]);
        if lo == 0.0 && hi == 0.0 {
            setting.locked = true;
        } else if lo.is_finite() && hi.is_finite() {
            setting.limits = Some([lo, hi]);
        } else if lo != Real::NEG_INFINITY || hi != Real::INFINITY {
            return Err(unsupported("one-sided joint limits"));
        }
        setting.armature = armature[k];
        setting.velocity_limit = speed[k].is_finite().then_some(speed[k]);
    }
    Ok(axes)
}

/// Radial limits of a Model distance joint; its other freedoms must be unconstrained.
fn import_distance(model: &Model, j: usize) -> Result<DistanceLimits> {
    let offset = model.joint_dof_offset.host()?[j] as usize;
    let lower = &model.joint_limit_lower.host()?[offset..offset + 6];
    let upper = &model.joint_limit_upper.host()?[offset..offset + 6];
    let free = (1..6).all(|k| lower[k] == Real::NEG_INFINITY && upper[k] == Real::INFINITY)
        && model.joint_armature.host()?[offset..offset + 6]
            .iter()
            .all(|&a| a == 0.0)
        && model.joint_velocity_limit.host()?[offset..offset + 6]
            .iter()
            .all(|v| !v.is_finite())
        && model.joint_friction.host()?[offset..offset + 6]
            .iter()
            .all(|&f| f == 0.0)
        && model.joint_effort_limit.host()?[offset..offset + 6]
            .iter()
            .all(|e| !e.is_finite());
    if !free {
        return Err(unsupported(
            "distance joints with per-axis limits or actuation",
        ));
    }
    let limits = DistanceLimits {
        min: lower[0].is_finite().then_some(lower[0]),
        max: upper[0].is_finite().then_some(upper[0]),
    };
    limits.validate()?;
    Ok(limits)
}

/// Copy `src` into `dst` and report whether any value changed.
fn copy_changed<T: Copy + PartialEq>(dst: &mut [T], src: &[T]) -> bool {
    let changed = dst != src;
    if changed {
        dst.copy_from_slice(src);
    }
    changed
}

fn length_mismatch() -> Error {
    Error::Solver("state or control layout does not match the scene".into())
}

impl RigidScene {
    /// Lift every row of a Model into scene handles, in row order, so dense body and shape order survive.
    pub fn from_model(model: &Model) -> Result<(Self, ModelImport)> {
        reject_unsupported(model)?;
        let mut d = Description::default();
        let mut import = ModelImport {
            bodies: Vec::with_capacity(model.body_count),
            colliders: Vec::with_capacity(model.shape_count),
            joints: Vec::with_capacity(model.joint_count),
            equalities: Vec::with_capacity(model.equality_count),
            rows: Vec::with_capacity(model.joint_count),
        };

        // Bodies.
        let flags = model.body_flags.host()?;
        let worlds = model.body_world.host()?;
        for b in 0..model.body_count {
            let kind = if flags[b] & BodyFlags::FIXED != 0 {
                BodyKind::Fixed
            } else if flags[b] & BodyFlags::KINEMATIC != 0 {
                BodyKind::Kinematic
            } else {
                BodyKind::Dynamic
            };
            let world =
                u32::try_from(worlds[b]).map_err(|_| unsupported("bodies outside every world"))?;
            let dynamic = kind == BodyKind::Dynamic;
            let handle = d.insert_body(BodyDesc {
                params: BodyParams {
                    mass: model.body_mass.host()?[b],
                    inertia: model.body_inertia.host()?[b],
                    com: model.body_com.host()?[b],
                    pose: model.initial_body_q.host()?[b],
                    flags: flags[b],
                    world: WorldId(world),
                },
                kind,
                linear_damping: if dynamic { model.linear_damping } else { 0.0 },
                angular_damping: if dynamic { model.angular_damping } else { 0.0 },
                ..BodyDesc::default()
            })?;
            if flags[b] & BodyFlags::KINEMATIC_DRIVEN != 0 {
                d.kinematic_acceleration
                    .insert(handle, model.body_kinematic_acceleration.host()?[b]);
            }
            import.bodies.push(handle);
        }

        // Shapes.
        let shape_flags = model.shape_flags.host()?;
        for s in 0..model.shape_count {
            for (value, what) in [
                (model.shape_rolling_friction.host()?[s], "rolling friction"),
                (
                    model.shape_torsional_friction.host()?[s],
                    "torsional friction",
                ),
            ] {
                if value != 0.0 && !value.is_nan() {
                    return Err(unsupported(what));
                }
            }
            for (values, what) in [
                (&model.shape_margin, "shape margins"),
                (&model.shape_gap, "shape gaps"),
            ] {
                if values.get(s).is_some_and(|&v| v != 0.0) {
                    return Err(unsupported(what));
                }
            }
            let pose = model.shape_transform.host()?[s];
            let mut desc = ColliderDesc::new(collider_geometry(model, s)?);
            desc.parent = body_at(&import.bodies, model.shape_body.host()?[s])?;
            desc.pose = pose;
            desc.friction = model.shape_friction.host()?[s];
            desc.restitution = model.shape_restitution.host()?[s];
            desc.contact_material = model.shape_contact_material[s];
            desc.surface_velocity = pose.rotation.conjugate() * model.shape_surface_velocity[s];
            desc.memberships = model.shape_collision_group.host()?[s];
            desc.filter = model.shape_collision_mask.host()?[s];
            desc.enabled = shape_flags[s] & ShapeFlags::COLLIDES != 0;
            desc.sensor = shape_flags[s] & ShapeFlags::SENSOR != 0;
            import.colliders.push(d.insert_collider(desc)?);
        }
        for &(a, b) in &model.shape_collision_filter_pairs {
            let [Some(&a), Some(&b)] = [a, b].map(|s| import.colliders.get(s as usize)) else {
                return Err(Error::Build(
                    "model exclusion references a missing shape".into(),
                ));
            };
            d.collider_pair_exclusions.insert((a.min(b), a.max(b)));
        }

        // Tree joints.
        let kinds = model.joint_type.host()?;
        let coord_offsets = model.joint_coord_offset.host()?;
        let dof_offsets = model.joint_dof_offset.host()?;
        for j in 0..model.joint_count {
            let kind = JointType::from_u32(kinds[j])
                .ok_or_else(|| Error::Build("unknown model joint kind".into()))?;
            if model.joint_reversed.host()?[j] != 0 {
                return Err(unsupported("reversed joints"));
            }
            let child = body_at(&import.bodies, model.joint_child.host()?[j])?
                .ok_or_else(|| Error::Build("model joint without a child body".into()))?;
            let desc = JointDesc {
                parent: body_at(&import.bodies, model.joint_parent.host()?[j])?,
                child,
                kind,
                frame_parent: model.joint_x_p.host()?[j],
                frame_child: model.joint_x_c.host()?[j],
                axis: model.joint_axis.host()?[j],
            };
            let (coords, dofs) = kind.coord_dof();
            let c = coord_offsets[j] as usize;
            let v = dof_offsets[j] as usize;
            import.rows.push(JointRow {
                link: JointLink {
                    kind,
                    axis: desc.axis,
                    parent: usize::try_from(model.joint_parent.host()?[j]).ok(),
                    child: model.joint_child.host()?[j] as usize,
                    frames: [desc.frame_parent, desc.frame_child],
                },
                coords: c..c + coords,
                dofs: v..v + dofs,
            });
            let handle = d.insert_joint(desc)?;
            if kind == JointType::Distance {
                d.distance_limits.insert(handle, import_distance(model, j)?);
            } else {
                d.joint_axes.insert(handle, import_axes(model, j, kind)?);
            }
            if kind == JointType::Cable {
                d.set_joint_cable(
                    handle,
                    CableParams {
                        stiffness_linear: model.joint_cable_stiffness_linear.host()?[j],
                        stiffness_bend: model.joint_cable_stiffness_bend.host()?[j],
                        damping_linear: model.joint_cable_damping_linear.host()?[j],
                        damping_bend: model.joint_cable_damping_bend.host()?[j],
                    },
                )?;
            }
            d.joint_settings.insert(
                handle,
                JointSettings {
                    enabled: model.joint_enabled.host()?[j] != 0,
                    contacts_enabled: true,
                },
            );
            import.joints.push(handle);
        }

        // Equality rows.
        let eq_kinds = model.equality_type.host()?;
        let eq_enabled = model.equality_enabled.host()?;
        for e in 0..model.equality_count {
            let enabled = eq_enabled[e] != 0;
            let handle = match EqualityType::from_u32(eq_kinds[e]) {
                Some(EqualityType::Joint) => {
                    let joint = |index: i32| {
                        usize::try_from(index)
                            .ok()
                            .and_then(|i| import.joints.get(i).copied())
                            .ok_or_else(|| {
                                Error::Build("joint equality references a missing joint".into())
                            })
                    };
                    let driven = joint(model.equality_joint_driven.host()?[e])?;
                    let driver = joint(model.equality_joint_driver.host()?[e])?;
                    if enabled {
                        if d.joint_equalities.contains_key(&driven) {
                            return Err(unsupported("two joint equalities driving one joint"));
                        }
                        let c = &model.equality_polycoef.host()?[e * 5..e * 5 + 5];
                        d.set_joint_equality(
                            driven,
                            Some(JointEquality {
                                driver,
                                polycoef: [c[0], c[1], c[2], c[3], c[4]],
                            }),
                        )?;
                    }
                    driven
                }
                Some(kind) => {
                    let a = body_at(&import.bodies, model.equality_body_a.host()?[e])?;
                    let b = body_at(&import.bodies, model.equality_body_b.host()?[e])?;
                    let anchors = [
                        model.equality_anchor_a.host()?[e],
                        model.equality_anchor_b.host()?[e],
                    ];
                    let mut rotation = if kind == EqualityType::Weld {
                        model.equality_relative_rotation.host()?[e]
                    } else {
                        Quat::IDENTITY
                    };
                    let (parent, child, [anchor_p, anchor_c]) = match (a, b) {
                        (_, Some(b)) => (a, b, anchors),
                        (Some(a), None) => {
                            rotation = rotation.conjugate();
                            (None, a, [anchors[1], anchors[0]])
                        }
                        (None, None) => {
                            return Err(unsupported("equality rows between two world anchors"));
                        }
                    };
                    let handle = d.insert_loop_joint(
                        JointDesc {
                            parent,
                            child,
                            kind: if kind == EqualityType::Weld {
                                JointType::Fixed
                            } else {
                                JointType::Ball
                            },
                            frame_parent: Transform::new(anchor_p, rotation),
                            frame_child: Transform::from_translation(anchor_c),
                            axis: Vec3::X,
                        },
                        None,
                    )?;
                    d.joint_settings.insert(
                        handle,
                        JointSettings {
                            enabled,
                            contacts_enabled: true,
                        },
                    );
                    handle
                }
                None => return Err(Error::Build("unknown model equality kind".into())),
            };
            import.equalities.push(handle);
        }

        // Gravity.
        let gravity = model.gravity.host()?;
        let mut worlds_gravity = Gravity::new(gravity.first().copied().unwrap_or(Vec3::new(
            0.0,
            -molla_math::GRAVITY,
            0.0,
        )));
        for (w, &g) in gravity.iter().enumerate().skip(1) {
            if g != worlds_gravity.default {
                worlds_gravity.worlds.insert(WorldId(w as u32), g);
            }
        }
        Ok((Self::from_description(d, worlds_gravity)?, import))
    }

    /// Load a Model-layout state and control: tree coordinates are authoritative and body poses
    /// and velocities follow from them. `None` means the layout of [`Self::model`].
    pub fn import_state(
        &mut self,
        import: Option<&ModelImport>,
        state: &State,
        control: &Control,
    ) -> Result<()> {
        let model = &self.snapshot.model;
        if state.body_q.host()?.len() != model.body_count
            || state.body_qd.host()?.len() != model.body_count
            || state.body_f.host()?.len() != model.body_count
            || control.body_external_f.host()?.len() != model.body_count
        {
            return Err(length_mismatch());
        }
        let ranges = self.joint_ranges(
            import,
            state.joint_q.host()?.len(),
            state.joint_qd.host()?.len(),
        )?;
        let mut next = self.snapshot.state.clone_host()?;
        let mut changed = copy_changed(next.body_q.host_mut()?, state.body_q.host()?)
            | copy_changed(next.body_qd.host_mut()?, state.body_qd.host()?)
            | copy_changed(next.body_f.host_mut()?, state.body_f.host()?);
        for (source, target) in &ranges {
            changed |= copy_changed(
                &mut next.joint_q.host_mut()?[target.0.clone()],
                &state.joint_q.host()?[source.0.clone()],
            );
            changed |= copy_changed(
                &mut next.joint_qd.host_mut()?[target.1.clone()],
                &state.joint_qd.host()?[source.1.clone()],
            );
        }
        if changed {
            if import.is_some() {
                for (&body, &joint) in &self.snapshot.roots {
                    let desc = &self.description.bodies[&body];
                    if desc.enabled && desc.kind == BodyKind::Dynamic {
                        seed_joint(&self.snapshot.model, &mut next, joint)?;
                    }
                }
            }
            let held = self.coupling_values(self.state())?;
            self.place_couplings(&mut next, &held)?;
            eval_fk(&self.snapshot.model, &mut next)?;
            eval_body_velocities(&self.snapshot.model, &mut next)?;
            self.commit_state(next)?;
            self.activate_all();
            self.snapshot.stamp = SceneStamp(Arc::new(()));
            self.state_edit_stamp = self.snapshot.stamp.clone();
            self.state_base_stamp = self.state_edit_stamp.clone();
            self.body_state_stamps.clear();
            self.revision += 1;
        }
        self.import_control(&ranges, control)
    }

    /// Write scene state in a Model's layout. Rows without a scene tree joint are measured from bodies.
    pub fn export_state(&self, import: Option<&ModelImport>, state: &mut State) -> Result<()> {
        let current = &self.snapshot.state;
        if state.body_q.host()?.len() != self.model().body_count
            || state.body_qd.host()?.len() != self.model().body_count
            || state.body_f.host()?.len() != self.model().body_count
        {
            return Err(length_mismatch());
        }
        let ranges = self.joint_ranges(
            import,
            state.joint_q.host()?.len(),
            state.joint_qd.host()?.len(),
        )?;
        state
            .body_q
            .host_mut()?
            .copy_from_slice(current.body_q.host()?);
        state
            .body_qd
            .host_mut()?
            .copy_from_slice(current.body_qd.host()?);
        state
            .body_f
            .host_mut()?
            .copy_from_slice(current.body_f.host()?);
        for (source, target) in &ranges {
            state.joint_q.host_mut()?[source.0.clone()]
                .copy_from_slice(&current.joint_q.host()?[target.0.clone()]);
            state.joint_qd.host_mut()?[source.1.clone()]
                .copy_from_slice(&current.joint_qd.host()?[target.1.clone()]);
        }
        let Some(import) = import else {
            return Ok(());
        };
        for (row, &handle) in import.rows.iter().zip(&import.joints) {
            if row.link.kind != JointType::Distance || self.joint_index(handle).is_some() {
                continue;
            }
            let mut rates = vec![0.0; row.dofs.len()];
            measure_joint(
                &row.link,
                current.body_q.host()?,
                current.body_qd.host()?,
                self.model().body_com.host()?,
                &mut state.joint_q.host_mut()?[row.coords.clone()],
                &mut rates,
            );
            state.joint_qd.host_mut()?[row.dofs.clone()].copy_from_slice(&rates);
        }
        Ok(())
    }

    /// Pairs of (source, scene) coordinate and rate ranges for every joint both layouts share.
    #[allow(clippy::type_complexity)]
    fn joint_ranges(
        &self,
        import: Option<&ModelImport>,
        coords: usize,
        dofs: usize,
    ) -> Result<Vec<((Range<usize>, Range<usize>), (Range<usize>, Range<usize>))>> {
        let model = &self.snapshot.model;
        let Some(import) = import else {
            if coords != model.joint_coord_total || dofs != model.joint_dof_total {
                return Err(length_mismatch());
            }
            return Ok(vec![((0..coords, 0..dofs), (0..coords, 0..dofs))]);
        };
        if import.bodies.len() != model.body_count {
            return Err(length_mismatch());
        }
        let coord_offsets = model.joint_coord_offset.host()?;
        let dof_offsets = model.joint_dof_offset.host()?;
        let mut ranges = Vec::new();
        for (row, &handle) in import.rows.iter().zip(&import.joints) {
            if row.coords.end > coords || row.dofs.end > dofs {
                return Err(length_mismatch());
            }
            let Some(joint) = self.joint_index(handle) else {
                continue;
            };
            let j = joint.index();
            let target = (
                coord_offsets[j] as usize..coord_offsets[j + 1] as usize,
                dof_offsets[j] as usize..dof_offsets[j + 1] as usize,
            );
            if target.0.len() != row.coords.len() || target.1.len() != row.dofs.len() {
                return Err(length_mismatch());
            }
            ranges.push(((row.coords.clone(), row.dofs.clone()), target));
        }
        Ok(ranges)
    }

    /// Copy per-DoF controls of shared joints and external body wrenches; activate on change.
    #[allow(clippy::type_complexity)]
    fn import_control(
        &mut self,
        ranges: &[((Range<usize>, Range<usize>), (Range<usize>, Range<usize>))],
        control: &Control,
    ) -> Result<()> {
        let dofs = self.snapshot.model.joint_dof_total;
        let source_dofs = control.joint_force.host()?.len();
        if ranges
            .iter()
            .any(|((_, source), _)| source.end > source_dofs)
        {
            return Err(length_mismatch());
        }
        let target = &mut self.snapshot.control;
        let mut changed = copy_changed(
            target.body_external_f.host_mut()?,
            control.body_external_f.host()?,
        );
        macro_rules! per_dof {
            ($($field:ident),*) => {$(
                if control.$field.host()?.len() != source_dofs || target.$field.host()?.len() != dofs {
                    return Err(length_mismatch());
                }
                for ((_, source), (_, scene)) in ranges {
                    changed |= copy_changed(
                        &mut target.$field.host_mut()?[scene.clone()],
                        &control.$field.host()?[source.clone()],
                    );
                }
            )*};
        }
        per_dof!(
            joint_target_mode,
            joint_target_pos,
            joint_target_vel,
            joint_target_kp,
            joint_target_kd,
            joint_motor_model,
            joint_motor_max_force,
            joint_force,
            joint_damping
        );
        if changed {
            self.activate_all();
        }
        Ok(())
    }
}
