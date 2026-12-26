use molla_core::{Error, Result};
use molla_math::{
    Mat3,
    constitutive::{ElasticMaterial, ElasticModel},
};
use molla_sim::{ElasticElement, ElasticElementSet, Model, SoftSurfaceKind};

use crate::barrier_contact::BarrierHinges;

fn invalid(detail: &str) -> Error {
    Error::Solver(format!("barrier solver: {detail}"))
}

fn tet_elements(m: &Model) -> Result<Vec<ElasticElement>> {
    let count = m.tet_count;
    if m.tet_indices.len()
        != count
            .checked_mul(4)
            .ok_or_else(|| invalid("tet count overflow"))?
    {
        return Err(invalid("invalid tet index length"));
    }
    for length in [
        m.tet_dm_inv.len(),
        m.tet_rest_volume.len(),
        m.tet_model.len(),
        m.tet_mu.len(),
        m.tet_lambda.len(),
        m.tet_viscosity.len(),
        m.tet_yield_stress.len(),
        m.tet_hardening.len(),
        m.tet_kinematic_hardening.len(),
        m.tet_f_plastic.len(),
        m.tet_plastic_strain.len(),
    ] {
        if length != count {
            return Err(invalid("invalid tet material array length"));
        }
    }
    let ids = m.tet_indices.host()?;
    let inverse = m.tet_dm_inv.host()?;
    let volume = m.tet_rest_volume.host()?;
    let model = m.tet_model.host()?;
    let mu = m.tet_mu.host()?;
    let lambda = m.tet_lambda.host()?;
    let viscosity = m.tet_viscosity.host()?;
    let yield_stress = m.tet_yield_stress.host()?;
    let hardening = m.tet_hardening.host()?;
    let kinematic = m.tet_kinematic_hardening.host()?;
    let plastic = m.tet_f_plastic.host()?;
    let strain = m.tet_plastic_strain.host()?;
    let mut elements = Vec::with_capacity(count);
    for t in 0..count {
        viscosity[t].validate()?;
        if viscosity[t].shear != 0.0 || viscosity[t].bulk != 0.0 {
            return Err(invalid("tet viscosity is not integrated"));
        }
        if yield_stress[t] != f64::INFINITY
            || hardening[t] != 0.0
            || kinematic[t] != 0.0
            || plastic[t] != Mat3::IDENTITY
            || strain[t] != 0.0
        {
            return Err(invalid("tet plasticity is not integrated"));
        }
        elements.push(ElasticElement::from_rest_coordinates(
            &ids[4 * t..4 * t + 4],
            inverse[t],
            volume[t],
            ElasticMaterial {
                model: ElasticModel::try_from(model[t])?,
                mu: mu[t],
                lambda: lambda[t],
            },
        )?);
    }
    Ok(elements)
}

fn membrane_elements(m: &Model) -> Result<Vec<ElasticElement>> {
    let count = m.membrane_count;
    let ids = m.membrane_indices.host()?;
    let inverse = m.membrane_inverse_rest.host()?;
    let measure = m.membrane_measure.host()?;
    let model = m.membrane_model.host()?;
    let mu = m.membrane_mu.host()?;
    let lambda = m.membrane_lambda.host()?;
    let viscosity = m.membrane_viscosity.host()?;
    if ids.len() != 3 * count
        || [
            inverse.len(),
            measure.len(),
            model.len(),
            mu.len(),
            lambda.len(),
        ]
        .iter()
        .any(|&length| length != count)
    {
        return Err(invalid("invalid membrane array length"));
    }
    if viscosity.iter().any(|&v| v != 0.0) {
        return Err(invalid("membrane viscosity is not integrated"));
    }
    (0..count)
        .map(|k| {
            ElasticElement::from_rest_coordinates(
                &ids[3 * k..3 * k + 3],
                inverse[k],
                measure[k],
                ElasticMaterial {
                    model: ElasticModel::try_from(model[k])?,
                    mu: mu[k],
                    lambda: lambda[k],
                },
            )
        })
        .collect()
}

/// The model's dihedral bending hinges.
pub(super) fn hinges(m: &Model) -> Result<BarrierHinges> {
    let ids = m.hinge_indices.host()?;
    if ids.len() != 4 * m.hinge_count {
        return Err(invalid("invalid hinge index length"));
    }
    Ok(BarrierHinges {
        indices: ids
            .chunks_exact(4)
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect(),
        stiffness: m.hinge_stiffness.host()?.to_vec(),
        rest: m.hinge_rest_angle.host()?.to_vec(),
        coupling_offsets: m.hinge_coupling_offsets.host()?.to_vec(),
        coupling_hinges: m.hinge_coupling_hinges.host()?.to_vec(),
        coupling_stiffness: m.hinge_coupling_stiffness.host()?.to_vec(),
    })
}

pub(super) fn extract(m: &Model) -> Result<(ElasticElementSet, Vec<[u32; 3]>)> {
    let mut tets = tet_elements(m)?;
    tets.extend(membrane_elements(m)?);
    let elements = if tets.is_empty() {
        m.elastic_elements().clone()
    } else {
        tets.extend_from_slice(m.elastic_elements().as_slice());
        let initial = m.initial_particle_q.host()?;
        if initial.len() != m.particle_count {
            return Err(invalid("invalid initial particle length"));
        }
        ElasticElementSet::new(initial, tets)?
    };
    let mut from_tets = vec![false; m.soft_surface_tris.len()];
    for surface in &m.soft_surfaces {
        if surface.kind == SoftSurfaceKind::TetMesh && m.tet_count > 0 {
            let start = surface.tri_offset as usize;
            let end = start
                .checked_add(surface.tri_count as usize)
                .ok_or_else(|| invalid("surface range overflow"))?;
            if end > from_tets.len() {
                return Err(invalid("invalid tet surface range"));
            }
            from_tets[start..end].fill(true);
        }
    }
    let mut triangles: Vec<_> = m
        .soft_surface_tris
        .iter()
        .zip(from_tets)
        .filter_map(|(t, skip)| (!skip).then_some(*t))
        .collect();
    triangles.extend_from_slice(elements.triangles());
    let mut seen = std::collections::BTreeSet::new();
    triangles.retain(|t| {
        let mut key = *t;
        key.sort_unstable();
        seen.insert(key)
    });
    Ok((elements, triangles))
}
