//! Echo of each ray tube: physical optics over the tube footprint for the
//! coherent part, Lambert's law with a random phase for the diffuse part,
//! spherical spreading and absorption, and a one-bounce mirror path.
//!
//! The footprint integral keeps the linear phase of a tilted surface and the
//! quadratic phase of a curved one; curvature comes from the normals of the
//! neighbouring rays on the same shape.

use super::beam::{BeamGrid, BeamRay};
use super::material::{EchoMaterial, EchoSurfaces};
use super::query::{BodyMotion, SurfaceHit, SurfaceQuery};
use molla_core::{BodyId, Result};
use molla_math::{Real, Transform, Vec3};
use rustfft::num_complex::Complex64;
use std::f64::consts::{PI, TAU};

/// What one echo sensor looks through and how its returns are evaluated.
#[derive(Debug, Clone, Copy)]
pub struct EchoSetup<'a> {
    /// Sensor world pose: boresight +X, left +Y, up +Z.
    pub pose: Transform,
    /// World velocity of the sensor.
    pub velocity: Vec3,
    pub wavelength: Real,
    /// One-way absorption (dB/m).
    pub absorption: Real,
    pub max_range: Real,
    pub surfaces: &'a EchoSurfaces,
    /// Trace one mirror bounce off surfaces whose coherent reflectance passes this; `None` traces none.
    pub multipath: Option<Real>,
    /// Seed of the diffuse phases; change it every frame for fluctuating speckle.
    pub seed: u64,
    /// Body whose shapes the rays pass through (the sensor's mount).
    pub exclude: BodyId,
}

/// Return of one ray tube.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Echo {
    /// Index of the ray in the sensor's ray grid.
    pub ray: u32,
    /// Apparent one-way range: half the travelled path (m).
    pub range: Real,
    /// Rate at which that range grows (m/s); positive moves away.
    pub radial_velocity: Real,
    /// Echo amplitude: `|a|^2 = gain^2 sigma / (4 pi R^4)` times absorption, with carrier phase.
    pub amplitude: Complex64,
    /// Last surface point, shape and body.
    pub point: Vec3,
    pub shape: Option<u32>,
    pub body: BodyId,
    /// The echo came back over a mirror bounce.
    pub bounced: bool,
}

impl Echo {
    pub fn power(&self) -> Real {
        self.amplitude.norm_sqr()
    }
}

/// `sin(x) / x`.
pub fn sinc(x: Real) -> Real {
    if x.abs() < 1e-6 {
        1.0 - x * x / 6.0
    } else {
        x.sin() / x
    }
}

/// PCG hash of one 32-bit word.
pub fn pcg_hash(x: u32) -> u32 {
    let state = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Uniform phase in `[0, 2 pi)` of ray `ray` on path `path` (0 direct, 1 bounce) under `seed`.
pub fn speckle_phase(seed: u64, ray: u32, path: u32) -> Real {
    let s = (seed ^ (seed >> 32)) as u32;
    let h = pcg_hash(pcg_hash(s ^ pcg_hash(ray)) ^ path.wrapping_mul(0x9E37_79B9));
    TAU * (h as Real / 4_294_967_296.0)
}

/// Upper bound on the quadratic phase across one sub-cell of [`footprint_integral`].
const SUB_PHASE: Real = 0.05;
const MAX_SUBCELLS: usize = 24;

/// Sub-cells per side that keep the quadratic phase of `[b1, b2, c]` under [`SUB_PHASE`].
pub fn subcells(b: [Real; 2], c: Real) -> [usize; 2] {
    b.map(|b| {
        (((b.abs() + 0.5 * c.abs()) / SUB_PHASE).sqrt().ceil() as usize).clamp(1, MAX_SUBCELLS)
    })
}

/// `int int exp(-j (a1 s + a2 t + b1 s^2 + b2 t^2 + c s t)) ds dt` over the
/// unit square centred on zero, exact per sub-cell in the linearized phase.
pub fn footprint_integral(a: [Real; 2], b: [Real; 2], c: Real) -> Complex64 {
    let [n1, n2] = subcells(b, c);
    let (w1, w2) = (1.0 / n1 as Real, 1.0 / n2 as Real);
    let mut sum = Complex64::new(0.0, 0.0);
    for j in 0..n2 {
        let t = -0.5 + (j as Real + 0.5) * w2;
        for i in 0..n1 {
            let s = -0.5 + (i as Real + 0.5) * w1;
            let g1 = a[0] + 2.0 * b[0] * s + c * t;
            let g2 = a[1] + 2.0 * b[1] * t + c * s;
            let phase = a[0] * s + a[1] * t + b[0] * s * s + b[1] * t * t + c * s * t;
            sum +=
                Complex64::from_polar(w1 * w2 * sinc(0.5 * g1 * w1) * sinc(0.5 * g2 * w2), -phase);
        }
    }
    sum
}

/// Geometry of a tube footprint on a surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Footprint {
    /// Incidence cosine.
    pub cos: Real,
    /// Footprint edge vectors along the tube axes, in the tangent plane.
    pub edges: [Vec3; 2],
    /// Normal facing the sensor.
    pub normal: Vec3,
}

/// Footprint of a tube along `direction` with axes `axes` and angular widths
/// `extent` meeting a surface of normal `normal` at range `range`.
pub fn footprint(
    direction: Vec3,
    axes: [Vec3; 2],
    extent: [Real; 2],
    normal: Vec3,
    range: Real,
) -> Footprint {
    let facing = facing_normal(normal, direction);
    let cos = (-facing.dot(direction)).max(1e-6);
    let edge = |axis: Vec3, width: Real| {
        let lateral = axis * (range * width);
        lateral + direction * (facing.dot(lateral) / cos)
    };
    Footprint {
        cos,
        edges: [edge(axes[0], extent[0]), edge(axes[1], extent[1])],
        normal: facing,
    }
}

/// Complex square root of the scattering cross-section of one tube footprint.
///
/// `area` is the tube cross-section at the surface (`R^2 dOmega`) and `form`
/// the second fundamental form on the footprint edges, `[II(e1, e1),
/// II(e2, e2), II(e1, e2)]` (m), positive where the surface falls away from
/// the sensor.
pub fn tube_scattering(
    material: &EchoMaterial,
    wavelength: Real,
    area: Real,
    direction: Vec3,
    foot: &Footprint,
    form: [Real; 3],
    phase: Real,
) -> Complex64 {
    let k = TAU / wavelength;
    let rough = 4.0 * PI * material.roughness * foot.cos / wavelength;
    let amplitude =
        material.reflectance.max(0.0).sqrt() * (-0.5 * rough * rough).exp() * (4.0 * PI).sqrt()
            / wavelength
            * area;
    let coherent = if amplitude > 0.0 {
        let a = foot.edges.map(|e| 2.0 * k * direction.dot(e));
        let q = k * foot.cos;
        footprint_integral(a, [q * form[0], q * form[1]], 2.0 * q * form[2]) * amplitude
    } else {
        Complex64::new(0.0, 0.0)
    };
    let diffuse = (material.diffuse.max(0.0) * foot.cos * area).sqrt();
    coherent + Complex64::from_polar(diffuse, phase)
}

/// Spreading, absorption and carrier phase over the apparent range `range`.
pub fn propagate(
    scattering: Complex64,
    gain: Real,
    range: Real,
    wavelength: Real,
    absorption: Real,
) -> Complex64 {
    let loss = 10f64.powf(-0.1 * absorption * range);
    let carrier = -4.0 * PI * (range / wavelength).fract();
    scattering * Complex64::from_polar(gain * loss / ((4.0 * PI).sqrt() * range * range), carrier)
}

/// Second fundamental form `[II(e1, e1), II(e2, e2), II(e1, e2)]` on the
/// footprint edges of hit `i`, from the facing normals of its grid neighbours
/// on the same smooth shape; zero across edges and silhouettes.
pub fn neighbour_form(
    grid: &BeamGrid,
    hits: &[SurfaceHit],
    directions: &[Vec3],
    i: usize,
    edges: [Vec3; 2],
) -> [Real; 3] {
    let hit = &hits[i];
    let normal = facing_normal(hit.normal, directions[i]);
    let mut slope = [Vec3::ZERO; 2];
    for axis in 0..2 {
        let unit = edges[axis].normalize_or_zero();
        let (mut sum, mut count) = (Vec3::ZERO, 0.0);
        for j in grid.neighbours(i, axis).into_iter().flatten() {
            let other = &hits[j];
            let other_normal = facing_normal(other.normal, directions[j]);
            if !other.is_hit() || other.shape != hit.shape || other_normal.dot(normal) < 0.8 {
                continue;
            }
            let along = (other.point - hit.point).dot(unit);
            if along.abs() < 1e-12 || along.abs() > 4.0 * edges[axis].length() {
                continue;
            }
            sum += (other_normal - normal) / along;
            count += 1.0;
        }
        if count > 0.0 {
            slope[axis] = sum / count;
        }
    }
    let lengths = edges.map(|e| e.length());
    [
        lengths[0] * slope[0].dot(edges[0]),
        lengths[1] * slope[1].dot(edges[1]),
        0.5 * (lengths[0] * slope[0].dot(edges[1]) + lengths[1] * slope[1].dot(edges[0])),
    ]
}

/// Echoes of the `grid` rays (sensor frame) through `query`, one per hit ray, then one per mirror bounce.
pub fn trace(
    query: &mut dyn SurfaceQuery,
    grid: &BeamGrid,
    setup: &EchoSetup,
) -> Result<Vec<Echo>> {
    let motion = query.motion()?;
    let shapes = query.shape_count();
    let directions: Vec<Vec3> = grid
        .rays
        .iter()
        .map(|r| setup.pose.rotation * r.direction)
        .collect();
    let origins = vec![setup.pose.position; grid.len()];
    let hits = query.cast_surfaces(&origins, &directions, setup.max_range, setup.exclude)?;
    let mut echoes = Vec::with_capacity(grid.len());
    let mut mirrors = Vec::new();
    for (i, (ray, hit)) in grid.rays.iter().zip(&hits).enumerate() {
        if !hit.is_hit() || ray.gain <= 0.0 {
            continue;
        }
        let d = directions[i];
        let axes = [
            setup.pose.rotation * ray.across,
            setup.pose.rotation * ray.up,
        ];
        let foot = footprint(d, axes, ray.extent, hit.normal, hit.t);
        let form = neighbour_form(grid, &hits, &directions, i, foot.edges);
        let material = setup.surfaces.get(hit.shape, shapes);
        echoes.push(direct_echo(
            i as u32, ray, hit, d, &foot, form, &material, &motion, setup,
        ));
        if let Some(threshold) = setup.multipath {
            let rough = 4.0 * PI * material.roughness * foot.cos / setup.wavelength;
            let mirror = material.reflectance * (-rough * rough).exp();
            if mirror >= threshold {
                mirrors.push((i, mirror, foot.normal));
            }
        }
    }
    if mirrors.is_empty() {
        return Ok(echoes);
    }
    let starts: Vec<Vec3> = mirrors
        .iter()
        .map(|&(i, _, n)| hits[i].point + n * 1e-4 * hits[i].t.max(1.0))
        .collect();
    let bounce_dirs: Vec<Vec3> = mirrors
        .iter()
        .map(|&(i, _, n)| reflect(directions[i], n))
        .collect();
    let bounces = query.cast_surfaces(&starts, &bounce_dirs, setup.max_range, setup.exclude)?;
    for ((&(i, mirror, n1), second), r) in mirrors.iter().zip(&bounces).zip(&bounce_dirs) {
        let first = &hits[i];
        let path = first.t + second.t;
        if !second.is_hit() || path > setup.max_range {
            continue;
        }
        let ray = &grid.rays[i];
        let axes = [
            reflect(setup.pose.rotation * ray.across, n1),
            reflect(setup.pose.rotation * ray.up, n1),
        ];
        let foot = footprint(*r, axes, ray.extent, second.normal, path);
        let material = setup.surfaces.get(second.shape, shapes);
        let scattering = tube_scattering(
            &material,
            setup.wavelength,
            path * path * ray.extent[0] * ray.extent[1],
            *r,
            &foot,
            [0.0; 3],
            speckle_phase(setup.seed, i as u32, 1),
        );
        let image_velocity = reflect(setup.velocity, n1);
        echoes.push(Echo {
            ray: i as u32,
            range: path,
            radial_velocity: (motion.point_velocity(second.body, second.point) - image_velocity)
                .dot(*r),
            amplitude: propagate(
                scattering * mirror,
                ray.gain,
                path,
                setup.wavelength,
                setup.absorption,
            ),
            point: second.point,
            shape: second.shape,
            body: second.body,
            bounced: true,
        });
    }
    Ok(echoes)
}

fn direct_echo(
    index: u32,
    ray: &BeamRay,
    hit: &SurfaceHit,
    d: Vec3,
    foot: &Footprint,
    form: [Real; 3],
    material: &EchoMaterial,
    motion: &BodyMotion,
    setup: &EchoSetup,
) -> Echo {
    let area = hit.t * hit.t * ray.extent[0] * ray.extent[1];
    let scattering = tube_scattering(
        material,
        setup.wavelength,
        area,
        d,
        foot,
        form,
        speckle_phase(setup.seed, index, 0),
    );
    Echo {
        ray: index,
        range: hit.t,
        radial_velocity: (motion.point_velocity(hit.body, hit.point) - setup.velocity).dot(d),
        amplitude: propagate(
            scattering,
            ray.gain,
            hit.t,
            setup.wavelength,
            setup.absorption,
        ),
        point: hit.point,
        shape: hit.shape,
        body: hit.body,
        bounced: false,
    }
}

fn facing_normal(normal: Vec3, direction: Vec3) -> Vec3 {
    if normal.dot(direction) > 0.0 {
        -normal
    } else {
        normal
    }
}

/// Mirror image of `v` in the plane of unit normal `n`.
pub fn reflect(v: Vec3, n: Vec3) -> Vec3 {
    v - n * (2.0 * v.dot(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footprint_integral_matches_sinc_and_dense_quadrature() {
        for a in [0.0, 0.7, 5.0, 40.0] {
            let value = footprint_integral([a, 0.3 * a], [0.0; 2], 0.0);
            assert!((value.re - sinc(0.5 * a) * sinc(0.15 * a)).abs() < 1e-12);
        }
        let reference = |a: [Real; 2], b: [Real; 2], c: Real| {
            let n = 1500;
            let mut sum = Complex64::new(0.0, 0.0);
            for j in 0..n {
                let t = -0.5 + (j as Real + 0.5) / n as Real;
                for i in 0..n {
                    let s = -0.5 + (i as Real + 0.5) / n as Real;
                    let phase = a[0] * s + a[1] * t + b[0] * s * s + b[1] * t * t + c * s * t;
                    sum += Complex64::from_polar(1.0 / (n * n) as Real, -phase);
                }
            }
            sum
        };
        for (a, b, c) in [
            ([0.0, 0.0], [30.0, 30.0], 0.0),
            ([12.0, -3.0], [30.0, 5.0], 8.0),
            ([3.0, 1.0], [-20.0, 10.0], -15.0),
        ] {
            let err = (footprint_integral(a, b, c) - reference(a, b, c)).norm();
            assert!(err < 2e-3, "{a:?} {b:?} {c}: {err}");
        }
    }

    #[test]
    fn footprint_edges_lie_in_the_surface() {
        let d = Vec3::new(1.0, 0.0, 0.0);
        let n = Vec3::new(-0.8, 0.6, 0.0);
        let foot = footprint(d, [Vec3::Y, Vec3::Z], [0.01, 0.02], n, 10.0);
        assert!((foot.cos - 0.8).abs() < 1e-12);
        for edge in foot.edges {
            assert!(edge.dot(n).abs() < 1e-12);
        }
        assert!((foot.edges[0].dot(d) - 10.0 * 0.01 * 0.6 / 0.8).abs() < 1e-12);
        assert!((foot.edges[1] - Vec3::Z * 0.2).length() < 1e-12);
    }
}
