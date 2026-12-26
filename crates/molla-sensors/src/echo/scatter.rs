//! Echo of each ray tube: physical optics over the tube footprint for the
//! coherent part, Lambert's law over randomly phased patches for the diffuse part,
//! spherical spreading and absorption, and a one-bounce mirror path.
//!
//! The footprint integral keeps the linear phase of a tilted surface and the
//! quadratic phase of a curved one; curvature comes from the normals of the
//! neighbouring rays on the same shape.

use super::beam::{BeamGrid, BeamRay};
use super::material::{EchoMaterial, EchoSurfaces};
use super::patch::PatchLattice;
use super::query::{SurfaceHit, SurfaceQuery};
use crate::ray_query::RayFilter;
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
    /// Seed of the random phases of the surface patches; keep it for the life of a sensor.
    pub seed: u64,
    /// Shapes the rays pass through: the mount's own, and those of other worlds.
    pub filter: RayFilter,
    /// Split each footprint into cells spanning at most this much range (m);
    /// `None` keeps one echo per tube.
    pub cell_spread: Option<Real>,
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
    /// Diffuse part of `amplitude`.
    pub diffuse: Complex64,
    /// First moment in range about `range` of the coherent part (m times amplitude).
    pub moment: Complex64,
    /// Spread of the footprint in apparent range (m).
    pub spread: Real,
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

/// Upper bound on the quadratic phase across one sub-cell of [`footprint_integral`].
const SUB_PHASE: Real = 0.05;
const MAX_SUBCELLS: usize = 24;

/// Sub-cells per side that keep the quadratic phase of `[b1, b2, c]` under `SUB_PHASE`.
pub fn subcells(b: [Real; 2], c: Real) -> [usize; 2] {
    b.map(|b| {
        (((b.abs() + 0.5 * c.abs()) / SUB_PHASE).sqrt().ceil() as usize).clamp(1, MAX_SUBCELLS)
    })
}

/// `int int exp(-j (a1 s + a2 t + b1 s^2 + b2 t^2 + c s t)) ds dt` over the
/// unit square centred on zero, exact per sub-cell in the linearized phase.
pub fn footprint_integral(a: [Real; 2], b: [Real; 2], c: Real) -> Complex64 {
    footprint_moments(a, b, c)[0]
}

/// `(x cos x - sin x) / x^2`: `int_{-h}^{h} u exp(-j g u) du = 2 j h^2 m(g h)`.
fn sinc_moment(x: Real) -> Real {
    if x.abs() < 1e-3 {
        x * (x * x / 30.0 - 1.0 / 3.0)
    } else {
        (x * x.cos() - x.sin()) / (x * x)
    }
}

/// [`footprint_integral`] and its first moments, the same integral weighted by `s` and by `t`.
pub fn footprint_moments(a: [Real; 2], b: [Real; 2], c: Real) -> [Complex64; 3] {
    let [n1, n2] = subcells(b, c);
    let (w1, w2) = (1.0 / n1 as Real, 1.0 / n2 as Real);
    let mut sum = [Complex64::new(0.0, 0.0); 3];
    for j in 0..n2 {
        let t = -0.5 + (j as Real + 0.5) * w2;
        for i in 0..n1 {
            let s = -0.5 + (i as Real + 0.5) * w1;
            let g1 = a[0] + 2.0 * b[0] * s + c * t;
            let g2 = a[1] + 2.0 * b[1] * t + c * s;
            let phase = a[0] * s + a[1] * t + b[0] * s * s + b[1] * t * t + c * s * t;
            let carrier = Complex64::from_polar(1.0, -phase);
            let (x1, x2) = (0.5 * g1 * w1, 0.5 * g2 * w2);
            let (f1, f2) = (w1 * sinc(x1), w2 * sinc(x2));
            let (m1, m2) = (
                0.5 * w1 * w1 * sinc_moment(x1),
                0.5 * w2 * w2 * sinc_moment(x2),
            );
            sum[0] += carrier * (f1 * f2);
            sum[1] += carrier * Complex64::new(s * f1 * f2, m1 * f2);
            sum[2] += carrier * Complex64::new(t * f1 * f2, f1 * m2);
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

/// Two-way quadratic phase `[b1, b2, c]` (rad) on the footprint's unit
/// coordinates `s e1 + t e2`: the surface sag of `form`, the second
/// fundamental form on the edges `[II(e1, e1), II(e2, e2), II(e1, e2)]` (m)
/// positive where the surface falls away from the sensor, plus the curvature
/// of a wavefront from a source `range` away.
pub fn quadratic_phase(
    wavelength: Real,
    direction: Vec3,
    foot: &Footprint,
    form: [Real; 3],
    range: Real,
) -> [Real; 3] {
    let k = TAU / wavelength;
    let q = k * foot.cos;
    let [e1, e2] = foot.edges;
    let wave = |x: Vec3, y: Vec3| k / range * (x.dot(y) - direction.dot(x) * direction.dot(y));
    [
        q * form[0] + wave(e1, e1),
        q * form[1] + wave(e2, e2),
        2.0 * (q * form[2] + wave(e1, e2)),
    ]
}

/// Complex square root of the scattering cross-section of one tube footprint
/// under unit gain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TubeScattering {
    /// Coherent part and its first moments in the footprint coordinates `s` and `t`.
    pub coherent: [Complex64; 3],
    pub diffuse: Complex64,
    /// Range change across the footprint along each edge (m).
    pub ramp: [Real; 2],
}

impl TubeScattering {
    /// Coherent part, its first moment in range and the diffuse part under a
    /// gain `gain` at the centre changing by `slope` across the footprint.
    pub fn weighted(&self, gain: Real, slope: [Real; 2]) -> [Complex64; 3] {
        let [f, ms, mt] = self.coherent;
        [
            f * gain + ms * slope[0] + mt * slope[1],
            (ms * self.ramp[0] + mt * self.ramp[1]) * gain,
            self.diffuse * gain,
        ]
    }
}

/// Scattering of one tube footprint, evaluated over the whole footprint or
/// over any cell of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TubeScatterer {
    /// Physical-optics amplitude of the whole footprint at zero phase.
    amplitude: Real,
    /// Lambert power `mu cos A` of the whole footprint.
    diffuse_power: Real,
    /// Two-way linear phase across the footprint edges (rad).
    linear: [Real; 2],
    quadratic: [Real; 3],
    /// Range change across the footprint along each edge (m).
    pub ramp: [Real; 2],
}

impl TubeScatterer {
    /// `area` is the tube cross-section at the surface (`R^2 dOmega`) and
    /// `quadratic` the footprint's [`quadratic_phase`].
    pub fn new(
        material: &EchoMaterial,
        wavelength: Real,
        area: Real,
        direction: Vec3,
        foot: &Footprint,
        quadratic: [Real; 3],
    ) -> Self {
        let k = TAU / wavelength;
        let rough = 4.0 * PI * material.roughness * foot.cos / wavelength;
        let ramp = foot.edges.map(|e| direction.dot(e));
        Self {
            amplitude: material.reflectance.max(0.0).sqrt()
                * (-0.5 * rough * rough).exp()
                * (4.0 * PI).sqrt()
                / wavelength
                * area,
            diffuse_power: material.diffuse.max(0.0) * foot.cos * area,
            linear: ramp.map(|r| 2.0 * k * r),
            quadratic,
            ramp,
        }
    }

    /// Scattering of the cell of footprint coordinates `centre` and widths
    /// `size`, its moments in the cell's own unit coordinates, its coherent
    /// phase referred to the footprint centre and the patch sum `rough` of its diffuse part.
    pub fn cell(&self, centre: [Real; 2], size: [Real; 2], rough: Complex64) -> TubeScattering {
        let ([a1, a2], [b1, b2, c]) = (self.linear, self.quadratic);
        let ([s, t], [w, h]) = (centre, size);
        let coherent = if self.amplitude > 0.0 {
            let offset = a1 * s + a2 * t + b1 * s * s + b2 * t * t + c * s * t;
            let scale = Complex64::from_polar(self.amplitude * w * h, -offset);
            footprint_moments(
                [
                    w * (a1 + 2.0 * b1 * s + c * t),
                    h * (a2 + 2.0 * b2 * t + c * s),
                ],
                [b1 * w * w, b2 * h * h],
                c * w * h,
            )
            .map(|m| m * scale)
        } else {
            [Complex64::new(0.0, 0.0); 3]
        };
        TubeScattering {
            coherent,
            diffuse: rough * (self.diffuse_power * w * h).sqrt(),
            ramp: [self.ramp[0] * w, self.ramp[1] * h],
        }
    }
}

/// Most range cells a footprint is split into along each edge.
const MAX_RANGE_CELLS: u32 = 64;

/// Cells along each edge that keep each cell's range change under `max_spread`.
pub fn range_cells(ramp: [Real; 2], max_spread: Option<Real>) -> [u32; 2] {
    match max_spread {
        Some(m) if m > 0.0 => ramp.map(|r| ((r.abs() / m).ceil() as u32).clamp(1, MAX_RANGE_CELLS)),
        _ => [1, 1],
    }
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

/// Footprint centre of one tube echo and what it met.
struct Source {
    ray: u32,
    /// Apparent one-way range of the footprint centre (m).
    range: Real,
    radial_velocity: Real,
    point: Vec3,
    foot: Footprint,
    /// World point the path starts from: the sensor, or its mirror image for a bounce.
    origin: Vec3,
    shape: Option<u32>,
    body: BodyId,
    /// World pose of that body.
    pose: Transform,
    bounced: bool,
    /// Amplitude factor of the path, the mirror reflectance of a bounce.
    scale: Real,
}

/// Echoes of one tube, one per range cell of its footprint, under the ray's
/// gain varying linearly across the footprint.
fn push_cells(
    echoes: &mut Vec<Echo>,
    ray: &BeamRay,
    scatterer: &TubeScatterer,
    source: &Source,
    setup: &EchoSetup,
) {
    let [n1, n2] = range_cells(scatterer.ramp, setup.cell_spread);
    let size = [1.0 / n1 as Real, 1.0 / n2 as Real];
    let slope = [ray.gain_slope[0] * size[0], ray.gain_slope[1] * size[1]];
    let lattice = (scatterer.diffuse_power > 0.0).then(|| {
        let [f1, f2] = scatterer.ramp.map(|r| {
            let cells = setup.cell_spread.map_or(1.0, |m| r.abs() / m);
            cells.clamp(1.0, Real::from(MAX_RANGE_CELLS))
        });
        let [e1, e2] = source.foot.edges;
        let size = (e1.cross(e2).length() / (f1 * f2)).sqrt();
        PatchLattice::new(
            setup.seed,
            source.shape.unwrap_or(u32::MAX),
            source.pose,
            source.point,
            &source.foot,
            source.origin,
            size,
        )
    });
    let link = |x: Complex64| {
        propagate(
            x * source.scale,
            1.0,
            source.range,
            setup.wavelength,
            setup.absorption,
        )
    };
    for j in 0..n2 {
        for i in 0..n1 {
            let centre = [
                -0.5 + (i as Real + 0.5) * size[0],
                -0.5 + (j as Real + 0.5) * size[1],
            ];
            let rough = lattice.as_ref().map_or(Complex64::new(0.0, 0.0), |l| {
                l.sum(centre, size, TAU / setup.wavelength, source.range)
            });
            let tube = scatterer.cell(centre, size, rough);
            let gain =
                (ray.gain + ray.gain_slope[0] * centre[0] + ray.gain_slope[1] * centre[1]).max(0.0);
            let [coherent, moment, diffuse] = tube.weighted(gain, slope);
            let ramp = scatterer.ramp;
            echoes.push(Echo {
                ray: source.ray,
                range: source.range + ramp[0] * centre[0] + ramp[1] * centre[1],
                radial_velocity: source.radial_velocity,
                amplitude: link(coherent + diffuse),
                diffuse: link(diffuse),
                moment: link(moment),
                spread: tube.ramp[0].abs() + tube.ramp[1].abs(),
                point: source.point
                    + source.foot.edges[0] * centre[0]
                    + source.foot.edges[1] * centre[1],
                shape: source.shape,
                body: source.body,
                bounced: source.bounced,
            });
        }
    }
}
/// Echoes of the `grid` rays (sensor frame) through `query`, one per hit ray, then one per mirror bounce.
pub fn trace(
    query: &mut dyn SurfaceQuery,
    grid: &BeamGrid,
    setup: &EchoSetup,
) -> Result<Vec<Echo>> {
    Ok(trace_many(query, &[(grid, *setup)])?.remove(0))
}

/// Fails unless there is one mount per sensor.
pub(crate) fn check_mounts(sensors: usize, mounts: usize) -> Result<()> {
    if sensors == mounts {
        Ok(())
    } else {
        Err(molla_core::Error::Build(format!(
            "echo batch: {sensors} sensors but {mounts} mounts"
        )))
    }
}

/// Echoes of several sensors, each as [`trace`] gives them, from one cast of
/// all their rays and one cast of all their mirror bounces.
pub fn trace_many(
    query: &mut dyn SurfaceQuery,
    sensors: &[(&BeamGrid, EchoSetup)],
) -> Result<Vec<Vec<Echo>>> {
    let motion = query.motion()?;
    let shapes = query.shape_count();
    let reach = sensors
        .iter()
        .fold(0.0, |r: Real, (_, s)| r.max(s.max_range));
    let mut offsets = Vec::with_capacity(sensors.len());
    let mut origins = Vec::new();
    let mut directions = Vec::new();
    let mut filters = Vec::new();
    for (grid, setup) in sensors {
        offsets.push(directions.len());
        directions.extend(grid.rays.iter().map(|r| setup.pose.rotation * r.direction));
        origins.extend(std::iter::repeat_n(setup.pose.position, grid.len()));
        filters.extend(std::iter::repeat_n(setup.filter, grid.len()));
    }
    let mut hits = query.cast_surfaces(&origins, &directions, reach, &filters)?;
    let mut echoes = Vec::with_capacity(sensors.len());
    let mut mirrors = Vec::new();
    for (k, ((grid, setup), &at)) in sensors.iter().zip(&offsets).enumerate() {
        let span = at..at + grid.len();
        for hit in &mut hits[span.clone()] {
            if hit.t > setup.max_range {
                *hit = SurfaceHit::MISS;
            }
        }
        let (hits, directions) = (&hits[span.clone()], &directions[span]);
        let mut own = Vec::with_capacity(grid.len());
        for (i, (ray, hit)) in grid.rays.iter().zip(hits).enumerate() {
            if !hit.is_hit() || ray.gain <= 0.0 {
                continue;
            }
            let d = directions[i];
            let axes = [
                setup.pose.rotation * ray.across,
                setup.pose.rotation * ray.up,
            ];
            let foot = footprint(d, axes, ray.extent, hit.normal, hit.t);
            let form = neighbour_form(grid, hits, directions, i, foot.edges);
            let material = setup.surfaces.get(hit.shape, shapes);
            let scatterer = TubeScatterer::new(
                &material,
                setup.wavelength,
                hit.t * hit.t * ray.extent[0] * ray.extent[1],
                d,
                &foot,
                quadratic_phase(setup.wavelength, d, &foot, form, hit.t),
            );
            let source = Source {
                ray: i as u32,
                range: hit.t,
                radial_velocity: (motion.point_velocity(hit.body, hit.point) - setup.velocity)
                    .dot(d),
                point: hit.point,
                foot,
                shape: hit.shape,
                body: hit.body,
                pose: motion.body_pose(hit.body),
                origin: setup.pose.position,
                bounced: false,
                scale: 1.0,
            };
            push_cells(&mut own, ray, &scatterer, &source, setup);
            if let Some(threshold) = setup.multipath {
                let rough = 4.0 * PI * material.roughness * foot.cos / setup.wavelength;
                let mirror = material.reflectance * (-rough * rough).exp();
                if mirror >= threshold {
                    mirrors.push((k, i, mirror, foot.normal));
                }
            }
        }
        echoes.push(own);
    }
    if mirrors.is_empty() {
        return Ok(echoes);
    }
    let first = |k: usize, i: usize| (&hits[offsets[k] + i], directions[offsets[k] + i]);
    let starts: Vec<Vec3> = mirrors
        .iter()
        .map(|&(k, i, _, n)| first(k, i).0.point + n * 1e-4 * first(k, i).0.t.max(1.0))
        .collect();
    let bounce_dirs: Vec<Vec3> = mirrors
        .iter()
        .map(|&(k, i, _, n)| reflect(first(k, i).1, n))
        .collect();
    let bounce_filters: Vec<RayFilter> =
        mirrors.iter().map(|&(k, ..)| sensors[k].1.filter).collect();
    let bounces = query.cast_surfaces(&starts, &bounce_dirs, reach, &bounce_filters)?;
    for ((&(k, i, mirror, n1), second), r) in mirrors.iter().zip(&bounces).zip(&bounce_dirs) {
        let (grid, setup) = &sensors[k];
        let path = first(k, i).0.t + second.t;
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
        let scatterer = TubeScatterer::new(
            &material,
            setup.wavelength,
            path * path * ray.extent[0] * ray.extent[1],
            *r,
            &foot,
            quadratic_phase(setup.wavelength, *r, &foot, [0.0; 3], path),
        );
        let image_velocity = reflect(setup.velocity, n1);
        let source = Source {
            ray: i as u32,
            range: path,
            radial_velocity: (motion.point_velocity(second.body, second.point) - image_velocity)
                .dot(*r),
            point: second.point,
            foot,
            shape: second.shape,
            body: second.body,
            pose: motion.body_pose(second.body),
            origin: second.point - *r * path,
            bounced: true,
            scale: mirror,
        };
        push_cells(&mut echoes[k], ray, &scatterer, &source, setup);
    }
    Ok(echoes)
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
    fn footprint_integral_and_moments_match_sinc_and_dense_quadrature() {
        for a in [0.0, 0.7, 5.0, 40.0] {
            let value = footprint_integral([a, 0.3 * a], [0.0; 2], 0.0);
            assert!((value.re - sinc(0.5 * a) * sinc(0.15 * a)).abs() < 1e-12);
        }
        let reference = |a: [Real; 2], b: [Real; 2], c: Real| {
            let n = 1500;
            let mut sum = [Complex64::new(0.0, 0.0); 3];
            for j in 0..n {
                let t = -0.5 + (j as Real + 0.5) / n as Real;
                for i in 0..n {
                    let s = -0.5 + (i as Real + 0.5) / n as Real;
                    let phase = a[0] * s + a[1] * t + b[0] * s * s + b[1] * t * t + c * s * t;
                    let v = Complex64::from_polar(1.0 / (n * n) as Real, -phase);
                    sum[0] += v;
                    sum[1] += v * s;
                    sum[2] += v * t;
                }
            }
            sum
        };
        for (a, b, c) in [
            ([0.0, 0.0], [30.0, 30.0], 0.0),
            ([12.0, -3.0], [30.0, 5.0], 8.0),
            ([3.0, 1.0], [-20.0, 10.0], -15.0),
            ([25.0, 0.5], [0.0, 0.0], 0.0),
        ] {
            let got = footprint_moments(a, b, c);
            let want = reference(a, b, c);
            assert!((footprint_integral(a, b, c) - got[0]).norm() < 1e-15);
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                let err = (g - w).norm();
                assert!(err < 2e-3, "moment {k} of {a:?} {b:?} {c}: {err}");
            }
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

    #[test]
    fn range_cells_add_up_to_the_whole_footprint() {
        let material = EchoMaterial {
            reflectance: 0.8,
            roughness: 0.0,
            diffuse: 0.05,
        };
        let d = Vec3::new(1.0, 0.0, 0.0);
        let n = Vec3::new(-0.6, 0.64, 0.48);
        let foot = footprint(d, [Vec3::Y, Vec3::Z], [0.02, 0.03], n, 4.0);
        let scatterer = TubeScatterer::new(
            &material,
            0.01,
            0.5,
            d,
            &foot,
            quadratic_phase(0.01, d, &foot, [0.002, -0.001, 0.0005], 4.0),
        );
        let whole = scatterer.cell([0.0; 2], [1.0; 2], Complex64::new(1.0, 0.0));
        let [n1, n2] = range_cells(scatterer.ramp, Some(0.01));
        assert!(n1 > 2 && n2 > 2, "{n1} {n2}");
        let size = [1.0 / n1 as Real, 1.0 / n2 as Real];
        let (mut sum, mut diffuse) = ([Complex64::new(0.0, 0.0); 3], 0.0);
        for j in 0..n2 {
            for i in 0..n1 {
                let s = -0.5 + (i as Real + 0.5) * size[0];
                let t = -0.5 + (j as Real + 0.5) * size[1];
                let cell = scatterer.cell([s, t], size, Complex64::new(1.0, 0.0));
                sum[0] += cell.coherent[0];
                sum[1] += cell.coherent[1] * size[0] + cell.coherent[0] * s;
                sum[2] += cell.coherent[2] * size[1] + cell.coherent[0] * t;
                diffuse += cell.diffuse.norm_sqr();
            }
        }
        for (k, total) in sum.iter().enumerate() {
            let err = (total - whole.coherent[k]).norm() / scatterer.amplitude;
            assert!(err < 1e-3, "moment {k}: {total} vs {}", whole.coherent[k]);
        }
        assert!((diffuse - whole.diffuse.norm_sqr()).abs() < 1e-12);
    }
}
