//! Radar signal chain: scatterers, IF samples, range-Doppler cubes, CFAR and angle estimation.

use super::{RadarDetection, RadarSpec, Window};
use crate::echo::{BeamGrid, Complex64, Echo, beam};
use crate::noise::SensorRng;
use molla_math::Real;
use rustfft::FftPlanner;
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

/// Echo amplitude gathered on one node of the scatterer lattice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scatterer {
    pub range: Real,
    pub radial_velocity: Real,
    /// Sensor-frame direction cosines along +Y and +Z.
    pub u: Real,
    pub w: Real,
    /// IF amplitude (sqrt W) with carrier phase.
    pub amplitude: Complex64,
}

/// Lattice spacing of range, velocity and the two direction cosines; an axis
/// the array cannot resolve has spacing zero and a single node.
pub fn lattice(spec: &RadarSpec) -> [Real; 4] {
    let angle = spec.angle_resolution();
    [
        spec.range_resolution() * 0.25,
        spec.velocity_resolution() * 0.25,
        if spec.array[0] > 1 {
            angle[0] * 0.125
        } else {
            0.0
        },
        if spec.array[1] > 1 {
            angle[1] * 0.125
        } else {
            0.0
        },
    ]
}

/// Spread `echoes`, scaled by `scale` into IF amplitude, onto the
/// [`lattice`] nodes around them with multilinear weights.
pub fn gather_scatterers(
    echoes: &[Echo],
    grid: &BeamGrid,
    spec: &RadarSpec,
    scale: Real,
) -> Vec<Scatterer> {
    let step = lattice(spec);
    let mut cells: HashMap<[i64; 4], Complex64> = HashMap::new();
    for echo in echoes {
        if echo.range >= spec.max_range() {
            continue;
        }
        let d = grid.rays[echo.ray as usize].direction;
        let x = [echo.range, echo.radial_velocity, d.y, d.z];
        let mut base = [0i64; 4];
        let mut frac = [0.0; 4];
        for axis in 0..4 {
            if step[axis] > 0.0 {
                let s = x[axis] / step[axis];
                base[axis] = s.floor() as i64;
                frac[axis] = s - s.floor();
            }
        }
        let amplitude = echo.amplitude * scale;
        for corner in 0..16u32 {
            let mut key = base;
            let mut weight = 1.0;
            for axis in 0..4 {
                let up = (corner >> axis) & 1 == 1;
                if step[axis] == 0.0 {
                    weight *= if up { 0.0 } else { 1.0 };
                } else if up {
                    key[axis] += 1;
                    weight *= frac[axis];
                } else {
                    weight *= 1.0 - frac[axis];
                }
            }
            if weight > 0.0 {
                *cells.entry(key).or_default() += amplitude * weight;
            }
        }
    }
    let mut nodes: Vec<([i64; 4], Complex64)> = cells.into_iter().collect();
    nodes.sort_by_key(|n| n.0);
    nodes
        .into_iter()
        .map(|(k, amplitude)| Scatterer {
            range: k[0] as Real * step[0],
            radial_velocity: k[1] as Real * step[1],
            u: k[2] as Real * step[2],
            w: k[3] as Real * step[3],
            amplitude,
        })
        .collect()
}

/// Window coefficients of length `n` (periodic Hann).
pub fn window(kind: Window, n: usize) -> Vec<Real> {
    (0..n)
        .map(|i| match kind {
            Window::Rectangular => 1.0,
            Window::Hann => 0.5 - 0.5 * (TAU * i as Real / n as Real).cos(),
        })
        .collect()
}

fn dirichlet(delta: Real, n: usize) -> Complex64 {
    let nf = n as Real;
    let s = (PI * delta / nf).sin();
    if s.abs() < 1e-12 {
        return Complex64::new(nf, 0.0);
    }
    Complex64::from_polar((PI * delta).sin() / s, PI * delta * (nf - 1.0) / nf)
}

/// Sample index `n / 2` that IF phases, transforms and rendered tones refer to.
fn phase_centre(n: usize) -> Real {
    (n / 2) as Real
}

/// DFT bin response, one at the tone, of a tone `delta` bins above the bin
/// under an `n`-point `kind` window, phase referred to [`phase_centre`].
pub fn tone_response(kind: Window, n: usize, delta: Real) -> Complex64 {
    let response = match kind {
        Window::Rectangular => dirichlet(delta, n) / n as Real,
        Window::Hann => {
            (dirichlet(delta, n) * 0.5
                - (dirichlet(delta + 1.0, n) + dirichlet(delta - 1.0, n)) * 0.25)
                / (0.5 * n as Real)
        }
    };
    response * Complex64::from_polar(1.0, -TAU * delta * phase_centre(n) / n as Real)
}

/// Bins per side a rendered tone reaches; the whole transform for the rectangular window.
fn render_radius(kind: Window, n: usize) -> usize {
    match kind {
        Window::Rectangular => n,
        Window::Hann => 8.min(n / 2),
    }
}

/// Noise power of one range-Doppler cell of one channel from white IF noise.
pub fn cell_noise(spec: &RadarSpec) -> Real {
    let enbw = |n: usize| {
        let w = window(spec.window, n);
        w.iter().map(|x| x * x).sum::<Real>() / w.iter().sum::<Real>().powi(2)
    };
    spec.sample_noise() * enbw(spec.samples) * enbw(spec.chirps)
}

/// Range bin position and Doppler bin position (zero speed at `chirps / 2`) of a scatterer.
fn bins(s: &Scatterer, spec: &RadarSpec) -> (Real, Real) {
    let m = spec.chirps as Real;
    (
        s.range / spec.range_resolution(),
        (0.5 * m - s.radial_velocity / spec.velocity_resolution()).rem_euclid(m),
    )
}

/// Half-wavelength array phase of direction `(u, w)` on every channel, referred to the array centre.
fn steering(spec: &RadarSpec, u: Real, w: Real) -> Vec<Complex64> {
    let centre = spec.array.map(|a| 0.5 * (a as Real - 1.0));
    let mut out = Vec::with_capacity(spec.channels());
    for kz in 0..spec.array[1] {
        for ky in 0..spec.array[0] {
            let (y, z) = (ky as Real - centre[0], kz as Real - centre[1]);
            out.push(Complex64::from_polar(1.0, PI * (y * u + z * w)));
        }
    }
    out
}

fn channel_phases(s: &Scatterer, spec: &RadarSpec) -> Vec<Complex64> {
    steering(spec, s.u, s.w)
}

fn add_noise(data: &mut [Complex64], power: Real, rng: &mut SensorRng) {
    let sigma = (0.5 * power).sqrt();
    for x in data {
        *x += Complex64::new(rng.normal() * sigma, rng.normal() * sigma);
    }
}

/// Complex IF samples indexed `[channel][chirp][sample]`.
#[derive(Debug, Clone, PartialEq)]
pub struct AdcCube {
    pub channels: usize,
    pub chirps: usize,
    pub samples: usize,
    pub data: Vec<Complex64>,
}

impl AdcCube {
    pub fn at(&self, channel: usize, chirp: usize, sample: usize) -> Complex64 {
        self.data[(channel * self.chirps + chirp) * self.samples + sample]
    }

    /// IF samples of every scatterer: beat tone over samples, Doppler phase over
    /// chirps, half-wavelength array phase over channels.
    pub fn synthesize(scatterers: &[Scatterer], spec: &RadarSpec) -> Self {
        let (n, m, k) = (spec.samples, spec.chirps, spec.channels());
        let mut data = vec![Complex64::new(0.0, 0.0); k * m * n];
        for s in scatterers {
            let (xr, xd) = bins(s, spec);
            let xd = xd - 0.5 * m as Real;
            let (cr, cd) = (phase_centre(n), phase_centre(m));
            let range: Vec<Complex64> = (0..n)
                .map(|i| Complex64::from_polar(1.0, TAU * xr * (i as Real - cr) / n as Real))
                .collect();
            let doppler: Vec<Complex64> = (0..m)
                .map(|i| Complex64::from_polar(1.0, TAU * xd * (i as Real - cd) / m as Real))
                .collect();
            for (channel, phase) in channel_phases(s, spec).into_iter().enumerate() {
                for (c, dop) in doppler.iter().enumerate() {
                    let base = s.amplitude * phase * dop;
                    let start = (channel * m + c) * n;
                    for (x, r) in data[start..start + n].iter_mut().zip(&range) {
                        *x += base * r;
                    }
                }
            }
        }
        Self {
            channels: k,
            chirps: m,
            samples: n,
            data,
        }
    }

    /// Add white complex noise of power `power` per sample.
    pub fn add_noise(&mut self, power: Real, rng: &mut SensorRng) {
        add_noise(&mut self.data, power, rng);
    }

    /// Windowed, normalized range and Doppler transforms per channel, Doppler shifted to centre zero.
    pub fn transform(&self, spec: &RadarSpec) -> RangeDopplerCube {
        let (n, m) = (self.samples, self.chirps);
        let mut planner = FftPlanner::<Real>::new();
        let (fr, fd) = (planner.plan_fft_forward(n), planner.plan_fft_forward(m));
        let (wr, wd) = (window(spec.window, n), window(spec.window, m));
        let (sr, sd) = (wr.iter().sum::<Real>(), wd.iter().sum::<Real>());
        let recentre = |len: usize| -> Vec<Complex64> {
            let c = phase_centre(len);
            (0..len)
                .map(|j| Complex64::from_polar(1.0, TAU * j as Real * c / len as Real))
                .collect()
        };
        let (pr, pd) = (recentre(n), recentre(m));
        let mut out = RangeDopplerCube::zeros(self.channels, m, n);
        let mut column = vec![Complex64::new(0.0, 0.0); m];
        for k in 0..self.channels {
            let mut block = self.data[k * m * n..(k + 1) * m * n].to_vec();
            for row in block.chunks_mut(n) {
                for (x, w) in row.iter_mut().zip(&wr) {
                    *x *= w / sr;
                }
                fr.process(row);
                for (x, p) in row.iter_mut().zip(&pr) {
                    *x *= p;
                }
            }
            for b in 0..n {
                for c in 0..m {
                    column[c] = block[c * n + b] * (wd[c] / sd);
                }
                fd.process(&mut column);
                for c in 0..m {
                    out.data[(k * m + (c + m / 2) % m) * n + b] = column[c] * pd[c];
                }
            }
        }
        out
    }
}

/// Range-Doppler values indexed `[channel][doppler][range]`; zero speed at row `chirps / 2`.
#[derive(Debug, Clone, PartialEq)]
pub struct RangeDopplerCube {
    pub channels: usize,
    pub chirps: usize,
    pub samples: usize,
    pub data: Vec<Complex64>,
}

impl RangeDopplerCube {
    fn zeros(channels: usize, chirps: usize, samples: usize) -> Self {
        Self {
            channels,
            chirps,
            samples,
            data: vec![Complex64::new(0.0, 0.0); channels * chirps * samples],
        }
    }

    pub fn at(&self, channel: usize, doppler: usize, range: usize) -> Complex64 {
        self.data[(channel * self.chirps + doppler) * self.samples + range]
    }

    pub fn add_noise(&mut self, power: Real, rng: &mut SensorRng) {
        add_noise(&mut self.data, power, rng);
    }

    /// Channel-averaged power.
    pub fn power_map(&self) -> RangeDopplerMap {
        let cells = self.chirps * self.samples;
        let mut power = vec![0.0; cells];
        for k in 0..self.channels {
            for (p, x) in power.iter_mut().zip(&self.data[k * cells..(k + 1) * cells]) {
                *p += x.norm_sqr();
            }
        }
        let scale = 1.0 / self.channels as Real;
        power.iter_mut().for_each(|p| *p *= scale);
        RangeDopplerMap {
            doppler_bins: self.chirps,
            range_bins: self.samples,
            power,
        }
    }
}

/// Channel-averaged range-Doppler power (W), row `doppler`, column `range`;
/// zero radial speed is row `doppler_bins / 2`.
#[derive(Debug, Clone, PartialEq)]
pub struct RangeDopplerMap {
    pub doppler_bins: usize,
    pub range_bins: usize,
    pub power: Vec<Real>,
}

impl RangeDopplerMap {
    pub fn at(&self, doppler: usize, range: usize) -> Real {
        self.power[doppler * self.range_bins + range]
    }
}

/// Range-Doppler cube of `scatterers` drawn with the exact windowed tone response.
pub fn render_cube(scatterers: &[Scatterer], spec: &RadarSpec) -> RangeDopplerCube {
    let (n, m) = (spec.samples, spec.chirps);
    let (rr, rd) = (render_radius(spec.window, n), render_radius(spec.window, m));
    let mut cube = RangeDopplerCube::zeros(spec.channels(), m, n);
    for s in scatterers {
        let (xr, xd) = bins(s, spec);
        let range = spread(xr, rr, n, |d| tone_response(spec.window, n, d));
        let doppler = spread(xd, rd, m, |d| tone_response(spec.window, m, d));
        for (k, phase) in channel_phases(s, spec).into_iter().enumerate() {
            let a = s.amplitude * phase;
            for &(c, dv) in &doppler {
                let base = a * dv;
                let row = (k * m + c) * n;
                for &(b, rv) in &range {
                    cube.data[row + b] += base * rv;
                }
            }
        }
    }
    cube
}

/// Bins `(index, response)` around position `x` on a periodic axis of `n` bins.
fn spread(
    x: Real,
    radius: usize,
    n: usize,
    response: impl Fn(Real) -> Complex64,
) -> Vec<(usize, Complex64)> {
    let centre = x.round() as i64;
    let (lo, hi) = if 2 * radius >= n {
        let lo = centre - (n as i64) / 2;
        (lo, lo + n as i64)
    } else {
        (centre - radius as i64, centre + radius as i64 + 1)
    };
    (lo..hi)
        .map(|b| (b.rem_euclid(n as i64) as usize, response(x - b as Real)))
        .collect()
}

/// Cell-averaging threshold factor `N (Pfa^(-1/N) - 1)`.
pub fn ca_threshold(cells: usize, false_alarm: Real) -> Real {
    let n = cells as Real;
    n * (false_alarm.powf(-1.0 / n) - 1.0)
}

/// Offset in `[-0.5, 0.5]` of a tone from the bin of power `centre` with
/// neighbour powers `left`, `right`: exact two-bin estimators for one tone
/// (`a / (1 + a)` rectangular, `(2a - 1) / (a + 1)` Hann, `a` the amplitude ratio).
fn tone_offset(window: Window, left: Real, centre: Real, right: Real) -> Real {
    let (side, sign) = if right >= left {
        (right, 1.0)
    } else {
        (left, -1.0)
    };
    let a = (side / centre.max(1e-300)).sqrt().min(1.0);
    let delta = match window {
        Window::Rectangular => a / (1.0 + a),
        Window::Hann => (2.0 * a - 1.0) / (a + 1.0),
    };
    sign * delta.clamp(0.0, 0.5)
}

/// CFAR on the power map, then angle peaks over the virtual array in every detected cell.
pub fn detect(
    cube: &RangeDopplerCube,
    map: &RangeDopplerMap,
    spec: &RadarSpec,
    noise_power: Real,
) -> Vec<RadarDetection> {
    let (n, m) = (map.range_bins, map.doppler_bins);
    let [gr, gd] = spec.cfar.guard;
    let [tr, td] = spec.cfar.train;
    let er = gr + tr;
    let ed = (gd + td).min(m / 2 - 1);
    let gd = gd.min(ed);
    let floor = noise_power * spec.channels() as Real;
    let min_bin = (spec.min_range / spec.range_resolution()).ceil() as usize;
    let mut out = Vec::new();
    for c in 0..m {
        for b in min_bin.max(er).max(1)..n.saturating_sub(er.max(1)) {
            if !is_local_max(map, c, b) {
                continue;
            }
            let (mut sum, mut count) = (0.0, 0usize);
            for dc in -(ed as i64)..=ed as i64 {
                let row = (c as i64 + dc).rem_euclid(m as i64) as usize;
                for db in -(er as i64)..=er as i64 {
                    if dc.unsigned_abs() as usize <= gd && db.unsigned_abs() as usize <= gr {
                        continue;
                    }
                    sum += map.at(row, (b as i64 + db) as usize);
                    count += 1;
                }
            }
            let level = (sum / count.max(1) as Real).max(floor);
            if map.at(c, b) <= ca_threshold(count.max(1), spec.cfar.false_alarm) * level {
                continue;
            }
            out.extend(angle_detections(cube, map, spec, c, b, noise_power));
        }
    }
    out.sort_by(|a, b| {
        a.range
            .total_cmp(&b.range)
            .then(a.azimuth.total_cmp(&b.azimuth))
    });
    out
}

fn is_local_max(map: &RangeDopplerMap, c: usize, b: usize) -> bool {
    let (n, m) = (map.range_bins as i64, map.doppler_bins as i64);
    let p = map.at(c, b);
    if p <= 0.0 {
        return false;
    }
    for dc in -1i64..=1 {
        for db in -1i64..=1 {
            let col = b as i64 + db;
            if (dc, db) == (0, 0) || col < 0 || col >= n {
                continue;
            }
            let q = map.at((c as i64 + dc).rem_euclid(m) as usize, col as usize);
            if q > p || (q == p && (dc, db) < (0, 0)) {
                return false;
            }
        }
    }
    true
}

/// Maximum of `f` on `[a, b]` by golden-section search.
fn golden(f: impl Fn(Real) -> Real, mut a: Real, mut b: Real) -> Real {
    let g = 0.5 * (5f64.sqrt() - 1.0);
    let (mut c, mut d) = (b - g * (b - a), a + g * (b - a));
    let (mut fc, mut fd) = (f(c), f(d));
    for _ in 0..40 {
        if fc > fd {
            (b, d, fd) = (d, c, fc);
            c = b - g * (b - a);
            fc = f(c);
        } else {
            (a, c, fc) = (c, d, fd);
            d = a + g * (b - a);
            fd = f(d);
        }
    }
    0.5 * (a + b)
}

/// Direction cosines within `steps` of `start` that maximize the beamformed power of `values`.
fn refine_direction(
    values: &[Complex64],
    spec: &RadarSpec,
    start: (Real, Real),
    steps: [Real; 2],
) -> (Real, Real) {
    let (mut u, mut w) = start;
    for _ in 0..2 {
        if steps[0] > 0.0 {
            u = golden(
                |x| beamform(values, spec, x, w).norm_sqr(),
                u - steps[0],
                u + steps[0],
            );
        }
        if steps[1] > 0.0 {
            w = golden(
                |x| beamform(values, spec, u, x).norm_sqr(),
                w - steps[1],
                w + steps[1],
            );
        }
    }
    (u, w)
}

/// RELAX sweeps: each component re-estimated against the channels minus all the others.
fn relax(
    values: &[Complex64],
    spec: &RadarSpec,
    found: &mut [(Real, Real, Complex64)],
    steps: [Real; 2],
) {
    if found.len() < 2 {
        return;
    }
    for _ in 0..4 {
        for i in 0..found.len() {
            let mut partial = values.to_vec();
            for (j, &(u, w, a)) in found.iter().enumerate() {
                if j != i {
                    for (v, s) in partial.iter_mut().zip(steering(spec, u, w)) {
                        *v -= a * s;
                    }
                }
            }
            let (u, w) = refine_direction(&partial, spec, (found[i].0, found[i].1), steps);
            found[i] = (u, w, beamform(&partial, spec, u, w));
        }
    }
}

/// Beamformed amplitude of one cell's channels towards direction cosines `(u, w)`.
fn beamform(values: &[Complex64], spec: &RadarSpec, u: Real, w: Real) -> Complex64 {
    let sum: Complex64 = values
        .iter()
        .zip(steering(spec, u, w))
        .map(|(v, s)| v * s.conj())
        .sum();
    sum / spec.channels() as Real
}

fn angle_detections(
    cube: &RangeDopplerCube,
    map: &RangeDopplerMap,
    spec: &RadarSpec,
    c: usize,
    b: usize,
    noise_power: Real,
) -> Vec<RadarDetection> {
    let m = map.doppler_bins;
    let mut values: Vec<Complex64> = (0..spec.channels()).map(|k| cube.at(k, c, b)).collect();
    let ny = if spec.array[0] > 1 {
        spec.angle_bins[0]
    } else {
        1
    };
    let nz = if spec.array[1] > 1 {
        spec.angle_bins[1]
    } else {
        1
    };
    let cosine = |j: Real, bins: usize| {
        if bins > 1 {
            2.0 * (j - 0.5 * bins as Real) / bins as Real
        } else {
            0.0
        }
    };
    let range_offset = tone_offset(
        spec.window,
        map.at(c, b - 1),
        map.at(c, b),
        map.at(c, b + 1),
    );
    let doppler_offset = tone_offset(
        spec.window,
        map.at((c + m - 1) % m, b),
        map.at(c, b),
        map.at((c + 1) % m, b),
    );
    let range = (b as Real + range_offset) * spec.range_resolution();
    let velocity = -((c as Real + doppler_offset) - 0.5 * m as Real) * spec.velocity_resolution();
    let scallop = tone_response(spec.window, spec.samples, range_offset).norm_sqr()
        * tone_response(spec.window, spec.chirps, doppler_offset).norm_sqr();
    let steps = [ny, nz].map(|bins| if bins > 1 { 2.0 / bins as Real } else { 0.0 });
    let original = values.clone();
    let mut found: Vec<(Real, Real, Complex64)> = Vec::new();
    let mut spectrum = vec![0.0; ny * nz];
    for _ in 0..spec.cfar.angle_targets.max(1) {
        for jz in 0..nz {
            let w = cosine(jz as Real, nz);
            for jy in 0..ny {
                spectrum[jz * ny + jy] =
                    beamform(&values, spec, cosine(jy as Real, ny), w).norm_sqr();
            }
        }
        let peak = (0..ny * nz)
            .max_by(|&i, &j| spectrum[i].total_cmp(&spectrum[j]))
            .unwrap_or(0);
        let start = (
            cosine((peak % ny) as Real, ny),
            cosine((peak / ny) as Real, nz),
        );
        let (u, w) = refine_direction(&values, spec, start, steps);
        let amplitude = beamform(&values, spec, u, w);
        let signal = amplitude.norm_sqr() / scallop.max(1e-12);
        let strongest =
            found.iter().map(|f| f.2.norm_sqr()).fold(0.0, Real::max) / scallop.max(1e-12);
        if signal < strongest * 10f64.powf(-0.1 * spec.cfar.angle_span_db)
            || signal < -noise_power * spec.cfar.false_alarm.ln()
        {
            break;
        }
        found.push((u, w, amplitude));
        relax(&original, spec, &mut found, steps);
        values.clone_from(&original);
        for &(u, w, a) in &found {
            for (v, s) in values.iter_mut().zip(steering(spec, u, w)) {
                *v -= a * s;
            }
        }
    }
    let mut out = Vec::new();
    for (u, w, amplitude) in found {
        let signal = amplitude.norm_sqr() / scallop.max(1e-12);
        if u * u + w * w >= 1.0 {
            continue;
        }
        let elevation = w.asin();
        let azimuth = (u / elevation.cos()).clamp(-1.0, 1.0).asin();
        let pattern = spec.beam.power(azimuth, elevation);
        if pattern < 1e-3 {
            continue;
        }
        out.push(RadarDetection {
            range,
            azimuth,
            elevation,
            radial_velocity: velocity,
            rcs: signal * 4.0 * PI * range.powi(4) / (spec.link_constant() * pattern * pattern),
            snr_db: 10.0 * (signal / noise_power).log10(),
            power_dbm: 10.0 * (signal * 1e3).max(1e-300).log10(),
            position: beam::direction(azimuth, elevation) * range,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scatterer_nodes_keep_each_echo_amplitude_and_centroid() {
        let spec = RadarSpec {
            array: [4, 2],
            ..Default::default()
        };
        let grid = crate::echo::ray_grid([0.6, 0.3], [5, 3], &spec.beam);
        let (amplitude, scale) = (Complex64::new(0.3, -0.4), 2.0);
        let zero = Complex64::new(0.0, 0.0);
        for (i, ray) in grid.rays.iter().enumerate() {
            let echo = Echo {
                ray: i as u32,
                range: 7.31 + 0.013 * i as Real,
                radial_velocity: 1.07 - 0.21 * i as Real,
                amplitude,
                diffuse: zero,
                moment: zero,
                spread: 0.0,
                point: molla_math::Vec3::ZERO,
                shape: None,
                body: molla_core::BodyId::NONE,
                bounced: false,
            };
            let nodes = gather_scatterers(&[echo], &grid, &spec, scale);
            let total: Complex64 = nodes.iter().map(|n| n.amplitude).sum();
            assert!((total - amplitude * scale).norm() < 1e-12, "{total}");
            let centroid = |at: fn(&Scatterer) -> Real| -> Real {
                nodes
                    .iter()
                    .map(|n| at(n) * (n.amplitude / (amplitude * scale)).re)
                    .sum()
            };
            let d = ray.direction;
            assert!((centroid(|n| n.range) - echo.range).abs() < 1e-9);
            assert!((centroid(|n| n.radial_velocity) - echo.radial_velocity).abs() < 1e-9);
            assert!((centroid(|n| n.u) - d.y).abs() < 1e-9);
            assert!((centroid(|n| n.w) - d.z).abs() < 1e-9);
        }
    }

    #[test]
    fn rendered_tones_match_the_transformed_samples() {
        for window in [Window::Rectangular, Window::Hann] {
            let spec = RadarSpec {
                samples: 64,
                chirps: 16,
                array: [4, 2],
                window,
                ..Default::default()
            };
            let scatterers = [
                Scatterer {
                    range: 7.3,
                    radial_velocity: 1.1,
                    u: 0.2,
                    w: -0.1,
                    amplitude: Complex64::new(0.3, -0.4),
                },
                Scatterer {
                    range: 12.05,
                    radial_velocity: -6.0,
                    u: -0.5,
                    w: 0.3,
                    amplitude: Complex64::new(-1.0, 0.2),
                },
            ];
            let direct = AdcCube::synthesize(&scatterers, &spec).transform(&spec);
            let rendered = render_cube(&scatterers, &spec);
            let err = direct
                .data
                .iter()
                .zip(&rendered.data)
                .map(|(a, b)| (a - b).norm())
                .fold(0.0, Real::max);
            let bound = if window == Window::Hann { 5e-4 } else { 1e-9 };
            assert!(err < bound, "{window:?}: {err}");
        }
    }

    #[test]
    fn hann_tone_response_peaks_at_one_and_scallops() {
        assert!((tone_response(Window::Hann, 128, 0.0).norm() - 1.0).abs() < 1e-12);
        let half = tone_response(Window::Hann, 128, 0.5).norm();
        assert!((20.0 * half.log10() + 1.42).abs() < 0.02, "{half}");
        assert!(tone_response(Window::Hann, 128, 2.0).norm() < 1e-12);
    }

    #[test]
    fn cfar_factor_matches_rohling() {
        assert!((ca_threshold(16, 1e-6) - 21.94).abs() < 0.01);
    }
}
