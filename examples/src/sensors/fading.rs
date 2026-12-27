//! How often a radar finds a rough post, calculated instead of simulated.
//!
//! A surface that is rough against the wavelength sends back the sum of many patches with random
//! phases. The power of that sum is exponentially distributed about its Lambert mean, as in the
//! Swerling models of a fading target, so some sweeps miss the post however good the radar is.

use molla_math::{Real, Vec3};
use molla_sensors::radar::{RadarFrame, RadarSpec, RangeDopplerMap, ca_threshold, tone_response};
use std::f64::consts::PI;

/// Upright cylinder with a Lambert surface.
#[derive(Clone, Copy)]
pub struct Post {
    pub foot: Vec3,
    pub radius: Real,
    pub height: Real,
    /// Lambert backscatter parameter of the surface.
    pub diffuse: Real,
}

/// Points of a post's surface around the half that faces the radar, and up its height.
const AROUND: usize = 24;
const UP: usize = 48;

/// One piece of the surface as the radar sees it.
struct Piece {
    range: Real,
    /// Radial speed (m/s), positive away.
    speed: Real,
    /// Mean received power (W).
    power: Real,
}

/// Pieces of `post` for a level radar at `at` that looks along +X and moves at `velocity`.
fn pieces(post: &Post, spec: &RadarSpec, at: Vec3, velocity: Vec3) -> Vec<Piece> {
    let to_radar = (at - post.foot).with_y(0.0).normalize_or(Vec3::X);
    let aside = Vec3::Y.cross(to_radar);
    let absorption = spec.medium.absorption(spec.carrier);
    let area = post.radius * PI / AROUND as Real * post.height / UP as Real;
    let mut out = Vec::with_capacity(AROUND * UP);
    for i in 0..AROUND {
        let turn = PI * ((i as Real + 0.5) / AROUND as Real - 0.5);
        let normal = to_radar * turn.cos() + aside * turn.sin();
        for j in 0..UP {
            let height = post.height * (j as Real + 0.5) / UP as Real;
            let offset = post.foot + normal * post.radius + Vec3::Y * height - at;
            let range = offset.length();
            let facing = -normal.dot(offset) / range;
            let elevation = (offset.y / range).asin();
            if facing <= 0.0 || elevation.abs() > 0.5 * spec.fov[1] {
                continue;
            }
            let gain = spec.beam.power(offset.z.atan2(offset.x), elevation);
            let section = post.diffuse * facing * facing * area;
            let loss = 10f64.powf(-0.2 * absorption * range);
            out.push(Piece {
                range,
                speed: -velocity.dot(offset) / range,
                power: spec.link_constant() * gain * gain * loss * section
                    / (4.0 * PI * range.powi(4)),
            });
        }
    }
    out
}

/// Mean power of `pieces` in range cell `b` and speed cell `c`.
fn in_cell(pieces: &[Piece], spec: &RadarSpec, c: i64, b: i64) -> Real {
    let speed_bin = |p: &Piece| 0.5 * spec.chirps as Real - p.speed / spec.velocity_resolution();
    pieces
        .iter()
        .map(|p| {
            let along = p.range / spec.range_resolution() - b as Real;
            let across = speed_bin(p) - c as Real;
            p.power
                * tone_response(spec.window, spec.samples, along).norm_sqr()
                * tone_response(spec.window, spec.chirps, across).norm_sqr()
        })
        .sum()
}

/// Mean power around cell `(c, b)` that the detector compares with, and the number of its cells.
fn surroundings(map: &RangeDopplerMap, spec: &RadarSpec, c: i64, b: i64) -> (Real, usize) {
    let ([gr, gd], [tr, td]) = (spec.cfar.guard, spec.cfar.train);
    let (er, ed) = ((gr + tr) as i64, (gd + td) as i64);
    let (mut sum, mut count) = (0.0, 0);
    for dc in -ed..=ed {
        for db in -er..=er {
            let inside = dc.abs() <= gd as i64 && db.abs() <= gr as i64;
            if !inside && (0..map.range_bins as i64).contains(&(b + db)) {
                let row = (c + dc).rem_euclid(map.doppler_bins as i64) as usize;
                sum += map.at(row, (b + db) as usize);
                count += 1;
            }
        }
    }
    (sum / count.max(1) as Real, count)
}

/// Chance that one sweep finds `post`, given what surrounds its echo in `frame`.
///
/// The echo adds in step over the `k` channels and has the mean `s`, the noise `n` of each channel
/// does not, so the power averaged over the channels is an exponential part with the mean
/// `s + n / k` and a gamma part of the other `k - 1` noise terms.
pub fn chance(post: &Post, spec: &RadarSpec, frame: &RadarFrame, at: Vec3, velocity: Vec3) -> Real {
    let pieces = pieces(post, spec, at, velocity);
    let total: Real = pieces.iter().map(|p| p.power).sum();
    if total <= 0.0 {
        return 0.0;
    }
    let mean = |f: fn(&Piece) -> Real| pieces.iter().map(|p| f(p) * p.power).sum::<Real>() / total;
    let b = (mean(|p| p.range) / spec.range_resolution()).round() as i64;
    let speed = mean(|p| p.speed) / spec.velocity_resolution();
    let c = (0.5 * spec.chirps as Real - speed).round() as i64;
    let mut best = (0.0, c, b);
    for dc in -1..=1 {
        for db in -1..=1 {
            let power = in_cell(&pieces, spec, c + dc, b + db);
            if power > best.0 {
                best = (power, c + dc, b + db);
            }
        }
    }
    let (level, count) = surroundings(&frame.map, spec, best.1, best.2);
    let k = spec.channels() as Real;
    let noise = frame.noise_power * k;
    let limit = ca_threshold(count, spec.cfar.false_alarm) * level.max(noise);
    let mean = best.0 + noise / k;
    let others = (1.0 - noise / (k * mean)).powf(1.0 - k);
    ((-limit / mean).exp() * others).min(1.0)
}

/// Share of the echo that keeps its phase while the radar moves on from `from` to `to`, squared:
/// one while the post stays in the same fade, zero once the next echo has nothing to do with it.
pub fn likeness(post: &Post, wavelength: Real, from: Vec3, to: Vec3) -> Real {
    let (mut re, mut im) = (0.0, 0.0);
    let near = (from - post.foot).with_y(0.0).normalize_or(Vec3::X) * post.radius;
    for j in 0..UP {
        let height = post.height * (j as Real + 0.5) / UP as Real;
        let p = post.foot + near + Vec3::Y * height;
        let phase = 4.0 * PI / wavelength * (p.distance(to) - p.distance(from));
        re += phase.cos();
        im += phase.sin();
    }
    (re * re + im * im) / (UP * UP) as Real
}
