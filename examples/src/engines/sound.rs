//! Sound of an exhaust, made from the gas that the simulated tail pipe blows out.
//!
//! The end of a pipe is a point source: the pressure of the air at a distance follows the change
//! of the flow. The sound runs with the film, so that slow motion lowers it like a slow tape.

use molla_combustion::EngineState;
use std::f64::consts::{PI, TAU};

/// Samples of a second of film, and film frames in it.
pub const RATE: u32 = 48_000;
const FRAMES: usize = 30;
/// Distance of the ears from the pipe, m.
const DISTANCE: f64 = 2.0;
/// The silencer takes away what lies above this frequency, Hz.
const SILENCER: f64 = 1500.0;
/// Slower changes of the pressure are no sound, Hz.
const LOWEST: f64 = 20.0;

/// What an engine sounds like at both ears.
#[derive(Default)]
pub struct Track {
    /// Flow of each pipe in kg/s and its pressure behind the silencer in Pa.
    pipes: Vec<[f64; 2]>,
    /// Simulated time, and the pressure in Pa at the left ear, the right ear and from all pipes
    /// equally.
    heard: Vec<(f64, [f64; 3])>,
    /// Firings of the engine up to each of these times.
    fired: Vec<f64>,
}

impl Track {
    /// The pipes blew out these flows during the last `h` seconds of the simulation, in which the
    /// engine fired `rate` times a second. Each pipe comes with its loudness at both ears.
    pub fn push(&mut self, h: f64, rate: f64, pipes: impl Iterator<Item = (f64, [f64; 2])>) {
        let near = 1.0 / (4.0 * PI * DISTANCE);
        let blend = 1.0 - (-TAU * SILENCER * h).exp();
        let mut now = [0.0; 3];
        for (i, (flow, [left, right])) in pipes.enumerate() {
            if i == self.pipes.len() {
                self.pipes.push([flow, 0.0]);
            }
            let [last, soft] = &mut self.pipes[i];
            *soft += blend * (near * (flow - *last) / h - *soft);
            *last = flow;
            for (sum, share) in now.iter_mut().zip([left, right, 1.0]) {
                *sum += share * *soft;
            }
        }
        self.hear(h, rate, now);
    }

    /// Adds `h` seconds in which these pressures in Pa were heard at the left ear, the right ear
    /// and from all sources equally, while the machine fired `rate` times a second.
    pub fn hear(&mut self, h: f64, rate: f64, pressure: [f64; 3]) {
        let time = self.time();
        self.heard.push((time + h, pressure));
        self.fired
            .push(self.fired.last().unwrap_or(&0.0) + h * rate);
    }

    /// The last `seconds` in even steps, `rate` a second.
    pub fn last(&self, seconds: f64, rate: f64) -> Vec<[f64; 3]> {
        let from = self.time() - seconds;
        let count = (seconds * rate) as usize;
        self.at((0..count).map(|k| from + k as f64 / rate))
    }

    /// Simulated time so far.
    pub fn time(&self) -> f64 {
        self.heard.last().map_or(0.0, |p| p.0)
    }

    /// The same from what a state has recorded since the last call.
    pub fn take(&mut self, state: &mut EngineState, rate: f64) {
        for [h, flow] in state.record.replace(Vec::new()).unwrap_or_default() {
            self.push(h, rate, std::iter::once((flow, [0.5; 2])));
        }
    }

    /// Pressure at times of the simulation, which must not fall.
    fn at(&self, times: impl Iterator<Item = f64>) -> Vec<[f64; 3]> {
        let mut k = 1;
        let sample = |t: f64| {
            while k + 1 < self.heard.len() && self.heard[k].0 < t {
                k += 1;
            }
            let (Some(a), Some(b)) = (self.heard.get(k - 1), self.heard.get(k)) else {
                return [0.0; 3];
            };
            let u = ((t - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
            [0, 1, 2].map(|ear| a.1[ear] + u * (b.1[ear] - a.1[ear]))
        };
        times.map(sample).collect()
    }

    /// Pressure at both ears in a film whose frames end at these times of the simulation.
    pub fn film(&self, frames: &[f64]) -> Vec<[f64; 2]> {
        let each = RATE as usize / FRAMES;
        let times = frames.iter().enumerate().flat_map(|(i, end)| {
            let start = if i == 0 { 0.0 } else { frames[i - 1] };
            (0..each).map(move |k| start + (end - start) * k as f64 / each as f64)
        });
        self.at(times).iter().map(|v| [v[0], v[1]]).collect()
    }

    /// How alike the sound in the `seconds` before `end` is to that one firing later, up to 1.
    pub fn evenness(&self, end: f64, seconds: f64) -> f64 {
        let last = self.heard.len().saturating_sub(1);
        let fired = |t: f64| self.fired[self.heard.partition_point(|p| p.0 < t).min(last)];
        if end <= seconds {
            return f64::NAN;
        }
        let gap = seconds / (fired(end) - fired(end - seconds));
        let count = (seconds * f64::from(RATE)) as usize;
        let [now, later] = [gap, 0.0].map(|back| {
            let start = end - seconds - back;
            let times = (0..count).map(|k| start + k as f64 / f64::from(RATE));
            self.at(times).iter().map(|v| v[2]).collect::<Vec<_>>()
        });
        let product = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        product(&now, &later) / (product(&now, &now) * product(&later, &later)).sqrt()
    }

    /// How far the frequency at which the sound repeats in the `seconds` before `end` is from the
    /// firings of the engine in that time, in percent; not a number when too little was heard. The
    /// sound repeats every `firings`: more than one when the pipes get them at uneven times.
    pub fn off_beat(&self, end: f64, seconds: f64, firings: f64) -> f64 {
        let rate = f64::from(RATE);
        let last = self.heard.len().saturating_sub(1);
        let fired = |t: f64| {
            let k = self.heard.partition_point(|p| p.0 < t).min(last);
            self.fired.get(k).copied().unwrap_or(f64::NAN)
        };
        let expected = (fired(end) - fired(end - seconds)) / seconds / firings;
        let reach = if firings > 1.0 { 0.4 / firings } else { 0.7 };
        let lags = [1.0 - reach, 1.0 + reach].map(|k| (k * rate / expected) as usize);
        let count = (seconds * rate) as usize;
        // Too little was heard to tell the beat.
        if lags[1] >= count {
            return f64::NAN;
        }
        let times = (0..count).map(|k| end - (count - k) as f64 / rate);
        let part: Vec<f64> = self.at(times).iter().map(|v| v[2]).collect();
        let alike = |lag: usize| -> f64 {
            let pairs = part.iter().zip(&part[lag..]);
            let pairs = pairs.take(count.saturating_sub(lags[1]));
            pairs.map(|(a, b)| a * b).sum()
        };
        let best = (lags[0]..=lags[1]).max_by(|a, b| alike(*a).total_cmp(&alike(*b)));
        best.map_or(f64::NAN, |lag| {
            100.0 * (rate / lag as f64 / expected - 1.0).abs()
        })
    }
}

/// Samples to play: without what is too low to hear, the loudest moment at four fifths.
pub fn loud(mut heard: Vec<[f64; 2]>) -> Vec<[f32; 2]> {
    let keep = (-TAU * LOWEST / f64::from(RATE)).exp();
    for ear in 0..2 {
        let (mut last, mut high) = (0.0, 0.0);
        for v in &mut heard {
            high = keep * (high + v[ear] - last);
            last = v[ear];
            v[ear] = high;
        }
    }
    let peak = heard
        .iter()
        .flatten()
        .fold(1e-12_f64, |m, v| m.max(v.abs()));
    let scaled = |v: &[f64; 2]| v.map(|v| (0.8 * v / peak) as f32);
    heard.iter().map(scaled).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pulsing_flow_is_heard_at_its_own_rate_and_at_the_right_loudness() {
        // 0.01 kg/s of swing, 100 times a second.
        let mut track = Track::default();
        let h = 3e-5;
        for i in 0..(3.0 / h) as usize {
            let flow = 0.02 + 0.01 * (TAU * 100.0 * h * i as f64).sin();
            track.push(h, 100.0, std::iter::once((flow, [0.5; 2])));
        }
        assert!(track.off_beat(track.time(), 1.0, 1.0) < 0.5);
        assert!(track.off_beat(track.time(), 0.01, 1.0).is_nan());
        assert!(track.evenness(track.time(), 1.0) > 0.999);
        let late = &track.heard[track.heard.len() / 2..];
        let peak = late.iter().fold(0.0_f64, |m, v| m.max(v.1[0] + v.1[1]));
        let expected = 0.01 * TAU * 100.0 / (4.0 * PI * DISTANCE);
        let silencer = 1.0 / (100.0_f64 / SILENCER).hypot(1.0);
        assert!((peak / (expected * silencer) - 1.0).abs() < 0.02, "{peak}");
        // A second of film at real speed, then two seconds at half of it.
        let frames: Vec<f64> = (1..=90)
            .map(|i| f64::from(i.min(30) + (i - 30).max(0) / 2) / 30.0)
            .collect();
        let film = loud(track.film(&frames));
        assert_eq!(film.len(), 3 * RATE as usize);
        let turns = |part: &[[f32; 2]]| {
            let rises = |w: &&[[f32; 2]]| w[0][0] < 0.0 && w[1][0] >= 0.0;
            part.windows(2).filter(rises).count()
        };
        assert!(turns(&film[..48_000]).abs_diff(100) <= 1);
        assert!(turns(&film[48_000..]).abs_diff(100) <= 1);
    }
}
