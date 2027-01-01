//! The one noise, bias, sampling-period and latency layer every sensor channel goes through.
//!
//! A channel's true value passes, at each of its sample instants, through
//! `measured = quantize(truth + bias + white)` and a cutoff clamp; the
//! samples then wait `delay` seconds in a FIFO before they are read out.
//! The random streams are seeded, so a seed reproduces every reading.

use std::collections::VecDeque;
use std::f64::consts::TAU;

use molla_core::{Error, Result};
use molla_math::{Real, Vec3};

/// SplitMix64 stream with Box-Muller normals.
#[derive(Clone, Copy, Debug)]
pub struct SensorRng {
    state: u64,
    spare: Option<Real>,
}

impl SensorRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
            spare: None,
        }
    }

    /// Independent stream `index` of the family seeded by `seed`.
    pub fn stream(seed: u64, index: u64) -> Self {
        let mut mix = Self::new(seed ^ index.wrapping_mul(0xD1B5_4A32_D192_ED03));
        Self::new(mix.next_u64())
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1).
    pub fn uniform(&mut self) -> Real {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard normal.
    pub fn normal(&mut self) -> Real {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = self.uniform().max(1e-15);
        let u2 = self.uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }

    pub fn normal_vec3(&mut self) -> Vec3 {
        Vec3::new(self.normal(), self.normal(), self.normal())
    }
}

/// Rounds to the nearest multiple of `step`; a zero step passes the value through.
pub fn quantize(value: Real, step: Real) -> Real {
    if step > 0.0 {
        (value / step).round() * step
    } else {
        value
    }
}

/// Measurement error of one channel, per component.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Noise {
    /// White noise standard deviation per sample.
    pub std: Real,
    /// White noise density (unit / sqrt(Hz)); its per-sample deviation is `density / sqrt(period)`.
    pub density: Real,
    /// Initial bias, one value per component or one value for all; empty is zero.
    pub bias: Vec<Real>,
    /// Bias random-walk density (unit / sqrt(s)).
    pub bias_walk: Real,
    /// Output quantization step; zero is continuous.
    pub quantization: Real,
}

impl Noise {
    pub fn white(std: Real) -> Self {
        Self {
            std,
            ..Self::default()
        }
    }

    pub fn is_zero(&self) -> bool {
        self.std == 0.0
            && self.density == 0.0
            && self.bias.iter().all(|&b| b == 0.0)
            && self.bias_walk == 0.0
            && self.quantization == 0.0
    }

    pub fn validate(&self, dim: usize) -> Result<()> {
        let finite_nonneg = |v: Real| v.is_finite() && v >= 0.0;
        if !finite_nonneg(self.std)
            || !finite_nonneg(self.density)
            || !finite_nonneg(self.bias_walk)
            || !finite_nonneg(self.quantization)
            || self.bias.iter().any(|b| !b.is_finite())
            || !(self.bias.is_empty() || self.bias.len() == 1 || self.bias.len() == dim)
        {
            return Err(Error::Build("invalid sensor noise".into()));
        }
        Ok(())
    }
}

/// When a channel samples and how long its samples take to arrive (MuJoCo `interval` and `delay`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    /// Sampling period in seconds; zero samples on every evaluation.
    pub period: Real,
    /// Last sample time before the start, in `(-period, 0]`; zero means `-period`.
    pub phase: Real,
    /// Transport delay in seconds.
    pub delay: Real,
}

impl Timing {
    pub fn every(period: Real) -> Self {
        Self {
            period,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.period.is_finite()
            || self.period < 0.0
            || !self.delay.is_finite()
            || self.delay < 0.0
            || !self.phase.is_finite()
            || self.phase > 0.0
            || (self.period > 0.0 && self.phase <= -self.period)
        {
            return Err(Error::Build("invalid sensor timing".into()));
        }
        Ok(())
    }
}

/// Noise, bias and delay state of one channel.
#[derive(Clone, Debug)]
pub struct Channel {
    noise: Noise,
    timing: Timing,
    cutoff: Option<(Real, Real)>,
    rng: SensorRng,
    bias: Vec<Real>,
    last_sample: Option<Real>,
    last_noise_time: Option<Real>,
    queue: VecDeque<(Real, Real, Vec<Real>)>,
    output: Vec<Real>,
    output_time: Real,
    fresh: bool,
    available: bool,
}

impl Channel {
    /// `cutoff` clamps every component to `[lo, hi]` after the noise.
    pub fn new(
        dim: usize,
        noise: Noise,
        timing: Timing,
        cutoff: Option<(Real, Real)>,
        rng: SensorRng,
    ) -> Result<Self> {
        noise.validate(dim)?;
        timing.validate()?;
        let bias = (0..dim)
            .map(|i| match noise.bias.len() {
                0 => 0.0,
                1 => noise.bias[0],
                _ => noise.bias[i],
            })
            .collect();
        Ok(Self {
            noise,
            timing,
            cutoff,
            rng,
            bias,
            last_sample: None,
            last_noise_time: None,
            queue: VecDeque::new(),
            output: vec![0.0; dim],
            output_time: 0.0,
            fresh: false,
            available: false,
        })
    }

    /// Current bias per component.
    pub fn bias(&self) -> &[Real] {
        &self.bias
    }

    /// Latest delivered reading; zeros until the first sample arrives.
    pub fn output(&self) -> &[Real] {
        &self.output
    }

    /// Time at which the delivered reading was sampled.
    pub fn output_time(&self) -> Real {
        self.output_time
    }

    /// The latest evaluation delivered a new sample.
    pub fn fresh(&self) -> bool {
        self.fresh
    }

    /// At least one sample has been delivered.
    pub fn available(&self) -> bool {
        self.available
    }

    /// Whether `time` is a sample instant of this channel.
    pub fn due(&self, time: Real) -> bool {
        let period = self.timing.period;
        if period <= 0.0 {
            return true;
        }
        let last = self.last_sample.unwrap_or(if self.timing.phase == 0.0 {
            -period
        } else {
            self.timing.phase
        });
        time + 1e-9 * period.max(1.0) >= last + period
    }

    /// Advance to `time`: walk the bias, sample `truth` when due, deliver delayed samples.
    pub fn advance(&mut self, time: Real, truth: &[Real]) {
        if let Some(prev) = self.last_noise_time
            && self.noise.bias_walk > 0.0
            && time > prev
        {
            let scale = self.noise.bias_walk * (time - prev).sqrt();
            for b in &mut self.bias {
                *b += self.rng.normal() * scale;
            }
        }
        let interval = self
            .last_noise_time
            .map_or(self.timing.period, |prev| time - prev);
        self.last_noise_time = Some(time);
        if self.due(time) {
            let period = self.timing.period;
            self.last_sample = Some(match self.last_sample {
                Some(last) if period > 0.0 => {
                    let mut next = last + period;
                    while next + period <= time {
                        next += period;
                    }
                    next
                }
                _ if period > 0.0 => {
                    let base = if self.timing.phase == 0.0 {
                        -period
                    } else {
                        self.timing.phase
                    };
                    base + ((time - base) / period).floor().max(1.0) * period
                }
                _ => time,
            });
            let sample_interval = if period > 0.0 { period } else { interval };
            let mut std = self.noise.std * self.noise.std;
            if self.noise.density > 0.0 && sample_interval > 0.0 {
                std += self.noise.density * self.noise.density / sample_interval;
            }
            let std = std.sqrt();
            let sample: Vec<Real> = truth
                .iter()
                .zip(&self.bias)
                .map(|(&t, &b)| {
                    let white = if std > 0.0 {
                        self.rng.normal() * std
                    } else {
                        0.0
                    };
                    let mut v = quantize(t + b + white, self.noise.quantization);
                    if let Some((lo, hi)) = self.cutoff {
                        v = v.clamp(lo, hi);
                    }
                    v
                })
                .collect();
            self.queue
                .push_back((time + self.timing.delay, time, sample));
        }
        self.fresh = false;
        let tolerance = 1e-9 * self.timing.delay.max(1.0);
        while self
            .queue
            .front()
            .is_some_and(|(t, _, _)| *t <= time + tolerance)
        {
            let (_, sampled, sample) = self.queue.pop_front().expect("front checked");
            self.output = sample;
            self.output_time = sampled;
            self.fresh = true;
            self.available = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_repeat_per_seed_and_differ_across_seeds() {
        let draw = |seed, index| {
            let mut rng = SensorRng::stream(seed, index);
            (0..8).map(|_| rng.normal()).collect::<Vec<_>>()
        };
        assert_eq!(draw(7, 0), draw(7, 0));
        assert_ne!(draw(7, 0), draw(8, 0));
        assert_ne!(draw(7, 0), draw(7, 1));
    }

    #[test]
    fn period_follows_mujoco_interval_schedule() {
        let mut channel = Channel::new(
            1,
            Noise::default(),
            Timing::every(2.5),
            None,
            SensorRng::new(1),
        )
        .unwrap();
        let mut sampled = Vec::new();
        for step in 0..15 {
            let time = step as Real;
            channel.advance(time, &[time]);
            if channel.fresh() {
                sampled.push(time);
            }
        }
        assert_eq!(sampled, vec![0.0, 3.0, 5.0, 8.0, 10.0, 13.0]);

        let mut shifted = Channel::new(
            1,
            Noise::default(),
            Timing {
                period: 2.5,
                phase: -1.5,
                delay: 0.0,
            },
            None,
            SensorRng::new(1),
        )
        .unwrap();
        let mut sampled = Vec::new();
        for step in 0..15 {
            let time = step as Real;
            shifted.advance(time, &[time]);
            if shifted.fresh() {
                sampled.push(time);
            }
        }
        assert_eq!(sampled, vec![1.0, 4.0, 6.0, 9.0, 11.0, 14.0]);
    }

    #[test]
    fn delay_holds_samples_back() {
        let mut channel = Channel::new(
            1,
            Noise::default(),
            Timing {
                delay: 0.03,
                ..Timing::default()
            },
            None,
            SensorRng::new(1),
        )
        .unwrap();
        let mut seen = Vec::new();
        for step in 0..6 {
            let time = step as Real * 0.01;
            channel.advance(time, &[step as Real]);
            seen.push((channel.available(), channel.output()[0]));
        }
        assert_eq!(seen[2], (false, 0.0));
        assert_eq!(seen[3], (true, 0.0));
        assert_eq!(seen[5], (true, 2.0));
    }

    #[test]
    fn white_noise_has_its_deviation_and_cutoff_clamps() {
        let mut channel = Channel::new(
            1,
            Noise::white(0.5),
            Timing::default(),
            None,
            SensorRng::new(3),
        )
        .unwrap();
        let n = 20_000;
        let (mut sum, mut sq) = (0.0, 0.0);
        for i in 0..n {
            channel.advance(i as Real * 0.001, &[1.0]);
            let e = channel.output()[0] - 1.0;
            sum += e;
            sq += e * e;
        }
        let mean = sum / n as Real;
        let std = (sq / n as Real - mean * mean).sqrt();
        assert!(mean.abs() < 0.02, "{mean}");
        assert!((std - 0.5).abs() < 0.02, "{std}");

        let mut clamped = Channel::new(
            2,
            Noise {
                bias: vec![3.0],
                quantization: 0.25,
                ..Noise::default()
            },
            Timing::default(),
            Some((-2.0, 2.0)),
            SensorRng::new(3),
        )
        .unwrap();
        clamped.advance(0.0, &[0.1, -6.0]);
        assert_eq!(clamped.output(), &[2.0, -2.0]);
        clamped.advance(0.1, &[-2.9, -3.2]);
        assert_eq!(clamped.output(), &[0.0, -0.25]);
    }

    #[test]
    fn bias_walk_spreads_with_the_square_root_of_time() {
        let walk = 0.2;
        let runs = 400;
        let mut sq = 0.0;
        for seed in 0..runs {
            let mut channel = Channel::new(
                1,
                Noise {
                    bias_walk: walk,
                    ..Noise::default()
                },
                Timing::default(),
                None,
                SensorRng::new(seed),
            )
            .unwrap();
            for i in 0..=100 {
                channel.advance(i as Real * 0.04, &[0.0]);
            }
            sq += channel.bias()[0] * channel.bias()[0];
        }
        let spread = (sq / runs as Real).sqrt();
        let expected = walk * 4.0_f64.sqrt();
        assert!(
            (spread - expected).abs() < 0.1 * expected,
            "{spread} {expected}"
        );
    }
}
