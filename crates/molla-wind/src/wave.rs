//! The waves of the turbulence: drawing them from the spectral tensor and summing them.

use crate::mann::{BAND, covariance, factors, lifetime};
use molla_math::{Real, Vec3};
use std::f64::consts::TAU;

/// Plane waves over a ground that no air passes, one array per number.
///
/// The velocity of a wave is `p cos h + q sin h`. The angle `h`, in turns, grows along the ground
/// and with the height and falls with time. A flow without rotation takes away its part through
/// the ground and fades with the height (Hunt and Graham 1978).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Waves {
    pub flat: [Vec<Real>; 3],
    pub rise: Vec<Real>,
    /// Rate at which the flow of the ground fades with the height (1/m).
    pub decay: Vec<Real>,
    pub rate: Vec<Real>,
    pub phase: Vec<Real>,
    pub p: [Vec<Real>; 3],
    pub q: [Vec<Real>; 3],
}

/// Reproducible numbers from 0 to 1.
struct Draw(u64);

impl Draw {
    fn next(&mut self) -> Real {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as Real / (1u64 << 53) as Real
    }
}

/// Axes and sizes from which waves are drawn.
pub(crate) struct Draught {
    pub along: Vec3,
    pub up: Vec3,
    /// Speed at which the waves travel (m/s).
    pub speed: Real,
    /// Standard deviation along the wind (m/s).
    pub strength: Real,
    pub length: Real,
    pub shear: Real,
    pub count: usize,
    pub seed: u64,
}

impl Waves {
    pub fn draw(d: &Draught) -> Self {
        let mut out = Self::default();
        let mut draw = Draw(d.seed);
        let across = d.up.cross(d.along);
        let unit = d.strength / covariance(d.shear).x_axis.x.sqrt();
        let band = (BAND[1] / BAND[0]).ln();
        let [height, turn] = [draw.next(), draw.next()];
        // Sizes and directions spread evenly; one shift for all directions.
        for i in 0..d.count {
            let n = i as Real;
            let k = BAND[0] * (band * (n + draw.next()) / d.count as Real).exp();
            let z = 2.0 * (n * 0.618_033_988_749_894_9 + height).fract() - 1.0;
            let angle = TAU * (n * 0.754_877_666_246_692_7 + turn).fract();
            let flat = (1.0 - z * z).sqrt();
            let wave = Vec3::new(flat * angle.cos(), flat * angle.sin(), z) * k;
            let share = 4.0 * std::f64::consts::PI * k.powi(3) * band / d.count as Real;
            let size = unit * (2.0 * share).sqrt();
            let [mut a, mut b] = [Vec3::ZERO; 2];
            for v in factors(wave, lifetime(d.shear, k)) {
                let (s, c) = (TAU * draw.next()).sin_cos();
                a += v * (size * c);
                b += v * (size * s);
            }
            let world = |v: Vec3| d.along * v.x + across * v.y + d.up * v.z;
            let turns = 1.0 / (TAU * d.length);
            let ground = (d.along * wave.x + across * wave.y) * turns;
            for (list, value) in [
                (&mut out.flat, ground),
                (&mut out.p, world(a)),
                (&mut out.q, world(-b)),
            ] {
                for axis in 0..3 {
                    list[axis].push(value[axis]);
                }
            }
            out.rise.push(wave.z * turns);
            out.decay.push(wave.x.hypot(wave.y) / d.length);
            out.rate.push(wave.x * turns * d.speed);
            out.phase.push(draw.next());
        }
        out
    }

    pub fn len(&self) -> usize {
        self.rise.len()
    }

    /// Velocity at `point`, `height` over the ground.
    pub fn sum(&self, point: Vec3, height: Real, time: Real, up: Vec3) -> Vec3 {
        const LANES: usize = 8;
        let n = self.len();
        let [fx, fy, fz] = self.flat.each_ref().map(|v| &v[..n]);
        let [px, py, pz] = self.p.each_ref().map(|v| &v[..n]);
        let [qx, qy, qz] = self.q.each_ref().map(|v| &v[..n]);
        let (rise, rate, phase) = (&self.rise[..n], &self.rate[..n], &self.phase[..n]);
        let decay = &self.decay[..n];
        let mut total = Vec3::ZERO;
        for start in (0..n).step_by(LANES) {
            let mut part = [[0.0; LANES]; 3];
            for lane in 0..LANES.min(n - start) {
                let i = start + lane;
                let along = fx[i] * point.x + fy[i] * point.y + fz[i] * point.z;
                let ground = along - rate[i] * time + phase[i];
                let (s, c) = sin_cos_turns(ground + rise[i] * height);
                let (s0, c0) = sin_cos_turns(ground);
                let fade = decaying(decay[i] * height);
                let wp = px[i] * up.x + py[i] * up.y + pz[i] * up.z;
                let wq = qx[i] * up.x + qy[i] * up.y + qz[i] * up.z;
                let out = fade * (wq * c0 - wp * s0) * TAU / decay[i];
                let down = fade * (wp * c0 + wq * s0);
                part[0][lane] = px[i] * c + qx[i] * s + fx[i] * out - up.x * down;
                part[1][lane] = py[i] * c + qy[i] * s + fy[i] * out - up.y * down;
                part[2][lane] = pz[i] * c + qz[i] * s + fz[i] * out - up.z * down;
            }
            total += Vec3::from_array(part.map(|p| p.iter().sum::<Real>()));
        }
        total
    }
}

/// Exponential of minus `x` ≥ 0.
#[inline(always)]
fn decaying(x: Real) -> Real {
    // Adding this number leaves the nearest integer in the low bits.
    const ROUND: Real = 6_755_399_441_055_744.0;
    const C: [Real; 12] = [
        1.0,
        1.0,
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5_040.0,
        1.0 / 40_320.0,
        1.0 / 362_880.0,
        1.0 / 3_628_800.0,
        1.0 / 39_916_800.0,
    ];
    let x = -x.min(700.0);
    let shifted = x * std::f64::consts::LOG2_E + ROUND;
    let r = x - (shifted - ROUND) * std::f64::consts::LN_2;
    let scale = Real::from_bits(shifted.to_bits().wrapping_add(1023) << 52);
    let high = C[8] + r * (C[9] + r * (C[10] + r * C[11]));
    let mid = C[4] + r * (C[5] + r * (C[6] + r * (C[7] + r * high)));
    scale * (C[0] + r * (C[1] + r * (C[2] + r * (C[3] + r * mid))))
}

/// Sine and cosine of an angle in turns.
#[inline(always)]
pub(crate) fn sin_cos_turns(turns: Real) -> (Real, Real) {
    // Adding and taking away this number rounds to the nearest integer.
    const ROUND: Real = 6_755_399_441_055_744.0;
    let r = turns - ((turns + ROUND) - ROUND);
    let quarter = 0.25 - (r.abs() - 0.25).abs();
    (
        quarter_sine(quarter).copysign(r),
        quarter_sine(0.25 - r.abs()),
    )
}

/// Sine of at most a quarter turn to either side.
#[inline(always)]
fn quarter_sine(turns: Real) -> Real {
    const C: [Real; 9] = [
        1.0,
        -1.0 / 6.0,
        1.0 / 120.0,
        -1.0 / 5_040.0,
        1.0 / 362_880.0,
        -1.0 / 39_916_800.0,
        1.0 / 6_227_020_800.0,
        -1.0 / 1_307_674_368_000.0,
        1.0 / 355_687_428_096_000.0,
    ];
    let x = turns * TAU;
    let z = x * x;
    let high = C[5] + z * (C[6] + z * (C[7] + z * C[8]));
    x * (C[0] + z * (C[1] + z * (C[2] + z * (C[3] + z * (C[4] + z * high)))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn own_exponential_matches_the_library() {
        for i in 0..50_000 {
            let x = i as Real * 0.013_7;
            let e = (-x).exp();
            assert!((decaying(x) - e).abs() <= 1e-12 * e, "{x}");
        }
        assert!(decaying(1e9) < 1e-300);
    }

    #[test]
    fn own_sine_and_cosine_match_the_library() {
        for i in -40_000..40_000 {
            let t = i as Real * 1.234_5e-3;
            let ((s, c), (a, b)) = (sin_cos_turns(t), (TAU * t).sin_cos());
            assert!((s - a).abs() < 1e-12 && (c - b).abs() < 1e-12, "{t}");
        }
    }
}
