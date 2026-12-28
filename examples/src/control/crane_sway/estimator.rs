//! Rope length, swing and wind push worked out from a motion sensor on the hook.

pub const GRAVITY: f64 = 9.81;
/// Rope lengths, pivot to the middle of the bag, that are tried side by side (m).
pub const SHORTEST: f64 = 4.0;
pub const LONGEST: f64 = 10.4;
const CANDIDATES: usize = 41;
/// Assumed distance from the hook down to the middle of the bag (m).
const HOOK: f64 = 0.8;
/// Turning radius of a full box 1 m wide, squared (m^2): its inertia over its mass.
const TURNING: f64 = 1.0 / 6.0;
/// Square of the frequency at which such a box rocks on its hook (1/s^2).
const ROCKING: f64 = GRAVITY * HOOK / TURNING;
/// Error of one reading as the filter expects it.
const GYRO_ERROR: f64 = 0.012;
const ACCEL_ERROR: f64 = 0.10;
/// Random change of the rope's and the bag's turn rate (rad/s/sqrt(s)) and of the wind push
/// (m/s^2/sqrt(s)).
const RATE_WALK: f64 = 0.002;
const ROCK_WALK: f64 = 0.02;
const PUSH_WALK: f64 = 0.05;
const STATES: usize = 6;

/// What the hook feels along the rail: turn rate (rad/s) and acceleration (m/s^2).
#[derive(Clone, Copy, Debug, Default)]
pub struct Reading {
    pub gyro: f64,
    pub accel: f64,
}

/// Kalman filter of a bag that hangs on a rope of a fixed assumed length and rocks on its hook. The
/// state is rope angle, its rate, wind push per kilogram, the constant error of the gyro, bag angle
/// and its rate.
#[derive(Clone, Debug)]
pub struct Filter {
    pub length: f64,
    state: [f64; STATES],
    spread: [[f64; STATES]; STATES],
    /// Logarithm of how well the readings fit this length.
    score: f64,
}

impl Filter {
    fn new(length: f64) -> Self {
        let mut spread = [[0.0; STATES]; STATES];
        for (i, s) in [0.05_f64, 0.05, 0.5, 0.03, 0.05, 0.1]
            .into_iter()
            .enumerate()
        {
            spread[i][i] = s * s;
        }
        Self {
            length,
            state: [0.0; STATES],
            spread,
            score: 0.0,
        }
    }

    /// How far the bag hangs ahead of the trolley (m), and how fast that grows (m/s).
    pub fn ahead(&self) -> [f64; 2] {
        let [rope, turn, _, _, bag, rock] = self.state;
        let above = self.length - HOOK;
        [above * rope + HOOK * bag, above * turn + HOOK * rock]
    }

    /// Wind push per kilogram of bag (m/s^2).
    pub fn push(&self) -> f64 {
        self.state[2]
    }

    /// Take in one value that measures `row * state`.
    fn correct(&mut self, row: [f64; STATES], value: f64, error: f64) {
        let p = self.spread;
        let gain: [f64; STATES] =
            std::array::from_fn(|i| (0..STATES).map(|k| p[i][k] * row[k]).sum());
        let expected: f64 = (0..STATES).map(|k| row[k] * self.state[k]).sum::<f64>();
        let variance = error * error + (0..STATES).map(|k| row[k] * gain[k]).sum::<f64>();
        let miss = value - expected;
        for i in 0..STATES {
            self.state[i] += gain[i] * miss / variance;
            for j in 0..STATES {
                self.spread[i][j] -= gain[i] * gain[j] / variance;
            }
        }
        self.score -= 0.5 * (miss * miss / variance + variance.ln());
    }

    /// One sample: the hook turns with the bag, and feels the wind and the bend between rope and bag.
    fn read(&mut self, seen: Reading) {
        self.correct([0.0, 0.0, 0.0, 1.0, 0.0, 1.0], seen.gyro, GYRO_ERROR);
        let bend = GRAVITY + HOOK * ROCKING;
        self.correct([-bend, 0.0, 1.0, 0.0, bend, 0.0], seen.accel, ACCEL_ERROR);
    }

    /// Move the state on by `h` seconds while the crane accelerates by `drive` (m/s^2).
    fn advance(&mut self, drive: f64, h: f64) {
        let rope = self.length - HOOK;
        let mut step = [[0.0; STATES]; STATES];
        for (i, row) in step.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        step[1][0] = h * (-GRAVITY - HOOK * ROCKING) / rope;
        step[1][2] = h / rope;
        step[1][4] = h * HOOK * ROCKING / rope;
        step[5][0] = h * ROCKING;
        step[5][4] = -h * ROCKING;
        for (angle, rate) in [(0, 1), (4, 5)] {
            let turned = step[rate];
            for (s, t) in step[angle].iter_mut().zip(turned) {
                *s += h * t;
            }
        }
        let kick = -h * drive / rope;
        let old = self.state;
        self.state = std::array::from_fn(|i| (0..STATES).map(|k| step[i][k] * old[k]).sum());
        self.state[1] += kick;
        self.state[0] += h * kick;
        let p = self.spread;
        let half: [[f64; STATES]; STATES] = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..STATES).map(|k| step[i][k] * p[k][j]).sum())
        });
        self.spread = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..STATES).map(|k| half[i][k] * step[j][k]).sum())
        });
        self.spread[1][1] += RATE_WALK * RATE_WALK * h;
        self.spread[2][2] += PUSH_WALK * PUSH_WALK * h;
        self.spread[5][5] += ROCK_WALK * ROCK_WALK * h;
    }
}

/// Many filters, each with another rope length, until the measurement is closed.
pub struct Estimator {
    filters: Vec<Filter>,
    settled: Option<Filter>,
}

impl Estimator {
    pub fn new() -> Self {
        let length =
            |i: usize| SHORTEST + (LONGEST - SHORTEST) * i as f64 / (CANDIDATES - 1) as f64;
        Self {
            filters: (0..CANDIDATES).map(|i| Filter::new(length(i))).collect(),
            settled: None,
        }
    }

    pub fn read(&mut self, seen: Reading) {
        for filter in self.active() {
            filter.read(seen);
        }
    }

    pub fn advance(&mut self, drive: f64, h: f64) {
        for filter in self.active() {
            filter.advance(drive, h);
        }
    }

    fn active(&mut self) -> &mut [Filter] {
        match &mut self.settled {
            Some(filter) => std::slice::from_mut(filter),
            None => &mut self.filters,
        }
    }

    fn leader(&self) -> usize {
        let scores = self.filters.iter().map(|f| f.score).enumerate();
        scores.max_by(|a, b| a.1.total_cmp(&b.1)).map_or(0, |b| b.0)
    }

    /// The filter to trust now: the settled one, else the one that fits best.
    pub fn best(&self) -> &Filter {
        let leader = &self.filters[self.leader()];
        self.settled.as_ref().unwrap_or(leader)
    }

    /// Best rope length, by a parabola through the scores around the best candidate.
    pub fn length(&self) -> f64 {
        if let Some(filter) = &self.settled {
            return filter.length;
        }
        let i = self.leader().clamp(1, CANDIDATES - 2);
        let [a, b, c] = [i - 1, i, i + 1].map(|k| self.filters[k].score);
        let bend = a - 2.0 * b + c;
        let shift = if bend < 0.0 {
            (0.5 * (a - c) / bend).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        self.filters[i].length + shift * (self.filters[1].length - self.filters[0].length)
    }

    /// Close the measurement and go on with the best length alone.
    pub fn settle(&mut self) {
        let mut filter = self.best().clone();
        filter.length = self.length();
        self.settled = Some(filter);
    }

    /// Rope lengths with how well they fit, 1 at the best one; a smooth curve through the candidates.
    pub fn belief(&self) -> Vec<(f64, f64)> {
        const FINE: usize = 12;
        let last = CANDIDATES - 1;
        let score = |i: usize| self.filters[i.min(last)].score;
        let curve: Vec<(f64, f64)> = (0..=last * FINE)
            .map(|k| {
                let (i, t) = (k / FINE, (k % FINE) as f64 / FINE as f64);
                let [a, b, c, d] = [i.saturating_sub(1), i, i + 1, i + 2].map(score);
                let bend = 2.0 * a - 5.0 * b + 4.0 * c - d;
                let twist = 3.0 * (b - c) + d - a;
                let value = b + 0.5 * t * (c - a + t * (bend + t * twist));
                let span = (LONGEST - SHORTEST) / (last * FINE) as f64;
                (SHORTEST + span * k as f64, value)
            })
            .collect();
        let top = curve.iter().map(|c| c.1).fold(f64::MIN, f64::max);
        curve
            .into_iter()
            .map(|(x, s)| (x, (s - top).exp()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Readings of a box on a rope without mass that starts at rest in a steady wind.
    fn swing(length: f64, push: f64, seconds: f64) -> Estimator {
        let (mut rope, mut bag) = ([0.0_f64; 2], [0.0_f64; 2]);
        let (mut estimator, h, above) = (Estimator::new(), 0.001, length - HOOK);
        for i in 0..(seconds / h) as usize {
            let bend = bag[0] - rope[0];
            let (s, c) = bend.sin_cos();
            // Rope pull over the bag's mass, from the rope's fixed length
            let pull = (GRAVITY * rope[0].cos()
                + push * rope[0].sin()
                + above * rope[1] * rope[1]
                + HOOK * bag[1] * bag[1] * c)
                / (1.0 + HOOK * HOOK * s * s / TURNING);
            let turn = -pull * HOOK * s / TURNING;
            let along = pull * s + push * bag[0].cos() - HOOK * turn;
            if i.is_multiple_of(5) {
                estimator.read(Reading {
                    gyro: bag[1] + 0.01,
                    accel: along,
                });
                estimator.advance(0.0, 0.005);
            }
            let across = push * rope[0].cos() - GRAVITY * rope[0].sin();
            let speed_up = (across - HOOK * turn * c + HOOK * bag[1] * bag[1] * s) / above;
            for (part, change) in [(&mut rope, speed_up), (&mut bag, turn)] {
                part[1] += h * change;
                part[0] += h * part[1];
            }
        }
        estimator
    }

    #[test]
    fn a_swinging_load_gives_rope_length_and_push() {
        for length in [5.0, 7.3, 9.0] {
            let estimator = swing(length, 0.4, 12.0);
            assert!((estimator.length() / length - 1.0).abs() < 0.01, "{length}");
            assert!((estimator.best().push() - 0.4).abs() < 0.02, "{length}");
        }
    }

    #[test]
    fn a_load_at_rest_leaves_the_rope_length_open() {
        let likely = |e: &Estimator| {
            let curve = e.belief();
            let share = curve.iter().filter(|b| b.1 > 0.5).count();
            share as f64 / curve.len() as f64
        };
        assert!(likely(&swing(7.3, 0.0, 12.0)) > 0.75);
        assert!(likely(&swing(7.3, 0.4, 12.0)) < 0.12);
    }
}
