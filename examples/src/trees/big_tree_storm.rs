use super::big_tree_model::{BEECH, TreeShape};
use super::big_tree_sim::{G, TreeSim};
use crate::harness::follow::Film;
use crate::harness::prelude::*;
use molla_solvers::strands::{ExplicitConfig, Relaxation};
use std::cell::RefCell;
use std::f64::consts::TAU;
use std::ops::Range;

pub const SPEC: Spec = Spec {
    name: "big_tree_storm",
    about: "A rising storm bends a big tree until its wood tears and whole limbs come down.",
    look_for: "the crown bowing further in each of three gusts, until wood tears along its fibres at a fork and a limb folds over, hangs by a strip and comes down; yellow splintered stubs are left behind. The tree is made of 420 strands of green beech, each running from the root to the tip of a twig, cut into 22 cm cells and joined to each other along the grain. The crown folds together in strong wind, so its drag grows slower than the square of the wind speed, as measured on real trees. At the start a steady wind lets the tree go, and it sways as free-standing broadleaf trees do (Jackson and others, 2019). Forests break at about 42 m/s (Virot and others, 2016), and so should the big limbs here. The yellow slivers at the torn ends are drawn on; where the fibres tear and how the pieces move is computed.",
    view: View::Fixed(camera([2.2, 9.2, 0.0], 24.0, 0.5, 0.05)),
    seconds: 20.0,
    limits: Limits {
        budget: 1500.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const SHAPE: TreeShape = TreeShape {
    strands: 420,
    pitch: 0.026,
    cell: 0.22,
    bole: 3.2,
    crown: 16.0,
    flare: [0.45, 0.45],
    side: [0.34, 0.50],
    spread: 1.15,
    leaves_per_cell: 7,
    burden: 680.0,
    seed: 11,
    lean: 0.0,
    cut: None,
};
/// Green mass above ground of a beech with a stem of 56 cm (kg), after Jenkins and others 2003.
#[cfg(test)]
const TREE: f64 = 4320.0;
/// Steady wind that is let go at the start (m/s), and how long the tree then swings in calm air (s).
const LEANING: f64 = 12.0;
const CALM: f64 = 2.6;
/// Sway frequency of free-standing broadleaf trees of this shape (Hz), Jackson and others 2019, figure 3.
const SWAY: [f64; 2] = [0.4, 0.6];
/// Wind of the gusts at 10 m height: time and speed (s, m/s).
const WIND: [[f64; 2]; 11] = [
    [CALM, 1.0],
    [3.4, 12.0],
    [4.4, 28.0],
    [5.4, 15.0],
    [6.5, 36.0],
    [7.6, 17.0],
    [8.8, 44.0],
    [10.0, 16.0],
    [11.0, 5.0],
    [12.2, 1.5],
    [14.5, 0.5],
];
/// Limbs count from this mass (kg).
const LIMB: f64 = 30.0;

fn mean_wind(time: f64) -> f64 {
    let i = WIND
        .partition_point(|w| w[0] <= time)
        .clamp(1, WIND.len() - 1);
    let ([t0, a], [t1, b]) = (WIND[i - 1], WIND[i]);
    let u = ((time - t0) / (t1 - t0)).clamp(0.0, 1.0);
    a + (b - a) * u * u * (3.0 - 2.0 * u)
}

/// Wind along x with gusts that travel with it.
fn wind(p: Vec3, time: f64) -> Vec3 {
    let mean = mean_wind(time) * (p.y.max(0.3) / 10.0).powf(0.2);
    let gust = |length: f64, share: f64, phase: f64| {
        let at = (p.x + 0.4 * p.z + 0.2 * p.y) / length;
        share * (TAU * (at - 17.0 * time / length) + phase).sin()
    };
    let swell = 1.0 + gust(38.0, 0.14, 0.6) + gust(17.0, 0.08, 2.1) + gust(6.3, 0.05, 4.0);
    let across = gust(23.0, 0.10, 1.0) + gust(9.0, 0.06, 3.0);
    let lift = gust(12.0, 0.05, 5.0);
    Vec3::new(swell, lift, across) * mean
}

/// The limb that breaks first, as a run of the scene shows: when it comes off (s) and where it grew.
const FIRST: (f64, [f64; 3]) = (6.55, [-3.20, 10.28, 0.68]);
/// The close view starts so long before the break and lasts at most so long after it (s).
const AHEAD: f64 = 1.0;
const LONGEST: f64 = 5.0;
/// Slow motion around the break (s), and its factor.
const TEARING: Range<f64> = -0.2..0.7;
const SLOW: f64 = 4.0;

struct Storm {
    sim: TreeSim,
    /// Wind speed at 10 m when the first limb broke, and the time.
    broke: Option<[f64; 2]>,
    limbs: usize,
    fallen: f64,
    lowest: f64,
    /// Cell at the base of the limb that breaks first, and when that limb lay on the ground.
    first: usize,
    landed: Option<f64>,
    film: RefCell<(Film, f64)>,
    clock: f64,
    /// Crown displacement in the calm at the start: time and distance (s, m).
    swing: Vec<[f64; 2]>,
}

fn build() -> Result<Box<dyn Scene>> {
    let config = ExplicitConfig {
        gravity: Vec3::new(0.0, -G, 0.0),
        relaxation: Relaxation {
            ratio: 0.12,
            time: 0.12,
        },
        ..Default::default()
    };
    let mut sim = TreeSim::new(SHAPE.grow(BEECH)?, config)?;
    sim.settle(3.0, Vec3::X * LEANING)?;
    let cells = sim.tree.model.fibers();
    let far = |i: &usize| cells[*i].rest.position.distance(FIRST.1.into());
    let first = (0..cells.len())
        .min_by(|a, b| far(a).total_cmp(&far(b)))
        .unwrap_or(0);
    Ok(Box::new(Storm {
        sim,
        broke: None,
        limbs: 0,
        fallen: 0.0,
        lowest: 0.0,
        first,
        landed: None,
        film: RefCell::default(),
        clock: 0.0,
        swing: Vec::new(),
    }))
}

impl Storm {
    fn close_up(&self) -> bool {
        let since = self.sim.time - FIRST.0;
        since > -AHEAD && since < LONGEST && self.landed.is_none_or(|t| self.sim.time < t + 0.5)
    }

    fn slow(&self) -> bool {
        TEARING.contains(&(self.sim.time - FIRST.0))
    }

    /// Mean displacement along the wind of the wood that grew above 10 m (m).
    fn lean(&self) -> f64 {
        let cells = self
            .sim
            .tree
            .model
            .fibers()
            .iter()
            .zip(&self.sim.state.motions);
        let high = cells.filter(|(c, _)| c.rest.position.y > 10.0);
        let (sum, count) = high.fold((0.0, 0.0), |(sum, count), (c, m)| {
            (sum + m.pose.position.x - c.rest.position.x, count + 1.0)
        });
        sum / count
    }

    /// Frequency of the swing in the calm (Hz), from its first two turning points.
    fn sway(&self) -> f64 {
        let turns: Vec<f64> = self
            .swing
            .windows(3)
            .filter(|w| (w[1][1] - w[0][1]) * (w[2][1] - w[1][1]) < 0.0)
            .map(|w| {
                let [a, b, c] = [w[0][1], w[1][1], w[2][1]];
                w[1][0] + 0.5 * (w[1][0] - w[0][0]) * (a - c) / (a - 2.0 * b + c)
            })
            .collect();
        match turns[..] {
            [first, second, ..] => 0.5 / (second - first),
            _ => f64::NAN,
        }
    }

    /// Cell of a piece that lies nearest to the root along its strand.
    fn base(&self, piece: &[usize]) -> usize {
        let mut place = vec![0; self.sim.state.motions.len()];
        for ids in &self.sim.tree.strands {
            for (k, &id) in ids.iter().enumerate() {
                place[id as usize] = k;
            }
        }
        piece.iter().copied().min_by_key(|&i| place[i]).unwrap_or(0)
    }

    fn log(&self) {
        let [fast, mean] = self.sim.speeds();
        let pieces = self.sim.pieces();
        eprintln!(
            "t {:.3} wind {:.1} torn {} limbs {} fallen {:.1} kg fast {fast:.2} mean {mean:.4} low {:.4} full {} {} lean {:.4} sway {:.3} landed {:?} biggest {:?}",
            self.sim.time,
            mean_wind(self.sim.time),
            self.sim.torn_fibres(),
            self.limbs,
            self.fallen,
            self.lowest,
            self.sim.state.fullest,
            self.sim.fastest(),
            self.lean(),
            self.sway(),
            self.landed,
            pieces.iter().find(|p| !p.rooted).map(|p| (
                p.mass,
                self.sim.tree.model.fibers()[self.base(&p.cells)]
                    .rest
                    .position,
                p.centre.y
            )),
        );
    }
}

impl Scene for Storm {
    fn slowdown(&self) -> f64 {
        if self.slow() { SLOW } else { 1.0 }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        self.clock += dt * self.slowdown();
        self.sim.step(dt, &wind, &|_, _| Vec3::ZERO)?;
        if self.sim.time <= CALM {
            self.swing.push([self.sim.time, self.lean()]);
        }
        let pieces = self.sim.pieces();
        let loose: Vec<_> = pieces.iter().filter(|p| !p.rooted).collect();
        self.limbs = loose.iter().filter(|p| p.mass >= LIMB).count();
        self.fallen = loose.iter().map(|p| p.mass).sum();
        if self.limbs > 0 && self.broke.is_none() {
            self.broke = Some([mean_wind(self.sim.time), self.sim.time]);
        }
        let motion = &self.sim.state.motions[self.first];
        let down = motion.pose.position.y < 1.0 && motion.linear_velocity.length() < 0.5;
        if self.landed.is_none() && down {
            self.landed = Some(self.sim.time);
        }
        self.lowest = self.lowest.min(self.sim.lowest());
        if std::env::var_os("TREE_LOG").is_some() {
            self.log();
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.sim.draw(canvas);
        let at = self.sim.state.motions[self.first].pose.position;
        let (number, wanted) = if self.close_up() {
            (
                1,
                camera(at.with_y(at.y.max(1.2)).to_array(), 6.0, 0.5, 0.04),
            )
        } else if self.sim.time < FIRST.0 {
            (0, SPEC.view.at(0.0))
        } else {
            (2, SPEC.view.at(0.0))
        };
        let mut film = self.film.borrow_mut();
        let dt = self.clock - film.1;
        film.1 = self.clock;
        canvas.camera = Some(film.0.step(number, wanted, dt));
        canvas.reserve([
            "wind at 10 m   00.0 m/s",
            "torn fibres       0000",
            "limbs down          00   slow motion x4",
        ]);
        canvas.text(format!(
            "wind at 10 m   {:4.1} m/s",
            mean_wind(self.sim.time)
        ));
        canvas.text(format!("torn fibres    {:7}", self.sim.torn_fibres()));
        let slow = if self.slow() {
            format!("   slow motion x{SLOW:.0}")
        } else {
            String::new()
        };
        canvas.text(format!("limbs down     {:7}{slow}", self.limbs));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sim.speeds()[0].is_finite(),
            energy: None,
            clearance: Some(self.sim.lowest()),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let [wind, _] = self.broke.unwrap_or([f64::NAN; 2]);
        let [fast, mean] = self.sim.speeds();
        vec![
            Check::within(
                "sway frequency of the crown, less 0.5",
                self.sway() - 0.5 * (SWAY[0] + SWAY[1]),
                0.5 * (SWAY[1] - SWAY[0]),
                "Hz",
            ),
            Check::within(
                "wind when the first limb breaks, less 42",
                wind - 42.0,
                10.0,
                "m/s",
            ),
            Check::at_least("limbs broken off", self.limbs as f64, 2.0, ""),
            Check::at_most("mean speed at the end", mean, 0.05, "m/s"),
            Check::at_most("fastest cell at the end", fast, 0.1, "m/s"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::big_tree_model::beam_sway;
    use super::*;

    #[test]
    fn beam_theory_puts_the_sway_in_the_measured_range() {
        let (sway, mass) = beam_sway(&SHAPE, 1000.0, 9.5e9);
        assert!((SWAY[0]..SWAY[1]).contains(&sway), "{sway} Hz");
        assert!((mass - TREE).abs() < 0.05 * TREE, "{mass} kg");
    }
}
