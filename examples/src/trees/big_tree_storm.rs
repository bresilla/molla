use super::big_tree_beam::BeamTree;
use super::big_tree_model::{BEECH, TreeShape};
use super::big_tree_saves::{self, Saved};
use super::big_tree_sim::{G, TreeSim};
use crate::harness::follow::Film;
use crate::harness::prelude::*;
use molla_math::Mat3;
use molla_solvers::strands::{ExplicitConfig, ExplicitState, Relaxation};
use std::cell::RefCell;
use std::f64::consts::TAU;
use std::ops::Range;
use std::path::Path;

pub const SPEC: Spec = Spec {
    name: "big_tree_storm",
    about: "A rising storm bends a big tree until its wood tears and whole limbs come down.",
    look_for: "the crown bowing further in each of three gusts, until wood tears along its fibres at a fork and a limb folds over, hangs by a strip and comes down; yellow splintered stubs are left behind. The tree is made of 400 strands of green beech, each running from the root to the tip of a twig, cut into 11 cm cells and joined to each other along the grain. The crown folds together in strong wind, so its drag grows slower than the square of the wind speed, as measured on real trees. Before the storm the crown is pulled aside by a few centimetres and let go, and it sways as often as beam theory says and as measured on broadleaf trees of this shape (Jackson and others, 2019). Forests break at about 42 m/s (Virot and others, 2016), and so should the big limbs here. The yellow slivers at the torn ends are drawn on; where the fibres tear and how the pieces move is computed.",
    view: View::Fixed(camera([5.2, 13.3, 0.0], 37.5, 0.5, 0.05)),
    seconds: 20.0,
    limits: Limits {
        budget: 1500.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

pub const SHAPE: TreeShape = TreeShape {
    strands: 400,
    pitch: 0.026,
    cell: 0.11,
    bole: 5.0,
    crown: 22.5,
    flare: [0.45, 0.45],
    side: [0.36, 0.50],
    spread: 0.9,
    shoots: 12.0,
    burden: 640.0,
    seed: 11,
    lean: 0.0,
    cut: None,
};
/// Green mass above ground of a middling beech with a stem of 56 cm (kg), after Jenkins and others 2003.
#[cfg(test)]
const TREE: f64 = 4250.0;
/// Before the storm the trunk is pulled aside by so much at 8 to 9 m of height (m) and let go in calm
/// air; its swing is measured for so long (s).
const PULL: f64 = 0.03;
const SWING: f64 = 7.2;
/// Sway frequency of broadleaf trees of this shape, in forests and standing alone (Hz), Jackson and others 2019, figure 3.
const SWAY: [f64; 2] = [0.13, 0.33];
/// Wind of the gusts at 10 m height: time and speed (s, m/s).
const WIND: [[f64; 2]; 11] = [
    [0.0, 1.0],
    [1.6, 12.0],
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
    /// Fibres torn before the first gust.
    early: usize,
    sway: Sway,
    /// State to go on from; until its time the scene computes nothing.
    resumed: Option<Saved>,
}

/// Sway of the trunk after a pull, by the model and by beam theory.
struct Sway {
    fit: Fit,
    /// Frequency by beam theory (Hz).
    beam: f64,
    /// Deflection of the trunk under the pull over that of the beams (1).
    give: f64,
}

/// Pull the tree into its slowest swing, let it go in calm air and watch the trunk.
fn sway(sim: &mut TreeSim) -> Result<Sway> {
    let beams = BeamTree::new(&SHAPE, BEECH);
    let (beam, shape) = beams.slowest();
    let cells = sim.tree.model.fibers();
    let nodes: Vec<usize> = cells
        .iter()
        .map(|c| beams.nearest(c.rest.position))
        .collect();
    let masses: Vec<f64> = cells.iter().map(|c| c.mass.mass).collect();
    let heights: Vec<f64> = cells.iter().map(|c| c.rest.position.y).collect();
    let level = |i: &usize| (8.0..9.0).contains(&heights[*i]);
    let radius = |i: usize| sim.tree.seats[i].radius;
    let all = || 0..masses.len();
    let thickest = all().filter(level).map(radius).fold(0.0, f64::max);
    let trunk: Vec<usize> = all()
        .filter(level)
        .filter(|&i| radius(i) > 0.99 * thickest)
        .collect();
    let count = trunk.len() as f64;
    let there = trunk.iter().map(|&i| shape[nodes[i]]).sum::<Vec3>() / count;
    let (scale, way) = (PULL / there.length(), there.normalize_or_zero());
    let at = |sim: &TreeSim| {
        let place = |&i: &usize| sim.state.motions[i].pose.position.dot(way);
        trunk.iter().map(place).sum::<f64>() / count
    };
    // A pull of the squared angular frequency times the shape holds the tree in that shape.
    let hold = scale * (TAU * beam).powi(2);
    let pull = |i: usize, _: &ExplicitState| shape[nodes[i]] * (hold * masses[i]);
    let calm = |_: usize, _: &ExplicitState| Vec3::ZERO;
    sim.settle(2.4, 0.8, &calm)?;
    let rest = at(sim);
    sim.settle(3.2, 0.8, &pull)?;
    let log = std::env::var_os("TREE_LOG").is_some();
    let clock = std::time::Instant::now();
    let mut trace = vec![at(sim)];
    let step = 0.04;
    for _ in 0..(SWING / step) as usize {
        sim.step(step, &|_, _| Vec3::ZERO, &calm)?;
        trace.push(at(sim));
        if log && trace.len() % 10 == 1 {
            eprintln!(
                "swing {:.2} s: {:.4} m, rest {rest:.4}, {:.0} s of computing",
                sim.time,
                trace[trace.len() - 1],
                clock.elapsed().as_secs_f64()
            );
        }
    }
    let give = (trace[0] - rest) / PULL;
    let fit = Fit::of(&trace, step);
    if log {
        eprintln!("trunk {count} cells, radius {thickest:.3}, rest {rest:.4}, way {way:.2?}");
        eprintln!("swing {trace:.4?}");
        eprintln!("crossings {:.3?}", crossings(&trace, step));
        eprintln!("give {give:.4}, beam {beam:.4} Hz");
        eprintln!(
            "fit {:.4} Hz, damping {:.4}, {:.4} m, phase {:.3}, left over {:.5} m",
            fit.frequency, fit.damping, fit.amplitude, fit.phase, fit.rest
        );
    }
    sim.settle(2.4, 0.8, &calm)?;
    Ok(Sway { fit, beam, give })
}

/// Times at which a trace passes its mean (s).
fn crossings(trace: &[f64], step: f64) -> Vec<f64> {
    let mean = trace.iter().sum::<f64>() / trace.len() as f64;
    let pairs = trace.windows(2).enumerate();
    pairs
        .filter(|(_, w)| (w[0] - mean) * (w[1] - mean) < 0.0)
        .map(|(i, w)| step * (i as f64 + (mean - w[0]) / (w[1] - w[0])))
        .collect()
}

/// Dying swing fitted to a trace.
#[derive(Clone, Copy, Debug)]
struct Fit {
    /// Frequency (Hz) and share of the critical damping.
    frequency: f64,
    damping: f64,
    /// First height (m) and phase (rad) of the swing.
    amplitude: f64,
    phase: f64,
    /// Root mean square of what the fit leaves over (m).
    rest: f64,
}

impl Fit {
    /// Least squares over frequency and damping, with offset, height and phase solved exactly.
    fn of(trace: &[f64], step: f64) -> Self {
        let closer = |best: Self, frequency: f64, damping: f64| {
            let fit = Self::with(trace, step, frequency, damping);
            if fit.rest < best.rest { fit } else { best }
        };
        let mut best = Self::with(trace, step, 0.2, 0.0);
        for k in 20..=300 {
            for z in 0..=15 {
                best = closer(best, 0.01 * k as f64, 0.02 * z as f64);
            }
        }
        let (mut df, mut dz) = (0.01, 0.02);
        for _ in 0..12 {
            let Self {
                frequency, damping, ..
            } = best;
            for [a, b] in [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]] {
                best = closer(best, frequency + a * df, damping + b * dz);
            }
            (df, dz) = (0.6 * df, 0.6 * dz);
        }
        best
    }

    fn with(trace: &[f64], step: f64, frequency: f64, damping: f64) -> Self {
        let omega = TAU * frequency;
        let decay = omega * damping / (1.0 - damping * damping).sqrt();
        let row = |i: usize| {
            let t = step * i as f64;
            let (sin, cos) = (omega * t).sin_cos();
            Vec3::new(1.0, cos, sin) * Vec3::new(1.0, (-decay * t).exp(), (-decay * t).exp())
        };
        let (mut square, mut side) = (Mat3::ZERO, Vec3::ZERO);
        for (i, &x) in trace.iter().enumerate() {
            let r = row(i);
            square += Mat3::from_cols(r * r.x, r * r.y, r * r.z);
            side += r * x;
        }
        let part = square.inverse() * side;
        let over: f64 = trace
            .iter()
            .enumerate()
            .map(|(i, x)| (x - part.dot(row(i))).powi(2))
            .sum();
        Self {
            frequency,
            damping,
            amplitude: part.y.hypot(part.z),
            phase: (-part.z).atan2(part.y),
            rest: (over / trace.len() as f64).sqrt(),
        }
    }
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
    // Stills for looking at the crown do without the measured swing.
    let resumed = big_tree_saves::resumed()?;
    let sway = if resumed.is_some() || std::env::var_os("TREE_STILL").is_some() {
        if resumed.is_none() {
            sim.settle(0.8, 0.4, &|_, _| Vec3::ZERO)?;
        }
        Sway {
            fit: Fit::with(&[0.0; 4], 1.0, 0.1, 0.1),
            beam: 0.0,
            give: 0.0,
        }
    } else {
        sway(&mut sim)?
    };
    let cells = sim.tree.model.fibers();
    let far = |i: &usize| cells[*i].rest.position.distance(FIRST.1.into());
    let first = (0..cells.len())
        .min_by(|a, b| far(a).total_cmp(&far(b)))
        .unwrap_or(0);
    let mut scene = Storm {
        sim,
        broke: None,
        limbs: 0,
        fallen: 0.0,
        lowest: 0.0,
        first,
        landed: None,
        film: RefCell::default(),
        clock: 0.0,
        early: 0,
        sway,
        resumed,
    };
    match scene.resumed.take() {
        Some(saved) if saved.time() < 1e-6 => scene.restore(saved)?,
        later => scene.resumed = later,
    }
    if let (Some(folder), None) = (big_tree_saves::folder(), &scene.resumed) {
        scene.save(&folder)?;
    }
    Ok(Box::new(scene))
}

impl Storm {
    fn save(&mut self, folder: &Path) -> Result<()> {
        let mut saved = self.sim.save()?;
        let [wind, time] = self.broke.unwrap_or([f64::NAN; 2]);
        let fit = &self.sway.fit;
        for x in [
            wind,
            time,
            self.landed.unwrap_or(f64::NAN),
            self.limbs as f64,
            self.fallen,
            self.lowest,
            self.early as f64,
            self.sway.beam,
            self.sway.give,
            fit.frequency,
            fit.damping,
            fit.amplitude,
            fit.phase,
            fit.rest,
        ] {
            saved.put(x);
        }
        saved.store(&folder.join(format!("{:.0}.tree", self.sim.time)))
    }

    fn restore(&mut self, mut saved: Saved) -> Result<()> {
        self.sim.restore(&mut saved)?;
        let known = |x: f64| Some(x).filter(|x| x.is_finite());
        let [wind, time] = [0; 2].map(|_| saved.take());
        self.broke = known(wind).map(|wind| [wind, time]);
        self.landed = known(saved.take());
        self.limbs = saved.take() as usize;
        self.fallen = saved.take();
        self.lowest = saved.take();
        self.early = saved.take() as usize;
        self.sway.beam = saved.take();
        self.sway.give = saved.take();
        self.sway.fit = Fit {
            frequency: saved.take(),
            damping: saved.take(),
            amplitude: saved.take(),
            phase: saved.take(),
            rest: saved.take(),
        };
        Ok(())
    }

    fn close_up(&self) -> bool {
        let since = self.sim.time - FIRST.0;
        since > -AHEAD && since < LONGEST && self.landed.is_none_or(|t| self.sim.time < t + 0.5)
    }

    fn slow(&self) -> bool {
        TEARING.contains(&(self.sim.time - FIRST.0))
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
        static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
        let mut seen = SEEN.lock().unwrap();
        for (i, bond) in self.sim.tree.model.bonds().iter().enumerate() {
            if self.sim.state.damage[i] >= 1.0 && !seen.contains(&i) {
                seen.push(i);
                let cell = bond.fibers[0] as usize;
                let place = self.sim.tree.strands.iter().find_map(|ids| {
                    let k = ids.iter().position(|&id| id as usize == cell)?;
                    Some((k, ids.len()))
                });
                if seen.len() < 200 {
                    eprintln!(
                        "tear {i} end {} at {:.2} bundle {:.4} cell {place:?}",
                        i < self.sim.tree.end_bonds,
                        self.sim.tree.model.fibers()[cell].rest.position,
                        self.sim.tree.seats[cell].radius,
                    );
                }
            }
        }
        let [fast, mean] = self.sim.speeds();
        let pieces = self.sim.pieces();
        eprintln!(
            "t {:.3} spent {:.1?} wind {:.1} torn {} limbs {} fallen {:.1} kg fast {fast:.2} mean {mean:.4} low {:.4} full {} {} landed {:?} biggest {:?}",
            self.sim.time,
            self.sim.spent,
            mean_wind(self.sim.time),
            self.sim.torn_fibres(),
            self.limbs,
            self.fallen,
            self.lowest,
            self.sim.state.fullest,
            self.sim.fastest(),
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
        if let Some(saved) = self.resumed.take() {
            if self.sim.time + dt < saved.time() - 1e-6 {
                self.sim.time += dt;
                self.resumed = Some(saved);
                return Ok(());
            }
            return self.restore(saved);
        }
        let second = (self.sim.time + 1e-6).floor();
        self.sim.step(dt, &wind, &|_, _| Vec3::ZERO)?;
        if self.sim.time < 1.0 {
            self.early = self.sim.torn_fibres();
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
        if let Some(folder) = big_tree_saves::folder()
            && (self.sim.time + 1e-6).floor() > second
        {
            self.save(&folder)?;
        }
        if std::env::var_os("TREE_LOG").is_some() {
            self.log();
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.sim.draw(canvas);
        let at = self.sim.state.motions[self.first].pose.position;
        let near = std::env::var("TREE_STILL").is_ok_and(|v| v == "near");
        let (number, wanted) = if near {
            (1, camera([-1.0, 10.6, 0.0], 11.5, 0.5, 0.05))
        } else if self.close_up() {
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
            "wood down      0000 kg",
            "limbs down          00   slow motion x4",
        ]);
        canvas.text(format!(
            "wind at 10 m   {:4.1} m/s",
            mean_wind(self.sim.time)
        ));
        canvas.text(format!("torn fibres    {:7}", self.sim.torn_fibres()));
        canvas.text(format!("wood down      {:4.0} kg", self.fallen.max(0.0)));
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
                "sway of the trunk in calm air, less 0.23",
                self.sway.fit.frequency - 0.5 * (SWAY[0] + SWAY[1]),
                0.5 * (SWAY[1] - SWAY[0]),
                "Hz",
            ),
            Check::within(
                "give of the trunk under a pull against beam theory",
                100.0 * (self.sway.give - 1.0),
                15.0,
                "%",
            ),
            Check::within(
                "sway against beam theory",
                100.0 * (self.sway.fit.frequency / self.sway.beam - 1.0),
                15.0,
                "%",
            ),
            Check::at_most(
                "gap between a leaf and its twig",
                100.0 * self.sim.foliage.gap,
                1.2,
                "cm",
            ),
            Check::at_most(
                "fibres torn before the first gust",
                self.early as f64,
                0.0,
                "",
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
    use super::super::big_tree_foliage::Foliage;
    use super::super::big_tree_model::BigTree;
    use super::*;
    use molla_geometry::convex_cut::RigidCellMotion;
    use molla_solvers::strands::Fiber;
    use molla_solvers::strands::Grain;

    #[test]
    fn fit_finds_frequency_and_damping_of_a_dying_swing() {
        let decay = TAU * 0.55 * 0.08 / (1.0_f64 - 0.08 * 0.08).sqrt();
        let swing = |t: f64| (-decay * t).exp() * (TAU * 0.55 * t + 0.3).cos();
        let trace: Vec<f64> = (0..150)
            .map(|i| 0.04 * i as f64)
            .map(|t| 0.3 + 0.05 * swing(t) + 0.004 * (TAU * 1.7 * t).cos())
            .collect();
        let fit = Fit::of(&trace, 0.04);
        assert!((fit.frequency - 0.55).abs() < 0.01, "{fit:?}");
        assert!((fit.damping - 0.08).abs() < 0.015, "{fit:?}");
        assert!((fit.amplitude - 0.05).abs() < 0.003, "{fit:?}");
        assert!((fit.phase - 0.3).abs() < 0.1, "{fit:?}");
        let times = crossings(&trace, 0.04);
        let half = (times[times.len() - 1] - times[0]) / (times.len() - 1) as f64;
        assert!((0.5 / half - 0.55).abs() < 0.03, "{times:?}");
    }

    /// What each part of the tree adds to the sway, printed for the report.
    /// Area that the crown turns to the wind (m^2).
    fn silhouette(tree: &BigTree) -> f64 {
        let still = |cell: &Fiber| RigidCellMotion {
            pose: cell.rest,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
        };
        let motions: Vec<_> = tree.model.fibers().iter().map(still).collect();
        let mut foliage = Foliage::new(tree, &mut || 100.0);
        foliage.rest(&motions);
        foliage.silhouette()
    }

    #[test]
    fn steady_wind_breaks_limbs_long_before_the_stem() {
        let crown = silhouette(&SHAPE.grow(BEECH).unwrap());
        let branches = BeamTree::new(&SHAPE, BEECH).ratings(crown);
        let least = |from: f64, to: f64| {
            let some = branches.iter().filter(|b| (from..to).contains(&b.mass));
            let weakest = some.min_by(|a, b| a.wind.total_cmp(&b.wind)).unwrap();
            eprintln!(
                "{from} to {to} kg: {:.0} m/s for {:.0} kg on {:.0} cm at {:.1}",
                weakest.wind,
                weakest.mass,
                100.0 * weakest.thickness,
                weakest.at
            );
            weakest.wind
        };
        let twigs = least(1.0, 5.0);
        let limbs = [least(LIMB, 100.0), least(100.0, 1000.0)];
        let stem = least(4000.0, f64::INFINITY);
        assert!(twigs < limbs[1] && limbs[0] <= limbs[1]);
        assert!(limbs[0] < 50.0 && stem > 1.5 * limbs[1]);
    }

    #[test]
    fn stiffer_and_lighter_trees_sway_faster() {
        let sway = |shape: TreeShape, grain: Grain, root: f64| {
            let mut beams = BeamTree::new(&shape, grain);
            beams.root = root;
            beams.slowest().0
        };
        let plain = sway(SHAPE, BEECH, f64::INFINITY);
        let show = |name: &str, other: f64| {
            eprintln!(
                "{name}: {other:.4} Hz, {:+.1} %",
                100.0 * (other / plain - 1.0)
            );
            other
        };
        show("as built", plain);
        let young = Grain {
            young: 1.1 * BEECH.young,
            ..BEECH
        };
        assert!(show("modulus + 10 %", sway(SHAPE, young, f64::INFINITY)) > plain);
        let shear = Grain {
            shear: 1e12,
            ..BEECH
        };
        assert!(show("no twist or shear", sway(SHAPE, shear, f64::INFINITY)) > plain);
        let light = Grain {
            density: 0.9 * BEECH.density,
            ..BEECH
        };
        assert!(show("density - 10 %", sway(SHAPE, light, f64::INFINITY)) > plain);
        let bare = TreeShape {
            burden: 0.0,
            ..SHAPE
        };
        assert!(show("no leaves or twigs", sway(bare, BEECH, f64::INFINITY)) > plain);
        let mut thin = BeamTree::new(&SHAPE, BEECH);
        thin.soften(7.0, 0.5 * 3.0_f64.sqrt() * SHAPE.pitch.powi(2), 1.0 / 1.18);
        assert!(show("branches of up to 7 strands 18 % softer", thin.slowest().0) < plain);
        for root in [3e6, 1e7, 3e7] {
            assert!(
                show(
                    &format!("root plate {root:.0e} N m/rad"),
                    sway(SHAPE, BEECH, root)
                ) < plain
            );
        }
    }

    #[test]
    fn beam_theory_puts_the_sway_in_the_measured_range() {
        let beams = BeamTree::new(&SHAPE, BEECH);
        let (sway, mass) = (beams.slowest().0, beams.mass());
        assert!((SWAY[0]..SWAY[1]).contains(&sway), "{sway} Hz");
        assert!((mass - TREE).abs() < 0.3 * TREE, "{mass} kg");
    }
}
