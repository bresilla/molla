use super::big_tree_model::{BEECH, FellingCut, TreeShape, YIELDING};
use super::big_tree_saves::{Next, Saved, Saves};
use super::big_tree_sim::{G, TreeSim};
use crate::harness::follow::Film;
use crate::harness::prelude::*;
use molla_solvers::strands::{ExplicitConfig, Relaxation};
use std::cell::RefCell;
use std::ops::Range;
use std::path::Path;

pub const SPEC: Spec = Spec {
    name: "tree_felling",
    about: "Notched and sawn, a big tree tips over its hinge and breaks up as it hits the ground.",
    look_for: "the saw freeing the wedge on the side the tree is to fall to, whose slope is already cut, and the wedge pushed out; the saw working in from the back, a little above the floor of the notch, until only a narrow hinge of fibres is left; the back cut gaping as the tree leans, the hinge bending and tearing, and the branches breaking under the falling stem. The lean is that of the centre of mass about the hinge. The yellow slivers at the torn ends are drawn on; where the fibres tear and how the pieces move is computed.",
    view: View::Fixed(camera(CLOSE.0, CLOSE.1, CLOSE.2, CLOSE.3)),
    seconds: 16.0,
    limits: Limits {
        budget: 3000.0,
        build_budget: 1800.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const CLOSE: ([f64; 3], f64, f64, f64) = ([-0.12, 0.74, 0.0], 2.7, 0.35, 0.10);
const CUT: FellingCut = FellingCut {
    height: 0.62,
    step: 0.05,
    hinge: [0.173, 0.133],
    opening: 0.9,
    kerf: 0.02,
};
pub const SHAPE: TreeShape = TreeShape {
    strands: 420,
    pitch: 0.024,
    cell: 0.1,
    bole: 3.4,
    crown: 13.0,
    flare: [0.40, 0.45],
    taper: 0.0,
    side: [0.26, 0.42],
    spread: 1.0,
    collar: 0.5,
    turn: [4.0, 8.0, 3.0],
    shoots: 9.0,
    burden: 0.0,
    seed: 23,
    lean: 0.05,
    cut: Some(CUT),
};
/// When the saw cuts the floor of the notch and the back (s).
const SAW: [[f64; 2]; 2] = [[0.6, 1.4], [2.6, 4.2]];
/// When the wedge is pushed out (s), and how fast (m/s).
const PUSH: f64 = 1.5;
const PUSH_SPEED: f64 = 1.3;
/// Pull towards that speed (1/s).
const PUSH_GAIN: f64 = 30.0;
/// Light wind from behind the tree until the hinge has torn (m/s).
const WIND: f64 = 8.0;
/// Slow motion while the hinge bends: factor and range of the lean (rad).
const SLOW: f64 = 3.0;
const BENDING: Range<f64> = 0.088..0.45;
/// Lean at which the camera starts back to show the whole tree (rad).
const BACK: f64 = 0.24;
/// Share of the hinge torn, or else the lean, at which the tree counts as falling freely.
const LET_GO: f64 = 0.9;
const LATEST: f64 = 0.35;
/// Height of the tree (m).
const HEIGHT: f64 = SHAPE.bole + SHAPE.crown;
/// Lean up to which the fall is timed (rad).
const TIMED: f64 = 0.785;

/// The falling tree as one rigid body about the hinge.
#[derive(Clone, Copy, Default)]
struct Swing {
    lean: f64,
    rate: f64,
    /// Weight times lever arm over the moment of inertia (1/s^2).
    pull: f64,
    /// Direction of the lean on the ground, from that of the notch (rad).
    aside: f64,
}

impl Swing {
    /// Time in which a rigid body leans from here to `end` (s).
    fn time_to(self, end: f64) -> f64 {
        let (h, mut lean, mut rate, mut time) = (1e-4, self.lean, self.rate, 0.0);
        while lean < end && time < 60.0 {
            rate += h * self.pull * lean.sin();
            lean += h * rate;
            time += h;
        }
        time
    }
}

struct Felling {
    sim: TreeSim,
    /// Bonds to saw through and when, the first to go last.
    kerf: Vec<(f64, usize)>,
    /// Outer edge of the notch and back of the stem along x (m).
    edges: [f64; 2],
    wedge: Vec<usize>,
    /// Cells of the tree above the cut.
    upper: Vec<usize>,
    /// Bonds of every strand of the hinge near the cut.
    hinge: Vec<Vec<usize>>,
    swing: Swing,
    /// Time and state when the hinge had torn.
    free: Option<(f64, Swing)>,
    /// Time of the fall over that of a rigid body, and its direction (rad).
    fall: Option<[f64; 2]>,
    /// Energy of motion and of height at that moment (J).
    energy: [f64; 2],
    /// Largest energy of motion since, over all the energy the fall has given (1).
    share: f64,
    /// Fastest cell so far, the wedge included (m/s).
    fastest: f64,
    film: RefCell<(Film, f64)>,
    clock: f64,
    saves: Saves,
}

fn build() -> Result<Box<dyn Scene>> {
    let config = ExplicitConfig {
        gravity: Vec3::new(0.0, -G, 0.0),
        relaxation: Relaxation {
            ratio: 0.12,
            time: 0.12,
        },
        yielding: Some(YIELDING),
        ..Default::default()
    };
    let saves = Saves::from_env()?;
    let mut sim = TreeSim::new(SHAPE.grow(BEECH)?, config)?;
    sim.show_pull = true;
    let cells = sim.tree.model.fibers();
    let end = |i: usize, side: f64| {
        let half = cells[i].shape.vertices()[6].z;
        cells[i].rest.transform_point(Vec3::Z * (side * half))
    };
    let level = |y: f64, wanted: f64| (y - wanted).abs() < 0.004;
    let wedge: Vec<usize> = (0..cells.len())
        .filter(|&i| {
            let foot = end(i, -1.0);
            level(foot.y, CUT.height) && foot.x > CUT.hinge[0]
        })
        .collect();
    let mut inside = vec![false; cells.len()];
    wedge.iter().for_each(|&i| inside[i] = true);
    let across = |i: &usize| (end(*i, -1.0).y..end(*i, 1.0).y).contains(&(CUT.height + CUT.step));
    let xs = || {
        (0..cells.len())
            .filter(across)
            .map(|i| cells[i].rest.position.x)
    };
    let edges = [
        xs().fold(0.0, f64::max) + 0.02,
        xs().fold(0.0, f64::min) - 0.02,
    ];
    let (mut kerf, mut slope) = (Vec::new(), Vec::new());
    for (i, bond) in sim.tree.model.bonds().iter().enumerate() {
        let [a, b] = bond.fibers.map(|id| id as usize);
        let joint = end(a, 1.0);
        let lengthwise = i < sim.tree.end_bonds;
        let (stage, share) = if inside[a] != inside[b] {
            let (cell, other) = if inside[a] { (a, b) } else { (b, a) };
            let x = cells[cell].rest.position.x;
            let above = end(other, -1.0).y > CUT.height + 0.02;
            if above && cells[other].rest.position.x > CUT.hinge[0] {
                slope.push(i);
                continue;
            }
            let share = (edges[0] - x) / (edges[0] - CUT.hinge[0]);
            (0, share)
        } else if lengthwise && level(joint.y, CUT.height + CUT.step) && joint.x < CUT.hinge[1] {
            (1, (joint.x - edges[1]) / (CUT.hinge[1] - edges[1]))
        } else {
            continue;
        };
        let [start, stop] = SAW[stage];
        kerf.push((start + (stop - start) * share.clamp(0.0, 1.0), i));
    }
    kerf.sort_by(|a, b| b.0.total_cmp(&a.0));
    let upper = (0..cells.len())
        .filter(|&i| !inside[i] && end(i, 1.0).y > CUT.height + CUT.step + 0.01)
        .collect();
    let mut first = 0;
    let mut hinge = Vec::new();
    for ids in &sim.tree.strands {
        let bonds = first..first + ids.len() - 1;
        first = bonds.end;
        let held = ids.iter().map(|&id| id as usize).find(across);
        if held.is_some_and(|i| (CUT.hinge[1]..CUT.hinge[0]).contains(&cells[i].rest.position.x)) {
            let near = |&i: &usize| {
                let y = end(sim.tree.model.bonds()[i].fibers[0] as usize, 1.0).y;
                (y - CUT.height).abs() < 0.4
            };
            hinge.push(bonds.filter(near).collect());
        }
    }
    sim.sever(&slope)?;
    if !saves.resuming() {
        sim.settle(2.0, 0.2, &|_, _| Vec3::ZERO)?;
        let ends = sim.tree.end_bonds;
        sim.whole(slope.iter().filter(|&&i| i < ends).count())?;
    }
    let mut scene = Felling {
        sim,
        kerf,
        edges,
        wedge,
        upper,
        hinge,
        swing: Swing::default(),
        free: None,
        fall: None,
        energy: [0.0; 2],
        share: 0.0,
        fastest: 0.0,
        film: RefCell::default(),
        clock: 0.0,
        saves,
    };
    scene.swing = scene.swing();
    if let Next::Restore(saved) = scene.saves.next(0.0) {
        scene.restore(saved)?;
    }
    if let Some(path) = scene.saves.due(-1.0, 0.0) {
        scene.write_state(&path)?;
    }
    Ok(Box::new(scene))
}

impl Felling {
    fn write_state(&mut self, path: &Path) -> Result<()> {
        let mut saved = self.sim.save()?;
        let [first, top] = self.energy;
        for x in [first, top, self.share, self.fastest] {
            saved.put(x);
        }
        let (time, from) = self.free.unwrap_or((f64::NAN, Swing::default()));
        for x in [time, from.lean, from.rate, from.pull, from.aside] {
            saved.put(x);
        }
        let [ratio, aside] = self.fall.unwrap_or([f64::NAN; 2]);
        saved.put(ratio);
        saved.put(aside);
        saved.put_film(&self.film.borrow(), self.clock);
        saved.store(path)
    }

    fn restore(&mut self, mut saved: Saved) -> Result<()> {
        self.sim.restore(&mut saved)?;
        self.energy = [saved.take(), saved.take()];
        self.share = saved.take();
        self.fastest = saved.take();
        let time = saved.take_maybe();
        let from = Swing {
            lean: saved.take(),
            rate: saved.take(),
            pull: saved.take(),
            aside: saved.take(),
        };
        self.free = time.map(|time| (time, from));
        let (ratio, aside) = (saved.take_maybe(), saved.take());
        self.fall = ratio.map(|ratio| [ratio, aside]);
        self.swing = self.swing();
        let (gone, last): (Vec<_>, Vec<_>) = self
            .saw()
            .into_iter()
            .partition(|&i| self.sim.state.damage[i] >= 1.0);
        self.sim.mark_sawn(&gone);
        self.sim.sever(&last)?;
        self.clock = saved.take_film(self.film.get_mut(), self.clock);
        Ok(())
    }

    /// Bonds that the saw has reached since the last call.
    fn saw(&mut self) -> Vec<usize> {
        let mut sawn = Vec::new();
        while self.kerf.last().is_some_and(|k| k.0 <= self.sim.time) {
            sawn.extend(self.kerf.pop().map(|k| k.1));
        }
        sawn
    }

    fn swing(&self) -> Swing {
        let hinge = Vec3::new(
            0.5 * (CUT.hinge[0] + CUT.hinge[1]),
            CUT.height + 0.5 * CUT.step,
            0.0,
        );
        let cells = self.sim.tree.model.fibers();
        let (mut mass, mut centre, mut inertia, mut turning) = (0.0, Vec3::ZERO, 0.0, 0.0);
        for &i in &self.upper {
            let (cell, motion) = (&cells[i], &self.sim.state.motions[i]);
            let (m, arm) = (cell.mass.mass, motion.pose.position - hinge);
            let axis = motion.pose.rotation.conjugate() * Vec3::Z;
            let own = axis.dot(cell.mass.inertia * axis);
            mass += m;
            centre += arm * m;
            inertia += own + m * (arm.x * arm.x + arm.y * arm.y);
            turning -= m * arm.cross(motion.linear_velocity).z + own * motion.angular_velocity.z;
        }
        centre /= mass;
        Swing {
            lean: centre.x.atan2(centre.y),
            rate: turning / inertia,
            pull: mass * G * centre.x.hypot(centre.y) / inertia,
            aside: centre.z.atan2(centre.x),
        }
    }

    /// Energy of motion and of height of all wood (J).
    fn energy(&self) -> [f64; 2] {
        let cells = self.sim.tree.model.fibers().iter();
        let motions = &self.sim.state.motions;
        cells
            .zip(motions)
            .fold([0.0; 2], |[motion, height], (c, m)| {
                let spin = m.pose.rotation.conjugate() * m.angular_velocity;
                let turning = 0.5 * spin.dot(c.mass.inertia * spin);
                let moving = 0.5 * c.mass.mass * m.linear_velocity.length_squared();
                let high = c.mass.mass * G * m.pose.position.y;
                [motion + moving + turning, height + high]
            })
    }

    fn hinge_torn(&self) -> usize {
        let torn = |bonds: &&Vec<usize>| bonds.iter().any(|&i| self.sim.state.damage[i] >= 1.0);
        self.hinge.iter().filter(torn).count()
    }

    fn wedge_place(&self) -> [Vec3; 2] {
        let motions = &self.sim.state.motions;
        let mean = |f: &dyn Fn(usize) -> Vec3| {
            self.wedge.iter().map(|&i| f(i)).sum::<Vec3>() / self.wedge.len() as f64
        };
        [
            mean(&|i| motions[i].pose.position),
            mean(&|i| motions[i].linear_velocity),
        ]
    }

    /// Blade of the saw while it cuts and while it moves in and out.
    fn blade(&self) -> Option<Transform> {
        let time = self.sim.time;
        SAW.iter().enumerate().find_map(|(stage, &[start, stop])| {
            let away = 2.2 * (start - time).max(time - stop).max(0.0);
            let u = ((time - start) / (stop - start)).clamp(0.0, 1.0);
            let [outer, back] = self.edges;
            let (from, tip, height, out) = match stage {
                0 => (outer, CUT.hinge[0], CUT.height, 1.0),
                _ => (back, CUT.hinge[1], CUT.height + CUT.step, -1.0),
            };
            let front = tip + (from - tip) * (1.0 - u) + out * (away + 0.06);
            (away < 0.8).then(|| Transform::from_translation(Vec3::new(front, height, 0.18)))
        })
    }

    fn bending(&self) -> bool {
        self.sim.time > SAW[1][0] && BENDING.contains(&self.swing.lean)
    }
}

impl Scene for Felling {
    fn slowdown(&self) -> f64 {
        if self.bending() { SLOW } else { 1.0 }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        self.clock += dt * self.slowdown();
        match self.saves.next(self.sim.time + dt) {
            Next::Compute => {}
            Next::Skip => {
                self.sim.time += dt;
                return Ok(());
            }
            Next::Restore(saved) => return self.restore(saved),
        }
        let start = self.sim.time;
        let sawn = self.saw();
        if !sawn.is_empty() {
            self.sim.sever(&sawn)?;
        }
        let mut pushes = vec![Vec3::ZERO; self.sim.state.motions.len()];
        let [place, speed] = self.wedge_place();
        if self.sim.time > PUSH && place.x < self.edges[0] + 0.12 {
            for &i in &self.wedge {
                let mass = self.sim.tree.model.fibers()[i].mass.mass;
                pushes[i] = (Vec3::X * PUSH_SPEED - speed) * (PUSH_GAIN * mass);
            }
        }
        let wind = if self.free.is_none() { WIND } else { 0.0 };
        self.sim
            .step(dt, &|_, _| Vec3::X * wind, &|i, _| pushes[i])?;
        self.fastest = self.fastest.max(self.sim.state.fastest);
        self.swing = self.swing();
        let share = self.hinge_torn() as f64 / self.hinge.len() as f64;
        let sawn = self.sim.time > SAW[1][1];
        if self.free.is_none() && sawn && (share >= LET_GO || self.swing.lean > LATEST) {
            self.free = Some((self.sim.time, self.swing));
            self.energy = self.energy();
        }
        if self.free.is_some() {
            let ([motion, height], [first, top]) = (self.energy(), self.energy);
            self.share = self.share.max(motion / (first + (top - height).max(1.0)));
        }
        if let (Some((start, from)), None) = (self.free, self.fall)
            && self.swing.lean >= TIMED
        {
            let past = (self.swing.lean - TIMED) / self.swing.rate;
            let took = self.sim.time - past - start;
            self.fall = Some([took / from.time_to(TIMED), self.swing.aside]);
        }
        if let Some(path) = self.saves.due(start, self.sim.time) {
            self.write_state(&path)?;
        }
        if std::env::var_os("TREE_LOG").is_some() {
            let [fast, mean] = self.sim.speeds();
            eprintln!(
                "t {:.3} left {} lean {:.4} rate {:.4} hinge {} of {} wedge {:.3?} torn {} fast {fast:.2} mean {mean:.4} low {:.4} full {} free {:?} fall {:?} share {:.3} fastest {:.1}",
                self.sim.time,
                self.kerf.len(),
                self.swing.lean,
                self.swing.rate,
                self.hinge_torn(),
                self.hinge.len(),
                place.to_array(),
                self.sim.torn_fibres(),
                self.sim.lowest(),
                self.sim.state.fullest,
                self.free.map(|f| (f.0, f.1.lean)),
                self.fall,
                self.share,
                self.fastest
            );
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.sim.draw(canvas);
        if let Some(pose) = self.blade() {
            canvas.cuboid(pose, Vec3::new(0.06, 0.004, 0.62), palette::SKY);
        }
        let (number, wanted) = if self.swing.lean < BACK {
            (0, camera(CLOSE.0, CLOSE.1, CLOSE.2, CLOSE.3))
        } else {
            (1, camera([8.0, 6.6, 0.0], 26.5, 0.25, 0.08))
        };
        let mut film = self.film.borrow_mut();
        let dt = self.clock - film.1;
        film.1 = self.clock;
        canvas.camera = Some(film.0.step(number, wanted, dt));
        canvas.reserve([
            "lean of the tree     00 deg",
            "torn hinge fibres  00 of 00",
            "violet: pulled hardest   slow motion x3",
        ]);
        canvas.text(format!(
            "lean of the tree    {:3.0} deg",
            self.swing.lean.to_degrees()
        ));
        canvas.text(format!(
            "torn hinge fibres  {:2} of {:2}",
            self.hinge_torn(),
            self.hinge.len()
        ));
        let slow = if self.bending() {
            format!("   slow motion x{SLOW:.0}")
        } else {
            String::new()
        };
        canvas.text(format!("violet: pulled hardest{slow}"));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sim.speeds()[0].is_finite(),
            energy: None,
            clearance: Some(self.sim.lowest()),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let [ratio, aside] = self.fall.unwrap_or([f64::NAN; 2]);
        let [fast, mean] = self.sim.speeds();
        vec![
            Check::within(
                "fall to 45 deg against a rigid body about the hinge",
                100.0 * (ratio - 1.0),
                10.0,
                "%",
            ),
            Check::within(
                "direction of fall from the notch",
                aside.to_degrees(),
                5.0,
                "deg",
            ),
            Check::at_most(
                "largest energy of motion over the energy of the fall",
                100.0 * self.share,
                102.0,
                "%",
            ),
            Check::at_most(
                "fastest cell of the film over the tip of a falling rod",
                self.fastest / (3.0 * G * HEIGHT).sqrt(),
                2.0,
                "",
            ),
            Check::at_least(
                "lean of the tree at the end",
                self.swing.lean.to_degrees(),
                75.0,
                "deg",
            ),
            Check::at_most(
                "most neighbours looked at for one cell",
                f64::from(self.sim.state.fullest),
                48.0,
                "",
            ),
            Check::at_most("mean speed at the end", mean, 0.05, "m/s"),
            Check::at_most("fastest cell at the end", fast, 0.1, "m/s"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_rigid_fall_grows_exponentially() {
        let swing = Swing {
            lean: 1e-3,
            rate: 0.0,
            pull: 1.7,
            aside: 0.0,
        };
        let theory = 10.0_f64.acosh() / 1.7_f64.sqrt();
        assert!((swing.time_to(1e-2) / theory - 1.0).abs() < 1e-3);
    }
}
