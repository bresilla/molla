use super::big_tree_model::{BEECH, TreeShape};
use super::big_tree_saves::{Next, Saved, Saves};
use super::big_tree_sim::{G, TreeSim};
use crate::harness::follow::Film;
use crate::harness::prelude::*;
use molla_solvers::strands::{ExplicitConfig, Relaxation};
use std::cell::RefCell;
use std::f64::consts::PI;
use std::path::Path;

pub const SPEC: Spec = Spec {
    name: "trunk_snap",
    about: "A stretched rope bends a thick trunk until its fibres let go one by one and it splinters.",
    look_for: "the trunk bending towards the rope; the first fibres letting go on the stretched side, then long slivers splitting off along the grain as the break runs through; the crown goes over and leaves a stump of yellow splinters. The pointed yellow ends are drawn on. The loose splinters are pieces of strand with their own mass; where the fibres tear and how all pieces move is computed.",
    view: View::Fixed(WHOLE),
    seconds: 14.0,
    limits: Limits {
        budget: 3000.0,
        build_budget: 1800.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

pub const SHAPE: TreeShape = TreeShape {
    strands: 620,
    pitch: 0.018,
    cell: 0.077,
    bole: 4.6,
    crown: 8.5,
    flare: [0.45, 0.5],
    taper: 0.0,
    side: [0.28, 0.46],
    spread: 0.9,
    collar: 0.5,
    turn: [4.0, 8.0, 3.0],
    shoots: 9.0,
    burden: 0.0,
    seed: 5,
    lean: 0.0,
    cut: None,
};
/// Height of the rope on the stem, and of the winch far away at the ground (m).
const CABLE: f64 = 4.3;
const WINCH: Vec3 = Vec3::new(30.0, 0.03, 0.0);
/// Stiffness and damping of the rope (N/m, N s/m), and the speed of the winch (m/s).
const CABLE_STIFFNESS: f64 = 1.5e5;
const CABLE_DAMPING: f64 = 4.0e3;
const WINCH_SPEED: f64 = 0.52;
/// Torn fibres that count as the start of the failure, and slow motion from then on.
const FIRST: usize = 3;
const SLOW: f64 = 10.0;
/// Torn strands that start the slow motion, and those that stop the winch.
const RUNNING: usize = 20;
const THROUGH: usize = 450;
/// Least mass of the broken-off upper trunk (kg).
const UPPER: f64 = 300.0;

/// Time with the whole tree in view (s), and the view.
const START: f64 = 1.0;
const WHOLE: crate::render::draw::Camera = camera([-4.4, 6.5, -5.5], 40.0, -0.9, 0.16);

struct Snap {
    sim: TreeSim,
    /// Cells under the loop of the rope, and the middle of the loop.
    loop_cells: Vec<usize>,
    hold: Vec3,
    hold_speed: Vec3,
    /// Length of the rope paid out (m) and its pull (N).
    length: f64,
    pull: f64,
    peak: f64,
    /// When the break began to run through the stem (s).
    began: Option<f64>,
    /// Bending stress in the outer fibres where they first tore (Pa) and its height (m).
    failure: Option<[f64; 2]>,
    winds: bool,
    top_speed: f64,
    /// Deepest that the upper trunk pressed into the stump once broken off (m).
    overlap: f64,
    /// Fastest fall of the upper trunk so far (m/s), and when it had landed (s).
    fall: f64,
    landed: Option<f64>,
    lowest: f64,
    film: RefCell<(Film, f64)>,
    clock: f64,
    saves: Saves,
}

pub(super) fn config() -> ExplicitConfig {
    ExplicitConfig {
        gravity: Vec3::new(0.0, -G, 0.0),
        relaxation: Relaxation {
            ratio: 0.12,
            time: 0.05,
        },
        ..Default::default()
    }
}

fn build() -> Result<Box<dyn Scene>> {
    let saves = Saves::from_env()?;
    let mut sim = TreeSim::new(SHAPE.grow(BEECH)?, config())?;
    sim.show_pull = true;
    let shown = std::env::var_os("TREE_MARK_STATE");
    if !saves.resuming() && shown.is_none() {
        sim.settle(1.6, 0.2, &|_, _| Vec3::ZERO)?;
        sim.whole(0)?;
    }
    let near =
        |i: &usize| (sim.tree.model.fibers()[*i].rest.position.y - CABLE).abs() < 0.5 * SHAPE.cell;
    let loop_cells: Vec<usize> = (0..sim.tree.model.fibers().len()).filter(near).collect();
    let mut scene = Snap {
        hold: Vec3::Y * CABLE,
        hold_speed: Vec3::ZERO,
        length: 0.0,
        loop_cells,
        sim,
        pull: 0.0,
        peak: 0.0,
        began: None,
        failure: None,
        winds: true,
        top_speed: 0.0,
        overlap: 0.0,
        fall: 0.0,
        landed: None,
        lowest: 0.0,
        film: RefCell::default(),
        clock: 0.0,
        saves,
    };
    scene.follow_loop();
    scene.length = scene.hold.distance(WINCH);
    if let Next::Restore(saved) = scene.saves.next(0.0) {
        scene.restore(saved)?;
    }
    if let Some(path) = shown {
        scene.sim.restore(&mut Saved::load(Path::new(&path))?)?;
        scene.follow_loop();
        scene.length = scene.hold.distance(WINCH);
    }
    if let Some(path) = scene.saves.due(-1.0, 0.0) {
        scene.save(&path)?;
    }
    Ok(Box::new(scene))
}

impl Snap {
    /// Cells of the pairs `a-b,c-d` in bold colours, seen from TREE_VIEW = x,y,z,distance,yaw,pitch.
    fn draw_marks(&self, marks: &str, canvas: &mut Canvas) {
        let cells = self.sim.tree.model.fibers();
        for (k, id) in marks.split([',', '-']).enumerate() {
            let i: usize = id.parse().unwrap();
            let v = cells[i].shape.vertices()[6];
            let pose = self.sim.state.motions[i].pose;
            let color = [eframe::egui::Color32::from_rgb(30, 40, 210), palette::SKY][k % 2];
            let end = pose.rotation * Vec3::Z * v.z;
            canvas.rod(
                pose.position - end,
                pose.position + end,
                1.15 * v.truncate().length(),
                12,
                color,
            );
        }
        let view: Vec<f64> = std::env::var("TREE_VIEW")
            .unwrap()
            .split(',')
            .map(|x| x.parse().unwrap())
            .collect();
        canvas.camera = Some(camera(
            [view[0], view[1], view[2]],
            view[3],
            view[4],
            view[5],
        ));
    }

    fn save(&mut self, path: &Path) -> Result<()> {
        let mut saved = self.sim.save()?;
        let [stress, height] = self.failure.unwrap_or([f64::NAN; 2]);
        for x in [
            self.length,
            self.pull,
            self.peak,
            self.top_speed,
            self.overlap,
            self.fall,
            self.lowest,
            if self.winds { 1.0 } else { 0.0 },
            stress,
            height,
        ] {
            saved.put(x);
        }
        saved.put_maybe(self.began);
        saved.put_maybe(self.landed);
        saved.put_film(&self.film.borrow(), self.clock);
        saved.store(path)
    }

    fn restore(&mut self, mut saved: Saved) -> Result<()> {
        self.sim.restore(&mut saved)?;
        self.length = saved.take();
        self.pull = saved.take();
        self.peak = saved.take();
        self.top_speed = saved.take();
        self.overlap = saved.take();
        self.fall = saved.take();
        self.lowest = saved.take();
        self.winds = saved.take() > 0.5;
        let (stress, height) = (saved.take_maybe(), saved.take());
        self.failure = stress.map(|stress| [stress, height]);
        self.began = saved.take_maybe();
        self.landed = saved.take_maybe();
        self.follow_loop();
        self.clock = saved.take_film(self.film.get_mut(), self.clock);
        Ok(())
    }

    fn follow_loop(&mut self) {
        let n = self.loop_cells.len() as f64;
        let motions = &self.sim.state.motions;
        let mean =
            |f: &dyn Fn(usize) -> Vec3| self.loop_cells.iter().map(|&i| f(i)).sum::<Vec3>() / n;
        self.hold = mean(&|i| motions[i].pose.position);
        self.hold_speed = mean(&|i| motions[i].linear_velocity);
    }

    /// Outer-fibre stress of the full round section at `height` under the rope and the crown.
    fn bending_stress(&self, height: f64) -> f64 {
        let along = (WINCH - self.hold).normalize();
        let mut centre = Vec3::ZERO;
        let mut count = 0.0;
        let mut moment = Vec3::ZERO;
        let cells = self.sim.tree.model.fibers();
        for (cell, motion) in cells.iter().zip(&self.sim.state.motions) {
            if (cell.rest.position.y - height).abs() < 0.5 * SHAPE.cell {
                centre += motion.pose.position;
                count += 1.0;
            }
        }
        centre /= count;
        for (cell, motion) in cells.iter().zip(&self.sim.state.motions) {
            if cell.rest.position.y > height {
                moment += (motion.pose.position - centre).cross(-Vec3::Y * (G * cell.mass.mass));
            }
        }
        moment += (self.hold - centre).cross(along * self.pull);
        let radius = SHAPE.stem_radius(height);
        4.0 * moment.with_y(0.0).length() / (PI * radius.powi(3))
    }
}

impl Scene for Snap {
    fn slowdown(&self) -> f64 {
        match self.began {
            Some(t) if self.sim.time < t + 0.55 => SLOW,
            _ => 1.0,
        }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        if std::env::var_os("TREE_MARK_STATE").is_some() {
            self.clock += dt;
            return Ok(());
        }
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
        let rounds = (dt / 5.0e-3).ceil() as usize;
        let h = dt / rounds as f64;
        for _ in 0..rounds {
            self.follow_loop();
            if self.winds {
                self.length -= WINCH_SPEED * h;
            }
            let line = WINCH - self.hold;
            let along = line.normalize();
            let stretch = line.length() - self.length;
            let rate = -self.hold_speed.dot(along) + if self.winds { WINCH_SPEED } else { 0.0 };
            self.pull = if stretch > 0.0 {
                (CABLE_STIFFNESS * stretch + CABLE_DAMPING * rate).max(0.0)
            } else {
                0.0
            };
            self.peak = self.peak.max(self.pull);
            let mut pushes = vec![Vec3::ZERO; self.sim.tree.model.fibers().len()];
            for &i in &self.loop_cells {
                pushes[i] = along * (self.pull / self.loop_cells.len() as f64);
            }
            self.sim.step(h, &|_, _| Vec3::ZERO, &|i, _| pushes[i])?;
            let torn = self.sim.torn_strands();
            self.winds &= torn < THROUGH;
            if self.began.is_none() && torn >= RUNNING {
                self.began = Some(self.sim.time);
            }
            if self.failure.is_none() && torn >= FIRST {
                let height = self.sim.mean_break_height();
                self.failure = Some([self.bending_stress(height), height]);
            }
        }
        self.top_speed = self.top_speed.max(self.sim.state.fastest);
        self.lowest = self.lowest.min(self.sim.lowest());
        let pieces = self.sim.pieces();
        let stump = pieces.iter().find(|p| p.rooted);
        let upper = pieces.iter().find(|p| !p.rooted).filter(|p| p.mass > UPPER);
        if let (Some(stump), Some(upper)) = (stump, upper) {
            self.overlap = self
                .overlap
                .max(self.sim.overlap(&upper.cells, &stump.cells));
            let down = -upper.velocity.y;
            self.fall = self.fall.max(down);
            if self.landed.is_none() && self.fall > 1.0 && down < 0.2 {
                self.landed = Some(self.sim.time);
            }
        }
        if let Some(path) = self.saves.due(start, self.sim.time) {
            self.save(&path)?;
        }
        if std::env::var_os("TREE_LOG").is_some() {
            let [fast, mean] = self.sim.speeds();
            eprintln!(
                "whole up to the rope {}, bending stress {:.1?} MPa",
                self.sim.whole_up_to(CABLE),
                [0.6, 1.2, 2.0].map(|h| self.bending_stress(h) / 1e6)
            );
            eprintln!(
                "t {:.4} pull {:.1} kN torn {} fast {fast:.2} mean {mean:.4} low {:.4} overlap {:.4} landed {:?} full {} hold {:.3?} failure {:?}",
                self.sim.time,
                self.pull / 1e3,
                self.sim.torn_fibres(),
                self.lowest,
                self.overlap,
                self.landed,
                self.sim.state.fullest,
                self.hold.to_array(),
                self.failure
            );
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.sim.draw(canvas);
        self.draw_cable(canvas);
        let slow = self.slowdown();
        let (number, wanted) = match self.began {
            // Far enough back for the crown to come down in the picture.
            Some(t) if self.sim.time > t + 0.5 => (2, camera([4.6, 3.0, 0.0], 20.0, -0.9, 0.08)),
            _ if self.failure.is_some() => (1, camera([0.05, 1.05, 0.0], 2.7, -1.0, 0.0)),
            _ if self.sim.time > START => (4, camera([0.2, 2.3, 0.0], 6.8, -0.75, 0.05)),
            // First the whole tree with the rope and its anchor.
            _ => (0, WHOLE),
        };
        let mut film = self.film.borrow_mut();
        let dt = self.clock - film.1;
        film.1 = self.clock;
        canvas.camera = Some(film.0.step(number, wanted, dt));
        if let Ok(marks) = std::env::var("TREE_MARKS") {
            self.draw_marks(&marks, canvas);
        }
        canvas.reserve([
            "pull of the rope          000 kN",
            "torn fibres               000 of 620",
            "whole from ground to rope 000 of 620",
            "violet: pulled hardest   slow motion x10",
        ]);
        canvas.text(format!(
            "pull of the rope        {:5.0} kN",
            self.pull / 1e3
        ));
        canvas.text(format!(
            "torn fibres               {:3} of {:3}",
            self.sim.torn_strands(),
            SHAPE.strands
        ));
        canvas.text(format!(
            "whole from ground to rope {:3} of {:3}",
            self.sim.whole_up_to(CABLE),
            SHAPE.strands
        ));
        let slow = if slow > 1.0 {
            format!("   slow motion x{slow:.0}")
        } else {
            "   real time".to_string()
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
        let [stress, _] = self.failure.unwrap_or([f64::NAN; 2]);
        let torn = self.sim.torn_strands() as f64 / SHAPE.strands as f64;
        vec![
            Check::within(
                "bending stress at the first tear, less 59 MPa",
                stress / 1e6 - 59.0,
                15.0,
                "MPa",
            ),
            Check::at_least("strands torn", 100.0 * torn, 90.0, "%"),
            Check::at_most("fastest cell during the break", self.top_speed, 60.0, "m/s"),
            Check::at_most(
                "overlap of trunk and stump",
                1e3 * self.overlap,
                1e3 * 0.25 * SHAPE.pitch,
                "mm",
            ),
            Check::at_most(
                "most neighbours looked at for one cell",
                f64::from(self.sim.state.fullest),
                48.0,
                "",
            ),
            Check::at_most("mean speed at the end", self.sim.speeds()[1], 0.05, "m/s"),
            Check::at_most("fastest cell at the end", self.sim.speeds()[0], 0.1, "m/s"),
        ]
    }
}

impl Snap {
    /// Rope from the loop on the stem to the winch; it sags to the ground once slack.
    fn draw_cable(&self, canvas: &mut Canvas) {
        let colour = palette::GRAPHITE;
        let span = self.hold.distance(WINCH);
        let sag = (0.375 * span * (self.length - span).max(0.0)).sqrt();
        let points: Vec<Vec3> = (0..=40)
            .map(|k| {
                let u = f64::from(k) / 40.0;
                let p = self.hold.lerp(WINCH, u) - Vec3::Y * (4.0 * sag * u * (1.0 - u));
                p.with_y(p.y.max(0.014))
            })
            .collect();
        let motions = &self.sim.state.motions;
        let (mut up, mut side) = (Vec3::ZERO, Vec3::ZERO);
        for &i in &self.loop_cells {
            up += motions[i].pose.rotation * Vec3::Z;
            let rest = self.sim.tree.model.fibers()[i].rest.position;
            side += (motions[i].pose.position - self.hold) * rest.x;
        }
        let up = up.normalize_or(Vec3::Y);
        let side = (side - up * side.dot(up)).normalize_or(up.any_orthonormal_vector());
        let across = up.cross(side);
        let radius = SHAPE.stem_radius(CABLE) + 0.02;
        for lift in [-0.03, 0.0, 0.03] {
            let ring: Vec<Vec3> = (0..=24)
                .map(|k| {
                    let (s, c) = (f64::from(k) * PI / 12.0).sin_cos();
                    self.hold + up * lift + (side * c + across * s) * radius
                })
                .collect();
            canvas.polyline(&ring, 0.014, colour);
        }
        canvas.polyline(&points, 0.014, colour);
        // Concrete block of 26 t on the floor, a steel plate where the rope comes in.
        let half = Vec3::new(1.7, 0.65, 1.25);
        let block = Transform::from_translation(WINCH + Vec3::new(half.x, half.y - WINCH.y, 0.0));
        canvas.cuboid(block, half, palette::STEEL);
        let plate = Transform::from_translation(WINCH.with_y(0.3));
        canvas.cuboid(plate, Vec3::new(0.08, 0.3, 0.6), colour);
    }
}
