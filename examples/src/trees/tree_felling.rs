use super::big_tree_model::{BEECH, FellingCut, TreeShape};
use super::big_tree_sim::{G, TreeSim};
use crate::harness::follow::Film;
use crate::harness::prelude::*;
use molla_solvers::strands::{ExplicitConfig, Relaxation};
use std::cell::RefCell;

pub const SPEC: Spec = Spec {
    name: "tree_felling",
    about: "Notched and sawn, a big tree tips over its hinge and breaks up as it hits the ground.",
    look_for: "the saw working in from the back until only a narrow hinge of fibres is left in front of it; the tree tipping over the hinge into the notch, the hinge tearing when the notch closes, and the branches breaking under the falling stem. The yellow slivers at the torn ends are drawn on; where the fibres tear and how the pieces move is computed.",
    view: View::Fixed(camera([0.0, 0.9, 0.0], 3.6, -0.5, 0.10)),
    seconds: 14.0,
    limits: Limits {
        budget: 2400.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const SHAPE: TreeShape = TreeShape {
    strands: 420,
    pitch: 0.024,
    cell: 0.18,
    bole: 3.4,
    crown: 13.0,
    flare: [0.40, 0.45],
    side: [0.26, 0.42],
    spread: 1.0,
    leaves_per_cell: 5,
    seed: 23,
    lean: 0.05,
    cut: Some(FellingCut {
        height: 0.62,
        step: 0.05,
        hinge: [0.173, 0.123],
        opening: 0.9,
    }),
};
/// The saw enters and leaves the stem (s).
const SAW: [f64; 2] = [1.2, 3.4];
/// Light wind from behind the tree (m/s).
const WIND: f64 = 5.0;
/// Fall angle over which the speed is compared with the energy of the fall (rad).
const WATCH: f64 = 1.0;

struct Felling {
    sim: TreeSim,
    /// Bonds in the plane of the saw with their distance along its way, the first to go last.
    kerf: Vec<(f64, usize)>,
    back: f64,
    start_height: f64,
    /// Energy of motion over the height energy given up when the tree passed `WATCH`.
    share: Option<f64>,
    parts: usize,
    lowest: f64,
    film: RefCell<(Film, f64)>,
    clock: f64,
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
    sim.show_pull = true;
    sim.settle(2.4)?;
    let cut = SHAPE.cut.unwrap();
    let plane = cut.height + cut.step;
    let cells = sim.tree.model.fibers();
    let ends = |id: u64| {
        let (cell, half) = (
            &cells[id as usize],
            cells[id as usize].shape.vertices()[6].z,
        );
        [-half, half].map(|z| cell.rest.transform_point(Vec3::Z * z))
    };
    let mut kerf = Vec::new();
    for (i, bond) in sim.tree.model.bonds()[..sim.tree.end_bonds]
        .iter()
        .enumerate()
    {
        let joint = ends(bond.fibers[0])[1];
        if (joint.y - plane).abs() < 0.004 && joint.x < cut.hinge[1] + 0.02 {
            kerf.push((joint.x, i));
        }
    }
    kerf.sort_by(|a, b| b.0.total_cmp(&a.0));
    let back = kerf.last().map_or(0.0, |k| k.0) - 0.03;
    let start_height = sim.centre().y;
    Ok(Box::new(Felling {
        sim,
        kerf,
        back,
        start_height,
        share: None,
        parts: 0,
        lowest: 0.0,
        film: RefCell::default(),
        clock: 0.0,
    }))
}

impl Felling {
    /// Edge of the saw along x (m).
    fn edge(&self) -> f64 {
        let u = ((self.sim.time - SAW[0]) / (SAW[1] - SAW[0])).clamp(0.0, 1.0);
        let front = SHAPE.cut.unwrap().hinge[1];
        self.back + (front - self.back) * u
    }

    /// Angle of the stem from upright (rad).
    fn tilt(&self) -> f64 {
        let motions = &self.sim.state.motions;
        let cells = self.sim.tree.model.fibers();
        let mean = |low: f64, high: f64| {
            let inside = |i: &usize| (low..high).contains(&cells[*i].rest.position.y);
            let ids: Vec<usize> = (0..cells.len()).filter(inside).collect();
            ids.iter().map(|&i| motions[i].pose.position).sum::<Vec3>() / ids.len() as f64
        };
        let axis = mean(2.6, 3.0) - mean(1.1, 1.5);
        axis.normalize().dot(Vec3::Y).clamp(-1.0, 1.0).acos()
    }
}

impl Scene for Felling {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.clock += dt;
        let edge = self.edge();
        let mut sawn = Vec::new();
        while self.kerf.last().is_some_and(|k| k.0 <= edge) && self.sim.time >= SAW[0] {
            sawn.extend(self.kerf.pop().map(|k| k.1));
        }
        self.sim.sever(&sawn)?;
        self.sim
            .step(dt, &|_, _| Vec3::X * WIND, &|_, _| Vec3::ZERO)?;
        if self.share.is_none() && self.tilt() > WATCH {
            let given = self.sim.mass() * G * (self.start_height - self.sim.centre().y);
            self.share = Some(self.sim.motion_energy() / given);
        }
        self.parts = self
            .sim
            .pieces()
            .iter()
            .filter(|p| !p.rooted && p.mass > 1.0)
            .count();
        self.lowest = self.lowest.min(self.sim.lowest());
        if std::env::var_os("TREE_LOG").is_some() {
            let [fast, mean] = self.sim.speeds();
            eprintln!(
                "t {:.3} edge {edge:.3} left {} tilt {:.3} torn {} parts {} fast {fast:.2} mean {mean:.4} low {:.4} full {} share {:?}",
                self.sim.time,
                self.kerf.len(),
                self.tilt(),
                self.sim.torn_fibres(),
                self.parts,
                self.lowest,
                self.sim.state.fullest,
                self.share
            );
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.sim.draw(canvas);
        let time = self.sim.time;
        let cut = SHAPE.cut.unwrap();
        // Guide bar of the saw, drawn while it works.
        if time > SAW[0] - 0.8 && time < SAW[1] + 0.6 {
            let away = (SAW[0] - time).max(time - SAW[1]).max(0.0);
            let middle = self.edge() - 0.05 - 0.9 * away;
            let pose = Transform::from_translation(Vec3::new(middle, cut.height + cut.step, 0.1));
            canvas.cuboid(pose, Vec3::new(0.05, 0.004, 0.42), palette::STEEL);
        }
        let (number, wanted) = if self.tilt() < 0.16 {
            (0, camera([0.0, 0.9, 0.0], 3.6, -0.5, 0.10))
        } else {
            (1, camera([6.5, 5.0, 0.0], 29.0, -0.35, 0.10))
        };
        let mut film = self.film.borrow_mut();
        let dt = self.clock - film.1;
        film.1 = self.clock;
        canvas.camera = Some(film.0.step(number, wanted, dt));
        canvas.reserve(["lean of the stem   00 deg", "pieces broken off     000"]);
        canvas.text(format!(
            "lean of the stem  {:3.0} deg",
            self.tilt().to_degrees()
        ));
        canvas.text(format!(
            "pieces broken off  {:6}",
            self.parts.saturating_sub(1)
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sim.speeds()[0].is_finite(),
            energy: None,
            clearance: Some(self.sim.lowest()),
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::within(
                "energy of motion over height energy at 57 deg, less 0.9",
                self.share.unwrap_or(f64::NAN) - 0.9,
                0.12,
                "",
            ),
            Check::at_least(
                "lean of the stem at the end",
                self.tilt().to_degrees(),
                75.0,
                "deg",
            ),
            Check::at_most("mean speed at the end", self.sim.speeds()[1], 0.05, "m/s"),
        ]
    }
}
