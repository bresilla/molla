use super::apple_tree_model::{DEFAULT_LIMBS, SOURCE};
use super::apple_tree_sim::{DT, Tree};
use super::branch_draw;
use crate::harness::follow::Film;
use crate::harness::prelude::*;
use crate::render::draw::Camera;
use molla_compute::Engine;
use molla_geometry::convex_cut::FaceOrigin;
use molla_solvers::strands::{Fiber, StrandModel};
use std::collections::BTreeMap;

pub const SPEC: Spec = Spec {
    name: "apple_branch_break",
    about: "A growing pull bends an apple limb down and away from the trunk until its wood fails.",
    look_for: "the limb bending out under the rising load (amber arrow); from half a second before the snap, 4x slow motion: the joint fails (violet burst), the broken piece (amber) drops clear of the canopy while the camera draws back to show the whole tree and the piece on the floor.",
    view: View::Fixed(WHOLE),
    seconds: 8.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

/// View of the loaded limb, and the view of the whole tree and the fallen piece.
const CLOSE: Camera = camera([-0.17, 1.85, 0.0], 2.6, std::f64::consts::PI + 0.3, 0.12);
const WHOLE: Camera = camera([-0.85, 1.25, 0.0], 4.7, CLOSE.yaw, CLOSE.pitch);
/// Time the whole tree is shown at first (s).
const OPENING: f64 = 0.8;
/// Simulated time the checks need; the part after the video runs without a picture (s).
const CALM: f64 = 8.35;
/// Slow-motion factor, and how long before the snap it starts (s).
const SLOW: f64 = 4.0;
const LEAD: f64 = 0.5;
/// Simulated time the snap burst stays drawn (s).
const BURST: f64 = 0.3;

/// Cell the load pulls on.
const LOADED: u64 = 10;
/// Time the tree hangs under its own weight before the load starts (s).
const SETTLE: f64 = 0.5;
/// Growth rate of the load (N/s) and its ceiling (N).
const RATE: f64 = 3.0;
const CEILING: f64 = 8.0;
/// Depth below the loaded point that the load pulls toward (m).
const REACH: f64 = 1.0;
/// Gap under which the falling piece counts as touching something (m).
const TOUCH: f64 = 0.004;
/// Fewest free-fall frames the acceleration fit needs.
const FIT_FRAMES: usize = 5;
const G: f64 = 9.81;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Settling,
    Loading,
    Falling,
    Down,
}

struct BranchBreak {
    engine: Engine,
    tree: Tree,
    loaded: u64,
    rate: f64,
    phase: Phase,
    load: f64,
    settled: BTreeMap<u64, Vec3>,
    breaks_unloaded: usize,
    break_load: Option<f64>,
    break_time: Option<f64>,
    break_height: f64,
    /// Time, centre-of-mass height and vertical speed of the piece while it touches nothing.
    fall: Vec<(f64, f64, f64)>,
    piece_cells: usize,
    /// A cell of the falling piece, and the piece's share of all mass that broke off (%).
    piece_cell: Option<u64>,
    piece_share: f64,
    /// Mass that stayed on the tree at the snap (kg).
    kept_mass: f64,
    /// Time and fastest rooted cell speed of every frame after the snap.
    swing: Vec<(f64, f64)>,
    /// Simulated time slow motion starts (s), infinite when no snap was found.
    slow_from: f64,
    /// Centre of the fracture faces on the piece at the snap.
    snap_point: Option<Vec3>,
    /// Time of the video, and the tree in its last picture.
    video: f64,
    last_tree: Option<StrandModel>,
    film: Film,
    camera: Camera,
}

/// A rehearsal run finds the snap time, so slow motion can start before it;
/// the rehearsal only sets the time scale and the camera, never the physics.
fn build() -> Result<Box<dyn Scene>> {
    let snap = BranchBreak::new(LOADED, RATE)?.rehearse()?;
    let mut scene = BranchBreak::new(LOADED, RATE)?;
    scene.slow_from = snap - LEAD;
    scene.shoot(0.0);
    Ok(Box::new(scene))
}

impl BranchBreak {
    fn new(loaded: u64, rate: f64) -> Result<Self> {
        let engine = crate::harness::gpu::cached(Engine::new_gpu()?)?;
        let tree = Tree::new(&engine, SOURCE, DEFAULT_LIMBS)?;
        Ok(Self {
            engine,
            tree,
            loaded,
            rate,
            phase: Phase::Settling,
            load: 0.0,
            settled: BTreeMap::new(),
            breaks_unloaded: 0,
            break_load: None,
            break_time: None,
            break_height: f64::NAN,
            fall: Vec::new(),
            piece_cells: 0,
            piece_cell: None,
            piece_share: f64::NAN,
            kept_mass: f64::NAN,
            swing: Vec::new(),
            slow_from: f64::INFINITY,
            snap_point: None,
            video: 0.0,
            last_tree: None,
            film: Film::default(),
            camera: WHOLE,
        })
    }

    /// Slow motion runs from `slow_from` until the piece is down.
    fn slow(&self) -> bool {
        self.tree.time + 1e-9 >= self.slow_from && self.phase != Phase::Down
    }

    /// Load the limb until it snaps, without slow motion, and return the snap time (s),
    /// infinite when it holds past the ceiling.
    fn rehearse(mut self) -> Result<f64> {
        let limit = SETTLE + CEILING / self.rate + 1.0;
        while self.break_time.is_none() && self.tree.time < limit {
            self.step(1.0 / 30.0)?;
        }
        Ok(self.break_time.unwrap_or(f64::INFINITY))
    }

    /// Move the camera on by `dt` of video: from the whole tree to the loaded limb until it
    /// snaps, then back to the whole tree.
    fn shoot(&mut self, dt: f64) {
        let limb = self.tree.model.fiber(self.loaded);
        let (number, wanted) = match limb {
            _ if self.tree.time < OPENING => (0, WHOLE),
            Some(limb) if self.break_time.is_none() => {
                let target = limb.center() + Vec3::Y * 0.1;
                (1, Camera { target, ..CLOSE })
            }
            _ => (2, WHOLE),
        };
        self.camera = self.film.step(number, wanted, dt);
    }

    fn rooted(&self) -> Vec<u64> {
        rooted(&self.tree.model)
    }

    /// Every cell that is off the tree: the falling piece and any fracture chips.
    fn loose(&self) -> Vec<&Fiber> {
        let rooted = self.rooted();
        self.tree
            .model
            .fibers()
            .iter()
            .filter(|f| !rooted.contains(&f.id))
            .collect()
    }

    /// Cells of the falling piece: the loose component that holds the loaded point.
    fn piece(&self) -> Vec<&Fiber> {
        let model = &self.tree.model;
        let Some(id) = self.piece_cell else {
            return Vec::new();
        };
        model
            .components()
            .into_iter()
            .find(|c| c.contains(&id))
            .unwrap_or_default()
            .iter()
            .filter_map(|&id| model.fiber(id))
            .collect()
    }

    fn start_load(&mut self) {
        self.settled = self
            .rooted()
            .iter()
            .map(|&id| (id, self.tree.model.fiber(id).unwrap().center()))
            .collect();
        let model = &self.tree.model;
        let hit = model.fiber(self.loaded).unwrap().center();
        let root = model.fibers()[0].center();
        let joint = model
            .bonds()
            .iter()
            .find(|b| b.fibers[1] == self.loaded)
            .and_then(|b| {
                let parent = model.fiber(b.fibers[0])?;
                Some(parent.motion.pose.transform_point(b.anchors[0]))
            })
            .unwrap_or(root);
        let pull = bending(outward(root, hit), hit - joint);
        self.tree.start_grab(self.loaded, hit);
        self.tree.grab.as_mut().unwrap().target = hit + pull * REACH;
        self.phase = Phase::Loading;
    }

    fn snapped(&mut self) {
        self.break_load = Some(self.load);
        self.break_time = Some(self.tree.time);
        self.piece_cell = self.tree.grab.map(|g| g.fiber);
        self.tree.release_grab();
        self.load = 0.0;
        let loose: f64 = self.loose().iter().map(|f| f.mass.mass).sum();
        self.kept_mass = self.rooted_mass();
        let piece = self.piece();
        let mass: f64 = piece.iter().map(|f| f.mass.mass).sum();
        let (cells, height) = (piece.len(), centre(&piece).0.y);
        self.snap_point = fracture_centre(&piece);
        self.piece_cells = cells;
        self.break_height = height;
        self.piece_share = 100.0 * mass / loose;
        self.phase = Phase::Falling;
    }

    fn follow_fall(&mut self) {
        let piece = self.piece();
        let floor = lowest(&piece);
        let rooted = self.rooted();
        let tree: Vec<_> = rooted
            .iter()
            .map(|&id| self.tree.model.fiber(id).unwrap())
            .collect();
        let gap = gap(&piece, &tree);
        if floor <= TOUCH {
            self.phase = Phase::Down;
        } else if gap > TOUCH {
            let (c, v) = centre(&piece);
            self.fall.push((self.tree.time, c.y, v.y));
        } else if !self.fall.is_empty() {
            self.phase = Phase::Down;
        }
    }

    fn rooted_mass(&self) -> f64 {
        let model = &self.tree.model;
        self.rooted()
            .iter()
            .filter_map(|&id| model.fiber(id))
            .map(|f| f.mass.mass)
            .sum()
    }

    fn rooted_speed(&self) -> f64 {
        let model = &self.tree.model;
        self.rooted()
            .iter()
            .filter_map(|&id| model.fiber(id))
            .map(|f| f.motion.linear_velocity.length())
            .fold(0.0, f64::max)
    }

    /// Fastest rooted speed in the last second over that in the first second after the snap.
    fn swing_decay(&self) -> f64 {
        let (Some(&(start, _)), Some(&(end, _))) = (self.swing.first(), self.swing.last()) else {
            return f64::NAN;
        };
        if end - start < 3.0 {
            return f64::NAN;
        }
        let peak = |from: f64, to: f64| {
            self.swing
                .iter()
                .filter(|(t, _)| (from..=to).contains(t))
                .map(|&(_, v)| v)
                .fold(0.0, f64::max)
        };
        peak(end - 1.0, end) / peak(start, start + 1.0)
    }

    /// Raw and drag-corrected downward acceleration of the free fall (m/s^2).
    fn fall_acceleration(&self) -> (f64, f64) {
        fall_fit(&self.fall, self.tree.config.air_damping)
    }

    /// Moves the tree and the load on by `dt` and records the fall and the swing.
    fn advance(&mut self, dt: f64) -> Result<()> {
        if self.phase == Phase::Settling && self.tree.time + 1e-9 >= SETTLE {
            self.start_load();
        }
        let mut steps = (dt / DT).round().max(1.0) as usize;
        while self.phase == Phase::Loading && steps > 0 {
            self.load = (self.rate * (self.tree.time - SETTLE)).clamp(0.05, CEILING);
            self.tree.grab.as_mut().unwrap().max_force = Some(self.load);
            let breaks = self.tree.stress_breaks;
            self.tree.advance(&self.engine, 1)?;
            steps -= 1;
            if self.tree.stress_breaks > breaks {
                self.snapped();
            }
        }
        if steps > 0 {
            let breaks = self.tree.stress_breaks;
            self.tree.advance(&self.engine, steps)?;
            if self.phase == Phase::Settling {
                self.breaks_unloaded += self.tree.stress_breaks - breaks;
            }
        }
        if self.phase == Phase::Falling {
            self.follow_fall();
        }
        if self.break_time.is_some() {
            self.swing.push((self.tree.time, self.rooted_speed()));
        }
        Ok(())
    }
}

impl Scene for BranchBreak {
    fn slowdown(&self) -> f64 {
        if self.slow() { SLOW } else { 1.0 }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        let video = dt * self.slowdown();
        self.advance(dt)?;
        self.shoot(video);
        self.video += video;
        if self.video > SPEC.seconds - 1.5 * video && self.last_tree.is_none() {
            self.last_tree = Some(self.tree.model.clone());
            while self.tree.time < CALM {
                self.advance(1.0 / 30.0)?;
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let model = self.last_tree.as_ref().unwrap_or(&self.tree.model);
        let mut wood = branch_draw::wood(model, false);
        branch_draw::plain(&mut wood, palette::CORAL);
        canvas.triangles.extend(wood);
        canvas.camera = Some(self.camera);
        let since = self.break_time.map_or(f64::NAN, |t| self.tree.time - t);
        if let Some(point) = self.snap_point.filter(|_| since < BURST) {
            burst(canvas, point, 0.03 + 0.2 * since, palette::VIOLET);
        }
        for f in self.piece() {
            let (a, b, radius) = capsule(f);
            canvas.capsule(a, b, radius + 0.004, palette::AMBER);
        }
        if let Some(grab) = self.tree.grab {
            let point = self
                .tree
                .model
                .fiber(grab.fiber)
                .unwrap()
                .motion
                .pose
                .transform_point(grab.local_point);
            let pull = (grab.target - point).normalize_or_zero();
            canvas.ball(point, 0.022, palette::AMBER);
            arrow(canvas, point, pull, 0.08 + 0.05 * self.load, palette::AMBER);
        }
        canvas.text(match self.phase {
            Phase::Settling => "tree settling under its own weight".to_string(),
            Phase::Loading => format!("load       {:6.2} N", self.load),
            _ => format!(
                "snapped at {:6.2} N, t = {:.2} s",
                self.break_load.unwrap_or(f64::NAN),
                self.break_time.unwrap_or(f64::NAN)
            ),
        });
        canvas.text(format!(
            "pieces     {:6}     {}",
            self.tree.model.components().len(),
            if self.slow() {
                format!("slow motion x{SLOW}")
            } else {
                String::new()
            }
        ));
        let fitted = self.fall.len() >= FIT_FRAMES;
        let (raw, corrected) = fitted.then(|| self.fall_acceleration()).unzip();
        canvas.text(format!(
            "fall       {} m/s^2, {} no drag",
            reading(raw, 6, 2),
            reading(corrected, 5, 2)
        ));
    }

    fn sample(&self) -> Result<Sample> {
        let finite = self.tree.model.fibers().iter().all(|f| {
            f.motion.pose.position.is_finite()
                && f.motion.pose.rotation.is_finite()
                && f.motion.linear_velocity.is_finite()
                && f.motion.angular_velocity.is_finite()
        });
        Ok(Sample {
            finite,
            energy: None,
            clearance: Some(self.tree.clearance()),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let model = &self.tree.model;
        let (raw, corrected) = if self.fall.len() >= FIT_FRAMES {
            self.fall_acceleration()
        } else {
            (f64::NAN, f64::NAN)
        };
        let drop = match (self.fall.first(), self.fall.last()) {
            (Some(a), Some(b)) => a.1 - b.1,
            _ => f64::NAN,
        };
        let piece = self.piece();
        let rooted = self.rooted();
        let spring_back = rooted
            .iter()
            .filter_map(|id| Some(self.settled.get(id)?.distance(model.fiber(*id)?.center())))
            .fold(f64::NAN, f64::max);
        let fractures = model
            .fibers()
            .iter()
            .flat_map(|f| f.shape.faces())
            .filter(|face| matches!(face.origin, FaceOrigin::Fracture { .. }))
            .count();
        let load = self.break_load.unwrap_or(f64::NAN);
        vec![
            Check::at_most(
                "breaks before the load",
                self.breaks_unloaded as f64,
                0.0,
                "",
            ),
            Check::at_least("load at the snap", load, 0.2, "N"),
            Check::at_most("load at the snap", load, CEILING - 0.01, "N"),
            Check::at_least("fracture faces", fractures as f64, 1.0, ""),
            Check::at_least(
                "cells in the broken piece",
                self.piece_cells as f64,
                2.0,
                "",
            ),
            Check::at_least(
                "broken-off mass in the falling piece",
                self.piece_share,
                90.0,
                "%",
            ),
            Check::at_least("free-fall drop before contact", drop, 0.25, "m"),
            Check::at_least("free-fall acceleration", raw, 0.85 * G, "m/s^2"),
            Check::at_most("free-fall acceleration", raw, 1.01 * G, "m/s^2"),
            Check::at_least("gravity net of air drag", corrected, 0.97 * G, "m/s^2"),
            Check::at_most("gravity net of air drag", corrected, 1.03 * G, "m/s^2"),
            Check::at_most("piece height left above floor", lowest(&piece), 0.02, "m"),
            Check::at_most(
                "piece speed at the end",
                centre(&piece).1.length(),
                0.05,
                "m/s",
            ),
            Check::at_least(
                "tree mass still attached",
                100.0 * self.rooted_mass() / self.kept_mass,
                99.5,
                "%",
            ),
            Check::at_most(
                "rooted tree offset from its settled shape",
                spring_back,
                0.1,
                "m",
            ),
            Check::at_most(
                "swing speed, last second over first after the snap",
                self.swing_decay(),
                0.8,
                "",
            ),
        ]
    }
}

/// Unit part of `toward` across the limb `axis`, which bends the limb hardest that way.
fn bending(toward: Vec3, axis: Vec3) -> Vec3 {
    let a = axis.normalize_or_zero();
    (toward - a * toward.dot(a)).normalize_or(toward)
}

/// Horizontal unit direction from the trunk axis through `point`.
fn outward(root: Vec3, point: Vec3) -> Vec3 {
    let d = Vec3::new(point.x - root.x, 0.0, point.z - root.z);
    if d.length() > 1e-9 {
        d.normalize()
    } else {
        Vec3::X
    }
}

/// Cells of the component that holds the pinned root.
fn rooted(model: &StrandModel) -> Vec<u64> {
    let pinned = model
        .fibers()
        .iter()
        .find(|f| f.pin.is_some())
        .map(|f| f.id);
    model
        .components()
        .into_iter()
        .find(|c| pinned.is_some_and(|id| c.contains(&id)))
        .unwrap_or_default()
}

/// Mean world position of the fracture-face vertices of `cells`, `None` without any.
fn fracture_centre(cells: &[&Fiber]) -> Option<Vec3> {
    let points: Vec<Vec3> = cells
        .iter()
        .flat_map(|f| {
            let vertices = f.shape.vertices();
            f.shape
                .faces()
                .iter()
                .filter(|face| matches!(face.origin, FaceOrigin::Fracture { .. }))
                .flat_map(move |face| face.vertices.iter().map(move |&i| vertices[i as usize]))
                .map(|v| f.motion.pose.transform_point(v))
        })
        .collect();
    (!points.is_empty()).then(|| points.iter().sum::<Vec3>() / points.len() as f64)
}

/// Mass-weighted centre and velocity of `cells`.
fn centre(cells: &[&Fiber]) -> (Vec3, Vec3) {
    let mass: f64 = cells.iter().map(|f| f.mass.mass).sum();
    let sum = |value: &dyn Fn(&Fiber) -> Vec3| {
        cells.iter().map(|f| value(f) * f.mass.mass).sum::<Vec3>() / mass
    };
    (sum(&|f| f.center()), sum(&|f| f.motion.linear_velocity))
}

/// Lowest vertex height of `cells` (m).
fn lowest(cells: &[&Fiber]) -> f64 {
    cells
        .iter()
        .flat_map(|f| {
            f.shape
                .vertices()
                .iter()
                .map(|&v| f.motion.pose.transform_point(v).y)
        })
        .fold(f64::INFINITY, f64::min)
}

/// Axis segment and radius of the capsule that bounds a cell.
fn capsule(f: &Fiber) -> (Vec3, Vec3, f64) {
    let vertices = f.shape.vertices();
    let z = vertices.iter().map(|v| v.z);
    let (low, high) = (
        z.clone().fold(f64::INFINITY, f64::min),
        z.fold(f64::NEG_INFINITY, f64::max),
    );
    let radius = vertices.iter().map(|v| v.x.hypot(v.y)).fold(0.0, f64::max);
    let pose = f.motion.pose;
    (
        pose.transform_point(Vec3::Z * low),
        pose.transform_point(Vec3::Z * high),
        radius,
    )
}

/// Smallest gap between the bounding capsules of `a` and `b` (m).
fn gap(a: &[&Fiber], b: &[&Fiber]) -> f64 {
    let b: Vec<_> = b.iter().map(|f| capsule(f)).collect();
    a.iter()
        .map(|f| capsule(f))
        .flat_map(|(p, q, r)| {
            b.iter()
                .map(move |&(s, t, u)| segment_distance(p, q, s, t) - r - u)
        })
        .fold(f64::INFINITY, f64::min)
}

/// Distance between segments `p q` and `s t`.
fn segment_distance(p: Vec3, q: Vec3, s: Vec3, t: Vec3) -> f64 {
    let (d1, d2, r) = (q - p, t - s, p - s);
    let (a, e, f) = (d1.length_squared(), d2.length_squared(), d2.dot(r));
    let (u, v) = if a <= 1e-12 && e <= 1e-12 {
        (0.0, 0.0)
    } else if a <= 1e-12 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-12 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut u = if denom > 1e-12 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut v = (b * u + f) / e;
            if v < 0.0 {
                v = 0.0;
                u = (-c / a).clamp(0.0, 1.0);
            } else if v > 1.0 {
                v = 1.0;
                u = ((b - c) / a).clamp(0.0, 1.0);
            }
            (u, v)
        }
    };
    (p + d1 * u).distance(s + d2 * v)
}

/// Least-squares slope of `y` over `x`.
fn slope(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let (mx, my) = points
        .iter()
        .fold((0.0, 0.0), |(x, y), p| (x + p.0 / n, y + p.1 / n));
    let (sxy, sxx) = points.iter().fold((0.0, 0.0), |(sxy, sxx), p| {
        (sxy + (p.0 - mx) * (p.1 - my), sxx + (p.0 - mx).powi(2))
    });
    sxy / sxx
}

/// Downward acceleration of `(time, height, vertical speed)` samples: raw, and with the
/// linear air drag `drag` (1/s) added back, which leaves the gravity the piece felt.
fn fall_fit(fall: &[(f64, f64, f64)], drag: f64) -> (f64, f64) {
    let Some(&(_, y0, _)) = fall.first() else {
        return (f64::NAN, f64::NAN);
    };
    let raw: Vec<_> = fall.iter().map(|&(t, _, v)| (t, v)).collect();
    let corrected: Vec<_> = fall
        .iter()
        .map(|&(t, y, v)| (t, v + drag * (y - y0)))
        .collect();
    (-slope(&raw), -slope(&corrected))
}

/// Fourteen spikes of `length` out of `centre`, marking the snap.
fn burst(canvas: &mut Canvas, centre: Vec3, length: f64, color: Color32) {
    let axes = [Vec3::X, Vec3::Y, Vec3::Z];
    let diagonals = [-1.0, 1.0]
        .into_iter()
        .flat_map(|y| [-1.0, 1.0].map(|z| Vec3::new(1.0, y, z).normalize()));
    for d in axes.into_iter().chain(diagonals) {
        canvas.cylinder(centre - d * length, centre + d * length, 0.005, color);
    }
}

/// Arrow of `length` from `tail` along the unit `direction`, the head at the far end.
fn arrow(canvas: &mut Canvas, tail: Vec3, direction: Vec3, length: f64, color: Color32) {
    let head = 0.07_f64.min(0.5 * length);
    let tip = tail + direction * length;
    let base = tip - direction * head;
    canvas.cylinder(tail, base, 0.011, color);
    let side = direction.any_orthonormal_vector();
    let up = direction.cross(side);
    let mut points: Vec<_> = (0..16)
        .map(|i| {
            let a = std::f64::consts::TAU * f64::from(i) / 16.0;
            base + (side * a.cos() + up * a.sin()) * 0.03
        })
        .collect();
    points.push(tip);
    points.push(base);
    let apex = points.len() - 2;
    let triangles: Vec<_> = (0..16)
        .flat_map(|i| [[i, (i + 1) % 16, apex], [(i + 1) % 16, i, apex + 1]])
        .collect();
    canvas.surface(&points, &triangles, color);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_pulls_away_from_the_trunk_and_across_the_limb() {
        let out = outward(Vec3::new(1.0, 0.0, 1.0), Vec3::new(1.0, 2.0, 3.0));
        assert!((out - Vec3::Z).length() < 1e-12);
        assert!((outward(Vec3::ZERO, Vec3::Y) - Vec3::X).length() < 1e-12);
        assert!((bending(Vec3::X, Vec3::Y) - Vec3::X).length() < 1e-12);
        let axis = Vec3::new(1.0, 1.0, 0.0);
        let pull = bending(Vec3::X, axis);
        assert!((pull.length() - 1.0).abs() < 1e-12);
        assert!(pull.dot(axis).abs() < 1e-12);
        assert!(pull.dot(Vec3::X) > 0.0 && pull.y < 0.0);
        assert!((bending(Vec3::X, Vec3::X) - Vec3::X).length() < 1e-12);
    }

    #[test]
    fn segment_distance_covers_crossing_parallel_and_end_cases() {
        let d = |p: [f64; 3], q: [f64; 3], s: [f64; 3], t: [f64; 3]| {
            segment_distance(p.into(), q.into(), s.into(), t.into())
        };
        assert!(
            (d([-1., 0., 0.], [1., 0., 0.], [0., -1., 0.5], [0., 1., 0.5]) - 0.5).abs() < 1e-12
        );
        assert!((d([0., 0., 0.], [1., 0., 0.], [0., 0.3, 0.], [1., 0.3, 0.]) - 0.3).abs() < 1e-12);
        assert!((d([0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [3., 0., 0.]) - 1.0).abs() < 1e-12);
        assert!((d([0., 0., 0.], [0., 0., 0.], [0., 2., 0.], [0., 2., 0.]) - 2.0).abs() < 1e-12);
        assert!((d([0., 0., 0.], [1., 0., 0.], [3., 1., 0.], [3., -1., 0.]) - 2.0).abs() < 1e-12);
    }

    /// Samples of a body dropped from rest under gravity and linear drag, stepped like the
    /// strand solver at 240 Hz and sampled at 30 Hz.
    fn dropped(drag: f64, frames: usize) -> Vec<(f64, f64, f64)> {
        let (dt, mut y, mut v) = (DT, 2.0, 0.0);
        let mut samples = Vec::new();
        for frame in 0..frames {
            for _ in 0..8 {
                v = (v - G * dt) * (-drag * dt).exp();
                y += v * dt;
            }
            samples.push((dt * 8.0 * (frame + 1) as f64, y, v));
        }
        samples
    }

    #[test]
    fn fall_fit_recovers_gravity_with_and_without_drag() {
        let (raw, corrected) = fall_fit(&dropped(0.0, 12), 0.0);
        assert!((raw - G).abs() < 1e-9 && (corrected - G).abs() < 1e-9);
        let (raw, corrected) = fall_fit(&dropped(0.25, 12), 0.25);
        assert!(raw < 0.97 * G && raw > 0.9 * G, "raw {raw}");
        assert!((corrected - G).abs() < 0.01 * G, "corrected {corrected}");
        assert!(fall_fit(&[], 0.25).0.is_nan());
    }

    #[test]
    fn rooted_component_is_the_pinned_one() {
        let tree = super::super::apple_tree_model::build(SOURCE, DEFAULT_LIMBS).unwrap();
        let all = rooted(&tree.model);
        assert_eq!(all.len(), tree.model.fibers().len());
        let cells: Vec<_> = tree.model.fibers().iter().collect();
        assert!(
            fracture_centre(&cells).is_none(),
            "an intact tree has no fracture faces"
        );
        let mut bonds = tree.model.bonds().to_vec();
        let bond = bonds.iter_mut().find(|b| b.fibers == [9, 10]);
        bond.expect("the upper leader holds cell 10 through cell 9")
            .damage = 1.0;
        let model = StrandModel::new(tree.model.fibers().to_vec(), bonds).unwrap();
        let kept = rooted(&model);
        assert!(kept.contains(&0) && !kept.contains(&LOADED));
        assert!(kept.len() < all.len());
    }
}
