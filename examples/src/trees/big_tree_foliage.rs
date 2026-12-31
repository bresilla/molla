//! Shoots and leaves of a big tree. Every shoot bends and every leaf flutters on its own spring.
use super::big_tree_draw::OUTSIDE;
use super::big_tree_model::{BigTree, Shoot};
use super::big_tree_saves::Saved;
use super::leafy_model::{Leaf, hold_leaf, leaves_on};
use crate::harness::Result;
use crate::harness::look::{Canvas, palette};
use crate::render::draw::Triangle;
use crate::render::studio::{LeafInstance, leaves as flag};
use eframe::egui::Color32;
use molla_geometry::convex_cut::RigidCellMotion;
use molla_math::{Quat, Transform, Vec3};
use molla_solvers::attachments::{
    Anchor, Attachment, BladeFrame, Config, Particle, step_cpu, step_cpu_hinged,
};
use std::collections::HashSet;
use std::f64::consts::TAU;
use std::path::Path;

const AIR: f64 = 1.2;
/// Mean blade length of the leaves and distance of the solved ones along a shoot (m).
const LEAF: f64 = 0.10;
const SPACING: f64 = 0.06;
/// Leaves drawn for each solved one. They sit on the shoot side by side and move alike.
const BUNCH: usize = 3;
/// Damping of a leafy shoot as a share of the critical one.
const DAMPING: f64 = 0.12;
/// Longest step of a shoot (s).
const STEP: f64 = 1.0 / 960.0;

/// Drag coefficient of leaves that fold together in the wind: 0.22 at 20 m/s.
pub fn streamlined(speed: f64) -> f64 {
    0.7 * (speed / 4.7).max(1.0).powf(-0.8)
}

/// Wind speed that pushes an open leaf as hard as the wind `speed` pushes a folded one, as a share.
fn folded(speed: f64) -> f64 {
    (streamlined(speed) / streamlined(0.0)).sqrt()
}

/// Wind that pushes an open leaf moving at `velocity` as hard as `wind` pushes the folded one. The
/// leaf folds in the air that it feels, whether the air moves or the leaf.
fn fold(wind: Vec3, velocity: Vec3) -> Vec3 {
    let felt = wind - velocity;
    velocity + felt * folded(felt.length())
}

pub struct Blade {
    pub leaf: Leaf,
    hold: Attachment,
    pub body: Particle,
    air: Vec3,
}

/// A shoot with its leaves. The tip moves on a spring about its place on the cell.
pub struct Twig {
    pub cell: usize,
    /// Pose of its middle in the frame of the cell, and its length (m).
    seat: Transform,
    size: f64,
    spring: Attachment,
    tip: Particle,
    pub ends: [Vec3; 2],
    pub blades: Vec<Blade>,
    air: Vec3,
    gap: f64,
}

pub struct Foliage {
    pub twigs: Vec<Twig>,
    /// Largest distance so far between the foot of a leaf on the tree and its twig (m).
    pub gap: f64,
}

/// Small eddies that shake neighbouring leaves differently (1).
fn eddy(p: Vec3, time: f64) -> Vec3 {
    let wave = |length: f64, rate: f64, phase: f64| {
        (TAU * ((p.x + 1.3 * p.y - 0.8 * p.z) / length - rate * time) + phase).sin()
    };
    Vec3::new(
        0.18 * wave(2.3, 2.6, 0.4) + 0.10 * wave(0.7, 5.3, 1.9),
        0.14 * wave(1.7, 3.1, 2.7) + 0.09 * wave(0.6, 6.1, 0.2),
        0.16 * wave(1.9, 2.2, 5.1) + 0.10 * wave(0.8, 4.7, 3.3),
    )
}

/// Pose and velocity of a cell at the share `u` of the time `span` between two states. The path has
/// the known speeds at both ends, so that nothing on the cell is jerked where two spans meet.
fn between(from: &RigidCellMotion, to: &RigidCellMotion, span: f64, u: f64) -> RigidCellMotion {
    let (a, b) = (u * u * (3.0 - 2.0 * u), 6.0 * u * (1.0 - u) / span);
    let (c, d) = (u * (1.0 - u) * (1.0 - u) * span, u * u * (u - 1.0) * span);
    let (e, f) = ((1.0 - u) * (1.0 - 3.0 * u), u * (3.0 * u - 2.0));
    let path = |way: Vec3, v: Vec3, w: Vec3| (way * a + v * c + w * d, way * b + v * e + w * f);
    let way = to.pose.position - from.pose.position;
    let (gone, linear_velocity) = path(way, from.linear_velocity, to.linear_velocity);
    let turn = to.pose.rotation * from.pose.rotation.conjugate();
    let turn = if turn.w < 0.0 { -turn } else { turn };
    let turn = turn.to_scaled_axis();
    let (turned, angular_velocity) = path(turn, from.angular_velocity, to.angular_velocity);
    RigidCellMotion {
        pose: Transform::new(
            from.pose.position + gone,
            (Quat::from_scaled_axis(turned) * from.pose.rotation).normalize(),
        ),
        linear_velocity,
        angular_velocity,
    }
}

impl Twig {
    /// `grip` gives the wind that tears off each leaf (m/s).
    fn new(shoot: &Shoot, first: usize, grip: &mut dyn FnMut() -> f64) -> Self {
        let [a, b] = shoot.ends;
        let size = a.distance(b);
        let seat = Transform::new(
            0.5 * (a + b),
            Quat::from_rotation_arc(Vec3::Z, (b - a) / size),
        );
        let blades: Vec<Blade> = leaves_on(0, seat, size, SPACING, LEAF, first)
            .enumerate()
            .map(|(i, (leaf, mut hold, mut body))| {
                hold_leaf(first + i, &leaf, &mut hold, &mut body);
                let grip = grip();
                let area = body.leaf.map_or(0.0, |b| b.area);
                let shelter = hold.petiole.map_or(1.0, |p| p.sheltering);
                hold.strength = 0.5 * AIR * shelter * area * (grip * folded(grip)).powi(2);
                Blade {
                    leaf,
                    hold,
                    body,
                    air: Vec3::ZERO,
                }
            })
            .collect();
        // A thin green stem bends like a clamped rod with its leaves spread along it.
        let radius = 0.0022 + 0.003 * size;
        let stem = 0.5 * TAU * radius * radius * size * 1000.0;
        let leaves: f64 = blades.iter().map(|b| b.hold.mass).sum();
        let area: f64 = blades
            .iter()
            .filter_map(|b| b.body.leaf)
            .map(|b| b.area)
            .sum();
        let mass = 0.24 * stem + 0.4 * leaves;
        let stiffness = 3.0 * 9.5e9 * (TAU / 8.0 * radius.powi(4)) / size.powi(3);
        Self {
            cell: shoot.cell,
            seat,
            size,
            spring: Attachment {
                mass,
                stiffness,
                damping: 2.0 * DAMPING * (mass * stiffness).sqrt(),
                strength: 1e9,
                drag: 0.4 * 0.5 * AIR * 0.3 * area,
                radius: 0.004,
                petiole: None,
            },
            tip: Particle::attached(b),
            ends: [a, b],
            blades,
            air: Vec3::ZERO,
            gap: 0.0,
        }
    }

    /// Pose of the shoot on a cell, bent so that it points at its tip.
    fn pose(&self, cell: &Transform) -> Transform {
        let rest = cell.compose(&self.seat);
        let half = Vec3::Z * (0.5 * self.size);
        let foot = rest.transform_point(-half);
        let along = (self.tip.position - foot).normalize_or(rest.rotation * Vec3::Z);
        let turn = Quat::from_rotation_arc(rest.rotation * Vec3::Z, along);
        Transform::new(
            foot + along * (0.5 * self.size),
            (turn * rest.rotation).normalize(),
        )
    }

    /// Put the shoot and its leaves at rest on a cell.
    fn rest(&mut self, cell: &RigidCellMotion) {
        let rest = cell.pose.compose(&self.seat);
        let half = Vec3::Z * (0.5 * self.size);
        self.tip = Particle::attached(rest.transform_point(half));
        self.ends = [-half, half].map(|p| rest.transform_point(p));
        for blade in self.blades.iter_mut().filter(|b| b.body.attached) {
            let leaf = &blade.leaf;
            blade.body.position = rest.transform_point(leaf.anchor + leaf.offset);
            blade.body.velocity = Vec3::ZERO;
            if let Some(body) = &mut blade.body.leaf {
                body.frame = BladeFrame {
                    direction: rest.rotation * leaf.direction,
                    normal: rest.rotation * leaf.normal,
                    angular_velocity: Vec3::ZERO,
                };
            }
        }
    }

    fn step(&mut self, [from, to]: [&RigidCellMotion; 2], span: f64, time: f64) -> Result<()> {
        let rounds = (span / STEP).ceil().max(1.0) as usize;
        let dt = span / rounds as f64;
        for k in 1..=rounds {
            let u = k as f64 / rounds as f64;
            let now = between(from, to, span, u);
            let (cell, spin, drift) = (now.pose, now.angular_velocity, now.linear_velocity);
            let speed = |p: Vec3| drift + spin.cross(p - cell.position);
            let now = time + dt * k as f64;
            let half = Vec3::Z * (0.5 * self.size);
            let rest = cell.compose(&self.seat);
            let tip = rest.transform_point(half);
            let wind = self.air + eddy(tip, now) * self.air.length();
            let fast = (wind - self.tip.velocity).length();
            let spring = Attachment {
                drag: self.spring.drag * streamlined(fast) / 0.7,
                ..self.spring
            };
            let config = Config {
                dt,
                gravity: Vec3::ZERO,
                wind,
                ..Config::default()
            };
            let anchor = Anchor {
                position: tip,
                velocity: speed(tip),
                valid: true,
            };
            step_cpu(spring, &mut self.tip, anchor, config)?;
            let pose = self.pose(&cell);
            let before = self.ends;
            self.ends = [-half, half].map(|p| pose.transform_point(p));
            for blade in &mut self.blades {
                let leaf = &blade.leaf;
                let share = leaf.anchor.z / self.size + 0.5;
                let position = pose.transform_point(leaf.anchor);
                let anchor = Anchor {
                    position,
                    velocity: (position - before[0].lerp(before[1], share)) / dt,
                    valid: true,
                };
                let frame = BladeFrame {
                    direction: pose.rotation * leaf.direction,
                    normal: pose.rotation * leaf.normal,
                    angular_velocity: spin,
                };
                let at = blade.body.position;
                let wind = blade.air + eddy(at, now) * blade.air.length();
                let config = Config {
                    dt,
                    wind: if blade.body.attached {
                        fold(wind, blade.body.velocity)
                    } else {
                        wind
                    },
                    ..Config::default()
                };
                step_cpu_hinged(blade.hold, &mut blade.body, anchor, frame, config)?;
                if let Some(body) = blade.body.leaf.filter(|_| blade.body.attached) {
                    let foot = blade.body.position - body.frame.direction * (0.5 * body.length);
                    self.gap = self.gap.max(foot.distance(position));
                }
            }
        }
        Ok(())
    }
}

impl Foliage {
    pub fn new(tree: &BigTree, grip: &mut dyn FnMut() -> f64) -> Self {
        let mut first = 0;
        let twigs = tree.shoots.iter().map(|shoot| {
            let twig = Twig::new(shoot, first, grip);
            first += twig.blades.len();
            twig
        });
        Self {
            twigs: twigs.collect(),
            gap: 0.0,
        }
    }

    /// Multiply the force at which every leaf comes off.
    pub fn hold_firmer(&mut self, times: f64) {
        let blades = self.twigs.iter_mut().flat_map(|t| &mut t.blades);
        blades.for_each(|b| b.hold.strength *= times);
    }

    /// Take over where the shoots and leaves of the same tree are and how they move.
    pub fn move_to(&mut self, other: &Self) {
        self.gap = other.gap;
        for (twig, from) in self.twigs.iter_mut().zip(&other.twigs) {
            (twig.tip, twig.ends, twig.gap) = (from.tip, from.ends, from.gap);
            for (blade, from) in twig.blades.iter_mut().zip(&from.blades) {
                blade.body = from.body;
            }
        }
    }

    /// Share of the leaves that have come off.
    #[allow(dead_code)]
    pub fn loose(&self) -> f64 {
        let blades = || self.twigs.iter().flat_map(|t| &t.blades);
        let off = blades().filter(|b| !b.body.attached).count();
        off as f64 / blades().count().max(1) as f64
    }

    pub fn rest(&mut self, cells: &[RigidCellMotion]) {
        for twig in &mut self.twigs {
            twig.rest(&cells[twig.cell]);
        }
    }

    /// Thin red stems with folded leaves of one green.
    pub fn draw(&self, canvas: &mut Canvas) {
        let xyz = |v: Vec3, w: f64| [v.x as f32, v.y as f32, v.z as f32, w as f32];
        let greens = [(0.0, 0.0), (0.25, 0.0), (0.0, 0.22)].map(|(dark, light)| {
            let shade = palette::mix(palette::LIME, Color32::from_rgb(20, 90, 40), dark);
            let [r, g, b, _] =
                palette::mix(shade, Color32::from_rgb(215, 235, 90), light).to_array();
            Vec3::new(f64::from(r), f64::from(g), f64::from(b)) / 255.0
        });
        for twig in &self.twigs {
            let [a, tip] = twig.ends.map(|p| p.with_y(p.y.max(0.004)));
            // The stem ends where its last leaf sits.
            let last = twig
                .blades
                .last()
                .map_or(1.0, |b| b.leaf.anchor.z / twig.size + 0.5);
            let b = a.lerp(tip, last);
            let forward = (b - a).normalize_or(Vec3::Y);
            let u = forward.any_orthonormal_vector();
            let v = forward.cross(u);
            let ring = |at: Vec3, r: f64| {
                [0.0, TAU / 3.0, 2.0 * TAU / 3.0].map(|t| at + (u * t.cos() + v * t.sin()) * r)
            };
            let (low, high) = (ring(a, 0.005), ring(b, 0.002));
            for k in 0..3 {
                let n = (k + 1) % 3;
                for p in [[low[k], low[n], high[n]], [low[k], high[n], high[k]]] {
                    canvas.triangles.push(Triangle {
                        p,
                        color: OUTSIDE,
                        material: 0.0,
                        surface: None,
                    });
                }
            }
            for (i, blade) in twig.blades.iter().enumerate() {
                let Some(body) = blade.body.leaf else {
                    continue;
                };
                let foot = a.lerp(tip, blade.leaf.anchor.z / twig.size + 0.5);
                let from = if blade.body.attached {
                    foot
                } else {
                    blade.body.position
                };
                for k in 0..BUNCH {
                    // Further leaves of a bunch sit a little lower on the shoot, turned about it.
                    let turn = Quat::from_axis_angle(forward, TAU * 0.38 * k as f64);
                    let down = forward * (-SPACING * k as f64 / BUNCH as f64);
                    let length = body.length * (1.0 - 0.1 * k as f64);
                    let (d, n) = (turn * body.frame.direction, turn * body.frame.normal);
                    let mut at = from + down + turn * (blade.body.position - from);
                    if !blade.body.attached {
                        at += d * (0.5 * length);
                    }
                    let low = |p: Vec3| p.with_y(p.y.max(0.012));
                    let mut flags = flag::PLAIN | flag::DROOP | flag::CAMBER;
                    if blade.body.attached {
                        flags |= flag::PETIOLE;
                    }
                    canvas.leaves.push(LeafInstance {
                        center_length: xyz(low(at), length),
                        direction_code: xyz(d, 0.0),
                        normal_flags: xyz(n, f64::from(flags)),
                        anchor_bulge: xyz(low(from + down), 0.0),
                        tint_span: xyz(greens[(i + k) % 3], 0.6 * length),
                    });
                }
            }
        }
    }

    /// Follow the cells from one state to the next in the wind `air(position)`.
    pub fn step(
        &mut self,
        [from, to]: [&[RigidCellMotion]; 2],
        span: f64,
        time: f64,
        air: &dyn Fn(Vec3) -> Vec3,
    ) -> Result<()> {
        for twig in &mut self.twigs {
            twig.air = air(to[twig.cell].pose.position);
            for blade in &mut twig.blades {
                blade.air = if blade.body.attached {
                    twig.air
                } else {
                    air(blade.body.position)
                };
            }
        }
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
        let share = self.twigs.len().div_ceil(threads).max(64);
        std::thread::scope(|scope| {
            let parts: Vec<_> = self
                .twigs
                .chunks_mut(share)
                .map(|part| {
                    scope.spawn(move || {
                        part.iter_mut().try_for_each(|twig| {
                            let i = twig.cell;
                            twig.step([&from[i], &to[i]], span, time)
                                .map_err(|e| e.to_string())
                        })
                    })
                })
                .collect();
            for part in parts {
                part.join().unwrap()?;
            }
            Ok::<(), String>(())
        })?;
        let gaps = self.twigs.iter().map(|t| t.gap);
        self.gap = gaps.fold(self.gap, f64::max);
        Ok(())
    }
}

impl Foliage {
    /// Area that the crown covers when seen along the wind, which blows along x (m^2).
    pub fn silhouette(&self) -> f64 {
        let blades = self.twigs.iter().flat_map(|t| &t.blades);
        let slot = |p: Vec3| [p.y, p.z].map(|x| (x / 0.25).floor() as i64);
        let seen: HashSet<_> = blades.map(|b| slot(b.body.position)).collect();
        seen.len() as f64 * 0.0625
    }

    /// Height of the lowest leaf (m).
    pub fn lowest(&self) -> f64 {
        let blades = self.twigs.iter().flat_map(|t| &t.blades);
        blades
            .map(|b| b.body.position.y)
            .fold(f64::INFINITY, f64::min)
    }

    /// Write down where the shoots and leaves are and how they move.
    pub fn save(&self, saved: &mut Saved) {
        saved.put(self.gap);
        for twig in &self.twigs {
            saved.put_all(&[twig.tip.position, twig.tip.velocity]);
            saved.put_all(&twig.ends);
            for body in twig.blades.iter().map(|b| &b.body) {
                saved.put(if body.attached { 1.0 } else { 0.0 });
                saved.put(body.age);
                saved.put_all(&[body.position, body.velocity]);
                if let Some(leaf) = body.leaf {
                    let f = leaf.frame;
                    saved.put_all(&[f.direction, f.normal, f.angular_velocity]);
                }
            }
        }
    }

    /// Everything that [`Self::draw`] needs, in single precision.
    pub fn picture(&self, numbers: &mut Vec<f32>) {
        let mut put = |v: Vec3| numbers.extend(v.to_array().map(|x| x as f32));
        for twig in &self.twigs {
            twig.ends.into_iter().for_each(&mut put);
            for body in twig.blades.iter().map(|b| &b.body) {
                // A direction of length two marks a loose leaf.
                let length = if body.attached { 1.0 } else { 2.0 };
                put(body.position);
                if let Some(leaf) = body.leaf {
                    put(leaf.frame.direction * length);
                    put(leaf.frame.normal);
                }
            }
        }
    }

    pub fn show(&mut self, take: &mut dyn FnMut() -> Vec3) {
        for twig in &mut self.twigs {
            twig.ends = [take(), take()];
            for body in twig.blades.iter_mut().map(|b| &mut b.body) {
                body.position = take();
                if let Some(leaf) = &mut body.leaf {
                    let direction = take();
                    body.attached = direction.length() < 1.5;
                    leaf.frame.direction = direction.normalize();
                    leaf.frame.normal = take();
                }
            }
        }
    }

    /// Write several sets of leaves of one tree beside its saved state, one file each.
    pub fn store_all(sets: &[Self], state: &Path) -> Result<()> {
        for (i, leaves) in sets.iter().enumerate() {
            let mut own = Saved::default();
            leaves.save(&mut own);
            own.store(&state.with_extension(format!("leaves{i}")))?;
        }
        Ok(())
    }

    /// Read back what [`Self::store_all`] wrote. Without the files all leaves must still be on.
    pub fn load_all(sets: &mut [Self], state: &Path) -> Result<()> {
        for (i, leaves) in sets.iter_mut().enumerate() {
            let own = state.with_extension(format!("leaves{i}"));
            if own.exists() {
                leaves.restore(&mut Saved::load(&own)?);
            } else if leaves.loose() > 1e-3 {
                return Err("these leaves were not saved with the state".into());
            }
        }
        Ok(())
    }

    pub fn restore(&mut self, saved: &mut Saved) {
        self.gap = saved.take();
        for twig in &mut self.twigs {
            twig.gap = self.gap;
            twig.tip.position = saved.take_vec();
            twig.tip.velocity = saved.take_vec();
            twig.ends = [saved.take_vec(), saved.take_vec()];
            for body in twig.blades.iter_mut().map(|b| &mut b.body) {
                body.attached = saved.take() > 0.5;
                body.age = saved.take();
                body.position = saved.take_vec();
                body.velocity = saved.take_vec();
                if let Some(leaf) = &mut body.leaf {
                    leaf.frame = BladeFrame {
                        direction: saved.take_vec(),
                        normal: saved.take_vec(),
                        angular_velocity: saved.take_vec(),
                    };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held(first: usize, grip: f64) -> (Twig, RigidCellMotion) {
        let shoot = Shoot {
            cell: 0,
            ends: [Vec3::ZERO, Vec3::new(0.3, 0.2, 0.0)],
        };
        let mut twig = Twig::new(&shoot, first, &mut || grip);
        let cell = RigidCellMotion {
            pose: Transform::new(Vec3::Y * 5.0, Quat::IDENTITY),
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
        };
        twig.rest(&cell);
        (twig, cell)
    }

    fn twig(first: usize) -> (Twig, RigidCellMotion) {
        held(first, 200.0)
    }

    /// Share of the leaves that hold when the air streams past them at up to `speed`: as wind, or
    /// because the twig moves through still air.
    fn holding(grip: f64, speed: f64, moves: bool) -> f64 {
        let (mut all, mut on) = (0, 0);
        for first in (0..400).step_by(8) {
            let (mut twig, mut cell) = held(first, grip);
            for k in 0..500 {
                let now = Vec3::X * (speed * (f64::from(k) / 375.0).min(1.0));
                let before = cell;
                if moves {
                    cell.linear_velocity = -now;
                    cell.pose.position -= now * 0.008;
                } else {
                    twig.air = now;
                    twig.blades.iter_mut().for_each(|b| b.air = now);
                }
                let time = 0.008 * f64::from(k);
                twig.step([&before, &cell], 0.008, time).unwrap();
            }
            all += twig.blades.len();
            on += twig.blades.iter().filter(|b| b.body.attached).count();
        }
        on as f64 / all as f64
    }

    #[test]
    fn a_leaf_feels_only_the_difference_between_wind_and_its_own_speed() {
        for wind in [Vec3::ZERO, Vec3::new(3.0, 1.0, -2.0), Vec3::X * 35.0] {
            for velocity in [Vec3::ZERO, Vec3::Y * -24.0, Vec3::new(-9.0, 4.0, 2.0)] {
                let moving = fold(wind, velocity) - velocity;
                let still = fold(wind - velocity, Vec3::ZERO);
                assert!(moving.distance(still) < 1e-9, "{moving} and {still}");
            }
        }
    }

    #[test]
    fn more_firmly_held_leaves_take_over_the_motion_and_fewer_come_off() {
        let several = || {
            let twigs = (0..160).step_by(8).map(|first| held(first, 40.0).0);
            let twigs = twigs.collect();
            Foliage { twigs, gap: 0.0 }
        };
        let cell = [held(0, 40.0).1];
        let blow = |leaves: &mut Foliage, from: usize, to: usize| {
            for k in from..to {
                let time = 0.008 * k as f64;
                let wind = Vec3::X * (80.0 * (time / 3.0).min(1.0));
                leaves.step([&cell, &cell], 0.008, time, &|_| wind).unwrap();
            }
        };
        let mut plain = several();
        blow(&mut plain, 0, 100);
        let mut others = [1.0, 3.0, 10.0].map(|times| {
            let mut leaves = several();
            leaves.hold_firmer(times);
            leaves.move_to(&plain);
            leaves
        });
        blow(&mut plain, 100, 500);
        others.iter_mut().for_each(|o| blow(o, 100, 500));
        let [same, firm, firmest] = others.each_ref().map(Foliage::loose);
        eprintln!(
            "loose: {:.3}; {same:.3} {firm:.3} {firmest:.3}",
            plain.loose()
        );
        assert_eq!(same, plain.loose());
        assert!(same > 0.5 && firm < same - 0.2 && firmest <= firm);
        let places = |f: &Foliage| -> Vec<Vec3> {
            let blades = f.twigs.iter().flat_map(|t| &t.blades);
            blades.map(|b| b.body.position).collect()
        };
        assert_eq!(places(&plain), places(&others[0]));
    }

    #[test]
    fn sets_of_leaves_stay_different_when_saved_and_loaded() {
        let cell = [held(0, 40.0).1];
        let fresh = || {
            [1.0, 1.5, 10.0].map(|times| {
                let twigs = (0..160).step_by(8).map(|first| held(first, 40.0).0);
                let (twigs, gap) = (twigs.collect(), 0.0);
                let mut leaves = Foliage { twigs, gap };
                leaves.hold_firmer(times);
                leaves
            })
        };
        let blow = |sets: &mut [Foliage], from: usize, to: usize| {
            for k in from..to {
                let time = 0.008 * k as f64;
                let wind = Vec3::X * (80.0 * (time / 3.0).min(1.0));
                for leaves in &mut *sets {
                    leaves.step([&cell, &cell], 0.008, time, &|_| wind).unwrap();
                }
            }
        };
        let all = |sets: &[Foliage]| -> Vec<(f64, Vec<f32>)> {
            let look = |f: &Foliage| {
                let mut numbers = Vec::new();
                f.picture(&mut numbers);
                (f.loose(), numbers)
            };
            sets.iter().map(look).collect()
        };
        let mut sets = fresh();
        blow(&mut sets, 0, 300);
        let state = std::env::temp_dir().join(format!("molla-leaves-{}.tree", std::process::id()));
        Foliage::store_all(&sets, &state).unwrap();
        let mut loaded = fresh();
        let [first, _, _] = &sets;
        loaded.iter_mut().for_each(|l| l.move_to(first));
        let taken_over = all(&loaded);
        Foliage::load_all(&mut loaded, &state).unwrap();
        (0..3).for_each(|i| {
            std::fs::remove_file(state.with_extension(format!("leaves{i}"))).unwrap();
        });
        let shares = |sets: &[Foliage]| sets.iter().map(Foliage::loose).collect::<Vec<_>>();
        eprintln!(
            "loose: saved {:.4?}, loaded {:.4?}",
            shares(&sets),
            shares(&loaded)
        );
        assert!(sets[0].loose() > sets[1].loose() + 0.05 && sets[1].loose() > sets[2].loose());
        assert_eq!(all(&sets), all(&loaded));
        assert_ne!(all(&sets), taken_over);
        assert!(Foliage::load_all(&mut loaded, &state).is_err());
        blow(&mut sets, 300, 400);
        blow(&mut loaded, 300, 400);
        assert_eq!(all(&sets), all(&loaded));
    }

    #[test]
    fn half_the_leaves_are_off_at_the_same_speed_of_wind_and_of_twig() {
        let shares = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0, 2.5];
        for grip in [40.0, 80.0] {
            let half = [false, true].map(|moves| {
                let hold = shares.map(|share| holding(grip, share * grip, moves));
                eprintln!("grip {grip} m/s, twig moves {moves}: {hold:.2?} hold at {shares:?}");
                let after = hold.iter().position(|&h| h < 0.5).unwrap();
                assert!(after > 0);
                let part = (hold[after - 1] - 0.5) / (hold[after - 1] - hold[after]);
                grip * (shares[after - 1] + part * (shares[after] - shares[after - 1]))
            });
            eprintln!("grip {grip} m/s: half are off at {half:.1?} m/s of wind and of twig");
            assert!((half[1] / half[0]).ln().abs() < 1.25_f64.ln(), "{half:?}");
        }
    }

    #[test]
    fn all_leaves_calm_down_after_a_gust() {
        let mut last = 0.0;
        for first in (0..2000).step_by(8) {
            let (mut twig, cell) = twig(first);
            let start = twig.ends[1];
            for k in 0..1000 {
                let gust = if k < 125 { 15.0 } else { 0.0 };
                twig.air = Vec3::X * gust;
                for blade in &mut twig.blades {
                    blade.air = Vec3::X * gust;
                }
                twig.step([&cell, &cell], 0.008, 0.008 * k as f64).unwrap();
            }
            assert!(twig.ends[1].distance(start) < 1e-3);
            let speed = |b: &Blade| b.body.velocity.length();
            last = twig.blades.iter().map(speed).fold(last, f64::max);
            assert!(twig.blades.iter().all(|b| b.body.attached));
        }
        assert!(last < 1e-3, "{last}");
    }

    #[test]
    fn leaves_flutter_more_than_their_shoot_and_both_hold_in_a_storm() {
        let (mut twig, cell) = twig(0);
        let mut before = Vec::new();
        let (mut turned, mut bent) = (0.0, 0.0);
        for k in 0..500 {
            twig.air = Vec3::X * 30.0;
            let shoot = twig.ends[1] - twig.ends[0];
            for blade in &mut twig.blades {
                blade.air = Vec3::X * 30.0;
            }
            twig.step([&cell, &cell], 0.008, 0.008 * k as f64).unwrap();
            let now: Vec<Vec3> = twig
                .blades
                .iter()
                .map(|b| b.body.leaf.unwrap().frame.normal)
                .collect();
            if k > 125 {
                let pairs = now.iter().zip(&before);
                turned += pairs
                    .map(|(a, b): (&Vec3, &Vec3)| a.angle_between(*b))
                    .sum::<f64>()
                    / now.len() as f64;
                bent += shoot.angle_between(twig.ends[1] - twig.ends[0]);
            }
            before = now;
        }
        assert!((twig.ends[0].distance(twig.ends[1]) - twig.size).abs() < 1e-9);
        assert!(bent > 0.2 && turned > 2.0 * bent, "{turned} {bent}");
    }

    /// Greatest pull on the foot of a leaf whose foot swings along `way` with the greatest
    /// acceleration `fast`, over leaf mass times that acceleration. `air` scales the force of the air.
    fn passed_on(blade: &Blade, way: Vec3, rate: f64, fast: f64, [dt, air]: [f64; 2]) -> f64 {
        let (mut hold, leaf) = (blade.hold, &blade.leaf);
        hold.petiole.as_mut().unwrap().sheltering *= air;
        let mut body = blade.body;
        let frame = BladeFrame {
            direction: leaf.direction,
            normal: leaf.normal,
            angular_velocity: Vec3::ZERO,
        };
        let turn = TAU * rate;
        let place = |t: f64| way * (fast / (turn * turn) * (1.0 - (turn * t).cos()));
        let blade = body.leaf.as_mut().unwrap();
        blade.frame = frame;
        body.position = frame.direction * (hold.petiole.unwrap().length + 0.5 * blade.length);
        body.velocity = Vec3::ZERO;
        let config = Config {
            dt,
            gravity: Vec3::ZERO,
            wind: Vec3::ZERO,
            strength_scale: 1e6,
            ..Config::default()
        };
        let (mut time, mut most) = (0.0, 0.0_f64);
        while time < 3.0 {
            time += dt;
            let anchor = Anchor {
                position: place(time) + Vec3::Y * 100.0,
                velocity: (place(time) - place(time - dt)) / dt,
                valid: true,
            };
            if time < 1.5 * dt {
                body.position += Vec3::Y * 100.0;
            }
            step_cpu_hinged(hold, &mut body, anchor, frame, config).unwrap();
            if time > 2.0 {
                most = most.max(body.force.dot(way).abs());
            }
        }
        most / (hold.mass * fast)
    }

    #[test]
    fn a_shaken_leaf_pulls_on_its_foot_like_a_hinged_plate() {
        for first in [0, 40, 80] {
            let (twig, _) = twig(first);
            let blade = &twig.blades[1];
            let (d, n) = (blade.leaf.direction, blade.leaf.normal);
            let (stalk, body) = (blade.hold.petiole.unwrap(), blade.body.leaf.unwrap());
            let mass = blade.hold.mass;
            let arm = stalk.length + 0.5 * body.length;
            // The blade turns about its foot in its own plane as a stiff plate on a spring.
            let size = body.length.powi(2) + body.width.powi(2);
            let inertia = mass * (size / 16.0 + arm * arm);
            // The damping is a share of the critical one of the swing across the blade, which takes air along.
            let taken = TAU / 8.0 * AIR * body.area * body.length;
            let across = mass * (body.length.powi(2) / 16.0 + arm * arm)
                + taken * (body.length.powi(2) / 32.0 + arm * arm);
            let free = (stalk.bending / inertia).sqrt();
            eprintln!(
                "leaf {:.2} g, {:.0} mm from foot to middle, {:.1} Hz, lets go at {:.2} N",
                1e3 * mass,
                1e3 * arm,
                free / TAU,
                blade.hold.strength
            );
            for (rate, fast) in [(5.0, 10.0), (20.0, 100.0), (80.0, 1000.0)] {
                let w = TAU * rate / free;
                let share = mass * arm * arm / inertia;
                let (a, b) = (
                    1.0 - w * w,
                    2.0 * stalk.damping_ratio * w * (across / inertia).sqrt(),
                );
                let turned = share * w * w / (a * a + b * b);
                let by_hand = (1.0 + turned * a).hypot(turned * b);
                let fine = 1.0 / 2000.0;
                let small = 0.05 * fast;
                let found =
                    [d, d.cross(n), n].map(|way| passed_on(blade, way, rate, small, [fine, 1e-6]));
                let air =
                    [d, d.cross(n), n].map(|way| passed_on(blade, way, rate, fast, [fine, 1.0]));
                let coarse =
                    [d, d.cross(n), n].map(|way| passed_on(blade, way, rate, fast, [STEP, 1.0]));
                eprintln!(
                    "{rate} Hz: along the stalk {:.3}, sideways {:.3} (by hand {by_hand:.3}), across the blade {:.3}; in air {air:.3?}, with the step of the scenes {coarse:.3?}",
                    found[0], found[1], found[2]
                );
                assert!((found[0] - 1.0).abs() < 0.1);
                assert!((found[1] - by_hand).abs() < 0.05 + 0.1 * by_hand);
            }
        }
    }
    /// Greatest pull on the leaves of a shoot whose cell swings along `way` or turns about it with
    /// `rate` Hz, seen every `span` seconds.
    fn felt(rate: f64, way: Vec3, turns: bool, span: f64) -> Vec<f64> {
        let (mut twig, rest) = twig(0);
        let turn = TAU * rate;
        let size = if turns { 300.0 } else { 100.0 } / (turn * turn);
        let at = |t: f64| {
            let grown = (t / 0.5).min(1.0);
            let (go, pace) = (grown * (turn * t).sin(), grown * turn * (turn * t).cos());
            let mut cell = rest;
            if turns {
                cell.pose.rotation = Quat::from_scaled_axis(way * (size * go));
                cell.angular_velocity = way * (size * pace);
            } else {
                cell.pose.position += way * (size * go);
                cell.linear_velocity = way * (size * pace);
            }
            cell
        };
        twig.blades.iter_mut().for_each(|b| b.hold.strength = 1e9);
        let mut most = vec![0.0_f64; twig.blades.len()];
        for k in 0..(1.5 / span).round() as usize {
            let time = span * k as f64;
            twig.blades.iter_mut().for_each(|b| b.body.peak_force = 0.0);
            twig.step([&at(time), &at(time + span)], span, time)
                .unwrap();
            if time > 0.8 {
                for (m, b) in most.iter_mut().zip(&twig.blades) {
                    *m = m.max(b.body.peak_force);
                }
            }
        }
        most
    }

    #[test]
    fn leaves_feel_the_shaking_of_the_wood_whatever_the_time_between_two_states() {
        for rate in [5.0, 20.0, 40.0, 80.0] {
            for (way, turns) in [(Vec3::X, false), (Vec3::Y, false), (Vec3::Z, true)] {
                let fine = felt(rate, way, turns, 0.00025);
                let seen = felt(rate, way, turns, 0.008);
                let all = seen.iter().zip(&fine).map(|(a, b)| a / b);
                let mean = all.sum::<f64>() / fine.len() as f64;
                eprintln!("{rate} Hz, turns {turns} {way}: {mean:.2} of the true pull");
                assert!((mean - 1.0).abs() < 0.2);
            }
        }
    }
}
