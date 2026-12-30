use super::drone_orchard::drone_asset;
use crate::harness::prelude::*;
use molla_sim::ColliderMass;
use molla_sim::runtime::ColliderDesc;
use molla_solvers::airflow::{FlightReference, FlightSegment, MotionLimits};
use molla_solvers::devices::{
    CopterCommand, CopterId, CopterLimits, CopterSpec, MotorLimits, PropellerSpec,
};
use std::f64::consts::{FRAC_PI_2, SQRT_2, TAU};

pub const SPEC: Spec = Spec {
    name: "drone_swarm",
    about: "27 quadrotors fly from the ground into a cube, a double helix, a sphere and a wave without touching.",
    look_for: "all drones fly straight lines at once; the assignment with the least total squared distance keeps every pair farther apart than the formation spacing over the square root of two.",
    view: View::Orbit {
        start: camera([0.0, 4.0, 0.0], 13.0, 0.45, 0.3),
        rate: 0.045,
    },
    seconds: 20.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const COUNT: usize = 27;
const DT: f64 = 1.0 / 120.0;
const MASS: f64 = 1.4;
const ARM: f64 = 0.2;
const ROTOR: f64 = 0.125;
const THRUST: f64 = 1.1e-5;
const TORQUE: f64 = 1.6e-7;
const MAX_SPIN: f64 = 900.0;
const SPACING: f64 = 1.3;
const FIRST: f64 = 0.4;
/// Length of each transit and of the hold after it.
const TRANSIT: f64 = 3.0;
const HOLD: f64 = 1.9;
const LEGS: usize = 4;
/// Length whose flight uses the full motion limits; every other flight is the same profile scaled.
const REACH: f64 = 10.0;
/// Colours of the drones that form the lower, middle and upper layer of the cube.
const COLOURS: [Color32; 3] = [palette::AMBER, palette::CORAL, palette::SKY];

/// Half width and half height the formation takes up in the picture, per camera distance.
const FILL: [f64; 2] = [0.53, 0.29];
/// Time the links between neighbours take to appear and to go (s).
const FADE: f64 = 0.5;
/// Flight time a trail behind a drone covers (s).
const TRAIL: f64 = 0.7;

struct Drone {
    body: BodyHandle,
    copter: CopterId,
}

/// Straight synchronous flights of the whole swarm between two formations.
struct Transit {
    segments: Vec<FlightSegment>,
    /// Place in the formation that each drone flies to.
    slots: Vec<usize>,
    /// Smallest spacing inside the two formations it joins.
    spacing: f64,
}

struct Swarm {
    world: RigidWorld,
    drones: Vec<Drone>,
    transits: Vec<Transit>,
    time: f64,
    closest: [f64; LEGS],
    touches: usize,
    tracking: f64,
}

fn closest_pair(points: &[Vec3]) -> f64 {
    points
        .iter()
        .enumerate()
        .flat_map(|(i, a)| points[i + 1..].iter().map(move |b| a.distance(*b)))
        .fold(f64::INFINITY, f64::min)
}

/// Formation `k`: ground grid, cube, double helix, sphere, wave.
fn formation(k: usize) -> Vec<Vec3> {
    let cell = |i: usize| [i % 3, i / 3 % 3, i / 9].map(|c| c as f64 - 1.0);
    let grid = |i: usize| Vec3::new((i % 9) as f64 - 4.0, 0.0, (i / 9) as f64 - 1.0) * SPACING;
    (0..COUNT)
        .map(|i| {
            let s = i as f64 / (COUNT - 1) as f64;
            match k {
                0 => grid(i) + Vec3::Y * 0.12,
                1 => {
                    let [x, y, z] = cell(i);
                    let p = Quat::from_rotation_y(0.4) * Vec3::new(x, y, z);
                    p * (1.45 * SPACING) + Vec3::Y * 4.3
                }
                2 => {
                    let turn = TAU * 1.5 * s + if i % 2 == 0 { 0.0 } else { FRAC_PI_2 * 2.0 };
                    Vec3::new(2.1 * turn.cos(), 0.9 + 6.8 * s, 2.1 * turn.sin())
                }
                3 => {
                    let y = 1.0 - 2.0 * (i as f64 + 0.5) / COUNT as f64;
                    let turn = TAU * 0.618_033_988_749_895 * i as f64;
                    let r = (1.0 - y * y).sqrt();
                    Vec3::new(r * turn.cos(), y, r * turn.sin()) * 2.9 + Vec3::Y * 4.3
                }
                _ => {
                    let p = grid(i);
                    let wave = Vec3::new(p.x, 1.5 * (0.9 * p.x).sin() + 0.6 * p.z, 1.3 * p.z);
                    Quat::from_rotation_y(1.2) * wave + Vec3::Y * 4.3
                }
            }
        })
        .collect()
}

/// Pairs of neighbours that show the shape of formation `k`: the edges of the cube, the strands
/// of the helix, the nearest places on the sphere, the rows of the wave.
fn links(k: usize) -> Vec<[usize; 2]> {
    let points = formation(k);
    let near = 1.4 * closest_pair(&points);
    let joined = |i: usize, j: usize| match k {
        1 => {
            let [a, b] = [i, j].map(|n| [n % 3, n / 3 % 3, n / 9]);
            let apart: usize = (0..3).map(|c| a[c].abs_diff(b[c])).sum();
            apart == 1 && (0..3).all(|c| a[c] != b[c] || a[c] != 1)
        }
        2 => j == i + 2,
        3 => points[i].distance(points[j]) < near,
        _ => j == i + 9 || (j == i + 1 && !j.is_multiple_of(9)),
    };
    (0..COUNT)
        .flat_map(|i| (i + 1..COUNT).map(move |j| [i, j]))
        .filter(|&[i, j]| joined(i, j))
        .collect()
}

/// Middle of formation `k` and the camera distance at which it fills the picture, seen under
/// `yaw` and `pitch`.
fn framing(k: usize, yaw: f64, pitch: f64) -> (Vec3, f64) {
    let points = formation(k);
    let low = points.iter().copied().fold(Vec3::INFINITY, Vec3::min);
    let high = points.iter().copied().fold(Vec3::NEG_INFINITY, Vec3::max);
    let middle = (low + high) * 0.5;
    let back = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(-pitch);
    let distance = points
        .iter()
        .map(|p| back.inverse() * (*p - middle))
        .map(|p| p.z + ((p.y.abs() + 0.2) / FILL[1]).max((p.x.abs() + 0.5) / FILL[0]))
        .fold(0.0, f64::max);
    (middle, distance)
}

/// Smooth step from 0 to 1 with no speed or acceleration at either end.
fn ease(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
}

/// Goal of each start that minimises the summed cost (Hungarian algorithm with potentials).
fn assign(cost: &[Vec<f64>]) -> Vec<usize> {
    let n = cost.len();
    let (mut u, mut v) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    let mut owner = vec![0usize; n + 1];
    for i in 1..=n {
        let mut way = vec![0usize; n + 1];
        let mut slack = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        owner[0] = i;
        let mut column = 0;
        while owner[column] != 0 {
            used[column] = true;
            let row = owner[column];
            let mut next = 0;
            let mut delta = f64::INFINITY;
            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let reduced = cost[row - 1][j - 1] - u[row] - v[j];
                if reduced < slack[j] {
                    slack[j] = reduced;
                    way[j] = column;
                }
                if slack[j] < delta {
                    delta = slack[j];
                    next = j;
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[owner[j]] += delta;
                    v[j] -= delta;
                } else {
                    slack[j] -= delta;
                }
            }
            column = next;
        }
        while column != 0 {
            owner[column] = owner[way[column]];
            column = way[column];
        }
    }
    let mut goal = vec![0; n];
    for j in 1..=n {
        goal[owner[j] - 1] = j - 1;
    }
    goal
}

fn plan() -> Result<Vec<Transit>> {
    let limits = MotionLimits {
        speed: 6.0,
        acceleration: 7.0,
        jerk: 30.0,
    };
    let mut at = formation(0);
    let mut transits = Vec::new();
    for k in 1..=LEGS {
        let goals = formation(k);
        let cost: Vec<Vec<f64>> = at
            .iter()
            .map(|a| goals.iter().map(|b| a.distance_squared(*b)).collect())
            .collect();
        let slots = assign(&cost);
        let next: Vec<Vec3> = slots.iter().map(|&j| goals[j]).collect();
        let segments = at
            .iter()
            .zip(&next)
            .map(|(a, b)| {
                let share = a.distance(*b) / REACH;
                let scaled = MotionLimits {
                    speed: limits.speed * share,
                    acceleration: limits.acceleration * share,
                    jerk: limits.jerk * share,
                };
                FlightSegment::new(*a, *b, scaled)?.with_duration(TRANSIT)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        transits.push(Transit {
            segments,
            slots,
            spacing: closest_pair(&at).min(closest_pair(&next)),
        });
        at = next;
    }
    Ok(transits)
}

fn insert_drone(world: &mut RigidWorld, at: Vec3) -> Result<Drone> {
    let level = Transform::new(at, Quat::from_rotation_x(-FRAC_PI_2));
    let inertia = MASS * ARM * ARM * Vec3::new(0.55, 0.55, 1.0);
    let body = rigid::body(world, level, MASS, inertia)?;
    let mut disk = ColliderDesc::new(ColliderGeometry::Cylinder {
        half_height: 0.05,
        radius: ARM * SQRT_2 + ROTOR,
    });
    disk.parent = Some(body);
    disk.pose = Transform::new(Vec3::ZERO, Quat::from_rotation_x(FRAC_PI_2));
    disk.mass = ColliderMass::Mass(0.0);
    world.scene.insert_collider(disk)?;
    let mut rotors = Vec::new();
    for (x, y, spin) in [
        (-1.0, -1.0, 1.0),
        (-1.0, 1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, 1.0),
    ] {
        rotors.push(world.devices.propellers.insert(
            &world.scene,
            PropellerSpec {
                body,
                frame: Transform::new(
                    Vec3::new(x * ARM, y * ARM, 0.0),
                    Quat::from_rotation_y(-FRAC_PI_2),
                ),
                thrust: [THRUST * spin, 0.0],
                torque: [TORQUE, 0.0],
                limits: MotorLimits {
                    max_velocity: MAX_SPIN,
                    acceleration: Some(6000.0),
                    ..Default::default()
                },
                max_torque: TORQUE * MAX_SPIN * MAX_SPIN,
                air: None,
            },
        )?);
    }
    let copter = world.devices.copters.insert(
        &world.scene,
        &world.devices.propellers,
        CopterSpec {
            body,
            frame: Transform::IDENTITY,
            propellers: rotors,
            limits: CopterLimits {
                max_tilt: 0.7,
                max_speed: 8.0,
                max_climb: 6.0,
                velocity_gain: 5.0,
                position_gain: 3.0,
                attitude_frequency: 16.0,
                ..Default::default()
            },
        },
    )?;
    Ok(Drone { body, copter })
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.6)?;
    let drones = formation(0)
        .into_iter()
        .map(|at| insert_drone(&mut world, at))
        .collect::<Result<Vec<_>>>()?;
    let mut swarm = Swarm {
        world,
        drones,
        transits: plan()?,
        time: 0.0,
        closest: [f64::INFINITY; LEGS],
        touches: 0,
        tracking: 0.0,
    };
    for _ in 0..60 {
        swarm.advance()?;
    }
    swarm.time = 0.0;
    swarm.tracking = 0.0;
    swarm.closest = [f64::INFINITY; LEGS];
    Ok(Box::new(swarm))
}

impl Swarm {
    /// Transit of time `t` and the time since it began.
    fn leg(t: f64) -> (usize, f64) {
        let k = ((t - FIRST) / (TRANSIT + HOLD)).max(0.0) as usize;
        let k = k.min(LEGS - 1);
        (k, t - FIRST - k as f64 * (TRANSIT + HOLD))
    }

    /// Colour of every drone, from its height in the cube.
    fn colours(&self) -> Vec<Color32> {
        let heights: Vec<f64> = self.transits[0]
            .segments
            .iter()
            .map(|s| s.sample(TRANSIT).map_or(0.0, |r| r.position.y))
            .collect();
        let middle = heights.iter().sum::<f64>() / heights.len() as f64;
        heights
            .iter()
            .map(|y| COLOURS[((y - middle) / (1.45 * SPACING) + 1.0).round() as usize % 3])
            .collect()
    }

    /// Camera that turns slowly and moves in or out with the size of the formation.
    fn film(&self) -> crate::render::draw::Camera {
        let view = SPEC.view.at(self.time);
        let (k, since) = Self::leg(self.time);
        let [from, to] = [k, k + 1].map(|k| framing(k, view.yaw, view.pitch));
        let u = ease(since / TRANSIT);
        crate::render::draw::Camera {
            target: from.0.lerp(to.0, u),
            distance: from.1 + (to.1 - from.1) * u,
            ..view
        }
    }

    /// Links between neighbours once the formation stands.
    fn draw_links(&self, canvas: &mut Canvas) {
        let (k, since) = Self::leg(self.time);
        let mut shown = ease((since - TRANSIT) / FADE);
        if k + 1 < LEGS {
            shown = shown.min(ease((TRANSIT + HOLD - since) / FADE));
        }
        if shown <= 0.0 {
            return;
        }
        let at = self.positions();
        let slots = &self.transits[k].slots;
        let holder = |slot: usize| slots.iter().position(|&s| s == slot).map(|i| at[i]);
        let colour = palette::mix(palette::IVORY, palette::VIOLET, shown);
        for pair in links(k + 1) {
            if let [Some(a), Some(b)] = pair.map(holder) {
                canvas.rod(a, b, 0.022 * shown, 8, colour);
            }
        }
    }

    fn positions(&self) -> Vec<Vec3> {
        self.drones
            .iter()
            .map(|d| {
                self.world
                    .scene
                    .body_pose(d.body)
                    .map_or(Vec3::NAN, |p| p.position)
            })
            .collect()
    }

    fn advance(&mut self) -> Result<()> {
        let (k, since) = Self::leg(self.time);
        let wanted = self.transits[k]
            .segments
            .iter()
            .map(|s| s.sample(since))
            .collect::<std::result::Result<Vec<FlightReference>, _>>()?;
        for (drone, r) in self.drones.iter().zip(&wanted) {
            self.world.devices.copters.command(
                drone.copter,
                CopterCommand::Trajectory {
                    position: r.position,
                    velocity: r.velocity,
                    acceleration: r.acceleration,
                    heading: Vec3::X,
                },
            )?;
        }
        self.world.step(DT)?;
        self.time += DT;
        let at = self.positions();
        self.closest[k] = self.closest[k].min(closest_pair(&at));
        self.touches += self
            .world
            .contact_pairs()
            .iter()
            .filter(|p| {
                p.bodies
                    .iter()
                    .all(|b| self.drones.iter().any(|d| Some(d.body) == *b))
            })
            .count();
        for (p, r) in at.iter().zip(&wanted) {
            self.tracking = self.tracking.max(p.distance(r.position));
        }
        Ok(())
    }
}

/// Trail that ends `behind` a drone at `from`, getting thinner and paler on the way.
fn trail(canvas: &mut Canvas, from: Vec3, behind: Vec3, colour: Color32) {
    const PIECES: usize = 8;
    for i in 0..PIECES {
        let [near, middle, far] = [0.0, 0.5, 1.0].map(|part| (i as f64 + part) / PIECES as f64);
        canvas.cylinder(
            from - behind * far,
            from - behind * near,
            0.014 * (1.0 - middle),
            palette::mix(colour, palette::IVORY, middle),
        );
    }
}

impl Scene for Swarm {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.advance()?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::ROBOT);
        let (k, since) = Self::leg(self.time);
        for (drone, colour) in self.drones.iter().zip(self.colours()) {
            let Ok(pose) = self.world.scene.body_pose(drone.body) else {
                continue;
            };
            canvas
                .triangles
                .extend(drone_asset::beacon(pose, 1.35 * ARM, 1.35 * ROTOR, colour));
            let belly = pose.transform_point(Vec3::Z * -0.09);
            if since < TRANSIT && since > 0.0 {
                let v = self
                    .world
                    .scene
                    .body_velocity(drone.body)
                    .map_or(Vec3::ZERO, |v| v.linear);
                if v.length() > 0.2 {
                    trail(canvas, belly, v * TRAIL.min(since / 3.0), colour);
                }
            }
        }
        self.draw_links(canvas);
        canvas.camera = Some(self.film());
        let name = ["cube", "double helix", "sphere", "wave"][k];
        let bound = self.transits[k].spacing / SQRT_2;
        canvas.text(format!("flying to          {name}"));
        canvas.text(format!(
            "closest pair       {:5.2} m",
            closest_pair(&self.positions())
        ));
        canvas.text(format!(
            "closest this leg   {:5.2} m   guaranteed {bound:5.2} m",
            self.closest[k]
        ));
        canvas.text(format!(
            "drone width        {:5.2} m",
            2.0 * (ARM * SQRT_2 + ROTOR)
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let margin = self
            .transits
            .iter()
            .zip(self.closest)
            .map(|(t, c)| c + 2.0 * self.tracking - t.spacing / SQRT_2)
            .fold(f64::INFINITY, f64::min);
        let closest = self.closest.iter().copied().fold(f64::INFINITY, f64::min);
        let (k, since) = Self::leg(self.time);
        let error = self
            .positions()
            .iter()
            .zip(&self.transits[k].segments)
            .map(|(p, s)| s.sample(since).map_or(f64::NAN, |r| p.distance(r.position)))
            .fold(0.0, f64::max);
        vec![
            Check::at_least(
                "closest pair over spacing / sqrt 2, with tracking error",
                margin,
                0.0,
                "m",
            ),
            Check::at_least("closest pair", closest, 2.0 * (ARM * SQRT_2 + ROTOR), "m"),
            Check::at_most("contacts between drones", self.touches as f64, 0.0, ""),
            Check::at_most("worst tracking error", self.tracking, 0.3, "m"),
            Check::at_most("last formation error", error, 0.03, "m"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assignment_matches_exhaustive_search() {
        let point = |i: usize, s: f64| {
            let a = (i as f64 + s) * 2.399;
            Vec3::new(a.sin(), (1.7 * a).cos(), (0.6 * a).sin()) * 3.0
        };
        let cost: Vec<Vec<f64>> = (0..6)
            .map(|i| {
                (0..6)
                    .map(|j| point(i, 0.0).distance_squared(point(j, 9.3)))
                    .collect()
            })
            .collect();
        fn best(cost: &[Vec<f64>], row: usize, used: &mut Vec<bool>) -> f64 {
            if row == cost.len() {
                return 0.0;
            }
            let mut least = f64::INFINITY;
            for j in 0..cost.len() {
                if !used[j] {
                    used[j] = true;
                    least = least.min(cost[row][j] + best(cost, row + 1, used));
                    used[j] = false;
                }
            }
            least
        }
        let goal = assign(&cost);
        let mut seen = goal.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..6).collect::<Vec<_>>());
        let total: f64 = goal.iter().enumerate().map(|(i, &j)| cost[i][j]).sum();
        assert!((total - best(&cost, 0, &mut vec![false; 6])).abs() < 1e-9);
    }

    #[test]
    fn links_join_every_place_of_a_formation() {
        for (k, count) in [(1, 24), (2, 25), (4, 42)] {
            assert_eq!(links(k).len(), count);
        }
        let sphere = links(3);
        assert!((0..COUNT).all(|i| sphere.iter().any(|pair| pair.contains(&i))));
    }

    #[test]
    fn straight_flights_keep_the_guaranteed_distance() {
        for transit in plan().unwrap() {
            for i in 0..=100 {
                let t = TRANSIT * f64::from(i) / 100.0;
                let at: Vec<Vec3> = transit
                    .segments
                    .iter()
                    .map(|s| s.sample(t).unwrap().position)
                    .collect();
                assert!(closest_pair(&at) >= transit.spacing / SQRT_2 - 1e-9);
            }
        }
    }
}
