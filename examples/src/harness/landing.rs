//! How boxes land on the ground plane y = 0, corner by corner, against the contact law.

use super::Result;
use super::checks::Check;
use super::rigid;
use molla_math::{Transform, Vec3};
use molla_sim::runtime::{BodyHandle, BodyKind};
use molla_solvers::rigid_world::RigidWorld;
use std::collections::{HashMap, HashSet};

/// Closing speed over which the solver stops a new contact with an impact (m/s).
const ONSET: f64 = 0.2;

/// Spring and damper of one contact point: stiffness (N/m) and damping (N s/m).
#[derive(Clone, Copy, Debug)]
pub struct Compliance {
    pub stiffness: f64,
    pub damping: f64,
}

impl Compliance {
    /// Deepest point of a spring and damper that stops `mass` closing at `speed`.
    pub fn peak(self, speed: f64, mass: f64) -> f64 {
        let rate = (self.stiffness / mass).sqrt();
        let ratio = self.damping / (2.0 * (self.stiffness * mass).sqrt());
        let root = (1.0 - ratio * ratio).abs().sqrt();
        let delay = if root < 1e-6 {
            1.0
        } else if ratio < 1.0 {
            ratio.acos() / root
        } else {
            ratio.acosh() / root
        };
        speed / rate * (-ratio * delay).exp()
    }
}

/// Mass that a push along `normal` at `arm` from the centre of a free body has to move.
pub fn effective_mass(pose: Transform, mass: f64, inertia: Vec3, arm: Vec3, normal: Vec3) -> f64 {
    let turn = pose.rotation.inverse() * arm.cross(normal);
    1.0 / (1.0 / mass + (turn * turn / inertia).element_sum())
}

/// A corner under the ground plane.
#[derive(Clone, Copy)]
struct Landing {
    /// Closing speed when it went under, and the largest since the solver met the contact (m/s).
    touch: f64,
    left: Option<f64>,
    /// Nothing but the ground has touched the box since the corner went under.
    free: bool,
}

/// Follows every corner of equal boxes, once per solver substep.
pub struct Landings {
    half: Vec3,
    mass: f64,
    inertia: Vec3,
    law: Compliance,
    corners: HashMap<BodyHandle, [Option<Landing>; 8]>,
    /// Depth of the lowest corner of each box after the last step (m).
    depth: HashMap<BodyHandle, f64>,
    /// Landings faster than `ONSET`, free or loaded.
    count: usize,
    /// Those of boxes that touch only the ground.
    free: usize,
    /// Largest closing speed of a freely landing corner after the substep that met it (m/s), and
    /// how many of them kept more than `ONSET`.
    closing: f64,
    unstopped: usize,
    /// Largest depth of a free landing over its limit.
    worst: f64,
    /// Lowest point of any moving body, free or loaded, over all substeps (m).
    lowest: f64,
    /// Largest difference between a contact's depth and the lowest corner's (m).
    mismatch: f64,
}

impl Landings {
    pub fn new(half: Vec3, mass: f64, inertia: Vec3, law: Compliance) -> Self {
        Self {
            half,
            mass,
            inertia,
            law,
            corners: HashMap::new(),
            depth: HashMap::new(),
            count: 0,
            free: 0,
            closing: 0.0,
            unstopped: 0,
            worst: 0.0,
            lowest: f64::INFINITY,
            mismatch: 0.0,
        }
    }

    fn arms(&self, pose: Transform) -> [Vec3; 8] {
        std::array::from_fn(|i| {
            let sign = |bit: usize| if i >> bit & 1 == 0 { -1.0 } else { 1.0 };
            pose.rotation * (self.half * Vec3::new(sign(0), sign(1), sign(2)))
        })
    }

    /// Deepest a corner may go: a substep until the contact is found and one until it acts, the
    /// spring and damper at the speed left then, and the sink under the whole weight.
    fn limit(&self, landing: Landing, mass: f64, dt: f64) -> f64 {
        let left = landing.left.unwrap_or(landing.touch);
        let rest = self.mass * 9.81 / self.law.stiffness;
        (landing.touch + left) * dt + self.law.peak(left, mass) + rest
    }

    /// Count a landing at the speed `touch` that closes at `left` after the next substep.
    fn judge(&mut self, touch: f64, left: f64, free: bool) {
        if touch > ONSET {
            self.count += 1;
            self.free += usize::from(free);
            self.unstopped += usize::from(left > ONSET);
        }
    }

    /// Record one solver substep of length `dt`; `held` tells whether a joint holds the box.
    pub fn follow(
        &mut self,
        world: &RigidWorld,
        boxes: &[BodyHandle],
        dt: f64,
        held: impl Fn(BodyHandle) -> bool,
    ) -> Result<()> {
        let fixed = |b: BodyHandle| {
            let body = world.scene.body(b);
            body.is_some_and(|b| b.kind == BodyKind::Fixed)
        };
        self.lowest = self.lowest.min(rigid::clearance(world)?);
        let mut ground: HashMap<BodyHandle, f64> = HashMap::new();
        let mut touched: HashSet<BodyHandle> = HashSet::new();
        for pair in world.contact_pairs() {
            let [Some(a), Some(b)] = pair.bodies else {
                continue;
            };
            for (body, other) in [(a, b), (b, a)] {
                if fixed(other) {
                    let depth = pair.points.iter().map(|c| c.penetration);
                    ground.insert(body, depth.fold(0.0, f64::max));
                } else if pair.points.iter().any(|c| c.normal_force > 0.0) {
                    touched.insert(body);
                }
            }
        }
        for &body in boxes {
            let pose = world.scene.body_pose(body)?;
            let velocity = world.scene.body_velocity(body)?;
            let before = self.depth.get(&body).copied().unwrap_or(0.0);
            if before > 0.0 && !world.is_sleeping(body) {
                let seen = ground.get(&body).copied().unwrap_or(0.0);
                self.mismatch = self.mismatch.max((seen - before).abs());
            }
            let loaded = touched.contains(&body) || held(body);
            let mut corners = self.corners.get(&body).copied().unwrap_or([None; 8]);
            let mut low = 0.0f64;
            for (corner, arm) in corners.iter_mut().zip(self.arms(pose)) {
                let depth = -(pose.position.y + arm.y);
                low = low.max(depth);
                let closing = -(velocity.linear + velocity.angular.cross(arm)).y;
                if depth <= 0.0 {
                    if let Some(landing) = corner.take()
                        && landing.left.is_none()
                    {
                        self.judge(landing.touch, closing, landing.free && !loaded);
                    }
                    continue;
                }
                let landing = match corner {
                    None => corner.insert(Landing {
                        touch: closing.max(0.0),
                        left: None,
                        free: !loaded,
                    }),
                    Some(landing) => {
                        landing.free &= !loaded;
                        if landing.left.is_none() {
                            self.judge(landing.touch, closing, landing.free);
                        }
                        landing.left = Some(landing.left.unwrap_or(0.0).max(closing));
                        landing
                    }
                };
                if !landing.free {
                    continue;
                }
                self.closing = self.closing.max(landing.left.unwrap_or(0.0));
                let mass = effective_mass(pose, self.mass, self.inertia, arm, Vec3::Y);
                let limit = self.limit(*landing, mass, dt);
                self.worst = self.worst.max(depth / limit);
            }
            self.corners.insert(body, corners);
            self.depth.insert(body, low);
        }
        Ok(())
    }

    /// Lowest point of any moving body so far, once a substep has been recorded (m).
    pub fn clearance(&self) -> Option<f64> {
        self.lowest.is_finite().then_some(self.lowest)
    }

    pub fn text(&self) -> String {
        let stopped = self.count - self.unstopped;
        format!("hard landings stopped  {stopped:4} of {}", self.count)
    }

    /// At least `landings` corners have to land, `free` of them on boxes touching only the
    /// ground; the checks of free boxes are left out when `free` is zero.
    pub fn checks(&self, landings: usize, free: usize) -> Vec<Check> {
        let mut checks = vec![
            Check::at_least("corner landings", self.count as f64, landings as f64, ""),
            Check::at_most("landings not stopped", self.unstopped as f64, 0.0, ""),
            Check::at_most(
                "contact depth off the lowest corner",
                self.mismatch * 1e3,
                1e-3,
                "mm",
            ),
        ];
        if free > 0 {
            checks.extend([
                Check::at_least("free corner landings", self.free as f64, free as f64, ""),
                Check::at_most("closing speed left in contact", self.closing, ONSET, "m/s"),
                Check::at_most("landing depth over the predicted", self.worst, 1.0, ""),
            ]);
        }
        checks
    }
}

#[cfg(test)]
mod tests {
    use super::super::checks::{Monitor, Sample};
    use super::*;
    use molla_math::Quat;
    use molla_sim::runtime::ColliderGeometry;

    /// Deepest point of the contact law under the acceleration `pull`, stepped with
    /// semi-implicit Euler from `depth`.
    fn stepped(
        law: Compliance,
        mut speed: f64,
        mass: f64,
        pull: f64,
        mut depth: f64,
        dt: f64,
    ) -> f64 {
        let mut best = depth;
        while speed > 0.0 {
            let force = law.stiffness * depth + law.damping * speed;
            speed += (pull - force / mass) * dt;
            depth += speed * dt;
            best = best.max(depth);
        }
        best
    }

    #[test]
    fn peak_matches_the_finely_stepped_law() {
        let speed = 4.0;
        for (stiffness, damping) in [(1e5, 0.0), (1e5, 1e3), (1e5, 2e3), (1e6, 3e4)] {
            let law = Compliance { stiffness, damping };
            for mass in [0.2, 3.0, 11.0] {
                let fine = stepped(law, speed, mass, 0.0, 0.0, 1e-7);
                let peak = law.peak(speed, mass);
                assert!(
                    (fine / peak - 1.0).abs() < 0.02,
                    "{law:?} {mass} {fine} {peak}"
                );
            }
        }
    }

    #[test]
    fn late_substeps_stay_within_the_detection_term() {
        let law = Compliance {
            stiffness: 1e5,
            damping: 1e3,
        };
        for (mass, dt) in [(0.8, 1.0 / 420.0), (3.0, 1.0 / 720.0), (11.0, 1.0 / 720.0)] {
            let limit = 4.0 * dt + law.peak(4.0, mass) + mass * 9.81 / law.stiffness;
            for start in 0..=10 {
                let depth = 4.0 * dt * start as f64 / 10.0;
                assert!(
                    stepped(law, 4.0, mass, 9.81, depth, dt) < limit,
                    "{mass} {start}"
                );
            }
        }
    }

    /// A box turned by `turn`, dropped on a slab with its top at `floor`, as free or `held`.
    fn drop_box(turn: Quat, floor: f64, held: bool) -> Landings {
        let half = Vec3::new(0.16, 0.14, 0.24);
        let (mass, dt) = (11.0, 1.0 / 720.0);
        let inertia = rigid::box_inertia(mass, half);
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 1;
        let slab = Transform::from_translation(Vec3::Y * (floor - 0.5));
        let ground = rigid::fixed(&mut world, slab).unwrap();
        let shape = ColliderGeometry::Cuboid {
            half_extents: Vec3::new(5.0, 0.5, 5.0),
        };
        rigid::collider(&mut world, ground, shape, 0.6, 0.0).unwrap();
        let pose = Transform::new(Vec3::Y * 0.8, turn);
        let body = rigid::body(&mut world, pose, mass, inertia).unwrap();
        let shape = ColliderGeometry::Cuboid { half_extents: half };
        rigid::collider(&mut world, body, shape, 0.6, 0.0).unwrap();
        let law = rigid::compliance(&world, body);
        let mut landings = Landings::new(half, mass, inertia, law);
        for _ in 0..720 {
            world.step(dt).unwrap();
            landings.follow(&world, &[body], dt, |_| held).unwrap();
        }
        landings
    }

    #[test]
    fn the_contact_of_a_dropped_box_is_its_lowest_corner() {
        let turn = Quat::from_rotation_x(0.6) * Quat::from_rotation_z(0.5);
        let checks = drop_box(turn, 0.0, false).checks(4, 0);
        assert!(checks[0].pass() && checks[2].pass(), "{checks:?}");
    }

    #[test]
    fn a_late_contact_fails_the_checks() {
        let turn = Quat::from_rotation_x(0.6) * Quat::from_rotation_z(0.5);
        let checks = drop_box(turn, -0.05, false).checks(4, 4);
        let failed: Vec<_> = checks.iter().map(|c| !c.pass()).collect();
        assert_eq!(failed, [false, true, true, false, true, true], "{checks:?}");
    }

    #[test]
    fn both_edges_of_a_dropped_box_are_stopped() {
        let checks = drop_box(Quat::from_rotation_x(0.5), 0.0, false).checks(4, 4);
        assert!(checks.iter().all(|c| c.pass()), "{checks:?}");
    }

    #[test]
    fn a_held_box_has_to_be_stopped_too() {
        let turn = Quat::from_rotation_x(0.6) * Quat::from_rotation_z(0.5);
        let checks = drop_box(turn, -0.05, true).checks(4, 0);
        assert!(checks[0].pass() && !checks[1].pass(), "{checks:?}");
    }

    #[test]
    fn a_box_pushed_in_by_its_load_fails_the_depth_check() {
        let half = Vec3::splat(0.2);
        let (mass, load, dt) = (10.0, 2000.0, 1.0 / 720.0);
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 1;
        rigid::ground(&mut world, 0.6).unwrap();
        let mut stack = Vec::new();
        for (mass, y) in [(mass, 0.2), (load, 0.6)] {
            let pose = Transform::from_translation(Vec3::Y * y);
            let inertia = rigid::box_inertia(mass, half);
            let body = rigid::body(&mut world, pose, mass, inertia).unwrap();
            let shape = ColliderGeometry::Cuboid { half_extents: half };
            rigid::collider(&mut world, body, shape, 0.6, 0.0).unwrap();
            stack.push(body);
        }
        let law = rigid::compliance(&world, stack[0]);
        let mut landings = Landings::new(half, mass, rigid::box_inertia(mass, half), law);
        for _ in 0..360 {
            world.step(dt).unwrap();
            landings.follow(&world, &stack[..1], dt, |_| false).unwrap();
        }
        let mut monitor = Monitor::default();
        monitor.record(&Sample {
            finite: true,
            energy: None,
            clearance: landings.clearance(),
        });
        let checks = monitor.checks();
        let depth = checks.iter().find(|c| c.name.starts_with("lowest point"));
        assert!(!depth.unwrap().pass(), "{checks:?}");
    }
}
