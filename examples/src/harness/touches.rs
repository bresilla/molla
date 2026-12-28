//! Which part of a chain of parts sets off which, as it really happened in a run.

use super::Result;
use molla_math::Transform;
use molla_sim::runtime::BodyHandle;
use molla_solvers::rigid_world::RigidWorld;
use std::collections::BTreeMap;

/// Time (s) in which the parts settle after they were built: what touches within it is what a part
/// rests on, and a move of less than [`NEAR`] within it is no start.
const RESTS: f64 = 0.1;
/// A part has left its place when a point up to [`REACH`] from its origin is this far away (m).
const NEAR: f64 = 0.001;
/// A part lies still below this speed (m/s) of any point up to [`REACH`] (m) from its origin.
const STILL: f64 = 0.05;
const REACH: f64 = 0.1;
/// Stands for every body without a name.
const OTHER: &str = "something without a name";

/// One line of the list of what has to happen, in the order of time.
#[derive(Clone, Debug, PartialEq)]
pub enum Link {
    /// This part moves from the first moment.
    Starts(String),
    /// The second part lies still until the first one touches it, and nothing else has touched it before.
    Hits(String, String),
    /// The second part lies still, touched by nothing new, until the first one moves or is on.
    After(String, String),
    /// A state changes to on or off.
    Turns(String, bool),
    /// The two parts rest on each other, even if they first touch later: that touch sets nothing off.
    Rests(String, String),
}

impl Link {
    pub fn starts(part: &str) -> Self {
        Self::Starts(part.into())
    }

    pub fn hits(from: &str, to: &str) -> Self {
        Self::Hits(from.into(), to.into())
    }

    pub fn after(from: &str, to: &str) -> Self {
        Self::After(from.into(), to.into())
    }

    pub fn rests(a: &str, b: &str) -> Self {
        Self::Rests(a.into(), b.into())
    }

    pub fn turns(state: &str, on: bool) -> Self {
        Self::Turns(state.into(), on)
    }
}

/// Watches a run after every step. Several bodies may share a name; they are one part then,
/// and their touches among each other do not count.
#[derive(Default)]
pub struct Touches {
    names: BTreeMap<BodyHandle, String>,
    /// First touch of each two parts, sorted by name.
    touched: BTreeMap<[String; 2], f64>,
    moved: BTreeMap<String, f64>,
    /// Where each body stood at the start, and once it had settled.
    places: BTreeMap<BodyHandle, Transform>,
    /// When a part first moved while the parts settled, and the farthest it went.
    early: BTreeMap<String, f64>,
    settled: Option<BTreeMap<String, f64>>,
    states: BTreeMap<String, bool>,
    changes: Vec<(f64, String, bool)>,
}

impl Touches {
    pub fn name(&mut self, body: BodyHandle, name: impl Into<String>) {
        self.names.insert(body, name.into());
    }

    /// Reads touches and speeds of the named bodies after the step that ended at `time` (s), before
    /// anybody sets a pose or a velocity.
    pub fn watch(&mut self, world: &RigidWorld, time: f64) -> Result<()> {
        if !world.contacts_are_current() {
            return Err("a body was moved after the step, so its touches are lost".into());
        }
        for pair in world.contact_pairs() {
            if pair.points.iter().all(|p| p.normal_impulse <= 0.0) {
                continue;
            }
            let [a, b] = pair.bodies.map(|body| {
                let name = body.and_then(|body| self.names.get(&body));
                name.map_or(OTHER, String::as_str).to_owned()
            });
            self.touch(&a, &b, time);
        }
        let settling = time <= RESTS;
        let mut far: BTreeMap<String, f64> = BTreeMap::new();
        for (&body, name) in &self.names {
            let pose = world.scene.body_pose(body)?;
            let speed = world.scene.body_velocity(body)?;
            let fast = speed.linear.length() + REACH * speed.angular.length() > STILL;
            let place = *self.places.entry(body).or_insert(pose);
            let turn = (pose.rotation * place.rotation.conjugate()).normalize();
            let angle = 2.0 * turn.w.abs().min(1.0).acos();
            let way = pose.position.distance(place.position) + REACH * angle;
            let most = far.entry(name.clone()).or_default();
            *most = most.max(way);
            if settling && fast {
                self.early.entry(name.clone()).or_insert(time);
            } else if !settling && (fast || self.settled.is_some() && way > NEAR) {
                self.moved.entry(name.clone()).or_insert(time);
            }
        }
        if !settling && self.settled.is_none() {
            for (name, &way) in &far {
                if way > NEAR {
                    let start = self.early.get(name).copied().unwrap_or(time);
                    self.moved.insert(name.clone(), start);
                }
            }
            for (&body, place) in &mut self.places {
                *place = world.scene.body_pose(body)?;
            }
            self.settled = Some(far);
        }
        Ok(())
    }

    /// Notes a touch that the rigid world does not know, such as that of a cloth.
    pub fn touch(&mut self, a: &str, b: &str, time: f64) {
        if a != b {
            let pair = if a < b { [a, b] } else { [b, a] };
            self.touched.entry(pair.map(str::to_owned)).or_insert(time);
        }
    }

    /// Notes whether a switch, a circuit or a break is on; every change counts. Off at first.
    pub fn state(&mut self, name: &str, on: bool, time: f64) {
        if self.states.insert(name.to_owned(), on).unwrap_or(false) != on {
            self.changes.push((time, name.to_owned(), on));
        }
    }

    /// First touches of `part`, in the order of time, without what it rests on.
    pub fn touches_of(&self, part: &str) -> Vec<(f64, &str)> {
        let mut found: Vec<(f64, &str)> = self
            .touched
            .iter()
            .filter(|&(_, &time)| time > RESTS)
            .filter_map(|([a, b], &time)| match part {
                _ if a == part => Some((time, b.as_str())),
                _ if b == part => Some((time, a.as_str())),
                _ => None,
            })
            .collect();
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        found
    }

    /// When `name` first moved or was first on.
    fn begins(&self, name: &str) -> Option<f64> {
        let on = self.changes.iter().find(|c| c.1 == name && c.2);
        self.moved.get(name).copied().or(on.map(|c| c.0))
    }

    /// Everything in which the run differs from `list`; empty if it went as listed.
    pub fn faults(&self, list: &[Link]) -> Vec<String> {
        let mut faults = Vec::new();
        // Of several first touches in one step the one by `from` counts, unless another part that
        // touches in the same step was already on its way; see [`Self::ties`].
        let first = |part: &str, from: &str| {
            let rests = |by: &str| {
                list.iter().any(|link| match link {
                    Link::Rests(a, b) => (a == part && b == by) || (a == by && b == part),
                    _ => false,
                })
            };
            let mut new = self.touches_of(part);
            new.retain(|(_, by)| !rests(by));
            let begin = new.first()?.0;
            new.retain(|&(time, _)| time == begin);
            let on_its_way = |by: &str| self.begins(by).is_some_and(|start| start < begin);
            let other = new.iter().find(|(_, by)| *by != from && on_its_way(by));
            let named = new.iter().find(|(_, by)| *by == from);
            other.or(named).or(new.first()).copied()
        };
        let mut last = (0.0, "the start".to_owned());
        let mut turned: BTreeMap<&str, usize> = BTreeMap::new();
        for link in list {
            let (time, what) = match link {
                Link::Rests(..) => continue,
                Link::Starts(part) => {
                    let start = self.begins(part).filter(|&time| time <= 1.1 * RESTS);
                    (start, format!("{part} starts"))
                }
                Link::Turns(state, on) => {
                    let count = turned.entry(state).or_default();
                    let change = self.changes.iter().filter(|c| c.1 == *state).nth(*count);
                    *count += 1;
                    let what = format!("{state} {}", if *on { "on" } else { "off" });
                    (change.filter(|c| c.2 == *on).map(|c| c.0), what)
                }
                Link::Hits(from, to) => {
                    let first = first(to, from);
                    let hit = first.filter(|(_, by)| by == from).map(|(time, _)| time);
                    if let (None, Some((time, by))) = (hit, first) {
                        faults.push(format!("{to} is first touched by {by}, {time:.3} s"));
                    }
                    self.waits(to, hit, &mut faults);
                    (hit, format!("{from} hits {to}"))
                }
                Link::After(from, to) => {
                    let freed = self.begins(from);
                    self.waits(to, freed, &mut faults);
                    let goes = self.begins(to);
                    let before = first(to, from);
                    if let (Some((time, by)), Some(goes)) = (before, goes)
                        && time < goes
                        && by != from
                    {
                        faults.push(format!("{by} touches {to} before it goes, {time:.3} s"));
                    }
                    (freed.and(goes), format!("{to} goes after {from}"))
                }
            };
            match time {
                None => faults.push(format!("missing: {what}")),
                Some(time) if time < last.0 => {
                    faults.push(format!("{what}, {time:.3} s, comes before {}", last.1));
                }
                Some(time) => last = (time, what),
            }
        }
        for (state, count) in turned {
            let changes = self.changes.iter().filter(|c| c.1 == state).count();
            if changes != count {
                faults.push(format!("{state} changes {changes} times, not {count}"));
            }
        }
        faults
    }

    /// First touches of a part by several others in one step, for every part that `list` says is hit.
    pub fn ties(&self, list: &[Link]) -> Vec<String> {
        let mut ties = Vec::new();
        for link in list {
            let Link::Hits(_, to) = link else { continue };
            let touches = self.touches_of(to);
            let Some(&(begin, _)) = touches.first() else {
                continue;
            };
            let by: Vec<&str> = touches
                .iter()
                .filter(|(time, _)| *time == begin)
                .map(|(_, by)| *by)
                .collect();
            if by.len() > 1 {
                ties.push(format!(
                    "{to} is touched in one step by {}, {begin:.3} s",
                    by.join(" and ")
                ));
            }
        }
        ties
    }

    /// Adds a fault if `part` moves or is on before `cause`.
    fn waits(&self, part: &str, cause: Option<f64>, faults: &mut Vec<String>) {
        if let (Some(cause), Some(moved)) = (cause, self.begins(part))
            && moved < cause
        {
            faults.push(format!("{part} goes by itself, {moved:.3} s"));
        }
    }

    /// First touches and changes of state in the order of time, one line each.
    pub fn story(&self) -> String {
        let mut lines: Vec<(f64, String)> = Vec::new();
        for ([a, b], &time) in &self.touched {
            let word = if time > RESTS { "touches" } else { "rests on" };
            lines.push((time, format!("{a} {word} {b}")));
        }
        for (part, &time) in &self.moved {
            lines.push((time, format!("{part} moves")));
        }
        for (time, state, on) in &self.changes {
            lines.push((*time, format!("{state} {}", if *on { "on" } else { "off" })));
        }
        for (part, way) in self.settled.iter().flatten() {
            if *way > 0.0 {
                lines.push((RESTS, format!("{part} has settled by {:.3} mm", 1e3 * way)));
            }
        }
        lines.sort_by(|a, b| a.0.total_cmp(&b.0));
        lines
            .iter()
            .map(|(time, line)| format!("{time:8.3}  {line}\n"))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three parts in a row: the first starts, the second and third are hit, a switch goes on.
    fn seen(hit: f64, moves: f64) -> Touches {
        let mut seen = Touches::default();
        seen.moved.insert("a".into(), 0.003);
        seen.touch("floor", "b", 0.003);
        seen.touch("a", "b", 0.5);
        seen.moved.insert("b".into(), 0.5);
        seen.touch("c", "b", hit);
        seen.moved.insert("c".into(), moves);
        seen.state("switch", false, 0.003);
        seen.state("switch", true, 1.0);
        seen
    }

    fn list() -> Vec<Link> {
        vec![
            Link::starts("a"),
            Link::hits("a", "b"),
            Link::hits("b", "c"),
            Link::turns("switch", true),
        ]
    }

    #[test]
    fn the_list_fits_a_run_that_went_so() {
        assert_eq!(seen(0.8, 0.8).faults(&list()), Vec::<String>::new());
    }

    #[test]
    fn every_other_way_is_a_fault() {
        assert!(!seen(0.8, 0.7).faults(&list()).is_empty(), "moves too soon");
        assert!(!seen(0.4, 0.4).faults(&list()).is_empty(), "wrong order");
        let mut other = seen(0.8, 0.8);
        other.touch("hand", "c", 0.6);
        assert!(!other.faults(&list()).is_empty(), "touched by another");
        let mut chatters = seen(0.8, 0.8);
        chatters.state("switch", false, 1.1);
        chatters.state("switch", true, 1.2);
        assert!(!chatters.faults(&list()).is_empty(), "switch chatters");
        let early = [Link::turns("switch", true), Link::after("switch", "c")];
        assert!(
            !seen(2.0, 0.9).faults(&early).is_empty(),
            "before the switch"
        );
        let early = [Link::after("c", "switch")];
        assert!(!seen(2.0, 1.5).faults(&early).is_empty(), "on too soon");
    }

    #[test]
    fn two_first_touches_in_one_step_are_no_fault() {
        let mut both = seen(0.8, 0.8);
        both.touch("stop", "c", 0.8);
        assert_eq!(both.faults(&list()), Vec::<String>::new());
        assert_eq!(both.ties(&list()).len(), 1);
        both.moved.insert("stop".into(), 0.7);
        assert!(!both.faults(&list()).is_empty(), "the other was on its way");
    }

    #[test]
    fn a_part_that_settles_late_sets_nothing_off() {
        let mut late = seen(0.8, 0.8);
        late.touch("stop", "c", 0.3);
        assert!(!late.faults(&list()).is_empty());
        let mut list = list();
        list.push(Link::rests("c", "stop"));
        assert_eq!(late.faults(&list), Vec::<String>::new());
        late.moved.insert("c".into(), 0.3);
        assert!(!late.faults(&list).is_empty(), "the stop pushed it");
    }

    /// A block that starts `gap` above the ground, tipped by `lean`, watched for half a second.
    fn put_down(gap: f64, lean: f64) -> Touches {
        use crate::harness::prelude::*;
        let mut world = RigidWorld::new().unwrap();
        rigid::ground(&mut world, 0.5).unwrap();
        let half = Vec3::new(0.02, 0.05, 0.02);
        let turn = Quat::from_rotation_z(lean);
        let low = half.x * lean.sin().abs() + half.y * lean.cos();
        let pose = Transform::new(Vec3::Y * (low + gap), turn);
        let brick = rigid::body(&mut world, pose, 0.2, rigid::box_inertia(0.2, half)).unwrap();
        let shape = ColliderGeometry::Cuboid { half_extents: half };
        rigid::collider(&mut world, brick, shape, 0.5, 0.0).unwrap();
        let mut seen = Touches::default();
        seen.name(brick, "brick");
        for step in 1..=150 {
            world.step(1.0 / 300.0).unwrap();
            seen.watch(&world, f64::from(step) / 300.0).unwrap();
        }
        seen
    }

    /// A pose set between the step and the look is an error, for the touches of the step are gone.
    #[test]
    fn a_body_moved_after_the_step_is_an_error() {
        use crate::harness::prelude::*;
        let mut world = RigidWorld::new().unwrap();
        rigid::ground(&mut world, 0.5).unwrap();
        let pose = Transform::from_translation(Vec3::Y);
        let body = rigid::body(&mut world, pose, 0.2, Vec3::splat(1e-4)).unwrap();
        let mut seen = Touches::default();
        world.step(1.0 / 300.0).unwrap();
        seen.watch(&world, 1.0 / 300.0).unwrap();
        world.scene.set_body_pose(body, pose).unwrap();
        assert!(seen.watch(&world, 2.0 / 300.0).is_err());
    }

    /// A brick that drops 0.3 mm has only settled; one that drops 3 mm, or leans and falls, has moved.
    #[test]
    fn settling_is_short_in_time_and_way() {
        let moved = |gap, lean| {
            let seen = put_down(gap, lean);
            println!("{}", seen.story());
            seen.begins("brick")
        };
        assert_eq!(moved(3e-4, 0.0), None);
        assert!(moved(3e-3, 0.0).is_some());
        assert!(moved(0.0, 0.39).is_some());
    }
}
