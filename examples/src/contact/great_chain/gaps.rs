//! Looks after the parts that are only drawn: how close anything that moves comes to them.

use super::kit::Kit;
use crate::harness::prelude::*;
use molla_geometry::gjk::{GjkResult, gjk};
use molla_sim::ShapeGeometry;
use std::collections::BTreeMap;

/// Pairs farther apart than this are not measured (m).
const FAR: f64 = 0.03;

/// One box, ball or straight rod of a stage where it is now.
pub struct Solid {
    pub body: BodyHandle,
    pub shape: ShapeGeometry,
    pub pose: Transform,
    /// Radius of a ball about its middle that holds it (m).
    pub reach: f64,
    /// Whether bodies are held up by it, and not only its picture is there.
    pub solid: bool,
    /// Bodies that belong on it: an axle in a lever, a string on its ball.
    pub bears: Vec<BodyHandle>,
    pub name: String,
}

/// The least distance of every pair so far, and when that was (m, s).
#[derive(Default)]
pub struct Gaps {
    least: BTreeMap<(usize, usize), (f64, f64)>,
    names: Vec<String>,
}

impl Gaps {
    /// Measures what moves against what is only drawn after the step that ended at `time` (s).
    pub fn watch(&mut self, kits: &[&Kit], world: &RigidWorld, time: f64) -> Result<()> {
        use molla_sim::runtime::BodyKind;
        let parts: Vec<Solid> = kits.iter().flat_map(|k| k.solids(world)).collect();
        if self.names.is_empty() {
            self.names = parts.iter().map(|p| p.name.clone()).collect();
        }
        let moves: Vec<bool> = parts
            .iter()
            .map(|p| {
                let body = world.scene.body(p.body);
                body.is_some_and(|b| b.kind != BodyKind::Fixed)
            })
            .collect();
        for (i, a) in parts.iter().enumerate() {
            for (j, b) in parts.iter().enumerate().skip(i + 1) {
                let apart = a.body != b.body && (moves[i] || moves[j]) && !(a.solid && b.solid);
                if !apart || a.bears.contains(&b.body) || b.bears.contains(&a.body) {
                    continue;
                }
                let away = (a.pose.position - b.pose.position).length() - a.reach - b.reach;
                if away > FAR {
                    continue;
                }
                let gap = match gjk(a.shape, &a.pose, b.shape, &b.pose) {
                    GjkResult::Disjoint(d) => d.distance,
                    GjkResult::Overlap(_) => 0.0,
                };
                let least = self.least.entry((i, j)).or_insert((f64::INFINITY, time));
                if gap < least.0 {
                    *least = (gap, time);
                }
            }
        }
        Ok(())
    }

    /// Prints what came closer than a centimetre in the run called `what`.
    pub fn tell(&self, what: &str) {
        for (gap, time, [a, b]) in self.closer(0.01) {
            println!(
                "GAP {what}, {:.1} mm at {time:.2} s: {a} and {b}",
                1e3 * gap
            );
        }
    }

    /// Pairs that came closer than `gap` (m): the distance, when, and both parts.
    pub fn closer(&self, gap: f64) -> Vec<(f64, f64, [&str; 2])> {
        let near = self.least.iter().filter(|(_, least)| least.0 < gap);
        near.map(|(&(i, j), &(gap, time))| (gap, time, [&*self.names[i], &*self.names[j]]))
            .collect()
    }
}
