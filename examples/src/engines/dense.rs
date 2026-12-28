//! How dense the soil is where wheels and tool press on it, by counting grains.
use super::field::Field;
use super::strip::spacing;
use crate::harness::prelude::*;

/// Share of the room of `inside`, a part of the box from `low` to `high`, that the grains fill,
/// 1 for soil as it was laid.
fn filled(
    grains: &[molla_granular::Particle],
    low: Vec3,
    high: Vec3,
    inside: impl Fn(Vec3) -> bool,
) -> f64 {
    const STEP: f64 = 0.01;
    let within = |p: Vec3| p.cmpge(low).all() && p.cmple(high).all() && inside(p);
    let [nx, ny, nz] = ((high - low) / STEP).to_array().map(|n| n.floor() as usize);
    let mut room = 0usize;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let p = low + (Vec3::new(i as f64, j as f64, k as f64) + 0.5) * STEP;
                room += usize::from(inside(p));
            }
        }
    }
    let places = grains.iter().map(|g| Vec3::from(g.position.map(f64::from)));
    let count = places.filter(|p| within(*p)).count();
    count as f64 * spacing().powi(3) / (room as f64 * STEP.powi(3))
}

impl Field {
    /// Prints how dense the soil is in the first two cells `cell` ahead of the tool, below both
    /// rear tyres, in their ruts 0.6 m and 3 m behind them, and in the floor 0.6 m and 3 m behind
    /// the tool, deeper than its edge.
    pub fn dense(&self, cell: f64) -> Result<()> {
        let grains = &self.soil.grains;
        let two = 2.0 * cell;
        let pose = self.world.scene.body_pose(self.tool.body)?;
        let foot = pose.transform_point(self.tool.foot);
        let mut out = Vec::new();
        if foot.y < self.level - 0.05 {
            let low = Vec3::new(foot.x - 1.2, foot.y - 0.02, -1.0);
            let high = Vec3::new(foot.x + 1.2, self.level - 0.03, 1.0);
            let ahead = self.tool.ahead;
            // the whole depth, then its lower, middle and upper third
            let third = (high.y - low.y) / 3.0;
            let [front, lower, middle, upper] = [[0.0, 3.0], [0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]
                .map(|[from, to]| {
                    let bottom = Vec3::new(low.x, low.y + from * third, low.z);
                    let top = Vec3::new(high.x, low.y + to * third, high.z);
                    filled(grains, bottom, top, |p| {
                        (0.0..two).contains(&ahead(pose.inverse_transform_point(p)))
                    })
                });
            out.push(format!(
                "ahead of the tool {front:.3} (lower third {lower:.3}, middle {middle:.3}, upper {upper:.3})"
            ));
            for back in [0.6, 3.0] {
                let x = foot.x + self.tool.last - back;
                let low = Vec3::new(x - 0.2, foot.y - two - 0.02, -0.3);
                let high = Vec3::new(x + 0.2, foot.y - 0.02, 0.3);
                out.push(format!(
                    "floor {back} m behind {:.3}",
                    filled(grains, low, high, |_| true)
                ));
            }
        }
        let sunk = self.sunk()?;
        for (name, wheel, sunk) in [("left", 2, sunk[2]), ("right", 3, sunk[3])] {
            let hub = self.tractor.vehicle.wheels[wheel].body;
            let hub = self.world.scene.body_pose(hub)?.position;
            let radius = self.tractor.spec.radius;
            for back in [0.0, 0.6, 3.0] {
                let top = match back {
                    0.0 => hub.y - radius,
                    _ => self.level - sunk.max(0.0) - 0.05,
                };
                let (x, half) = (hub.x - back, 0.12);
                let low = Vec3::new(x - half, top - two, hub.z - 0.2);
                let high = Vec3::new(x + half, top, hub.z + 0.2);
                out.push(format!(
                    "{name} rear tyre {back} m behind {:.3}",
                    filled(grains, low, high, |_| true)
                ));
            }
        }
        println!("DENSE t {:.2} s, 1 as laid: {}", self.time, out.join(", "));
        Ok(())
    }
}
