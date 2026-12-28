//! How much the surface behind the tool still changes, by its distance from the last edge.

use super::strip::Strip;
use crate::harness::prelude::*;
use std::collections::HashMap;

/// Side of a square whose surface is one value, and thickness of its top layer, m.
const CELL: f64 = 0.06;
const LAYER: f64 = 0.018;
/// Nearest and farthest distance behind the edge, and width of a band, m.
const BAND: [f64; 3] = [2.0, 5.0, 0.5];
/// Grains faster than this are in the air, m/s.
const FAST: f64 = 0.5;

/// Highest grain and mean height of the top layer of each square.
type Tops = HashMap<[i32; 2], [f64; 2]>;

struct Shot {
    time: f64,
    edge: f64,
    tops: Tops,
    grains: HashMap<u32, Vec3>,
}

#[derive(Default)]
pub struct Settle(Vec<Shot>);

fn cell(p: Vec3) -> [i32; 2] {
    [p.x, p.z].map(|v| (v / CELL).floor() as i32)
}

/// Mean, 99 % and largest of some lengths in mm, and the share above `limit`.
fn summary(mut all: Vec<f64>, limit: f64) -> String {
    all.sort_by(f64::total_cmp);
    let n = all.len();
    if n == 0 {
        return "nothing".into();
    }
    let mean = 1e3 * all.iter().sum::<f64>() / n as f64;
    let most = all.partition_point(|v| *v <= limit);
    format!(
        "mean {mean:.2} 99% {:.2} most {:.1} mm, {:.2} % above {:.0} mm",
        1e3 * all[((n - 1) as f64 * 0.99) as usize],
        1e3 * all[n - 1],
        100.0 * (n - most) as f64 / n as f64,
        1e3 * limit
    )
}

impl Settle {
    /// Appends the grains near the surface behind the tool to the file `SETTLE` names: time, edge
    /// and their number, then number and place of each, all of 4 bytes.
    pub fn keep(soil: &Strip, time: f64, from: f64, edge: f64) -> Result<()> {
        let Some(path) = std::env::var_os("SETTLE").filter(|p| p.len() > 1) else {
            return Ok(());
        };
        let reach = (edge - 14.5).max(from)..edge - 0.5;
        let near = || {
            let inside = |g: &&molla_granular::Particle| reach.contains(&f64::from(g.position[0]));
            soil.grains.iter().filter(inside)
        };
        let at = |g: &molla_granular::Particle| cell(Vec3::from_array(g.position.map(f64::from)));
        let mut tops: HashMap<[i32; 2], f32> = HashMap::new();
        let lies = |g: &&molla_granular::Particle| {
            Vec3::from_array(g.velocity.map(f64::from)).length() < FAST
        };
        for g in near().filter(lies) {
            let top = tops.entry(at(g)).or_insert(f32::MIN);
            *top = top.max(g.position[1]);
        }
        let mut out = Vec::new();
        let mut count = 0u32;
        for g in near().filter(|g| tops.get(&at(g)).is_some_and(|t| g.position[1] > t - 0.05)) {
            count += 1;
            out.extend(g.id.to_le_bytes());
            g.position.iter().for_each(|x| out.extend(x.to_le_bytes()));
        }
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        use std::io::Write;
        file.write_all(&(time as f32).to_le_bytes())?;
        file.write_all(&(edge as f32).to_le_bytes())?;
        file.write_all(&count.to_le_bytes())?;
        file.write_all(&out)?;
        Ok(())
    }

    /// Compares the surface that is still computed with the one 1 s and 2 s ago and keeps it.
    /// `from` is where the worked soil begins, `edge` where the tool ends its cut now.
    pub fn look(&mut self, soil: &Strip, time: f64, from: f64, edge: f64) {
        let reach = (edge - BAND[1] - 4.5).max(from)..edge - BAND[0];
        let place = |g: &molla_granular::Particle| Vec3::from_array(g.position.map(f64::from));
        let all: HashMap<u32, Vec3> = soil
            .grains
            .iter()
            .map(|g| (g.id, place(g), Vec3::from_array(g.velocity.map(f64::from))))
            .filter(|(_, p, v)| reach.contains(&p.x) && v.length() < FAST)
            .map(|(id, p, _)| (id, p))
            .collect();
        let mut tops = Tops::new();
        for p in all.values() {
            let top = tops.entry(cell(*p)).or_insert([f64::MIN, 0.0]);
            top[0] = top[0].max(p.y);
        }
        let upper = |p: &Vec3| tops.get(&cell(*p)).is_some_and(|t| p.y > t[0] - LAYER);
        let grains: HashMap<u32, Vec3> = all
            .iter()
            .filter(|(_, p)| upper(p))
            .map(|(id, p)| (*id, *p))
            .collect();
        let mut sums: HashMap<[i32; 2], [f64; 2]> = HashMap::new();
        for p in grains.values() {
            let sum = sums.entry(cell(*p)).or_default();
            *sum = [sum[0] + p.y, sum[1] + 1.0];
        }
        for (c, [sum, count]) in sums {
            if let Some(top) = tops.get_mut(&c) {
                top[1] = sum / count;
            }
        }
        for old in &self.0 {
            let ago = time - old.time;
            if [1.0, 2.0].iter().all(|a| (ago - a).abs() > 0.01) {
                continue;
            }
            if old.tops.is_empty() {
                continue;
            }
            let mut start = BAND[0];
            while start < BAND[1] {
                let band = old.edge - start - BAND[2]..old.edge - start;
                let inside = |c: &[i32; 2]| band.contains(&((f64::from(c[0]) + 0.5) * CELL));
                let squares = old.tops.keys().filter(|c| inside(c)).count();
                let pairs: Vec<([f64; 2], [f64; 2])> = old
                    .tops
                    .iter()
                    .filter(|(c, _)| inside(c))
                    .filter_map(|(c, a)| Some((*a, *tops.get(c)?)))
                    .collect();
                let change = |k: usize| -> Vec<f64> {
                    pairs.iter().map(|(a, b)| (a[k] - b[k]).abs()).collect()
                };
                let gone: Vec<f64> = old
                    .grains
                    .iter()
                    .filter(|(_, p)| band.contains(&p.x))
                    .filter_map(|(id, p)| Some((*all.get(id)? - *p).length()))
                    .collect();
                println!(
                    "SETTLE {:.2} s and {ago:.0} s later, {start:.1} to {:.1} m behind the edge, {} of {squares} squares awake | surface {} | {} grains {} | highest grain {}",
                    old.time,
                    start + BAND[2],
                    pairs.len(),
                    summary(change(1), 0.005),
                    gone.len(),
                    summary(gone, 0.005),
                    summary(change(0), 0.005)
                );
                start += BAND[2];
            }
        }
        self.0.push(Shot {
            time,
            edge,
            tops,
            grains,
        });
        self.0.retain(|s| s.time > time - 2.1);
    }
}
