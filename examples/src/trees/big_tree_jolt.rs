//! How hard a breaking log shakes what grows on it, by number of strands, cell length and step.
use super::big_tree_landing::strain;
use super::big_tree_model::{BEECH, YIELDING};
use molla_compute::Engine;
use molla_math::Vec3;
use molla_solvers::strands::{
    CellLoad, ExplicitConfig, ExplicitState, GpuExplicitStrands, Grain, Relaxation, StrandModel,
    StrandPoint, WeaveDesc, Yielding,
};
use std::f64::consts::PI;

const RADIUS: f64 = 0.1;
const HEIGHT: f64 = 1.6;
const ROPE: f64 = 1.2;
/// Stiffness (N/m) and speed (m/s) of the pull.
const STIFF: f64 = 3.0e5;
const SPEED: f64 = 0.3;

/// Twig as a mass on a spring that is shaken at its foot.
#[derive(Clone, Copy, Default)]
struct Shaken {
    place: Vec3,
    speed: Vec3,
    peak: f64,
    last: f64,
}

impl Shaken {
    /// Acceleration of the twig (m/s^2) after a time `h` in which its foot has the acceleration `foot`.
    fn step(&mut self, rate: f64, damping: f64, foot: Vec3, h: f64) -> f64 {
        let w = 2.0 * PI * rate;
        let parts = (w * h / 0.05).ceil().max(1.0);
        let h = h / parts;
        let mut own = 0.0;
        for _ in 0..parts as usize {
            let spring = -self.place * (w * w) - self.speed * (2.0 * damping * w);
            self.speed += (spring - foot) * h;
            self.place += self.speed * h;
            own = spring.length();
        }
        self.peak = self.peak.max(own);
        own
    }
}

/// Log on the graphics card, with its state after the last steps.
struct Log {
    engine: Engine,
    solver: GpuExplicitStrands,
    state: ExplicitState,
}

impl Log {
    fn new(model: &StrandModel, config: ExplicitConfig) -> Self {
        let engine = crate::harness::gpu::cached(Engine::new_gpu().unwrap()).unwrap();
        let mut solver = GpuExplicitStrands::new(&engine, model, config).unwrap();
        let state = solver.read(&engine).unwrap();
        Self {
            engine,
            solver,
            state,
        }
    }

    fn advance(&mut self, loads: &[CellLoad], steps: usize) {
        self.solver.set_loads(&self.engine, loads).unwrap();
        self.solver.advance(&self.engine, steps).unwrap();
        self.state = self.solver.read(&self.engine).unwrap();
    }
}

struct Case {
    rings: i32,
    cell: f64,
    safety: f64,
    seed: u64,
    scatter: f64,
    /// Bending strength over the measured one with joints that are crushed, or joints that only spring.
    wood: Option<f64>,
}

fn shake(case: &Case) -> String {
    let count = 3 * case.rings * (case.rings + 1) + 1;
    // Hexagons of this corner radius fill the round section.
    let corner = RADIUS * (PI / (f64::from(count) * 1.5 * 3.0_f64.sqrt())).sqrt();
    let mut paths = Vec::new();
    for q in -case.rings..=case.rings {
        for r in (-case.rings).max(-q - case.rings)..=case.rings.min(-q + case.rings) {
            let at = Vec3::X * (1.5 * f64::from(q) * corner)
                + Vec3::Z * (3.0_f64.sqrt() * (f64::from(r) + 0.5 * f64::from(q)) * corner);
            let point = |position: Vec3| StrandPoint {
                position,
                corner: Vec3::X,
                radius: corner,
                joint: false,
                carried: 0.0,
                stiffness: 1.0,
            };
            paths.push(vec![point(at), point(at + Vec3::Y * HEIGHT)]);
        }
    }
    let grain = Grain {
        scatter: case.scatter,
        young: if case.wood.is_some() { 9.3e9 } else { 9.5e9 },
        ..BEECH
    };
    let desc = WeaveDesc {
        paths,
        cell_length: case.cell,
        grain,
        pin_below: Some(0.0),
        seed: case.seed,
    };
    let weave = desc.build().unwrap();
    let config = ExplicitConfig {
        gravity: Vec3::ZERO,
        ground_height: None,
        contacts: false,
        relaxation: Relaxation {
            ratio: 0.12,
            time: 0.05,
        },
        safety: case.safety,
        yielding: case.wood.map(|f| Yielding {
            bending: f * YIELDING.bending,
            ..YIELDING
        }),
        ..Default::default()
    };
    let mut log = Log::new(&weave.model, config);
    let (cells, bonds) = (weave.model.fibers(), weave.model.bonds());
    let level = |y: f64| -> Vec<usize> {
        let near = |i: &usize| (cells[*i].rest.position.y - y).abs() < 0.06;
        (0..cells.len()).filter(near).collect()
    };
    let (held, top) = (level(ROPE), level(HEIGHT - 0.06));
    // Twigs grow on the bark: on the cell that lies farthest out on each side.
    let feet: Vec<usize> = [Vec3::X, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z]
        .map(|way| {
            let out = |i: &usize| cells[*i].rest.position.dot(way);
            *top.iter().max_by(|a, b| out(a).total_cmp(&out(b))).unwrap()
        })
        .to_vec();
    let rates = [40.0, 80.0, 160.0];
    let mut twigs = vec![[Shaken::default(); 3]; feet.len()];
    let mut twigs_damped = twigs.clone();
    let mut loads = vec![CellLoad::default(); cells.len()];
    let batch = 8;
    let h = f64::from(batch) * log.solver.step_size();
    let mut old_speed: Vec<Vec3> = vec![Vec3::ZERO; feet.len()];
    let mut old_damage = vec![0.0; bonds.len()];
    let (mut stored, mut taken, mut taken_ends) = (0.0, 0.0, 0.0);
    let (mut peak, mut most_moving, mut most_strain) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut first, mut half, mut foot_peak) = (None, None, 0.0_f64);
    let whole = weave.end_bonds;
    // Work of the rope (J), up to the highest pull and up to now, and the way at the rope (m).
    let (mut work, mut work_peak, mut way_peak, mut last_way, mut told) = (0.0, 0.0, 0.0, 0.0, -1);
    let mut time = 0.0;
    let mut end = f64::INFINITY;
    while time < end && time < 1.5 {
        let motions = &log.state.motions;
        let mean = held
            .iter()
            .map(|&i| motions[i].pose.position.x)
            .sum::<f64>()
            - held.iter().map(|&i| cells[i].rest.position.x).sum::<f64>();
        let way = SPEED * time * (time / 0.1).min(1.0);
        // The rope is let go once the log gives way.
        let pull = if half.is_some() {
            0.0
        } else {
            (STIFF * (way - mean / held.len() as f64)).max(0.0)
        };
        let shift = mean / held.len() as f64;
        work += pull * (shift - last_way);
        last_way = shift;
        if pull > peak {
            (peak, work_peak, way_peak) = (pull, work, shift);
        }
        let mark = (shift / 0.004) as i32;
        if mark != told {
            told = mark;
            eprintln!(
                "curve {count} {} {} {:.4} {:.1} {work:.1}",
                case.cell, case.seed, shift, pull
            );
        }
        for &i in &held {
            loads[i].force = Vec3::X * (pull / held.len() as f64);
        }
        log.advance(&loads, batch as usize);
        time += h;
        let (motions, damage) = (log.state.motions.clone(), log.state.damage.clone());
        let mut elastic = 0.0;
        for (k, bond) in bonds.iter().enumerate() {
            let poses = bond.fibers.map(|i| motions[i as usize].pose);
            if damage[k] < 1.0 {
                elastic += strain(bond, poses, damage[k]);
            }
            if damage[k] > old_damage[k] {
                let full = strain(bond, poses, 0.0);
                if old_damage[k] == 0.0 {
                    stored += full;
                }
                taken += full * (damage[k] - old_damage[k]);
                if k < whole {
                    taken_ends += full * (damage[k] - old_damage[k]);
                }
            }
        }
        let torn = damage[..whole].iter().filter(|d| **d >= 1.0).count();
        let moving: f64 = cells
            .iter()
            .zip(&motions)
            .map(|(c, m)| 0.5 * c.mass.mass * m.linear_velocity.length_squared())
            .sum();
        most_moving = most_moving.max(moving);
        most_strain = most_strain.max(elastic);
        if torn > 0 && first.is_none() {
            first = Some(time);
        }
        if 2 * torn >= count as usize && half.is_none() {
            half = Some(time);
            end = time + 0.3;
        }
        old_damage = damage;
        for (k, &i) in feet.iter().enumerate() {
            let speed = motions[i].linear_velocity;
            let foot = (speed - old_speed[k]) / h;
            old_speed[k] = speed;
            if first.is_none() {
                continue;
            }
            foot_peak = foot_peak.max(foot.length());
            for (n, rate) in rates.into_iter().enumerate() {
                let now = twigs[k][n].step(rate, 0.0024, foot, h);
                if half.is_some_and(|t| time > t + 0.2) {
                    twigs[k][n].last = twigs[k][n].last.max(now);
                }
                let now = twigs_damped[k][n].step(rate, 0.01, foot, h);
                if half.is_some_and(|t| time > t + 0.2) {
                    twigs_damped[k][n].last = twigs_damped[k][n].last.max(now);
                }
            }
        }
    }
    let mean = |all: &[[Shaken; 3]], pick: &dyn Fn(&Shaken) -> f64| {
        [0, 1, 2].map(|n| all.iter().map(|t| pick(&t[n])).sum::<f64>() / all.len() as f64)
    };
    // Lowest and highest tear of every strand (m), and how long the splinters are.
    let damage = log.state.damage.clone();
    let mut tears = vec![[f64::INFINITY, f64::NEG_INFINITY]; weave.strands.len()];
    let mut owner = vec![0; cells.len()];
    for (s, ids) in weave.strands.iter().enumerate() {
        ids.iter().for_each(|&i| owner[i as usize] = s);
    }
    for (bond, _) in bonds[..whole]
        .iter()
        .zip(&damage)
        .filter(|(_, d)| **d >= 1.0)
    {
        let i = bond.fibers[0] as usize;
        let y = cells[i].rest.transform_point(bond.anchors[0]).y;
        let own = &mut tears[owner[i]];
        *own = [own[0].min(y), own[1].max(y)];
    }
    let mut tops: Vec<f64> = tears
        .iter()
        .map(|t| t[1])
        .filter(|y| y.is_finite())
        .collect();
    tops.sort_by(f64::total_cmp);
    let share = |u: f64| tops[((tops.len() - 1) as f64 * u).round() as usize];
    let sides = damage[whole..].iter().filter(|d| **d >= 1.0).count();
    let jag = format!(
        "highest tear of a strand at {:.2}, {:.2}, {:.2} m (10, 50, 90 %), {:.1} % of the side bonds torn",
        share(0.1),
        share(0.5),
        share(0.9),
        100.0 * sides as f64 / (bonds.len() - whole) as f64
    );
    let area = PI * RADIUS * RADIUS;
    let volume = area * ROPE;
    let bend = format!(
        "highest pull at {:.0} mm with {:.0} J = {:.0} kJ/m3 of the wood below the rope, {:.0} J until half are torn; a log that only springs takes {:.0} kJ/m3",
        1e3 * way_peak,
        work_peak,
        work_peak / volume / 1e3,
        work,
        BEECH.rupture.powi(2) / (24.0 * BEECH.young) / 1e3
    );
    format!(
        "wood {:?}, {count} strands, cell {:.0} mm, step {:.2e} s, seed {}: pull {:.1} kN = {:.0} MPa; first tear to half {:.1} ms; strain {:.0} J at most; bonds held {:.0} J when they began to tear, tearing took {:.0} J ({:.0} J along the grain = {:.1} kJ/m2); moving {:.0} J at most; foot {:.0} m/s2 at most; twigs of 40/80/160 Hz {:.0?} m/s2 at most, {:.0?} from 0.2 s on; with 1 % damping {:.0?} and {:.0?}; {jag}; {bend}",
        case.wood,
        1e3 * case.cell,
        log.solver.step_size(),
        case.seed,
        peak / 1e3,
        4.0 * peak * ROPE / (PI * RADIUS.powi(3)) / 1e6,
        1e3 * (half.unwrap_or(f64::NAN) - first.unwrap_or(f64::NAN)),
        most_strain,
        stored,
        taken,
        taken_ends,
        taken_ends / area / 1e3,
        most_moving,
        foot_peak,
        mean(&twigs, &|t| t.peak),
        mean(&twigs, &|t| t.last),
        mean(&twigs_damped, &|t| t.peak),
        mean(&twigs_damped, &|t| t.last)
    )
}

/// A log of 20 cm is pulled over until it breaks; twigs on its top are shaken by it.
#[test]
#[ignore = "requires a GPU"]
fn explore_jolt() {
    let case = |rings, cell, safety, seed| Case {
        rings,
        cell,
        safety,
        seed,
        scatter: BEECH.scatter,
        wood: None,
    };
    let mut cases = Vec::new();
    for seed in [1, 2, 3] {
        for rings in [2, 3, 4, 6] {
            cases.push(case(rings, 0.08, 0.8, seed));
        }
    }
    for seed in [1, 2, 3] {
        cases.push(case(3, 0.08, 0.4, seed));
        cases.push(case(3, 0.05, 0.8, seed));
    }
    for seed in [1, 2, 3] {
        cases.push(Case {
            scatter: 0.25,
            ..case(4, 0.08, 0.8, seed)
        });
        cases.push(case(4, 0.05, 0.8, seed));
        cases.push(case(4, 0.03, 0.8, seed));
    }
    // TREE_WOOD: strengths over the measured one, for the crushed joints alone.
    if let Ok(list) = std::env::var("TREE_WOOD") {
        cases = list
            .split(',')
            .map(|f| f.parse().unwrap())
            .flat_map(|f: f64| {
                [1, 2, 3].into_iter().flat_map(move |seed| {
                    [
                        (3, 0.08, 0.8),
                        (4, 0.08, 0.8),
                        (6, 0.08, 0.8),
                        (4, 0.05, 0.8),
                        (3, 0.08, 0.4),
                    ]
                    .map(|(rings, cell, safety)| Case {
                        wood: Some(f),
                        ..case(rings, cell, safety, seed)
                    })
                })
            })
            .collect();
    }
    // TREE_CASES: numbers of the first case and of the one after the last.
    let part = std::env::var("TREE_CASES").map_or(0..cases.len(), |p| {
        let (from, to) = p.split_once(':').unwrap();
        from.parse().unwrap()..to.parse::<usize>().unwrap().min(cases.len())
    });
    for (n, case) in cases.iter().enumerate().filter(|(n, _)| part.contains(n)) {
        let clock = std::time::Instant::now();
        eprintln!("case {n}: {}", shake(case));
        eprintln!("  took {:.0} s", clock.elapsed().as_secs_f64());
    }
}
