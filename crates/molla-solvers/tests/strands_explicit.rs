use molla_geometry::convex_cut::RigidCellMotion;
use molla_math::Vec3;
use molla_solvers::strands::{
    CellLoad, ExplicitConfig, ExplicitStrands, Grain, Relaxation, StrandModel, StrandPoint, Weave,
    WeaveDesc, Yielding,
};

const G: f64 = 9.81;

/// Green beech.
fn beech() -> Grain {
    Grain {
        density: 1000.0,
        young: 9.5e9,
        young_across: 0.8e9,
        shear: 0.75e9,
        tension: 86.2e6,
        compression: 24.5e6,
        rupture: 59.0e6,
        splitting: 5.0e6,
        shear_strength: 8.9e6,
        scatter: 0.0,
        damage_rate: 1e6,
    }
}

/// Straight bundle of `rings` hexagonal rings of strands from the origin along `end`.
fn bundle(rings: i32, radius: f64, end: Vec3, cell: f64, grain: Grain, pinned: bool) -> Weave {
    straight(rings, radius, end, cell, grain, pinned)
        .build()
        .unwrap()
}

fn straight(
    rings: i32,
    radius: f64,
    end: Vec3,
    cell: f64,
    grain: Grain,
    pinned: bool,
) -> WeaveDesc {
    let z = end.normalize();
    let x = z.any_orthonormal_vector();
    let y = z.cross(x);
    let mut paths = Vec::new();
    for q in -rings..=rings {
        for r in (-rings).max(-q - rings)..=rings.min(-q + rings) {
            let at = x * (1.5 * f64::from(q) * radius)
                + y * (3.0_f64.sqrt() * (f64::from(r) + 0.5 * f64::from(q)) * radius);
            paths.push(
                [at, at + end]
                    .map(|position| StrandPoint {
                        position,
                        corner: x,
                        radius,
                        joint: false,
                        carried: 0.0,
                        stiffness: 1.0,
                    })
                    .to_vec(),
            );
        }
    }
    WeaveDesc {
        paths,
        cell_length: cell,
        grain,
        pin_below: pinned.then_some(1e9),
        seed: 7,
    }
}

fn free(config: ExplicitConfig) -> ExplicitConfig {
    ExplicitConfig {
        gravity: Vec3::ZERO,
        ground_height: None,
        ..config
    }
}

/// Bonds without contact and without the slow give of wood, which would add to a quick load.
fn bonds_only() -> ExplicitConfig {
    ExplicitConfig {
        relaxation: Relaxation {
            ratio: 0.0,
            time: 1.0,
        },
        contacts: false,
        ..free(ExplicitConfig::default())
    }
}

/// Section area and second moment of a bundle of hexagons.
fn section(weave: &Weave, radius: f64, axis: Vec3) -> (f64, f64) {
    let area = 1.5 * 3.0_f64.sqrt() * radius * radius;
    let own = 5.0 * 3.0_f64.sqrt() / 16.0 * radius.powi(4);
    let mut total = (0.0, 0.0);
    for ids in &weave.strands {
        let at = weave.model.fiber(ids[0]).unwrap().rest.position.dot(axis);
        total.0 += area;
        total.1 += own + area * at * at;
    }
    total
}

/// Cells whose centre lies within the last `share` of the bundle, and how many.
fn tip(weave: &Weave, length: f64, share: f64) -> Vec<usize> {
    let far = |i: &usize| weave.model.fibers()[*i].rest.position.x > length * (1.0 - share);
    (0..weave.model.fibers().len()).filter(far).collect()
}

fn mean_height(solver: &ExplicitStrands, cells: &[usize]) -> f64 {
    let motions = solver.motions();
    let sum: f64 = cells.iter().map(|&i| motions[i].pose.position.y).sum();
    sum / cells.len() as f64
}

/// Largest swing time and logarithmic decrement of a released bundle.
fn swing(relaxation: Relaxation) -> (f64, f64, f64) {
    let (length, radius) = (1.2, 0.02);
    let weave = bundle(1, radius, Vec3::X * length, 0.05, beech(), true);
    let config = ExplicitConfig {
        relaxation,
        ..free(ExplicitConfig::default())
    };
    let mut solver = ExplicitStrands::new(&weave.model, config).unwrap();
    let cells = tip(&weave, length, 0.15);
    let mut loads = vec![CellLoad::default(); weave.model.fibers().len()];
    for &i in &cells {
        loads[i].force = Vec3::Y * (200.0 / cells.len() as f64);
    }
    solver.set_loads(&loads).unwrap();
    solver
        .advance((0.02 / solver.step_size()) as usize)
        .unwrap();
    loads.fill(CellLoad::default());
    solver.set_loads(&loads).unwrap();
    let rest = mean_height(&ExplicitStrands::new(&weave.model, config).unwrap(), &cells);
    let mut peaks: Vec<(f64, f64)> = Vec::new();
    let mut last = [0.0; 2];
    while peaks.len() < 5 {
        solver.advance(20).unwrap();
        let y = mean_height(&solver, &cells) - rest;
        if last[1] > last[0] && last[1] >= y && last[1] > 0.0 {
            peaks.push((solver.time(), last[1]));
        }
        last = [last[1], y];
    }
    let period = (peaks[4].0 - peaks[1].0) / 3.0;
    let decrement = (peaks[1].1 / peaks[4].1).ln() / 3.0;
    let (area, moment) = section(&weave, radius, Vec3::Y);
    let grain = beech();
    let held = |ids: &Vec<u64>| 2.0 * weave.model.fibers()[ids[0] as usize].rest.position.x;
    let length = length - weave.strands.iter().map(held).sum::<f64>() / weave.strands.len() as f64;
    let euler = 1.875_104_f64.powi(2) / length.powi(2)
        * (grain.young * moment / (grain.density * area)).sqrt();
    (
        period,
        decrement / std::f64::consts::TAU,
        std::f64::consts::TAU / euler,
    )
}

#[test]
fn cantilever_swings_at_the_beam_frequency_and_decays_as_the_relaxation_says() {
    let relaxation = Relaxation {
        ratio: 0.2,
        time: 0.01,
    };
    let (period, damping, euler) = swing(relaxation);
    let x = std::f64::consts::TAU / period * relaxation.time;
    let stiffening = 1.0 + relaxation.ratio * x * x / (1.0 + x * x);
    let theory = euler / stiffening.sqrt();
    eprintln!("period {period:.5} s, beam theory {theory:.5} s");
    assert!((period / theory - 1.0).abs() < 0.05);
    let expected = relaxation.damping_ratio(x / relaxation.time) / stiffening;
    eprintln!("damping ratio {damping:.4}, expected {expected:.4}");
    assert!((damping / expected - 1.0).abs() < 0.12);
}

#[test]
fn loose_bundle_falls_with_gravity_and_keeps_its_momentum() {
    let weave = bundle(1, 0.02, Vec3::X * 0.8, 0.1, beech(), false);
    let config = ExplicitConfig {
        ground_height: None,
        ..Default::default()
    };
    let mut solver = ExplicitStrands::new(&weave.model, config).unwrap();
    let mut loads = vec![CellLoad::default(); weave.model.fibers().len()];
    loads[0].force = Vec3::new(3.0, 40.0, 11.0);
    solver.set_loads(&loads).unwrap();
    let kick = 200;
    solver.advance(kick).unwrap();
    loads[0].force = Vec3::ZERO;
    solver.set_loads(&loads).unwrap();
    solver.advance(6000).unwrap();
    let mass: Vec<f64> = weave.model.fibers().iter().map(|f| f.mass.mass).collect();
    let momentum: Vec3 = solver
        .motions()
        .iter()
        .zip(&mass)
        .map(|(m, w)| m.linear_velocity * *w)
        .sum();
    let total: f64 = mass.iter().sum();
    let expected = Vec3::new(3.0, 40.0, 11.0) * (kick as f64 * solver.step_size())
        - Vec3::Y * (G * total * solver.time());
    assert!((momentum - expected).length() < 1e-9 * expected.length());
}

#[test]
fn severed_joints_drop_the_far_half_of_a_beam() {
    let half = |weave: &Weave, i: usize| weave.model.fibers()[i].rest.position.x > 0.4;
    let mut desc = straight(1, 0.02, Vec3::X * 0.8, 0.1, beech(), true);
    for path in &mut desc.paths {
        let middle = StrandPoint {
            position: path[0].position.midpoint(path[1].position),
            joint: true,
            carried: 0.0,
            stiffness: 1.0,
            ..path[0]
        };
        path.insert(1, middle);
    }
    let weave = desc.build().unwrap();
    let sawn: Vec<usize> = weave
        .model
        .bonds()
        .iter()
        .enumerate()
        .filter(|(_, b)| {
            let [a, b] = b.fibers.map(|id| half(&weave, id as usize));
            a != b
        })
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        sawn.len(),
        weave.strands.len(),
        "one joint a strand crosses the plane"
    );
    let config = ExplicitConfig {
        ground_height: None,
        contacts: false,
        ..Default::default()
    };
    let mut solver = ExplicitStrands::new(&weave.model, config).unwrap();
    solver.sever(&sawn).unwrap();
    assert!(solver.sever(&[usize::MAX]).is_err());
    solver
        .advance((0.15 / solver.step_size()) as usize)
        .unwrap();
    for (i, motion) in solver.motions().iter().enumerate() {
        let drop = weave.model.fibers()[i].rest.position.y - motion.pose.position.y;
        assert_eq!(drop > 0.05, half(&weave, i), "cell {i} dropped {drop} m");
    }
}

/// Give of a clamped log under a pull along it, a force across its end and a twist, over beam theory
/// with shear.
fn give(rings: i32, radius: f64, length: f64, cell: f64) -> [f64; 3] {
    let grain = beech();
    let weave = bundle(rings, radius, Vec3::X * length, cell, grain, true);
    let config = bonds_only();
    let fibers = weave.model.fibers();
    let cells = tip(&weave, length, 0.1);
    let count = cells.len() as f64;
    let held = |ids: &Vec<u64>| 2.0 * fibers[ids[0] as usize].rest.position.x;
    let root = weave.strands.iter().map(held).sum::<f64>() / weave.strands.len() as f64;
    let middle = cells.iter().map(|&i| fibers[i].rest.position).sum::<Vec3>() / count;
    let arm = middle.x - root;
    let (area, moment) = section(&weave, radius, Vec3::Y);
    let polar = moment + section(&weave, radius, Vec3::Z).1;
    let off = |i: usize| (fibers[i].rest.position - middle).with_x(0.0);
    let spread: f64 = cells.iter().map(|&i| off(i).length_squared()).sum();
    let (push, torque) = (50.0, 20.0);
    let stretched = push * arm / (grain.young * area);
    let bent =
        push * arm.powi(3) / (3.0 * grain.young * moment) + push * arm / (0.9 * grain.shear * area);
    let twisted = torque * arm / (grain.shear * polar);
    let pull = |_: usize| Vec3::Y * (push / count);
    let turn = |i: usize| Vec3::X.cross(off(i)) * (torque / spread);
    let sound = |modulus: f64| (modulus / grain.density).sqrt();
    let slow = 1.758 / arm.powi(2) * sound(grain.young) * (moment / area).sqrt() * 2.0;
    let wave = |modulus: f64| std::f64::consts::PI * 0.5 / arm * sound(modulus);
    let run = |force: &dyn Fn(usize) -> Vec3, omega: f64| {
        let mut solver = ExplicitStrands::new(&weave.model, config).unwrap();
        let mut loads = vec![CellLoad::default(); fibers.len()];
        cells.iter().for_each(|&i| loads[i].force = force(i));
        solver.set_loads(&loads).unwrap();
        let quarter = (0.25 * std::f64::consts::TAU / omega / solver.step_size()) as usize;
        for _ in 0..8 {
            solver.advance(quarter).unwrap();
            solver.halt();
        }
        let shift = |i: usize| solver.motions()[i].pose.position - fibers[i].rest.position;
        cells.iter().map(|&i| shift(i).dot(force(i))).sum::<f64>()
    };
    let drag = |_: usize| Vec3::X * (push / count);
    [
        run(&drag, wave(grain.young)) / push / stretched,
        run(&pull, slow) / push / bent,
        run(&turn, wave(grain.shear)) / torque / twisted,
    ]
}

#[test]
fn log_gives_way_as_a_beam_however_many_strands_it_has() {
    let radius = 0.015;
    let mut worst: f64 = 0.0;
    for (rings, length) in [(1, 1.2), (2, 1.8), (3, 2.4)] {
        for cell in [0.05, 0.085, 0.11] {
            let gives = give(rings, radius, length, cell);
            eprintln!("rings {rings}, cell {cell} m: pull, bend, twist {gives:.3?} of beam theory");
            // In the thinnest log half of the wood belongs to the rim, so long cells show.
            if rings == 1 {
                assert!((gives[0] - 1.0).abs() < 0.1);
                continue;
            }
            let off = |g: &f64| (g - 1.0).abs();
            worst = gives.iter().map(off).fold(worst, f64::max);
        }
    }
    assert!(worst < 0.1, "{worst}");
    // The same ratio of cell to strand width at another size gives the same.
    let [large, small] = [1.0, 0.085 / 0.11].map(|k| give(2, k * radius, k * 1.8, k * 0.11));
    eprintln!("cell 0.11 m {large:.3?}, all sizes times 0.77 {small:.3?}");
    for (a, b) in large.iter().zip(small) {
        assert!((a - b).abs() < 0.01);
    }
    let long = straight(2, radius, Vec3::X * 3.6, 0.22, beech(), true);
    assert!(long.build().is_err());
}

/// Bending moment at the root when a pulled cantilever fails, over the fully plastic estimate.
fn failure_stress(rings: i32, radius: f64, scatter: f64, cell: f64) -> (f64, f64) {
    let depth = f64::from(2 * rings + 1) * 3.0_f64.sqrt() * radius;
    let length = 10.0 * depth;
    let grain = Grain { scatter, ..beech() };
    let weave = bundle(rings, radius, Vec3::X * length, cell, grain, true);
    let config = bonds_only();
    let mut solver = ExplicitStrands::new(&weave.model, config).unwrap();
    let cells = tip(&weave, length, 0.1);
    let arm = cells
        .iter()
        .map(|&i| weave.model.fibers()[i].rest.position.x)
        .sum::<f64>()
        / cells.len() as f64;
    let (_, moment) = section(&weave, radius, Vec3::Y);
    let modulus = moment / (0.5 * depth);
    let limit = 59e6 * modulus / arm;
    let ramp = 0.12;
    let batch = 50;
    let mut load = 0.0;
    let mut peak = 0.0;
    while load < 2.5 * limit {
        load = limit * solver.time() / ramp;
        let mut loads = vec![CellLoad::default(); weave.model.fibers().len()];
        for &i in &cells {
            loads[i].force = -Vec3::Y * (load / cells.len() as f64);
        }
        solver.set_loads(&loads).unwrap();
        solver.advance(batch).unwrap();
        let torn = solver.damage()[..weave.end_bonds]
            .iter()
            .filter(|&&d| d >= 1.0)
            .count();
        if torn == 0 {
            peak = load;
        } else if torn * 3 >= weave.strands.len() {
            peak = f64::max(peak, load);
            break;
        }
    }
    // Scatter of the breaks along the grain once every other strand has torn.
    let ends = &weave.model.bonds()[..weave.end_bonds];
    let mut places: Vec<f64> = Vec::new();
    for _ in 0..200 {
        let torn = ends.iter().zip(solver.damage()).filter(|(_, d)| *d >= 1.0);
        let place = |b: &molla_solvers::strands::Bond| {
            weave.model.fiber(b.fibers[0]).unwrap().rest.position.x
        };
        places = torn.map(|(b, _)| place(b)).collect();
        if places.len() * 2 >= weave.strands.len() {
            break;
        }
        solver.advance(batch).unwrap();
    }
    let mean = places.iter().sum::<f64>() / places.len() as f64;
    let square: f64 = places.iter().map(|x| (x - mean).powi(2)).sum();
    (peak * arm / modulus, (square / places.len() as f64).sqrt())
}

/// Bending moment over the section modulus at which evenly strong wood tears under the pull `pull`,
/// a fraction of its tension strength, once its pressed side
/// yields: strands of one section stay in line and carry no force together.
fn even_bending_stress(rings: i32, radius: f64, pull: f64) -> f64 {
    let grain = beech();
    let depth = f64::from(2 * rings + 1) * 3.0_f64.sqrt() * radius;
    let weave = bundle(rings, radius, Vec3::X, 0.05, grain, true);
    let height = |ids: &Vec<u64>| weave.model.fiber(ids[0]).unwrap().rest.position.y;
    let heights: Vec<f64> = weave.strands.iter().map(height).collect();
    let area = 1.5 * 3.0_f64.sqrt() * radius * radius;
    let own = 5.0 * 3.0_f64.sqrt() / 16.0 * radius.powi(4);
    let top = heights.iter().copied().fold(0.0, f64::max);
    // Moment and use of the strength of the topmost strand at a curvature.
    let bend = |curve: f64| {
        let stress =
            |shift: f64, y: f64| (grain.young * (curve * y - shift)).max(-grain.compression);
        let (mut low, mut high) = (-0.02, 0.02);
        for _ in 0..60 {
            let shift = 0.5 * (low + high);
            let force: f64 = heights.iter().map(|&y| stress(shift, y)).sum();
            if force > pull * grain.tension * heights.len() as f64 {
                low = shift
            } else {
                high = shift
            }
        }
        let single = grain.young * own * curve;
        let moment: f64 = heights
            .iter()
            .map(|&y| stress(low, y) * area * y + single)
            .sum();
        let used = stress(low, top) / grain.tension + single * radius / own / grain.tension;
        (moment, used)
    };
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..60 {
        let curve = 0.5 * (low + high);
        if bend(curve).1 < 1.0 {
            low = curve
        } else {
            high = curve
        }
    }
    bend(low).0 / (section(&weave, radius, Vec3::Y).1 / (0.5 * depth))
}

#[test]
fn bundle_breaks_near_the_bending_strength_of_green_beech() {
    let even = even_bending_stress(2, 0.012, 0.0);
    for cell in [0.05, 0.085] {
        for scatter in [0.0, 0.16] {
            let (stress, spread) = failure_stress(2, 0.012, scatter, cell);
            let wood = if scatter > 0.0 { 59e6 } else { even };
            eprintln!(
                "cell {cell} m, scatter {scatter}: bending stress at failure {:.1} MPa, wood {:.1} MPa, breaks spread by {spread:.3} m",
                stress / 1e6,
                wood / 1e6
            );
            assert!((stress / wood - 1.0).abs() < 0.2);
        }
    }
}

/// Mean of the smallest of `count` normally distributed numbers: the weakest joint of a strand.
fn least_of(count: i32) -> f64 {
    let step = 1e-3;
    let (mut below, mut mean) = (0.0_f64, 0.0);
    for k in -8000..8000 {
        let x = step * f64::from(k);
        let density = (-0.5 * x * x).exp() / std::f64::consts::TAU.sqrt();
        mean += x * f64::from(count) * density * (1.0 - below).max(0.0).powi(count - 1) * step;
        below += density * step;
    }
    mean
}

/// Mean stress over the section when a bundle pulled along the grain fails.
fn pull_stress(rings: i32, radius: f64, scatter: f64, cell: f64) -> f64 {
    let length = 1.0;
    let grain = Grain { scatter, ..beech() };
    let weave = bundle(rings, radius, Vec3::X * length, cell, grain, true);
    let config = bonds_only();
    let mut solver = ExplicitStrands::new(&weave.model, config).unwrap();
    let cells = tip(&weave, length, 0.15);
    // Every strand gets the same pull.
    let mut shares = vec![0.0; weave.model.fibers().len()];
    for ids in &weave.strands {
        let own: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
        let held: Vec<_> = own.iter().filter(|i| cells.contains(i)).collect();
        for &&i in &held {
            shares[i] = 1.0 / (held.len() * weave.strands.len()) as f64;
        }
    }
    let limit = grain.tension * section(&weave, radius, Vec3::Y).0;
    let (mut load, mut peak) = (0.0, 0.0);
    while load < 2.5 * limit {
        load = limit * solver.time() / 0.06;
        let mut loads = vec![CellLoad::default(); weave.model.fibers().len()];
        for (own, share) in loads.iter_mut().zip(&shares) {
            own.force = Vec3::X * (load * share);
        }
        solver.set_loads(&loads).unwrap();
        solver.advance(50).unwrap();
        let ends = &solver.damage()[..weave.end_bonds];
        if ends.iter().filter(|&&d| d >= 1.0).count() * 3 >= weave.strands.len() {
            break;
        }
        peak = load;
    }
    peak / limit * grain.tension
}

#[test]
fn bundle_pulled_along_the_grain_breaks_at_the_tension_strength() {
    for cell in [0.05, 0.085] {
        for scatter in [0.0, 0.16] {
            let stress = pull_stress(2, 0.012, scatter, cell) / 1e6;
            eprintln!("cell {cell} m, scatter {scatter}: {stress:.1} MPa, wood 86.2 MPa");
            let wood = 86.2 * (1.0 + scatter * least_of((0.85 / cell).round() as i32));
            assert!((stress / wood - 1.0).abs() < 0.2);
        }
    }
}

/// Load of a cantilever at which its bonds give way: pulled with `pull` times its tension strength and
/// bent more and more. With `grips` the
/// side bonds tear only in the middle half. Returns the end load, its lever arm, the section area and its second moment.
fn end_load(grain: Grain, length: f64, cell: f64, pull: f64, grips: bool) -> [f64; 4] {
    let (rings, radius) = (3, 0.012);
    let mut weave = bundle(rings, radius, Vec3::X * length, cell, grain, true);
    if grips {
        // Bonds in and near the clamp and the loaded end hold, as in the grips of a testing machine.
        let at = |id: u64| weave.model.fiber(id).unwrap().rest.position.x;
        let mut bonds = weave.model.bonds().to_vec();
        for bond in &mut bonds {
            let middle = 0.5 * (at(bond.fibers[0]) + at(bond.fibers[1]));
            if !(0.25 * length..0.75 * length).contains(&middle) {
                let strength = bond.strength.as_mut().unwrap();
                strength.shear *= 1e3;
                strength.twist *= 1e3;
            }
        }
        weave.model = StrandModel::new(weave.model.fibers().to_vec(), bonds).unwrap();
    }
    let config = bonds_only();
    let mut solver = ExplicitStrands::new(&weave.model, config).unwrap();
    let cells = tip(&weave, length, 0.2);
    let count = cells.len() as f64;
    let far = |i: usize| weave.model.fibers()[i].rest.position.x;
    let arm = cells.iter().map(|&i| far(i)).sum::<f64>() / count;
    let (area, moment) = section(&weave, radius, Vec3::Y);
    let edge = (area / std::f64::consts::PI).sqrt();
    let guess = (0.75 * grain.shear_strength * area).min(grain.rupture * moment / edge / arm);
    let mut load = 0.0;
    while load < 4.0 * guess {
        let along = pull * grain.tension * area * (solver.time() / 0.03).min(1.0);
        load = guess * (solver.time() - 0.03).max(0.0) / 0.1;
        let mut loads = vec![CellLoad::default(); weave.model.fibers().len()];
        for &i in &cells {
            loads[i].force = Vec3::new(along, -load, 0.0) / count;
        }
        solver.set_loads(&loads).unwrap();
        solver.advance(50).unwrap();
        let torn = solver.damage().iter().filter(|&&d| d >= 1.0).count();
        if torn >= weave.strands.len() {
            break;
        }
    }
    [load, arm, area, moment]
}

#[test]
fn short_log_splits_along_the_grain_at_the_shear_strength() {
    // Only the shear along the grain can fail.
    let grain = Grain {
        tension: 1e10,
        compression: 1e10,
        rupture: 1e10,
        splitting: 1e10,
        ..beech()
    };
    for cell in [0.05, 0.085] {
        let [load, _, area, _] = end_load(grain, 0.9, cell, 0.0, true);
        let shear = 4.0 / 3.0 * load / area / 1e6;
        eprintln!("cell {cell} m: splits at {shear:.2} MPa of shear, wood 8.9 MPa");
        assert!((shear / 8.9 - 1.0).abs() < 0.2);
    }
}

#[test]
fn pull_and_bending_add_up_to_the_strength() {
    for pull in [0.0, 0.25, 0.5] {
        let [load, arm, area, moment] = end_load(beech(), 1.5, 0.05, pull, false);
        let edge = 0.5 * 7.0 * 3.0_f64.sqrt() * 0.012;
        // The pull straightens the log and so takes part of the moment off the clamp.
        let bow = arm * (pull * 86.2e6 * area / (9.5e9 * moment)).sqrt();
        let lever = if pull > 0.0 {
            arm * bow.tanh() / bow
        } else {
            arm
        };
        let stress = load * lever * edge / moment;
        let even = |pull: f64| even_bending_stress(3, 0.012, pull);
        let wood = 59e6 * even(pull) / even(0.0);
        eprintln!(
            "pulled at {pull} of the strength: bending stress {:.1} MPa, wood {:.1} MPa",
            stress / 1e6,
            wood / 1e6
        );
        assert!((stress / wood - 1.0).abs() < 0.25);
    }
}

#[test]
fn branch_thrown_at_the_ground_shatters_without_gaining_energy() {
    let grain = Grain {
        scatter: 0.16,
        ..beech()
    };
    let weave = bundle(2, 0.013, Vec3::new(0.7, 0.9, 0.2), 0.1, grain, false);
    let throw = Vec3::new(8.0, -28.0, 0.0);
    let mut model = weave.model.clone();
    for i in 0..model.fibers().len() as u64 {
        let mut motion = model.fiber(i).unwrap().motion;
        motion.pose.position += Vec3::Y * 0.12;
        motion.linear_velocity = throw;
        model.set_motion(i, motion).unwrap();
    }
    let mut solver = ExplicitStrands::new(&model, ExplicitConfig::default()).unwrap();
    let energy = |solver: &ExplicitStrands| -> [f64; 2] {
        let motions = solver.motions();
        let cells = model.fibers().iter().zip(&motions);
        let each = cells.map(|(f, m)| {
            let turn = m.pose.rotation.conjugate() * m.angular_velocity;
            let spin = 0.5 * turn.dot(f.mass.inertia * turn);
            let slide = 0.5 * f.mass.mass * m.linear_velocity.length_squared();
            slide + spin + f.mass.mass * 9.81 * m.pose.position.y
        });
        let speeds = motions.iter().map(|m| m.linear_velocity.length());
        [each.sum(), speeds.fold(0.0, f64::max)]
    };
    let [start, _] = energy(&solver);
    let mut last = start;
    let mut fastest: f64 = 0.0;
    while solver.time() < 0.25 {
        solver.advance(100).unwrap();
        let [now, speed] = energy(&solver);
        fastest = fastest.max(speed);
        assert!(now < start * 1.01, "{now} J from {start} J");
        last = now;
    }
    let torn = solver.damage().iter().filter(|&&d| d >= 1.0).count();
    eprintln!("{torn} bonds torn, fastest cell {fastest:.1} m/s, energy {start:.1} to {last:.1} J");
    assert!(torn > 50);
    assert!(fastest < 2.0 * throw.length(), "{fastest}");
}

#[test]
fn dropped_bundle_comes_to_rest_on_the_ground() {
    let weave = bundle(1, 0.02, Vec3::new(0.7, 0.35, 0.0), 0.1, beech(), false);
    let mut model = weave.model.clone();
    for i in 0..model.fibers().len() as u64 {
        let mut motion = model.fiber(i).unwrap().motion;
        motion.pose.position += Vec3::Y * 0.3;
        model.set_motion(i, motion).unwrap();
    }
    let mut solver = ExplicitStrands::new(&model, ExplicitConfig::default()).unwrap();
    let mut lowest: f64 = 0.0;
    while solver.time() < 2.0 {
        solver.advance(200).unwrap();
        for (m, f) in solver.motions().iter().zip(model.fibers()) {
            for &v in f.shape.vertices() {
                lowest = lowest.min(m.pose.transform_point(v).y);
            }
        }
    }
    let fastest = solver
        .motions()
        .iter()
        .map(|m| m.linear_velocity.length())
        .fold(0.0, f64::max);
    eprintln!("deepest corner {lowest:.5} m, fastest cell {fastest:.2e} m/s");
    assert!(lowest > -0.45 * 0.02);
    assert!(fastest < 2e-3);
    assert!(solver.damage().iter().all(|&d| d == 0.0));
}

/// Two sticks laid across each other, `gap` apart, and the radius of their inner circle.
fn crossed(gap: f64) -> (Weave, f64) {
    let radius = 0.03;
    let inner = radius * 0.75_f64.sqrt();
    let stick = |middle: Vec3, half: Vec3| {
        [middle - half, middle + half]
            .map(|position| StrandPoint {
                position,
                corner: Vec3::Y,
                radius,
                joint: false,
                carried: 0.0,
                stiffness: 1.0,
            })
            .to_vec()
    };
    let weave = WeaveDesc {
        paths: vec![
            stick(Vec3::Y * inner, Vec3::X * 0.3),
            stick(Vec3::Y * (3.0 * inner + gap), Vec3::Z * 0.3),
        ],
        cell_length: 0.6,
        grain: beech(),
        pin_below: None,
        seed: 3,
    }
    .build()
    .unwrap();
    (weave, inner)
}

/// The upper of two crossed sticks is pressed down until the contacts give by millimetres, for
/// `advance(loads)`, and then let go.
fn press_and_let_go(weave: &Weave, step: f64, mut advance: impl FnMut(&[CellLoad])) {
    let mut loads = vec![CellLoad::default(); weave.model.fibers().len()];
    let upper: Vec<usize> = weave.strands[1].iter().map(|&i| i as usize).collect();
    let mass: f64 = upper
        .iter()
        .map(|&i| weave.model.fibers()[i].mass.mass)
        .sum();
    for &i in &upper {
        // Contact stiffness of two equal cells times 3 mm.
        let push = 0.03 * mass / (2.0 * step * step) * 0.003;
        loads[i].force = -Vec3::Y * (push / upper.len() as f64);
    }
    advance(&loads);
    advance(&vec![CellLoad::default(); loads.len()]);
}

/// Energy of motion and height of all cells (J).
fn motion_and_height(model: &StrandModel, motions: &[RigidCellMotion]) -> f64 {
    let cells = model.fibers().iter().zip(motions);
    let each = cells.map(|(f, m)| {
        let turn = m.pose.rotation.conjugate() * m.angular_velocity;
        let spin = 0.5 * turn.dot(f.mass.inertia * turn);
        let slide = 0.5 * f.mass.mass * m.linear_velocity.length_squared();
        slide + spin + f.mass.mass * 9.81 * m.pose.position.y
    });
    each.sum()
}

#[test]
fn squeezed_sticks_give_back_less_with_a_rebound_and_never_more_than_was_put_in() {
    let (weave, _) = crossed(0.001);
    let mut found = Vec::new();
    for rebound in [None, Some(4.0)] {
        let config = ExplicitConfig {
            rebound,
            ..Default::default()
        };
        let mut solver = ExplicitStrands::new(&weave.model, config).unwrap();
        let step = solver.step_size();
        let start = motion_and_height(&weave.model, &solver.motions());
        let (mut work, mut most) = (0.0, f64::NEG_INFINITY);
        press_and_let_go(&weave, step, |loads| {
            solver.set_loads(loads).unwrap();
            for _ in 0..400 {
                let before = solver.motions();
                solver.advance(1).unwrap();
                for ((a, b), load) in before.iter().zip(solver.motions()).zip(loads) {
                    work += load.force.dot(b.pose.position - a.pose.position);
                }
                let gained = motion_and_height(&weave.model, &solver.motions()) - start;
                most = most.max(gained - work);
            }
        });
        let gained = motion_and_height(&weave.model, &solver.motions()) - start;
        let leap = solver
            .motions()
            .iter()
            .map(|m| m.linear_velocity.y)
            .fold(0.0, f64::max);
        eprintln!(
            "rebound {rebound:?}: {work:.2} J put in, {gained:.2} J given back, at most {most:.2e} J more than put in; up at {leap:.2} m/s, fastest {:.2} m/s",
            solver.fastest()
        );
        assert!(most < 1e-3 * work, "{most} J from nothing");
        assert!(solver.fastest() >= leap);
        found.push((leap, gained / work));
    }
    // The lower stick may leave the ground at the rebound, and the upper one leave it as fast.
    let [free, held] = [found[0], found[1]];
    assert!(held.0 <= 8.0 && held.0 > 0.0, "{found:?}");
    assert!(free.0 > 2.0 * held.0, "{found:?}");
    assert!(free.1 > 4.0 * held.1, "{found:?}");
    for rebound in [Some(0.0), Some(f64::NAN)] {
        let config = ExplicitConfig {
            rebound,
            ..Default::default()
        };
        assert!(ExplicitStrands::new(&weave.model, config).is_err());
    }
}

#[test]
fn sticks_that_fall_side_by_side_see_each_other_when_one_is_stopped() {
    let (weave, _) = crossed(0.02);
    let mut model = weave.model.clone();
    for i in 0..model.fibers().len() as u64 {
        let mut motion = model.fiber(i).unwrap().motion;
        motion.pose.position += Vec3::Y * 0.004;
        motion.linear_velocity = Vec3::Y * -24.0;
        model.set_motion(i, motion).unwrap();
    }
    let upper = weave.strands[1][0] as usize;
    let run = |batch: usize| {
        let mut solver = ExplicitStrands::new(&model, ExplicitConfig::default()).unwrap();
        for _ in 0..800 / batch {
            solver.advance(batch).unwrap();
        }
        let motion = solver.motions()[upper];
        eprintln!(
            "{batch} steps a call: upper stick {:.2} m/s at {:.1} mm, fastest {:.2} m/s",
            motion.linear_velocity.y,
            1e3 * motion.pose.position.y,
            solver.fastest()
        );
        let [depth, speed] = solver.missed();
        assert!(
            depth < 0.15 * 0.026,
            "{depth} m into each other at {speed} m/s"
        );
        (motion.linear_velocity.y, solver.fastest())
    };
    let (each, many) = (run(1), run(800));
    assert!((many.0 - each.0).abs() < 1.0, "{each:?} {many:?}");
    assert!((many.1 - each.1).abs() < 1.0, "{each:?} {many:?}");
}

#[test]
fn a_stray_pair_among_many_slow_cells_misses_no_contact() {
    // Thousands of short strands at rest beside two sticks that fly at the ground alike.
    let inner = 0.03 * 0.75_f64.sqrt();
    let point = |position: Vec3| StrandPoint {
        position,
        corner: Vec3::Y,
        radius: 0.03,
        joint: false,
        carried: 0.0,
        stiffness: 1.0,
    };
    let stick = |middle: Vec3, half: Vec3| vec![point(middle - half), point(middle + half)];
    let mut paths = vec![
        stick(Vec3::Y * (inner + 0.004), Vec3::X * 0.3),
        stick(Vec3::Y * (3.0 * inner + 0.03), Vec3::Z * 0.3),
    ];
    for k in 0..4000 {
        let place = Vec3::new(
            2.0 + 0.3 * f64::from(k % 64),
            inner,
            0.3 * f64::from(k / 64),
        );
        paths.push(stick(place, Vec3::X * 0.05));
    }
    let weave = WeaveDesc {
        paths,
        cell_length: 0.6,
        grain: beech(),
        pin_below: None,
        seed: 3,
    }
    .build()
    .unwrap();
    let mut model = weave.model.clone();
    for &i in weave.strands[..2].iter().flatten() {
        let mut motion = model.fiber(i).unwrap().motion;
        motion.linear_velocity = Vec3::Y * -60.0;
        model.set_motion(i, motion).unwrap();
    }
    let flying = weave.strands[..2].iter().map(Vec::len).sum::<usize>();
    assert!(flying <= model.fibers().len() / 1000);
    let mut solver = ExplicitStrands::new(&model, ExplicitConfig::default()).unwrap();
    solver.advance(400).unwrap();
    let [depth, speed] = solver.missed();
    let upper = solver.motions()[weave.strands[1][0] as usize];
    eprintln!(
        "{} cells, deepest missed contact {:.3} mm at {speed:.1} m/s, upper stick {:.1} m/s",
        model.fibers().len(),
        1e3 * depth,
        upper.linear_velocity.y
    );
    assert!(depth < 0.15 * inner, "{depth}");
    assert!(upper.pose.position.y > 2.0 * inner);
}

#[test]
fn a_hit_that_runs_through_resting_sticks_is_seen_at_every_one() {
    let inner = 0.03 * 0.75_f64.sqrt();
    let point = |position: Vec3| StrandPoint {
        position,
        corner: Vec3::Y,
        radius: 0.03,
        joint: false,
        carried: 0.0,
        stiffness: 1.0,
    };
    // Every second stick lies across, each 7 mm from the next.
    let paths = (0..5).map(|k| {
        let middle = Vec3::X * (f64::from(k) * (2.0 * inner + 0.007));
        let half = if k % 2 == 0 { Vec3::Y } else { Vec3::Z } * 0.1;
        // Each stick has two cells and meets its neighbours in the middle of the first.
        vec![point(middle - half * 0.5), point(middle + half * 1.5)]
    });
    let weave = WeaveDesc {
        paths: paths.collect(),
        cell_length: 0.3,
        grain: beech(),
        pin_below: None,
        seed: 3,
    }
    .build()
    .unwrap();
    let mut model = weave.model.clone();
    for &i in &weave.strands[0] {
        let mut motion = model.fiber(i).unwrap().motion;
        motion.linear_velocity = Vec3::X * 40.0;
        model.set_motion(i, motion).unwrap();
    }
    let run = |batch: usize| {
        let mut solver = ExplicitStrands::new(&model, free(ExplicitConfig::default())).unwrap();
        for _ in 0..600 / batch {
            solver.advance(batch).unwrap();
        }
        let speeds: Vec<f64> = weave
            .strands
            .iter()
            .map(|s| solver.motions()[s[0] as usize].linear_velocity.x)
            .collect();
        let [depth, _] = solver.missed();
        eprintln!(
            "{batch} steps a call: {speeds:.2?} m/s, missed {:.3} mm",
            1e3 * depth
        );
        assert_eq!(depth, 0.0);
        speeds
    };
    let (each, many) = (run(1), run(600));
    assert!(each[4] > 1.0, "the hit does not get through: {each:?}");
    for (a, b) in each.iter().zip(&many) {
        assert!((a - b).abs() < 1e-6, "{each:?} {many:?}");
    }
}

/// A stick along X flies down at 10 m/s, turning about its own axis at `spin` rad/s, over a hundred
/// sticks that lie across below it: `far` away, the last five `near` (m).
fn over_many(spin: f64, near: f64, far: f64) -> StrandModel {
    let inner = 0.005 * 0.75_f64.sqrt();
    let stick = |middle: Vec3, half: Vec3| {
        [middle - half, middle + half]
            .map(|position| StrandPoint {
                position,
                corner: Vec3::Y,
                radius: 0.005,
                joint: false,
                carried: 0.0,
                stiffness: 1.0,
            })
            .to_vec()
    };
    let across = |k: i32, gap: f64| {
        let place = Vec3::new(0.02 * f64::from(k) - 0.99, -2.0 * inner - gap, 0.0);
        stick(place, Vec3::Z * 0.05)
    };
    let mut paths = vec![stick(Vec3::ZERO, Vec3::X)];
    paths.extend((0..100).filter(|k| k % 20 != 10).map(|k| across(k, far)));
    paths.extend((0..100).filter(|k| k % 20 == 10).map(|k| across(k, near)));
    let weave = WeaveDesc {
        paths,
        cell_length: 1.0,
        grain: beech(),
        pin_below: None,
        seed: 3,
    }
    .build()
    .unwrap();
    let mut model = weave.model.clone();
    for &i in &weave.strands[0] {
        let mut motion = model.fiber(i).unwrap().motion;
        motion.linear_velocity = Vec3::Y * -10.0;
        motion.angular_velocity = Vec3::X * spin;
        model.set_motion(i, motion).unwrap();
    }
    model
}

/// Momentum of all cells (kg m/s).
fn momentum(model: &StrandModel, motions: &[RigidCellMotion]) -> Vec3 {
    let cells = model.fibers().iter().zip(motions);
    cells.map(|(f, m)| m.linear_velocity * f.mass.mass).sum()
}

/// Shares of its momentum that the stick over many has passed on to the others, and that has got
/// lost, from the motions before and after.
fn passed_on(model: &StrandModel, after: &[RigidCellMotion]) -> [f64; 2] {
    let before: Vec<_> = model.fibers().iter().map(|f| f.motion).collect();
    let start = momentum(model, &before);
    let stick = before.iter().filter(|m| m.linear_velocity.y < 0.0).count();
    let mut others = after.to_vec();
    for motion in &mut others[..stick] {
        motion.linear_velocity = Vec3::ZERO;
    }
    let shares = [
        momentum(model, &others).length(),
        (momentum(model, after) - start).length(),
    ]
    .map(|p| p / start.length());
    eprintln!(
        "{:.4} of the momentum passed on, {:.1e} lost",
        shares[0], shares[1]
    );
    shares
}

/// Time (s) in which the stick over many hits the near ones and not yet the far ones.
const HIT: f64 = 2.8e-4;

#[test]
fn a_full_list_of_neighbours_keeps_the_closest() {
    let model = over_many(0.0, 0.001, 0.003);
    let mut solver = ExplicitStrands::new(&model, free(ExplicitConfig::default())).unwrap();
    solver.advance((HIT / solver.step_size()) as usize).unwrap();
    let [passed, lost] = passed_on(&model, &solver.motions());
    eprintln!("longest list {}", solver.fullest());
    assert!(solver.fullest() > 48);
    assert!(passed > 0.001, "{passed}");
    assert!(lost < 1e-9, "{lost}");
}

#[test]
fn turning_about_its_own_axis_does_not_fill_the_list_of_a_stick() {
    let model = over_many(2000.0, 0.001, 0.05);
    let mut solver = ExplicitStrands::new(&model, free(ExplicitConfig::default())).unwrap();
    solver.advance((HIT / solver.step_size()) as usize).unwrap();
    let [passed, lost] = passed_on(&model, &solver.motions());
    eprintln!("longest list {}", solver.fullest());
    assert!(solver.fullest() < 10);
    assert!(passed > 0.001, "{passed}");
    assert!(lost < 1e-9, "{lost}");
}

#[test]
fn resting_sticks_gain_nothing_from_a_rebound() {
    let (weave, _) = crossed(0.0);
    let config = ExplicitConfig {
        rebound: Some(4.0),
        ..Default::default()
    };
    let mut solver = ExplicitStrands::new(&weave.model, config).unwrap();
    let start = motion_and_height(&weave.model, &solver.motions());
    let mut most = f64::NEG_INFINITY;
    while solver.time() < 0.5 {
        solver.advance(20).unwrap();
        most = most.max(motion_and_height(&weave.model, &solver.motions()) - start);
    }
    let speeds = solver.motions();
    let last = speeds.iter().map(|m| m.linear_velocity.length());
    let last = last.fold(0.0, f64::max);
    eprintln!("at rest: at most {most:.2e} J gained, {last:.2e} m/s at the end");
    assert!(most < 1e-6, "{most}");
    assert!(last < 1e-3, "{last}");
}

#[test]
fn stick_dropped_across_another_stays_on_top_of_it() {
    let (weave, inner) = crossed(0.05);
    let config = ExplicitConfig {
        rebound: Some(4.0),
        ..Default::default()
    };
    for config in [ExplicitConfig::default(), config] {
        let mut solver = ExplicitStrands::new(&weave.model, config).unwrap();
        while solver.time() < 0.6 {
            solver.advance(100).unwrap();
        }
        let upper = mean_height(
            &solver,
            &weave.strands[1]
                .iter()
                .map(|&i| i as usize)
                .collect::<Vec<_>>(),
        );
        eprintln!(
            "upper stick at {upper:.4} m, stacked height {:.4} m",
            3.0 * inner
        );
        assert!((upper - 3.0 * inner).abs() < 0.002);
    }
}

/// Strength of green beech in bending: 62.9 MPa for a rod of 20 mm, and thinner rods stronger.
fn yielding() -> Yielding {
    Yielding {
        bending: 62.9 / 24.5,
        size: 0.02,
        exponent: 0.11,
    }
}

/// Section of a six-sided rod whose pressed side is crushed, cut into thin strips.
struct Strips {
    /// Height over the middle and share of the area of each strip.
    strips: Vec<[f64; 2]>,
    crushed: Vec<f64>,
    corner: f64,
    area: f64,
    curve: f64,
    crushing: f64,
}

impl Strips {
    /// `upright` puts a corner at the top, otherwise a flat side.
    fn new(thickness: f64, corner: f64, upright: bool) -> Self {
        let flat = 0.75_f64.sqrt() * corner;
        let count = 400;
        let top = if upright { corner } else { flat };
        let mut strips: Vec<[f64; 2]> = (0..count)
            .map(|i| {
                let y = top * (2.0 * (f64::from(i) + 0.5) / f64::from(count) - 1.0);
                let width = if upright {
                    (2.0 * flat).min(2.0 * (corner - y.abs()) * 3.0_f64.sqrt())
                } else {
                    2.0 * (corner - y.abs() / 3.0_f64.sqrt())
                };
                [y, width]
            })
            .collect();
        let whole: f64 = strips.iter().map(|s| s[1]).sum();
        strips.iter_mut().for_each(|s| s[1] /= whole);
        Self {
            crushed: vec![0.0; strips.len()],
            strips,
            corner,
            area: 1.5 * 3.0_f64.sqrt() * corner * corner,
            curve: 0.0,
            crushing: beech().compression * (0.02 / thickness).powf(0.11),
        }
    }

    /// Moment without a pull at the curvature `curve`, after crushing what must yield.
    fn bend(&mut self, grain: &Grain, curve: f64) -> f64 {
        let stress = |shift: f64, y: f64, crushed: f64| {
            (grain.young * (curve * y - shift - crushed)).max(-self.crushing)
        };
        let (mut low, mut high) = (-0.1, 0.1);
        for _ in 0..50 {
            let shift = 0.5 * (low + high);
            let cells = self.strips.iter().zip(&self.crushed);
            let force: f64 = cells.map(|(s, c)| s[1] * stress(shift, s[0], *c)).sum();
            if force > 0.0 {
                low = shift
            } else {
                high = shift
            }
        }
        self.curve = curve;
        let mut moment = 0.0;
        for (s, crushed) in self.strips.iter().zip(&mut self.crushed) {
            let found = stress(low, s[0], *crushed);
            *crushed = curve * s[0] - low - found / grain.young;
            moment += self.area * s[1] * found * s[0];
        }
        moment
    }

    /// Curvature under the moment `moment`.
    fn under(&mut self, grain: &Grain, moment: f64) -> f64 {
        let (mut low, mut high) = (-60.0, 60.0);
        let before = self.crushed.clone();
        for _ in 0..50 {
            let curve = 0.5 * (low + high);
            self.crushed.clone_from(&before);
            if self.bend(grain, curve) < moment {
                low = curve
            } else {
                high = curve
            }
        }
        self.curve
    }

    fn modulus(&self) -> f64 {
        self.area * self.corner * 5.0 / 24.0
    }
}

/// One strand held at its foot and pushed sideways at its end.
struct Twig {
    weave: Weave,
    solver: ExplicitStrands,
    side: Vec3,
    corner: f64,
    /// Way, force and work of the end.
    way: f64,
    force: f64,
    work: f64,
}

impl Twig {
    fn new(thickness: f64, side: Vec3) -> Self {
        // A round rod of this thickness has the same area.
        let corner = 0.5 * thickness / 0.9094;
        let grain = beech();
        let weave = bundle(
            0,
            corner,
            Vec3::X * 15.0 * thickness,
            thickness,
            grain,
            true,
        );
        let config = ExplicitConfig {
            yielding: Some(yielding()),
            ..bonds_only()
        };
        Self {
            solver: ExplicitStrands::new(&weave.model, config).unwrap(),
            weave,
            side,
            corner,
            way: 0.0,
            force: 0.0,
            work: 0.0,
        }
    }

    fn places(&self) -> Vec<f64> {
        let cells = self.weave.strands[0].iter();
        cells
            .map(|&id| self.weave.model.fiber(id).unwrap().rest.position.x)
            .collect()
    }

    /// Joints that can bend: their distance to the pushed cell and the length each stands for.
    fn joints(&self) -> Vec<[f64; 2]> {
        let at = self.places();
        let end = at[at.len() - 1];
        let pairs = at.windows(2);
        pairs
            .map(|w| [end - 0.5 * (w[0] + w[1]), w[1] - w[0]])
            .collect()
    }

    fn torn(&self) -> bool {
        self.solver.damage().iter().any(|&d| d >= 1.0)
    }

    /// Change the force to `force` over `time`, slowly at both ends so that the twig does not swing; stops once a joint tears.
    fn push(&mut self, force: f64, time: f64) {
        let (start, from) = (self.solver.time(), self.force);
        let last = self.weave.model.fibers().len() - 1;
        let mut loads = vec![CellLoad::default(); last + 1];
        while self.solver.time() < start + time && !self.torn() {
            let share = ((self.solver.time() - start) / time).min(1.0);
            self.force = from + (force - from) * 0.5 * (1.0 - (std::f64::consts::PI * share).cos());
            loads[last].force = self.side * self.force;
            self.solver.set_loads(&loads).unwrap();
            self.solver.advance(20).unwrap();
            let rest = self.weave.model.fibers()[last].rest.position;
            let way = (self.solver.motions()[last].pose.position - rest).dot(self.side);
            self.work += self.force * (way - self.way);
            self.way = way;
        }
    }
}

/// Way of the end when each joint bends as the strips say, and the strips of all joints.
fn bent(twig: &Twig, strips: &mut [Strips], force: f64) -> f64 {
    let joints = twig.joints();
    let bends = joints.iter().zip(strips);
    bends
        .map(|([arm, length], s)| s.under(&beech(), force * arm) * length * arm)
        .sum()
}

#[test]
fn a_twig_is_crushed_on_the_pressed_side_and_breaks_at_the_strength_of_its_thickness() {
    for (thickness, side, upright) in [
        (0.02, Vec3::Y, true),
        (0.02, Vec3::Z, false),
        (0.02, Vec3::NEG_Y, true),
        (0.007, Vec3::Z, false),
    ] {
        let mut twig = Twig::new(thickness, side);
        // The corner axis of the strand decides which way a corner points.
        let x = Vec3::X.any_orthonormal_vector();
        let upright = if x.dot(Vec3::Y).abs() > 0.5 {
            upright
        } else {
            !upright
        };
        let joints = twig.joints();
        let make = || Strips::new(thickness, twig.corner, upright);
        let mut strips: Vec<Strips> = joints.iter().map(|_| make()).collect();
        let strength = 62.9e6 * (0.02 / thickness).powf(0.11);
        let limit = strength * strips[0].modulus() / joints[0][0];
        let mut expected = 0.0;
        let mut old = [0.0; 2];
        for share in [0.2, 0.4, 0.6, 0.8, 0.95] {
            twig.push(share * limit, 0.08);
            let way = bent(&twig, &mut strips, twig.force);
            eprintln!(
                "{:.0} mm at {share}: {:.4} m, strips {way:.4} m",
                1e3 * thickness,
                twig.way
            );
            assert!((twig.way / way - 1.0).abs() < 0.05);
            expected += 0.5 * (old[1] + twig.force) * (way - old[0]);
            old = [way, twig.force];
        }
        assert!(
            (twig.work / expected - 1.0).abs() < 0.06,
            "{} {expected}",
            twig.work
        );
        assert!(!twig.torn());
        twig.push(1.2 * limit, 0.12);
        eprintln!("breaks at {:.3} of the limit", twig.force / limit);
        assert!(twig.torn());
        assert!((twig.force / limit - 1.0).abs() < 0.03);
    }
}

#[test]
fn a_twig_let_go_keeps_a_bend_and_the_lost_work_is_the_crushing() {
    let mut twig = Twig::new(0.02, Vec3::Y);
    let joints = twig.joints();
    let upright = Vec3::X.any_orthonormal_vector().dot(Vec3::Y).abs() > 0.5;
    let mut strips: Vec<Strips> = joints
        .iter()
        .map(|_| Strips::new(0.02, twig.corner, upright))
        .collect();
    let limit = 62.9e6 * strips[0].modulus() / joints[0][0];
    twig.push(0.9 * limit, 0.2);
    let bent_way = twig.way;
    let put_in = twig.work;
    bent(&twig, &mut strips, 0.9 * limit);
    twig.push(0.0, 0.2);
    twig.push(0.0, 0.1);
    let left = bent(&twig, &mut strips, 0.0);
    let back = put_in - twig.work;
    // What an elastic rod gives back on the way from the full load.
    let elastic = 0.5 * 0.9 * limit * (bent_way - twig.way);
    eprintln!(
        "bent {bent_way:.4} m, left {:.4} m, strips {left:.4} m",
        twig.way
    );
    eprintln!("put in {put_in:.4} J, given back {back:.4} J, elastic {elastic:.4} J");
    assert!((twig.way / left - 1.0).abs() < 0.1);
    assert!((back / elastic - 1.0).abs() < 0.05);
    assert!(twig.work > 0.0);
    assert!(!twig.torn());
}

#[test]
fn bending_to_and_fro_never_gives_energy() {
    let mut twig = Twig::new(0.02, Vec3::Y);
    let limit = 62.9e6 * 5.0 / 24.0 * 1.5 * 3.0_f64.sqrt() * twig.corner.powi(3);
    let push = 0.85 * limit / twig.joints()[0][0];
    let mut rounds = Vec::new();
    for _ in 0..5 {
        let before = twig.work;
        twig.push(push, 0.1);
        twig.push(-push, 0.2);
        twig.push(0.0, 0.1);
        rounds.push(twig.work - before);
    }
    eprintln!("work of each round (J): {rounds:.5?}");
    assert!(!twig.torn());
    assert!(rounds[0] > 0.0);
    // Rounds that crush nothing may only swing, not gain.
    assert!(rounds.iter().all(|w| *w > -1e-3 * rounds[0]));
}

#[cfg(feature = "gpu")]
mod gpu {
    use super::*;
    use molla_compute::Engine;
    use molla_solvers::strands::GpuExplicitStrands;

    #[test]
    #[ignore = "requires a GPU"]
    fn gpu_steps_follow_the_cpu_through_bending_and_tearing() {
        let engine = Engine::new_gpu().unwrap();
        let grain = Grain {
            scatter: 0.15,
            ..beech()
        };
        let weave = bundle(2, 0.012, Vec3::X * 0.9, 0.06, grain, true);
        let config = ExplicitConfig {
            ground_height: Some(-0.12),
            ..Default::default()
        };
        let mut cpu = ExplicitStrands::new(&weave.model, config).unwrap();
        let mut gpu = GpuExplicitStrands::new(&engine, &weave.model, config).unwrap();
        let cells = tip(&weave, 0.9, 0.2);
        let mut loads = vec![CellLoad::default(); weave.model.fibers().len()];
        let mut torn = [0, 0];
        for round in 0..100 {
            if round == 0 || round == 40 {
                let push = if round == 0 { 400.0 } else { 12000.0 };
                for &i in &cells {
                    loads[i].force = -Vec3::Y * (push / cells.len() as f64);
                    loads[i].air = Vec3::Z * 20.0;
                    loads[i].drag = 0.01;
                }
                cpu.set_loads(&loads).unwrap();
                gpu.set_loads(&engine, &loads).unwrap();
            }
            cpu.advance(50).unwrap();
            gpu.advance(&engine, 50).unwrap();
            let state = gpu.read(&engine).unwrap();
            let gap = cpu
                .motions()
                .iter()
                .zip(&state.motions)
                .map(|(a, b)| a.pose.position.distance(b.pose.position))
                .fold(0.0, f64::max);
            let count = |d: &[f64]| d.iter().filter(|&&d| d >= 1.0).count();
            torn = [count(&cpu.damage()), count(&state.damage)];
            if round % 10 == 9 {
                eprintln!("step {}: gap {gap:.2e} m, torn {torn:?}", 50 * (round + 1));
            }
            if round < 40 {
                assert_eq!(torn, [0, 0]);
            }
            if torn == [0, 0] {
                assert!(gap < 2e-6, "gap {gap} in round {round}");
            }
        }
        assert!(torn[0] > 20);
        assert!(torn[0].abs_diff(torn[1]) * 10 < torn[0]);
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn gpu_joints_are_crushed_as_on_the_cpu() {
        let engine = Engine::new_gpu().unwrap();
        for (rings, push) in [(0, 40.0), (2, 3500.0), (2, 9000.0)] {
            let grain = Grain {
                scatter: 0.15,
                ..beech()
            };
            let weave = bundle(rings, 0.012, Vec3::X * 0.9, 0.06, grain, true);
            let config = ExplicitConfig {
                yielding: Some(yielding()),
                ..bonds_only()
            };
            let mut cpu = ExplicitStrands::new(&weave.model, config).unwrap();
            let mut gpu = GpuExplicitStrands::new(&engine, &weave.model, config).unwrap();
            let cells = tip(&weave, 0.9, 0.1);
            let mut loads = vec![CellLoad::default(); weave.model.fibers().len()];
            let (mut most, mut gap) = (0.0_f64, 0.0);
            for round in 0..120 {
                let share = if round < 60 {
                    f64::from(round) / 60.0
                } else {
                    0.0
                };
                for &i in &cells {
                    loads[i].force =
                        Vec3::new(0.0, -0.8, 0.6) * (push * share / cells.len() as f64);
                }
                cpu.set_loads(&loads).unwrap();
                gpu.set_loads(&engine, &loads).unwrap();
                cpu.advance(100).unwrap();
                gpu.advance(&engine, 100).unwrap();
                let state = gpu.read(&engine).unwrap();
                let (a, b) = (cpu.motions(), &state.motions);
                let apart = a
                    .iter()
                    .zip(b)
                    .map(|(a, b)| a.pose.position.distance(b.pose.position));
                gap = apart.fold(0.0, f64::max);
                let rest = weave.model.fibers().iter();
                let ways = a
                    .iter()
                    .zip(rest)
                    .map(|(a, r)| a.pose.position.distance(r.rest.position));
                most = ways.fold(most, f64::max);
                let most_worn = |d: &[f64]| d.iter().copied().fold(0.0, f64::max);
                let worn = [most_worn(&cpu.damage()), most_worn(&state.damage)];
                if round % 6 == 5 {
                    eprintln!(
                        "round {round}: gap {gap:.2e} m of {most:.4} m, most damage {worn:.4?}"
                    );
                }
                assert!(worn == [0.0; 2] || push > 8000.0);
                // Once a bond has begun to tear, small differences grow.
                if worn == [0.0; 2] {
                    assert!(
                        gap < 1e-3 * most + 2e-6,
                        "gap {gap} of {most} in round {round}"
                    );
                }
            }
            eprintln!("{rings} rings: gap {gap:.2e} m of {most:.3} m");
        }
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn restored_strands_go_on_as_if_never_stopped() {
        let engine = Engine::new_gpu().unwrap();
        let weave = bundle(2, 0.012, Vec3::X * 0.9, 0.06, beech(), true);
        let config = ExplicitConfig {
            ground_height: Some(-0.12),
            ..Default::default()
        };
        let mut loads = vec![CellLoad::default(); weave.model.fibers().len()];
        let cells = tip(&weave, 0.9, 0.2);
        for &i in &cells {
            loads[i].force = -Vec3::Y * (12000.0 / cells.len() as f64);
        }
        let start = || {
            let mut strands = GpuExplicitStrands::new(&engine, &weave.model, config).unwrap();
            strands.set_loads(&engine, &loads).unwrap();
            strands
        };
        let mut first = start();
        let mut torn = 0;
        while torn == 0 {
            first.advance(&engine, 51).unwrap();
            let damage = first.read(&engine).unwrap().damage;
            torn = damage.iter().filter(|&&d| d >= 1.0).count();
            assert!(first.time() < 1.0);
        }
        let saved = first.save(&engine).unwrap();
        let mut second = start();
        second.advance(&engine, 7).unwrap();
        second.restore(&engine, &saved).unwrap();
        assert_eq!(first.time(), second.time());
        for strands in [&mut first, &mut second] {
            strands.advance(&engine, 501).unwrap();
        }
        assert!(first.save(&engine).unwrap() == second.save(&engine).unwrap());
        assert!(first.save(&engine).unwrap() != saved);
        assert!(second.restore(&engine, &saved[1..]).is_err());
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn gpu_contacts_spring_back_like_those_of_the_cpu() {
        let engine = Engine::new_gpu().unwrap();
        let (weave, _) = crossed(0.001);
        for rebound in [None, Some(4.0)] {
            let config = ExplicitConfig {
                rebound,
                ..Default::default()
            };
            let mut cpu = ExplicitStrands::new(&weave.model, config).unwrap();
            let mut gpu = GpuExplicitStrands::new(&engine, &weave.model, config).unwrap();
            let step = cpu.step_size();
            press_and_let_go(&weave, step, |loads| {
                cpu.set_loads(loads).unwrap();
                gpu.set_loads(&engine, loads).unwrap();
                cpu.advance(400).unwrap();
                gpu.advance(&engine, 400).unwrap();
            });
            let there = gpu.read(&engine).unwrap();
            assert!((there.fastest - cpu.fastest()).abs() < 0.02 * cpu.fastest());
            assert!((there.missed[0] - cpu.missed()[0]).abs() < 2e-5);
            let there = there.motions;
            for (a, b) in cpu.motions().iter().zip(&there) {
                let [a, b] = [a, b].map(|m| m.linear_velocity);
                eprintln!("rebound {rebound:?}: {a:.3} and {b:.3} m/s");
                assert!(a.distance(b) < 0.02 * a.length() + 1e-3);
            }
        }
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn gpu_lists_keep_the_closest_neighbours_too() {
        let engine = Engine::new_gpu().unwrap();
        for (spin, far) in [(0.0, 0.003), (2000.0, 0.05)] {
            let model = over_many(spin, 0.001, far);
            let config = free(ExplicitConfig::default());
            let mut solver = GpuExplicitStrands::new(&engine, &model, config).unwrap();
            let steps = (HIT / solver.step_size()) as usize;
            solver.advance(&engine, steps).unwrap();
            let state = solver.read(&engine).unwrap();
            let [passed, lost] = passed_on(&model, &state.motions);
            eprintln!("longest list {}", state.fullest);
            assert!(passed > 0.001, "{passed}");
            assert!(lost < 1e-5, "{lost}");
            assert_eq!(state.lists_cut(), spin == 0.0);
        }
    }

    /// Step cost of straight bundles of growing size: `cargo test ... measure -- --ignored`.
    #[test]
    #[ignore = "requires a GPU; prints timings"]
    fn measure_step_cost() {
        let engine = Engine::new_gpu().unwrap();
        for (rings, law) in [3, 7, 13, 20]
            .into_iter()
            .flat_map(|r| [(r, None), (r, Some(yielding()))])
        {
            let weave = bundle(rings, 0.0115, Vec3::Y * 3.0, 0.1, beech(), true);
            let mut gpu = GpuExplicitStrands::new(
                &engine,
                &weave.model,
                ExplicitConfig {
                    yielding: law,
                    ..Default::default()
                },
            )
            .unwrap();
            gpu.advance(&engine, 200).unwrap();
            gpu.read(&engine).unwrap();
            let start = std::time::Instant::now();
            for _ in 0..20 {
                gpu.advance(&engine, 200).unwrap();
            }
            let fullest = gpu.read(&engine).unwrap().fullest;
            eprintln!(
                "{:6} strands {:7} cells {:8} bonds: {:7.2} us per step, step {:.2e} s, fullest {fullest}, joints crushed: {}",
                weave.strands.len(),
                weave.model.fibers().len(),
                weave.model.bonds().len(),
                start.elapsed().as_secs_f64() * 1e6 / 4000.0,
                gpu.step_size(),
                law.is_some()
            );
        }
    }
}

#[test]
fn the_other_solvers_refuse_a_strength_by_direction() {
    use molla_solvers::strands::{
        CoupledConfig, RigidCoupling, StepConfig, step_coupled, step_coupled_exact, step_cpu,
    };
    let wood = bundle(0, 0.01, Vec3::X * 0.3, 0.1, beech(), true).model;
    let mut bonds = wood.bonds().to_vec();
    bonds.iter_mut().for_each(|b| b.strength = None);
    let plain = StrandModel::new(wood.fibers().to_vec(), bonds).unwrap();
    let config = StepConfig {
        coupled: Some(CoupledConfig::default()),
        ..Default::default()
    };
    let step = |which: usize, model: &StrandModel| {
        let (mut model, mut coupling) = (model.clone(), RigidCoupling::default());
        match which {
            0 => step_cpu(&mut model, config).map(|_| ()),
            1 => step_coupled(&mut model, config, &mut coupling).map(|_| ()),
            _ => step_coupled_exact(&mut model, config, &mut coupling).map(|_| ()),
        }
    };
    for which in 0..3 {
        let error = step(which, &wood).unwrap_err();
        assert!(error.to_string().contains("strength"), "{which}: {error}");
        step(which, &plain).unwrap();
    }
}
