//! Where the energy of a falling tree goes when it lands, measured from saved states.
use super::big_tree_model::{BEECH, rebound};
use super::big_tree_saves::Saved;
use super::big_tree_sim::{G, TreeSim};
use super::trunk_snap::{SHAPE, config};
use molla_math::Vec3;
use molla_solvers::strands::Bond;
use std::path::Path;

/// Strain energy in a bond (J), its first cell and second cell being at `poses`.
pub(super) fn strain(bond: &Bond, poses: [molla_math::Transform; 2], damage: f64) -> f64 {
    if damage >= 1.0 {
        return 0.0;
    }
    let [p, q] = poses;
    let back = p.rotation.conjugate();
    let gap = back * (q.transform_point(bond.anchors[1]) - p.transform_point(bond.anchors[0]));
    let turn = (back * q.rotation * bond.rest_rotation.conjugate()).to_scaled_axis();
    let half = |x: Vec3, soft: Vec3| 0.5 * (x * x / soft).element_sum();
    (1.0 - damage)
        * (half(gap - bond.rest_offset, bond.material.translation)
            + half(turn, bond.material.rotation))
}

/// Leaves off the tree: number, mean height and velocity, and how many hang above 3 m.
fn loose_leaves(sim: &TreeSim) -> String {
    let all: Vec<_> = sim.foliage.twigs.iter().flat_map(|t| &t.blades).collect();
    let loose: Vec<_> = all.iter().filter(|b| !b.body.attached).collect();
    let n = loose.len().max(1) as f64;
    let mean = |f: &dyn Fn(usize) -> Vec3| (0..loose.len()).map(f).sum::<Vec3>() / n;
    format!(
        "{} of {} leaves loose, mean place {:.1}, mean velocity {:.2}, above 3 m {}, mean time loose {:.2} s",
        loose.len(),
        all.len(),
        mean(&|i| loose[i].body.position),
        mean(&|i| loose[i].body.velocity),
        loose.iter().filter(|b| b.body.position.y > 3.0).count(),
        mean(&|i| Vec3::X * loose[i].body.age).x
    )
}

#[test]
#[ignore = "requires a GPU and saved states; a few minutes"]
fn explore_landing() {
    let folder = std::env::var("TREE_STATES").unwrap();
    let mut config = config();
    if std::env::var_os("TREE_REBOUND").is_some() {
        config.rebound = Some(rebound());
    }
    eprintln!("rebound {:?} m/s", config.rebound);
    let mut sim = TreeSim::new(SHAPE.grow(BEECH).unwrap(), config).unwrap();
    let go_to = |sim: &mut TreeSim, name: &str| {
        let mut saved = Saved::load(&Path::new(&folder).join(name)).unwrap();
        sim.restore(&mut saved).unwrap();
    };
    let shown: &[&str] = if std::env::var_os("TREE_LEAVES").is_some() {
        &["2.5", "3.0", "3.5", "4.0", "4.5", "5.0", "5.5"]
    } else {
        &[]
    };
    for name in shown {
        go_to(&mut sim, &format!("{name}.tree"));
        let speeds: Vec<f64> = sim
            .state
            .motions
            .iter()
            .map(|m| m.linear_velocity.length())
            .collect();
        let over = |v: f64| speeds.iter().filter(|s| **s > v).count();
        eprintln!(
            "state {name}: {}; cells over 10 m/s {}, 30 m/s {}",
            loose_leaves(&sim),
            over(10.0),
            over(30.0)
        );
    }
    go_to(&mut sim, "3.5.tree");
    let bonds = sim.tree.model.bonds().to_vec();
    let cells = sim.tree.model.fibers().to_vec();
    // Heights at which the strands of the stem are torn below the rope.
    let mut tears = Vec::new();
    let mut first = 0;
    for ids in &sim.tree.strands {
        let joints = first..first + ids.len() - 1;
        first = joints.end;
        let foot = |i: &usize| cells[bonds[*i].fibers[0] as usize].rest.position.y;
        let torn = joints.filter(|i| sim.state.damage[*i] >= 1.0 && foot(i) < 4.3);
        let heights: Vec<f64> = torn.map(|i| foot(&i)).collect();
        tears.push(heights);
    }
    let highest = tears.iter().filter_map(|h| h.last().copied());
    let mut highest: Vec<f64> = highest.collect();
    highest.sort_by(f64::total_cmp);
    let at = |share: f64| highest[(share * (highest.len() - 1) as f64) as usize];
    let mean = highest.iter().sum::<f64>() / highest.len() as f64;
    let spread = highest.iter().map(|h| (h - mean).powi(2)).sum::<f64>() / highest.len() as f64;
    eprintln!(
        "strands torn below the rope {}, tears a strand {:.2}, highest tear mean {mean:.2} m, spread {:.2} m, tenth {:.2}, median {:.2}, nine tenths {:.2} m",
        highest.len(),
        tears.iter().map(Vec::len).sum::<usize>() as f64 / highest.len() as f64,
        spread.sqrt(),
        at(0.1),
        at(0.5),
        at(0.9)
    );
    let mut of_cell = vec![Vec::new(); cells.len()];
    for (k, bond) in bonds.iter().enumerate() {
        bond.fibers
            .iter()
            .for_each(|&i| of_cell[i as usize].push(k));
    }
    let strains = |sim: &TreeSim| -> Vec<f64> {
        bonds
            .iter()
            .zip(&sim.state.damage)
            .map(|(b, &d)| strain(b, b.fibers.map(|i| sim.state.motions[i as usize].pose), d))
            .collect()
    };
    let mut held = strains(&sim);
    // Energy that was in bonds when they tore, and jumps of speed by what went with them.
    let mut torn_energy = 0.0;
    let mut jumps = [(0usize, 0.0f64, 0.0f64); 4];
    let mut last_tear = vec![-1.0f64; cells.len()];
    let mut frame = 0;
    while sim.time < 4.05 {
        let before = sim.state.clone();
        let dt = if sim.time < 3.8 { 4e-3 } else { 1e-3 };
        sim.step(dt, &|_, _| Vec3::ZERO, &|_, _| Vec3::ZERO)
            .unwrap();
        let now = strains(&sim);
        for (k, bond) in bonds.iter().enumerate() {
            if sim.state.damage[k] >= 1.0 && before.damage[k] < 1.0 {
                torn_energy += held[k];
                bond.fibers
                    .iter()
                    .for_each(|&i| last_tear[i as usize] = sim.time);
            }
        }
        for (i, cell) in cells.iter().enumerate() {
            let [a, b] = [&before, &sim.state].map(|s| s.motions[i].linear_velocity.length());
            if b - a < 5.0 {
                continue;
            }
            let pose = sim.state.motions[i].pose;
            let half = cell
                .shape
                .vertices()
                .iter()
                .map(|v| pose.transform_point(*v).y);
            let ground = half.fold(f64::INFINITY, f64::min) < 0.005;
            // The tear may lie a cell or two further along the twig.
            let near = of_cell[i]
                .iter()
                .flat_map(|&k| bonds[k].fibers)
                .any(|j| sim.time - last_tear[j as usize] < 3.5e-3);
            let kind = usize::from(ground) + 2 * usize::from(near);
            let jump = &mut jumps[kind];
            *jump = (
                jump.0 + 1,
                jump.1.max(b),
                jump.2 + 0.5 * cell.mass.mass * (b * b - a * a),
            );
            if b > 35.0 {
                let stored: f64 = of_cell[i].iter().map(|&k| held[k]).sum();
                eprintln!(
                    "jump {:.3} s: cell {i} {:.1} g bundle {:.3} from {a:.1} to {b:.1} m/s, height {:.2}, ground {ground} tear {near}, own energy {:.2} J, strain about it {:.2} J",
                    sim.time,
                    1e3 * cell.mass.mass,
                    sim.tree.seats[i].radius,
                    pose.position.y,
                    0.5 * cell.mass.mass * b * b,
                    stored
                );
            }
        }
        held = now;
        frame += 1;
        if frame % 20 == 0 && sim.time > 3.9 {
            let pieces = sim.pieces();
            let small = pieces.iter().filter(|p| !p.rooted && p.mass < 100.0);
            let small: Vec<usize> = small.flat_map(|p| p.cells.iter().copied()).collect();
            let all: Vec<usize> = (0..cells.len()).collect();
            eprintln!(
                "overlap {:.3} s: {:.2} mm at most, {} loose cells; fastest in any step so far {:.1} m/s; deepest missed contact {:.2} mm at {:.1} m/s",
                sim.time,
                1e3 * sim.overlap(&small, &all),
                small.len(),
                sim.state.fastest,
                1e3 * sim.state.missed[0],
                sim.state.missed[1]
            );
        }
        if frame % 10 == 0 {
            let (mut moving, mut spin, mut lifted, mut up) = (0.0, 0.0, 0.0, 0.0);
            for (cell, m) in cells
                .iter()
                .zip(&sim.state.motions)
                .filter(|c| c.0.pin.is_none())
            {
                let mass = cell.mass.mass;
                moving += 0.5 * mass * m.linear_velocity.length_squared();
                let along = m.pose.rotation.conjugate() * m.angular_velocity;
                spin += 0.5 * along.dot(cell.mass.inertia * along);
                lifted += mass * G * m.pose.position.y;
                up += 0.5 * mass * m.linear_velocity.y.max(0.0).powi(2);
            }
            eprintln!(
                "energy {:.3} s: motion {:.1} spin {:.1} height {:.1} strain {:.1} kJ; rising {:.2} kJ; in torn bonds so far {:.1} kJ; fastest {:.1} m/s",
                sim.time,
                moving / 1e3,
                spin / 1e3,
                lifted / 1e3,
                held.iter().sum::<f64>() / 1e3,
                up / 1e3,
                torn_energy / 1e3,
                sim.speeds()[0]
            );
        }
    }
    for (kind, (count, fastest, gain)) in ["neither", "ground", "tear", "tear and ground"]
        .into_iter()
        .zip(jumps)
    {
        eprintln!(
            "jumps with {kind}: {count}, up to {fastest:.1} m/s, {:.2} kJ gained",
            gain / 1e3
        );
    }
}

/// Motion with spin, height and strain energy of the whole tree (kJ).
fn energies(sim: &TreeSim, bonds: &[Bond]) -> [f64; 3] {
    let cells = sim.tree.model.fibers();
    let (mut moving, mut lifted) = (0.0, 0.0);
    for (cell, m) in cells.iter().zip(&sim.state.motions) {
        if cell.pin.is_none() {
            let along = m.pose.rotation.conjugate() * m.angular_velocity;
            moving += 0.5 * cell.mass.mass * m.linear_velocity.length_squared()
                + 0.5 * along.dot(cell.mass.inertia * along);
            lifted += cell.mass.mass * G * m.pose.position.y;
        }
    }
    let held = bonds.iter().zip(&sim.state.damage).map(|(b, &d)| {
        let poses = b.fibers.map(|i| sim.state.motions[i as usize].pose);
        strain(b, poses, d)
    });
    [moving, lifted, held.sum::<f64>()].map(|e| e / 1e3)
}

/// The landing stepped as in the film: energy, top speed, missed contacts and the deepest overlaps.
#[test]
#[ignore = "requires a GPU and a saved state; a few minutes"]
fn explore_contacts() {
    let state = std::env::var("TREE_STATE").unwrap();
    let mut config = config();
    if std::env::var_os("TREE_REBOUND").is_some() {
        config.rebound = Some(rebound());
    }
    let end: f64 = std::env::var("TREE_END").map_or(4.3, |s| s.parse().unwrap());
    let mut sim = TreeSim::new(SHAPE.grow(BEECH).unwrap(), config).unwrap();
    sim.restore(&mut Saved::load(Path::new(&state)).unwrap())
        .unwrap();
    let cells = sim.tree.model.fibers().to_vec();
    let bonds = sim.tree.model.bonds().to_vec();
    let all: Vec<usize> = (0..cells.len()).collect();
    let begun = sim.time;
    let start = std::time::Instant::now();
    let limit: f64 = std::env::var("TREE_LIMIT").map_or(600.0, |s| s.parse().unwrap());
    let keep = std::env::var_os("TREE_KEEP").map(std::path::PathBuf::from);
    let (mut frame, mut pause) = (0, 12);
    let (mut before, mut gained) = (f64::INFINITY, 0.0);
    let catch = std::env::var_os("TREE_CATCH").map(std::path::PathBuf::from);
    let mut missed = sim.state.missed[0];
    loop {
        // Look closer where the crown meets the ground.
        let close = (3.86..3.96).contains(&sim.time);
        if frame == 5 {
            let spent = start.elapsed().as_secs_f64();
            let whole = spent / (sim.time - begun) * (end - begun);
            if whole > limit {
                pause = 30;
            }
            eprintln!(
                "{spent:.0} s for the first 20 ms, about {whole:.0} s for all, a look every {pause} steps"
            );
        }
        if catch.is_none() && frame % if close { 4 } else { pause } == 0 {
            let looked = std::time::Instant::now();
            let [moving, lifted, _] = energies(&sim, &bonds);
            let mut deep = sim.overlaps(&all, &all);
            let mut touching = vec![0; cells.len()];
            deep.iter().for_each(|(_, [i, _])| touching[*i] += 1);
            eprintln!(
                "  most cells touching one: {}",
                touching.iter().max().unwrap()
            );
            deep.retain(|(depth, [i, j])| i < j && *depth > 1e-3);
            deep.sort_by(|a, b| b.0.total_cmp(&a.0));
            let over = |x: f64| deep.iter().filter(|d| d.0 > x).count();
            eprintln!(
                "at {:.3} s ({:.0} s): motion {:.1} height {:.1} kJ, fastest {:.1} m/s so far, missed {:.2} mm at {:.1} m/s, fullest {}, {:.0} s of work a second; overlaps over 1 mm {}, 2 mm {}, 4.5 mm {}, 9 mm {}",
                sim.time,
                start.elapsed().as_secs_f64(),
                moving,
                lifted,
                sim.state.fastest,
                1e3 * sim.state.missed[0],
                sim.state.missed[1],
                sim.state.fullest,
                start.elapsed().as_secs_f64() / (sim.time - begun).max(1e-9),
                over(1e-3),
                over(2e-3),
                over(4.5e-3),
                over(9e-3)
            );
            for (depth, pair) in deep.iter().take(5) {
                let joint = bonds
                    .iter()
                    .position(|b| pair.iter().all(|&i| b.fibers.contains(&(i as u64))));
                let [a, b] = pair.map(|i| {
                    let m = &sim.state.motions[i];
                    format!(
                        "{:.1} g at {:.2} going {:.1}",
                        1e3 * cells[i].mass.mass,
                        m.pose.position,
                        m.linear_velocity
                    )
                });
                eprintln!(
                    "  {:.1} mm {pair:?}: {a} | {b} | bond {:?} | apart at rest {:.3} m",
                    1e3 * depth,
                    joint.map(|k| (k < sim.tree.end_bonds, sim.state.damage[k])),
                    cells[pair[0]]
                        .rest
                        .position
                        .distance(cells[pair[1]].rest.position)
                );
            }
            if let Some(folder) = &keep {
                let state = sim.save().unwrap();
                state
                    .store(&folder.join(format!("{:.3}.tree", sim.time)))
                    .unwrap();
            }
            eprintln!("  looked for {:.1} s", looked.elapsed().as_secs_f64());
        }
        if sim.time > end {
            break;
        }
        let last = catch.as_ref().map(|_| sim.save().unwrap());
        sim.step(4e-3, &|_, _| Vec3::ZERO, &|_, _| Vec3::ZERO)
            .unwrap();
        if let (Some(folder), Some(last)) = (&catch, last)
            && sim.state.missed[0] > missed
        {
            missed = sim.state.missed[0];
            eprintln!(
                "missed {:.2} mm at {:.1} m/s before {:.3} s",
                1e3 * missed,
                sim.state.missed[1],
                sim.time
            );
            last.store(&folder.join(format!("before-{:.3}.tree", sim.time)))
                .unwrap();
        }
        let [moving, lifted, held] = energies(&sim, &bonds);
        let sum = moving + lifted;
        gained += (sum - before).max(0.0);
        before = sum;
        eprintln!(
            "energy {:.3} s: motion {moving:.2} height {lifted:.2} sum {sum:.2} strain {held:.2} kJ, all rises of the sum {gained:.3} kJ, fastest {:.1} m/s",
            sim.time, sim.state.fastest
        );
        frame += 1;
    }
}

/// Cells that hold to `start` by unbroken bonds, and the thickness (m) of a round rod with the
/// cross-section of those beside it.
fn piece_at(
    bonds: &[Bond],
    damage: &[f64],
    start: usize,
    area: impl Fn(usize) -> f64,
) -> (Vec<usize>, f64) {
    let mut next = std::collections::HashMap::<usize, Vec<usize>>::new();
    for (b, _) in bonds.iter().zip(damage).filter(|(_, d)| **d < 1.0) {
        let [i, j] = b.fibers.map(|f| f as usize);
        next.entry(i).or_default().push(j);
        next.entry(j).or_default().push(i);
    }
    let mut seen = std::collections::HashSet::from([start]);
    let mut open = vec![start];
    while let Some(i) = open.pop() {
        for &j in next.get(&i).into_iter().flatten() {
            if seen.insert(j) {
                open.push(j);
            }
        }
    }
    let cells: Vec<usize> = seen.into_iter().collect();
    let whole: f64 = cells.iter().map(|&i| area(i)).sum();
    (cells, (4.0 * whole / std::f64::consts::PI).sqrt())
}

/// For the deepest overlaps of saved states: whether the solver lists the two cells, and how much
/// of the overlap it takes as pressed in. `TREE_STATES` holds the paths, with colons between.
#[test]
#[ignore = "requires saved states; a minute on the processor"]
fn explore_lists() {
    let tree = SHAPE.grow(BEECH).unwrap();
    let mut solver = molla_solvers::strands::ExplicitStrands::new(&tree.model, config()).unwrap();
    let (cells, bonds) = (tree.model.fibers(), tree.model.bonds());
    let all: Vec<usize> = (0..cells.len()).collect();
    let shrunk = all.iter().filter(|&&i| {
        let [own, reach] = solver.radii(i);
        reach < 0.99 * own
    });
    eprintln!(
        "{} of {} cells have a smaller contact radius",
        shrunk.count(),
        all.len()
    );
    for path in std::env::var("TREE_STATES").unwrap().split(':') {
        let saved = Saved::load(Path::new(path)).unwrap();
        solver.resume(&saved.strands);
        // The cells touching each cell are counted in a step.
        solver.advance(2).unwrap();
        let (motions, damage) = (solver.motions(), solver.damage());
        let lists = solver.lists();
        let cut = lists.iter().filter(|l| l.1 > l.0.len()).count();
        let longest = lists.iter().map(|l| l.1).max().unwrap();
        for (i, list) in lists.iter().enumerate().filter(|(_, l)| l.1 > l.0.len()) {
            let spin = motions[i].angular_velocity;
            let along = spin.dot(motions[i].pose.rotation * Vec3::Z);
            eprintln!(
                "list of {} cells cut: cell {i}, {:.1} g, radius {:.1} mm, half length {:.0} mm, at {:.3} going {:.1} m/s, turning {:.0} rad/s about its axis and {:.0} across; kept {:?}",
                list.1,
                1e3 * cells[i].mass.mass,
                1e3 * solver.radii(i)[0],
                1e3 * cells[i].shape.vertices()[6].z,
                motions[i].pose.position,
                motions[i].linear_velocity.length(),
                along.abs(),
                (spin.length_squared() - along * along).max(0.0).sqrt(),
                list.0
            );
            for j in (0..cells.len()).filter(|&j| j != i && !list.0.contains(&j)) {
                if let (apart, Some(width)) = solver.contact(i, j)
                    && apart < width
                {
                    eprintln!(
                        "  touches {j} without having it in its list, {:.2} mm deep",
                        1e3 * (width - apart)
                    );
                }
            }
        }
        // A push counts on both cells only if each has the other in its list.
        let (mut pushes, mut sum, mut lone, mut lone_sum) = (0, 0.0, 0, 0.0);
        for (i, list) in lists.iter().enumerate() {
            for &j in &list.0 {
                let Some(([spring, damper], ..)) = solver.press(i, j) else {
                    continue;
                };
                pushes += 1;
                sum += spring + damper;
                if !lists[j].0.contains(&i) {
                    lone += 1;
                    lone_sum += spring + damper;
                }
            }
        }
        eprintln!(
            "{} contacts pushing {:.1} kN together; {lone} act on one side only, with {:.3} kN",
            pushes / 2,
            0.5 * sum / 1e3,
            lone_sum / 1e3
        );
        let mut deep = TreeSim::overlaps_at(&tree, &motions, &all, &all);
        deep.retain(|(_, [i, j])| i < j);
        deep.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut pressed = Vec::new();
        for &(depth, [i, j]) in deep.iter().filter(|d| d.0 > 1e-3) {
            let (apart, width) = solver.contact(i, j);
            pressed.push((depth, width.map(|w| w - apart), [i, j]));
        }
        let over = |x: f64| {
            pressed
                .iter()
                .filter(|p| p.1.is_some_and(|d| d > x))
                .count()
        };
        let held = pressed
            .iter()
            .filter(|p| p.0 > 4.5e-3 && p.1.is_none())
            .count();
        eprintln!(
            "== {path}: longest list {longest}, {cut} lists cut; by shape over 4.5 mm {}, of these {held} still held by a bond; by the width of the solver over 1 mm {}, 2 mm {}, 4.5 mm {}",
            deep.iter().filter(|d| d.0 > 4.5e-3).count(),
            over(1e-3),
            over(2e-3),
            over(4.5e-3)
        );
        let mut own: Vec<_> = pressed
            .iter()
            .filter_map(|p| p.1.map(|d| (d, p.2)))
            .collect();
        own.sort_by(|a, b| b.0.total_cmp(&a.0));
        let marks: Vec<String> = own[..own.len().min(10)]
            .iter()
            .map(|(_, [i, j])| format!("{i}-{j}"))
            .collect();
        let depths: Vec<String> = own[..own.len().min(10)]
            .iter()
            .map(|(d, _)| format!("{:.1}", 1e3 * d))
            .collect();
        eprintln!(
            "ten deepest for the solver: {} at {} mm",
            marks.join(","),
            depths.join(" ")
        );
        for &(depth, own, [i, j]) in pressed
            .iter()
            .filter(|p| p.0.max(p.1.unwrap_or(0.0)) > 4.5e-3)
        {
            let bond = bonds
                .iter()
                .position(|b| [i, j].iter().all(|&c| b.fibers.contains(&(c as u64))));
            let piece = |c: usize| {
                let axis = motions[c].pose.rotation * Vec3::Z;
                let half = cells[c].shape.vertices()[6].z;
                let beside = |k: usize| {
                    let away = (motions[k].pose.position - motions[c].pose.position)
                        .dot(axis)
                        .abs();
                    let long = 2.0 * cells[k].shape.vertices()[6].z;
                    if away < half {
                        cells[k].mass.mass / (BEECH.density * long)
                    } else {
                        0.0
                    }
                };
                let (whole, thick) = piece_at(bonds, &damage, c, beside);
                let mass: f64 = whole.iter().map(|&k| cells[k].mass.mass).sum();
                (
                    thick,
                    format!(
                        "piece of {} cells {mass:.2} kg {:.0} mm thick here, strand {:.0} mm",
                        whole.len(),
                        1e3 * thick,
                        2e3 * solver.radii(c)[0]
                    ),
                )
            };
            let ((one, first), (two, second)) = (piece(i), piece(j));
            let thin = one.min(two) < 0.05;
            let narrow = 2.0 * solver.radii(i)[0].min(solver.radii(j)[0]);
            if let Some(([spring, damper], side, crowd)) = solver.press(i, j) {
                let pressure = (spring + damper) / (side * narrow);
                let limit = if thin && pressure >= 3.7e6 {
                    0.38 * narrow
                } else {
                    4.5e-3
                };
                eprintln!(
                    "{} {} {i}-{j}: spring {:.1} kN, damper {:.1} kN on {:.0} x {:.0} mm = {:.1} MPa, {crowd} cells touching, limit {:.1} mm",
                    if own.unwrap_or(0.0) > limit {
                        "FAULT"
                    } else {
                        "ok"
                    },
                    if thin { "thin" } else { "thick" },
                    spring / 1e3,
                    damper / 1e3,
                    1e3 * side,
                    1e3 * narrow,
                    pressure / 1e6,
                    1e3 * limit
                );
            }
            eprintln!(
                "  {:.1} mm by shape, {} mm for the solver, {}; listed {} and {}, found {} and {}, relative {:.1} m/s; {} | {}",
                1e3 * depth,
                own.map_or("held".into(), |d| format!("{:.1}", 1e3 * d)),
                bond.map_or("never joined".into(), |k| format!(
                    "{} bond {:.2} torn",
                    if k < tree.end_bonds { "end" } else { "side" },
                    damage[k]
                )),
                lists[i].0.contains(&j),
                lists[j].0.contains(&i),
                lists[i].1,
                lists[j].1,
                motions[i]
                    .linear_velocity
                    .distance(motions[j].linear_velocity),
                first,
                second
            );
        }
    }
}

/// Goes on for 5 ms from the state `TREE_STATE` on the processor and names every contact that a
/// search finds and the one before had not listed.
#[test]
#[ignore = "requires a saved state; minutes on the processor"]
fn explore_missed() {
    let tree = SHAPE.grow(BEECH).unwrap();
    let mut solver = molla_solvers::strands::ExplicitStrands::new(&tree.model, config()).unwrap();
    let saved = Saved::load(Path::new(&std::env::var("TREE_STATE").unwrap())).unwrap();
    solver.resume(&saved.strands);
    let mut lists = solver.lists();
    let end = solver.time() + 5e-3;
    while solver.time() < end {
        let (steps, fast) = solver.interval();
        let old = solver.motions();
        solver.advance(steps).unwrap();
        let next = solver.lists();
        let now = solver.motions();
        eprintln!("{:.6} s: {steps} steps, fast {fast:.2} m/s", solver.time());
        for (i, list) in next.iter().enumerate() {
            for &j in list.0.iter().filter(|&&j| j > i) {
                let (apart, width) = solver.contact(i, j);
                let deep = width.unwrap_or(0.0) - apart;
                let known = [lists[i].0.contains(&j), lists[j].0.contains(&i)];
                if deep > 1e-4 && known != [true; 2] {
                    let tell = |c: usize| {
                        format!(
                            "{c}: {:.1} g, radii {:.1?} mm, half length {:.0} mm, was at {:.4} going {:.1} turning {:.0}, is at {:.4} going {:.1} turning {:.0}",
                            1e3 * tree.model.fibers()[c].mass.mass,
                            solver.radii(c).map(|r| 1e3 * r),
                            1e3 * tree.model.fibers()[c].shape.vertices()[6].z,
                            old[c].pose.position,
                            old[c].linear_velocity,
                            old[c].angular_velocity,
                            now[c].pose.position,
                            now[c].linear_velocity,
                            now[c].angular_velocity
                        )
                    };
                    eprintln!(
                        "  {:.2} mm, listed {known:?}\n    {}\n    {}",
                        1e3 * deep,
                        tell(i),
                        tell(j)
                    );
                }
            }
        }
        lists = next;
    }
}

/// Goes on from the state `TREE_STATE` to the time `TREE_END` on the processor and writes how the
/// pairs `TREE_PAIRS` (`a-b,c-d`) press on each other, every tenth of a millisecond.
#[test]
#[ignore = "requires a saved state; minutes on the processor"]
fn explore_press() {
    let tree = SHAPE.grow(BEECH).unwrap();
    let mut solver = molla_solvers::strands::ExplicitStrands::new(&tree.model, config()).unwrap();
    let mut saved = Saved::load(Path::new(&std::env::var("TREE_STATE").unwrap())).unwrap();
    solver.resume(&saved.strands);
    let start = saved.take();
    let end: f64 = std::env::var("TREE_END").unwrap().parse().unwrap();
    let pairs: Vec<[usize; 2]> = std::env::var("TREE_PAIRS")
        .unwrap()
        .split(',')
        .map(|p| {
            let (a, b) = p.split_once('-').unwrap();
            [a.parse().unwrap(), b.parse().unwrap()]
        })
        .collect();
    let steps = (1e-4 / solver.step_size()) as usize;
    let begun = std::time::Instant::now();
    while start + solver.time() < end {
        solver.advance(steps).unwrap();
        let motions = solver.motions();
        for &[a, b] in &pairs {
            let (apart, width) = solver.contact(a, b);
            let Some(width) = width else { continue };
            if let Some(([spring, damper], side, crowd)) = solver.press(a, b) {
                eprintln!(
                    "{:.5} s {a}-{b}: {:.2} mm of {:.1} mm, spring {:.2} kN, damper {:.2} kN, {:.0} mm long, {crowd} touching, {:.1} and {:.1} m/s, heights {:.0} and {:.0} mm",
                    start + solver.time(),
                    1e3 * (width - apart),
                    1e3 * width,
                    spring / 1e3,
                    damper / 1e3,
                    1e3 * side,
                    motions[a].linear_velocity.length(),
                    motions[b].linear_velocity.length(),
                    1e3 * motions[a].pose.position.y,
                    1e3 * motions[b].pose.position.y
                );
            }
        }
    }
    eprintln!(
        "{:.0} s of work, fastest {:.1} m/s",
        begun.elapsed().as_secs_f64(),
        solver.fastest()
    );
}
