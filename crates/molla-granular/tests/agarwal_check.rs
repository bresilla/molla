//! Checks of the runs stored by `agarwal.rs` against arXiv:1901.10667
//! (Agarwal et al. 2019), wheel C on medium sand (MS) at 130 N.
//!
//! The nine slips of their Fig. 11: the mean absolute errors of drawbar pull,
//! driving torque and sinkage against the measured means are held to no more
//! than those of the paper's own plane-strain MPM over the same slips (their
//! Table 5), and the fitted zero-slip sinkage to 1.5 mm. Their MPM values are
//! read from the dashed curves of Fig. 11 and reproduce Table 5.
//!
//! The slab pair at slip 0.3: halving the cell may move each quantity by no
//! more than the measured standard deviation at that slip.
//!
//! The checks read `AGARWAL_STORE`, which `make test-granular-agarwal` names
//! by the hash of the binary that made the runs.

use std::path::PathBuf;

const CELL: f32 = 0.005;
const LOAD: f32 = 130.0;
const FIT_SINKAGE: f32 = 1.5;
const QUANTITIES: [(&str, &str); 3] = [("pull", "N"), ("torque", "N m"), ("sinkage", "mm")];

/// Mean absolute error of the paper's MPM on MS at 130 N (Table 5): pull,
/// torque, sinkage.
const TABLE_5: [f32; 3] = [9.74, 1.17, 3.45];

/// A slip of Fig. 11 at 130 N in their convention, the lane's run of it, the
/// measured means and their MPM, each as pull (N), torque (N m) and sinkage
/// (mm).
struct Point {
    slip: f32,
    run: &'static str,
    measured: [f32; 3],
    mpm: [f32; 3],
}

const FIG_11: [Point; 9] = [
    point(
        -0.7,
        "run_bin_slip_minus_0_7",
        [-60.22, -0.17, 6.69],
        [-44.99, 1.40, 13.47],
    ),
    point(
        -0.5,
        "run_bin_slip_minus_0_5",
        [-51.61, 0.02, 13.45],
        [-38.99, 1.50, 10.80],
    ),
    point(
        -0.3,
        "run_bin_slip_minus_0_3",
        [-38.66, 0.35, 12.86],
        [-32.47, 2.40, 9.52],
    ),
    point(
        -0.1,
        "run_bin_slip_minus_0_1",
        [-21.81, 1.05, 9.64],
        [-20.98, 2.78, 7.60],
    ),
    point(
        0.0,
        "run_bin_slip_0",
        [-4.48, 3.29, 12.86],
        [-14.46, 3.13, 7.60],
    ),
    point(
        0.1,
        "run_bin_slip_0_1",
        [6.53, 5.05, 13.47],
        [-9.05, 3.90, 9.25],
    ),
    point(
        0.3,
        "run_bin_slip_0_3",
        [18.06, 7.16, 17.90],
        [2.14, 5.90, 14.27],
    ),
    point(
        0.5,
        "run_bin_slip_0_5",
        [21.13, 8.17, 21.07],
        [12.91, 7.40, 20.02],
    ),
    point(
        0.7,
        "run_bin_slip_0_7",
        [24.98, 8.72, 28.81],
        [21.86, 8.40, 26.71],
    ),
];

const fn point(slip: f32, run: &'static str, measured: [f32; 3], mpm: [f32; 3]) -> Point {
    Point {
        slip,
        run,
        measured,
        mpm,
    }
}

/// Slab runs of the grid check at slip 0.3, at the lane's cell and half of it.
const SLAB_SLIP: f32 = 0.3;
const SLAB_RUNS: [(&str, f32); 2] = [
    ("run_slab_slip_0_3_at_5_mm", CELL),
    ("run_slab_slip_0_3_at_2_5_mm", 0.5 * CELL),
];

/// One standard deviation of the measurements at 130 N and slip 0.3 (Fig. 11):
/// pull, torque, sinkage.
const SPREAD_AT_SLAB_SLIP: [f32; 3] = [1.39, 0.11, 5.58];

/// Stored run `name`, in `AGARWAL_STORE` when set, else in a `manual`
/// directory under `CARGO_TARGET_TMPDIR`.
fn run_file(name: &str) -> PathBuf {
    std::env::var_os("AGARWAL_STORE")
        .map_or_else(
            || PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("agarwal/manual"),
            PathBuf::from,
        )
        .join(format!("{name}.txt"))
}

/// Steady values of stored run `name`, whose settings must name `bed`, `cell`
/// and paper slip `slip`.
fn recorded(name: &str, bed: &str, cell: f32, slip: f32) -> [f32; 3] {
    let text = std::fs::read_to_string(run_file(name)).unwrap_or_default();
    let mut lines = text.lines();
    let settings = lines.next().unwrap_or_default();
    assert!(
        settings.starts_with(bed) && settings.contains(&format!(" cell {cell} slip {slip} ")),
        "no run {name} of {bed} at cell {cell} slip {slip} (found {settings:?}): run `make test-granular-agarwal`"
    );
    println!("  {name}: {settings}");
    let v: Vec<f32> = lines
        .next()
        .unwrap_or_default()
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    [v[0], v[1], v[2]]
}

/// Mean absolute error against the measured means of Fig. 11 of one value
/// per slip.
fn mean_error(values: &[[f32; 3]]) -> [f32; 3] {
    let mut error = [0.0; 3];
    for (p, v) in FIG_11.iter().zip(values) {
        for q in 0..3 {
            error[q] += (v[q] - p.measured[q]).abs() / FIG_11.len() as f32;
        }
    }
    error
}

#[test]
fn paper_mpm_points_reproduce_table_5() {
    let mpm: Vec<[f32; 3]> = FIG_11.iter().map(|p| p.mpm).collect();
    let error = mean_error(&mpm);
    for q in 0..3 {
        assert!(
            (error[q] - TABLE_5[q]).abs() < 0.01,
            "{} error of the read MPM points is {:.3}, Table 5 has {}",
            QUANTITIES[q].0,
            error[q],
            TABLE_5[q]
        );
    }
}

/// Nine slips at 130 N in the bin: the mean absolute error of each quantity
/// is held to that of the paper's MPM, and the fitted zero-slip sinkage to
/// 1.5 mm.
#[test]
#[ignore = "check of `make test-granular-agarwal`, after its GPU runs"]
fn wheel_c_on_medium_sand_errs_no_more_than_the_paper_mpm() {
    println!("wheel C, MS sand, {LOAD} N, {} mm cells", 1e3 * CELL);
    let ours: Vec<[f32; 3]> = FIG_11
        .iter()
        .map(|p| recorded(p.run, "Bin", CELL, p.slip))
        .collect();
    for (p, s) in FIG_11.iter().zip(&ours) {
        for (q, (name, unit)) in QUANTITIES.iter().enumerate() {
            println!(
                "  slip {:+.1} {name:<8} ours {:7.2}  measured {:7.2}  paper MPM {:7.2}  error ours {:6.2}  MPM {:6.2} {unit}",
                p.slip,
                s[q],
                p.measured[q],
                p.mpm[q],
                (s[q] - p.measured[q]).abs(),
                (p.mpm[q] - p.measured[q]).abs()
            );
        }
    }
    let error = mean_error(&ours);
    let mut over = Vec::new();
    for (q, (name, unit)) in QUANTITIES.iter().enumerate() {
        println!(
            "  mean error over nine slips, {name}: ours {:.2} {unit}, paper MPM {:.2} {unit}",
            error[q], TABLE_5[q]
        );
        if error[q] > TABLE_5[q] {
            over.push(format!(
                "{name} {:.2} over {:.2} {unit}",
                error[q], TABLE_5[q]
            ));
        }
    }
    let fit = FIG_11.iter().position(|p| p.slip == 0.0).unwrap();
    let off = (ours[fit][2] - FIG_11[fit].measured[2]).abs();
    assert!(
        off <= FIT_SINKAGE,
        "fitted zero-slip sinkage is off by {off:.2} mm, over {FIT_SINKAGE} mm"
    );
    assert!(
        over.is_empty(),
        "mean error over the paper MPM: {}",
        over.join("; ")
    );
}

/// Slab pair at slip 0.3: halving the cell may move pull, torque and sinkage
/// each by no more than the measured standard deviation at that slip.
#[test]
#[ignore = "check of `make test-granular-agarwal`, after its GPU runs"]
fn slab_at_half_the_cell_moves_within_the_measured_spread() {
    let [coarse, fine] = SLAB_RUNS.map(|(name, cell)| recorded(name, "Slab", cell, SLAB_SLIP));
    let mut over = Vec::new();
    for (q, (name, unit)) in QUANTITIES.iter().enumerate() {
        let change = fine[q] - coarse[q];
        println!(
            "  slab, {LOAD} N slip {SLAB_SLIP}: {name} {change:+.2} {unit} ({:.2} -> {:.2}) from {} to {} mm, measured spread {} {unit}",
            coarse[q],
            fine[q],
            1e3 * CELL,
            5e2 * CELL,
            SPREAD_AT_SLAB_SLIP[q]
        );
        if change.abs() > SPREAD_AT_SLAB_SLIP[q] {
            over.push(format!(
                "{name} moved {change:+.2} {unit}, over {} {unit}",
                SPREAD_AT_SLAB_SLIP[q]
            ));
        }
    }
    assert!(
        over.is_empty(),
        "halving the cell moved more than the measured spread: {}",
        over.join("; ")
    );
}
