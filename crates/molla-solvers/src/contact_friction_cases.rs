//! Friction caps of single feet and four-legged bodies given by their row-space matrices.
//! Every case starts without friction, which counts as its first round.

use super::*;
use crate::rigid_rows::solve_gram;

struct Case {
    gram: Vec<Real>,
    free: Vec<Real>,
    softness: Vec<Real>,
    friction: Real,
}

impl Case {
    fn contacts(&self) -> usize {
        self.free.len() / 3
    }

    fn solve(&self, normals: &[Real]) -> Solution {
        let domains: Vec<_> = normals
            .iter()
            .flat_map(|normal| {
                let cap = self.friction * normal;
                [
                    Domain::Nonnegative,
                    Domain::Disk {
                        static_cap: cap,
                        dynamic_cap: cap,
                        moving: true,
                    },
                ]
            })
            .collect();
        solve_gram(&self.gram, &self.free, &domains, &self.softness).unwrap()
    }

    fn normals(solution: &Solution) -> Vec<Real> {
        solution.impulses.iter().step_by(3).copied().collect()
    }

    fn sliding(solution: &Solution, contact: usize) -> Real {
        solution.impulses[3 * contact + 1].hypot(solution.impulses[3 * contact + 2])
    }

    fn change(&self, solution: &Solution, used: &[Real]) -> (Vec<Real>, Real) {
        let next = Self::normals(solution);
        let (mut moved, mut scale): (Real, Real) = (0.0, 0.0);
        for (c, (&used, &next)) in used.iter().zip(&next).enumerate() {
            let (used, cap) = (self.friction * used, self.friction * next);
            let tangent = Self::sliding(solution, c);
            if tangent >= used * (1.0 - BIND) || tangent > cap {
                moved = moved.max((cap - used).abs());
                scale = scale.max(used.max(cap));
            }
        }
        (next, if moved > 0.0 { moved / scale } else { 0.0 })
    }

    fn rounds(&self) -> Solution {
        cap_rounds(vec![0.0; self.contacts()], |normals, _| {
            let solved = self.solve(normals);
            let (next, change) = self.change(&solved, normals);
            Ok((solved, next, change))
        })
        .unwrap()
    }

    /// The rounds with every cap taking its whole change, and how many ran.
    fn whole_rounds(&self) -> (Solution, usize) {
        let mut normals = vec![0.0; self.contacts()];
        for round in 1.. {
            let solved = self.solve(&normals);
            let (next, change) = self.change(&solved, &normals);
            if change <= CAP_TOLERANCE || round == CAP_ROUNDS {
                return (solved, round);
            }
            normals = next;
        }
        unreachable!()
    }

    fn speeds(&self, solution: &Solution) -> Vec<Real> {
        let n = self.free.len();
        (0..n)
            .map(|i| {
                self.free[i]
                    + (0..n)
                        .map(|k| self.gram[i * n + k] * solution.impulses[k])
                        .sum::<Real>()
            })
            .collect()
    }

    /// Largest contact speed (m/s) one more whole round changes.
    fn left(&self, solution: &Solution) -> Real {
        let further = self.solve(&Self::normals(solution));
        self.speeds(&further)
            .iter()
            .zip(self.speeds(solution))
            .fold(0.0, |m: Real, (a, b)| m.max((a - b).abs()))
    }

    fn assert_whole(&self, name: &str) {
        let (stepped, (whole, _)) = (self.rounds(), self.whole_rounds());
        let bits = |s: &Solution| s.impulses.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&stepped), bits(&whole), "{name}");
        assert_eq!(
            (&stepped.dynamic, &stepped.sticking),
            (&whole.dynamic, &whole.sticking),
            "{name}"
        );
    }
}

/// A foot on heel and toe that slides in one direction only.
fn foot() -> Case {
    let small = [
        [0.64545266, -1.211954, -1.9379584, -1.211954],
        [-1.211954, 2.3883075, 3.6384943, 2.3883075],
        [-1.9379584, 3.6384943, 6.2372427, 3.6384943],
        [-1.211954, 2.3883075, 3.6384943, 2.3883075],
    ];
    let speeds = [-1.5968005, 2.8987304, 5.0113631, 2.8987304];
    let at = [0, 1, 3, 4];
    let (mut gram, mut free) = (vec![0.0; 36], vec![0.0; 6]);
    for i in 0..6 {
        gram[7 * i] = 1.0;
    }
    for (i, row) in small.iter().enumerate() {
        free[at[i]] = speeds[i];
        for (k, value) in row.iter().enumerate() {
            gram[6 * at[i] + at[k]] = *value;
        }
    }
    Case {
        gram,
        free,
        softness: vec![0.3767561, 0.0, 0.0, 6.585527, 0.0, 0.0],
        friction: 1.0,
    }
}

/// A body standing on five points of its legs, by the upper half of its matrix.
fn body(upper: &[Real; 120], free: &[Real; 15], softness: &[Real; 5], friction: Real) -> Case {
    let mut gram = vec![0.0; 225];
    let mut values = upper.iter();
    for i in 0..15 {
        for k in i..15 {
            let value = *values.next().unwrap();
            (gram[15 * i + k], gram[15 * k + i]) = (value, value);
        }
    }
    Case {
        gram,
        free: free.to_vec(),
        softness: softness.iter().flat_map(|&s| [s, 0.0, 0.0]).collect(),
        friction,
    }
}

/// Full changes keep this body turning back and forth.
struct Turning;

impl Turning {
    const SOFTNESS: [Real; 5] = [
        2.45915961e-1,
        1.05633595e-1,
        7.78475570e-2,
        3.65393295e-1,
        1.17641550e-1,
    ];
    const FREE: [Real; 15] = [
        -4.91617418e-1,
        -2.14003114,
        1.12003246,
        -7.49722973e-1,
        -2.14041533e-1,
        2.83636777e-1,
        -1.17942025e1,
        -9.19348416,
        6.54744961,
        -6.47555448e-1,
        -2.96173659e-2,
        1.03187568e-1,
        -2.22659002e-1,
        -5.61972137e-1,
        5.22839703e-1,
    ];
    const UPPER: [Real; 120] = [
        5.40392227e-1,
        1.00233047,
        -7.30577589e-1,
        -2.23656281e-3,
        1.74693615e-2,
        -4.68152678e-3,
        -7.94330206e-4,
        -5.70455654e-3,
        5.07212124e-3,
        3.12411716e-3,
        2.62782903e-3,
        -5.37941508e-5,
        7.43537119e-3,
        9.97327553e-3,
        2.23758220e-4,
        7.93449945,
        -7.44705121e-1,
        -1.31852335e-2,
        -2.96895741e-2,
        2.69687881e-2,
        3.46052802e-3,
        5.46950355e-5,
        -2.49774233e-3,
        -3.74076363e-3,
        1.08173842e-3,
        3.18762155e-3,
        4.48470314e-3,
        -8.84959037e-4,
        5.64693475e-4,
        6.13879093,
        2.79676005e-2,
        -1.13635263e-2,
        -9.92942961e-3,
        -4.85196039e-3,
        2.10053492e-3,
        -7.17769151e-3,
        -2.61317044e-3,
        -1.44631623e-3,
        1.33690674e-2,
        -6.00176549e-3,
        -4.98173523e-3,
        -2.94833074e-4,
        2.25393488,
        1.31523529e-1,
        -1.21495737,
        -2.63430014e-3,
        1.81777993e-3,
        -6.75502208e-3,
        3.48514968e-3,
        -2.37953256e-3,
        1.26890515e-2,
        -6.97816724e-3,
        -6.88834455e-3,
        -4.78798936e-3,
        1.83882977,
        -6.76324820e-1,
        2.53582200e-3,
        -3.21609601e-3,
        8.13703223e-3,
        7.26343791e-3,
        -1.70585619e-3,
        -7.88950280e-3,
        9.37041302e-4,
        9.97464829e-3,
        -5.60858220e-4,
        2.11509086,
        -5.00615446e-4,
        -1.12644667e-3,
        -9.17121092e-4,
        -4.19690570e-3,
        5.21465961e-3,
        -1.94327744e-3,
        6.24547856e-3,
        -2.50412785e-3,
        3.87187180e-5,
        1.92273078e1,
        1.33225873e1,
        -6.28944079,
        -4.20144575e-4,
        -1.66679752e-4,
        -1.48498216e-3,
        -1.41243475e-3,
        1.54400066e-3,
        -1.18838979e-4,
        2.18418167e1,
        -7.85720844,
        -9.37002047e-4,
        -1.19630488e-3,
        -4.92481168e-4,
        -3.58873318e-3,
        -3.37595902e-3,
        -9.77680051e-5,
        1.34394720e1,
        7.28659040e-4,
        -5.28260099e-4,
        -2.68390682e-3,
        3.12568905e-3,
        5.01817037e-3,
        2.20138172e-3,
        1.87232107,
        -1.36964082,
        -1.30496266,
        2.23823118e-3,
        -3.97298725e-3,
        -3.81841969e-3,
        4.92845167,
        -1.77058636e-2,
        8.38818484e-4,
        -2.16877858e-3,
        -4.11649374e-3,
        2.96397216,
        -1.17108395e-5,
        2.41941594e-3,
        1.80848088e-3,
        6.09364470e-1,
        -5.14262500e-1,
        4.85673662e-1,
        3.70525573,
        -1.19303849,
        4.26628910,
    ];
}

/// Every change of the caps of this body goes the same way.
struct Creeping;

impl Creeping {
    const SOFTNESS: [Real; 5] = [
        2.79541804e-1,
        7.54568281e-2,
        4.27890715e-1,
        3.17672028e-1,
        6.94084427e-2,
    ];
    const FREE: [Real; 15] = [
        -1.91564966,
        -4.22322927e-2,
        9.97740604e-4,
        -1.38112419,
        3.07189635e-1,
        7.21229379e-1,
        -2.32065996,
        1.52354475,
        -4.08962767e-2,
        -5.19721413,
        -1.48769215,
        1.43713386,
        -1.45544112,
        8.62045674e-1,
        4.99214079,
    ];
    const UPPER: [Real; 120] = [
        1.38885654,
        7.33518295e-1,
        2.21650703e-1,
        9.97875594e-3,
        -1.27073097e-2,
        -6.41137675e-3,
        3.25293275e-4,
        4.23646633e-3,
        -5.10500346e-3,
        -1.95919161e-4,
        2.76437649e-3,
        6.28370951e-3,
        1.11797952e-3,
        1.42143305e-4,
        2.55625595e-3,
        3.50860825,
        -4.71408366e-1,
        8.95592926e-4,
        -7.16177562e-3,
        -8.75148848e-3,
        -1.46908066e-3,
        7.74926091e-4,
        -2.39812541e-3,
        1.16878344e-3,
        3.50118334e-3,
        3.45585943e-3,
        -1.48945118e-4,
        -3.34770773e-4,
        9.22292524e-4,
        3.56466788,
        -4.21809696e-3,
        -3.33670472e-4,
        -1.94201056e-2,
        -1.31053270e-3,
        1.48413771e-3,
        -2.12552037e-3,
        3.91492506e-4,
        5.08381007e-3,
        3.73053539e-3,
        3.13923386e-3,
        -4.44840166e-4,
        1.87871860e-3,
        7.30372195e-1,
        -7.37976246e-1,
        -6.83149607e-1,
        2.04430402e-4,
        2.62222236e-3,
        -3.87034302e-3,
        -8.43336642e-4,
        -3.54079325e-4,
        9.09923383e-3,
        -4.50843578e-3,
        3.29902878e-3,
        -7.93584107e-5,
        1.24282327e1,
        -1.05658789,
        3.91462583e-3,
        -1.59419675e-3,
        7.00027711e-3,
        -5.31947823e-3,
        -7.34728573e-3,
        -1.52977679e-2,
        8.89941579e-3,
        -5.09172867e-4,
        -4.39564710e-3,
        6.92706218,
        4.58104231e-3,
        -6.01931709e-3,
        1.01055836e-2,
        -1.14603677e-3,
        -1.58707010e-2,
        -1.46978993e-2,
        -7.05149766e-3,
        3.55585133e-4,
        -4.27206841e-3,
        2.56936134,
        -7.77200636e-3,
        1.44655770,
        -7.32564186e-4,
        -2.28929200e-3,
        -1.78633839e-3,
        2.22066837e-3,
        -7.22470600e-4,
        1.22270946e-3,
        7.83642436,
        8.00528613e-1,
        -7.10501367e-4,
        1.15653227e-3,
        2.65505003e-3,
        4.32602453e-3,
        -6.24865787e-4,
        1.68591685e-3,
        4.04097753,
        3.40192578e-5,
        -3.46643709e-3,
        -4.95385822e-3,
        -1.82342517e-3,
        -2.40627887e-4,
        -5.24626680e-4,
        3.51752346,
        1.43845776,
        -6.74241547e-1,
        -1.15809335e-3,
        -1.22191381e-3,
        1.38831283e-3,
        1.75858186,
        3.25316518e-1,
        -3.17305051e-5,
        4.09821911e-5,
        1.13010584e-3,
        1.66373142,
        9.93245418e-5,
        1.17295242e-3,
        6.75503305e-4,
        3.54003442,
        3.56780533,
        3.13705590,
        1.49969379e1,
        2.86557803,
        1.05841359e1,
    ];
}

fn turning() -> Case {
    body(&Turning::UPPER, &Turning::FREE, &Turning::SOFTNESS, 1.0)
}

fn creeping() -> Case {
    body(&Creeping::UPPER, &Creeping::FREE, &Creeping::SOFTNESS, 0.6)
}

#[test]
fn a_sliding_foot_gives_friction_times_its_load() {
    let case = foot();
    let solution = case.rounds();
    let mut slides = 0;
    for (c, normal) in Case::normals(&solution).into_iter().enumerate() {
        let (cap, tangent) = (case.friction * normal, Case::sliding(&solution, c));
        assert!(tangent <= cap * (1.0 + 1e-6), "{c}: {tangent} over {cap}");
        if normal > 0.0 && solution.dynamic[2 * c + 1] && !solution.sticking[2 * c + 1] {
            assert!((tangent / cap - 1.0).abs() <= 1e-6, "{c}: {tangent}, {cap}");
            slides += 1;
        }
    }
    assert!(slides > 0);
    let left = case.left(&solution);
    assert!(left <= 1e-6, "{left} m/s left");
}

#[test]
fn turning_caps_of_a_body_come_to_rest() {
    let case = turning();
    let whole = case.left(&case.whole_rounds().0);
    assert!(whole > 0.1, "whole changes leave {whole} m/s");
    let left = case.left(&case.rounds());
    assert!(left <= 1e-4, "{left} m/s left");
}

/// Known limit: the caps of this body creep one way and need 35 rounds, so [`CAP_ROUNDS`]
/// leave it far from rest. No smaller step helps; more rounds or an exact cone would.
#[test]
fn creeping_caps_of_legssteep_221_stay_unsettled() {
    let case = creeping();
    let solution = case.rounds();
    assert_eq!(solution.stats.unsettled_caps, 1);
    let mut totals = crate::RowTotals::default();
    totals.add(solution.stats);
    totals.add(RowSolveStats::default());
    assert_eq!((totals.steps, totals.unsettled_caps), (2, 1));
    let left = case.left(&solution);
    assert!((left - 0.093).abs() <= 0.002, "{left} m/s left");
    case.assert_whole("legssteep-221");
}

#[test]
fn caps_that_settle_without_turning_twice_keep_their_bits() {
    let mut gram = vec![0.0; 9];
    for i in 0..3 {
        gram[4 * i] = 1.0;
    }
    let alone = Case {
        gram,
        free: vec![-1.0, 3.0, 0.5],
        softness: vec![0.2, 0.0, 0.0],
        friction: 0.5,
    };
    assert_eq!(alone.whole_rounds().1, 2);
    alone.assert_whole("a contact whose friction leaves its load alone");
}

#[test]
fn a_cap_takes_whole_changes_until_it_turns_a_second_time() {
    let mut step = CapStep::START;
    assert_eq!(step.next(0.0, 1.0), 1.0);
    assert_eq!(step.next(1.0, 0.3), 0.3);
    // Second turn: the last changes -0.7 and 0.3 put the rest at 0.7 of the way.
    assert!((step.next(0.3, 0.6) - 0.51).abs() < 1e-15);
    assert_eq!(step.next(0.51, 0.7), 0.7);
    // It has turned before, so the next turn is shortened at once.
    assert!((step.next(0.7, 0.51) - 0.605).abs() < 1e-15);
    assert_eq!(step.next(0.605, 0.605), 0.605);
}
