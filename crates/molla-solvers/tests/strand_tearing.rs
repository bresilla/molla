//! Joints that soften with their opening take the same energy to tear for every cell size and step.

use molla_math::Vec3;
use molla_solvers::strands::{Bond, BundleDesc, StrandModel};

const ACROSS: f64 = 18.4e3;
const ALONG: f64 = 1.42e3;
const RADIUS: f64 = 0.0075;

fn pine(segments: usize) -> BundleDesc {
    BundleDesc {
        start: Vec3::ZERO,
        end: Vec3::Z * 0.58,
        strand_radius: RADIUS,
        rings: 1,
        segments,
        density: 500.0,
        young_modulus: 1.0e10,
        shear_modulus: 6.0e8,
        tensile_strength: 4.0e7,
        shear_strength: 8.0e6,
        interface_ratio: 1.0,
        damage_rate: 0.0,
        damping: 0.0,
        pin_start: false,
    }
}

fn wood(segments: usize) -> StrandModel {
    pine(segments).build_tough(ACROSS, ALONG).unwrap().model
}

/// Opens a joint evenly until it has gone, in steps of `share` of the opening at its limit. Returns the
/// work of the load and the energy that the joint reports.
fn tear(mut bond: Bond, stretch: Vec3, twist: Vec3, share: f64) -> [f64; 2] {
    let m = bond.material;
    let (mut work, mut spent) = (0.0, 0.0);
    let mut last = [Vec3::ZERO; 2];
    for step in 1..1_000_000 {
        let open = f64::from(step) * share;
        let load = [
            stretch * m.force_limit * open * (1.0 - bond.damage),
            twist * m.torque_limit * open * (1.0 - bond.damage),
        ];
        let (damage, torn) = bond.damage_after(load[0], load[1], 0.1);
        spent += torn;
        let held = load.map(|l| l / (1.0 - bond.damage).max(1e-9) * (1.0 - damage));
        work += 0.5
            * share
            * ((held[0] + last[0]).dot(stretch * m.force_limit * m.translation)
                + (held[1] + last[1]).dot(twist * m.torque_limit * m.rotation));
        last = held;
        bond.damage = damage;
        if !bond.intact() {
            return [work, spent];
        }
    }
    panic!("the joint never tears");
}

#[test]
fn tearing_takes_the_fracture_energy_whatever_the_cell_and_the_mode() {
    let area = 1.5 * 3.0_f64.sqrt() * RADIUS * RADIUS;
    for segments in [5, 10, 20] {
        let model = wood(segments);
        let joint = &model.bonds()[4];
        for (stretch, twist) in [
            (Vec3::Z, Vec3::ZERO),
            (Vec3::ZERO, Vec3::X),
            (Vec3::Z, Vec3::X * 0.6),
            (Vec3::new(0.3, 0.0, 0.8), Vec3::new(0.1, 0.7, 0.2)),
        ] {
            for share in [0.05, 0.01] {
                let [work, spent] = tear(joint.clone(), stretch, twist, share);
                let right = ACROSS * area;
                println!(
                    "{segments} cells, {stretch} {twist}, step {share}: work {work:.4} J, torn {spent:.4} J, right {right:.4} J"
                );
                assert!((work - right).abs() < 0.02 * right);
                assert!((spent - right).abs() < 1e-9 * right);
            }
        }
    }
}

#[test]
fn energies_of_a_section_and_of_the_seams_add_up() {
    for segments in [5, 10] {
        let model = wood(segments);
        let sum = |all: &mut dyn Iterator<Item = &Bond>| {
            all.map(|b| b.fracture_energy.unwrap()).sum::<f64>()
        };
        let ends = 7 * (segments - 1);
        let area = 7.0 * 1.5 * 3.0_f64.sqrt() * RADIUS * RADIUS;
        let across = sum(&mut model.bonds()[..ends].iter());
        assert!((across - (segments - 1) as f64 * ACROSS * area).abs() < 1e-9 * across);
        let along = sum(&mut model.bonds()[ends..].iter());
        assert!((along - 12.0 * ALONG * 0.58 * RADIUS).abs() < 1e-9 * along);
    }
}

#[test]
fn unloading_below_the_limit_tears_nothing_and_a_cell_too_long_is_refused() {
    let model = wood(10);
    let mut bond = model.bonds()[4].clone();
    let limit = Vec3::Z * bond.material.force_limit;
    assert_eq!(bond.damage_after(limit * 0.99, Vec3::ZERO, 1.0), (0.0, 0.0));
    let (damage, spent) = bond.damage_after(limit * 2.0, Vec3::ZERO, 1.0);
    assert!(damage > 0.0 && damage < 1.0 && spent > 0.0);
    bond.damage = damage;
    let slack = bond.damage_after(limit * 1.5 * (1.0 - damage), Vec3::ZERO, 1.0);
    assert_eq!(slack, (damage, 0.0));
    let long = BundleDesc {
        end: Vec3::Z * 5.8,
        ..pine(10)
    };
    assert!(long.build_tough(ACROSS, ALONG).is_err());
}
