use molla_math::{Mat3, Vec3};
use molla_sim::Fabric;

const GF: f64 = 9.80665e-3;

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a / b - 1.0).abs() < tolerance
}

/// The silk is its KES-FB table in its own units: W 5.825 mg/cm2, T 0.164 mm, B 0.0419
/// gf cm2/cm, G 0.11 gf/(cm deg), EM 3.17 % at the standard 500 gf/cm.
#[test]
fn silk_is_its_kes_table_in_si_units() {
    let silk = Fabric::SILK;
    assert!(close(silk.areal_density, 5.825e-6 / 1.0e-4, 1.0e-3));
    assert!(close(silk.thickness, 0.164e-3, 1.0e-3));
    assert!(close(silk.bending, 0.0419 * GF * 1.0e-4 / 1.0e-2, 1.0e-3));
    assert!(close(
        silk.shear,
        0.11 * GF / 1.0e-2 / 1.0f64.to_radians(),
        1.0e-3
    ));
    assert!(close(silk.tensile_load, 500.0 * GF / 1.0e-2, 1.0e-3));
    assert!(close(silk.tensile_extension, 3.17e-2, 1.0e-3));
    assert!(close(silk.thread_stiffness(), 490.3 / 0.0317, 1.0e-3));
}

/// The shear membrane costs `G g^2 / 2` per area for a small shear `g`, `2 G e^2 / 2` for a
/// small stretch `e` with no contraction, and bends with the measured `B`.
#[test]
fn shear_membrane_carries_the_measured_shear() {
    let silk = Fabric::SILK;
    let material = silk.shear_membrane().unwrap();
    let small = 1.0e-4;
    let per_area = |f: Mat3| material.membrane.energy(f, 2).unwrap() * material.thickness;
    let shear = Mat3::from_cols(Vec3::X, Vec3::new(small, 1.0, 0.0), Vec3::Z);
    let stretch = Mat3::from_diagonal(Vec3::new(1.0 + small, 1.0, 1.0));
    assert!(close(
        per_area(shear),
        0.5 * silk.shear * small * small,
        1.0e-3
    ));
    assert!(close(
        per_area(stretch),
        0.5 * silk.membrane_stretch_stiffness() * small * small,
        1.0e-3
    ));
    assert_eq!(silk.membrane_stretch_stiffness(), 2.0 * silk.shear);
    assert_eq!(material.areal_density, silk.areal_density);
    assert_eq!(material.bending.rigidity, silk.bending);
}
