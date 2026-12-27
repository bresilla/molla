//! One cloth mesh meeting itself on the GPU, with the CPU's checks.

#![cfg(feature = "gpu")]

#[path = "common/self_fold_checks.rs"]
#[allow(dead_code)]
mod checks;
#[path = "common/self_fold.rs"]
#[allow(dead_code)]
mod self_fold;

#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_crease_pairs_only_primitives_outside_the_rings() {
    checks::crease_pairs(true);
}

/// f32 positions of the two runs may round apart by a few ulps at the sheet's 1 m extent.
#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_flat_swinging_sheet_moves_as_without_self_contact() {
    checks::swing(true, 1.0e-6);
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_sheets_of_one_mesh_rest_on_each_other_as_two_meshes_do() {
    checks::stacked(true, 1.0e-6, [1.0e-6; 2]);
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_folded_strip_lands_on_itself_and_falls_through_without_self_collision() {
    checks::landing(true);
}

#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_free_fold_halves_meet_without_crossing_or_gaining_energy() {
    checks::free_fold(true);
}

/// The pile asks for more pairs than the initial capacity, and more entries per particle.
#[test]
#[ignore = "needs a real wgpu adapter"]
fn gpu_ribbon_piles_up_without_crossing() {
    checks::ribbon_pile(true, 2);
    checks::ribbon_pile(true, 1);
}
