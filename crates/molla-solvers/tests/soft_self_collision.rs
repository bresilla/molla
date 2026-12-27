//! One cloth mesh meeting itself on the CPU: pairs outside the self-contact rings only, a flat
//! sheet that moves exactly as without self-contact, two sheets of one mesh that rest on each
//! other as two meshes do, a fold that lands on itself, a free fold whose halves meet and a
//! ribbon that piles up in folds.

#[path = "common/self_fold_checks.rs"]
mod checks;
#[path = "common/self_fold.rs"]
#[allow(dead_code)]
mod self_fold;

#[test]
fn crease_pairs_only_primitives_outside_the_rings() {
    checks::crease_pairs(false);
}

#[test]
fn flat_swinging_sheet_moves_as_without_self_contact() {
    checks::swing(false, 0.0);
}

/// Two meshes that do not meet themselves land 1.05 mm away at 1e5 N/m: 20 iterations leave the
/// impact unsolved.
#[test]
fn sheets_of_one_mesh_rest_on_each_other_as_two_meshes_do() {
    checks::stacked(false, 1.0e-12, [1.0e-12, 1.1e-3]);
}

#[test]
fn two_cloths_land_as_two_self_colliding_ones_once_the_impact_is_solved() {
    checks::stacked_solved();
}

#[test]
fn folded_strip_lands_on_itself_and_falls_through_without_self_collision() {
    checks::landing(false);
}

#[test]
fn free_fold_halves_meet_without_crossing_or_gaining_energy() {
    checks::free_fold(false);
}

#[test]
fn ribbon_piles_up_without_crossing() {
    checks::ribbon_pile(false, 2);
    checks::ribbon_pile(false, 1);
}
