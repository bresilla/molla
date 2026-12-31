//! Whole numbers of grains per cell axis keep every place, volume and offset to the bit.

use molla_granular::cpu::CpuGranular;
use molla_granular::ground::{GivenGround, GivenSurface, GroundLayer, TileKey};
use molla_granular::{GranularConfig, GranularMaterial, MaterialId};

/// FNV-1a over the bits of `values`.
fn mark(values: impl Iterator<Item = f32>) -> u64 {
    values.fold(0xcbf2_9ce4_8422_2325, |h, v| {
        (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Marks of a filled box and of two tiles of given ground, recorded before spacings could be set.
const BEFORE: [(u32, u64, u64); 3] = [
    (1, 0x8a8d_35ea_8951_e9ea, 0xae93_f112_e865_116e),
    (2, 0x7f34_11b2_7bf8_0fb3, 0x96c1_2d0e_0fb8_28ab),
    (3, 0xc129_860c_2da6_8fcd, 0xc636_d26c_4db1_27a4),
];

#[test]
fn whole_numbers_per_axis_give_the_same_grains_as_before() {
    let found = BEFORE.map(|(per_axis, ..)| {
        let mut cfg = GranularConfig::new([0.0; 3], [0.36, 0.3, 0.36]);
        cfg.cell_size = 0.03;
        cfg.particles_per_axis = per_axis;
        let spacing = 0.03f32 / per_axis as f32;
        assert_eq!(cfg.particle_spacing().to_bits(), spacing.to_bits());
        assert_eq!(cfg.particle_volume().to_bits(), spacing.powi(3).to_bits());
        let soil = GranularMaterial::damp_sand();
        let mut sim = CpuGranular::new(cfg, soil);
        sim.spawn_box([0.0; 3], [0.36, 0.3, 0.36], [0.0; 3]);
        let filling = mark(sim.particles.iter().flat_map(|p| p.x.to_array()));
        let ground = GivenGround {
            surface: GivenSurface::Flat(0.5),
            layers: vec![GroundLayer {
                thickness: 0.05,
                material: MaterialId(0),
                tag: 0,
            }],
            spacing,
            columns: 8 * per_axis,
            grains: 10 * per_axis,
            seed: 3,
        };
        let tiles = [-1, 2].map(|x| ground.tile(TileKey { z: 1, x }, 0, &[soil], 9.81));
        let laid = mark(tiles.iter().flatten().flat_map(|g| {
            let stress = g.stress.to_cols_array();
            g.position.to_array().into_iter().chain(stress)
        }));
        println!("({per_axis}, {filling:#018x}, {laid:#018x})");
        (per_axis, filling, laid)
    });
    assert_eq!(found, BEFORE);
}
