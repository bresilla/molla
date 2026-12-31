//! Columns of one touched tile.

/// Columns along a side of a tile.
pub const TILE: usize = 32;
pub(crate) const CELLS: usize = TILE * TILE;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Tile {
    /// Place of the tile in the table of the field.
    pub key: u32,
    /// Number of the last change.
    pub changed: u64,
    /// Height from which the depth of the firm surface counts.
    pub level: [f64; CELLS],
    /// Depth of the firm surface below `level`.
    pub plastic: [f64; CELLS],
    /// Depth that earlier passes have added.
    pub creep: [f32; CELLS],
    /// Units of firm soil down to the floor.
    pub ground: [u32; CELLS],
    /// Units of loose soil on top.
    pub cover: [u32; CELLS],
    /// Given layer that names the kind of the loose soil.
    pub cover_layer: [u8; CELLS],
}

impl Tile {
    pub fn new(key: u32, units: u32) -> Self {
        Self {
            key,
            changed: 0,
            level: [0.0; CELLS],
            plastic: [0.0; CELLS],
            creep: [0.0; CELLS],
            ground: [units; CELLS],
            cover: [0; CELLS],
            cover_layer: [0; CELLS],
        }
    }
}
