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
    /// Columns whose slopes have to be looked at, one bit each.
    pub hot: Marks,
    /// Whether the field lists this tile as holding hot columns.
    pub restless: bool,
    /// Columns at work in the present round, and those that take no part.
    pub queued: Marks,
    pub closed: Marks,
}

/// One bit per column of a tile.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Marks([u32; TILE]);

impl Marks {
    /// Sets the bit and returns whether it was clear.
    pub fn set(&mut self, cell: usize) -> bool {
        let bit = 1 << (cell % TILE);
        let row = &mut self.0[cell / TILE];
        let new = *row & bit == 0;
        *row |= bit;
        new
    }

    pub fn get(&self, cell: usize) -> bool {
        self.0[cell / TILE] >> (cell % TILE) & 1 == 1
    }

    pub fn rows(self) -> [u32; TILE] {
        self.0
    }

    pub fn from_rows(rows: [u32; TILE]) -> Self {
        Self(rows)
    }

    pub fn iter(self) -> impl Iterator<Item = usize> {
        self.0.into_iter().enumerate().flat_map(|(k, mut row)| {
            std::iter::from_fn(move || {
                let i = row.trailing_zeros() as usize;
                row &= row.wrapping_sub(1);
                (i < TILE).then_some(k * TILE + i)
            })
        })
    }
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
            hot: Marks::default(),
            restless: false,
            queued: Marks::default(),
            closed: Marks::default(),
        }
    }
}
