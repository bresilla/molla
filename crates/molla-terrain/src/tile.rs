//! Columns of one touched tile.

/// Columns along a side of a tile.
pub const TILE: usize = 32;
pub(crate) const CELLS: usize = TILE * TILE;
const LAYER_BITS: u32 = 3;
/// Most steps of crumbled soil that a column counts.
pub(crate) const STEPS: u32 = (1 << (16 - LAYER_BITS)) - 1;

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
    /// Given layer that names the kind of the loose soil, in the lowest [`LAYER_BITS`], and how
    /// much at the top of the firm soil has crumbled before it was pressed, in steps of the
    /// field's own size.
    pub top: [u16; CELLS],
    /// Columns whose slopes have to be looked at, one bit each.
    pub hot: Marks,
    /// Whether the field lists this tile as holding hot columns.
    pub restless: bool,
    /// Columns at work in the present round, and those that take no part.
    pub queued: Marks,
    pub closed: Marks,
    /// Columns whose soil was dug out and has not come back.
    pub dug: Marks,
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

    pub fn clear(&mut self, cell: usize) {
        self.0[cell / TILE] &= !(1 << (cell % TILE));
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
    /// Given layer that names the kind of the loose soil.
    pub fn layer(&self, cell: usize) -> u8 {
        (self.top[cell] & ((1 << LAYER_BITS) - 1)) as u8
    }

    pub fn set_layer(&mut self, cell: usize, layer: u8) {
        self.top[cell] = self.top[cell] >> LAYER_BITS << LAYER_BITS | u16::from(layer);
    }

    /// Units at the top of the firm soil that have crumbled, to half a `step`.
    pub fn broken(&self, cell: usize, step: u32) -> u32 {
        (u32::from(self.top[cell] >> LAYER_BITS) * step).min(self.ground[cell])
    }

    pub fn set_broken(&mut self, cell: usize, units: u32, step: u32) {
        let steps = (units.saturating_add(step / 2) / step).min(STEPS) as u16;
        self.top[cell] = steps << LAYER_BITS | u16::from(self.layer(cell));
    }

    /// Whether soil may neither leave nor enter a column.
    pub fn is_shut(&self, cell: usize) -> bool {
        self.closed.get(cell) || self.dug.get(cell)
    }

    pub fn new(key: u32, units: u32) -> Self {
        Self {
            key,
            changed: 0,
            level: [0.0; CELLS],
            plastic: [0.0; CELLS],
            creep: [0.0; CELLS],
            ground: [units; CELLS],
            cover: [0; CELLS],
            top: [0; CELLS],
            hot: Marks::default(),
            restless: false,
            queued: Marks::default(),
            closed: Marks::default(),
            dug: Marks::default(),
        }
    }
}
