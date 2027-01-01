//! Domain, grid and stepping configuration.

use molla_core::{Error, Result};

/// Grid nodes kept outside the domain box on every side.
pub const GRID_MARGIN: u32 = 3;

/// Most 4x4x4 node blocks a domain box may span, so a node key fits 32 bits.
pub const MAX_BLOCKS: u64 = 1 << 26;

/// Simulation domain and solver settings.
///
/// The domain is an axis-aligned box whose six faces are frictional walls or
/// mirror planes; the floor is `domain_min.y`. The background grid covers the
/// box plus [`GRID_MARGIN`] cells on each side and stores only the 4x4x4 node
/// blocks under particle stencils.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GranularConfig {
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    /// Grid spacing, m.
    pub cell_size: f32,
    /// Particles per cell along each axis; seeded spacing is `cell_size / particles_per_axis`
    /// unless `grain_spacing` sets it.
    pub particles_per_axis: u32,
    /// Distance between seeded particles, m, for a number per cell that is no cube; `None` takes it from
    /// `particles_per_axis`. A particle stands for the cube of it, so the density stays the material's.
    pub grain_spacing: Option<f32>,
    pub gravity: [f32; 3],
    pub max_particles: u32,
    /// Coulomb friction coefficient of the domain side walls and ceiling.
    pub wall_friction: f32,
    /// Coulomb friction coefficient of the floor, the `domain_min` y face.
    pub floor_friction: f32,
    /// Faces that are mirror planes, indexed `[axis][side]` with side 0 the
    /// `domain_min` face and side 1 the `domain_max` face. Grid nodes on a
    /// mirror face keep zero normal velocity in both directions and a free
    /// tangential velocity, which models one half of a domain symmetric about
    /// that plane; the face friction coefficients do not apply there. A
    /// `domain_max` mirror must be a whole number of cells from `domain_min`,
    /// so that grid nodes lie on it; the world rejects it otherwise.
    pub mirror: [[bool; 2]; 3],
    /// Courant number on the dilatational wave speed.
    pub cfl: f32,
    /// Upper bound on one substep, s.
    pub max_substep: f32,
    /// Initial slots of the sparse grid, in 4x4x4 node blocks; the world grows
    /// it to keep at least half the slots free.
    pub block_capacity: u32,
    /// Keeps a copy of the grains from before every step, so that a step that needs more grid slots
    /// than there are is redone on a larger grid. Without it the grains take a third less memory,
    /// and such a step stops the world with an error: nothing after the step before can be used, and
    /// only a state saved earlier brings it back. Give a long run a large `block_capacity` from the
    /// start.
    pub redo_steps: bool,
    /// Substeps between particle reorderings by grid block.
    pub sort_interval: u32,
    /// Carries along what a place in `f32` rounds away of every step, so that a slow grain moves
    /// at its speed everywhere. Without it a grain stands still that moves less than half the
    /// spacing of `f32` numbers in a step: with steps of 50 us that is 0.6 mm/s at 1 m from the
    /// origin and 20 mm/s at 30 m. A grain that wakes from resting ground starts without a remainder.
    pub exact_places: bool,
}

impl GranularConfig {
    /// Box `[min, max]` with 1 cm cells, two particles per cell axis and Earth gravity.
    pub fn new(domain_min: [f32; 3], domain_max: [f32; 3]) -> Self {
        Self {
            domain_min,
            domain_max,
            cell_size: 0.01,
            particles_per_axis: 2,
            grain_spacing: None,
            gravity: [0.0, -9.81, 0.0],
            max_particles: 1 << 20,
            wall_friction: 0.5,
            floor_friction: 0.5,
            mirror: [[false; 2]; 3],
            cfl: 0.45,
            max_substep: 2.0e-3,
            block_capacity: 1024,
            redo_steps: true,
            sort_interval: 16,
            exact_places: false,
        }
    }

    /// Sizes the cells so one seeded particle stands for one grain of `diameter`.
    pub fn with_grain_size(mut self, diameter: f32) -> Self {
        self.cell_size = diameter * self.particles_per_axis as f32;
        self.grain_spacing = None;
        self
    }

    /// Seeds particles `spacing` apart whatever the cell size, at most one cell.
    pub fn with_grain_spacing(mut self, spacing: f32) -> Self {
        self.grain_spacing = Some(spacing);
        self
    }

    /// Marks the `side` face (0 for `domain_min`, 1 for `domain_max`) of `axis` as a mirror plane.
    pub fn with_mirror(mut self, axis: usize, side: usize) -> Self {
        self.mirror[axis][side] = true;
        self
    }

    /// Mirror faces as a bit mask, bit `2 * axis + side`.
    pub(crate) fn mirror_mask(&self) -> u32 {
        (0..6)
            .filter(|&b| self.mirror[b / 2][b % 2])
            .fold(0, |m, b| m | 1 << b)
    }

    /// Coulomb coefficient of the `side` face of `axis`; zero on a mirror face.
    pub fn face_friction(&self, axis: usize, side: usize) -> f32 {
        if self.mirror[axis][side] {
            0.0
        } else if axis == 1 && side == 0 {
            self.floor_friction
        } else {
            self.wall_friction
        }
    }

    /// Seeded particle spacing, m.
    pub fn particle_spacing(&self) -> f32 {
        self.grain_spacing
            .unwrap_or(self.cell_size / self.particles_per_axis as f32)
    }

    /// Particles that a cell of undisturbed ground holds.
    pub fn particles_per_cell(&self) -> f32 {
        self.grain_spacing
            .map_or(self.particles_per_axis.pow(3) as f32, |s| {
                (self.cell_size / s).powi(3)
            })
    }

    /// Relative scatter of the density that grains see around them when they are spread evenly but not
    /// in rows. It falls with the 5/6 power of the grains per cell, as the scatter of such points does
    /// in space; the factor was counted for 2 to 27 grains per cell.
    pub fn density_noise(&self) -> f32 {
        0.15 * self.particles_per_cell().powf(-5.0 / 6.0)
    }

    /// Rest volume represented by one particle, m^3.
    pub fn particle_volume(&self) -> f32 {
        self.particle_spacing().powi(3)
    }

    /// World position of grid node `(0, 0, 0)`.
    pub fn grid_origin(&self) -> [f32; 3] {
        let m = GRID_MARGIN as f32 * self.cell_size;
        [
            self.domain_min[0] - m,
            self.domain_min[1] - m,
            self.domain_min[2] - m,
        ]
    }

    /// Grid nodes along each axis.
    pub fn grid_dims(&self) -> [u32; 3] {
        std::array::from_fn(|a| {
            let span = self.domain_max[a] - self.domain_min[a];
            (span / self.cell_size - 1e-3).ceil() as u32 + 2 * GRID_MARGIN + 1
        })
    }

    /// Number of 4x4x4 node blocks the grid spans; only blocks under particles are stored.
    pub fn block_count(&self) -> u64 {
        self.grid_dims()
            .iter()
            .map(|&n| u64::from(n.div_ceil(4)))
            .product()
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let finite = self
            .domain_min
            .iter()
            .chain(&self.domain_max)
            .chain(&self.gravity)
            .all(|v| v.is_finite());
        let spans = (0..3).all(|a| self.domain_max[a] - self.domain_min[a] >= self.cell_size);
        let ok = finite
            && spans
            && self.cell_size.is_finite()
            && self.cell_size > 0.0
            && self.particles_per_axis > 0
            && self
                .grain_spacing
                .is_none_or(|s| s > 0.0 && s <= 1.001 * self.cell_size)
            && self.max_particles > 0
            && self.wall_friction >= 0.0
            && self.floor_friction >= 0.0
            && self.cfl > 0.0
            && self.cfl <= 1.0
            && self.max_substep > 0.0
            && self.sort_interval > 0
            && self.block_capacity > 0
            && self.block_count() <= MAX_BLOCKS;
        if ok {
            self.check_mirror_nodes()
        } else {
            Err(Error::Build(format!("invalid granular config {self:?}")))
        }
    }

    /// Rejects a mirror on a `domain_max` face that is not a whole number of
    /// cells from `domain_min`, and names the nearest spans that are.
    fn check_mirror_nodes(&self) -> Result<()> {
        for a in 0..3 {
            if !self.mirror[a][1] {
                continue;
            }
            let span = self.domain_max[a] - self.domain_min[a];
            let cells = span / self.cell_size;
            if (cells - cells.round()).abs() <= 1e-3 {
                continue;
            }
            let lo = cells.floor() * self.cell_size;
            let hi = cells.ceil() * self.cell_size;
            return Err(Error::Build(format!(
                "mirror on the domain_max face of axis {a} is {cells:.3} cells of {} m from domain_min, off the grid nodes: use a span of {lo:.6} or {hi:.6} m (domain_max {:.6} or {:.6}, or domain_min {:.6} or {:.6})",
                self.cell_size,
                self.domain_min[a] + lo,
                self.domain_min[a] + hi,
                self.domain_max[a] - lo,
                self.domain_max[a] - hi,
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grain_size_sets_the_seeded_spacing() {
        let mut c = GranularConfig::new([0.0; 3], [1.0; 3]);
        c.particles_per_axis = 3;
        let c = c.with_grain_size(0.01);
        assert!((c.particle_spacing() - 0.01).abs() < 1e-7);
        assert!((c.cell_size - 0.03).abs() < 1e-7);
    }

    #[test]
    fn grid_covers_domain_with_margin() {
        let c = GranularConfig::new([-0.5, 0.0, -0.5], [0.5, 0.4, 0.5]);
        assert_eq!(c.grid_dims(), [107, 47, 107]);
        let o = c.grid_origin();
        assert!((o[1] + 0.03).abs() < 1e-6);
        let top = o[1] + (c.grid_dims()[1] - 1) as f32 * c.cell_size;
        assert!(top >= c.domain_max[1] + 0.029);
        assert!((c.particle_volume() - 1.25e-7).abs() < 1e-12);
        assert!(c.validate().is_ok());
    }

    #[test]
    fn mirror_faces_pack_by_axis_and_side() {
        let c = GranularConfig::new([0.0; 3], [1.0; 3]);
        assert_eq!(c.mirror_mask(), 0);
        assert_eq!(c.face_friction(1, 0), c.floor_friction);
        let mut c = c.with_mirror(0, 0).with_mirror(2, 1);
        c.wall_friction = 0.7;
        c.floor_friction = 0.3;
        assert_eq!(c.mirror_mask(), 0b10_0001);
        assert_eq!(c.face_friction(0, 0), 0.0);
        assert_eq!(c.face_friction(0, 1), 0.7);
        assert_eq!(c.face_friction(1, 0), 0.3);
        assert_eq!(c.face_friction(1, 1), 0.7);
        assert_eq!(c.face_friction(2, 1), 0.0);
        assert_eq!(c.with_mirror(1, 0).face_friction(1, 0), 0.0);
    }

    #[test]
    fn max_face_mirror_must_sit_on_a_node_plane() {
        let off = |reach: f32| {
            let mut c =
                GranularConfig::new([-reach, 0.06, -reach], [reach, 1.6, 0.0]).with_mirror(2, 1);
            c.cell_size = 0.0125;
            c
        };
        let error = off(0.42).validate().unwrap_err().to_string();
        assert!(
            error.contains("33.600 cells")
                && error.contains("0.412500")
                && error.contains("0.425000"),
            "{error}"
        );
        assert!(off(0.425).validate().is_ok());
        let mut min_face = GranularConfig::new([0.0; 3], [1.0, 1.0, 0.42]).with_mirror(2, 0);
        min_face.cell_size = 0.0125;
        assert!(min_face.validate().is_ok());
    }

    #[test]
    fn density_scatters_less_with_more_grains() {
        let mut c = GranularConfig::new([0.0; 3], [1.0; 3]);
        assert!((c.density_noise() - 0.0265).abs() < 1e-4);
        c.grain_spacing = Some(c.cell_size / 1.5);
        assert!((c.density_noise() - 0.0544).abs() < 1e-4);
    }

    #[test]
    fn degenerate_domain_is_rejected() {
        let c = GranularConfig::new([0.0; 3], [1.0, 0.001, 1.0]);
        assert!(c.validate().is_err());
    }
}
