//! Contact-patch cells and the aggregated output of the patch brush.

/// One tread cell in contact.
#[derive(Clone, Copy, Debug)]
pub struct TireContactCell {
    /// Rolling coordinate (m), positive forward of the wheel centre.
    pub local_x: f64,
    /// Width coordinate (m) of the cell's strip.
    pub local_z: f64,
    pub penetration: f64,
    pub area: f64,
    pub normal_load: f64,
    /// Ground normal under the cell.
    pub normal: [f64; 3],
    /// Brush force along the heading (N).
    pub tangential_force: f64,
    /// Brush force along the wheel side (N).
    pub lateral_force: f64,
    pub sliding: bool,
}

impl TireContactCell {
    fn is_finite(&self) -> bool {
        [
            self.local_x,
            self.local_z,
            self.penetration,
            self.area,
            self.normal_load,
            self.tangential_force,
            self.lateral_force,
        ]
        .iter()
        .chain(&self.normal)
        .all(|v| v.is_finite())
    }
}

/// Total contact output of one tyre.
#[derive(Clone, Debug)]
pub struct RealTireContact {
    pub in_contact: bool,
    pub force: [f64; 3],
    pub normal_load: f64,
    pub longitudinal_force: f64,
    pub lateral_force: f64,
    /// Aligning moment about the ground normal (N m), in the `heading x side` basis.
    pub aligning_moment_z: f64,
    /// Camber (rad): the wheel up-vector's projection onto the side direction.
    pub camber_angle_rad: f64,
    /// Pressure centre along the rolling axis (m).
    pub contact_center_x: f64,
    /// Lateral-force centre along the rolling axis (m).
    pub force_resultant_x: f64,
    /// `contact_center_x - force_resultant_x` (m).
    pub pneumatic_trail_m: f64,
    pub rolling_resistance_force: f64,
    pub slip_ratio: f64,
    pub slip_speed: f64,
    pub lateral_slip_speed: f64,
    pub slip_angle_rad: f64,
    pub patch_length: f64,
    pub contact_count: usize,
    pub sliding_count: usize,
    /// Fraction of cells in adhesion.
    pub adhesion_fraction: f64,
    /// Fraction of cells sliding.
    pub sliding_fraction: f64,
    /// Sum of the static friction budgets of the cells (N).
    pub available_friction_budget: f64,
    /// Tangential friction actually used (N).
    pub consumed_friction_budget: f64,
    /// Longitudinal tread stiffness at this operating point (N/m).
    pub effective_longitudinal_stiffness: f64,
    /// Cornering stiffness at this operating point (N/rad).
    pub effective_cornering_stiffness: f64,
    pub cells: Vec<TireContactCell>,
    /// Power dissipated by the sliding cells (W).
    pub dissipated_power: f64,
}

impl RealTireContact {
    pub(crate) fn empty() -> Self {
        Self {
            in_contact: false,
            force: [0.0; 3],
            normal_load: 0.0,
            longitudinal_force: 0.0,
            lateral_force: 0.0,
            aligning_moment_z: 0.0,
            camber_angle_rad: 0.0,
            contact_center_x: 0.0,
            force_resultant_x: 0.0,
            pneumatic_trail_m: 0.0,
            rolling_resistance_force: 0.0,
            slip_ratio: 0.0,
            slip_speed: 0.0,
            lateral_slip_speed: 0.0,
            slip_angle_rad: 0.0,
            patch_length: 0.0,
            contact_count: 0,
            sliding_count: 0,
            adhesion_fraction: 0.0,
            sliding_fraction: 0.0,
            available_friction_budget: 0.0,
            consumed_friction_budget: 0.0,
            effective_longitudinal_stiffness: 0.0,
            effective_cornering_stiffness: 0.0,
            cells: Vec::new(),
            dissipated_power: 0.0,
        }
    }

    /// Total area of the cells in contact (m^2).
    pub fn contact_area(&self) -> f64 {
        self.cells.iter().map(|c| c.area).sum()
    }

    pub fn is_finite(&self) -> bool {
        [
            self.normal_load,
            self.longitudinal_force,
            self.lateral_force,
            self.aligning_moment_z,
            self.camber_angle_rad,
            self.contact_center_x,
            self.force_resultant_x,
            self.pneumatic_trail_m,
            self.rolling_resistance_force,
            self.slip_ratio,
            self.slip_speed,
            self.lateral_slip_speed,
            self.slip_angle_rad,
            self.patch_length,
            self.adhesion_fraction,
            self.sliding_fraction,
            self.available_friction_budget,
            self.consumed_friction_budget,
            self.effective_longitudinal_stiffness,
            self.effective_cornering_stiffness,
            self.dissipated_power,
        ]
        .iter()
        .chain(&self.force)
        .all(|v| v.is_finite())
            && self.cells.iter().all(TireContactCell::is_finite)
    }
}
