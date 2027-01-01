//! Wheeled and tracked vehicles on tyre and track force models.

pub mod bale_loader;
pub mod brush_locked_skid;
pub mod car_abs;
pub mod car_converter;
pub mod car_fleet_gpu;
pub mod car_slalom;
pub mod diff_split_mu;
pub mod field_two_passes;
pub mod leaf_springs;
pub mod mecanum_rover;
mod rover;
pub mod rover_climb;
pub mod rover_course;
pub mod six_turns;
pub mod soft_field_ruts;
pub mod suspension_course;
pub mod suspension_rig;
pub mod suspension_setups;
pub mod tracked_obstacles;
pub mod tracked_skid_steer;
pub mod tractor_hst;
pub mod tractor_old_rut;
pub mod tractor_pto;
pub mod tractor_pull;
pub mod truck_trailer;
pub mod twist_climb;
pub mod vehicle_terrain;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&vehicle_terrain::SPEC),
    Entry::Scene(&car_slalom::SPEC),
    Entry::Scene(&car_abs::SPEC),
    Entry::Scene(&car_converter::SPEC),
    Entry::Scene(&brush_locked_skid::SPEC),
    Entry::Scene(&tractor_pull::SPEC),
    Entry::Scene(&tractor_pto::SPEC),
    Entry::Scene(&tractor_hst::SPEC),
    Entry::Scene(&diff_split_mu::SPEC),
    Entry::Scene(&tracked_skid_steer::SPEC),
    Entry::Scene(&soft_field_ruts::SPEC),
    Entry::Scene(&field_two_passes::SPEC),
    Entry::Scene(&tractor_old_rut::SPEC),
    Entry::Scene(&truck_trailer::SPEC),
    Entry::Scene(&bale_loader::SPEC),
    Entry::Scene(&leaf_springs::SPEC),
    Entry::Scene(&suspension_course::SPEC),
    Entry::Scene(&suspension_rig::SPEC),
    Entry::Scene(&suspension_setups::SPEC),
    Entry::Scene(&rover_climb::SPEC),
    Entry::Scene(&rover_course::SPEC),
    Entry::Scene(&rover_course::rocks::SPEC),
    Entry::Scene(&mecanum_rover::SPEC),
    Entry::Scene(&six_turns::SPEC),
    Entry::Scene(&twist_climb::SPEC),
    Entry::Scene(&tracked_obstacles::SPEC),
    Entry::Scene(&car_fleet_gpu::SPEC),
];
