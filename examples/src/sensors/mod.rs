//! Sensors: IMU, force, camera, LiDAR, radar, ultrasonic and sonar on live state.

pub mod camera_annotations;
pub mod camera_exposure;
pub mod camera_lights;
pub mod camera_textures;
pub mod depth_to_mesh;
pub mod force_torque_wrist;
pub mod gpu_clock;
pub mod imu_dead_reckoning;
pub mod lidar_mapping;
pub mod lidar_presets;
pub mod props;
pub mod radar_traffic;
pub mod radar_vs_lidar;
pub mod raycast_storm;
pub mod sensor_arm;
pub mod sensor_field;
pub mod sensor_rover;
pub mod sensor_wall;
pub mod shape_morph;
pub mod solids;
pub mod sonar_seabed;
pub mod sonar_survey;
pub mod touch_pad;
pub mod ultrasonic_barn;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&sensor_arm::SPEC),
    Entry::Scene(&sensor_rover::SPEC),
    Entry::Scene(&sensor_field::SPEC),
    Entry::Scene(&camera_lights::SPEC),
    Entry::Scene(&camera_textures::SPEC),
    Entry::Scene(&camera_annotations::SPEC),
    Entry::Scene(&lidar_presets::SPEC),
    Entry::Scene(&camera_exposure::SPEC),
    Entry::Scene(&radar_traffic::SPEC),
    Entry::Scene(&ultrasonic_barn::SPEC),
    Entry::Scene(&sonar_survey::SPEC),
    Entry::Scene(&lidar_mapping::SPEC),
    Entry::Scene(&depth_to_mesh::SPEC),
    Entry::Scene(&imu_dead_reckoning::SPEC),
    Entry::Scene(&touch_pad::SPEC),
    Entry::Scene(&sensor_wall::SPEC),
    Entry::Scene(&radar_vs_lidar::SPEC),
    Entry::Scene(&sonar_seabed::SPEC),
    Entry::Scene(&raycast_storm::SPEC),
    Entry::Scene(&force_torque_wrist::SPEC),
    Entry::Scene(&shape_morph::SPEC),
];
