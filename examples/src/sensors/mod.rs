//! Sensors: IMU, force, camera, LiDAR, radar, ultrasonic and sonar on live state.

pub mod camera_lights;
pub mod camera_textures;
pub mod radar_traffic;
pub mod sensor_arm;
pub mod sensor_field;
pub mod sensor_rover;
pub mod sonar_survey;
pub mod ultrasonic_barn;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&sensor_arm::SPEC),
    Entry::Scene(&sensor_rover::SPEC),
    Entry::Scene(&sensor_field::SPEC),
    Entry::Scene(&camera_lights::SPEC),
    Entry::Scene(&camera_textures::SPEC),
    Entry::Scene(&radar_traffic::SPEC),
    Entry::Scene(&ultrasonic_barn::SPEC),
    Entry::Scene(&sonar_survey::SPEC),
];
