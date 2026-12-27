//! Sensors: IMU, force, camera, LiDAR, radar, ultrasonic and sonar on live state.

mod backdrop;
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
pub mod marks;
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

/// `n` with commas between the thousands.
fn grouped(n: usize) -> String {
    let digits = n.to_string();
    let mut text = String::new();
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            text.push(',');
        }
        text.push(digit);
    }
    text
}

/// First column and row of the `n`-th comparison of every `stride`-th pixel: with a stride of 12
/// it takes 144 comparisons before a start comes back.
fn grid_start(n: usize, stride: u32) -> (u32, u32) {
    let n = n as u32;
    (5 * n % stride, 5 * (n + n / stride) % stride)
}

/// Line on how the pixels of a camera compare with those of a second calculation.
fn compared(pixels: usize, misses: usize) -> String {
    let result = match misses {
        0 => format!("all {} pixels agree", grouped(pixels)),
        _ => format!("{} of {} pixels differ", grouped(misses), grouped(pixels)),
    };
    format!("compared with a second calculation: {result}")
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grids_of_later_comparisons_start_elsewhere() {
        let starts: std::collections::HashSet<_> = (0..144).map(|n| grid_start(n, 12)).collect();
        assert_eq!(starts.len(), 144);
        assert!(starts.iter().all(|&(x, y)| x < 12 && y < 12));
    }

    #[test]
    fn the_comparison_line_says_all_only_without_a_miss() {
        assert!(compared(41_160, 0).ends_with("all 41,160 pixels agree"));
        assert!(compared(1_041_160, 1).ends_with(": 1 of 1,041,160 pixels differ"));
    }
}
