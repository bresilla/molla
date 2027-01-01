//! Floor, light and background of the drawn scene for the pictures of a simulated camera.

use crate::harness::prelude::*;
use molla_sensors::{CameraLight, CameraLights, TiledCamera};

/// Colour of the bare floor.
pub const FLOOR: Color32 = Color32::from_rgb(194, 193, 190);

/// Light from all sides; with [`sun`] it shows the floor in its own colour.
pub const AMBIENT: Vec3 = Vec3::splat(0.6);

/// Backdrop at the horizon and high above it.
const SWEEP: [Color32; 2] = [
    Color32::from_rgb(214, 214, 212),
    Color32::from_rgb(150, 161, 176),
];

/// One light with shadows that shines along `direction`.
pub fn sun(direction: Vec3) -> CameraLights {
    CameraLights::one(CameraLight::directional(direction, Vec3::splat(0.5)).with_shadows())
}

/// Backdrop seen along a unit vector that rises by `up`.
fn colour(up: f64) -> Color32 {
    let rise = (up / 0.55).clamp(0.0, 1.0);
    palette::mix(SWEEP[0], SWEEP[1], rise * rise * (3.0 - 2.0 * rise))
}

/// Fill the pixels of `pictures` in which the first view of `camera` hits nothing.
pub fn behind(camera: &TiledCamera, ids: &[u32], pictures: &mut [Panel]) -> Result<()> {
    let model = camera.config().camera_model();
    let turn = camera.poses_host()?[0].rotation;
    for (k, _) in ids.iter().enumerate().filter(|(_, id)| **id == u32::MAX) {
        let (x, y) = (k as u32 % model.width, k as u32 / model.width);
        let sky = colour((turn * model.pixel_ray(x, y).1).normalize().y);
        for picture in pictures.iter_mut() {
            picture.pixels[k] = sky;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_backdrop_darkens_from_the_horizon_up() {
        assert_eq!(colour(-0.2), SWEEP[0]);
        assert_eq!(colour(0.9), SWEEP[1]);
        let half = colour(0.275);
        assert!(half.r() < SWEEP[0].r() && half.r() > SWEEP[1].r());
    }
}
