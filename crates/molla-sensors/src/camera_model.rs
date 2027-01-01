//! Camera projection: pinhole intrinsics with Brown-Conrady or Kannala-Brandt (fisheye) lens
//! distortion, or an orthographic projection, shared by the GPU ray generator and the host
//! `project`/`unproject_ray`.
//!
//! Camera-local frame: +X right, +Y up, looking down -Z. Image frame: column `u` to the
//! right, row `v` down, pixel `(0, 0)` covering `[0, 1]^2`, so the centre of pixel `(x, y)`
//! is `(x + 0.5, y + 0.5)`.

use molla_core::{Error, Result};
use molla_math::{Real, Vec3};

/// Focal lengths and principal point in pixels; `fx`, `fy` are pixels per metre for
/// [`Lens::Orthographic`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Intrinsics {
    pub fx: Real,
    pub fy: Real,
    pub cx: Real,
    pub cy: Real,
}

impl Intrinsics {
    /// Square pixels, principal point at the image centre, vertical field of view `fov_y`.
    pub fn from_fov_y(width: u32, height: u32, fov_y: Real) -> Self {
        let f = 0.5 * Real::from(height) / (0.5 * fov_y).tan();
        Self {
            fx: f,
            fy: f,
            cx: 0.5 * Real::from(width),
            cy: 0.5 * Real::from(height),
        }
    }

    /// Orthographic scale: square pixels, principal point at the image centre and
    /// `view_height` metres from the top to the bottom row.
    pub fn orthographic(width: u32, height: u32, view_height: Real) -> Self {
        let f = Real::from(height) / view_height;
        Self {
            fx: f,
            fy: f,
            cx: 0.5 * Real::from(width),
            cy: 0.5 * Real::from(height),
        }
    }
}

/// Lens model: distortion of normalized image coordinates, or an orthographic projection.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Lens {
    #[default]
    Pinhole,
    /// Radial `k1, k2, k3` and tangential `p1, p2` terms (OpenCV `calib3d` order).
    BrownConrady {
        k1: Real,
        k2: Real,
        p1: Real,
        p2: Real,
        k3: Real,
    },
    /// Equidistant fisheye `theta_d = theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)`.
    KannalaBrandt {
        k1: Real,
        k2: Real,
        k3: Real,
        k4: Real,
    },
    /// Parallel rays along the optical axis from the image plane through the camera origin;
    /// `fx`, `fy` in pixels per metre.
    Orthographic,
}

impl Lens {
    /// Model id and eight coefficients in the GPU layout.
    pub fn packed(&self) -> (u32, [f32; 8]) {
        match *self {
            Self::Pinhole => (0, [0.0; 8]),
            Self::BrownConrady { k1, k2, p1, p2, k3 } => {
                (1, [k1, k2, p1, p2, k3, 0.0, 0.0, 0.0].map(|v| v as f32))
            }
            Self::KannalaBrandt { k1, k2, k3, k4 } => {
                (2, [k1, k2, k3, k4, 0.0, 0.0, 0.0, 0.0].map(|v| v as f32))
            }
            Self::Orthographic => (3, [0.0; 8]),
        }
    }

    fn coefficients(&self) -> [Real; 5] {
        match *self {
            Self::Pinhole | Self::Orthographic => [0.0; 5],
            Self::BrownConrady { k1, k2, p1, p2, k3 } => [k1, k2, p1, p2, k3],
            Self::KannalaBrandt { k1, k2, k3, k4 } => [k1, k2, k3, k4, 0.0],
        }
    }
}

/// Fixed-point iterations of the Brown-Conrady inverse.
const UNDISTORT_ITERATIONS: usize = 20;
/// Newton iterations of the Kannala-Brandt inverse.
const FISHEYE_ITERATIONS: usize = 10;

/// Image size, intrinsics and lens of one camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraModel {
    pub width: u32,
    pub height: u32,
    pub intrinsics: Intrinsics,
    pub lens: Lens,
}

impl CameraModel {
    pub fn pinhole(width: u32, height: u32, fov_y: Real) -> Self {
        Self {
            width,
            height,
            intrinsics: Intrinsics::from_fov_y(width, height, fov_y),
            lens: Lens::Pinhole,
        }
    }

    pub fn with_lens(mut self, lens: Lens) -> Self {
        self.lens = lens;
        self
    }

    pub fn validate(&self) -> Result<()> {
        let k = self.intrinsics;
        let finite = [k.fx, k.fy, k.cx, k.cy]
            .into_iter()
            .chain(self.lens.coefficients())
            .all(Real::is_finite);
        if self.width == 0 || self.height == 0 || !finite || k.fx <= 0.0 || k.fy <= 0.0 {
            return Err(Error::Solver(
                "camera model: zero size, non-finite or non-positive intrinsics".into(),
            ));
        }
        Ok(())
    }

    /// Brown-Conrady distortion of normalized coordinates; identity for other lenses.
    fn distort(&self, x: Real, y: Real) -> (Real, Real) {
        let Lens::BrownConrady { k1, k2, p1, p2, k3 } = self.lens else {
            return (x, y);
        };
        let r2 = x * x + y * y;
        let radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
        (
            x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
            y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y,
        )
    }

    /// Image-frame point (+Z forward, +Y down) to pixel; `None` behind a non-fisheye lens.
    fn project_image(&self, d: Vec3) -> Option<[Real; 2]> {
        let k = self.intrinsics;
        let (xd, yd) = match self.lens {
            Lens::KannalaBrandt { k1, k2, k3, k4 } => {
                let r = (d.x * d.x + d.y * d.y).sqrt();
                let theta = r.atan2(d.z);
                let t2 = theta * theta;
                let theta_d = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))));
                if r == 0.0 {
                    (0.0, 0.0)
                } else {
                    (theta_d * d.x / r, theta_d * d.y / r)
                }
            }
            Lens::Orthographic if d.z > 0.0 => (d.x, d.y),
            _ if d.z <= 0.0 => return None,
            _ => self.distort(d.x / d.z, d.y / d.z),
        };
        Some([k.fx * xd + k.cx, k.fy * yd + k.cy])
    }

    /// Pixel coordinates of camera-local point `p`; `None` when it cannot be imaged.
    pub fn project(&self, p: Vec3) -> Option<[Real; 2]> {
        self.project_image(Vec3::new(p.x, -p.y, -p.z))
    }

    /// Camera-local origin and unit direction of the ray seen at pixel coordinates `pixel`.
    /// Origins are the camera origin except for [`Lens::Orthographic`], whose rays start on
    /// the image plane `z = 0`.
    pub fn unproject_ray(&self, pixel: [Real; 2]) -> (Vec3, Vec3) {
        let k = self.intrinsics;
        let (xd, yd) = ((pixel[0] - k.cx) / k.fx, (pixel[1] - k.cy) / k.fy);
        let image = match self.lens {
            Lens::Orthographic => return (Vec3::new(xd, -yd, 0.0), Vec3::NEG_Z),
            Lens::Pinhole => Vec3::new(xd, yd, 1.0),
            Lens::BrownConrady { k1, k2, p1, p2, k3 } => {
                let (mut x, mut y) = (xd, yd);
                for _ in 0..UNDISTORT_ITERATIONS {
                    let r2 = x * x + y * y;
                    let radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
                    let dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
                    let dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
                    x = (xd - dx) / radial;
                    y = (yd - dy) / radial;
                }
                Vec3::new(x, y, 1.0)
            }
            Lens::KannalaBrandt { k1, k2, k3, k4 } => {
                let theta_d = (xd * xd + yd * yd).sqrt();
                let mut theta = theta_d;
                for _ in 0..FISHEYE_ITERATIONS {
                    let t2 = theta * theta;
                    let f = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - theta_d;
                    let df =
                        1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)));
                    theta -= f / df;
                }
                if theta_d == 0.0 {
                    Vec3::Z
                } else {
                    let s = theta.sin() / theta_d;
                    Vec3::new(xd * s, yd * s, theta.cos())
                }
            }
        }
        .normalize();
        (Vec3::ZERO, Vec3::new(image.x, -image.y, -image.z))
    }

    /// Camera-local origin and unit direction of the ray through the centre of pixel `(x, y)`.
    pub fn pixel_ray(&self, x: u32, y: u32) -> (Vec3, Vec3) {
        self.unproject_ray([Real::from(x) + 0.5, Real::from(y) + 0.5])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lenses() -> [Lens; 3] {
        [
            Lens::Pinhole,
            Lens::BrownConrady {
                k1: -0.28,
                k2: 0.07,
                p1: 0.001,
                p2: -0.0015,
                k3: 0.0,
            },
            Lens::KannalaBrandt {
                k1: 0.05,
                k2: -0.01,
                k3: 0.002,
                k4: -0.0003,
            },
        ]
    }

    #[test]
    fn pinhole_projects_by_the_intrinsics() {
        let model = CameraModel {
            width: 640,
            height: 480,
            intrinsics: Intrinsics {
                fx: 500.0,
                fy: 520.0,
                cx: 318.0,
                cy: 245.0,
            },
            lens: Lens::Pinhole,
        };
        let [u, v] = model.project(Vec3::new(0.4, 0.3, -2.0)).unwrap();
        assert!((u - (500.0 * 0.2 + 318.0)).abs() < 1e-12);
        assert!((v - (520.0 * -0.15 + 245.0)).abs() < 1e-12);
        assert!(model.project(Vec3::new(0.0, 0.0, 1.0)).is_none());
        let fov = CameraModel::pinhole(128, 96, 1.0);
        assert!((fov.project(Vec3::new(0.0, (0.5f64).tan(), -1.0)).unwrap()[1]).abs() < 1e-12);
        assert!((fov.intrinsics.cx - 64.0).abs() < 1e-12);
    }

    #[test]
    fn brown_conrady_matches_the_opencv_formula() {
        let lens = lenses()[1];
        let model = CameraModel::pinhole(640, 480, 1.0).with_lens(lens);
        let (x, y) = (0.25, -0.1);
        let r2: Real = x * x + y * y;
        let radial = 1.0 - 0.28 * r2 + 0.07 * r2 * r2;
        let xd = x * radial + 2.0 * 0.001 * x * y - 0.0015 * (r2 + 2.0 * x * x);
        let yd = y * radial + 0.001 * (r2 + 2.0 * y * y) - 2.0 * 0.0015 * x * y;
        let k = model.intrinsics;
        let [u, v] = model.project(Vec3::new(x, -y, -1.0)).unwrap();
        assert!((u - (k.fx * xd + k.cx)).abs() < 1e-9);
        assert!((v - (k.fy * yd + k.cy)).abs() < 1e-9);
    }

    #[test]
    fn kannala_brandt_images_beyond_ninety_degrees() {
        let lens = lenses()[2];
        let model = CameraModel {
            width: 800,
            height: 800,
            intrinsics: Intrinsics {
                fx: 230.0,
                fy: 230.0,
                cx: 400.0,
                cy: 400.0,
            },
            lens,
        };
        let theta: Real = 1.8;
        let [u, v] = model
            .project(Vec3::new(theta.sin(), 0.0, -theta.cos()))
            .unwrap();
        let t2 = theta * theta;
        let theta_d =
            theta * (1.0 + 0.05 * t2 - 0.01 * t2 * t2 + 0.002 * t2.powi(3) - 0.0003 * t2.powi(4));
        assert!((u - (230.0 * theta_d + 400.0)).abs() < 1e-9);
        assert!((v - 400.0).abs() < 1e-9);
    }

    #[test]
    fn unproject_inverts_project_for_every_lens() {
        for lens in lenses() {
            let model = CameraModel::pinhole(320, 240, 1.2).with_lens(lens);
            for (x, y) in [(0, 0), (319, 239), (160, 120), (17, 201), (300, 5)] {
                let pixel = [Real::from(x) + 0.5, Real::from(y) + 0.5];
                let (o, d) = model.unproject_ray(pixel);
                assert_eq!(o, Vec3::ZERO);
                assert!((d.length() - 1.0).abs() < 1e-12);
                let back = model.project(d * 3.0).unwrap();
                assert!(
                    (back[0] - pixel[0]).abs() < 1e-6 && (back[1] - pixel[1]).abs() < 1e-6,
                    "{lens:?} pixel {pixel:?} came back as {back:?}"
                );
            }
        }
    }

    #[test]
    fn orthographic_rays_are_parallel_and_scale_by_the_intrinsics() {
        let model = CameraModel {
            width: 200,
            height: 100,
            intrinsics: Intrinsics::orthographic(200, 100, 4.0),
            lens: Lens::Orthographic,
        };
        assert_eq!(model.intrinsics.fx, 25.0);
        let (o, d) = model.unproject_ray([150.0, 25.0]);
        assert_eq!(d, Vec3::NEG_Z);
        assert!((o - Vec3::new(2.0, 1.0, 0.0)).length() < 1e-12);
        for z in [-0.5, -3.0, -40.0] {
            let [u, v] = model.project(o + d * -z).unwrap();
            assert!((u - 150.0).abs() < 1e-12 && (v - 25.0).abs() < 1e-12);
        }
        assert!(model.project(Vec3::new(0.0, 0.0, 0.5)).is_none());
        let (top, _) = model.pixel_ray(0, 0);
        let (bottom, _) = model.pixel_ray(0, 99);
        assert!((top.y - bottom.y - 99.0 / 25.0).abs() < 1e-12);
    }

    #[test]
    fn validation_rejects_degenerate_models() {
        let ok = CameraModel::pinhole(4, 4, 1.0);
        assert!(ok.validate().is_ok());
        let mut bad = ok;
        bad.intrinsics.fx = 0.0;
        assert!(bad.validate().is_err());
        bad = ok;
        bad.width = 0;
        assert!(bad.validate().is_err());
        bad = ok.with_lens(Lens::KannalaBrandt {
            k1: Real::NAN,
            k2: 0.0,
            k3: 0.0,
            k4: 0.0,
        });
        assert!(bad.validate().is_err());
    }
}
