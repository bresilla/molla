//! Sensor textures: texel arrays the caller hands in, the texture bound to each shape and the
//! fixed UV maps of analytic primitives. Sampling runs the same f32 arithmetic here and in the
//! camera shader, so CPU references match GPU images.
//!
//! Texel `(x, y)` is entry `y * width + x` of the pixel array. `u` grows along a row and `v`
//! down the rows: texel `(x, y)` covers `u` in `[x, x + 1) / width` and `v` in
//! `[y, y + 1) / height`. A shape's color multiplies the sampled texel.

use crate::camera_post::srgb_to_linear;
use molla_core::{Error, Result};

/// Pixels of one texture, `width * height` entries row by row; alpha is ignored.
#[derive(Clone, Copy, Debug)]
pub enum TexturePixels<'a> {
    /// 8-bit sRGB-encoded color, decoded to linear.
    Srgb8(&'a [[u8; 4]]),
    /// 8-bit linear color, divided by 255.
    Linear8(&'a [[u8; 4]]),
    /// Linear float color.
    LinearF32(&'a [[f32; 4]]),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextureFilter {
    /// The texel that contains the sample point.
    #[default]
    Nearest,
    /// Linear blend of the four texel centres around the sample point.
    Bilinear,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextureWrap {
    /// Coordinates repeat with period one.
    #[default]
    Repeat,
    /// Coordinates clamp to `[0, 1]` and edge texels extend outward.
    Clamp,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureSampler {
    pub filter: TextureFilter,
    pub wrap: TextureWrap,
}

#[cfg(feature = "gpu")]
impl TextureSampler {
    pub(crate) fn bits(&self) -> u32 {
        u32::from(self.filter == TextureFilter::Bilinear)
            | (u32::from(self.wrap == TextureWrap::Clamp) << 1)
    }
}

/// Linear RGB texels and how to sample them.
#[derive(Clone, Debug, PartialEq)]
pub struct Texture {
    width: u32,
    height: u32,
    texels: Vec<[f32; 3]>,
    pub sampler: TextureSampler,
}

impl Texture {
    pub fn new(
        width: u32,
        height: u32,
        pixels: TexturePixels<'_>,
        sampler: TextureSampler,
    ) -> Result<Self> {
        let count = (width as usize)
            .checked_mul(height as usize)
            .filter(|&n| n > 0 && n <= u32::MAX as usize)
            .ok_or_else(|| Error::Build("texture: size must be positive".into()))?;
        let len = match pixels {
            TexturePixels::Srgb8(p) | TexturePixels::Linear8(p) => p.len(),
            TexturePixels::LinearF32(p) => p.len(),
        };
        if len != count {
            return Err(Error::Build(format!(
                "texture: {len} pixels for {width} x {height}"
            )));
        }
        let texels: Vec<[f32; 3]> = match pixels {
            TexturePixels::Srgb8(p) => p
                .iter()
                .map(|c| [0, 1, 2].map(|k| srgb_to_linear(f32::from(c[k]) / 255.0)))
                .collect(),
            TexturePixels::Linear8(p) => p
                .iter()
                .map(|c| [0, 1, 2].map(|k| f32::from(c[k]) / 255.0))
                .collect(),
            TexturePixels::LinearF32(p) => p.iter().map(|c| [c[0], c[1], c[2]]).collect(),
        };
        if texels.iter().flatten().any(|c| !c.is_finite() || *c < 0.0) {
            return Err(Error::Build(
                "texture: texels must be finite and non-negative".into(),
            ));
        }
        Ok(Self {
            width,
            height,
            texels,
            sampler,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// Linear texels row by row.
    pub fn texels(&self) -> &[[f32; 3]] {
        &self.texels
    }

    fn texel(&self, x: i32, y: i32) -> [f32; 3] {
        let (w, h) = (self.width as i32, self.height as i32);
        let (x, y) = match self.sampler.wrap {
            TextureWrap::Repeat => ((x + w) % w, (y + h) % h),
            TextureWrap::Clamp => (x.clamp(0, w - 1), y.clamp(0, h - 1)),
        };
        self.texels[(y * w + x) as usize]
    }

    /// Linear color at `uv` under the texture's sampler.
    pub fn sample(&self, uv: [f32; 2]) -> [f32; 3] {
        let size = [self.width as f32, self.height as f32];
        let st = uv.map(|c| match self.sampler.wrap {
            TextureWrap::Repeat => c - c.floor(),
            TextureWrap::Clamp => c.clamp(0.0, 1.0),
        });
        match self.sampler.filter {
            TextureFilter::Nearest => {
                let x = (st[0] * size[0]).floor().min(size[0] - 1.0);
                let y = (st[1] * size[1]).floor().min(size[1] - 1.0);
                self.texel(x as i32, y as i32)
            }
            TextureFilter::Bilinear => {
                let fx = st[0] * size[0] - 0.5;
                let fy = st[1] * size[1] - 0.5;
                let (x0, y0) = (fx.floor(), fy.floor());
                let (ax, ay) = (fx - x0, fy - y0);
                let (x, y) = (x0 as i32, y0 as i32);
                let mix = |a: [f32; 3], b: [f32; 3], t: f32| {
                    [0, 1, 2].map(|k| a[k] * (1.0 - t) + b[k] * t)
                };
                let top = mix(self.texel(x, y), self.texel(x + 1, y), ax);
                let bottom = mix(self.texel(x, y + 1), self.texel(x + 1, y + 1), ax);
                mix(top, bottom, ay)
            }
        }
    }
}

/// Texture bound to a shape, with `uv * scale + offset` applied before sampling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeTexture {
    pub texture: u32,
    pub scale: [f32; 2],
    pub offset: [f32; 2],
}

impl ShapeTexture {
    pub fn new(texture: u32) -> Self {
        Self {
            texture,
            scale: [1.0, 1.0],
            offset: [0.0, 0.0],
        }
    }

    #[must_use]
    pub fn with_scale(mut self, scale: [f32; 2]) -> Self {
        self.scale = scale;
        self
    }

    #[must_use]
    pub fn with_offset(mut self, offset: [f32; 2]) -> Self {
        self.offset = offset;
        self
    }

    pub fn apply(&self, uv: [f32; 2]) -> [f32; 2] {
        [
            uv[0] * self.scale[0] + self.offset[0],
            uv[1] * self.scale[1] + self.offset[1],
        ]
    }

    pub fn validate(&self) -> Result<()> {
        if self
            .scale
            .iter()
            .chain(&self.offset)
            .any(|c| !c.is_finite())
        {
            return Err(Error::Build(
                "shape texture: scale and offset must be finite".into(),
            ));
        }
        Ok(())
    }
}

/// LiDAR reflectivity of a shape: `value` times the luminance of an optional texture sampled
/// at the hit. Shapes without one reflect the luminance of their camera albedo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LidarReflectivity {
    pub value: f32,
    pub texture: Option<ShapeTexture>,
}

impl LidarReflectivity {
    pub fn new(value: f32) -> Self {
        Self {
            value,
            texture: None,
        }
    }

    #[must_use]
    pub fn with_texture(mut self, texture: ShapeTexture) -> Self {
        self.texture = Some(texture);
        self
    }

    /// Reflectivity at `uv`, with `texture` the texture its binding names.
    pub fn at(&self, texture: Option<&Texture>, uv: [f32; 2]) -> f32 {
        match (self.texture, texture) {
            (Some(binding), Some(texture)) => {
                self.value * luminance(texture.sample(binding.apply(uv)))
            }
            _ => self.value,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.value.is_finite() || self.value < 0.0 {
            return Err(Error::Build(
                "lidar reflectivity must be finite and non-negative".into(),
            ));
        }
        self.texture.as_ref().map_or(Ok(()), ShapeTexture::validate)
    }
}

/// Rec. 709 luminance of a linear color, as LiDAR intensity weighs albedo.
pub fn luminance(c: [f32; 3]) -> f32 {
    c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722
}

const INV_TAU: f32 = 0.5 * std::f32::consts::FRAC_1_PI;
const INV_PI: f32 = std::f32::consts::FRAC_1_PI;

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize(a: [f32; 3]) -> [f32; 3] {
    let r = 1.0 / dot(a, a).sqrt();
    a.map(|c| c * r)
}

fn azimuth(p: [f32; 3]) -> f32 {
    0.5 + p[2].atan2(p[0]) * INV_TAU
}

fn disk(p: [f32; 3], radius: f32, up: f32) -> [f32; 2] {
    [0.5 + 0.5 * p[0] / radius, 0.5 + 0.5 * up * p[2] / radius]
}

/// UV of local point `p` with local normal `n` on a primitive of record `kind` and `data`.
///
/// - Sphere and ellipsoid: longitude `0.5 + atan2(z, x) / 2 pi` and colatitude `acos(y) / pi`
///   of the direction (of `p / radii` for the ellipsoid).
/// - Plane: metres along `t1 = normalize(a - n (a . n))` and `t2 = t1 x n`, with `a` the X
///   axis unless the normal is within 0.9 of it, then Z; a +Y plane maps to `(x, z)`.
/// - Box: each face spans the unit square seen from outside, Y up on the sides, -Z up on the
///   top and +Z up on the bottom.
/// - Capsule: longitude and height from the top of the upper cap to the bottom of the lower.
/// - Cylinder and cone: longitude and height on the side; caps map like box tops and bottoms.
pub fn primitive_uv(kind: u32, data: [f32; 3], p: [f32; 3], n: [f32; 3]) -> [f32; 2] {
    match kind {
        0 | 6 => {
            let d = if kind == 0 {
                normalize(p)
            } else {
                normalize([p[0] / data[0], p[1] / data[1], p[2] / data[2]])
            };
            [azimuth(d), d[1].clamp(-1.0, 1.0).acos() * INV_PI]
        }
        1 => {
            let a = if data[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 0.0, 1.0]
            };
            let along = dot(a, data);
            let t1 = normalize([0, 1, 2].map(|k| a[k] - data[k] * along));
            let t2 = [
                t1[1] * data[2] - t1[2] * data[1],
                t1[2] * data[0] - t1[0] * data[2],
                t1[0] * data[1] - t1[1] * data[0],
            ];
            [dot(p, t1), dot(p, t2)]
        }
        2 => {
            let h = data;
            if n[0] != 0.0 {
                [
                    0.5 - 0.5 * n[0].signum() * p[2] / h[2],
                    0.5 - 0.5 * p[1] / h[1],
                ]
            } else if n[2] != 0.0 {
                [
                    0.5 + 0.5 * n[2].signum() * p[0] / h[0],
                    0.5 - 0.5 * p[1] / h[1],
                ]
            } else {
                [
                    0.5 + 0.5 * p[0] / h[0],
                    0.5 + 0.5 * n[1].signum() * p[2] / h[2],
                ]
            }
        }
        3 => [azimuth(p), 0.5 - 0.5 * p[1] / (data[0] + data[1])],
        4 | 5 => {
            if n[1].abs() > 0.5 && (kind == 4 || n[1] < 0.0) {
                disk(p, data[1], n[1].signum())
            } else {
                [azimuth(p), 0.5 - 0.5 * p[1] / data[0]]
            }
        }
        _ => [0.0, 0.0],
    }
}

/// UV at point `p` of triangle `[a, b, c]` with corner UVs `uv`, from barycentric weights.
pub fn triangle_uv(corners: [[f32; 3]; 3], uv: [[f32; 2]; 3], p: [f32; 3]) -> [f32; 2] {
    let [a, b, c] = corners;
    let sub = |x: [f32; 3], y: [f32; 3]| [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
    let (v0, v1, v2) = (sub(b, a), sub(c, a), sub(p, a));
    let (d00, d01, d11) = (dot(v0, v0), dot(v0, v1), dot(v1, v1));
    let (d20, d21) = (dot(v2, v0), dot(v2, v1));
    let den = d00 * d11 - d01 * d01;
    if den == 0.0 {
        return uv[0];
    }
    let w1 = (d11 * d20 - d01 * d21) / den;
    let w2 = (d00 * d21 - d01 * d20) / den;
    let w0 = 1.0 - w1 - w2;
    [0, 1].map(|k| uv[0][k] * w0 + uv[1][k] * w1 + uv[2][k] * w2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checker(sampler: TextureSampler) -> Texture {
        let pixels = [
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ];
        Texture::new(2, 2, TexturePixels::LinearF32(&pixels), sampler).unwrap()
    }

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6)
    }

    #[test]
    fn nearest_texels_cover_their_cell_and_repeat_or_clamp_outside() {
        let mut t = checker(TextureSampler::default());
        assert_eq!(t.sample([0.25, 0.25]), [0.0, 0.0, 0.0]);
        assert_eq!(t.sample([0.75, 0.25]), [1.0, 0.0, 0.0]);
        assert_eq!(t.sample([0.25, 0.75]), [0.0, 1.0, 0.0]);
        assert_eq!(t.sample([1.0, 1.0]), [0.0, 0.0, 0.0]);
        assert_eq!(t.sample([-0.25, 2.25]), [1.0, 0.0, 0.0]);
        t.sampler.wrap = TextureWrap::Clamp;
        assert_eq!(t.sample([1.0, 1.0]), [1.0, 1.0, 1.0]);
        assert_eq!(t.sample([-3.0, 0.75]), [0.0, 1.0, 0.0]);
    }

    #[test]
    fn bilinear_blends_texel_centres_with_the_wrap_mode_at_edges() {
        let mut t = checker(TextureSampler {
            filter: TextureFilter::Bilinear,
            wrap: TextureWrap::Clamp,
        });
        assert!(close(t.sample([0.25, 0.25]), [0.0, 0.0, 0.0]));
        assert!(close(t.sample([0.5, 0.5]), [0.5, 0.5, 0.25]));
        assert!(close(t.sample([0.5, 0.25]), [0.5, 0.0, 0.0]));
        assert!(close(t.sample([0.0, 0.25]), [0.0, 0.0, 0.0]));
        t.sampler.wrap = TextureWrap::Repeat;
        assert!(close(t.sample([0.0, 0.25]), [0.5, 0.0, 0.0]));
        assert!(close(t.sample([0.0, 0.0]), [0.5, 0.5, 0.25]));
    }

    #[test]
    fn eight_bit_pixels_decode_to_linear_and_bad_sizes_fail() {
        let srgb = [[255, 188, 0, 0]];
        let t = Texture::new(1, 1, TexturePixels::Srgb8(&srgb), TextureSampler::default());
        let c = t.unwrap().sample([0.5, 0.5]);
        assert!((c[0] - 1.0).abs() < 1e-6 && c[2] == 0.0);
        assert!((c[1] - 0.502_886).abs() < 1e-4, "{}", c[1]);
        let linear = [[51, 0, 0, 0]];
        let t = Texture::new(
            1,
            1,
            TexturePixels::Linear8(&linear),
            TextureSampler::default(),
        );
        assert!((t.unwrap().sample([0.0, 0.0])[0] - 0.2).abs() < 1e-6);
        assert!(
            Texture::new(2, 1, TexturePixels::Srgb8(&srgb), TextureSampler::default()).is_err()
        );
        assert!(Texture::new(0, 0, TexturePixels::Srgb8(&[]), TextureSampler::default()).is_err());
        let bad = [[f32::NAN, 0.0, 0.0, 1.0]];
        assert!(
            Texture::new(
                1,
                1,
                TexturePixels::LinearF32(&bad),
                TextureSampler::default()
            )
            .is_err()
        );
    }

    #[test]
    fn primitive_maps_place_known_points_at_known_uvs() {
        let x = [1.0, 0.0, 0.0];
        let close2 =
            |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6;
        assert!(close2(
            primitive_uv(0, [2.0; 3], [2.0, 0.0, 0.0], x),
            [0.5, 0.5]
        ));
        assert!(close2(
            primitive_uv(0, [2.0; 3], [0.0, 2.0, 0.0], [0.0, 1.0, 0.0]),
            [0.5, 0.0]
        ));
        assert!(close2(
            primitive_uv(0, [1.0; 3], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),
            [0.75, 0.5]
        ));
        assert!(close2(
            primitive_uv(6, [2.0, 1.0, 1.0], [2.0, 0.0, 0.0], x),
            [0.5, 0.5]
        ));
        assert!(close2(
            primitive_uv(1, [0.0, 1.0, 0.0], [3.0, 0.0, -2.0], [0.0, 1.0, 0.0]),
            [3.0, -2.0]
        ));
        assert!(close2(
            primitive_uv(1, [1.0, 0.0, 0.0], [0.0, 4.0, 5.0], x),
            [5.0, 4.0]
        ));
        let h = [1.0, 2.0, 4.0];
        assert!(close2(primitive_uv(2, h, [1.0, 2.0, 4.0], x), [0.0, 0.0]));
        assert!(close2(
            primitive_uv(2, h, [-1.0, -2.0, 4.0], [-1.0, 0.0, 0.0]),
            [1.0, 1.0]
        ));
        assert!(close2(
            primitive_uv(2, h, [1.0, 2.0, 4.0], [0.0, 0.0, 1.0]),
            [1.0, 0.0]
        ));
        assert!(close2(
            primitive_uv(2, h, [1.0, 2.0, -4.0], [0.0, 1.0, 0.0]),
            [1.0, 0.0]
        ));
        assert!(close2(
            primitive_uv(2, h, [1.0, -2.0, -4.0], [0.0, -1.0, 0.0]),
            [1.0, 1.0]
        ));
        assert!(close2(
            primitive_uv(3, [1.0, 0.5, 0.0], [0.5, 1.5, 0.0], x),
            [0.5, 0.0]
        ));
        assert!(close2(
            primitive_uv(4, [1.0, 0.5, 0.0], [0.5, 0.0, 0.0], x),
            [0.5, 0.5]
        ));
        assert!(close2(
            primitive_uv(4, [1.0, 0.5, 0.0], [0.5, 1.0, -0.5], [0.0, 1.0, 0.0]),
            [1.0, 0.0]
        ));
        assert!(close2(
            primitive_uv(5, [1.0, 0.5, 0.0], [0.0, -1.0, 0.5], [0.0, -1.0, 0.0]),
            [0.5, 0.0]
        ));
    }

    #[test]
    fn triangle_uvs_interpolate_an_affine_field_exactly() {
        let corners = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 4.0]];
        let field = |p: [f32; 3]| [0.25 * p[0] + 0.1, 0.5 - 0.125 * p[2]];
        let uv = corners.map(field);
        for p in [[0.5, 0.0, 1.0], [1.0, 0.0, 1.5], [0.1, 0.0, 3.0]] {
            let got = triangle_uv(corners, uv, p);
            let want = field(p);
            assert!((got[0] - want[0]).abs() < 1e-6 && (got[1] - want[1]).abs() < 1e-6);
        }
        let flat = [[0.0; 3]; 3];
        assert_eq!(
            triangle_uv(flat, [[0.3, 0.4], [1.0; 2], [1.0; 2]], [0.0; 3]),
            [0.3, 0.4]
        );
    }
}
