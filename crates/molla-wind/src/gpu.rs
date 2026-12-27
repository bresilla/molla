use crate::field::{Kind, Wind};
use crate::{GustShape, MAX_GUSTS, MAX_WAVES};
use bytemuck::{Pod, Zeroable};
use molla_math::{Real, Vec3};

/// Shader source with the struct `WindField` and the function `wind_at(point)`. The shader
/// that includes it declares `var<uniform> wind: WindField`.
pub const WGSL: &str = include_str!("../shaders/wind.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct GpuGust {
    /// Added wind; one for a front, two for a pulse.
    wind: [f32; 4],
    /// Lengths passed per metre, and at the frame's origin.
    way: [f32; 4],
    /// One over the height, the height, and the wind along the way over the length.
    lift: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct GpuWave {
    /// Turns per metre along the ground, and at the frame's origin.
    flat: [f32; 4],
    /// Cosine part, and turns per metre of height.
    p: [f32; 4],
    /// Sine part, and rate at which the flow of the ground fades (1/m).
    q: [f32; 4],
}

/// A wind at one time, as the uniform `WindField` of [`WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuWind {
    mean: [f32; 4],
    /// Unit vector up, and height of the frame's origin.
    up: [f32; 4],
    /// One over the roughness and over the logarithm at the reference height; zero for a
    /// mean that does not change with height.
    profile: [f32; 4],
    /// Number of waves and of gusts.
    counts: [u32; 4],
    gusts: [GpuGust; MAX_GUSTS],
    waves: [GpuWave; MAX_WAVES],
}

fn pack(v: Vec3, w: Real) -> [f32; 4] {
    [v.x as f32, v.y as f32, v.z as f32, w as f32]
}

impl Wind {
    /// The field at `time` for shader positions measured from `origin`.
    pub fn gpu(&self, time: Real, origin: Vec3) -> GpuWind {
        let mut out = GpuWind::zeroed();
        let field = match &self.0 {
            Kind::Uniform(velocity) => {
                out.mean = pack(*velocity, 0.0);
                return out;
            }
            Kind::Field(field) => field,
        };
        let (spec, waves) = (&field.spec, &field.waves);
        out.mean = pack(spec.mean, 0.0);
        out.up = pack(spec.up, origin.dot(spec.up) - spec.ground);
        if spec.roughness > 0.0 {
            let log = (spec.reference_height / spec.roughness).ln_1p();
            out.profile = [(1.0 / spec.roughness) as f32, (1.0 / log) as f32, 0.0, 0.0];
        }
        out.counts = [waves.len() as u32, spec.gusts.len() as u32, 0, 0];
        for (g, gust) in out.gusts.iter_mut().zip(&spec.gusts) {
            let kind = match gust.shape {
                GustShape::Front => 1.0,
                GustShape::Pulse => 2.0,
            };
            *g = GpuGust {
                wind: pack(gust.wind, kind),
                way: pack(
                    -gust.velocity.normalize() / gust.length,
                    gust.passed(origin, time),
                ),
                lift: [
                    (1.0 / gust.height) as f32,
                    gust.height as f32,
                    gust.rise() as f32,
                    0.0,
                ],
            };
        }
        for (i, w) in out.waves[..waves.len()].iter_mut().enumerate() {
            let [flat, p, q] =
                [&waves.flat, &waves.p, &waves.q].map(|v| Vec3::new(v[0][i], v[1][i], v[2][i]));
            let phase = flat.dot(origin) - waves.rate[i] * time + waves.phase[i];
            *w = GpuWave {
                flat: pack(flat, phase - phase.round()),
                p: pack(p, waves.rise[i]),
                q: pack(q, waves.decay[i]),
            };
        }
        out
    }
}
