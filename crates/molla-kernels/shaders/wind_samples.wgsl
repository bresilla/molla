// Air velocity of a wind field at every particle of a buffer.
struct Samples { count: u32, stride: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> wind: WindField;
@group(0) @binding(1) var<uniform> samples: Samples;
@group(0) @binding(2) var<storage, read> particles: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> air: array<vec4<f32>>;

@compute @workgroup_size(64)
fn sample_wind(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < samples.count {
        air[id.x] = vec4<f32>(wind_at(particles[id.x * samples.stride].xyz), 0.0);
    }
}
