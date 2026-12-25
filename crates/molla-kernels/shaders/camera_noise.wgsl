// Sensor noise on the final camera images, in place: shot and read noise on the colour
// channels, sigma^2 = max(v, 0) / photons + read^2, and depth noise a + b d^2 on hits.
// Each pixel and lane draws one Gaussian from a counter hash of (seed, frame, pixel, lane);
// lanes 0-2 are red, green and blue of both colour images, lane 3 is depth.

struct Parameters {
    width: u32, height: u32, camera_count: u32, channels: u32,
    seed: u32, frame: u32, _pad0: u32, _pad1: u32,
    photons: f32, read: f32, depth_a: f32, depth_b: f32,
};

@group(0) @binding(0) var<storage, read_write> color: array<u32>;
@group(0) @binding(1) var<storage, read_write> hdr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> depth: array<f32>;
@group(0) @binding(3) var<uniform> params: Parameters;

const CH_COLOR: u32 = 1u;
const CH_DEPTH: u32 = 2u;
const CH_HDR: u32 = 32u;

fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn gaussian(stream: u32, pixel: u32, lane: u32) -> f32 {
    let a = pcg(stream ^ pcg(pixel * 4u + lane));
    let b = pcg(a);
    let u1 = (f32(a >> 8u) + 0.5) / 16777216.0;
    let u2 = f32(b >> 8u) / 16777216.0;
    return sqrt(-2.0 * log(u1)) * cos(3.1415927 * (2.0 * u2 - 1.0));
}

fn sigma(v: vec3<f32>) -> vec3<f32> {
    var shot = vec3<f32>(0.0);
    if params.photons > 0.0 { shot = max(v, vec3<f32>(0.0)) / params.photons; }
    return sqrt(shot + vec3<f32>(params.read * params.read));
}

@compute @workgroup_size(8, 8, 1)
fn noise(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height || gid.z >= params.camera_count { return; }
    let i = (gid.z * params.height + gid.y) * params.width + gid.x;
    let stream = pcg(params.seed ^ pcg(params.frame));
    let n = vec3<f32>(gaussian(stream, i, 0u), gaussian(stream, i, 1u), gaussian(stream, i, 2u));
    if (params.channels & CH_COLOR) != 0u {
        let p = color[i];
        let c = vec3<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u)) / 255.0;
        let v = clamp(c + sigma(c) * n, vec3<f32>(0.0), vec3<f32>(1.0));
        let q = vec3<u32>(v * 255.0 + 0.5);
        color[i] = (p & 0xff000000u) | q.x | (q.y << 8u) | (q.z << 16u);
    }
    if (params.channels & CH_HDR) != 0u {
        let h = hdr[i];
        hdr[i] = vec4<f32>(max(h.xyz + sigma(h.xyz) * n, vec3<f32>(0.0)), h.w);
    }
    if (params.channels & CH_DEPTH) != 0u {
        let d = depth[i];
        if d > 0.0 {
            let s = params.depth_a + params.depth_b * d * d;
            depth[i] = max(d + s * gaussian(stream, i, 3u), 1.0e-6);
        }
    }
}
