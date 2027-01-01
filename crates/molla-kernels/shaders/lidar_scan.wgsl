struct Scan {
    counts: vec4<u32>,
    grid: vec4<u32>,
    origin: vec4<f32>,
    forward: vec4<f32>,
    up: vec4<f32>,
    right: vec4<f32>,
    angles: vec4<f32>,
    extent: vec4<f32>,
    linear: vec4<f32>,
    angular: vec4<f32>,
    beams: vec4<u32>,
    world: vec4<u32>,
    dropout: vec4<f32>,
}
@group(0) @binding(0) var<storage, read> scans: array<Scan>;
@group(0) @binding(1) var<uniform> sizes: vec4<u32>;
@group(0) @binding(2) var<storage, read> beams: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> shape_color: array<vec4<f32>>;
@group(1) @binding(0) var<storage, read_write> origins: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> directions: array<vec4<f32>>;
@group(2) @binding(0) var<storage, read_write> distance: array<f32>;
@group(2) @binding(1) var<storage, read_write> shape: array<i32>;
@group(2) @binding(2) var<storage, read_write> point: array<vec4<f32>>;
@group(2) @binding(3) var<storage, read_write> normal: array<vec4<f32>>;
@group(2) @binding(4) var<storage, read_write> intensity: array<f32>;
@group(3) @binding(0) var<storage, read_write> first: array<i32>;
@group(3) @binding(1) var<storage, read_write> last: array<i32>;
@group(3) @binding(2) var<storage, read_write> hit_count: array<u32>;
@group(3) @binding(3) var<storage, read_write> pulse_time: array<f32>;
@group(3) @binding(4) var<storage, read_write> strongest: array<i32>;
@group(3) @binding(5) var<storage, read_write> flags: array<u32>;

const MISS: u32 = 1u;
const NEAR: u32 = 2u;
const WEAK: u32 = 4u;
const DROPPED: u32 = 8u;
const INVALID: u32 = 16u;

fn descriptor(index: u32, pulse: bool) -> u32 {
    var low = 0u;
    var high = sizes.x;
    while (low + 1u < high) {
        let middle = (low + high) / 2u;
        let offset = select(scans[middle].counts.x, scans[middle].counts.y, pulse);
        if (index < offset) { high = middle; } else { low = middle; }
    }
    return low;
}

fn sample_axis(a: f32, b: f32, n: u32, i: u32) -> f32 {
    if (n <= 1u) { return a; }
    return a + (b - a) * (f32(i) / f32(n - 1u));
}

fn halton(index: u32, base: u32) -> f32 {
    var i = index;
    var weight = 1.0;
    var value = 0.0;
    while (i != 0u) {
        weight /= f32(base);
        value += weight * f32(i % base);
        i /= base;
    }
    return value;
}

fn cone(axis: vec3<f32>, angle: f32, k: u32, i: u32) -> vec3<f32> {
    if (i == 0u || k == 1u || angle <= 0.0) { return axis; }
    let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(axis.y) < 0.9);
    let e1 = normalize(cross(axis, helper));
    let e2 = normalize(cross(axis, e1));
    let alpha = angle * sqrt(f32(i) / f32(k - 1u));
    // Reduced golden-angle azimuth with split f32 constants.
    let turns = floor(f32(i) * 0.3819660112501051);
    let cycle = turns * 6.2831854820251465;
    let beta = fma(f32(i), 2.399963140487671, -cycle)
        - fma(turns, 6.2831854820251465, -cycle)
        + f32(i) * 8.9240982e-8 + turns * 1.7484556e-7;
    return normalize(cos(alpha) * axis + sin(alpha) * (cos(beta) * e1 + sin(beta) * e2));
}

// Firing time of a pulse: columns sweep, rows raster, or all at the start.
fn firing_time(s: Scan, pulse: u32) -> f32 {
    let duration = s.linear.w;
    if (duration <= 0.0) { return 0.0; }
    if (s.grid.w == 0u) { return duration * f32(pulse % s.grid.x) / f32(s.grid.x); }
    if (s.grid.w == 1u) { return duration * f32(pulse) / f32(s.counts.z); }
    return 0.0;
}

// Rotation of `v` by the scan's angular velocity over `t` (Rodrigues).
fn turn(s: Scan, v: vec3<f32>, t: f32) -> vec3<f32> {
    let rate = length(s.angular.xyz);
    let angle = rate * t;
    if (angle == 0.0) { return v; }
    let k = s.angular.xyz / rate;
    let c = cos(angle);
    return v * c + cross(k, v) * sin(angle) + k * dot(k, v) * (1.0 - c);
}

@compute @workgroup_size(64)
fn generate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sizes.y) { return; }
    let s = scans[descriptor(i, false)];
    let local = i - s.counts.x;
    let pulse = local / s.counts.w;
    let subray = local % s.counts.w;
    let t = firing_time(s, pulse);
    var origin = s.origin.xyz + s.linear.xyz * t;
    var central: vec3<f32>;
    if (s.grid.z == 0u) {
        let row = pulse / s.grid.x;
        let column = pulse % s.grid.x;
        let encoder = sample_axis(s.angles.z, s.angles.w, s.grid.x, column);
        var theta = sample_axis(s.angles.x, s.angles.y, s.grid.y, row);
        var phi = encoder;
        if (s.beams.y != 0u) {
            let beam = beams[s.beams.x + row];
            theta = beam.x;
            phi += beam.y;
        }
        let f = turn(s, s.forward.xyz, t);
        let u = turn(s, s.up.xyz, t);
        let r = turn(s, s.right.xyz, t);
        central = normalize(f * sin(theta) * cos(phi) + u * cos(theta) + r * sin(theta) * sin(phi));
        let radius = bitcast<f32>(s.beams.z);
        let height = bitcast<f32>(s.beams.w);
        origin += radius * (f * cos(encoder) + r * sin(encoder)) + height * u;
    } else {
        origin += vec3<f32>(s.extent.x * halton(pulse + 1u, 2u), 0.0, s.extent.y * halton(pulse + 1u, 3u));
        let radius = s.up.w * sqrt(halton(pulse + 1u, 5u));
        let angle = 6.283185307179586 * halton(pulse + 1u, 7u);
        central = turn(s, normalize(vec3<f32>(sin(radius) * cos(angle), -cos(radius), sin(radius) * sin(angle))), t);
    }
    origins[i] = vec4<f32>(origin, f32(s.world.x));
    directions[i] = vec4<f32>(cone(central, s.forward.w, s.counts.w, subray), f32(s.world.y));
    if (subray == 0u) { pulse_time[s.counts.y + pulse] = t; }
}

// PCG-RXS-M-XS hash and a Box-Muller standard normal, matching `RangeNoise::sample`.
fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
fn gaussian(seed: u32, ray: u32) -> f32 {
    let a = pcg(seed ^ pcg(ray));
    let b = pcg(a);
    let u1 = (f32(a >> 8u) + 0.5) / 16777216.0;
    let u2 = f32(b >> 8u) / 16777216.0;
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

const APPEARANCE: u32 = 0x80000000u;

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Reflectivity of the hit of ray i: the scene's LiDAR entry with its texture, else the
// luminance of the albedo with the camera texture; plain shape colors carry no textures.
fn reflectivity(i: u32) -> f32 {
    let id = u32(shape[i]);
    let count = sizes.w & ~APPEARANCE;
    if (id >= count) { return 1.0; }
    let entry = shape_color[id];
    if ((sizes.w & APPEARANCE) == 0u) { return luminance(entry.xyz); }
    let uv = vec2<f32>(point[i].w, normal[i].w);
    let lidar = bitcast<vec4<u32>>(shape_color[3u * count + id]);
    let value = bitcast<f32>(lidar.x);
    if (value >= 0.0) {
        if (lidar.y == 0u) { return value; }
        return value * luminance(sample_texture(lidar.y, uv));
    }
    var albedo = entry.xyz;
    let record = bitcast<u32>(entry.w);
    if (record != 0u) { albedo *= sample_texture(record, uv); }
    return luminance(albedo);
}

// Return strength: reflectivity times incidence cosine, attenuated along the path.
fn strength(s: Scan, i: u32, t: f32) -> f32 {
    let albedo = reflectivity(i);
    let incidence = abs(dot(normal[i].xyz, directions[i].xyz));
    return albedo * incidence * exp(-s.right.w * t);
}

// Uniform draw in [0, 1) of `ray`, matching `LidarDropout::sample`.
fn uniform01(seed: u32, ray: u32) -> f32 {
    return f32(pcg(pcg(seed) ^ pcg(ray ^ 0x68e31da4u)) >> 8u) / 16777216.0;
}

// A sub-ray without a return reads as a miss.
fn clear(i: u32) {
    distance[i] = -1.0;
    shape[i] = -1;
    point[i] = vec4<f32>(0.0);
    normal[i] = vec4<f32>(0.0, 1.0, 0.0, 0.0);
    intensity[i] = 0.0;
}

// Reason a hit of sub-ray i at range t is lost: detection limit, then random dropout.
fn lost(s: Scan, i: u32, t: f32, power: f32) -> u32 {
    if (power < s.dropout.x * t * t) { return WEAK; }
    let chance = mix(s.dropout.y, s.dropout.z, clamp(t / s.origin.w, 0.0, 1.0));
    if (chance > 0.0 && uniform01(bitcast<u32>(s.dropout.w), i - s.counts.x) < chance) {
        return DROPPED;
    }
    return 0u;
}

@compute @workgroup_size(64)
fn reduce(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pulse = gid.x;
    if (pulse >= sizes.z) { return; }
    let s = scans[descriptor(pulse, true)];
    let begin = s.counts.x + (pulse - s.counts.y) * s.counts.w;
    var nearest = -1;
    var farthest = -1;
    var brightest = -1;
    var minimum = s.origin.w;
    var maximum = 0.0;
    var peak = -1.0;
    var count = 0u;
    var reasons = 0u;
    var invalid = false;
    for (var k = 0u; k < s.counts.w; k += 1u) {
        let i = begin + k;
        let t = distance[i];
        if (shape[i] == -2) {
            invalid = true;
            intensity[i] = 0.0;
            continue;
        }
        if (shape[i] < 0 || t >= s.origin.w) {
            reasons |= MISS;
            clear(i);
            continue;
        }
        if (t <= s.extent.w) {
            reasons |= NEAR;
            clear(i);
            continue;
        }
        let power = strength(s, i, t);
        let reason = lost(s, i, t, power);
        if (reason != 0u) {
            reasons |= reason;
            clear(i);
            continue;
        }
        count += 1u;
        intensity[i] = power;
        if (t < minimum) { minimum = t; nearest = i32(i); }
        if (t >= maximum) { maximum = t; farthest = i32(i); }
        if (power > peak) { peak = power; brightest = i32(i); }
        if (s.angular.w > 0.0) {
            let noisy = t + s.angular.w * gaussian(bitcast<u32>(s.extent.z), i - s.counts.x);
            distance[i] = noisy;
            point[i] = vec4<f32>(origins[i].xyz + directions[i].xyz * noisy, 0.0);
        }
    }
    first[pulse] = select(nearest, -2, invalid);
    last[pulse] = select(farthest, -2, invalid);
    strongest[pulse] = select(brightest, -2, invalid);
    hit_count[pulse] = select(count, 0u, invalid);
    flags[pulse] = select(reasons, INVALID, invalid);
}
