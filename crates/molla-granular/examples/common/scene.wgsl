// Offscreen scene for the granular examples: sphere-impostor grains, collider
// meshes and a ground plane, lit by a sun with a shadow map and a sky term.

struct View {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    // xyz eye, w = 1 for perspective, 0 for orthographic
    eye: vec4<f32>,
    // xyz view direction, w = grain radius
    forward: vec4<f32>,
    // xyz towards the sun, w = shadow map size in texels
    sun: vec4<f32>,
    // x ground height, y grid spacing, z ground half extent
    ground: vec4<f32>,
}

struct MeshInstance {
    model: mat4x4<f32>,
    normal: mat4x4<f32>,
    color: vec4<f32>,
}

@group(0) @binding(0) var<uniform> V: View;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_cmp: sampler_comparison;

@group(1) @binding(0) var<storage, read> grain_pos: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> grain_id: array<u32>;
@group(1) @binding(2) var<storage, read> palette: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read> instances: array<MeshInstance>;

const CORNERS = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
);

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(c, vec3<f32>(2.2));
}

fn hash(x: u32) -> u32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h >> 22u) ^ h;
}

fn unit(h: u32) -> f32 {
    return f32(h & 0xffffu) / 65535.0;
}

fn tonemap(c: vec3<f32>) -> vec3<f32> {
    return clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn shadow(p: vec3<f32>, n: vec3<f32>) -> f32 {
    let lp = V.light_view_proj * vec4<f32>(p + n * 0.002, 1.0);
    let ndc = lp.xyz / lp.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0 { return 1.0; }
    let texel = 1.0 / V.sun.w;
    var sum = 0.0;
    for (var i = -1; i <= 1; i++) {
        for (var j = -1; j <= 1; j++) {
            sum += textureSampleCompareLevel(shadow_map, shadow_cmp, uv + vec2<f32>(f32(i), f32(j)) * texel, ndc.z - 0.0008);
        }
    }
    return sum / 9.0;
}

fn shade(p: vec3<f32>, n: vec3<f32>, albedo: vec3<f32>, gloss: f32) -> vec3<f32> {
    let l = normalize(V.sun.xyz);
    let ndl = max(dot(n, l), 0.0);
    let lit = shadow(p, n);
    let sky = mix(vec3<f32>(0.30, 0.25, 0.20), vec3<f32>(0.52, 0.62, 0.78), 0.5 + 0.5 * n.y);
    let view = normalize(V.eye.xyz - p);
    let half_dir = normalize(l + view);
    let spec = pow(max(dot(n, half_dir), 0.0), 48.0) * gloss * lit;
    let c = albedo * (vec3<f32>(1.0, 0.94, 0.84) * 2.4 * ndl * lit + sky * 0.6) + vec3<f32>(spec);
    return tonemap(c);
}

// ---- grains ----------------------------------------------------------------

struct GrainOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) center: vec3<f32>,
    @location(2) @interpolate(flat) color: vec3<f32>,
}

fn grain_color(tag: u32, id: u32) -> vec3<f32> {
    let base = to_linear(palette[tag % arrayLength(&palette)].rgb);
    let h = hash(id);
    let shade_jitter = 0.8 + 0.35 * unit(h);
    let warm = mix(vec3<f32>(1.0), vec3<f32>(1.06, 0.97, 0.88), unit(h >> 16u));
    var c = base * shade_jitter * warm;
    if unit(hash(h)) < 0.05 { c = c * 0.45; }
    return c;
}

@vertex
fn grain_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> GrainOut {
    let p = grain_pos[ii];
    let c = p.xyz;
    let r = V.forward.w;
    var n = -V.forward.xyz;
    if V.eye.w > 0.5 { n = normalize(V.eye.xyz - c); }
    let helper = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.99);
    let right = normalize(cross(helper, n));
    let up = cross(n, right);
    let k = CORNERS[vi];
    let world = c + (right * k.x + up * k.y) * r * 1.2 + n * r;
    var out: GrainOut;
    out.clip = V.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    out.center = c;
    out.color = grain_color(u32(p.w), grain_id[ii]);
    return out;
}

fn hit_sphere(world: vec3<f32>, center: vec3<f32>, r: f32) -> vec4<f32> {
    var o = V.eye.xyz;
    var d = normalize(world - o);
    if V.eye.w < 0.5 {
        d = normalize(V.forward.xyz);
        o = world - d * 4.0 * r;
    }
    let oc = o - center;
    let b = dot(oc, d);
    let h = b * b - (dot(oc, oc) - r * r);
    if h < 0.0 { return vec4<f32>(0.0, 0.0, 0.0, -1.0); }
    return vec4<f32>(o + (-b - sqrt(h)) * d, 1.0);
}

struct GrainFrag {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn grain_fs(in: GrainOut) -> GrainFrag {
    let hit = hit_sphere(in.world, in.center, V.forward.w);
    if hit.w < 0.0 { discard; }
    let n = normalize(hit.xyz - in.center);
    let clip = V.view_proj * vec4<f32>(hit.xyz, 1.0);
    var out: GrainFrag;
    out.color = vec4<f32>(shade(hit.xyz, n, in.color, 0.05), 1.0);
    out.depth = clip.z / clip.w;
    return out;
}

@fragment
fn grain_shadow_fs(in: GrainOut) -> @builtin(frag_depth) f32 {
    let hit = hit_sphere(in.world, in.center, V.forward.w);
    if hit.w < 0.0 { discard; }
    let clip = V.view_proj * vec4<f32>(hit.xyz, 1.0);
    return clip.z / clip.w;
}

// ---- meshes ----------------------------------------------------------------

struct MeshIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
}

struct MeshOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) color: vec4<f32>,
}

@vertex
fn mesh_vs(v: MeshIn, @builtin(instance_index) ii: u32) -> MeshOut {
    let inst = instances[ii];
    let world = (inst.model * vec4<f32>(v.position, 1.0)).xyz;
    var out: MeshOut;
    out.clip = V.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    out.normal = normalize((inst.normal * vec4<f32>(v.normal, 0.0)).xyz);
    out.color = inst.color;
    return out;
}

@fragment
fn mesh_fs(in: MeshOut) -> @location(0) vec4<f32> {
    let n = normalize(in.normal);
    return vec4<f32>(shade(in.world, n, to_linear(in.color.rgb), in.color.a), 1.0);
}

// ---- ground ----------------------------------------------------------------

struct GroundOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
}

@vertex
fn ground_vs(@builtin(vertex_index) vi: u32) -> GroundOut {
    let k = CORNERS[vi];
    let world = vec3<f32>(k.x * V.ground.z, V.ground.x, k.y * V.ground.z);
    var out: GroundOut;
    out.clip = V.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    return out;
}

@fragment
fn ground_fs(in: GroundOut) -> @location(0) vec4<f32> {
    let g = V.ground.y;
    let cell = abs(fract(in.world.xz / g + 0.5) - 0.5) * g;
    let w = max(fwidth(in.world.xz), vec2<f32>(1e-5));
    let line = 1.0 - min(min(cell.x / w.x, cell.y / w.y) * 0.7, 1.0);
    let albedo = to_linear(vec3<f32>(0.42, 0.43, 0.45)) * (1.0 - 0.3 * line);
    let fade = clamp(length(in.world.xz) / V.ground.z, 0.0, 1.0);
    let c = shade(in.world, vec3<f32>(0.0, 1.0, 0.0), albedo, 0.0);
    return vec4<f32>(mix(c, vec3<f32>(0.62, 0.66, 0.70), fade * fade), 1.0);
}
