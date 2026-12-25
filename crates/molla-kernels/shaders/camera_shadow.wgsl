struct Light {
    position: vec4<f32>,
    direction: vec4<f32>,
    color: vec4<f32>,
    cone: vec4<f32>,
};

struct Parameters {
    count: u32, bit: u32, first: u32, _pad0: u32,
    max_distance: f32, bias: f32, _pad1: f32, _pad2: f32,
    light: Light,
};

@group(0) @binding(0) var<storage, read> hit_t: array<f32>;
@group(0) @binding(1) var<storage, read> hit_shape: array<i32>;
@group(0) @binding(2) var<storage, read> hit_point: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> hit_normal: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> ray_origin: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> shadow_origin: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> shadow_direction: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> shadow_t: array<f32>;
@group(0) @binding(8) var<storage, read> shadow_shape: array<i32>;
@group(0) @binding(9) var<storage, read_write> mask: array<u32>;
@group(0) @binding(10) var<uniform> params: Parameters;

// Unit vector from p toward the light, then how far a shadow ray looks for occluders.
fn toward(p: vec3<f32>) -> vec4<f32> {
    if u32(params.light.position.w) == 0u {
        return vec4<f32>(-params.light.direction.xyz, params.max_distance);
    }
    let d = params.light.position.xyz - p;
    let r = length(d);
    if r <= 1.0e-12 { return vec4<f32>(0.0, 1.0, 0.0, 0.0); }
    return vec4<f32>(d / r, min(r, params.max_distance));
}

fn lit(i: u32) -> bool {
    let t = hit_t[i];
    return hit_shape[i] >= 0 && t > 0.0 && t < params.max_distance
        && dot(hit_normal[i].xyz, toward(hit_point[i].xyz).xyz) > 0.0;
}

fn start(i: u32) -> vec3<f32> {
    return hit_point[i].xyz + hit_normal[i].xyz * (params.bias * max(hit_t[i], 1.0));
}

@compute @workgroup_size(64)
fn shadow_rays(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.count { return; }
    let o = ray_origin[i];
    if lit(i) {
        let q = start(i);
        shadow_origin[i] = vec4<f32>(q, o.w);
        shadow_direction[i] = vec4<f32>(toward(q).xyz, 0.0);
    } else {
        shadow_origin[i] = o;
        shadow_direction[i] = vec4<f32>(0.0, 1.0, 0.0, 0.0);
    }
}

@compute @workgroup_size(64)
fn shadow_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.count { return; }
    var hidden = false;
    if lit(i) {
        let t = shadow_t[i];
        hidden = shadow_shape[i] >= 0 && t >= 0.0 && t < toward(start(i)).w;
    }
    let previous = select(mask[i], 0u, params.first != 0u);
    mask[i] = previous | select(0u, 1u << params.bit, hidden);
}
