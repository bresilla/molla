struct Light {
    position: vec4<f32>,
    direction: vec4<f32>,
    color: vec4<f32>,
    cone: vec4<f32>,
};

struct Transform {
    position: vec4<f32>,
    rotation: vec4<f32>,
};

struct Parameters {
    width: u32, height: u32, camera_count: u32, shape_count: u32,
    max_distance: f32, channels: u32, light_count: u32, flags: u32,
    hdr_weight: f32, _pad0: u32, _pad1: u32, _pad2: u32,
    ambient: vec4<f32>,
    lights: array<Light, 8>,
};

@group(0) @binding(0) var<storage, read> distance: array<f32>;
@group(0) @binding(1) var<storage, read> shape: array<i32>;
@group(0) @binding(2) var<storage, read> normal: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> point: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> shape_color: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> shadow_mask: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_depth: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_color: array<u32>;
@group(0) @binding(8) var<storage, read_write> out_normal: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> out_albedo: array<u32>;
@group(0) @binding(10) var<storage, read_write> out_shape: array<u32>;
@group(0) @binding(11) var<storage, read_write> out_hdr: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read> camera_pose: array<Transform>;
@group(0) @binding(13) var<uniform> params: Parameters;

const CH_HDR: u32 = 32u;
const FLAG_ACCUMULATE: u32 = 1u;
const FLAG_SHADOWS: u32 = 2u;
const FLAG_PLANAR: u32 = 4u;

fn pack_rgba8(c: vec3<f32>) -> u32 {
    let r = u32(clamp(c.r, 0.0, 1.0) * 255.0 + 0.5);
    let g = u32(clamp(c.g, 0.0, 1.0) * 255.0 + 0.5);
    let b = u32(clamp(c.b, 0.0, 1.0) * 255.0 + 0.5);
    return (255u << 24u) | (b << 16u) | (g << 8u) | r;
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// Texel (x, y) of the texture at `first`, wrapped or clamped like texture::Texture::texel.
fn texel(first: u32, size: vec2<i32>, clamped: bool, x: i32, y: i32) -> vec3<f32> {
    var at = vec2<i32>((x + size.x) % size.x, (y + size.y) % size.y);
    if clamped { at = clamp(vec2<i32>(x, y), vec2<i32>(0), size - 1); }
    return shape_color[first + u32(at.y * size.x + at.x)].xyz;
}

// Texture sample of shape record `record` at hit UV `uv`; see texture::Texture::sample.
fn sample_texture(record: u32, uv: vec2<f32>) -> vec3<f32> {
    let transform = shape_color[record];
    let info = bitcast<vec4<u32>>(shape_color[record + 1u]);
    let st_raw = uv * transform.xy + transform.zw;
    let size = vec2<i32>(i32(info.y), i32(info.z));
    let sizef = vec2<f32>(size);
    let clamped = (info.w & 2u) != 0u;
    var st = st_raw - floor(st_raw);
    if clamped { st = clamp(st_raw, vec2<f32>(0.0), vec2<f32>(1.0)); }
    if (info.w & 1u) == 0u {
        let cell = min(floor(st * sizef), sizef - 1.0);
        return texel(info.x, size, clamped, i32(cell.x), i32(cell.y));
    }
    let f = st * sizef - 0.5;
    let f0 = floor(f);
    let a = f - f0;
    let x = i32(f0.x);
    let y = i32(f0.y);
    let top = texel(info.x, size, clamped, x, y) * (1.0 - a.x) + texel(info.x, size, clamped, x + 1, y) * a.x;
    let bottom = texel(info.x, size, clamped, x, y + 1) * (1.0 - a.x) + texel(info.x, size, clamped, x + 1, y + 1) * a.x;
    return top * (1.0 - a.y) + bottom * a.y;
}

// Unoccluded irradiance of one light at p with unit normal n.
fn irradiance(light: Light, p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let kind = u32(light.position.w);
    var l = -light.direction.xyz;
    var falloff = 1.0;
    if kind != 0u {
        let d = light.position.xyz - p;
        let r2 = dot(d, d);
        l = select(vec3<f32>(0.0, 1.0, 0.0), d * inverseSqrt(r2), r2 > 1.0e-24);
        falloff = 1.0 / max(r2, 1.0e-12);
        if kind == 2u {
            let s = clamp((dot(-l, light.direction.xyz) - light.cone.x) * light.cone.y, 0.0, 1.0);
            falloff *= s * s;
        }
    }
    return light.color.xyz * (max(0.0, dot(n, l)) * falloff);
}

@compute @workgroup_size(8, 8, 1)
fn shade(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height || gid.z >= params.camera_count { return; }
    let i = (gid.z * params.height + gid.y) * params.width + gid.x;
    let id = shape[i];
    let t = distance[i];
    let mask = params.channels;
    let accumulate = (params.flags & FLAG_ACCUMULATE) != 0u;
    if id < 0 || u32(id) >= params.shape_count || !(t > 0.0 && t < params.max_distance) {
        if (mask & 1u) != 0u { out_color[i] = 0u; }
        if (mask & 2u) != 0u { out_depth[i] = select(-1.0, -2.0, id == -2); }
        if (mask & 4u) != 0u { out_normal[i] = vec4<f32>(0.0); }
        if (mask & 8u) != 0u { out_albedo[i] = 0u; }
        if (mask & 16u) != 0u { out_shape[i] = select(0xffffffffu, 0xfffffffeu, id == -2); }
        if (mask & CH_HDR) != 0u && !accumulate { out_hdr[i] = vec4<f32>(0.0); }
        return;
    }
    let n = normal[i].xyz;
    let p = point[i].xyz;
    let entry = shape_color[u32(id)];
    var albedo = entry.xyz;
    let record = bitcast<u32>(entry.w);
    if record != 0u {
        albedo *= sample_texture(record, vec2<f32>(point[i].w, normal[i].w));
    }
    if (mask & 2u) != 0u {
        var depth = t;
        if (params.flags & FLAG_PLANAR) != 0u {
            let pose = camera_pose[gid.z];
            let forward = quat_rotate(pose.rotation, vec3<f32>(0.0, 0.0, -1.0));
            depth = dot(p - pose.position.xyz, forward);
        }
        out_depth[i] = depth;
    }
    if (mask & 4u) != 0u { out_normal[i] = vec4<f32>(n, 0.0); }
    if (mask & 8u) != 0u { out_albedo[i] = pack_rgba8(albedo); }
    if (mask & 16u) != 0u { out_shape[i] = u32(id); }
    if (mask & (1u | CH_HDR)) == 0u { return; }
    var hidden = 0u;
    if (params.flags & FLAG_SHADOWS) != 0u { hidden = shadow_mask[i]; }
    var e = params.ambient.xyz;
    for (var k = 0u; k < params.light_count; k += 1u) {
        if (hidden & (1u << k)) == 0u { e += irradiance(params.lights[k], p, n); }
    }
    let c = albedo * e;
    if (mask & 1u) != 0u { out_color[i] = pack_rgba8(c); }
    if (mask & CH_HDR) != 0u {
        let v = vec4<f32>(c * params.hdr_weight, 0.0);
        if accumulate { out_hdr[i] += v; } else { out_hdr[i] = v; }
    }
}
