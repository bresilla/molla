// Motion vector and body id of every primary hit. A surface point p of body b sat at
// previous(b) * current(b)^-1 * p one frame earlier; points of surfaces without a body stay
// put. Motion is the earlier image position of the point, seen by the earlier camera pose,
// minus its current image position, in pixels with columns to the right and rows downward:
// a surface moving left or up in the image reads positive. Misses, invalid frames and points
// that cannot be imaged get the `undefined` value. Body ids are the hit shape's body index,
// WORLD for surfaces without a body, MISS and INVALID as in the shape index channel.

struct Transform {
    position: vec4<f32>,
    rotation: vec4<f32>,
};

struct Parameters {
    width: u32, height: u32, camera_count: u32, lens: u32,
    intrinsics: vec4<f32>,
    coeffs_a: vec4<f32>,
    coeffs_b: vec4<f32>,
    shape_count: u32, body_count: u32, channels: u32, undefined: f32,
};

@group(0) @binding(0) var<storage, read> hit_shape: array<i32>;
@group(0) @binding(1) var<storage, read> hit_point: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> shape_body: array<i32>;
@group(0) @binding(3) var<storage, read> bodies: array<Transform>;
@group(0) @binding(4) var<storage, read> previous_bodies: array<Transform>;
@group(0) @binding(5) var<storage, read> poses: array<Transform>;
@group(0) @binding(6) var<storage, read> previous_poses: array<Transform>;
@group(0) @binding(7) var<storage, read_write> out_motion: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> out_body: array<u32>;
@group(0) @binding(9) var<uniform> params: Parameters;

const CH_MOTION: u32 = 64u;
const CH_BODY: u32 = 128u;
const MISS: u32 = 0xffffffffu;
const INVALID: u32 = 0xfffffffeu;
const WORLD: u32 = 0xfffffffdu;

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn to_local(pose: Transform, p: vec3<f32>) -> vec3<f32> {
    return quat_rotate(vec4<f32>(-pose.rotation.xyz, pose.rotation.w), p - pose.position.xyz);
}

// Pixel of a camera-local point (+X right, +Y up, -Z forward); z is 0 when it cannot be imaged.
fn project(q: vec3<f32>) -> vec3<f32> {
    let k = params.intrinsics;
    let x = vec3<f32>(q.x, -q.y, -q.z);
    if params.lens != 2u && x.z <= 0.0 { return vec3<f32>(0.0); }
    var d = x.xy / x.z;
    if params.lens == 3u {
        d = x.xy;
    } else if params.lens == 1u {
        let c = params.coeffs_a;
        let r2 = dot(d, d);
        let radial = 1.0 + r2 * (c.x + r2 * (c.y + r2 * params.coeffs_b.x));
        let dx = 2.0 * c.z * d.x * d.y + c.w * (r2 + 2.0 * d.x * d.x);
        let dy = c.z * (r2 + 2.0 * d.y * d.y) + 2.0 * c.w * d.x * d.y;
        d = d * radial + vec2<f32>(dx, dy);
    } else if params.lens == 2u {
        let c = params.coeffs_a;
        let r = length(x.xy);
        let theta = atan2(r, x.z);
        let t2 = theta * theta;
        let theta_d = theta * (1.0 + t2 * (c.x + t2 * (c.y + t2 * (c.z + t2 * c.w))));
        d = vec2<f32>(0.0);
        if r > 0.0 { d = x.xy * (theta_d / r); }
    }
    return vec3<f32>(k.xy * d + k.zw, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn motion(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width || gid.y >= params.height || gid.z >= params.camera_count { return; }
    let i = (gid.z * params.height + gid.y) * params.width + gid.x;
    let id = hit_shape[i];
    let write_motion = (params.channels & CH_MOTION) != 0u;
    if id < 0 {
        if write_motion { out_motion[i] = vec2<f32>(params.undefined); }
        if (params.channels & CH_BODY) != 0u { out_body[i] = select(MISS, INVALID, id == -2); }
        return;
    }
    var body = -1;
    if u32(id) < params.shape_count { body = shape_body[u32(id)]; }
    if body >= i32(params.body_count) { body = -1; }
    if (params.channels & CH_BODY) != 0u { out_body[i] = select(u32(body), WORLD, body < 0); }
    if !write_motion { return; }
    let p = hit_point[i].xyz;
    var earlier = p;
    if body >= 0 {
        let then = previous_bodies[u32(body)];
        earlier = then.position.xyz + quat_rotate(then.rotation, to_local(bodies[u32(body)], p));
    }
    let now = project(to_local(poses[gid.z], p));
    let before = project(to_local(previous_poses[gid.z], earlier));
    var m = vec2<f32>(params.undefined);
    if now.z > 0.0 && before.z > 0.0 { m = before.xy - now.xy; }
    out_motion[i] = m;
}
