// Stackless instance and mesh traversal with separate infinite planes. Shape record word 1
// holds the shape body and word 2 its world (-1 shared); ray origin w holds the ray world plus
// one (0 sees all) and direction w the excluded body plus one (0 excludes none). A shape is
// seen only when its sensor mask shares a bit with the query view mask. Hit point w and hit
// normal w hold the texture coordinates of the hit: the fixed map of a primitive, or the
// barycentric blend of the vertex UVs a mesh keeps in the atlas from record word 21. A counting
// query writes the boxes and shapes each ray was tested against in place of its hit point.

struct Params {
    count: u32, max_distance: f32, root: u32, plane_offset: u32,
    plane_count: u32, view_mask: u32, counting: u32, _pad: u32,
}
struct Node { left: u32, right: u32, shape: u32, escape: u32 }
struct Hit { t: f32, shape: i32, mesh: u32, point: vec3<f32>, normal: vec3<f32>, uv: vec2<f32> }

@group(0) @binding(0) var<storage, read> shapes: array<u32>;
@group(0) @binding(1) var<storage, read> meshes: array<u32>;
@group(0) @binding(2) var<storage, read> nodes: array<Node>;
@group(0) @binding(3) var<storage, read> lower: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> upper: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> bodies: array<Transform>;
@group(0) @binding(6) var<storage, read> origins: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> directions: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> hit_t: array<f32>;
@group(0) @binding(9) var<storage, read_write> hit_shape: array<i32>;
@group(0) @binding(10) var<storage, read_write> hit_point: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read_write> hit_normal: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read> masks: array<u32>;
@group(1) @binding(0) var<uniform> params: Params;

fn shape_vec(i: u32) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(shapes[i], shapes[i+1u], shapes[i+2u], shapes[i+3u]));
}
fn mesh_vec(i: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(vec3<u32>(meshes[i], meshes[i+1u], meshes[i+2u]));
}
fn intersects_box(o: vec3<f32>, d: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>, limit: f32) -> bool {
    var near = 0.0;
    var far = limit;
    for (var axis = 0u; axis < 3u; axis++) {
        if (d[axis] == 0.0) {
            if (o[axis] < lo[axis] || o[axis] > hi[axis]) { return false; }
        } else {
            let a = (lo[axis] - o[axis]) / d[axis];
            let b = (hi[axis] - o[axis]) / d[axis];
            near = max(near, min(a, b));
            far = min(far, max(a, b));
            if (far < near) { return false; }
        }
    }
    return true;
}
fn miss() -> Hit {
    return Hit(params.max_distance, -1, 1u, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), vec2<f32>(0.0));
}
fn valid_scene_pose(pose: Transform) -> bool {
    let bits = bitcast<vec4<u32>>(pose.rotation) & vec4<u32>(0x7f800000u);
    return all(abs(pose.position.xyz) <= vec3<f32>(0x1p120f))
        && all(bits != vec4<u32>(0x7f800000u))
        && all(abs(pose.rotation) <= vec4<f32>(2.0))
        && abs(dot(pose.rotation, pose.rotation) - 1.0) <= 2e-5;
}
fn valid_plane_pose(id: u32) -> bool {
    let base = id * 24u;
    if (!valid_scene_pose(Transform(shape_vec(base+8u), shape_vec(base+12u)))) { return false; }
    let body = bitcast<i32>(shapes[base+1u]);
    if (body < 0) { return true; }
    if (u32(body) >= arrayLength(&bodies)) { return false; }
    return valid_scene_pose(bodies[u32(body)]);
}
fn write_invalid(i: u32) {
    hit_t[i] = -2.0;
    hit_shape[i] = -2;
    hit_point[i] = vec4<f32>(0.0);
    hit_normal[i] = vec4<f32>(0.0);
}
fn visible(id: u32, ray_world: i32, exclude: i32) -> bool {
    let body = bitcast<i32>(shapes[id * 24u + 1u]);
    let world = bitcast<i32>(shapes[id * 24u + 2u]);
    return (masks[id] & params.view_mask) != 0u
        && (ray_world < 0 || world < 0 || world == ray_world)
        && (exclude < 0 || body != exclude);
}
fn wins(candidate: Hit, best: Hit) -> bool {
    if (candidate.shape < 0 || !(candidate.t > 0.0 && candidate.t < params.max_distance)) { return false; }
    if (best.shape < 0 || candidate.t < best.t) { return true; }
    if (candidate.t != best.t) { return false; }
    return candidate.mesh < best.mesh || (candidate.mesh == best.mesh && candidate.shape < best.shape);
}
const INV_TAU: f32 = 0.15915494309189535;
const INV_PI: f32 = 0.3183098861837907;

fn uv_azimuth(p: vec3<f32>) -> f32 {
    return 0.5 + atan2(p.z, p.x) * INV_TAU;
}
fn uv_disk(p: vec3<f32>, radius: f32, up: f32) -> vec2<f32> {
    return vec2<f32>(0.5 + 0.5 * p.x / radius, 0.5 + 0.5 * up * p.z / radius);
}
// Fixed UV map of a primitive at local point p with local normal n; see texture::primitive_uv.
fn primitive_uv(kind: u32, data: vec3<f32>, p: vec3<f32>, n: vec3<f32>) -> vec2<f32> {
    if (kind == 0u || kind == 6u) {
        var d = p * inverseSqrt(dot(p, p));
        if (kind == 6u) {
            let q = p / data;
            d = q * inverseSqrt(dot(q, q));
        }
        return vec2<f32>(uv_azimuth(d), acos(clamp(d.y, -1.0, 1.0)) * INV_PI);
    }
    if (kind == 1u) {
        var a = vec3<f32>(0.0, 0.0, 1.0);
        if (abs(data.x) < 0.9) { a = vec3<f32>(1.0, 0.0, 0.0); }
        let s = a - data * dot(a, data);
        let t1 = s * inverseSqrt(dot(s, s));
        return vec2<f32>(dot(p, t1), dot(p, cross(t1, data)));
    }
    if (kind == 2u) {
        if (n.x != 0.0) { return vec2<f32>(0.5 - 0.5 * sign(n.x) * p.z / data.z, 0.5 - 0.5 * p.y / data.y); }
        if (n.z != 0.0) { return vec2<f32>(0.5 + 0.5 * sign(n.z) * p.x / data.x, 0.5 - 0.5 * p.y / data.y); }
        return vec2<f32>(0.5 + 0.5 * p.x / data.x, 0.5 + 0.5 * sign(n.y) * p.z / data.z);
    }
    if (kind == 3u) { return vec2<f32>(uv_azimuth(p), 0.5 - 0.5 * p.y / (data.x + data.y)); }
    if (kind == 4u || kind == 5u) {
        if (abs(n.y) > 0.5 && (kind == 4u || n.y < 0.0)) { return uv_disk(p, data.y, sign(n.y)); }
        return vec2<f32>(uv_azimuth(p), 0.5 - 0.5 * p.y / data.x);
    }
    return vec2<f32>(0.0);
}
fn atlas_uv(uvs: u32, vertex: u32) -> vec2<f32> {
    return bitcast<vec2<f32>>(vec2<u32>(meshes[uvs + vertex * 2u], meshes[uvs + vertex * 2u + 1u]));
}
// Barycentric blend of the vertex UVs of the triangle at atlas index `corners` at local p.
fn mesh_uv(corners: u32, vertices: u32, uvs: u32, p: vec3<f32>) -> vec2<f32> {
    let ia = meshes[corners];
    let ib = meshes[corners + 1u];
    let ic = meshes[corners + 2u];
    let a = mesh_vec(vertices + ia * 4u);
    let v0 = mesh_vec(vertices + ib * 4u) - a;
    let v1 = mesh_vec(vertices + ic * 4u) - a;
    let v2 = p - a;
    let d00 = dot(v0, v0);
    let d01 = dot(v0, v1);
    let d11 = dot(v1, v1);
    let d20 = dot(v2, v0);
    let d21 = dot(v2, v1);
    let den = d00 * d11 - d01 * d01;
    if (den == 0.0) { return atlas_uv(uvs, ia); }
    let w1 = (d11 * d20 - d01 * d21) / den;
    let w2 = (d00 * d21 - d01 * d20) / den;
    let w0 = 1.0 - w1 - w2;
    return atlas_uv(uvs, ia) * w0 + atlas_uv(uvs, ib) * w1 + atlas_uv(uvs, ic) * w2;
}
fn shape_hit(id: u32, ro: vec3<f32>, rd: vec3<f32>, metric_scale: f32) -> Hit {
    let base = id * 24u;
    let kind = shapes[base];
    let body_id = bitcast<i32>(shapes[base+1u]);
    var pose = Transform(shape_vec(base+8u), shape_vec(base+12u));
    let is_mesh = shapes[base+20u] != 0u;
    if (body_id >= 0) {
        let parent = bodies[u32(body_id)];
        if (is_mesh) {
            pose.position = vec4<f32>(parent.position.xyz + quat_rotate(parent.rotation, pose.position.xyz), 0.0);
            let a = parent.rotation;
            let b = pose.rotation;
            pose.rotation = vec4<f32>(a.w*b.xyz + b.w*a.xyz + cross(a.xyz, b.xyz), a.w*b.w - dot(a.xyz, b.xyz));
        } else {
            pose = transform_compose(parent, pose);
        }
    }
    var hit = miss();
    if (!is_mesh) {
        let data = shape_vec(base+4u).xyz;
        let local_hit = ray_shape(kind, data, pose, ro, rd, params.max_distance / metric_scale);
        let t = local_hit.t * metric_scale;
        if (t > 0.0 && t < params.max_distance) {
            let p = local_hit.point;
            let n = shape_normal(kind, data, p);
            hit = Hit(t, i32(id), 0u, transform_point(pose, p), normalize(quat_rotate(pose.rotation, n)), primitive_uv(kind, data, p, n));
        }
        return hit;
    }
    let inv = quat_conj(pose.rotation);
    let lo = quat_rotate(inv, ro-pose.position.xyz);
    let ld = quat_rotate(inv, rd);
    hit.t = params.max_distance / metric_scale;
    let node_offset = shapes[base+16u];
    let order_offset = shapes[base+17u];
    let index_offset = shapes[base+18u];
    let vertex_offset = shapes[base+19u];
    var index = 0u;
    var normal = vec3<f32>(0.0);
    var best_tri = 0u;
    while (index != 0xffffffffu) {
        let node = node_offset + index*12u;
        var next = meshes[node+7u];
        if (intersects_box(lo, ld, mesh_vec(node), mesh_vec(node+4u), hit.t)) {
            if (meshes[node+3u] == 1u) {
                let start = meshes[node+8u];
                let count = meshes[node+9u];
                for (var k = 0u; k < count; k++) {
                    let tri = meshes[order_offset+start+k];
                    let index = index_offset+tri*3u;
                    let a = mesh_vec(vertex_offset+meshes[index]*4u);
                    let b = mesh_vec(vertex_offset+meshes[index+1u]*4u);
                    let c = mesh_vec(vertex_offset+meshes[index+2u]*4u);
                    let triangle = mesh_triangle_hit(lo, ld, a, b, c);
                    let t = triangle.t;
                    if (t > 0.0 && t < hit.t) {
                        hit.t = t;
                        hit.shape = i32(id);
                        normal = triangle.normal;
                        best_tri = tri;
                    }
                }
            } else {
                next = meshes[node+11u];
            }
        }
        index = next;
    }
    if (hit.shape >= 0) {
        hit.uv = mesh_uv(index_offset + best_tri * 3u, vertex_offset, shapes[base+21u], lo + ld * hit.t);
        let geometric = quat_rotate(pose.rotation, normalize(normal));
        let n2 = dot(geometric, geometric);
        if (n2 > 1e-24) {
            hit.normal = geometric * inverseSqrt(n2);
            if (dot(hit.normal, rd) > 0.0) { hit.normal = -hit.normal; }
        }
        hit.point = ro + rd*hit.t;
        hit.t *= metric_scale;
    }
    return hit;
}

@compute @workgroup_size(64)
fn trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) { return; }
    if (params.root != 0xffffffffu) {
        if (lower[params.root].w != 0.0) { write_invalid(i); return; }
    }
    for (var p = 0u; p < params.plane_count; p++) {
        if (!valid_plane_pose(shapes[params.plane_offset+p])) { write_invalid(i); return; }
    }
    let ro = origins[i].xyz;
    let ray_world = i32(origins[i].w) - 1;
    let exclude = i32(directions[i].w) - 1;
    let rd = ray_scaled_direction(directions[i].xyz);
    let len = length(rd);
    var boxes_met = 0u;
    var shapes_met = 0u;
    var best = miss();
    if (len >= 1e-12) {
        var index = params.root;
        while (index != 0xffffffffu) {
            boxes_met++;
            let node = nodes[index];
            var next = node.escape;
            let margin = min(abs(best.t)*1e-5 + 1e-5, (3.4028234e38 - best.t)*0.5);
            let limit = (best.t + margin) / len;
            if (intersects_box(ro, rd, lower[index].xyz, upper[index].xyz, limit)) {
                if (node.left == 0xffffffffu) {
                    if (visible(node.shape, ray_world, exclude)) {
                        shapes_met++;
                        let candidate = shape_hit(node.shape, ro, rd, len);
                        if (wins(candidate, best)) { best = candidate; }
                    }
                } else {
                    next = node.right;
                }
            }
            index = next;
        }
        for (var p = 0u; p < params.plane_count; p++) {
            let plane = shapes[params.plane_offset+p];
            if (!visible(plane, ray_world, exclude)) { continue; }
            shapes_met++;
            let candidate = shape_hit(plane, ro, rd, len);
            if (wins(candidate, best)) { best = candidate; }
        }
    }
    if (params.counting != 0u) {
        hit_t[i] = 1.0;
        hit_shape[i] = 0;
        hit_point[i] = vec4<f32>(f32(boxes_met), f32(shapes_met), 0.0, 0.0);
        hit_normal[i] = vec4<f32>(0.0);
        return;
    }
    hit_t[i] = select(NO_HIT_T, best.t, best.shape >= 0);
    hit_shape[i] = best.shape;
    hit_point[i] = vec4<f32>(best.point, best.uv.x);
    hit_normal[i] = vec4<f32>(best.normal, best.uv.y);
}

// Pixel boxes of labelled shapes, ten words per camera and label: the tight box and count of
// the pixels whose nearest hit is the shape, then the loose box and count of the pixels whose
// ray meets the shape at all. Frame: image width, height, label count, label map length.
@group(0) @binding(13) var<storage, read> label_of: array<u32>;
@group(0) @binding(14) var<storage, read_write> boxes: array<atomic<u32>>;
@group(1) @binding(1) var<uniform> frame: vec4<u32>;

fn label_slot(shape: u32, camera: u32) -> u32 {
    if (shape >= frame.w || label_of[shape] == 0xffffffffu) { return 0xffffffffu; }
    return (camera * frame.z + label_of[shape]) * 10u;
}
fn grow(slot: u32, x: u32, y: u32) {
    atomicMin(&boxes[slot], x);
    atomicMin(&boxes[slot + 1u], y);
    atomicMax(&boxes[slot + 2u], x);
    atomicMax(&boxes[slot + 3u], y);
    atomicAdd(&boxes[slot + 4u], 1u);
}
fn meet(shape: u32, slot: u32, x: u32, y: u32, ro: vec3<f32>, rd: vec3<f32>, len: f32, ray_world: i32, exclude: i32) {
    if (slot == 0xffffffffu || !visible(shape, ray_world, exclude)) { return; }
    let hit = shape_hit(shape, ro, rd, len);
    if (hit.shape >= 0 && hit.t > 0.0 && hit.t < params.max_distance) { grow(slot + 5u, x, y); }
}

@compute @workgroup_size(64)
fn footprint(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) { return; }
    let nearest = hit_shape[i];
    if (nearest == -2) { return; }
    let pixels = frame.x * frame.y;
    let camera = i / pixels;
    let x = (i % pixels) % frame.x;
    let y = (i % pixels) / frame.x;
    if (nearest >= 0) {
        let slot = label_slot(u32(nearest), camera);
        if (slot != 0xffffffffu) { grow(slot, x, y); }
    }
    let ro = origins[i].xyz;
    let ray_world = i32(origins[i].w) - 1;
    let exclude = i32(directions[i].w) - 1;
    let rd = ray_scaled_direction(directions[i].xyz);
    let len = length(rd);
    if (len < 1e-12) { return; }
    let limit = (params.max_distance * (1.0 + 1e-5) + 1e-5) / len;
    var index = params.root;
    while (index != 0xffffffffu) {
        let node = nodes[index];
        var next = node.escape;
        if (intersects_box(ro, rd, lower[index].xyz, upper[index].xyz, limit)) {
            if (node.left == 0xffffffffu) {
                meet(node.shape, label_slot(node.shape, camera), x, y, ro, rd, len, ray_world, exclude);
            } else {
                next = node.right;
            }
        }
        index = next;
    }
    for (var p = 0u; p < params.plane_count; p++) {
        let plane = shapes[params.plane_offset + p];
        meet(plane, label_slot(plane, camera), x, y, ro, rd, len, ray_world, exclude);
    }
}
