// Closest-hit overlay of particle-driven geometry on traced scene hits: soft-surface
// triangles and particle spheres read live from `particles`. Primitives are bounded in
// chunks of 32 consecutive entries and chunks in groups of 32, recomputed every frame.
// Bounds layout: triangle chunks, sphere chunks, triangle groups, sphere groups. In cloud
// mode sphere k is particle k with the uniform cloud shape id and radius. Triangle k has world
// worlds[k], sphere k worlds[tri_count + k] or the cloud world; -1 is shared. Ray origin w
// holds the ray world plus one, zero seeing every world. A primitive is seen only when the
// sensor mask of its shape id shares a bit with the query view mask.

const FAN: u32 = 32u;

struct Params {
    count: u32, max_distance: f32, tri_count: u32, sphere_count: u32,
    tri_chunks: u32, sphere_chunks: u32, tri_groups: u32, sphere_groups: u32,
    cloud: u32, cloud_shape: u32, cloud_radius: f32, cloud_world: i32,
    view_mask: u32, _pad0: u32, _pad1: u32, _pad2: u32,
};
struct Bounds { lo: vec4<f32>, hi: vec4<f32> };
struct Candidate { t: f32, shape: i32, normal: vec3<f32> };

@group(0) @binding(0) var<storage, read> particles: array<vec4<f32>>;
// a, b, c particle indices and shape id.
@group(0) @binding(1) var<storage, read> tris: array<vec4<u32>>;
// particle index, shape id, radius bits, unused.
@group(0) @binding(2) var<storage, read> spheres: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> worlds: array<i32>;
@group(0) @binding(4) var<storage, read> origins: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> directions: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> bounds: array<Bounds>;
@group(0) @binding(7) var<storage, read_write> hit_t: array<f32>;
@group(0) @binding(8) var<storage, read_write> hit_shape: array<i32>;
@group(0) @binding(9) var<storage, read_write> hit_point: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> hit_normal: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read> masks: array<u32>;
@group(1) @binding(0) var<uniform> params: Params;

var<private> ray_world: i32 = -1;

fn sees(world: i32, shape: u32) -> bool {
    return (masks[shape] & params.view_mask) != 0u
        && (ray_world < 0 || world < 0 || world == ray_world);
}

fn sphere_world(k: u32) -> i32 {
    if (params.cloud != 0u) { return params.cloud_world; }
    return worlds[params.tri_count + k];
}

// Particle index, shape id and radius bits of sphere k.
fn sphere(k: u32) -> vec3<u32> {
    if (params.cloud != 0u) {
        return vec3<u32>(k, params.cloud_shape, bitcast<u32>(params.cloud_radius));
    }
    return spheres[k].xyz;
}

fn tri_bounds(k: u32) -> Bounds {
    let tri = tris[k];
    let a = particles[tri.x].xyz;
    let b = particles[tri.y].xyz;
    let c = particles[tri.z].xyz;
    return Bounds(vec4<f32>(min(a, min(b, c)), 0.0), vec4<f32>(max(a, max(b, c)), 0.0));
}

fn sphere_bounds(k: u32) -> Bounds {
    let s = sphere(k);
    let p = particles[s.x].xyz;
    let r = vec3<f32>(bitcast<f32>(s.z));
    return Bounds(vec4<f32>(p - r, 0.0), vec4<f32>(p + r, 0.0));
}

fn merge(a: Bounds, b: Bounds) -> Bounds {
    return Bounds(min(a.lo, b.lo), max(a.hi, b.hi));
}

@compute @workgroup_size(64)
fn chunk_bounds(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= params.tri_chunks + params.sphere_chunks) { return; }
    var acc = Bounds(vec4<f32>(3.4e38), vec4<f32>(-3.4e38));
    if (c < params.tri_chunks) {
        for (var k = c * FAN; k < min(c * FAN + FAN, params.tri_count); k++) {
            acc = merge(acc, tri_bounds(k));
        }
    } else {
        let s = c - params.tri_chunks;
        for (var k = s * FAN; k < min(s * FAN + FAN, params.sphere_count); k++) {
            acc = merge(acc, sphere_bounds(k));
        }
    }
    bounds[c] = acc;
}

@compute @workgroup_size(64)
fn group_bounds(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    if (g >= params.tri_groups + params.sphere_groups) { return; }
    var first = 0u;
    var chunks = params.tri_chunks;
    var group = g;
    if (g >= params.tri_groups) {
        first = params.tri_chunks;
        chunks = params.sphere_chunks;
        group = g - params.tri_groups;
    }
    var acc = Bounds(vec4<f32>(3.4e38), vec4<f32>(-3.4e38));
    for (var c = group * FAN; c < min(group * FAN + FAN, chunks); c++) {
        acc = merge(acc, bounds[first + c]);
    }
    bounds[params.tri_chunks + params.sphere_chunks + g] = acc;
}

fn crosses(o: vec3<f32>, inv: vec3<f32>, b: Bounds, limit: f32) -> bool {
    let a = (b.lo.xyz - o) * inv;
    let c = (b.hi.xyz - o) * inv;
    let near = max(max(min(a.x, c.x), min(a.y, c.y)), max(min(a.z, c.z), 0.0));
    let far = min(min(max(a.x, c.x), max(a.y, c.y)), min(max(a.z, c.z), limit));
    return near <= far;
}

fn sphere_hit(o: vec3<f32>, d: vec3<f32>, k: u32) -> f32 {
    let s = sphere(k);
    let r = bitcast<f32>(s.z);
    let oc = o - particles[s.x].xyz;
    let b = dot(oc, d);
    let perpendicular = oc - b * d;
    let disc = r * r - dot(perpendicular, perpendicular);
    if (disc < 0.0) { return -1.0; }
    let root = sqrt(disc);
    return select(-b + root, -b - root, -b - root > 0.0);
}

fn trace_tris(o: vec3<f32>, d: vec3<f32>, inv: vec3<f32>, best: Candidate) -> Candidate {
    var out = best;
    let groups = params.tri_chunks + params.sphere_chunks;
    for (var g = 0u; g < params.tri_groups; g++) {
        if (!crosses(o, inv, bounds[groups + g], out.t)) { continue; }
        for (var c = g * FAN; c < min(g * FAN + FAN, params.tri_chunks); c++) {
            if (!crosses(o, inv, bounds[c], out.t)) { continue; }
            for (var k = c * FAN; k < min(c * FAN + FAN, params.tri_count); k++) {
                if (!sees(worlds[k], tris[k].w)) { continue; }
                let tri = tris[k];
                let h = mesh_triangle_hit(o, d, particles[tri.x].xyz, particles[tri.y].xyz, particles[tri.z].xyz);
                if (h.t > 0.0 && h.t < out.t) { out = Candidate(h.t, i32(tri.w), h.normal); }
            }
        }
    }
    return out;
}

fn trace_spheres(o: vec3<f32>, d: vec3<f32>, inv: vec3<f32>, best: Candidate) -> Candidate {
    var out = best;
    let groups = params.tri_chunks + params.sphere_chunks + params.tri_groups;
    for (var g = 0u; g < params.sphere_groups; g++) {
        if (!crosses(o, inv, bounds[groups + g], out.t)) { continue; }
        for (var c = g * FAN; c < min(g * FAN + FAN, params.sphere_chunks); c++) {
            if (!crosses(o, inv, bounds[params.tri_chunks + c], out.t)) { continue; }
            for (var k = c * FAN; k < min(c * FAN + FAN, params.sphere_count); k++) {
                if (!sees(sphere_world(k), sphere(k).y)) { continue; }
                let t = sphere_hit(o, d, k);
                if (t > 0.0 && t < out.t) {
                    let s = sphere(k);
                    out = Candidate(t, i32(s.y), o + d * t - particles[s.x].xyz);
                }
            }
        }
    }
    return out;
}

@compute @workgroup_size(64)
fn trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) { return; }
    let current = hit_shape[i];
    if (current == -2) { return; }
    let len = length(directions[i].xyz);
    if (!(len > 0.0) || len > 3.4e38) { return; }
    let o = origins[i].xyz;
    ray_world = i32(origins[i].w) - 1;
    let d = directions[i].xyz / len;
    let inv = 1.0 / select(d, vec3<f32>(1e-30), abs(d) < vec3<f32>(1e-30));
    let start = Candidate(select(params.max_distance, hit_t[i], current >= 0), -1, vec3<f32>(0.0));
    let best = trace_spheres(o, d, inv, trace_tris(o, d, inv, start));
    if (best.shape < 0) { return; }
    var n = normalize(best.normal);
    if (dot(n, d) > 0.0) { n = -n; }
    hit_t[i] = best.t;
    hit_shape[i] = best.shape;
    hit_point[i] = vec4<f32>(o + d * best.t, 0.0);
    hit_normal[i] = vec4<f32>(n, 0.0);
}
