// Soft vertex-triangle pairs of one step. Before the VBD solve `swept_tri_aabbs`, the LBVH
// refit and `gather_pairs` collect every pair the free-flight motion can bring within twice the
// margin; the solve reads them. After it `record_loads` keeps the normal force of each pair in
// contact for the next step and `restitute` restores the closing speed of restitutive pairs.

struct Aabb {
    min: vec4<f32>,
    max: vec4<f32>,
};

struct LbvhNode {
    aabb_min: vec4<f32>,
    aabb_max: vec4<f32>,
    left: u32,
    right: u32,
    parent: u32,
    is_leaf: u32,
};

struct Uniforms {
    particle_count: u32,
    tri_count: u32,
    surface_count: u32,
    slots: u32,
    pair_capacity: u32,
    primitive_count: u32,
    pad0: u32,
    pad1: u32,
    dt: f32,
    margin: f32,
    stiffness: f32,
    pad2: f32,
};

const NONE: u32 = 0xffffffffu;
const TRUNCATION: f32 = 0.85;

@group(0) @binding(0) var<storage, read> q_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> qd_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> inv_mass: array<f32>;
@group(0) @binding(3) var<storage, read> particle_world: array<i32>;
@group(0) @binding(4) var<storage, read> gravity: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> q_out: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> qd_out: array<vec4<f32>>;

/// Corners and owning surface of each soft triangle.
@group(1) @binding(0) var<storage, read> tris: array<vec4<u32>>;
/// Vertex offset, vertex count and self-collision flag of each surface.
@group(1) @binding(1) var<storage, read> surfaces: array<vec4<u32>>;
/// Friction and restitution of each surface.
@group(1) @binding(2) var<storage, read> materials: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read> incident_offsets: array<u32>;
@group(1) @binding(4) var<storage, read> incident: array<u32>;

@group(2) @binding(0) var<storage, read_write> tri_aabbs: array<Aabb>;
@group(2) @binding(1) var<storage, read> bvh_nodes: array<LbvhNode>;
@group(2) @binding(2) var<storage, read> bvh_sorted_idx: array<u32>;
@group(2) @binding(3) var<storage, read> bvh_pair_count: array<u32>;

@group(3) @binding(0) var<storage, read_write> pairs: array<VtPair>;
/// `slots` entries per particle of pair index * 4 + role (3 vertex, 0..3 corner).
@group(3) @binding(1) var<storage, read_write> slots: array<u32>;
/// Entries per particle, then the pair count.
@group(3) @binding(2) var<storage, read_write> slot_count: array<atomic<u32>>;
/// Per vertex, triangles of last step's pairs in contact and their normal forces.
@group(3) @binding(3) var<storage, read_write> load_keys: array<u32>;
@group(3) @binding(4) var<storage, read_write> load_values: array<f32>;
/// Loads per vertex, then the count of pairs in contact.
@group(3) @binding(5) var<storage, read_write> load_count: array<atomic<u32>>;
@group(3) @binding(6) var<uniform> u: Uniforms;

fn predicted(i: u32) -> vec3<f32> {
    let x = q_in[i].xyz;
    if inv_mass[i] <= 0.0 { return x; }
    let g = gravity[u32(max(particle_world[i], 0))].xyz;
    return x + (qd_in[i].xyz + g * u.dt) * u.dt;
}

fn vertex_surface(v: u32) -> u32 {
    for (var s = 0u; s < u.surface_count; s++) {
        let info = surfaces[s];
        if v >= info.x && v < info.x + info.y { return s; }
    }
    return NONE;
}

@compute @workgroup_size(64)
fn swept_tri_aabbs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if t >= u.tri_count { return; }
    let tri = tris[t];
    var lo = q_in[tri.x].xyz;
    var hi = lo;
    for (var k = 0u; k < 3u; k++) {
        let i = tri[k];
        let a = q_in[i].xyz;
        let b = predicted(i);
        lo = min(lo, min(a, b));
        hi = max(hi, max(a, b));
    }
    tri_aabbs[t] = Aabb(vec4<f32>(lo, 0.0), vec4<f32>(hi, 0.0));
}

@compute @workgroup_size(64)
fn clear_pairs(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x <= u.particle_count { atomicStore(&slot_count[gid.x], 0u); }
}

@compute @workgroup_size(64)
fn clear_loads(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x <= u.particle_count { atomicStore(&load_count[gid.x], 0u); }
}

fn lagged_load(v: u32, t: u32) -> f32 {
    let count = min(atomicLoad(&load_count[v]), u.slots);
    for (var k = 0u; k < count; k++) {
        if load_keys[v * u.slots + k] == t { return load_values[v * u.slots + k]; }
    }
    return -1.0;
}

fn add_slot(p: u32, entry: u32) {
    let s = atomicAdd(&slot_count[p], 1u);
    if s < u.slots { slots[p * u.slots + s] = entry; }
}

fn consider(v: u32, own: u32, t: u32, start: vec3<f32>, reach: f32) {
    let tri = tris[t];
    if tri.x == v || tri.y == v || tri.z == v { return; }
    let other = tri.w;
    if other == own {
        if surfaces[own].z == 0u { return; }
        for (var k = incident_offsets[v]; k < incident_offsets[v + 1u]; k++) {
            if incident[k] == t { return; }
        }
    }
    if inv_mass[v] <= 0.0 && inv_mass[tri.x] <= 0.0 && inv_mass[tri.y] <= 0.0 && inv_mass[tri.z] <= 0.0 {
        return;
    }
    let a = q_in[tri.x].xyz;
    let b = q_in[tri.y].xyz;
    let c = q_in[tri.z].xyz;
    let q = closest_point_on_triangle(start, a, b, c);
    let diff = start - q;
    let dist = length(diff);
    let corner_reach = max(length(predicted(tri.x) - a), max(length(predicted(tri.y) - b), length(predicted(tri.z) - c)));
    if !(dist < 2.0 * u.margin + reach + corner_reach) { return; }
    var normal = vec3<f32>(0.0, 1.0, 0.0);
    if dist > 1.0e-12 {
        normal = diff / dist;
    } else {
        let face = cross(b - a, c - a);
        if length(face) > 0.0 { normal = normalize(face); }
    }
    let mid = (start + q) * 0.5;
    let room = vec4<f32>(dot(normal, mid - a), dot(normal, mid - b), dot(normal, mid - c), 0.5 * dist) * TRUNCATION;
    let mine = materials[own];
    let theirs = materials[other];
    let friction = sqrt(max(mine.x, 0.0) * max(theirs.x, 0.0));
    let restitution = clamp(min(mine.y, theirs.y), 0.0, 1.0);
    let k = atomicAdd(&slot_count[u.particle_count], 1u);
    if k >= u.pair_capacity { return; }
    pairs[k] = VtPair(vec4<u32>(v, t, 0u, 0u), vec4<f32>(normal, lagged_load(v, t)), room, vec4<f32>(friction, restitution, 0.0, 0.0));
    add_slot(v, 4u * k + 3u);
    add_slot(tri.x, 4u * k);
    add_slot(tri.y, 4u * k + 1u);
    add_slot(tri.z, 4u * k + 2u);
}

@compute @workgroup_size(64)
fn gather_pairs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= u.particle_count || u.primitive_count == 0u { return; }
    let own = vertex_surface(v);
    if own == NONE { return; }
    let start = q_in[v].xyz;
    let end = predicted(v);
    let reach = length(end - start);
    let lo = min(start, end) - vec3<f32>(2.0 * u.margin);
    let hi = max(start, end) + vec3<f32>(2.0 * u.margin);
    var stack: array<u32, 64>;
    var sp = 1;
    stack[0] = bvh_pair_count[1];
    loop {
        if sp <= 0 { break; }
        sp -= 1;
        let node = stack[sp];
        if node < u.primitive_count {
            consider(v, own, bvh_sorted_idx[node], start, reach);
            continue;
        }
        let box = bvh_nodes[node];
        if any(box.aabb_min.xyz > hi) || any(box.aabb_max.xyz < lo) { continue; }
        if sp + 2 <= 64 {
            stack[sp] = box.left;
            stack[sp + 1] = box.right;
            sp += 2;
        }
    }
}

fn pair_count() -> u32 {
    return min(atomicLoad(&slot_count[u.particle_count]), u.pair_capacity);
}

// Penetration depth (0 outside the margin), normal and weights of pair `k` at the end of the step.
fn final_gap(k: u32, normal: ptr<function, vec3<f32>>, bary: ptr<function, vec3<f32>>) -> f32 {
    let pair = pairs[k];
    let tri = tris[pair.ids.y];
    let x = q_out[pair.ids.x].xyz;
    let a = q_out[tri.x].xyz;
    let b = q_out[tri.y].xyz;
    let c = q_out[tri.z].xyz;
    let q = closest_point_on_triangle(x, a, b, c);
    let diff = x - q;
    let dist = length(diff);
    if dist <= 1.0e-12 || dist >= u.margin { return 0.0; }
    *normal = diff / dist;
    *bary = barycentric(q, a, b, c);
    return u.margin - dist;
}

@compute @workgroup_size(64)
fn record_loads(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= pair_count() { return; }
    var normal: vec3<f32>;
    var bary: vec3<f32>;
    let depth = final_gap(k, &normal, &bary);
    if depth <= 0.0 { return; }
    let pair = pairs[k];
    let v = pair.ids.x;
    let s = atomicAdd(&load_count[v], 1u);
    if s < u.slots {
        load_keys[v * u.slots + s] = pair.ids.y;
        load_values[v * u.slots + s] = u.stiffness * depth;
    }
    atomicAdd(&load_count[u.particle_count], 1u);
}

fn closing(ids: vec4<u32>, w: vec4<f32>, n: vec3<f32>, initial: bool) -> f32 {
    var rel = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        rel += select(qd_out[ids[k]].xyz, qd_in[ids[k]].xyz, initial) * w[k];
    }
    return dot(rel, n);
}

@compute @workgroup_size(1)
fn restitute() {
    let count = pair_count();
    for (var k = 0u; k < count; k++) {
        let pair = pairs[k];
        if pair.material.y <= 0.0 { continue; }
        var normal: vec3<f32>;
        var bary: vec3<f32>;
        if final_gap(k, &normal, &bary) <= 0.0 { continue; }
        let tri = tris[pair.ids.y];
        let ids = vec4<u32>(tri.x, tri.y, tri.z, pair.ids.x);
        let w = vec4<f32>(-bary, 1.0);
        let before = closing(ids, w, normal, true);
        if before >= 0.0 { continue; }
        let deficit = -pair.material.y * before - closing(ids, w, normal, false);
        var weight = 0.0;
        for (var i = 0u; i < 4u; i++) {
            weight += inv_mass[ids[i]] * w[i] * w[i];
        }
        if deficit <= 0.0 || weight <= 0.0 { continue; }
        for (var i = 0u; i < 4u; i++) {
            let p = ids[i];
            qd_out[p] = vec4<f32>(qd_out[p].xyz + normal * (deficit * w[i] * inv_mass[p] / weight), 0.0);
        }
    }
}
