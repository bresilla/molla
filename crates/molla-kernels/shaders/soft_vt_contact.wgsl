// Soft contact pairs of one step. Before the VBD solve `padded_tri_aabbs`, the LBVH refit,
// `gather_pairs` and `gather_edges` pair every vertex with the triangles and every edge with the
// edges whose clearance, the distance at the start less the reach of both sides, is under two
// margins; primitives under four margins bound the travel of their particles, which
// `finalize_frames` writes with the reference positions. In redetect mode the start is the
// current iterate and the reach zero. After the solve `record_loads` keeps the normal force of
// each pair in contact for the next step and `restitute` restores the closing speed of
// restitutive pairs.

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
    edge_count: u32,
    redetect: u32,
    dt: f32,
    margin: f32,
    stiffness: f32,
    damping: f32,
    load_slots: u32,
    rings: u32,
    pad1: u32,
    pad2: u32,
};

const NONE: u32 = 0xffffffffu;
const TRUNCATION: f32 = 0.85;
const SLACK: f32 = 0.25;
const PAIR_CLEARANCE: f32 = 2.0;
const QUERY_CLEARANCE: f32 = 4.0;
const UNBOUNDED: f32 = 3.0e38;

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
/// Ends, lowest containing triangle and surface of each soft edge.
@group(1) @binding(3) var<storage, read> edges: array<vec4<u32>>;
/// Edges of each soft triangle.
@group(1) @binding(4) var<storage, read> tri_edges: array<vec4<u32>>;
/// Offsets of each particle's self-contact ring.
@group(1) @binding(5) var<storage, read> ring_offsets: array<u32>;
/// Sorted particles of each self-contact ring.
@group(1) @binding(6) var<storage, read> ring: array<u32>;

@group(2) @binding(0) var<storage, read_write> tri_aabbs: array<Aabb>;
@group(2) @binding(1) var<storage, read> bvh_nodes: array<LbvhNode>;
@group(2) @binding(2) var<storage, read> bvh_sorted_idx: array<u32>;
@group(2) @binding(3) var<storage, read> bvh_pair_count: array<u32>;

@group(3) @binding(0) var<storage, read_write> pairs: array<SoftPair>;
/// `slots` entries per particle of pair index * 4 + role.
@group(3) @binding(1) var<storage, read_write> slots: array<u32>;
/// Entries per particle, then the pair count and the most entries any particle asked for beyond
/// `slots`.
@group(3) @binding(2) var<storage, read_write> slot_count: array<atomic<u32>>;
/// Per load owner (vertices, then edges), keys of last step's pairs in contact and their normal
/// force and stiffness.
@group(3) @binding(3) var<storage, read_write> load_keys: array<u32>;
@group(3) @binding(4) var<storage, read_write> load_values: array<vec2<f32>>;
/// Loads per owner, then the count of pairs in contact.
@group(3) @binding(5) var<storage, read_write> load_count: array<atomic<u32>>;
@group(3) @binding(6) var<uniform> u: Uniforms;
/// Clearance bits of each particle to its nearest unpaired primitive.
@group(3) @binding(7) var<storage, read_write> clearance: array<atomic<u32>>;
/// Reference offset from the step start and travel bound of each particle.
@group(3) @binding(8) var<storage, read_write> frames: array<vec4<f32>>;
/// Flag the solve raises when the bound shortens a step.
@group(3) @binding(9) var<storage, read_write> capped: array<atomic<u32>>;

fn start(i: u32) -> vec3<f32> {
    return select(q_in[i].xyz, q_out[i].xyz, u.redetect != 0u);
}

fn predicted(i: u32) -> vec3<f32> {
    let x = start(i);
    if inv_mass[i] <= 0.0 || u.redetect != 0u { return x; }
    let g = gravity[u32(max(particle_world[i], 0))].xyz;
    return x + (qd_in[i].xyz * max(1.0 - u.damping * u.dt, 0.0) + g * u.dt) * u.dt;
}

fn reach(i: u32) -> f32 {
    return length(predicted(i) - start(i));
}

fn vertex_surface(v: u32) -> u32 {
    for (var s = 0u; s < u.surface_count; s++) {
        let info = surfaces[s];
        if v >= info.x && v < info.x + info.y { return s; }
    }
    return NONE;
}

fn pinned(ids: vec4<u32>) -> bool {
    return inv_mass[ids.x] <= 0.0 && inv_mass[ids.y] <= 0.0 && inv_mass[ids.z] <= 0.0 && inv_mass[ids.w] <= 0.0;
}

@compute @workgroup_size(64)
fn padded_tri_aabbs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if t >= u.tri_count { return; }
    let tri = tris[t];
    var lo = start(tri.x);
    var hi = lo;
    var pad = 0.0;
    for (var k = 0u; k < 3u; k++) {
        let p = start(tri[k]);
        lo = min(lo, p);
        hi = max(hi, p);
        pad = max(pad, reach(tri[k]));
    }
    tri_aabbs[t] = Aabb(vec4<f32>(lo - vec3<f32>(pad), 0.0), vec4<f32>(hi + vec3<f32>(pad), 0.0));
}

@compute @workgroup_size(64)
fn clear_pairs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i > u.particle_count + 1u { return; }
    atomicStore(&slot_count[i], 0u);
    if i >= u.particle_count {
        if i == u.particle_count { atomicStore(&capped[0], 0u); }
        return;
    }
    let open = select(UNBOUNDED, QUERY_CLEARANCE * u.margin, vertex_surface(i) != NONE);
    atomicStore(&clearance[i], bitcast<u32>(open));
}

@compute @workgroup_size(64)
fn clear_loads(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x <= u.particle_count + u.edge_count { atomicStore(&load_count[gid.x], 0u); }
}

fn lagged_load(owner: u32, key: u32) -> vec2<f32> {
    let count = min(atomicLoad(&load_count[owner]), u.load_slots);
    for (var k = 0u; k < count; k++) {
        if load_keys[owner * u.load_slots + k] == key { return load_values[owner * u.load_slots + k]; }
    }
    return vec2<f32>(-1.0, 0.0);
}

fn add_slot(p: u32, entry: u32) {
    let s = atomicAdd(&slot_count[p], 1u);
    if s < u.slots {
        slots[p * u.slots + s] = entry;
    } else {
        atomicMax(&slot_count[u.particle_count + 1u], s + 1u);
    }
}

// Pairs `ids` of kind `kind` when their clearance `gap` is under two margins, else bounds the
// travel of the four particles by it.
fn emit(kind: u32, ids: vec4<u32>, owner: u32, key: u32, mine: u32, theirs: u32, gap: f32) {
    if gap >= PAIR_CLEARANCE * u.margin {
        for (var r = 0u; r < 4u; r++) {
            atomicMin(&clearance[ids[r]], bitcast<u32>(gap));
        }
        return;
    }
    let points = array<vec3<f32>, 4>(start(ids.x), start(ids.y), start(ids.z), start(ids.w));
    var w: vec4<f32>;
    let diff = pair_offset(kind, points[0], points[1], points[2], points[3], &w);
    let dist = length(diff);
    var normal = vec3<f32>(0.0, 1.0, 0.0);
    if dist > 1.0e-12 {
        normal = diff / dist;
    } else {
        let face = select(
            cross(points[1] - points[0], points[2] - points[0]),
            cross(points[1] - points[0], points[3] - points[2]),
            kind == 1u,
        );
        if length(face) > 0.0 { normal = normalize(face); }
    }
    var lead = vec3<f32>(0.0);
    for (var r = 0u; r < 4u; r++) {
        if pair_ahead(kind, r) { lead += points[r] * w[r]; }
    }
    let mid = lead - diff * 0.5;
    var room = vec4<f32>(0.0);
    for (var r = 0u; r < 4u; r++) {
        let side = dot(normal, points[r] - mid);
        room[r] = TRUNCATION * max(select(-side, side, pair_ahead(kind, r)), 0.0);
    }
    let a = materials[mine];
    let b = materials[theirs];
    let friction = sqrt(max(a.x, 0.0) * max(b.x, 0.0));
    let restitution = clamp(min(a.y, b.y), 0.0, 1.0);
    let k = atomicAdd(&slot_count[u.particle_count], 1u);
    if k >= u.pair_capacity { return; }
    let lagged = lagged_load(owner, key);
    pairs[k] = SoftPair(
        ids,
        vec4<u32>(kind, owner, key, 0u),
        vec4<f32>(normal, lagged.x),
        room,
        vec4<f32>(friction, restitution, PAIR_CARRY * lagged.y, 0.0),
    );
    for (var r = 0u; r < 4u; r++) {
        add_slot(ids[r], 4u * k + r);
    }
}

// Whether particle `w` is `v` or, with the rings on, in the self-contact ring of `v`.
fn near(v: u32, w: u32) -> bool {
    if w == v { return true; }
    if u.rings == 0u { return false; }
    for (var k = ring_offsets[v]; k < ring_offsets[v + 1u]; k++) {
        if ring[k] == w { return true; }
    }
    return false;
}

fn consider_tri(v: u32, own: u32, t: u32) {
    let tri = tris[t];
    if tri.x == v || tri.y == v || tri.z == v { return; }
    let other = tri.w;
    if other == own && (surfaces[own].z == 0u || near(v, tri.x) || near(v, tri.y) || near(v, tri.z)) {
        return;
    }
    let ids = vec4<u32>(tri.x, tri.y, tri.z, v);
    if pinned(ids) { return; }
    let q = closest_point_on_triangle(start(v), start(tri.x), start(tri.y), start(tri.z));
    let dist = length(start(v) - q);
    let far = max(reach(tri.x), max(reach(tri.y), reach(tri.z)));
    let gap = dist - reach(v) - far;
    if !(gap < QUERY_CLEARANCE * u.margin) { return; }
    emit(0u, ids, v, t, own, other, gap);
}

fn consider_edges(ea: u32, t: u32) {
    let a = edges[ea];
    let p0 = start(a.x);
    let p1 = start(a.y);
    let reach_a = max(reach(a.x), reach(a.y));
    let own = tri_edges[t];
    for (var k = 0u; k < 3u; k++) {
        let eb = own[k];
        if eb == NONE || eb <= ea { continue; }
        let b = edges[eb];
        if b.z != t { continue; }
        if b.x == a.x || b.x == a.y || b.y == a.x || b.y == a.y { continue; }
        if a.w == b.w && (surfaces[a.w].z == 0u || near(a.x, b.x) || near(a.x, b.y) || near(a.y, b.x)
            || near(a.y, b.y)) {
            continue;
        }
        let ids = vec4<u32>(a.x, a.y, b.x, b.y);
        if pinned(ids) { continue; }
        let q0 = start(b.x);
        let q1 = start(b.y);
        let st = segment_closest(p0, p1, q0, q1);
        let dist = length(p0 + (p1 - p0) * st.x - (q0 + (q1 - q0) * st.y));
        let gap = dist - reach_a - max(reach(b.x), reach(b.y));
        if !(gap < QUERY_CLEARANCE * u.margin) { continue; }
        emit(1u, ids, u.particle_count + ea, eb, a.w, b.w, gap);
    }
}

// Visits the LBVH leaves whose boxes meet [lo, hi], for vertex `v` of surface `own`, or for edge
// `edge` when it is not NONE.
fn traverse(lo: vec3<f32>, hi: vec3<f32>, v: u32, own: u32, edge: u32) {
    var stack: array<u32, 64>;
    var sp = 1;
    stack[0] = bvh_pair_count[1];
    loop {
        if sp <= 0 { break; }
        sp -= 1;
        let node = stack[sp];
        if node < u.primitive_count {
            let t = bvh_sorted_idx[node];
            let leaf = tri_aabbs[t];
            if any(leaf.min.xyz > hi) || any(leaf.max.xyz < lo) { continue; }
            if edge == NONE { consider_tri(v, own, t); } else { consider_edges(edge, t); }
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

@compute @workgroup_size(64)
fn gather_pairs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if v >= u.particle_count || u.primitive_count == 0u { return; }
    let own = vertex_surface(v);
    if own == NONE { return; }
    let grow = vec3<f32>(QUERY_CLEARANCE * u.margin + reach(v));
    traverse(start(v) - grow, start(v) + grow, v, own, NONE);
}

@compute @workgroup_size(64)
fn gather_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if e >= u.edge_count || u.primitive_count == 0u { return; }
    let a = edges[e];
    let grow = vec3<f32>(QUERY_CLEARANCE * u.margin + max(reach(a.x), reach(a.y)));
    traverse(min(start(a.x), start(a.y)) - grow, max(start(a.x), start(a.y)) + grow, NONE, NONE, e);
}

@compute @workgroup_size(64)
fn finalize_frames(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= u.particle_count { return; }
    let gap = bitcast<f32>(atomicLoad(&clearance[i]));
    let bound = select(reach(i) + SLACK * gap, UNBOUNDED, gap >= UNBOUNDED);
    frames[i] = vec4<f32>(start(i) - q_in[i].xyz, bound);
}

fn pair_count() -> u32 {
    return min(atomicLoad(&slot_count[u.particle_count]), u.pair_capacity);
}

// Penetration depth (0 outside the margin), normal and weights of pair `k` at the end of the step.
fn final_gap(k: u32, normal: ptr<function, vec3<f32>>, w: ptr<function, vec4<f32>>) -> f32 {
    let pair = pairs[k];
    let ids = pair.ids;
    let diff = pair_offset(pair.key.x, q_out[ids.x].xyz, q_out[ids.y].xyz, q_out[ids.z].xyz, q_out[ids.w].xyz, w);
    let dist = length(diff);
    if dist <= 1.0e-12 || dist >= u.margin { return 0.0; }
    *normal = diff / dist;
    return u.margin - dist;
}

@compute @workgroup_size(64)
fn record_loads(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= pair_count() { return; }
    var normal: vec3<f32>;
    var w: vec4<f32>;
    let depth = final_gap(k, &normal, &w);
    let pair = pairs[k];
    var inv_weight = 0.0;
    for (var i = 0u; i < 4u; i++) {
        inv_weight += inv_mass[pair.ids[i]] * w[i] * w[i];
    }
    let stiffness = pair_stiffness(pair.material.z, inv_weight, u.dt, u.stiffness);
    let load = pair_force(depth, u.margin, stiffness, u.stiffness).x;
    if load <= 0.0 { return; }
    let owner = pair.key.y;
    let s = atomicAdd(&load_count[owner], 1u);
    if s < u.load_slots {
        load_keys[owner * u.load_slots + s] = pair.key.z;
        load_values[owner * u.load_slots + s] = vec2<f32>(load, pair.material.z);
    }
    atomicAdd(&load_count[u.particle_count + u.edge_count], 1u);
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
        var w: vec4<f32>;
        if final_gap(k, &normal, &w) <= 0.0 { continue; }
        let ids = pair.ids;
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
