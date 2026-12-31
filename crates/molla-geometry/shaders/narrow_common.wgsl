
@group(3) @binding(1) var<storage, read> resident_count: array<u32>;
// The faults, then the numbers of pairs that the overlap search left undecided, that touch
// but found no place for a contact, and whose direction had not settled in the last round.
@group(3) @binding(2) var<storage, read_write> resident_status: array<atomic<u32>>;
@group(3) @binding(3) var<storage, read> shape_filters: array<vec4<u32>>;
@group(3) @binding(4) var<storage, read> collision_exclusions: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> plane_position_residues: array<vec4<f32>>;

// Overlap slot of a pair that the overlap search left undecided.
const UNDECIDED: u32 = 7u;
const COUNT_UNDECIDED: u32 = 1u;
const COUNT_UNPLACED: u32 = 2u;
const COUNT_UNSETTLED: u32 = 3u;
const FAULT_CAPACITY: u32 = 1u;
const FAULT_INDEX: u32 = 2u;
const FAULT_GJK: u32 = 4u;
const FAULT_EPA: u32 = 8u;
const FAULT_NONFINITE: u32 = 16u;
// Separation up to which two flat-faced shapes count as touching: this fraction of the
// larger shape's size, plus this fraction of their distance from the origin
// for the rounding of world positions.
const TOUCH: f32 = 1e-6;
const TOUCH_WORLD: f32 = 4.7683716e-7;

fn finite4(v: vec4<f32>) -> bool {
    return all(v == v) && all(abs(v) <= vec4<f32>(3.4028234e38));
}

fn resident_shape_valid(shape: u32) -> bool {
    let body = shape_body[shape];
    if (body < -1 || (body >= 0 && u32(body) >= arrayLength(&body_q))) {
        atomicOr(&resident_status[0], FAULT_INDEX);
        return false;
    }
    let local = shape_transform[shape];
    if (!finite4(shape_geom_data[shape]) || !finite4(local.position) || !finite4(local.rotation)) {
        atomicOr(&resident_status[0], FAULT_NONFINITE);
        return false;
    }
    if (body >= 0) {
        let pose = body_q[u32(body)];
        if (!finite4(pose.position) || !finite4(pose.rotation) || !finite4(plane_position_residues[u32(body)])) {
            atomicOr(&resident_status[0], FAULT_NONFINITE);
            return false;
        }
    }
    let world = world_xf_of(shape);
    if (!finite4(world.position) || !finite4(world.rotation)) {
        atomicOr(&resident_status[0], FAULT_NONFINITE);
        return false;
    }
    return true;
}

fn resident_pair_valid(i: u32) -> bool {
    let a = pair_a[i];
    let b = pair_b[i];
    if (a >= u.shape_count || b >= u.shape_count || a == b) {
        atomicOr(&resident_status[0], FAULT_INDEX);
        return false;
    }
    let ba = shape_body[a];
    let bb = shape_body[b];
    if (ba < -1 || bb < -1 || (ba >= 0 && u32(ba) >= arrayLength(&body_q))
        || (bb >= 0 && u32(bb) >= arrayLength(&body_q))) {
        atomicOr(&resident_status[0], FAULT_INDEX);
        return false;
    }
    return true;
}

fn resident_pair_allowed(i: u32) -> bool {
    let a = pair_a[i];
    let b = pair_b[i];
    let pa = shape_filters[2u * a];
    let pb = shape_filters[2u * b];
    if ((pa.x & 1u) == 0u || (pb.x & 1u) == 0u) { return false; }
    if ((u._pad1 & 1u) == 0u && ((pa.x | pb.x) & 2u) != 0u) { return false; }
    let ba = shape_body[a];
    let bb = shape_body[b];
    if ((ba < 0 && bb < 0) || (ba >= 0 && ba == bb)) { return false; }
    let wa = bitcast<i32>(pa.w);
    let wb = bitcast<i32>(pb.w);
    if (wa >= 0 && wb >= 0 && wa != wb) { return false; }
    if ((pa.y & pb.z) == 0u || (pb.y & pa.z) == 0u) { return false; }
    if (shape_geom_kind[a] == KIND_PLANE && shape_geom_kind[b] == KIND_PLANE) { return false; }
    let key = vec2<u32>(min(a, b), max(a, b));
    var lo = 0u;
    var hi = u._pad0;
    while (lo < hi) {
        let mid = lo + (hi - lo) / 2u;
        let value = collision_exclusions[mid];
        if (all(value == key)) { return false; }
        if (value.x < key.x || (value.x == key.x && value.y < key.y)) { lo = mid + 1u; }
        else { hi = mid; }
    }
    return true;
}

fn core_extent(kind: u32, data: vec3<f32>) -> f32 {
    if (kind == KIND_SPHERE) { return 2.0 * data.x; }
    if (kind == KIND_CAPSULE) { return 2.0 * (data.x + data.y); }
    if (kind == KIND_CYLINDER || kind == KIND_CONE) { return 2.0 * max(data.x, data.y); }
    return 2.0 * max(data.x, max(data.y, data.z));
}

fn largest(v: vec3<f32>) -> f32 {
    return max(abs(v.x), max(abs(v.y), abs(v.z)));
}

// Separation beyond its margin up to which pair `i` counts as touching; zero
// unless both shapes are boxes or planes.
fn pair_touch(i: u32) -> f32 {
    for (var side = 0u; side < 2u; side += 1u) {
        let kind = shape_geom_kind[select(pair_a[i], pair_b[i], side == 1u)];
        if (kind != KIND_PLANE && kind != KIND_BOX) { return 0.0; }
    }
    return pair_rounding(i);
}

// Rounding of a separation of pair `i` at the size and place of its shapes.
fn pair_rounding(i: u32) -> f32 {
    var size = 0.0;
    var place = 0.0;
    for (var side = 0u; side < 2u; side += 1u) {
        let shape = select(pair_a[i], pair_b[i], side == 1u);
        let kind = shape_geom_kind[shape];
        if (kind != KIND_PLANE) { size = max(size, core_extent(kind, shape_geom_data[shape].xyz)); }
        place = max(place, largest(world_xf_of(shape).position.xyz));
    }
    return TOUCH * size + TOUCH_WORLD * place;
}

// `depth` of pair `i`, or zero when it is negative within its touch.
fn touching_depth(i: u32, depth: f32) -> f32 {
    return select(depth, 0.0, depth < 0.0 && depth >= -pair_touch(i));
}

// Contact margin and detection distance of pair `i`: the larger margin,
// and that margin plus the larger gap and the pair's touch.
fn pair_skin(i: u32) -> vec2<f32> {
    let a = shape_filters[2u * pair_a[i] + 1u];
    let b = shape_filters[2u * pair_b[i] + 1u];
    let margin = max(bitcast<f32>(a.x), bitcast<f32>(b.x));
    return vec2<f32>(margin, margin + max(bitcast<f32>(a.y), bitcast<f32>(b.y)) + pair_touch(i));
}
