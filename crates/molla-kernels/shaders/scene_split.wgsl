// A tree over boxes sorted by Morton key that is cut where the keys first differ (Karras 2012,
// "Maximizing Parallelism in the Construction of BVHs, Octrees, and k-d Trees"), and lists of its
// inner nodes in the order in which their bounds can be joined. Leaves are 0..count in key order.
// Inner node i of the paper is stored at root - i, so that the root stays the last node.
struct Params { count: u32, root: u32, level: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> keys: array<u32>;
@group(0) @binding(1) var<storage, read_write> topology: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> parents: array<u32>;
@group(0) @binding(3) var<storage, read_write> last: array<u32>;
@group(0) @binding(4) var<storage, read_write> right_of: array<u32>;

@group(0) @binding(5) var<storage, read_write> arrivals: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> order: array<u32>;
@group(0) @binding(7) var<storage, read_write> tail: atomic<u32>;
@group(0) @binding(8) var<storage, read_write> ranges: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read_write> groups: array<u32>;

@group(0) @binding(10) var<storage, read_write> lower: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read_write> upper: array<vec4<f32>>;
@group(1) @binding(0) var<uniform> params: Params;
const NONE: u32 = 0xffffffffu;

// Length of the common prefix of keys i and j; equal keys differ by their place in the list.
fn shared_bits(i: i32, j: i32) -> i32 {
    if j < 0 || j >= i32(params.count) { return -1; }
    let differ = keys[i] ^ keys[j];
    if differ != 0u { return i32(countLeadingZeros(differ)); }
    return 32 + i32(countLeadingZeros(u32(i) ^ u32(j)));
}

@compute @workgroup_size(64)
fn build(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.count - 1u { return; }
    let i = i32(gid.x);
    let d = select(-1, 1, shared_bits(i, i + 1) > shared_bits(i, i - 1));
    let least = shared_bits(i, i - d);
    var reach = 2;
    while shared_bits(i, i + reach * d) > least { reach *= 2; }
    var length = 0;
    for (var step = reach / 2; step > 0; step /= 2) {
        if shared_bits(i, i + (length + step) * d) > least { length += step; }
    }
    let j = i + length * d;
    let whole = shared_bits(i, j);
    var cut = 0;
    var step = length;
    loop {
        step = (step + 1) / 2;
        if cut + step < length && shared_bits(i, i + (cut + step) * d) > whole { cut += step; }
        if step <= 1 { break; }
    }
    let split = u32(i + cut * d + min(d, 0));
    let first = u32(min(i, j));
    let end = u32(max(i, j));
    let node = params.root - gid.x;
    let front = select(params.root - split, split, first == split);
    let back = select(params.root - (split + 1u), split + 1u, end == split + 1u);
    // The second child is visited first.
    topology[node] = vec4<u32>(back, front, NONE, NONE);
    parents[front] = node;
    parents[back] = node;
    last[gid.x] = end;
    right_of[split] = back;
    if gid.x == 0u { parents[node] = NONE; }
}

// Where a ray goes on after a node: to the subtree that starts behind the node's last leaf.
@compute @workgroup_size(64)
fn escapes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let node = gid.x;
    if node > params.root { return; }
    var end = node;
    if node >= params.count { end = last[params.root - node]; }
    if end == params.count - 1u { topology[node].w = NONE; } else { topology[node].w = right_of[end]; }
}

// The second child to arrive makes its parent ready for the next level.
fn arrive(node: u32) {
    let parent = parents[node];
    if parent == NONE { return; }
    if atomicAdd(&arrivals[params.root - parent], 1u) == 1u { order[atomicAdd(&tail, 1u)] = parent; }
}

@compute @workgroup_size(64)
fn arrive_leaves(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x < params.count { arrive(gid.x); }
}

@compute @workgroup_size(64)
fn arrive_level(@builtin(global_invocation_id) gid: vec3<u32>) {
    let range = ranges[params.level];
    if gid.x < range.y { arrive(order[range.x + gid.x]); }
}

@compute @workgroup_size(1)
fn close_level() {
    var start = 0u;
    if params.level > 0u { start = ranges[params.level - 1u].x + ranges[params.level - 1u].y; }
    let ready = atomicLoad(&tail) - start;
    ranges[params.level] = vec2<u32>(start, ready);
    groups[params.level * 3u] = (ready + 63u) / 64u;
    groups[params.level * 3u + 1u] = 1u;
    groups[params.level * 3u + 2u] = 1u;
}

@compute @workgroup_size(64)
fn join_bounds(@builtin(global_invocation_id) gid: vec3<u32>) {
    let range = ranges[params.level];
    if gid.x >= range.y { return; }
    let node = order[range.x + gid.x];
    let children = topology[node].xy;
    let flags = u32(lower[children.x].w) | u32(lower[children.y].w);
    lower[node] = vec4<f32>(min(lower[children.x].xyz, lower[children.y].xyz), f32(flags));
    upper[node] = vec4<f32>(max(upper[children.x].xyz, upper[children.y].xyz), 0.0);
}
