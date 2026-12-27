// Turns impact groups that touch nothing fixed rigidly about their common centre,
// so that the position correction leaves their angular momentum as it was.

struct Turn { spin: vec4<f32>, center: vec4<f32> }
@group(0) @binding(22) var<storage, read_write> settled: array<Settled>;
@group(0) @binding(23) var<storage, read> member_group: array<u32>;
@group(0) @binding(24) var<storage, read> group_offsets: array<u32>;
@group(0) @binding(25) var<storage, read> group_members: array<u32>;
@group(0) @binding(26) var<storage, read> group_roots: array<u32>;
@group(0) @binding(27) var<storage, read> group_flags: array<u32>;
@group(0) @binding(28) var<storage, read_write> turns: array<Turn>;
const HELD: u32 = 4u;

fn record(art: u32, value: Settled) { settled[art] = value; }

fn between(body: u32, reference: u32) -> vec3<f32> {
    return (input_pose[body].position.xyz - input_pose[reference].position.xyz)
        + (input_low[body].xyz - input_low[reference].xyz);
}

// Turn of one group, about a centre relative to the root body of its first member.
@compute @workgroup_size(32)
fn measure(@builtin(global_invocation_id) id: vec3<u32>) {
    let group = id.x;
    if group >= arrayLength(&turns) { return; }
    turns[group] = Turn(vec4<f32>(0.0), vec4<f32>(0.0));
    if atomicLoad(&status) != 0u || params.correction == 0u { return; }
    let begin = group_offsets[group];
    let end = group_offsets[group + 1u];
    if begin >= end || (group_flags[group_roots[group]] & HELD) != 0u { return; }
    let reference = joints[articulations[group_members[begin]].x].child;
    var mass = 0.0;
    var center = vec3<f32>(0.0);
    var gained = vec3<f32>(0.0);
    for (var slot = begin; slot < end; slot += 1u) {
        let art = group_members[slot];
        let range = articulations[art];
        if range.z == 0u || active_mask[art] == 0u { return; }
        let own = settled[art];
        mass += own.center.w;
        center += (own.center.xyz + between(joints[range.x].child, reference)) * own.center.w;
        gained += own.gained.xyz;
    }
    if all(gained == vec3<f32>(0.0)) { return; }
    center /= mass;
    var inertia = mat3x3<f32>();
    for (var slot = begin; slot < end; slot += 1u) {
        let art = group_members[slot];
        let own = settled[art];
        let r = own.center.xyz + between(joints[articulations[art].x].child, reference) - center;
        inertia += mat3x3<f32>(own.inertia[0].xyz, own.inertia[1].xyz, own.inertia[2].xyz)
            + own.center.w * (identity() * dot(r, r) - mat3x3<f32>(r * r.x, r * r.y, r * r.z));
    }
    let spin = solve(inertia, -gained);
    if !finite(spin) || !finite(center) { atomicOr(&status, 1u); return; }
    turns[group] = Turn(vec4<f32>(spin, 0.0), vec4<f32>(center, bitcast<f32>(reference)));
}

// Adds the turn of its group to one articulation.
@compute @workgroup_size(1)
fn turn(@builtin(global_invocation_id) id: vec3<u32>) {
    let art = id.x;
    if art >= params.count || atomicLoad(&status) != 0u || params.correction == 0u { return; }
    let range = articulations[art];
    let group = member_group[art];
    if range.z == 0u || active_mask[art] == 0u || group >= arrayLength(&turns) { return; }
    let spin = turns[group].spin.xyz;
    if all(spin == vec3<f32>(0.0)) { return; }
    let root = joints[range.x];
    let origin = root.child;
    let arm = between(origin, bitcast<u32>(turns[group].center.w)) - turns[group].center.xyz;
    let f = frame(root, range.x, origin, 2u);
    let inverse = vec4<f32>(-f.rotation.xyz, f.rotation.w);
    let direction = select(1.0, -1.0, root.reversed != 0u);
    let linear = rotate(inverse, cross(spin, f.position.xyz + arm)) * direction;
    let angular = rotate(inverse, spin) * direction;
    for (var axis = 0u; axis < 3u; axis += 1u) {
        add_rate(root.dof + axis, linear[axis]);
        add_rate(root.dof + 3u + axis, angular[axis]);
    }
    for (var index = range.x; index < range.y; index += 1u) {
        let j = joints[index];
        add_velocity(j.child, cross(spin, center(j, origin, 2u) + arm), spin);
    }
}
