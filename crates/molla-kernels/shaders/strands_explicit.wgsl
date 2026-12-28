// Explicit stepping of a strand lattice: loads of every bond, then one integration of every cell.
struct Params {
    gravity: vec4<f32>,  // xyz, step
    ground: vec4<f32>,   // height, on, friction, rolling
    relax: vec4<f32>,    // branch ratio, decay per step, bond damping time, contacts on
    contact: vec4<f32>,  // stiffness and damping per effective mass, grid spacing, search horizon
    counts: vec4<u32>,   // cells, links, hash mask, neighbours per cell
    more: vec4<f32>,     // one over the fastest rebound or zero, on after a first search, speed any cell may get
}
struct Cell {
    inverse0: vec4<f32>, // w: inverse mass
    inverse1: vec4<f32>, // w: ball radius
    inverse2: vec4<f32>, // w: half segment
    more: vec4<f32>,     // contact radius of unjoined cells
}
struct Link {
    cells: vec4<u32>,
    anchor0: vec4<f32>,       // w: damage rate
    anchor1: vec4<f32>,       // w: contact distance once torn
    rest_offset: vec4<f32>,   // w: tension
    rest_rotation: vec4<f32>,
    translation: vec4<f32>,   // w: compression
    rotation: vec4<f32>,      // w: shear
    normal: vec4<f32>,        // w: bending
    more: vec4<f32>,          // twist
}
struct Load { air: vec4<f32>, force: vec4<f32> }
struct State {
    center: vec4<f32>, center_low: vec4<f32>,
    rotation: vec4<f32>, rotation_low: vec4<f32>,
    velocity: vec4<f32>, // w: strain of the wood along the cell
    momentum: vec4<f32>, omega: vec4<f32>, slip: vec4<f32>,
}
struct LinkState { slip: vec4<f32>, turn: vec4<f32> } // w: damage, plastic shortening
struct LinkLoad { force: vec4<f32>, torque0: vec4<f32>, torque1: vec4<f32> } // w: strain, on for joints

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> links: array<Link>;
@group(0) @binding(3) var<storage, read> edges: array<u32>; // starts, then 2 * link + side
@group(0) @binding(4) var<storage, read> loads: array<Load>;
@group(0) @binding(5) var<storage, read> states: array<State>;
@group(0) @binding(6) var<storage, read_write> next: array<State>;
@group(0) @binding(7) var<storage, read_write> link_states: array<LinkState>;
@group(0) @binding(8) var<storage, read_write> link_loads: array<LinkLoad>;
@group(0) @binding(9) var<storage, read_write> grid: array<atomic<u32>>; // heads, then chain
@group(0) @binding(10) var<storage, read_write> pairs: array<u32>; // count + 256 * crowd, then cells
@group(0) @binding(11) var<storage, read_write> status: array<atomic<u32>>; // faults, fullest list, bits of the top speed, deepest missed contact

const END: u32 = 0xffffffffu;

fn conj(q: vec4<f32>) -> vec4<f32> { return vec4<f32>(-q.xyz, q.w); }
fn mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}
fn rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
fn logarithm(input: vec4<f32>) -> vec3<f32> {
    var q = normalize(input);
    if q.w < 0.0 { q = -q; }
    let s2 = dot(q.xyz, q.xyz);
    if s2 < 1e-6 { return q.xyz * (2.0 + s2 / 3.0); }
    let s = sqrt(s2);
    return q.xyz * (2.0 * atan2(s, q.w) / s);
}
fn finite3(v: vec3<f32>) -> bool {
    return all((bitcast<vec3<u32>>(v) & vec3<u32>(0x7f800000u)) != vec3<u32>(0x7f800000u));
}
// Share of its push that a contact keeps while its sides part at the speed `opening`.
fn kept(opening: f32) -> f32 { return clamp(1.0 - max(opening, 0.0) * params.more.x, 0.0, 1.0); }
fn inverse_mass(i: u32) -> f32 { return cells[i].inverse0.w; }
fn half_axis(i: u32) -> vec3<f32> {
    return rot(states[i].rotation, vec3<f32>(0.0, 0.0, cells[i].inverse2.w));
}
fn between(a: u32, b: u32) -> vec3<f32> {
    return (states[b].center.xyz - states[a].center.xyz)
        + (states[b].center_low.xyz - states[a].center_low.xyz);
}

// Closest points of the segments a +- u and b +- v; parallel ones meet mid-overlap.
fn closest(gap: vec3<f32>, u: vec3<f32>, v: vec3<f32>) -> vec2<f32> {
    let uu = dot(u, u); let vv = dot(v, v); let uv = dot(u, v);
    let gu = dot(gap, u); let gv = dot(gap, v);
    if uu <= 1e-12 { return vec2<f32>(0.0, select(0.0, clamp(-gv / vv, -1.0, 1.0), vv > 1e-12)); }
    if vv <= 1e-12 { return vec2<f32>(clamp(gu / uu, -1.0, 1.0), 0.0); }
    let determinant = uu * vv - uv * uv;
    var s = 0.0;
    if determinant > 1e-3 * uu * vv {
        s = clamp((gu * vv - gv * uv) / determinant, -1.0, 1.0);
    } else {
        let centre = gu / uu; let half = abs(uv) / uu;
        s = clamp(0.5 * (max(centre - half, -1.0) + min(centre + half, 1.0)), -1.0, 1.0);
    }
    let t = clamp((s * uv - gv) / vv, -1.0, 1.0);
    return vec2<f32>(clamp((gu + t * uv) / uu, -1.0, 1.0), t);
}

struct Touch { force: vec3<f32>, arm0: vec3<f32>, arm1: vec3<f32>, slip: vec3<f32>, on: bool }

// Cells near enough to press on cell i at the last search.
fn crowd(i: u32) -> u32 { return pairs[i * (params.counts.w + 1u)] >> 8u; }

// Penalty contact of two capsules, with a sliding spring when `spring` is set.
fn touch(a: u32, b: u32, reach: f32, slip: vec3<f32>, spring: bool) -> Touch {
    var result: Touch;
    let gap = between(a, b); let u = half_axis(a); let v = half_axis(b);
    let st = closest(gap, u, v);
    let apart = gap + v * st.y - u * st.x;
    let distance = length(apart); let weight = inverse_mass(a) + inverse_mass(b);
    if distance >= reach || distance < 1e-9 || weight == 0.0 { return result; }
    let n = apart / distance;
    result.on = true;
    result.arm0 = u * st.x + 0.5 * apart; result.arm1 = v * st.y - 0.5 * apart;
    let slide = states[b].velocity.xyz + cross(states[b].omega.xyz, result.arm1)
        - states[a].velocity.xyz - cross(states[a].omega.xyz, result.arm0);
    let spread = weight * max(0.5 * f32(max(crowd(a), crowd(b))), 1.0);
    let stiffness = params.contact.x / spread; let damping = params.contact.y / spread;
    let normal = dot(slide, n);
    let push = max(stiffness * (reach - distance) - damping * normal, 0.0) * kept(normal);
    let across = slide - n * normal; let limit = params.ground.z * push;
    var drag = across * damping;
    if spring {
        result.slip = slip - n * dot(slip, n) + across * params.gravity.w;
        drag += result.slip * stiffness;
    }
    let size = length(drag);
    if size > limit { drag *= limit / size; result.slip *= limit / size; }
    result.force = drag - n * push;
    return result;
}

@compute @workgroup_size(64)
fn load_links(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.counts.y { return; }
    let link = links[i]; var state = link_states[i]; let a = link.cells.x; let b = link.cells.y;
    var load: LinkLoad;
    let joint = abs(link.normal.z) > 0.7; load.torque0.w = select(0.0, 1.0, joint);
    if state.slip.w >= 1.0 {
        // The parts start without overlap and regain their full width as they come apart.
        let across = between(a, b); let u = half_axis(a); let v = half_axis(b);
        let st = closest(across, u, v); let apart = length(across + v * st.y - u * st.x);
        let width = min(link.anchor1.w, max(state.turn.w, apart));
        let t = touch(a, b, width, state.slip.xyz, true);
        if t.on {
            load.force = vec4<f32>(t.force, 0.0);
            load.torque0 = vec4<f32>(cross(t.arm0, t.force), load.torque0.w);
            load.torque1 = vec4<f32>(-cross(t.arm1, t.force), 0.0);
        }
        link_loads[i] = load;
        link_states[i] = LinkState(vec4<f32>(t.slip, 1.0), vec4<f32>(0.0, 0.0, 0.0, width));
        return;
    }
    let dt = params.gravity.w;
    let qa = states[a].rotation; let qb = states[b].rotation; let back = conj(qa);
    let ra = rot(qa, link.anchor0.xyz); let rb = rot(qb, link.anchor1.xyz);
    let gap = between(a, b) + (rb - ra); let n = link.normal.xyz;
    var shift = rot(back, gap) - link.rest_offset.xyz - n * state.turn.w;
    let turn = logarithm(mul(mul(back, qb), conj(link.rest_rotation)));
    let strain = select(0.0, dot(rot(back, gap) - link.rest_offset.xyz, n) / (link.anchor0.z - link.anchor1.z), joint);
    let excess = dot(link.translation.xyz * shift, n) + link.translation.w;
    if excess < 0.0 {
        let squash = excess / dot(link.translation.xyz * n, n);
        state.turn.w += squash; shift -= n * squash;
    }
    let force = link.translation.xyz * shift; let moment = link.rotation.xyz * turn;
    let pull = dot(force, n); let spin = dot(moment, n);
    let open = max(pull, 0.0) / link.rest_offset.w + length(moment - n * spin) / link.normal.w;
    // Stretched strands lie still against each other, though the rigid cells slide.
    let false_slide = select(states[a].velocity.w * link.anchor0.z - states[b].velocity.w * link.anchor1.z, 0.0, joint);
    let sheared = force - n * pull - vec3<f32>(0.0, 0.0, link.translation.z * false_slide);
    let slide = length(sheared) / link.rotation.w + abs(spin) / link.more.x;
    let damage = min(state.slip.w
        + dt * link.anchor0.w * max(length(vec2<f32>(open, slide)) - 1.0, 0.0), 1.0);
    if damage >= 1.0 {
        link_loads[i] = load;
        link_states[i] = LinkState(vec4<f32>(0.0, 0.0, 0.0, 1.0), vec4<f32>(0.0));
        return;
    }
    let held0 = shift - state.slip.xyz; let held1 = turn - state.turn.xyz;
    link_states[i] = LinkState(vec4<f32>(state.slip.xyz + held0 * params.relax.y, damage),
        vec4<f32>(state.turn.xyz + held1 * params.relax.y, state.turn.w));
    let rate = rot(back, states[b].velocity.xyz - states[a].velocity.xyz
        + cross(states[b].omega.xyz, rb) - cross(states[a].omega.xyz, ra + gap));
    let turning = rot(back, states[b].omega.xyz - states[a].omega.xyz);
    let f = rot(qa, (force + link.translation.xyz * (held0 * params.relax.x + rate * params.relax.z)) * (1.0 - damage));
    let m = rot(qa, (moment + link.rotation.xyz * (held1 * params.relax.x + turning * params.relax.z)) * (1.0 - damage));
    load.force = vec4<f32>(f, strain);
    load.torque0 = vec4<f32>(cross(ra + gap, f) + m, load.torque0.w);
    load.torque1 = vec4<f32>(-cross(rb, f) - m, 0.0);
    link_loads[i] = load;
}

struct Pair { high: vec4<f32>, low: vec4<f32> }
fn grow(high: vec4<f32>, low: vec4<f32>, add: vec4<f32>) -> Pair {
    let sum = low + add; let grown = high + sum;
    return Pair(grown, sum - (grown - high));
}
fn spin(i: u32, q: vec4<f32>, l: vec3<f32>) -> vec3<f32> {
    let c = cells[i];
    return rot(q, mat3x3<f32>(c.inverse0.xyz, c.inverse1.xyz, c.inverse2.xyz) * rot(conj(q), l));
}

@compute @workgroup_size(64)
fn integrate(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.counts.x { return; }
    var s = states[i]; let w = inverse_mass(i);
    let first = edges[i]; let last = edges[i + 1u]; let base = params.counts.x + 1u;
    var strain = 0.0; var joints = 0.0;
    for (var k = first; k < last; k++) {
        let l = link_loads[edges[base + k] / 2u];
        strain += l.force.w; joints += l.torque0.w;
    }
    s.velocity.w = select(strain / max(joints, 1.0), 0.0, w == 0.0);
    if w == 0.0 { next[i] = s; return; }
    let dt = params.gravity.w; let load = loads[i];
    let wind = load.air.xyz - s.velocity.xyz;
    var force = params.gravity.xyz / w + load.force.xyz + wind * (load.air.w * length(wind));
    var torque = vec3<f32>(0.0);
    for (var k = first; k < last; k++) {
        let edge = edges[base + k]; let l = link_loads[edge / 2u];
        if edge % 2u == 0u { force += l.force.xyz; torque += l.torque0.xyz; }
        else { force -= l.force.xyz; torque += l.torque1.xyz; }
    }
    if params.relax.w > 0.0 {
        let slot = i * (params.counts.w + 1u);
        for (var k = 1u; k <= (pairs[slot] & 255u); k++) {
            let j = pairs[slot + k];
            let t = touch(min(i, j), max(i, j), cells[i].more.x + cells[j].more.x, vec3<f32>(0.0), false);
            if !t.on { continue; }
            if i < j { force += t.force; torque += cross(t.arm0, t.force); }
            else { force -= t.force; torque -= cross(t.arm1, t.force); }
        }
    }
    if params.ground.y > 0.0 {
        let axis = half_axis(i); let radius = cells[i].inverse1.w;
        let stiffness = params.contact.x / (2.0 * w); let damping = params.contact.y / (2.0 * w);
        for (var side = 0u; side < 2u; side++) {
            let ball = select(-axis, axis, side == 1u);
            let depth = params.ground.x + radius - s.center.y - ball.y;
            var moved = vec2<f32>(0.0);
            if depth > 0.0 {
                let arm = ball - vec3<f32>(0.0, radius - 0.5 * depth, 0.0);
                let velocity = states[i].velocity.xyz + cross(states[i].omega.xyz, arm);
                let push = max(stiffness * depth - damping * velocity.y, 0.0) * kept(velocity.y);
                moved = select(s.slip.xy, s.slip.zw, side == 1u) + velocity.xz * dt;
                var drag = moved * stiffness + velocity.xz * damping;
                let limit = params.ground.z * push; let size = length(drag);
                if size > limit { drag *= limit / size; moved *= limit / size; }
                let contact = vec3<f32>(-drag.x, push, -drag.y);
                force += contact; torque += cross(arm, contact);
                let brake = states[i].omega.xyz * (damping * radius * radius);
                let hold = params.ground.w * radius * push;
                torque -= brake * (hold / max(max(length(brake), hold), 1e-30));
            }
            if side == 0u { s.slip = vec4<f32>(moved, s.slip.zw); }
            else { s.slip = vec4<f32>(s.slip.xy, moved); }
        }
    }
    s.velocity = vec4<f32>(s.velocity.xyz + force * (w * dt), s.velocity.w);
    let center = grow(s.center, s.center_low, vec4<f32>(s.velocity.xyz * dt, 0.0));
    s.center = center.high; s.center_low = center.low;
    s.momentum = vec4<f32>(s.momentum.xyz + torque * dt, 0.0);
    let turn = spin(i, s.rotation, s.momentum.xyz) * (0.5 * dt);
    let q = s.rotation;
    let stretch = 0.5 * (1.0 - dot(q, q)) - dot(q, s.rotation_low) - 0.5 * dot(turn, turn);
    let rotation = grow(q, s.rotation_low, mul(vec4<f32>(turn, 0.0), q) + q * stretch);
    s.rotation = rotation.high; s.rotation_low = rotation.low;
    s.omega = vec4<f32>(spin(i, s.rotation, s.momentum.xyz), 0.0);
    if !finite3(s.center.xyz) || !finite3(s.omega.xyz) { atomicOr(&status[0], 1u); }
    // Bits of positive floats sort like the floats.
    let speed = bitcast<u32>(length(s.velocity.xyz));
    if speed > atomicLoad(&status[2]) { atomicMax(&status[2], speed); }
    next[i] = s;
}

// Take all motion out of the cells, for coming to rest under a load.
@compute @workgroup_size(64)
fn halt(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.counts.x { return; }
    var s = states[id.x];
    s.velocity = vec4<f32>(0.0, 0.0, 0.0, s.velocity.w); s.momentum = vec4<f32>(0.0); s.omega = vec4<f32>(0.0);
    next[id.x] = s;
}

fn box_of(p: vec3<f32>) -> vec3<i32> { return vec3<i32>(floor(p / params.contact.z)); }
fn bucket(c: vec3<i32>) -> u32 {
    let h = bitcast<vec3<u32>>(c) * vec3<u32>(73856093u, 19349663u, 83492791u);
    let x = h.x ^ h.y ^ h.z;
    return (x ^ (x >> 15u)) & params.counts.z;
}

@compute @workgroup_size(64)
fn clear_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x <= params.counts.z { atomicStore(&grid[id.x], END); }
}

@compute @workgroup_size(64)
fn fill_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.counts.x { return; }
    let before = atomicExchange(&grid[bucket(box_of(states[i].center.xyz))], i);
    atomicStore(&grid[params.counts.z + 1u + i], before);
}

fn joined(a: u32, b: u32) -> bool {
    for (var k = edges[a]; k < edges[a + 1u]; k++) {
        let edge = edges[params.counts.x + 1u + k]; let c = links[edge / 2u].cells;
        if select(c.x, c.y, edge % 2u == 0u) == b { return true; }
    }
    return false;
}

fn rim_speed(i: u32) -> f32 {
    return length(states[i].omega.xyz) * (cells[i].inverse2.w + cells[i].inverse1.w);
}

// 0 for two cells that cannot touch before the next search, 1 for two that may, 2 for two so close
// that they count as a crowd.
fn near(i: u32, other: u32, touching: f32, u: vec3<f32>) -> u32 {
    let speed = distance(states[i].velocity.xyz, states[other].velocity.xyz) + rim_speed(i) + rim_speed(other);
    let margin = 0.15 * min(cells[i].inverse1.w, cells[other].inverse1.w);
    // One cell may be stopped while the other goes on, or be hit and then move like the fast.
    let alone = max(max(length(states[i].velocity.xyz), length(states[other].velocity.xyz)), params.more.z);
    let reach = touching + 1.5 * speed * params.contact.w + margin;
    let far = reach + max(alone * params.contact.w - margin, 0.0);
    let gap = between(i, other); let v = half_axis(other); let st = closest(gap, u, v);
    let distance = length(gap + v * st.y - u * st.x);
    return select(select(0u, 1u, distance < far), 2u, distance < reach);
}

// Note a contact deeper than any before that the last search did not list: micrometres in the high
// half, centimetres per second in the low half.
fn note_missed(i: u32, other: u32, touching: f32, u: vec3<f32>) {
    let slot = i * (params.counts.w + 1u); let listed = min(pairs[slot] & 255u, params.counts.w);
    for (var k = 1u; k <= listed; k++) { if pairs[slot + k] == other { return; } }
    let gap = between(i, other); let v = half_axis(other); let st = closest(gap, u, v);
    let depth = touching - length(gap + v * st.y - u * st.x);
    if depth <= 0.0 { return; }
    let speed = distance(states[i].velocity.xyz, states[other].velocity.xyz);
    atomicMax(&status[3], (u32(min(depth * 1e6, 65535.0)) << 16u) | u32(min(speed * 100.0, 65535.0)));
}

@compute @workgroup_size(64)
fn find_pairs(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.counts.x { return; }
    let most = params.counts.w; let slot = i * (most + 1u);
    let home = box_of(states[i].center.xyz); let u = half_axis(i);
    var found: array<u32, 48>; var count = 0u; var listed = 0u; var seen = 0u;
    for (var n = 0; n < 27; n++) {
        let place = home + vec3<i32>(n % 3 - 1, (n / 3) % 3 - 1, n / 9 - 1);
        var j = atomicLoad(&grid[bucket(place)]);
        while j != END {
            let other = j; j = atomicLoad(&grid[params.counts.z + 1u + j]);
            if other == i || inverse_mass(i) + inverse_mass(other) == 0.0
                || any(box_of(states[other].center.xyz) != place) { continue; }
            let close = near(i, other, cells[i].more.x + cells[other].more.x, u);
            if close == 0u || joined(i, other) { continue; }
            if params.more.y > 0.0 && i < other { note_missed(i, other, cells[i].more.x + cells[other].more.x, u); }
            seen += close / 2u; listed++;
            var at = min(count, most - 1u);
            if count == most && found[at] < other { continue; }
            while at > 0u && found[at - 1u] > other { found[at] = found[at - 1u]; at--; }
            found[at] = other; count = min(count + 1u, most);
        }
    }
    atomicMax(&status[1], listed);
    for (var k = edges[i]; k < edges[i + 1u]; k++) {
        let edge = edges[params.counts.x + 1u + k]; let link = links[edge / 2u];
        let other = select(link.cells.x, link.cells.y, edge % 2u == 0u);
        if link_states[edge / 2u].slip.w >= 1.0 && near(i, other, link.anchor1.w, u) == 2u { seen++; }
    }
    pairs[slot] = count + (seen << 8u);
    for (var k = 0u; k < count; k++) { pairs[slot + 1u + k] = found[k]; }
}
