
// ---- thin blades ------------------------------------------------------------

// A thin box holds the sand on either face apart although it is thinner than a
// cell. Marks: up to four per grain, 16 bits each, `2 (index + 1) + side`, in the
// free words behind the first two columns of the affine matrix. A word with a mark
// has the bit `MARKED`, which makes it an ordinary number; no mark is zero.
const MARKS: u32 = 4u;
const NO_BLADE: u32 = 4u;
const MARKED: u32 = 0x20000000u;

struct Blade {
    index: u32,
    axis: u32,
    side: f32,
    friction: f32,
    centre: vec3<f32>,
    half: vec3<f32>,
    q: vec4<f32>,
    velocity: vec3<f32>,
    omega: vec3<f32>,
}

struct Blades {
    count: u32,
    at: array<Blade, 4>,
}

fn side_of(x: f32) -> f32 {
    return select(-1.0, 1.0, x >= 0.0);
}

// collider `i` after moving for `ahead` from the start of this substep
fn thin_blade(i: u32, side: f32, ahead: f32) -> Blade {
    let col = colliders[i];
    let t = select(P.time, 0.0, col.angular.w > 0.5) + ahead;
    let half = col.dims.xyz;
    var axis = 0u;
    if half.y < half[axis] { axis = 1u; }
    if half.z < half[axis] { axis = 2u; }
    return Blade(
        i,
        axis,
        side,
        col.linear_friction.w,
        col.position_kind.xyz + col.linear_friction.xyz * t,
        half,
        quat_mul(spin(col.angular.xyz, t), col.rotation),
        col.linear_friction.xyz,
        col.angular.xyz,
    );
}

fn blade_local(b: Blade, x: vec3<f32>) -> vec3<f32> {
    return quat_rotate(vec4<f32>(-b.q.xyz, b.q.w), x - b.centre);
}

// whether the local point lies over a face, short of the edges
fn over_face(b: Blade, l: vec3<f32>) -> bool {
    var inside = abs(l) <= b.half;
    inside[b.axis] = true;
    return all(inside);
}

fn blade_normal(b: Blade, side: f32) -> vec3<f32> {
    var n = vec3<f32>(0.0);
    n[b.axis] = side;
    return quat_rotate(b.q, n);
}

fn blade_velocity(b: Blade, x: vec3<f32>) -> vec3<f32> {
    return b.velocity + cross(b.omega, x - b.centre);
}

fn mark_at(marks: vec2<u32>, k: u32) -> u32 {
    return (marks[k / 2u] >> (16u * (k % 2u))) & 0x1fffu;
}

fn marks_of(p: u32) -> vec2<u32> {
    return bitcast<vec2<u32>>(vec2<f32>(pc_words[3u * p].w, pc_words[3u * p + 1u].w));
}

fn affine_of(p: u32) -> mat3x3<f32> {
    return mat3x3<f32>(
        pc_words[3u * p].xyz,
        pc_words[3u * p + 1u].xyz,
        pc_words[3u * p + 2u].xyz,
    );
}

// marks of a grain at `x` that carried `old`: over a face a mark stays, past an
// edge the side is read anew; the nearest four blades within the stencil count
fn mark_blades(old: vec2<u32>, x: vec3<f32>) -> vec2<u32> {
    var bits = vec4<u32>(0u);
    var away = vec4<f32>(1e30);
    for (var i = 0u; i < P.colliders; i++) {
        if colliders[i].dims.w < 0.5 { continue; }
        let b = thin_blade(i, 1.0, 0.0);
        let l = blade_local(b, x);
        if any(abs(l) > b.half + 2.6 * P.dx) { continue; }
        var side = u32(l[b.axis] >= 0.0);
        if over_face(b, l) {
            for (var k = 0u; k < MARKS; k++) {
                let m = mark_at(old, k);
                if m >> 1u == i + 1u { side = m & 1u; }
            }
        }
        var d = abs(l[b.axis]);
        var m = 2u * (i + 1u) + side;
        for (var k = 0u; k < MARKS; k++) {
            if d < away[k] {
                let d1 = away[k];
                let m1 = bits[k];
                away[k] = d;
                bits[k] = m;
                d = d1;
                m = m1;
            }
        }
    }
    let words = vec2<u32>(bits.x | (bits.y << 16u), bits.z | (bits.w << 16u));
    return select(vec2<u32>(0u), words | vec2<u32>(MARKED), words != vec2<u32>(0u));
}

fn blades_of(marks: vec2<u32>) -> Blades {
    var out: Blades;
    out.count = 0u;
    for (var k = 0u; k < MARKS; k++) {
        let m = mark_at(marks, k);
        if m == 0u { break; }
        out.at[k] = thin_blade((m >> 1u) - 1u, select(-1.0, 1.0, (m & 1u) == 1u), 0.0);
        out.count = k + 1u;
    }
    return out;
}

// the nearest blade that parts a grid node at `x` from the grain
fn cut_by(blades: ptr<function, Blades>, x: vec3<f32>) -> u32 {
    var found = NO_BLADE;
    var nearest = 1e30;
    for (var k = 0u; k < (*blades).count; k++) {
        let b = (*blades).at[k];
        let l = blade_local(b, x);
        let d = abs(l[b.axis]);
        if d < nearest && side_of(l[b.axis]) != b.side && over_face(b, l) {
            nearest = d;
            found = k;
        }
    }
    return found;
}

// a grain that moved from `start` to `end` through its blade, back on its face
fn put_back(b: Blade, start: vec3<f32>, end: vec3<f32>) -> vec3<f32> {
    let after = thin_blade(b.index, b.side, P.dt);
    let l0 = blade_local(b, start);
    var l1 = blade_local(after, end);
    let d0 = b.side * l0[b.axis];
    let d1 = b.side * l1[b.axis];
    if d1 >= b.half[b.axis] { return end; }
    var crossing = l1;
    if d0 > 0.0 && d1 < 0.0 { crossing = mix(l0, l1, d0 / (d0 - d1)); }
    if !over_face(b, crossing) { return end; }
    l1[b.axis] = b.side * b.half[b.axis];
    return quat_rotate(after.q, l1) + after.centre;
}

fn blade_wrench(i: u32, impulse: vec3<f32>, torque: vec3<f32>) {
    let o = 8u * i;
    wrench_add(o, impulse.x);
    wrench_add(o + 1u, impulse.y);
    wrench_add(o + 2u, impulse.z);
    wrench_add(o + 4u, torque.x);
    wrench_add(o + 5u, torque.y);
    wrench_add(o + 6u, torque.z);
}
