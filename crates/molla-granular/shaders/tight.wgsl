
// ---- grains inside tight bodies -------------------------------------------

// a grain inside a tight body: the body's place in the list plus one, zero for none; the outward
// normal, in the body's frame, of the face it came in by; and how far it is below that face
struct Sunk {
    body: u32,
    normal: vec3<f32>,
    depth: f32,
}

// body and normal as one whole number below 2^23, the normal by its place on the octahedron
fn sunk_word(s: Sunk) -> f32 {
    let n = s.normal / (abs(s.normal.x) + abs(s.normal.y) + abs(s.normal.z));
    let corner = select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xy >= vec2<f32>(0.0));
    let o = select((1.0 - abs(n.yx)) * corner, n.xy, n.z >= 0.0);
    let u = vec2<u32>(round(o * 127.0) + 127.0);
    return f32(65536u * s.body + 256u * u.y + u.x);
}

fn sunk_of(p: u32) -> Sunk {
    let word = u32(pc_words[3u * p + 1u].w);
    let o = (vec2<f32>(f32(word & 255u), f32((word >> 8u) & 255u)) - 127.0) / 127.0;
    var n = vec3<f32>(o, 1.0 - abs(o.x) - abs(o.y));
    if n.z < 0.0 {
        let corner = select(vec2<f32>(-1.0), vec2<f32>(1.0), o >= vec2<f32>(0.0));
        n = vec3<f32>((1.0 - abs(o.yx)) * corner, n.z);
    }
    return Sunk(word >> 16u, normalize(n), pc_words[3u * p].w);
}

fn time_in(col: Collider) -> f32 {
    return select(P.time, 0.0, col.angular.w > 0.5);
}

fn into_body(col: Collider, t: f32, x: vec3<f32>) -> vec3<f32> {
    let q = quat_mul(spin(col.angular.xyz, t), col.rotation);
    return quat_rotate(vec4<f32>(-q.xyz, q.w), x - col.position_kind.xyz - col.linear_friction.xyz * t);
}

fn across(n: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(n * n.x, n * n.y, n * n.z);
}

// the speed of a grain deeper into its body is taken down the more the nearer it is to the depth
// it may reach, and the body gets what it loses; `pressed` is what that adds to the velocity
// gradient `c` around the grain
fn slow(
    s: Sunk,
    x: vec3<f32>,
    v: vec3<f32>,
    mass: f32,
    c: mat3x3<f32>,
    pressed: ptr<function, mat3x3<f32>>,
) -> vec3<f32> {
    if s.body == 0u || s.body > P.colliders { return v; }
    let i = s.body - 1u;
    let col = colliders[i];
    if col.dims.w <= 0.0 { return v; }
    let t = time_in(col);
    let n = quat_rotate(quat_mul(spin(col.angular.xyz, t), col.rotation), s.normal);
    let arm = x - col.position_kind.xyz - col.linear_friction.xyz * t;
    let vb = col.linear_friction.xyz + cross(col.angular.xyz, arm);
    let deeper = dot(vb - v, n);
    if deeper <= 0.0 { return v; }
    let share = clamp(s.depth / col.dims.w, 0.0, 1.0);
    *pressed = across(n) * (-share * dot(n, c * n));
    let taken = n * deeper * share;
    let impulse = -mass * taken;
    let torque = cross(arm, impulse);
    for (var a = 0u; a < 3u; a++) {
        wrench_add(8u * i + a, impulse[a]);
        wrench_add(8u * i + 4u + a, torque[a]);
    }
    return v + taken;
}

// while the grains around, by the volume they record, would take `full` times the space there is,
// a grain in a body is pressed together across its face at the pace at which the body moves by a cell;
// it sets in over the first tenth of the depth, so that a grain that crosses the face gets no kick
fn settle(s: Sunk, full: f32, x: vec3<f32>) -> mat3x3<f32> {
    let none = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    if s.body > P.colliders || full <= 1.0 { return none; }
    let col = colliders[s.body - 1u];
    if col.dims.w <= 0.0 { return none; }
    let t = time_in(col);
    let n = quat_rotate(quat_mul(spin(col.angular.xyz, t), col.rotation), s.normal);
    let arm = x - col.position_kind.xyz - col.linear_friction.xyz * t;
    let speed = length(col.linear_friction.xyz + cross(col.angular.xyz, arm));
    let onset = min(10.0 * s.depth / col.dims.w, 1.0);
    return across(n) * (-speed * P.inv_dx * log(full) * onset);
}

// the tight body a grain that moved from `start` to `end` is in now; it belongs to the face its
// start lay beyond, so that one near an edge does not count as come in by the edge
fn sink(old: Sunk, start: vec3<f32>, end: vec3<f32>) -> Sunk {
    for (var i = 0u; i < P.colliders; i++) {
        if colliders[i].dims.w <= 0.0 { continue; }
        let col = colliders[i];
        let kind = u32(col.position_kind.w + 0.5);
        let d = col.dims.xyz;
        let t = time_in(col);
        let b = into_body(col, t + P.dt, end);
        let s = local_surface(kind, d, b);
        if s.distance >= 0.0 { continue; }
        let a = into_body(col, t, start);
        var n = s.normal;
        var depth = -s.distance;
        if old.body == i + 1u {
            n = old.normal;
            depth = old.depth - dot(b - a, n);
        } else if kind == 2u {
            let q = abs(a) - d;
            let axis = select(select(0, 1, q.y >= q.x), 2, q.z >= max(q.x, q.y));
            n = vec3<f32>(0.0);
            n[axis] = select(-1.0, 1.0, a[axis] >= 0.0);
            depth = d[axis] - dot(b, n);
        } else if kind == 4u && abs(a.y) - d.y >= length(a.xz) - d.x {
            n = vec3<f32>(0.0, select(-1.0, 1.0, a.y >= 0.0), 0.0);
            depth = d.y - dot(b, n);
        }
        if depth > 0.0 { return Sunk(i + 1u, n, depth); }
    }
    return Sunk(0u, vec3<f32>(0.0, 0.0, 1.0), 0.0);
}
