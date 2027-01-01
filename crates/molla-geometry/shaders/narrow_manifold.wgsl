// Device contact manifolds: supporting features of both cores clipped
// against each other along a separating face normal when one qualifies,
// the witness added where `feature_contacts` allows, or the edge contact
// of a feature edge pair that separates the pair better, and the result
// reduced to at most four points. Mirrors `manifold.rs`.

const MANIFOLD_POINTS: u32 = 4u;
const RAW_POINTS: u32 = 24u;
const CLIP_POINTS: u32 = 16u;
const FEATURE_SPLIT: f32 = 0.70710678;
const MANIFOLD_EPS: f32 = 7.6293945e-6;
// Separation margin, as a fraction of the smaller shape's size, within which
// two axes separate a pair equally well: B's face must beat A's by more to
// give the manifold normal, and a face within it of `n` replaces `n`: 1 mm
// on a 1 m box.
const FACE_TIE: f32 = 1e-3;
// Points of a pair closer than this share of its smaller shape's size are one
// contact when the sine between their normals is at most COPY_SINE.
const COPY: f32 = 1e-4;
const COPY_SINE: f32 = 4.5e-5;
// Depth, as a fraction of the pair's size, that a face axis must save over
// the current normal to replace it.
const FACE_PASS: f32 = 1e-5;
// Sine between two edges below which their cross product gives way to the
// offset between them as their separating axis.
const EDGE_CROSS_FLOOR: f32 = 1e-5;

@group(2) @binding(1) var<storage, read_write> manifold_points: array<f32>;
@group(2) @binding(2) var<storage, read_write> manifold_counts: array<atomic<u32>>;

struct Feature { p: array<vec3<f32>, 8>, count: u32 }

var<private> raw_a: array<vec3<f32>, RAW_POINTS>;
var<private> raw_n: array<vec3<f32>, RAW_POINTS>;
var<private> raw_sep: array<f32, RAW_POINTS>;
var<private> raw_count: u32;
var<private> clip_poly: array<vec3<f32>, CLIP_POINTS>;
var<private> clip_next: array<vec3<f32>, CLIP_POINTS>;
var<private> clip_count: u32;

fn push_contact(point_a: vec3<f32>, normal: vec3<f32>, separation: f32) {
    if (raw_count >= RAW_POINTS) { return; }
    raw_a[raw_count] = point_a;
    raw_n[raw_count] = normal;
    raw_sep[raw_count] = separation;
    raw_count += 1u;
}

// Raise the raw points together until the deepest separation is `depth`,
// when it is deeper, and drop the points that end beyond `max_dist`.
fn lift_contacts(depth: f32, max_dist: f32) {
    let lift = depth - deepest_raw();
    if (!(lift > 0.0)) { return; }
    var kept = 0u;
    for (var j = 0u; j < raw_count; j += 1u) {
        let separation = raw_sep[j] + lift;
        if (separation <= max_dist) {
            raw_a[kept] = raw_a[j];
            raw_n[kept] = raw_n[j];
            raw_sep[kept] = separation;
            kept += 1u;
        }
    }
    raw_count = kept;
}

fn raw_mid(j: u32) -> vec3<f32> {
    return (raw_a[j] + (raw_a[j] + raw_n[j] * raw_sep[j])) * 0.5;
}

fn deepest_raw() -> f32 {
    var deepest = 3.4028234e38;
    for (var j = 0u; j < raw_count; j += 1u) { deepest = min(deepest, raw_sep[j]); }
    return deepest;
}

fn core_radius(kind: u32, data: vec3<f32>) -> f32 {
    if (kind == KIND_SPHERE) { return data.x; }
    if (kind == KIND_CAPSULE) { return data.y; }
    return 0.0;
}

fn core_support(kind: u32, data: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    if (kind == KIND_SPHERE) { return vec3<f32>(0.0); }
    if (kind == KIND_CAPSULE) { return vec3<f32>(0.0, select(-data.x, data.x, d.y > 0.0), 0.0); }
    if (kind == KIND_ELLIPSOID) {
        let scale = max(data.x, max(data.y, data.z));
        if (!(scale > 0.0)) { return vec3<f32>(0.0); }
        let weighted = (data / scale) * d;
        let norm = length(weighted);
        if (!(norm > 0.0)) { return vec3<f32>(data.x, 0.0, 0.0); }
        return data * (weighted / norm);
    }
    return local_support(kind, data, d);
}

fn point_feature(p: vec3<f32>) -> Feature {
    var f: Feature;
    f.p[0] = p;
    f.count = 1u;
    return f;
}

fn pair_feature(p: vec3<f32>, q: vec3<f32>) -> Feature {
    var f: Feature;
    f.p[0] = p;
    f.p[1] = q;
    f.count = 2u;
    return f;
}

fn disk_feature(radius: f32, y: f32) -> Feature {
    var f: Feature;
    for (var k = 0u; k < 8u; k += 1u) {
        let angle = f32(k) * 0.78539816;
        f.p[k] = vec3<f32>(radius * cos(angle), y, radius * sin(angle));
    }
    f.count = 8u;
    return f;
}

fn unit_or_zero(v: vec3<f32>) -> vec3<f32> {
    let scale = max(abs(v.x), max(abs(v.y), abs(v.z)));
    if (!(scale > 0.0) || scale > 3.4028234e38) { return vec3<f32>(0.0); }
    let scaled = v / scale;
    return scaled / length(scaled);
}

// Supporting feature of a core in its local frame along unit `d`.
fn local_feature(kind: u32, data: vec3<f32>, d: vec3<f32>) -> Feature {
    if (kind == KIND_SPHERE) { return point_feature(vec3<f32>(0.0)); }
    if (kind == KIND_CAPSULE) {
        let a = vec3<f32>(0.0, -data.x, 0.0);
        let b = vec3<f32>(0.0, data.x, 0.0);
        if (!(data.x > 0.0) || abs(d.y) > FEATURE_SPLIT) { return point_feature(select(a, b, d.y > 0.0)); }
        return pair_feature(a, b);
    }
    if (kind == KIND_BOX) {
        let m = abs(d);
        var k = 2u;
        var u = 0u;
        var v = 1u;
        if (m.x >= m.y && m.x >= m.z) {
            k = 0u; u = 1u; v = 2u;
        } else if (m.y >= m.z) {
            k = 1u; u = 2u; v = 0u;
        }
        var axes = array<vec3<f32>, 3>(
            vec3<f32>(data.x, 0.0, 0.0), vec3<f32>(0.0, data.y, 0.0), vec3<f32>(0.0, 0.0, data.z));
        var dir = d;
        let centre = axes[k] * select(-1.0, 1.0, dir[k] >= 0.0);
        var su = array<f32, 4>(-1.0, 1.0, 1.0, -1.0);
        var sv = array<f32, 4>(-1.0, -1.0, 1.0, 1.0);
        var f: Feature;
        for (var c = 0u; c < 4u; c += 1u) {
            f.p[c] = centre + axes[u] * su[c] + axes[v] * sv[c];
        }
        f.count = 4u;
        return f;
    }
    return curved_feature(kind, data, d);
}

fn curved_feature(kind: u32, data: vec3<f32>, d: vec3<f32>) -> Feature {
    if (kind == KIND_CYLINDER) {
        let radial = vec3<f32>(d.x, 0.0, d.z);
        if (abs(d.y) > FEATURE_SPLIT || all(radial == vec3<f32>(0.0))) {
            return disk_feature(data.y, data.x * select(-1.0, 1.0, d.y >= 0.0));
        }
        let rim = unit_or_zero(radial) * data.y;
        return pair_feature(rim + vec3<f32>(0.0, data.x, 0.0), rim - vec3<f32>(0.0, data.x, 0.0));
    }
    if (kind == KIND_CONE) {
        let radial = unit_or_zero(vec3<f32>(d.x, 0.0, d.z));
        let side = unit_or_zero(radial * (2.0 * data.x) + vec3<f32>(0.0, data.y, 0.0));
        let apex = vec3<f32>(0.0, data.x, 0.0);
        if (-d.y >= dot(d, side) || all(radial == vec3<f32>(0.0))) {
            if (d.y < 0.0) { return disk_feature(data.y, -data.x); }
            return point_feature(apex);
        }
        return pair_feature(apex, radial * data.y - apex);
    }
    return point_feature(core_support(kind, data, d));
}

// Supporting feature of `shape`'s core along unit world `n`, in the frame
// `(p - origin) / scale`.
fn framed_feature(shape: u32, n: vec3<f32>, origin: vec3<f32>, scale: f32) -> Feature {
    let xf = world_xf_of(shape);
    let local = local_feature(shape_geom_kind[shape], shape_geom_data[shape].xyz,
        quat_rotate(quat_conj(xf.rotation), n));
    var f = local;
    for (var k = 0u; k < local.count; k += 1u) {
        f.p[k] = ((xf.position.xyz - origin) + quat_rotate(xf.rotation, local.p[k])) / scale;
    }
    return f;
}

fn polygon_normal(f: Feature, toward: vec3<f32>) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    var g = f;
    for (var k = 0u; k < g.count; k += 1u) {
        sum += cross(g.p[k] - g.p[0], g.p[(k + 1u) % g.count] - g.p[0]);
    }
    let normal = unit_or_zero(sum);
    if (all(normal == vec3<f32>(0.0))) { return toward; }
    return select(normal, -normal, dot(normal, toward) < 0.0);
}

// Where the segment from `a` to `b`, at the signed distances `da` and `db` from a
// plane, meets the plane, or its end nearer to the plane when both lie on one side.
fn plane_crossing(a: vec3<f32>, b: vec3<f32>, da: f32, db: f32) -> vec3<f32> {
    return a + (b - a) * clamp(da / (da - db), 0.0, 1.0);
}

fn clip_segment_step(p: vec3<f32>, side: vec3<f32>, tolerance: f32) {
    let a = clip_poly[0];
    let b = clip_poly[1];
    let da = dot(a - p, side);
    let db = dot(b - p, side);
    let keep_a = da >= -tolerance;
    let keep_b = db >= -tolerance;
    if (keep_a && keep_b) { return; }
    if (!keep_a && !keep_b) { clip_count = 0u; return; }
    let cut = plane_crossing(a, b, da, db);
    if (keep_a) { clip_poly[1] = cut; } else { clip_poly[0] = cut; }
}

fn clip_polygon_step(p: vec3<f32>, side: vec3<f32>, tolerance: f32) {
    var out = 0u;
    var prev = clip_poly[clip_count - 1u];
    var prev_d = dot(prev - p, side);
    for (var k = 0u; k < clip_count; k += 1u) {
        let cur = clip_poly[k];
        let cur_d = dot(cur - p, side);
        if (cur_d >= -tolerance) {
            if (prev_d < -tolerance && out < CLIP_POINTS) {
                clip_next[out] = plane_crossing(prev, cur, prev_d, cur_d);
                out += 1u;
            }
            if (out < CLIP_POINTS) {
                clip_next[out] = cur;
                out += 1u;
            }
        } else if (prev_d >= -tolerance && out < CLIP_POINTS) {
            clip_next[out] = plane_crossing(prev, cur, prev_d, cur_d);
            out += 1u;
        }
        prev = cur;
        prev_d = cur_d;
    }
    for (var k = 0u; k < out; k += 1u) { clip_poly[k] = clip_next[k]; }
    clip_count = out;
}

// Part of `subject` inside the prism swept by `clip` along `n`, left in
// `clip_poly[..clip_count]`.
fn clip_to_prism(subject: Feature, clip: Feature, n: vec3<f32>) {
    var c = clip;
    var centre = vec3<f32>(0.0);
    for (var k = 0u; k < c.count; k += 1u) { centre += c.p[k]; }
    centre /= f32(c.count);
    var size = 0.0;
    for (var k = 0u; k < c.count; k += 1u) { size = max(size, length(c.p[k] - centre)); }
    let tolerance = MANIFOLD_EPS * size;
    var s = subject;
    for (var k = 0u; k < s.count; k += 1u) { clip_poly[k] = s.p[k]; }
    clip_count = s.count;
    for (var k = 0u; k < c.count; k += 1u) {
        let p = c.p[k];
        let q = c.p[(k + 1u) % c.count];
        var side = unit_or_zero(cross(q - p, n));
        if (all(side == vec3<f32>(0.0))) { continue; }
        if (dot(centre - p, side) < 0.0) { side = -side; }
        if (clip_count == 2u) { clip_segment_step(p, side, tolerance); }
        else { clip_polygon_step(p, side, tolerance); }
        if (clip_count == 0u) { break; }
    }
}

fn clip_against(incident: Feature, reference: Feature, reference_normal: vec3<f32>, n: vec3<f32>,
    ra: f32, rb: f32, max_dist: f32, incident_is_a: bool) {
    let along = dot(n, reference_normal);
    if (abs(along) < 1e-6) { return; }
    var r = reference;
    let origin = r.p[0];
    clip_to_prism(incident, reference, n);
    for (var k = 0u; k < clip_count; k += 1u) {
        let q = clip_poly[k];
        let t = dot(q - origin, reference_normal) / along;
        var core_a = q - n * t;
        var gap = t;
        if (incident_is_a) {
            core_a = q;
            gap = -t;
        }
        let separation = gap - ra - rb;
        if (separation <= max_dist) { push_contact(core_a + n * ra, n, separation); }
    }
}

// Radius of the round side of a framed cylinder core, that of a cone halfway up, 0 for other
// cores.
fn side_radius(c: Core) -> f32 {
    if (c.kind == KIND_CONE) { return 0.5 * c.data.y * length(vec2<f32>(0.5 * c.data.y / c.data.x, 1.0)); }
    return select(0.0, c.data.y, c.kind == KIND_CYLINDER);
}

// Radius of the round side of a framed core beside `p`.
fn radius_beside(c: Core, p: vec3<f32>) -> f32 {
    if (c.kind != KIND_CONE) { return side_radius(c); }
    let height = dot(p - c.position, quat_rotate(c.rotation, vec3<f32>(0.0, 1.0, 0.0)));
    return side_radius(c) * max(1.0 - height / c.data.x, 0.0);
}

// Surface of a round body met along a direction: the way to it, how far that place lies past a
// flat cap, along the axis, and how far the body reaches back from it.
struct RoundExit { way: f32, past: vec3<f32>, room: f32, hit: bool }
// A place along two round sides: the surface of A, the gap to that of B, the step back from a
// flat cap, and how far each body reaches back from its surface.
struct SideEnd { point: vec3<f32>, separation: f32, back: f32, rooms: vec2<f32>, hit: bool }
// Where the sides come nearest, and the sum of the depths of the ends, -1 without an overlap.
struct SideLine { lowest: SideEnd, held: f32 }

// Way along `n` from `w` to where a circle or sphere of radius `r` about the origin ends.
fn leave_round(w: vec3<f32>, n: vec3<f32>, r: f32) -> vec3<f32> {
    return leave_quadric(dot(n, n), dot(w, n), dot(w, w) - r * r);
}

// The place where `square * t^2 + 2 * along * t + over` rises through zero, 1 if there is
// one, and the way it was below zero before.
fn leave_quadric(square: f32, along: f32, over: f32) -> vec3<f32> {
    let inside = along * along - square * over;
    if (inside < 0.0 || square <= 0.0) { return vec3<f32>(0.0); }
    let root = sqrt(inside);
    if (along > 0.0) { return vec3<f32>(-over / (along + root), 1.0, 2.0 * root / square); }
    return vec3<f32>((root - along) / square, 1.0, 2.0 * root / square);
}

// The surface of a framed round body along unit `n` from `p`. The body is a cone core, a cylinder core with its
// edges rounded by `grow`, or the segment `f` grown by it; without a radius it ends at `p`.
fn round_exit(c: Core, f: Feature, grow: f32, p: vec3<f32>, n: vec3<f32>) -> RoundExit {
    let cone = c.kind == KIND_CONE;
    var centre = c.position;
    var axis = vec3<f32>(0.0, 1.0, 0.0);
    var half_length = c.data.x;
    let rim = select(0.0, c.data.y, c.kind == KIND_CYLINDER);
    if (cone || rim > 0.0) {
        axis = quat_rotate(c.rotation, axis);
    } else if (grow > 0.0) {
        let along = f.p[1] - f.p[0];
        half_length = 0.5 * length(along);
        centre = 0.5 * (f.p[0] + f.p[1]);
        axis = along / (2.0 * half_length);
    } else {
        return RoundExit(0.0, vec3<f32>(0.0), 0.0, true);
    }
    let w = p - centre;
    let height = dot(w, axis);
    let rise = dot(n, axis);
    let out = w - axis * height;
    let aside = n - axis * rise;
    var side = leave_round(out, aside, rim + grow);
    if (cone) {
        let taper = 0.5 * c.data.y / c.data.x;
        let room = half_length - height;
        if (max(room, length(out)) <= 1e-6 * half_length) { return RoundExit(0.0, vec3<f32>(0.0), 0.0, true); }
        side = leave_quadric(dot(aside, aside) - taper * taper * rise * rise,
            dot(out, aside) + taper * taper * room * rise, dot(out, out) - taper * taper * room * room);
    }
    if (side.y == 0.0) { return RoundExit(0.0, vec3<f32>(0.0), 0.0, false); }
    let past = height + side.x * rise;
    let over = abs(past) - half_length;
    var room = side.z;
    if (grow > 0.0) {
        room = grow;
    } else if (rise != 0.0) {
        room = min(room, (clamp(past, -half_length, half_length) + select(-half_length, half_length, rise > 0.0)) / rise);
    }
    if (over <= 0.0) { return RoundExit(side.x, vec3<f32>(0.0), room, true); }
    let end = select(-half_length, half_length, past > 0.0);
    if (grow > 0.0) {
        for (var k = 0u; k < 4u; k += 1u) {
            let there = w + n * side.x;
            side = leave_round(w - axis * end - unit_or_zero(there - axis * dot(there, axis)) * rim, n, grow);
            if (side.y == 0.0 || rim == 0.0) { break; }
        }
        return RoundExit(side.x, vec3<f32>(0.0), room, side.y > 0.0);
    }
    return RoundExit(side.x, axis * select(-over, over, past > 0.0), room, true);
}

// The point of A for a contact at `end` that carries only `separation`: both surfaces draw back
// alike, neither farther than its body reaches.
fn shared_point(end: SideEnd, n: vec3<f32>, separation: f32) -> vec3<f32> {
    let way = separation - end.separation;
    let least = way - end.rooms.y;
    let half_way = 0.5 * way;
    let drawn = 0.5 * (min(max(half_way, least), end.rooms.x) + max(min(half_way, end.rooms.x), least));
    return end.point - n * drawn;
}

// Change of a place moving by `pace` that takes it back by `past`.
fn way_back(past: vec3<f32>, pace: vec3<f32>) -> f32 {
    let square = dot(past, past);
    let rate = dot(pace, past);
    if (square == 0.0 || rate == 0.0) { return 0.0; }
    return square / rate;
}

// Both surfaces along `n` at the place `qa` of the segment `fa`, with `offset` to the other
// segment. The place between the segments shares the sideways way by the radii and moves by
// `pace` along them.
fn read_side(ca: Core, cb: Core, fa: Feature, fb: Feature, n: vec3<f32>, ra: f32, rb: f32,
    qa: vec3<f32>, offset: vec3<f32>, pace: vec3<f32>) -> SideEnd {
    let round_a = ra + radius_beside(ca, qa);
    let round_b = rb + radius_beside(cb, qa + offset);
    let aside = offset - n * dot(offset, n);
    var share = 0.5;
    if (round_a + round_b > 0.0) { share = round_a / (round_a + round_b); }
    let on_a = qa + aside * share;
    let on_b = qa + offset - aside * (1.0 - share);
    let exit_a = round_exit(ca, fa, ra, on_a, n);
    let exit_b = round_exit(cb, fb, rb, on_b, -n);
    let back_a = way_back(exit_a.past, pace);
    let back_b = way_back(exit_b.past, pace);
    let separation = dot(on_b - on_a, n) - exit_b.way - exit_a.way;
    return SideEnd(on_a + n * exit_a.way, separation, select(back_b, back_a, abs(back_a) > abs(back_b)),
        vec2<f32>(exit_a.room, exit_b.room), exit_a.hit && exit_b.hit);
}

// Where in 0 to `len` the gap `rise * t + |aside + twist * t|^2 / 2r` between two round sides is
// least, for a radius `r` that grows from `round_lo` at the rate `growth`; the middle when it
// is the same everywhere.
fn lowest_side(rise: f32, aside: vec3<f32>, twist: vec3<f32>, round_lo: f32, growth: f32, len: f32) -> f32 {
    let bend = 2.0 * rise * growth + dot(twist, twist);
    let start = 2.0 * round_lo * (rise * round_lo + dot(aside, twist)) - growth * dot(aside, aside);
    if (start == 0.0) { return select(0.5 * len, 0.0, bend > 1e-20 || growth != 0.0); }
    if (!(bend > 1e-20)) { return select(len, 0.0, start > 0.0); }
    let first = round_lo * bend;
    let root = sqrt(max(first * first - growth * bend * start, 0.0));
    return clamp(-start / (first + root), 0.0, len);
}

// Ends of the overlap of two segments lying on round sides, or one on a round side and one
// straight, each read on both surfaces along `n` and moved inwards from a flat cap that it
// would pass. Places on both segments are matched along their mean direction across `n`.
// `bend` is the sum of the side radii.
fn round_side_ends(fa: Feature, fb: Feature, ca: Core, cb: Core, n: vec3<f32>, ra: f32, rb: f32, bend: f32,
    max_dist: f32) -> SideLine {
    var line: SideLine;
    line.held = -1.0;
    let a0 = fa.p[0];
    let b0 = fb.p[0];
    let da = fa.p[1] - a0;
    let db = fb.p[1] - b0;
    let flat_a = da - n * dot(da, n);
    let flat_b = db - n * dot(db, n);
    if (!(dot(flat_a, flat_a) > 0.0 && dot(flat_b, flat_b) > 0.0)) { return line; }
    let unit_a = normalize(flat_a);
    let unit_b = normalize(flat_b);
    let way = unit_a + select(-unit_b, unit_b, dot(unit_a, unit_b) >= 0.0);
    let first = dot(a0 - b0, way) / dot(db, way);
    let slope = dot(da, way) / dot(db, way);
    let start = b0 + db * first - a0;
    let change = db * slope - da;
    let start_aside = start - n * dot(start, n);
    let twist = change - n * dot(change, n);
    let reach = ra + rb + bend;
    let pace = da + twist * ((ra + side_radius(ca)) / reach);
    var lo = 0.0;
    var hi = 1.0;
    if (abs(slope) > 1e-20) {
        let t0 = -first / slope;
        let t1 = (1.0 - first) / slope;
        lo = max(min(t0, t1), lo);
        hi = min(max(t0, t1), hi);
    }
    if (!(hi - lo > 1e-6)) { return line; }
    let round_lo = ra + rb + radius_beside(ca, a0 + da * lo) + radius_beside(cb, b0 + db * (first + slope * lo));
    let round_hi = ra + rb + radius_beside(ca, a0 + da * hi) + radius_beside(cb, b0 + db * (first + slope * hi));
    let growth = (round_hi - round_lo) / (hi - lo);
    let lowest = lo + lowest_side(dot(change, n), start_aside + twist * lo, twist, round_lo, growth, hi - lo);
    line.held = 0.0;
    for (var k = 0u; k < 3u; k += 1u) {
        var t = select(select(lo, hi, k == 1u), lowest, k == 2u);
        var end: SideEnd;
        for (var pass_index = 0u; pass_index < 3u; pass_index += 1u) {
            let qa = a0 + da * t;
            end = read_side(ca, cb, fa, fb, n, ra, rb, qa, b0 + db * clamp(first + slope * t, 0.0, 1.0) - qa, pace);
            if (!end.hit || end.back == 0.0) { break; }
            t = clamp(t - end.back, lo, hi);
        }
        if (k == 2u) {
            line.lowest = end;
        } else if (end.hit && end.separation <= max_dist) {
            push_contact(end.point, n, end.separation);
            line.held += max(-end.separation, 0.0);
        }
    }
    return line;
}

// Ends of the overlap of two near-parallel segments, where they pass within reach of each
// other.
fn parallel_segments(fa: Feature, fb: Feature, n: vec3<f32>, ra: f32, rb: f32, max_dist: f32) {
    let a0 = fa.p[0];
    let b0 = fb.p[0];
    let da = fa.p[1] - a0;
    let db = fb.p[1] - b0;
    let la = length(da);
    let lb = length(db);
    if (!(la > 0.0 && lb > 0.0) || length(cross(da, db)) > 0.02 * la * lb) { return; }
    let axis = da / la;
    let flat_a = axis - n * dot(axis, n);
    let flat_b = db - n * dot(db, n);
    let wide_a = dot(flat_a, flat_a);
    let wide_b = dot(flat_b, flat_b);
    if (!(wide_a > 0.0 && wide_b > 0.0)) { return; }
    let t0 = dot(b0 - a0, flat_a) / wide_a;
    let t1 = dot(fb.p[1] - a0, flat_a) / wide_a;
    let lo = max(min(t0, t1), 0.0);
    let hi = min(max(t0, t1), la);
    if (hi - lo <= 1e-6 * la) { return; }
    for (var k = 0u; k < 2u; k += 1u) {
        let qa = a0 + axis * select(lo, hi, k == 1u);
        let s = clamp(dot(qa - b0, flat_b) / wide_b, 0.0, 1.0);
        let offset = b0 + db * s - qa;
        let along = dot(offset, n);
        let lateral = length(offset - n * along);
        let reach = ra + rb;
        if (lateral > reach + MANIFOLD_EPS * la) { continue; }
        let separation = along - sqrt(max(reach * reach - lateral * lateral, 0.0));
        if (separation <= max_dist) { push_contact(qa + n * ra, n, separation); }
    }
}

// Clipped feature contacts of a pair touching along `n` at `witness_a`,
// with the incident core's deepest point (`deep_a` along `n`, `deep_b`
// along `-n`) measured against the reference face like any clipped point.
// The witness joins them when clipping finds nothing, or when it is deeper
// and the clipping is not exact: the features are segments or, with
// `curved`, approximations of curved surfaces, or the reference face
// separates the cores `ca` and `cb` by less than the witness normal does,
// beyond FACE_TIE of the smaller shape. Beside the ends of a round side the
// witness takes only the depth by which it exceeds theirs together.
// Coordinates are framed.
fn feature_contacts(fa: Feature, fb: Feature, ca: Core, cb: Core, n: vec3<f32>, ra: f32, rb: f32, max_dist: f32,
    witness_a: vec3<f32>, witness_sep: f32, curved: bool, deep_a: vec3<f32>, deep_b: vec3<f32>) {
    var exact = false;
    let bend = side_radius(ca) + side_radius(cb);
    if (fa.count == 2u && fb.count == 2u && bend > 0.0) {
        let line = round_side_ends(fa, fb, ca, cb, n, ra, rb, bend, max_dist);
        if (line.held >= 0.0) {
            let left = witness_sep + line.held;
            if (raw_count == 0u || (line.held > 0.0 && left < 0.0)
                || (line.held == 0.0 && witness_sep < deepest_raw() - MANIFOLD_EPS)) {
                if (line.lowest.hit) {
                    push_contact(shared_point(line.lowest, n, left), n, left);
                } else if (witness_known) {
                    push_contact(witness_a - n * (0.5 * line.held), n, left);
                }
            }
            return;
        }
    } else if (fa.count == 2u && fb.count == 2u) {
        parallel_segments(fa, fb, n, ra, rb, max_dist);
    } else if ((fa.count >= 3u && fb.count >= 2u) || (fb.count >= 3u && fa.count >= 2u)) {
        let normal_a = polygon_normal(fa, n);
        let normal_b = polygon_normal(fb, -n);
        var a_reference = fa.count >= 3u;
        if (fa.count >= 3u && fb.count >= 3u) { a_reference = dot(normal_a, n) >= -dot(normal_b, n) - 1e-6; }
        var reference = -normal_b;
        if (a_reference) {
            clip_against(fb, fa, normal_a, n, ra, rb, max_dist, false);
            clip_against(point_feature(deep_b), fa, normal_a, n, ra, rb, max_dist, false);
            reference = normal_a;
        } else {
            clip_against(fa, fb, normal_b, n, ra, rb, max_dist, true);
            clip_against(point_feature(deep_a), fb, normal_b, n, ra, rb, max_dist, true);
        }
        let tie = FACE_TIE * min(core_size(ca, ra), core_size(cb, rb));
        exact = fa.count >= 3u && fb.count >= 3u && !curved
            && -core_depth(ca, cb, reference) - ra - rb >= witness_sep - tie;
    }
    if (raw_count == 0u || (!exact && witness_sep < deepest_raw() - MANIFOLD_EPS)) {
        if (witness_known && (settled || raw_count == 0u)) { push_contact(witness_a, n, witness_sep); }
    }
}

// Of repeated contacts of a pair whose smaller shape has the extent `size`
// keep the deepest, and of the rest at most four spanning the widest area
// around the deepest, in the order `reduce_points` keeps them.
fn reduce_contacts(size: f32) {
    if (raw_count == 0u) { return; }
    let origin = raw_mid(0u);
    var extent = 0.0;
    for (var j = 0u; j < raw_count; j += 1u) {
        let d = raw_mid(j) - origin;
        extent = max(extent, max(abs(d.x), max(abs(d.y), abs(d.z))));
        extent = max(extent, abs(raw_sep[j]));
    }
    if (!(extent > 0.0)) { extent = 1.0; }
    let near = COPY * size / extent;
    var mids: array<vec3<f32>, RAW_POINTS>;
    var kept = 0u;
    for (var j = 0u; j < raw_count; j += 1u) {
        let m = (raw_mid(j) - origin) / extent;
        var slot = kept;
        for (var k = 0u; k < kept; k += 1u) {
            let d = mids[k] - m;
            let turn = cross(raw_n[k], raw_n[j]);
            if (dot(d, d) <= near * near && dot(turn, turn) <= COPY_SINE * COPY_SINE && dot(raw_n[k], raw_n[j]) > 0.0) {
                slot = k;
                break;
            }
        }
        if (slot < kept && raw_sep[j] >= raw_sep[slot]) { continue; }
        mids[slot] = m;
        raw_a[slot] = raw_a[j];
        raw_n[slot] = raw_n[j];
        raw_sep[slot] = raw_sep[j];
        kept = max(kept, slot + 1u);
    }
    raw_count = kept;
    if (raw_count <= MANIFOLD_POINTS) { return; }
    var deepest = 0u;
    for (var j = 1u; j < raw_count; j += 1u) {
        if (-raw_sep[j] >= -raw_sep[deepest]) { deepest = j; }
    }
    let normal = raw_n[deepest];
    var centroid = vec3<f32>(0.0);
    for (var j = 0u; j < raw_count; j += 1u) { centroid += mids[j]; }
    centroid /= f32(raw_count);
    var spread = 0.0;
    var flat: array<vec3<f32>, RAW_POINTS>;
    var depth: array<f32, RAW_POINTS>;
    var max_depth = -3.4028234e38;
    for (var j = 0u; j < raw_count; j += 1u) {
        spread = max(spread, length(mids[j] - centroid));
        flat[j] = mids[j] - normal * dot(mids[j], normal);
        depth[j] = -raw_sep[j] / extent;
        max_depth = max(max_depth, depth[j]);
    }
    let tolerance = 1e-3 * spread;
    var flat_centre = vec3<f32>(0.0);
    for (var j = 0u; j < raw_count; j += 1u) { flat_centre += flat[j]; }
    flat_centre /= f32(raw_count);
    var pick: array<u32, 4>;
    var first = 0u;
    var best = -1.0;
    for (var j = 0u; j < raw_count; j += 1u) {
        if (depth[j] < max_depth - tolerance) { continue; }
        let d = flat[j] - flat_centre;
        let reach = dot(d, d);
        if (best < 0.0) {
            first = j;
            best = reach;
            continue;
        }
        let eps = MANIFOLD_EPS * max(best, reach);
        if (reach > best + eps || (abs(reach - best) <= eps && depth[j] > depth[first] + tolerance)) {
            first = j;
            best = reach;
        }
    }
    pick[0] = first;
    var picked = 1u;
    while (picked < MANIFOLD_POINTS) {
        var choice = RAW_POINTS;
        var top = 0.0;
        for (var j = 0u; j < raw_count; j += 1u) {
            var taken = false;
            for (var k = 0u; k < picked; k += 1u) { if (pick[k] == j) { taken = true; } }
            if (taken) { continue; }
            let p = flat[j];
            var score = 0.0;
            if (picked == 1u) {
                let d = p - flat[pick[0]];
                score = dot(d, d);
            } else if (picked == 2u) {
                score = abs(dot(cross(flat[pick[1]] - flat[pick[0]], p - flat[pick[0]]), normal));
            } else {
                let a = flat[pick[0]];
                let b = flat[pick[1]];
                let c = flat[pick[2]];
                let winding = select(-1.0, 1.0, dot(cross(b - a, c - a), normal) >= 0.0);
                score = max(-winding * dot(cross(b - a, p - a), normal),
                    max(-winding * dot(cross(c - b, p - b), normal), -winding * dot(cross(a - c, p - c), normal)));
            }
            if (choice == RAW_POINTS) {
                choice = j;
                top = score;
                continue;
            }
            let eps = MANIFOLD_EPS * max(abs(score), abs(top));
            if (score > top + eps || (abs(score - top) <= eps && depth[j] > depth[choice] + tolerance)) {
                choice = j;
                top = score;
            }
        }
        if (choice == RAW_POINTS) { break; }
        pick[picked] = choice;
        picked += 1u;
    }
    var pa: array<vec3<f32>, 4>;
    var pn: array<vec3<f32>, 4>;
    var ps: array<f32, 4>;
    for (var k = 0u; k < picked; k += 1u) {
        pa[k] = raw_a[pick[k]];
        pn[k] = raw_n[pick[k]];
        ps[k] = raw_sep[pick[k]];
    }
    for (var k = 0u; k < picked; k += 1u) {
        raw_a[k] = pa[k];
        raw_n[k] = pn[k];
        raw_sep[k] = ps[k];
    }
    raw_count = picked;
}

// Publish the reduced contacts of pair `i`, mapping framed coordinates
// back through `origin_high + (origin_low + p * scale)`. `flip` swaps the
// sides; depth is `margin - separation`.
fn emit_contacts(i: u32, flip: bool, margin: f32, origin_high: vec3<f32>, origin_low: vec3<f32>, scale: f32) {
    atomicStore(&manifold_counts[i], 0u);
    for (var j = 0u; j < raw_count; j += 1u) {
        let n = raw_n[j];
        let pa = origin_high + (origin_low + raw_a[j] * scale);
        let pb = origin_high + (origin_low + (raw_a[j] + n * raw_sep[j]) * scale);
        let depth = touching_depth(i, margin - raw_sep[j] * scale);
        if (!finite4(vec4<f32>(n, depth)) || !finite4(vec4<f32>(pa, 0.0)) || !finite4(vec4<f32>(pb, 0.0))) {
            atomicOr(&resident_status[0], FAULT_NONFINITE);
            return;
        }
        let base = (i * MANIFOLD_POINTS + j) * EPA_OUT_STRIDE;
        let normal = select(n, -n, flip);
        let a = select(pa, pb, flip);
        let b = select(pb, pa, flip);
        for (var lane = 0u; lane < 3u; lane += 1u) {
            manifold_points[base + lane] = normal[lane];
            manifold_points[base + 4u + lane] = a[lane];
            manifold_points[base + 8u + lane] = b[lane];
        }
        manifold_points[base + 3u] = depth;
        manifold_points[base + 12u] = bitcast<f32>(STATUS_OK);
    }
    atomicStore(&manifold_counts[i], raw_count);
    if (raw_count > 0u) {
        for (var lane = 0u; lane < EPA_OUT_STRIDE; lane += 1u) {
            epa_out[i * EPA_OUT_STRIDE + lane] = manifold_points[i * MANIFOLD_POINTS * EPA_OUT_STRIDE + lane];
        }
    }
}

fn segment_feature(p: vec3<f32>, q: vec3<f32>, dir: vec3<f32>) -> Feature {
    let axis = unit_or_zero(q - p);
    let along = dot(axis, dir);
    if (all(axis == vec3<f32>(0.0)) || abs(along) > FEATURE_SPLIT) {
        return point_feature(select(p, q, along > 0.0));
    }
    return pair_feature(p, q);
}

// Closest points of two framed cores by GJK, for refining the normal
// of curved pairs as `refine` does in `manifold.rs`.
const REFINE_ITERS: u32 = 48u;
// Way the shifted cores are held apart.
const REFINE_CLEARANCE: f32 = 1.0;
const DISTANCE_ITERS: u32 = 32u;
const DISTANCE_TOLERANCE: f32 = 2.4e-7;
const DEPTH_NOISE: f32 = 1e-6;
const REFINE_STEP: f32 = 4e-7;
// Largest cosine between the direction and the axis of a cylinder read by its axis.
const LINE_SLANT: f32 = 0.3;
// Cosine up to which a direction counts as straight across an axis.
const LINE_ACROSS: f32 = 1e-5;
const POLISH_ITERS: u32 = 4u;
const POLISH_STEP: f32 = 1e-6;
// Distance to the border of a face within which a point of a box counts as on its edge.
const EDGE_NEAR: f32 = 2e-6;

struct Core { position: vec3<f32>, rotation: vec4<f32>, kind: u32, data: vec3<f32> }
struct Closest { pa: vec3<f32>, pb: vec3<f32>, distance: f32, separated: bool }

var<private> gd_w: array<vec3<f32>, 4>;
var<private> gd_a: array<vec3<f32>, 4>;
var<private> gd_b: array<vec3<f32>, 4>;
var<private> gd_l: array<f32, 4>;
var<private> gd_n: u32;

fn framed_core(shape: u32, origin: vec3<f32>, scale: f32) -> Core {
    let xf = world_xf_of(shape);
    var c: Core;
    c.position = (xf.position.xyz - origin) / scale;
    c.rotation = xf.rotation;
    c.kind = shape_geom_kind[shape];
    c.data = shape_geom_data[shape].xyz / scale;
    return c;
}

fn core_point(c: Core, d: vec3<f32>) -> vec3<f32> {
    return c.position + quat_rotate(c.rotation, core_support(c.kind, c.data, quat_rotate(quat_conj(c.rotation), d)));
}

fn core_depth(a: Core, b: Core, n: vec3<f32>) -> f32 {
    return dot(core_point(a, n) - core_point(b, -n), n);
}

// Keep the simplex vertices with positive weight, in order.
fn keep_weighted() -> vec3<f32> {
    var kept = 0u;
    var v = vec3<f32>(0.0);
    for (var k = 0u; k < gd_n; k += 1u) {
        if (gd_l[k] > 0.0) {
            gd_w[kept] = gd_w[k];
            gd_a[kept] = gd_a[k];
            gd_b[kept] = gd_b[k];
            gd_l[kept] = gd_l[k];
            v += gd_w[k] * gd_l[k];
            kept += 1u;
        }
    }
    gd_n = kept;
    return v;
}

// Barycentric weights of the point of triangle (i, j, k) closest to the
// origin, written into `gd_l` with the other weights zeroed. A thin triangle
// is read by [`nearest_weights`].
fn triangle_weights(i: u32, j: u32, k: u32) {
    for (var m = 0u; m < 4u; m += 1u) { gd_l[m] = 0.0; }
    let a = gd_w[i];
    let b = gd_w[j];
    let c = gd_w[k];
    let ab = b - a;
    let ac = c - a;
    if (length(cross(ab, ac)) <= THIN * max(dot(ab, ab), max(dot(ac, ac), dot(c - b, c - b)))) {
        let w = nearest_weights(a, b, c, vec3<f32>(0.0));
        gd_l[i] = w.x; gd_l[j] = w.y; gd_l[k] = w.z;
        return;
    }
    let d1 = dot(ab, -a);
    let d2 = dot(ac, -a);
    if (d1 <= 0.0 && d2 <= 0.0) { gd_l[i] = 1.0; return; }
    let d3 = dot(ab, -b);
    let d4 = dot(ac, -b);
    if (d3 >= 0.0 && d4 <= d3) { gd_l[j] = 1.0; return; }
    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let t = d1 / (d1 - d3);
        gd_l[i] = 1.0 - t; gd_l[j] = t; return;
    }
    let d5 = dot(ab, -c);
    let d6 = dot(ac, -c);
    if (d6 >= 0.0 && d5 <= d6) { gd_l[k] = 1.0; return; }
    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let t = d2 / (d2 - d6);
        gd_l[i] = 1.0 - t; gd_l[k] = t; return;
    }
    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0) {
        let t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        gd_l[j] = 1.0 - t; gd_l[k] = t; return;
    }
    let total = va + vb + vc;
    gd_l[i] = va / total; gd_l[j] = vb / total; gd_l[k] = vc / total;
}

fn weighted_length_sq() -> f32 {
    var v = vec3<f32>(0.0);
    for (var m = 0u; m < gd_n; m += 1u) { v += gd_w[m] * gd_l[m]; }
    return dot(v, v);
}

// Reduce the simplex to the support of its point closest to the origin;
// false when the origin lies inside the tetrahedron.
fn reduce_simplex() -> bool {
    if (gd_n == 1u) { gd_l[0] = 1.0; return true; }
    if (gd_n == 2u) {
        let seg = gd_w[1] - gd_w[0];
        let t = clamp(-dot(gd_w[0], seg) / dot(seg, seg), 0.0, 1.0);
        gd_l[0] = 1.0 - t; gd_l[1] = t;
        if (!(dot(seg, seg) > 0.0)) { gd_l[0] = 1.0; gd_l[1] = 0.0; }
        return true;
    }
    if (gd_n == 3u) { triangle_weights(0u, 1u, 2u); return true; }
    var faces = array<vec4<u32>, 4>(vec4<u32>(0u, 1u, 2u, 3u), vec4<u32>(0u, 1u, 3u, 2u),
        vec4<u32>(0u, 2u, 3u, 1u), vec4<u32>(1u, 2u, 3u, 0u));
    var best = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var best_sq = 3.4028234e38;
    var outside = false;
    for (var f = 0u; f < 4u; f += 1u) {
        let e = faces[f];
        let n = cross(gd_w[e.y] - gd_w[e.x], gd_w[e.z] - gd_w[e.x]);
        let origin_side = dot(-gd_w[e.x], n);
        let opposite_side = dot(gd_w[e.w] - gd_w[e.x], n);
        if (origin_side * opposite_side < 0.0 || opposite_side == 0.0) {
            outside = true;
            triangle_weights(e.x, e.y, e.z);
            let sq = weighted_length_sq();
            if (sq < best_sq) {
                best_sq = sq;
                for (var m = 0u; m < 4u; m += 1u) { best[m] = gd_l[m]; }
            }
        }
    }
    for (var m = 0u; m < 4u; m += 1u) { gd_l[m] = best[m]; }
    return outside;
}

fn closest_cores(a: Core, b: Core, shift: vec3<f32>, guess: vec3<f32>) -> Closest {
    var out: Closest;
    out.separated = false;
    gd_n = 0u;
    var v = guess;
    for (var iter = 0u; iter < DISTANCE_ITERS; iter += 1u) {
        let pa = core_point(a, -v);
        let pb = core_point(b, v) + shift;
        let w = pa - pb;
        let vv = dot(v, v);
        if (gd_n > 0u && vv - dot(v, w) <= DISTANCE_TOLERANCE * vv) { break; }
        var repeated = false;
        for (var m = 0u; m < gd_n; m += 1u) { repeated = repeated || all(gd_w[m] == w); }
        if (repeated) { break; }
        gd_w[gd_n] = w;
        gd_a[gd_n] = pa;
        gd_b[gd_n] = pb;
        gd_n += 1u;
        if (!reduce_simplex()) { return out; }
        v = keep_weighted();
        if (!(dot(v, v) > 0.0)) { return out; }
    }
    out.pa = vec3<f32>(0.0);
    out.pb = vec3<f32>(0.0);
    for (var m = 0u; m < gd_n; m += 1u) {
        out.pa += gd_a[m] * gd_l[m];
        out.pb += gd_b[m] * gd_l[m];
    }
    out.distance = length(v);
    let lower = dot(v, core_point(a, -v) - core_point(b, v) - shift);
    out.separated = out.distance > 0.0 && lower > 0.0;
    return out;
}

// Cosine between unit `n` and the axis of a framed core.
fn axis_slant(c: Core, n: vec3<f32>) -> f32 {
    return abs(dot(quat_rotate(c.rotation, vec3<f32>(0.0, 1.0, 0.0)), n));
}

// A point as a core.
fn point_core(p: vec3<f32>) -> Core {
    return Core(p, vec4<f32>(0.0, 0.0, 0.0, 1.0), KIND_SPHERE, vec3<f32>(0.0));
}

// The part of box `c` that holds `p`: 1 with the face normal, 2 with the ends of the edge, 3 at
// a corner, 0 inside.
struct BoxPart { borders: u32, normal: vec3<f32>, low: vec3<f32>, high: vec3<f32> }
fn box_part(c: Core, p: vec3<f32>) -> BoxPart {
    let local = quat_rotate(quat_conj(c.rotation), p - c.position);
    let border = abs(local) >= c.data - vec3<f32>(EDGE_NEAR);
    let corner = select(c.data, sign(local) * c.data, border);
    return BoxPart(u32(border.x) + u32(border.y) + u32(border.z),
        quat_rotate(c.rotation, select(vec3<f32>(0.0), sign(local), border)),
        c.position + quat_rotate(c.rotation, select(-corner, corner, border)),
        c.position + quat_rotate(c.rotation, corner));
}

// Set by `settle_normal`: the core witness on A, whether it is a place that was found, and
// whether the direction settled.
var<private> refined_witness: vec3<f32>;
var<private> witness_known: bool;
var<private> settled: bool;

// Steps of `settle_normal`, one closest-point search each.
const STEP_AXIS: u32 = 0u;
const STEP_SPOT: u32 = 1u;
const STEP_REFINE: u32 = 2u;
const STEP_LINE: u32 = 3u;
const STEP_CIRCLE: u32 = 4u;

// Direction of least penetration near `start` of a pair with a round side. A capsule against a
// flat core reads it across the closest points of its axis, the second time from the point
// found, and takes the face normal inside a face. Any other pair, and a capsule whose axis
// meets the core, refines it: shift B clear along the direction, take that of the closest
// points, repeat, each round carried on by the change since the last one when that overlaps no
// more. A cylinder that touches with its side is then read from its axis, or, when that is met
// at an end, from the circle it touches with, if the cores overlap no more along the result.
fn settle_normal(a: Core, b: Core, start: vec3<f32>, curved: bool) -> vec3<f32> {
    var stage = select(STEP_AXIS, STEP_REFINE, curved);
    var normal = start;
    var best = start;
    var best_depth = core_depth(a, b, start);
    var last_change = vec3<f32>(0.0);
    var last_found = vec3<f32>(0.0);
    var near: Closest;
    var rounds = 0u;
    var line_a = false;
    var line_b = false;
    settled = false;
    for (var count = 0u; count < REFINE_ITERS + POLISH_ITERS + 3u; count += 1u) {
        var ca = a;
        var cb = b;
        var shift = vec3<f32>(0.0);
        var guess = -normal;
        if (stage == STEP_REFINE) {
            shift = normal * (max(core_depth(a, b, normal), 0.0) + REFINE_CLEARANCE);
        } else if (stage == STEP_SPOT) {
            if (a.kind == KIND_CAPSULE) { ca = point_core(near.pa); } else { cb = point_core(near.pb); }
            guess = near.pa - near.pb;
        } else if (stage == STEP_LINE) {
            if (line_a) { ca.kind = KIND_CAPSULE; }
            if (line_b) { cb.kind = KIND_CAPSULE; }
        } else if (stage == STEP_CIRCLE) {
            if (line_a) { ca = point_core(core_point(a, normal) - normal * a.data.y); }
            if (line_b) { cb = point_core(core_point(b, -normal) + normal * b.data.y); }
        }
        let c = closest_cores(ca, cb, shift, guess);
        let found = unit_or_zero(c.pb - c.pa);
        if (stage == STEP_AXIS) {
            if (c.separated) { near = c; }
            stage = select(STEP_REFINE, STEP_SPOT, c.separated);
            continue;
        }
        if (stage == STEP_SPOT) {
            if (c.separated && c.distance <= near.distance) { near = c; }
            settled = true;
            witness_known = true;
            refined_witness = near.pa;
            let across = unit_or_zero(near.pb - near.pa);
            if (a.kind != KIND_BOX && b.kind != KIND_BOX) { return across; }
            var part: BoxPart;
            if (a.kind == KIND_BOX) { part = box_part(a, near.pa); } else { part = box_part(b, near.pb); }
            if (part.borders == 1u) { return select(part.normal, -part.normal, dot(part.normal, across) < 0.0); }
            if (part.borders != 2u) { return across; }
            var rod = b;
            if (a.kind == KIND_CAPSULE) { rod = a; }
            let half_rod = quat_rotate(rod.rotation, vec3<f32>(0.0, rod.data.x, 0.0));
            let q = capsule_closest(rod.position - half_rod, rod.position + half_rod, part.low, part.high);
            let way = q.b - q.a;
            if (length(way) > near.distance + DEPTH_NOISE) { return across; }
            refined_witness = select(q.b, q.a, a.kind == KIND_CAPSULE);
            return unit_or_zero(select(-way, way, a.kind == KIND_CAPSULE));
        }
        if (stage == STEP_REFINE) {
            rounds += 1u;
            let change = found - normal;
            var done = !c.separated || rounds == REFINE_ITERS;
            if (c.separated) {
                let depth = core_depth(a, b, found);
                let better = depth <= best_depth + DEPTH_NOISE;
                best_depth = min(best_depth, depth);
                if (better) {
                    best = found;
                    refined_witness = c.pa;
                    witness_known = true;
                }
                if (length(change) < REFINE_STEP) {
                    settled = true;
                    done = true;
                }
                normal = found;
                let turn = change - last_change;
                if (rounds > 1u && better && dot(turn, turn) > 0.0) {
                    let ahead = unit_or_zero(found - (found - last_found) * (dot(change, turn) / dot(turn, turn)));
                    if (core_depth(a, b, ahead) <= depth + DEPTH_NOISE) { normal = ahead; }
                }
                last_change = change;
                last_found = found;
            }
            if (!done) { continue; }
            normal = best;
            line_a = a.kind == KIND_CYLINDER && axis_slant(a, best) <= LINE_SLANT;
            line_b = b.kind == KIND_CYLINDER && axis_slant(b, best) <= LINE_SLANT;
            if (!(line_a || line_b)) { return best; }
            rounds = 0u;
            stage = STEP_LINE;
            continue;
        }
        if (!c.separated) { return best; }
        if (stage == STEP_LINE) {
            if ((line_a && axis_slant(a, found) > LINE_ACROSS) || (line_b && axis_slant(b, found) > LINE_ACROSS)) {
                stage = STEP_CIRCLE;
                continue;
            }
        } else {
            rounds += 1u;
            let step = length(found - normal);
            normal = found;
            if (step >= POLISH_STEP && rounds < POLISH_ITERS) { continue; }
        }
        if (core_depth(a, b, found) > core_depth(a, b, best) + DEPTH_NOISE) { return best; }
        refined_witness = c.pa + found * select(0.0, a.data.y, line_a);
        witness_known = true;
        settled = true;
        return found;
    }
    return best;
}

fn curved_kind(kind: u32) -> bool {
    return kind == KIND_CYLINDER || kind == KIND_CONE || kind == KIND_ELLIPSOID;
}

// Largest extent of a framed core along the world axes.
fn core_span(c: Core) -> f32 {
    var span = 0.0;
    for (var k = 0u; k < 3u; k += 1u) {
        var e = vec3<f32>(0.0);
        e[k] = 1.0;
        span = max(span, dot(core_point(c, e) - core_point(c, -e), e));
    }
    return span;
}

// Extent of a shape whose framed core is `c` with `radius` around it.
fn core_size(c: Core, radius: f32) -> f32 {
    return core_span(c) + 2.0 * radius;
}

// `start`, or the face normal of a box A, or the reversed face normal of a
// box B, along which the framed pair overlaps least.
fn face_pass(ca: Core, cb: Core, start: vec3<f32>) -> vec3<f32> {
    var best = start;
    var least = core_depth(ca, cb, start);
    for (var k = 0u; k < 12u; k += 1u) {
        var side = cb;
        if (k < 6u) { side = ca; }
        if (side.kind != KIND_BOX) { continue; }
        var axis = vec3<f32>(0.0);
        axis[k % 3u] = select(1.0, -1.0, k % 6u >= 3u);
        axis = quat_rotate(side.rotation, axis) * select(-1.0, 1.0, k < 6u);
        let depth = core_depth(ca, cb, axis);
        if (depth < least - FACE_PASS) {
            best = axis;
            least = depth;
        }
    }
    return best;
}

// The start normal of a pair whose EPA result is missing: for two boxes,
// `start` or the face normal or edge-pair axis along which they overlap
// least, a face winning ties; `start` for any other pair.
fn box_start(sa: u32, sb: u32, start: vec3<f32>, origin: vec3<f32>) -> vec3<f32> {
    let scale = max(core_extent(shape_geom_kind[sa], shape_geom_data[sa].xyz),
        core_extent(shape_geom_kind[sb], shape_geom_data[sb].xyz));
    if (!(scale > 0.0) || scale > 3.4028234e38) { return start; }
    let ca = framed_core(sa, origin, scale);
    let cb = framed_core(sb, origin, scale);
    if (ca.kind != KIND_BOX || cb.kind != KIND_BOX) { return start; }
    var best = face_pass(ca, cb, start);
    var least = core_depth(ca, cb, best);
    for (var k = 0u; k < 9u; k += 1u) {
        var edge_a = vec3<f32>(0.0);
        var edge_b = vec3<f32>(0.0);
        edge_a[k / 3u] = 1.0;
        edge_b[k % 3u] = 1.0;
        let across = cross(quat_rotate(ca.rotation, edge_a), quat_rotate(cb.rotation, edge_b));
        if (length(across) <= EDGE_CROSS_FLOOR) { continue; }
        for (var side = 0u; side < 2u; side += 1u) {
            let axis = normalize(across) * select(1.0, -1.0, side == 1u);
            let depth = core_depth(ca, cb, axis);
            if (depth < least - FACE_PASS) {
                best = axis;
                least = depth;
            }
        }
    }
    return best;
}

// An edge of A and an edge of B with the unit axis between them, from A
// toward B, and the pair's separation along it; `found` is false for none.
struct EdgeAxis { normal: vec3<f32>, separation: f32, a0: vec3<f32>, a1: vec3<f32>, b0: vec3<f32>,
    b1: vec3<f32>, found: bool }

// Unit axis across edges `a0 a1` and `b0 b1`: their cross product without
// its part along the edges' mean direction, or, when the sine between them
// is below EDGE_CROSS_FLOOR, the offset between their closest points
// without its part along edge a. Zero when that vanishes.
fn edge_axis(a0: vec3<f32>, a1: vec3<f32>, b0: vec3<f32>, b1: vec3<f32>) -> vec3<f32> {
    let da = unit_or_zero(a1 - a0);
    let db = unit_or_zero(b1 - b0);
    if (all(da == vec3<f32>(0.0)) || all(db == vec3<f32>(0.0))) { return vec3<f32>(0.0); }
    let c = cross(da, db);
    if (length(c) > EDGE_CROSS_FLOOR) {
        let mean = unit_or_zero(da + db * select(-1.0, 1.0, dot(da, db) >= 0.0));
        return unit_or_zero(c - mean * dot(c, mean));
    }
    let q = capsule_closest(a0, a1, b0, b1);
    let offset = q.b - q.a;
    return unit_or_zero(offset - da * dot(offset, da));
}

// Farthest reach of feature `f` along `m`.
fn feature_reach(f: Feature, m: vec3<f32>) -> f32 {
    var g = f;
    var reach = -3.4028234e38;
    for (var k = 0u; k < g.count; k += 1u) {
        reach = max(reach, dot(g.p[k], m));
    }
    return reach;
}

// The edge pair of features `fa` of A and `fb` of B whose axis, in the
// orientation that separates better, separates the framed cores best and
// better than `least`, among the pairs whose edges lie within `tolerance`
// of the cores' supports along that axis. Only box faces reach here, four
// edges each.
fn edge_bound(fa: Feature, fb: Feature, ca: Core, cb: Core, ra: f32, rb: f32, least: f32,
    tolerance: f32) -> EdgeAxis {
    var best: EdgeAxis;
    best.found = false;
    best.separation = least;
    var ga = fa;
    var gb = fb;
    for (var i = 0u; i < ga.count; i += 1u) {
        let a0 = ga.p[i];
        let a1 = ga.p[(i + 1u) % ga.count];
        for (var j = 0u; j < gb.count; j += 1u) {
            let b0 = gb.p[j];
            let b1 = gb.p[(j + 1u) % gb.count];
            let axis = edge_axis(a0, a1, b0, b1);
            if (all(axis == vec3<f32>(0.0))) { continue; }
            let q = capsule_closest(a0, a1, b0, b1);
            for (var k = 0u; k < 2u; k += 1u) {
                let normal = axis * select(1.0, -1.0, k == 1u);
                let gap = dot(q.b - q.a, normal);
                let beyond = max(feature_reach(fa, normal) - dot(q.a, normal),
                    dot(q.b, normal) + feature_reach(fb, -normal));
                if (gap - ra - rb <= best.separation || beyond > tolerance) { continue; }
                let core_sep = -core_depth(ca, cb, normal);
                let separation = core_sep - ra - rb;
                if (gap - core_sep > tolerance || separation <= best.separation) { continue; }
                best = EdgeAxis(normal, separation, a0, a1, b0, b1, true);
            }
        }
    }
    return best;
}

// Distance along unit `m` from `p` to where the line through it enters the
// box core `c`, negative when `p` lies inside; 3.4e38 when it misses.
fn box_entry(c: Core, p: vec3<f32>, m: vec3<f32>) -> f32 {
    var local_p = quat_rotate(quat_conj(c.rotation), p - c.position);
    var local_m = quat_rotate(quat_conj(c.rotation), m);
    var size = c.data;
    var enter = -3.4028234e38;
    var leave = 3.4028234e38;
    for (var k = 0u; k < 3u; k += 1u) {
        if (local_m[k] == 0.0) {
            if (abs(local_p[k]) > size[k]) { return 3.4028234e38; }
            continue;
        }
        let t0 = (-size[k] - local_p[k]) / local_m[k];
        let t1 = (size[k] - local_p[k]) / local_m[k];
        enter = max(enter, min(t0, t1));
        leave = min(leave, max(t0, t1));
    }
    if (enter > leave) { return 3.4028234e38; }
    return enter;
}

// Contact of an edge pair of two box cores along its axis: the closest
// points of the edges at the pair's separation, and at each end of the
// edges' overlap the vertex of the edge ending there with its gap to the
// other box along the axis.
fn edge_contacts(e: EdgeAxis, ca: Core, cb: Core, max_dist: f32) {
    let n = e.normal;
    let q = capsule_closest(e.a0, e.a1, e.b0, e.b1);
    if (e.separation <= max_dist) { push_contact(q.a, n, e.separation); }
    let length_a = length(e.a1 - e.a0);
    let axis = (e.a1 - e.a0) / length_a;
    var b_low = e.b0;
    var b_high = e.b1;
    if (dot(e.b0 - e.a0, axis) > dot(e.b1 - e.a0, axis)) {
        b_low = e.b1;
        b_high = e.b0;
    }
    let low = dot(b_low - e.a0, axis);
    let high = dot(b_high - e.a0, axis);
    if (!(min(high, length_a) > max(low, 0.0))) { return; }
    for (var k = 0u; k < 2u; k += 1u) {
        let vertex_a = select(e.a0, e.a1, k == 1u);
        let vertex_b = select(b_low, b_high, k == 1u);
        let on_a = select(low <= 0.0, high >= length_a, k == 1u);
        var point_a = vertex_a;
        var gap = box_entry(cb, vertex_a, n);
        if (!on_a) {
            gap = box_entry(ca, vertex_b, -n);
            point_a = vertex_b - n * gap;
        }
        if (gap < 3.4028234e38) {
            let separation = max(gap, e.separation);
            if (separation <= max_dist) { push_contact(point_a, n, separation); }
        }
    }
}

// Set by `separating_axis`: whether the pair's separation is bounded, the
// bound, and the edge pair that gives the normal when one does.
var<private> bounded: bool;
var<private> bound_sep: f32;
var<private> edge_won: bool;
var<private> won_edge: EdgeAxis;

// The axis a box pair's manifold is taken along, from the supporting
// features of A along `n` and of B against it. Each face normal and
// edge-pair axis of the features bounds the separation from below; the
// bound is the largest of them and `n`'s. The face, A's unless B's is better
// by FACE_TIE of the smaller shape, gives the normal when it reaches the
// bound within that margin; else an edge pair that beats `n` by more than
// the margin gives an edge contact; else `n` stays. Edge pairs count only
// when their edges lie on the cores' supports along their axis, within the
// margin. Other pairs keep `n` unbounded.
fn separating_axis(sa: u32, sb: u32, ca: Core, cb: Core, ra: f32, rb: f32, n: vec3<f32>, origin: vec3<f32>,
    scale: f32) -> vec3<f32> {
    bounded = false;
    edge_won = false;
    let fa = framed_feature(sa, n, origin, scale);
    let fb = framed_feature(sb, -n, origin, scale);
    if (fa.count < 3u || fb.count < 3u) { return n; }
    let witness = -core_depth(ca, cb, n) - ra - rb;
    let face_a = polygon_normal(fa, n);
    let face_b = -polygon_normal(fb, -n);
    let sep_a = -core_depth(ca, cb, face_a) - ra - rb;
    let sep_b = -core_depth(ca, cb, face_b) - ra - rb;
    let tolerance = FACE_TIE * min(core_size(ca, ra), core_size(cb, rb));
    var face = face_a;
    var separation = sep_a;
    if (sep_b > sep_a + tolerance) {
        face = face_b;
        separation = sep_b;
    }
    let edge = edge_bound(fa, fb, ca, cb, ra, rb, max(witness, separation), tolerance);
    bounded = true;
    bound_sep = max(witness, max(separation, edge.separation));
    if (separation >= bound_sep - tolerance) { return face; }
    if (edge.found && edge.separation > witness + tolerance) {
        edge_won = true;
        won_edge = edge;
        return edge.normal;
    }
    return n;
}

// Manifold of an overlapping convex pair from its EPA contact: `start`
// from A toward B and `point_a` on A. Curved pairs refine the normal
// first, and a capsule reads it from its axis; the separation is the support
// depth along the final normal.
fn convex_manifold(i: u32, start: vec3<f32>, point_a: vec3<f32>, skin: vec2<f32>) {
    let sa = pair_a[i];
    let sb = pair_b[i];
    let ka = shape_geom_kind[sa];
    let kb = shape_geom_kind[sb];
    let da = shape_geom_data[sa].xyz;
    let db = shape_geom_data[sb].xyz;
    let scale = max(core_extent(ka, da), core_extent(kb, db));
    if (!(scale > 0.0) || scale > 3.4028234e38) {
        atomicOr(&resident_status[0], FAULT_NONFINITE);
        return;
    }
    let ra = core_radius(ka, da) / scale;
    let rb = core_radius(kb, db) / scale;
    let ca = framed_core(sa, point_a, scale);
    let cb = framed_core(sb, point_a, scale);
    var normal = face_pass(ca, cb, start);
    var witness = vec3<f32>(0.0);
    let curved = curved_kind(ka) || curved_kind(kb);
    settled = true;
    if (curved || ka == KIND_CAPSULE || kb == KIND_CAPSULE) {
        refined_witness = -normal * ra;
        normal = settle_normal(ca, cb, normal, curved);
        witness = refined_witness + normal * ra;
    }
    bounded = false;
    edge_won = false;
    if (!curved) {
        normal = separating_axis(sa, sb, ca, cb, ra, rb, normal, point_a, scale);
    }
    let separation = -core_depth(ca, cb, normal) - ra - rb;
    raw_count = 0u;
    if (edge_won) {
        edge_contacts(won_edge, ca, cb, skin.y / scale);
        reduce_contacts(min(core_size(ca, ra), core_size(cb, rb)));
    } else if (separation <= skin.y / scale) {
        let fa = framed_feature(sa, normal, point_a, scale);
        let fb = framed_feature(sb, -normal, point_a, scale);
        if (fa.count == 1u) {
            witness_known = true;
            witness = fa.p[0] + normal * ra;
        } else if (fb.count == 1u) {
            witness_known = true;
            witness = fb.p[0] - normal * (rb + separation);
        }
        feature_contacts(fa, fb, ca, cb, normal, ra, rb, skin.y / scale, witness, separation, curved,
            core_point(ca, normal), core_point(cb, -normal));
        if (raw_count == 0u && !witness_known) { atomicAdd(&resident_status[COUNT_UNPLACED], 1u); }
        if (!settled) { atomicAdd(&resident_status[COUNT_UNSETTLED], 1u); }
        if (bounded) { lift_contacts(bound_sep, skin.y / scale); }
        reduce_contacts(min(core_size(ca, ra), core_size(cb, rb)));
    }
    emit_contacts(i, false, skin.x, point_a, vec3<f32>(0.0), scale);
}
