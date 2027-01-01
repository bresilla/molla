struct PlanePair { high: vec3<f32>, low: vec3<f32> }
fn plane_round(i: u32, value: f32) -> f32 {
    atomicStore(&manifold_counts[i], bitcast<u32>(value));
    return bitcast<f32>(atomicLoad(&manifold_counts[i]));
}
fn plane_sum(i: u32, a: f32, b: f32) -> vec2<f32> {
    let sum = plane_round(i, a + b);
    let vb = plane_round(i, sum - a);
    let va = plane_round(i, sum - vb);
    let error = plane_round(i, (a - va) + (b - vb));
    return vec2<f32>(sum, error);
}
fn plane_add(i: u32, a: PlanePair, b: PlanePair) -> PlanePair {
    var result: PlanePair;
    for (var axis = 0u; axis < 3u; axis += 1u) {
        let sum = plane_sum(i, a.high[axis], b.high[axis]);
        let value = plane_sum(i, sum.x, sum.y + a.low[axis] + b.low[axis]);
        result.high[axis] = value.x;
        result.low[axis] = value.y;
    }
    return result;
}
fn plane_rotate(i: u32, q: vec4<f32>, local: vec3<f32>) -> PlanePair {
    let delta = 2.0 * cross(q.xyz, cross(q.xyz, local) + q.w * local);
    return plane_add(i, PlanePair(local, vec3<f32>(0.0)), PlanePair(delta, vec3<f32>(0.0)));
}
fn plane_center(i: u32, shape: u32) -> PlanePair {
    let local = shape_transform[shape];
    let body = shape_body[shape];
    if (body < 0) { return PlanePair(local.position.xyz, vec3<f32>(0.0)); }
    let pose = body_q[u32(body)];
    return plane_add(i, PlanePair(pose.position.xyz, plane_position_residues[u32(body)].xyz),
        plane_rotate(i, pose.rotation, local.position.xyz));
}
fn plane_depth(i: u32, shape: u32, plane: u32, local: vec3<f32>, world: vec3<f32>, n: vec3<f32>) -> f32 {
    let a = plane_center(i, shape);
    let b = plane_center(i, plane);
    var relative = plane_add(i, a, PlanePair(-b.high, -b.low));
    relative = plane_add(i, relative, plane_rotate(i, world_xf_of(shape).rotation, local));
    relative = plane_add(i, relative, PlanePair(world, vec3<f32>(0.0)));
    var total = vec2<f32>(0.0);
    for (var axis = 0u; axis < 3u; axis += 1u) {
        let product = plane_round(i, relative.high[axis] * n[axis]);
        let tail = fma(relative.high[axis], n[axis], -product) + relative.low[axis] * n[axis];
        let sum = plane_sum(i, total.x, product);
        total = plane_sum(i, sum.x, sum.y + total.y + tail);
    }
    atomicStore(&manifold_counts[i], 0u);
    return -(total.x + total.y);
}

// Contacts of a convex core against a plane: its supporting feature along
// the plane normal, plus the deepest point when that lies off the feature.
fn plane_manifold(i: u32) {
    let flip = shape_geom_kind[pair_a[i]] == KIND_PLANE;
    let plane = select(pair_b[i], pair_a[i], flip);
    let shape = select(pair_a[i], pair_b[i], flip);
    let skin = pair_skin(i);
    let xf = world_xf_of(shape);
    let up = quat_rotate(world_xf_of(plane).rotation, shape_geom_data[plane].xyz);
    let n = -up;
    let kind = shape_geom_kind[shape];
    let data = shape_geom_data[shape].xyz;
    let surface = n * core_radius(kind, data);
    let d = quat_rotate(quat_conj(xf.rotation), n);
    raw_count = 0u;
    let witness = core_support(kind, data, d);
    let witness_sep = -plane_depth(i, shape, plane, witness, surface, up);
    if (!finite4(vec4<f32>(witness, witness_sep))) {
        atomicOr(&resident_status[0], FAULT_NONFINITE);
        return;
    }
    if (witness_sep <= skin.y) {
        var feature = local_feature(kind, data, d);
        var deepest = 3.4028234e38;
        for (var k = 0u; k < feature.count; k += 1u) {
            let q = feature.p[k];
            let separation = -plane_depth(i, shape, plane, q, surface, up);
            if (!finite4(vec4<f32>(q, separation))) {
                atomicOr(&resident_status[0], FAULT_NONFINITE);
                return;
            }
            if (separation <= skin.y) {
                push_contact(xf.position.xyz + quat_rotate(xf.rotation, q) + surface, n, separation);
                deepest = min(deepest, separation);
            }
        }
        if (witness_sep < deepest - MANIFOLD_EPS * core_extent(kind, data)) {
            push_contact(xf.position.xyz + quat_rotate(xf.rotation, witness) + surface, n, witness_sep);
        }
        reduce_contacts(core_size(framed_core(shape, xf.position.xyz, 1.0), core_radius(kind, data)));
    }
    emit_contacts(i, flip, skin.x, vec3<f32>(0.0), vec3<f32>(0.0), 1.0);
}

fn sphere_box_manifold(i: u32) {
    let flip = shape_geom_kind[pair_a[i]] == KIND_BOX;
    let sphere = select(pair_a[i], pair_b[i], flip);
    let box = select(pair_b[i], pair_a[i], flip);
    let sphere_xf = world_xf_of(sphere);
    let box_xf = world_xf_of(box);
    let inverse = vec4<f32>(-box_xf.rotation.xyz, box_xf.rotation.w);
    let a = plane_center(i, sphere);
    let b = plane_center(i, box);
    let relative = plane_add(i, a, PlanePair(-b.high, -b.low));
    let local = plane_add(i, plane_rotate(i, inverse, relative.high), plane_rotate(i, inverse, relative.low));
    let half = shape_geom_data[box].xyz;
    let radius = shape_geom_data[sphere].x;
    var closest = clamp(local.high, -half, half);
    var gap = plane_add(i, local, PlanePair(-closest, vec3<f32>(0.0)));
    for (var k = 0u; k < 3u; k += 1u) {
        if (abs(local.high[k]) < half[k] || (abs(local.high[k]) == half[k] && local.high[k] * local.low[k] <= 0.0)) {
            gap.high[k] = 0.0;
            gap.low[k] = 0.0;
        }
    }
    if (all(gap.high == vec3<f32>(0.0))) {
        gap.high = gap.low;
        gap.low = vec3<f32>(0.0);
    }
    let scale = max(max(abs(gap.high.x), abs(gap.high.y)), abs(gap.high.z));
    var outward = vec3<f32>(0.0);
    var depth = 0.0;
    if (scale > 0.0) {
        var scaled = gap.high / scale;
        for (var axis = 0u; axis < 3u; axis += 1u) {
            if (abs(gap.high[axis]) == scale) {
                scaled[axis] = select(-1.0, 1.0, gap.high[axis] > 0.0);
            }
        }
        let raw_magnitude = length(scaled);
        let magnitude = raw_magnitude
            + fma(-raw_magnitude, raw_magnitude, dot(scaled, scaled)) / (2.0 * raw_magnitude);
        outward = scaled / magnitude;
        let distance = plane_round(i, scale * magnitude);
        let delta = plane_sum(i, radius, -distance);
        depth = (delta.x + delta.y) - dot(outward, gap.low) - fma(scale, magnitude, -distance);
    } else {
        var axis = 0u;
        var distance = half.x - abs(local.high.x);
        for (var k = 1u; k < 3u; k += 1u) {
            let candidate = half[k] - abs(local.high[k]);
            if (candidate < distance) { axis = k; distance = candidate; }
        }
        outward[axis] = select(-1.0, 1.0, local.high[axis] >= 0.0);
        closest[axis] = outward[axis] * half[axis];
        let delta = plane_sum(i, half[axis], -abs(local.high[axis]));
        depth = radius + delta.x + delta.y - outward[axis] * local.low[axis];
    }
    atomicStore(&manifold_counts[i], 0u);
    let n = quat_rotate(box_xf.rotation, outward);
    let point_sphere = sphere_xf.position.xyz - n * radius;
    let point_box = box_xf.position.xyz + quat_rotate(box_xf.rotation, closest);
    if (!finite4(vec4<f32>(n, depth)) || !finite4(vec4<f32>(point_sphere, 0.0)) || !finite4(vec4<f32>(point_box, 0.0))) {
        atomicOr(&resident_status[0], FAULT_NONFINITE);
        return;
    }
    let skin = pair_skin(i);
    if (-depth > skin.y) { return; }
    write_contact(i, select(-n, n, flip), skin.x + depth, select(point_sphere, point_box, flip), select(point_box, point_sphere, flip), STATUS_OK);
    for (var lane = 0u; lane < EPA_OUT_STRIDE; lane += 1u) {
        manifold_points[i * MANIFOLD_POINTS * EPA_OUT_STRIDE + lane] = epa_out[i * EPA_OUT_STRIDE + lane];
    }
    atomicStore(&manifold_counts[i], 1u);
}

fn sphere_sphere_manifold(i: u32) {
    let a = plane_center(i, pair_a[i]);
    let b = plane_center(i, pair_b[i]);
    var gap = plane_add(i, b, PlanePair(-a.high, -a.low));
    if (all(gap.high == vec3<f32>(0.0))) {
        gap.high = gap.low;
        gap.low = vec3<f32>(0.0);
    }
    let scale = max(max(abs(gap.high.x), abs(gap.high.y)), abs(gap.high.z));
    var normal = vec3<f32>(select(-1.0, 1.0, pair_a[i] < pair_b[i]), 0.0, 0.0);
    var distance = 0.0;
    if (scale > 0.0) {
        let scaled = gap.high / scale;
        let magnitude = length(scaled);
        normal = scaled / magnitude;
        distance = plane_round(i, scale * magnitude);
    }
    let ra = shape_geom_data[pair_a[i]].x;
    let rb = shape_geom_data[pair_b[i]].x;
    let radii = plane_sum(i, ra, rb);
    let delta = plane_sum(i, radii.x, -distance);
    let depth = delta.x + delta.y + radii.y - dot(normal, gap.low);
    let point_a = a.high + normal * ra;
    let point_b = b.high - normal * rb;
    atomicStore(&manifold_counts[i], 0u);
    if (!finite4(vec4<f32>(normal, depth)) || !finite4(vec4<f32>(point_a, 0.0)) || !finite4(vec4<f32>(point_b, 0.0))) {
        atomicOr(&resident_status[0], FAULT_NONFINITE);
        return;
    }
    let skin = pair_skin(i);
    if (-depth > skin.y) { return; }
    write_contact(i, normal, skin.x + depth, point_a, point_b, STATUS_OK);
    for (var lane = 0u; lane < EPA_OUT_STRIDE; lane += 1u) {
        manifold_points[i * MANIFOLD_POINTS * EPA_OUT_STRIDE + lane] = epa_out[i * EPA_OUT_STRIDE + lane];
    }
    atomicStore(&manifold_counts[i], 1u);
}

struct CapsuleClosest { a: vec3<f32>, b: vec3<f32>, interior: bool }
fn capsule_closest(a0: vec3<f32>, a1: vec3<f32>, b0: vec3<f32>, b1: vec3<f32>) -> CapsuleClosest {
    let d1 = a1 - a0;
    let d2 = b1 - b0;
    let r = a0 - b0;
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    var s = 0.0;
    var t = 0.0;
    if (a == 0.0 && e == 0.0) { return CapsuleClosest(a0, b0, false); }
    if (a == 0.0) {
        t = clamp(f / e, 0.0, 1.0);
    } else {
        let c = dot(d1, r);
        if (e == 0.0) {
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            let b = dot(d1, d2);
            let cross_axis = cross(d1, d2);
            let denominator = dot(cross_axis, cross_axis);
            if (denominator > 0.0) { s = clamp(dot(cross(d2, r), cross_axis) / denominator, 0.0, 1.0); }
            t = (b * s + f) / e;
            if (t < 0.0) {
                t = 0.0;
                s = clamp(-c / a, 0.0, 1.0);
            } else if (t > 1.0) {
                t = 1.0;
                s = clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    return CapsuleClosest(a0 + d1 * s, b0 + d2 * t, s > 0.0 && s < 1.0 && t > 0.0 && t < 1.0);
}

fn segment_depth(a0: vec3<f32>, a1: vec3<f32>, b0: vec3<f32>, b1: vec3<f32>, n: vec3<f32>) -> f32 {
    return max(dot(a0, n), dot(a1, n)) - min(dot(b0, n), dot(b1, n));
}

// Capsule pairs in the frame centred on A and scaled by the pair size:
// the closest points of the axes, then the near-parallel overlap span.
fn capsule_capsule_manifold(i: u32) {
    let a = pair_a[i];
    let b = pair_b[i];
    let skin = pair_skin(i);
    let ca = plane_center(i, a);
    let cb = plane_center(i, b);
    let relative = plane_add(i, cb, PlanePair(-ca.high, -ca.low));
    let delta = relative.high + relative.low;
    let da = shape_geom_data[a].xy;
    let db = shape_geom_data[b].xy;
    let scale = max(max(max(da.x, da.y), max(db.x, db.y)), max(max(abs(delta.x), abs(delta.y)), abs(delta.z)));
    atomicStore(&manifold_counts[i], 0u);
    if (!(scale > 0.0) || !finite4(vec4<f32>(delta, scale))) {
        atomicOr(&resident_status[0], FAULT_NONFINITE);
        return;
    }
    let centre = delta / scale;
    let axis_a = quat_rotate(world_xf_of(a).rotation, vec3<f32>(0.0, 1.0, 0.0));
    let axis_b = quat_rotate(world_xf_of(b).rotation, vec3<f32>(0.0, 1.0, 0.0));
    let a0 = -axis_a * (da.x / scale);
    let a1 = -a0;
    let b0 = centre - axis_b * (db.x / scale);
    let b1 = centre + axis_b * (db.x / scale);
    let ra = da.y / scale;
    let rb = db.y / scale;
    let max_dist = skin.y / scale;
    let extent = 2.0 * max(da.x + da.y, db.x + db.y) / scale;
    let closest = capsule_closest(a0, a1, b0, b1);
    let gap = closest.b - closest.a;
    var distance = length(gap);
    var n = gap / distance;
    let cross_axis = cross(axis_a, axis_b);
    let cross_length = length(cross_axis);
    if (closest.interior && cross_length > 64.0 * 1.1920929e-7) {
        let perpendicular = cross_axis / cross_length;
        let signed_distance = dot(gap, perpendicular);
        n = select(-perpendicular, perpendicular, signed_distance >= 0.0);
        distance = abs(signed_distance);
    }
    var witness_sep = distance - ra - rb;
    if (!(distance > 1e-6 * extent)) {
        n = unit_or_zero(centre);
        if (all(n == vec3<f32>(0.0))) { n = vec3<f32>(0.0, 1.0, 0.0); }
        var across = unit_or_zero(cross(a1 - a0, b1 - b0));
        across = select(across, -across, dot(across, centre) < 0.0);
        if (!all(across == vec3<f32>(0.0))
            && segment_depth(a0, a1, b0, b1, across) < segment_depth(a0, a1, b0, b1, n)) {
            n = across;
        }
        witness_sep = -segment_depth(a0, a1, b0, b1, n) - ra - rb;
    }
    raw_count = 0u;
    if (witness_sep <= max_dist) {
        var ca: Core;
        ca.position = vec3<f32>(0.0);
        ca.rotation = world_xf_of(a).rotation;
        ca.kind = KIND_CAPSULE;
        ca.data = vec3<f32>(da.x / scale, ra, 0.0);
        var cb: Core;
        cb.position = centre;
        cb.rotation = world_xf_of(b).rotation;
        cb.kind = KIND_CAPSULE;
        cb.data = vec3<f32>(db.x / scale, rb, 0.0);
        witness_known = true;
        feature_contacts(segment_feature(a0, a1, n), segment_feature(b0, b1, -n), ca, cb, n, ra, rb, max_dist,
            closest.a + n * ra, witness_sep, false,
            select(a0, a1, dot(a1 - a0, n) > 0.0), select(b0, b1, dot(b1 - b0, n) < 0.0));
        reduce_contacts(min(core_size(ca, ra), core_size(cb, rb)));
    }
    emit_contacts(i, false, skin.x, ca.high, ca.low, scale);
}

@compute @workgroup_size(64)
fn resident_epa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.pair_count) { return; }
    write_contact(i, vec3<f32>(0.0), 0.0, vec3<f32>(0.0), vec3<f32>(0.0), STATUS_NONE);
    atomicStore(&manifold_counts[i], 0u);
    for (var lane = 0u; lane < MANIFOLD_POINTS * EPA_OUT_STRIDE; lane += 1u) {
        manifold_points[i * MANIFOLD_POINTS * EPA_OUT_STRIDE + lane] = 0.0;
    }
    if (atomicLoad(&resident_status[0]) != 0u) { return; }
    if (resident_count[0] > u.pair_count || i >= resident_count[0]) { return; }
    if (overlap_in[i] == 3u) { plane_manifold(i); return; }
    if (overlap_in[i] == 4u) { sphere_box_manifold(i); return; }
    if (overlap_in[i] == 5u) { sphere_sphere_manifold(i); return; }
    if (overlap_in[i] == 6u) { capsule_capsule_manifold(i); return; }
    let undecided = overlap_in[i] == UNDECIDED;
    if (overlap_in[i] != 1u && !undecided) { return; }
    support_inflation = pair_skin(i).y;
    if (!undecided) { epa_pair(i); }
    epa_manifold(i, undecided);
}

// Manifolds of convex pairs from the EPA results already in `epa_out`,
// without running GJK or EPA.
@compute @workgroup_size(64)
fn resident_manifold(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.pair_count) { return; }
    atomicStore(&manifold_counts[i], 0u);
    for (var lane = 0u; lane < MANIFOLD_POINTS * EPA_OUT_STRIDE; lane += 1u) {
        manifold_points[i * MANIFOLD_POINTS * EPA_OUT_STRIDE + lane] = 0.0;
    }
    if (atomicLoad(&resident_status[0]) != 0u) { return; }
    if (resident_count[0] > u.pair_count || i >= resident_count[0]) { return; }
    if (overlap_in[i] != 1u) { return; }
    support_inflation = pair_skin(i).y;
    epa_manifold(i, false);
}

// The manifold of pair `i` along the normal of its EPA result. An `undecided` pair starts from
// the direction of least overlap that the search had found, and one whose EPA did not converge
// from the line between the centres; both without a known place.
fn epa_manifold(i: u32, undecided: bool) {
    let base = i * EPA_OUT_STRIDE;
    let state = select(bitcast<u32>(epa_out[base + 12u]), STATUS_UNCONVERGED, undecided);
    if (state == STATUS_FALLBACK) {
        atomicOr(&resident_status[0], FAULT_EPA);
        return;
    }
    if (state != STATUS_OK && state != STATUS_UNCONVERGED) { return; }
    let skin = pair_skin(i);
    var normal = vec3<f32>(epa_out[base], epa_out[base + 1u], epa_out[base + 2u]);
    var origin = vec3<f32>(epa_out[base + 4u], epa_out[base + 5u], epa_out[base + 6u]) - normal * skin.y;
    witness_known = state == STATUS_OK;
    if (witness_known) {
        for (var lane = 0u; lane < 12u; lane += 4u) {
            let values = vec4<f32>(epa_out[base + lane], epa_out[base + lane + 1u],
                epa_out[base + lane + 2u], epa_out[base + lane + 3u]);
            if (!finite4(values)) {
                write_contact(i, vec3<f32>(0.0), 0.0, vec3<f32>(0.0), vec3<f32>(0.0), STATUS_FALLBACK);
                atomicOr(&resident_status[0], FAULT_NONFINITE);
                return;
            }
        }
    } else {
        origin = world_xf_of(pair_a[i]).position.xyz;
        let towards = unit_or_zero(world_xf_of(pair_b[i]).position.xyz - origin);
        normal = select(towards, vec3<f32>(0.0, 1.0, 0.0), all(towards == vec3<f32>(0.0)));
        if (undecided) { normal = gjk_simplex_in[i * SIMPLEX_STRIDE].xyz; }
        normal = box_start(pair_a[i], pair_b[i], normal, origin);
    }
    write_contact(i, vec3<f32>(0.0), 0.0, vec3<f32>(0.0), vec3<f32>(0.0), STATUS_NONE);
    convex_manifold(i, normal, origin, skin);
}
