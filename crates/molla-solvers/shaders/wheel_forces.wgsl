// Ground forces of every wheel for one substep, one thread per wheel: a ray
// straight down to the ground, the normal load, the slip kinematics with
// relaxed slips, the tyre model and the wrench on the wheel body.
// Prefixed with tire_models.wgsl.

struct Transform {
    position: vec4<f32>,
    rotation: vec4<f32>,
};

struct SpatialVec {
    linear: vec4<f32>,
    angular: vec4<f32>,
};

struct Wheel {
    // Local hub; w radius.
    hub: vec4<f32>,
    // Local heading in the heading body; w spin sign.
    heading: vec4<f32>,
    // Local spin axle in the wheel body; w normal stiffness.
    axle: vec4<f32>,
    // Local centre of mass of the wheel body; w normal damping.
    com: vec4<f32>,
    // Wheel body, heading body, tyre slot.
    ids: vec4<u32>,
    // Contact mass, low speed, top and bottom of the grounds.
    params: vec4<f32>,
};

struct Ground {
    position: vec4<f32>,
    rotation: vec4<f32>,
    // Half extents; w fallback friction.
    half: vec4<f32>,
    // Friction grid origin x, z and cell size x, z.
    grid: vec4<f32>,
    // Grid cols, rows, first value, 1 with a grid.
    dims: vec4<u32>,
    // World bounds min x, min z, max x, max z.
    bounds: vec4<f32>,
};

struct Sample {
    // Ground force on the wheel; w normal load.
    force: vec4<f32>,
    // Contact point on the tyre; w 1 in contact.
    point: vec4<f32>,
    // Ground normal; w friction.
    normal: vec4<f32>,
    // Rolling axle; w aligning moment.
    axle: vec4<f32>,
    // Slip ratio, slip angle, camber, speed.
    slips: vec4<f32>,
    // Ground hit point; w ground index, -1 without one.
    ground: vec4<f32>,
    // Torque about the centre of mass; w rolling moment.
    torque: vec4<f32>,
};

struct Uniforms {
    count: u32,
    grounds: u32,
    substep: u32,
    _p0: u32,
    dt: f32,
    _p1: f32,
    _p2: f32,
    _p3: f32,
};

@group(0) @binding(0) var<storage, read> body_q: array<Transform>;
@group(0) @binding(1) var<storage, read> body_qd: array<SpatialVec>;
@group(0) @binding(2) var<storage, read_write> body_f: array<SpatialVec>;
@group(0) @binding(3) var<storage, read> wheels: array<Wheel>;
@group(0) @binding(4) var<storage, read> grounds: array<Ground>;
@group(0) @binding(5) var<storage, read> friction_values: array<f32>;
@group(0) @binding(6) var<storage, read_write> transients: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> samples: array<Sample>;
@group(1) @binding(0) var<storage, read> models: array<vec2<u32>>;
@group(1) @binding(1) var<storage, read> brushes: array<Brush>;
@group(1) @binding(2) var<storage, read> mfs: array<Mf>;
@group(2) @binding(0) var<uniform> u: Uniforms;

fn rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn unrotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return rotate(vec4<f32>(-q.xyz, q.w), v);
}

fn normalize_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l = length(v);
    if (l > 1.0e-12) { return v / l; }
    return fallback;
}

fn tire_eval(slot: u32, s: Slip) -> Eval {
    let model = models[slot];
    if (model.x == 0u) {
        return brush_eval(brushes[model.y], s);
    }
    return mf_eval(mfs[model.y], s);
}

struct Hit {
    point: vec3<f32>,
    normal: vec3<f32>,
    // Distance along the ray; negative without a hit.
    t: f32,
};

// Entry of the downward ray from `origin` into a box, within `reach`.
fn box_hit(g: Ground, origin: vec3<f32>, reach: f32) -> Hit {
    var miss: Hit;
    miss.t = -1.0;
    let o = unrotate(g.rotation, origin - g.position.xyz);
    let d = unrotate(g.rotation, vec3<f32>(0.0, -1.0, 0.0));
    var near = -1.0e30;
    var far = 1.0e30;
    var face = vec3<f32>(0.0, 1.0, 0.0);
    for (var a = 0u; a < 3u; a = a + 1u) {
        let h = g.half[a];
        if (abs(d[a]) < 1.0e-12) {
            if (abs(o[a]) > h) { return miss; }
            continue;
        }
        let t1 = (-h - o[a]) / d[a];
        let t2 = (h - o[a]) / d[a];
        let enter = min(t1, t2);
        if (enter > near) {
            near = enter;
            var n = vec3<f32>(0.0);
            n[a] = -sign(d[a]);
            face = n;
        }
        far = min(far, max(t1, t2));
    }
    if (near > far || far < 0.0 || near < 0.0 || near > reach) { return miss; }
    var hit: Hit;
    hit.t = near;
    hit.point = origin + near * vec3<f32>(0.0, -1.0, 0.0);
    hit.normal = rotate(g.rotation, face);
    return hit;
}

fn ground_friction(g: Ground, point: vec3<f32>) -> f32 {
    if (g.dims.w == 0u) { return g.half.w; }
    let local = unrotate(g.rotation, point - g.position.xyz);
    let x = (local.x - g.grid.x) / g.grid.z;
    let z = (local.z - g.grid.y) / g.grid.w;
    if (x < 0.0 || z < 0.0 || x >= f32(g.dims.x) || z >= f32(g.dims.y)) { return g.half.w; }
    let cell = u32(floor(z)) * g.dims.x + u32(floor(x));
    return friction_values[g.dims.z + cell];
}

fn relax(state: f32, vs: f32, sigma: f32, transport: f32, dt: f32) -> f32 {
    let s = max(sigma, 1.0e-4);
    return (s * state - dt * vs) / (s + dt * abs(transport));
}

@compute @workgroup_size(64)
fn wheel_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.count) { return; }
    let w = wheels[i];
    let body = w.ids.x;
    let dt = u.dt;
    let slot = u.substep * u.count + i;
    var sample: Sample;
    sample.ground = vec4<f32>(0.0, 0.0, 0.0, -1.0);

    // Wheel pose and the ground under the hub.
    let pose = body_q[body];
    let hub = pose.position.xyz + rotate(pose.rotation, w.hub.xyz);
    let origin = vec3<f32>(hub.x, w.params.z + 1.0, hub.z);
    let reach = w.params.z - w.params.w + 2.0;
    var best: Hit;
    best.t = -1.0;
    var ground = 0u;
    for (var k = 0u; k < u.grounds; k = k + 1u) {
        let g = grounds[k];
        if (hub.x < g.bounds.x || hub.x > g.bounds.z || hub.z < g.bounds.y || hub.z > g.bounds.w) {
            continue;
        }
        let h = box_hit(g, origin, reach);
        if (h.t >= 0.0 && (best.t < 0.0 || h.t < best.t)) {
            best = h;
            ground = k;
        }
    }
    var n = best.normal;
    if (n.y < 0.0) { n = -n; }
    if (best.t < 0.0 || n.y < 1.0e-6) {
        transients[i] = vec2<f32>(0.0);
        samples[slot] = sample;
        return;
    }
    n = normalize_or(n, vec3<f32>(0.0, 1.0, 0.0));
    let friction = ground_friction(grounds[ground], best.point);
    sample.normal = vec4<f32>(n, friction);
    sample.ground = vec4<f32>(best.point, f32(ground));
    let radius = w.hub.w;
    let distance = dot(hub - best.point, n);
    let penetration = radius - distance;
    if (penetration <= 0.0) {
        transients[i] = vec2<f32>(0.0);
        samples[slot] = sample;
        return;
    }

    // Contact frame, normal load and slip velocities.
    let qd = body_qd[body];
    let center = pose.position.xyz + rotate(pose.rotation, w.com.xyz);
    let velocity = qd.linear.xyz + cross(qd.angular.xyz, hub - center);
    let heading_pose = body_q[w.ids.y];
    let heading = rotate(heading_pose.rotation, w.heading.xyz);
    let world_axle = normalize_or(rotate(pose.rotation, w.axle.xyz), vec3<f32>(0.0)) * w.heading.w;
    let spin_raw = dot(qd.angular.xyz, world_axle);
    let fz = max(w.axle.w * penetration - w.com.w * dot(velocity, n), 0.0);
    let long = normalize_or(heading - n * dot(heading, n), vec3<f32>(1.0, 0.0, 0.0));
    let lat = cross(n, long);
    var axle = normalize_or(world_axle, lat);
    var spin = spin_raw;
    if (dot(world_axle, lat) < 0.0) { spin = -spin_raw; }
    if (dot(axle, lat) < 0.0) { axle = -axle; }
    let gamma = asin(clamp(dot(axle, n), -1.0, 1.0));
    let v_long = dot(velocity, long);
    let v_lat = dot(velocity, lat);
    let rolling_radius = radius - penetration / 3.0;
    let vsx = v_long - spin * rolling_radius;
    let low = max(w.params.y, 1.0e-3);
    let standstill = 0.5 * (1.0 + cos(PI * min(abs(v_long) / low, 1.0)));

    // Compliance at zero slip, floored so the contact spring stays stable.
    var slip: Slip;
    slip.kappa = 0.0;
    slip.alpha = 0.0;
    slip.gamma = gamma;
    slip.fz = fz;
    slip.vx = abs(v_long);
    slip.friction = friction;
    slip.pressure = 0.0;
    slip.model = w.ids.z;
    let c = tire_eval(w.ids.z, slip);
    let contact_mass = w.params.x;
    var relax_x = c.relax_x;
    var relax_y = c.relax_y;
    if (contact_mass > 0.0) {
        relax_x = max(relax_x, 2.0 * c.kx * dt * dt / contact_mass);
        relax_y = max(relax_y, 2.0 * c.ky * dt * dt / contact_mass);
    }

    // Relaxed slips, scaled together past the slip limits.
    let rolling = min(abs(spin * rolling_radius), abs(v_long));
    let transport = abs(v_long) + standstill * (rolling - abs(v_long));
    let previous = transients[i];
    var kappa = relax(previous.x, vsx, relax_x, transport, dt);
    var tan_alpha = relax(previous.y, -v_lat, relax_y, transport, dt);
    let scale = min(min(2.0 / abs(kappa), 3.0 / abs(tan_alpha)), 1.0);
    kappa = scale * kappa;
    tan_alpha = scale * tan_alpha;
    transients[i] = vec2<f32>(kappa, tan_alpha);

    // Tyre forces read in the travel direction, blended at standstill toward the
    // mean of both directions except the rolling moment, which fades at rest on
    // its own, with low-speed carcass damping capped at the grip.
    var direction = 1.0;
    if (v_long < 0.0) { direction = -1.0; }
    slip.alpha = atan(tan_alpha);
    slip.kappa = direction * kappa;
    let e = tire_eval(w.ids.z, slip);
    var f = vec4<f32>(direction * e.fx, e.fy, direction * e.mz, direction * e.my);
    if (standstill > 0.0) {
        slip.kappa = -direction * kappa;
        let o = tire_eval(w.ids.z, slip);
        let other = vec3<f32>(-direction * o.fx, o.fy, -direction * o.mz);
        f = vec4<f32>(f.xyz + standstill * (0.5 * (f.xyz + other) - f.xyz), f.w);
    }
    var tangent = long * f.x + lat * f.y;
    if (contact_mass > 0.0 && abs(v_long) < low) {
        let limit = 0.5 * contact_mass / dt;
        let kx = c.kx / max(relax_x, 1.0e-6);
        let ky = c.ky / max(relax_y, 1.0e-6);
        let damp_x = standstill * min(2.0 * sqrt(kx * contact_mass), limit);
        let damp_y = standstill * min(2.0 * sqrt(ky * contact_mass), limit);
        tangent = tangent - long * (damp_x * vsx) - lat * (damp_y * v_lat);
        let magnitude = length(tangent);
        if (magnitude > c.grip && magnitude > 0.0) {
            tangent = tangent * (c.grip / magnitude);
        }
    }

    // Wrench on the wheel body and the sample of this substep.
    let force = tangent + n * fz;
    let point = hub - n * radius;
    let aligning = f.z;
    let rolling_moment = f.w;
    let torque = cross(point - center, force) + n * aligning + axle * rolling_moment;
    let wrench = body_f[body];
    body_f[body] = SpatialVec(
        vec4<f32>(wrench.linear.xyz + force, wrench.linear.w),
        vec4<f32>(wrench.angular.xyz + torque, wrench.angular.w),
    );
    sample.force = vec4<f32>(force, fz);
    sample.point = vec4<f32>(point, 1.0);
    sample.axle = vec4<f32>(axle, aligning);
    sample.slips = vec4<f32>(kappa, slip.alpha, gamma, v_long);
    sample.torque = vec4<f32>(torque, rolling_moment);
    samples[slot] = sample;
}
