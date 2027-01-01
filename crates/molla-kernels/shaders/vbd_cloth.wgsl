// Vertex Block Descent (VBD) cloth solver — WGSL port.
//
// Reference: Chen, Liu, Yang & Yuksel, "Vertex Block Descent" (2024,
// SIGGRAPH); Giles, Diaz & Yuksel, "Augmented Vertex Block Descent"
// (2025). Algorithm structure copied from Newton's
// `xtra/newton/newton/_src/solvers/vbd/particle_vbd_kernels.py`
// (see `forward_step`, `solve_elasticity`, `update_velocity`).
//
// Outer loop (host-side): for each substep,
//   1. predict        — inertial target y = x + dt·v + dt²·g.
//   2. for `iters` block iterations:
//        for each colour k:
//           solve_color(k) — every vertex in colour k assembles its
//             3×3 Hessian H = m/dt² · I + Σ H_e and gradient
//             g = m/dt² · (x - y) + Σ f_e from incident springs
//             (stretch + bending, both as Hookean springs; bending
//             springs are the skip-one diagonals already laid out by
//             the `add_cloth_grid` builder), and writes
//                x ← x - H⁻¹ · g
//             back into `particle_q`. Within a colour, no two threads
//             share a vertex => race-free.
//        end for-colour
//   3. velocity_recovery — v = (x - x_prev) / dt.
//
// Augmented VBD (rigid coupling) is implemented as a soft penalty
// against shape SDFs in the same per-vertex block: penetration
// depth contributes a spring-like force + Hessian to the vertex
// block. This is the simplest AVBD variant — no augmented-Lagrangian
// dual updates, no friction; sufficient for a kinematic-rigid drape
// demo, and the right scope for v1 per the stage's deferral note.

struct Uniforms {
    particle_count:    u32,
    spring_count:      u32,
    /// Number of vertex colours. The host dispatches one
    /// `solve_color` pass per colour per outer iteration.
    color_count:       u32,
    /// Slot in `particle_color_offsets` for the colour the current
    /// `solve_color` dispatch targets. Repurposed as `shape_count`
    /// for `apply_shape_contacts`.
    color_index:       u32,
    /// Number of valid invocations in this dispatch — particle count
    /// for predict / velocity / shape contacts, particles-in-colour
    /// for `solve_color`.
    work_count:        u32,
    dt:                f32,
    linear_damping:    f32,
    /// Stiffness of the soft-contact penalty against rigid SDFs.
    /// 0 = disable contacts entirely. Recommended ~1e5 N/m for a
    /// 1cm particle radius cloth.
    contact_stiffness: f32,
    /// AVBD mode: 0 = soft (Stage 20), 1 = hard (Stage 20.1
    /// augmented-Lagrangian dual updates).
    is_hard:           u32,
    /// Substep parity selecting the friction-load table read this substep.
    load_parity:       u32,
    contact_damping:   f32,
    friction_epsilon:  f32,
    /// 1 in the last outer iteration, which records the loads of the next substep.
    record_loads:      u32,
    /// Soft pair entries per particle; 0 without soft pairs.
    vt_slots:          u32,
    /// Soft pair contact margin.
    vt_margin:         f32,
    /// Soft pair penalty stiffness, kept without rigid shapes.
    vt_stiffness:      f32,
    /// Wind velocity.
    wind_x:            f32,
    wind_y:            f32,
    wind_z:            f32,
    /// Air density times the pressure and friction drag coefficients.
    air_normal:        f32,
    air_friction:      f32,
    /// One when every particle has its own wind.
    wind_varies:       f32,
    pad_air1:          f32,
    pad_air2:          f32,
};

const MAX_STRETCH_DISABLED: f32 = 1.0;
const CACHE_PREVIOUS_TETS: bool = false;
const LOCAL_MATERIAL_TRIAL: bool = false;
var<private> material_trial_enabled: bool;
var<private> seed_pass: bool;
var<private> seed_touch: bool;
var<private> material_trial_nodes: vec2<u32>;
var<private> material_trial_delta: array<vec3<f32>, 2>;

fn material_displacement(node: u32) -> vec3<f32> {
    if LOCAL_MATERIAL_TRIAL && material_trial_enabled {
        if node == material_trial_nodes.x { return material_trial_delta[0]; }
        if node == material_trial_nodes.y { return material_trial_delta[1]; }
    }
    return particle_delta[node].xyz;
}
const IDENTITY3 = mat3x3<f32>(
    vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, 1.0),
);

// ── Group 0: read-only model topology + state-in ────────────────────
@group(0) @binding(0) var<storage, read>      particle_q_in:    array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>      particle_qd_in:   array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>      particle_inv_mass: array<f32>;
@group(0) @binding(3) var<storage, read>      particle_radius:  array<f32>;
@group(0) @binding(4) var<storage, read>      particle_world:   array<i32>;
@group(0) @binding(5) var<storage, read>      gravity:          array<vec4<f32>>;
@group(0) @binding(6) var<storage, read>      particle_rest:    array<vec4<f32>>;
// Wind at each particle.
@group(0) @binding(7) var<storage, read>      particle_wind:    array<vec4<f32>>;

// ── Group 1: spring topology + per-vertex CSR adjacency ─────────────
@group(1) @binding(0) var<storage, read>      spring_a:                 array<u32>;
@group(1) @binding(1) var<storage, read>      spring_b:                 array<u32>;
@group(1) @binding(2) var<storage, read>      spring_rest_length:       array<f32>;
/// Per-spring stiffness (N/m). Computed from XPBD compliance at
/// build time as `k = 1 / max(α, ε)`.
@group(1) @binding(3) var<storage, read>      spring_stiffness:         array<f32>;
/// Per-vertex CSR offsets into `vertex_adjacent_springs`. Length
/// `particle_count + 1`.
@group(1) @binding(4) var<storage, read>      vertex_adj_offsets:       array<u32>;
/// Flat list of spring indices for each vertex.
@group(1) @binding(5) var<storage, read>      vertex_adj_springs:       array<u32>;
/// CSR offsets into `particle_indices_by_color`.
@group(1) @binding(6) var<storage, read>      particle_color_offsets:   array<u32>;
/// Particle indices sorted by colour.
@group(1) @binding(7) var<storage, read>      particle_indices_by_color: array<u32>;
@group(1) @binding(8) var<storage, read>      spring_tension_only: array<u32>;

// ── Group 2: read/write working state ───────────────────────────────
/// Current iterate of vertex positions (overwritten each block solve).
@group(2) @binding(0) var<storage, read_write> particle_q:  array<vec4<f32>>;
/// Output velocities (filled by `velocity_recovery`).
@group(2) @binding(1) var<storage, read_write> particle_qd: array<vec4<f32>>;
/// Per-particle displacement from the input position.
@group(2) @binding(2) var<storage, read_write> particle_delta: array<vec4<f32>>;
/// Inertial displacement target dt·(v_n + dt·g).
@group(2) @binding(3) var<storage, read_write> inertia_y:   array<vec4<f32>>;
/// Hard-mode AVBD per-particle augmented-Lagrangian multiplier λ
/// (one scalar per particle, applied along the most-penetrating
/// contact normal). Updated once per outer iteration by
/// `update_dual`. Soft mode leaves it untouched.
@group(2) @binding(4) var<storage, read_write> contact_lambda: array<f32>;
/// Per particle p: [4p] explicit seed step and contact flag (-1 unseeded, 0 free, 1 touching),
/// [4p + 1] and [4p + 2] the upper block Hessian, [4p + 3] last substep's acceleration and
/// whether it is set; then one mass-weighted mean seed step per body.
@group(2) @binding(5) var<storage, read_write> seed_scratch: array<vec4<f32>>;
/// Body count, body of each particle (NO_BODY for lone particles), body offsets and the
/// particles of each body.
@group(2) @binding(6) var<storage, read_write> seed_bodies: array<u32>;
/// Soft contact pairs of the step, `vt_slots` entries per particle of pair index * 4 + role, the
/// entry count per particle, each particle's reference offset and travel bound, and the flag
/// raised when the bound shortens a step.
@group(2) @binding(7) var<storage, read_write> vt_pairs: array<SoftPair>;
@group(2) @binding(8) var<storage, read_write> vt_entries: array<u32>;
@group(2) @binding(9) var<storage, read_write> vt_entry_count: array<u32>;
@group(2) @binding(10) var<storage, read_write> vt_frames: array<vec4<f32>>;
@group(2) @binding(11) var<storage, read_write> vt_capped: array<atomic<u32>>;

// ── Group 3: per-dispatch uniforms ──────────────────────────────────
@group(3) @binding(0) var<uniform>             u: Uniforms;

// ── Group 4: rigid shape collision data (Augmented VBD soft path) ──
struct Transform {
    position: vec4<f32>,
    rotation: vec4<f32>,
};
@group(4) @binding(0) var<storage, read>       shape_geom_kind:  array<u32>;
@group(4) @binding(1) var<storage, read>       shape_geom_data:  array<vec4<f32>>;
@group(4) @binding(2) var<storage, read>       shape_body:       array<i32>;
@group(4) @binding(3) var<storage, read>       shape_transform:  array<Transform>;
@group(4) @binding(4) var<storage, read>       body_q:           array<Transform>;

// ── Group 5: tetrahedra (Stage 20.2 volumetric soft bodies) ────────
// All arrays length-1 dummies when `tet_count == 0` so the bind
// group always has 8 entries; the per-vertex tet loop bails out
// immediately on an empty CSR.
//
// `tet_indices` is flat 4 u32s per tet (matching the host model).
// `tet_dm_inv_x/y/z` are the columns of the inverse rest-state basis.
// `tet_rest_volume / tet_mu / tet_lambda` carry the per-element
// material params.
// `vertex_adj_tets_offsets / vertex_adj_tets` are the per-vertex CSR
// of (tet_id, v_order) pairs.
// Mat3 stored as three padded columns (matches `GpuMat3`, same
// layout as `body_inertia` in `integrate_bodies.wgsl`).
struct Mat3Cols {
    col0: vec4<f32>,
    col1: vec4<f32>,
    col2: vec4<f32>,
};
@group(5) @binding(0) var<storage, read>       tet_indices:                  array<u32>;
@group(5) @binding(1) var<storage, read>       tet_dm_inv:                   array<Mat3Cols>;
@group(5) @binding(2) var<storage, read>       tet_rest_volume:              array<f32>;
@group(5) @binding(3) var<storage, read>       tet_mu:                       array<f32>;
@group(5) @binding(4) var<storage, read>       tet_lambda:                   array<f32>;
@group(5) @binding(5) var<storage, read>       vertex_adj_tets_offsets:      array<u32>;
@group(5) @binding(6) var<storage, read>       vertex_adj_tets:              array<u32>;
// Stage 20.2 — per-vertex CABLE bending CSR. Each entry is 4 u32s
// `(v_prev, v_mid, v_next, role)` packed flat; per-entry stiffness
// is stored in the parallel `vertex_cable_bending_k` array. Empty
// when no cable has a positive bending stiffness.
@group(5) @binding(7) var<storage, read>       vertex_cable_bend_offsets:    array<u32>;
@group(5) @binding(8) var<storage, read>       vertex_cable_bend_entries:    array<u32>;
@group(5) @binding(9) var<storage, read>       vertex_cable_bend_k:          array<f32>;
// Stage 20.3 — per-tet plasticity state. F_p and ε_p are read-write
// because the `plasticity_return_map` entry point mutates them in
// place once per substep; `solve_color` only reads F_p (for the
// elastic Neo-Hookean computation). Yield + hardening are read-only
// material params.
@group(5) @binding(10) var<storage, read_write> tet_f_plastic:                array<Mat3Cols>;
@group(5) @binding(11) var<storage, read_write> tet_plastic_strain:           array<f32>;
@group(5) @binding(12) var<storage, read>       tet_yield_stress:             array<f32>;
@group(5) @binding(13) var<storage, read>       tet_hardening:                array<f32>;
// Stage 20.4 — kinematic-hardening back-stress α (3×3 symmetric tensor)
// + the per-tet kinematic-hardening modulus c. Both default-zero in
// back-compat models (Stage 20.3 path); the return-mapping kernel
// short-circuits the back-stress branch when c == 0.
@group(5) @binding(14) var<storage, read_write> tet_back_stress:              array<Mat3Cols>;
@group(5) @binding(15) var<storage, read>       tet_kinematic_hardening:      array<f32>;
@group(5) @binding(16) var<storage, read>       tet_viscosity: array<vec2<f32>>;

const KIND_SPHERE:   u32 = 0u;
const KIND_PLANE:    u32 = 1u;
const KIND_BOX:      u32 = 2u;
const KIND_CAPSULE:  u32 = 3u;
const KIND_CYLINDER: u32 = 4u;
const KIND_SKIP:     u32 = 0xffu;
const STATIC_BODY:   i32 = -1;

// ─────────────────────────────────────────────────────────────────
// Predict: inertial target y = x + dt·v + dt²·g in inertia_y.xyz, with zero displacement for
// `seed_forces`. `seed_body_means` and `seed_start` then set the start the CPU solver uses.
// ─────────────────────────────────────────────────────────────────
@compute @workgroup_size(64)
fn predict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.work_count) { return; }

    let x = particle_q_in[i].xyz;
    particle_delta[i] = vec4<f32>(0.0);
    // Reset the AVBD dual variable at the start of each substep —
    // contact lambdas are *substep*-local (they decay back through
    // velocity recovery; persisting them across substeps over-pushes
    // particles out of the surface).
    contact_lambda[i] = 0.0;

    let inv_m = particle_inv_mass[i];
    if (inv_m <= 0.0) {
        // Pinned: displacement and velocity are zero.
        particle_q[i]  = vec4<f32>(x, 0.0);
        particle_qd[i] = vec4<f32>(0.0);
        inertia_y[i]   = vec4<f32>(0.0);
        return;
    }
    let kick = particle_fall(i) / u.dt;
    let y = (particle_qd_in[i].xyz * max(0.0, 1.0 - u.linear_damping * u.dt) + kick) * u.dt;
    inertia_y[i]    = vec4<f32>(y, 0.0);
    particle_q[i]   = vec4<f32>(x, 0.0);
    particle_qd[i]  = vec4<f32>(y / u.dt, 0.0); // tentative; rewritten by velocity_recovery
}

// Velocity change over dt of the air drag on the cloth triangles around particle `i`,
// each sharing `-½ ρ A (C_n |u_n| u_n n + C_t |u_t| u_t)` equally among its corners.
fn air_velocity_change(i: u32, inv_m: f32) -> vec3<f32> {
    if (u.air_normal == 0.0 && u.air_friction == 0.0) {
        return vec3<f32>(0.0);
    }
    let uniform_wind = vec3<f32>(u.wind_x, u.wind_y, u.wind_z);
    var dv = vec3<f32>(0.0);
    var rate = 0.0;
    for (var slot = vertex_adj_membranes_offsets[i]; slot < vertex_adj_membranes_offsets[i + 1u]; slot += 2u) {
        let tri = vertex_adj_membranes[slot];
        let a = membrane_indices[3u * tri];
        let b = membrane_indices[3u * tri + 1u];
        let c = membrane_indices[3u * tri + 2u];
        let xa = particle_q_in[a].xyz;
        let cr = cross(particle_q_in[b].xyz - xa, particle_q_in[c].xyz - xa);
        let twice_area = length(cr);
        if (twice_area <= 0.0) {
            continue;
        }
        let n = cr / twice_area;
        var wind = uniform_wind;
        if (u.wind_varies > 0.5) {
            // Mean of the corners, exact where they are equal.
            let first = particle_wind[a].xyz;
            wind = first + ((particle_wind[b].xyz - first) + (particle_wind[c].xyz - first)) / 3.0;
        }
        let rel = (particle_qd_in[a].xyz + particle_qd_in[b].xyz + particle_qd_in[c].xyz) / 3.0 - wind;
        let un = dot(rel, n);
        let ut = rel - n * un;
        let utl = length(ut);
        let scale = twice_area / 12.0 * inv_m * u.dt;
        dv -= (n * (u.air_normal * abs(un) * un) + ut * (u.air_friction * utl)) * scale;
        rate += (u.air_normal * abs(un) + u.air_friction * utl) * scale;
    }
    return dv / max(1.0, rate);
}

// Free step over dt of gravity and the air drag.
fn particle_fall(i: u32) -> vec3<f32> {
    let g = gravity[u32(max(particle_world[i], 0))].xyz;
    return (g * u.dt + air_velocity_change(i, particle_inv_mass[i])) * u.dt;
}

@compute @workgroup_size(64)
fn seed_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.particle_count { return; }
    seed_pass = true;
    seed_touch = false;
    seed_scratch[4u * gid.x] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    solve_vertex(gid.x, true, false);
}

const NO_BODY: u32 = 0xffffffffu;
const SEED_STIFFNESS: f32 = 10.0;

// Clamps a seed step to the ball whose diameter runs from zero to the free-fall step `fall`.
fn seed_step(step: vec3<f32>, fall: vec3<f32>) -> vec3<f32> {
    let centre = fall * 0.5;
    let radius = length(centre);
    let off = step - centre;
    let len = length(off);
    if len > radius { return centre + off * (radius / len); }
    return step;
}

// Last substep's displacement increment dt² a, or the free fall without one.
fn seed_lagged(i: u32) -> vec3<f32> {
    let accel = seed_scratch[4u * i + 3u];
    return select(particle_fall(i), accel.xyz * (u.dt * u.dt), accel.w > 0.5);
}

var<workgroup> seed_sum: array<vec4<f32>, 64>;
var<workgroup> seed_marks: array<u32, 64>;
var<workgroup> seed_total: u32;

// One workgroup per body: whether it is pinned (bit 0) or touching (bit 1), and its mass-weighted
// mean lagged step, kept only for unpinned bodies in contact.
@compute @workgroup_size(64)
fn seed_body_means(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let n = u.particle_count;
    if lane == 0u {
        seed_total = seed_bodies[0];
    }
    let bodies = workgroupUniformLoad(&seed_total);
    for (var b = wid.x; b < bodies; b += groups.x) {
        let lo = seed_bodies[1u + n + b];
        let hi = seed_bodies[2u + n + b];
        var sum = vec4<f32>(0.0);
        var flags = 0u;
        for (var k = lo + lane; k < hi; k += 64u) {
            let p = seed_bodies[2u + n + bodies + k];
            let inv_m = particle_inv_mass[p];
            if inv_m <= 0.0 {
                flags |= 1u;
                continue;
            }
            let seed = seed_scratch[4u * p].w;
            if seed < 0.0 { continue; }
            if seed > 0.5 { flags |= 2u; }
            sum += vec4<f32>(seed_lagged(p), 1.0) / inv_m;
        }
        seed_sum[lane] = sum;
        seed_marks[lane] = flags;
        workgroupBarrier();
        for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
            if lane < stride {
                seed_sum[lane] += seed_sum[lane + stride];
                seed_marks[lane] |= seed_marks[lane + stride];
            }
            workgroupBarrier();
        }
        if lane == 0u {
            let total = seed_sum[0];
            let marks = seed_marks[0];
            var drift = vec3<f32>(0.0);
            if marks == 2u && total.w > 0.0 {
                drift = total.xyz / total.w;
            }
            seed_scratch[4u * n + b] = vec4<f32>(drift, f32(marks));
        }
        workgroupBarrier();
    }
}

// Start of the solve: y for unseeded particles and free bodies; else the body's mean lagged step
// plus, along g, the explicit and block-Newton steps relative to it, blended by block stiffness.
@compute @workgroup_size(64)
fn seed_start(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= u.particle_count || particle_inv_mass[i] <= 0.0 { return; }
    var delta = inertia_y[i].xyz;
    let seed = seed_scratch[4u * i];
    if u.color_index == 1u && seed.w >= 0.0 {
        let body = seed_bodies[1u + i];
        var flags = select(0u, 2u, seed.w > 0.5);
        var drift = select(vec3<f32>(0.0), seed_lagged(i), seed.w > 0.5);
        if body != NO_BODY {
            let mean = seed_scratch[4u * u.particle_count + body];
            flags = u32(mean.w);
            drift = mean.xyz;
        }
        if flags != 0u {
            let fall = particle_fall(i);
            let inertia = 1.0 / (particle_inv_mass[i] * u.dt * u.dt);
            let r0 = seed_scratch[4u * i + 1u];
            let r1 = seed_scratch[4u * i + 2u];
            let block = mat3x3<f32>(
                vec3<f32>(r0.x, r0.y, r0.z),
                vec3<f32>(r0.y, r0.w, r1.x),
                vec3<f32>(r0.z, r1.x, r1.y),
            ) * (1.0 / inertia);
            let gap = seed.xyz - drift;
            let down = normalize(fall);
            let ratio = dot(down, block * down) - 1.0;
            let weight = 1.0 / (1.0 + max(ratio, 0.0) / SEED_STIFFNESS);
            let det = determinant(block);
            let newton = select(vec3<f32>(0.0), mat3_inverse(block) * gap, abs(det) >= 1e-20);
            let lift = weight * dot(gap, down) + (1.0 - weight) * dot(newton, down);
            delta = inertia_y[i].xyz - fall + seed_step(drift + down * lift, fall);
        }
    }
    delta = vt_truncate(i, delta);
    particle_delta[i] = vec4<f32>(delta, 0.0);
    particle_q[i] = vec4<f32>(particle_q_in[i].xyz + delta, 0.0);
}

@compute @workgroup_size(64)
fn residual_seed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= u.particle_count { return; }
    particle_delta[i] = vec4<f32>(0.0);
    inertia_y[i] = vec4<f32>(0.0);
    if particle_inv_mass[i] <= 0.0 { return; }
    let g = gravity[u32(max(particle_world[i], 0))].xyz;
    inertia_y[i] = vec4<f32>((particle_qd_in[i].xyz + g * u.dt) * u.dt, 0.0);
    particle_delta[i] = vec4<f32>(particle_qd[i].xyz * u.dt, 0.0);
}

@compute @workgroup_size(64)
fn retarget(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= u.particle_count { return; }
    inertia_y[i] = vec4<f32>(0.0);
    if particle_inv_mass[i] <= 0.0 { return; }
    let g = gravity[u32(max(particle_world[i], 0))].xyz;
    inertia_y[i] = vec4<f32>((particle_qd_in[i].xyz + g * u.dt) * u.dt, 0.0);
}

// ─────────────────────────────────────────────────────────────────
// Quaternion + transform helpers (mirror xpbd_particles.wgsl).
// ─────────────────────────────────────────────────────────────────
fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qv = q.xyz;
    let t = 2.0 * cross(qv, v);
    return v + q.w * t + cross(qv, t);
}
fn quat_conj(q: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.x, -q.y, -q.z, q.w);
}
fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    );
}
fn xf_compose(parent: Transform, local: Transform) -> Transform {
    var out: Transform;
    out.position = vec4<f32>(parent.position.xyz + quat_rotate(parent.rotation, local.position.xyz), 0.0);
    out.rotation = quat_mul(parent.rotation, local.rotation);
    return out;
}
fn xf_inverse(xf: Transform) -> Transform {
    let inv_rot = quat_conj(xf.rotation);
    var out: Transform;
    out.rotation = inv_rot;
    out.position = vec4<f32>(-quat_rotate(inv_rot, xf.position.xyz), 0.0);
    return out;
}
fn world_xf_of(shape: u32) -> Transform {
    let body = shape_body[shape];
    let local = shape_transform[shape];
    if (body == STATIC_BODY) {
        return local;
    }
    return xf_compose(body_q[u32(body)], local);
}

// SDF helpers — the same rules as in xpbd_particles.wgsl, so the contact
// model stays consistent across solvers.
fn sd_sphere(p: vec3<f32>, xf: Transform, radius: f32) -> vec4<f32> {
    let d = p - xf.position.xyz;
    let len = length(d);
    if (len < 1e-9) { return vec4<f32>(0.0, 1.0, 0.0, -radius); }
    return vec4<f32>(d / len, len - radius);
}
fn sd_plane(p: vec3<f32>, xf: Transform, n_local: vec3<f32>) -> vec4<f32> {
    let n_world = normalize(quat_rotate(xf.rotation, n_local));
    return vec4<f32>(n_world, dot(p - xf.position.xyz, n_world));
}
fn sd_box(p: vec3<f32>, xf: Transform, half: vec3<f32>) -> vec4<f32> {
    let inv = xf_inverse(xf);
    let p_local = inv.position.xyz + quat_rotate(inv.rotation, p);
    let q = abs(p_local) - half;
    let side = select(vec3<f32>(-1.0), vec3<f32>(1.0), p_local >= vec3<f32>(0.0));
    let outside = max(q, vec3<f32>(0.0));
    let outside_len = length(outside);
    let inside_d = min(max(q.x, max(q.y, q.z)), 0.0);
    let sd = outside_len + inside_d;
    var n_local: vec3<f32>;
    if (outside_len > 1e-9) {
        n_local = side * (outside / outside_len);
    } else {
        var n = vec3<f32>(0.0, 1.0, 0.0);
        if (q.x >= q.y && q.x >= q.z) {
            n = vec3<f32>(side.x, 0.0, 0.0);
        } else if (q.y >= q.z) {
            n = vec3<f32>(0.0, side.y, 0.0);
        } else {
            n = vec3<f32>(0.0, 0.0, side.z);
        }
        n_local = n;
    }
    let n_world = normalize(quat_rotate(xf.rotation, n_local));
    return vec4<f32>(n_world, sd);
}

// Capsule of half height data.x and radius data.y along local y.
fn sd_capsule(p: vec3<f32>, xf: Transform, data: vec3<f32>) -> vec4<f32> {
    let local = quat_rotate(quat_conj(xf.rotation), p - xf.position.xyz);
    let d = local - vec3<f32>(0.0, clamp(local.y, -data.x, data.x), 0.0);
    let len = length(d);
    let n_local = select(vec3<f32>(1.0, 0.0, 0.0), d / len, len > 1e-9);
    return vec4<f32>(quat_rotate(xf.rotation, n_local), len - data.y);
}

// Cylinder of half height data.x and radius data.y along local y.
fn sd_cylinder(p: vec3<f32>, xf: Transform, data: vec3<f32>) -> vec4<f32> {
    let local = quat_rotate(quat_conj(xf.rotation), p - xf.position.xyz);
    var radial = vec3<f32>(local.x, 0.0, local.z);
    let r = length(radial);
    radial = select(vec3<f32>(1.0, 0.0, 0.0), radial / r, r > 1e-9);
    let axial = vec3<f32>(0.0, select(1.0, -1.0, local.y < 0.0), 0.0);
    let dx = r - data.y;
    let dy = abs(local.y) - data.x;
    let ox = max(dx, 0.0);
    let oy = max(dy, 0.0);
    let outside = sqrt(ox * ox + oy * oy);
    var n_local = select(axial, radial, dx > dy);
    if outside > 1e-9 {
        n_local = (radial * ox + axial * oy) / outside;
    }
    return vec4<f32>(quat_rotate(xf.rotation, n_local), outside + min(max(dx, dy), 0.0));
}

fn shape_sd(p: vec3<f32>, s: u32) -> vec4<f32> {
    let kind = shape_geom_kind[s];
    let xf = world_xf_of(s);
    let data = shape_geom_data[s].xyz;
    if (kind == KIND_SPHERE) { return sd_sphere(p, xf, data.x); }
    if (kind == KIND_PLANE)  { return sd_plane(p, xf, data); }
    if (kind == KIND_BOX)    { return sd_box(p, xf, data); }
    if (kind == KIND_CAPSULE) { return sd_capsule(p, xf, data); }
    if (kind == KIND_CYLINDER) { return sd_cylinder(p, xf, data); }
    return vec4<f32>(0.0, 1.0, 0.0, 1e6);
}

// 3x3 inverse — small, dense, no pivoting (Hessians are SPD).
fn mat3_inverse(m: mat3x3<f32>) -> mat3x3<f32> {
    let a = m[0]; let b = m[1]; let c = m[2];
    let det =
          a.x * (b.y * c.z - b.z * c.y)
        - a.y * (b.x * c.z - b.z * c.x)
        + a.z * (b.x * c.y - b.y * c.x);
    if (abs(det) < 1e-20) {
        // Pseudo-fallback: identity (no update). Caller treats this
        // as "skip the block update".
        return mat3x3<f32>(
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
        );
    }
    let inv_det = 1.0 / det;
    let r0 = vec3<f32>(
         (b.y * c.z - b.z * c.y) * inv_det,
        -(a.y * c.z - a.z * c.y) * inv_det,
         (a.y * b.z - a.z * b.y) * inv_det,
    );
    let r1 = vec3<f32>(
        -(b.x * c.z - b.z * c.x) * inv_det,
         (a.x * c.z - a.z * c.x) * inv_det,
        -(a.x * b.z - a.z * b.x) * inv_det,
    );
    let r2 = vec3<f32>(
         (b.x * c.y - b.y * c.x) * inv_det,
        -(a.x * c.y - a.y * c.x) * inv_det,
         (a.x * b.y - a.y * b.x) * inv_det,
    );
    // Construct columns of the inverse from rows above (transpose).
    return mat3x3<f32>(
        vec3<f32>(r0.x, r1.x, r2.x),
        vec3<f32>(r0.y, r1.y, r2.y),
        vec3<f32>(r0.z, r1.z, r2.z),
    );
}

// Determinant gradient, including singular matrices.
fn cofactor3(m: mat3x3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(
        cofactor_cross(m[1], m[2]),
        cofactor_cross(m[2], m[0]),
        cofactor_cross(m[0], m[1]),
    );
}

fn cofactor_cross(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let product = a.zxy * b.yzx;
    return fma(a.yzx, b.zxy, -product) + fma(-a.zxy, b.yzx, product);
}

// Stage 20.3 — 3×3 SVD via cyclic one-sided Jacobi (mirrors
// `mpm.wgsl`'s `svd3_jacobi` and the CPU oracle in `dense3.rs::svd3`).
// Returns `(U, σ, V)` such that `M = U · diag(σ) · Vᵀ`.
struct Svd3 { u: mat3x3<f32>, s: vec3<f32>, v: mat3x3<f32> };

fn svd3_jacobi(m_in: mat3x3<f32>) -> Svd3 {
    var v = mat3x3<f32>(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
    );
    var a = transpose(m_in) * m_in;
    let max_sweeps: u32 = 16u;
    for (var sweep: u32 = 0u; sweep < max_sweeps; sweep = sweep + 1u) {
        var max_off: f32 = 0.0;
        for (var p: u32 = 0u; p < 3u; p = p + 1u) {
            for (var q: u32 = p + 1u; q < 3u; q = q + 1u) {
                let apq = a[q][p];
                if (abs(apq) > max_off) { max_off = abs(apq); }
                if (abs(apq) < 1.0e-7) { continue; }
                let app = a[p][p];
                let aqq = a[q][q];
                let theta = (aqq - app) / (2.0 * apq);
                var t: f32;
                if (theta >= 0.0) {
                    t = 1.0 / (theta + sqrt(1.0 + theta * theta));
                } else {
                    t = 1.0 / (theta - sqrt(1.0 + theta * theta));
                }
                let c = 1.0 / sqrt(1.0 + t * t);
                let s = t * c;
                let app_new = app - t * apq;
                let aqq_new = aqq + t * apq;
                a[p][p] = app_new;
                a[q][q] = aqq_new;
                a[q][p] = 0.0;
                a[p][q] = 0.0;
                for (var k: u32 = 0u; k < 3u; k = k + 1u) {
                    if (k != p && k != q) {
                        let akp = a[p][k];
                        let akq = a[q][k];
                        a[p][k] = c * akp - s * akq;
                        a[q][k] = s * akp + c * akq;
                        a[k][p] = a[p][k];
                        a[k][q] = a[q][k];
                    }
                }
                for (var k: u32 = 0u; k < 3u; k = k + 1u) {
                    let vkp = v[p][k];
                    let vkq = v[q][k];
                    v[p][k] = c * vkp - s * vkq;
                    v[q][k] = s * vkp + c * vkq;
                }
            }
        }
        if (max_off < 1.0e-7) { break; }
    }
    var sigma: vec3<f32>;
    var u_out = mat3x3<f32>(
        vec3<f32>(0.0, 0.0, 0.0),
        vec3<f32>(0.0, 0.0, 0.0),
        vec3<f32>(0.0, 0.0, 0.0),
    );
    for (var i: u32 = 0u; i < 3u; i = i + 1u) {
        let vi = vec3<f32>(v[i][0], v[i][1], v[i][2]);
        let mvi = m_in * vi;
        let s_norm = length(mvi);
        sigma[i] = s_norm;
        if (s_norm > 1.0e-12) {
            let col = mvi / s_norm;
            u_out[i][0] = col.x;
            u_out[i][1] = col.y;
            u_out[i][2] = col.z;
        } else {
            u_out[i][0] = select(0.0, 1.0, i == 0u);
            u_out[i][1] = select(0.0, 1.0, i == 1u);
            u_out[i][2] = select(0.0, 1.0, i == 2u);
        }
    }
    let detu = determinant(u_out);
    if (detu < 0.0) {
        var min_i: u32 = 0u;
        if (sigma[1] < sigma[min_i]) { min_i = 1u; }
        if (sigma[2] < sigma[min_i]) { min_i = 2u; }
        u_out[min_i][0] = -u_out[min_i][0];
        u_out[min_i][1] = -u_out[min_i][1];
        u_out[min_i][2] = -u_out[min_i][2];
        sigma[min_i] = -sigma[min_i];
    }
    let detv = determinant(v);
    if (detv < 0.0) {
        var min_i: u32 = 0u;
        if (abs(sigma[1]) < abs(sigma[min_i])) { min_i = 1u; }
        if (abs(sigma[2]) < abs(sigma[min_i])) { min_i = 2u; }
        v[min_i][0] = -v[min_i][0];
        v[min_i][1] = -v[min_i][1];
        v[min_i][2] = -v[min_i][2];
        sigma[min_i] = -sigma[min_i];
    }
    return Svd3(u_out, sigma, v);
}

fn tet_displacement_edge(origin: u32, node: u32) -> vec3<f32> {
    return (particle_q_in[node].xyz - particle_q_in[origin].xyz)
        - (particle_rest[node].xyz - particle_rest[origin].xyz);
}

// Rounding remainder from aligned f32 significands.
fn tet_sum_error(a: vec3<f32>, b: vec3<f32>, sum: vec3<f32>) -> vec3<f32> {
    let a_bits = bitcast<vec3<u32>>(a);
    let b_bits = bitcast<vec3<u32>>(b);
    let a_larger = (a_bits & vec3<u32>(0x7fffffffu)) >= (b_bits & vec3<u32>(0x7fffffffu));
    let high = select(b_bits, a_bits, a_larger);
    let low = select(a_bits, b_bits, a_larger);
    let result = bitcast<vec3<u32>>(sum);
    let eh_raw = (high >> vec3<u32>(23u)) & vec3<u32>(255u);
    let el_raw = (low >> vec3<u32>(23u)) & vec3<u32>(255u);
    let es_raw = (result >> vec3<u32>(23u)) & vec3<u32>(255u);
    let eh = max(eh_raw, vec3<u32>(1u));
    let el = max(el_raw, vec3<u32>(1u));
    let es = max(es_raw, vec3<u32>(1u));
    let mh = (high & vec3<u32>(0x7fffffu)) | select(vec3<u32>(), vec3<u32>(0x800000u), eh_raw != vec3<u32>());
    let ml = (low & vec3<u32>(0x7fffffu)) | select(vec3<u32>(), vec3<u32>(0x800000u), el_raw != vec3<u32>());
    let ms = (result & vec3<u32>(0x7fffffu)) | select(vec3<u32>(), vec3<u32>(0x800000u), es_raw != vec3<u32>());
    let base = min(eh, es);
    let difference = (vec3<i32>(mh << (eh - base)) - vec3<i32>(ms << (es - base))) << (base - el);
    let sh = select(vec3<i32>(1), vec3<i32>(-1), (high >> vec3<u32>(31u)) != vec3<u32>());
    let sl = select(vec3<i32>(1), vec3<i32>(-1), (low >> vec3<u32>(31u)) != vec3<u32>());
    let residual = ldexp(vec3<f32>(difference * sh + vec3<i32>(ml) * sl), vec3<i32>(el) - vec3<i32>(150));
    let cancellation = select(residual, vec3<f32>(), es < el);
    return select(cancellation, bitcast<vec3<f32>>(low), eh - el > vec3<u32>(25u));
}

struct TetGradient {
    value: mat3x3<f32>,
    correction: mat3x3<f32>,
}

fn tet_gradient_parts(a: mat3x3<f32>, b: mat3x3<f32>, origin: mat3x3<f32>) -> TetGradient {
    var product: TetGradient;
    for (var column = 0u; column < 3u; column++) {
        let p0 = a[0] * b[column].x;
        let p1 = a[1] * b[column].y;
        let p2 = a[2] * b[column].z;
        let sum01 = p0 + p1;
        let sum012 = sum01 + p2;
        let value = sum012 + origin[column];
        let error = fma(a[0], vec3<f32>(b[column].x), -p0)
            + fma(a[1], vec3<f32>(b[column].y), -p1)
            + fma(a[2], vec3<f32>(b[column].z), -p2)
            + tet_sum_error(p0, p1, sum01)
            + tet_sum_error(sum01, p2, sum012)
            + tet_sum_error(sum012, origin[column], value);
        product.value[column] = value;
        product.correction[column] = error;
    }
    return product;
}

fn tet_gradient_product(a: mat3x3<f32>, b: mat3x3<f32>, origin: mat3x3<f32>) -> mat3x3<f32> {
    let product = tet_gradient_parts(a, b, origin);
    return product.value + product.correction;
}

fn tet_cofactor_parts(f: mat3x3<f32>) -> TetGradient {
    var result: TetGradient;
    for (var column = 0u; column < 3u; column++) {
        let a = f[(column + 1u) % 3u];
        let b = f[(column + 2u) % 3u];
        let positive = a.yzx * b.zxy;
        let negative = a.zxy * b.yzx;
        let value = positive - negative;
        let error = fma(a.yzx, b.zxy, -positive) - fma(a.zxy, b.yzx, -negative)
            + tet_sum_error(positive, -negative, value);
        result.value[column] = value + error;
        result.correction[column] = tet_sum_error(value, error, result.value[column]);
    }
    return result;
}

@compute @workgroup_size(64)
fn cache_previous_tets(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tet = gid.x;
    if tet >= u.work_count { return; }
    let i0 = tet_indices[tet * 4u];
    let edges = mat3x3<f32>(
        tet_displacement_edge(i0, tet_indices[tet * 4u + 1u]),
        tet_displacement_edge(i0, tet_indices[tet * 4u + 2u]),
        tet_displacement_edge(i0, tet_indices[tet * 4u + 3u]),
    );
    let raw = tet_dm_inv[tet];
    let parts = tet_previous_gradient_parts(tet, edges, mat3x3<f32>(raw.col0.xyz, raw.col1.xyz, raw.col2.xyz));
    let base = u.particle_count + 6u * tet;
    for (var column = 0u; column < 3u; column++) {
        particle_delta[base + column] = vec4<f32>(parts.value[column], 0.0);
        particle_delta[base + 3u + column] = vec4<f32>(parts.correction[column], 0.0);
    }
}

fn tet_previous_gradient_parts(tet: u32, edges: mat3x3<f32>, dm_inv: mat3x3<f32>) -> TetGradient {
    let origin = tet_indices[tet * 4u];
    var low: mat3x3<f32>;
    for (var column = 0u; column < 3u; column++) {
        let node = tet_indices[tet * 4u + column + 1u];
        let current = particle_q_in[node].xyz - particle_q_in[origin].xyz;
        let rest = particle_rest[node].xyz - particle_rest[origin].xyz;
        low[column] = tet_sum_error(particle_q_in[node].xyz, -particle_q_in[origin].xyz, current)
            - tet_sum_error(particle_rest[node].xyz, -particle_rest[origin].xyz, rest)
            + tet_sum_error(current, -rest, edges[column]);
    }
    var parts = tet_gradient_parts(edges, dm_inv, IDENTITY3);
    parts.correction += low * dm_inv;
    return parts;
}

fn tet_previous_parts(tet: u32, edges: mat3x3<f32>, dm_inv: mat3x3<f32>) -> TetGradient {
    if CACHE_PREVIOUS_TETS {
        let base = u.particle_count + 6u * tet;
        var parts: TetGradient;
        for (var column = 0u; column < 3u; column++) {
            parts.value[column] = particle_delta[base + column].xyz;
            parts.correction[column] = particle_delta[base + 3u + column].xyz;
        }
        return parts;
    }
    return tet_previous_gradient_parts(tet, edges, dm_inv);
}

fn tet_increment_parts(tet: u32, dm_inv: mat3x3<f32>) -> TetGradient {
    let origin = tet_indices[tet * 4u];
    var edges: mat3x3<f32>;
    var low: mat3x3<f32>;
    for (var column = 0u; column < 3u; column++) {
        let node = tet_indices[tet * 4u + column + 1u];
        edges[column] = material_displacement(node) - material_displacement(origin);
        low[column] = tet_sum_error(material_displacement(node), -material_displacement(origin), edges[column]);
    }
    var parts = tet_gradient_parts(edges, dm_inv, mat3x3<f32>());
    parts.correction += low * dm_inv;
    return parts;
}

fn tet_dot_minus_one(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let products = a * b;
    let sum01 = products.x + products.y;
    let sum012 = sum01 + products.z;
    let value = sum012 - 1.0;
    let error = dot(fma(a, b, -products), vec3<f32>(1.0))
        + tet_sum_error(vec3<f32>(products.x), vec3<f32>(products.y), vec3<f32>(sum01)).x
        + tet_sum_error(vec3<f32>(sum01), vec3<f32>(products.z), vec3<f32>(sum012)).x
        + tet_sum_error(vec3<f32>(sum012), vec3<f32>(-1.0), vec3<f32>(value)).x;
    return value + error;
}

// Per-vertex Neo-Hookean force + 3×3 Hessian for tet `tet_id` /
// vertex order `v_order ∈ {0..3}`. Mirrors the CPU
// `neo_hookean_vertex_block`. Uses the Smith et al. 2018 stable-NH
// reparameterisation `μ_NH = μ`, `λ_NH = λ + μ` and drops the
// `s · ∂²J/∂F²` term from the Hessian (zero by Levi-Civita
// antisymmetry on the per-vertex 3×3 projection).
fn tet_neo_hookean_block(
    tet_id: u32,
    v_order: u32,
    strict: bool,
    out_force: ptr<function, vec3<f32>>,
    out_hess:  ptr<function, mat3x3<f32>>,
) {
    let i0 = tet_indices[tet_id * 4u];
    let i1 = tet_indices[tet_id * 4u + 1u];
    let i2 = tet_indices[tet_id * 4u + 2u];
    let i3 = tet_indices[tet_id * 4u + 3u];
    let v1 = tet_displacement_edge(i0, i1);
    let v2 = tet_displacement_edge(i0, i2);
    let v3 = tet_displacement_edge(i0, i3);

    // Inverse rest-state basis: stored as 3 padded vec4 columns
    // (Mat3Cols / GpuMat3 layout, same as body_inertia uploads).
    let dm_inv_raw = tet_dm_inv[tet_id];
    let dm_inv = mat3x3<f32>(dm_inv_raw.col0.xyz, dm_inv_raw.col1.xyz, dm_inv_raw.col2.xyz);

    let rest_vol = tet_rest_volume[tet_id];
    let mu = tet_mu[tet_id];
    let lam = tet_lambda[tet_id];

    // Displacement-gradient form F = I + Du · Dm⁻¹.
    let previous_parts = tet_previous_parts(tet_id, mat3x3<f32>(v1, v2, v3), dm_inv);
    let previous = previous_parts.value + previous_parts.correction;
    let increment_parts = tet_increment_parts(tet_id, dm_inv);
    let increment = increment_parts.value + increment_parts.correction;
    var f_full: mat3x3<f32>;
    var f_low: mat3x3<f32>;
    for (var column = 0u; column < 3u; column++) {
        let value = previous_parts.value[column] + increment_parts.value[column];
        let correction = previous_parts.correction[column]
            + increment_parts.correction[column]
            + tet_sum_error(previous_parts.value[column], increment_parts.value[column], value);
        f_full[column] = value + correction;
        if strict {
            f_low[column] = tet_sum_error(value, correction, f_full[column]);
        }
    }
    let fp_raw = tet_f_plastic[tet_id];
    let fp_mat = mat3x3<f32>(fp_raw.col0.xyz, fp_raw.col1.xyz, fp_raw.col2.xyz);
    let fp_det = determinant(fp_mat);
    if strict && (!(abs(fp_det) >= 1e-6 && abs(fp_det) <= 3.402823e38)
        || !all(abs(fp_mat[0]) <= vec3<f32>(3.402823e38))
        || !all(abs(fp_mat[1]) <= vec3<f32>(3.402823e38))
        || !all(abs(fp_mat[2]) <= vec3<f32>(3.402823e38))) {
        *out_force = vec3<f32>(bitcast<f32>(0x7fc00000u));
        *out_hess = IDENTITY3;
        return;
    }
    var f_mat = f_full;
    var fp_inverse = IDENTITY3;
    // NaN/degenerate sentinel — bail to identity-F_p when the prior
    // step wrote something we can't safely invert (defensive — the
    // plasticity kernel clamps F_p, but a bug elsewhere shouldn't
    // poison the per-vertex block solve).
    let fp00 = fp_raw.col0.x;
    if (!(fp00 == fp00) || abs(fp_det) < 1e-6) {
        f_mat = f_full;
    } else if (abs(fp_det - 1.0) > 1e-6) {
        // Real plastic deformation — multiply by F_p⁻¹ (3×3 inverse).
        fp_inverse = mat3_inverse(fp_mat);
        f_mat = f_full * fp_inverse;
        if strict {
            let elastic = tet_gradient_parts(f_full, fp_inverse, mat3x3<f32>());
            f_mat = elastic.value + elastic.correction;
            f_low = f_low * fp_inverse;
            for (var column = 0u; column < 3u; column++) {
                f_low[column] += tet_sum_error(elastic.value[column], elastic.correction[column], f_mat[column]);
            }
        }
    }

    var cof = cofactor3(f_mat);
    var cof_rounding: mat3x3<f32>;
    if strict {
        let parts = tet_cofactor_parts(f_mat);
        cof = parts.value;
        cof_rounding = parts.correction;
    }
    var j_minus_one = fma(f_mat[0].x, cof[0].x, -1.0)
        + fma(f_mat[0].y, cof[0].y, f_mat[0].z * cof[0].z);
    if strict {
        j_minus_one = tet_dot_minus_one(f_mat[0], cof[0]);
    }
    let s_scalar = lam * j_minus_one;

    // First Piola-Kirchhoff stress P = μ·(F - cof(F)) + λ·(J - 1)·cof(F).
    var p_mat = mat3x3<f32>(
        (f_mat[0] - cof[0]) * mu + cof[0] * s_scalar,
        (f_mat[1] - cof[1]) * mu + cof[1] * s_scalar,
        (f_mat[2] - cof[2]) * mu + cof[2] * s_scalar,
    );
    var p_low: mat3x3<f32>;
    if strict {
        var cof_low: mat3x3<f32>;
        for (var column = 0u; column < 3u; column++) {
            let b = (column + 1u) % 3u;
            let c = (column + 2u) % 3u;
            cof_low[column] = cof_rounding[column] + cross(f_mat[b], f_low[c]) + cross(f_low[b], f_mat[c])
                + cross(f_low[b], f_low[c]);
        }
        let j_low = dot(f_low[0], cof[0]) + dot(f_mat[0], cof_low[0]) + dot(f_low[0], cof_low[0]);
        let scalar_low = fma(lam, j_minus_one, -s_scalar);
        for (var column = 0u; column < 3u; column++) {
            let difference = f_mat[column] - cof[column];
            let shear_term = difference * mu;
            let bulk_term = cof[column] * s_scalar;
            let high = shear_term + bulk_term;
            let low = fma(difference, vec3<f32>(mu), -shear_term)
                + fma(cof[column], vec3<f32>(s_scalar), -bulk_term)
                + tet_sum_error(shear_term, bulk_term, high)
                + (f_low[column] - cof_low[column]) * mu
                + lam * (j_low * cof[column] + (j_minus_one + j_low) * cof_low[column])
                + scalar_low * cof[column];
            p_mat[column] = high + low;
            p_low[column] = tet_sum_error(high, low, p_mat[column]);
        }
    }
    let p_vec = mat3x3<f32>(
        p_mat[0] * rest_vol,
        p_mat[1] * rest_vol,
        p_mat[2] * rest_vol,
    );

    // Per-vertex gradient column `m` from `Dm⁻¹`. Translation of
    // Newton's `compute_G_matrix` to WGSL's column-major mat3x3 — see
    // the matching CPU comment in `solvers/vbd.rs`.
    var m: vec3<f32>;
    if (v_order == 0u) {
        m = vec3<f32>(
            -(dm_inv[0].x + dm_inv[0].y + dm_inv[0].z),
            -(dm_inv[1].x + dm_inv[1].y + dm_inv[1].z),
            -(dm_inv[2].x + dm_inv[2].y + dm_inv[2].z),
        );
    } else if (v_order == 1u) {
        m = vec3<f32>(dm_inv[0].x, dm_inv[1].x, dm_inv[2].x);
    } else if (v_order == 2u) {
        m = vec3<f32>(dm_inv[0].y, dm_inv[1].y, dm_inv[2].y);
    } else {
        m = vec3<f32>(dm_inv[0].z, dm_inv[1].z, dm_inv[2].z);
    }
    // Elastic stress sees F_e = F Fp^-1 (gradient Fp^-T m); viscous stress sees the total F.
    let total_gradient = m;
    m = m * fp_inverse;

    // Force = -P · m (column-major reduction).
    var f_clean = -(p_vec[0] * m.x + p_vec[1] * m.y + p_vec[2] * m.z);
    if strict {
        let projected = tet_gradient_parts(p_mat, mat3x3<f32>(m, vec3<f32>(), vec3<f32>()), mat3x3<f32>());
        let high = projected.value[0] * -rest_vol;
        f_clean = high + (fma(projected.value[0], vec3<f32>(-rest_vol), -high)
            - rest_vol * (projected.correction[0] + p_low * m));
    }

    // Hessian per-vertex 3×3 block: μ·|m|²·I + λ·(cof·m)·(cof·m)ᵀ,
    // multiplied by rest volume.
    let cof_m = cof[0] * m.x + cof[1] * m.y + cof[2] * m.z;
    let mu_term = mat3x3<f32>(
        vec3<f32>(mu * dot(m, m), 0.0, 0.0),
        vec3<f32>(0.0, mu * dot(m, m), 0.0),
        vec3<f32>(0.0, 0.0, mu * dot(m, m)),
    );
    let lam_term = mat3x3<f32>(
        cof_m * cof_m.x,
        cof_m * cof_m.y,
        cof_m * cof_m.z,
    );
    var h_block = mat3x3<f32>(
        (mu_term[0] + lam_term[0] * lam) * rest_vol,
        (mu_term[1] + lam_term[1] * lam) * rest_vol,
        (mu_term[2] + lam_term[2] * lam) * rest_vol,
    );
    // Tikhonov-like diagonal floor — keep the per-vertex block SPD
    // even when an inverted tet would otherwise contribute a
    // sign-indefinite term. Negligible vs the inertia diagonal in
    // the outer assembly.
    let h_floor = 1e-8 * max(rest_vol, 1e-12);
    h_block[0].x = max(h_block[0].x, h_floor);
    h_block[1].y = max(h_block[1].y, h_floor);
    h_block[2].z = max(h_block[2].z, h_floor);

    // Stage 20.3 — NaN/Inf sentinel. With plasticity in the loop,
    // an exotic F_p combined with a degenerate F can produce a
    // NaN in `f_clean`/`h_block`. Returning zero force + identity-
    // multiplied Hessian for this tet's contribution makes the
    // per-vertex block solve see "no contribution" — the inertia
    // term dominates and the position update is sane (the particle
    // won't move much, but at least it won't go NaN).
    let any_nan = !(f_clean.x == f_clean.x)
        || !(f_clean.y == f_clean.y)
        || !(f_clean.z == f_clean.z)
        || !(h_block[0].x == h_block[0].x)
        || !(h_block[1].y == h_block[1].y)
        || !(h_block[2].z == h_block[2].z);
    if (any_nan) {
        if (strict || any(tet_viscosity[tet_id] > vec2<f32>(0.0))) {
            *out_force = vec3<f32>(bitcast<f32>(0x7fc00000u));
            *out_hess = h_block;
            return;
        }
        *out_force = vec3<f32>(0.0);
        *out_hess = mat3x3<f32>(
            vec3<f32>(h_floor, 0.0, 0.0),
            vec3<f32>(0.0, h_floor, 0.0),
            vec3<f32>(0.0, 0.0, h_floor),
        );
        return;
    }

    *out_force = f_clean;
    *out_hess  = h_block;
    let viscosity = tet_viscosity[tet_id];
    if (viscosity.x > 0.0 || viscosity.y > 0.0) {
        let viscous = tet_viscous_increment_block(
            previous, increment, total_gradient, viscosity.x, viscosity.y, 1.0 / u.dt, rest_vol,
        );
        *out_force += viscous.force;
        *out_hess += viscous.tangent;
    }
}

// Compensated (length squared - rest squared) / (length + rest).
fn spring_length_extension(diff: vec3<f32>, low: vec3<f32>, rest: f32, len: f32) -> f32 {
    let products = diff * diff;
    let rest_squared = rest * rest;
    let sum01 = products.x + products.y;
    let sum012 = sum01 + products.z;
    let value = sum012 - rest_squared;
    let error = dot(fma(diff, diff, -products), vec3<f32>(1.0))
        - fma(rest, rest, -rest_squared)
        + tet_sum_error(vec3<f32>(products.x), vec3<f32>(products.y), vec3<f32>(sum01)).x
        + tet_sum_error(vec3<f32>(sum01), vec3<f32>(products.z), vec3<f32>(sum012)).x
        + tet_sum_error(vec3<f32>(sum012), vec3<f32>(-rest_squared), vec3<f32>(value)).x;
    let correction = 2.0 * dot(diff, low) + dot(low, low);
    return (value + (error + correction)) / (len + rest);
}

// Spring force and local Hessian at one endpoint.
fn spring_force_hessian(
    self_idx: u32,
    spring_idx: u32,
    strict: bool,
    out_force: ptr<function, vec3<f32>>,
    out_hess:  ptr<function, mat3x3<f32>>,
) {
    let a = spring_a[spring_idx];
    let b = spring_b[spring_idx];
    let other = select(a, b, self_idx == a);
    let previous = particle_q_in[self_idx].xyz - particle_q_in[other].xyz;
    let increment = material_displacement(self_idx) - material_displacement(other);
    let diff = previous + increment;
    let len = max(length(diff), 1e-8);
    let rest = spring_rest_length[spring_idx];
    let previous_len = length(previous);
    var extension = len - rest;
    if length(diff) >= 1e-8 {
        let extension_increment = (2.0 * dot(previous, increment) + dot(increment, increment)) / (len + previous_len);
        extension = (previous_len - rest) + extension_increment;
        if strict {
            let low = tet_sum_error(particle_q_in[self_idx].xyz, -particle_q_in[other].xyz, previous)
                + tet_sum_error(material_displacement(self_idx), -material_displacement(other), increment)
                + tet_sum_error(previous, increment, diff);
            extension = spring_length_extension(diff, low, rest, len);
        }
    }
    if (spring_tension_only[spring_idx] != 0u && extension <= 0.0) {
        *out_force = vec3<f32>(0.0);
        *out_hess = mat3x3<f32>();
        return;
    }
    let k = spring_stiffness[spring_idx];
    let cable = cable_slot(spring_idx);
    if cable != NO_CABLE {
        let state = cable_state[cable];
        let tension = state.x + state.y * (extension - state.x / k);
        let n = diff / len;
        let along = outer3(n, n);
        *out_force = -tension * n;
        *out_hess = along * state.y + (IDENTITY3 - along) * max(tension / len, 0.0);
        return;
    }

    let f = -k * (extension / len) * diff;
    let outer = mat3x3<f32>(
        vec3<f32>(diff.x * diff.x, diff.y * diff.x, diff.z * diff.x),
        vec3<f32>(diff.x * diff.y, diff.y * diff.y, diff.z * diff.y),
        vec3<f32>(diff.x * diff.z, diff.y * diff.z, diff.z * diff.z),
    );
    let inv_l2 = 1.0 / (len * len);
    let id = mat3x3<f32>(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
    );
    let outer_scaled = mat3x3<f32>(
        outer[0] * inv_l2, outer[1] * inv_l2, outer[2] * inv_l2,
    );
    let bracket = mat3x3<f32>(
        id[0] - outer_scaled[0],
        id[1] - outer_scaled[1],
        id[2] - outer_scaled[2],
    );
    let l0_over_l = min(rest / len, 1.0);
    let h = mat3x3<f32>(
        k * (id[0] - l0_over_l * bracket[0]),
        k * (id[1] - l0_over_l * bracket[1]),
        k * (id[2] - l0_over_l * bracket[2]),
    );

    *out_force = f;
    *out_hess  = h;
}

// ─────────────────────────────────────────────────────────────────
// Per-colour vertex block solve. Race-free under vertex colouring:
// no two particles in the same colour share a spring.
//
// Contact penalty is folded into the block (not a post-pass) so the
// velocity recovery sees a balanced inertia + spring + contact state
// — otherwise the per-iteration contact correction leaks straight
// into velocity and the cloth flies upward.
// ─────────────────────────────────────────────────────────────────
@compute @workgroup_size(64)
fn solve_color(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= u.work_count) { return; }
    let base = particle_color_offsets[u.color_index];
    let v = particle_indices_by_color[base + slot];
    if (v >= u.particle_count) { return; }

    solve_vertex(v, false, false);
}

@compute @workgroup_size(64)
fn polish_color(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.work_count { return; }
    let v = particle_indices_by_color[particle_color_offsets[u.color_index] + gid.x];
    if v >= u.particle_count { return; }
    solve_vertex(v, false, true);
}

@compute @workgroup_size(64)
fn force_residual(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.particle_count { return; }
    solve_vertex(gid.x, true, true);
}

fn solve_vertex(v: u32, residual_only: bool, accurate_force: bool) {

    let inv_m = particle_inv_mass[v];
    if (inv_m <= 0.0) {
        return; // Pinned: position frozen at `inertia_y` (= x_prev).
    }
    let mass = 1.0 / inv_m;
    let dt2 = u.dt * u.dt;
    let m_over_dt2 = mass / dt2;

    let x = particle_q[v].xyz;
    let y = inertia_y[v].xyz;

    // Inertia term in displacement coordinates; the seed pass takes the other forces only.
    var f = select(m_over_dt2 * (y - particle_delta[v].xyz), vec3<f32>(0.0), seed_pass);
    var h = mat3x3<f32>(
        vec3<f32>(m_over_dt2, 0.0, 0.0),
        vec3<f32>(0.0, m_over_dt2, 0.0),
        vec3<f32>(0.0, 0.0, m_over_dt2),
    );

    // Sum incident-spring contributions.
    let off_lo = vertex_adj_offsets[v];
    let off_hi = vertex_adj_offsets[v + 1u];
    for (var s = off_lo; s < off_hi; s = s + 1u) {
        let spring_idx = vertex_adj_springs[s];
        var f_s: vec3<f32>;
        var h_s: mat3x3<f32>;
        spring_force_hessian(v, spring_idx, accurate_force, &f_s, &h_s);
        f = f + f_s;
        h = mat3x3<f32>(h[0] + h_s[0], h[1] + h_s[1], h[2] + h_s[2]);
    }

    // Stage 20.2: per-tet Neo-Hookean contributions. The CSR
    // entries are (tet_id, v_order) pairs — two u32s per tet. We
    // skip the loop entirely when the per-vertex slice is empty
    // (cloth-only models pay no GPU cost here).
    let to_lo = vertex_adj_tets_offsets[v];
    let to_hi = vertex_adj_tets_offsets[v + 1u];
    var viscosity_active = false;
    for (var t = to_lo; t < to_hi; t = t + 2u) {
        let tet_id = vertex_adj_tets[t];
        let v_order = vertex_adj_tets[t + 1u];
        viscosity_active = viscosity_active || any(tet_viscosity[tet_id] > vec2<f32>(0.0));
        var f_t: vec3<f32>;
        var h_t: mat3x3<f32>;
        tet_neo_hookean_block(tet_id, v_order, accurate_force, &f_t, &h_t);
        f = f + f_t;
        h = mat3x3<f32>(h[0] + h_t[0], h[1] + h_t[1], h[2] + h_t[2]);
    }

    // Stage 20.2: per-vertex CABLE bending. Each entry is 4 u32s
    // `(v_prev, v_mid, v_next, role)` + a parallel `k_b`. The
    // discrete hinge energy is `½·k_b·|κ|²` where
    // `κ = v_prev + v_next - 2·v_mid`. Force per role:
    //   role 0/2 (endpoint): -k_b · κ           Hessian: k_b · I
    //   role 1   (mid):      +2·k_b · κ         Hessian: 4·k_b · I
    let cb_lo = vertex_cable_bend_offsets[v];
    let cb_hi = vertex_cable_bend_offsets[v + 1u];
    for (var e = cb_lo; e < cb_hi; e = e + 4u) {
        let i_prev = vertex_cable_bend_entries[e];
        let i_mid = vertex_cable_bend_entries[e + 1u];
        let i_next = vertex_cable_bend_entries[e + 2u];
        let role = vertex_cable_bend_entries[e + 3u];
        let kb = vertex_cable_bend_k[e / 4u];
        let kappa = (particle_q_in[i_prev].xyz - particle_q_in[i_mid].xyz)
            + (particle_q_in[i_next].xyz - particle_q_in[i_mid].xyz)
            + (particle_delta[i_prev].xyz - particle_delta[i_mid].xyz)
            + (particle_delta[i_next].xyz - particle_delta[i_mid].xyz);
        var f_b: vec3<f32>;
        var h_diag: f32;
        if (role == 1u) {
            f_b = 2.0 * kb * kappa;
            h_diag = 4.0 * kb;
        } else {
            f_b = -kb * kappa;
            h_diag = kb;
        }
        f = f + f_b;
        h = mat3x3<f32>(
            h[0] + vec3<f32>(h_diag, 0.0, 0.0),
            h[1] + vec3<f32>(0.0, h_diag, 0.0),
            h[2] + vec3<f32>(0.0, 0.0, h_diag),
        );
    }

    // FEM membranes of incident cloth triangles.
    for (var slot = vertex_adj_membranes_offsets[v]; slot < vertex_adj_membranes_offsets[v + 1u]; slot += 2u) {
        var f_m: vec3<f32>;
        var h_m: mat3x3<f32>;
        membrane_block(vertex_adj_membranes[slot], vertex_adj_membranes[slot + 1u], &f_m, &h_m);
        f += f_m;
        h += h_m;
    }

    // Coupled plate bending of incident hinges.
    if vertex_adj_hinges_offsets[v + 1u] > vertex_adj_hinges_offsets[v] {
        var f_b: vec3<f32>;
        var h_b: mat3x3<f32>;
        hinge_block(v, &f_b, &h_b);
        f += f_b;
        h += h_b;
    }

    // Stretch caps held inside the solve.
    var f_cap: vec3<f32>;
    var h_cap: mat3x3<f32>;
    stretch_cap_block(v, &f_cap, &h_cap);
    f += f_cap;
    h += h_cap;

    // Rigid shape contacts with damping and lagged friction; hard mode adds the dual force.
    let record = !residual_only && u.record_loads == 1u;
    if record {
        clear_friction_loads(v);
    }
    if (u.contact_stiffness > 0.0) {
        let lam = select(0.0, contact_lambda[v], u.is_hard == 1u);
        let shape_count = arrayLength(&shape_geom_kind);
        for (var s: u32 = 0u; s < shape_count; s = s + 1u) {
            if (shape_geom_kind[s] == KIND_SKIP) { continue; }
            var f_c: vec3<f32>;
            var h_c: mat3x3<f32>;
            if shape_contact_block(v, s, x, lam, record, &f_c, &h_c) {
                f += f_c;
                h += h_c;
            }
        }
    }

    for (var e = 0u; e < vt_count(v); e++) {
        let entry = vt_entries[v * u.vt_slots + e];
        var f_c: vec3<f32>;
        var h_c: mat3x3<f32>;
        if vt_pair_block(entry >> 2u, entry & 3u, &f_c, &h_c) {
            f += f_c;
            h += h_c;
        }
    }

    if seed_pass {
        let fall = particle_fall(v);
        if dot(fall, fall) > 0.0 {
            seed_scratch[4u * v] = vec4<f32>(fall + f / m_over_dt2, select(0.0, 1.0, seed_touch));
            seed_scratch[4u * v + 1u] = vec4<f32>(h[0].x, h[0].y, h[0].z, h[1].y);
            seed_scratch[4u * v + 2u] = vec4<f32>(h[1].z, h[2].z, 0.0, 0.0);
        }
        return;
    }
    if u.record_loads == 1u {
        record_residual(length(f) * inv_m);
    }
    if residual_only {
        var value = length(f * (u.dt * inv_m));
        if !all(abs(f) <= vec3<f32>(3.402823e38)) || !(value <= 3.402823e38) {
            value = bitcast<f32>(0x7fc00000u);
        }
        inertia_y[v].w = value;
        return;
    }

    // Newton-Raphson step in position space. Skip if the Hessian is
    // numerically singular (mass/dt² guarantees it isn't, but floats).
    let h_inv = mat3_inverse(h);
    let dx_raw = h_inv * f;
    if (viscosity_active && (!all(abs(f) <= vec3<f32>(3.402823e38))
        || !all(abs(h[0]) <= vec3<f32>(3.402823e38))
        || !all(abs(h[1]) <= vec3<f32>(3.402823e38))
        || !all(abs(h[2]) <= vec3<f32>(3.402823e38))
        || !all(abs(dx_raw) <= vec3<f32>(3.402823e38)))) {
        particle_delta[v] = vec4<f32>(vec3<f32>(bitcast<f32>(0x7fc00000u)), 0.0);
        particle_q[v] = particle_delta[v];
        return;
    }
    // Stage 20.3 — NaN/Inf sentinel + magnitude clamp on the position
    // update. With plasticity in the loop, an exotic per-tet F_p can
    // poison the assembled `f`/`h` block in pathological cases
    // despite the per-call guards in `tet_neo_hookean_block`. Refuse
    // to write a non-finite update; cap |dx| at 0.5 m to defuse
    // runaway geometric blow-ups (the per-substep dt is small so any
    // physically-meaningful dx is much less than 0.5 m anyway).
    let dx_ok = (dx_raw.x == dx_raw.x) && (dx_raw.y == dx_raw.y) && (dx_raw.z == dx_raw.z);
    if (dx_ok) {
        let dx_len = length(dx_raw);
        let dx = select(dx_raw, dx_raw * (0.5 / dx_len), dx_len > 0.5);
        let step = particle_delta[v].xyz + dx;
        particle_delta[v] = vec4<f32>(vt_truncate(v, step), 0.0);
        particle_q[v] = vec4<f32>(particle_q_in[v].xyz + particle_delta[v].xyz, 0.0);
    }
}

fn vt_count(v: u32) -> u32 {
    if u.vt_slots == 0u { return 0u; }
    return min(vt_entry_count[v], u.vt_slots);
}

// Moves displacement `delta` of particle `p` back along its offset from the reference into the
// room toward every division plane of its soft pairs and into its travel bound, raising the
// capped flag when the bound shortens it.
fn vt_truncate(p: u32, delta: vec3<f32>) -> vec3<f32> {
    if u.vt_slots == 0u { return delta; }
    let frame = vt_frames[p];
    let step = delta - frame.xyz;
    var t = 1.0;
    for (var e = 0u; e < vt_count(p); e++) {
        let entry = vt_entries[p * u.vt_slots + e];
        let pair = vt_pairs[entry >> 2u];
        let role = entry & 3u;
        let toward = dot(pair.normal.xyz, step);
        let approach = select(toward, -toward, pair_ahead(pair.key.x, role));
        let room = pair.room[role];
        if approach > room { t = min(t, room / approach); }
    }
    let travel = length(step) * t;
    if travel > frame.w {
        t *= frame.w / travel;
        atomicStore(&vt_capped[0], 1u);
    }
    if t >= 1.0 { return delta; }
    return frame.xyz + step * t;
}

// Stiffness of soft pair `pair` with weights `w`.
fn vt_pair_stiffness(pair: SoftPair, w: vec4<f32>) -> f32 {
    var inv_weight = 0.0;
    for (var r = 0u; r < 4u; r++) {
        inv_weight += particle_inv_mass[pair.ids[r]] * w[r] * w[r];
    }
    return pair_stiffness(pair.material.z, inv_weight, u.dt, u.vt_stiffness);
}

// Ramped normal force, damping and lagged friction of soft pair `k` on its particle `role`.
fn vt_pair_block(k: u32, role: u32, out_force: ptr<function, vec3<f32>>, out_hess: ptr<function, mat3x3<f32>>) -> bool {
    let pair = vt_pairs[k];
    let ids = pair.ids;
    var w: vec4<f32>;
    let diff = pair_offset(pair.key.x, cloth_point(ids.x), cloth_point(ids.y), cloth_point(ids.z), cloth_point(ids.w), &w);
    let dist = length(diff);
    if dist <= 1.0e-12 || dist >= u.vt_margin { return false; }
    let depth = u.vt_margin - dist;
    let normal = pair_force(depth, u.vt_margin, vt_pair_stiffness(pair, w), u.vt_stiffness);
    let n = diff / dist;
    var slip = vec3<f32>(0.0);
    for (var r = 0u; r < 4u; r++) {
        slip += particle_delta[ids[r]].xyz * w[r];
    }
    let nn = outer3(n, n);
    let normal_force = normal.x;
    var force = n * normal_force;
    var hess = nn * normal.y;
    let stroke = max(min(-dot(n, slip), depth), 0.0);
    if stroke > 0.0 && u.contact_damping > 0.0 {
        force += n * (u.contact_damping / u.dt * stroke);
        hess += nn * (u.contact_damping / u.dt);
    }
    let load = select(normal_force, pair.normal.w, pair.normal.w >= 0.0);
    let tangential = slip - n * dot(n, slip);
    let len = length(tangential);
    let mu = pair.material.x;
    if mu > 0.0 && load > 0.0 && len > 0.0 {
        let eps = u.friction_epsilon * u.dt;
        let reciprocal = select((2.0 - len / eps) / eps, 1.0 / len, len > eps);
        let scale = mu * load * reciprocal;
        force -= tangential * scale;
        hess += (IDENTITY3 - nn) * scale;
    }
    let weight = w[role];
    seed_touch = seed_touch || (seed_pass && weight != 0.0);
    *out_force = force * weight;
    *out_hess = hess * (weight * weight);
    return true;
}

// ─────────────────────────────────────────────────────────────────
// Augmented VBD soft contact: project each particle out of every
// rigid SDF it penetrates, with a stiffness-weighted line solve.
// One thread per particle. Uses `color_index` as `shape_count` so
// the kernel doesn't need an extra uniform field.
//
// This is the simplest AVBD penalty term — for each penetrating
// shape it solves a 1-D problem along the contact normal:
//   x_new = x + (k_c · pen) / (k_c + m/dt²) · n
// which is the closed-form minimiser of the per-vertex objective
// when the only forces are the inertia term + a unilateral
// quadratic penalty `½ k_c · max(pen, 0)²`.
// ─────────────────────────────────────────────────────────────────
@compute @workgroup_size(64)
fn apply_shape_contacts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.work_count) { return; }
    let inv_m = particle_inv_mass[i];
    if (inv_m <= 0.0) { return; }
    let pr = particle_radius[i];
    let mass = 1.0 / inv_m;
    let m_over_dt2 = mass / (u.dt * u.dt);

    var p = particle_q[i].xyz;
    let shape_count = u.color_index;
    let kc = u.contact_stiffness;
    if (kc <= 0.0) { return; }
    for (var s: u32 = 0u; s < shape_count; s = s + 1u) {
        let kind = shape_geom_kind[s];
        if (kind == KIND_SKIP) { continue; }
        let nd = shape_sd(p, s);
        let pen = pr - nd.w;
        if (pen > 0.0) {
            let denom = kc + m_over_dt2;
            let alpha = kc / denom;
            let delta = nd.xyz * (pen * alpha);
            particle_delta[i] = vec4<f32>(particle_delta[i].xyz + delta, 0.0);
            p = particle_q_in[i].xyz + particle_delta[i].xyz;
        }
    }
    particle_q[i] = vec4<f32>(p, 0.0);
}

// ─────────────────────────────────────────────────────────────────
// Hard-mode AVBD dual update — once per outer iteration.
// For each particle, find the maximum residual penetration over all
// shape SDFs and bump the per-particle multiplier:
//   λ ← max(λ + k_c · pen, 0)     (unilateral contact: clamp at 0)
// One thread per particle. Soft mode skips this dispatch entirely.
// ─────────────────────────────────────────────────────────────────
@compute @workgroup_size(64)
fn update_dual(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.work_count) { return; }
    let inv_m = particle_inv_mass[i];
    if (inv_m <= 0.0) { return; }
    if (u.contact_stiffness <= 0.0) { return; }
    let pr = particle_radius[i];
    let p = particle_q[i].xyz;
    var max_pen: f32 = 0.0;
    let shape_count = arrayLength(&shape_geom_kind);
    for (var s: u32 = 0u; s < shape_count; s = s + 1u) {
        let kind = shape_geom_kind[s];
        if (kind == KIND_SKIP) { continue; }
        let nd = shape_sd(p, s);
        let pen = pr - nd.w;
        if (pen > max_pen) { max_pen = pen; }
    }
    let new_lam = contact_lambda[i] + u.contact_stiffness * max_pen;
    contact_lambda[i] = max(new_lam, 0.0);
}

// Raises both residual words to `value`; NaN for a non-finite one.
fn record_residual(value: f32) {
    let bits = select(0x7fc00000u, bitcast<u32>(value), value <= 3.402823e38);
    atomicMax(&solve_stats[0], bits);
    atomicMax(&solve_stats[1], bits);
}



// Ramps the stiffness of every soft pair after an outer iteration. One thread per pair, up to
// `work_count`.
@compute @workgroup_size(64)
fn soft_pair_ramp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= min(vt_entry_count[u.particle_count], u.work_count) { return; }
    let pair = vt_pairs[k];
    let ids = pair.ids;
    var w: vec4<f32>;
    let diff = pair_offset(pair.key.x, cloth_point(ids.x), cloth_point(ids.y), cloth_point(ids.z), cloth_point(ids.w), &w);
    let dist = length(diff);
    if dist <= 1.0e-12 { return; }
    let stiffness = pair_ramp(u.vt_margin - dist, vt_pair_stiffness(pair, w));
    vt_pairs[k].material = vec4<f32>(pair.material.xy, stiffness, 0.0);
}

// ─────────────────────────────────────────────────────────────────
// Velocity recovery: v = (x - x_prev) / dt.
// ─────────────────────────────────────────────────────────────────
@compute @workgroup_size(64)
fn velocity_recovery(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.work_count) { return; }
    if (particle_inv_mass[i] <= 0.0) {
        particle_qd[i] = vec4<f32>(0.0);
        return;
    }
    var dx = particle_delta[i].xyz;
    if u.vt_slots != 0u {
        dx = vt_truncate(i, dx);
        particle_delta[i] = vec4<f32>(dx, 0.0);
        particle_q[i] = vec4<f32>(particle_q_in[i].xyz + dx, 0.0);
    }
    particle_qd[i] = vec4<f32>(dx / u.dt, 0.0);
    seed_scratch[4u * i + 3u] = vec4<f32>((dx / u.dt - particle_qd_in[i].xyz) / u.dt, 1.0);
}

// ─────────────────────────────────────────────────────────────────
// Stage 20.3 — von Mises return mapping (one thread per tet).
//
// Reads the post-step positions to evaluate the trial elastic
// gradient `F_e_trial = F · F_p⁻¹`. SVD into `U·Σ·Vᵀ`, take Hencky
// log strains, split into mean + deviator. Trial Kirchhoff deviator
// magnitude `‖s‖ = 2μ · ‖dev_ε‖` checked against `√(2/3)·σ_y(ε_p)`.
// If yielding, project deviator back along its trial direction by
// `Δγ = f_yield / (2μ + (2/3)·H)` (consistent return mapping for
// linear isotropic hardening). Reconstruct `F_e_new = U · Σ_e · Vᵀ`,
// set `F_p_new = F_e_new⁻¹ · F`, accumulate `ε_p`.
//
// Damping: cap the plastic strain increment at half the trial
// deviator norm to defuse overshoot oscillations (the discrete
// implicit-Euler step can pull the trial state past the yield
// surface; halving the increment keeps the iteration stable without
// the cost of a full line search).
// ─────────────────────────────────────────────────────────────────
@compute @workgroup_size(64)
fn plasticity_return_map(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tet = gid.x;
    if (tet >= u.work_count) { return; }
    let sigma_y0 = tet_yield_stress[tet];
    // Pure-elastic short-circuit: σ_y₀ = INFINITY (encoded as a
    // very large finite number on upload to avoid f32 inf-bit
    // surprises).
    if (sigma_y0 > 1.0e29) { return; }
    let mu_l = tet_mu[tet];
    let h_mod = tet_hardening[tet];

    let i0 = tet_indices[tet * 4u];
    let i1 = tet_indices[tet * 4u + 1u];
    let i2 = tet_indices[tet * 4u + 2u];
    let i3 = tet_indices[tet * 4u + 3u];
    let p1 = tet_displacement_edge(i0, i1) + (particle_delta[i1].xyz - particle_delta[i0].xyz);
    let p2 = tet_displacement_edge(i0, i2) + (particle_delta[i2].xyz - particle_delta[i0].xyz);
    let p3 = tet_displacement_edge(i0, i3) + (particle_delta[i3].xyz - particle_delta[i0].xyz);

    let dm_inv_raw = tet_dm_inv[tet];
    let dm_inv = mat3x3<f32>(dm_inv_raw.col0.xyz, dm_inv_raw.col1.xyz, dm_inv_raw.col2.xyz);
    let ds = mat3x3<f32>(p1, p2, p3);
    let f_full = IDENTITY3 + ds * dm_inv;

    let fp_raw = tet_f_plastic[tet];
    var fp_old = mat3x3<f32>(fp_raw.col0.xyz, fp_raw.col1.xyz, fp_raw.col2.xyz);
    let fp_det = determinant(fp_old);
    let fp00 = fp_raw.col0.x;
    if (!(fp00 == fp00) || abs(fp_det) < 1e-12 || abs(fp_det) > 50.0) {
        // Reset on degenerate / divergent F_p.
        tet_f_plastic[tet] = Mat3Cols(
            vec4<f32>(1.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
        );
        fp_old = mat3x3<f32>(
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
        );
    }
    let fe_trial = f_full * mat3_inverse(fp_old);

    let svd = svd3_jacobi(fe_trial);
    let sigma = vec3<f32>(
        clamp(svd.s.x, 1e-3, 1e3),
        clamp(svd.s.y, 1e-3, 1e3),
        clamp(svd.s.z, 1e-3, 1e3),
    );
    let eps = vec3<f32>(log(sigma.x), log(sigma.y), log(sigma.z));
    let trace_eps = eps.x + eps.y + eps.z;
    let mean = trace_eps / 3.0;
    let dev = eps - vec3<f32>(mean, mean, mean);

    // Stage 20.4 — kinematic-hardening back-stress (Prager rule).
    // Project α into the SVD's left-singular frame (`Uᵀ·α·U`), then
    // take the diagonal as the principal back-stress vector. This
    // assumes α stays approximately aligned with the trial-strain
    // principal axes substep-to-substep — true under monotonic
    // loading; small misalignment under cyclic / rotating load is
    // bounded by the per-substep dt being small.
    let c_kin = tet_kinematic_hardening[tet];
    let alpha_raw = tet_back_stress[tet];
    let alpha_old = mat3x3<f32>(alpha_raw.col0.xyz, alpha_raw.col1.xyz, alpha_raw.col2.xyz);
    let alpha_local = transpose(svd.u) * alpha_old * svd.u;
    let alpha_p = vec3<f32>(alpha_local[0].x, alpha_local[1].y, alpha_local[2].z);

    // Shifted principal deviator: ξ = 2μ·dev - α_p (already in stress
    // units; the scalar 2μ converts log-strain to Kirchhoff stress).
    let two_mu = 2.0 * mu_l;
    let xi = two_mu * dev - alpha_p;
    let xi_norm = length(xi);

    let sigma_y = sigma_y0 + h_mod * tet_plastic_strain[tet];
    let sqrt_2_3: f32 = 0.81649658;
    let f_yield = xi_norm - sqrt_2_3 * sigma_y;
    if (f_yield <= 0.0 || xi_norm < 1e-12) {
        return;
    }
    // Plastic multiplier: closed-form for linear isotropic + kinematic
    // hardening (consistent return mapping). The (2/3)·c contribution
    // grows the denominator by the same shape as `H`, so a positive
    // `c` shrinks Δγ proportionally — desirable, that's what makes
    // back-stress well-behaved under cyclic loading.
    let denom = two_mu + (2.0 / 3.0) * h_mod + (2.0 / 3.0) * c_kin;
    let dgamma_raw = max(f_yield / denom, 0.0);
    // Damping cap (overshoot defuse) — same structure as Stage 20.3:
    //   (a) Δγ ≤ 0.1 · (‖ξ‖ / 2μ) — proportional to the (now shifted)
    //       trial state (scaled by 1/2μ to keep units of strain).
    //   (b) Δγ ≤ 0.01           — absolute strain-rate cap.
    let dgamma = min(min(dgamma_raw, 0.1 * xi_norm / max(two_mu, 1.0)), 0.01);
    // Plastic flow direction in the principal frame: n̂ = ξ / ‖ξ‖.
    let n_hat = xi / xi_norm;
    // Pull the principal log-strain deviator back along n̂ by Δγ.
    let new_dev = dev - n_hat * dgamma;
    let new_eps = new_dev + vec3<f32>(mean, mean, mean);
    let new_sigma = vec3<f32>(
        clamp(exp(new_eps.x), 0.05, 20.0),
        clamp(exp(new_eps.y), 0.05, 20.0),
        clamp(exp(new_eps.z), 0.05, 20.0),
    );
    let sigma_diag = mat3x3<f32>(
        vec3<f32>(new_sigma.x, 0.0, 0.0),
        vec3<f32>(0.0, new_sigma.y, 0.0),
        vec3<f32>(0.0, 0.0, new_sigma.z),
    );
    let fe_new = svd.u * sigma_diag * transpose(svd.v);
    let fe_det = determinant(fe_new);
    if (!(fe_det == fe_det) || abs(fe_det) < 1e-12) {
        return;
    }
    let fp_new = mat3_inverse(fe_new) * f_full;
    let fp_new_det = determinant(fp_new);
    if (!(fp_new_det == fp_new_det) || abs(fp_new_det) < 0.05 || abs(fp_new_det) > 20.0) {
        // Sanity-clamp: skip the update if F_p_new is degenerate. The
        // CPU oracle does the same.
        return;
    }
    // Robust SVD-based clamp on F_p_new's own singular values, in
    // place. The closed-form return mapping with a single SVD per
    // step can produce an F_p with σ ∈ [σ_min, σ_max] outside a
    // useful range; clamping σ ∈ [0.5, 2.0] keeps the next step's
    // elastic computation `F · F_p⁻¹` numerically sane (the inverse
    // blows up proportionally to 1/σ_min). Documented in
    // `solvers/vbd.rs` plasticity comments — this is the cheap
    // alternative to a full per-step line search.
    //
    // Note: svd3_jacobi can return negative σ when it absorbs a
    // det(U) < 0 sign flip. We force F_p to det > 0 by taking
    // |σ| then absorbing any sign flip into U (flipping the
    // smallest-σ U column if det(U·diag(σ)·Vᵀ) ends up negative).
    let fp_svd = svd3_jacobi(fp_new);
    let fp_sigma_clamped = vec3<f32>(
        clamp(abs(fp_svd.s.x), 0.5, 2.0),
        clamp(abs(fp_svd.s.y), 0.5, 2.0),
        clamp(abs(fp_svd.s.z), 0.5, 2.0),
    );
    let fp_diag = mat3x3<f32>(
        vec3<f32>(fp_sigma_clamped.x, 0.0, 0.0),
        vec3<f32>(0.0, fp_sigma_clamped.y, 0.0),
        vec3<f32>(0.0, 0.0, fp_sigma_clamped.z),
    );
    var fp_clamped = fp_svd.u * fp_diag * transpose(fp_svd.v);
    // Flip the sign of one column of fp_clamped to get det(F_p) > 0
    // if the SVD's sign convention flipped it negative. We pick the
    // column with the smallest |σ| (the rotation impact is smallest).
    if (determinant(fp_clamped) < 0.0) {
        var min_i: u32 = 0u;
        if (fp_sigma_clamped.y < fp_sigma_clamped[min_i]) { min_i = 1u; }
        if (fp_sigma_clamped.z < fp_sigma_clamped[min_i]) { min_i = 2u; }
        fp_clamped[min_i] = -fp_clamped[min_i];
    }
    // Final NaN sentinel — refuse to write a non-finite F_p.
    let test_val = fp_clamped[0].x;
    if (!(test_val == test_val)) {
        return;
    }
    tet_f_plastic[tet] = Mat3Cols(
        vec4<f32>(fp_clamped[0], 0.0),
        vec4<f32>(fp_clamped[1], 0.0),
        vec4<f32>(fp_clamped[2], 0.0),
    );
    tet_plastic_strain[tet] = min(tet_plastic_strain[tet] + sqrt_2_3 * dgamma, 10.0);

    // Stage 20.4 — back-stress evolution (Prager rule). No-op when
    // c == 0 (Stage 20.3 path). The principal-frame update
    // `α_p_new = α_p + (2/3)·c·Δγ·n̂` is rotated back to world via
    // `α = U·diag(α_p_new)·Uᵀ`. Cap |α_p| at 100·σ_y0 (or 1e6, whichever
    // is larger) so a misbehaving substep doesn't accumulate unbounded.
    if (c_kin > 0.0) {
        let dalpha_p = n_hat * ((2.0 / 3.0) * c_kin * dgamma);
        let alpha_p_new = alpha_p + dalpha_p;
        let alpha_cap = max(100.0 * sigma_y0, 1.0e6);
        let alpha_p_clamped = vec3<f32>(
            clamp(alpha_p_new.x, -alpha_cap, alpha_cap),
            clamp(alpha_p_new.y, -alpha_cap, alpha_cap),
            clamp(alpha_p_new.z, -alpha_cap, alpha_cap),
        );
        let alpha_diag = mat3x3<f32>(
            vec3<f32>(alpha_p_clamped.x, 0.0, 0.0),
            vec3<f32>(0.0, alpha_p_clamped.y, 0.0),
            vec3<f32>(0.0, 0.0, alpha_p_clamped.z),
        );
        let alpha_world = svd.u * alpha_diag * transpose(svd.u);
        // Symmetrise — guard against numerical drift introducing
        // an antisymmetric component.
        let alpha_sym = mat3x3<f32>(
            (alpha_world[0] + vec3<f32>(alpha_world[0].x, alpha_world[1].x, alpha_world[2].x)) * 0.5,
            (alpha_world[1] + vec3<f32>(alpha_world[0].y, alpha_world[1].y, alpha_world[2].y)) * 0.5,
            (alpha_world[2] + vec3<f32>(alpha_world[0].z, alpha_world[1].z, alpha_world[2].z)) * 0.5,
        );
        // NaN sentinel.
        let av = alpha_sym[0].x;
        if (av == av) {
            tet_back_stress[tet] = Mat3Cols(
                vec4<f32>(alpha_sym[0], 0.0),
                vec4<f32>(alpha_sym[1], 0.0),
                vec4<f32>(alpha_sym[2], 0.0),
            );
        }
    }
}

// ── Cloth elements: FEM membranes, coupled plate hinges, stretch limits ──
@group(5) @binding(17) var<storage, read> membrane_indices:             array<u32>;
@group(5) @binding(18) var<storage, read> membrane_inverse_rest:        array<Mat3Cols>;
@group(5) @binding(19) var<storage, read> membrane_measure:             array<f32>;
@group(5) @binding(20) var<storage, read> membrane_mu:                  array<f32>;
@group(5) @binding(21) var<storage, read> membrane_lambda:              array<f32>;
@group(5) @binding(22) var<storage, read> vertex_adj_membranes_offsets: array<u32>;
@group(5) @binding(23) var<storage, read> vertex_adj_membranes:         array<u32>;
@group(5) @binding(24) var<storage, read> hinge_indices:                array<u32>;
@group(5) @binding(25) var<storage, read> hinge_stiffness:              array<f32>;
@group(5) @binding(26) var<storage, read> hinge_rest_angle:             array<f32>;
@group(5) @binding(27) var<storage, read> hinge_coupling_offsets:       array<u32>;
@group(5) @binding(28) var<storage, read> hinge_coupling_hinges:        array<u32>;
@group(5) @binding(29) var<storage, read> hinge_coupling_stiffness:     array<f32>;
@group(5) @binding(30) var<storage, read> vertex_adj_hinges_offsets:    array<u32>;
@group(5) @binding(31) var<storage, read> vertex_adj_hinges:            array<u32>;
@group(5) @binding(32) var<storage, read> stretch_limit_indices:        array<u32>;
@group(5) @binding(33) var<storage, read> stretch_limit_rest:           array<f32>;
@group(5) @binding(34) var<storage, read> stretch_limit_max:            array<f32>;
@group(5) @binding(35) var<storage, read> stretch_limit_upstream:       array<u32>;
@group(5) @binding(36) var<storage, read> membrane_viscosity:           array<f32>;
/// Stretch caps of each particle as CSR: offsets into this array, then cap ids.
@group(5) @binding(37) var<storage, read> stretch_cap_csr:              array<u32>;
/// Per stretch cap: tension, penalty, held length and the substep's largest penalty.
@group(5) @binding(38) var<storage, read_write> stretch_cap_state:      array<vec4<f32>>;
/// Cable segment slot of each spring (NO_CABLE outside cables), then the spring of each slot.
@group(5) @binding(39) var<storage, read> cable_map:                    array<u32>;
/// Per cable segment: tension and penalty stiffness.
@group(5) @binding(40) var<storage, read_write> cable_state:            array<vec2<f32>>;
// Largest residual (m/s², f32 bits) of the substep's last iteration and since the last read.
@group(5) @binding(41) var<storage, read_write> solve_stats:            array<atomic<u32>>;

// ── Rigid contact friction: shape surface motion, body motion, lagged loads ──
struct BodyVelocity {
    linear: vec4<f32>,
    angular: vec4<f32>,
};
/// Per shape: surface velocity in the shape frame (xyz) and friction coefficient (w).
@group(4) @binding(5) var<storage, read>       shape_material: array<vec4<f32>>;
@group(4) @binding(6) var<storage, read>       body_qd:        array<BodyVelocity>;
@group(4) @binding(7) var<storage, read>       body_com:       array<vec4<f32>>;
@group(4) @binding(8) var<storage, read>       body_flags:     array<u32>;
/// Per particle four vec4: shape ids + 1 and loads of table A, then of table B.
@group(4) @binding(9) var<storage, read_write> friction_loads: array<vec4<f32>>;

const BODY_FIXED: u32 = 2u;

const MAX_VERTEX_HINGES: u32 = 24u;

fn cloth_point(i: u32) -> vec3<f32> {
    return particle_q_in[i].xyz + particle_delta[i].xyz;
}

fn outer3(a: vec3<f32>, b: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(a * b.x, a * b.y, a * b.z);
}

fn skew3(v: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(vec3<f32>(0.0, v.z, -v.y), vec3<f32>(-v.z, 0.0, v.x), vec3<f32>(v.y, -v.x, 0.0));
}

// Stable Neo-Hookean membrane force and projected block at corner `order` of triangle `tri`,
// plus the viscous stress `2 eta dE/dt` on the Green strain rate over the substep.
fn membrane_block(tri: u32, order: u32, out_force: ptr<function, vec3<f32>>, out_hess: ptr<function, mat3x3<f32>>) {
    *out_force = vec3<f32>(0.0);
    *out_hess = mat3x3<f32>();
    let o = cloth_point(membrane_indices[3u * tri]);
    let raw = membrane_inverse_rest[tri];
    let inv = mat3x3<f32>(raw.col0.xyz, raw.col1.xyz, raw.col2.xyz);
    let f = mat3x3<f32>(
        cloth_point(membrane_indices[3u * tri + 1u]) - o,
        cloth_point(membrane_indices[3u * tri + 2u]) - o,
        vec3<f32>(0.0),
    ) * inv;
    let row0 = vec3<f32>(inv[0].x, inv[1].x, inv[2].x);
    let row1 = vec3<f32>(inv[0].y, inv[1].y, inv[2].y);
    var m = row0;
    if order == 0u {
        m = -(row0 + row1);
    } else if order == 2u {
        m = row1;
    }
    let a = f[0];
    let b = f[1];
    let area = cross(a, b);
    let j = length(area);
    if !(j > 0.0) {
        return;
    }
    let n = area / j;
    let ga = cross(b, n);
    let gb = cross(n, a);
    let mu = membrane_mu[tri];
    let lam = membrane_lambda[tri];
    let s = lam * (j - 1.0) - mu;
    let dj = ga * m.x + gb * m.y;
    let w = b * m.x - a * m.y;
    let r = max(s, 0.0) / j;
    let diagonal = mu * (m.x * m.x + m.y * m.y) + r * dot(w, w);
    let measure = membrane_measure[tri];
    *out_force = -((a * mu + ga * s) * m.x + (b * mu + gb * s) * m.y) * measure;
    *out_hess = (IDENTITY3 * diagonal + outer3(dj, dj) * (lam - r) - outer3(w, w) * r) * measure;
    let eta = membrane_viscosity[tri];
    if eta > 0.0 {
        let i0 = membrane_indices[3u * tri];
        let i1 = membrane_indices[3u * tri + 1u];
        let i2 = membrane_indices[3u * tri + 2u];
        let d = mat3x3<f32>(
            particle_delta[i1].xyz - particle_delta[i0].xyz,
            particle_delta[i2].xyz - particle_delta[i0].xyz,
            vec3<f32>(0.0),
        ) * inv;
        let pa = a - d[0];
        let pb = b - d[1];
        let rate = vec3<f32>(dot(d[0], a + pa), dot(d[0], b) + dot(pa, d[1]), dot(d[1], b + pb)) / u.dt;
        let g0 = a * (2.0 * m.x);
        let g1 = b * m.x + a * m.y;
        let g2 = b * (2.0 * m.y);
        let k = 0.5 * eta * measure;
        *out_force -= (g0 * rate.x + g1 * (2.0 * rate.y) + g2 * rate.z) * k;
        *out_hess += (outer3(g0, g0) + outer3(g1, g1) * 2.0 + outer3(g2, g2)) * (k / u.dt);
    }
}

struct HingeGeometry {
    theta: f32,
    valid: bool,
    n1: vec3<f32>,
    n2: vec3<f32>,
    l1: f32,
    l2: f32,
    e: vec3<f32>,
    x: array<vec3<f32>, 4>,
};

fn hinge_geometry(hinge: u32) -> HingeGeometry {
    var g: HingeGeometry;
    for (var i = 0u; i < 4u; i++) {
        g.x[i] = cloth_point(hinge_indices[4u * hinge + i]);
    }
    g.e = g.x[3] - g.x[2];
    let n1 = cross(g.x[2] - g.x[0], g.x[3] - g.x[0]);
    let n2 = cross(g.x[3] - g.x[1], g.x[2] - g.x[1]);
    g.l1 = length(n1);
    g.l2 = length(n2);
    let le = length(g.e);
    let eps = 1.0e-2 * le * le;
    g.valid = le >= 1.0e-9 && g.l1 >= eps && g.l2 >= eps;
    if !g.valid {
        return g;
    }
    g.n1 = n1 / g.l1;
    g.n2 = n2 / g.l2;
    g.theta = atan2(dot(cross(g.n1, g.n2), g.e / le), dot(g.n1, g.n2));
    return g;
}

// Gradient of the dihedral angle with respect to hinge corner `v`.
fn hinge_gradient(g: HingeGeometry, v: u32) -> vec3<f32> {
    var r0 = mat3x3<f32>();
    var r1 = mat3x3<f32>();
    if v == 0u {
        r0 = skew3(g.e);
    } else if v == 1u {
        r1 = skew3(-g.e);
    } else if v == 2u {
        r0 = skew3(g.x[0] - g.x[3]);
        r1 = skew3(g.x[3] - g.x[1]);
    } else {
        r0 = skew3(g.x[2] - g.x[0]);
        r1 = skew3(g.x[1] - g.x[2]);
    }
    let e_hat = normalize(g.e);
    let d1 = (IDENTITY3 - outer3(g.n1, g.n1)) * r0 * (1.0 / g.l1);
    let d2 = (IDENTITY3 - outer3(g.n2, g.n2)) * r1 * (1.0 / g.l2);
    let dsin = transpose(skew3(g.n1) * d2 - skew3(g.n2) * d1) * e_hat;
    let dcos = transpose(d1) * g.n2 + transpose(d2) * g.n1;
    return dsin * cos(g.theta) - dcos * sin(g.theta);
}

fn hinge_offset(hinge: u32) -> f32 {
    let g = hinge_geometry(hinge);
    return select(0.0, g.theta - hinge_rest_angle[hinge], g.valid);
}

fn hinge_coupling(a: u32, b: u32) -> f32 {
    if a == b {
        return hinge_stiffness[a];
    }
    for (var c = hinge_coupling_offsets[a]; c < hinge_coupling_offsets[a + 1u]; c++) {
        if hinge_coupling_hinges[c] == b {
            return hinge_coupling_stiffness[c];
        }
    }
    return 0.0;
}

// Coupled plate bending force and Gauss-Newton block at vertex `v`.
fn hinge_block(v: u32, out_force: ptr<function, vec3<f32>>, out_hess: ptr<function, mat3x3<f32>>) {
    var force = vec3<f32>(0.0);
    var hess = mat3x3<f32>();
    var hinges: array<u32, MAX_VERTEX_HINGES>;
    var grads: array<vec3<f32>, MAX_VERTEX_HINGES>;
    var count = 0u;
    for (var slot = vertex_adj_hinges_offsets[v]; slot < vertex_adj_hinges_offsets[v + 1u]; slot += 2u) {
        let hinge = vertex_adj_hinges[slot];
        let g = hinge_geometry(hinge);
        if !g.valid || count >= MAX_VERTEX_HINGES {
            continue;
        }
        let grad = hinge_gradient(g, vertex_adj_hinges[slot + 1u]);
        var moment = hinge_stiffness[hinge] * (g.theta - hinge_rest_angle[hinge]);
        for (var c = hinge_coupling_offsets[hinge]; c < hinge_coupling_offsets[hinge + 1u]; c++) {
            moment += hinge_coupling_stiffness[c] * hinge_offset(hinge_coupling_hinges[c]);
        }
        force -= grad * moment;
        hinges[count] = hinge;
        grads[count] = grad;
        count += 1u;
    }
    for (var a = 0u; a < count; a++) {
        for (var b = 0u; b < count; b++) {
            let k = hinge_coupling(hinges[a], hinges[b]);
            if k != 0.0 {
                hess += outer3(grads[a], grads[b]) * k;
            }
        }
    }
    *out_force = force;
    *out_hess = hess;
}

// Lagged friction load of particle `v` on shape `s`; negative when not recorded.
fn friction_load(v: u32, s: u32) -> f32 {
    let base = 4u * v + select(0u, 2u, (u.load_parity & 1u) == 1u);
    let ids = friction_loads[base];
    let loads = friction_loads[base + 1u];
    let key = f32(s + 1u);
    for (var k = 0u; k < 4u; k++) {
        if ids[k] == key {
            return loads[k];
        }
    }
    return -1.0;
}

fn clear_friction_loads(v: u32) {
    let base = 4u * v + select(2u, 0u, (u.load_parity & 1u) == 1u);
    friction_loads[base] = vec4<f32>(0.0);
    friction_loads[base + 1u] = vec4<f32>(0.0);
}

fn record_friction_load(v: u32, s: u32, load: f32) {
    let base = 4u * v + select(2u, 0u, (u.load_parity & 1u) == 1u);
    var ids = friction_loads[base];
    var loads = friction_loads[base + 1u];
    let key = f32(s + 1u);
    for (var k = 0u; k < 4u; k++) {
        if ids[k] == 0.0 || ids[k] == key {
            ids[k] = key;
            loads[k] = load;
            friction_loads[base] = ids;
            friction_loads[base + 1u] = loads;
            return;
        }
    }
}

// Displacement over the substep of the surface point `p` of shape `s`; bodies move with
// their input velocity.
fn shape_point_motion(s: u32, p: vec3<f32>) -> vec3<f32> {
    var motion = quat_rotate(world_xf_of(s).rotation, shape_material[s].xyz) * u.dt;
    let body = shape_body[s];
    if body < 0 || (body_flags[u32(body)] & BODY_FIXED) != 0u {
        return motion;
    }
    let q = body_q[u32(body)];
    let com = q.position.xyz + quat_rotate(q.rotation, body_com[u32(body)].xyz);
    let v = body_qd[u32(body)];
    return motion + (v.linear.xyz + cross(v.angular.xyz, p - com)) * u.dt;
}

// Penalty normal force, damping over the penetration gained this substep and lagged
// regularised Coulomb friction of particle `v` against shape `s`.
fn shape_contact_block(v: u32, s: u32, x: vec3<f32>, extra: f32, record: bool, out_force: ptr<function, vec3<f32>>, out_hess: ptr<function, mat3x3<f32>>) -> bool {
    let nd = shape_sd(x, s);
    let depth = particle_radius[v] - nd.w;
    if !(depth > 0.0) {
        return false;
    }
    let n = nd.xyz;
    let nn = outer3(n, n);
    let normal_force = u.contact_stiffness * depth + extra;
    var force = n * normal_force;
    var hess = nn * u.contact_stiffness;
    let slip = particle_delta[v].xyz - shape_point_motion(s, x - n * nd.w);
    let stroke = max(min(-dot(n, slip), depth), 0.0);
    if stroke > 0.0 && u.contact_damping > 0.0 {
        force += n * (u.contact_damping / u.dt * stroke);
        hess += nn * (u.contact_damping / u.dt);
    }
    var load = friction_load(v, s);
    if load < 0.0 {
        load = normal_force;
    }
    if record {
        record_friction_load(v, s, normal_force);
    }
    let tangential = slip - n * dot(n, slip);
    let len = length(tangential);
    let mu = shape_material[s].w;
    seed_touch = seed_touch || seed_pass;
    if mu > 0.0 && load > 0.0 && len > 0.0 {
        let eps = u.friction_epsilon * u.dt;
        let reciprocal = select((2.0 - len / eps) / eps, 1.0 / len, len > eps);
        let scale = mu * load * reciprocal;
        force -= tangential * scale;
        hess += (IDENTITY3 - nn) * scale;
    }
    *out_force = force;
    *out_hess = hess;
    return true;
}

// Shortens limited edges of batch `[color_index, color_index + work_count)` longer than their cap.
@compute @workgroup_size(64)
fn project_stretch_limits(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= u.work_count {
        return;
    }
    let l = u.color_index + gid.x;
    let a = stretch_limit_indices[2u * l];
    let b = stretch_limit_indices[2u * l + 1u];
    var wa = particle_inv_mass[a];
    var wb = particle_inv_mass[b];
    let upstream = stretch_limit_upstream[l];
    if upstream == 1u {
        wa = 0.0;
    } else if upstream == 2u {
        wb = 0.0;
    }
    let w = wa + wb;
    let d = cloth_point(b) - cloth_point(a);
    let len = length(d);
    let cap = stretch_limit_rest[l] * (1.0 + stretch_limit_max[l]);
    if w <= 0.0 || len <= cap {
        return;
    }
    let correction = d * ((len - cap) / (len * w));
    particle_delta[a] = vec4<f32>(particle_delta[a].xyz + correction * wa, 0.0);
    particle_delta[b] = vec4<f32>(particle_delta[b].xyz - correction * wb, 0.0);
    particle_q[a] = vec4<f32>(cloth_point(a), 0.0);
    particle_q[b] = vec4<f32>(cloth_point(b), 0.0);
}

const CAP_CARRY: f32 = 0.99;
const CAP_STIFFEST: f32 = 300.0;
const CAP_DUAL_STEP: f32 = 0.1;
const CAP_START_SHARE: f32 = 0.7;
// Share of its cap by which a capped edge may end a substep longer than the cap before the
// substep counts as violating it.
const CAP_SLACK: f32 = 5.0e-3;

fn stretch_cap_ends(l: u32) -> vec2<u32> {
    return vec2<u32>(stretch_limit_indices[2u * l], stretch_limit_indices[2u * l + 1u]);
}

// Warm start of caps `[0, work_count)` from the substep's start positions: tension and
// penalty keep CAP_CARRY of themselves, the penalty between the edge's mass over dt² and
// CAP_STIFFEST times that; the held length takes CAP_START_SHARE of the start overstretch.
@compute @workgroup_size(64)
fn stretch_cap_begin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let l = gid.x;
    if l >= u.work_count {
        return;
    }
    let e = stretch_cap_ends(l);
    let cap = stretch_limit_rest[l] * (1.0 + stretch_limit_max[l]);
    let over = length(particle_q_in[e.x].xyz - particle_q_in[e.y].xyz) - cap;
    let w = particle_inv_mass[e.x] + particle_inv_mass[e.y];
    let start = select(0.0, 1.0 / (w * u.dt * u.dt), w > 0.0);
    let s = stretch_cap_state[l];
    stretch_cap_state[l] = vec4<f32>(
        CAP_CARRY * s.x,
        min(max(CAP_CARRY * s.y, start), CAP_STIFFEST * start),
        cap + CAP_START_SHARE * max(over, 0.0),
        CAP_STIFFEST * start,
    );
}

// Dual update of caps `[0, work_count)` after an iteration: the tension takes
// CAP_DUAL_STEP of the penalty force, floored at zero; an overstretched cap's penalty
// doubles and a slack one's returns to the edge's mass over dt².
@compute @workgroup_size(64)
fn stretch_cap_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let l = gid.x;
    if l >= u.work_count {
        return;
    }
    let e = stretch_cap_ends(l);
    var s = stretch_cap_state[l];
    let over = length(cloth_point(e.x) - cloth_point(e.y)) - s.z;
    s.x = max(s.x + CAP_DUAL_STEP * s.y * over, 0.0);
    if over > 0.0 {
        s.y = min(2.0 * s.y, s.w);
    } else if s.x == 0.0 {
        s.y = s.w / CAP_STIFFEST;
    }
    stretch_cap_state[l] = s;
}

// Raises both cap excess words to the share of its cap by which cap `l`'s edge is longer
// than the cap; NaN for a non-finite length.
@compute @workgroup_size(64)
fn stretch_cap_excess(@builtin(global_invocation_id) gid: vec3<u32>) {
    let l = gid.x;
    if l >= u.work_count {
        return;
    }
    let e = stretch_cap_ends(l);
    let cap = stretch_limit_rest[l] * (1.0 + stretch_limit_max[l]);
    let excess = max(length(cloth_point(e.x) - cloth_point(e.y)) / cap - 1.0, 0.0);
    let bits = select(0x7fc00000u, bitcast<u32>(excess), excess <= 3.402823e38);
    atomicMax(&solve_stats[2], bits);
    atomicMax(&solve_stats[3], bits);
}

// Counts the substep in the violation word when its cap excess passed CAP_SLACK.
@compute @workgroup_size(64)
fn stretch_cap_tally(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u {
        return;
    }
    if atomicLoad(&solve_stats[2]) > bitcast<u32>(CAP_SLACK) {
        atomicAdd(&solve_stats[4], 1u);
    }
}

// Force and tangent the stretch caps of particle `v` add.
fn stretch_cap_block(v: u32, out_force: ptr<function, vec3<f32>>, out_hess: ptr<function, mat3x3<f32>>) {
    var force = vec3<f32>(0.0);
    var hess = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    if arrayLength(&stretch_cap_csr) > u.particle_count {
        let x = cloth_point(v);
        for (var c = stretch_cap_csr[v]; c < stretch_cap_csr[v + 1u]; c++) {
            let l = stretch_cap_csr[c];
            let e = stretch_cap_ends(l);
            let d = x - cloth_point(select(e.x, e.y, e.x == v));
            let len = length(d);
            let s = stretch_cap_state[l];
            let tension = s.x + s.y * (len - s.z);
            if tension <= 0.0 || len < 1.0e-12 {
                continue;
            }
            let n = d / len;
            let along = outer3(n, n);
            force -= n * tension;
            hess += along * s.y + (IDENTITY3 - along) * (tension / len);
        }
    }
    *out_force = force;
    *out_hess = hess;
}

const NO_CABLE: u32 = 0xffffffffu;
const CABLE_RAMP: f32 = 1.0e8;
const CABLE_CARRY: f32 = 0.99;

fn cable_slot(spring: u32) -> u32 {
    if arrayLength(&cable_map) <= u.spring_count {
        return NO_CABLE;
    }
    return cable_map[spring];
}

// Warm start of cable segments `[0, work_count)`: the penalty keeps CABLE_CARRY of itself,
// at least the segment's mass over dt² and at most its stiffness; the tension is carried.
@compute @workgroup_size(64)
fn cable_stretch_begin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if slot >= u.work_count {
        return;
    }
    let spring = cable_map[u.spring_count + slot];
    let w = particle_inv_mass[spring_a[spring]] + particle_inv_mass[spring_b[spring]];
    let stiffness = spring_stiffness[spring];
    let start = select(stiffness, 1.0 / (w * u.dt * u.dt), w > 0.0);
    let state = cable_state[slot];
    cable_state[slot] = vec2<f32>(state.x, min(max(CABLE_CARRY * state.y, start), stiffness));
}

// Dual update of cable segments `[0, work_count)` after an iteration: the tension takes the
// penalty force of the error `length - rest - tension / stiffness`, and the penalty grows
// by CABLE_RAMP times that error, up to the stiffness.
@compute @workgroup_size(64)
fn cable_stretch_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if slot >= u.work_count {
        return;
    }
    let spring = cable_map[u.spring_count + slot];
    let stiffness = spring_stiffness[spring];
    let len = length(cloth_point(spring_a[spring]) - cloth_point(spring_b[spring]));
    let state = cable_state[slot];
    let residual = len - spring_rest_length[spring] - state.x / stiffness;
    cable_state[slot] = vec2<f32>(
        state.x + state.y * residual,
        min(state.y + CABLE_RAMP * abs(residual), stiffness),
    );
}
