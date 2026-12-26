// Weakly-compressible SPH (WCSPH) fluid with Akinci rigid boundaries, and
// the divergence-free (DFSPH) pressure solver on the same grid and boundaries.
//
// Particles: fluid at [0, n_fluid), boundary samples at [n_fluid, n).
// A boundary sample stores its Akinci mass psi = rho0 * V_b in
// p_density and the force it receives in p_accel; p_force sums that
// force over substeps until the host clears it. One substep:
//   reset_grid       zero the per-cell counters
//   build_grid       append every particle index to its cell bucket
//   compute_psi      boundary psi from the boundary neighbourhood
//   compute_density  fluid density from fluid mass and boundary psi
//   compute_stress   granular deviatoric stress (friction > 0 only)
//   compute_forces   fluid acceleration; boundary reaction force
//   integrate        fluid symplectic Euler; boundary samples advect
// With u.solver == 1 the Tait pressure is dropped from compute_forces and
// the dfsph_* passes below solve for pressure instead.

const WORKGROUP_SIZE: u32 = 64u;
const PI: f32 = 3.14159265358979;
const STRESS_STAB_K: f32 = 16.0;

struct Uniforms {
    particle_count: u32,
    grid_res: u32,
    grid_total: u32,
    max_per_cell: u32,

    grid_origin: vec3<f32>,
    cell_size: f32,

    domain_min: vec3<f32>,
    h: f32,

    domain_max: vec3<f32>,
    dt: f32,

    mass: f32,
    rest_density: f32,
    stiffness_b: f32,
    gamma: f32,

    viscosity: f32,
    wall_restitution: f32,
    sound_speed: f32,
    n_fluid: u32,

    gravity: vec3<f32>,
    friction: f32,

    boundary_viscosity: f32,
    solver: u32,
    fluid_groups: u32,
    min_iterations: u32,

    max_error: f32,
    max_error_v: f32,
    max_iterations: u32,
    max_iterations_v: u32,

    n_bodies: u32,
    body_first: u32,
    sample_groups: u32,
    coupled: u32,

    body_limit: f32,
    artificial_viscosity: f32,
    position_shift: u32,
    limit_pad_c: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

@group(1) @binding(0) var<storage, read_write> p_pos:      array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> p_vel:      array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> p_density:  array<f32>;
@group(1) @binding(3) var<storage, read_write> p_pressure: array<f32>;
@group(1) @binding(4) var<storage, read_write> p_accel:    array<vec4<f32>>;
@group(1) @binding(5) var<storage, read_write> p_stress:   array<f32>;
@group(1) @binding(6) var<storage, read_write> p_force:    array<vec4<f32>>;
// Moment of every boundary sample's pair forces about the sample, summed like p_force.
@group(1) @binding(7) var<storage, read_write> p_couple:   array<vec4<f32>>;

@group(2) @binding(0) var<storage, read_write> g_count: array<atomic<u32>>;
@group(2) @binding(1) var<storage, read_write> g_cell:  array<u32>;

fn cell_coord(pos: vec3<f32>) -> vec3<i32> {
    let n = i32(u.grid_res);
    let c = vec3<i32>(floor((pos - u.grid_origin) / u.cell_size));
    return clamp(c, vec3<i32>(0, 0, 0), vec3<i32>(n - 1, n - 1, n - 1));
}

fn cell_index(c: vec3<i32>) -> i32 {
    let n = i32(u.grid_res);
    return c.x + n * (c.y + n * c.z);
}

fn in_grid(c: vec3<i32>) -> bool {
    let n = i32(u.grid_res);
    return c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < n && c.y < n && c.z < n;
}

// Cubic spline (Monaghan), 3-D normalisation, support q < 2.
fn kernel_w(r: f32) -> f32 {
    let h = u.h;
    let q = r / h;
    let sigma = 1.0 / (PI * h * h * h);
    if (q < 1.0) {
        return sigma * (1.0 - 1.5 * q * q + 0.75 * q * q * q);
    } else if (q < 2.0) {
        let t = 2.0 - q;
        return sigma * 0.25 * t * t * t;
    }
    return 0.0;
}

// Gradient with respect to x_i of W(x_i - x_j).
fn kernel_grad_w(rvec: vec3<f32>, r: f32) -> vec3<f32> {
    let h = u.h;
    if (r < 1e-7) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let q = r / h;
    let sigma = 1.0 / (PI * h * h * h);
    var dwdq = 0.0;
    if (q < 1.0) {
        dwdq = sigma * (-3.0 * q + 2.25 * q * q);
    } else if (q < 2.0) {
        let t = 2.0 - q;
        dwdq = sigma * (-0.75 * t * t);
    }
    return (dwdq / (h * r)) * rvec;
}

fn tait(rho: f32) -> f32 {
    let ratio = max(rho, u.rest_density) / u.rest_density;
    return u.stiffness_b * (pow(ratio, u.gamma) - 1.0);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn reset_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u.grid_total) { return; }
    atomicStore(&g_count[idx], 0u);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn build_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.particle_count) { return; }
    let cell = u32(cell_index(cell_coord(p_pos[i].xyz)));
    let slot = atomicAdd(&g_count[cell], 1u);
    if (slot < u.max_per_cell) {
        g_cell[cell * u.max_per_cell + slot] = i;
    }
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn compute_psi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + u.n_fluid;
    if (i >= u.particle_count) { return; }
    let xi = p_pos[i].xyz;
    let c = cell_coord(xi);
    var sum = 0.0;
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let cc = c + vec3<i32>(dx, dy, dz);
                if (!in_grid(cc)) { continue; }
                let cell = u32(cell_index(cc));
                let cnt = min(atomicLoad(&g_count[cell]), u.max_per_cell);
                for (var s = 0u; s < cnt; s = s + 1u) {
                    let j = g_cell[cell * u.max_per_cell + s];
                    if (j < u.n_fluid) { continue; }
                    sum = sum + kernel_w(length(xi - p_pos[j].xyz));
                }
            }
        }
    }
    p_density[i] = u.rest_density / max(sum, 1e-6);
    p_pressure[i] = 0.0;
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn compute_density(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.n_fluid) { return; }
    let xi = p_pos[i].xyz;
    let c = cell_coord(xi);
    var rho = 0.0;
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let cc = c + vec3<i32>(dx, dy, dz);
                if (!in_grid(cc)) { continue; }
                let cell = u32(cell_index(cc));
                let cnt = min(atomicLoad(&g_count[cell]), u.max_per_cell);
                for (var s = 0u; s < cnt; s = s + 1u) {
                    let j = g_cell[cell * u.max_per_cell + s];
                    let w = kernel_w(length(xi - p_pos[j].xyz));
                    if (j < u.n_fluid) {
                        rho = rho + u.mass * w;
                    } else {
                        rho = rho + p_density[j] * w;
                    }
                }
            }
        }
    }
    rho = max(rho, 1e-6);
    p_density[i] = rho;
    p_pressure[i] = tait(rho);
}

// Regularised Drucker-Prager stress S = tau_y D' / (|D'| + reg), with
// tau_y = friction * Shepard-smoothed pressure. Boundary samples enter
// the velocity gradient with volume psi / rho0.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn compute_stress(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.particle_count) { return; }
    let base = i * 6u;
    if (u.friction <= 0.0 || i >= u.n_fluid) {
        for (var k = 0u; k < 6u; k = k + 1u) {
            p_stress[base + k] = 0.0;
        }
        return;
    }
    let xi = p_pos[i].xyz;
    let vi = p_vel[i].xyz;
    let c = cell_coord(xi);
    var l0 = vec3<f32>(0.0, 0.0, 0.0);
    var l1 = vec3<f32>(0.0, 0.0, 0.0);
    var l2 = vec3<f32>(0.0, 0.0, 0.0);
    let voli = u.mass / max(p_density[i], 1e-6);
    let w0 = kernel_w(0.0);
    var psum = voli * max(p_pressure[i], 0.0) * w0;
    var wsum = voli * w0;
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let cc = c + vec3<i32>(dx, dy, dz);
                if (!in_grid(cc)) { continue; }
                let cell = u32(cell_index(cc));
                let cnt = min(atomicLoad(&g_count[cell]), u.max_per_cell);
                for (var s = 0u; s < cnt; s = s + 1u) {
                    let j = g_cell[cell * u.max_per_cell + s];
                    if (j == i) { continue; }
                    let rvec = xi - p_pos[j].xyz;
                    let r = length(rvec);
                    if (r >= 2.0 * u.h || r < 1e-7) { continue; }
                    let gw = kernel_grad_w(rvec, r);
                    let dv = p_vel[j].xyz - vi;
                    var vol = p_density[j] / u.rest_density;
                    if (j < u.n_fluid) {
                        vol = u.mass / max(p_density[j], 1e-6);
                        let wj = kernel_w(r);
                        psum = psum + vol * max(p_pressure[j], 0.0) * wj;
                        wsum = wsum + vol * wj;
                    }
                    l0 = l0 + vol * dv.x * gw;
                    l1 = l1 + vol * dv.y * gw;
                    l2 = l2 + vol * dv.z * gw;
                }
            }
        }
    }
    let dxx = l0.x;
    let dyy = l1.y;
    let dzz = l2.z;
    let dxy = 0.5 * (l0.y + l1.x);
    let dxz = 0.5 * (l0.z + l2.x);
    let dyz = 0.5 * (l1.z + l2.y);
    let tr = (dxx + dyy + dzz) / 3.0;
    let exx = dxx - tr;
    let eyy = dyy - tr;
    let ezz = dzz - tr;
    let dnorm = sqrt(exx * exx + eyy * eyy + ezz * ezz
        + 2.0 * (dxy * dxy + dxz * dxz + dyz * dyz));
    let p_yield = psum / max(wsum, 1e-6);
    let tau_y = u.friction * max(p_yield, 0.0);
    let reg = max(1.0e-4,
        tau_y * STRESS_STAB_K * u.dt / (2.0 * u.rest_density * u.h * u.h));
    let scale = tau_y / (dnorm + reg);
    p_stress[base + 0u] = scale * exx;
    p_stress[base + 1u] = scale * eyy;
    p_stress[base + 2u] = scale * ezz;
    p_stress[base + 3u] = scale * dxy;
    p_stress[base + 4u] = scale * dxz;
    p_stress[base + 5u] = scale * dyz;
}

// Pair factor of the SPH Laplacian of the velocity from the kernel's radial derivative.
const VISCOUS_PAIR: f32 = 2.0;
// Wall pair factor: each sample stands for a mirrored particle moving at 2 v_b - v_i.
const WALL_PAIR: f32 = 4.0;
// Depth of the boundary samples under the surface, in smoothing lengths.
const BOUNDARY_INSET: f32 = 0.6;

// Velocity of the boundary surface between sample j and fluid particle i,
// `rvec` from j to i: a body sample's rigid motion carried along the pair
// to the surface, a wall sample's own velocity.
fn wall_velocity(j: u32, rvec: vec3<f32>, r: f32) -> vec3<f32> {
    var v = p_vel[j].xyz;
    if (j >= u.body_first) {
        let k = bitcast<u32>(b_local[j].w);
        if (k < u.n_bodies) {
            v = v + cross(b_body[k].omega.xyz, (BOUNDARY_INSET * u.h / r) * rvec);
        }
    }
    return v;
}

// Fluid-boundary pressure and viscous acceleration on fluid particle i
// from boundary sample j: Akinci 2012 form with the sample pressure
// extrapolated hydrostatically from i (Adami et al. 2012), and the
// boundary's kinematic viscosity over the sample's volume.
fn boundary_accel(i: u32, j: u32, rvec: vec3<f32>, r: f32) -> vec3<f32> {
    let rho_i = p_density[i];
    let p_i = p_pressure[i];
    let psi = p_density[j];
    let gw = kernel_grad_w(rvec, r);
    var a = vec3<f32>(0.0, 0.0, 0.0);
    if (u.solver == 0u) {
        let p_b = max(p_i - rho_i * dot(u.gravity, rvec), 0.0);
        let dp = p_i / (rho_i * rho_i) + p_b / (u.rest_density * u.rest_density);
        a = -psi * dp * gw;
    }
    let laplacian = dot(rvec, gw) / (dot(rvec, rvec) + 0.01 * u.h * u.h);
    a = a + WALL_PAIR * u.boundary_viscosity * (psi / rho_i) * laplacian * (p_vel[i].xyz - wall_velocity(j, rvec, r));
    return a;
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn compute_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.particle_count) { return; }
    let i_is_fluid = i < u.n_fluid;
    let xi = p_pos[i].xyz;
    let vi = p_vel[i].xyz;
    let rho_i = p_density[i];
    let p_i = p_pressure[i];
    var accel = vec3<f32>(0.0, 0.0, 0.0);
    var couple = vec3<f32>(0.0, 0.0, 0.0);
    if (i_is_fluid) { accel = u.gravity; }
    let c = cell_coord(xi);
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let cc = c + vec3<i32>(dx, dy, dz);
                if (!in_grid(cc)) { continue; }
                let cell = u32(cell_index(cc));
                let cnt = min(atomicLoad(&g_count[cell]), u.max_per_cell);
                for (var s = 0u; s < cnt; s = s + 1u) {
                    let j = g_cell[cell * u.max_per_cell + s];
                    if (j == i) { continue; }
                    let j_is_fluid = j < u.n_fluid;
                    if (!i_is_fluid && !j_is_fluid) { continue; }
                    let rvec = xi - p_pos[j].xyz;
                    let r = length(rvec);
                    if (r >= 2.0 * u.h || r < 1e-7) { continue; }
                    if (!i_is_fluid) {
                        // Reaction on sample i from fluid particle j, and its
                        // moment about i from acting at j.
                        let f = -u.mass * boundary_accel(j, i, -rvec, r);
                        accel = accel + f;
                        couple = couple + cross(-rvec, f);
                        continue;
                    }
                    if (!j_is_fluid) {
                        accel = accel + boundary_accel(i, j, rvec, r);
                        continue;
                    }
                    let rho_j = p_density[j];
                    let p_j = p_pressure[j];
                    let gw = kernel_grad_w(rvec, r);
                    if (u.solver == 0u) {
                        let pterm = p_i / (rho_i * rho_i) + p_j / (rho_j * rho_j);
                        accel = accel - u.mass * pterm * gw;
                    }
                    let vij = vi - p_vel[j].xyz;
                    let den = dot(rvec, rvec) + 0.01 * u.h * u.h;
                    let m_rho = u.mass / (0.5 * (rho_i + rho_j));
                    accel = accel + m_rho * VISCOUS_PAIR * u.viscosity * dot(rvec, gw) / den * vij;
                    let vr = dot(vij, rvec);
                    if (u.solver == 0u && vr < 0.0) {
                        accel = accel + m_rho * u.artificial_viscosity * u.sound_speed * u.h * vr / den * gw;
                    }
                    if (u.friction > 0.0) {
                        let si = i * 6u;
                        let sj = j * 6u;
                        let wi = 1.0 / (rho_i * rho_i);
                        let wj = 1.0 / (rho_j * rho_j);
                        let mxx = p_stress[si + 0u] * wi + p_stress[sj + 0u] * wj;
                        let myy = p_stress[si + 1u] * wi + p_stress[sj + 1u] * wj;
                        let mzz = p_stress[si + 2u] * wi + p_stress[sj + 2u] * wj;
                        let mxy = p_stress[si + 3u] * wi + p_stress[sj + 3u] * wj;
                        let mxz = p_stress[si + 4u] * wi + p_stress[sj + 4u] * wj;
                        let myz = p_stress[si + 5u] * wi + p_stress[sj + 5u] * wj;
                        accel = accel + u.mass * vec3<f32>(
                            mxx * gw.x + mxy * gw.y + mxz * gw.z,
                            mxy * gw.x + myy * gw.y + myz * gw.z,
                            mxz * gw.x + myz * gw.y + mzz * gw.z,
                        );
                    }
                }
            }
        }
    }
    p_accel[i] = vec4<f32>(accel, 0.0);
    if (!i_is_fluid) {
        p_force[i] = p_force[i] + vec4<f32>(accel, 0.0);
        p_couple[i] = p_couple[i] + vec4<f32>(couple, 0.0);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.particle_count) { return; }
    if (i >= u.n_fluid) {
        p_pos[i] = vec4<f32>(p_pos[i].xyz + p_vel[i].xyz * u.dt, 0.0);
        return;
    }
    var v = p_vel[i].xyz + p_accel[i].xyz * u.dt;
    var x = p_pos[i].xyz + v * u.dt;
    // Position shift: the density pressure moves the particle only, and its
    // velocity is the divergence-free one resampled at the shifted position.
    if (u.position_shift != 0u) { v = p_vel[i].xyz + p_force[i].xyz; }
    let e = u.wall_restitution;
    if (x.x < u.domain_min.x) { x.x = u.domain_min.x; v.x = -e * v.x; }
    if (x.x > u.domain_max.x) { x.x = u.domain_max.x; v.x = -e * v.x; }
    // Floor: reflect, then Coulomb basal friction for the granular preset.
    if (x.y < u.domain_min.y) {
        let vy_in = v.y;
        x.y = u.domain_min.y;
        v.y = -e * vy_in;
        if (u.friction > 0.0) {
            let dvn = max(abs(vy_in) * (1.0 + e), abs(u.gravity.y) * u.dt);
            let vt = length(vec2<f32>(v.x, v.z));
            if (vt > 1.0e-8) {
                let factor = max(0.0, 1.0 - u.friction * dvn / vt);
                v.x = v.x * factor;
                v.z = v.z * factor;
            }
        }
    }
    if (x.y > u.domain_max.y) { x.y = u.domain_max.y; v.y = -e * v.y; }
    if (x.z < u.domain_min.z) { x.z = u.domain_min.z; v.z = -e * v.z; }
    if (x.z > u.domain_max.z) { x.z = u.domain_max.z; v.z = -e * v.z; }
    p_vel[i] = vec4<f32>(v, 0.0);
    p_pos[i] = vec4<f32>(x, 0.0);
}

// Divergence-free SPH (u.solver == 1): per fluid particle the DFSPH factor
// alpha, the predicted density or divergence, and the two pressure fields
// (density solve kappa, divergence solve kappa_v), each kept between steps
// for the warm start. d_err holds every particle's residual for the check
// pass; d_ctrl holds the indirect dispatch arguments (fluid, body samples,
// bodies), the iteration counter, the converged flag and the last solve
// statistics.
@group(3) @binding(0) var<storage, read_write> d_factor:  array<f32>;
@group(3) @binding(1) var<storage, read_write> d_rho_adv: array<f32>;
@group(3) @binding(2) var<storage, read_write> d_kappa:   array<f32>;
@group(3) @binding(3) var<storage, read_write> d_kappa_v: array<f32>;
@group(3) @binding(4) var<storage, read_write> d_err:     array<f32>;
@group(3) @binding(7) var<storage, read_write> d_ctrl:    array<u32>;

const DFSPH_EPS: f32 = 1.0e-5;
const DFSPH_MIN_NEIGHBOURS: f32 = 20.0;
const CTRL_ITER: u32 = 9u;
const CTRL_DONE: u32 = 10u;
const CTRL_STATS: u32 = 11u;
const MODE_FACTOR: u32 = 0u;
const MODE_DIVERGENCE: u32 = 1u;
const MODE_ACCEL_DENSITY: u32 = 2u;
const MODE_ACCEL_DIVERGENCE: u32 = 3u;
const MODE_AIJ: u32 = 4u;
const MODE_REACTION_DENSITY: u32 = 5u;
const MODE_REACTION_DIVERGENCE: u32 = 6u;
const CHECK_SIZE: u32 = 256u;

var<workgroup> check_sum: array<f32, CHECK_SIZE>;
var<workgroup> check_done: u32;
var<workgroup> check_stop: atomic<u32>;

fn dfsph_volume() -> f32 {
    return u.mass / u.rest_density;
}

fn dfsph_kappa(i: u32, mode: u32) -> f32 {
    if (mode == MODE_ACCEL_DENSITY || mode == MODE_REACTION_DENSITY) {
        return d_kappa[i];
    }
    return d_kappa_v[i];
}

// One neighbour sum of particle i for the DFSPH quantity `mode`. Fluid
// neighbours have volume m / rho0, boundary samples psi / rho0.
fn dfsph_gather(i: u32, mode: u32) -> vec4<f32> {
    let xi = p_pos[i].xyz;
    let vi = p_vel[i].xyz;
    let c = cell_coord(xi);
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var ai = vec3<f32>(0.0, 0.0, 0.0);
    var ki = 0.0;
    if (mode == MODE_AIJ) { ai = p_accel[i].xyz; }
    if (mode == MODE_ACCEL_DENSITY || mode == MODE_ACCEL_DIVERGENCE) { ki = dfsph_kappa(i, mode); }
    let reaction = mode == MODE_REACTION_DENSITY || mode == MODE_REACTION_DIVERGENCE;
    let vol_self = p_density[i] / u.rest_density;
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let cc = c + vec3<i32>(dx, dy, dz);
                if (!in_grid(cc)) { continue; }
                let cell = u32(cell_index(cc));
                let cnt = min(atomicLoad(&g_count[cell]), u.max_per_cell);
                for (var s = 0u; s < cnt; s = s + 1u) {
                    let j = g_cell[cell * u.max_per_cell + s];
                    if (j == i) { continue; }
                    let fluid = j < u.n_fluid;
                    if (reaction && !fluid) { continue; }
                    let rvec = xi - p_pos[j].xyz;
                    let r = length(rvec);
                    if (r >= 2.0 * u.h || r < 1e-7) { continue; }
                    let gw = kernel_grad_w(rvec, r);
                    var vol = p_density[j] / u.rest_density;
                    if (fluid) { vol = dfsph_volume(); }
                    switch mode {
                        case MODE_FACTOR: {
                            let g = vol * gw;
                            acc = acc + vec4<f32>(g, select(0.0, dot(g, g), fluid));
                        }
                        case MODE_DIVERGENCE: {
                            let rate = dot(vi - p_vel[j].xyz, gw);
                            if (fluid) {
                                acc.x = acc.x + rate;
                                acc.y = acc.y + 1.0;
                            } else {
                                acc.z = acc.z + vol * rate;
                            }
                        }
                        case MODE_ACCEL_DENSITY, MODE_ACCEL_DIVERGENCE: {
                            var k = ki;
                            if (fluid) { k = ki + dfsph_kappa(j, mode); }
                            acc = acc - vec4<f32>(k * vol * gw, 0.0);
                        }
                        case MODE_AIJ: {
                            if (fluid) {
                                acc.x = acc.x + dot(ai - p_accel[j].xyz, gw);
                            } else {
                                acc.y = acc.y + vol * dot(ai, gw);
                                if (u.coupled != 0u && j >= u.body_first) {
                                    acc.z = acc.z + vol * dot(p_accel[j].xyz, gw);
                                }
                            }
                        }
                        default: {
                            let k = dfsph_kappa(j, mode - 3u);
                            acc = acc - vec4<f32>(u.mass * k * vol_self * gw, 0.0);
                        }
                    }
                }
            }
        }
    }
    return acc;
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dfsph_factor(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.n_fluid) { return; }
    let g = dfsph_gather(i, MODE_FACTOR);
    let sum = g.w + dot(g.xyz, g.xyz);
    d_factor[i] = select(0.0, 1.0 / sum, sum > DFSPH_EPS);
}

// Divergence source: rate of compression, clamped to positive, and marked
// -1 where the particle has too few fluid neighbours to be corrected.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dfsph_divergence_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.n_fluid) { return; }
    let g = dfsph_gather(i, MODE_DIVERGENCE);
    var adv = max(dfsph_volume() * g.x + g.z, 0.0);
    if (g.y < DFSPH_MIN_NEIGHBOURS) { adv = -1.0; }
    d_rho_adv[i] = adv;
    if (adv > 0.0) {
        d_kappa_v[i] = 0.5 * min(d_kappa_v[i], 0.5) / u.dt;
    } else {
        d_kappa_v[i] = 0.0;
    }
}

// Density source: density predicted from the velocities after the
// non-pressure forces, relative to rho0.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dfsph_density_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.n_fluid) { return; }
    d_kappa_v[i] = d_kappa_v[i] * u.dt;
    let g = dfsph_gather(i, MODE_DIVERGENCE);
    let adv = p_density[i] / u.rest_density + u.dt * (dfsph_volume() * g.x + g.z);
    d_rho_adv[i] = adv;
    if (adv > 1.0) {
        d_kappa[i] = 0.5 * min(d_kappa[i], 0.00025) / (u.dt * u.dt);
    } else {
        d_kappa[i] = 0.0;
    }
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dfsph_accel_density(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.n_fluid) { return; }
    p_accel[i] = vec4<f32>(dfsph_gather(i, MODE_ACCEL_DENSITY).xyz, 0.0);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dfsph_accel_divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.n_fluid) { return; }
    p_accel[i] = vec4<f32>(dfsph_gather(i, MODE_ACCEL_DIVERGENCE).xyz, 0.0);
}

// Divergence change from the pressure accelerations, and from the
// velocity change of the coupled body samples.
fn dfsph_aij(i: u32) -> vec2<f32> {
    let g = dfsph_gather(i, MODE_AIJ);
    return vec2<f32>(dfsph_volume() * g.x + g.y, g.z);
}

// One Jacobi sweep of the density solve; d_err gets the compression left.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dfsph_density_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.n_fluid) { return; }
    let h2 = u.dt * u.dt;
    let s = 1.0 - d_rho_adv[i];
    let a = dfsph_aij(i);
    let r = s - a.x * h2 + a.y * u.dt;
    d_kappa[i] = max(d_kappa[i] - 0.5 * r * d_factor[i] / h2, 0.0);
    d_err[i] = -min(r, 0.0);
}

// One Jacobi sweep of the divergence solve; d_err gets the compression rate left.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dfsph_divergence_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.n_fluid) { return; }
    let adv = d_rho_adv[i];
    let a = dfsph_aij(i);
    var r = min(-max(adv, 0.0) - a.x * u.dt + a.y, 0.0);
    if (adv < 0.0) { r = 0.0; }
    d_kappa_v[i] = max(d_kappa_v[i] - 0.5 * r * d_factor[i] / u.dt, 0.0);
    d_err[i] = -r;
}

@compute @workgroup_size(1, 1, 1)
fn dfsph_begin() {
    d_ctrl[0] = u.fluid_groups;
    d_ctrl[1] = 1u;
    d_ctrl[2] = 1u;
    d_ctrl[3] = u.sample_groups;
    d_ctrl[4] = 1u;
    d_ctrl[5] = 1u;
    d_ctrl[6] = u.n_bodies;
    d_ctrl[7] = 1u;
    d_ctrl[8] = 1u;
    d_ctrl[CTRL_ITER] = 0u;
    d_ctrl[CTRL_DONE] = 0u;
}

// Restarts a stopped density solve's dispatches, keeping its iteration count.
@compute @workgroup_size(1, 1, 1)
fn dfsph_resume() {
    d_ctrl[0] = u.fluid_groups;
    d_ctrl[3] = u.sample_groups;
    d_ctrl[6] = u.n_bodies;
    d_ctrl[CTRL_DONE] = 0u;
}

// Mean residual over the fluid; stops the solve's indirect dispatches once
// it is under the tolerance after the minimum iterations, at the cap, or in
// a density solve once body_respond flagged a body, whose flag moves to the
// one the host reads.
// Stats per solve: iterations, error bits, most iterations since reset.
fn dfsph_check(t: u32, divergence: bool) {
    if (t == 0u) {
        check_done = d_ctrl[CTRL_DONE];
        atomicStore(&check_stop, 0u);
    }
    if (workgroupUniformLoad(&check_done) != 0u) { return; }
    if (!divergence) {
        for (var k = t; k < u.n_bodies; k = k + CHECK_SIZE) {
            let free = b_body[k].free;
            if (free.z != 0.0) {
                b_body[k].free = vec4<f32>(free.xy, 0.0, 1.0);
                atomicStore(&check_stop, 1u);
            }
        }
    }
    var sum = 0.0;
    for (var k = t; k < u.n_fluid; k = k + CHECK_SIZE) {
        sum = sum + d_err[k];
    }
    check_sum[t] = sum;
    for (var stride = CHECK_SIZE / 2u; stride > 0u; stride = stride / 2u) {
        workgroupBarrier();
        if (t < stride) { check_sum[t] = check_sum[t] + check_sum[t + stride]; }
    }
    if (t != 0u) { return; }
    let iter = d_ctrl[CTRL_ITER] + 1u;
    d_ctrl[CTRL_ITER] = iter;
    let err = check_sum[0] / f32(max(u.n_fluid, 1u));
    var eta = u.max_error;
    var least = u.min_iterations;
    var most = u.max_iterations;
    var stats = CTRL_STATS;
    if (divergence) {
        eta = u.max_error_v / u.dt;
        least = 1u;
        most = u.max_iterations_v;
        stats = CTRL_STATS + 3u;
    }
    d_ctrl[stats] = iter;
    d_ctrl[stats + 1u] = bitcast<u32>(err);
    d_ctrl[stats + 2u] = max(d_ctrl[stats + 2u], iter);
    if ((err <= eta && iter >= least) || iter >= most || atomicLoad(&check_stop) != 0u) {
        d_ctrl[CTRL_DONE] = 1u;
        d_ctrl[0] = 0u;
        d_ctrl[3] = 0u;
        d_ctrl[6] = 0u;
    }
}

@compute @workgroup_size(CHECK_SIZE, 1, 1)
fn dfsph_check_density(@builtin(local_invocation_index) t: u32) {
    dfsph_check(t, false);
}

@compute @workgroup_size(CHECK_SIZE, 1, 1)
fn dfsph_check_divergence(@builtin(local_invocation_index) t: u32) {
    dfsph_check(t, true);
}

// Pressure reaction on every boundary sample from its fluid neighbours.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dfsph_reaction_density(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + u.n_fluid;
    if (i >= u.particle_count) { return; }
    p_force[i] = p_force[i] + vec4<f32>(dfsph_gather(i, MODE_REACTION_DENSITY).xyz, 0.0);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dfsph_reaction_divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + u.n_fluid;
    if (i >= u.particle_count) { return; }
    p_force[i] = p_force[i] + vec4<f32>(dfsph_gather(i, MODE_REACTION_DIVERGENCE).xyz, 0.0);
}

// Fluid velocity update from the acceleration in p_accel.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dfsph_kick(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.n_fluid) { return; }
    p_vel[i] = vec4<f32>(p_vel[i].xyz + p_accel[i].xyz * u.dt, 0.0);
}

// Velocity change of a fluid particle moved by the density pressure's shift
// dt² a, from the SPH gradient of the fluid velocity at its old position;
// into p_force, which fluid particles do not otherwise use.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dfsph_resample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.n_fluid) { return; }
    let xi = p_pos[i].xyz;
    let vi = p_vel[i].xyz;
    let shift = p_accel[i].xyz * u.dt * u.dt;
    let c = cell_coord(xi);
    var dv = vec3<f32>(0.0, 0.0, 0.0);
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let cc = c + vec3<i32>(dx, dy, dz);
                if (!in_grid(cc)) { continue; }
                let cell = u32(cell_index(cc));
                let cnt = min(atomicLoad(&g_count[cell]), u.max_per_cell);
                for (var s = 0u; s < cnt; s = s + 1u) {
                    let j = g_cell[cell * u.max_per_cell + s];
                    if (j == i || j >= u.n_fluid) { continue; }
                    let rvec = xi - p_pos[j].xyz;
                    let r = length(rvec);
                    if (r >= 2.0 * u.h || r < 1e-7) { continue; }
                    dv = dv + (p_vel[j].xyz - vi) * dot(kernel_grad_w(rvec, r), shift);
                }
            }
        }
    }
    p_force[i] = vec4<f32>(dv * u.mass / p_density[i], 0.0);
}

// Store the density pressure in step-size-free form for the next warm start.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dfsph_store(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.n_fluid) { return; }
    d_kappa[i] = d_kappa[i] * u.dt * u.dt;
}

// Rigid bodies whose motion the host solves inside the DFSPH density solve
// (u.coupled != 0): every iteration each body's velocity change comes from
// the fluid force and torque its samples hold, either from the host or
// predicted by body_respond from the body's anchor (an impulse and the
// twist the host's solver gave for it) and its linear response off the
// anchor; body_sample_change hands it to the samples for the next residual.
// inverse_inertia is the free body's in world axes; free holds its inverse
// mass and reach, and the flags of a body faster than u.body_limit on that
// free response (z, set by body_respond) and of the solve it stopped (w).
// b_local holds each body sample's offset from the centre of mass in the
// body frame, and its body index.
struct Body {
    com: vec4<f32>,
    rot: vec4<f32>,
    vel: vec4<f32>,
    omega: vec4<f32>,
    force: vec4<f32>,
    torque: vec4<f32>,
    dv: vec4<f32>,
    dw: vec4<f32>,
    range: vec4<u32>,
    held_force: vec4<f32>,
    held_torque: vec4<f32>,
    anchor_force: vec4<f32>,
    anchor_torque: vec4<f32>,
    anchor_vel: vec4<f32>,
    anchor_omega: vec4<f32>,
    vel_force: mat3x3<f32>,
    vel_torque: mat3x3<f32>,
    omega_force: mat3x3<f32>,
    omega_torque: mat3x3<f32>,
    inverse_inertia: mat3x3<f32>,
    free: vec4<f32>,
};

@group(3) @binding(5) var<storage, read_write> b_body:  array<Body>;
@group(3) @binding(6) var<storage, read_write> b_local: array<vec4<f32>>;
@group(3) @binding(8) var<storage, read_write> b_share: array<atomic<u32>>;

const BODY_SIZE: u32 = 64u;

var<workgroup> body_force: array<vec3<f32>, BODY_SIZE>;
var<workgroup> body_torque: array<vec3<f32>, BODY_SIZE>;

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// Adds the force and torque on body `k` from its samples' forces in p_accel,
// with the samples' couples in p_couple when `couples`.
fn body_add(t: u32, k: u32, couples: bool) {
    let range = b_body[k].range;
    let com = b_body[k].com.xyz;
    let first = range.x;
    let end = first + range.y;
    var f = vec3<f32>(0.0, 0.0, 0.0);
    var tau = vec3<f32>(0.0, 0.0, 0.0);
    for (var s = first + t; s < end; s = s + BODY_SIZE) {
        let fs = p_accel[s].xyz;
        f = f + fs;
        tau = tau + cross(p_pos[s].xyz - com, fs);
        if (couples) { tau = tau + p_couple[s].xyz; }
    }
    body_force[t] = f;
    body_torque[t] = tau;
    for (var stride = BODY_SIZE / 2u; stride > 0u; stride = stride / 2u) {
        workgroupBarrier();
        if (t < stride) {
            body_force[t] = body_force[t] + body_force[t + stride];
            body_torque[t] = body_torque[t] + body_torque[t + stride];
        }
    }
    if (t != 0u) { return; }
    b_body[k].force = vec4<f32>(b_body[k].force.xyz + body_force[0], 0.0);
    b_body[k].torque = vec4<f32>(b_body[k].torque.xyz + body_torque[0], 0.0);
}

@compute @workgroup_size(BODY_SIZE, 1, 1)
fn body_sum(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) w: vec3<u32>) {
    body_add(t, w.x, false);
}

// Body load of the non-pressure forces, couples included.
@compute @workgroup_size(BODY_SIZE, 1, 1)
fn body_sum_couples(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) w: vec3<u32>) {
    body_add(t, w.x, true);
}

// Pressure force on every body sample from the current iterate, into p_accel.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn body_probe_density(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + u.body_first;
    if (i >= u.particle_count) { return; }
    p_accel[i] = vec4<f32>(dfsph_gather(i, MODE_REACTION_DENSITY).xyz, 0.0);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn body_probe_divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + u.body_first;
    if (i >= u.particle_count) { return; }
    p_accel[i] = vec4<f32>(dfsph_gather(i, MODE_REACTION_DIVERGENCE).xyz, 0.0);
}

// Velocity change of every body sample from its body's.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn body_sample_change(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + u.body_first;
    if (i >= u.particle_count) { return; }
    let k = bitcast<u32>(b_local[i].w);
    let r = p_pos[i].xyz - b_body[k].com.xyz;
    p_accel[i] = vec4<f32>(b_body[k].dv.xyz + cross(b_body[k].dw.xyz, r), 0.0);
}

// Twist of body b predicted for the impulse (jf, jt) from its anchor.
fn body_predict(b: Body, jf: vec3<f32>, jt: vec3<f32>) -> array<vec3<f32>, 2> {
    let df = jf - b.anchor_force.xyz;
    let dq = jt - b.anchor_torque.xyz;
    return array<vec3<f32>, 2>(
        b.anchor_vel.xyz + b.vel_force * df + b.vel_torque * dq,
        b.anchor_omega.xyz + b.omega_force * df + b.omega_torque * dq,
    );
}

// The impulse each body holds before the density solve, and its velocity
// predicted for it, which body_place moves the samples on.
@compute @workgroup_size(1, 1, 1)
fn body_hold(@builtin(workgroup_id) w: vec3<u32>) {
    let k = w.x;
    let b = b_body[k];
    let jf = b.force.xyz * u.dt;
    let jt = b.torque.xyz * u.dt;
    let t = body_predict(b, jf, jt);
    b_body[k].held_force = vec4<f32>(jf, 0.0);
    b_body[k].held_torque = vec4<f32>(jt, 0.0);
    b_body[k].vel = vec4<f32>(t[0], 0.0);
    b_body[k].omega = vec4<f32>(t[1], 0.0);
    b_body[k].force = vec4<f32>(0.0);
    b_body[k].torque = vec4<f32>(0.0);
    b_body[k].dv = vec4<f32>(0.0);
    b_body[k].dw = vec4<f32>(0.0);
}

// Each body's velocity change predicted for the impulse it holds plus the
// last pressure's, its force cleared for the next sum, and its flag set if
// that impulse moves it faster than u.body_limit on its free response.
@compute @workgroup_size(1, 1, 1)
fn body_respond(@builtin(workgroup_id) w: vec3<u32>) {
    let k = w.x;
    let b = b_body[k];
    let t = body_predict(
        b,
        b.held_force.xyz + b.force.xyz * u.dt,
        b.held_torque.xyz + b.torque.xyz * u.dt,
    );
    b_body[k].dv = vec4<f32>(t[0] - b.vel.xyz, 0.0);
    b_body[k].dw = vec4<f32>(t[1] - b.omega.xyz, 0.0);
    b_body[k].force = vec4<f32>(0.0);
    b_body[k].torque = vec4<f32>(0.0);
    let jf = b.held_force.xyz + b.force.xyz * u.dt;
    let jt = b.held_torque.xyz + b.torque.xyz * u.dt;
    let fast = length(b.free.x * jf) + length(b.inverse_inertia * jt) * b.free.y;
    if (!(fast <= u.body_limit)) {
        b_body[k].free.z = 1.0;
    }
}

// Bodies one particle reaches beyond BODY_SLOTS are bounded together;
// SHARE_SCALE is the fixed point of the bodies' shares in b_share, whose
// last entry holds the share of bodies past the slots.
const BODY_SLOTS: u32 = 4u;
const SHARE_SCALE: f32 = 4096.0;

// The coupled bodies in reach of a fluid particle: per body, the sum g of
// its samples' V grad W and the sum h of their moments about its centre of
// mass; past BODY_SLOTS bodies, the sum of every further sample's own norm.
struct Reach {
    ids: array<u32, BODY_SLOTS>,
    g: array<vec3<f32>, BODY_SLOTS>,
    h: array<vec3<f32>, BODY_SLOTS>,
    count: u32,
    over: f32,
};

// The impulse pair (g, h) on body k dotted with its free response to it.
fn body_norm(k: u32, g: vec3<f32>, h: vec3<f32>) -> f32 {
    return b_body[k].free.x * dot(g, g) + dot(h, b_body[k].inverse_inertia * h);
}

fn body_reach(i: u32) -> Reach {
    var reach: Reach;
    let xi = p_pos[i].xyz;
    let c = cell_coord(xi);
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let cc = c + vec3<i32>(dx, dy, dz);
                if (!in_grid(cc)) { continue; }
                let cell = u32(cell_index(cc));
                let cnt = min(atomicLoad(&g_count[cell]), u.max_per_cell);
                for (var s = 0u; s < cnt; s = s + 1u) {
                    let j = g_cell[cell * u.max_per_cell + s];
                    if (j < u.body_first || j >= u.particle_count) { continue; }
                    let rvec = xi - p_pos[j].xyz;
                    let r = length(rvec);
                    if (r >= 2.0 * u.h || r < 1e-7) { continue; }
                    let k = bitcast<u32>(b_local[j].w);
                    let g = (p_density[j] / u.rest_density) * kernel_grad_w(rvec, r);
                    let h = cross(p_pos[j].xyz - b_body[k].com.xyz, g);
                    var slot = reach.count;
                    for (var q = 0u; q < reach.count; q = q + 1u) {
                        if (reach.ids[q] == k) { slot = q; }
                    }
                    if (slot == reach.count && reach.count < BODY_SLOTS) {
                        reach.ids[slot] = k;
                        reach.count = reach.count + 1u;
                    }
                    if (slot < BODY_SLOTS) {
                        reach.g[slot] = reach.g[slot] + g;
                        reach.h[slot] = reach.h[slot] + h;
                    } else {
                        reach.over = reach.over + sqrt(max(body_norm(k, g, h), 0.0));
                    }
                }
            }
        }
    }
    return reach;
}

// The fluid-only diagonal dfsph_factor left, 0 where it found none.
fn fluid_diagonal(i: u32) -> f32 {
    return select(0.0, 1.0 / d_factor[i], d_factor[i] > 0.0);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn body_share_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < arrayLength(&b_share)) { atomicStore(&b_share[gid.x], 0u); }
}

// Each coupled body's share of the diagonals in its reach: per particle,
// the body's own term over the particle's diagonal with every own term,
// summed in fixed point and rounded up.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dfsph_body_share(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.n_fluid) { return; }
    let reach = body_reach(i);
    if (reach.count == 0u) { return; }
    let over = u.mass * reach.over * reach.over;
    var terms: array<f32, BODY_SLOTS>;
    var own = over;
    for (var q = 0u; q < reach.count; q = q + 1u) {
        terms[q] = u.mass * body_norm(reach.ids[q], reach.g[q], reach.h[q]);
        own = own + terms[q];
    }
    let whole = fluid_diagonal(i) + own;
    if (!(whole > DFSPH_EPS)) { return; }
    for (var q = 0u; q < reach.count; q = q + 1u) {
        atomicAdd(&b_share[reach.ids[q]], u32(ceil(SHARE_SCALE * terms[q] / whole)));
    }
    if (over > 0.0) {
        atomicAdd(&b_share[arrayLength(&b_share) - 1u], u32(ceil(SHARE_SCALE * over / whole)));
    }
}

// The diagonal with the coupled bodies' response: the particle's own body
// terms added, the whole scaled by one plus the shares of the bodies in its
// reach and of the bodies past the slots.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn dfsph_body_factor(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.n_fluid) { return; }
    let reach = body_reach(i);
    if (reach.count == 0u) { return; }
    var own = u.mass * reach.over * reach.over;
    var shares = f32(atomicLoad(&b_share[arrayLength(&b_share) - 1u]));
    for (var q = 0u; q < reach.count; q = q + 1u) {
        own = own + u.mass * body_norm(reach.ids[q], reach.g[q], reach.h[q]);
        shares = shares + f32(atomicLoad(&b_share[reach.ids[q]]));
    }
    let whole = (fluid_diagonal(i) + own) * (1.0 + shares / SHARE_SCALE);
    d_factor[i] = select(0.0, 1.0 / whole, whole > DFSPH_EPS);
}

@compute @workgroup_size(1, 1, 1)
fn body_clear(@builtin(workgroup_id) w: vec3<u32>) {
    b_body[w.x].force = vec4<f32>(0.0);
    b_body[w.x].torque = vec4<f32>(0.0);
}

// Body sample positions and velocities from their body's state.
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn body_place(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + u.body_first;
    if (i >= u.particle_count) { return; }
    let k = bitcast<u32>(b_local[i].w);
    let r = quat_rotate(b_body[k].rot, b_local[i].xyz);
    p_pos[i] = vec4<f32>(b_body[k].com.xyz + r, 0.0);
    p_vel[i] = vec4<f32>(b_body[k].vel.xyz + cross(b_body[k].omega.xyz, r), 0.0);
}


