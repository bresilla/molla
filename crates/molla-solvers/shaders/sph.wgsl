// Weakly-compressible SPH (WCSPH) fluid with Akinci rigid boundaries.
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
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

@group(1) @binding(0) var<storage, read_write> p_pos:      array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> p_vel:      array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> p_density:  array<f32>;
@group(1) @binding(3) var<storage, read_write> p_pressure: array<f32>;
@group(1) @binding(4) var<storage, read_write> p_accel:    array<vec4<f32>>;
@group(1) @binding(5) var<storage, read_write> p_stress:   array<f32>;
@group(1) @binding(6) var<storage, read_write> p_force:    array<vec4<f32>>;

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

// Fluid-boundary pressure and viscous acceleration on fluid particle i
// from boundary sample j: Akinci 2012 form with the sample pressure
// extrapolated hydrostatically from i (Adami et al. 2012).
fn boundary_accel(i: u32, j: u32, rvec: vec3<f32>, r: f32) -> vec3<f32> {
    let rho_i = p_density[i];
    let p_i = p_pressure[i];
    let psi = p_density[j];
    let gw = kernel_grad_w(rvec, r);
    let p_b = max(p_i - rho_i * dot(u.gravity, rvec), 0.0);
    let dp = p_i / (rho_i * rho_i) + p_b / (u.rest_density * u.rest_density);
    var a = -psi * dp * gw;
    let vr = dot(p_vel[i].xyz - p_vel[j].xyz, rvec);
    if (vr < 0.0) {
        let nu = u.boundary_viscosity * u.h * u.sound_speed / (2.0 * rho_i);
        let pi_ib = -nu * vr / (dot(rvec, rvec) + 0.01 * u.h * u.h);
        a = a - psi * pi_ib * gw;
    }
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
                        // Reaction on sample i from fluid particle j.
                        accel = accel - u.mass * boundary_accel(j, i, -rvec, r);
                        continue;
                    }
                    if (!j_is_fluid) {
                        accel = accel + boundary_accel(i, j, rvec, r);
                        continue;
                    }
                    let rho_j = p_density[j];
                    let p_j = p_pressure[j];
                    let gw = kernel_grad_w(rvec, r);
                    let pterm = p_i / (rho_i * rho_i) + p_j / (rho_j * rho_j);
                    accel = accel - u.mass * pterm * gw;
                    let vr = dot(vi - p_vel[j].xyz, rvec);
                    if (vr < 0.0) {
                        let mu = u.h * vr / (dot(rvec, rvec) + 0.01 * u.h * u.h);
                        let visc = -u.viscosity * u.sound_speed * mu / (0.5 * (rho_i + rho_j));
                        accel = accel - u.mass * visc * gw;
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
