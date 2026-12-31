struct Params { islands: u32, blocks: u32, iterations: u32, tolerance: f32, scratch_stride: u32, pad0: u32, pad1: u32, pad2: u32 }
struct Block { contact: vec4<f32>, metadata: vec4<u32> }
struct Solution { impulse: vec4<f32>, velocity: vec4<f32>, diagnostics: vec4<u32> }
@group(0) @binding(0) var<storage, read> gram: array<f32>;
@group(0) @binding(1) var<storage, read> free: array<f32>;
@group(0) @binding(2) var<storage, read> blocks: array<Block>;
@group(0) @binding(3) var<storage, read> counts: array<u32>;
@group(0) @binding(4) var<storage, read> island_count: array<u32>;
@group(0) @binding(5) var<storage, read_write> status: atomic<u32>;
@group(0) @binding(6) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(7) var<storage, read_write> solutions: array<Solution>;
@group(0) @binding(8) var<storage, read_write> diagnostics: array<vec4<u32>>;
@group(0) @binding(9) var<uniform> u: Params;
const INPUT: u32 = 33554432u;
const NONFINITE: u32 = 67108864u;
const PSD: u32 = 134217728u;
const CONVERGENCE: u32 = 268435456u;
const MAX: f32 = 3.4028234e38;

fn finite(v: f32) -> bool { return v == v && abs(v) <= MAX; }
fn finite3(v: vec3<f32>) -> bool { return finite(v.x) && finite(v.y) && finite(v.z); }
fn norm2(v: vec2<f32>) -> f32 {
    let scale = max(abs(v.x), abs(v.y));
    if scale == 0.0 { return 0.0; }
    return scale * length(v / scale);
}
fn sread(i: u32) -> f32 { return scratch[i]; }
fn swrite(i: u32, v: f32) { scratch[i] = v; }
fn rounded(_i: u32, v: f32) -> f32 { return opaque_round(u.islands, v); }
fn fault(island: u32, code: u32) {
    diagnostics[island].x = code;
    atomicOr(&status, code);
}
fn normal_roundoff(impulse: f32, velocity: f32, diagonal: f32) -> f32 {
    if impulse == 0.0 { return 0.0; }
    let bits = bitcast<u32>(impulse);
    let increase = velocity < 0.0;
    let next = bitcast<f32>(select(bits - 1u, bits + 1u, (impulse > 0.0) == increase));
    if !finite(next) { return 0.0; }
    return 0.5*abs(next-impulse)*diagonal;
}
fn fast_physical_product(island: u32, n: u32, row: u32, x: u32, initial: f32) -> f32 {
    let stride = 3u * u.blocks;
    let row_base = island * stride * stride + row * stride;
    var sum = initial;
    for (var j = 0u; j < n; j += 1u) {
        let b = sread(x + j);
        if b == 0.0 { continue; }
        sum = fma(gram[row_base + j], b, sum);
    }
    return sum;
}
fn fast_product(island: u32, n: u32, row: u32, x: u32, initial: f32) -> f32 {
    let physical = fast_physical_product(island, n, row, x, initial);
    let block = blocks[island * u.blocks + row / 3u];
    if row % 3u == 0u && block.metadata.x == 3u {
        return fma(block.contact.z, sread(x + row), physical);
    }
    return physical;
}
fn physical_product(island: u32, n: u32, row: u32, x: u32, initial: f32) -> f32 {
    let stride = 3u * u.blocks;
    let temp = (island + 1u) * u.scratch_stride - 1u;
    var sum = initial; var low = 0.0;
    for (var j = 0u; j < n; j += 1u) {
        let b = sread(x+j);
        if b == 0.0 { continue; }
        let a = gram[island*stride*stride + row*stride + j];
        let v = rounded(temp, a*b); let total = rounded(temp, sum+v);
        let virtual_v = rounded(temp, total-sum); let virtual_sum = rounded(temp, total-virtual_v);
        low += (sum-virtual_sum) + (v-virtual_v) + fma(a, b, -v);
        sum = total;
    }
    return sum + low;
}
fn product(island: u32, n: u32, row: u32, x: u32, initial: f32) -> f32 {
    let physical = physical_product(island,n,row,x,initial);
    let block = blocks[island*u.blocks+row/3u];
    if row%3u == 0u && block.metadata.x == 3u {
        return fma(block.contact.z,sread(x+row),physical);
    }
    return physical;
}
struct TangentEigen {
    scale: f32,
    high: f32,
    low: f32,
    pad: f32,
    first: vec2<f32>,
    second: vec2<f32>,
}
fn eigen_tangent(a: vec3<f32>) -> TangentEigen {
    let scale = max(a.x, a.z);
    if scale == 0.0 {
        return TangentEigen(0.0, 0.0, 0.0, 0.0, vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0));
    }
    let normalized = a / scale;
    let high = 0.5 * (normalized.x + normalized.z) + norm2(vec2<f32>(0.5 * (normalized.x - normalized.z), normalized.y));
    let low = max(fma(normalized.x, normalized.z, -normalized.y * normalized.y) / high, 0.0);
    var first = vec2<f32>(high - normalized.z, normalized.y);
    if normalized.x < normalized.z { first = vec2<f32>(normalized.y, high - normalized.x); }
    if all(first == vec2<f32>(0.0)) { first = vec2<f32>(1.0, 0.0); }
    first /= norm2(first);
    let second = vec2<f32>(-first.y, first.x);
    return TangentEigen(scale, high, low, 0.0, first, second);
}
fn disk_eigen(e: TangentEigen, v: vec2<f32>, radius: f32) -> vec2<f32> {
    if radius == 0.0 { return vec2<f32>(0.0); }
    if e.scale == 0.0 {
        let nv = norm2(v);
        if nv == 0.0 { return vec2<f32>(0.0); }
        return -v * (radius / nv);
    }
    let p_scaled = vec2<f32>(dot(e.first, v), dot(e.second, v)) / e.scale;
    if e.high > 0.0 && (e.low > 0.0 || p_scaled.y == 0.0) {
        let ux = -p_scaled.x / e.high;
        let uy = select(0.0, -p_scaled.y / e.low, e.low > 0.0);
        if norm2(vec2<f32>(ux, uy)) <= radius {
            return e.first * ux + e.second * uy;
        }
    }
    let q0 = abs(p_scaled.x) / radius;
    let q1 = abs(p_scaled.y) / radius;
    var lo = 0.0;
    var hi = norm2(vec2<f32>(q0, q1));
    if hi == 0.0 { return vec2<f32>(0.0); }
    for (var i = 0u; i < 28u; i += 1u) {
        let mid = 0.5 * lo + 0.5 * hi;
        if mid == lo || mid == hi { break; }
        let a0 = q0 / (e.high + mid);
        let a1 = q1 / (e.low + mid);
        if a0 * a0 + a1 * a1 > 1.0 { lo = mid; } else { hi = mid; }
    }
    let vx = -p_scaled.x / (e.high + hi);
    let vy = -p_scaled.y / (e.low + hi);
    return e.first * vx + e.second * vy;
}
fn evaluate_eigen(normal: f32, a: vec3<f32>, e: TangentEigen, velocity: vec3<f32>, mu: f32) -> vec4<f32> {
    let t = disk_eigen(e, velocity.yz + a.yz * normal, mu * normal);
    return vec4<f32>(normal, t, velocity.x + dot(a, vec3<f32>(normal, t)));
}
fn contact(island: u32, a: vec3<f32>, tangent: vec3<f32>, velocity: vec3<f32>, mu: f32) -> vec3<f32> {
    if velocity.x >= 0.0 { return vec3<f32>(0.0); }
    let scale = max(a.x, max(tangent.x, tangent.z));
    if scale == 0.0 || a.x == 0.0 { fault(island, CONVERGENCE); return vec3<f32>(0.0); }
    if mu == 0.0 || all(a.yz == vec2<f32>(0.0)) {
        let normal = -velocity.x / a.x;
        if mu == 0.0 { return vec3<f32>(normal, 0.0, 0.0); }
        return vec3<f32>(normal, disk_eigen(eigen_tangent(tangent), velocity.yz, mu * normal));
    }
    let speed = max(1.0, max(abs(velocity.x), max(abs(velocity.y), abs(velocity.z))));
    let aa = a / scale; let tt = tangent / scale; let vv = velocity / speed;
    let e = eigen_tangent(tt);
    // Exact 3x3 sticking fast-path via Schur complement of T.
    if e.scale > 0.0 && e.low > 1e-10 * e.high {
        let pv = vec2<f32>(dot(e.first, vv.yz), dot(e.second, vv.yz)) / e.scale;
        let pa = vec2<f32>(dot(e.first, aa.yz), dot(e.second, aa.yz)) / e.scale;
        let tv = e.first * (-pv.x / e.high) + e.second * (-pv.y / e.low);
        let ta = e.first * (-pa.x / e.high) + e.second * (-pa.y / e.low);
        let schur = aa.x + dot(aa.yz, ta);
        if schur > 1e-10 * aa.x {
            let n_stick = -(vv.x + dot(aa.yz, tv)) / schur;
            if n_stick > 0.0 {
                let t_stick = tv + ta * n_stick;
                if norm2(t_stick) <= mu * n_stick && finite(n_stick) && finite(t_stick.x) && finite(t_stick.y) {
                    return vec3<f32>(n_stick, t_stick.x, t_stick.y) * (speed / scale);
                }
            }
        }
    }
    var low = 0.0; var high = -vv.x / aa.x;
    var best = evaluate_eigen(high, aa, e, vv, mu);
    var bracketed = best.w >= 0.0;
    for (var i = 0u; i < 64u && !bracketed; i += 1u) {
        if abs(best.w) * speed <= u.tolerance * 0.1 { return best.xyz * (speed / scale); }
        low = high; high *= 2.0;
        best = evaluate_eigen(high, aa, e, vv, mu);
        if !finite3(best.xyz) || !finite(best.w) { fault(island, NONFINITE); return vec3<f32>(0.0); }
        bracketed = best.w >= 0.0;
    }
    if !bracketed { fault(island, CONVERGENCE); return vec3<f32>(0.0); }
    for (var i = 0u; i < 32u; i += 1u) {
        if abs(best.w) * speed <= u.tolerance * 0.1 { break; }
        let middle = 0.5 * low + 0.5 * high;
        if middle == low || middle == high { break; }
        let value = evaluate_eigen(middle, aa, e, vv, mu);
        if abs(value.w) < abs(best.w) { best = value; }
        if value.w > 0.0 { high = middle; } else { low = middle; }
    }
    return best.xyz * (speed / scale);
}

// True if the matrix, scaled to a unit diagonal, is positive semidefinite up to rounding.
// The largest remaining diagonal goes first. In a fixed order a small pivot of almost parallel
// rows magnifies the rounding of the rows after it, and a valid singular matrix looks indefinite.
fn positive_semidefinite(matrix: u32, factor: u32, stride: u32, n: u32) -> bool {
    for (var i = 0u; i < n; i += 1u) {
        for (var j = 0u; j < n; j += 1u) {
            let scale = sqrt(gram[matrix+i*stride+i])*sqrt(gram[matrix+j*stride+j]);
            var value = 0.0;
            if scale > 0.0 { value = gram[matrix+max(i,j)*stride+min(i,j)]/scale; }
            if !finite(value) { return false; }
            swrite(factor+i*stride+j,value);
        }
    }
    for (var k = 0u; k < n; k += 1u) {
        var pivot = k;
        for (var i = k+1u; i < n; i += 1u) {
            if sread(factor+i*stride+i) > sread(factor+pivot*stride+pivot) { pivot = i; }
        }
        let diagonal = sread(factor+pivot*stride+pivot);
        if diagonal <= 1e-4 {
            for (var i = k; i < n; i += 1u) {
                if sread(factor+i*stride+i) < -5e-3 { return false; }
                for (var j = k; j < i; j += 1u) {
                    if abs(sread(factor+i*stride+j)) > 5e-3 { return false; }
                }
            }
            return true;
        }
        if pivot != k {
            for (var j = k; j < n; j += 1u) {
                let value = sread(factor+k*stride+j);
                swrite(factor+k*stride+j,sread(factor+pivot*stride+j));
                swrite(factor+pivot*stride+j,value);
            }
            for (var i = k; i < n; i += 1u) {
                let value = sread(factor+i*stride+k);
                swrite(factor+i*stride+k,sread(factor+i*stride+pivot));
                swrite(factor+i*stride+pivot,value);
            }
        }
        for (var i = k+1u; i < n; i += 1u) {
            let left = sread(factor+i*stride+k)/diagonal;
            for (var j = k+1u; j <= i; j += 1u) {
                let value = sread(factor+i*stride+j)-left*sread(factor+j*stride+k);
                if !finite(value) { return false; }
                swrite(factor+i*stride+j,value);
                swrite(factor+j*stride+i,value);
            }
        }
    }
    return true;
}

@compute @workgroup_size(64)
fn solve_impacts(@builtin(global_invocation_id) id: vec3<u32>) {
    let island = id.x;
    if island >= u.islands { return; }
    var empty: Solution;
    for (var b = 0u; b < u.blocks; b += 1u) { solutions[island*u.blocks+b] = empty; }
    if atomicLoad(&status) != 0u { return; }
    diagnostics[island] = vec4<u32>(0u);
    if island_count[0] > u.islands { fault(island, INPUT); return; }
    if island >= island_count[0] { return; }
    let count = counts[island];
    if count > u.blocks { fault(island, INPUT); return; }
    let stride = 3u*u.blocks; let n = 3u*count;
    let matrix = island*stride*stride;
    let factor = island*u.scratch_stride;
    let x = factor + stride*stride; let shifted = x+stride; let gradient = shifted+stride; let modes = gradient+stride;
    for (var b = 0u; b < count; b += 1u) {
        let block = blocks[island*u.blocks+b]; let kind = block.metadata.x; let c = block.contact;
        let r = 3u*b;
        if kind > 3u || block.metadata.y > 1u || any(block.metadata.zw != vec2<u32>(0u)) { fault(island, INPUT); return; }
        let v = vec3<f32>(free[island*stride+r], free[island*stride+r+1u], free[island*stride+r+2u]);
        if !finite3(v) { fault(island, NONFINITE); return; }
        if kind == 3u {
            if (bitcast<u32>(c.x)&0x7fffffffu) > 0x7f800000u || (bitcast<u32>(c.y)&0x7fffffffu) > 0x7f800000u
                || c.x > c.y || c.x > MAX || c.y < -MAX
                || !finite(c.z) || c.z < 0.0 || c.w != 0.0 { fault(island, INPUT); return; }
        } else if !finite3(c.xyz) || !finite(c.w) { fault(island, NONFINITE); return; }
        if kind == 0u {
            if c.y < 0.0 || c.x < c.y || c.z < 0.0 || c.z > 1.0 || c.w != v.x || v.x > 0.0 { fault(island, INPUT); return; }
            swrite(shifted+r, v.x+c.z*v.x); swrite(shifted+r+1u, 2.0*v.y); swrite(shifted+r+2u, 2.0*v.z);
        } else {
            if (kind != 3u && any(c != vec4<f32>(0.0))) || block.metadata.y != 0u || any(v.yz != vec2<f32>(0.0)) { fault(island, INPUT); return; }
            swrite(shifted+r, v.x); swrite(shifted+r+1u, 0.0); swrite(shifted+r+2u, 0.0);
        }
        swrite(modes+b, f32(block.metadata.y));
    }
    for (var i = 0u; i < n; i += 1u) {
        if !finite(sread(shifted+i)) { fault(island, NONFINITE); return; }
        let di = gram[matrix+i*stride+i];
        if !finite(di) { fault(island, NONFINITE); return; }
        if di < 0.0 { fault(island, PSD); return; }
        for (var j = 0u; j < n; j += 1u) {
            let value = gram[matrix+i*stride+j]; let transpose = gram[matrix+j*stride+i];
            let dj = gram[matrix+j*stride+j];
            if !finite(value) || !finite(transpose) || !finite(dj) { fault(island, NONFINITE); return; }
            let scale = sqrt(di)*sqrt(max(dj, 0.0));
            if !finite(scale) || abs(value-transpose) > 2e-6*scale || abs(value) > scale*(1.0+2e-6) { fault(island, PSD); return; }
            if (i%3u != 0u && blocks[island*u.blocks+i/3u].metadata.x != 0u)
                || (j%3u != 0u && blocks[island*u.blocks+j/3u].metadata.x != 0u) {
                if value != 0.0 { fault(island, INPUT); return; }
            }
        }
    }
    if !positive_semidefinite(matrix,factor,stride,n) { fault(island, PSD); return; }
    var iterations = 0u;
    for (var i = 0u; i < n; i += 1u) { swrite(x+i, 0.0); }
    let max_transitions = min(count, 8u);
    for (var transition = 0u; transition <= max_transitions; transition += 1u) {
        var converged = false; var residual = MAX;
        var use_compensated = false;
        for (var sweep = 0u; sweep < u.iterations; sweep += 1u) {
            iterations += 1u;
            var changed = false;
            for (var b = 0u; b < count; b += 1u) {
                let block = blocks[island*u.blocks+b]; let r = 3u*b;
                let a = vec3<f32>(gram[matrix+r*stride+r], gram[matrix+r*stride+r+1u], gram[matrix+r*stride+r+2u]);
                if block.metadata.x == 0u {
                    let old_x = vec3<f32>(sread(x+r), sread(x+r+1u), sread(x+r+2u));
                    let t = vec3<f32>(gram[matrix+(r+1u)*stride+r+1u], gram[matrix+(r+1u)*stride+r+2u], gram[matrix+(r+2u)*stride+r+2u]);
                    swrite(x+r, 0.0); swrite(x+r+1u, 0.0); swrite(x+r+2u, 0.0);
                    var v: vec3<f32>;
                    if use_compensated {
                        v = vec3<f32>(product(island,n,r,x,sread(shifted+r)), product(island,n,r+1u,x,sread(shifted+r+1u)), product(island,n,r+2u,x,sread(shifted+r+2u)));
                    } else {
                        v = vec3<f32>(fast_product(island,n,r,x,sread(shifted+r)), fast_product(island,n,r+1u,x,sread(shifted+r+1u)), fast_product(island,n,r+2u,x,sread(shifted+r+2u)));
                    }
                    let mu = select(block.contact.x, block.contact.y, sread(modes+b) != 0.0);
                    let value = contact(island,a,t,v,mu);
                    if !finite3(value) { fault(island, NONFINITE); return; }
                    if bitcast<u32>(value.x) != bitcast<u32>(old_x.x)
                        || bitcast<u32>(value.y) != bitcast<u32>(old_x.y)
                        || bitcast<u32>(value.z) != bitcast<u32>(old_x.z) {
                        changed = true;
                    }
                    swrite(x+r,value.x); swrite(x+r+1u,value.y); swrite(x+r+2u,value.z);
                } else {
                    let old_val = sread(x+r);
                    var velocity = 0.0;
                    if use_compensated {
                        velocity = product(island,n,r,x,sread(shifted+r));
                    } else {
                        velocity = fast_product(island,n,r,x,sread(shifted+r));
                    }
                    var value = old_val;
                    var diagonal = a.x;
                    if block.metadata.x == 3u { diagonal += block.contact.z; }
                    if diagonal > 0.0 { value -= velocity/diagonal; }
                    else if block.metadata.x == 3u {
                        value = 0.0;
                        if velocity > 0.0 { value = block.contact.x; }
                        else if velocity < 0.0 { value = block.contact.y; }
                    }
                    if block.metadata.x == 2u { value = max(value,0.0); }
                    if block.metadata.x == 3u { value = clamp(value,block.contact.x,block.contact.y); }
                    if !finite(value) { fault(island, NONFINITE); return; }
                    if bitcast<u32>(value) != bitcast<u32>(old_val) { changed = true; }
                    swrite(x+r,value);
                }
            }
            if atomicLoad(&status) != 0u { return; }
            let check_residual = sweep < 8u || (sweep & 7u) == 7u || !changed || sweep + 1u == u.iterations;
            if !check_residual { continue; }
            residual = 0.0;
            var excess = 0.0;
            for (var b = 0u; b < count; b += 1u) {
                let block = blocks[island*u.blocks+b]; let r = 3u*b;
                let impulse = vec3<f32>(sread(x+r),sread(x+r+1u),sread(x+r+2u));
                let v = vec3<f32>(product(island,n,r,x,sread(shifted+r)), product(island,n,r+1u,x,sread(shifted+r+1u)), product(island,n,r+2u,x,sread(shifted+r+2u)));
                if !finite3(v) { fault(island, NONFINITE); return; }
                swrite(gradient+r,v.x); swrite(gradient+r+1u,v.y); swrite(gradient+r+2u,v.z);
                var error = abs(v.x);
                if block.metadata.x == 3u {
                    if block.contact.x == block.contact.y { error = 0.0; }
                    else if impulse.x == block.contact.x { error = max(-v.x,0.0); }
                    else if impulse.x == block.contact.y { error = max(v.x,0.0); }
                } else if block.metadata.x != 1u && impulse.x == 0.0 { error = max(-v.x,0.0); }
                residual = max(residual,error);
                excess = max(excess,max(error-normal_roundoff(impulse.x,v.x,gram[matrix+r*stride+r]),0.0));
                if block.metadata.x != 0u { continue; }
                let mu = select(block.contact.x,block.contact.y,sread(modes+b) != 0.0);
                let radius = mu*impulse.x; let length_t = norm2(impulse.yz);
                if !finite(radius) || !finite(length_t) { fault(island, NONFINITE); return; }
                if impulse.x < 0.0 || length_t > radius*(1.0+2e-6) { residual = MAX; excess = MAX; }
                if radius == 0.0 { continue; }
                if length_t == 0.0 { let error_t = 0.5*norm2(v.yz); residual = max(residual,error_t); excess = max(excess,error_t); continue; }
                let direction = impulse.yz/length_t;
                let multiplier = max(-dot(v.yz,direction),0.0);
                let gap = max(radius-length_t,0.0)/radius;
                var stationarity = norm2(v.yz);
                if multiplier > 0.0 {
                    let temp = (island+1u)*u.scratch_stride-1u;
                    let product_t = rounded(temp,v.z*impulse.y);
                    let determinant = fma(v.y,impulse.z,-product_t)-fma(v.z,impulse.y,-product_t);
                    stationarity = abs(determinant)/length_t;
                }
                if !finite(stationarity) { fault(island, NONFINITE); return; }
                let error_t = 0.5*max(stationarity,multiplier*gap);
                residual = max(residual,error_t); excess = max(excess,error_t);
            }
            if excess <= u.tolerance { converged = true; break; }
            if !changed {
                if !use_compensated { use_compensated = true; }
                else { break; }
            }
        }
        diagnostics[island] = vec4<u32>(0u,iterations,bitcast<u32>(residual),0u);
        if !converged { fault(island, CONVERGENCE); return; }
        var promoted = false;
        for (var b = 0u; b < count; b += 1u) {
            if blocks[island*u.blocks+b].metadata.x == 0u && sread(modes+b) == 0.0
                && 0.5*norm2(vec2<f32>(sread(gradient+3u*b+1u),sread(gradient+3u*b+2u))) > 1e-4 {
                swrite(modes+b,1.0); promoted = true;
            }
        }
        if promoted { continue; }
        for (var b = 0u; b < count; b += 1u) {
            let r = 3u*b; let slot = island*u.blocks+b;
            let velocity = vec3<f32>(physical_product(island,n,r,x,free[island*stride+r]),physical_product(island,n,r+1u,x,free[island*stride+r+1u]),physical_product(island,n,r+2u,x,free[island*stride+r+2u]));
            if !finite3(velocity) { fault(island, NONFINITE); return; }
            let sticking = blocks[slot].metadata.x == 0u && 0.5*norm2(vec2<f32>(sread(gradient+r+1u),sread(gradient+r+2u))) <= u.tolerance;
            solutions[slot] = Solution(vec4<f32>(sread(x+r),sread(x+r+1u),sread(x+r+2u),0.0),vec4<f32>(velocity,0.0),vec4<u32>(u32(sread(modes+b)),u32(sticking),iterations,bitcast<u32>(residual)));
        }
        return;
    }
    fault(island,CONVERGENCE);
}
