struct MaterialResponse {
    energy: f32,
    gradient: mat3x3<f32>,
    hessian: array<f32, 81>,
    valid: u32,
    minimum_stretch: f32,
    coefficient: f32,
}

struct MaterialProjection { h: array<f32, 81>, valid: u32 }
struct MaterialSvd { u: mat3x3<f32>, v: mat3x3<f32>, sigma: vec3<f32>, valid: u32 }
struct MaterialEnergy { energy: f32, valid: u32 }

fn material_finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn material_psd(input: array<f32, 81>, n: u32) -> MaterialProjection {
    var result: MaterialProjection;
    var a = input;
    var scale = 0.0;
    for (var i = 0u; i < 81u; i++) {
        if (!material_finite(a[i])) { return result; }
        scale = max(scale, abs(a[i]));
    }
    result.valid = 1u;
    if (scale == 0.0) { return result; }
    var v: array<f32, 81>;
    for (var i = 0u; i < n; i++) {
        v[9u*i+i] = 1.0;
        for (var k = 0u; k < n; k++) { a[9u*i+k] /= scale; }
    }
    for (var sweep = 0u; sweep < 32u; sweep++) {
        var largest = 0.0;
        for (var p = 0u; p < n; p++) {
            for (var q = p+1u; q < n; q++) {
                let off = a[9u*p+q];
                largest = max(largest, abs(off));
                if (abs(off) <= 1.0e-7) { continue; }
                let tau = (a[9u*q+q] - a[9u*p+p]) / (2.0*off);
                var t = 1.0;
                if (tau != 0.0) { t = sign(tau) / (abs(tau) + sqrt(1.0+tau*tau)); }
                let c = inverseSqrt(1.0+t*t);
                let s = t*c;
                a[9u*p+p] -= t*off;
                a[9u*q+q] += t*off;
                a[9u*p+q] = 0.0;
                a[9u*q+p] = 0.0;
                for (var k = 0u; k < n; k++) {
                    if (k != p && k != q) {
                        let ap = a[9u*k+p]; let aq = a[9u*k+q];
                        a[9u*k+p] = c*ap-s*aq; a[9u*p+k] = a[9u*k+p];
                        a[9u*k+q] = s*ap+c*aq; a[9u*q+k] = a[9u*k+q];
                    }
                    let vp = v[9u*k+p]; let vq = v[9u*k+q];
                    v[9u*k+p] = c*vp-s*vq; v[9u*k+q] = s*vp+c*vq;
                }
            }
        }
        if (largest <= 1.0e-7) { break; }
    }
    for (var i = 0u; i < n; i++) {
        for (var k = 0u; k < n; k++) {
            if (i != k && abs(a[9u*i+k]) > 2.0e-5) { result.valid = 0u; }
            for (var j = 0u; j < n; j++) { result.h[9u*i+k] += v[9u*i+j] * max(a[9u*j+j], 0.0) * v[9u*k+j] * scale; }
        }
    }
    return result;
}

// Positive part of the woven shear tangent g gᵀ + I6 H over [u; v]: `top` along q = [q0; q1],
// and |I6| on the rest of the swap half of sign `s`, whose axis is `e`.
struct WovenShear { top: f32, q0: vec3<f32>, q1: vec3<f32>, i6: f32, s: f32, e: vec3<f32> }

fn woven_unit(w: vec3<f32>) -> vec3<f32> {
    let l = length(w);
    return select(vec3<f32>(0.0), w/l, l > 0.0);
}

fn woven_shear(u: vec3<f32>, v: vec3<f32>) -> WovenShear {
    var r: WovenShear;
    r.i6 = dot(u,v);
    let i2 = dot(u,u)+dot(v,v);
    let sum = u+v; let diff = v-u;
    let a = 0.5*dot(sum,sum); let b = 0.5*dot(diff,diff);
    r.top = 0.5*(i2+sqrt(i2*i2+12.0*r.i6*r.i6));
    let c = sqrt(a*b);
    var y = vec2<f32>(c, r.top-a-r.i6);
    let second = vec2<f32>(r.top-b+r.i6, c);
    if (length(second) > length(y)) { y = second; }
    let plus = woven_unit(sum); let minus = woven_unit(diff);
    let q0 = plus*y.x+minus*y.y; let q1 = plus*y.x-minus*y.y;
    let norm = sqrt(dot(q0,q0)+dot(q1,q1));
    if (norm > 0.0) { r.q0 = q0/norm; r.q1 = q1/norm; }
    r.s = select(-1.0,1.0,r.i6 >= 0.0);
    r.e = select(minus,plus,r.i6 >= 0.0);
    return r;
}

fn material_woven(f: mat3x3<f32>, warp: f32, shear: f32, weft: f32, project: bool) -> MaterialResponse {
    var result: MaterialResponse;
    let u = f[0]; let v = f[1];
    let lengths = vec2<f32>(length(u), length(v));
    let i6 = dot(u,v);
    let k = vec2<f32>(warp, weft);
    let stretch = lengths-vec2<f32>(1.0);
    result.energy = 0.5*dot(k*stretch,stretch) + 0.5*shear*i6*i6;
    result.gradient[0] = u*(warp*(1.0-1.0/lengths[0])) + v*(shear*i6);
    result.gradient[1] = v*(weft*(1.0-1.0/lengths[1])) + u*(shear*i6);
    for (var c = 0u; c < 2u; c++) {
        let dir = f[c]/lengths[c];
        var t = 1.0-1.0/lengths[c];
        if (project) { t = max(t,0.0); }
        for (var i = 0u; i < 3u; i++) {
            for (var j = 0u; j < 3u; j++) {
                let identity = select(0.0,1.0,i==j);
                result.hessian[9u*(3u*c+i)+3u*c+j] = k[c]*(t*identity + (1.0-t)*dir[i]*dir[j]);
            }
        }
    }
    let st = woven_shear(u,v);
    var q = array<vec3<f32>,2>(st.q0, st.q1);
    var p = array<vec3<f32>,2>(st.e, st.e*st.s);
    var cols = array<vec3<f32>,2>(u, v);
    for (var a = 0u; a < 6u; a++) {
        for (var b = 0u; b < 6u; b++) {
            let ca = a/3u; let ia = a%3u; let cb = b/3u; let ib = b%3u;
            var h = 0.0;
            if (project) {
                var swap = 0.0;
                if (ia == ib) { swap = select(st.s,1.0,ca == cb); }
                h = st.top*q[ca][ia]*q[cb][ib] + abs(st.i6)*(0.5*swap-0.5*p[ca][ia]*p[cb][ib]);
            } else {
                h = cols[1u-ca][ia]*cols[1u-cb][ib] + select(0.0,i6,ia == ib && ca != cb);
            }
            result.hessian[9u*a+b] += shear*h;
        }
    }
    result.valid = 1u;
    return result;
}

fn material_svd(f: mat3x3<f32>, scale: f32, n: u32) -> MaterialSvd {
    var result: MaterialSvd;
    var b = mat3x3<f32>(f[0]/scale,f[1]/scale,f[2]/scale);
    var v = mat3x3<f32>(1.0,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0);
    for (var sweep = 0u; sweep < 32u; sweep++) {
        var changed = false;
        for (var p = 0u; p < n; p++) {
            for (var q = p+1u; q < n; q++) {
                let bp = b[p]; let bq = b[q];
                let app = dot(bp,bp); let aqq = dot(bq,bq); let apq = dot(bp,bq);
                if (abs(apq) <= 1.0e-7*sqrt(app*aqq)) { continue; }
                let tau = (aqq-app)/(2.0*apq);
                var t = 1.0;
                if (tau != 0.0) { t = sign(tau)/(abs(tau)+sqrt(1.0+tau*tau)); }
                let c = inverseSqrt(1.0+t*t); let s = t*c;
                b[p] = c*bp-s*bq; b[q] = s*bp+c*bq;
                let vp = v[p]; let vq = v[q];
                v[p] = c*vp-s*vq; v[q] = s*vp+c*vq;
                changed = true;
            }
        }
        if (!changed) { break; }
    }
    var u: mat3x3<f32>;
    var sigma: vec3<f32>;
    for (var i = 0u; i < n; i++) {
        let length_b = length(b[i]);
        if (!(length_b > 0.0)) { return result; }
        u[i] = b[i]/length_b;
        sigma[i] = length_b*scale;
    }
    if (n == 2u) { u[2] = normalize(cross(u[0],u[1])); }
    for (var i = 0u; i < n; i++) {
        for (var k = i+1u; k < n; k++) { if (abs(dot(u[i],u[k])) > 2.0e-5) { return result; } }
    }
    return MaterialSvd(u, v, sigma, 1u);
}

fn material_spectral(f: mat3x3<f32>, scale: f32, n: u32, model: u32, mu: f32, lambda: f32, project: bool) -> MaterialResponse {
    var result: MaterialResponse;
    let svd = material_svd(f, scale, n);
    if (svd.valid == 0u) { return result; }
    let u = svd.u;
    let v = svd.v;
    let sigma = svd.sigma;
    result.minimum_stretch = min(sigma[0], sigma[1]);
    if (n == 3u) { result.minimum_stretch = min(result.minimum_stretch, sigma[2]); }
    var jacobian = 1.0;
    var trace = 0.0;
    for (var i = 0u; i < n; i++) { jacobian *= sigma[i]; trace += sigma[i]-1.0; }
    result.energy = 0.5*lambda*(jacobian-1.0)*(jacobian-1.0);
    if (model == 0u) { result.energy = 0.5*lambda*trace*trace; }
    var g: vec3<f32>;
    var normal: array<f32,81>;
    for (var i = 0u; i < n; i++) {
        var p = 1.0;
        for (var k = 0u; k < n; k++) { if (k != i) { p *= sigma[k]; } }
        let a = sigma[i]-1.0;
        if (model == 0u) {
            result.energy += mu*a*a;
            g[i] = 2.0*mu*a+lambda*trace;
            normal[9u*i+i] = 2.0*mu;
        } else if (model == 1u) {
            result.energy += 0.25*mu*a*a*a*a;
            g[i] = mu*a*a*a+lambda*(jacobian-1.0)*p;
            normal[9u*i+i] = 3.0*mu*a*a;
        } else {
            result.energy += 0.5*mu*(sigma[i]*sigma[i]-1.0);
            g[i] = mu*sigma[i]+(lambda*(jacobian-1.0)-mu)*p;
            normal[9u*i+i] = mu;
        }
        for (var k = 0u; k < n; k++) {
            var pk = 1.0;
            for (var l = 0u; l < n; l++) { if (l != k) { pk *= sigma[l]; } }
            normal[9u*i+k] += select(lambda*p*pk,lambda,model==0u);
            if (i != k && model != 0u) {
                var r = 1.0;
                for (var l = 0u; l < n; l++) { if (l != i && l != k) { r *= sigma[l]; } }
                normal[9u*i+k] += (lambda*(jacobian-1.0)-select(0.0,mu,model==2u))*r;
            }
        }
    }
    if (model == 2u) { result.energy -= mu*(jacobian-1.0); }
    if (project) {
        let projected = material_psd(normal,n);
        if (projected.valid == 0u) { return result; }
        normal = projected.h;
    }
    result.gradient = mat3x3<f32>(u[0]*g[0],u[1]*g[1],u[2]*g[2])*transpose(v);
    for (var basis = 0u; basis < 3u*n; basis++) {
        var d: mat3x3<f32>;
        d[basis/3u][basis%3u] = 1.0;
        let q = transpose(u)*d*v;
        var z: mat3x3<f32>;
        for (var i = 0u; i < n; i++) {
            for (var k = 0u; k < n; k++) { z[i][i] += normal[9u*i+k]*q[k][k]; }
            for (var k = i+1u; k < n; k++) {
                var r = 1.0;
                for (var l = 0u; l < n; l++) { if (l != i && l != k) { r *= sigma[l]; } }
                var symmetric = 2.0*mu;
                if (model == 1u) {
                    let a = sigma[i]-1.0; let c = sigma[k]-1.0;
                    symmetric = mu*(a*a+a*c+c*c)-lambda*(jacobian-1.0)*r;
                } else if (model == 2u) { symmetric = mu-(lambda*(jacobian-1.0)-mu)*r; }
                var skew = (g[i]+g[k])/(sigma[i]+sigma[k]);
                if (project) { symmetric = max(symmetric,0.0); skew = max(skew,0.0); }
                let sum = 0.5*symmetric*(q[k][i]+q[i][k]);
                let diff = 0.5*skew*(q[k][i]-q[i][k]);
                z[k][i] = sum+diff; z[i][k] = sum-diff;
            }
            if (n == 2u) {
                var out_of_plane = g[i]/sigma[i];
                if (project) { out_of_plane = max(out_of_plane,0.0); }
                z[i][2] = out_of_plane*q[i][2];
            }
        }
        let hd = u*z*transpose(v);
        for (var i = 0u; i < 3u*n; i++) { result.hessian[9u*i+basis] = hd[i/3u][i%3u]; }
    }
    result.valid = 1u;
    return result;
}

fn material_scale(f: mat3x3<f32>, n: u32) -> f32 {
    var scale = 0.0;
    for (var c = 0u; c < n; c++) {
        for (var r = 0u; r < 3u; r++) {
            if (!material_finite(f[c][r])) { return 0.0; }
            scale = max(scale,abs(f[c][r]));
        }
    }
    if (scale == 0.0) { return 0.0; }
    let normalized = mat3x3<f32>(f[0]/scale,f[1]/scale,f[2]/scale);
    if ((n == 3u && determinant(normalized) <= 0.0) || (n == 2u && dot(cross(normalized[0],normalized[1]),cross(normalized[0],normalized[1])) == 0.0)) { return 0.0; }
    return scale;
}

// Elastic `model` with `mu` and `lambda`, or the woven model 3 with warp `mu`, shear `lambda`
// and `weft`.
fn material_evaluate(deformation: mat3x3<f32>, n: u32, model: u32, mu: f32, lambda: f32, weft: f32, project: bool) -> MaterialResponse {
    var result: MaterialResponse;
    if ((n != 2u && n != 3u) || model > 3u || (model == 3u && (n != 2u || lambda < 0.0 || !material_finite(weft) || weft < 0.0)) || !material_finite(mu) || mu < 0.0 || !material_finite(lambda)) { return result; }
    var f = deformation;
    if (n == 2u) { f[2] = vec3<f32>(0.0); }
    let scale = material_scale(f, n);
    if (scale == 0.0) { return result; }
    if (model == 3u) {
        result = material_woven(f,mu,lambda,weft,project);
        let a = f[0]/scale; let b = f[1]/scale;
        let aa = dot(a,a); let bb = dot(b,b); let ab = dot(a,b);
        let maximum = sqrt(0.5*(aa+bb+sqrt((aa-bb)*(aa-bb)+4.0*ab*ab)));
        result.minimum_stretch = length(cross(a,b))/maximum*scale;
    }
    else { result = material_spectral(f,scale,n,model,mu,lambda,project); }
    if (!material_finite(result.energy)) { result.valid = 0u; }
    for (var c = 0u; c < n; c++) { for (var r = 0u; r < 3u; r++) { if (!material_finite(result.gradient[c][r])) { result.valid = 0u; } } }
    for (var i = 0u; i < 81u; i++) { if (!material_finite(result.hessian[i])) { result.valid = 0u; } }
    if (!material_finite(result.minimum_stretch) || !(result.minimum_stretch > 0.0)) { result.valid = 0u; }
    return result;
}

fn material_energy(deformation: mat3x3<f32>, n: u32, model: u32, mu: f32, lambda: f32, weft: f32) -> MaterialEnergy {
    var result: MaterialEnergy;
    if ((n != 2u && n != 3u) || model > 3u || (model == 3u && (n != 2u || lambda < 0.0 || !material_finite(weft) || weft < 0.0)) || !material_finite(mu) || mu < 0.0 || !material_finite(lambda)) { return result; }
    var f = deformation;
    if (n == 2u) { f[2] = vec3<f32>(0.0); }
    let scale = material_scale(f,n);
    if (scale == 0.0) { return result; }
    if (model == 3u) {
        let lengths = vec2<f32>(length(f[0]),length(f[1]))-vec2<f32>(1.0);
        let shear = dot(f[0],f[1]);
        result.energy = 0.5*dot(vec2<f32>(mu,weft)*lengths,lengths)+0.5*lambda*shear*shear;
    } else if (model == 2u) {
        var j = determinant(f);
        if (n == 2u) { j = length(cross(f[0],f[1])); }
        let norm2 = dot(f[0],f[0])+dot(f[1],f[1])+dot(f[2],f[2]);
        result.energy = 0.5*mu*(norm2-f32(n))-mu*(j-1.0)+0.5*lambda*(j-1.0)*(j-1.0);
    } else {
        let svd = material_svd(f,scale,n);
        if (svd.valid == 0u) { return result; }
        var trace = 0.0; var j = 1.0;
        for (var i = 0u; i < n; i++) {
            let a = svd.sigma[i]-1.0;
            trace += a; j *= svd.sigma[i];
            if (model == 0u) { result.energy += mu*a*a; }
            else { result.energy += 0.25*mu*a*a*a*a; }
        }
        if (model == 0u) { result.energy += 0.5*lambda*trace*trace; }
        else { result.energy += 0.5*lambda*(j-1.0)*(j-1.0); }
    }
    result.valid = select(0u,1u,material_finite(result.energy));
    return result;
}
