// Steady-state tyre forces and compliance for a batch of wheels.
// Models: 0 brush, 1 Magic Formula 6.1; `models[i]` holds (kind, slot).

const PI: f32 = 3.14159265358979;
const EPS: f32 = 1.0e-6;

struct Slip {
    kappa: f32,
    alpha: f32,
    gamma: f32,
    fz: f32,
    vx: f32,
    friction: f32,
    pressure: f32,
    model: u32,
};

struct Eval {
    fx: f32,
    fy: f32,
    mz: f32,
    my: f32,
    kx: f32,
    ky: f32,
    relax_x: f32,
    relax_y: f32,
    grip: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
};

struct Brush {
    radius: f32,
    fz0: f32,
    half_length: f32,
    cpx: f32,
    cpy: f32,
    mu: f32,
    mu_load: f32,
    rolling_resistance: f32,
    low_speed: f32,
};

struct Mf {
    longvl: f32,
    vxlow: f32,
    unloaded_radius: f32,
    width: f32,
    inflpres: f32,
    nompres: f32,
    fnomin: f32,
    vertical_stiffness: f32,
    longitudinal_stiffness: f32,
    lateral_stiffness: f32,
    pcfx1: f32,
    pcfx2: f32,
    pcfx3: f32,
    pcfy1: f32,
    pcfy2: f32,
    pcfy3: f32,
    presmin: f32,
    presmax: f32,
    fzmin: f32,
    fzmax: f32,
    kpumin: f32,
    kpumax: f32,
    alpmin: f32,
    alpmax: f32,
    cammin: f32,
    cammax: f32,
    lfzo: f32,
    lcx: f32,
    lmux: f32,
    lex: f32,
    lkx: f32,
    lhx: f32,
    lvx: f32,
    lcy: f32,
    lmuy: f32,
    ley: f32,
    lky: f32,
    lhy: f32,
    lvy: f32,
    ltr: f32,
    lres: f32,
    lxal: f32,
    lyka: f32,
    lvyka: f32,
    ls: f32,
    lkyc: f32,
    lkzc: f32,
    lmy: f32,
    pcx1: f32,
    pdx1: f32,
    pdx2: f32,
    pdx3: f32,
    pex1: f32,
    pex2: f32,
    pex3: f32,
    pex4: f32,
    pkx1: f32,
    pkx2: f32,
    pkx3: f32,
    phx1: f32,
    phx2: f32,
    pvx1: f32,
    pvx2: f32,
    ppx1: f32,
    ppx2: f32,
    ppx3: f32,
    ppx4: f32,
    rbx1: f32,
    rbx2: f32,
    rbx3: f32,
    rcx1: f32,
    rex1: f32,
    rex2: f32,
    rhx1: f32,
    qsy1: f32,
    qsy2: f32,
    qsy3: f32,
    qsy4: f32,
    qsy5: f32,
    qsy6: f32,
    qsy7: f32,
    qsy8: f32,
    pcy1: f32,
    pdy1: f32,
    pdy2: f32,
    pdy3: f32,
    pey1: f32,
    pey2: f32,
    pey3: f32,
    pey4: f32,
    pey5: f32,
    pky1: f32,
    pky2: f32,
    pky3: f32,
    pky4: f32,
    pky5: f32,
    pky6: f32,
    pky7: f32,
    phy1: f32,
    phy2: f32,
    pvy1: f32,
    pvy2: f32,
    pvy3: f32,
    pvy4: f32,
    ppy1: f32,
    ppy2: f32,
    ppy3: f32,
    ppy4: f32,
    ppy5: f32,
    rby1: f32,
    rby2: f32,
    rby3: f32,
    rby4: f32,
    rcy1: f32,
    rey1: f32,
    rey2: f32,
    rhy1: f32,
    rhy2: f32,
    rvy1: f32,
    rvy2: f32,
    rvy3: f32,
    rvy4: f32,
    rvy5: f32,
    rvy6: f32,
    qbz1: f32,
    qbz2: f32,
    qbz3: f32,
    qbz4: f32,
    qbz5: f32,
    qbz9: f32,
    qbz10: f32,
    qcz1: f32,
    qdz1: f32,
    qdz2: f32,
    qdz3: f32,
    qdz4: f32,
    qdz6: f32,
    qdz7: f32,
    qdz8: f32,
    qdz9: f32,
    qdz10: f32,
    qdz11: f32,
    qez1: f32,
    qez2: f32,
    qez3: f32,
    qez4: f32,
    qez5: f32,
    qhz1: f32,
    qhz2: f32,
    qhz3: f32,
    qhz4: f32,
    ppz1: f32,
    ppz2: f32,
    ssz1: f32,
    ssz2: f32,
    ssz3: f32,
    ssz4: f32,
};

struct Uniforms {
    count: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<storage, read> slips: array<Slip>;
@group(0) @binding(1) var<storage, read> models: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> brushes: array<Brush>;
@group(0) @binding(3) var<storage, read> mfs: array<Mf>;
@group(0) @binding(4) var<storage, read_write> evals: array<Eval>;
@group(1) @binding(0) var<uniform> u: Uniforms;

fn sign0(x: f32) -> f32 {
    if (x > 0.0) { return 1.0; }
    if (x < 0.0) { return -1.0; }
    return 0.0;
}

fn sign1(x: f32) -> f32 {
    return select(1.0, -1.0, x < 0.0);
}

fn shape_arg(b: f32, c: f32, e: f32, x: f32) -> f32 {
    let bx = b * x;
    return c * atan(bx - e * (bx - atan(bx)));
}

fn shape_sin(b: f32, c: f32, e: f32, x: f32) -> f32 {
    return sin(shape_arg(b, c, e, x));
}

fn shape_cos(b: f32, c: f32, e: f32, x: f32) -> f32 {
    return cos(shape_arg(b, c, e, x));
}

fn pow_nonneg(x: f32, y: f32) -> f32 {
    if (x <= 0.0) { return select(0.0, 1.0, y == 0.0); }
    return pow(x, y);
}

fn zero_eval() -> Eval {
    return Eval(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
}

// Brush: elastic bristles, parabolic pressure, one friction coefficient.

fn brush_half_length(b: Brush, fz: f32) -> f32 {
    return b.half_length * sqrt(max(fz, 0.0) / b.fz0);
}

fn brush_mu(b: Brush, fz: f32, friction: f32) -> f32 {
    return max(b.mu * (1.0 + b.mu_load * (fz - b.fz0) / b.fz0), 0.0) * max(friction, 0.0);
}

fn brush_eval(b: Brush, s: Slip) -> Eval {
    var r = zero_eval();
    let fz = max(s.fz, 0.0);
    let mu = brush_mu(b, fz, s.friction);
    let a = brush_half_length(b, fz);
    let ramp = clamp((1.0 + s.kappa) * abs(s.vx) / b.low_speed, -1.0, 1.0);
    r.my = -b.rolling_resistance * fz * b.radius * sin(ramp * 0.5 * PI) * sign1(s.vx);
    let ac = max(a, 1.0e-4);
    r.kx = 2.0 * b.cpx * ac * ac;
    r.ky = 2.0 * b.cpy * ac * ac;
    r.relax_x = ac;
    r.relax_y = ac;
    r.grip = mu * fz;
    if (fz <= 0.0 || mu <= 0.0 || a <= 0.0) { return r; }
    let cap = mu * fz;
    let slip = vec2<f32>(s.kappa, -tan(s.alpha));
    let stiff = vec2<f32>(b.cpx, b.cpy) * slip;
    let k = length(stiff);
    if (k == 0.0) { return r; }
    let adhesion = stiff / k;
    let sliding = slip / length(slip);
    let rolling = 1.0 + s.kappa;
    var psi = 2.0;
    if (rolling > 0.0) {
        psi = 2.0 * a * a * k / (3.0 * cap * rolling);
    }
    var stuck = 0.0;
    var slide = cap;
    var stuck_moment = 0.0;
    var slide_moment = 0.0;
    if (psi < 1.0) {
        stuck = 3.0 * cap * psi * (1.0 - psi) * (1.0 - psi);
        slide = cap * psi * psi * (3.0 - 2.0 * psi);
        let xs = a * (2.0 * psi - 1.0);
        let ks = 3.0 * cap * psi / (2.0 * a * a);
        stuck_moment = ks * (a * a * a / 6.0 - a * xs * xs / 2.0 + xs * xs * xs / 3.0);
        slide_moment = cap * 3.0 / (4.0 * a)
            * (xs * xs / 2.0 - xs * xs * xs * xs / (4.0 * a * a) - a * a / 4.0);
    }
    r.fx = stuck * adhesion.x + slide * sliding.x;
    r.fy = stuck * adhesion.y + slide * sliding.y;
    r.mz = stuck_moment * adhesion.y + slide_moment * sliding.y;
    return r;
}

// Magic Formula 6.1: steady-state combined slip with camber, load and pressure.

struct Point {
    fz: f32,
    fz_unlimited: f32,
    kappa: f32,
    alpha_star: f32,
    gamma: f32,
    gamma_star: f32,
    vx: f32,
    p: f32,
    dfz: f32,
    dpi: f32,
    alpha_prime: f32,
    fz0p: f32,
    lmux: f32,
    lmuy: f32,
};

struct Lateral {
    fy0: f32,
    muy: f32,
    kya: f32,
    shy: f32,
    svy: f32,
    by: f32,
    cy: f32,
};

fn mf_point(c: Mf, s: Slip) -> Point {
    var q: Point;
    q.fz_unlimited = max(s.fz, 0.0);
    q.fz = min(q.fz_unlimited, c.fzmax);
    q.kappa = clamp(s.kappa, c.kpumin, c.kpumax);
    let alpha = clamp(s.alpha, c.alpmin, c.alpmax);
    q.gamma = clamp(s.gamma, c.cammin, c.cammax);
    q.p = clamp(select(c.inflpres, s.pressure, s.pressure > 0.0), c.presmin, c.presmax);
    q.fz0p = c.lfzo * c.fnomin;
    let vsy = tan(alpha) * abs(s.vx);
    let vc = sqrt(s.vx * s.vx + vsy * vsy);
    let friction = max(s.friction, 0.0);
    q.alpha_star = tan(alpha) * sign0(s.vx);
    q.gamma_star = sin(q.gamma);
    q.vx = s.vx;
    q.dfz = (q.fz - q.fz0p) / q.fz0p;
    q.dpi = (q.p - c.nompres) / c.nompres;
    q.alpha_prime = acos(clamp(s.vx / (vc + EPS * sign1(vc)), -1.0, 1.0));
    q.lmux = c.lmux * friction;
    q.lmuy = c.lmuy * friction;
    return q;
}

fn mf_mux(c: Mf, q: Point) -> f32 {
    if (q.fz == 0.0) { return 0.0; }
    return (c.pdx1 + c.pdx2 * q.dfz)
        * (1.0 + c.ppx3 * q.dpi + c.ppx4 * q.dpi * q.dpi)
        * (1.0 - c.pdx3 * q.gamma * q.gamma)
        * q.lmux;
}

// Pure longitudinal force and the longitudinal slip stiffness.
fn mf_fx0(c: Mf, q: Point) -> vec2<f32> {
    let dfz = q.dfz;
    let dpi = q.dpi;
    let cx = c.pcx1 * c.lcx;
    let dx = mf_mux(c, q) * q.fz;
    let kxk = q.fz * (c.pkx1 + c.pkx2 * dfz) * exp(c.pkx3 * dfz)
        * (1.0 + c.ppx1 * dpi + c.ppx2 * dpi * dpi) * c.lkx;
    let bx = kxk / (cx * dx + EPS * sign1(dx));
    let shx = (c.phx1 + c.phx2 * dfz) * c.lhx;
    let svx = q.fz * (c.pvx1 + c.pvx2 * dfz) * c.lvx * q.lmux;
    let kx = q.kappa + shx;
    let ex = min((c.pex1 + c.pex2 * dfz + c.pex3 * dfz * dfz) * (1.0 - c.pex4 * sign0(kx)) * c.lex, 1.0);
    let fx0 = dx * shape_sin(bx, cx, ex, kx) + svx;
    return vec2<f32>(select(fx0, -fx0, q.vx < 0.0), kxk);
}

fn mf_fy0(c: Mf, q: Point, gamma_star: f32) -> Lateral {
    let fz = q.fz;
    let dfz = q.dfz;
    let dpi = q.dpi;
    let fz0p = q.fz0p;
    let g2 = gamma_star * gamma_star;
    let kya = c.pky1 * fz0p * (1.0 + c.ppy1 * dpi) * (1.0 - c.pky3 * abs(gamma_star))
        * sin(c.pky4 * atan((fz / fz0p) / ((c.pky2 + c.pky5 * g2) * (1.0 + c.ppy2 * dpi))))
        * c.lky;
    let svyg = fz * (c.pvy3 + c.pvy4 * dfz) * gamma_star * c.lkyc * q.lmuy;
    let kyg0 = fz * (c.pky6 + c.pky7 * dfz) * (1.0 + c.ppy5 * dpi) * c.lkyc;
    let shy = (c.phy1 + c.phy2 * dfz) * c.lhy + (kyg0 * gamma_star - svyg) / (kya + EPS * sign1(kya));
    let svy = fz * (c.pvy1 + c.pvy2 * dfz) * c.lvy * q.lmuy + svyg;
    let alphay = q.alpha_star + shy;
    let cy = c.pcy1 * c.lcy;
    var muy = 0.0;
    if (fz != 0.0) {
        muy = (c.pdy1 + c.pdy2 * dfz) * (1.0 + c.ppy3 * dpi + c.ppy4 * dpi * dpi)
            * (1.0 - c.pdy3 * g2) * q.lmuy;
    }
    let dy = muy * fz;
    let ey = min((c.pey1 + c.pey2 * dfz)
        * (1.0 + c.pey5 * g2 - (c.pey3 + c.pey4 * gamma_star) * sign1(alphay)) * c.ley, 1.0);
    let by = kya / (cy * dy + EPS * sign1(dy));
    let fy0 = dy * shape_sin(by, cy, ey, alphay) + svy;
    return Lateral(select(fy0, -fy0, q.vx < 0.0), muy, kya, shy, svy, by, cy);
}

fn mf_gxa(c: Mf, q: Point) -> f32 {
    let exa = min(c.rex1 + c.rex2 * q.dfz, 1.0);
    let bxa = (c.rbx1 + c.rbx3 * q.gamma_star * q.gamma_star) * cos(atan(c.rbx2 * q.kappa)) * c.lxal;
    return shape_cos(bxa, c.rcx1, exa, q.alpha_star + c.rhx1) / shape_cos(bxa, c.rcx1, exa, c.rhx1);
}

// Combined-slip lateral weight and the kappa-induced lateral shift.
fn mf_gyk(c: Mf, q: Point, muy: f32) -> vec2<f32> {
    let dvyk = muy * q.fz * (c.rvy1 + c.rvy2 * q.dfz + c.rvy3 * q.gamma_star)
        * cos(atan(c.rvy4 * q.alpha_star));
    let svyk = dvyk * sin(c.rvy5 * atan(c.rvy6 * q.kappa)) * c.lvyka;
    let shyk = c.rhy1 + c.rhy2 * q.dfz;
    let eyk = min(c.rey1 + c.rey2 * q.dfz, 1.0);
    let byk = (c.rby1 + c.rby4 * q.gamma_star * q.gamma_star)
        * cos(atan(c.rby2 * (q.alpha_star - c.rby3))) * c.lyka;
    let g = shape_cos(byk, c.rcy1, eyk, q.kappa + shyk) / shape_cos(byk, c.rcy1, eyk, shyk);
    return vec2<f32>(g, svyk);
}

fn mf_my(c: Mf, q: Point, fx: f32) -> f32 {
    let fz0 = c.fnomin;
    var fz = q.fz_unlimited;
    if (q.fz_unlimited < c.fzmin) { fz = q.fz_unlimited * q.fz_unlimited / c.fzmin; }
    if (q.vx == 0.0) { return 0.0; }
    let v = q.vx / c.longvl;
    let v2 = v * v;
    var my = -c.unloaded_radius * fz0 * c.lmy
        * (c.qsy1 + c.qsy2 * fx / fz0 + c.qsy3 * abs(v) + c.qsy4 * v2 * v2
            + (c.qsy5 + c.qsy6 * fz / fz0) * q.gamma * q.gamma)
        * (pow_nonneg(fz / fz0, c.qsy7) * pow_nonneg(q.p / c.nompres, c.qsy8));
    my = select(my, -my, q.vx < 0.0);
    let ramp = clamp((1.0 + q.kappa) * abs(q.vx) / c.vxlow, -1.0, 1.0);
    return my * sin(ramp * 0.5 * PI);
}

fn mf_equivalent(a: f32, ratio: f32, kappa: f32) -> f32 {
    let t = tan(a);
    return atan(sqrt(t * t + ratio * ratio * kappa * kappa)) * sign0(a);
}

fn mf_eval(c: Mf, s: Slip) -> Eval {
    var r = zero_eval();
    let q = mf_point(c, s);
    let fx0 = mf_fx0(c, q);
    let kxk = fx0.y;
    let lat = mf_fy0(c, q, q.gamma_star);
    let fx = mf_gxa(c, q) * fx0.x;
    let gyk = mf_gyk(c, q, lat.muy);
    let fy = gyk.x * lat.fy0 + gyk.y;

    let dfz = q.dfz;
    let dpi = q.dpi;
    let r0 = c.unloaded_radius;
    let gs = q.gamma_star;
    let sht = c.qhz1 + c.qhz2 * dfz + (c.qhz3 + c.qhz4 * dfz) * gs;
    let kya_p = lat.kya + EPS * sign1(lat.kya);
    let alphar = q.alpha_star + lat.shy + lat.svy / kya_p;
    let alphat = q.alpha_star + sht;
    let dt = (c.qdz1 + c.qdz2 * dfz) * (1.0 - c.ppz1 * dpi)
        * (1.0 + c.qdz3 * q.gamma + c.qdz4 * q.gamma * q.gamma)
        * q.fz * (r0 / q.fz0p) * c.ltr;
    let bt = (c.qbz1 + c.qbz2 * dfz + c.qbz3 * dfz * dfz)
        * (1.0 + c.qbz4 * q.gamma + c.qbz5 * abs(q.gamma)) * c.lky / q.lmuy;
    let ct = c.qcz1;
    let et = min((c.qez1 + c.qez2 * dfz + c.qez3 * dfz * dfz)
        * (1.0 + (c.qez4 + c.qez5 * gs) * (2.0 / PI) * atan(bt * ct * alphat)), 1.0);
    let dr = q.fz * r0
        * ((c.qdz6 + c.qdz7 * dfz) * c.lres
            + ((c.qdz8 + c.qdz9 * dfz) * (1.0 + c.ppz2 * dpi) + (c.qdz10 + c.qdz11 * dfz) * abs(gs))
                * gs * c.lkzc)
        * q.lmuy * sign0(q.vx) * cos(q.alpha_star);
    let br = c.qbz9 * c.lky / q.lmuy + c.qbz10 * lat.by * lat.cy;
    let ratio = kxk / kya_p;
    let alphar_eq = mf_equivalent(alphar, ratio, q.kappa);
    let alphat_eq = mf_equivalent(alphat, ratio, q.kappa);
    let s_arm = r0 * (c.ssz1 + c.ssz2 * fy / c.fnomin + (c.ssz3 + c.ssz4 * dfz) * q.gamma) * c.ls;
    let mzr = dr * cos(atan(br * alphar_eq));
    let fy_prime = gyk.x * mf_fy0(c, q, 0.0).fy0;
    let trail = dt * shape_cos(bt, ct, et, alphat_eq) * cos(q.alpha_prime) * c.lfzo;

    r.fx = fx;
    r.fy = fy;
    r.mz = -trail * fy_prime + mzr + s_arm * fx;
    r.my = mf_my(c, q, fx);

    let cx = c.longitudinal_stiffness * (1.0 + c.pcfx1 * dfz + c.pcfx2 * dfz * dfz) * (1.0 + c.pcfx3 * dpi);
    let cy = c.lateral_stiffness * (1.0 + c.pcfy1 * dfz + c.pcfy2 * dfz * dfz) * (1.0 + c.pcfy3 * dpi);
    r.kx = abs(kxk);
    r.ky = abs(lat.kya);
    r.relax_x = abs(kxk / cx);
    r.relax_y = abs(lat.kya / cy);
    r.grip = max(mf_mux(c, q), lat.muy) * q.fz;
    return r;
}

@compute @workgroup_size(64)
fn tire_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.count) { return; }
    let s = slips[i];
    let model = models[s.model];
    if (model.x == 0u) {
        evals[i] = brush_eval(brushes[model.y], s);
    } else {
        evals[i] = mf_eval(mfs[model.y], s);
    }
}
