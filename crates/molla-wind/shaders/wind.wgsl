// Wind field of molla-wind. Users declare `var<uniform> wind: WindField`.
struct WindGust { wind: vec4<f32>, way: vec4<f32>, lift: vec4<f32> }
struct WindWave { flat_turns: vec4<f32>, p: vec4<f32>, q: vec4<f32> }
struct WindField {
    mean: vec4<f32>,
    up: vec4<f32>,
    profile: vec4<f32>,
    counts: vec4<u32>,
    gusts: array<WindGust, 4>,
    waves: array<WindWave, 256>,
}

// Sine of at most a quarter turn to either side.
fn wind_quarter_sine(turns: f32) -> f32 {
    let x = turns * 6.2831853;
    let z = x * x;
    return x * (1.0 + z * (-1.6666667e-1 + z * (8.3333333e-3 + z * (-1.9841270e-4
        + z * (2.7557319e-6 + z * (-2.5052108e-8 + z * 1.6059044e-10))))));
}
// Sine and cosine of an angle in turns.
fn wind_sin_cos(turns: f32) -> vec2<f32> {
    let r = turns - floor(turns + 0.5);
    let s = wind_quarter_sine(0.25 - abs(abs(r) - 0.25));
    return vec2<f32>(select(s, -s, r < 0.0), wind_quarter_sine(0.25 - abs(r)));
}
// Logarithm of one plus x, exact for small x.
fn wind_log1p(x: f32) -> f32 {
    if x < 0.01 { return x * (1.0 - x * (0.5 - x * (0.33333333 - 0.25 * x))); }
    return log(1.0 + x);
}

// Air velocity at a position measured from the origin of the field.
fn wind_at(point: vec3<f32>) -> vec3<f32> {
    let up = wind.up.xyz;
    let height = max(dot(point, up) + wind.up.w, 0.0);
    // Mean wind over that at the reference height, and the integral of that from the ground.
    var profile = 1.0;
    var flow = height;
    if wind.profile.x > 0.0 {
        let here = wind_log1p(height * wind.profile.x);
        profile = here * wind.profile.y;
        flow = ((height + 1.0 / wind.profile.x) * here - height) * wind.profile.y;
    }
    var velocity = wind.mean.xyz * profile;
    for (var i = 0u; i < wind.counts.x; i++) {
        let flat_turns = wind.waves[i].flat_turns;
        let p = wind.waves[i].p;
        let q = wind.waves[i].q;
        let ground = dot(flat_turns.xyz, point) + flat_turns.w;
        let h = wind_sin_cos(ground + p.w * height);
        let g = wind_sin_cos(ground);
        let fade = exp(-min(q.w * height, 80.0));
        let w = vec2<f32>(dot(p.xyz, up), dot(q.xyz, up));
        velocity += p.xyz * h.y + q.xyz * h.x
            + flat_turns.xyz * (fade * (w.y * g.y - w.x * g.x) * 6.2831853 / q.w)
            - up * (fade * (w.x * g.y + w.y * g.x));
    }
    for (var i = 0u; i < wind.counts.y; i++) {
        let gust = wind.gusts[i];
        let passed = clamp(dot(gust.way.xyz, point) + gust.way.w, 0.0, 1.0);
        let turn = wind_sin_cos(0.5 * gust.wind.w * passed);
        let fade = tanh(min(flow * gust.lift.x, 20.0));
        velocity += gust.wind.xyz
            * ((0.5 - 0.5 * turn.y) * profile * (1.0 - fade * fade))
            + up * (1.5707963 * gust.wind.w * turn.x * gust.lift.z * gust.lift.y * fade);
    }
    return velocity;
}
