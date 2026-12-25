// Steady-state tyre forces and compliance for a batch of wheels.
// Models: 0 brush, 1 Magic Formula 6.1; `models[i]` holds (kind, slot).
// Prefixed with tire_models.wgsl.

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
