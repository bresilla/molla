// Scatter pass for `ControllerNeuralMlp`.
//
// One thread per network output: `controls[targets[i]] = outputs[i]`.

struct Uniforms {
    output_dim: u32,
    _pad0:      u32,
    _pad1:      u32,
    _pad2:      u32,
};

@group(0) @binding(0) var<storage, read>       outputs:  array<f32>;
@group(0) @binding(1) var<storage, read>       targets:  array<u32>;
@group(0) @binding(2) var<storage, read_write> controls: array<f32>;

@group(1) @binding(0) var<uniform> uniforms: Uniforms;

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= uniforms.output_dim) { return; }
    let slot = targets[i];
    controls[slot] = outputs[i];
}
