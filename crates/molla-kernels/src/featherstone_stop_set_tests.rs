use molla_compute::Engine;

const ROWS: usize = 3;

/// Rows of `velocity + gram·impulse` held in `[lo, hi]`; unused rows are free.
struct Problem {
    rows: u32,
    gram: [[f32; ROWS]; ROWS],
    velocity: [f32; ROWS],
    lo: [f32; ROWS],
    hi: [f32; ROWS],
}

fn at_least_zero(gram: [[f32; ROWS]; ROWS], velocity: [f32; ROWS], rows: u32) -> Problem {
    Problem {
        rows,
        gram,
        velocity,
        lo: [0.0; ROWS],
        hi: [f32::INFINITY; ROWS],
    }
}

fn pair(gram: [f32; 4], target: [f32; 2]) -> Problem {
    let gram = [
        [gram[0], gram[1], 0.0],
        [gram[2], gram[3], 0.0],
        [0.0, 0.0, 1.0],
    ];
    at_least_zero(gram, [-target[0], -target[1], 0.0], 2)
}

const COUPLED: [[f32; ROWS]; ROWS] = [
    [1.8699213, -0.3991927, 1.8590775],
    [-0.3991927, 0.40050238, -1.0151356],
    [1.8590775, -1.0151356, 3.1692512],
];
const APPROACH: [f32; ROWS] = [-2.9149885, -1.1141759, -1.4099406];

fn problems() -> Vec<Problem> {
    let mut problems = vec![
        at_least_zero(COUPLED, APPROACH, 3),
        pair([42.0, 12.0, 12.0, 5.25], [2.5, 2.0]),
        pair([42.0, 25.0, 25.0, 16.25], [2.0, 1.5]),
        pair([13.5, 5.0, 5.0, 3.0], [2.5, 1.5]),
        pair([2.0, 3.5, 3.5, 33.5], [2.0, 3.5]),
    ];
    // The coupled stops mirrored to upper bounds, and with the second row held at a rate.
    let mut upper = at_least_zero(COUPLED, APPROACH.map(|v| -v), 3);
    upper.lo = [f32::NEG_INFINITY; ROWS];
    upper.hi = [0.0; ROWS];
    problems.push(upper);
    let mut held = at_least_zero(COUPLED, APPROACH, 3);
    held.lo[1] = 2.0;
    held.hi[1] = 2.0;
    problems.push(held);
    problems
}

fn shader() -> String {
    format!(
        "const MAX_JOINTS_PER_ART: u32 = {ROWS}u;\nconst MAX_MIXED_STOP_ROWS: u32 = {ROWS}u;\nalias MixedStopBounds = array<f32, MAX_MIXED_STOP_ROWS>;\n{}\n{}",
        super::stop_set_source(),
        r#"
struct Problem { gram: array<vec4<f32>, 3>, velocity: vec4<f32>, lo: vec4<f32>, hi: vec4<f32>, rows: vec4<u32> }
@group(0) @binding(0) var<storage, read> problems: array<Problem>;
@group(0) @binding(1) var<storage, read_write> results: array<vec4<f32>>;
@compute @workgroup_size(1)
fn evaluate(@builtin(global_invocation_id) id: vec3<u32>) {
    let problem = problems[id.x];
    var gram: array<array<f32, 3>, 3>;
    var velocity: array<f32, 3>; var lo: array<f32, 3>; var hi: array<f32, 3>;
    var mixed_velocity: MixedStopBounds; var mixed_lo: MixedStopBounds; var mixed_hi: MixedStopBounds;
    for (var r = 0u; r < 3u; r++) {
        velocity[r] = problem.velocity[r]; lo[r] = problem.lo[r]; hi[r] = problem.hi[r];
        mixed_velocity[r] = velocity[r]; mixed_lo[r] = lo[r]; mixed_hi[r] = hi[r];
        for (var c = 0u; c < 3u; c++) { gram[r][c] = problem.gram[r][c]; }
    }
    var scalar: ScalarStopSet; var mixed: MixedStopSet;
    let outcome = scalar_stop_set_solve(problem.rows.x, 0.0, &gram, &velocity, &lo, &hi, &scalar);
    let mixed_outcome = mixed_stop_set_solve(problem.rows.x, 1e-6, &gram, &mixed_velocity, &mixed_lo, &mixed_hi, &mixed);
    for (var r = 0u; r < 3u; r++) {
        results[id.x*2u][r] = scalar.signs[r]*scalar.impulses[r];
        results[id.x*2u+1u][r] = mixed.signs[r]*mixed.impulses[r];
    }
    results[id.x*2u].w = f32(outcome);
    results[id.x*2u+1u].w = f32(mixed_outcome);
}
"#
    )
}

#[test]
fn stop_set_shader_validates() {
    use naga::valid::{Capabilities, ValidationFlags, Validator};
    let source = shader();
    let module = naga::front::wgsl::parse_str(&source)
        .map_err(|e| e.emit_to_string(&source))
        .unwrap();
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap();
}

#[test]
#[ignore = "requires GPU"]
fn stop_set_drops_the_stop_that_reaches_zero() {
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let problems = problems();
    let mut words: Vec<u32> = Vec::new();
    let mut row = |v: [f32; ROWS]| {
        words.extend(v.map(f32::to_bits));
        words.push(0);
    };
    for p in &problems {
        p.gram.into_iter().for_each(&mut row);
        row(p.velocity);
        row(p.lo);
        row(p.hi);
        row([f32::from_bits(p.rows), 0.0, 0.0]);
    }
    let buffer = |size: u64, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let input = buffer(
        words.len() as u64 * 4,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&words));
    let size = problems.len() as u64 * 32;
    let output = buffer(
        size,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let staging = buffer(
        size,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("stop set"),
        source: wgpu::ShaderSource::Wgsl(shader().into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("evaluate"),
        compilation_options: Default::default(),
        cache: None,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(problems.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
    queue.submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let results: Vec<[f32; 4]> =
        bytemuck::pod_collect_to_vec(&staging.slice(..).get_mapped_range().unwrap());
    let mut failures = Vec::new();
    for (i, result) in results.iter().enumerate() {
        let p = &problems[i / 2];
        let kind = ["scalar", "mixed"][i % 2];
        println!("{kind} problem {}: {result:?}", i / 2);
        let mut settled = result[3] == 0.0;
        for r in 0..p.rows as usize {
            let rate = f64::from(p.velocity[r])
                + (0..p.rows as usize)
                    .map(|c| f64::from(p.gram[r][c]) * f64::from(result[c]))
                    .sum::<f64>();
            let (lo, hi) = (f64::from(p.lo[r]), f64::from(p.hi[r]));
            settled &= rate >= lo - 1e-5 && rate <= hi + 1e-5;
            settled &= !(result[r] > 0.0 && (rate - lo).abs() > 1e-5);
            settled &= !(result[r] < 0.0 && (rate - hi).abs() > 1e-5);
        }
        if !settled {
            failures.push(format!("{kind} problem {}: {result:?}", i / 2));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
