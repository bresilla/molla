//! What the shader makes of the variation codes of many grains.

use super::*;
use crate::variation::{Variation, drawn};

/// Writes the shares over the velocities.
const LOOK: &str = "
@compute @workgroup_size(WG)
fn look(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let p = thread_index(gid, nwg);
    if p >= arrayLength(&pv) { return; }
    let word = ps[2u * p + 1u].w;
    pv[p] = vec4<f32>(natural(material_of(word), word), 0.0);
}
";

/// Shares of their material that the shader gives grains spawned at [`drawn::places`].
fn shares_on_card(v: Variation) -> Vec<[f32; 3]> {
    let engine = crate::engine().expect("needs a GPU adapter");
    let places = drawn::places(&v);
    let mut cfg = GranularConfig::new([-11.0; 3], [11.0; 3]);
    cfg.cell_size = 0.1;
    cfg.max_particles = places.len() as u32;
    let mut world = GranularWorld::new(&engine, cfg, GranularMaterial::dry_sand()).unwrap();
    let material = world.add_material(drawn::material(v)).unwrap();
    let grains: Vec<Particle> = places
        .iter()
        .map(|p| Particle {
            position: p.map(|x| x as f32),
            velocity: [0.0; 3],
            material,
            tag: 0,
            id: 0,
            variation: 0,
        })
        .collect();
    assert_eq!(world.spawn_particles(&grains).unwrap(), world.count);
    let source = format!(
        "{}{}{LOOK}",
        shader_prelude(world.native_atomics),
        include_str!("../../shaders/granular.wgsl")
    );
    let module = world
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("variation test"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let layout = world
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("variation test"),
            bind_group_layouts: &[Some(&world.layout_params), Some(&world.layout_particles)],
            immediate_size: 0,
        });
    let pipeline = world
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("variation test"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("look"),
            compilation_options: Default::default(),
            cache: None,
        });
    let mut encoder = world.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &world.bg_params, &[0]);
        pass.set_bind_group(1, &world.bg_particles[world.grains.turn()], &[]);
        pass.dispatch_workgroups(world.count.div_ceil(WG), 1, 1);
    }
    world.queue.submit(Some(encoder.finish()));
    let raw = world.read_buffer(&world.grains.v, 16 * u64::from(world.count));
    let shares: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&raw.unwrap());
    shares.into_iter().map(|[a, b, c, _]| [a, b, c]).collect()
}

/// Mean, scatter and scale of fluctuation of 64 000 grains are those set, on the card as well.
#[test]
#[ignore = "needs a GPU"]
fn drawn_grains_follow_the_variation_set_on_the_card() {
    let v = Variation::natural(1);
    assert_eq!(drawn::wrong(&v, &shares_on_card(v)), [""; 0]);
}
