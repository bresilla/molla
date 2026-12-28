#![cfg(feature = "gpu")]

fn validate(source: &str) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
}

#[test]
fn scene_trace_shaders_parse_and_validate() {
    validate(&format!(
        "{}\n{}\n{}",
        molla_geometry::MeshBvhRaycastKernel::TRIANGLE_SHADER,
        include_str!("../shaders/ray_shapes.wgsl"),
        include_str!("../shaders/scene_trace.wgsl")
    ));
    validate(&format!(
        "{}\n{}",
        molla_geometry::MeshBvhRaycastKernel::TRIANGLE_SHADER,
        include_str!("../shaders/scene_deformable.wgsl")
    ));
}

#[test]
fn camera_shaders_parse_and_validate() {
    validate(concat!(
        include_str!("../shaders/camera_shade.wgsl"),
        include_str!("../shaders/texture_sample.wgsl")
    ));
    validate(include_str!("../shaders/camera_shadow.wgsl"));
    validate(include_str!("../shaders/camera_motion.wgsl"));
    validate(include_str!("../shaders/camera_noise.wgsl"));
    validate(include_str!("../shaders/camera_rays.wgsl"));
}

#[test]
fn lidar_shader_parses_and_validates() {
    validate(concat!(
        include_str!("../shaders/lidar_scan.wgsl"),
        include_str!("../shaders/texture_sample.wgsl")
    ));
}

#[test]
fn scene_tree_shaders_parse_and_validate() {
    validate(include_str!("../shaders/scene_bounds.wgsl"));
    validate(include_str!("../shaders/scene_rebuild.wgsl"));
    validate(include_str!("../shaders/scene_split.wgsl"));
}
