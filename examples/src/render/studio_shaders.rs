//! Every shader text parsed and validated by naga without a GPU, and its `Camera` held against
//! the uniform block [`View`].

use super::*;
use crate::render::exposure::EXPOSURE;
use crate::render::video_capture::DOWNSAMPLE;
use std::mem::offset_of;
use wgpu::naga;

/// File, text and bytes of the uniform buffer bound to the `Camera` of each shader.
const SHADERS: [(&str, &str, Option<usize>); 7] = [
    ("studio.wgsl", SHADER, Some(size_of::<View>())),
    (
        "studio_occlusion.wgsl",
        occlusion::SHADER,
        Some(size_of::<View>()),
    ),
    ("studio_plume.wgsl", plume::SHADER, Some(80)),
    ("studio_spray.wgsl", spray::SHADER, Some(80)),
    ("studio_vapor.wgsl", vapor::SHADER, Some(80)),
    ("downsample.wgsl", DOWNSAMPLE, None),
    ("exposure.wgsl", EXPOSURE, None),
];

/// Name, byte offset and size of a member.
type Field = (String, usize, usize);

fn validated(source: &str) -> Result<naga::Module, String> {
    use naga::valid::{Capabilities, ValidationFlags, Validator};
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    Validator::new(ValidationFlags::all(), Capabilities::default())
        .validate(&module)
        .map_err(|e| e.emit_to_string(source))?;
    Ok(module)
}

/// Members of the struct `Camera` in the shader, and its size.
fn camera(module: &naga::Module) -> Option<(Vec<Field>, usize)> {
    module.types.iter().find_map(|(_, ty)| match &ty.inner {
        naga::TypeInner::Struct { members, span } if ty.name.as_deref() == Some("Camera") => {
            let field = |m: &naga::StructMember| {
                let size = module.types[m.ty].inner.size(module.to_ctx());
                let name = m.name.clone().unwrap_or_default();
                (name, m.offset as usize, size as usize)
            };
            Some((members.iter().map(field).collect(), *span as usize))
        }
        _ => None,
    })
}

/// Fields of [`View`] that the shaders read, in order.
fn view() -> Vec<Field> {
    let view: View = bytemuck::Zeroable::zeroed();
    macro_rules! fields {
        ($($name:ident)*) => {
            vec![$((
                stringify!($name).to_string(),
                offset_of!(View, $name),
                size_of_val(&view.$name),
            )),*]
        };
    }
    fields!(eye right up forward projection light occluded shadow_depth distance sun viewport tiles fog)
}

#[test]
fn every_shader_is_valid() {
    for (file, source, _) in SHADERS {
        if let Err(error) = validated(source) {
            panic!("{file}: {error}");
        }
    }
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/src/render");
    let mut files: Vec<String> = std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.ends_with(".wgsl"))
        .collect();
    files.sort();
    let mut listed = SHADERS.map(|(file, ..)| file.to_string());
    listed.sort();
    assert_eq!(files, listed);
}

/// The shaders name the first fields of [`View`] at their offsets, `studio.wgsl` all of them, and
/// no `Camera` is larger than its buffer.
#[test]
fn uniform_block_matches_the_shaders() {
    let view = view();
    for (file, source, buffer) in SHADERS {
        let camera = camera(&validated(source).unwrap());
        assert_eq!(camera.is_some(), buffer.is_some(), "{file}");
        let Some(((fields, size), buffer)) = camera.zip(buffer) else {
            continue;
        };
        assert!(view.starts_with(&fields), "{file}: {fields:?}\n{view:?}");
        assert!(size <= buffer, "{file}: {size} of {buffer} bytes");
    }
    let (fields, size) = camera(&validated(SHADER).unwrap()).unwrap();
    assert_eq!((fields, size), (view, size_of::<View>()));
}

/// A missing variable, a binding used twice and the occlusion switch in another slot are found.
#[test]
fn shader_faults_are_found() {
    let edited = |from: &str, to: &str| {
        assert_eq!(SHADER.matches(from).count(), 1, "{from}");
        SHADER.replace(from, to)
    };
    let missing = edited("    let source = 0.048;\n", "");
    assert!(naga::front::wgsl::parse_str(&missing).is_err());
    let twice = edited("@binding(11) var occlusion", "@binding(10) var occlusion");
    assert!(naga::front::wgsl::parse_str(&twice).is_ok());
    assert!(validated(&twice).is_err());
    let moved = edited(
        "occluded: f32, shadow_depth: f32, distance: f32,",
        "kind: f32, shadow_depth: f32, distance: f32, occluded: f32,",
    );
    let (fields, _) = camera(&validated(&moved).unwrap()).unwrap();
    assert!(!view().starts_with(&fields));
}
