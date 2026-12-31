use super::*;
use molla_compute::Engine;
use std::collections::{BTreeMap, BTreeSet};

const HELPERS: [&str; 2] = ["position_sum", "coordinate_sum"];

#[derive(Clone, Copy, Debug)]
enum Protection {
    WholeSum,
    Intermediate,
    Residual,
}

fn buffer_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Uniform block and `rounding_barrier` for shaders built from the Featherstone rounding helpers.
pub(super) fn barrier_prelude(binding: u32) -> String {
    let barrier = include_str!("../shaders/featherstone.wgsl")
        .split("fn rounding_barrier")
        .nth(1)
        .unwrap()
        .split("fn coordinate_round")
        .next()
        .unwrap();
    format!(
        "struct Uniforms {{ joint_count: u32 }}\n@group(0) @binding({binding}) var<uniform> uniforms: Uniforms;\nfn rounding_barrier{barrier}"
    )
}

/// Zeroed uniform buffer for [`barrier_prelude`].
pub(super) fn joint_count_uniform(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rounding barrier joint count"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM,
        mapped_at_creation: false,
    })
}

/// Layout of a component kernel: read-only storage at binding 0, the [`barrier_prelude`] uniform at
/// binding 1 and read-write storage at `output`, bound whether or not the module reads each one.
pub(super) fn component_layout(
    device: &wgpu::Device,
    output: u32,
) -> (wgpu::BindGroupLayout, wgpu::PipelineLayout) {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            storage_entries(1, true)[0],
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            storage_entries(output + 1, false)[output as usize],
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    (layout, pipeline_layout)
}

pub(super) fn control_source(source: &str) -> String {
    let scratch = "var<workgroup> position_rounding_scratch: array<atomic<u32>,64>;";
    assert_eq!(source.matches(scratch).count(), 1);
    source.replace(scratch, "")
}

pub(super) fn candidate_source(source: &str) -> String {
    let mut source = control_source(source);
    for (old, new) in [
        (
            "let vb = position_round(child, sum - a);",
            "let vb = sum - a;",
        ),
        (
            "let va = position_round(child, sum - vb);",
            "let va = sum - vb;",
        ),
        (
            "let virtual_b = coordinate_round(coord, sum - a);",
            "let virtual_b = sum - a;",
        ),
        (
            "let virtual_a = coordinate_round(coord, sum - virtual_b);",
            "let virtual_a = sum - virtual_b;",
        ),
    ] {
        assert_eq!(
            source.matches(old).count(),
            1,
            "missing exact rounding anchor"
        );
        source = source.replace(old, new);
    }
    source
}

fn instructions(words: &[u32]) -> Vec<(usize, &[u32])> {
    assert_eq!(words[0], 0x07230203);
    let mut result = Vec::new();
    let mut cursor = 5;
    while cursor < words.len() {
        let count = (words[cursor] >> 16) as usize;
        assert!(count > 0 && count <= words.len() - cursor);
        result.push((cursor, &words[cursor..cursor + count]));
        cursor += count;
    }
    result
}

fn named_functions(words: &[u32], names: &[&str]) -> BTreeMap<u32, String> {
    let mut helpers = BTreeMap::new();
    for (_, instruction) in instructions(words) {
        if instruction[0] & 0xffff == 5 {
            let name: Vec<u8> = instruction[2..]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .take_while(|b| *b != 0)
                .collect();
            let name = std::str::from_utf8(&name).unwrap();
            if names.contains(&name) {
                assert!(helpers.insert(instruction[1], name.to_owned()).is_none());
            }
        }
    }
    helpers
}

fn literal(words: &[u32]) -> String {
    let bytes: Vec<u8> = words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .take_while(|b| *b != 0)
        .collect();
    String::from_utf8(bytes).unwrap()
}

/// Names, definitions and function bodies of a SPIR-V module.
struct Spirv<'a> {
    names: BTreeMap<u32, String>,
    members: BTreeMap<(u32, u32), String>,
    definitions: BTreeMap<u32, &'a [u32]>,
    functions: BTreeMap<u32, Vec<&'a [u32]>>,
}

impl<'a> Spirv<'a> {
    fn new(words: &'a [u32]) -> Self {
        let mut module = Self {
            names: BTreeMap::new(),
            members: BTreeMap::new(),
            definitions: BTreeMap::new(),
            functions: BTreeMap::new(),
        };
        let mut function = None;
        for (_, instruction) in instructions(words) {
            let op = instruction[0] & 0xffff;
            match op {
                5 => {
                    module
                        .names
                        .insert(instruction[1], literal(&instruction[2..]));
                }
                6 => {
                    module
                        .members
                        .insert((instruction[1], instruction[2]), literal(&instruction[3..]));
                }
                19..=39 => {
                    module.definitions.insert(instruction[1], instruction);
                }
                41..=44
                | 54
                | 55
                | 57
                | 59
                | 61
                | 65
                | 66
                | 124
                | 129
                | 131
                | 133
                | 169
                | 170
                | 198 => {
                    module.definitions.insert(instruction[2], instruction);
                }
                _ => {}
            }
            if op == 54 {
                function = Some(instruction[2]);
            }
            if let Some(id) = function {
                module.functions.entry(id).or_default().push(instruction);
            }
            if op == 56 {
                function = None;
            }
        }
        module
    }

    fn function(&self, name: &str) -> Option<u32> {
        self.functions
            .keys()
            .copied()
            .find(|id| self.names.get(id).is_some_and(|n| n == name))
    }

    fn body(&self, function: u32) -> &[&'a [u32]] {
        &self.functions[&function]
    }

    fn parameters(&self, function: u32) -> Vec<u32> {
        self.body(function)
            .iter()
            .filter(|i| i[0] & 0xffff == 55)
            .map(|i| i[2])
            .collect()
    }

    fn returns(&self, function: u32) -> Vec<u32> {
        self.body(function)
            .iter()
            .filter(|i| i[0] & 0xffff == 254)
            .map(|i| i[1])
            .collect()
    }

    fn definition(&self, id: u32, op: u32) -> Option<&'a [u32]> {
        self.definitions
            .get(&id)
            .copied()
            .filter(|i| i[0] & 0xffff == op)
    }

    fn constant(&self, id: u32) -> Option<u32> {
        self.definition(id, 43).map(|i| i[3])
    }

    fn is_uniform_joint_count(&self, pointer: u32) -> bool {
        let mut base = pointer;
        let mut indices = Vec::new();
        while let Some(chain) = self
            .definitions
            .get(&base)
            .filter(|i| matches!(i[0] & 0xffff, 65 | 66))
        {
            indices.splice(0..0, chain[4..].iter().copied());
            base = chain[3];
        }
        let Some(variable) = self.definition(base, 59) else {
            return false;
        };
        if variable[3] != 2 || self.names.get(&variable[2]).map(String::as_str) != Some("uniforms")
        {
            return false;
        }
        let Some(mut ty) = self.definition(variable[1], 32).map(|p| p[3]) else {
            return false;
        };
        let mut member = None;
        for index in indices {
            let (Some(index), Some(structure)) = (self.constant(index), self.definition(ty, 30))
            else {
                return false;
            };
            let Some(&next) = structure.get(2 + index as usize) else {
                return false;
            };
            member = Some((ty, index));
            ty = next;
        }
        member
            .and_then(|key| self.members.get(&key))
            .is_some_and(|name| name == "joint_count")
    }

    fn is_runtime_mask(&self, mask: u32) -> bool {
        let Some(select) = self.definition(mask, 169) else {
            return false;
        };
        if self.constant(select[4]) != Some(1) || self.constant(select[5]) != Some(0) {
            return false;
        }
        let Some(equal) = self.definition(select[3], 170) else {
            return false;
        };
        let (load, max) = if self.constant(equal[4]).is_some() {
            (equal[3], equal[4])
        } else {
            (equal[4], equal[3])
        };
        self.constant(max) == Some(u32::MAX)
            && self
                .definition(load, 61)
                .is_some_and(|load| self.is_uniform_joint_count(load[3]))
    }

    fn barrier(&self) -> std::result::Result<u32, &'static str> {
        let id = self
            .function("rounding_barrier")
            .ok_or("missing rounding barrier")?;
        let parameters = self.parameters(id);
        let returns = self.returns(id);
        let (&[value], &[result]) = (parameters.as_slice(), returns.as_slice()) else {
            return Err("rounding barrier lost its xor mask");
        };
        let xor = self
            .definition(result, 124)
            .and_then(|back| self.definition(back[3], 198))
            .ok_or("rounding barrier lost its xor mask")?;
        let bits = |id| self.definition(id, 124).is_some_and(|b| b[3] == value);
        let mask = match (bits(xor[3]), bits(xor[4])) {
            (true, _) => xor[4],
            (_, true) => xor[3],
            _ => return Err("rounding barrier lost its xor mask"),
        };
        if !self.is_runtime_mask(mask) {
            return Err("rounding barrier mask is not the runtime joint count");
        }
        Ok(id)
    }
}

/// Checks that `rounding_barrier` XORs the bits of its argument with the runtime
/// `uniforms.joint_count == u32::MAX` mask, and that both rounding helpers return it.
pub(super) fn check_rounding_barriers(words: &[u32]) -> std::result::Result<(), &'static str> {
    let module = Spirv::new(words);
    let barrier = module.barrier()?;
    for name in ["coordinate_round", "position_round"] {
        let id = module.function(name).ok_or("missing rounding helpers")?;
        let value = *module.parameters(id).last().unwrap();
        let returns = module.returns(id);
        let guarded = |result: &u32| {
            module
                .definition(*result, 57)
                .is_some_and(|call| call[3] == barrier && call[4..] == [value])
        };
        if returns.is_empty() || !returns.iter().all(guarded) {
            return Err("rounding helper bypasses the barrier");
        }
    }
    Ok(())
}

/// Checks that each compensated sum rounds its inputs, the sum, both virtual operands and its error.
pub(super) fn check_sum_barriers(words: &[u32]) -> std::result::Result<(), &'static str> {
    let module = Spirv::new(words);
    for (sum, round) in [
        ("coordinate_sum", "coordinate_round"),
        ("position_sum", "position_round"),
    ] {
        let sum = module.function(sum).ok_or("missing sum helpers")?;
        let round = module.function(round).ok_or("missing rounding helpers")?;
        let body = module.body(sum);
        let operations: Vec<_> = body
            .iter()
            .filter(|i| matches!(i[0] & 0xffff, 129 | 131))
            .collect();
        if operations.len() != 6 {
            return Err("unexpected sum arithmetic");
        }
        let rounded: BTreeSet<u32> = body
            .iter()
            .filter(|i| i[0] & 0xffff == 57 && i[3] == round)
            .map(|i| *i.last().unwrap())
            .collect();
        let parameters = module.parameters(sum);
        let inputs: Vec<u32> = body
            .iter()
            .filter(|i| {
                i[0] & 0xffff == 57 && i[3] == round && parameters.contains(i.last().unwrap())
            })
            .map(|i| i[2])
            .collect();
        if !operations[0][3..5]
            .iter()
            .all(|operand| inputs.contains(operand))
        {
            return Err("sum reads an unrounded input");
        }
        let index: BTreeMap<u32, usize> = operations
            .iter()
            .enumerate()
            .map(|(k, i)| (i[2], k))
            .collect();
        for (k, operation) in operations.iter().enumerate() {
            if matches!(k, 0 | 1 | 2 | 5) && !rounded.contains(&operation[2]) {
                return Err("sum operation skips the rounding barrier");
            }
            for operand in &operation[3..5] {
                if index
                    .get(operand)
                    .is_some_and(|&source| !(k == 5 && matches!(source, 3 | 4)))
                {
                    return Err("sum operation reads an unrounded result");
                }
            }
        }
    }
    Ok(())
}

fn decorate(words: &[u32]) -> (Vec<u32>, usize) {
    decorate_with(words, Protection::WholeSum)
}

fn decorate_with(words: &[u32], protection: Protection) -> (Vec<u32>, usize) {
    let code = instructions(words);
    let helpers = named_functions(words, &HELPERS);
    assert_eq!(helpers.len(), HELPERS.len(), "missing named sum helpers");
    let mut function = None;
    let mut results = BTreeSet::new();
    let mut per_helper = BTreeMap::<u32, Vec<&[u32]>>::new();
    for (_, instruction) in &code {
        let op = instruction[0] & 0xffff;
        if op == 54 {
            function = Some(instruction[2]);
        }
        if function.is_some_and(|id| helpers.contains_key(&id)) && matches!(op, 129 | 131) {
            assert_eq!(instruction.len(), 5);
            per_helper
                .entry(function.unwrap())
                .or_default()
                .push(instruction);
        }
        if op == 56 {
            function = None;
        }
    }
    assert_eq!(per_helper.len(), 2);
    for operations in per_helper.values() {
        let opcodes: Vec<_> = operations.iter().map(|i| i[0] & 0xffff).collect();
        assert_eq!(
            opcodes,
            [129, 131, 131, 131, 131, 129],
            "unexpected sum arithmetic"
        );
        let o = operations;
        assert_eq!(o[1][4], o[0][3]);
        assert_eq!(o[2][3], o[1][3]);
        assert_eq!(o[2][4], o[1][2]);
        assert_eq!(&o[3][3..], &[o[0][3], o[2][2]]);
        assert_eq!(&o[4][3..], &[o[0][4], o[1][2]]);
        assert_eq!(&o[5][3..], &[o[3][2], o[4][2]]);
        for (index, instruction) in operations.iter().enumerate() {
            let protect = match protection {
                Protection::WholeSum => true,
                Protection::Intermediate => matches!(index, 1 | 2),
                Protection::Residual => index != 0,
            };
            if protect {
                assert!(results.insert(instruction[2]));
            }
        }
    }
    let insert = code
        .iter()
        .find(|(_, i)| matches!(i[0] & 0xffff, 71 | 72 | 19))
        .unwrap()
        .0;
    let mut result = Vec::with_capacity(words.len() + 3 * results.len());
    result.extend_from_slice(&words[..insert]);
    for id in &results {
        result.extend_from_slice(&[(3 << 16) | 71, *id, 42]);
    }
    result.extend_from_slice(&words[insert..]);
    (result, results.len())
}

pub(super) fn compile(source: &str, entry: &str) -> Vec<u32> {
    compile_with_bounds(source, entry, naga::proc::BoundsCheckPolicy::Restrict)
}

fn compile_with_bounds(
    source: &str,
    entry: &str,
    buffer_policy: naga::proc::BoundsCheckPolicy,
) -> Vec<u32> {
    let module = naga::front::wgsl::parse_str(source).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
    let mut options = naga::back::spv::Options::default();
    options.bounds_check_policies.index = naga::proc::BoundsCheckPolicy::Restrict;
    options.bounds_check_policies.buffer = buffer_policy;
    options.flags |= naga::back::spv::WriterFlags::DEBUG;
    options.fake_missing_bindings = false;
    for (_, global) in module.global_variables.iter() {
        if let Some(binding) = global.binding {
            options.binding_map.insert(
                binding,
                naga::back::spv::BindingInfo {
                    descriptor_set: binding.group,
                    binding: binding.binding,
                    binding_array_size: None,
                },
            );
        }
    }
    naga::back::spv::write_vec(
        &module,
        &info,
        &options,
        Some(&naga::back::spv::PipelineOptions {
            shader_stage: naga::ShaderStage::Compute,
            entry_point: entry.into(),
        }),
    )
    .unwrap()
}

pub(super) fn shader(device: &wgpu::Device, source: &str, entry: &str) -> wgpu::ShaderModule {
    load_shader(device, source, entry, Some(Protection::WholeSum))
}

pub(super) fn control_shader(
    device: &wgpu::Device,
    source: &str,
    entry: &str,
) -> wgpu::ShaderModule {
    load_shader(device, source, entry, None)
}

pub(super) fn intermediate_shader(
    device: &wgpu::Device,
    source: &str,
    entry: &str,
) -> wgpu::ShaderModule {
    load_shader(device, source, entry, Some(Protection::Intermediate))
}

pub(super) fn residual_shader(
    device: &wgpu::Device,
    source: &str,
    entry: &str,
) -> wgpu::ShaderModule {
    load_shader(device, source, entry, Some(Protection::Residual))
}

/// Entry point list of a passthrough module; Vulkan reads the workgroup size from the binary.
pub(super) fn passthrough_entry(
    name: &str,
) -> std::borrow::Cow<'_, [wgpu::PassthroughShaderEntryPoint<'_>]> {
    vec![wgpu::PassthroughShaderEntryPoint {
        name: name.into(),
        workgroup_size: (1, 1, 1),
    }]
    .into()
}

/// Whether the validator and the artifact folder of [`load_shader`] are given; names what is
/// missing otherwise.
pub(super) fn passthrough_tools_given() -> bool {
    let missing: Vec<_> = [
        ("SPIRV_VAL", "the spirv-val program of SPIRV-Tools"),
        (
            "SOIL_NO_CONTRACTION_OUTPUT",
            "a folder for the shader binaries",
        ),
    ]
    .into_iter()
    .filter(|(name, _)| std::env::var_os(name).is_none())
    .map(|(name, what)| format!("{name} is not set to {what}"))
    .collect();
    if !missing.is_empty() {
        eprintln!("skipping: {}", missing.join(" and "));
    }
    missing.is_empty()
}

fn load_shader(
    device: &wgpu::Device,
    source: &str,
    entry: &str,
    protection: Option<Protection>,
) -> wgpu::ShaderModule {
    assert!(
        device
            .features()
            .contains(wgpu::Features::PASSTHROUGH_SHADERS)
    );
    let compiled = compile(source, entry);
    let (words, count) = if let Some(protection) = protection {
        decorate_with(&compiled, protection)
    } else {
        (compiled, 0)
    };
    check_rounding_barriers(&words).expect("retained rounding barriers");
    let directory = std::path::PathBuf::from(
        std::env::var_os("SOIL_NO_CONTRACTION_OUTPUT").expect("explicit artifact directory"),
    );
    std::fs::create_dir_all(&directory).unwrap();
    let binary = directory.join(format!("{entry}.spv"));
    std::fs::write(directory.join(format!("{entry}.wgsl")), source).unwrap();
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    std::fs::write(&binary, bytes).unwrap();
    let validator = std::env::var_os("SPIRV_VAL").expect("explicit SPIRV-Tools validator");
    let validation = std::process::Command::new(validator)
        .args(["--target-env", "vulkan1.1"])
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        validation.status.success(),
        "SPIR-V validation failed: {}",
        String::from_utf8_lossy(&validation.stderr)
    );
    eprintln!("validated {entry}: {count} selective NoContraction decorations");
    // Naga checks bounds; SPIRV-Tools validates the decoration-only binary change.
    unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some("test selective no-contraction"),
            entry_points: passthrough_entry(entry),
            spirv: Some(words.into()),
            ..Default::default()
        })
    }
}

fn component_source() -> String {
    let source = include_str!("../shaders/featherstone.wgsl");
    let coordinate = source
        .split("fn coordinate_round")
        .nth(1)
        .unwrap()
        .split("fn coordinate_advance")
        .next()
        .unwrap();
    let position = source
        .split("var<workgroup> position_rounding_scratch")
        .nth(1)
        .unwrap()
        .split("fn position_add")
        .next()
        .unwrap();
    format!(
        "{}\nfn coordinate_round{coordinate}\nvar<workgroup> position_rounding_scratch{position}\n{}",
        barrier_prelude(1),
        r#"
@group(0) @binding(0) var<storage,read> inputs:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read_write> outputs:array<vec4<f32>>;
@compute @workgroup_size(64)
fn evaluate(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=arrayLength(&inputs) { return; }
    let input=inputs[id.x];
    outputs[id.x]=vec4<f32>(position_sum(id.x,input.x,input.y),coordinate_sum(id.x,input.x,input.y));
}
"#
    )
}

#[test]
fn selective_decoration_preserves_binary_and_helper_scope() {
    let source = component_source();
    let candidate = candidate_source(&source);
    assert_eq!(candidate.matches("let vb = sum - a;").count(), 1);
    let original = compile(&candidate, "evaluate");
    let (decorated, count) = decorate(&original);
    assert_eq!(count, 12);
    let mut stripped = decorated[..5].to_vec();
    for (_, instruction) in instructions(&decorated) {
        if instruction[0] & 0xffff != 71 || instruction[2] != 42 {
            stripped.extend_from_slice(instruction);
        }
    }
    assert_eq!(stripped, original);
}

#[test]
fn intermediate_protection_preserves_every_other_binary_word() {
    let compiled = compile(&candidate_source(&component_source()), "evaluate");
    for (protection, expected) in [(Protection::Intermediate, 4), (Protection::Residual, 10)] {
        let (decorated, count) = decorate_with(&compiled, protection);
        assert_eq!(count, expected);
        assert_eq!(check_rounding_barriers(&decorated), Ok(()));
        let mut stripped = decorated[..5].to_vec();
        for (_, instruction) in instructions(&decorated) {
            if instruction[0] & 0xffff != 71 || instruction[2] != 42 {
                stripped.extend_from_slice(instruction);
            }
        }
        assert_eq!(stripped, compiled);
    }
}

#[test]
fn passthrough_control_keeps_sum_bodies_and_has_no_decorations() {
    let original = component_source();
    let control = control_source(&original);
    for name in HELPERS {
        let body = |text: &str| {
            let start = text.find(&format!("fn {name}(")).unwrap();
            let end = start + text[start..].find("\n}").unwrap() + 2;
            text[start..end].to_owned()
        };
        assert_eq!(body(&original), body(&control));
    }
    let words = compile(&control, "evaluate");
    assert_eq!(check_rounding_barriers(&words), Ok(()));
    assert!(
        !instructions(&words)
            .iter()
            .any(|(_, i)| i[0] & 0xffff == 71 && i[2] == 42)
    );
}

#[test]
fn rounding_barriers_hold_in_helpers_and_production_programs() {
    let words = compile(&control_source(&component_source()), "evaluate");
    assert_eq!(check_rounding_barriers(&words), Ok(()));
    assert_eq!(check_sum_barriers(&words), Ok(()));
    for paired in [false, true] {
        let source = program_source(32, 1, paired, JointShape::FULL);
        let words = compile(&control_source(&source), "featherstone_step");
        assert_eq!(check_rounding_barriers(&words), Ok(()), "paired={paired}");
        assert_eq!(check_sum_barriers(&words), Ok(()), "paired={paired}");
    }
}

#[test]
fn shared_position_rounding_swaps_only_the_position_helper() {
    let source = program_source(32, 1, false, JointShape::FULL);
    let shared = shared_position_source(&source);
    let restored = shared
        .replace(
            include_str!("../shaders/featherstone_shared_position.wgsl"),
            "",
        )
        .replace("fn storage_position_round(", "fn position_round(");
    assert_eq!(restored, format!("{source}\n"));
    let words = compile(&shared, "featherstone_step");
    assert_eq!(
        check_rounding_barriers(&words),
        Err("rounding helper bypasses the barrier")
    );
    assert_eq!(check_sum_barriers(&words), Ok(()));
}

#[test]
fn rounding_barrier_guard_rejects_each_removed_barrier() {
    let source = control_source(&component_source());
    let mutants = [
        (
            "let a = coordinate_round(coord, left);",
            "let a = left;",
            "sum reads an unrounded input",
        ),
        (
            "let b = coordinate_round(coord, right);",
            "let b = right;",
            "sum reads an unrounded input",
        ),
        (
            "let a = position_round(child, left);",
            "let a = left;",
            "sum reads an unrounded input",
        ),
        (
            "let b = position_round(child, right);",
            "let b = right;",
            "sum reads an unrounded input",
        ),
        (
            "coordinate_round(coord, a + b)",
            "a + b",
            "sum operation skips the rounding barrier",
        ),
        (
            "coordinate_round(coord, sum - a)",
            "sum - a",
            "sum operation skips the rounding barrier",
        ),
        (
            "coordinate_round(coord, sum - virtual_b)",
            "sum - virtual_b",
            "sum operation skips the rounding barrier",
        ),
        (
            "coordinate_round(coord, (a - virtual_a) + (b - virtual_b))",
            "(a - virtual_a) + (b - virtual_b)",
            "sum operation skips the rounding barrier",
        ),
        (
            "position_round(child, a + b)",
            "a + b",
            "sum operation skips the rounding barrier",
        ),
        (
            "position_round(child, sum - a)",
            "sum - a",
            "sum operation skips the rounding barrier",
        ),
        (
            "position_round(child, sum - vb)",
            "sum - vb",
            "sum operation skips the rounding barrier",
        ),
        (
            "position_round(child, (a - va) + (b - vb))",
            "(a - va) + (b - vb)",
            "sum operation skips the rounding barrier",
        ),
        (
            "return bitcast<f32>(bitcast<u32>(value) ^ select(0u, 1u, uniforms.joint_count == 0xffffffffu));",
            "return value;",
            "rounding barrier lost its xor mask",
        ),
        (
            "bitcast<u32>(value) ^ select(0u, 1u, uniforms.joint_count == 0xffffffffu)",
            "bitcast<u32>(value)",
            "rounding barrier lost its xor mask",
        ),
        (
            "uniforms.joint_count == 0xffffffffu",
            "false",
            "rounding barrier mask is not the runtime joint count",
        ),
        (
            "uniforms.joint_count == 0xffffffffu",
            "uniforms.joint_count == 0xfffffffeu",
            "rounding barrier mask is not the runtime joint count",
        ),
        (
            "fn coordinate_round(coord: u32, value: f32) -> f32 {\n    return rounding_barrier(value);",
            "fn coordinate_round(coord: u32, value: f32) -> f32 {\n    return value;",
            "rounding helper bypasses the barrier",
        ),
        (
            "    return rounding_barrier(value);\n}\nfn position_sum",
            "    return value;\n}\nfn position_sum",
            "rounding helper bypasses the barrier",
        ),
    ];
    let raw_reads = [
        (
            "let virtual_b = coordinate_round(coord, sum - a);\n    let virtual_a = coordinate_round(coord, sum - virtual_b);",
            "let d = sum - a;\n    let virtual_b = coordinate_round(coord, d);\n    let virtual_a = coordinate_round(coord, sum - d);",
            "sum operation reads an unrounded result",
        ),
        (
            "let vb = position_round(child, sum - a);\n    let va = position_round(child, sum - vb);",
            "let d = sum - a;\n    let vb = position_round(child, d);\n    let va = position_round(child, sum - d);",
            "sum operation reads an unrounded result",
        ),
        (
            "uniforms.joint_count == 0xffffffffu",
            "position_rounding_lane == 0xffffffffu",
            "rounding barrier mask is not the runtime joint count",
        ),
        (
            "bitcast<u32>(value) ^",
            "bitcast<u32>(-value) ^",
            "rounding barrier lost its xor mask",
        ),
        (
            "select(0u, 1u, uniforms",
            "select(1u, 0u, uniforms",
            "rounding barrier mask is not the runtime joint count",
        ),
        (
            "fn coordinate_round(coord: u32, value: f32) -> f32 {\n    return rounding_barrier(value);",
            "fn coordinate_round(coord: u32, value: f32) -> f32 {\n    return rounding_barrier(-value);",
            "rounding helper bypasses the barrier",
        ),
    ];
    let check = |source: &str| {
        let words = compile(source, "evaluate");
        check_rounding_barriers(&words).and_then(|()| check_sum_barriers(&words))
    };
    for (from, to, error) in mutants.into_iter().chain(raw_reads) {
        assert_eq!(source.matches(from).count(), 1, "{from}");
        assert_eq!(
            check(&source.replace(from, to)),
            Err(error),
            "{from} -> {to}"
        );
    }
    let other_member = source
        .replace(
            "struct Uniforms { joint_count: u32 }",
            "struct Uniforms { joint_count: u32, dt: u32 }",
        )
        .replace("uniforms.joint_count ==", "uniforms.dt ==");
    assert_eq!(
        check(&other_member),
        Err("rounding barrier mask is not the runtime joint count")
    );
}

#[test]
#[ignore = "requires GPU"]
fn rounding_barrier_keeps_products_out_of_compensated_sums() {
    let engine = Engine::new_gpu().unwrap();
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let cases: Vec<[f32; 2]> = (0..4105u32)
        .map(|i| {
            let x = f32::from_bits(0x3f800001 + 7919 * i);
            let product = x * x;
            let b = match i % 3 {
                0 => -product,
                1 => product * 2.0f32.powi(-30),
                _ => -product * (1.0 + 2.0f32.powi(-22)),
            };
            [x, b]
        })
        .collect();
    let inexact = cases
        .iter()
        .filter(|[x, _]| f64::from(*x) * f64::from(*x) != f64::from(x * x))
        .count();
    assert!(inexact > cases.len() / 2);
    let source = control_source(&component_source());
    let anchor = "let input=inputs[id.x];";
    assert_eq!(source.matches(anchor).count(), 1);
    let source = source.replace(
        anchor,
        "let x=inputs[id.x].x;\n    let input=vec2<f32>(x*x,inputs[id.x].y);",
    );
    let buffer = |size, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let input = buffer(
        cases.len() as u64 * 8,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    let output = buffer(
        cases.len() as u64 * 16,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let joint_count = joint_count_uniform(device);
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&cases));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let (layout, pipeline_layout) = component_layout(device, 2);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("evaluate"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            buffer_entry(0, &input),
            buffer_entry(1, &joint_count),
            buffer_entry(2, &output),
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups((cases.len() as u32).div_ceil(64), 1, 1);
    }
    queue.submit([encoder.finish()]);
    let result = rounding_tests::words(device, queue, &output);
    let mut residues = 0;
    for (i, ([x, b], pair)) in cases.iter().zip(result.chunks_exact(4)).enumerate() {
        let (a, b) = (f64::from(x * x), f64::from(*b));
        let sum = a + b;
        let vb = sum - a;
        let tail = (a - (sum - vb)) + (b - vb);
        let high = sum as f32;
        let low = ((sum - f64::from(high)) + tail) as f32;
        residues += usize::from(low != 0.0);
        assert_eq!(
            pair,
            &[high.to_bits(), low.to_bits(), high.to_bits(), low.to_bits()],
            "case={i} x={x:e} b={b:e}"
        );
    }
    assert!(residues > cases.len() / 4);
    eprintln!(
        "rounded products: {} cases, {inexact} inexact products, {residues} nonzero residues, all exact",
        cases.len()
    );
}

#[test]
#[ignore = "requires Vulkan passthrough and SPIRV-Tools"]
fn selective_sum_matches_storage_and_f64_oracle() {
    component_comparison(false, Some(Protection::WholeSum));
}

#[test]
#[ignore = "requires Vulkan passthrough and SPIRV-Tools"]
fn selective_sum_preserves_composed_caller_products() {
    component_comparison(true, Some(Protection::WholeSum));
}

#[test]
#[ignore = "requires Vulkan passthrough and SPIRV-Tools"]
fn passthrough_control_sum_matches_storage_and_f64_oracle() {
    component_comparison(false, None);
}

#[test]
#[ignore = "requires Vulkan passthrough and SPIRV-Tools"]
fn intermediate_protection_alone_loses_the_low_part() {
    // Marking only the two middle operations NoContraction does not replace the barrier: the driver
    // still drops the low part of 1e-20 + 1e20.
    if let Some(inexact) = component_comparison(false, Some(Protection::Intermediate)) {
        assert!(
            inexact.contains(&[1e-20, 1e20]),
            "inexact sums: {inexact:?}"
        );
    }
}

#[test]
#[ignore = "requires Vulkan passthrough and SPIRV-Tools"]
fn intermediate_sum_preserves_composed_caller_products() {
    component_comparison(true, Some(Protection::Intermediate));
}

#[test]
#[ignore = "requires Vulkan passthrough and SPIRV-Tools"]
fn residual_sum_matches_storage_and_f64_oracle() {
    component_comparison(false, Some(Protection::Residual));
}

#[test]
#[ignore = "requires Vulkan passthrough and SPIRV-Tools"]
fn residual_sum_preserves_composed_caller_products() {
    component_comparison(true, Some(Protection::Residual));
}

/// Compares the candidate with the barrier sums. Under [`Protection::Intermediate`] the inputs whose
/// candidate sum is inexact are returned, otherwise any difference fails; `None` without the tools.
fn component_comparison(product: bool, protection: Option<Protection>) -> Option<Vec<[f32; 2]>> {
    if !passthrough_tools_given() {
        return None;
    }
    let collect = !product && matches!(protection, Some(Protection::Intermediate));
    let mut inexact = Vec::new();
    let engine = Engine::new_gpu_with_features(wgpu::Features::PASSTHROUGH_SHADERS).unwrap();
    assert_eq!(engine.adapter_info().unwrap().backend, "Vulkan");
    let device = engine.device().unwrap();
    let queue = engine.queue().unwrap();
    let mut cases = vec![
        [1.0f32, 2.0f32.powi(-25)],
        [1e8, 1.0],
        [65536.0, -0.000004],
        [0.8, -0.09553365],
        [-1.0, 2.0f32.powi(-26)],
        [1e-20, 1e20],
        [-1e20, -1e-20],
        [1.0, -1.0],
    ];
    let mut seed = 0x71468ac3u32;
    for _ in 0..4097 {
        cases.push(std::array::from_fn(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            f32::from_bits((seed & 0x807fffff) | ((67 + ((seed >> 10) % 120)) << 23))
        }));
    }
    if product {
        cases = (0..4105)
            .map(|i| {
                let a = f32::from_bits(0x3f800001 + 7919 * i);
                [a, -(a * a)]
            })
            .collect();
    }
    let buffer = |size| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let input = buffer(cases.len() as u64 * 8);
    let joint_count = joint_count_uniform(device);
    let output = buffer(cases.len() as u64 * 16);
    queue.write_buffer(&input, 0, bytemuck::cast_slice(&cases));
    let (layout, pipeline_layout) = component_layout(device, 2);
    let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            buffer_entry(0, &input),
            buffer_entry(1, &joint_count),
            buffer_entry(2, &output),
        ],
    });
    let reference = component_source();
    let reference = if product {
        assert_eq!(reference.matches("let input=inputs[id.x];").count(), 1);
        reference.replace(
            "let input=inputs[id.x];",
            "let input=vec2<f32>(inputs[id.x].x*inputs[id.x].x,inputs[id.x].y);",
        )
    } else {
        reference
    };
    let candidate = if protection.is_none() {
        control_source(&reference)
    } else {
        candidate_source(&reference)
    };
    let mut results = Vec::new();
    for candidate_run in [false, true] {
        let module = if candidate_run {
            load_shader(device, &candidate, "evaluate", protection)
        } else {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(reference.clone().into()),
            })
        };
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("evaluate"),
            compilation_options: Default::default(),
            cache: None,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups((cases.len() as u32).div_ceil(64), 1, 1);
        }
        queue.submit([encoder.finish()]);
        let result = rounding_tests::words(device, queue, &output);
        for (i, ([a, b], pair)) in cases.iter().zip(result.chunks_exact(4)).enumerate() {
            let (a, b) = (f64::from(*a), f64::from(*b));
            let sum = a + b;
            let vb = sum - a;
            let tail = (a - (sum - vb)) + (b - vb);
            let high = sum as f32;
            let low = ((sum - f64::from(high)) + tail) as f32;
            let exact = [high.to_bits(), low.to_bits(), high.to_bits(), low.to_bits()];
            if collect && candidate_run {
                if pair != exact {
                    inexact.push(cases[i]);
                }
            } else if !product {
                assert_eq!(pair, exact, "candidate={candidate_run} case={i}");
            }
        }
        results.push(result);
    }
    if collect {
        eprintln!(
            "intermediate protection: {} of {} sums inexact",
            inexact.len(),
            cases.len()
        );
        return Some(inexact);
    }
    let differences: Vec<_> = results[0]
        .iter()
        .zip(&results[1])
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .collect();
    for (index, (a, b)) in differences.iter().take(8) {
        eprintln!(
            "selective sum product={product} word={index} reference={a:#010x} candidate={b:#010x}"
        );
    }
    assert_eq!(
        differences.len(),
        0,
        "product={product}: reference/candidate words"
    );
    eprintln!(
        "selective sum product={product} protection={protection:?}: {} cases, both helpers exact",
        cases.len()
    );
    Some(inexact)
}
