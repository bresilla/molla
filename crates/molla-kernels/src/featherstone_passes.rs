//! Splits the generated `featherstone_step` module into one entry point per pass.
//!
//! Every `    // ── ` marker inside the entry starts a pass. State that one pass
//! leaves for a later one moves through a per-articulation storage struct.
//! Module privates named `transient_*` hold per-call scratch and are never carried.

use std::collections::{BTreeMap, BTreeSet};

pub(super) const SCRATCH_GROUP: u32 = 3;
pub(super) const SCRATCH_BINDING: u32 = 9;
const ENTRY: &str = "fn featherstone_step(";
const MARKER: &str = "\n    // ── ";
const ABORT: &str = "pass_scratch[art].alive = 0u; return;";
const VALUES: [(&str, &str); 8] = [
    ("spatial_origin", "vec3<f32>"),
    ("position_only", "bool"),
    ("refresh_only", "bool"),
    ("has_stops", "bool"),
    ("mixed_stops", "bool"),
    ("has_compliance", "bool"),
    ("local_scalar_bounds", "bool"),
    ("run_dynamics", "bool"),
];
const DERIVED: [&str; 4] = ["art", "j_begin", "j_end", "n"];
const TRANSIENT: &str = "transient_";

/// Pass entry points of one module and the bytes of scratch each articulation needs.
pub(super) struct PassModule {
    pub(super) source: String,
    pub(super) entries: Vec<String>,
    pub(super) scratch_stride: u64,
}

struct Declarations<'a> {
    functions: BTreeMap<&'a str, &'a str>,
    variables: Vec<(&'a str, &'a str)>,
    structs: BTreeMap<&'a str, &'a str>,
    aliases: BTreeMap<&'a str, &'a str>,
    constants: BTreeMap<&'a str, &'a str>,
}

fn block_end(text: &str, open: usize) -> usize {
    let mut depth = 0usize;
    for (i, c) in text[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return open + i;
                }
            }
            _ => {}
        }
    }
    panic!("unbalanced WGSL block");
}

fn identifiers(text: &str) -> BTreeSet<&str> {
    let mut names = BTreeSet::new();
    for line in text.lines() {
        let code = line.split("//").next().unwrap_or("");
        let mut start = None;
        for (i, c) in code.char_indices().chain([(code.len(), ' ')]) {
            let word = c.is_ascii_alphanumeric() || c == '_';
            match (start, word) {
                (None, true) => start = Some(i),
                (Some(s), false) => {
                    if !code[s..i].starts_with(|c: char| c.is_ascii_digit()) {
                        names.insert(&code[s..i]);
                    }
                    start = None;
                }
                _ => {}
            }
        }
    }
    names
}

fn whole_word(text: &str, at: usize, len: usize) -> bool {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    !text[..at].ends_with(|c: char| word(c) || c == '.') && !text[at + len..].starts_with(word)
}

fn bracket_end(text: &str) -> usize {
    let mut depth = 0usize;
    for (i, c) in text.char_indices() {
        match c {
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return i;
                }
            }
            _ => {}
        }
    }
    panic!("unbalanced WGSL index");
}

/// Whether `text` only reads `name`: never assigns it, an element or member of it, or takes its address.
fn read_only(text: &str, name: &str) -> bool {
    const WRITES: [&str; 12] = [
        "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", "++", "--",
    ];
    text.lines().all(|line| {
        let code = line.split("//").next().unwrap_or("");
        code.match_indices(name)
            .filter(|(at, _)| whole_word(code, *at, name.len()))
            .all(|(at, _)| {
                let before = code[..at].trim_end();
                if before.ends_with('&') && !before.ends_with("&&") {
                    return false;
                }
                let mut rest = &code[at + name.len()..];
                loop {
                    let next = rest.trim_start();
                    if next.starts_with('[') {
                        rest = &next[bracket_end(next) + 1..];
                    } else if let Some(member) = next.strip_prefix('.') {
                        rest = &member[name_after(member).len()..];
                    } else {
                        rest = next;
                        break;
                    }
                }
                let assigns = rest.starts_with('=') && !rest.starts_with("==");
                !assigns && !WRITES.iter().any(|op| rest.starts_with(op))
            })
    })
}

fn replace_word(text: &str, name: &str, with: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for (at, _) in text.match_indices(name) {
        if at >= last && whole_word(text, at, name.len()) {
            out += &text[last..at];
            out += with;
            last = at + name.len();
        }
    }
    out + &text[last..]
}

fn name_after(text: &str) -> &str {
    let end = text
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(text.len());
    &text[..end]
}

fn declarations(module: &str) -> Declarations<'_> {
    let mut found = Declarations {
        functions: BTreeMap::new(),
        variables: Vec::new(),
        structs: BTreeMap::new(),
        aliases: BTreeMap::new(),
        constants: BTreeMap::new(),
    };
    let mut offset = 0;
    for line in module.split_inclusive('\n') {
        let at = offset;
        offset += line.len();
        let line = line.trim_end();
        if let Some(rest) = line.strip_prefix("fn ") {
            let open = at + module[at..].find('{').expect("function body");
            found
                .functions
                .insert(name_after(rest), &module[open..=block_end(module, open)]);
        } else if let Some(rest) = line
            .strip_prefix("var<private> ")
            .or_else(|| line.strip_prefix("var<workgroup> "))
        {
            let (name, ty) = rest.split_once(':').expect("typed module variable");
            let ty = ty.trim().trim_end_matches(';').trim();
            if !ty.contains("atomic") && !name.trim().starts_with(TRANSIENT) {
                found.variables.push((name.trim(), ty));
            }
        } else if let Some(rest) = line.strip_prefix("struct ") {
            let open = at + module[at..].find('{').expect("struct body");
            found
                .structs
                .insert(name_after(rest), &module[open + 1..block_end(module, open)]);
        } else if let Some(rest) = line.strip_prefix("alias ") {
            let (name, ty) = rest.split_once('=').expect("alias");
            found
                .aliases
                .insert(name.trim(), ty.trim().trim_end_matches(';').trim());
        } else if let Some(rest) = line.strip_prefix("const ")
            && let Some((name, value)) = rest.split_once('=')
        {
            let name = name.split(':').next().unwrap().trim();
            found
                .constants
                .insert(name, value.trim().trim_end_matches(';').trim());
        }
    }
    found
}

fn storage_type(ty: &str) -> &str {
    if ty == "bool" { "u32" } else { ty }
}

fn struct_members(body: &str) -> Vec<String> {
    let code: Vec<&str> = body
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect();
    split_top_level(&code.join(" "))
        .iter()
        .map(|m| {
            m.split_once(':')
                .expect("struct member")
                .1
                .trim()
                .to_owned()
        })
        .collect()
}

fn split_top_level(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let (mut depth, mut start) = (0i32, 0);
    for (i, c) in text.char_indices() {
        match c {
            '<' | '(' => depth += 1,
            '>' | ')' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(text[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(text[start..].trim());
    parts.retain(|p| !p.is_empty());
    parts
}

impl Declarations<'_> {
    fn resolve<'b>(&'b self, ty: &'b str) -> &'b str {
        let mut ty = ty.trim();
        while let Some(target) = self.aliases.get(ty) {
            ty = target;
        }
        ty
    }

    fn count(&self, value: &str) -> u64 {
        let value = value.trim();
        if let Some(constant) = self.constants.get(value) {
            return self.count(constant);
        }
        value
            .trim_end_matches('u')
            .parse()
            .unwrap_or_else(|_| panic!("unsupported pass scratch array length {value}"))
    }

    fn array_parts<'b>(&'b self, ty: &'b str) -> Option<(&'b str, &'b str)> {
        let inner = self.resolve(ty).strip_prefix("array<")?.strip_suffix('>')?;
        let parts = split_top_level(inner);
        assert_eq!(parts.len(), 2, "sized array {ty}");
        Some((parts[0], parts[1]))
    }

    fn layout(&self, ty: &str) -> (u64, u64) {
        let ty = self.resolve(ty);
        match ty {
            "bool" | "u32" | "i32" | "f32" => return (4, 4),
            _ => {}
        }
        if let Some(rest) = ty.strip_prefix("vec") {
            return match rest.as_bytes()[0] {
                b'2' => (8, 8),
                b'3' => (12, 16),
                b'4' => (16, 16),
                _ => panic!("vector {ty}"),
            };
        }
        if let Some((element, count)) = self.array_parts(ty) {
            let (size, align) = self.layout(element);
            return (size.next_multiple_of(align) * self.count(count), align);
        }
        let body = self
            .structs
            .get(ty)
            .unwrap_or_else(|| panic!("unsupported pass scratch type {ty}"));
        let members = struct_members(body);
        let members: Vec<&str> = members.iter().map(String::as_str).collect();
        self.members_layout(&members)
    }

    fn members_layout(&self, members: &[&str]) -> (u64, u64) {
        let (mut offset, mut align) = (0u64, 1u64);
        for member in members {
            let (size, member_align) = self.layout(member);
            assert!(
                !self.has_bool(member) || member.trim() == "bool",
                "pass scratch member {member} holds a bool"
            );
            offset = offset.next_multiple_of(member_align) + size;
            align = align.max(member_align);
        }
        (offset.next_multiple_of(align), align)
    }

    fn has_bool(&self, ty: &str) -> bool {
        let ty = self.resolve(ty);
        if ty == "bool" {
            return true;
        }
        if let Some((element, _)) = self.array_parts(ty) {
            return self.has_bool(element);
        }
        self.structs
            .get(ty)
            .is_some_and(|body| struct_members(body).iter().any(|m| self.has_bool(m)))
    }

    fn joint_indexed(&self, ty: &str) -> bool {
        self.array_parts(ty)
            .is_some_and(|(_, count)| count == "MAX_JOINTS_PER_ART")
    }

    fn reach<'b>(&'b self, roots: &BTreeSet<&'b str>) -> BTreeSet<&'b str> {
        let mut seen = BTreeSet::new();
        let mut stack: Vec<&str> = roots.iter().copied().collect();
        let mut names = BTreeSet::new();
        while let Some(function) = stack.pop() {
            if !seen.insert(function) {
                continue;
            }
            for token in identifiers(self.functions[function]) {
                if self.functions.contains_key(token) {
                    stack.push(token);
                } else {
                    names.insert(token);
                }
            }
        }
        names
    }
}

struct Pass<'a> {
    text: &'a str,
    touched: BTreeSet<&'a str>,
    values: BTreeSet<&'a str>,
}

/// Cut `source` at its pass markers; `dynamics` keeps the passes guarded by `run_dynamics`.
pub(super) fn split(source: &str, dynamics: bool) -> PassModule {
    let start = source.find(ENTRY).expect("featherstone entry point");
    let attribute = source[..start].rfind("@compute").expect("entry attribute");
    let open = start + source[start..].find('{').unwrap();
    let close = block_end(source, open);
    let header = source[attribute..open].trim();
    assert!(header.contains("gid") && header.contains("lane"));
    let parameters = &header[header.find(ENTRY).unwrap() + ENTRY.len() - 1..];
    let workgroup = header[..header.find(ENTRY).unwrap()].trim();
    let body = &source[open + 1..close];
    let module = format!("{}{}", &source[..attribute], &source[close + 1..]);
    let mut cuts: Vec<usize> = body.match_indices(MARKER).map(|(i, _)| i).collect();
    if cuts.is_empty() {
        return PassModule {
            source: source.to_owned(),
            entries: vec!["featherstone_step".into()],
            scratch_stride: 0,
        };
    }
    cuts.push(body.len());
    let prologue = &body[..cuts[0]];
    let segments: Vec<&str> = cuts
        .windows(2)
        .map(|w| &body[w[0]..w[1]])
        .filter(|s| dynamics || !s[MARKER.len()..].starts_with("Pass "))
        .collect();
    let found = declarations(&module);
    let mut locals: Vec<(&str, &str)> = Vec::new();
    let mut prologue_names = BTreeSet::new();
    for line in prologue.lines() {
        let Some(rest) = line
            .strip_prefix("    let ")
            .or_else(|| line.strip_prefix("    var "))
        else {
            continue;
        };
        let name = name_after(rest);
        let typed = rest[name.len()..].trim_start();
        match typed.strip_prefix(':') {
            Some(ty) if !ty.contains('=') => {
                locals.push((name, ty.trim().trim_end_matches(';').trim()));
            }
            _ => {
                prologue_names.insert(name);
            }
        }
    }
    let local_names: BTreeSet<&str> = locals.iter().map(|(n, _)| *n).collect();
    let module_names: BTreeSet<&str> = found.variables.iter().map(|(n, _)| *n).collect();
    let passes: Vec<Pass> = segments
        .iter()
        .enumerate()
        .map(|(i, text)| {
            let mut tokens = identifiers(text);
            if i == 0 {
                tokens.extend(identifiers(prologue));
            }
            let calls = tokens
                .iter()
                .copied()
                .filter(|t| found.functions.contains_key(t))
                .collect();
            let reached = found.reach(&calls);
            let touched = tokens
                .iter()
                .copied()
                .filter(|t| local_names.contains(t) || module_names.contains(t))
                .chain(reached.into_iter().filter(|t| module_names.contains(t)))
                .filter(|t| *t != "position_rounding_lane")
                .collect();
            let values: BTreeSet<&str> = identifiers(text)
                .into_iter()
                .filter(|t| prologue_names.contains(t))
                .collect();
            if i > 0 {
                for value in &values {
                    assert!(
                        DERIVED.contains(value) || VALUES.iter().any(|(v, _)| v == value),
                        "pass {i} reads unsupported prologue value {value}"
                    );
                }
            }
            Pass {
                text,
                touched,
                values,
            }
        })
        .collect();
    let union = |range: std::ops::Range<usize>| -> BTreeSet<&str> {
        passes[range]
            .iter()
            .flat_map(|p| p.touched.iter().copied())
            .collect()
    };
    let later_values: BTreeSet<&str> = passes
        .iter()
        .skip(1)
        .flat_map(|p| p.values.iter().copied())
        .collect();
    let stored_values: Vec<(&str, &str)> = VALUES
        .iter()
        .copied()
        .filter(|(v, _)| later_values.contains(v))
        .collect();
    let persisted: BTreeSet<&str> = (0..passes.len())
        .flat_map(|p| {
            passes[p]
                .touched
                .intersection(&union(p + 1..passes.len()))
                .copied()
                .collect::<Vec<_>>()
        })
        .collect();
    let kind = |name: &str| -> (&str, bool) {
        locals
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, t)| (*t, true))
            .or_else(|| {
                found
                    .variables
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, t)| (*t, false))
            })
            .unwrap()
    };
    let stored: Vec<(&str, &str)> = locals
        .iter()
        .copied()
        .chain(found.variables.iter().copied())
        .filter(|(n, _)| persisted.contains(n))
        .collect();
    let mut layout = String::from("struct PassScratch {\n    alive: u32,\n");
    let mut member_types = vec!["u32"];
    for (name, ty) in stored_values.iter().chain(&stored) {
        layout += &format!("    {name}: {},\n", storage_type(ty));
        member_types.push(storage_type(ty));
    }
    layout += "}\n";
    let (scratch_stride, _) = found.members_layout(&member_types);
    let copy = |name: &str, load: bool| -> String {
        let (ty, local) = kind(name);
        let field = format!("pass_scratch[art].{name}");
        if ty == "bool" {
            return if load {
                format!("    {name} = {field} != 0u;\n")
            } else {
                format!("    {field} = select(0u, 1u, {name});\n")
            };
        }
        if found.joint_indexed(ty) {
            let bound = if local { "n" } else { "MAX_JOINTS_PER_ART" };
            let (to, from) = if load {
                (format!("{name}[pass_k]"), format!("{field}[pass_k]"))
            } else {
                (format!("{field}[pass_k]"), format!("{name}[pass_k]"))
            };
            return format!(
                "    for (var pass_k = 0u; pass_k < {bound}; pass_k++) {{ {to} = {from}; }}\n"
            );
        }
        if load {
            format!("    {name} = {field};\n")
        } else {
            format!("    {field} = {name};\n")
        }
    };
    let mut entries = Vec::new();
    let mut text = format!(
        "{module}\n{layout}@group({SCRATCH_GROUP}) @binding({SCRATCH_BINDING}) var<storage, read_write> pass_scratch: array<PassScratch>;\n"
    );
    for (p, pass) in passes.iter().enumerate() {
        let entry = format!("featherstone_pass{p}");
        text += &format!("\n{workgroup}\nfn {entry}{parameters} {{\n");
        let earlier = union(0..p);
        let later = union(p + 1..passes.len());
        let direct: BTreeSet<&str> = locals
            .iter()
            .filter(|(name, ty)| {
                pass.touched.contains(name)
                    && earlier.contains(name)
                    && persisted.contains(name)
                    && !found.has_bool(ty)
                    && read_only(pass.text, name)
            })
            .map(|(name, _)| *name)
            .collect();
        if p == 0 {
            text +=
                "    if gid.x < uniforms.articulation_count { pass_scratch[gid.x].alive = 0u; }\n";
            text += prologue;
            text += "\n    pass_scratch[art].alive = 1u;\n";
            for (name, ty) in &stored_values {
                text += &if *ty == "bool" {
                    format!("    pass_scratch[art].{name} = select(0u, 1u, {name});\n")
                } else {
                    format!("    pass_scratch[art].{name} = {name};\n")
                };
            }
        } else {
            text += "    position_rounding_lane = lane;\n    let art = gid.x;\n";
            text += "    if art >= uniforms.articulation_count || pass_scratch[art].alive == 0u { return; }\n";
            text += "    let j_begin = art_offsets[art];\n    let j_end = art_offsets[art + 1u];\n    let n = j_end - j_begin;\n";
            for (name, ty) in &stored_values {
                if pass.values.contains(name) {
                    text += &if *ty == "bool" {
                        format!("    let {name} = pass_scratch[art].{name} != 0u;\n")
                    } else {
                        format!("    let {name} = pass_scratch[art].{name};\n")
                    };
                }
            }
            for (name, ty) in &locals {
                if pass.touched.contains(name) && !direct.contains(name) {
                    text += &format!("    var {name}: {ty};\n");
                }
            }
        }
        for name in pass.touched.intersection(&earlier) {
            if persisted.contains(name) && !direct.contains(name) {
                text += &copy(name, true);
            }
        }
        let mut body = pass.text.replace("return;", ABORT);
        for name in &direct {
            body = replace_word(&body, name, &format!("pass_scratch[art].{name}"));
        }
        text += &body;
        text += "\n";
        for name in pass.touched.intersection(&later) {
            if !direct.contains(name) {
                text += &copy(name, false);
            }
        }
        text += "}\n";
        entries.push(entry);
    }
    PassModule {
        source: text,
        entries,
        scratch_stride,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = "const MAX_JOINTS_PER_ART: u32 = 4u;
struct Uniforms { articulation_count: u32 }
@group(4) @binding(0) var<uniform> uniforms: Uniforms;
@group(3) @binding(0) var<storage, read> art_offsets: array<u32>;
@group(3) @binding(1) var<storage, read_write> output: array<f32>;
var<private> carried: array<f32, MAX_JOINTS_PER_ART>;
var<private> untouched: u32;
var<private> transient_work: array<f32, MAX_JOINTS_PER_ART>;
var<private> position_rounding_lane: u32;
fn remember(k: u32, x: f32) { carried[k] = x; }
fn recall(k: u32) -> f32 { return carried[k]; }
fn work(k: u32) -> f32 { transient_work[k] = f32(k); return transient_work[k]; }

@compute @workgroup_size(64)
fn featherstone_step(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    position_rounding_lane=lane;
    let art = gid.x;
    if art >= uniforms.articulation_count { return; }
    let j_begin = art_offsets[art];
    let j_end = art_offsets[art + 1u];
    let n = j_end - j_begin;
    let run_dynamics = n > 1u;
    var speed: array<f32, MAX_JOINTS_PER_ART>;
    var flag: bool;
    var spare: vec3<f32>;

    // ── Pass 1 — fill
    if run_dynamics {
        for (var k = 0u; k < n; k++) { speed[k] = work(k); remember(k, 2.0); }
        flag = true;
    }

    // ── Pass 2 — check
    if run_dynamics {
        if speed[0] > 5.0 { return; }
    }

    // ── Integrate
    for (var k = 0u; k < n; k++) { output[j_begin + k] = speed[k] + recall(k) + work(k) + select(0.0, 1.0, flag); }
}
";

    fn validate(source: &str) -> naga::Module {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        module
    }

    fn entry<'a>(source: &'a str, name: &str) -> &'a str {
        let start = source
            .find(&format!("fn {name}("))
            .or_else(|| source.find(name))
            .unwrap();
        let open = start + source[start..].find('{').unwrap();
        &source[open..=block_end(source, open)]
    }

    fn stride(module: &naga::Module) -> u64 {
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (handle, _) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("PassScratch"))
            .unwrap();
        u64::from(layouter[handle].size)
    }

    #[test]
    fn pass_split_carries_state_touched_by_later_passes() {
        let split = split(FIXTURE, true);
        let module = validate(&split.source);
        assert_eq!(
            split.entries,
            [
                "featherstone_pass0",
                "featherstone_pass1",
                "featherstone_pass2"
            ]
        );
        assert!(!split.source.contains("fn featherstone_step("));
        assert_eq!(split.scratch_stride, 44);
        assert_eq!(stride(&module), split.scratch_stride);
        let fill = entry(&split.source, "featherstone_pass0");
        let check = entry(&split.source, "featherstone_pass1");
        let integrate = entry(&split.source, "featherstone_pass2");
        assert!(fill.starts_with(
            "{\n    if gid.x < uniforms.articulation_count { pass_scratch[gid.x].alive = 0u; }"
        ));
        assert!(fill.contains("pass_scratch[art].alive = 1u;\n    pass_scratch[art].run_dynamics = select(0u, 1u, run_dynamics);"));
        assert!(fill.contains(
            "pass_k < n; pass_k++) { pass_scratch[art].speed[pass_k] = speed[pass_k]; }"
        ));
        assert!(fill.contains("pass_k < MAX_JOINTS_PER_ART; pass_k++) { pass_scratch[art].carried[pass_k] = carried[pass_k]; }"));
        assert!(fill.contains("pass_scratch[art].flag = select(0u, 1u, flag);"));
        assert!(!fill.contains("Pass 2"));
        assert!(check.contains("pass_scratch[art].alive == 0u { return; }"));
        assert!(check.contains("let run_dynamics = pass_scratch[art].run_dynamics != 0u;"));
        assert!(!check.contains("speed[pass_k]"));
        assert!(!check.contains("var speed"));
        assert!(check.contains(
            "if pass_scratch[art].speed[0] > 5.0 { pass_scratch[art].alive = 0u; return; }"
        ));
        assert!(!check.contains("carried"));
        assert!(!check.contains("flag"));
        assert!(integrate.contains("{ carried[pass_k] = pass_scratch[art].carried[pass_k]; }"));
        assert!(integrate.contains("    flag = pass_scratch[art].flag != 0u;"));
        assert!(!integrate.contains("pass_scratch[art].speed[pass_k] ="));
        assert!(integrate.contains("output[j_begin + k] = pass_scratch[art].speed[k] + recall(k)"));
        assert!(!integrate.contains("run_dynamics"));
        let layout = entry(&split.source, "struct PassScratch");
        assert_eq!(
            layout,
            "{\n    alive: u32,\n    run_dynamics: u32,\n    speed: array<f32, MAX_JOINTS_PER_ART>,\n    flag: u32,\n    carried: array<f32, MAX_JOINTS_PER_ART>,\n}"
        );
        let drift = super::split(FIXTURE, false);
        validate(&drift.source);
        assert_eq!(drift.entries, ["featherstone_pass0"]);
        assert!(!drift.source.contains("Pass 1"));
        assert!(!drift.source.contains("pass_scratch[art].speed"));
    }

    #[test]
    fn read_only_sees_every_kind_of_write() {
        for read in [
            "let y = x[k][d] * 2.0;",
            "if x[0] == y { }",
            "f(x[k], y);",
            "z = a && x[0] > 1.0;",
            "y[x[0]] = 1.0;",
            "let w = xs[0]; xs[0] = 1.0; x_y = 2.0;",
            "// x[0] = 1.0;",
            "s.x = 1.0;",
        ] {
            assert!(read_only(read, "x"), "{read}");
        }
        for write in [
            "x = y;",
            "x[k] = 1.0;",
            "x[k][d] += 2.0;",
            "x [k] [d] = 2.0;",
            "x.field = 3.0;",
            "x[k].field -= 1.0;",
            "x[k]++;",
            "g(&x);",
            "g(&x[k]);",
            "x[k] <<= 1u;",
        ] {
            assert!(!read_only(write, "x"), "{write}");
        }
    }

    #[test]
    fn read_only_carried_locals_load_from_scratch_at_each_use() {
        let fixture = FIXTURE
            .replace(
                "        if speed[0] > 5.0 { return; }",
                "        if speed[0] > 5.0 { return; }\n        scale[0] = speed[1];\n        nudge(&shift);",
            )
            .replace(
                "    var spare: vec3<f32>;",
                "    var spare: vec3<f32>;\n    var scale: array<f32, MAX_JOINTS_PER_ART>;\n    var shift: array<f32, MAX_JOINTS_PER_ART>;",
            )
            .replace(
                "        for (var k = 0u; k < n; k++) { speed[k] = work(k); remember(k, 2.0); }",
                "        for (var k = 0u; k < n; k++) { speed[k] = work(k); scale[k] = 1.0; shift[k] = 0.5; remember(k, 2.0); }",
            )
            .replace(
                "speed[k] + recall(k)",
                "speed[k] * scale[k] + shift[k] + recall(k)",
            )
            .replace(
                "fn work(",
                "fn nudge(values: ptr<function, array<f32, MAX_JOINTS_PER_ART>>) { (*values)[0] += 1.0; }\nfn work(",
            );
        let split = split(&fixture, true);
        validate(&split.source);
        let check = entry(&split.source, "featherstone_pass1");
        let integrate = entry(&split.source, "featherstone_pass2");
        assert!(check.contains("if pass_scratch[art].speed[0] > 5.0"));
        assert!(check.contains("scale[0] = pass_scratch[art].speed[1];"));
        assert!(check.contains("    var scale: array<f32, MAX_JOINTS_PER_ART>;"));
        assert!(check.contains("{ scale[pass_k] = pass_scratch[art].scale[pass_k]; }"));
        assert!(check.contains("{ pass_scratch[art].scale[pass_k] = scale[pass_k]; }"));
        assert!(check.contains("{ shift[pass_k] = pass_scratch[art].shift[pass_k]; }"));
        assert!(check.contains("nudge(&shift);"));
        assert!(!check.contains("pass_scratch[art].speed[pass_k] ="));
        assert!(integrate.contains(
            "pass_scratch[art].speed[k] * pass_scratch[art].scale[k] + pass_scratch[art].shift[k] + recall(k)"
        ));
        assert!(!integrate.contains("var scale"));
        assert!(!integrate.contains("scale[pass_k]"));
    }

    #[test]
    fn production_passes_validate_with_matching_scratch_layout() {
        let shapes = (0..16).map(|bits| super::super::JointShape {
            free: bits & 1 != 0,
            mixed_stops: bits & 2 != 0,
            partial_locks: bits & 4 != 0,
            isolated_roots: bits & 8 != 0,
        });
        let cases = [(1, 1, false), (32, 1, false), (4, 6, true)]
            .into_iter()
            .flat_map(|(j, r, p)| shapes.clone().map(move |s| (j, r, p, s)));
        for (joints, rows, paired, joint_shape) in cases {
            let source = super::super::rates::dispatch_source(
                &super::super::program_source(joints, rows, paired, joint_shape),
                paired,
            );
            let split = super::split(&source, true);
            assert_eq!(split.entries.len(), 8);
            let module = validate(&split.source);
            assert_eq!(stride(&module), split.scratch_stride);
            let drift = super::super::drift_backend::DriftBackend::Eager.source(&source, paired);
            let drift = split_drift(&drift, paired);
            assert_eq!(drift.entries.len(), 2);
            let module = validate(&drift.source);
            assert_eq!(stride(&module), drift.scratch_stride);
        }
    }

    #[test]
    fn scratch_layout_matches_naga_for_packed_members() {
        let source = "const ROWS: u32 = 3u;
alias Rows = array<vec3<f32>, ROWS>;
struct Pair { high: vec4<f32>, low: vec4<f32> }
struct Packed { origin: vec3<f32>, flag: u32, pair: vec2<f32>, tail: f32, rows: Rows, pairs: array<Pair, 2> }
@group(0) @binding(0) var<storage, read_write> packed: array<Packed>;
";
        let module = validate(source);
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (handle, _) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("Packed"))
            .unwrap();
        let found = declarations(source);
        assert_eq!(found.layout("Packed").0, u64::from(layouter[handle].size));
        assert_eq!(found.layout("Packed").0, 144);
    }

    fn split_drift(source: &str, paired: bool) -> PassModule {
        super::split(&super::super::rates::dispatch_source(source, paired), false)
    }
}
