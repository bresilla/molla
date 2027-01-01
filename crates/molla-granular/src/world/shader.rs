//! Shader text of the granular solver, without or with the parts for tight bodies.

const TEXT: &str = include_str!("../../shaders/granular.wgsl");
const TIGHT: &str = include_str!("../../shaders/tight.wgsl");

/// The solver's text behind `prelude`. Lines between `//@tight` and `//@else` or `//@end` count only
/// with tight bodies, those between `//@else` and `//@end` only without.
pub(super) fn source(prelude: &str, tight: bool) -> String {
    let mut out = String::from(prelude);
    let mut taken = true;
    for line in TEXT.split_inclusive('\n') {
        match line.trim() {
            "//@tight" => taken = tight,
            "//@else" => taken = !tight,
            "//@end" => taken = true,
            _ if taken => out.push_str(line),
            _ => {}
        }
    }
    if tight {
        out.push_str(TIGHT);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::source;
    use crate::world::shader_prelude;
    use wgpu::naga;

    #[test]
    fn a_world_without_tight_bodies_gets_no_text_about_them() {
        let plain = source("", false);
        for word in ["//@", "sunk", "was_in", "grain_mass"] {
            assert!(!plain.contains(word), "{word}");
        }
        assert!(source("", true).contains("fn sunk_of"));
    }

    #[test]
    fn both_texts_are_valid_shaders() {
        for tight in [false, true] {
            let text = source(shader_prelude(false), tight);
            let module = naga::front::wgsl::parse_str(&text)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&text)));
        }
    }
}
