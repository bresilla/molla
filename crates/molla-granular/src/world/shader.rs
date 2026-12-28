//! Shader text of the granular solver, without or with the parts for thin blades.

const TEXT: &str = include_str!("../../shaders/granular.wgsl");
const THIN: &str = include_str!("../../shaders/thin.wgsl");

/// The solver's text behind `prelude`. Lines between `//@thin` and `//@else` or `//@end` count
/// only with thin blades, those between `//@else` and `//@end` only without.
pub(crate) fn source(prelude: &str, thin: bool) -> String {
    let mut out = String::from(prelude);
    let mut taken = true;
    for line in TEXT.split_inclusive('\n') {
        match line.trim() {
            "//@thin" => taken = thin,
            "//@else" => taken = !thin,
            "//@end" => taken = true,
            _ if taken => out.push_str(line),
            _ => {}
        }
    }
    if thin {
        out.push_str(THIN);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::source;
    use wgpu::naga;

    #[test]
    fn a_world_without_thin_blades_gets_no_text_about_them() {
        let plain = source("", false);
        for word in ["//@", "Blade", "marks_of", "cut_by"] {
            assert!(!plain.contains(word), "{word}");
        }
        assert!(source("", true).contains("fn cut_by"));
    }

    #[test]
    fn both_texts_are_valid_shaders() {
        for thin in [false, true] {
            let text = source(super::super::shader_prelude(false), thin);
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
