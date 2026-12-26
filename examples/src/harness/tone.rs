//! Colours of charts on a pale ground: contrast, and tones that stay readable on what is below.

use super::look::palette::mix;
use eframe::egui::Color32;

/// Ground of plots and point clouds.
pub const GROUND: Color32 = Color32::from_rgb(247, 248, 246);
/// Fill of the picture around the charts.
pub const SIDE: Color32 = Color32::from_rgb(222, 224, 221);
/// Text and tick labels on `SIDE` and `GROUND`.
pub const INK: Color32 = Color32::from_rgb(52, 60, 74);
/// Border of a chart or an image.
pub const FRAME: Color32 = Color32::from_rgb(142, 151, 164);
/// Grid lines of a plot.
pub const GRID: Color32 = Color32::from_rgb(214, 218, 222);

/// Least contrast with the ground of lines and dots, of text, and of the wide bands behind lines.
pub const LINE: f64 = 3.0;
pub const TEXT: f64 = 4.5;
pub const BAND: f64 = 1.6;

/// Relative luminance (WCAG 2), 0 black to 1 white.
fn luminance(c: Color32) -> f64 {
    let linear = |v: u8| {
        let v = f64::from(v) / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * linear(c.r()) + 0.7152 * linear(c.g()) + 0.0722 * linear(c.b())
}

/// Contrast ratio (WCAG 2), 1 for equal luminance to 21 for black on white.
pub fn contrast(a: Color32, b: Color32) -> f64 {
    let (a, b) = (luminance(a), luminance(b));
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

/// Fraction in 0..1 at which `tone` first reaches `ratio` against `ground`, 1 when it never does.
fn reach(ground: Color32, ratio: f64, tone: impl Fn(f64) -> Color32) -> f64 {
    (0..=64)
        .map(|i| f64::from(i) / 64.0)
        .find(|&t| contrast(tone(t), ground) >= ratio)
        .unwrap_or(1.0)
}

/// `colour` with `share` of its white taken out; greys stay grey.
fn saturate(colour: Color32, share: f64) -> Color32 {
    let high = f64::from(colour.r().max(colour.g()).max(colour.b()));
    let low = f64::from(colour.r().min(colour.g()).min(colour.b()));
    if high == low {
        return colour;
    }
    let vivid = (((high - low) / high - 0.15) / 0.35).clamp(0.0, 1.0);
    let stretch = 1.0 + share * vivid * low / (high - low);
    let channel = |v: u8| (high - (high - f64::from(v)) * stretch).round() as u8;
    Color32::from_rgb(
        channel(colour.r()),
        channel(colour.g()),
        channel(colour.b()),
    )
}

/// `colour` as it is when it contrasts with `ground` by `ratio`, else a tone of the same hue
/// that does: deeper on a pale ground, lighter on a dark one.
pub fn readable(colour: Color32, ground: Color32, ratio: f64) -> Color32 {
    if contrast(colour, ground) >= ratio {
        return colour;
    }
    if contrast(Color32::WHITE, ground) > contrast(Color32::BLACK, ground) {
        let lighter = |t| mix(colour, Color32::WHITE, t);
        return lighter(reach(ground, ratio, lighter));
    }
    let richer = |t| saturate(colour, 0.8 * t);
    let rich = richer(reach(ground, ratio, richer));
    let deeper = |t| mix(rich, Color32::BLACK, t);
    deeper(reach(ground, ratio, deeper))
}

/// Pale tone of `colour` for a wide band on [`GROUND`] that thin lines cross.
pub fn band(colour: Color32) -> Color32 {
    let stronger = |t| mix(GROUND, colour, t);
    stronger(reach(GROUND, BAND, stronger))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::look::palette;

    #[test]
    fn contrast_runs_from_one_to_twenty_one() {
        assert!((contrast(Color32::BLACK, Color32::WHITE) - 21.0).abs() < 1e-9);
        assert_eq!(contrast(palette::TEAL, palette::TEAL), 1.0);
    }

    #[test]
    fn every_palette_colour_is_readable_on_the_chart_ground() {
        let greys = [
            palette::STEEL,
            palette::IVORY,
            palette::SAND,
            Color32::WHITE,
        ];
        for colour in palette::CYCLE.into_iter().chain(greys) {
            for ratio in [LINE, TEXT] {
                let tone = readable(colour, GROUND, ratio);
                assert!(contrast(tone, GROUND) >= ratio, "{colour:?} as {tone:?}");
            }
        }
        assert!(contrast(INK, GROUND) >= TEXT && contrast(INK, SIDE) >= TEXT);
        assert_eq!(readable(INK, GROUND, TEXT), INK);
    }

    #[test]
    fn lines_stand_out_from_the_bands_behind_them() {
        for colour in palette::CYCLE {
            let line = readable(colour, GROUND, LINE);
            assert!(contrast(line, band(palette::GRAPHITE)) > 1.7);
        }
    }

    #[test]
    fn text_on_a_dark_image_stays_light() {
        let dark = Color32::from_rgb(20, 30, 46);
        assert_eq!(readable(palette::IVORY, dark, TEXT), palette::IVORY);
        assert!(contrast(readable(palette::GRAPHITE, dark, TEXT), dark) >= TEXT);
    }

    #[test]
    fn deeper_tones_keep_the_order_of_the_channels() {
        let c = readable(palette::AMBER, GROUND, LINE);
        assert!(c.r() > c.g() && c.g() > c.b(), "{c:?}");
        let grey = readable(palette::STEEL, GROUND, TEXT);
        assert!(grey.b() - grey.r() < 30, "{grey:?}");
    }
}
