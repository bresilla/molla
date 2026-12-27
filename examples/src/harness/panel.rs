//! Image panels composited beside the 3-D view: sensor images, range maps and plots.

use super::look::palette;
use super::tone;
use eframe::egui::{self, Align2, Color32, FontId, Rect, TextureOptions};
use std::sync::Arc;

/// Fill of image pixels that hold no value (misses, NaN).
pub const EMPTY: Color32 = Color32::from_rgb(10, 14, 22);

/// Text drawn over a panel, its top-left corner in image pixels.
#[derive(Clone)]
pub struct Label {
    pub x: f32,
    pub y: f32,
    pub text: String,
    pub colour: Color32,
    /// Letter size (px).
    pub size: f32,
}

/// One titled RGBA image, row-major, row 0 at the top.
#[derive(Clone)]
pub struct Panel {
    pub title: String,
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<Color32>,
    pub labels: Vec<Label>,
}

/// Usual size of labels (px).
pub const LETTERS: f32 = 16.0;

impl Panel {
    pub fn new(
        title: impl Into<String>,
        width: usize,
        height: usize,
        pixels: Vec<Color32>,
    ) -> Self {
        assert_eq!(pixels.len(), width * height, "panel pixel count");
        Self {
            title: title.into(),
            width,
            height,
            pixels,
            labels: Vec::new(),
        }
    }

    /// Scalar image mapped through `map` over `range`; non-finite values are left empty.
    pub fn scalar(
        title: impl Into<String>,
        width: usize,
        height: usize,
        values: &[f64],
        range: (f64, f64),
        map: fn(f64) -> Color32,
    ) -> Self {
        let span = (range.1 - range.0).max(f64::MIN_POSITIVE);
        let pixels = values
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    map(((v - range.0) / span).clamp(0.0, 1.0))
                } else {
                    EMPTY
                }
            })
            .collect();
        Self::new(title, width, height, pixels)
    }

    /// Label image: equal ids share a colour, `miss` is left empty.
    pub fn labels(
        title: impl Into<String>,
        width: usize,
        height: usize,
        ids: &[u32],
        miss: u32,
    ) -> Self {
        let pixels = ids
            .iter()
            .map(|&id| if id == miss { EMPTY } else { label(id) })
            .collect();
        Self::new(title, width, height, pixels)
    }

    /// Dots of `radius` pixels at `(x, y, colour)` in plot units over `x_range` by `y_range`,
    /// y growing upwards; later dots paint over earlier ones. Colours too pale for
    /// the ground take a deeper tone.
    pub fn scatter(
        title: impl Into<String>,
        width: usize,
        height: usize,
        dots: &[(f64, f64, Color32)],
        x_range: (f64, f64),
        y_range: (f64, f64),
        radius: usize,
    ) -> Self {
        let mut pixels = vec![tone::GROUND; width * height];
        let r = radius as isize;
        for &(x, y, colour) in dots {
            let u = (x - x_range.0) / (x_range.1 - x_range.0) * width as f64;
            let v = (y_range.1 - y) / (y_range.1 - y_range.0) * height as f64;
            if !(u.is_finite() && v.is_finite()) {
                continue;
            }
            let (cx, cy) = (u.floor() as isize, v.floor() as isize);
            let colour = tone::readable(colour, tone::GROUND, tone::LINE);
            for dy in -r..=r {
                for dx in -r..=r {
                    let (px, py) = (cx + dx, cy + dy);
                    if dx * dx + dy * dy <= r * r
                        && (0..width as isize).contains(&px)
                        && (0..height as isize).contains(&py)
                    {
                        pixels[py as usize * width + px as usize] = colour;
                    }
                }
            }
        }
        Self::new(title, width, height, pixels)
    }
}

/// Distinct colour of a label id.
pub fn label(id: u32) -> Color32 {
    let mut h = u64::from(id).wrapping_add(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    let base = palette::cycle((id % 7) as usize);
    let shade = 0.55 + 0.45 * ((h >> 40) & 0xff) as f64 / 255.0;
    let scale = |c: u8| (f64::from(c) * shade).round() as u8;
    Color32::from_rgb(scale(base.r()), scale(base.g()), scale(base.b()))
}

/// Turbo colour map (Mikhailov 2019 polynomial fit), `t` in 0..1.
pub fn turbo(t: f64) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let poly = |c: [f64; 6]| {
        let v = c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * (c[4] + t * c[5]))));
        (v.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    Color32::from_rgb(
        poly([
            0.13572138,
            4.61539260,
            -42.66032258,
            132.13108234,
            -152.94239396,
            59.28637943,
        ]),
        poly([
            0.09140261,
            2.19418839,
            4.84296658,
            -14.18503333,
            4.27729857,
            2.82956604,
        ]),
        poly([
            0.10667330,
            12.64194608,
            -60.58204836,
            110.36276771,
            -89.90310912,
            27.34824973,
        ]),
    )
}

/// Colour of a distance `t` in 0..1: red near, blue far.
pub fn nearness(t: f64) -> Color32 {
    turbo(0.92 - 0.8 * t.clamp(0.0, 1.0))
}

/// Grid of panels: two columns from three panels up.
pub fn grid(count: usize, area: Rect) -> Vec<Rect> {
    if count == 0 {
        return Vec::new();
    }
    let columns = if count >= 3 { 2 } else { 1 };
    let rows = count.div_ceil(columns);
    let cell = egui::vec2(area.width() / columns as f32, area.height() / rows as f32);
    (0..count)
        .map(|i| {
            let min =
                area.min + egui::vec2((i % columns) as f32 * cell.x, (i / columns) as f32 * cell.y);
            Rect::from_min_size(min, cell)
        })
        .collect()
}

/// Largest and smallest letters of a panel title (px).
const TITLE_SIZES: (f32, f32) = (24.0, 11.0);

/// Whole letter size at which titles that are `widths` wide at the largest one all fit in `room`.
fn title_size(widths: impl Iterator<Item = f32>, room: f32) -> f32 {
    let (most, least) = TITLE_SIZES;
    let widest = widths.fold(1.0, f32::max);
    (most * room / widest).floor().clamp(least, most)
}

/// Texture of the panel at place `i`, uploaded only when its picture differs from the last one there.
fn texture(ctx: &egui::Context, i: usize, panel: &Panel) -> egui::TextureHandle {
    type Shown = (Arc<egui::ColorImage>, egui::TextureHandle);
    let (id, size) = (
        egui::Id::new(("panel texture", i)),
        [panel.width, panel.height],
    );
    if let Some((image, texture)) = ctx.data(|d| d.get_temp::<Shown>(id))
        && image.size == size
        && image.pixels == panel.pixels
    {
        return texture;
    }
    let image = Arc::new(egui::ColorImage::new(size, panel.pixels.clone()));
    let name = format!("gallery panel {i}");
    let texture = ctx.load_texture(name, image.clone(), TextureOptions::NEAREST);
    ctx.data_mut(|d| d.insert_temp::<Shown>(id, (image, texture.clone())));
    texture
}

/// Paint `panels` into `area`, each fitted into its grid cell under its title in a pale frame.
/// All titles have the same size.
pub fn paint(ui: &egui::Ui, painter: &egui::Painter, panels: &[Panel], area: Rect) {
    const TITLE: f32 = 28.0;
    const GAP: f32 = 10.0;
    let title = |text: &str, size| {
        painter.layout_no_wrap(text.to_owned(), FontId::monospace(size), tone::INK)
    };
    let cells = grid(panels.len(), area);
    let widths = panels
        .iter()
        .map(|p| title(&p.title, TITLE_SIZES.0).size().x);
    let letters = title_size(widths, cells.first().map_or(0.0, |c| c.width() - 2.0 * GAP));
    for (i, (panel, cell)) in panels.iter().zip(cells).enumerate() {
        let cell = cell.shrink(GAP);
        let room = egui::vec2(cell.width(), cell.height() - TITLE);
        let scale = (room.x / panel.width as f32).min(room.y / panel.height as f32);
        let size = egui::vec2(panel.width as f32, panel.height as f32) * scale;
        let top = egui::pos2(cell.center().x - size.x / 2.0, cell.top() + TITLE);
        let image = Rect::from_min_size(top, size);
        let texture = texture(ui.ctx(), i, panel);
        painter.rect_filled(image.expand(6.0), 3.0, tone::FRAME);
        painter.rect_filled(image.expand(5.0), 2.0, tone::GROUND);
        painter.image(
            texture.id(),
            image,
            Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );
        for label in &panel.labels {
            painter.text(
                top + egui::vec2(label.x, label.y) * scale,
                Align2::LEFT_TOP,
                &label.text,
                FontId::monospace(label.size),
                label.colour,
            );
        }
        let line = title(&panel.title, letters);
        let left = image.left().min(cell.right() - line.size().x);
        painter.galley(
            egui::pos2(left, top.y - 8.0 - line.size().y),
            line,
            tone::INK,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn titles_share_the_size_at_which_the_longest_fits() {
        let size = |widths: &[f32]| title_size(widths.iter().copied(), 450.0);
        assert_eq!(size(&[200.0, 450.0]), 24.0);
        assert_eq!(size(&[200.0, 640.0]), 16.0);
        assert_eq!(size(&[2000.0]), 11.0);
    }

    #[test]
    fn a_panel_is_uploaded_only_when_its_picture_changes() {
        let ctx = egui::Context::default();
        let uploads = |values: &[f64]| {
            let panel = Panel::scalar("d", 5, 3, values, (0.0, 1.0), turbo);
            let area = Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(300.0, 200.0));
            let output = ctx.run_ui(egui::RawInput::default(), |ui| {
                paint(ui, ui.painter(), std::slice::from_ref(&panel), area);
            });
            let sizes = output
                .textures_delta
                .set
                .iter()
                .map(|(_, d)| d.image.size());
            sizes.filter(|size| *size == [5, 3]).count()
        };
        let (same, other) = ([0.5; 15], [0.7; 15]);
        let counts = [&same, &same, &same, &other, &other, &same].map(|v| uploads(v));
        assert_eq!(counts, [1, 0, 0, 1, 0, 1]);
    }

    #[test]
    fn scalar_maps_range_ends_and_leaves_gaps_empty() {
        let p = Panel::scalar("d", 4, 1, &[1.0, 3.0, f64::NAN, 9.0], (1.0, 3.0), turbo);
        assert_eq!(p.pixels[0], turbo(0.0));
        assert_eq!(p.pixels[1], turbo(1.0));
        assert_eq!(p.pixels[2], EMPTY);
        assert_eq!(p.pixels[3], turbo(1.0));
        assert_ne!(turbo(0.0), turbo(1.0));
    }

    #[test]
    fn labels_share_colours_by_id() {
        let p = Panel::labels("s", 4, 1, &[3, 5, 3, u32::MAX], u32::MAX);
        assert_eq!(p.pixels[0], p.pixels[2]);
        assert_ne!(p.pixels[0], p.pixels[1]);
        assert_eq!(p.pixels[3], EMPTY);
    }

    #[test]
    fn scatter_places_dots_with_y_up() {
        let red = Color32::RED;
        let p = Panel::scatter("c", 10, 10, &[(0.25, 0.85, red)], (0.0, 1.0), (0.0, 1.0), 0);
        let at: Vec<_> = (0..100).filter(|&i| p.pixels[i] != tone::GROUND).collect();
        assert_eq!(at, vec![10 + 2]);
    }

    #[test]
    fn grid_tiles_the_area_without_overlap() {
        let area = Rect::from_min_size(egui::pos2(100.0, 0.0), egui::vec2(800.0, 600.0));
        let cells = grid(4, area);
        assert_eq!(cells.len(), 4);
        for (i, a) in cells.iter().enumerate() {
            assert!(area.contains_rect(*a));
            for b in &cells[i + 1..] {
                assert!(a.intersect(*b).area() < 1e-3);
            }
        }
        assert_eq!(grid(1, area), vec![area]);
    }
}
