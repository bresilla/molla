//! One composed panel: images, plots and text placed on a pixel sheet.

use super::panel::{EMPTY, LETTERS, Label, Panel};
use super::tone::{self, FRAME, GRID, GROUND, INK};
use eframe::egui::Color32;

/// Pixel size at which a lone panel is shown 1:1 in the 1080p video.
pub const FULL: (usize, usize) = (916, 954);

/// Curves of this width (px) and more are bands behind the lines of a plot.
const BAND_WIDTH: f64 = 5.0;

/// Pixel rectangle: left, top, width, height.
#[derive(Clone, Copy, Debug)]
pub struct Area(pub usize, pub usize, pub usize, pub usize);

/// Axis ranges of a plot, and the tick values labelled on each axis.
pub struct Axes<'a> {
    pub x: (f64, f64),
    pub y: (f64, f64),
    pub x_ticks: &'a [f64],
    pub y_ticks: &'a [f64],
}

pub struct Sheet {
    width: usize,
    height: usize,
    pixels: Vec<Color32>,
    labels: Vec<Label>,
    letters: f32,
}

impl Default for Sheet {
    fn default() -> Self {
        Self::new(FULL.0, FULL.1)
    }
}

impl Sheet {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![GROUND; width * height],
            labels: Vec::new(),
            letters: LETTERS,
        }
    }

    /// The sheet with text of `letters` pixels from here on.
    pub fn with_letters(mut self, letters: f32) -> Self {
        self.letters = letters;
        self
    }

    /// Area that `text` with its corner at `x`, `y` covers.
    fn plate(&self, x: usize, y: usize, text: &str) -> Area {
        let scale = self.letters / LETTERS;
        Area(
            x.saturating_sub(6),
            y.saturating_sub(3),
            12 + (10.0 * scale * text.chars().count() as f32) as usize,
            6 + (20.0 * scale) as usize,
        )
    }

    /// `pixels` for the usual letters, at the size of those of this sheet.
    fn grown(&self, pixels: usize) -> usize {
        (pixels as f32 * self.letters / LETTERS).round() as usize
    }

    pub fn into_panel(self, title: impl Into<String>) -> Panel {
        Panel {
            labels: self.labels,
            ..Panel::new(title, self.width, self.height, self.pixels)
        }
    }

    /// Text over what the sheet shows there so far, in a tone of `colour` that is readable on it.
    pub fn text(&mut self, x: usize, y: usize, text: impl Into<String>, colour: Color32) {
        let text = text.into();
        let below = self.average(self.plate(x, y, &text));
        self.labels.push(Label {
            x: x as f32,
            y: y as f32,
            text,
            colour: tone::readable(colour, below, tone::TEXT),
            size: self.letters,
        });
    }

    /// Mean colour inside `area`.
    fn average(&self, area: Area) -> Color32 {
        let Area(x0, y0, w, h) = area;
        let mut sum = [0_u64; 4];
        for y in y0..(y0 + h).min(self.height) {
            for x in x0..(x0 + w).min(self.width) {
                let c = self.pixels[y * self.width + x];
                for (s, v) in sum.iter_mut().zip([c.r(), c.g(), c.b(), 1]) {
                    *s += u64::from(v);
                }
            }
        }
        match sum[3] {
            0 => GROUND,
            n => Color32::from_rgb((sum[0] / n) as u8, (sum[1] / n) as u8, (sum[2] / n) as u8),
        }
    }

    /// Text on a dark plate, for use over an image.
    pub fn note(&mut self, x: usize, y: usize, text: impl Into<String>, colour: Color32) {
        let text = text.into();
        self.fill(self.plate(x, y, &text), EMPTY);
        self.text(x, y, text, colour);
    }

    /// Image of `size` pixels scaled to fill `area`, nearest neighbour.
    pub fn image(&mut self, area: Area, size: (usize, usize), image: &[Color32]) {
        assert_eq!(image.len(), size.0 * size.1, "sheet image pixel count");
        let Area(x0, y0, w, h) = area;
        for y in 0..h.min(self.height.saturating_sub(y0)) {
            for x in 0..w.min(self.width.saturating_sub(x0)) {
                let source = (y * size.1 / h) * size.0 + x * size.0 / w;
                self.pixels[(y0 + y) * self.width + x0 + x] = image[source];
            }
        }
    }

    /// Filled rectangle.
    pub fn fill(&mut self, area: Area, colour: Color32) {
        self.image(area, (1, 1), &[colour]);
    }

    /// One-pixel outline just inside `area`.
    pub fn outline(&mut self, area: Area, colour: Color32) {
        let Area(x, y, w, h) = area;
        self.fill(Area(x, y, w, 1), colour);
        self.fill(Area(x, y + h - 1, w, 1), colour);
        self.fill(Area(x, y, 1, h), colour);
        self.fill(Area(x + w - 1, y, 1, h), colour);
    }

    /// Smooth line of `width` pixels, clipped to `clip`.
    pub fn line(&mut self, clip: Area, a: (f64, f64), b: (f64, f64), width: f64, colour: Color32) {
        if !(a.0.is_finite() && a.1.is_finite() && b.0.is_finite() && b.1.is_finite()) {
            return;
        }
        let Area(cx, cy, cw, ch) = clip;
        let pad = 0.5 * width + 1.0;
        let span = |p: f64, q: f64, lo: usize, n: usize| {
            let (lo, hi) = (lo as f64, (lo + n) as f64);
            (
                (p.min(q) - pad).clamp(lo, hi).floor() as usize,
                (p.max(q) + pad).clamp(lo, hi).ceil() as usize,
            )
        };
        let (x0, x1) = span(a.0, b.0, cx, cw);
        let (y0, y1) = span(a.1, b.1, cy, ch);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let length = (dx * dx + dy * dy).max(1e-12);
        for y in y0..y1.min(self.height) {
            for x in x0..x1.min(self.width) {
                let (px, py) = (x as f64 + 0.5 - a.0, y as f64 + 0.5 - a.1);
                let t = ((px * dx + py * dy) / length).clamp(0.0, 1.0);
                let d = (px - t * dx).hypot(py - t * dy);
                let cover = (0.5 * width + 0.5 - d).clamp(0.0, 1.0);
                if cover > 0.0 {
                    let i = y * self.width + x;
                    self.pixels[i] = super::look::palette::mix(self.pixels[i], colour, cover);
                }
            }
        }
    }

    /// Axes and grid of a plot inside `area`, with a closure mapping data to pixels.
    pub fn axes(&mut self, area: Area, axes: &Axes) -> impl Fn(f64, f64) -> (f64, f64) + use<> {
        let Area(x0, y0, w, h) = area;
        let ((xa, xb), (ya, yb)) = (axes.x, axes.y);
        let map = move |x: f64, y: f64| {
            (
                x0 as f64 + (x - xa) / (xb - xa) * w as f64,
                y0 as f64 + (yb - y) / (yb - ya) * h as f64,
            )
        };
        for &t in axes.x_ticks {
            let x = map(t, ya).0;
            self.line(area, (x, y0 as f64), (x, (y0 + h) as f64), 1.0, GRID);
            let left = (x as usize).saturating_sub(self.grown(8));
            self.text(left, y0 + h + 4, tick(t), INK);
        }
        for &t in axes.y_ticks {
            let y = map(xa, t).1;
            self.line(area, (x0 as f64, y), ((x0 + w) as f64, y), 1.0, GRID);
            let text = tick(t);
            let left = x0.saturating_sub(8 + self.grown(9 * text.len()));
            let top = (y as usize).saturating_sub(self.grown(9));
            self.text(left, top, text, INK);
        }
        self.outline(area, FRAME);
        map
    }

    /// Polyline of data points through `map`, clipped to `area`, in a tone of `colour` that is
    /// readable on the ground; from [`BAND_WIDTH`] up a pale band.
    pub fn curve(
        &mut self,
        area: Area,
        map: &impl Fn(f64, f64) -> (f64, f64),
        points: impl IntoIterator<Item = (f64, f64)>,
        width: f64,
        colour: Color32,
    ) {
        let colour = if width >= BAND_WIDTH {
            tone::band(colour)
        } else {
            tone::readable(colour, GROUND, tone::LINE)
        };
        let mut last = None;
        for (x, y) in points {
            let p = map(x, y);
            if let Some(q) = last {
                self.line(area, q, p, width, colour);
            }
            last = Some(p);
        }
    }
}

/// Tick label without trailing zeros.
fn tick(value: f64) -> String {
    let text = format!("{value:.3}");
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_fill_their_area_and_nothing_else() {
        let mut sheet = Sheet::new(10, 8);
        let image = [Color32::RED, Color32::BLUE];
        sheet.image(Area(2, 1, 4, 3), (2, 1), &image);
        let at = |x: usize, y: usize| sheet.pixels[y * 10 + x];
        assert_eq!((at(2, 1), at(3, 3)), (Color32::RED, Color32::RED));
        assert_eq!((at(4, 1), at(5, 3)), (Color32::BLUE, Color32::BLUE));
        let painted = sheet.pixels.iter().filter(|&&p| p != GROUND).count();
        assert_eq!(painted, 12);
    }

    #[test]
    fn plots_map_data_to_pixels_and_clip() {
        let mut sheet = Sheet::new(100, 100);
        let area = Area(20, 10, 60, 50);
        let axes = Axes {
            x: (0.0, 2.0),
            y: (-1.0, 1.0),
            x_ticks: &[],
            y_ticks: &[],
        };
        let map = sheet.axes(area, &axes);
        assert_eq!(map(0.0, 1.0), (20.0, 10.0));
        assert_eq!(map(2.0, -1.0), (80.0, 60.0));
        sheet.curve(area, &map, [(-9.0, 0.0), (9.0, 0.0)], 2.0, Color32::RED);
        let red = |x: usize, y: usize| {
            sheet.pixels[y * 100 + x] == tone::readable(Color32::RED, GROUND, tone::LINE)
        };
        assert!(red(50, 35) && !red(10, 35) && !red(90, 35));
        assert_eq!((tick(2.0), tick(0.25)), ("2".into(), "0.25".into()));
    }
}
