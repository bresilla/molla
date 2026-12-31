//! Side panel: travel of the four springs, and lean and pitch of the body, over the last seconds.

use crate::harness::panel::Panel;
use crate::harness::prelude::palette;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use std::collections::VecDeque;

/// Time shown (s).
const SPAN: f64 = 8.0;
const SIZE: (usize, usize) = (520, 960);
const LETTERS: f32 = 22.0;
/// Travel shown on each side of rest (mm).
const RANGE: f64 = 100.0;

#[derive(Clone, Copy, Default)]
pub struct Sample {
    pub time: f64,
    /// Travel of each wheel from rest, up positive (mm).
    pub travel: [f64; 4],
    /// Lean to the right and nose up (deg).
    pub lean: f64,
    pub pitch: f64,
}

#[derive(Default)]
pub struct Strip {
    samples: VecDeque<Sample>,
}

impl Strip {
    pub fn add(&mut self, sample: Sample) {
        self.samples.push_back(sample);
        while self
            .samples
            .front()
            .is_some_and(|s| s.time < sample.time - SPAN)
        {
            self.samples.pop_front();
        }
    }

    /// Panel with the stops of the springs at `stops` (mm below and above rest).
    pub fn panel(&self, stops: [f64; 2]) -> Panel {
        let mut sheet = Sheet::new(SIZE.0, SIZE.1).with_letters(LETTERS);
        let last = self.samples.back().copied().unwrap_or_default();
        let start = last.time.max(SPAN) - SPAN;
        let range = (start, start + SPAN);
        let names = ["front left", "front right", "rear left", "rear right"];
        for (k, name) in names.into_iter().enumerate() {
            let area = Area(66, 34 + 158 * k, SIZE.0 - 84, 112);
            sheet.text(66, area.1 - 30, name, tone::INK);
            let value = format!("{:+4.0} mm", last.travel[k]);
            sheet.text(SIZE.0 - 130, area.1 - 30, value, tone::INK);
            let axes = Axes {
                x: range,
                y: (-RANGE, RANGE),
                x_ticks: &[],
                y_ticks: &[-50.0, 0.0, 50.0],
            };
            let map = sheet.axes(area, &axes);
            for stop in stops {
                let ends = [(range.0, stop), (range.1, stop)];
                sheet.curve(area, &map, ends, 2.0, palette::CORAL);
            }
            let curve = self.samples.iter().map(|s| (s.time, s.travel[k]));
            sheet.curve(area, &map, curve, 4.0, palette::LIME);
        }
        let area = Area(66, 34 + 158 * 4 + 14, SIZE.0 - 84, 200);
        sheet.text(
            66,
            area.1 - 30,
            format!("lean {:+3.0}", last.lean),
            palette::SKY,
        );
        let text = format!("nose up {:+3.0} deg", last.pitch);
        sheet.text(210, area.1 - 30, text, palette::VIOLET);
        let axes = Axes {
            x: range,
            y: (-25.0, 25.0),
            x_ticks: &[],
            y_ticks: &[-20.0, -10.0, 0.0, 10.0, 20.0],
        };
        let map = sheet.axes(area, &axes);
        let lean = self.samples.iter().map(|s| (s.time, s.lean));
        sheet.curve(area, &map, lean, 4.0, palette::SKY);
        let pitch = self.samples.iter().map(|s| (s.time, s.pitch));
        sheet.curve(area, &map, pitch, 4.0, palette::VIOLET);
        let notes = [
            "last 8 s, red: spring stops",
            "plus: spring pressed together",
            "left/right as the rover drives",
        ];
        for (k, note) in notes.into_iter().enumerate() {
            sheet.text(66, area.1 + area.3 + 6 + 24 * k, note, tone::INK);
        }
        sheet.into_panel("Spring travel")
    }
}
