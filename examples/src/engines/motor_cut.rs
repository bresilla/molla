//! Drawing of an electric motor cut open across its shaft: slots, teeth, magnets and shaft.

use super::cutaway::Frame;
use crate::harness::prelude::*;
use molla_electric::gap::{Field, Winding};
use std::f64::consts::TAU;

/// Sizes of the 60 kW motor, m (ORNL/TM-2010/253, tables 2.7); the place of the magnets and the
/// housing are drawn by eye.
const BORE: f64 = 0.0810;
const SLOT: f64 = 0.0309;
const TOOTH: f64 = 0.0081;
const OUTSIDE: f64 = 0.132;
const ROTOR: f64 = 0.0802;
const SHAFT: f64 = 0.0255;
pub const LENGTH: f64 = 0.0508;
/// Radius of the housing.
pub const HOUSING: f64 = 0.145;

/// Colour from one side to the other, pale in the middle.
pub fn two_way(value: f64, [minus, plus]: [Color32; 2]) -> Color32 {
    let side = if value < 0.0 { minus } else { plus };
    palette::mix(palette::IVORY, side, value.abs().min(1.0))
}

pub const PHASES: [Color32; 3] = [palette::CORAL, palette::TEAL, palette::SKY];
/// South and north side of a magnet.
const POLES: [Color32; 2] = [palette::SKY, palette::CORAL];
/// Arrows of the field and of the magnets.
pub const ARROWS: [Color32; 2] = [palette::VIOLET, palette::AMBER];

/// Colour of a coil: that of its phase, the brighter the larger its current.
pub fn coil(phase: usize, current: f64) -> Color32 {
    let dark = palette::mix(palette::GRAPHITE, PHASES[phase], 0.35);
    palette::mix(dark, PHASES[phase], current.abs().min(1.0).powf(0.8))
}

/// What the motor shows at one moment.
pub struct Shown<'a> {
    /// Angle of the rotor.
    pub turned: f64,
    /// Currents of the phases over the largest one shown.
    pub currents: [f64; 3],
    /// Direction of the whole field in the motor, for one of its poles.
    pub pulled: f64,
    /// Field in the gap, for its lines.
    pub field: &'a Field,
    pub housing: Color32,
}

fn at(frame: &Frame, r: f64, a: f64, z: f64) -> Vec3 {
    frame.point(r * a.cos(), r * a.sin(), z)
}

/// Piece of a ring between two radii, two angles and two depths.
pub fn wedge(
    canvas: &mut Canvas,
    frame: &Frame,
    [inner, outer]: [f64; 2],
    [from, to]: [f64; 2],
    [back, front]: [f64; 2],
    colour: Color32,
) {
    let parts = ((to - from) / 0.07).ceil().max(1.0) as usize;
    let step = (to - from) / parts as f64;
    for i in 0..parts {
        let (a, b) = (from + step * i as f64, from + step * (i + 1) as f64);
        let middle = at(
            frame,
            0.5 * (inner + outer),
            0.5 * (a + b),
            0.5 * (back + front),
        );
        let p = |r: f64, a: f64, z: f64| at(frame, r, a, z);
        let mut faces = vec![
            [
                p(inner, a, front),
                p(outer, a, front),
                p(outer, b, front),
                p(inner, b, front),
            ],
            [
                p(outer, a, back),
                p(outer, a, front),
                p(outer, b, front),
                p(outer, b, back),
            ],
            [
                p(inner, a, back),
                p(inner, a, front),
                p(inner, b, front),
                p(inner, b, back),
            ],
        ];
        for (end, angle) in [(i == 0, a), (i + 1 == parts, b)] {
            if end && to - from < TAU - 1e-9 {
                faces.push([
                    p(inner, angle, back),
                    p(inner, angle, front),
                    p(outer, angle, front),
                    p(outer, angle, back),
                ]);
            }
        }
        for face in faces {
            canvas.quad(face, middle, colour);
        }
    }
}

/// Box that lies along the radius at an angle.
fn bar(
    canvas: &mut Canvas,
    frame: &Frame,
    angle: f64,
    [near, far]: [f64; 2],
    width: f64,
    [back, front]: [f64; 2],
    colour: Color32,
) {
    let turned = Frame {
        across: frame.across * angle.cos() + frame.up * angle.sin(),
        up: frame.up * angle.cos() - frame.across * angle.sin(),
        ..*frame
    };
    turned.block(
        canvas,
        [near, -0.5 * width, back],
        [far, 0.5 * width, front],
        colour,
    );
}

/// Stator with the copper of each slot in the colour of its phase and current. The cut face lies at the front of `frame`.
fn stator(canvas: &mut Canvas, frame: &Frame, winding: &Winding, shown: &Shown) {
    let deep = [-LENGTH, 0.0];
    let foot = BORE + SLOT;
    let pitch = TAU / winding.slots as f64;
    wedge(
        canvas,
        frame,
        [foot, OUTSIDE],
        [0.0, TAU],
        deep,
        palette::STEEL,
    );
    wedge(
        canvas,
        frame,
        [OUTSIDE, HOUSING],
        [0.0, TAU],
        [-LENGTH - 0.012, -0.006],
        shown.housing,
    );
    for k in 0..winding.slots {
        let middle = winding.place(k);
        let (phase, _) = winding.slot(k);
        let current = coil(phase, shown.currents[phase]);
        // Three layers of copper, each as wide as the slot is there.
        let layer = (SLOT - 0.004) / 3.0;
        for j in 0..3 {
            let near = BORE + 0.003 + layer * j as f64;
            let half = 0.5 * (pitch * (near + 0.5 * layer) - TOOTH) - 0.0003;
            let half = half / (near + 0.5 * layer);
            wedge(
                canvas,
                frame,
                [near + 0.0002, near + layer - 0.0002],
                [middle - half, middle + half],
                [-LENGTH - 0.01, 0.004],
                current,
            );
        }
        let tooth = middle + 0.5 * pitch;
        bar(
            canvas,
            frame,
            tooth,
            [BORE + 0.001, foot + 0.001],
            TOOTH,
            deep,
            palette::STEEL,
        );
        let tip = 0.41 * pitch;
        wedge(
            canvas,
            frame,
            [BORE, BORE + 0.0022],
            [tooth - tip, tooth + tip],
            deep,
            palette::STEEL,
        );
    }
}

/// Rotor with two magnets for each pole, north and south in the colours of their field.
fn rotor(canvas: &mut Canvas, frame: &Frame, pairs: usize, turned: f64) {
    let deep = [-LENGTH, 0.0];
    wedge(
        canvas,
        frame,
        [SHAFT, ROTOR],
        [0.0, TAU],
        deep,
        palette::IVORY,
    );
    canvas.rod(
        frame.point(0.0, 0.0, -LENGTH - 0.07),
        frame.point(0.0, 0.0, 0.022),
        SHAFT * frame.scale,
        48,
        palette::LIME,
    );
    let (wide, thick) = (0.0179, 0.0072);
    for k in 0..2 * pairs {
        let pole = turned + TAU * k as f64 / (2 * pairs) as f64;
        let outward = if k % 2 == 0 { 1 } else { 0 };
        for side in [-1.0, 1.0] {
            let turn = pole + 0.32 * side;
            let middle = 0.0655;
            let origin = frame.origin
                + (at(frame, middle, pole, 0.0) - frame.origin)
                + (frame.up * pole.cos() - frame.across * pole.sin())
                    * (side * 0.0093 * frame.scale);
            // The outer ends of both magnets lie closer to the gap.
            let lean = turn - 0.64 * side;
            let own = Frame { origin, ..*frame };
            for (half, colour) in [(1.0, POLES[outward]), (-1.0, POLES[1 - outward])] {
                let (low, high) = (
                    0.5 * thick * (half - 1.0) * 0.5,
                    0.5 * thick * (half + 1.0) * 0.5,
                );
                bar(
                    canvas,
                    &own,
                    lean,
                    [low, high],
                    wide,
                    [-LENGTH, 0.0015],
                    colour,
                );
            }
        }
    }
    // A mark that shows how fast the rotor turns.
    for (r, size) in [(0.036, 0.004), (0.045, 0.004)] {
        bar(
            canvas,
            frame,
            turned + 0.5 * TAU / (2 * pairs) as f64,
            [r, r + 0.007],
            size,
            [-0.002, 0.002],
            palette::GRAPHITE,
        );
    }
    bar(
        canvas,
        frame,
        turned,
        [SHAFT - 0.013, SHAFT - 0.002],
        0.005,
        [0.0, 0.0235],
        palette::GRAPHITE,
    );
}

/// Closed lines of the field. Two places of the gap belong to one line when the same flux has
/// passed up to both; the way through the iron between them is drawn: along a tooth, around in
/// the yoke, and back through the rotor.
fn field_lines(canvas: &mut Canvas, frame: &Frame, winding: &Winding, field: &Field) {
    let count = field.density.len();
    let step = TAU / count as f64;
    let mut passed = Vec::with_capacity(count);
    let mut sum = 0.0;
    for density in &field.density {
        sum += density * step;
        passed.push(sum);
    }
    let mean = passed.iter().sum::<f64>() / count as f64;
    let most = passed.iter().fold(0.0, |m: f64, v| m.max((v - mean).abs()));
    let pitch = TAU / winding.slots as f64;
    let first = winding.place(0);
    let foot = BORE + SLOT;
    let line = |canvas: &mut Canvas, points: &[Vec3]| {
        for w in points.windows(2) {
            canvas.rod(w[0], w[1], 0.0008 * frame.scale, 6, palette::GRAPHITE);
        }
    };
    for (way, share) in [-1.0, 1.0]
        .into_iter()
        .flat_map(|way| [0.12, 0.42, 0.72].map(|share| (way, share)))
    {
        let above = |i: usize| way * (passed[i % count] - mean) / most - share;
        let place = |i: usize| {
            let (a, b) = (above(i), above(i + 1));
            first + (i as f64 + 1.0 + a / (a - b)) * step
        };
        for i in (0..count).filter(|i| above(*i) < 0.0 && above(i + 1) >= 0.0) {
            let Some(end) = (i + 1..i + count).find(|j| above(*j) >= 0.0 && above(j + 1) < 0.0)
            else {
                continue;
            };
            let ends = [place(i), place(end)];
            let teeth =
                ends.map(|a| ((a - first) / pitch - 0.5).round() * pitch + 0.5 * pitch + first);
            let yoke = foot + (OUTSIDE - foot) * (0.85 - 0.75 * share);
            let deep = ROTOR - 0.040 + 0.028 * share;
            let z = 0.0052;
            let mut points = vec![
                at(frame, ROTOR, ends[0], z),
                at(frame, BORE + 0.003, teeth[0], z),
            ];
            points.push(at(frame, foot, teeth[0], z));
            for k in 0..=12 {
                let a = teeth[0] + (teeth[1] - teeth[0]) * f64::from(k) / 12.0;
                points.push(at(frame, yoke, a, z));
            }
            points.push(at(frame, foot, teeth[1], z));
            points.push(at(frame, BORE + 0.003, teeth[1], z));
            for k in 0..=12 {
                let u = f64::from(k) / 12.0;
                let sag = 4.0 * u * (1.0 - u);
                let r = ROTOR + (deep - ROTOR) * sag.sqrt();
                points.push(at(frame, r, ends[1] + (ends[0] - ends[1]) * u, z));
            }
            line(canvas, &points);
        }
    }
}

/// The whole motor. The rotor is drawn where the simulation has it.
pub fn motor(canvas: &mut Canvas, frame: &Frame, winding: &Winding, pairs: usize, shown: &Shown) {
    stator(canvas, frame, winding, shown);
    rotor(canvas, frame, pairs, shown.turned);
    field_lines(canvas, frame, winding, shown.field);
    arrows(canvas, frame, shown);
}

/// Direction of the field and of the magnets for one pole, and the angle between them.
fn arrows(canvas: &mut Canvas, frame: &Frame, shown: &Shown) {
    let deep = [0.007, 0.012];
    let ends = [shown.pulled, shown.turned];
    for (k, angle) in ends.into_iter().enumerate() {
        let far = [ROTOR - 0.004, ROTOR - 0.016][k];
        let colour = ARROWS[k];
        bar(
            canvas,
            frame,
            angle,
            [SHAFT + 0.002, far - 0.014],
            0.0055,
            deep,
            colour,
        );
        let tip = at(frame, far, angle, deep[1]);
        let half = 0.0085 / (far - 0.014);
        let wings = [-half, half].map(|a| at(frame, far - 0.014, angle + a, deep[1]));
        let up = frame.front;
        canvas.smooth([tip, wings[0], wings[1]], [up; 3], colour);
    }
    let [from, to] = [ends[0].min(ends[1]), ends[0].max(ends[1])];
    if to - from > 0.01 {
        wedge(
            canvas,
            frame,
            [0.046, 0.051],
            [from, to],
            [0.006, 0.0085],
            palette::LIME,
        );
    }
}
