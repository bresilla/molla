//! Drawing of an engine cylinder cut open along its axis: walls, head, ports,
//! valves, gas, piston, rod and crank.

use crate::harness::prelude::*;
use molla_combustion::{
    Chamber, CombustionEngine, Crankshaft, EngineState, Mechanism, Opening, Passage,
};
use std::f64::consts::{PI, TAU};

/// Place and size of a cylinder in the picture: `across` and `up` span the cut
/// plane, the back of the cylinder lies against `front`.
#[derive(Clone, Copy)]
pub struct Frame {
    pub origin: Vec3,
    pub across: Vec3,
    pub up: Vec3,
    pub front: Vec3,
    pub scale: f64,
}

impl Frame {
    /// Cylinder leaning by `bank` counterclockwise from upright, seen from +Z.
    pub fn leaning(origin: Vec3, bank: f64, scale: f64) -> Self {
        let turn = Quat::from_rotation_z(bank);
        Self {
            origin,
            across: turn * Vec3::X,
            up: turn * Vec3::Y,
            front: Vec3::Z,
            scale,
        }
    }

    pub fn point(&self, x: f64, y: f64, z: f64) -> Vec3 {
        self.origin + (self.across * x + self.up * y + self.front * z) * self.scale
    }

    fn rotation(&self) -> Quat {
        Quat::from_mat3(&Mat3::from_cols(self.across, self.up, self.front))
    }

    /// Box between two corners in the frame.
    pub fn block(&self, canvas: &mut Canvas, low: [f64; 3], high: [f64; 3], colour: Color32) {
        let mid = |i: usize| 0.5 * (low[i] + high[i]);
        let half = |i: usize| 0.5 * (high[i] - low[i]) * self.scale;
        let pose = Transform::new(self.point(mid(0), mid(1), mid(2)), self.rotation());
        canvas.cuboid(pose, Vec3::new(half(0), half(1), half(2)), colour);
    }

    /// Upright round bar about the frame point `(x, z)`.
    pub fn post(
        &self,
        canvas: &mut Canvas,
        [x, z]: [f64; 2],
        [low, high]: [f64; 2],
        radius: f64,
        colour: Color32,
    ) {
        let (a, b) = (self.point(x, low, z), self.point(x, high, z));
        canvas.rod(a, b, radius * self.scale, 48, colour);
    }
}

/// Colour of gas by its temperature: blue when cold, through violet and red to
/// pale yellow at combustion.
pub fn heat(kelvin: f64) -> Color32 {
    const STOPS: [(f64, Color32); 6] = [
        (300.0, Color32::from_rgb(70, 150, 240)),
        (550.0, Color32::from_rgb(132, 120, 220)),
        (900.0, Color32::from_rgb(214, 84, 120)),
        (1400.0, Color32::from_rgb(238, 92, 48)),
        (2000.0, Color32::from_rgb(255, 156, 42)),
        (2600.0, Color32::from_rgb(255, 226, 120)),
    ];
    let above = STOPS.iter().position(|s| kelvin < s.0);
    match above {
        Some(0) => STOPS[0].1,
        None => STOPS[STOPS.len() - 1].1,
        Some(i) => {
            let ((a, from), (b, to)) = (STOPS[i - 1], STOPS[i]);
            palette::mix(from, to, (kelvin - a) / (b - a))
        }
    }
}

/// Colours of the fixed and moving parts of one cylinder.
#[derive(Clone, Copy)]
pub struct Paint {
    pub block: Color32,
    pub head: Color32,
    pub piston: Color32,
    pub rod: Color32,
    pub crank: Color32,
}

pub const PAINT: Paint = Paint {
    block: palette::SKY,
    head: palette::TEAL,
    piston: palette::IVORY,
    rod: palette::AMBER,
    crank: palette::VIOLET,
};

/// Sizes of the parts around one cylinder that the engine leaves open, m.
pub struct Shape {
    pub bore: f64,
    /// Piston pin to crown.
    pub crown: f64,
    /// Shaft centre to the underside of the head.
    pub deck: f64,
    pub wall: f64,
}

impl Shape {
    pub fn of(engine: &CombustionEngine, crank: &Crankshaft) -> Self {
        let slider = crank.slider();
        let bore = slider.bore;
        let crown = 0.34 * bore;
        let top = crank.linkage(0, 0.0).height;
        let gap = engine.clearance() / slider.area();
        Self {
            bore,
            crown,
            deck: top + crown + gap,
            wall: 0.13 * bore,
        }
    }
}

/// Position of a piston pin along its axis and of the crank pin across and along it.
#[derive(Clone, Copy)]
pub struct Parts {
    pub pin: f64,
    pub big_end: [f64; 2],
}

/// Everything of one cylinder above the crank.
pub struct Cutaway<'a> {
    pub frame: Frame,
    pub shape: &'a Shape,
    pub paint: Paint,
    pub engine: &'a CombustionEngine,
    pub chamber: &'a Chamber,
    /// Gas temperature in the intake and exhaust port.
    pub ports: [f64; 2],
    /// Mass that came in and went out through the valves since the start, kg.
    pub passed: [f64; 2],
}

/// Valve centres from the cylinder axis over the bore.
const SEATS: [f64; 2] = [-0.245, 0.255];
const PLUG: f64 = 0.012;
/// Height of the throat, the channel above it and the head over the bore.
const THROAT: f64 = 0.24;
const CHANNEL: f64 = 0.24;
const HEAD: f64 = 0.62;

impl Cutaway<'_> {
    fn passages(&self) -> [&Passage; 2] {
        [&self.engine.intake, &self.engine.exhaust]
    }

    fn valve(&self, side: usize) -> (f64, f64) {
        match self.passages()[side].opening {
            Opening::Poppet { lift, diameter, .. } => (diameter, lift),
            Opening::Port { .. } => (0.3 * self.shape.bore, 0.0),
        }
    }

    /// Cylinder walls down to `foot` above the shaft centre.
    pub fn walls(&self, canvas: &mut Canvas, foot: f64) {
        let (f, s) = (&self.frame, self.shape);
        let (r, out) = (0.5 * s.bore, 0.5 * s.bore + s.wall);
        for side in [-1.0_f64, 1.0] {
            let (a, b) = (side * r, side * out);
            let (low, high) = ([a.min(b), foot, -out], [a.max(b), s.deck, 0.0]);
            f.block(canvas, low, high, self.paint.block);
        }
        let back = [[-out, foot, -out - 0.02 * s.bore], [out, s.deck, -out]];
        f.block(canvas, back[0], back[1], self.paint.block);
    }

    /// Back half of the bore, the part above the piston in the colour of its gas.
    pub fn gas(&self, canvas: &mut Canvas, parts: Parts, foot: f64) {
        const AROUND: usize = 28;
        const ALONG: usize = 14;
        let (f, s) = (&self.frame, self.shape);
        let r = 0.5 * s.bore;
        let crown = parts.pin + s.crown;
        let bare = palette::mix(palette::STEEL, palette::IVORY, 0.45);
        let colour = self.flame(crown);
        let spot = |i: usize, y: f64| {
            let a = PI * i as f64 / AROUND as f64;
            f.point(-r * a.cos(), y, -r * a.sin())
        };
        let mut band = |low: f64, high: f64, rows: usize, inside: bool| {
            for j in 0..rows {
                let at = |j: usize| low + (high - low) * j as f64 / rows as f64;
                for i in 0..AROUND {
                    let q = [
                        spot(i, at(j)),
                        spot(i + 1, at(j)),
                        spot(i + 1, at(j + 1)),
                        spot(i, at(j + 1)),
                    ];
                    let a = PI * (i as f64 + 0.5) / AROUND as f64;
                    let place = [-r * a.cos(), 0.5 * (at(j) + at(j + 1)), -r * a.sin()];
                    let (tint, glows) = if inside { colour(place) } else { (bare, false) };
                    let middle = (q[0] + q[2]) * 0.5;
                    let axis = f.point(0.0, place[1], 0.0);
                    canvas.quad(q, middle * 2.0 - axis, tint);
                    if glows {
                        canvas.glow(2);
                    }
                }
            }
        };
        band(foot, crown, 1, false);
        band(crown, s.deck, ALONG, true);
    }

    /// The burning gas in the cut plane: a yellow core in an orange rim that grows from the spark.
    pub fn flame_front(&self, canvas: &mut Canvas, parts: Parts) {
        const RAYS: usize = 48;
        let (f, s) = (&self.frame, self.shape);
        let [amount, burnt] = self.chamber.fuel();
        let share = burnt / amount.max(1e-12);
        if !self.chamber.burning() || share <= 0.0 {
            return;
        }
        let (half, floor) = (0.49 * s.bore, parts.pin + s.crown);
        let height = s.deck - floor;
        let front = (0.5 * s.bore).hypot(height) * 1.45 * share.cbrt();
        let source = PLUG * s.bore;
        let ray = |i: usize, reach: f64| {
            let (up, side) = (PI * i as f64 / RAYS as f64).sin_cos();
            let wall = (half - side.signum() * source) / side.abs().max(1e-9);
            let radius = reach.min(wall).min(height / up.max(1e-9));
            [source + radius * side, s.deck - radius * up]
        };
        for (reach, depth, colour) in [
            (front, -0.02 * s.bore, palette::AMBER),
            (
                0.78 * front,
                -0.01 * s.bore,
                Color32::from_rgb(255, 232, 90),
            ),
        ] {
            for i in 0..RAYS {
                let fan = [[source, s.deck], ray(i, reach), ray(i + 1, reach)];
                canvas.sheet(fan.map(|[x, y]| f.point(x, y, depth)), colour);
            }
            canvas.glow(2 * RAYS);
        }
    }

    /// Colour of the gas at a place: the burnt part spreads from the spark.
    fn flame(&self, crown: f64) -> impl Fn([f64; 3]) -> (Color32, bool) + use<> {
        let s = self.shape;
        let gas = self.chamber.gas.temperature();
        let [amount, burnt] = self.chamber.fuel();
        let share = if amount > 0.0 { burnt / amount } else { 0.0 };
        let reach = (0.5 * s.bore).hypot(s.deck - crown) * 1.45;
        let front = reach * share.cbrt();
        let burning = self.chamber.burning() && share > 0.0;
        let deck = s.deck;
        let source = PLUG * s.bore;
        move |[x, y, z]| {
            if !burning {
                return (heat(gas), false);
            }
            let from = ((x - source).powi(2) + (y - deck).powi(2) + z * z).sqrt();
            if from < front {
                (heat((1.25 * gas).max(2300.0)), true)
            } else {
                (heat(0.6 * gas), false)
            }
        }
    }

    /// Cylinder head with ports, valves, cams and spark plug.
    pub fn head(&self, canvas: &mut Canvas) {
        let (f, s) = (&self.frame, self.shape);
        let b = s.bore;
        let out = 0.5 * b + s.wall;
        let (y0, y1, y2, y3) = (
            s.deck,
            s.deck + THROAT * b,
            s.deck + (THROAT + CHANNEL) * b,
            s.deck + HEAD * b,
        );
        let half = [0.5 * self.valve(0).0, 0.5 * self.valve(1).0];
        let seat = SEATS.map(|x| x * b);
        let depth = -out;
        let solid = |canvas: &mut Canvas, x: [f64; 2], y: [f64; 2]| {
            f.block(
                canvas,
                [x[0], y[0], depth],
                [x[1], y[1], 0.0],
                self.paint.head,
            );
        };
        solid(canvas, [-out, seat[0] - half[0]], [y0, y1]);
        solid(canvas, [seat[0] + half[0], seat[1] - half[1]], [y0, y2]);
        solid(canvas, [seat[1] + half[1], out], [y0, y1]);
        solid(canvas, [-out, out], [y2, y3]);
        let edge = [
            [-out - 0.72 * b, seat[0] + half[0]],
            [seat[1] - half[1], out + 0.72 * b],
        ];
        for side in 0..2 {
            let tint = heat(self.ports[side]);
            let behind = -0.55 * half[side] - 0.1 * b;
            f.block(
                canvas,
                [edge[side][0], y1, behind - 0.02 * b],
                [edge[side][1], y2, behind],
                tint,
            );
            let throat = [seat[side] - half[side], seat[side] + half[side]];
            f.block(
                canvas,
                [throat[0], y0, behind - 0.02 * b],
                [throat[1], y1, behind],
                tint,
            );
            let pipe = if side == 0 {
                [-out - 0.72 * b, -out]
            } else {
                [out, out + 0.72 * b]
            };
            for y in [[y1 - 0.05 * b, y1], [y2, y2 + 0.05 * b]] {
                f.block(
                    canvas,
                    [pipe[0], y[0], behind],
                    [pipe[1], y[1], 0.0],
                    palette::STEEL,
                );
            }
        }
        for side in 0..2 {
            self.poppet(canvas, side, seat[side], y3);
        }
        let x = PLUG * b;
        f.post(
            canvas,
            [x, 0.0],
            [y0 + 0.05 * b, y0 + 0.2 * b],
            0.035 * b,
            palette::STEEL,
        );
        f.post(
            canvas,
            [x, 0.0],
            [y0 + 0.2 * b, y3 + 0.16 * b],
            0.028 * b,
            Color32::WHITE,
        );
        f.post(
            canvas,
            [x, 0.0],
            [y0 - 0.03 * b, y0 + 0.05 * b],
            0.010 * b,
            palette::GRAPHITE,
        );
        let since = self
            .chamber
            .lit()
            .map_or(-1.0, |lit| self.chamber.angle - lit);
        if (0.0..12.0_f64.to_radians()).contains(&since) {
            canvas.spark(
                f.point(x, y0 - 0.05 * b, 0.0),
                0.07 * b * f.scale,
                Color32::WHITE,
            );
        }
    }

    /// Drops of gas on their way through the open valves, moved on by the mass that passed.
    pub fn streams(&self, canvas: &mut Canvas, parts: Parts) {
        const GAP: f64 = 0.17;
        let (f, s) = (&self.frame, self.shape);
        let b = s.bore;
        let cycle = self.engine.mechanism.cycle();
        let filling = 1.2 * self.engine.mechanism.displacement();
        for (side, passage) in self.passages().into_iter().enumerate() {
            let open = passage.openness(self.chamber.angle, cycle);
            if open < 0.02 {
                continue;
            }
            let out = [-1.0, 1.0][side];
            let (x, edge) = (SEATS[side] * b, 0.5 * self.valve(side).0);
            let seat = s.deck - open * self.valve(side).1;
            let middle = s.deck + (THROAT + 0.5 * CHANNEL) * b;
            let floor = (parts.pin + s.crown + 0.05 * b).min(seat - 0.03 * b);
            for lane in 0..4 {
                let wide = [-1.0, 1.0][lane % 2];
                let high = [0.055, -0.055][lane / 2] * b;
                let far = edge + 0.035 * b;
                let end =
                    (x + wide * (far + 0.05 * b * (lane / 2) as f64)).clamp(-0.45 * b, 0.45 * b);
                let line = [
                    [out * 1.30 * b, middle + high],
                    [x + out * 0.6 * edge, middle + high],
                    [x + wide * 0.45 * edge, middle - 0.18 * b],
                    [x + wide * 0.62 * edge, seat + 0.09 * b],
                    [x + wide * far, seat + 0.015 * b],
                    [end, 0.5 * (seat + floor)],
                    [end * 0.8, floor],
                ];
                let long: f64 = line.windows(2).map(|w| length(w[0], w[1])).sum();
                let moved = self.passed[side] / (filling * 1.2) * 5.0 * b;
                let moved = if side == 0 { moved } else { -moved };
                let first = (moved + 0.043 * b * lane as f64).rem_euclid(GAP * b);
                let count = ((long - first) / (GAP * b)).max(0.0) as usize;
                for k in 0..=count {
                    let [px, py] = along(&line, first + GAP * b * k as f64);
                    let size = 0.017 * b * (4.0 * open).min(1.0);
                    let tint = palette::mix(heat(self.ports[side]), Color32::WHITE, 0.55);
                    canvas.dot(f.point(px, py, 0.03 * b), size * f.scale, tint);
                }
            }
        }
    }

    /// One valve with its stem, spring and cam.
    fn poppet(&self, canvas: &mut Canvas, side: usize, x: f64, top: f64) {
        let (f, b) = (&self.frame, self.shape.bore);
        let (diameter, lift) = self.valve(side);
        let cycle = self.engine.mechanism.cycle();
        let passage = self.passages()[side];
        let open = lift * passage.openness(self.chamber.angle, cycle);
        let seat = self.shape.deck - open;
        let colour = [palette::LIME, palette::CORAL][side];
        f.post(
            canvas,
            [x, 0.0],
            [seat, seat + 0.035 * b],
            0.5 * diameter,
            colour,
        );
        f.post(
            canvas,
            [x, 0.0],
            [seat + 0.035 * b, seat + 0.07 * b],
            0.32 * diameter,
            colour,
        );
        let tip = top + 0.20 * b - open;
        f.post(canvas, [x, 0.0], [seat, tip], 0.026 * b, colour);
        let turns = 5;
        for k in 0..turns {
            let y = top + (tip - top - 0.03 * b) * (k as f64 + 0.5) / turns as f64;
            f.post(
                canvas,
                [x, 0.0],
                [y - 0.006 * b, y + 0.006 * b],
                0.075 * b,
                palette::STEEL,
            );
        }
        f.post(
            canvas,
            [x, 0.0],
            [tip - 0.02 * b, tip],
            0.09 * b,
            palette::GRAPHITE,
        );
        let base = 0.085 * b;
        let centre = top + 0.20 * b + base;
        let duration = (passage.close - passage.open).rem_euclid(cycle);
        let peak = passage.open + 0.5 * duration;
        let turned = (self.chamber.angle - peak) / cycle * TAU;
        let bar = |canvas: &mut Canvas, x: f64, y: f64, radius: f64, z: f64, colour: Color32| {
            let (a, c) = (f.point(x, y, -z), f.point(x, y, z));
            canvas.rod(a, c, radius * f.scale, 40, colour);
        };
        bar(canvas, x, centre, base, 0.06 * b, palette::AMBER);
        for k in 1..=6 {
            let share = k as f64 / 6.0;
            let radius = base * (1.0 - 0.55 * share);
            let arm = share * (base + lift - 0.45 * base);
            let (dx, dy) = (arm * turned.sin(), -arm * turned.cos());
            bar(
                canvas,
                x + dx,
                centre + dy,
                radius,
                0.06 * b,
                palette::AMBER,
            );
        }
        bar(canvas, x, centre, 0.035 * b, 0.075 * b, palette::GRAPHITE);
    }

    /// Piston with rings and pin, and the connecting rod.
    pub fn piston(&self, canvas: &mut Canvas, parts: Parts) {
        let (f, s) = (&self.frame, self.shape);
        let b = s.bore;
        let r = 0.492 * b;
        let crown = parts.pin + s.crown;
        f.post(
            canvas,
            [0.0, 0.0],
            [crown - 0.20 * b, crown],
            r,
            self.paint.piston,
        );
        for k in 0..3 {
            let y = crown - (0.045 + 0.05 * k as f64) * b;
            f.post(
                canvas,
                [0.0, 0.0],
                [y - 0.008 * b, y + 0.008 * b],
                0.499 * b,
                palette::GRAPHITE,
            );
        }
        for side in [-1.0_f64, 1.0] {
            let (a, c) = (side * r, side * (r - 0.06 * b));
            let low = [a.min(c), parts.pin - 0.22 * b, -0.18 * b];
            let high = [a.max(c), crown - 0.20 * b, 0.18 * b];
            f.block(canvas, low, high, self.paint.piston);
        }
        let bar = |canvas: &mut Canvas, x: f64, y: f64, radius: f64, z: [f64; 2], colour| {
            let (a, c) = (f.point(x, y, z[0]), f.point(x, y, z[1]));
            canvas.rod(a, c, radius * f.scale, 40, colour);
        };
        let [x, y] = parts.big_end;
        let depth = [-0.09 * b, 0.09 * b];
        bar(canvas, 0.0, parts.pin, 0.125 * b, depth, self.paint.rod);
        bar(
            canvas,
            0.0,
            parts.pin,
            0.075 * b,
            [-0.16 * b, 0.11 * b],
            palette::GRAPHITE,
        );
        bar(canvas, x, y, 0.21 * b, depth, self.paint.rod);
        let (small, big) = (f.point(0.0, parts.pin, 0.0), f.point(x, y, 0.0));
        let along = (small - big).normalize_or(Vec3::Y);
        let side = along.cross(f.front);
        let turn = Quat::from_mat3(&Mat3::from_cols(side, along, side.cross(along)));
        let half = Vec3::new(0.065 * b, 0.5 * (small - big).length() / f.scale, 0.045 * b);
        canvas.cuboid(
            Transform::new((small + big) * 0.5, turn),
            half * f.scale,
            self.paint.rod,
        );
    }
}

/// Crank web with counterweight behind the rod, crank pin and main bearing,
/// with the pin at `pin` from the shaft centre in the plane across the shaft.
pub fn crank(canvas: &mut Canvas, f: &Frame, bore: f64, pin: [f64; 2], colour: Color32) {
    let b = bore;
    let bar = |canvas: &mut Canvas, x: f64, y: f64, radius: f64, z: [f64; 2], colour| {
        let (a, c) = (f.point(x, y, z[0]), f.point(x, y, z[1]));
        canvas.rod(a, c, radius * f.scale, 48, colour);
    };
    let web = [-0.28 * b, -0.12 * b];
    let [x, y] = pin;
    let throw = x.hypot(y).max(1e-9);
    let (ux, uy) = (x / throw, y / throw);
    bar(canvas, 0.0, 0.0, 0.30 * b, web, colour);
    bar(canvas, x, y, 0.20 * b, web, colour);
    for k in 1..=4 {
        let share = 0.25 * k as f64;
        bar(
            canvas,
            share * x,
            share * y,
            (0.30 - 0.10 * share) * b,
            web,
            colour,
        );
    }
    for k in -5..=5 {
        let a = 0.17 * k as f64;
        let (c, s) = (a.cos(), a.sin());
        let (dx, dy) = (-(ux * c - uy * s), -(ux * s + uy * c));
        bar(canvas, 0.36 * b * dx, 0.36 * b * dy, 0.20 * b, web, colour);
    }
    bar(
        canvas,
        x,
        y,
        0.13 * b,
        [-0.12 * b, 0.13 * b],
        palette::GRAPHITE,
    );
    bar(canvas, 0.0, 0.0, 0.16 * b, [-0.75 * b, 0.0], palette::STEEL);
    bar(
        canvas,
        0.0,
        0.0,
        0.05 * b,
        [0.0, 0.02 * b],
        palette::GRAPHITE,
    );
}

/// Half a tube along a cylinder axis, open towards the camera.
struct Tube {
    foot: Vec3,
    axis: Vec3,
    open: Vec3,
    side: Vec3,
}

impl Tube {
    fn spot(&self, a: f64, radius: f64, along: f64) -> Vec3 {
        self.foot + self.axis * along + (self.side * a.cos() - self.open * a.sin()) * radius
    }

    fn draw(&self, canvas: &mut Canvas, radii: [f64; 2], ends: [f64; 2], colour: Color32) {
        const N: usize = 18;
        for i in 0..N {
            let [a, b] = [i, i + 1].map(|i| PI * i as f64 / N as f64);
            let middle = self.spot(
                0.5 * (a + b),
                0.5 * (radii[0] + radii[1]),
                0.5 * (ends[0] + ends[1]),
            );
            for r in radii {
                let q = [
                    self.spot(a, r, ends[0]),
                    self.spot(b, r, ends[0]),
                    self.spot(b, r, ends[1]),
                    self.spot(a, r, ends[1]),
                ];
                canvas.quad(q, middle, colour);
            }
            for y in ends {
                let q = [
                    self.spot(a, radii[0], y),
                    self.spot(b, radii[0], y),
                    self.spot(b, radii[1], y),
                    self.spot(a, radii[1], y),
                ];
                canvas.quad(q, middle, colour);
            }
        }
        for a in [0.0, PI] {
            let q = [
                self.spot(a, radii[0], ends[0]),
                self.spot(a, radii[1], ends[0]),
                self.spot(a, radii[1], ends[1]),
                self.spot(a, radii[0], ends[1]),
            ];
            canvas.quad(q, self.spot(0.5 * PI, radii[0], 0.5 * ends[0]), colour);
        }
    }
}

/// Where a whole engine stands: middle of its shaft, turn of the shaft away
/// from +Z, length of its legs and size of the drawing over the engine.
pub struct Stand {
    pub at: Vec3,
    pub turn: Quat,
    pub legs: f64,
    pub scale: f64,
    /// Direction to the camera, to which the cylinders are open.
    pub eye: Vec3,
    pub colour: Color32,
    pub pistons: Color32,
    pub shaft: Color32,
    pub wheel: f64,
}

/// Whole engine with every cylinder cut open, its crankshaft and flywheel.
pub fn whole(canvas: &mut Canvas, engine: &CombustionEngine, state: &EngineState, stand: &Stand) {
    let Mechanism::Crank(crank) = &engine.mechanism else {
        return;
    };
    let slider = *crank.slider();
    let (b, s) = (slider.bore, stand.scale);
    let turn = stand.turn;
    let frame = Frame {
        origin: stand.at,
        across: turn * Vec3::X,
        up: turn * Vec3::Y,
        front: turn * Vec3::Z,
        scale: s,
    };
    let eye = stand.eye;
    let angle = state.angle;
    let spot = |[up, turned]: [f64; 2], z: f64| frame.point(-turned, up, z);
    let crown = 0.30 * b;
    let gap = engine.clearance() / slider.area();
    let mut ends = [f64::INFINITY, f64::NEG_INFINITY];
    for (k, c) in crank.cylinders().iter().enumerate() {
        ends = [ends[0].min(c.along), ends[1].max(c.along)];
        let link = crank.linkage(k, angle);
        let direction = [c.bank.cos(), c.bank.sin()];
        let on_axis = |h: f64| spot(direction.map(|v| v * h), c.along);
        let axis = (on_axis(1.0) - on_axis(0.0)).normalize();
        let open = (eye - axis * eye.dot(axis)).normalize();
        let tube = Tube {
            foot: on_axis(0.0),
            axis,
            open,
            side: axis.cross(open),
        };
        let deck = link.height + crank.travel(k, angle) + crown + gap;
        let foot = deck - gap - slider.stroke - 0.45 * b;
        let radii = [0.505 * b * s, 0.57 * b * s];
        tube.draw(canvas, radii, [foot * s, deck * s], stand.colour);
        canvas.rod(
            on_axis(deck),
            on_axis(deck + 0.16 * b),
            0.57 * b * s,
            32,
            palette::STEEL,
        );
        let top = link.height + crown;
        let chamber = &state.chambers[k];
        canvas.rod(
            on_axis(top),
            on_axis(deck),
            0.47 * b * s,
            32,
            heat(chamber.gas.temperature()),
        );
        if chamber.burning() {
            canvas.glow(128);
        }
        canvas.rod(
            on_axis(top - 0.42 * b),
            on_axis(top),
            0.495 * b * s,
            32,
            stand.pistons,
        );
        let big = spot(link.big_end, c.along);
        canvas.rod(big, on_axis(link.height), 0.085 * b * s, 16, palette::CORAL);
    }
    let pitch = 1.21 * b;
    let r = 0.5 * slider.stroke;
    let half = 0.30 * pitch;
    canvas.rod(
        spot([0.0; 2], ends[0] - 0.75 * pitch),
        spot([0.0; 2], ends[1] + 0.75 * pitch),
        0.17 * b * s,
        24,
        palette::STEEL,
    );
    let mut drawn: Vec<[f64; 2]> = Vec::new();
    for c in crank.cylinders() {
        if drawn.contains(&[c.pin, c.along]) {
            continue;
        }
        drawn.push([c.pin, c.along]);
        let a = angle + c.pin;
        let pin = [r * a.cos(), r * a.sin()];
        let back = pin.map(|v| -0.75 * v);
        canvas.rod(
            spot(pin, c.along - half),
            spot(pin, c.along + half),
            0.14 * b * s,
            24,
            stand.shaft,
        );
        for z in [c.along - half, c.along + half] {
            let plate = |canvas: &mut Canvas, at: [f64; 2], radius: f64| {
                let (low, high) = (spot(at, z - 0.05 * b), spot(at, z + 0.05 * b));
                canvas.rod(low, high, radius * b * s, 28, stand.shaft);
            };
            plate(canvas, pin, 0.20);
            plate(canvas, [0.0; 2], 0.27);
            plate(canvas, back, 0.30);
        }
    }
    for z in [ends[0] - 0.62 * pitch, ends[1] + 0.62 * pitch] {
        if stand.legs <= 0.0 {
            continue;
        }
        let high = stand.legs / s;
        let (low, up) = ([-0.028, -high, z - 0.012], [0.028, 0.03, z + 0.012]);
        frame.block(canvas, low, up, stand.colour);
        frame.block(
            canvas,
            [-0.09, -high, z - 0.02],
            [0.09, 0.02 - high, z + 0.02],
            stand.colour,
        );
    }
    let wheel = ends[0] - 0.80 * pitch;
    canvas.rod(
        spot([0.0; 2], wheel - 0.02),
        spot([0.0; 2], wheel),
        stand.wheel * s,
        48,
        stand.shaft,
    );
}

fn length(a: [f64; 2], b: [f64; 2]) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

/// Point at a distance along a line of corners.
fn along(line: &[[f64; 2]], mut distance: f64) -> [f64; 2] {
    for w in line.windows(2) {
        let long = length(w[0], w[1]);
        if distance <= long {
            let k = distance / long.max(1e-12);
            return [0, 1].map(|i| w[0][i] + k * (w[1][i] - w[0][i]));
        }
        distance -= long;
    }
    line[line.len() - 1]
}
