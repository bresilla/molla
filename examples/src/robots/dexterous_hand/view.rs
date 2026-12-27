//! Picture of the hand, of what it handles, and the flat map of its touch sensors.

use super::body::{ARROW, Thing, forearm, lane};
use super::control::Stage;
use super::skeleton::{FINGERS, FLESH, NAMES, PALM_AT, PALM_HALF, RUBBER, THUMB};
use super::{SPEC, Scenario};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::robots::kit;
use std::f64::consts::TAU;

/// Pressing force of a fully lit patch (N).
const BRIGHT: f64 = 1.2;
const FAINT: Color32 = Color32::from_rgb(132, 146, 168);
const SKIN: Color32 = Color32::from_rgb(38, 46, 60);
/// Patches at rest on the map and on the hand, and the rubber between them.
const DARK: Color32 = Color32::from_rgb(72, 88, 112);
const REST: Color32 = Color32::from_rgb(176, 190, 212);
const FLEX: Color32 = Color32::from_rgb(104, 116, 138);
const TINTS: [Color32; FINGERS] = [
    palette::TEAL,
    palette::SKY,
    palette::VIOLET,
    palette::ROSE,
    palette::LIME,
];

/// Patch colour from `rest` over red to yellow.
fn force_colour(rest: Color32, force: f64) -> Color32 {
    let t = (force / BRIGHT).clamp(0.0, 1.0).sqrt();
    let red = Color32::from_rgb(236, 58, 44);
    if t < 0.5 {
        palette::mix(rest, red, 2.0 * t)
    } else {
        palette::mix(red, Color32::from_rgb(255, 220, 110), 2.0 * t - 1.0)
    }
}

pub fn draw(scene: &Scenario, canvas: &mut Canvas) {
    canvas.tile = Some(0.1);
    canvas.focus = Some(scene.brain.focus());
    marks(scene, canvas);
    knob(canvas, scene.pose(scene.bodies[0]), &scene.things[0]);
    weight(canvas, scene.pose(scene.bodies[1]), &scene.things[1]);
    arm(scene, canvas);
    canvas.hero(|canvas| {
        for finger in 0..FINGERS {
            bones(scene, canvas, finger);
        }
    });
    for (i, patch) in scene.brain.patches().iter().enumerate() {
        let bone = scene.bone_pose(patch.bone);
        let press = scene.shown[i];
        let at = bone.transform_point(patch.skin - patch.out * (0.6 * patch.size));
        canvas.dot(at, patch.size, force_colour(REST, press));
        if press > 0.02 {
            canvas.glow(128);
        }
    }
    words(scene, canvas);
    canvas.panel(sheet(scene));
}

fn words(scene: &Scenario, canvas: &mut Canvas) {
    let brain = &scene.brain;
    let thing = ["knob", "weight"][brain.errand];
    let slow = scene.slowdown() > 1.0;
    canvas.reserve([LONGEST, "", ""]);
    canvas.text(doing(brain.stage, thing, brain.slipping, slow));
    let (touching, lifted) = match brain.stage {
        Stage::Show | Stage::Over | Stage::Down | Stage::Away | Stage::Rest => (false, false),
        Stage::Close | Stage::Squeeze => (true, false),
        _ => (true, true),
    };
    let value = |known: bool, force: f64| match known {
        true => format!("{} N", newtons(force)),
        false => "    -".to_string(),
    };
    let grip = value(touching, scene.shown.iter().sum());
    canvas.text(format!("grip         {grip}"));
    let load = value(lifted, brain.load.max(0.0));
    canvas.text(format!("weight felt  {load}"));
}

/// Longest line of the value panel.
const LONGEST: &str = "middle takes a new hold";

/// What the hand is doing, in one short line.
fn doing(stage: Stage, thing: &str, slipping: bool, slow: bool) -> String {
    match stage {
        Stage::Show => "ready".to_string(),
        Stage::Over | Stage::Down => format!("reaching for the {thing}"),
        Stage::Close => "feeling for contact".to_string(),
        Stage::Squeeze => "light grip all round".to_string(),
        Stage::Lift if slipping && slow => "SLIPS (half speed)".to_string(),
        Stage::Lift if slipping => "SLIPS".to_string(),
        Stage::Lift | Stage::Weigh if slow => "lifting (half speed)".to_string(),
        Stage::Lift | Stage::Weigh => format!("lifting the {thing}"),
        Stage::Turn(_) => format!("turning the {thing}"),
        Stage::Regrasp(k) => format!("{} takes a new hold", NAMES[k]),
        Stage::Carry => "moving it to its mark".to_string(),
        Stage::Lower => "feeling for the floor".to_string(),
        Stage::Release | Stage::Away => "letting go".to_string(),
        Stage::Rest => "both set down".to_string(),
    }
}

/// Force in five characters, with a second decimal below 1 N.
fn newtons(force: f64) -> String {
    let decimals = if force > 0.0 && force < 0.995 { 2 } else { 1 };
    format!("{force:5.decimals$}")
}

/// Painted marks where the things belong.
fn marks(scene: &Scenario, canvas: &mut Canvas) {
    let arrow = scene.things[0].to;
    let corner = |k: usize, grow: f64| {
        let [x, z] = ARROW[k % ARROW.len()];
        arrow + Vec3::new(x * grow, 0.0008, z * grow)
    };
    for k in 0..ARROW.len() {
        let q = [
            corner(k, 1.16),
            corner(k + 1, 1.16),
            corner(k + 1, 1.34),
            corner(k, 1.34),
        ];
        canvas.quad(q, q[0] - Vec3::Y, palette::TEAL);
    }
    let centre = scene.things[1].to + Vec3::Y * 0.0008;
    let spoke = |j: usize, r: f64| {
        let (s, c) = (TAU * j as f64 / 48.0).sin_cos();
        centre + Vec3::new(c, 0.0, s) * r
    };
    for j in 0..48 {
        let q = [
            spoke(j, 0.030),
            spoke(j + 1, 0.030),
            spoke(j + 1, 0.035),
            spoke(j, 0.035),
        ];
        canvas.quad(q, centre - Vec3::Y, palette::AMBER);
    }
}

fn round(canvas: &mut Canvas, pose: Transform, part: [f64; 3], material: f32, colour: Color32) {
    let [radius, low, high] = part;
    kit::hub(
        canvas,
        pose.transform_point(Vec3::Y * 0.5 * (low + high)),
        pose.rotation * Vec3::Y,
        0.5 * (high - low),
        radius,
        material,
        colour,
    );
}

/// Knob on its arrow foot, with a pointer and stripes that show how it turns.
fn knob(canvas: &mut Canvas, pose: Transform, thing: &Thing) {
    let height = thing.arrow.unwrap_or(0.0);
    let corner = |k: usize, y: f64| {
        let [x, z] = ARROW[k % ARROW.len()];
        pose.transform_point(Vec3::new(x, y, z))
    };
    let inside = pose.transform_point(Vec3::Y * 0.5 * height);
    let middle = pose.transform_point(Vec3::Y * height);
    for k in 0..ARROW.len() {
        let side = [
            corner(k, 0.0),
            corner(k + 1, 0.0),
            corner(k + 1, height),
            corner(k, height),
        ];
        canvas.quad(side, inside, palette::TEAL);
        let top = [corner(k, height), corner(k + 1, height), middle, middle];
        canvas.quad(top, inside, palette::TEAL);
    }
    let [stem, cap] = [thing.rounds[0], thing.rounds[1]];
    round(canvas, pose, stem, kit::METAL, kit::ALLOY);
    round(canvas, pose, cap, kit::PAINT, palette::IVORY);
    let [radius, low, high] = cap;
    for k in 0..8 {
        let spin = Quat::from_rotation_y(TAU * f64::from(k) / 8.0);
        let (tint, wide) = match k {
            0 => (palette::CORAL, 0.0050),
            _ => (palette::TEAL, 0.0022),
        };
        let at = spin * Vec3::X * (radius - 0.0006) + Vec3::Y * 0.5 * (low + high);
        canvas.cuboid(
            pose.compose(&Transform::new(at, spin)),
            Vec3::new(0.0008, 0.36 * (high - low), wide),
            tint,
        );
    }
    canvas.cuboid(
        pose.compose(&Transform::from_translation(Vec3::new(
            0.5 * radius,
            high + 0.0004,
            0.0,
        ))),
        Vec3::new(0.45 * radius, 0.0006, 0.0030),
        palette::CORAL,
    );
}

fn weight(canvas: &mut Canvas, pose: Transform, thing: &Thing) {
    let coats = [
        (kit::PAINT, palette::VIOLET),
        (kit::METAL, kit::ALLOY),
        (kit::METAL, kit::ALLOY),
    ];
    for (part, (material, tint)) in thing.rounds.iter().zip(coats) {
        round(canvas, pose, *part, material, tint);
    }
    let [radius, low, high] = thing.rounds[0];
    let band = 0.5 * (low + high);
    round(
        canvas,
        pose,
        [radius + 0.0004, band - 0.005, band + 0.005],
        kit::PAINT,
        palette::AMBER,
    );
}

/// Forearm, wrist and palm.
fn arm(scene: &Scenario, canvas: &mut Canvas) {
    let palm = scene.pose(scene.hand.palm);
    let wrist = palm.position;
    let down = forearm();
    kit::link(
        canvas,
        wrist - down * 0.42,
        wrist - down * 0.082,
        Vec3::Z,
        (0.046, 0.046),
        (0.029, 0.034),
        kit::PAINT,
        kit::SHELL,
    );
    canvas.hero(|canvas| {
        kit::hub(
            canvas,
            wrist - down * 0.046,
            down,
            0.007,
            0.024,
            kit::PAINT,
            palette::TEAL,
        );
        kit::hub(
            canvas,
            wrist,
            palm.rotation * Vec3::Z,
            0.026,
            0.017,
            kit::METAL,
            kit::ALLOY,
        );
        canvas.cylinder(wrist - down * 0.045, wrist, 0.013, kit::CARBON);
        kit::rounded_box(
            canvas,
            palm.compose(&Transform::from_translation(
                PALM_AT - Vec3::Y * 0.5 * RUBBER,
            )),
            PALM_HALF + Vec3::new(0.002, 0.0, 0.002),
            0.007,
            kit::PAINT,
            kit::CARBON,
        );
        kit::rounded_box(
            canvas,
            palm.compose(&Transform::from_translation(PALM_AT + Vec3::Y * 0.010)),
            Vec3::new(PALM_HALF.x - 0.004, 0.007, PALM_HALF.z - 0.004),
            0.005,
            kit::PAINT,
            kit::SHELL,
        );
    });
}

/// Rubber finger with a light shell on its back and a pin at every hinge.
fn bones(scene: &Scenario, canvas: &mut Canvas, finger: usize) {
    let tint = TINTS[finger];
    let hinges = &scene.brain.fingers()[finger].hinges;
    for (k, hinge) in hinges.iter().enumerate() {
        if hinge.length == 0.0 {
            continue;
        }
        let bone = scene.pose(scene.hand.bones[finger][k]);
        let at = |x: f64, y: f64| bone.transform_point(Vec3::new(x, y, 0.0));
        let last = k + 1 == hinges.len();
        canvas.capsule(at(0.0, 0.0), at(hinge.length, 0.0), FLESH, FLEX);
        let long = 0.5 * hinge.length - if last { 0.002 } else { 0.007 };
        kit::rounded_box(
            canvas,
            bone.compose(&Transform::from_translation(Vec3::new(
                0.5 * hinge.length,
                0.62 * FLESH,
                0.0,
            ))),
            Vec3::new(long, 0.48 * FLESH, 0.72 * FLESH),
            0.0028,
            kit::PAINT,
            tint,
        );
        let across = bone.rotation * Vec3::Z;
        kit::hub(
            canvas,
            bone.position,
            across,
            FLESH + 0.0005,
            0.0052,
            kit::METAL,
            kit::ALLOY,
        );
    }
}

/// Palm side of the hand laid flat with every patch, and the grip over time.
fn sheet(scene: &Scenario) -> Panel {
    const SCALE: f64 = 2560.0;
    let mut sheet = Sheet::default();
    let whole = Area(0, 0, 916, 640);
    let spot = |u: f64, v: f64| (330.0 + SCALE * u, 622.0 - SCALE * v);
    let [x, z] = [PALM_HALF.x + 0.004, PALM_HALF.z + 0.002];
    for k in 0..=10 {
        let v = PALM_AT.x - x + 0.012 + (2.0 * x - 0.024) * f64::from(k) / 10.0;
        sheet.line(
            whole,
            spot(0.012 - z, v),
            spot(z - 0.012, v),
            0.024 * SCALE,
            SKIN,
        );
    }
    let brain = &scene.brain;
    for f in 0..FINGERS {
        let (start, way) = lane(f);
        let point = |s: f64| spot(start[0] + way[0] * s, start[1] + way[1] * s);
        let total: f64 = brain.fingers()[f].hinges.iter().map(|h| h.length).sum();
        let root = point(if f == THUMB { -0.012 } else { -0.006 });
        let wide = 2.3 * FLESH * SCALE;
        let near = point(0.45 * total);
        sheet.line(whole, near, point(total), wide + 7.0, TINTS[f]);
        sheet.line(whole, root, point(total), wide, SKIN);
        let (tx, ty) = point(total + 0.018);
        let press: f64 = brain
            .patches()
            .iter()
            .zip(&scene.shown)
            .filter(|(patch, _)| patch.bone.is_some_and(|(finger, _)| finger == f))
            .map(|(_, press)| press)
            .sum();
        let (dx, dy) = if f == THUMB { (4, 0) } else { (28, 28) };
        let (px, py) = (
            (tx as usize).saturating_sub(dx),
            (ty as usize).saturating_sub(dy),
        );
        let colour = if press > 0.0 { palette::AMBER } else { FAINT };
        sheet.text(px, py, format!("{} N", newtons(press).trim()), colour);
    }
    for (patch, &press) in scene.brain.patches().iter().zip(&scene.shown) {
        let p = spot(patch.flat[0], patch.flat[1]);
        let colour = force_colour(DARK, press);
        sheet.line(whole, p, p, 2.0 * patch.size * SCALE, colour);
    }
    sheet.text(8, 6, "palm side, laid flat", tone::INK);
    sheet.text(690, 516, "force on a patch", tone::INK);
    sheet.line(whole, (696.0, 560.0), (866.0, 560.0), 32.0, SKIN);
    for k in 0..6 {
        let force = BRIGHT * f64::from(k) / 5.0;
        let x = 696.0 + 34.0 * f64::from(k);
        let colour = force_colour(DARK, force);
        sheet.line(whole, (x, 560.0), (x, 560.0), 20.0, colour);
    }
    sheet.text(690, 580, "0", tone::INK);
    sheet.text(836, 580, format!("{BRIGHT} N"), tone::INK);

    let area = Area(62, 688, 836, 226);
    let top = 30.0;
    let axes = Axes {
        x: (0.0, SPEC.seconds),
        y: (0.0, top),
        x_ticks: &[0.0, 5.0, 10.0, 15.0, 20.0],
        y_ticks: &[0.0, 10.0, 20.0, 30.0],
    };
    let map = sheet.axes(area, &axes);
    if let Some(from) = scene.weight_since {
        let least = scene.least(1);
        let mut t = from;
        while t < SPEC.seconds {
            let end = (t + 0.12).min(SPEC.seconds);
            sheet.curve(area, &map, [(t, least), (end, least)], 2.5, palette::ROSE);
            t += 0.3;
        }
    }
    for &t in &scene.slip_marks {
        let mark = [(t, 0.0), (t, 0.1 * top)];
        sheet.curve(area, &map, mark, 3.0, palette::CORAL);
    }
    let load = scene.history.iter().map(|h| (h.0, h.2));
    sheet.curve(area, &map, load, 2.5, palette::TEAL);
    let grip = scene.history.iter().map(|h| (h.0, h.1));
    sheet.curve(area, &map, grip, 2.5, palette::AMBER);
    sheet.text(62, 658, "grip (N)", palette::AMBER);
    sheet.text(170, 658, "weight felt (N)", palette::TEAL);
    sheet.text(350, 658, "least grip that holds the steel", palette::ROSE);
    sheet.text(680, 658, "| slip felt", palette::CORAL);
    sheet.into_panel(format!("{} touch sensors", scene.shown.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_panel_line_is_longer_than_the_room_kept_for_it() {
        let mut stages = vec![
            Stage::Show,
            Stage::Over,
            Stage::Down,
            Stage::Close,
            Stage::Squeeze,
            Stage::Lift,
            Stage::Weigh,
            Stage::Carry,
            Stage::Lower,
            Stage::Release,
            Stage::Away,
            Stage::Rest,
        ];
        stages.extend((0..FINGERS).flat_map(|k| [Stage::Turn(k), Stage::Regrasp(k)]));
        for stage in stages {
            for (slipping, slow) in [(false, false), (false, true), (true, false), (true, true)] {
                for thing in ["knob", "weight"] {
                    let line = doing(stage, thing, slipping, slow);
                    assert!(line.len() <= LONGEST.len(), "{line}");
                }
            }
        }
        assert!("weight felt  ".len() + newtons(99.9).len() + 2 <= LONGEST.len());
    }
}
