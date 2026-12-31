//! What is only drawn: posts that carry the parts, battery, motor and cables, and the camera's
//! journey along the chain.

use super::banner::Solid;
use super::{AXLE, BOX, HALF_DEPTH, PIVOT, TANK};
use crate::harness::follow::Film;
use crate::harness::prelude::*;
use crate::render::draw::Camera;

/// Views in the order of the chain, the first and last of them wide.
const VIEWS: [Camera; 7] = [
    WIDE,
    camera([-2.35, 1.72, 0.0], 2.0, 0.35, 0.16),
    camera([-0.85, 1.22, 0.0], 2.1, 0.20, 0.10),
    camera([0.70, 0.78, 0.0], 1.75, 0.22, 0.14),
    camera([1.22, 0.45, -0.1], 1.15, 0.45, 0.10),
    camera([1.85, 1.05, 0.0], 3.0, 0.20, 0.06),
    WIDE,
];
pub const WIDE: Camera = camera([-0.62, 0.98, 0.0], 4.95, 0.12, 0.08);
/// Middle of the battery.
const BATTERY: Vec3 = Vec3::new(1.62, 0.07, -0.10);
const CABLE: f64 = 0.009;

/// Camera that passes on to the next view as soon as the chain gets there.
#[derive(Default)]
pub struct Journey {
    film: Film,
    pub now: Option<Camera>,
}

impl Journey {
    /// Passes `dt` of video on the way to view `number`.
    pub fn step(&mut self, number: usize, dt: f64) {
        let number = number.min(VIEWS.len() - 1);
        self.now = Some(self.film.step(number as u32, VIEWS[number], dt));
    }
}

/// Posts and brackets behind the machine.
pub fn draw_posts(canvas: &mut Canvas) {
    let back = -HALF_DEPTH - 0.03;
    let mut post = |x: f64, top: f64, z: f64| {
        canvas.cylinder(
            Vec3::new(x, 0.0, z),
            Vec3::new(x, top, z),
            0.014,
            palette::STEEL,
        );
    };
    let middle = 0.5 * (BOX[0] + BOX[1]);
    for (x, top) in [(-3.55, 1.80), (-3.0, 1.66), (-1.78, 1.66), (middle, 1.89)] {
        post(x, top, back);
    }
    post(0.5 * (TANK[0] + 0.25), 1.2, back - 0.01);
    let beams = [
        (Vec3::new(-3.55, 1.80, 0.0), back),
        (Vec3::new(-3.0, 1.655, 0.0), back),
        (Vec3::new(-1.78, 1.655, 0.0), back),
        (Vec3::new(middle, 1.86, 0.0), back),
        (Vec3::new(middle, 1.42, -HALF_DEPTH), back),
        (Vec3::new(-0.86, 1.56, 0.0), back),
    ];
    for (at, z) in beams {
        canvas.cylinder(at, at.with_z(z), 0.01, palette::STEEL);
    }
    let pawl = Vec3::new(-0.86, 1.56, back);
    canvas.cylinder(pawl, Vec3::new(middle, 1.56, back), 0.01, palette::STEEL);
    let axle = AXLE.with_z(-0.23);
    canvas.cylinder(AXLE.with_z(0.09), axle, 0.012, palette::STEEL);
    canvas.cylinder(axle.with_y(0.0), axle, 0.012, palette::STEEL);
    canvas.ball(PIVOT, 0.03, palette::STEEL);
}

/// The wires' ways: from the battery over both `switches` to the motor behind the drum on `drum`,
/// and back.
fn wires([first, second]: [Vec3; 2], drum: Vec3) -> [Vec<Vec3>; 4] {
    let motor = drum - Vec3::Z * 0.20;
    let up = drum.x + 0.03;
    let down = drum.x - 0.03;
    let back = -0.04;
    let left = BATTERY + Vec3::new(-0.035, 0.09, 0.0);
    let right = BATTERY + Vec3::new(0.035, 0.09, 0.0);
    [
        vec![left, left + Vec3::Y * 0.05, first],
        vec![
            first,
            first.with_y(CABLE),
            Vec3::new(first.x, CABLE, -0.24),
            Vec3::new(up, CABLE, -0.24),
            Vec3::new(up, CABLE, back),
            Vec3::new(up, second.y - 0.08, back),
            Vec3::new(second.x, second.y - 0.08, back),
            second,
        ],
        vec![second, second.with_z(motor.z), motor.with_x(up)],
        vec![
            motor.with_x(down),
            Vec3::new(down, drum.y - 0.1, back),
            Vec3::new(down, right.y, back),
            Vec3::new(right.x, right.y + 0.03, back),
            right,
        ],
    ]
}

/// Battery, motor and wires as solids.
pub fn circuit_solids(switches: [Vec3; 2], drum: Vec3) -> Vec<Solid> {
    let mut solids = vec![
        Solid::Block {
            pose: Transform::from_translation(BATTERY),
            half: Vec3::new(0.07, 0.07, 0.05),
        },
        Solid::Rod {
            ends: [drum - Vec3::Z * 0.06, drum - Vec3::Z * 0.20],
            radius: 0.06,
        },
    ];
    for wire in wires(switches, drum) {
        solids.extend(wire.windows(2).map(|p| Solid::Rod {
            ends: [p[0], p[1]],
            radius: CABLE,
        }));
    }
    solids
}

/// Battery, motor behind the drum on `drum`, and the cables. A cable is bright while current
/// flows.
pub fn draw_circuit(canvas: &mut Canvas, switches: [Vec3; 2], drum: Vec3, live: bool) {
    let color = if live { palette::LIME } else { palette::AMBER };
    let turned = |x: f64| Transform::from_translation(BATTERY + Vec3::X * x);
    canvas.cuboid(turned(0.0), Vec3::new(0.07, 0.07, 0.05), palette::AMBER);
    canvas.cuboid(
        turned(0.0),
        Vec3::new(0.071, 0.025, 0.051),
        palette::GRAPHITE,
    );
    for x in [-0.035, 0.035] {
        let pole = BATTERY + Vec3::new(x, 0.07, 0.0);
        canvas.cylinder(pole, pole + Vec3::Y * 0.02, 0.012, palette::STEEL);
    }
    let motor = [drum - Vec3::Z * 0.06, drum - Vec3::Z * 0.20];
    canvas.cylinder(motor[0], motor[1], 0.06, palette::AMBER);
    canvas.cylinder(
        motor[1],
        motor[1] - Vec3::Z * 0.02,
        0.045,
        palette::GRAPHITE,
    );
    for wire in wires(switches, drum) {
        canvas.polyline(&wire, CABLE, color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::follow::CameraPath;

    /// Camera path of a film at half speed whose views change at these simulated times (s).
    #[test]
    fn the_journey_is_calm_from_the_first_picture_on() {
        let changes = [0.1, 1.77, 5.95, 7.3, 8.72, 13.52];
        let dt = 1.0 / 30.0;
        let path = |first: Camera| {
            let (mut path, mut journey) = (CameraPath::new(dt), Journey::default());
            path.add(&first);
            for frame in 1..840 {
                let time = 0.5 * f64::from(frame) * dt;
                let view = changes.iter().filter(|&&change| time > change).count();
                journey.step(view, dt);
                path.add(&journey.now.unwrap());
            }
            path.report()
        };
        let calm = path(WIDE);
        println!("{calm}");
        assert!(!calm.contains("WARNING"), "{calm}");
        let other = camera([-0.75, 1.0, 0.0], 5.4, 0.12, 0.10);
        assert!(path(other).contains("WARNING"));
    }
}
