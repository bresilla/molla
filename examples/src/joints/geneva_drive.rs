use super::gears::{self, Fall, Rope, Shaft, band, disc, drive, ease, prism, teeth};
use crate::harness::prelude::*;
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "geneva_drive",
    about: "The pink crank turns steadily. Its pin lifts both weights step by step; in between, its disc holds them.",
    look_for: "the pin slides into a slot, swings the wheel round by a quarter or a sixth of a turn and leaves; the round disc then fills the hollow of the wheel, so the weight cannot turn it back until the pin returns.",
    view: View::Orbit {
        start: camera([0.13, 0.55, 0.0], 1.9, -0.2, 0.16),
        rate: 0.018,
    },
    seconds: 20.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Distance of the pin from the crank's axis, and its radius (m).
const CRANK: f64 = 0.2;
const PIN: f64 = 0.018;
/// Room on each side of the pin in a slot, and between the disc and the hollows (m).
const ROOM: f64 = 0.0004;
/// Radius of the disc that holds the wheels (m).
const DISC: f64 = 0.155;
/// Facets around the pin and the disc, and along one hollow.
const PIN_SIDES: usize = 24;
const DISC_SIDES: usize = 72;
const HOLLOW_SIDES: usize = 16;
const HALF: f64 = 0.018;
const HEIGHT: f64 = 0.55;
/// Speed of the crank (rad/s), its gain (N m s/rad) and its torque limit (N m).
const SPEED: f64 = TAU / 3.2;
const DRIVE: [f64; 2] = [2000.0, 60.0];
const RAMP: f64 = 1.0;
/// Weight each wheel lifts (kg), half its size (m) and height at the start (m), on a drum (m).
const WEIGHT: f64 = 3.5;
const CUBE: f64 = 0.04;
const LOW: f64 = 0.07;
const DRUM: f64 = 0.03;
const LOAD: Rope = Rope {
    mass: WEIGHT,
    half: Vec3::splat(CUBE),
    drum: DRUM,
};
/// Layer of the drums and weights (m).
const FRONT: f64 = 0.095;
const SUBSTEPS: usize = 16;

struct Wheel {
    slots: usize,
    /// Side of the crank it stands on, and its layer.
    side: f64,
    layer: f64,
    color: Color32,
}

const WHEELS: [Wheel; 2] = [
    Wheel {
        slots: 4,
        side: -1.0,
        layer: 0.03,
        color: palette::TEAL,
    },
    Wheel {
        slots: 6,
        side: 1.0,
        layer: -0.03,
        color: palette::AMBER,
    },
];

impl Wheel {
    /// Half the angle between two slots.
    fn half_step(&self) -> f64 {
        PI / self.slots as f64
    }

    /// Distance between the axes at which the pin enters a slot along its length.
    fn apart(&self) -> f64 {
        CRANK / self.half_step().sin()
    }

    /// Radius of the wheel at the mouths of its slots.
    fn radius(&self) -> f64 {
        CRANK / self.half_step().tan()
    }

    /// Angle of the crank from the line between the axes at which the pin enters or leaves.
    fn reach(&self) -> f64 {
        0.5 * PI - self.half_step()
    }

    /// Half the angle over which the disc is cut away around the pin. It is a little less than
    /// `reach`, which holds the wheel almost until the pin is in the slot.
    fn open(&self) -> f64 {
        self.reach() - 5.0 * PI / 180.0
    }

    /// Whether the disc fills the whole hollow with the crank at `crank`.
    fn filled(&self, crank: f64) -> bool {
        let alpha = crank.rem_euclid(TAU) - PI;
        alpha.abs() >= self.open() + self.hollow()
    }

    fn centre(&self) -> Vec3 {
        Vec3::new(self.side * self.apart(), HEIGHT, 0.0)
    }

    /// Angle the wheel has turned when the crank has turned by `crank` from pointing away from
    /// it, and the distance of the pin from the wheel's axis while it is in a slot.
    fn follow(&self, crank: f64) -> (f64, Option<f64>) {
        let turns = (crank / TAU).floor();
        let alpha = crank - TAU * turns - PI;
        let step = 2.0 * self.half_step();
        if alpha.abs() >= self.reach() {
            let done = turns + if alpha > 0.0 { 1.0 } else { 0.0 };
            return (step * done, None);
        }
        let (along, across) = (self.apart() - CRANK * alpha.cos(), CRANK * alpha.sin());
        let swung = across.atan2(along);
        (step * (turns + 0.5) + swung, Some(along.hypot(across)))
    }

    /// Outline of one lobe between two slots in the plane of the wheel, the middle of the lobe
    /// along +X, cut into convex slices of four corners.
    fn lobe(&self) -> Vec<[[f64; 2]; 4]> {
        let (sin, cos) = self.half_step().sin_cos();
        let wide = PIN + ROOM;
        // Point `along` the slot at +half a step and `off` towards the lobe.
        let at = |along: f64, off: f64| [along * cos + off * sin, along * sin - off * cos];
        let foot = at(self.apart() - CRANK - PIN - 0.004, wide);
        let mouth = at(self.radius(), wide);
        let hollow = DISC + ROOM;
        let edge = self.hollow();
        let arc = (0..=HOLLOW_SIDES).map(|i| {
            let a = edge * (1.0 - 2.0 * i as f64 / HOLLOW_SIDES as f64);
            [self.apart() - hollow * a.cos(), hollow * a.sin()]
        });
        let mirror = |p: [f64; 2]| [p[0], -p[1]];
        let top: Vec<_> = std::iter::once(mouth)
            .chain(arc)
            .chain([mirror(mouth)])
            .collect();
        let slices = top.len() - 1;
        let base = |i: usize| [foot[0], foot[1] * (1.0 - 2.0 * i as f64 / slices as f64)];
        (0..slices)
            .map(|i| [base(i), top[i], top[i + 1], base(i + 1)])
            .collect()
    }

    /// Convex prisms of the whole wheel, a lobe facing the crank.
    fn prisms(&self) -> Vec<Vec<Vec3>> {
        let facing = if self.side > 0.0 { PI } else { 0.0 };
        let lobe = self.lobe();
        (0..self.slots)
            .flat_map(|k| {
                let turn = Quat::from_rotation_z(facing + 2.0 * self.half_step() * k as f64);
                lobe.iter().map(move |slice| {
                    let corners = slice.map(|[x, y]| turn * Vec3::new(x, y, 0.0));
                    slab(&corners, 0.0)
                })
            })
            .collect()
    }

    /// Largest angle the wheel can stand off the closed form while the pin drives it at the
    /// distance `reach`, and while the disc holds it (rad).
    fn drive_limit(&self, reach: f64) -> f64 {
        (ROOM + PIN * (1.0 - (PI / PIN_SIDES as f64).cos()) + spring()) / reach
    }

    /// Half the angle at the crank over which a hollow lies against the disc.
    fn hollow(&self) -> f64 {
        let (apart, wide, radius) = (self.apart(), DISC + ROOM, self.radius());
        let cos = (apart * apart + wide * wide - radius * radius) / (2.0 * apart * wide);
        cos.acos()
    }

    /// Largest angle the disc lets the wheel turn (rad): a turn by `d` moves the hollow by
    /// `apart d` sideways, and its edges meet the disc.
    fn hold_limit(&self) -> f64 {
        let sag = |step: f64| DISC * (1.0 - (0.5 * step).cos());
        let gap = ROOM
            + sag(TAU / DISC_SIDES as f64)
            + sag(2.0 * self.hollow() / HOLLOW_SIDES as f64)
            + spring();
        gap / (self.apart() * self.hollow().sin())
    }

    /// Largest error of the mean torque on the held wheel, from its angular momentum at both ends
    /// of `holds` stretches in `time`: the facets of the disc rock it by half their sag.
    fn carry_limit(&self, holds: usize, time: f64) -> f64 {
        let sag = DISC * (1.0 - (PI / DISC_SIDES as f64).cos());
        let lever = self.apart() * self.hollow().sin();
        let rate = DISC_SIDES as f64 * SPEED * 0.5 * sag / lever;
        let inertia = disc(self.radius(), 2.0 * HALF).1.z + LOAD.inertia().z;
        2.0 * holds as f64 * inertia * rate / time
    }
}

/// Spring travel of one contact point under the largest force on the pin or disc (m), twice
/// the static one. The force carries the weight and speeds the wheel up within half
/// a step to its peak speed, `CRANK / (apart - CRANK)` times the crank's.
fn spring() -> f64 {
    let force = WHEELS.iter().map(|w| {
        let inertia = disc(w.radius(), 2.0 * HALF).1 + LOAD.inertia();
        let near = w.apart() - CRANK;
        let peak = SPEED * CRANK / near;
        (inertia.z * peak * peak / w.half_step() + LOAD.load()) / near
    });
    2.0 * force.fold(0.0, f64::max) / gears::STIFFNESS
}

/// Prism over a flat outline in the layer `z`.
fn slab(outline: &[Vec3], z: f64) -> Vec<Vec3> {
    [z - HALF, z + HALF]
        .iter()
        .flat_map(|&z| outline.iter().map(move |p| p.with_z(z)))
        .collect()
}

/// Sector of the disc in the layer of `wheel`, cut away around the pin, which points along +X.
fn holder(wheel: &Wheel) -> Vec<Vec<Vec3>> {
    let open = wheel.open();
    let sides = ((TAU - 2.0 * open) / TAU * DISC_SIDES as f64).ceil() as usize;
    let at = |i: usize| {
        let a = open + (TAU - 2.0 * open) * i as f64 / sides as f64;
        Vec3::new(a.cos(), a.sin(), 0.0) * DISC
    };
    (0..sides)
        .map(|i| {
            let (a, b) = (at(i), at(i + 1));
            slab(&[a * 0.3, a, b, b * 0.3], wheel.layer)
        })
        .collect()
}

fn pin() -> Vec<Vec3> {
    let outline: Vec<Vec3> = (0..PIN_SIDES)
        .map(|i| {
            let a = TAU * i as f64 / PIN_SIDES as f64;
            Vec3::new(CRANK + PIN * a.cos(), PIN * a.sin(), 0.0)
        })
        .collect();
    let end = 0.03 + HALF + 0.006;
    [-end, end]
        .iter()
        .flat_map(|&z| outline.iter().map(move |p| p.with_z(z)))
        .collect()
}

/// What the disc carried while it filled the hollows of a wheel.
#[derive(Clone, Copy, Default)]
struct Carried {
    /// Torque times time (N m s), and the time (s).
    twist: f64,
    time: f64,
    holds: usize,
    holding: bool,
}

struct GenevaDrive {
    world: RigidWorld,
    crank: Shaft,
    wheels: [Shaft; 2],
    motor: JointHandle,
    weights: [BodyHandle; 2],
    parts: [Vec<Vec<Vec3>>; 3],
    time: f64,
    /// Largest departure of each wheel from the closed form, as a share of its limit, while
    /// driven and while held, and the largest swing while held (rad).
    driven: [f64; 2],
    held: [f64; 2],
    steps: [f64; 2],
    carried: [Carried; 2],
    falls: [Fall; 2],
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let hub = Vec3::Y * HEIGHT;
    let crank = rigid::body(
        &mut world,
        Transform::new(hub, Quat::from_rotation_z(0.5 * PI)),
        3.0,
        Vec3::new(0.03, 0.03, 0.06),
    )?;
    let held: Vec<_> = WHEELS.iter().flat_map(holder).collect();
    let mut solid = held.clone();
    solid.push(pin());
    teeth(&mut world, crank, &solid, 1)?;
    let hinge = |world: &mut RigidWorld, body, at, axis| {
        rigid::joint(world, None, body, JointType::Revolute, at, axis)
    };
    let motor = hinge(&mut world, crank, hub, Vec3::Z)?;
    let mut wheel = |wheel: &Wheel| -> Result<(Shaft, BodyHandle, Vec<Vec<Vec3>>)> {
        let (mass, inertia) = disc(wheel.radius(), 2.0 * HALF);
        let at = wheel.centre() + Vec3::Z * wheel.layer;
        let pose = Transform::from_translation(at);
        let body = rigid::body(&mut world, pose, mass, inertia + LOAD.inertia())?;
        let parts = wheel.prisms();
        teeth(&mut world, body, &parts, 1)?;
        // A wheel turns against the crank and winds its rope up on the left.
        let turn = hinge(&mut world, body, at, Vec3::NEG_Z)?;
        let hung = Vec3::new(at.x - DRUM, LOW, FRONT);
        let weight = LOAD.hang(&mut world, (body, turn), Vec3::NEG_Z, hung, Vec3::Y)?;
        Ok((Shaft::new(&world, body, Vec3::NEG_Z)?, weight, parts))
    };
    let (left, left_weight, left_parts) = wheel(&WHEELS[0])?;
    let (right, right_weight, right_parts) = wheel(&WHEELS[1])?;
    let crank = Shaft::new(&world, crank, Vec3::Z)?;
    Ok(Box::new(GenevaDrive {
        world,
        crank,
        wheels: [left, right],
        motor,
        weights: [left_weight, right_weight],
        parts: [held, left_parts, right_parts],
        time: 0.0,
        driven: [0.0; 2],
        held: [0.0; 2],
        steps: [0.0; 2],
        carried: [Carried::default(); 2],
        falls: [Fall::default(); 2],
    }))
}

impl GenevaDrive {
    /// Turn of the crank from pointing away from wheel `k`; it starts pointing up.
    fn crank_from(&self, k: usize) -> f64 {
        self.crank.angle + if k == 0 { 0.5 * PI } else { 1.5 * PI }
    }

    fn measure(&mut self, h: f64) {
        for (k, wheel) in WHEELS.iter().enumerate() {
            let crank = self.crank_from(k);
            let (wanted, pin) = wheel.follow(crank);
            let (start, _) = wheel.follow(self.crank_from(k) - self.crank.angle);
            let off = (self.wheels[k].angle - (wanted - start)).abs();
            match pin {
                Some(reach) => {
                    let share = off / wheel.drive_limit(reach).max(wheel.hold_limit());
                    self.driven[k] = self.driven[k].max(share);
                }
                None if wheel.filled(self.crank_from(k)) => {
                    self.held[k] = self.held[k].max(off);
                }
                None => {}
            }
            self.steps[k] = self.wheels[k].angle / (2.0 * wheel.half_step());
            let (shaft, at) = (&self.wheels[k], wheel.centre());
            self.falls[k].follow(-DRUM * shaft.rate(&self.world), h);
            // The first turn is left out, in which the weights settle on the disc.
            let carried = &mut self.carried[k];
            let holding = self.crank.angle > TAU && wheel.filled(crank);
            if holding {
                let world = &self.world;
                carried.twist += gears::contact_twist(world, shaft.body, at, Vec3::NEG_Z);
                carried.time += h;
                carried.holds += usize::from(!carried.holding);
            }
            carried.holding = holding;
        }
    }
}

impl Scene for GenevaDrive {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            let speed = SPEED * ease(self.time + h, [0.0, RAMP]);
            drive(&mut self.world, self.motor, speed, DRIVE)?;
            self.world.step(h)?;
            self.time += h;
            self.crank.follow(&self.world)?;
            for wheel in &mut self.wheels {
                wheel.follow(&self.world)?;
            }
            self.measure(h);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let pose = |s: &Shaft| {
            let pose = self.world.scene.body_pose(s.body);
            pose.unwrap_or(Transform::IDENTITY)
        };
        let crank = pose(&self.crank);
        for part in &self.parts[0] {
            prism(canvas, crank, part, palette::ROSE);
        }
        let at = |x: f64, z: f64| crank.transform_point(Vec3::new(x, 0.0, z));
        canvas.cylinder(at(CRANK, -0.054), at(CRANK, 0.054), PIN, palette::IVORY);
        // Arm behind the wheels that carries the pin.
        let back = -0.066;
        canvas.cuboid(
            crank.compose(&Transform::from_translation(Vec3::new(
                0.5 * CRANK,
                0.0,
                back,
            ))),
            Vec3::new(0.5 * CRANK, 0.026, 0.01),
            palette::ROSE,
        );
        canvas.cylinder(
            at(CRANK, back - 0.01),
            at(CRANK, back + 0.01),
            0.032,
            palette::ROSE,
        );
        canvas.cylinder(at(0.0, back - 0.05), at(0.0, 0.06), 0.022, palette::IVORY);
        for (k, wheel) in WHEELS.iter().enumerate() {
            let pose = pose(&self.wheels[k]);
            let per_lobe = self.parts[k + 1].len() / wheel.slots;
            for (i, part) in self.parts[k + 1].iter().enumerate() {
                let color = if i < per_lobe {
                    palette::IVORY
                } else {
                    wheel.color
                };
                prism(canvas, pose, part, color);
            }
            let inner = wheel.apart() - CRANK - PIN - 0.004;
            band(
                canvas,
                pose,
                [0.02, inner],
                [0.0, HALF + 0.001],
                wheel.color,
            );
            let axis = |z: f64| wheel.centre() + Vec3::Z * z;
            canvas.cylinder(axis(-0.12), axis(FRONT + 0.025), 0.018, palette::IVORY);
            let drum = Transform::new(axis(FRONT), pose.rotation);
            band(canvas, drum, [0.017, DRUM], [0.0, 0.02], wheel.color);
            let load = self.world.scene.body_pose(self.weights[k]);
            let load = load.map_or(Vec3::NAN, |p| p.position);
            canvas.cylinder(load, load.with_y(HEIGHT), 0.004, palette::GRAPHITE);
            canvas.cuboid(
                Transform::from_translation(load),
                Vec3::splat(CUBE),
                palette::VIOLET,
            );
        }
        self.draw_stand(canvas);
        let rpm = |s: &Shaft| s.rate(&self.world).abs() * 60.0 / TAU;
        canvas.text(format!("crank        {:4.1} rpm", rpm(&self.crank)));
        for (k, name) in ["quarter turns", "sixth turns  "].iter().enumerate() {
            let steps = self.steps[k] + 0.01;
            canvas.text(format!("{name} {:2.0} done", steps.floor().max(0.0)));
        }
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let degrees = |v: f64| v * 360.0 / TAU;
        let mut checks = Vec::new();
        for (k, wheel) in WHEELS.iter().enumerate() {
            let slots = wheel.slots;
            checks.push(Check::at_most(
                format!("{slots} slots, moving: angle off theory over play"),
                self.driven[k],
                1.0,
                "",
            ));
            checks.push(Check::at_most(
                format!("{slots} slots, held: angle off its step"),
                degrees(self.held[k]),
                degrees(wheel.hold_limit()),
                "deg",
            ));
            let (end, _) = wheel.follow(self.crank_from(k));
            let (start, _) = wheel.follow(self.crank_from(k) - self.crank.angle);
            let wanted = (end - start) / (2.0 * wheel.half_step());
            checks.push(Check::within(
                format!("{slots} slots: steps off the {wanted:.0} of the crank"),
                self.steps[k] - wanted,
                wheel
                    .drive_limit(wheel.apart() - CRANK)
                    .max(wheel.hold_limit())
                    / (2.0 * wheel.half_step()),
                "",
            ));
            let carried = self.carried[k];
            checks.push(Check::within(
                format!(
                    "{slots} slots: disc carries, off m g r = {:.3} Nm",
                    LOAD.load()
                ),
                carried.twist / carried.time - LOAD.load(),
                wheel.carry_limit(carried.holds, carried.time),
                "Nm",
            ));
            checks.push(self.falls[k].check(&format!("{slots} slots, ")));
        }
        checks.push(Check::at_least(
            "crank turns",
            self.crank.angle / TAU,
            (SPEC.seconds - RAMP) * SPEED / TAU,
            "",
        ));
        checks
    }
}

impl GenevaDrive {
    /// Back board on two feet with the three bearings, and the motor behind the crank.
    fn draw_stand(&self, canvas: &mut Canvas) {
        let [left, right] = [WHEELS[0].centre(), WHEELS[1].centre()];
        let middle = 0.5 * (left.x + right.x);
        canvas.cuboid(
            Transform::from_translation(Vec3::new(middle, HEIGHT, -0.13)),
            Vec3::new(0.5 * (right.x - left.x) + 0.06, 0.05, 0.012),
            palette::STEEL,
        );
        for x in [left.x, right.x] {
            canvas.cuboid(
                Transform::from_translation(Vec3::new(x, 0.5 * HEIGHT, -0.13)),
                Vec3::new(0.035, 0.5 * HEIGHT, 0.012),
                palette::STEEL,
            );
            canvas.cuboid(
                Transform::from_translation(Vec3::new(x, 0.012, -0.1)),
                Vec3::new(0.06, 0.012, 0.12),
                palette::STEEL,
            );
        }
        let axis = |z: f64| Vec3::new(0.0, HEIGHT, z);
        canvas.cylinder(axis(-0.3), axis(-0.142), 0.07, palette::GRAPHITE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pin_enters_along_the_slot() {
        for wheel in &WHEELS {
            let (apart, radius) = (wheel.apart(), wheel.radius());
            assert!((apart * apart - radius * radius - CRANK * CRANK).abs() < 1e-12);
            let at = PI + wheel.reach() * (1.0 - 1e-9);
            let (angle, pin) = wheel.follow(at);
            assert!((pin.unwrap() - radius).abs() < 1e-6);
            assert!((angle - 2.0 * wheel.half_step()).abs() < 1e-6);
            // The wheel stands still as the pin leaves.
            let (before, _) = wheel.follow(at - 1e-4);
            assert!((angle - before).abs() < 1e-7);
        }
    }

    #[test]
    fn one_turn_of_the_crank_is_one_step() {
        for wheel in &WHEELS {
            for turns in [1.0, 3.0] {
                let (angle, pin) = wheel.follow(TAU * turns + 0.1);
                assert!(pin.is_none());
                assert!((angle - turns * 2.0 * wheel.half_step()).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn lobes_are_cut_into_convex_slices() {
        for wheel in &WHEELS {
            for slice in wheel.lobe() {
                let mut signs = Vec::new();
                for i in 0..4 {
                    let [a, b, c] = [0, 1, 2].map(|k| slice[(i + k) % 4]);
                    let (u, v) = ([b[0] - a[0], b[1] - a[1]], [c[0] - b[0], c[1] - b[1]]);
                    signs.push(u[0] * v[1] - u[1] * v[0]);
                }
                assert!(signs.iter().all(|s| *s < 0.0), "{signs:?}");
            }
        }
    }

    #[test]
    fn disc_and_pin_clear_the_wheels_through_a_whole_turn() {
        // A point lies in a prism when it is on the inner side of all four edges.
        let inside = |part: &[Vec3], p: Vec3| {
            let turn = |i: usize| {
                let (a, b) = (part[i], part[(i + 1) % 4]);
                (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)
            };
            let sides = [0, 1, 2, 3].map(turn);
            sides.iter().all(|s| *s > 1e-9) || sides.iter().all(|s| *s < -1e-9)
        };
        for (k, wheel) in WHEELS.iter().enumerate() {
            let mut points: Vec<Vec3> = holder(wheel).concat();
            points.extend(pin());
            let from = if k == 0 { 0.0 } else { PI };
            for degree in 0..360 {
                let crank = degree as f64 * PI / 180.0;
                let (angle, _) = wheel.follow(crank);
                let pose = Transform::new(
                    wheel.centre() - Vec3::Y * HEIGHT,
                    Quat::from_rotation_z(-angle),
                );
                let turned = Quat::from_rotation_z(crank + from);
                for part in wheel.prisms() {
                    let part: Vec<Vec3> = part.iter().map(|&p| pose.transform_point(p)).collect();
                    let hit = points.iter().any(|&p| inside(&part[..4], turned * p));
                    assert!(!hit, "{} slots at {degree}", wheel.slots);
                }
            }
        }
    }

    #[test]
    fn limits_are_far_below_a_step() {
        for wheel in &WHEELS {
            assert!(wheel.hold_limit() < 0.02 * wheel.half_step());
            assert!(wheel.drive_limit(wheel.apart() - CRANK) < 0.02 * wheel.half_step());
        }
        const { assert!(DISC + PIN + ROOM < CRANK) };
    }
}
