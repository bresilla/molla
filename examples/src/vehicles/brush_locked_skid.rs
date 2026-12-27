use super::car_slalom::car_spec;
use crate::harness::car::{self, Machine, SkidMarks};
use crate::harness::prelude::*;
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::{BrushTire, TireModel};
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "brush_locked_skid",
    about: "A car slides diagonally to a stop with all four wheels locked.",
    look_for: "in slow motion x3, every force arrow points straight back along the sliding path of its own tyre, though the tyres are stiffer along than across, and the car stops in v^2 / (2 mu g) with mu 1.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 5.4, 2.0, 0.46)),
    seconds: 2.2 * SLOW,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const SUBSTEPS: usize = 4;
/// Slow motion: video seconds per simulated second.
const SLOW: f64 = 3.0;
const SPEED: f64 = 15.0;
const SIDESLIP: f64 = 20.0;
const FAST: f64 = 2.0;

fn brush(radius: f64, load: f64) -> Arc<dyn TireModel> {
    Arc::new(BrushTire::from_slip_stiffness(
        radius,
        load,
        0.09 * radius,
        10.0,
        8.0,
        1.0,
    ))
}

struct Skid {
    world: RigidWorld,
    car: Machine,
    marks: SkidMarks,
    start: Vec3,
    worst_angle: f64,
    worst_grip: f64,
    lowest_up: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    car::wheel_ground(&mut world, Vec3::new(200.0, 0.0, 200.0), 1.0, None)?;
    let mut car = car::build(&mut world, car_spec(brush), Vec3::new(-20.0, 0.0, -4.0))?;
    car.settle(&mut world, 0.5)?;
    let v = Vec3::new(
        SIDESLIP.to_radians().cos(),
        0.0,
        SIDESLIP.to_radians().sin(),
    ) * SPEED;
    let bodies = [car.chassis]
        .into_iter()
        .chain(car.knuckles.iter().copied())
        .chain(car.vehicle.wheels.iter().map(|w| w.body));
    for b in bodies {
        world
            .scene
            .set_body_velocity(b, SpatialVector::new(v, Vec3::ZERO))?;
    }
    let start = car.pose(&world).position;
    Ok(Box::new(Skid {
        world,
        car,
        marks: SkidMarks::default(),
        start,
        worst_angle: 0.0,
        worst_grip: 0.0,
        lowest_up: 1.0,
    }))
}

impl Skid {
    /// Largest angle between a tyre's ground force and the reverse of its contact
    /// sliding velocity, and largest departure of the force from mu Fz.
    fn force_alignment(&self) -> Result<[f64; 2]> {
        let mut worst = [0.0f64; 2];
        for s in self.world.wheels.samples(&self.world.scene) {
            let o = &s.output;
            if !o.in_contact || s.dt <= 0.0 || o.fz <= 0.0 {
                continue;
            }
            let pose = self.world.scene.body_pose(s.wheel)?;
            let twist = self.world.scene.body_velocity(s.wheel)?;
            let sliding = twist.linear + twist.angular.cross(o.contact_point - pose.position);
            let sliding = sliding - o.normal * sliding.dot(o.normal);
            if sliding.length() < FAST {
                continue;
            }
            let force = o.force - o.normal * o.force.dot(o.normal);
            let angle = (-force).angle_between(sliding).to_degrees();
            worst[0] = worst[0].max(angle);
            worst[1] = worst[1].max((force.length() / o.fz - 1.0).abs());
        }
        Ok(worst)
    }
}

impl Scene for Skid {
    fn slowdown(&self) -> f64 {
        SLOW
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        let input = VehicleInput {
            brake: 1.0,
            ..Default::default()
        };
        for _ in 0..SUBSTEPS {
            self.car.vehicle.step(&mut self.world, input, h)?;
            self.car.track_forces(&self.world, h * SLOW);
        }
        self.marks.record(&self.world, 0.07);
        let [angle, grip] = self.force_alignment()?;
        self.worst_angle = self.worst_angle.max(angle);
        self.worst_grip = self.worst_grip.max(grip);
        let pose = self.car.pose(&self.world);
        self.lowest_up = self.lowest_up.min((pose.rotation * Vec3::Y).y);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let at = self.car.pose(&self.world).position;
        canvas.focus = Some(at.with_y(0.6));
        let path = [
            self.start.with_y(0.01),
            self.start.with_y(0.01)
                + Vec3::new(
                    SIDESLIP.to_radians().cos(),
                    0.0,
                    SIDESLIP.to_radians().sin(),
                ) * 14.0,
        ];
        car::paint_line(canvas, &path, 0.12, palette::SKY);
        self.marks.draw(canvas, 0.2);
        canvas.hero(|canvas| self.car.draw(&self.world, canvas, palette::AMBER));
        self.car.draw_forces(canvas, 1.0 / 2500.0);
        let v = self.car.velocity(&self.world);
        let travelled = (at - self.start).with_y(0.0).length();
        canvas.text(format!(
            "slow motion x{SLOW}   {:5.2} m/s",
            v.linear.with_y(0.0).length()
        ));
        canvas.text(format!(
            "slid {travelled:5.2} m, predicted {:5.2} m",
            SPEED * SPEED / (2.0 * 9.81)
        ));
        canvas.text(format!(
            "tyre force off its sliding line, largest {:5.3} deg, predicted 0",
            self.worst_angle
        ));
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
        let speed = self.car.velocity(&self.world).linear.with_y(0.0).length();
        let slid = (self.car.pose(&self.world).position - self.start)
            .with_y(0.0)
            .length();
        let stop = slid / (SPEED * SPEED / (2.0 * 9.81));
        vec![
            Check::at_least("sliding distance / v^2 over 2 mu g", stop, 0.97, ""),
            Check::at_most("sliding distance / v^2 over 2 mu g (upper)", stop, 1.03, ""),
            Check::at_most(
                "tyre force angle to its sliding velocity",
                self.worst_angle,
                0.5,
                "deg",
            ),
            Check::at_most("sliding force / mu Fz departure", self.worst_grip, 0.01, ""),
            Check::at_most("speed left at the end", speed, 0.2, "m/s"),
            Check::at_least("lowest chassis up.y", self.lowest_up, 0.95, ""),
        ]
    }
}
