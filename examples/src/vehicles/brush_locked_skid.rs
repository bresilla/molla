use super::car_slalom::car_spec;
use crate::harness::car::{self, Machine, SkidMarks};
use crate::harness::prelude::*;
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::{BrushTire, TireModel};
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "brush_locked_skid",
    about: "Car on brush tyres with unequal slip stiffnesses (10 and 8 times the load) sliding on locked wheels at 20 deg sideslip (molla-vehicle BrushTire combined slip, WheelForces).",
    look_for: "every force arrow points straight back along the sliding path of its own tyre, though the tyres are stiffer along than across, and the car stops in v^2 / (2 mu g) with mu 1.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 13.0, 2.0, 0.55)),
    seconds: 6.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const SUBSTEPS: usize = 4;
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
    time: f64,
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
        time: 0.0,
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
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        let input = VehicleInput {
            brake: 1.0,
            ..Default::default()
        };
        for _ in 0..SUBSTEPS {
            self.car.vehicle.step(&mut self.world, input, h)?;
            self.time += h;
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
        let at = self.car.pose(&self.world).position;
        canvas.focus = Some(at.with_y(0.6));
        let tile = 4.0;
        let (i0, j0) = ((at.x / tile).floor() as i64, (at.z / tile).floor() as i64);
        for i in i0 - 8..=i0 + 8 {
            for j in j0 - 6..=j0 + 6 {
                let (x, z) = (i as f64 * tile, j as f64 * tile);
                let shade = if (i + j) % 2 == 0 { 0.62 } else { 0.68 };
                canvas.quad(
                    [
                        Vec3::new(x, 0.0, z),
                        Vec3::new(x + tile, 0.0, z),
                        Vec3::new(x + tile, 0.0, z + tile),
                        Vec3::new(x, 0.0, z + tile),
                    ],
                    Vec3::new(x + 0.5 * tile, -1.0, z + 0.5 * tile),
                    palette::mix(palette::GRAPHITE, palette::STEEL, shade),
                );
            }
        }
        let path = [
            self.start.with_y(0.01),
            self.start.with_y(0.01)
                + Vec3::new(
                    SIDESLIP.to_radians().cos(),
                    0.0,
                    SIDESLIP.to_radians().sin(),
                ) * 14.0,
        ];
        canvas.polyline(
            &path,
            0.03,
            palette::mix(palette::SKY, palette::GRAPHITE, 0.4),
        );
        self.marks.draw(canvas, 0.2);
        self.car.draw(&self.world, canvas, palette::AMBER);
        self.car.draw_forces(&self.world, canvas, 1.0 / 2500.0);
        let v = self.car.velocity(&self.world);
        let travelled = (at - self.start).with_y(0.0).length();
        canvas.text(format!(
            "t {:5.2} s   speed {:5.2} m/s   yaw rate {:5.2} rad/s",
            self.time,
            v.linear.with_y(0.0).length(),
            v.angular.y
        ));
        canvas.text(format!(
            "slid {travelled:5.2} m (v^2 / 2 mu g {:5.2} m)   worst force angle to sliding {:5.3} deg",
            SPEED * SPEED / (2.0 * 9.81),
            self.worst_angle
        ));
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
