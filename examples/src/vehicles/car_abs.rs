use super::car_slalom::car_spec;
use super::tractor_hst::tidy;
use crate::harness::car::{self, Machine, SkidMarks};
use crate::harness::prelude::*;
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::{Abs, MagicFormula, MfCoefficients, TireModel};
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "car_abs",
    about: "Two cars brake hard and swerve: the blue one has anti-lock brakes, the red one does not.",
    look_for: "the car without ABS locks its wheels, lays solid skid marks and barely answers the steering; the ABS car leaves only short marks at brake onset, stops shorter and turns well away while braking.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 9.0, 1.125, 0.5)),
    seconds: 4.8,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const SPEED: f64 = 22.0;
const BRAKE_AT: f64 = 0.6;
const STEER_AT: f64 = 1.2;
const STEER: f64 = 0.12;
const LANE: f64 = 3.5;
const SUBSTEPS: usize = 4;
/// Camera distance added per metre between the two cars.
const SPREAD: f64 = 0.6;

fn mf_tyre(radius: f64, _load: f64) -> Arc<dyn TireModel> {
    Arc::new(MagicFormula::new(
        MfCoefficients::car_205_60r15().scaled(radius, 4000.0),
    ))
}

struct Run {
    car: Machine,
    braked_at: Option<Vec3>,
    stopped_at: Option<Vec3>,
    heading0: Vec3,
    /// Steering sign that turns this car away from the other.
    side: f64,
}

struct Braking {
    world: RigidWorld,
    runs: [Run; 2],
    marks: SkidMarks,
    time: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    car::wheel_ground(&mut world, Vec3::new(300.0, 0.0, 300.0), 1.0, None)?;
    let mut runs = Vec::new();
    for (lane, abs) in [(-LANE, false), (LANE, true)] {
        let mut car = car::build(&mut world, car_spec(mf_tyre), Vec3::new(-20.0, 0.0, lane))?;
        if abs {
            car.vehicle = car.vehicle.clone().with_abs(Abs::default());
        }
        runs.push(car);
    }
    for car in &mut runs {
        car.settle(&mut world, 0.4)?;
    }
    for car in &runs {
        car.launch(&mut world, SPEED)?;
    }
    let mut runs = runs.into_iter().zip([1.0, -1.0]).map(|(car, side)| Run {
        heading0: car.heading(&world),
        car,
        side,
        braked_at: None,
        stopped_at: None,
    });
    let runs = [runs.next().ok_or("car")?, runs.next().ok_or("car")?];
    Ok(Box::new(Braking {
        world,
        runs,
        marks: SkidMarks::default(),
        time: 0.0,
    }))
}

impl Run {
    fn speed(&self, world: &RigidWorld) -> f64 {
        self.car.velocity(world).linear.with_y(0.0).length()
    }

    fn stopping_distance(&self, world: &RigidWorld) -> f64 {
        let end = self
            .stopped_at
            .unwrap_or_else(|| self.car.pose(world).position);
        self.braked_at
            .map_or(0.0, |b| (end - b).with_y(0.0).length())
    }

    fn heading_change(&self, world: &RigidWorld) -> f64 {
        let h = self.car.heading(world);
        self.side
            * self
                .heading0
                .cross(h)
                .y
                .atan2(self.heading0.dot(h))
                .to_degrees()
    }
}

impl Scene for Braking {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            let steer = if self.time >= STEER_AT { STEER } else { 0.0 };
            for run in &mut self.runs {
                let input = VehicleInput {
                    brake: if self.time >= BRAKE_AT { 1.0 } else { 0.0 },
                    steer: run.side * steer,
                    ..Default::default()
                };
                run.car.vehicle.apply(&mut self.world, input, h)?;
            }
            self.world.step(h)?;
            self.time += h;
            for run in &mut self.runs {
                run.car.track_forces(&self.world, h);
                let at = run.car.pose(&self.world).position;
                if self.time >= BRAKE_AT && run.braked_at.is_none() {
                    run.braked_at = Some(at);
                }
                if run.braked_at.is_some()
                    && run.stopped_at.is_none()
                    && run.speed(&self.world) < 0.1
                {
                    run.stopped_at = Some(at);
                }
            }
        }
        self.marks.record(&self.world, 0.25);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let [red, blue] =
            [&self.runs[0], &self.runs[1]].map(|r| r.car.pose(&self.world).position.with_y(0.0));
        canvas.focus = Some(0.5 * (red + blue));
        if let View::Fixed(view) = SPEC.view {
            canvas.camera = Some(crate::render::draw::Camera {
                distance: view.distance + SPREAD * (red - blue).length(),
                ..view
            });
        }
        for run in &self.runs {
            if let Some(b) = run.braked_at {
                let corner = Vec3::new(0.1, 0.0, 1.2);
                car::paint_strip(canvas, b - corner, b + corner, palette::VIOLET);
            }
        }
        self.marks.draw(canvas, 0.2);
        let colours = [palette::CORAL, palette::SKY];
        for (run, colour) in self.runs.iter().zip(colours) {
            if run.stopped_at.is_some() {
                let spec = &run.car.spec;
                let nose = 0.5 * spec.wheelbase - spec.com_ahead + spec.body_half.x + 0.4;
                let pose = run.car.pose(&self.world);
                let front = pose.transform_point(Vec3::X * nose);
                let across = pose.rotation * Vec3::Z * 1.3;
                car::paint_line(canvas, &[front - across, front + across], 0.2, colour);
            }
            canvas.hero(|canvas| run.car.draw(&self.world, canvas, colour));
            run.car.draw_forces(canvas, 1.0 / 2500.0);
        }
        canvas.text(format!(
            "full brakes at {BRAKE_AT} s, steering {:.0} deg from {STEER_AT} s",
            STEER.to_degrees()
        ));
        for (name, run) in ["red, no anti-lock", "blue, anti-lock  "]
            .iter()
            .zip(&self.runs)
        {
            canvas.text(format!(
                "{name}   {:5.2} m/s   braked over {:5.1} m   turned {:5.1} deg",
                run.speed(&self.world),
                run.stopping_distance(&self.world),
                tidy(run.heading_change(&self.world), 0.1)
            ));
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
        let [locked, abs] = &self.runs;
        let w = &self.world;
        vec![
            Check::at_most(
                "ABS / locked stopping distance",
                abs.stopping_distance(w) / locked.stopping_distance(w).max(1e-9),
                0.95,
                "",
            ),
            Check::at_least(
                "ABS car turn while braking",
                abs.heading_change(w),
                6.0,
                "deg",
            ),
            Check::at_least(
                "ABS / locked car turn while braking",
                abs.heading_change(w) / locked.heading_change(w).abs().max(1e-6),
                2.0,
                "",
            ),
            Check::at_most(
                "speed left at the end",
                locked.speed(w).max(abs.speed(w)),
                0.2,
                "m/s",
            ),
        ]
    }
}
