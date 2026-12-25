use crate::harness::prelude::*;
use molla_sim::runtime::ColliderDesc;
use molla_solvers::airflow::{
    FlightReference, FlightSegment, MotionLimits, Quadrotor, QuadrotorConfig,
};

pub const SPEC: Spec = Spec {
    name: "quadrotor",
    about: "8 kg quadrotor in a steady breeze: takes off, hovers, then flies a jerk-limited path to a waypoint (rotor thrust and drag).",
    look_for: "a clean climb to the first marker, a steady hover against the wind, a leaning cruise to the second marker and a still hover there.",
    view: View::Orbit {
        start: camera([-0.45, 1.3, 0.0], 6.8, 0.25, 0.20),
        rate: 0.03,
    },
    seconds: 10.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const START: Vec3 = Vec3::new(-1.8, 0.2, 0.6);
const HOVER: Vec3 = Vec3::new(-1.8, 1.5, 0.6);
const WAYPOINT: Vec3 = Vec3::new(0.9, 2.2, -0.4);
const WIND: Vec3 = Vec3::new(1.0, 0.0, 0.4);
const LIFTOFF: f64 = 0.3;
const CRUISE: f64 = 3.3;
const HOLDING: f64 = 9.5;
const DT: f64 = 1.0 / 240.0;

struct Flight {
    drone: Quadrotor,
    climb: FlightSegment,
    cruise: FlightSegment,
    time: f64,
    trail: Vec<Vec3>,
    hover_error: f64,
    hover_altitude: f64,
    tracking: f64,
    final_error: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut drone = Quadrotor::new(START, QuadrotorConfig::default())?;
    let mut floor = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(30.0, 0.1, 30.0),
    });
    floor.pose.position.y = -0.1;
    drone.world.scene.insert_collider(floor)?;
    let limits = MotionLimits {
        speed: 1.2,
        ..MotionLimits::default()
    };
    Ok(Box::new(Flight {
        drone,
        climb: FlightSegment::new(START, HOVER, limits)?,
        cruise: FlightSegment::new(HOVER, WAYPOINT, limits)?,
        time: 0.0,
        trail: Vec::new(),
        hover_error: 0.0,
        hover_altitude: 0.0,
        tracking: 0.0,
        final_error: 0.0,
    }))
}

impl Flight {
    fn reference(&self) -> Result<FlightReference> {
        Ok(if self.time < LIFTOFF {
            FlightReference::hold(START)
        } else if self.time < CRUISE {
            self.climb.sample(self.time - LIFTOFF)?
        } else {
            self.cruise.sample(self.time - CRUISE)?
        })
    }

    fn position(&self) -> Vec3 {
        self.drone.pose().map_or(Vec3::NAN, |p| p.position)
    }
}

impl Scene for Flight {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            let reference = self.reference()?;
            self.drone.track(reference, Vec3::X)?;
            self.drone.step(DT, WIND)?;
            self.time += DT;
            let at = self.position();
            let settled_hover = LIFTOFF + self.climb.duration() + 0.5;
            if self.time > settled_hover && self.time <= CRUISE {
                self.hover_error = self.hover_error.max(at.distance(HOVER));
                self.hover_altitude = self.hover_altitude.max((at.y - HOVER.y).abs());
            }
            if self.time > LIFTOFF {
                self.tracking = self.tracking.max(at.distance(self.reference()?.position));
            }
            if self.time > HOLDING {
                self.final_error = self.final_error.max(at.distance(WAYPOINT));
            }
        }
        self.trail.push(self.position());
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (target, colour) in [(HOVER, palette::SKY), (WAYPOINT, palette::LIME)] {
            canvas.cylinder(
                target.with_y(0.0),
                target.with_y(0.004),
                0.35,
                palette::mix(colour, palette::GRAPHITE, 0.5),
            );
            canvas.cylinder(
                target.with_y(0.0),
                target - Vec3::Y * 0.3,
                0.012,
                palette::mix(colour, palette::GRAPHITE, 0.3),
            );
            canvas.ball(target, 0.06, colour);
        }
        for pair in self.trail.windows(2) {
            canvas.capsule(pair[0], pair[1], 0.012, palette::AMBER);
        }
        let Ok(pose) = self.drone.pose() else { return };
        canvas.cuboid(pose, Vec3::new(0.22, 0.22, 0.2), palette::CORAL);
        if let Ok(rotors) = self.drone.rotor_frames() {
            for rotor in rotors {
                let axis = rotor.rotation * Vec3::X;
                canvas.capsule(pose.position, rotor.position, 0.03, palette::GRAPHITE);
                canvas.cylinder(
                    rotor.position - axis * 0.05,
                    rotor.position + axis * 0.03,
                    0.05,
                    palette::STEEL,
                );
                canvas.cylinder(
                    rotor.position + axis * 0.03,
                    rotor.position + axis * 0.045,
                    self.drone.config.rotor_radius,
                    palette::mix(palette::IVORY, palette::STEEL, 0.4),
                );
            }
        }
        let at = self.position();
        let target = self.reference().map_or(Vec3::NAN, |r| r.position);
        canvas.text(format!("altitude         {:7.3} m", at.y));
        canvas.text(format!(
            "tracking error   {:7.1} mm",
            at.distance(target) * 1e3
        ));
        canvas.text(format!(
            "wind             ({:.1}, {:.1}, {:.1}) m/s",
            WIND.x, WIND.y, WIND.z
        ));
    }

    fn sample(&self) -> Result<Sample> {
        let pose = self.drone.pose()?;
        let velocity = self.drone.velocity()?;
        Ok(Sample {
            finite: pose.position.is_finite() && pose.rotation.is_finite() && velocity.is_finite(),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_most("hover position error", self.hover_error * 1e3, 50.0, "mm"),
            Check::at_most(
                "hover altitude error",
                self.hover_altitude * 1e3,
                30.0,
                "mm",
            ),
            Check::at_most("max tracking error in flight", self.tracking, 0.25, "m"),
            Check::at_most(
                "waypoint hold error in the last 0.5 s",
                self.final_error * 1e3,
                50.0,
                "mm",
            ),
        ]
    }
}
