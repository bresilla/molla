use crate::harness::prelude::*;
use crate::harness::tracked::{self, CoulombTrack, Tracked, TrackedSpec};
use molla_solvers::tracked::TrackedInput;
use molla_vehicle::Gear;

pub const SPEC: Spec = Spec {
    name: "tracked_skid_steer",
    about: "A 5 tonne dozer turns on the spot, then drives a tight circle on its tracks.",
    look_for: "the dozer turns half round on the spot without its centre moving, then shifts into gear and drives a tight circle; the inner track pushes backwards against the ground while the outer track drives, and the prints show both tracks sliding sideways.",
    view: View::Fixed(camera([0.0, 0.0, 0.0], 8.2, 2.2, 0.45)),
    seconds: 16.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const SUBSTEPS: usize = 4;
const PIVOT_END: f64 = 6.0;
const PIVOT_TURN: f64 = 4.0;
const CIRCLE_TURN: f64 = 2.5;
const PIVOT_WINDOW: [f64; 2] = [2.0, PIVOT_END];
const CIRCLE_WINDOW: [f64; 2] = [11.0, 16.0];

#[derive(Default)]
struct Window {
    planar: [f64; 3],
    spin: [f64; 2],
    height: f64,
    samples: f64,
}

impl Window {
    fn add(&mut self, machine: &Tracked, world: &RigidWorld) {
        for (sum, value) in self.planar.iter_mut().zip(machine.planar(world)) {
            *sum += value;
        }
        for (sum, r) in self.spin.iter_mut().zip(machine.vehicle.readout()) {
            *sum += r.spin;
        }
        self.height += machine.pose(world).position.y;
        self.samples += 1.0;
    }

    fn planar(&self) -> [f64; 3] {
        self.planar.map(|v| v / self.samples.max(1.0))
    }

    /// Measured over closed-form yaw rate and path radius.
    fn ratios(&self, spec: &TrackedSpec) -> (f64, f64) {
        if self.samples == 0.0 {
            return (0.0, 0.0);
        }
        let n = self.samples;
        let track = CoulombTrack {
            spec,
            belt: self.spin.map(|w| w / n * spec.pitch_radius),
            height: self.height / n,
        };
        let [v, u, w] = self.planar();
        let [cv, cu, cw] = track.solve([v, u, w]);
        let radius = |v: f64, u: f64, w: f64| v.hypot(u) / w.abs().max(1e-9);
        (w / cw, radius(v, u, w) / radius(cv, cu, cw))
    }
}

struct SkidSteer {
    world: RigidWorld,
    dozer: Tracked,
    prints: Vec<Vec3>,
    time: f64,
    pivot_start: Vec3,
    drift: f64,
    pivot: Window,
    circle: Window,
    lowest_up: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 1.0)?;
    let mut dozer = tracked::build(
        &mut world,
        TrackedSpec::default(),
        Vec3::ZERO,
        Gear::Neutral,
    )?;
    for _ in 0..60 {
        dozer
            .vehicle
            .step(&mut world, TrackedInput::default(), 1.0 / 120.0)?;
    }
    let pivot_start = dozer.pose(&world).position;
    Ok(Box::new(SkidSteer {
        world,
        dozer,
        prints: Vec::new(),
        time: 0.0,
        pivot_start,
        drift: 0.0,
        pivot: Window::default(),
        circle: Window::default(),
        lowest_up: 1.0,
    }))
}

impl SkidSteer {
    fn input(&mut self) -> TrackedInput {
        let power = self.dozer.vehicle.powertrain.as_mut();
        if self.time < PIVOT_END {
            return TrackedInput {
                throttle: 0.0,
                turn: PIVOT_TURN,
            };
        }
        if let Some(p) = power {
            p.state.gear = Gear::Forward(2);
        }
        TrackedInput {
            throttle: 0.1,
            turn: CIRCLE_TURN,
        }
    }
}

impl Scene for SkidSteer {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        for _ in 0..SUBSTEPS {
            let input = self.input();
            self.dozer.vehicle.step(&mut self.world, input, h)?;
            self.time += h;
            let pose = self.dozer.pose(&self.world);
            if self.time < PIVOT_END {
                let moved = (pose.position - self.pivot_start).with_y(0.0);
                self.drift = self.drift.max(moved.length());
            }
            for (window, range) in [
                (&mut self.pivot, PIVOT_WINDOW),
                (&mut self.circle, CIRCLE_WINDOW),
            ] {
                if (range[0]..range[1]).contains(&self.time) {
                    window.add(&self.dozer, &self.world);
                }
            }
            self.lowest_up = self.lowest_up.min((pose.rotation * Vec3::Y).y);
        }
        self.prints.extend(self.dozer.footprint(&self.world));
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let centre = self.dozer.pose(&self.world).position;
        canvas.focus = Some(Vec3::new(centre.x, 0.5, centre.z));
        for &p in &self.prints {
            let half = 0.12;
            canvas.quad(
                [
                    p + Vec3::new(-half, 0.0, -half),
                    p + Vec3::new(half, 0.0, -half),
                    p + Vec3::new(half, 0.0, half),
                    p + Vec3::new(-half, 0.0, half),
                ],
                p - Vec3::Y,
                palette::mix(palette::GRAPHITE, palette::STEEL, 0.25),
            );
        }
        canvas.hero(|canvas| self.dozer.draw(&self.world, canvas, palette::AMBER));
        let [v, u, w] = self.dozer.planar(&self.world);
        let r = self.dozer.vehicle.readout();
        let pitch = self.dozer.spec.pitch_radius;
        let phase = if self.time < PIVOT_END {
            "turning on the spot"
        } else {
            "driving a circle in second gear"
        };
        canvas.text(format!(
            "{phase}   speed {:5.2} m/s   turning {:5.1} deg/s   circle radius {:6.2} m",
            v.hypot(u),
            w.to_degrees(),
            v.hypot(u) / w.abs().max(1e-9)
        ));
        canvas.text(format!(
            "left track {:5.2} m/s, {:6.0} N m   right track {:5.2} m/s, {:6.0} N m",
            r[0].spin * pitch,
            r[0].torque,
            r[1].spin * pitch,
            r[1].torque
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
        let spec = &self.dozer.spec;
        let (pivot_rate, _) = self.pivot.ratios(spec);
        let (circle_rate, circle_radius) = self.circle.ratios(spec);
        vec![
            Check::at_most("pivot drift of the centre", self.drift, 0.02, "m"),
            Check::at_least("pivot yaw rate / Coulomb track", pivot_rate, 0.99, ""),
            Check::at_most(
                "pivot yaw rate / Coulomb track (upper)",
                pivot_rate,
                1.01,
                "",
            ),
            Check::at_least("circle yaw rate / Coulomb track", circle_rate, 0.98, ""),
            Check::at_most(
                "circle yaw rate / Coulomb track (upper)",
                circle_rate,
                1.02,
                "",
            ),
            Check::at_least("circle radius / Coulomb track", circle_radius, 0.98, ""),
            Check::at_most(
                "circle radius / Coulomb track (upper)",
                circle_radius,
                1.02,
                "",
            ),
            Check::at_least("lowest chassis up.y", self.lowest_up, 0.95, ""),
        ]
    }
}
