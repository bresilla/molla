use crate::harness::prelude::*;
use molla_solvers::penalty_contact::ContactForce;

pub const SPEC: Spec = Spec {
    name: "incline_rest",
    about: "A cube and a flat crate dropped spinning onto a 200 m ground box sloped 0.3 rad, contact points drawn.",
    look_for: "both land, settle and hold still; each keeps four corner contacts along one steady normal.",
    view: View::Orbit {
        start: camera([0.0, 2.0, 0.0], 4.6, 0.5, 0.32),
        rate: 0.04,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const SLOPE: f64 = 0.3;
const LIFT: Vec3 = Vec3::new(0.0, 1.5, 0.0);
const GROUND_HALF: Vec3 = Vec3::new(100.0, 0.1, 100.0);
const BOX_HALF: f64 = 0.5;
const CRATE_HALF: Vec3 = Vec3::new(0.3, 0.12, 0.3);
const FRICTION: f64 = 0.6;
const SUBSTEPS: usize = 8;
const DROP: f64 = 0.05;
const TILT: f64 = 0.04;
const SPIN: f64 = 0.6;
const SETTLE: f64 = 2.0;
const DEVELOP: &str = "develop before the witness fix settles this drop the same way; its launch needs planar lever arms";

struct InclineRest {
    world: RigidWorld,
    frame: Quat,
    bodies: Vec<BodyHandle>,
    dropped: Vec<Vec3>,
    settled: Vec<Vec3>,
    time: f64,
    max_rise: f64,
    max_drift: f64,
    max_speed: f64,
    fewest_points: usize,
    max_turn: f64,
    normals: Vec<Vec3>,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let frame = Quat::from_rotation_z(SLOPE);
    let up = frame * Vec3::Y;
    let floor = rigid::fixed(&mut world, Transform::new(LIFT - up * GROUND_HALF.y, frame))?;
    rigid::collider(
        &mut world,
        floor,
        ColliderGeometry::Cuboid {
            half_extents: GROUND_HALF,
        },
        FRICTION,
        0.0,
    )?;
    let mut bodies = Vec::new();
    let mut dropped = Vec::new();
    let mut drop = |world: &mut RigidWorld, at: Vec3, half: Vec3, mass: f64, turn: f64| {
        let at = LIFT + frame * at + up * DROP;
        let rotation =
            Quat::from_axis_angle(frame * Vec3::new(1.0, 0.0, turn).normalize(), TILT) * frame;
        let body = rigid::body(
            world,
            Transform::new(at, rotation),
            mass,
            rigid::box_inertia(mass, half),
        )?;
        rigid::collider(
            world,
            body,
            ColliderGeometry::Cuboid { half_extents: half },
            FRICTION,
            0.0,
        )?;
        world
            .scene
            .set_body_velocity(body, SpatialVector::new(Vec3::ZERO, up * SPIN * turn))?;
        bodies.push(body);
        dropped.push(at);
        Result::Ok(())
    };
    drop(
        &mut world,
        Vec3::new(0.0, BOX_HALF, -0.6),
        Vec3::splat(BOX_HALF),
        2.0,
        1.0,
    )?;
    drop(
        &mut world,
        Vec3::new(0.0, CRATE_HALF.y, 0.8),
        CRATE_HALF,
        4.0,
        -1.0,
    )?;
    Ok(Box::new(InclineRest {
        world,
        frame,
        bodies,
        dropped,
        settled: Vec::new(),
        time: 0.0,
        max_rise: f64::NEG_INFINITY,
        max_drift: 0.0,
        max_speed: 0.0,
        fewest_points: usize::MAX,
        max_turn: 0.0,
        normals: Vec::new(),
    }))
}

impl InclineRest {
    fn position(&self, i: usize) -> Vec3 {
        self.world
            .scene
            .body_pose(self.bodies[i])
            .map_or(Vec3::NAN, |p| p.position)
    }

    fn speed(&self, i: usize) -> f64 {
        self.world
            .scene
            .body_velocity(self.bodies[i])
            .map_or(f64::NAN, |v| v.linear.length())
    }

    /// Contact points of each pair in the last substep.
    fn last_points(&self) -> Vec<Vec<ContactForce>> {
        let substeps = self.world.solver.substeps.max(1);
        self.world
            .contact_pairs()
            .into_iter()
            .map(|p| {
                let keep = p.points.len() / substeps;
                p.points[p.points.len() - keep..].to_vec()
            })
            .collect()
    }
}

impl Scene for InclineRest {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..SUBSTEPS {
            self.world.step(dt / SUBSTEPS as f64)?;
        }
        self.time += dt;
        let up = self.frame * Vec3::Y;
        for i in 0..self.bodies.len() {
            let rise = (self.position(i) - self.dropped[i]).dot(up);
            self.max_rise = self.max_rise.max(rise);
        }
        let pairs = self.last_points();
        let normals: Vec<Vec3> = pairs
            .iter()
            .filter_map(|p| p.first())
            .map(|c| c.normal)
            .collect();
        if self.time > SETTLE {
            if self.settled.is_empty() {
                self.settled = (0..self.bodies.len()).map(|i| self.position(i)).collect();
            }
            for i in 0..self.bodies.len() {
                let drift = (self.position(i) - self.settled[i]).length();
                self.max_drift = self.max_drift.max(drift);
                self.max_speed = self.max_speed.max(self.speed(i));
            }
            let fewest = pairs.iter().map(Vec::len).min().unwrap_or(0);
            self.fewest_points = self.fewest_points.min(fewest);
            if normals.len() == self.normals.len() {
                for (n, m) in normals.iter().zip(&self.normals) {
                    self.max_turn = self.max_turn.max(n.dot(*m).clamp(-1.0, 1.0).acos());
                }
            }
        }
        self.normals = normals;
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let (u, w) = (self.frame * Vec3::X, Vec3::Z);
        let patch =
            [(-3.0, -2.5), (3.0, -2.5), (3.0, 2.5), (-3.0, 2.5)].map(|(x, z)| LIFT + u * x + w * z);
        canvas.quad(
            patch,
            LIFT - self.frame * Vec3::Y,
            palette::mix(palette::SAND, Color32::GRAY, 0.5),
        );
        rigid::draw_colliders(&self.world, canvas, |b| {
            let found = self.bodies.iter().position(|&x| x == b)?;
            Some(if found == 0 {
                palette::STEEL
            } else {
                palette::SKY
            })
        });
        let pairs = self.last_points();
        for pair in &pairs {
            for point in pair {
                canvas.ball(point.point, 0.06, palette::CORAL);
                canvas.polyline(
                    &[point.point, point.point + point.normal * 0.3],
                    0.018,
                    palette::AMBER,
                );
            }
        }
        let counts: Vec<String> = pairs.iter().map(|p| p.len().to_string()).collect();
        canvas.text("ground box 200 m x 0.2 m x 200 m, sloped 0.3 rad; dropped 5 cm, spinning");
        canvas.text(format!("points per pair  {}", counts.join(" ")));
        if self.time > SETTLE {
            canvas.text(format!(
                "after settling   drift {:.3} mm, normal turn {:.1e} rad",
                self.max_drift * 1e3,
                self.max_turn
            ));
        }
        canvas.text(DEVELOP);
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_most(
                "highest rise above the drop",
                self.max_rise * 1e3,
                1.0,
                "mm",
            ),
            Check::at_most("drift after settling", self.max_drift * 1e3, 1.0, "mm"),
            Check::at_most("speed after settling", self.max_speed * 1e3, 1.0, "mm/s"),
            Check::at_least(
                "fewest points in a face pair after settling",
                self.fewest_points as f64,
                4.0,
                "",
            ),
            Check::at_most(
                "normal turn in a frame after settling",
                self.max_turn,
                1e-6,
                "rad",
            ),
        ]
    }
}
