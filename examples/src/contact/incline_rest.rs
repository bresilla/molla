use crate::harness::prelude::*;
use molla_solvers::penalty_contact::ContactForce;

pub const SPEC: Spec = Spec {
    name: "incline_rest",
    about: "A cube and a flat crate resting on a 200 m ground box sloped 0.3 rad, contact points drawn.",
    look_for: "nothing slides; each box keeps four contact points on its corners along one steady normal.",
    view: View::Orbit {
        start: camera([0.0, 2.0, 0.0], 5.2, 0.5, 0.32),
        rate: 0.04,
    },
    seconds: 10.0,
    budget: BUDGET,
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
const SETTLE: f64 = 0.5;

struct InclineRest {
    world: RigidWorld,
    frame: Quat,
    bodies: Vec<BodyHandle>,
    start: Vec<Vec3>,
    time: f64,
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
    let mut start = Vec::new();
    let mut place = |world: &mut RigidWorld, at: Vec3, half: Vec3, mass: f64| -> Result<()> {
        let body = rigid::body(
            world,
            Transform::new(at, frame),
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
        bodies.push(body);
        start.push(at);
        Ok(())
    };
    place(
        &mut world,
        LIFT + frame * Vec3::new(0.0, BOX_HALF, -0.6),
        Vec3::splat(BOX_HALF),
        2.0,
    )?;
    place(
        &mut world,
        LIFT + frame * Vec3::new(0.0, CRATE_HALF.y, 0.8),
        CRATE_HALF,
        4.0,
    )?;
    Ok(Box::new(InclineRest {
        world,
        frame,
        bodies,
        start,
        time: 0.0,
        max_drift: 0.0,
        max_speed: 0.0,
        fewest_points: usize::MAX,
        max_turn: 0.0,
        normals: Vec::new(),
    }))
}

impl InclineRest {
    fn drift(&self, i: usize) -> f64 {
        self.world
            .scene
            .body_pose(self.bodies[i])
            .map_or(f64::NAN, |p| (p.position - self.start[i]).length())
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
        for i in 0..self.bodies.len() {
            self.max_drift = self.max_drift.max(self.drift(i));
        }
        let pairs = self.last_points();
        let normals: Vec<Vec3> = pairs
            .iter()
            .filter_map(|p| p.first())
            .map(|c| c.normal)
            .collect();
        if self.time > SETTLE {
            for i in 0..self.bodies.len() {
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
                palette::SAND
            } else {
                palette::mix(palette::SAND, palette::CORAL, 0.5)
            })
        });
        let pairs = self.last_points();
        for pair in &pairs {
            for point in pair {
                canvas.ball(point.point, 0.035, palette::CORAL);
                canvas.polyline(
                    &[point.point, point.point + point.normal * 0.25],
                    0.008,
                    palette::CORAL,
                );
            }
        }
        let counts: Vec<String> = pairs.iter().map(|p| p.len().to_string()).collect();
        canvas.text("ground box 200 m x 0.2 m x 200 m, sloped 0.3 rad");
        canvas.text(format!("largest drift   {:8.3} mm", self.max_drift * 1e3));
        canvas.text(format!("points per pair {}", counts.join(" ")));
        canvas.text(format!("normal turn     {:8.2e} rad", self.max_turn));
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
            Check::at_most("largest drift", self.max_drift * 1e3, 1.0, "mm"),
            Check::at_most(
                "largest speed after settling",
                self.max_speed * 1e3,
                1.0,
                "mm/s",
            ),
            Check::at_least(
                "fewest points in a face pair",
                self.fewest_points as f64,
                4.0,
                "",
            ),
            Check::at_most("largest normal turn in a frame", self.max_turn, 1e-6, "rad"),
        ]
    }
}
