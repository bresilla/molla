use crate::harness::prelude::*;

pub const SPEC: Spec = Spec {
    name: "box_pyramid",
    about: "Pyramid of 55 wooden boxes (rows of 10 down to 1) resting on the ground.",
    look_for: "nothing should move: the stack stays put, no jitter, no creep, no sinking.",
    view: View::Orbit {
        start: camera([0.0, 1.45, 0.0], 6.6, 0.42, 0.20),
        rate: 0.03,
    },
    seconds: 10.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const HALF: f64 = 0.15;
const PITCH: f64 = 0.31;
const ROWS: usize = 10;
const DENSITY: f64 = 500.0;
const SUBSTEPS: usize = 8;

struct Pyramid {
    world: RigidWorld,
    boxes: Vec<BodyHandle>,
    start: Vec<Vec3>,
    top_drift: f64,
    max_drift: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.6)?;
    let mass = DENSITY * (2.0 * HALF).powi(3);
    let half = Vec3::splat(HALF);
    let mut boxes = Vec::new();
    let mut start = Vec::new();
    for row in 0..ROWS {
        let count = ROWS - row;
        for i in 0..count {
            let x = (i as f64 - (count - 1) as f64 * 0.5) * PITCH;
            let at = Vec3::new(x, HALF + row as f64 * 2.0 * HALF, 0.0);
            let b = rigid::body(
                &mut world,
                Transform::from_translation(at),
                mass,
                rigid::box_inertia(mass, half),
            )?;
            rigid::collider(
                &mut world,
                b,
                ColliderGeometry::Cuboid { half_extents: half },
                0.6,
                0.0,
            )?;
            boxes.push(b);
            start.push(at);
        }
    }
    Ok(Box::new(Pyramid {
        world,
        boxes,
        start,
        top_drift: 0.0,
        max_drift: 0.0,
    }))
}

impl Pyramid {
    fn drift(&self, i: usize) -> f64 {
        self.world
            .scene
            .body_pose(self.boxes[i])
            .map_or(f64::NAN, |p| (p.position - self.start[i]).length())
    }
}

impl Scene for Pyramid {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..SUBSTEPS {
            self.world.step(dt / SUBSTEPS as f64)?;
        }
        let top = self.boxes.len() - 1;
        self.top_drift = self.top_drift.max(self.drift(top));
        for i in 0..self.boxes.len() {
            self.max_drift = self.max_drift.max(self.drift(i));
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let order: Vec<usize> = (0..ROWS)
            .flat_map(|row| std::iter::repeat_n(row, ROWS - row))
            .collect();
        rigid::draw_colliders(&self.world, canvas, |b| {
            let found = self.boxes.iter().position(|&x| x == b)?;
            let shade = order[found] as f64 / (ROWS - 1) as f64;
            Some(palette::mix(palette::SAND, palette::CORAL, shade))
        });
        let top = self.boxes.len() - 1;
        canvas.text(format!("top box drift  {:8.3} mm", self.drift(top) * 1e3));
        canvas.text(format!("max box drift  {:8.3} mm", self.max_drift * 1e3));
        canvas.text(format!("boxes          {:8}", self.boxes.len()));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total: rigid::energy(&self.world, &self.boxes)?,
                scale: self.boxes.len() as f64 * DENSITY * (2.0 * HALF).powi(3) * 9.81 * 2.0 * HALF,
            }),
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_most("top box drift", self.top_drift * 1e3, 10.0, "mm"),
            Check::at_most("largest box drift", self.max_drift * 1e3, 10.0, "mm"),
        ]
    }
}
