use crate::harness::prelude::*;
use crate::harness::water::{self, Fluid, Look};
use molla_solvers::box_tank_walls;
use molla_solvers::coupling::SphRigid;

pub const SPEC: Spec = Spec {
    name: "floating_blocks",
    about: "Five blocks drop into a pool, cut open to show how deep each one floats. The heaviest sinks.",
    look_for: "the splash rocks the pool, four blocks bob up and settle each at its own depth, as deep as Archimedes says, and the fifth sinks to the floor.",
    view: View::Orbit {
        start: camera([0.5, 0.2, 0.27], 1.9, 0.12, 0.3),
        rate: -0.022,
    },
    seconds: 9.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const S: f32 = 0.0165;
const TANK: [f32; 3] = [1.24, 0.6, 0.54];
const POOL: f64 = 0.26;
const HALF: Vec3 = Vec3::new(0.075, 0.045, 0.075);
const DENSITY: [f64; 5] = [200.0, 400.0, 600.0, 800.0, 1500.0];
const COLORS: [Color32; 5] = [
    palette::AMBER,
    palette::LIME,
    palette::ROSE,
    palette::TEAL,
    palette::CORAL,
];
const SUBSTEPS: u32 = 32;
/// The water in front of this plane is left out of the picture (m).
const CUT: f64 = 0.22;
/// The drafts are averaged from this time on (s).
const SETTLED: f64 = 7.0;
const LOOK: Look = Look {
    spacing: S as f64,
    min: Vec3::ZERO,
    max: Vec3::new(TANK[0] as f64, TANK[1] as f64, TANK[2] as f64),
    foam: [0.9, 2.2],
};

struct Blocks {
    world: RigidWorld,
    fluid: Fluid,
    coupled: SphRigid,
    time: f64,
    /// Submerged depth of each block, one entry per settled frame (m).
    drafts: Vec<[f64; 5]>,
    leaked: usize,
}

/// Depth a floating block of `density` is submerged to.
fn archimedes(density: f64) -> f64 {
    2.0 * HALF.y * (density / 1000.0).min(1.0)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    water::tank_colliders(&mut world, TANK, 0.4)?;
    let blocks = DENSITY
        .iter()
        .enumerate()
        .map(|(i, &density)| {
            let pose = Transform::new(
                Vec3::new(
                    0.16 + 0.23 * i as f64,
                    POOL + HALF.y + 0.04 + 0.03 * ((3 * i) % 5) as f64,
                    0.27 + if i % 2 == 0 { 0.07 } else { -0.07 },
                ),
                Quat::from_rotation_y(0.25 * i as f64) * Quat::from_rotation_z(0.12),
            );
            water::block(&mut world, pose, HALF, density)
        })
        .collect::<Result<Vec<_>>>()?;
    let (coupled, bodies) = SphRigid::sample(&world, blocks, f64::from(S))?;
    let mut walls = box_tank_walls([0.0; 3], TANK, S);
    walls.extend(water::tank_lid(TANK, S));
    let pool = water::lattice([0.0; 3], TANK, S, |p| p.y < POOL);
    let fluid = Fluid::new(S, [0.0; 3], TANK, pool, &walls, bodies)?;
    Ok(Box::new(Blocks {
        world,
        fluid,
        coupled,
        time: 0.0,
        drafts: Vec::new(),
        leaked: 0,
    }))
}

impl Blocks {
    fn poses(&self) -> [Transform; 5] {
        std::array::from_fn(|i| {
            self.world
                .scene
                .body_pose(self.coupled.bodies[i])
                .unwrap_or(Transform::IDENTITY)
        })
    }

    /// Still-water level of the pool with the floaters' weight and the sinker's volume in it.
    fn level(&self) -> f64 {
        let area = f64::from(TANK[0] * TANK[2]);
        let volume = 8.0 * HALF.x * HALF.y * HALF.z;
        let water = self.fluid.water.positions.len() as f64 * self.fluid.mass / 1000.0;
        let displaced: f64 = DENSITY.iter().map(|d| volume * (d / 1000.0).min(1.0)).sum();
        (water + displaced) / area
    }

    fn draft(&self, i: usize) -> f64 {
        self.drafts.iter().map(|d| d[i]).sum::<f64>() / self.drafts.len() as f64
    }
}

impl Scene for Blocks {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = (dt / f64::from(SUBSTEPS)) as f32;
        let Fluid { engine, sim, .. } = &mut self.fluid;
        self.coupled
            .step(&mut self.world, sim, engine, h, SUBSTEPS)?;
        self.fluid.read()?;
        self.time += dt;
        let outside = self.fluid.water.outside([0.0; 3], TANK, S);
        self.leaked = self.leaked.max(outside);
        if self.time >= SETTLED {
            let level = self.level();
            let bottoms = self.poses().map(|p| level - (p.position.y - HALF.y));
            self.drafts.push(bottoms);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        water::draw_tank(canvas, TANK);
        rigid::draw_colliders(&self.world, canvas, |body| {
            let i = self.coupled.bodies.iter().position(|&b| b == body)?;
            Some(COLORS[i])
        });
        let water = &self.fluid.water;
        water::draw_cut_water(canvas, &LOOK, CUT, &water.positions, &water.velocities);
        canvas.text("kg/m^3   submerged     expected");
        let level = self.level();
        for (i, pose) in self.poses().iter().enumerate() {
            let depth = (level - (pose.position.y - HALF.y)).max(0.0);
            canvas.text(if DENSITY[i] < 1000.0 {
                format!(
                    "{:6.0}   {:6.0} mm   {:6.0} mm",
                    DENSITY[i],
                    1e3 * depth,
                    1e3 * archimedes(DENSITY[i])
                )
            } else {
                format!("{:6.0}   {:6.0} mm        sinks", DENSITY[i], 1e3 * depth)
            });
        }
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.fluid.water.finite() && rigid::finite(&self.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let mut checks: Vec<Check> = (0..4)
            .map(|i| {
                Check::within(
                    format!("{:.0} kg/m^3 block off Archimedes' draft", DENSITY[i]),
                    1e3 * (self.draft(i) - archimedes(DENSITY[i])),
                    0.5e3 * f64::from(S),
                    "mm",
                )
            })
            .collect();
        checks.push(Check::at_most(
            "sunk block over the floor",
            1e3 * (self.level() - self.draft(4)),
            1e3 * f64::from(S),
            "mm",
        ));
        checks.push(Check::at_most(
            "particles outside the tank",
            self.leaked as f64,
            0.0,
            "",
        ));
        checks.push(self.fluid.check());
        checks
    }
}
