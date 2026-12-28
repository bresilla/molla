//! Stage 5: a ball bounces off a stretched cloth into a funnel.

use super::kit::Look;
use super::kit::{self, Kit, stuff};
use crate::harness::prelude::*;
use molla_core::{Pack, Unpack, WorldId};
use molla_sim::{BodyParams, ClothMaterial, MassProperties, ModelBuilder};
use molla_solvers::VbdSolver;
use molla_solvers::cloth_coupling::{ClothCoupling, ClothLink};

/// Length and width of the cloth, and nodes along them.
const SIZE: [f64; 2] = [0.46, 0.28];
const NODES: [u32; 2] = [24, 15];
/// Weight per area (kg/m²), stiffness of the membrane (N/m), and stretch on the frame.
const DENSITY: f64 = 0.4;
const MEMBRANE: f64 = 2.5e3;
const STRETCH: f64 = 0.05;
/// Rounds of the cloth solver in a step: with 40 it loses a tenth of the momentum by itself.
const ROUNDS: usize = 160;
/// Steps the time of one exchange is split into while the ball is near: the bounce is off by an
/// amount that shrinks with the step.
const SPLIT: usize = 6;
/// Distance from the cloth at which the ball counts as near (m).
const NEAR: f64 = 0.05;

pub struct Trampoline {
    cloth: ClothCoupling,
    triangles: Vec<[usize; 3]>,
    ball: BodyHandle,
    radius: f64,
    pose: Transform,
    /// The cloth moves: the ball touches it or has just left it.
    awake: bool,
    /// Time since the ball was last near (s).
    quiet: f64,
}

impl Trampoline {
    /// Cloth with its middle at `at`, turned by `tilt` about the Z axis, for the `ball` of the
    /// given radius.
    pub fn add(
        kit: &mut Kit,
        world: &mut RigidWorld,
        at: Vec3,
        tilt: f64,
        ball: BodyHandle,
        radius: f64,
    ) -> Result<Self> {
        let pose = Transform::new(at, Quat::from_rotation_z(tilt));
        let mut builder = ModelBuilder::new();
        let thickness = 1.0e-3;
        let material = ClothMaterial::neo_hookean(
            MEMBRANE * kit::share("CLOTH") / thickness,
            0.3,
            thickness,
            DENSITY,
        )?
        .with_bending(0.0);
        let half = Vec3::new(0.5 * SIZE[0], 0.0, 0.5 * SIZE[1]);
        let grid = builder.add_cloth_sheet(
            pose.transform_point(-half),
            pose.rotation * Vec3::X * SIZE[0],
            Vec3::Z * SIZE[1],
            NODES[0],
            NODES[1],
            material,
            0.004,
            WorldId(0),
        )?;
        for x in 0..NODES[0] {
            for y in 0..NODES[1] {
                if x == 0 || y == 0 || x + 1 == NODES[0] || y + 1 == NODES[1] {
                    builder.pin_particle(grid.particle(x, y));
                }
            }
        }
        let MassProperties { mass, inertia, .. } = world.scene.body_mass_properties(ball)?;
        let stand_in = builder.add_body(
            BodyParams::new()
                .with_mass(mass)
                .with_inertia(inertia)
                .with_pose(world.scene.body_pose(ball)?),
        );
        let shape = builder.add_shape_sphere(stand_in, radius, Transform::IDENTITY)?;
        builder.set_shape_material(shape, 0.3, 0.0)?;
        let links = vec![ClothLink {
            body: ball,
            stand_in: stand_in.index(),
        }];
        let solver = VbdSolver::new_cpu()
            .with_iterations(ROUNDS)
            .with_contact_stiffness(2.0e4);
        let mut cloth = ClothCoupling::new(builder.build()?, solver, links)?;
        for p in cloth.points_mut()? {
            let from = pose.inverse_transform_point(*p) * (1.0 + STRETCH);
            *p = pose.transform_point(from);
        }
        let corner = |x: u32, y: u32| grid.particle(x, y) as usize;
        let mut triangles = Vec::new();
        for x in 1..NODES[0] {
            for y in 1..NODES[1] {
                let [a, b, c, d] = [
                    corner(x - 1, y - 1),
                    corner(x, y - 1),
                    corner(x, y),
                    corner(x - 1, y),
                ];
                triangles.push([a, b, c]);
                triangles.push([a, c, d]);
            }
        }

        let frame = rigid::fixed(world, pose)?;
        let rim = half * (1.0 + STRETCH) + Vec3::new(0.008, 0.0, 0.008);
        let corners = [
            (-1.0, -1.0),
            (1.0, -1.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
        ];
        let ring = corners.map(|(x, z)| Vec3::new(x * rim.x, 0.0, z * rim.z));
        kit.rod(
            world,
            frame,
            ring.to_vec(),
            0.009,
            stuff(0.3, palette::LIME),
        )?;
        let stand = rigid::fixed(world, Transform::IDENTITY)?;
        for corner in &ring[..4] {
            let top = pose.transform_point(*corner);
            kit.show(stand, vec![top.with_y(0.0), top], 0.007, palette::STEEL);
        }
        Ok(Self {
            cloth,
            triangles,
            ball,
            radius,
            pose,
            awake: false,
            quiet: 0.0,
        })
    }

    /// Whether the ball is so near that `world` has to move on through [`Self::step`].
    pub fn wants(&self, world: &RigidWorld) -> bool {
        let Ok(pose) = world.scene.body_pose(self.ball) else {
            return false;
        };
        let from = self.pose.inverse_transform_point(pose.position);
        from.x.abs() < 0.5 * SIZE[0]
            && from.z.abs() < 0.5 * SIZE[1]
            && from.y < self.radius + NEAR
            && from.y > -0.15
    }

    /// Moves `world` and the cloth on by `h` in small steps; `look` sees the world after each of them,
    /// with the time since the start.
    pub fn step(&mut self, world: &mut RigidWorld, h: f64, look: &mut Look<'_>) -> Result<()> {
        self.awake = true;
        for part in 1..=SPLIT {
            self.cloth.step(world, h / SPLIT as f64)?;
            look(world, h * part as f64 / SPLIT as f64)?;
        }
        Ok(())
    }

    /// Whether the cloth pushed the ball in the last step.
    pub fn pushes(&self) -> bool {
        let load = self.cloth.load_on(0);
        load.is_some_and(|load| load.linear.length() > 0.0)
    }

    /// Lets the cloth settle after the ball has left; the time costs little, for the ball no
    /// longer feels it.
    pub fn settle(&mut self, world: &mut RigidWorld, h: f64) -> Result<()> {
        if self.awake {
            self.quiet += h;
            self.cloth.before_step(world, h)?;
            self.awake = self.quiet < 1.0;
        }
        Ok(())
    }

    pub fn settled(&self, world: &mut RigidWorld) -> Result<()> {
        if self.awake {
            self.cloth.after_step(world)?;
        }
        Ok(())
    }

    pub fn save(&self) -> Result<Vec<u8>> {
        let mut pack = Pack::new();
        pack.flag(self.awake);
        pack.reals(&[self.quiet]);
        pack.bytes(&self.cloth.save()?);
        Ok(pack.finish())
    }

    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut saved = Unpack::new(saved);
        self.awake = saved.flag()?;
        [self.quiet] = saved.reals()?;
        self.cloth.restore(saved.bytes()?)?;
        saved.end()?;
        Ok(())
    }

    pub fn draw(&self, canvas: &mut Canvas) {
        canvas.fabric(self.cloth.points(), &self.triangles, palette::ROSE);
        kit::threads(canvas, self.cloth.points(), NODES);
    }
}

#[cfg(test)]
mod tests {
    use super::super::kit::free_ball;
    use super::*;

    const H: f64 = 1.0 / 300.0;
    const RADIUS: f64 = 0.035;

    fn setting(name: &str, or: f64) -> f64 {
        std::env::var(name).map_or(or, |v| v.parse().unwrap())
    }

    /// Flight of a ball that reaches the cloth's height with a given velocity, off a cloth turned
    /// by TILT.
    #[test]
    #[ignore = "a probe, run by hand"]
    fn probe() {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        let mut kit = Kit::default();
        let v = Vec3::new(setting("VX", 1.1), setting("VY", -2.5), 0.0);
        let start = Vec3::new(-0.06 * v.x, -0.06 * v.y + RADIUS, 0.0);
        let steel = stuff(0.1, palette::STEEL);
        let mass = setting("MASS", 0.12);
        let ball = free_ball(&mut kit, &mut world, start, RADIUS, mass, steel).unwrap();
        let mut now = world.scene.body_velocity(ball).unwrap();
        now.linear = v;
        world.scene.set_body_velocity(ball, now).unwrap();
        let tilt = setting("TILT", 0.0);
        let mut cloth =
            Trampoline::add(&mut kit, &mut world, Vec3::ZERO, tilt, ball, RADIUS).unwrap();
        let clock = std::time::Instant::now();
        for step in 0..240 {
            if cloth.wants(&world) {
                cloth.step(&mut world, H, &mut |_, _| Ok(())).unwrap();
            } else {
                cloth.settle(&mut world, H).unwrap();
                world.step(H).unwrap();
                cloth.settled(&mut world).unwrap();
            }
            if step % 6 == 0 {
                let at = world.scene.body_pose(ball).unwrap().position;
                let v = world.scene.body_velocity(ball).unwrap().linear;
                println!(
                    "t {:.3} at {at:.3} speed {v:.2}, {:.0} s",
                    f64::from(step) * H,
                    clock.elapsed().as_secs_f64()
                );
            }
        }
    }
}
