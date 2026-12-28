//! Stage 24: the ball flies into a net. The net's bulge pushes a paddle that hangs behind it, and the
//! paddle's upper arm pulls a cord.

use super::kit::{self, Kit, Look, hinge, stuff};
use crate::harness::prelude::*;
use molla_core::{Pack, Unpack, WorldId};
use molla_math::SpatialVector;
use molla_sim::{BodyParams, ClothMaterial, ModelBuilder};
use molla_solvers::VbdSolver;
use molla_solvers::cloth_coupling::{ClothCoupling, ClothLink};

/// Middle of the net above the floor, its height and width, and nodes along them.
const MIDDLE: f64 = 0.45;
const SIZE: [f64; 2] = [0.60, 0.24];
const NODES: [u32; 2] = [31, 13];
/// Weight per area (kg/m²), stiffness (N/m), stretch on the frame, and half its thickness (m).
const DENSITY: f64 = 0.3;
const MEMBRANE: f64 = 2.0e3;
const STRETCH: f64 = 0.02;
const HALF_THICK: f64 = 0.004;
const ROUNDS: usize = 160;
const SPLIT: usize = 6;
/// Distance of the ball from the net at which the net starts to be computed (m).
const NEAR: f64 = 0.06;
/// Hinge of the paddle, seen from the floor below the net: above it, so that a hit at any height turns
/// the paddle the same way.
const HUB: Vec3 = Vec3::new(0.014, 0.80, 0.0);
const PADDLE: f64 = 0.15;
/// Plate behind the net and arm above the hinge, seen from the hinge: middle and half extents.
const PLATE: [Vec3; 2] = [Vec3::new(0.0, -0.34, 0.0), Vec3::new(0.004, 0.28, 0.05)];
const ARM: [Vec3; 2] = [Vec3::new(0.0, 0.095, 0.0), Vec3::new(0.006, 0.155, 0.01)];
const HOLD: Vec3 = Vec3::new(0.0, 0.245, 0.0);
/// The cord: how loose it hangs (m), stiffness (N/m) and damping (N s/m).
const LOOSE: f64 = 0.002;
const STIFFNESS: f64 = 800.0;
const DAMPING: f64 = 1.0;

pub struct Net {
    cloth: ClothCoupling,
    triangles: Vec<[usize; 3]>,
    ball: BodyHandle,
    at: Vec3,
    paddle: BodyHandle,
    /// What the cord pulls, and where it is tied to it.
    tied: (BodyHandle, Vec3),
    length: f64,
    loads: [(BodyHandle, SpatialVector); 2],
    awake: bool,
    quiet: f64,
}

impl Net {
    /// Net above `at` on the floor for the `ball` of the given radius; the cord goes to the place
    /// `tied` of a body.
    pub fn add(
        kit: &mut Kit,
        world: &mut RigidWorld,
        at: Vec3,
        ball: BodyHandle,
        radius: f64,
        tied: (BodyHandle, Vec3),
    ) -> Result<Self> {
        let sky = stuff(0.2, palette::SKY);
        let paddle = rigid::body(
            world,
            Transform::from_translation(at + HUB),
            PADDLE,
            Vec3::splat(0.01),
        )?;
        for [middle, half] in [PLATE, ARM] {
            let pose = Transform::from_translation(middle);
            kit.block(world, paddle, pose, half, sky)?;
        }
        kit.weigh(world, paddle, PADDLE)?;
        hinge(world, paddle, at + HUB, Some([0.0, 0.7]))?;

        let mut builder = ModelBuilder::new();
        let thickness = 1.0e-3;
        let material = ClothMaterial::neo_hookean(
            MEMBRANE * kit::share("CLOTH") / thickness,
            0.3,
            thickness,
            DENSITY,
        )?
        .with_bending(0.0);
        let middle = at + Vec3::Y * MIDDLE;
        let grid = builder.add_cloth_sheet(
            middle - Vec3::new(0.0, 0.5 * SIZE[0], 0.5 * SIZE[1]),
            Vec3::Y * SIZE[0],
            Vec3::Z * SIZE[1],
            NODES[0],
            NODES[1],
            material,
            HALF_THICK,
            WorldId(0),
        )?;
        for x in 0..NODES[0] {
            for y in 0..NODES[1] {
                if x == 0 || y == 0 || x + 1 == NODES[0] || y + 1 == NODES[1] {
                    builder.pin_particle(grid.particle(x, y));
                }
            }
        }
        let mut links = Vec::new();
        for body in [ball, paddle] {
            let own = world.scene.body_mass_properties(body)?;
            let stand_in = builder.add_body(
                BodyParams::new()
                    .with_mass(own.mass)
                    .with_inertia(own.inertia)
                    .with_com(own.local_com)
                    .with_pose(world.scene.body_pose(body)?),
            );
            let shape = if body == ball {
                builder.add_shape_sphere(stand_in, radius, Transform::IDENTITY)?
            } else {
                let [middle, half] = PLATE;
                builder.add_shape_box(stand_in, half, Transform::from_translation(middle))?
            };
            builder.set_shape_material(shape, 0.3, 0.0)?;
            links.push(ClothLink {
                body,
                stand_in: stand_in.index(),
            });
        }
        let solver = VbdSolver::new_cpu()
            .with_iterations(ROUNDS)
            .with_contact_stiffness(2.0e4);
        let mut cloth = ClothCoupling::new(builder.build()?, solver, links)?;
        for p in cloth.points_mut()? {
            *p = middle + (*p - middle) * (1.0 + STRETCH);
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

        let stand = rigid::fixed(world, Transform::from_translation(at))?;
        let half = Vec3::new(0.0, SIZE[0], SIZE[1]) * (0.5 * (1.0 + STRETCH)) + Vec3::splat(0.008);
        let place = |y: f64, z: f64| Vec3::new(0.0, MIDDLE + y * half.y, z * half.z);
        let ring = [
            (-1.0, -1.0),
            (1.0, -1.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
        ];
        let ring: Vec<_> = ring.map(|(y, z)| place(y, z)).to_vec();
        kit.rod(world, stand, ring, 0.007, stuff(0.3, palette::ROSE))?;
        for z in [-1.0, 1.0] {
            let low = place(-1.0, z);
            kit.show(stand, vec![low.with_y(0.0), low], 0.007, palette::STEEL);
            let side = HUB.with_z(z * half.z);
            kit.show(stand, vec![place(1.0, z), side], 0.006, palette::STEEL);
        }
        let axle = [-half.z, half.z].map(|z| HUB.with_z(z)).to_vec();
        kit.show(stand, axle, 0.005, palette::STEEL);

        let mut net = Self {
            cloth,
            triangles,
            ball,
            at,
            paddle,
            tied,
            length: 0.0,
            loads: [paddle, tied.0].map(|body| (body, SpatialVector::ZERO)),
            awake: false,
            quiet: 0.0,
        };
        let [a, b] = net.ends(world)?;
        net.length = a.distance(b) + LOOSE;
        Ok(net)
    }

    fn ends(&self, world: &RigidWorld) -> Result<[Vec3; 2]> {
        let paddle = world.scene.body_pose(self.paddle)?;
        let tied = world.scene.body_pose(self.tied.0)?;
        Ok([
            paddle.transform_point(HOLD),
            tied.transform_point(self.tied.1),
        ])
    }

    /// Puts the cord's pull on both of its ends for the next step of `world`.
    pub fn load(&mut self, world: &mut RigidWorld) -> Result<()> {
        let ends = self.ends(world)?;
        let bodies = [self.paddle, self.tied.0];
        let mut speeds = [Vec3::ZERO; 2];
        let mut arms = [Vec3::ZERO; 2];
        for i in 0..2 {
            let twist = world.scene.body_velocity(bodies[i])?;
            arms[i] = ends[i] - world.scene.body_world_com(bodies[i])?;
            speeds[i] = twist.linear + twist.angular.cross(arms[i]);
        }
        let along = ends[1] - ends[0];
        let way = along.normalize();
        let taut = along.length() - self.length;
        let pull = if taut > 0.0 {
            (STIFFNESS * taut + DAMPING * (speeds[1] - speeds[0]).dot(way)).max(0.0)
        } else {
            0.0
        };
        for (i, side) in [1.0, -1.0].into_iter().enumerate() {
            let force = way * (side * pull);
            let load = SpatialVector::new(force, arms[i].cross(force));
            self.loads[i] = (bodies[i], load);
            if pull > 0.0 {
                world.scene.add_body_wrench(bodies[i], load)?;
            }
        }
        Ok(())
    }

    pub fn unload(&self, world: &mut RigidWorld) -> Result<()> {
        for (body, load) in self.loads {
            let undo = SpatialVector::new(-load.linear, -load.angular);
            world.scene.add_body_wrench_with_wake(body, undo, false)?;
        }
        Ok(())
    }

    /// Whether the ball is so near that `world` has to move on through [`Self::step`].
    pub fn wants(&self, world: &RigidWorld) -> bool {
        let Ok(pose) = world.scene.body_pose(self.ball) else {
            return false;
        };
        let from = pose.position - self.at;
        from.x.abs() < NEAR + 0.04
            && (from.y - MIDDLE).abs() < 0.5 * SIZE[0]
            && from.z.abs() < 0.5 * SIZE[1]
    }

    /// Moves `world` and the net on by `h`.
    /// `look` sees the world after every small step in it, with the time since the start.
    pub fn step(&mut self, world: &mut RigidWorld, h: f64, look: &mut Look<'_>) -> Result<()> {
        self.awake = true;
        self.quiet = 0.0;
        for part in 1..=SPLIT {
            self.cloth.step(world, h / SPLIT as f64)?;
            look(world, h * part as f64 / SPLIT as f64)?;
        }
        Ok(())
    }

    /// Lets the net settle after the ball has left; [`Self::settled`] follows the step of `world`.
    pub fn settle(&mut self, world: &mut RigidWorld, h: f64) -> Result<()> {
        if self.awake {
            self.quiet += h;
            self.cloth.before_step(world, h)?;
        }
        Ok(())
    }

    pub fn settled(&mut self, world: &mut RigidWorld) -> Result<()> {
        if self.awake {
            self.cloth.after_step(world)?;
            self.awake = self.quiet < 1.0;
        }
        Ok(())
    }

    /// The cloth and whether it still moves; ball, paddle and switch are saved with their world.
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
        Ok(saved.end()?)
    }

    pub fn draw(&self, world: &RigidWorld, canvas: &mut Canvas) {
        canvas.fabric(self.cloth.points(), &self.triangles, palette::TEAL);
        kit::threads(canvas, self.cloth.points(), NODES);
        if let Ok([a, b]) = self.ends(world) {
            canvas.capsule(a, b, 0.003, palette::AMBER);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::catapult::{self, Catapult};
    use super::super::kit::{free_ball, free_box};
    use super::*;

    const H: f64 = 1.0 / 300.0;
    const RADIUS: f64 = 0.03;

    /// Largest way (m) of the switch's tip towards the net, against a steady `hold`, after a ball of
    /// 80 g has hit the net at `height` with `speed`; without a speed there is no hit.
    fn run(height: f64, speed: Option<f64>, hold: f64) -> f64 {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        rigid::ground(&mut world, 0.5).unwrap();
        let mut kit = Kit::default();
        let steel = stuff(0.2, palette::STEEL);
        let lever = switch(&mut kit, &mut world, Vec3::ZERO);
        let start = Vec3::new(-0.2, height, 0.0);
        let ball = free_ball(&mut kit, &mut world, start, RADIUS, 0.08, steel).unwrap();
        let tip = Vec3::Y * 0.06;
        let mut net =
            Net::add(&mut kit, &mut world, Vec3::ZERO, ball, RADIUS, (lever, tip)).unwrap();
        if let Some(speed) = speed {
            let mut twist = world.scene.body_velocity(ball).unwrap();
            twist.linear = Vec3::X * speed;
            world.scene.set_body_velocity(ball, twist).unwrap();
        }
        let far = pulled(&mut world, &mut net, lever, hold, None);
        println!(
            "ball at {height} m with {speed:?} m/s against {hold} N: tip {:.1} mm",
            1e3 * far
        );
        far
    }

    /// Lever of the engine's switch as it stands beside a net at `at`.
    fn switch(kit: &mut Kit, world: &mut RigidWorld, at: Vec3) -> BodyHandle {
        let hub = at + Vec3::new(0.67, 0.30, 0.0);
        let pose = Transform::from_translation(hub + Vec3::Y * 0.06);
        let half = Vec3::new(0.007, 0.06, 0.012);
        let steel = stuff(0.2, palette::STEEL);
        let lever = free_box(kit, world, pose, half, 0.1, steel).unwrap();
        hinge(world, lever, hub, Some([0.0, 0.45])).unwrap();
        lever
    }

    /// Largest way (m) of the lever's tip towards the net while `hold` pulls it away.
    fn pulled(
        world: &mut RigidWorld,
        net: &mut Net,
        lever: BodyHandle,
        hold: f64,
        mut spring: Option<Catapult>,
    ) -> f64 {
        let tip = Vec3::Y * 0.06;
        let rest = world.scene.body_pose(lever).unwrap().transform_point(tip);
        let mut far: f64 = 0.0;
        for _ in 0..if spring.is_some() { 450 } else { 240 } {
            if let Some(spring) = &mut spring {
                spring.load(world).unwrap();
            }
            let arm = world.scene.body_pose(lever).unwrap().rotation * tip;
            let back = Vec3::X * hold;
            let load = SpatialVector::new(back, arm.cross(back));
            world.scene.add_body_wrench(lever, load).unwrap();
            net.load(world).unwrap();
            if net.wants(world) {
                net.step(world, H, &mut |_, _| Ok(())).unwrap();
            } else {
                net.settle(world, H).unwrap();
                world.step(H).unwrap();
                net.settled(world).unwrap();
            }
            net.unload(world).unwrap();
            if let Some(spring) = &spring {
                spring.unload(world).unwrap();
            }
            let undo = SpatialVector::new(-load.linear, -load.angular);
            world.scene.add_body_wrench(lever, undo).unwrap();
            let now = world.scene.body_pose(lever).unwrap().transform_point(tip);
            far = far.max(rest.x - now.x);
        }
        far
    }

    /// The switch needs 18 mm against at most 2 N; one and a half times that force is overcome at the
    /// lowest, the middle and the highest place where the ball may come.
    #[test]
    fn the_ball_pulls_the_switch_wherever_it_hits() {
        for height in [0.27, 0.45, 0.62] {
            assert!(run(height, Some(2.7), 3.0) > 0.018);
        }
    }

    #[test]
    fn without_a_hit_the_cord_stays_loose() {
        assert!(run(0.45, None, 0.0) < 1e-3);
    }

    /// The real catapult throws the ball into the net, with its whole spring and with two thirds.
    #[test]
    fn the_catapult_pulls_the_switch() {
        for share in [1.0, 1.0 / 1.5] {
            assert!(thrown(share, Vec3::ZERO, 0.0) > 0.018);
        }
    }

    /// The block comes off the beam 4 mm to a side, from rest or with 3.5 m/s.
    #[test]
    #[ignore = "part of the series of three starts"]
    fn three_starts_for_catapult_and_net() {
        let bad: Vec<_> = [(-0.004, 0.0), (0.004, 0.0), (-0.004, 3.5), (0.004, 3.5)]
            .into_iter()
            .filter(|&(off, fall)| {
                let far = thrown(1.0, Vec3::new(off, 0.0, off), fall);
                println!("SCATTER stages 23, 24: block {off} m off, {fall} m/s: tip {far:.4} m");
                far <= 0.018
            })
            .collect();
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// Largest way (m) of the lever's tip, with so much of the spring's energy, after a block that
    /// starts `off` its place and falls with `fall` (m/s).
    fn thrown(share: f64, off: Vec3, fall: f64) -> f64 {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        rigid::ground(&mut world, 0.5).unwrap();
        let mut kit = Kit::default();
        let spring = Catapult::add(&mut kit, &mut world, Vec3::ZERO, share).unwrap();
        let pose = Transform::from_translation(Vec3::Y * 0.32 + off);
        let half = Vec3::new(0.045, 0.05, 0.045);
        let steel = stuff(0.5, palette::STEEL);
        let block = free_box(&mut kit, &mut world, pose, half, 6.0, steel).unwrap();
        let mut down = world.scene.body_velocity(block).unwrap();
        down.linear = Vec3::NEG_Y * fall;
        world.scene.set_body_velocity(block, down).unwrap();
        let at = Vec3::X * 1.9;
        let lever = switch(&mut kit, &mut world, at);
        let tied = (lever, Vec3::Y * 0.06);
        let mut net =
            Net::add(&mut kit, &mut world, at, spring.ball, catapult::BALL, tied).unwrap();
        let far = pulled(&mut world, &mut net, lever, 3.0, Some(spring));
        println!("spring {share:.2}: tip {:.1} mm", 1e3 * far);
        far
    }
}
