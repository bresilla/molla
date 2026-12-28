//! Stage 22: a wooden beam on two supports. A block stands on its middle from the start and does
//! not break it; the same block dropped on it does.

use super::kit::Look;
use crate::harness::prelude::*;
use molla_core::{Pack, Unpack};
use molla_sim::runtime::ColliderDesc;
use molla_solvers::coupling::StrandRigid;
use molla_solvers::strands::{BundleDesc, CoupledConfig, StepConfig, StrandModel};

/// Free length between the supports and what lies on each of them (m).
const SPAN: f64 = 0.50;
const LIE: f64 = 0.04;
/// Height of the beam's top (m), and radius of one of its seven strands of wood.
pub const TOP: f64 = 0.30;
const STRAND: f64 = 0.0075;
/// Energy that tearing the wood takes (J per square metre): across the grain pitch pine, both faces
/// together (Jeronimidis 1976, table 1), along the grain larch
/// sheared (1.42 N/mm, J. Wood Sci. 2026, taken from a search result, the paper itself not read).
const ACROSS: f64 = 18.4e3;
const ALONG: f64 = 1.42e3;
/// Parts of a step and rounds in each. Bending and contact take turns inside a round: with four rounds
/// in the whole step the weight of a block at rest never gets through to the wood, and tears it.
const SPLIT: usize = 4;
const ROUNDS: usize = 16;
/// Most parts of a step while a block comes down fast, and the opening of a crack in one part (m); a
/// crack of this wood is open after 0.9 mm.
const FINEST: f64 = 64.0;
const OPEN: f64 = 1.0e-4;
/// Half the height and half the width of the beam: it lies on two strands side by side, so that a block
/// landing a little off its middle does not tip it over.
const HALF: f64 = 2.5 * STRAND;
const WIDE: f64 = 2.598_076 * STRAND;
/// Half extents of a support.
const SUPPORT: Vec3 = Vec3::new(0.03, 0.5 * (TOP - 2.0 * HALF), 0.05);

/// Half extents of a cheek on a support, and its distance from the wood (m).
const CHEEK: Vec3 = Vec3::new(0.02, 0.012, 0.004);
const PLAY: f64 = 0.001;

pub struct Beam {
    at: Vec3,
    wood: StrandModel,
    coupling: StrandRigid,
    whole: usize,
    /// Bending moment in the middle, from the joints between its pieces (N m, positive when the
    /// underside is stretched), after the last step.
    pub moment: f64,
    /// Energy spent so far on tearing wood (J).
    pub spent: f64,
    /// Energy that went elsewhere so far, and what is left in the bent wood (J); not saved, only to look at.
    #[cfg(test)]
    losses: molla_solvers::strands::Losses,
    #[cfg(test)]
    bent: f64,
}

/// Dry pine: along the grain it stands 40 MPa of pull and 8 MPa of shear.
fn pine(at: Vec3) -> BundleDesc {
    let half = Vec3::X * (0.5 * SPAN + LIE);
    let middle = at + Vec3::Y * (TOP - HALF);
    BundleDesc {
        start: middle - half,
        end: middle + half,
        strand_radius: STRAND,
        rings: 1,
        segments: 20,
        density: 500.0,
        young_modulus: 1.0e10,
        shear_modulus: 6.0e8,
        tensile_strength: 4.0e7,
        shear_strength: 8.0e6,
        interface_ratio: 1.0,
        damage_rate: 0.0,
        damping: 2.0,
        pin_start: false,
    }
}

/// The bundle turned by 30 degrees about its length, so that two strands lie side by side below.
fn wood(at: Vec3, bundle: &BundleDesc) -> Result<StrandModel> {
    turned(at, bundle.build_tough(ACROSS, ALONG)?.model)
}

fn turned(at: Vec3, model: StrandModel) -> Result<StrandModel> {
    let middle = at + Vec3::Y * (TOP - HALF);
    let turn = Quat::from_rotation_x(std::f64::consts::FRAC_PI_6);
    let mut fibers = model.fibers().to_vec();
    for fiber in &mut fibers {
        let rest = fiber.rest;
        let place = middle + turn * (rest.position - middle);
        fiber.rest = Transform::new(place, turn * rest.rotation);
        fiber.motion.pose = fiber.rest;
    }
    Ok(StrandModel::new(fibers, model.bonds().to_vec())?)
}

impl Beam {
    /// Beam whose middle is above `at` on the floor; `block` can lie or fall on it.
    pub fn add(world: &mut RigidWorld, at: Vec3, block: BodyHandle) -> Result<Self> {
        for side in [-1.0, 1.0] {
            let x = side * (0.5 * SPAN + SUPPORT.x);
            let pose = Transform::from_translation(at + Vec3::new(x, SUPPORT.y, 0.0));
            let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid {
                half_extents: SUPPORT,
            });
            desc.pose = pose;
            desc.friction = 0.6;
            world.scene.insert_collider(desc)?;
            // Low cheeks beside the wood, as on a testing machine.
            for edge in [-1.0, 1.0] {
                let z = edge * (WIDE + PLAY + CHEEK.z);
                let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid {
                    half_extents: CHEEK,
                });
                let y = 2.0 * SUPPORT.y + CHEEK.y;
                desc.pose = Transform::from_translation(at + Vec3::new(x, y, z));
                desc.friction = 0.3;
                world.scene.insert_collider(desc)?;
            }
        }
        let wood = wood(at, &pine(at))?;
        Ok(Self {
            at,
            whole: wood.components().len(),
            wood,
            moment: 0.0,
            spent: 0.0,
            #[cfg(test)]
            losses: Default::default(),
            #[cfg(test)]
            bent: 0.0,
            coupling: StrandRigid {
                bodies: vec![block],
                pins: Vec::new(),
                contact_margin: 0.004,
                static_colliders: true,
            },
        })
    }

    /// Parts of a step of `h`: enough of them to follow a crack while a fast block is at the beam.
    fn parts(&self, world: &RigidWorld, h: f64) -> Result<f64> {
        let mut parts = SPLIT as f64;
        if self.broken() {
            return Ok(parts);
        }
        for &block in &self.coupling.bodies {
            let speed = world.scene.body_velocity(block)?.linear.y.abs();
            let above = world.scene.body_pose(block)?.position.y - self.at.y - TOP;
            if above < 0.1 + 2.0 * h * speed {
                parts = parts.max((h * speed * 8.0 * HALF / SPAN / OPEN).ceil());
            }
        }
        Ok(parts.min(FINEST))
    }

    /// The wood and what was measured on it; the block is saved with its world.
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        pack.reals(&[self.moment, self.spent]);
        pack.bytes(&self.wood.save());
        pack.finish()
    }

    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut saved = Unpack::new(saved);
        [self.moment, self.spent] = saved.reals()?;
        self.wood.restore(saved.bytes()?)?;
        Ok(saved.end()?)
    }

    /// Moves `world` and the wood on by `h`.
    /// `look` sees the world after every small step in it, with the time since the start.
    pub fn step(&mut self, world: &mut RigidWorld, h: f64, look: &mut Look<'_>) -> Result<()> {
        let parts = self.parts(world, h)?;
        let config = StepConfig {
            dt: h / parts,
            ground_height: Some(self.at.y),
            contact_margin: Some(0.002),
            coupled: Some(CoupledConfig {
                nonlinear_iterations: ROUNDS,
                ..CoupledConfig::default()
            }),
            ..StepConfig::default()
        };
        for part in 1..=parts as usize {
            world.step(config.dt)?;
            look(world, config.dt * part as f64)?;
            self.advance(world, config)?;
        }
        Ok(())
    }

    fn advance(&mut self, world: &mut RigidWorld, config: StepConfig) -> Result<()> {
        let report = self
            .coupling
            .after_step_exact(world, &mut self.wood, config)?;
        self.spent += report.step.fracture_energy;
        #[cfg(test)]
        {
            let more = report.step.losses;
            self.losses.damping += more.damping;
            self.losses.contact += more.contact;
            self.losses.stepping += more.stepping;
            self.bent = report.step.elastic_energy;
        }
        let mut moment = 0.0;
        for (bond, (_, force, torque)) in self
            .wood
            .bonds()
            .iter()
            .filter_map(|b| Some((b, *report.step.bond_loads.iter().find(|l| l.0 == b.id)?)))
        {
            let ends = bond.fibers.map(|id| self.wood.fiber(id));
            let [Some(a), Some(b)] = ends else { continue };
            let sides = [a, b].map(|f| f.rest.position.x - self.at.x);
            if sides[0] * sides[1] >= 0.0 {
                continue;
            }
            let pose = a.motion.pose;
            let arm = pose.transform_point(bond.anchors[0]) - self.at - Vec3::Y * (TOP - HALF);
            let load = arm.cross(pose.rotation * force) + pose.rotation * torque;
            moment += load.z * (sides[0] - sides[1]).signum();
        }
        self.moment = moment;
        Ok(())
    }

    /// Largest share of a joint between two pieces of wood that is torn.
    pub fn torn(&self) -> f64 {
        self.wood
            .bonds()
            .iter()
            .map(|b| b.damage)
            .fold(0.0, f64::max)
    }

    /// Whether no wood joins the two ends any more.
    pub fn broken(&self) -> bool {
        let half = 0.5 * SPAN + LIE - 0.02;
        self.wood.components().len() > self.whole
            && !self.wood.components().iter().any(|piece| {
                let ends = piece
                    .iter()
                    .filter_map(|&id| self.wood.fiber(id))
                    .map(|f| f.rest.position.x - self.at.x);
                let (low, high) = ends.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| {
                    (l.min(x), h.max(x))
                });
                low < -half && high > half
            })
    }

    /// How far the middle hangs below its height at rest (m).
    pub fn sag(&self) -> f64 {
        let middle = self
            .wood
            .fibers()
            .iter()
            .filter(|f| (f.rest.position.x - self.at.x).abs() < 0.04);
        let (sum, count) = middle.fold((0.0, 0), |(sum, count), f| {
            (sum + f.rest.position.y - f.center().y, count + 1)
        });
        sum / f64::from(count.max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use molla_sim::ColliderMass;

    const H: f64 = 1.0 / 300.0;
    const HALF_BLOCK: Vec3 = Vec3::new(0.045, 0.05, 0.045);
    const MASS: f64 = 6.0;

    /// A block of `mass` whose underside is `above` the beam.
    fn scene(mass: f64, above: f64) -> (RigidWorld, BodyHandle, Beam) {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        let at = Vec3::Y * (TOP + above + HALF_BLOCK.y);
        let block = rigid::body(
            &mut world,
            Transform::from_translation(at),
            mass,
            rigid::box_inertia(mass, HALF_BLOCK),
        )
        .unwrap();
        let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid {
            half_extents: HALF_BLOCK,
        });
        desc.parent = Some(block);
        desc.mass = ColliderMass::Mass(0.0);
        desc.friction = 0.6;
        world.scene.insert_collider(desc).unwrap();
        let beam = Beam::add(&mut world, Vec3::ZERO, block).unwrap();
        (world, block, beam)
    }

    /// Largest damage, whether the beam broke, and its mean bending moment over `seconds`.
    fn run(mass: f64, above: f64, seconds: f64) -> (f64, bool, f64) {
        let (mut world, block, mut beam) = scene(mass, above);
        let steps = (seconds / H).round() as usize;
        let mut sum = 0.0;
        let mut highest = f64::NEG_INFINITY;
        let mut apart = false;
        for step in 1..=steps {
            beam.step(&mut world, H, &mut |_, _| Ok(())).unwrap();
            sum += beam.moment;
            for piece in beam.wood.fibers() {
                highest = highest.max(piece.center().y);
            }
            if beam.broken() && !apart {
                apart = true;
                println!(
                    "{mass} kg from {above} m: apart at {:.4} s, block at {:.3} m/s and {:.1} mm down, {:.2} J torn",
                    step as f64 * H,
                    world.scene.body_velocity(block).unwrap().linear.y,
                    1e3 * (TOP + HALF_BLOCK.y - world.scene.body_pose(block).unwrap().position.y),
                    beam.spent
                );
            }
            if step % 6 == 0 {
                println!(
                    "{mass} kg from {above} m, t {:.2}: block {:.4} sag {:.2} mm torn {:.3} broken {} moment {:.2} mean {:.2} N m, {:.2} J torn",
                    step as f64 * H,
                    world.scene.body_pose(block).unwrap().position.y - HALF_BLOCK.y - TOP,
                    1e3 * beam.sag(),
                    beam.torn(),
                    beam.broken(),
                    beam.moment,
                    sum / step as f64,
                    beam.spent
                );
            }
        }
        println!("{mass} kg from {above} m: highest middle of a piece of wood {highest:.3} m");
        (beam.torn(), beam.broken(), sum / steps as f64)
    }

    /// Runs one case with settings from the environment and prints every step: a tool, not a check.
    #[test]
    #[ignore]
    fn probe() {
        let var = |name: &str, usual: f64| -> f64 {
            std::env::var(name).map_or(usual, |v| v.parse().unwrap())
        };
        let (mut world, block, mut beam) = scene(var("MASS", MASS), var("ABOVE", 0.0005));
        let split = var("SPLIT", 1.0) as usize;
        let mut wood = pine(Vec3::ZERO);
        wood.young_modulus = var("YOUNG", wood.young_modulus);
        wood.shear_modulus = var("SHEAR", wood.shear_modulus);
        wood.damping = var("DAMPING", wood.damping);
        wood.segments = var("SEGMENTS", wood.segments as f64) as _;
        wood.tensile_strength = var("STRONG", wood.tensile_strength);
        wood.shear_strength = var("STRONG_SHEAR", wood.shear_strength);
        let bundle = wood.build_tough(var("ACROSS", ACROSS), var("ALONG", ALONG));
        beam.wood = turned(Vec3::ZERO, bundle.unwrap().model).unwrap();
        beam.coupling.contact_margin = var("MARGIN", 0.004);
        let config = StepConfig {
            dt: H / split as f64,
            ground_height: Some(0.0),
            contact_margin: (var("CELLS", 1.0) > 0.0).then_some(0.002),
            coupled: Some(CoupledConfig {
                nonlinear_iterations: var("NEWTON", 4.0) as usize,
                ..CoupledConfig::default()
            }),
            ..StepConfig::default()
        };
        for step in 1..=var("STEPS", 60.0) as usize {
            let ends = beam.wood.fibers().iter().map(|f| f.center());
            let [low, high] = ends.fold([Vec3::INFINITY, Vec3::NEG_INFINITY], |[l, h], p| {
                [l.min(p), h.max(p)]
            });
            println!("  wood from {low:.4} to {high:.4}");
            for _ in 0..split {
                world.step(H / split as f64).unwrap();
                beam.advance(&mut world, config).unwrap();
            }
            let speed = world.scene.body_velocity(block).unwrap().linear.y;
            println!(
                "t {:.4}: block {:.3} mm at {speed:.3} m/s sag {:.3} mm torn {:.3}, {:.3} J, broken {}, moment {:.1}",
                step as f64 * H,
                1e3 * (world.scene.body_pose(block).unwrap().position.y - HALF_BLOCK.y - TOP),
                1e3 * beam.sag(),
                beam.torn(),
                beam.spent,
                beam.broken(),
                beam.moment,
            );
        }
    }

    /// One and a half times the block's weight, let down over the 4 mm of play that the crane's hook has,
    /// does not even begin to tear the wood in three seconds, and the mean
    /// bending moment is the one of a load between the block's edges and its middle.
    #[test]
    fn the_beam_carries_the_block() {
        let (torn, broken, moment) = run(1.5 * MASS, 0.004, 3.0);
        assert!(!broken && torn == 0.0, "torn {torn}");
        let half = 0.5 * 1.5 * MASS * 9.81;
        let [least, most] = [0.5 * SPAN - HALF_BLOCK.x, 0.5 * SPAN + 0.01].map(|arm| half * arm);
        assert!(
            (0.85 * least..1.15 * most).contains(&moment),
            "{moment} N m, by hand {least} to {most}"
        );
    }

    /// Pressed down slowly, the two lowest strands reach their limit together at 306 N m, and more the
    /// beam does not bear, with cells of any length. Hand sum, and the limits of a tenth, are older than
    /// the first run.
    #[test]
    fn pressed_slowly_ten_cells_bear_what_the_hand_sum_says() {
        press(10, 306.0);
    }

    #[test]
    fn pressed_slowly_twenty_cells_bear_what_the_hand_sum_says() {
        press(20, 306.0);
    }

    /// Saved while the wood is torn halfway, block and beam go on bit for bit.
    #[test]
    fn a_half_torn_beam_goes_on_the_same() {
        let (mut world, block, mut beam) = pressed(10);
        let mut down = world.scene.body_velocity(block).unwrap();
        down.linear = Vec3::NEG_Y * 0.05;
        let mut steps = 0;
        while beam.torn() == 0.0 {
            world.scene.set_body_velocity(block, down).unwrap();
            beam.step(&mut world, H, &mut |_, _| Ok(())).unwrap();
            steps += 1;
            assert!(steps < 90, "it does not tear");
        }
        let saved = (world.save().unwrap(), beam.save());
        let (mut again, same, mut other) = pressed(10);
        again.restore(&saved.0).unwrap();
        other.restore(&saved.1).unwrap();
        for step in 0..10 {
            for (world, block, beam) in [
                (&mut world, block, &mut beam),
                (&mut again, same, &mut other),
            ] {
                world.scene.set_body_velocity(block, down).unwrap();
                beam.step(world, H, &mut |_, _| Ok(())).unwrap();
            }
            assert!(beam.save() == other.save(), "step {step}");
        }
        assert!(beam.spent > 0.0);
    }

    /// A beam of so many cells under a block that moves as it is told.
    fn pressed(segments: usize) -> (RigidWorld, BodyHandle, Beam) {
        use molla_sim::runtime::BodyKind;
        let (mut world, block, mut beam) = scene(MASS, 0.0);
        let mut bundle = pine(Vec3::ZERO);
        bundle.segments = segments as _;
        beam.wood = wood(Vec3::ZERO, &bundle).unwrap();
        beam.whole = beam.wood.components().len();
        world
            .scene
            .set_body_kind(block, BodyKind::Kinematic)
            .unwrap();
        (world, block, beam)
    }

    fn press(segments: usize, hand: f64) {
        let (mut world, block, mut beam) = pressed(segments);
        let mut down = world.scene.body_velocity(block).unwrap();
        down.linear = Vec3::NEG_Y * 0.05;
        let start = world.scene.body_pose(block).unwrap().position.y;
        let (mut most, mut at, mut first) = (0.0_f64, 0.0, None);
        for step in 1..=90 {
            // A body that moves as told stays where it is put, so it goes down in small moves.
            for part in 1..=8 {
                let sunk = 0.05 * H * (f64::from(step - 1) + f64::from(part) / 8.0);
                let mut pose = world.scene.body_pose(block).unwrap();
                pose.position.y = start - sunk;
                world.scene.set_body_pose(block, pose).unwrap();
                world.scene.set_body_velocity(block, down).unwrap();
                beam.step(&mut world, H / 8.0, &mut |_, _| Ok(())).unwrap();
            }
            let sunk = start - world.scene.body_pose(block).unwrap().position.y;
            assert!((sunk - 0.05 * H * f64::from(step)).abs() < 1e-9, "{sunk}");
            if beam.torn() > 0.0 && first.is_none() {
                first = Some(most);
                println!(
                    "{segments} cells: first tear at {:.2} mm after {most:.1} N m, by hand {hand}",
                    1e3 * sunk
                );
            }
            if beam.moment > most {
                (most, at) = (beam.moment, sunk);
            }
            if step % 5 == 0 {
                println!(
                    "{segments} cells, {:.2} mm down: {:.1} N m, torn {:.3}, {:.2} J",
                    1e3 * sunk,
                    beam.moment,
                    beam.torn(),
                    beam.spent
                );
            }
        }
        println!(
            "{segments} cells: at most {most:.1} N m at {:.2} mm, by hand {hand}",
            1e3 * at
        );
        assert!((first.unwrap() - hand).abs() < 0.1 * hand);
        assert!((most - hand).abs() < 0.1 * hand);
    }

    /// The strike of the stage: the torn joints alone take what tearing this wood across takes, and with
    /// everything else that is counted for itself they make up what the block loses, within 2 %.
    #[test]
    #[ignore = "takes long: twenty cells down to the last joint"]
    fn the_strike_spends_what_the_wood_needs() {
        let (mut world, block, mut beam) = scene(MASS, 0.9);
        let falling = |world: &RigidWorld| {
            let v = world.scene.body_velocity(block).unwrap();
            let spin = 0.5
                * v.angular
                    .dot(rigid::box_inertia(MASS, HALF_BLOCK) * v.angular);
            let y = world.scene.body_pose(block).unwrap().position.y;
            0.5 * MASS * v.linear.length_squared() + spin + MASS * 9.81 * y
        };
        let wood = |beam: &Beam| {
            let mut sum = 0.0;
            for f in beam.wood.fibers() {
                let turned = f.motion.pose.rotation.conjugate() * f.motion.angular_velocity;
                let v = f.motion.linear_velocity.length_squared() * f.mass.mass;
                sum += 0.5 * (v + turned.dot(f.mass.inertia * turned));
                sum += f.mass.mass * 9.81 * f.center().y;
            }
            sum
        };
        let (block_before, wood_before) = (falling(&world), wood(&beam));
        let mut steps = 0;
        while !beam.broken() {
            beam.step(&mut world, H, &mut |_, _| Ok(())).unwrap();
            steps += 1;
            assert!(steps < 240, "it holds");
        }
        let lost = block_before - falling(&world);
        let moved = wood(&beam) - wood_before;
        let l = beam.losses;
        let sum = beam.spent + moved + beam.bent + l.damping + l.contact + l.stepping;
        println!(
            "STRIKE apart at {:.4} s, block at {:.3} m/s: torn joints {:.2} J; the block lost {lost:.2} J; wood moving and raised {moved:.2}, still bent {:.2}, damping {:.2}, contact {:.2}, time step {:.2}; sum {sum:.2} J, {:+.2} %",
            f64::from(steps) * H,
            world.scene.body_velocity(block).unwrap().linear.y,
            beam.spent,
            beam.bent,
            l.damping,
            l.contact,
            l.stepping,
            100.0 * (sum / lost - 1.0)
        );
        assert!((sum - lost).abs() < 0.02 * lost, "{sum} J of {lost} J");
        assert!((18.8..=23.5).contains(&beam.spent), "{} J", beam.spent);
    }

    /// The block breaks the beam from 0.9 m, and also with two thirds of that energy.
    #[test]
    fn the_falling_block_breaks_the_beam() {
        for above in [0.9, 0.6] {
            assert!(run(MASS, above, 0.8).1, "it holds a fall of {above} m");
        }
    }
}
