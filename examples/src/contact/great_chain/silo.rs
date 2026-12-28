//! Stages 9 and 10: the gate of a silo is lifted, sand runs down a chute into the pan of a
//! balance, and the balance tips and pushes a rod up with its other end.

use super::kit::{Kit, hinge, slide, stuff};
use crate::harness::prelude::*;
use crate::harness::rigid::{Part, Solid};
use crate::harness::sand::{self, Sand};
use molla_core::{Pack, Unpack};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, SdfGrid};
use molla_math::SpatialVector;
use molla_solvers::granular_coupling::{GranularCoupling, GranularLink};

/// Cell of the sand's grid and thickness of the plates (m). Plates are at least four cells thick, or
/// grains slip through.
#[derive(Clone, Copy)]
pub struct Size {
    cell: f64,
    plate: f64,
    /// Farthest the gate can rise (m).
    lift: f64,
}
const FINE: Size = Size {
    cell: 0.005,
    plate: 0.02,
    lift: LIFT,
};
/// Silo behind row 2: half width and depth of its room, height of the floor at the chute, slope of the
/// floor (rad), opening under the front, height of the sand and of the walls above the floor at the
/// front. The floor runs on under the gate: on a level ledge there the sand closes its own way out.
const WIDE: f64 = 0.12;
const DEEP: f64 = 0.24;
const OUTLET: f64 = 0.98;
const SLOPE: f64 = 0.7;
const OPENING: f64 = 0.07;
const FILL: f64 = 0.24;
const TALL: f64 = 0.33;
/// Gate: half height, how deep it sits in the floor when closed, mass and lift.
const GATE: f64 = 0.075;
const SEAT: f64 = 0.012;
const GATE_MASS: f64 = 0.5;
const LIFT: f64 = 0.10;
/// Chute: z of its two ends and its slope (rad). It ends close to the pan, or slow grains fall short of
/// it; its side walls begin `BEHIND` the outlet, so that none slips out between silo and chute.
const CHUTE: [f64; 2] = [-0.71, -0.19];
const BEHIND: f64 = 0.06;
const STEEP: f64 = 0.61;
/// Balance, seen from the silo's middle on the floor: hinge, middle of the pan's floor and tip of
/// the other arm; half width and rim of the pan.
const PIVOT: Vec3 = Vec3::new(-0.70, 0.37, 0.0);
const PAN: Vec3 = Vec3::new(0.0, 0.44, 0.0);
const TIP: Vec3 = Vec3::new(-1.17, 0.42, 0.0);
const HALF: f64 = 0.15;
const RIM: f64 = 0.10;
/// Masses of pan and beam, and of the counterweight with its distance from the hinge.
const PAN_MASS: f64 = 2.0;
const BEAM_MASS: f64 = 1.0;
const WEIGHT: f64 = 12.0;
const WEIGHT_AT: f64 = -0.31;
/// Farthest the balance turns (rad).
const SWING: f64 = 0.18;
/// Time the sand gets to settle before anything touches it (s).
const SETTLE: f64 = 0.6;

pub struct Silo {
    at: Vec3,
    sand: Sand,
    grip: GranularCoupling,
    gate: BodyHandle,
    pub balance: BodyHandle,
    gate_start: f64,
    /// Time the sand has moved so far (s).
    moved: f64,
    /// Sand in the pan (kg).
    pub load: f64,
}

impl Size {
    /// Back and front of the silo's room in z.
    fn room(self) -> [f64; 2] {
        let front = CHUTE[0] - 2.0 * self.plate;
        [front - DEEP, front]
    }

    /// Height of the sloping floor below the front.
    fn front(self) -> f64 {
        floor(self.room()[1])
    }

    fn gate(self) -> Vec3 {
        Vec3::new(WIDE, GATE, 0.5 * self.plate)
    }
}

/// Height of the sloping floor at `z`.
fn floor(z: f64) -> f64 {
    OUTLET + (CHUTE[0] - z) * SLOPE.tan()
}

fn plates(size: Size) -> [(Vec3, Vec3); 5] {
    let half = 0.5 * size.plate;
    let out = HALF + size.plate;
    let mid = 0.5 * (RIM - size.plate);
    let up = 0.5 * (RIM + size.plate);
    [
        (Vec3::Y * -half, Vec3::new(out, half, out)),
        (Vec3::new(HALF + half, mid, 0.0), Vec3::new(half, up, out)),
        (Vec3::new(-HALF - half, mid, 0.0), Vec3::new(half, up, out)),
        (Vec3::new(0.0, mid, HALF + half), Vec3::new(out, up, half)),
        (Vec3::new(0.0, mid, -HALF - half), Vec3::new(out, up, half)),
    ]
}

/// Number of the front pane, which is left out of the picture so that the sand is seen.
const GLASS: usize = 2;

/// Fixed plates of silo and chute: middle, half extents and turn about X, seen from the silo's
/// middle on the floor.
fn walls(size: Size) -> Vec<(Vec3, Vec3, f64)> {
    let half = 0.5 * size.plate;
    let [back, front] = size.room();
    let top = size.front() + TALL;
    let wide = WIDE + size.plate;
    let long = 0.5 * (CHUTE[0] - back) / SLOPE.cos() + half;
    let between = 0.5 * (back + CHUTE[0]);
    let slope = Vec3::new(0.0, floor(between), between);
    let normal = Vec3::new(0.0, SLOPE.cos(), SLOPE.sin());
    let above = size.front() + OPENING;
    let mut out = vec![
        (
            Vec3::new(0.0, 0.5 * (0.90 + top), back - half),
            Vec3::new(wide, 0.5 * (top - 0.90), half),
            0.0,
        ),
        (slope - normal * half, Vec3::new(wide, half, long), SLOPE),
        (
            Vec3::new(0.0, 0.5 * (above + top), front + half),
            Vec3::new(WIDE, 0.5 * (top - above), half),
            0.0,
        ),
    ];
    let normal = Vec3::new(0.0, STEEP.cos(), STEEP.sin());
    let along = Vec3::new(0.0, -STEEP.sin(), STEEP.cos());
    let run = CHUTE[1] - CHUTE[0];
    let middle = Vec3::new(
        0.0,
        OUTLET - 0.02 - 0.5 * run * STEEP.tan(),
        0.5 * (CHUTE[0] + CHUTE[1]),
    );
    let long = 0.5 * run / STEEP.cos();
    out.push((middle - normal * half, Vec3::new(wide, half, long), STEEP));
    for side in [-1.0, 1.0] {
        let x = side * (WIDE + half);
        out.push((
            Vec3::new(x, 0.5 * (0.90 + top), 0.5 * (back - size.plate + CHUTE[0])),
            Vec3::new(
                half,
                0.5 * (top - 0.90),
                0.5 * (CHUTE[0] - back + size.plate),
            ),
            0.0,
        ));
        out.push((
            middle + normal * 0.04 + Vec3::X * x - along * (0.5 * BEHIND),
            Vec3::new(half, 0.04, long + 0.5 * BEHIND),
            STEEP,
        ));
    }
    out
}

fn single(v: Vec3) -> [f32; 3] {
    v.to_array().map(|x| x as f32)
}

impl Silo {
    /// Silo behind and balance below `at`, a place on the floor in the middle of row 2. Something
    /// that rises under `lifter` lifts the gate.
    pub fn add(kit: &mut Kit, world: &mut RigidWorld, at: Vec3, lifter: Vec3) -> Result<Self> {
        Self::sized(kit, world, at, lifter, FINE)
    }

    fn sized(
        kit: &mut Kit,
        world: &mut RigidWorld,
        at: Vec3,
        lifter: Vec3,
        size: Size,
    ) -> Result<Self> {
        let low = at + Vec3::new(-0.27, 0.0, -1.24);
        let high = at + Vec3::new(0.27, 1.5, 0.27);
        let mut config = GranularConfig::new(single(low), single(high));
        config.cell_size = size.cell as f32;
        config.wall_friction = 0.1;
        let spacing = config.particle_spacing();
        let mut sand = Sand::new(config, GranularMaterial::dry_sand())?;
        let stand = rigid::fixed(world, Transform::from_translation(at))?;
        let mut plates_of_sand = Vec::new();
        for (k, (middle, half, turn)) in walls(size).into_iter().enumerate() {
            let turned = Quat::from_rotation_x(turn);
            let shape = ColliderShape::Box {
                half_extents: single(half),
            };
            let turned_f = [turned.x, turned.y, turned.z, turned.w].map(|v| v as f32);
            plates_of_sand.push(
                Collider::new(shape, single(at + middle))
                    .with_rotation(turned_f)
                    .with_friction(0.2),
            );
            if k != GLASS {
                kit.plate(stand, Transform::new(middle, turned), half, palette::TEAL);
            }
        }
        sand.world.set_colliders(&plates_of_sand)?;
        let [back, front] = size.room();
        // Legs under the corners of the silo, and a pair under the lower end of the chute.
        let foot = CHUTE[1] - 0.05;
        let under = OUTLET - 0.02 - (foot - CHUTE[0]) * STEEP.tan() - size.plate / STEEP.cos();
        let side = WIDE + 0.5 * size.plate;
        for (z, top) in [
            (back - 0.5 * size.plate, 0.90),
            (CHUTE[0] - 0.5 * size.plate, 0.90),
            (foot, under),
        ] {
            for x in [-side, side] {
                let leg = vec![Vec3::new(x, 0.0, z), Vec3::new(x, top, z)];
                kit.show(stand, leg, 0.009, palette::STEEL);
            }
        }
        let from = at + Vec3::new(-WIDE, OUTLET, back);
        let to = at + Vec3::new(WIDE, size.front() + FILL, front);
        let inside = |p: Vec3| p.y > floor(p.z - at.z) + 0.25 * size.cell;
        sand.world
            .spawn_particles(&sand::seeds(single(from), single(to), spacing, |p| {
                inside(p).then_some((p.y / 0.04) as u32 % 2)
            }))?;

        let coral = stuff(0.1, palette::CORAL);
        let half = size.gate();
        let edge = floor(CHUTE[0] - size.plate);
        let start = at + Vec3::new(0.0, edge + half.y - SEAT, CHUTE[0] - half.z);
        let gate = rigid::body(
            world,
            Transform::from_translation(start),
            GATE_MASS,
            rigid::box_inertia(GATE_MASS, half),
        )?;
        kit.plate(gate, Transform::IDENTITY, half, palette::CORAL);
        let hang = lifter - start + Vec3::Y * 0.011;
        let before = half.z + 0.012;
        for (middle, half) in [
            (
                Vec3::new(0.5 * hang.x, hang.y, before),
                Vec3::new(0.5 * hang.x.abs() + 0.02, 0.01, 0.01),
            ),
            (
                Vec3::new(hang.x, hang.y, 0.5 * (hang.z + before)),
                Vec3::new(0.02, 0.01, 0.5 * (before - hang.z) + 0.02),
            ),
        ] {
            kit.block(
                world,
                gate,
                Transform::from_translation(middle),
                half,
                coral,
            )?;
        }
        slide(world, gate, Vec3::Y, [0.0, size.lift])?;

        let (balance, middle) = Self::balance(kit, world, at, size)?;
        let shape = plates(size);
        let reach = (HALF + size.plate + 0.03) as f32;
        let grid = SdfGrid::from_fn(
            [-reach, -0.09, -reach],
            [reach, RIM as f32 + 0.03, reach],
            0.5 * size.cell as f32,
            |p| {
                let p = Vec3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z));
                shape
                    .iter()
                    .map(|&(at, half)| {
                        rigid::box_distance(p, Transform::from_translation(at), half)
                    })
                    .fold(f64::INFINITY, f64::min) as f32
            },
        );
        let sdf = sand.world.add_sdf(grid)?;
        let gate_shape = ColliderShape::Box {
            half_extents: single(size.gate() + Vec3::X * size.plate),
        };
        let grip = GranularCoupling::new(
            world,
            &mut sand.world,
            vec![
                GranularLink::new(gate, gate_shape).with_friction(0.3),
                GranularLink::new(balance, ColliderShape::Grid { sdf })
                    .with_local(Transform::from_translation(middle))
                    .with_friction(0.5),
            ],
            1,
        )?;
        sand.read()?;
        Ok(Self {
            at,
            sand,
            grip,
            gate,
            balance,
            gate_start: start.y,
            moved: 0.0,
            load: 0.0,
        })
    }

    /// The balance, hung at its hinge, and the pan's place in it.
    fn balance(
        kit: &mut Kit,
        world: &mut RigidWorld,
        at: Vec3,
        size: Size,
    ) -> Result<(BodyHandle, Vec3)> {
        let pan = PAN - PIVOT;
        let mut boxes = plates(size)
            .map(|(middle, half)| (pan + middle, half))
            .to_vec();
        let beam = 0.5 * (TIP.x - PIVOT.x + pan.x);
        let half = 0.5 * (pan.x - TIP.x + PIVOT.x) + 0.01;
        let knob = TIP - PIVOT;
        let arm = [
            (Vec3::new(beam, 0.0, 0.0), Vec3::new(half, 0.01, 0.02)),
            (
                Vec3::new(knob.x, 0.5 * knob.y, 0.0),
                Vec3::new(0.012, 0.5 * knob.y, 0.02),
            ),
        ];
        let solid = |&(middle, half): &(Vec3, Vec3)| {
            (Transform::from_translation(middle), Solid::Box(half))
        };
        let mut parts = rigid::spread(PAN_MASS, &boxes.iter().map(solid).collect::<Vec<_>>());
        parts.extend(rigid::spread(
            BEAM_MASS,
            &arm.iter().map(solid).collect::<Vec<_>>(),
        ));
        let weight = Vec3::X * WEIGHT_AT;
        parts.push(Part {
            pose: Transform::from_translation(weight),
            solid: Solid::Ball(0.0716),
            mass: WEIGHT,
        });
        let body = rigid::body_of(world, Transform::from_translation(at + PIVOT), &parts)?;
        boxes.extend(arm);
        let violet = stuff(0.2, palette::VIOLET);
        for (middle, half) in boxes {
            let pose = Transform::from_translation(middle);
            kit.block(world, body, pose, half, violet)?;
        }
        kit.weight(body, weight, WEIGHT);
        hinge(world, body, at + PIVOT, Some([-SWING, 0.0]))?;
        let stand = rigid::fixed(world, Transform::from_translation(at + PIVOT))?;
        for side in [-0.05, 0.05] {
            let foot = Vec3::new(0.0, -PIVOT.y, side);
            kit.show(stand, vec![foot, Vec3::Z * side], 0.01, palette::STEEL);
        }
        let axle = vec![Vec3::Z * -0.05, Vec3::Z * 0.05];
        kit.show(stand, axle, 0.008, palette::STEEL);
        Ok((body, pan))
    }

    /// Where the balance pushes up.
    pub fn tip(at: Vec3) -> Vec3 {
        at + TIP
    }

    /// How far the gate is open (m).
    pub fn open(&self, world: &RigidWorld) -> f64 {
        let gate = world.scene.body_pose(self.gate);
        gate.map_or(f64::NAN, |p| p.position.y - self.gate_start)
    }

    /// Turn of the balance, positive when the pan goes down (rad).
    pub fn turned(&self, world: &RigidWorld) -> f64 {
        let pose = world.scene.body_pose(self.balance);
        pose.map_or(f64::NAN, |p| {
            let x = p.rotation * Vec3::X;
            -x.y.atan2(x.x)
        })
    }

    /// Whether the sand moves: it settles first and then rests until the gate rises.
    pub fn wants(&self, world: &RigidWorld) -> bool {
        self.moved < SETTLE || self.open(world) > 0.001
    }

    /// Moves `world` and the sand on by `h`; `advance` takes the world's own step.
    pub fn step(
        &mut self,
        world: &mut RigidWorld,
        h: f64,
        mut advance: impl FnMut(&mut RigidWorld, f64) -> Result<()>,
    ) -> Result<()> {
        self.moved += h;
        let mut failed = None;
        self.grip
            .step_with(world, &mut self.sand.world, h, |world, h| {
                if let Err(e) = advance(world, h) {
                    failed = Some(e);
                }
                Ok(())
            })?;
        failed.map_or(Ok(()), Err)
    }

    /// Adds a pull upwards to the loads on the gate, for a trial without the lever (N).
    pub fn pull(&self, world: &mut RigidWorld, force: f64) -> Result<()> {
        let load = SpatialVector::new(Vec3::Y * force, Vec3::ZERO);
        world.scene.add_body_wrench(self.gate, load)?;
        Ok(())
    }

    /// Reads the grains back and weighs what lies in the pan.
    pub fn read(&mut self, world: &RigidWorld) -> Result<()> {
        self.sand.read()?;
        let pose = world.scene.body_pose(self.balance)?;
        let pan = PAN - PIVOT;
        let held = self.sand.grains.iter().filter(|g| {
            let p = pose.inverse_transform_point(Vec3::from(g.position.map(f64::from))) - pan;
            p.x.abs() < HALF && p.z.abs() < HALF && (-0.02..RIM + 0.10).contains(&p.y)
        });
        self.load = held.count() as f64 * self.sand.grain_mass();
        Ok(())
    }

    /// Sand that has gone past the gate (kg).
    #[cfg(test)]
    fn passed(&self) -> f64 {
        let past = |g: &&molla_granular::Particle| f64::from(g.position[2]) - self.at.z > CHUTE[0];
        self.sand.grains.iter().filter(past).count() as f64 * self.sand.grain_mass()
    }

    /// Sand on the floor below silo and chute, short of the pan, and beside or beyond it (kg).
    #[cfg(test)]
    fn lost(&self) -> [f64; 3] {
        let mut out = [0.0; 3];
        for g in &self.sand.grains {
            let p = Vec3::from(g.position.map(f64::from)) - self.at;
            if p.y < 0.15 {
                let place = match p.z {
                    z if z < 0.5 * (CHUTE[0] + CHUTE[1]) => 0,
                    z if z < PAN.z - HALF => 1,
                    _ => 2,
                };
                out[place] += self.sand.grain_mass();
            }
        }
        out
    }

    /// Counts grains that were inside the pan and are outside it now without having been over its rim
    /// in between; `inside` keeps for each of them whether it was. Reads the grains.
    #[cfg(test)]
    fn through_the_pan(
        &mut self,
        world: &RigidWorld,
        plate: f64,
        inside: &mut Vec<bool>,
    ) -> Result<usize> {
        self.sand.read()?;
        inside.resize(self.sand.grains.len(), false);
        let pose = world.scene.body_pose(self.balance)?;
        let mut count = 0;
        for g in &self.sand.grains {
            let p =
                pose.inverse_transform_point(Vec3::from(g.position.map(f64::from))) - (PAN - PIVOT);
            let was = &mut inside[g.id as usize];
            let far = p.x.abs().max(p.z.abs());
            if p.y > RIM - 0.005 {
                *was = false;
            } else if far < HALF && p.y > 0.0 {
                *was = true;
            } else if *was && (far > HALF + plate || p.y < -plate) {
                *was = false;
                count += 1;
            }
        }
        Ok(count)
    }

    /// Grains that left silo, chute and pan before the gate opened, or lie on the floor now.
    pub fn spilled(&self) -> usize {
        let low = |g: &&molla_granular::Particle| f64::from(g.position[1]) < self.at.y + 0.15;
        self.sand.grains.iter().filter(low).count()
    }

    /// The sand, its grip on gate and balance, and how long it has moved; gate and balance are saved
    /// with their world.
    pub fn save(&self) -> Result<Vec<u8>> {
        let mut pack = Pack::new();
        pack.reals(&[self.moved, self.load]);
        pack.bytes(&self.sand.world.save()?);
        pack.bytes(&self.grip.save());
        Ok(pack.finish())
    }

    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut saved = Unpack::new(saved);
        let [moved, load] = saved.reals()?;
        self.sand.world.restore(saved.bytes()?)?;
        self.grip.restore(saved.bytes()?)?;
        saved.end()?;
        (self.moved, self.load) = (moved, load);
        self.sand.read()?;
        Ok(())
    }

    pub fn finite(&self) -> bool {
        self.sand.finite()
    }

    pub fn draw(&self, canvas: &mut Canvas) {
        let view = sand::GrainView {
            colors: &sand::LAYERS,
            hidden: &[],
            solid: &[],
            clear: &[],
            detail: 1,
            mirror: false,
        };
        self.sand.draw_grains(canvas, view);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: f64 = 1.0 / 300.0;
    /// Most the rod of stage 11 may weigh on the tip (N), and how far it has to rise (m).
    const ROD: f64 = 13.0;
    const RISE: f64 = 0.07;

    struct Seen {
        rise: f64,
        /// Sand in the pan when the balance starts to turn, and the most there was (kg).
        needed: f64,
        most: f64,
        early: usize,
        /// Most sand past the gate in a tenth of a second (kg/s), and when the tip is up (s after the gate).
        flow: f64,
        up: f64,
        /// Grains that went through the pan's floor or walls, where that is counted.
        through: usize,
    }

    /// How far the lever holds the gate up with the trough at its stop (m).
    const LEVER: f64 = 0.078;

    /// Lifts the gate after a second, or not, with a load of `rod` (N) on the tip.
    fn run(lifts: bool, rod: f64) -> Seen {
        sized(lifts, rod, FINE)
    }

    fn sized(lifts: bool, rod: f64, size: Size) -> Seen {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        let mut kit = Kit::default();
        let lifter = Vec3::new(-0.705, 1.074, -0.943);
        let mut silo = Silo::sized(&mut kit, &mut world, Vec3::ZERO, lifter, size).unwrap();
        let mut last = 0.0;
        let mut seen = Seen {
            rise: 0.0,
            needed: f64::NAN,
            most: 0.0,
            early: 0,
            flow: 0.0,
            up: f64::NAN,
            through: 0,
        };
        let mut inside = Vec::new();
        let knob = TIP - PIVOT;
        for step in 0..1800 {
            let pull = if lifts && step > 300 { 25.0 } else { 0.0 };
            let pose = world.scene.body_pose(silo.balance).unwrap();
            let com = world.scene.body_world_com(silo.balance).unwrap();
            let down = Vec3::NEG_Y * rod;
            let arm = pose.transform_point(knob) - com;
            let load = SpatialVector::new(down, arm.cross(down));
            let undo = |v: SpatialVector| SpatialVector::new(-v.linear, -v.angular);
            silo.pull(&mut world, pull).unwrap();
            world.scene.add_body_wrench(silo.balance, load).unwrap();
            if silo.wants(&world) {
                silo.step(&mut world, H, |world, h| Ok(world.step(h)?))
                    .unwrap();
            } else {
                world.step(H).unwrap();
            }
            silo.pull(&mut world, -pull).unwrap();
            world
                .scene
                .add_body_wrench(silo.balance, undo(load))
                .unwrap();
            if size.lift == LEVER && step > 300 {
                let count = silo.through_the_pan(&world, size.plate, &mut inside);
                seen.through += count.unwrap();
            }
            if step % 30 == 0 {
                silo.read(&world).unwrap();
                let passed = silo.passed();
                seen.flow = seen.flow.max((passed - last) / (30.0 * H));
                last = passed;
                let turned = silo.turned(&world);
                if seen.needed.is_nan() && turned > 0.01 {
                    seen.needed = silo.load;
                }
                seen.most = seen.most.max(silo.load);
                let rise = world.scene.body_pose(silo.balance).unwrap();
                seen.rise = seen.rise.max(rise.transform_point(knob).y - TIP.y);
                if seen.up.is_nan() && seen.rise > RISE {
                    seen.up = f64::from(step) * H - 1.0;
                }
                if step == 270 {
                    seen.early = silo.spilled();
                }
                if step % 60 == 0 {
                    println!(
                        "{:.2} s: gate {:.3} m, past it {passed:.2} kg, pan {:.2} kg, turned {turned:.3}, on the floor {}",
                        f64::from(step) * H,
                        silo.open(&world),
                        silo.load,
                        silo.spilled()
                    );
                }
            }
        }
        assert!(silo.finite());
        let [outlet, short, beyond] = silo.lost();
        println!(
            "lost: {outlet:.3} kg under silo and chute, {short:.3} kg short of the pan, {beyond:.3} kg beside or beyond it; still on the chute, on the rims or in the air: {:.3} kg; {} grains through the pan",
            silo.passed() - silo.load - outlet - short - beyond,
            seen.through
        );
        println!(
            "cell {} mm, plate {} mm, gate up to {} mm, lifts {lifts}, rod {rod} N: tip rises {:.3} m after {:.2} s, sand {:.2} of {:.2} kg, early {}, flow {:.2} kg/s",
            1e3 * size.cell,
            1e3 * size.plate,
            1e3 * size.lift,
            seen.rise,
            seen.up,
            seen.needed,
            seen.most,
            seen.early,
            seen.flow
        );
        seen
    }

    /// Saved while the sand runs, silo, gate and balance come back bit for bit, and go on as close as two
    /// runs from one state do. Not bit for bit: the card adds up the shares of the grains in the order its
    /// threads come, so no run of the sand repeats itself to the last digit.
    #[test]
    #[ignore = "needs the graphics card"]
    fn running_sand_goes_on_the_same() {
        let scene = || {
            let mut world = RigidWorld::new().unwrap();
            world.solver.substeps = 4;
            let lifter = Vec3::new(-0.705, 1.074, -0.943);
            let silo = Silo::add(&mut Kit::default(), &mut world, Vec3::ZERO, lifter).unwrap();
            (world, silo)
        };
        let step = |world: &mut RigidWorld, silo: &mut Silo, pull: f64| {
            silo.pull(world, pull).unwrap();
            if silo.wants(world) {
                silo.step(world, H, |world, h| Ok(world.step(h)?)).unwrap();
            } else {
                world.step(H).unwrap();
            }
            silo.pull(world, -pull).unwrap();
        };
        let (mut world, mut silo) = scene();
        (0..210).for_each(|_| step(&mut world, &mut silo, 0.0));
        (0..240).for_each(|_| step(&mut world, &mut silo, 25.0));
        silo.read(&world).unwrap();
        assert!(silo.passed() > 0.1, "no sand runs");
        let saved = (world.save().unwrap(), silo.save().unwrap());
        let (mut again, mut other) = scene();
        again.restore(&saved.0).unwrap();
        other.restore(&saved.1).unwrap();
        assert!(again.save().unwrap() == saved.0 && other.save().unwrap() == saved.1);
        let (mut third, mut twin) = scene();
        third.restore(&saved.0).unwrap();
        twin.restore(&saved.1).unwrap();
        for _ in 0..60 {
            step(&mut world, &mut silo, 25.0);
            step(&mut again, &mut other, 25.0);
            step(&mut third, &mut twin, 25.0);
        }
        let mut state = |world: &RigidWorld, silo: &mut Silo| {
            silo.read(world).unwrap();
            [silo.passed(), silo.open(world), silo.turned(world)]
        };
        let [on, back, control] = [
            state(&world, &mut silo),
            state(&again, &mut other),
            state(&third, &mut twin),
        ];
        // Mean distance of the same grains in two runs: what a saved state lacks would show here.
        let apart = |a: &Silo, b: &Silo| {
            let mut at = vec![Vec3::ZERO; a.sand.grains.len()];
            for g in &a.sand.grains {
                at[g.id as usize] = Vec3::from(g.position.map(f64::from));
            }
            let far = |g: &molla_granular::Particle| {
                at[g.id as usize].distance_squared(Vec3::from(g.position.map(f64::from)))
            };
            (b.sand.grains.iter().map(far).sum::<f64>() / at.len() as f64).sqrt()
        };
        let [first, second] = [apart(&silo, &other), apart(&other, &twin)];
        println!("grains apart: went on to restored {first:.3e} m, two restored {second:.3e} m");
        assert!(first <= 2.0 * second);
        println!("went on {on:?}, restored {back:?}, restored again {control:?}");
        for (k, limit) in [5e-3 * on[0], 1e-4, 1e-3].into_iter().enumerate() {
            assert!((on[k] - back[k]).abs() < limit);
        }
    }

    /// Flow of one silo with three grids, and of the one in the film: a tool, not a check.
    #[test]
    #[ignore = "a probe, run by hand"]
    fn flow_at_three_cell_sizes() {
        for (cell, plate) in [(0.015, 0.06), (0.0075, 0.06), (0.005, 0.06), (0.005, 0.02)] {
            sized(
                true,
                ROD,
                Size {
                    cell,
                    plate,
                    ..FINE
                },
            );
        }
    }

    /// The least way of the gate at which enough sand runs, below what the lever gives: a tool, not a
    /// check.
    #[test]
    #[ignore = "a probe, run by hand"]
    fn how_far_the_gate_has_to_rise() {
        for lift in [0.025, 0.035, 0.05] {
            sized(true, ROD, Size { lift, ..FINE });
        }
    }

    /// With the trough at its stop the lever holds the gate 78 mm up; that is enough.
    #[test]
    #[ignore = "needs a graphics card or a software driver"]
    fn the_sand_runs_at_the_lift_of_the_lever() {
        let seen = sized(
            true,
            ROD,
            Size {
                lift: LEVER,
                ..FINE
            },
        );
        assert!(seen.rise > RISE && seen.early == 0);
        assert!(seen.most > 1.5 * seen.needed);
        assert!(seen.up < 3.0, "{} s", seen.up);
        assert!(
            seen.through == 0,
            "{} grains go through the pan",
            seen.through
        );
    }

    /// The sand tips the balance, and there is one and a half times as much as that takes.
    #[test]
    #[ignore = "needs a graphics card or a software driver"]
    fn the_sand_lifts_the_rod() {
        let seen = run(true, ROD);
        assert!(seen.rise > RISE && seen.early == 0);
        assert!(seen.most > 1.5 * seen.needed);
        assert!(seen.up < 3.0, "{} s", seen.up);
    }

    #[test]
    #[ignore = "needs a graphics card or a software driver"]
    fn a_rod_half_as_heavy_again_rises_too() {
        assert!(run(true, 1.5 * ROD).rise > RISE);
    }

    /// One and a half times the 16.5 N that the sluice of stage 11 needed when it was first measured, with
    /// the gate no higher than the lever lifts it.
    #[test]
    #[ignore = "needs a graphics card or a software driver"]
    fn a_rod_that_needs_25_newtons_rises_too() {
        let size = Size {
            lift: LEVER,
            ..FINE
        };
        let seen = sized(true, 24.8, size);
        assert!(seen.rise > RISE && seen.early == 0);
    }

    /// A pull that grows by 15 N a second until the gate of the full silo has moved 2 mm: weight of the
    /// gate and friction of the sand on it together, against what the bricks' lever lifts.
    #[test]
    #[ignore = "needs a graphics card or a software driver"]
    fn the_lever_is_stronger_than_the_sand_on_the_gate() {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        let mut kit = Kit::default();
        let lifter = Vec3::new(-0.705, 1.074, -0.943);
        let mut silo = Silo::add(&mut kit, &mut world, Vec3::ZERO, lifter).unwrap();
        let gate = world.scene.body_mass_properties(silo.gate).unwrap().mass * 9.81;
        let mut pull = 0.0;
        for step in 0..1500 {
            if step > 300 {
                pull += 15.0 * H;
            }
            silo.pull(&mut world, pull).unwrap();
            silo.step(&mut world, H, |world, h| Ok(world.step(h)?))
                .unwrap();
            silo.pull(&mut world, -pull).unwrap();
            if silo.open(&world) > 0.002 {
                break;
            }
        }
        println!(
            "the gate moves at {pull:.1} N, {:.2} kg, taken so far: 1.5 kg; it weighs {gate:.1} N itself",
            pull / 9.81
        );
        assert!(silo.open(&world) > 0.002, "it holds {pull} N");
        assert!(1.5 * pull < super::super::wrecker::LIFTS, "{pull}");
    }

    #[test]
    #[ignore = "needs a graphics card or a software driver"]
    fn a_closed_silo_moves_nothing() {
        let seen = run(false, ROD);
        assert!(seen.rise < 0.002 && seen.most == 0.0 && seen.early == 0);
    }
}
