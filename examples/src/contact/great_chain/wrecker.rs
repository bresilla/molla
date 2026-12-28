//! Stages 6 to 8: a ball that falls into a cup lifts a gate, the wrecking ball behind it swings
//! into a wall of loose bricks, and the bricks press a trough down whose other end opens the silo.

use super::kit::{Kit, Stuff, free_ball, free_box, hinge, slide, stuff};
use crate::harness::prelude::*;
use eframe::egui::Color32;

/// Lever of the cup: lengths from its hinge to the middle of the cup and to its cross end.
const LONG: f64 = 0.34;
const SHORT: f64 = 0.11;
const LEVER_MASS: f64 = 0.12;
const GATE_MASS: f64 = 0.10;
const WRECKER: f64 = 0.07;
/// Start of the wrecking ball, seen from the lever's hinge.
const HELD: Vec3 = Vec3::new(0.22, 0.15, 0.0);
const WRECKER_MASS: f64 = 2.5;
const STRING: f64 = 0.75;
/// Half the width of the slot in the gate that lets the string through.
const SLOT: f64 = 0.018;
/// How far the wrecking ball is held aside (rad).
const ASIDE: f64 = 0.611;
const BRICK: Vec3 = Vec3::new(0.03, 0.025, 0.05);
/// Colours of the bricks in turn: they lie without gaps, so one colour would hide the joints.
const SHADES: [Color32; 5] = [
    palette::BRICK,
    Color32::from_rgb(232, 138, 96),
    Color32::from_rgb(158, 66, 52),
    Color32::from_rgb(214, 116, 80),
    Color32::from_rgb(178, 82, 62),
];
/// Which of them each brick has, course by course from below: no two alike touch, and no stripes.
const ORDER: [usize; 31] = [
    0, 3, 1, 4, 2, 4, 0, 2, 3, 1, 3, 4, 0, 3, 2, 0, 1, 4, 0, 4, 2, 3, 4, 1, 3, 0, 1, 2, 0, 4, 3,
];
const LAYERS: usize = 7;
/// Friction between dry bricks: 0.48 at 0.1 MPa up to 0.62 at 0.5 MPa were measured on concrete bricks
/// (Materials 2015, 8, 5489, table 2); this wall presses far less.
const GRIP: f64 = 0.5;
/// Height above the wall's foot at which the ball hits it.
const HIT: f64 = 0.10;
const BRICK_DENSITY: f64 = 700.0;
/// Trough seen from the place where the ball hits the wall, and the lengths of its lever to the trough and to the tip.
const TROUGH: Vec3 = Vec3::new(0.34, -0.45, 0.0);
const ARM: f64 = 0.30;
const TIP: f64 = 0.20;
const TROUGH_MASS: f64 = 0.5;
/// Weight that the bricks lift 5 cm at the lever's end, as tested (N).
#[cfg(test)]
pub const LIFTS: f64 = 2.25 * 9.81;

/// How far the wrecking ball has moved from its start when it is at the wall (m).
pub const WAY: f64 = 0.44;

pub struct Wrecker {
    pub lever: BodyHandle,
    pub gate: BodyHandle,
    pub ball: BodyHandle,
    pub bricks: Vec<BodyHandle>,
    pub trough: BodyHandle,
    /// Tip of the trough's lever that opens the silo.
    pub tip: Vec3,
    /// Foot of the wall.
    pub foot: Vec3,
}

fn along(at: [f64; 3]) -> Transform {
    Transform::from_translation(Vec3::from_array(at))
}

/// Middle of the cup's opening for a lever whose hinge is at `at`.
pub fn cup(at: Vec3) -> Vec3 {
    at + Vec3::new(-LONG, 0.065, 0.0)
}

pub fn add(kit: &mut Kit, world: &mut RigidWorld, at: Vec3) -> Result<Wrecker> {
    let mut wall = Wall {
        grip: GRIP,
        hit: HIT,
        ball: WRECKER_MASS,
        thick: BRICK.x,
    };
    // Another wall for a trial picture: half its thickness, height of the hit, mass of the ball.
    if let Ok(trial) = std::env::var("GREAT_CHAIN_WALL") {
        let numbers: Vec<f64> = trial.split(',').filter_map(|n| n.parse().ok()).collect();
        [wall.thick, wall.hit, wall.ball] = numbers[..].try_into()?;
    }
    with_wall(kit, world, at, wall)
}

/// Friction of the bricks, height of the hit, and mass of the wrecking ball.
#[derive(Clone, Copy)]
struct Wall {
    /// Half the thickness of the wall; its bricks weigh the same whatever it is.
    thick: f64,
    grip: f64,
    hit: f64,
    ball: f64,
}

fn with_wall(kit: &mut Kit, world: &mut RigidWorld, at: Vec3, wall: Wall) -> Result<Wrecker> {
    let Wall {
        grip, hit, thick, ..
    } = wall;
    let coral = stuff(0.2, palette::CORAL);
    let inertia = Vec3::new(2e-4, 1.2e-3, 1.2e-3);
    let pose = Transform::from_translation(at);
    let lever = rigid::body(world, pose, LEVER_MASS, inertia)?;
    let half = 0.5 * (LONG + SHORT);
    let bar = Vec3::new(half, 0.006, 0.02);
    kit.block(
        world,
        lever,
        along([-0.5 * (LONG - SHORT), 0.0, 0.0]),
        bar,
        coral,
    )?;
    for side in [-0.055, 0.055] {
        let wall = Vec3::new(0.005, 0.017, 0.055);
        kit.block(world, lever, along([side - LONG, 0.022, 0.0]), wall, coral)?;
        let wall = Vec3::new(0.05, 0.017, 0.005);
        kit.block(world, lever, along([-LONG, 0.022, side]), wall, coral)?;
    }
    let cross = Vec3::new(0.006, 0.009, 0.11);
    kit.block(world, lever, along([SHORT, 0.009, 0.0]), cross, coral)?;
    // A little heavier than the empty cup, so that the lever lies on its stop until the ball comes.
    kit.weight(lever, Vec3::new(0.085, -0.027, 0.0), 0.26);
    kit.weigh(world, lever, LEVER_MASS)?;
    hinge(world, lever, at, Some([0.0, 0.6]))?;

    let rose = stuff(0.1, palette::ROSE);
    let held = at + HELD;
    // The ball leans on the edges of a slot, through which its string passes when the gate rises.
    let bar = held + Vec3::X * ((WRECKER * WRECKER - SLOT * SLOT).sqrt() + 0.006);
    let pose = Transform::from_translation(bar);
    let gate = rigid::body(world, pose, GATE_MASS, Vec3::new(3e-4, 4e-4, 3e-4))?;
    let mut part = |at, half: [f64; 3]| kit.block(world, gate, along(at), half.into(), rose);
    let prong = 0.5 * (0.10 - SLOT);
    for side in [-SLOT - prong, SLOT + prong] {
        part([0.0, 0.004, side], [0.006, 0.012, prong])?;
    }
    // The halves meet in a bar behind the string, over the ball.
    part([-0.05, 0.09, 0.0], [0.006, 0.006, 0.10])?;
    for side in [-0.095, 0.095] {
        part([0.0, -0.06, side], [0.006, 0.065, 0.006])?;
        part([-0.095, -0.124, side], [0.10, 0.006, 0.006])?;
        part([0.0, 0.05, side], [0.006, 0.046, 0.006])?;
        part([-0.022, 0.09, side], [0.028, 0.006, 0.006])?;
    }
    slide(world, gate, Vec3::Y, [0.0, 0.3])?;

    let pivot = held + STRING * Vec3::new(ASIDE.sin(), ASIDE.cos(), 0.0);
    let iron = Stuff {
        bounce: 0.2,
        ..stuff(0.1, palette::GRAPHITE)
    };
    let ball = free_ball(kit, world, held, WRECKER, wall.ball, iron)?;
    hinge(world, ball, pivot, None)?;
    kit.show(ball, vec![Vec3::ZERO, pivot - held], 0.004, palette::STEEL);

    let foot = pivot + Vec3::new(WRECKER + 0.005 + thick, -STRING - hit, 0.0);
    let shelf = rigid::fixed(world, Transform::from_translation(foot))?;
    let board = Vec3::new(thick + 0.004, 0.015, 0.2);
    let look = stuff(0.7, palette::GRAPHITE);
    kit.block(world, shelf, along([0.0, -0.015, 0.0]), board, look)?;
    let mut bricks = Vec::new();
    for layer in 0..LAYERS {
        let whole = [(-1.5, 1.0), (-0.5, 1.0), (0.5, 1.0), (1.5, 1.0)];
        let split = [
            (-1.75, 0.5),
            (-1.0, 1.0),
            (0.0, 1.0),
            (1.0, 1.0),
            (1.75, 0.5),
        ];
        let course: &[(f64, f64)] = if layer % 2 == 0 { &whole } else { &split };
        for &(place, share) in course {
            let z = place * (2.0 * BRICK.z + 0.002);
            let y = BRICK.y * (2 * layer + 1) as f64;
            let pose = Transform::from_translation(foot + Vec3::new(0.0, y, z));
            let half = Vec3::new(thick, BRICK.y, share * BRICK.z);
            let mass = BRICK_DENSITY * 8.0 * BRICK.x * BRICK.y * half.z;
            let clay = stuff(grip, SHADES[ORDER[bricks.len() % ORDER.len()]]);
            bricks.push(free_box(kit, world, pose, half, mass, clay)?);
        }
    }

    let teal = stuff(0.5, palette::TEAL);
    let hub = foot + Vec3::Y * hit + TROUGH + Vec3::X * ARM;
    let pose = Transform::from_translation(hub);
    let trough = rigid::body(world, pose, TROUGH_MASS, Vec3::new(0.01, 0.05, 0.05))?;
    for (at, half) in [
        ([-ARM, 0.0, 0.0], [0.20, 0.008, 0.24]),
        ([-ARM - 0.205, 0.06, 0.0], [0.006, 0.06, 0.24]),
        ([-ARM + 0.205, 0.06, 0.0], [0.006, 0.06, 0.24]),
        ([-ARM, 0.06, -0.245], [0.20, 0.06, 0.006]),
        ([-ARM, 0.06, 0.245], [0.20, 0.06, 0.006]),
        ([0.05, 0.0, 0.0], [0.15, 0.01, 0.02]),
    ] {
        kit.block(world, trough, along(at), Vec3::from_array(half), teal)?;
    }
    let low = Vec3::new(0.22, -0.042, 0.0);
    kit.weight(trough, low, 0.70);
    let hanger = vec![Vec3::new(0.185, -0.004, 0.0), low];
    kit.show(trough, hanger, 0.0025, palette::STEEL);
    kit.weigh(world, trough, TROUGH_MASS)?;
    hinge(world, trough, hub, Some([0.0, 0.4]))?;
    let stand = rigid::fixed(world, Transform::IDENTITY)?;
    let steel = stuff(0.5, palette::STEEL);
    let mut hold = |kit: &mut Kit, x: f64, y: f64, front: f64, on: BodyHandle| {
        let back = at.z - 0.30;
        let post = vec![Vec3::new(x, 0.0, back), Vec3::new(x, y + 0.012, back)];
        kit.rod(world, stand, post, 0.012, steel)?;
        let arm = vec![Vec3::new(x, y, back), Vec3::new(x, y, front)];
        kit.show(stand, arm, 0.007, palette::STEEL);
        kit.bears(&[on]);
        Ok::<(), Box<dyn std::error::Error>>(())
    };
    hold(kit, at.x, at.y, at.z + 0.03, lever)?;
    let under = at + Vec3::new(0.035, -0.012, 0.0);
    let stop = vec![
        Vec3::new(at.x, under.y, at.z - 0.30),
        under - Vec3::Z * 0.30,
        under + Vec3::Z * 0.03,
    ];
    kit.show(stand, stop, 0.006, palette::STEEL);
    kit.bears(&[lever]);
    hold(kit, pivot.x, pivot.y, at.z + 0.03, ball)?;
    hold(kit, foot.x, foot.y - 0.037, at.z + 0.15, shelf)?;
    // Below the way of the wrecking ball.
    let low = at.y - 0.015;
    for side in [-0.112, 0.112] {
        let x = bar.x + 0.014;
        let rail = vec![
            Vec3::new(x, low, at.z + side),
            Vec3::new(x, bar.y + 0.12, at.z + side),
        ];
        kit.show(stand, rail, 0.005, palette::STEEL);
        kit.bears(&[gate]);
    }
    hold(kit, bar.x + 0.014, low, at.z + 0.112, gate)?;
    // The trough's axle rests on two posts close to its lever: bricks that miss the trough fall past them.
    let ends = [-0.045, 0.045].map(|z| hub + Vec3::Z * z);
    for end in ends {
        kit.rod(world, stand, vec![end.with_y(0.0), end], 0.012, steel)?;
    }
    kit.show(stand, ends.to_vec(), 0.007, palette::STEEL);
    kit.bears(&[trough]);
    Ok(Wrecker {
        lever,
        gate,
        ball,
        bricks,
        trough,
        tip: hub + Vec3::X * TIP,
        foot,
    })
}

#[cfg(test)]
mod tests {
    use super::super::kit::slide;
    use super::*;

    /// The wall falls and the trough tips however the light ball comes: up to 1 mm off to any side and
    /// 10 mm higher or lower, which is 4 ms earlier or later.
    #[test]
    fn the_wall_falls_for_eight_starts() {
        for grip in [0.33, GRIP, 0.75] {
            let wall = Wall {
                grip,
                hit: HIT,
                ball: WRECKER_MASS,
                thick: BRICK.x,
            };
            let bad = eight_starts(wall);
            assert!(bad.is_empty(), "friction {grip}: starts {bad:?}");
        }
    }

    /// The starts of `wall` that do not open the gate for good.
    fn eight_starts(wall: Wall) -> Vec<i32> {
        let mut bad = Vec::new();
        for k in 0..8 {
            // A little turned, or some directions would only mirror others.
            let (sin, cos) = (f64::from(k) * std::f64::consts::FRAC_PI_4 + 0.2).sin_cos();
            let high = if k % 2 == 0 { 0.010 } else { -0.010 };
            let off = Vec3::new(1e-3 * cos, high, 1e-3 * sin);
            let seen = run_with(wall, Some(0.12), off, 2.25, 3.0);
            println!(
                "START {k}, wall {} mm, hit {} m, ball {} kg, friction {}: off by {:.1} mm: lift {:.3} m, bricks {} most, {} stay, at the end {:.3}, holds {:.2}, faults {:?}",
                2e3 * wall.thick,
                wall.hit,
                wall.ball,
                wall.grip,
                1e3 * off,
                seen.lift,
                seen.most,
                seen.stay,
                seen.last,
                seen.holds,
                seen.faults
            );
            if !seen.good() {
                bad.push(k);
            }
        }
        bad
    }

    /// The same for walls from the environment, such as WALLS="0.03,0.22,1.5;0.02,0.10,2.5": half the
    /// thickness, height of the hit, mass of the ball.
    #[test]
    #[ignore = "a probe, run by hand"]
    fn eight_starts_of_other_walls() {
        let walls = std::env::var("WALLS").unwrap();
        std::thread::scope(|scope| {
            for wall in walls.split(';') {
                let numbers: Vec<f64> = wall.split(',').map(|n| n.parse().unwrap()).collect();
                let [thick, hit, ball] = numbers[..] else {
                    panic!("three numbers for a wall")
                };
                for grip in [0.33, 0.5, 0.75] {
                    let wall = Wall {
                        thick,
                        grip,
                        hit,
                        ball,
                    };
                    scope.spawn(move || {
                        let bad = eight_starts(wall);
                        println!(
                            "WALL {} mm, hit {hit} m, ball {ball} kg, friction {grip}: bad starts {bad:?}",
                            2e3 * thick
                        );
                    });
                }
            }
        });
    }

    /// Without the ball the lever lies on its stop and never comes near the gate, 2 mm above it.
    #[test]
    fn the_empty_lever_leaves_the_gate_alone() {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        let mut kit = Kit::default();
        let stage = add(&mut kit, &mut world, Vec3::Y * 1.75).unwrap();
        let mut seen = Touches::default();
        seen.name(stage.lever, "lever");
        seen.name(stage.gate, "gate");
        for step in 1..=1500 {
            world.step(H).unwrap();
            seen.watch(&world, f64::from(step) * H).unwrap();
        }
        let turn = world.scene.body_pose(stage.lever).unwrap().rotation * Vec3::X;
        println!("lever turned {:.5} rad\n{}", turn.y, seen.story());
        assert!(turn.y.abs() < 1e-3);
        assert!(!seen.story().contains("gate rests on lever"));
        assert!(seen.touches_of("lever").is_empty());
    }

    const H: f64 = 1.0 / 300.0;

    /// Mass on the lever's tip that stands for the silo's gate with the friction of the sand, until that
    /// has been measured (kg); the runs lift half as much again.
    const GATE_NEEDS: f64 = 1.5;
    /// Turn at which the trough is at its stop (rad).
    const AT_STOP: f64 = 0.38;

    impl Seen {
        /// The trough is at its stop and stays there, held by half as much again as it needs, and every
        /// part was set off by the one before.
        fn good(&self) -> bool {
            self.last > AT_STOP && self.holds >= 1.5 && self.faults.is_empty()
        }
    }

    struct Seen {
        /// Highest speed of the wrecking ball, turn of the trough and lift of the silo's gate.
        swing: f64,
        turn: f64,
        /// Turn of the trough at the end.
        last: f64,
        /// Weight of the bricks in the trough at the end, as a share of what holds the silo's gate open.
        holds: f64,
        lift: f64,
        /// Farthest any brick moved before the wrecking ball was free.
        settled: f64,
        /// Farthest any brick moved after its first half second.
        drift: f64,
        /// Most bricks in the trough at any time, and at the end.
        most: usize,
        stay: usize,
        /// Where the parts did not set each other off as planned.
        faults: Vec<String>,
    }

    /// A ball of `mass` falls into the cup, or none, and the trough lifts a gate of `gate` (kg)
    /// that stands for the silo's with the friction of the sand.
    fn run(mass: Option<f64>, gate: f64, seconds: f64) -> Seen {
        let wall = Wall {
            grip: GRIP,
            hit: HIT,
            ball: WRECKER_MASS,
            thick: BRICK.x,
        };
        run_with(wall, mass, Vec3::ZERO, gate, seconds)
    }

    fn run_with(wall_kind: Wall, mass: Option<f64>, off: Vec3, gate: f64, seconds: f64) -> Seen {
        let mut world = RigidWorld::new().unwrap();
        world.solver.substeps = 4;
        rigid::ground(&mut world, 0.5).unwrap();
        let mut kit = Kit::default();
        let at = Vec3::Y * 1.75;
        let stage = with_wall(&mut kit, &mut world, at, wall_kind).unwrap();
        let mut touches = Touches::default();
        touches.name(stage.lever, "lever");
        touches.name(stage.gate, "gate");
        touches.name(stage.ball, "wrecking ball");
        touches.name(stage.trough, "trough");
        for &brick in &stage.bricks {
            touches.name(brick, "wall");
        }
        let steel = stuff(0.1, palette::STEEL);
        if let Some(mass) = mass {
            let above = cup(at) + Vec3::Y * 0.32 + off;
            let light = free_ball(&mut kit, &mut world, above, 0.035, mass, steel).unwrap();
            touches.name(light, "light ball");
        }
        let half = Vec3::new(0.03, 0.03, 0.05);
        let start = Transform::from_translation(stage.tip + Vec3::Y * 0.0405);
        let silo = free_box(&mut kit, &mut world, start, half, gate, steel).unwrap();
        slide(&mut world, silo, Vec3::Y, [0.0, 0.3]).unwrap();
        touches.name(silo, "silo gate");
        let place = |world: &RigidWorld, body| world.scene.body_pose(body).unwrap().position;
        let mut wall: Vec<Vec3> = stage.bricks.iter().map(|&b| place(&world, b)).collect();
        let mut seen = Seen {
            swing: 0.0,
            turn: 0.0,
            last: 0.0,
            holds: 0.0,
            lift: 0.0,
            settled: 0.0,
            drift: 0.0,
            most: 0,
            stay: 0,
            faults: Vec::new(),
        };
        for step in 0..(seconds / H) as usize {
            world.step(H).unwrap();
            touches.watch(&world, (step + 1) as f64 * H).unwrap();
            let speed = world.scene.body_velocity(stage.ball).unwrap().linear;
            seen.swing = seen.swing.max(speed.length());
            let side = world.scene.body_pose(stage.trough).unwrap().rotation * Vec3::X;
            let tray = world.scene.body_pose(stage.trough).unwrap();
            let inside = |brick: &&BodyHandle| {
                let p = tray.inverse_transform_point(place(&world, **brick)) + Vec3::X * ARM;
                p.x.abs() < 0.2 && p.z.abs() < 0.24 && (0.0..0.15).contains(&p.y)
            };
            let count = stage.bricks.iter().filter(inside).count();
            seen.most = seen.most.max(count);
            seen.stay = count;
            if seen.turn <= 0.05 && side.y > 0.05 {
                println!(
                    "the trough tips at {:.2} s with {count} bricks in it or less than 15 cm above its floor",
                    f64::from(step as u32) * H
                );
            }
            seen.turn = seen.turn.max(side.y);
            seen.last = side.y;
            seen.lift = seen.lift.max(place(&world, silo).y - start.position.y);
            let farthest = stage
                .bricks
                .iter()
                .zip(&wall)
                .fold(0.0, |far: f64, (&brick, from)| {
                    far.max((place(&world, brick) - from).length())
                });
            match step {
                60 => seen.settled = farthest,
                150 => wall = stage.bricks.iter().map(|&b| place(&world, b)).collect(),
                151.. => seen.drift = seen.drift.max(farthest),
                _ => {}
            }
        }
        let hub = world.scene.body_pose(stage.trough).unwrap();
        let own = world.scene.body_mass_properties(stage.trough).unwrap();
        let own = own.mass * (hub.transform_point(own.local_com).x - hub.position.x);
        let tip = hub.transform_point(Vec3::X * TIP).x - hub.position.x;
        let mut bricks = 0.0;
        for &brick in &stage.bricks {
            let at = place(&world, brick);
            let p = hub.inverse_transform_point(at) + Vec3::X * ARM;
            if p.x.abs() < 0.2 && p.z.abs() < 0.24 && (0.0..0.15).contains(&p.y) {
                let mass = world.scene.body_mass_properties(brick).unwrap().mass;
                bricks += mass * (hub.position.x - at.x);
            }
        }
        seen.holds = bricks / (GATE_NEEDS * tip + own);
        seen.faults = touches.faults(&[
            Link::hits("light ball", "lever"),
            Link::hits("lever", "gate"),
            Link::after("gate", "wrecking ball"),
            Link::hits("wrecking ball", "wall"),
            Link::hits("wall", "trough"),
            Link::hits("trough", "silo gate"),
        ]);
        println!(
            "of {} bricks at most {} were in it, {} at the end",
            stage.bricks.len(),
            seen.most,
            seen.stay
        );
        println!(
            "ball {mass:?}, gate {gate} kg: swing {:.2} m/s, turn {:.3}, lift {:.3} m, settled {:.4} m, drift {:.6} m",
            seen.swing, seen.turn, seen.lift, seen.settled, seen.drift
        );
        seen
    }

    #[test]
    fn the_ball_frees_the_wrecker_and_the_bricks_open_the_silo() {
        let seen = run(Some(0.12), 1.5, 3.0);
        assert!(seen.settled < 0.006, "{}", seen.settled);
        assert!(seen.swing > 1.0 && seen.turn > 0.2 && seen.lift > 0.05);
    }

    /// Two thirds of the ball's weight free the wrecker, and the bricks lift one and a half times
    /// the gate.
    #[test]
    fn a_third_less_is_enough() {
        let seen = run(Some(0.08), 2.25, 3.0);
        assert!(seen.swing > 1.0 && seen.turn > 0.2 && seen.lift > 0.05);
    }

    /// Smooth bricks do the same: the chain does not hang on how rough they are.
    #[test]
    fn smoother_bricks_open_the_silo_too() {
        let wall = Wall {
            grip: 0.4,
            hit: HIT,
            ball: WRECKER_MASS,
            thick: BRICK.x,
        };
        let seen = run_with(wall, Some(0.12), Vec3::ZERO, 1.5, 3.0);
        assert!(seen.settled < 0.006, "{}", seen.settled);
        assert!(seen.swing > 1.0 && seen.turn > 0.2 && seen.lift > 0.05);
    }

    /// Tries heights of the hit and weights of the ball with smooth and rough bricks: a tool, not a check.
    #[test]
    #[ignore = "a probe, run by hand"]
    fn where_to_hit_the_wall() {
        let settings = [0.02, 0.015].map(|thick| [0.10, 0.16, 0.20].map(|hit| (thick, hit)));
        std::thread::scope(|scope| {
            for (thick, hit) in settings.into_iter().flatten() {
                scope.spawn(move || {
                    for ball in [1.5, 2.5] {
                        for grip in [0.33, 0.5, 0.75] {
                            let wall = Wall {
                                thick,
                                grip,
                                hit,
                                ball,
                            };
                            let seen = run_with(wall, Some(0.12), Vec3::ZERO, 2.25, 3.0);
                            println!(
                                "HIT {hit} m, wall {} mm, ball {ball} kg, friction {grip}: turn {:.3}, at the end {:.3}, holds {:.2}, lift {:.3} m, bricks {} most, {} stay, drift {:.5} m, faults {:?}",
                                2e3 * thick,
                                seen.turn,
                                seen.last,
                                seen.holds,
                                seen.lift,
                                seen.most,
                                seen.stay,
                                seen.drift,
                                seen.faults
                            );
                        }
                    }
                });
            }
        });
    }

    /// Finds the heaviest gate that the bricks still lift: a tool, not a check.
    #[test]
    #[ignore = "a probe, run by hand"]
    fn how_much_the_lever_lifts() {
        for gate in [3.0, 4.0, 5.0, 6.0, 8.0] {
            if run(Some(0.12), gate, 3.0).lift < 0.05 {
                break;
            }
        }
    }

    /// The chain takes about five seconds to get here; the wall stands for eight.
    #[test]
    fn without_the_ball_nothing_moves() {
        let seen = run(None, 1.5, 8.0);
        assert!(seen.settled < 0.006 && seen.drift < 1e-4);
        assert!(seen.swing < 0.05 && seen.turn < 0.01 && seen.lift < 0.005);
    }
}
