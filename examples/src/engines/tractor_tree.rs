use super::gears::Gears;
use super::sound::{self, Track};
use super::tractor_giant::{self, GiantLook, HITCH};
use super::tractor_recoil::Recoil;
use crate::harness::car::{self, Machine};
use crate::harness::follow::passing;
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tone;
use crate::render::draw::Camera;
use crate::trees::big_tree_foliage::Foliage;
use crate::trees::big_tree_model::{BEECH, YIELDING, rebound};
use crate::trees::big_tree_pictures::Pictures;
use crate::trees::big_tree_saves::{Next, Saved, Saves};
use crate::trees::big_tree_sim::{G, TreeSim};
use crate::trees::trunk_snap::SHAPE;
use molla_combustion::Tally;
use molla_solvers::cord_net::{Anchor, CordContact, CordMaterial, CordNet, CordObstacle};
use molla_solvers::strands::{Bond, ExplicitConfig, Relaxation};
use molla_solvers::vehicle::VehicleInput;
use molla_vehicle::{BrushTire, EngineRun, Gear, TireModel};
use std::cell::RefCell;
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

pub const SPEC: Spec = Spec {
    name: "tractor_tree",
    about: "Tractor of 30 tonnes, rope, and a trunk that splinters.",
    look_for: "the rope tightens and rises, the engine works harder, the light spokes show the tyres beginning to slip, and the trunk bends; its first fibres tear, then it splinters under the pull; the crown loses leaves and a few thin twigs as it falls, and breaks where it hits the ground, and the freed tractor speeds up a little while the rope falls slack behind it. Under the pull the tyres are wound up like springs; when the trunk gives way they push the tractor on faster than its wheels turn, so the slip drops below zero for a moment. Once the crown is down the driver brakes; the wheels lock, and for a moment the slip leaves the graph at the bottom, until the tractor stands. Engine, gears, tyres, rope and every strand of the wood are simulated and pull on each other. The film begins once the rope pulls with 64 kN; tightening it that far is simulated too, but not shown. Assumed: the grip of the tyres on concrete, 0.85, and 55 % of the weight on the front axle. How firmly the leaves hold on is an estimate too. The engine has no turbocharger, the joint of the tractor is locked because it drives straight, and the two tyres at each end of an axle count as one wheel. The splinters that fly off and lie around are pieces of the computed wood; their yellow colour and their points are only drawn. The air stands still and is not dragged along by the falling tree, and loose leaves probably sink too slowly, so they stay up longer than real ones. How the rope whips after the break and how the wood breaks where the crown hits the ground is shown, but no number is claimed for either.",
    view: View::Fixed(camera([2.0, 6.4, -2.2], 25.98, -1.67, -0.16)),
    seconds: 20.0,
    limits: Limits {
        budget: 6000.0,
        build_budget: 1800.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

/// Height of the rope on the stem (m).
const LOOP: f64 = 4.3;

/// Polyester rope of 64 mm: length (m), pieces, half its thickness (m).
const ROPE: f64 = 30.0;
const PIECES: usize = 100;
const THICK: f64 = 0.032;
const POLYESTER: CordMaterial = CordMaterial {
    stiffness: 4.5e6,
    damping: 1.2e4,
    density: 3.0,
};
/// Rope that lies slack between tractor and tree at the start (m).
const SLACK: f64 = 0.2;

/// Rolling resistance on concrete over the load: Zoz and Grisso, Traction and Tractor
/// Performance, ASAE 2003.
const ROLLING: f64 = 0.02;
const GRIP: f64 = 0.85;
/// How many times more firmly than estimated for single leaves they hold on here, itself an estimate.
const LEAVES: f64 = 3.0;
/// Longest step between rope, tractor and tree (s).
const STEP: f64 = 1.0e-3;
/// Until the driver drives off, and from the break to the brake (s).
const WAIT: f64 = 0.3;
const NOTICE: f64 = 1.75;
/// Lever of the driver: the engine turns at half of its largest speed, for a pull at 0.2 m/s.
const LEVER: f64 = 0.4;
/// Pulls (N): up to the first one the rope is drawn tight in steps of [`STEP`], from the second one
/// on in frames as in the film, which begins there.
const TIGHT: f64 = 6.0e4;
const FILM: f64 = 6.45e4;
/// Torn strands that turn the camera to the break and slow the film, and those that start the break.
const FIRST: usize = 3;
const RUNNING: usize = 20;
/// How long after the first tears the film shows the break ten times slower, and until when it shows
/// the fall eight times slower (s).
const TEARS: f64 = 0.25;
const FALLS: f64 = 1.3;
/// Pull at which the first strand tears in `trunk_snap`, where a winch pulls (kN). It was measured
/// with an earlier state of the wood.
const EXPECTED: f64 = 175.0;

/// Where the camera stands: behind the tree, a little to the side of the line to the tractor, so that
/// the torn side of the trunk, the rope and the tractor lie in one picture.
const EYE: Vec3 = Vec3::new(-23.5, 2.2, -4.7);
const WHOLE: Look = Look([2.0, 6.4, -2.2], 1.0);
const TRUNK: Look = Look([0.0, 2.5, -1.05], 3.6);
const CLOSE: Look = Look([0.05, 1.3, -0.35], 5.8);
const WIDE: Look = Look([2.0, 5.4, -1.9], 1.15);
const DOWN: Look = Look([4.0, 1.8, -1.6], 2.2);
/// Time the camera takes from one view to the next (s of film); it ends one move before the next.
const TAKE: f64 = 2.8;
/// Strongest joint of the wood, as a multiple of the mean.
const STRONGEST: f64 = 1.67;

/// Speed at which a stretched piece of the strongest wood springs back when it tears (m/s).
fn strongest_recoil() -> f64 {
    STRONGEST * BEECH.tension / (BEECH.young * BEECH.density).sqrt()
}

/// A point the camera looks at, and how many times its lens enlarges.
#[derive(Clone, Copy, PartialEq)]
struct Look([f64; 3], f64);

impl Look {
    fn camera(self) -> Camera {
        let back = EYE - Vec3::from_array(self.0);
        Camera {
            target: Vec3::from_array(self.0),
            yaw: back.x.atan2(back.z),
            pitch: (back.y / back.length()).asin(),
            distance: back.length(),
        }
    }

    /// On the way to another view that enlarges differently. One point of the picture stays in place
    /// while the lens opens or closes, so that nothing races across it.
    fn toward(self, to: Self, u: f64) -> Self {
        let zoom = self.1 * (to.1 / self.1).powf(passing(u));
        let way = (1.0 / zoom - 1.0 / self.1) / (1.0 / to.1 - 1.0 / self.1);
        let way = if self == to { 1.0 } else { way };
        let aim = Vec3::from_array(self.0).lerp(Vec3::from_array(to.0), way);
        Self(aim.to_array(), zoom)
    }
}

/// The camera now, the one it left, the number of its view and when it set off for it (s of film).
struct Shot {
    now: Look,
    from: Look,
    view: u32,
    since: f64,
}

fn tyre(radius: f64, load: f64) -> Arc<dyn TireModel> {
    let brush = BrushTire::from_slip_stiffness(radius, load, 0.12 * radius, 10.0, 8.0, GRIP);
    Arc::new(BrushTire {
        rolling_resistance: ROLLING,
        ..brush
    })
}

/// Work since the start (J).
#[derive(Clone, Copy, Default)]
struct Passed {
    crank: f64,
    wheels: f64,
    rolling: f64,
    slip: f64,
    /// Given back by the springs and dampers of the tyres.
    bounce: f64,
    /// Put into the rope at the hitch, and taken from it by the tree.
    hitch: f64,
    tree: f64,
}

/// Energies from the fuel to the wood up to one moment (J).
#[derive(Clone, Copy)]
struct Balance {
    fuel: f64,
    /// Exhaust, walls, leaks, friction, and what the gas and the pipes still hold.
    engine: f64,
    /// Lost in clutch and gears, and kept in the turning engine.
    gears: f64,
    wheels: f64,
    /// Slip, rolling, pull on the rope and motion of the tractor.
    ground: f64,
    hitch: f64,
    /// Work on the tree, and stretch, motion and height of the rope.
    wood: f64,
    rope: f64,
}

/// What tractor and rope felt of the tree in one step. With it they can be computed again up to a
/// saved state of the tree, without the tree.
#[derive(Clone, Copy)]
struct Felt {
    h: f64,
    hold: Vec3,
    hold_speed: Vec3,
    whole: usize,
}

struct TractorTree {
    world: RigidWorld,
    tractor: Machine,
    sim: TreeSim,
    rope: CordNet,
    /// Cells under the loop of the rope, the middle of the loop and its speed.
    loop_cells: Vec<usize>,
    hold: Vec3,
    hold_speed: Vec3,
    time: f64,
    turned: f64,
    sound: Track,
    gears: Gears,
    begun: Tally,
    stored: f64,
    motion: f64,
    /// Height energy of the tree at the start, and the largest part of the work of the rope that
    /// is found in its motion and height.
    stand: f64,
    found: f64,
    /// Energy of the rope at the start (J).
    lay: f64,
    passed: Passed,
    /// Pull of the rope, the largest so far, that at the first torn strand and that at the third (N).
    pull: f64,
    peak: f64,
    snap: Option<f64>,
    tear: Option<f64>,
    began: Option<f64>,
    /// Energies when the break begins (J).
    balance: Option<Balance>,
    power: f64,
    slip: f64,
    most_slip: f64,
    /// Lowest load of the front axle (N), and fastest piece of the tree (m/s).
    nose: f64,
    fastest: f64,
    /// The same from the first touch of the ground on.
    down: f64,
    /// Fastest of the tractor before and after the break (m/s).
    speeds: [f64; 2],
    /// Largest difference of the pulls at both ends from what the mass of the rope takes, while no
    /// part of it lies on the ground (N).
    unequal: f64,
    /// Momentum of the tractor along the road at the start and all impulses of the ground and the
    /// rope since; the share of the rope (N s).
    push: f64,
    hauled: f64,
    /// Impulse of the rope where it lies against the tractor (N s), and when it first did (s).
    struck: f64,
    strike: Option<f64>,
    /// Smallest pull of the rope in the film before the break (N).
    loosest: f64,
    whole: usize,
    overlap: f64,
    shot: RefCell<Shot>,
    clock: f64,
    /// Seconds of film, pull (kN), torque (N m), slip (%), whole strands (%).
    log: Vec<[f64; 5]>,
    saves: Saves,
    pictures: Pictures,
    /// A picture of the tree has been put in place: from then on every one has to be there.
    shown: bool,
    /// Moment of inertia of the standing tree about its foot (kg m^2) and its height (m).
    swing: [f64; 2],
    /// The fastest piece of the tree and when it was that fast.
    quickest: String,
    recoil: Recoil,
    /// When the crown first touched the ground (s).
    landed: Option<f64>,
    felt: Vec<Felt>,
    wall: std::time::Instant,
    /// Steps taken since the start; those before the end of `felt` go without the tree.
    taken: usize,
}

/// Nodes from the hitch along the ground and up to the loop.
fn laid(hitch: Vec3, hold: Vec3) -> Vec<Vec3> {
    let low = Vec3::Y * (THICK + 1e-3);
    let foot = |x: f64| Vec3::new(x, 0.0, 0.0) + low;
    let length = |x: f64| {
        let end = foot(hitch.x - 0.8);
        hitch.distance(end) + end.distance(foot(x)) + foot(x).distance(hold)
    };
    let (mut near, mut far) = (hold.x, hitch.x - 0.8);
    for _ in 0..60 {
        let x = 0.5 * (near + far);
        if length(x) > ROPE {
            near = x;
        } else {
            far = x;
        }
    }
    let line = [hitch, foot(hitch.x - 0.8), foot(near), hold];
    (1..PIECES)
        .map(|i| {
            let mut left = ROPE * i as f64 / PIECES as f64;
            for w in line.windows(2) {
                let l = w[0].distance(w[1]);
                if left <= l {
                    return w[0].lerp(w[1], left / l);
                }
                left -= l;
            }
            hold
        })
        .collect()
}

/// Share of loose leaves in every set, when a state is saved or loaded.
fn tell_leaves(sim: &TreeSim, what: &str) {
    if std::env::var_os("TREE_LOG").is_some() {
        let others: Vec<f64> = sim.others.iter().map(|o| o.loose()).collect();
        eprintln!("leaves {what}: {:.6} {others:.6?}", sim.foliage.loose());
    }
}

fn build() -> Result<Box<dyn Scene>> {
    let wall = std::time::Instant::now();
    let phase = |name: &str| {
        if std::env::var_os("TREE_LOG").is_some() {
            eprintln!("{name} after {:.0} s", wall.elapsed().as_secs_f64());
        }
    };
    let config = ExplicitConfig {
        rebound: std::env::var_os("TREE_REBOUND")
            .is_some_and(|x| x == "on")
            .then(rebound),
        gravity: Vec3::new(0.0, -G, 0.0),
        relaxation: Relaxation {
            ratio: 0.12,
            time: 0.05,
        },
        yielding: Some(YIELDING),
        ..Default::default()
    };
    let mut sim = TreeSim::new(SHAPE.grow(BEECH)?, config)?;
    sim.show_pull = true;
    sim.foliage.hold_firmer(LEAVES);
    // TREE_LEAVES=3,10 also carries along leaves held 3 and 10 times as firmly as estimated.
    let firmer = std::env::var("TREE_LEAVES").unwrap_or_default();
    let firmer: Vec<f64> = firmer.split(',').filter_map(|x| x.parse().ok()).collect();
    if !firmer.is_empty() {
        sim.compare_leaves(&firmer);
    }
    let mut swing = [0.0_f64; 2];
    for cell in sim.tree.model.fibers() {
        let at = cell.rest.position;
        swing[0] += cell.mass.mass * at.length_squared();
        swing[1] = swing[1].max(at.length());
    }
    let mut saves = Saves::from_env()?;
    let pictures = Pictures::from_env();
    let tape = pictures.path("tape").filter(|_| pictures.redraw);
    let resumed = match saves.next(f64::INFINITY) {
        _ if tape.is_some() => {
            let mut tape = Saved::load(&tape.unwrap_or_default())?;
            tape.take();
            Some(tape)
        }
        Next::Restore(mut saved) => {
            sim.restore(&mut saved)?;
            let from = std::env::var_os("TREE_RESUME").unwrap_or_default();
            Foliage::load_all(&mut sim.others, from.as_ref())?;
            tell_leaves(&sim, "loaded");
            Some(saved)
        }
        _ => {
            sim.settle(1.6, 0.2, &|_, _| Vec3::ZERO)?;
            sim.whole(0)?;
            None
        }
    };
    phase("tree ready");
    let near =
        |i: &usize| (sim.tree.model.fibers()[*i].rest.position.y - LOOP).abs() < 0.5 * SHAPE.cell;
    let loop_cells: Vec<usize> = (0..sim.tree.model.fibers().len()).filter(near).collect();

    let recoil = Recoil::new(&sim);
    let mut world = RigidWorld::new()?;
    car::wheel_ground(&mut world, Vec3::new(100.0, 0.0, 100.0), 1.0, None)?;
    let away = ((ROPE - SLACK).powi(2) - (LOOP - HITCH.y).powi(2)).sqrt();
    let mut tractor = car::build(
        &mut world,
        tractor_giant::spec(tyre),
        Vec3::X * (away - HITCH.x),
    )?;
    tractor.vehicle = tractor.vehicle.clone().with_driveline(
        tractor_giant::driveline()?,
        Gear::Neutral,
        false,
    )?;
    tractor.settle(&mut world, 0.5)?;

    let mut rope = CordNet::new(CordContact {
        stiffness: 2.0e5,
        damping_ratio: 0.5,
        friction: 0.6,
        slip_speed: 1e-3,
    });
    rope.gravity = Vec3::NEG_Y * G;
    rope.floor = Some(0.0);
    rope.obstacles.push(CordObstacle {
        body: tractor.chassis,
        capsules: tractor_giant::hull(&tractor.spec),
    });
    let piece = ROPE / PIECES as f64;
    let mut scene = TractorTree {
        world,
        tractor,
        sim,
        rope,
        loop_cells,
        hold: Vec3::ZERO,
        hold_speed: Vec3::ZERO,
        time: 0.0,
        turned: 0.0,
        sound: Track::default(),
        gears: Gears::default(),
        begun: Tally::default(),
        stored: 0.0,
        motion: 0.0,
        stand: 0.0,
        found: 0.0,
        lay: 0.0,
        passed: Passed::default(),
        pull: 0.0,
        peak: 0.0,
        snap: None,
        tear: None,
        began: None,
        balance: None,
        power: 0.0,
        slip: 0.0,
        most_slip: 0.0,
        nose: f64::INFINITY,
        fastest: 0.0,
        down: 0.0,
        speeds: [0.0; 2],
        unequal: 0.0,
        push: 0.0,
        hauled: 0.0,
        struck: 0.0,
        strike: None,
        loosest: f64::INFINITY,
        whole: SHAPE.strands,
        overlap: 0.0,
        shot: RefCell::new(Shot {
            now: WHOLE,
            from: WHOLE,
            view: 0,
            since: f64::NEG_INFINITY,
        }),
        clock: 0.0,
        log: Vec::new(),
        saves,
        pictures,
        shown: false,
        swing,
        quickest: String::new(),
        recoil,
        landed: None,
        felt: Vec::new(),
        wall,
        taken: 0,
    };
    match resumed {
        Some(saved) => scene.replay(saved),
        None => {
            scene.follow_loop();
            scene.stand = scene.tree_energy()[1];
        }
    }
    let hitch = scene.hitch();
    for (i, at) in laid(hitch, scene.hold).into_iter().enumerate() {
        scene.rope.add_node(at, Vec3::ZERO, 0.0, THICK, false)?;
        if i > 0 {
            scene.rope.add_cord(i - 1, i, piece, POLYESTER)?;
        }
    }
    let fixed = |at| Anchor::Point(at, Vec3::ZERO);
    scene.rope.add_tie(0, fixed(hitch), piece, POLYESTER)?;
    scene
        .rope
        .add_tie(PIECES - 2, fixed(scene.hold), piece, POLYESTER)?;
    // The rope comes to rest on the ground before the film.
    let substeps = scene.rope.substeps_for(STEP);
    for k in 0..6000 {
        scene.rope.step(&mut scene.world, STEP, substeps)?;
        if k % 200 == 199 {
            for i in 0..PIECES - 1 {
                let stop = scene.rope.velocities()[i] * -scene.rope.masses()[i];
                scene.rope.kick(i, stop)?;
            }
        }
    }
    phase("rope laid");
    let chassis = scene.tractor.chassis;
    let local = scene
        .tractor
        .pose(&scene.world)
        .inverse_transform_point(hitch);
    scene.rope.set_anchor(0, Anchor::Body(chassis, local))?;
    if let Some(p) = &mut scene.tractor.vehicle.powertrain {
        p.state.engine_speed = molla_combustion::CombustionEngine::from_rpm(800.0);
        if let EngineRun::Cylinders(gas) = &mut p.state.engine {
            gas.record = Some(Vec::new());
        }
    }
    let gas = tractor_giant::gas(&scene.tractor)?;
    (scene.begun, scene.stored) = (gas.tally, gas.stored());
    scene.motion = scene.moving()?;
    scene.lay = scene.energies()?.rope;
    scene.push = scene.momentum()?;
    while scene.pull < TIGHT {
        let start = scene.time;
        scene.advance(STEP)?;
        if scene.taken == scene.felt.len() {
            if let Some(path) = scene.saves.due(start, scene.time) {
                scene.keep(&path)?;
            }
            scene.tell_before(start);
            scene.stop_in_time()?;
        }
        if scene.time > 12.0 {
            return Err("the tractor cannot tighten the rope".into());
        }
    }
    while scene.pull < FILM {
        scene.step(1.0 / f64::from(crate::render::video_capture::FPS))?;
        if scene.time > 12.0 {
            return Err("the tractor cannot tighten the rope".into());
        }
    }
    scene.clock = 0.0;
    scene.log.clear();
    scene.loosest = f64::INFINITY;
    scene.sound = Track::default();
    if let Some(p) = &mut scene.tractor.vehicle.powertrain
        && let EngineRun::Cylinders(gas) = &mut p.state.engine
    {
        gas.record = Some(Vec::new());
    }
    Ok(Box::new(scene))
}

impl TractorTree {
    fn hitch(&self) -> Vec3 {
        let machine = &self.tractor.spec;
        let base = Vec3::new(machine.com_ahead, machine.com_height, 0.0);
        self.tractor.pose(&self.world).transform_point(HITCH - base)
    }

    fn follow_loop(&mut self) {
        let n = self.loop_cells.len() as f64;
        let motions = &self.sim.state.motions;
        let mean =
            |f: &dyn Fn(usize) -> Vec3| self.loop_cells.iter().map(|&i| f(i)).sum::<Vec3>() / n;
        self.hold = mean(&|i| motions[i].pose.position);
        self.hold_speed = mean(&|i| motions[i].linear_velocity);
    }

    fn bodies(&self) -> impl Iterator<Item = BodyHandle> + '_ {
        let wheels = self.tractor.vehicle.wheels.iter().map(|w| w.body);
        let knuckles = self.tractor.knuckles.iter().copied();
        std::iter::once(self.tractor.chassis)
            .chain(knuckles)
            .chain(wheels)
    }

    /// Energy of the tractor in its motion and height (J).
    fn moving(&self) -> Result<f64> {
        let bodies: Vec<BodyHandle> = self.bodies().collect();
        rigid::energy(&self.world, &bodies)
    }

    /// Momentum of the tractor along the road (N s).
    fn momentum(&self) -> Result<f64> {
        self.bodies()
            .map(|b| {
                let mass = self.world.scene.body_mass_properties(b)?.mass;
                Ok(mass * self.world.scene.body_velocity(b)?.linear.x)
            })
            .sum()
    }

    /// Energy of the motion and of the height of the tree (J).
    fn tree_energy(&self) -> [f64; 2] {
        let cells = self.sim.tree.model.fibers();
        let mut sum = [0.0; 2];
        for (cell, m) in cells.iter().zip(&self.sim.state.motions) {
            let spin = m.pose.rotation.conjugate() * m.angular_velocity;
            let turning = 0.5 * spin.dot(cell.mass.inertia * spin);
            sum[0] += 0.5 * cell.mass.mass * m.linear_velocity.length_squared() + turning;
            sum[1] += G * cell.mass.mass * m.pose.position.y;
        }
        sum
    }

    /// Strain energy in the bonds of the tree (J).
    fn strain(&self) -> f64 {
        let motions = &self.sim.state.motions;
        let bonds = self.sim.tree.model.bonds().iter();
        let half = |x: Vec3, soft: Vec3| 0.5 * (x * x / soft).element_sum();
        let one = |(bond, &damage): (&Bond, &f64)| {
            let [p, q] = bond.fibers.map(|i| motions[i as usize].pose);
            let back = p.rotation.conjugate();
            let gap =
                back * (q.transform_point(bond.anchors[1]) - p.transform_point(bond.anchors[0]));
            let turn = (back * q.rotation * bond.rest_rotation.conjugate()).to_scaled_axis();
            (1.0 - damage).max(0.0)
                * (half(gap - bond.rest_offset, bond.material.translation)
                    + half(turn, bond.material.rotation))
        };
        bonds.zip(&self.sim.state.damage).map(one).sum()
    }

    /// Mean, spread, lowest and highest place of the torn joints along the strands below the
    /// rope, in the standing tree (m).
    fn tears(&self) -> [f64; 4] {
        let cells = self.sim.tree.model.fibers();
        let mut first = 0;
        let mut at = Vec::new();
        for ids in &self.sim.tree.strands {
            for (w, &d) in ids.windows(2).zip(&self.sim.state.damage[first..]) {
                let y = cells[w[0] as usize].rest.position.y;
                if d >= 1.0 && y < LOOP {
                    at.push(y);
                }
            }
            first += ids.len() - 1;
        }
        let n = at.len().max(1) as f64;
        let mean = at.iter().sum::<f64>() / n;
        let spread = (at.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / n).sqrt();
        let low = at.iter().copied().fold(f64::INFINITY, f64::min);
        [mean, spread, low, at.iter().copied().fold(0.0, f64::max)]
    }

    fn engine_speed(&self) -> f64 {
        tractor_giant::train(&self.tractor).map_or(0.0, |p| p.state.engine_speed)
    }

    fn speed(&self) -> f64 {
        self.tractor.velocity(&self.world).linear.x
    }

    /// The trunk is broken through and the driver has seen it.
    fn done(&self) -> bool {
        self.began.is_some_and(|t| self.time > t + NOTICE)
    }

    /// What the driver does: off in the crawler gear with the engine at half speed, and a stop after the break.
    fn driver(&mut self) -> VehicleInput {
        let drives = self.time > WAIT && !self.done();
        if let Some(p) = &mut self.tractor.vehicle.powertrain {
            p.state.gear = if drives {
                Gear::Forward(1)
            } else {
                Gear::Neutral
            };
        }
        VehicleInput {
            throttle: if drives { LEVER } else { 0.0 },
            brake: if drives { 0.0 } else { 1.0 },
            ..Default::default()
        }
    }

    fn keep(&mut self, path: &std::path::Path) -> Result<()> {
        let mut saved = self.sim.save()?;
        self.tape(&mut saved);
        Foliage::store_all(&self.sim.others, path)?;
        tell_leaves(&self.sim, "saved");
        saved.store(path)
    }

    /// With `TREE_LIMIT=seconds` the program saves its state and ends after that time.
    fn stop_in_time(&mut self) -> Result<()> {
        let limit = std::env::var("TREE_LIMIT")
            .ok()
            .and_then(|x| x.parse().ok());
        if limit.is_none_or(|limit: f64| self.wall.elapsed().as_secs_f64() < limit) {
            return Ok(());
        }
        if let Some(folder) = std::env::var_os("TREE_SAVE") {
            let name = format!("{:.3}.tree", self.time);
            self.keep(&std::path::Path::new(&folder).join(name))?;
        }
        eprintln!("stopped in time at {:.3} s", self.time);
        std::process::exit(0)
    }

    /// The forces while the rope is drawn tight, every 20 ms of the scene.
    fn tell_before(&self, start: f64) {
        let count = |t: f64| ((t + 1e-6) / 0.02).floor();
        if std::env::var_os("TREE_LOG").is_none() || count(self.time) == count(start) {
            return;
        }
        eprintln!(
            "b {:.3} pull {:.6} strain {:.6} fastest {:.6} hold {:.9?} spent {:.0?} wall {:.0}",
            self.time,
            self.pull,
            self.strain(),
            self.sim.speeds()[0],
            self.hold.to_array(),
            self.sim.spent,
            self.wall.elapsed().as_secs_f64(),
        );
    }

    /// Writes down what the rest of the scene felt of the tree.
    fn tape(&self, saved: &mut Saved) {
        for x in [
            self.stand,
            self.found,
            self.overlap,
            self.fastest,
            self.recoil.fastest,
            self.recoil.compared as f64,
            self.recoil.alone as f64,
        ] {
            saved.put(x);
        }
        saved.put(self.felt.len() as f64);
        for f in &self.felt {
            saved.put(f.h);
            saved.put_all(&[f.hold, f.hold_speed]);
            saved.put(f.whole as f64);
        }
        saved.put(self.down);
    }

    /// Takes over what a saved state of the tree says about the time before it.
    fn replay(&mut self, mut saved: Saved) {
        self.stand = saved.take();
        self.found = saved.take();
        self.overlap = saved.take();
        self.fastest = saved.take();
        self.recoil.fastest = saved.take();
        self.recoil.compared = saved.take() as usize;
        self.recoil.alone = saved.take() as usize;
        for _ in 0..saved.take() as usize {
            self.felt.push(Felt {
                h: saved.take(),
                hold: saved.take_vec(),
                hold_speed: saved.take_vec(),
                whole: saved.take() as usize,
            });
        }
        self.down = if saved.more() {
            saved.take()
        } else {
            self.fastest
        };
        if let Some(first) = self.felt.first() {
            (self.hold, self.hold_speed) = (first.hold, first.hold_speed);
        }
    }

    /// Energies since the start.
    fn energies(&self) -> Result<Balance> {
        let p = self.passed;
        let state = tractor_giant::gas(&self.tractor)?;
        let gas = state.tally - self.begun;
        let lost = gas.exhaust - gas.intake + gas.leak + gas.pipe_wall + gas.wall + gas.friction;
        let height = |net: &CordNet| -> f64 {
            let nodes = net.points().iter().zip(net.masses());
            nodes.map(|(p, m)| G * m * p.y).sum()
        };
        Ok(Balance {
            fuel: gas.fuel,
            engine: lost + state.stored() - self.stored,
            gears: p.crank - p.wheels,
            wheels: p.wheels,
            ground: p.slip + p.rolling + p.hitch + self.moving()? - self.motion - p.bounce,
            hitch: p.hitch,
            wood: p.tree,
            rope: self.rope.energy() + height(&self.rope) - self.lay,
        })
    }

    /// Work of the wheels on the ground, split into slip and rolling.
    fn account(&mut self, h: f64) -> Result<()> {
        let readout = self.tractor.vehicle.readout();
        let mut front = 0.0;
        for (i, wheel) in self.tractor.vehicle.wheels.iter().enumerate() {
            let hub = self.world.scene.body_pose(wheel.body)?.position;
            let twist = self.world.scene.body_velocity(wheel.body)?;
            let spin = -twist.angular.z;
            let given = h * readout[i].drive_torque * readout[i].spin;
            self.passed.wheels += given;
            self.gears.give(given);
            // Each force acted where the hub was then, not where it is after the step.
            let mut left = h;
            for s in self.world.wheels.samples(&self.world.scene) {
                if s.wheel != wheel.body {
                    continue;
                }
                let o = &s.output;
                let grip = o.force - o.normal * o.force.dot(o.normal);
                let whole = -o.torque_about(hub - twist.linear * left).dot(-Vec3::Z) * spin;
                let rolled = (o.rolling_moment * spin).abs();
                self.passed.rolling += s.dt * rolled;
                self.passed.slip += s.dt * (whole - rolled - grip.dot(twist.linear));
                self.passed.bounce += s.dt * (o.force - grip).dot(twist.linear);
                self.push += s.dt * o.force.x;
                if i < 2 {
                    front += o.fz * s.dt / h;
                }
                left -= s.dt;
            }
        }
        self.nose = self.nose.min(front);
        if self.speed() > 0.05 {
            let radius = self.tractor.spec.radius;
            // The vehicle itself reads no slip below half a metre a second.
            let slip = |w: &molla_solvers::vehicle::WheelReadout| {
                (radius * w.spin - w.ground_speed) / w.ground_speed.abs().max(0.05)
            };
            self.slip = readout.iter().map(slip).sum::<f64>() / 4.0;
        } else {
            self.slip = 0.0;
        }
        Ok(())
    }

    /// Height of the lowest wood of the crown (m).
    fn crown_height(&self) -> f64 {
        let cells = self.sim.tree.model.fibers().iter();
        cells
            .zip(&self.sim.state.motions)
            .filter(|(cell, _)| cell.rest.position.y > 6.0)
            .map(|(_, m)| m.pose.position.y)
            .fold(f64::INFINITY, f64::min)
    }

    /// Highest tear of every strand below the rope in the standing tree: mean, spread, and the
    /// heights that a tenth and nine tenths of them lie below (m).
    fn splinters(&self) -> [f64; 4] {
        let cells = self.sim.tree.model.fibers();
        let mut first = 0;
        let mut tops = Vec::new();
        for ids in &self.sim.tree.strands {
            let bonds = first..first + ids.len() - 1;
            first = bonds.end;
            let torn = ids.windows(2).zip(&self.sim.state.damage[bonds]);
            let heights = torn
                .filter(|(_, d)| **d >= 1.0)
                .map(|(w, _)| cells[w[1] as usize].rest.position.y)
                .filter(|y| *y < LOOP);
            tops.extend(heights.reduce(f64::max));
        }
        if tops.is_empty() {
            return [f64::NAN; 4];
        }
        tops.sort_by(f64::total_cmp);
        let n = tops.len() as f64;
        let mean = tops.iter().sum::<f64>() / n;
        let spread = (tops.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / n).sqrt();
        let at = |share: f64| tops[(share * (n - 1.0)) as usize];
        [mean, spread, at(0.1), at(0.9)]
    }

    /// Speed at which the strongest joint throws back a piece when it tears, on top of that of the
    /// tree top if the whole work of the rope and the whole height of the tree became its turning
    /// about the foot (m/s).
    fn fastest_possible(&self) -> f64 {
        let [inertia, height] = self.swing;
        let energy = self.passed.tree + self.stand;
        strongest_recoil() + height * (2.0 * energy / inertia).sqrt()
    }

    /// Strands without a tear between the ground and the rope.
    fn standing(&self) -> usize {
        let cells = self.sim.tree.model.fibers();
        let low = |id: &u64| cells[*id as usize].rest.position.y < LOOP;
        let mut first = 0;
        let whole = |ids: &&Vec<u64>| {
            let bonds = first..first + ids.len() - 1;
            first = bonds.end;
            let mut torn = ids.windows(2).zip(&self.sim.state.damage[bonds]);
            !torn.any(|(w, &d)| d >= 1.0 && low(&w[0]))
        };
        self.sim.tree.strands.iter().filter(whole).count()
    }

    /// One step of rope, tractor and tree under the forces they had on each other in it.
    fn advance(&mut self, h: f64) -> Result<()> {
        let known = self.felt.get(self.taken).copied();
        match known {
            Some(felt) if felt.h == h => {
                (self.hold, self.hold_speed) = (felt.hold, felt.hold_speed);
            }
            Some(_) => return Err("the saved state belongs to other steps".into()),
            None => self.follow_loop(),
        }
        self.taken += 1;
        self.rope
            .set_anchor(1, Anchor::Point(self.hold, self.hold_speed))?;
        let input = self.driver();
        self.tractor.vehicle.apply(&mut self.world, input, h)?;
        let before = [self.rope.momentum().linear, self.hitch()];
        let lifted = self.rope.points().iter().all(|p| p.y > THICK);
        let substeps = self.rope.substeps_for(h);
        let pushed = self.momentum()?;
        self.rope.step(&mut self.world, h, substeps)?;
        let pushed = self.momentum()? - pushed;
        let [back, front] = [self.rope.ties()[0].load, self.rope.ties()[1].load];
        let taken =
            self.rope.gravity * self.rope.mass() - (self.rope.momentum().linear - before[0]) / h;
        if lifted && self.rope.points().iter().all(|p| p.y > THICK) {
            self.unequal = self.unequal.max((back + front - taken).length());
        }
        let (vehicle, crank) = (&mut self.tractor.vehicle, &mut self.passed.crank);
        let gears = &mut self.gears;
        let axle = 0.5 * (vehicle.readout()[2].spin + vehicle.readout()[3].spin);
        self.world.step_with_forces(
            h,
            |_, _| false,
            |_, state, h, wrenches| {
                let speed = |v: &molla_solvers::vehicle::Vehicle| {
                    v.powertrain.as_ref().map_or(0.0, |p| p.state.engine_speed)
                };
                let was = speed(vehicle);
                vehicle.drive(state, h, wrenches)?;
                let middle = 0.5 * (was + speed(vehicle));
                if let Some(p) = &vehicle.powertrain {
                    *crank += h * p.state.engine_torque * middle;
                    gears.take(&p.state.geared, axle, h);
                }
                Ok(())
            },
        )?;
        // What the rope gave the tractor besides its pull at the hitch.
        let struck = pushed - h * back.x;
        self.struck += struck.abs();
        if struck.abs() > 0.1 {
            self.strike = self.strike.or(Some(self.time));
        }
        self.push += h * back.x + struck;
        self.hauled -= h * back.x;
        self.passed.hitch -= back.dot(self.hitch() - before[1]);
        self.passed.tree += h * front.dot(self.hold_speed);
        self.account(h)?;
        if let Some(felt) = known {
            self.whole = felt.whole;
        } else {
            let share = front / self.loop_cells.len() as f64;
            let mut pushes = vec![Vec3::ZERO; self.sim.tree.model.fibers().len()];
            for &i in &self.loop_cells {
                pushes[i] = share;
            }
            self.sim.step(h, &|_, _| Vec3::ZERO, &|i, _| pushes[i])?;
            self.whole = self.standing();
            self.recoil.step(&self.sim, self.time + h);
            let fastest = self.sim.state.fastest;
            if self.landed.is_none() && self.began.is_some() && self.crown_height() < 0.1 {
                self.landed = Some(self.time);
            }
            if self.landed.is_some() {
                self.down = self.down.max(fastest);
            }
            if fastest > self.fastest {
                self.fastest = fastest;
                let falling = if self.landed.is_some() {
                    "after the crown touched down"
                } else {
                    "before the crown touched down"
                };
                self.quickest = format!(
                    "{:.4} s, {falling}, fastest at the end of that step: {}",
                    self.time,
                    self.sim.fastest()
                );
            }
            self.felt.push(Felt {
                h,
                hold: self.hold,
                hold_speed: self.hold_speed,
                whole: self.whole,
            });
        }
        self.pull = back.length();
        self.peak = self.peak.max(self.pull);
        if self.clock > 0.0 && self.began.is_none() {
            self.loosest = self.loosest.min(self.pull);
        }
        if self.clock > 0.0 && self.began.is_none() {
            self.most_slip = self.most_slip.max(self.slip);
        }
        let after = usize::from(self.began.is_some());
        self.speeds[after] = self.speeds[after].max(self.speed());
        let gears = tractor_giant::train(&self.tractor)?
            .driveline
            .gearbox
            .final_drive;
        self.turned += h * self.tractor.vehicle.readout()[2].spin * gears;
        self.time += h;
        let torn = SHAPE.strands - self.whole;
        if self.snap.is_none() && torn > 0 {
            self.snap = Some(front.length());
        }
        if self.tear.is_none() && torn >= FIRST {
            self.tear = Some(front.length());
        }
        if self.began.is_none() && torn >= RUNNING {
            self.began = Some(self.time);
            self.balance = Some(self.energies()?);
        }
        Ok(())
    }

    fn plots(&self) -> Panel {
        let mut sheet = Sheet::new(916, 1470);
        let curves: [(&str, f64, &[f64], Color32); 4] = [
            (
                "pull of the rope, kN",
                250.0,
                &[0.0, 125.0, 250.0],
                palette::AMBER,
            ),
            (
                "torque of the engine, N m",
                1000.0,
                &[0.0, 500.0, 1000.0],
                palette::LIME,
            ),
            (
                "slip of the tyres, %",
                40.0,
                &[-40.0, 0.0, 40.0],
                palette::CORAL,
            ),
            (
                "wood still whole from ground to rope, %",
                100.0,
                &[0.0, 50.0, 100.0],
                palette::VIOLET,
            ),
        ];
        for (k, (name, top, ticks, colour)) in curves.into_iter().enumerate() {
            let area = Area(100, 64 + 344 * k, 782, 258);
            let low = ticks[0];
            let axes = Axes {
                x: (0.0, SPEC.seconds),
                y: (low, top),
                x_ticks: &[4.0, 8.0, 12.0, 16.0, 20.0],
                y_ticks: &[],
            };
            let map = sheet.axes(area, &axes);
            for &at in ticks {
                let (left, y) = map(0.0, at);
                let right = (left + area.2 as f64, y);
                sheet.line(area, (left, y), right, 1.0, tone::GRID);
                let number = format!("{at:.0}");
                let wide = 15 * number.len() + 12;
                sheet.text(area.0 - wide, y as usize - 12, number, tone::INK);
            }
            sheet.outline(area, tone::FRAME);
            let line = self.log.iter().map(|p| (p[0], p[k + 1].clamp(low, top)));
            sheet.curve(area, &map, line, 5.0, colour);
            if let Some(p) = self.log.last() {
                let at = map(p[0], p[k + 1].clamp(low, top));
                sheet.line(area, at, at, 12.0, tone::INK);
            }
            sheet.text(area.0, area.1 - 32, name, tone::INK);
        }
        sheet.text(640, 1420, "seconds of film", tone::INK);
        sheet.into_panel("Tractor against tree")
    }

    fn draw_rope(&self, canvas: &mut Canvas) {
        let motions = &self.sim.state.motions;
        let (mut up, mut side) = (Vec3::ZERO, Vec3::ZERO);
        for &i in &self.loop_cells {
            up += motions[i].pose.rotation * Vec3::Z;
            let rest = self.sim.tree.model.fibers()[i].rest.position;
            side += (motions[i].pose.position - self.hold) * rest.x;
        }
        let up = up.normalize_or(Vec3::Y);
        let side = (side - up * side.dot(up)).normalize_or(up.any_orthonormal_vector());
        let across = up.cross(side);
        let radius = SHAPE.stem_radius(LOOP) + THICK;
        for lift in [-0.03, 0.0, 0.03] {
            let ring: Vec<Vec3> = (0..=24)
                .map(|k| {
                    let (s, c) = (f64::from(k) * PI / 12.0).sin_cos();
                    self.hold + up * lift + (side * c + across * s) * radius
                })
                .collect();
            canvas.polyline(&ring, 1.6 * THICK, palette::AMBER);
        }
        let mut points = vec![self.hitch()];
        points.extend(self.rope.points());
        points.push(self.hold);
        canvas.polyline(&points, 1.6 * THICK, palette::AMBER);
    }
}

impl Scene for TractorTree {
    fn slowdown(&self) -> f64 {
        match self.began {
            Some(t) if self.time < t + TEARS => 10.0,
            Some(t) if self.time < t + FALLS => 8.0,
            _ => 1.0,
        }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        self.clock += dt * self.slowdown();
        let start = self.time;
        let work = self.passed.crank;
        let rounds = (dt / STEP).ceil().max(1.0);
        for _ in 0..rounds as usize {
            self.advance(dt / rounds)?;
        }
        let blend = 1.0 - (-dt / 0.15).exp();
        self.power += blend * ((self.passed.crank - work) / dt - self.power);
        let efficiency = tractor_giant::train(&self.tractor)?
            .driveline
            .gearbox
            .efficiency;
        self.gears.frame(dt, efficiency);
        let rate = self.engine_speed() / (2.0 * TAU);
        if let Some(p) = &mut self.tractor.vehicle.powertrain
            && let EngineRun::Cylinders(gas) = &mut p.state.engine
        {
            self.sound.take(gas, rate * gas.chambers.len() as f64);
        }
        if self.log.last().is_none_or(|p| self.clock > p[0] + 0.03) {
            self.log.push([
                self.clock,
                1e-3 * self.pull,
                self.power / self.engine_speed().max(1.0),
                100.0 * self.slip,
                100.0 * self.whole as f64 / SHAPE.strands as f64,
            ]);
        }
        let picture = self.pictures.path(&format!("{:06}.picture", self.taken));
        if self.pictures.redraw {
            match picture {
                Some(path) if self.shown || path.exists() => {
                    self.shown = true;
                    self.sim.show(&std::fs::read(path)?)?;
                }
                _ => {}
            }
            return Ok(());
        }
        if self.taken < self.felt.len() {
            return Ok(());
        }
        let [moves, height] = self.tree_energy();
        if self.began.is_some() {
            let gained = moves + height - self.stand;
            self.found = self.found.max(gained / self.passed.tree);
        }
        let pieces = self.sim.pieces();
        let stump = pieces.iter().find(|p| p.rooted);
        let upper = pieces.iter().find(|p| !p.rooted && p.mass > 100.0);
        if let (Some(stump), Some(upper)) = (stump, upper) {
            let deep = self.sim.overlap(&upper.cells, &stump.cells);
            self.overlap = self.overlap.max(deep);
        }
        if let (Some(path), Some(tape)) = (picture, self.pictures.path("tape")) {
            std::fs::write(&path, self.sim.picture())?;
            for i in 0..self.sim.others.len() {
                let folder = path.with_file_name(format!("firmer{i}"));
                std::fs::create_dir_all(&folder)?;
                let TreeSim {
                    foliage, others, ..
                } = &mut self.sim;
                std::mem::swap(foliage, &mut others[i]);
                let picture = self.sim.picture();
                let TreeSim {
                    foliage, others, ..
                } = &mut self.sim;
                std::mem::swap(foliage, &mut others[i]);
                std::fs::write(folder.join(path.file_name().unwrap_or_default()), picture)?;
            }
            let mut saved = Saved::default();
            saved.put(self.time);
            self.tape(&mut saved);
            saved.store(&tape)?;
        }
        if let Some(path) = self.saves.due(start, self.time) {
            self.keep(&path)?;
        }
        self.stop_in_time()?;
        if std::env::var_os("TREE_LOG").is_some() {
            eprintln!(
                "t {:.3} pull {:.2} kN speed {:.3} engine {:.0} rad/s slip {:.3} whole {} hold {:.3?} hitch {:.3?} passed {:.0?} tear {:.4?} unequal {:.1e} tree {:.0?} fastest {:.1} strain {:.0} torn at {:.2?} splinters {:.2?} landed {:.3?} missed {:.5?} struck {:.2} {:.3?} loose {:.4} firmer {:.4?} spent {:.0?} quickest {} recoil {:.1} of {} ({} alone): {} swing {:.0?} stand {:.0} limit {:.1}",
                self.time,
                1e-3 * self.pull,
                self.speed(),
                self.engine_speed(),
                self.slip,
                self.whole,
                self.hold.to_array(),
                self.hitch().to_array(),
                [
                    self.passed.crank,
                    self.passed.wheels,
                    self.passed.slip,
                    self.passed.rolling,
                    self.passed.hitch,
                    self.passed.tree
                ],
                (self.snap, self.tear),
                self.unequal,
                [moves, height - self.stand],
                self.sim.speeds()[0],
                self.strain(),
                self.tears(),
                self.splinters(),
                self.landed,
                self.sim.state.missed,
                self.struck,
                self.strike,
                self.sim.foliage.loose(),
                self.sim
                    .others
                    .iter()
                    .map(|o| o.loose())
                    .collect::<Vec<_>>(),
                self.sim.spent,
                self.quickest,
                self.recoil.fastest,
                self.recoil.compared,
                self.recoil.alone,
                self.recoil.what,
                self.swing,
                self.stand,
                self.fastest_possible(),
            );
        }
        Ok(())
    }

    fn sound(&self, frames: &[f64]) -> Vec<[f32; 2]> {
        sound::loud(self.sound.film(frames))
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.sim.draw(canvas);
        let (number, wanted) = match self.began {
            None if self.clock < 1.8 => (0, WHOLE),
            None if self.tear.is_none() => (1, TRUNK),
            None => (2, CLOSE),
            Some(t) if self.time < t + 0.5 => (2, CLOSE),
            Some(t) if self.time < t + FALLS => (3, WIDE),
            Some(_) => (4, DOWN),
        };
        let mut shot = self.shot.borrow_mut();
        if number != shot.view && self.clock >= shot.since + TAKE {
            shot.view = number;
            shot.from = shot.now;
            shot.since = self.clock;
        }
        let look = shot.from.toward(wanted, (self.clock - shot.since) / TAKE);
        shot.now = look;
        let view = look.camera();
        canvas.camera = Some(view);
        canvas.zoom = Some(look.1);
        canvas.hero(|canvas| {
            self.draw_rope(canvas);
            let look = GiantLook {
                world: &self.world,
                tractor: &self.tractor,
                turned: self.turned,
                eye: Vec3::new(
                    view.yaw.sin() * view.pitch.cos(),
                    view.pitch.sin(),
                    view.yaw.cos() * view.pitch.cos(),
                ),
            };
            look.draw(canvas).ok();
        });
        canvas.side = Some(0.32);
        canvas.panel_with(|| self.plots());
        canvas.reserve([
            "pull 000 kN, slow motion x10",
            "tractor 0.00 m/s, engine 0000 rpm",
        ]);
        let slow = self.slowdown();
        let pace = if slow > 1.0 {
            format!("slow motion x{slow:.0}")
        } else {
            "real speed".into()
        };
        canvas.text(format!("pull {:3.0} kN, {pace}", 1e-3 * self.pull));
        canvas.text(format!(
            "tractor {:4.2} m/s, engine {:4.0} rpm",
            self.speed().max(0.0),
            self.engine_speed() * 60.0 / TAU
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.sim.speeds()[0].is_finite(),
            energy: None,
            clearance: Some(self.sim.lowest()),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let part = |a: f64, b: f64| 100.0 * (a / b).abs();
        let nan = f64::NAN;
        let mut checks = Vec::new();
        if let Some(b) = self.balance {
            let used = b.engine + b.gears + b.ground - b.hitch + b.wood + b.rope;
            checks.extend([
                Check::at_most(
                    "fuel less all its uses down to the wood / fuel, until the break",
                    part(b.fuel - used, b.fuel),
                    2.0,
                    "%",
                ),
                Check::at_most(
                    "wheels less slip, rolling, rope and motion / wheels, until the break",
                    part(b.wheels - b.ground, b.wheels),
                    1.0,
                    "%",
                ),
                Check::at_most(
                    "lost in the rope / work at the hitch, until the break",
                    part(b.hitch - b.wood - b.rope, b.hitch),
                    2.0,
                    "%",
                ),
            ]);
        }
        let left = self.momentum().map_or(nan, |now| now - self.push);
        let torn = 1.0 - self.whole as f64 / SHAPE.strands as f64;
        checks.extend([
            Check::at_most(
                "pulls at both ends less what the mass of the hanging rope takes",
                self.unequal,
                1.0,
                "N",
            ),
            Check::at_least(
                "smallest pull of the rope from the start to the break",
                1e-3 * self.loosest,
                1e-3 * 0.8 * FILM,
                "kN",
            ),
            Check::at_most(
                "pull of the rope less tyre forces and motion / pull, whole film",
                part(left, self.hauled),
                2.0,
                "%",
            ),
            Check::within(
                "pull at the first torn strand, less the 175 kN of a winch",
                1e-3 * self.snap.unwrap_or(nan) - EXPECTED,
                10.0,
                "kN",
            ),
            Check::at_least(
                "lowest load of the front axle",
                1e-3 * self.nose,
                50.0,
                "kN",
            ),
            Check::at_most(
                "fastest piece of the tree",
                self.fastest,
                self.fastest_possible(),
                "m/s",
            ),
            Check::at_most(
                "fastest piece of the tree once the crown has touched the ground",
                self.down,
                60.0,
                "m/s",
            ),
            Check::at_most(
                "fastest wood at a tear, against the wood that it was part of",
                self.recoil.fastest,
                strongest_recoil(),
                "m/s",
            ),
            Check::at_least(
                "ends at tears with enough wood around them to compare",
                part(
                    self.recoil.compared as f64,
                    (self.recoil.compared + self.recoil.alone) as f64,
                ),
                50.0,
                "%",
            ),
            Check::at_most(
                "motion and height of the tree / work of the rope, from the break on",
                self.found,
                1.0,
                "",
            ),
            Check::at_least(
                "largest slip of the tyres in the film before the break",
                self.most_slip,
                0.05,
                "",
            ),
            Check::at_least(
                "jump: speed after / before the break",
                self.speeds[1] / self.speeds[0],
                1.0,
                "",
            ),
            Check::at_least("strands torn", 100.0 * torn, 90.0, "%"),
            Check::at_most(
                "overlap of trunk and stump",
                1e3 * self.overlap,
                1e3 * 0.25 * SHAPE.pitch,
                "mm",
            ),
            Check::at_most(
                "speed of the tractor at the end",
                self.speed().abs(),
                0.02,
                "m/s",
            ),
        ]);
        if let Ok(train) = tractor_giant::train(&self.tractor) {
            checks.extend(self.gears.checks(train.driveline.gearbox.efficiency));
        }
        checks
    }
}
