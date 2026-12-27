use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use molla_sensors::{ContactMatch, SensorId, SensorKind, SensorRig};
use molla_sim::runtime::{ColliderDesc, ColliderHandle};
use molla_solvers::devices::WorldReadout;

pub const SPEC: Spec = Spec {
    name: "touch_pad",
    about: "Balls, crates and logs land on 196 contact sensors that light up with the force on each.",
    look_for: "a cord lowers each object into the picture and lets it go; every landing flashes on the pad and settles to a steady glow; the ball rolls a bright trail across the tiles; the force of all tiles together on the right spikes with each impact and always returns to the weight on the pad.",
    view: View::Orbit {
        start: camera([0.0, 0.25, 0.0], 5.4, 0.55, 0.66),
        rate: 0.04,
    },
    seconds: 15.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const SUBSTEPS: usize = 8;
/// Tiles per side and tile edge (m).
const TILES: usize = 14;
const TILE: f64 = 0.2;
const TOP: f64 = 0.1;
const RIM: f64 = 0.06;
const G: f64 = 9.81;
/// Start of the window in which nothing lands any more (s).
const QUIET: f64 = 12.5;
/// Time a drawn cord takes to lower an object to its release point (s), and from what height
/// above it (m).
const LOWER: f64 = 1.2;
const HIGH: f64 = 3.0;

#[derive(Clone, Copy)]
enum Item {
    Ball(f64),
    Crate(f64, f64, f64),
    Log(f64, f64),
}

/// An object, when and where it is released, with its mass, tilt and velocity.
struct Drop {
    at: f64,
    item: Item,
    mass: f64,
    from: [f64; 3],
    tilt: f64,
    velocity: [f64; 3],
}

const fn drop(
    at: f64,
    item: Item,
    mass: f64,
    from: [f64; 3],
    tilt: f64,
    velocity: [f64; 3],
) -> Drop {
    Drop {
        at,
        item,
        mass,
        from,
        tilt,
        velocity,
    }
}

const DROPS: [Drop; 13] = [
    drop(
        0.0,
        Item::Ball(0.17),
        6.0,
        [-1.15, 0.30, 0.95],
        0.0,
        [0.95, 0.0, -0.55],
    ),
    drop(
        0.6,
        Item::Crate(0.2, 0.2, 0.2),
        5.0,
        [0.75, 1.1, 0.75],
        0.45,
        [0.0; 3],
    ),
    drop(
        1.6,
        Item::Ball(0.1),
        1.0,
        [-0.75, 1.2, -0.85],
        0.0,
        [0.1, 0.0, 0.05],
    ),
    drop(
        2.1,
        Item::Ball(0.1),
        1.0,
        [-0.2, 1.2, -1.0],
        0.0,
        [-0.1, 0.0, 0.1],
    ),
    drop(
        2.6,
        Item::Ball(0.1),
        1.0,
        [0.35, 1.2, -0.85],
        0.0,
        [0.05, 0.0, 0.1],
    ),
    drop(
        3.4,
        Item::Log(0.13, 0.4),
        4.0,
        [-0.65, 0.9, 0.35],
        0.25,
        [0.0, 0.0, 0.35],
    ),
    drop(
        4.6,
        Item::Crate(0.35, 0.08, 0.25),
        4.0,
        [0.0, 1.0, 0.0],
        -0.3,
        [0.0; 3],
    ),
    drop(
        5.8,
        Item::Ball(0.14),
        3.0,
        [0.95, 1.1, -0.45],
        0.0,
        [-0.5, 0.0, 0.0],
    ),
    drop(
        7.0,
        Item::Crate(0.15, 0.15, 0.15),
        2.5,
        [0.75, 1.3, 0.72],
        0.2,
        [0.0; 3],
    ),
    drop(
        8.0,
        Item::Ball(0.1),
        1.0,
        [-0.9, 1.3, 0.9],
        0.0,
        [0.2, 0.0, -0.1],
    ),
    drop(
        8.5,
        Item::Log(0.1, 0.25),
        2.0,
        [0.2, 1.1, 0.95],
        0.4,
        [0.0; 3],
    ),
    drop(
        9.3,
        Item::Crate(0.25, 0.12, 0.25),
        6.0,
        [-0.05, 1.2, -0.05],
        0.15,
        [0.0; 3],
    ),
    drop(
        10.2,
        Item::Ball(0.12),
        2.0,
        [1.0, 1.2, 0.1],
        0.0,
        [-0.2, 0.0, -0.2],
    ),
];

impl Drop {
    fn pose(&self) -> Transform {
        let turn = match self.item {
            Item::Log(..) => {
                Quat::from_rotation_y(self.tilt)
                    * Quat::from_rotation_z(std::f64::consts::FRAC_PI_2)
            }
            _ => Quat::from_rotation_z(self.tilt) * Quat::from_rotation_y(self.tilt),
        };
        Transform::new(Vec3::from_array(self.from), turn)
    }
}

fn item_colour(i: usize) -> Color32 {
    match DROPS[i].item {
        Item::Ball(_) => [palette::IVORY, palette::SKY, palette::TEAL][i % 3],
        Item::Crate(..) => palette::SAND,
        Item::Log(..) => palette::LIME,
    }
}

/// The cord of drop `i`, and the object on it while `hanging`.
fn draw_cord(canvas: &mut Canvas, i: usize, time: f64, hanging: bool) {
    let wait = DROPS[i].at - time;
    if DROPS[i].at == 0.0 || wait.abs() > LOWER {
        return;
    }
    let mut pose = DROPS[i].pose();
    pose.position += Vec3::Y * HIGH * (wait / LOWER).powi(2);
    let top = pose.position + Vec3::Y * HIGH;
    canvas.rod(pose.position, top, 0.006, 8, palette::GRAPHITE);
    if !hanging {
        return;
    }
    let colour = item_colour(i);
    match DROPS[i].item {
        Item::Ball(radius) => canvas.ball(pose.position, radius, colour),
        Item::Crate(x, y, z) => canvas.cuboid(pose, Vec3::new(x, y, z), colour),
        Item::Log(radius, half) => {
            let axis = pose.rotation * Vec3::Y * half;
            canvas.cylinder(pose.position - axis, pose.position + axis, radius, colour);
        }
    }
}

struct Dropped {
    body: BodyHandle,
    mass: f64,
    released: f64,
}

struct TouchPad {
    world: RigidWorld,
    /// Colliders of the tiles, then of the rim bars.
    parts: Vec<ColliderHandle>,
    rig: SensorRig,
    sensors: Vec<SensorId>,
    readout: WorldReadout,
    dropped: Vec<Dropped>,
    time: f64,
    /// Frame-mean pressing force on every tile, and the fading glow drawn for it (N).
    press: Vec<f64>,
    glow: Vec<f64>,
    impulse: f64,
    history: Vec<(f64, f64, f64)>,
    quiet: (f64, f64),
    centre: (Vec3, Vec3),
    /// Farthest a loaded tile's own centre of pressure has been past its edge (m).
    stray: f64,
    peak: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let pad = rigid::fixed(&mut world, Transform::IDENTITY)?;
    let mut part = |at: Vec3, half_extents: Vec3, friction: f64, restitution: f64| {
        let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid { half_extents });
        desc.parent = Some(pad);
        desc.pose = Transform::from_translation(at);
        desc.friction = friction;
        desc.restitution = restitution;
        world.scene.insert_collider(desc)
    };
    let mut parts = Vec::new();
    for k in 0..TILES {
        for i in 0..TILES {
            let at = tile_centre(i, k) - Vec3::Y * (0.5 * TOP);
            let half = Vec3::new(0.5 * TILE, 0.5 * TOP, 0.5 * TILE);
            parts.push(part(at, half, 0.6, 0.2)?);
        }
    }
    for (x, z) in RIMS {
        parts.push(part(rim_centre(x, z), rim_half(x != 0.0), 0.3, 0.4)?);
    }
    let (rig, sensors) = wire(&world, &parts)?;
    Ok(Box::new(TouchPad {
        world,
        press: vec![0.0; TILES * TILES],
        glow: vec![0.0; TILES * TILES],
        parts,
        rig,
        sensors,
        readout: WorldReadout::new(),
        dropped: Vec::new(),
        time: 0.0,
        impulse: 0.0,
        history: Vec::new(),
        quiet: (0.0, 0.0),
        centre: (Vec3::ZERO, Vec3::ZERO),
        stray: f64::NEG_INFINITY,
        peak: 0.0,
    }))
}

const RIM_HALF: f64 = 0.11;
/// Side of the pad each rim bar stands on.
const RIMS: [(f64, f64); 4] = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)];

fn rim_centre(x: f64, z: f64) -> Vec3 {
    let out = 0.5 * TILES as f64 * TILE + 0.5 * RIM;
    Vec3::new(x * out, RIM_HALF, z * out)
}

fn rim_half(along_z: bool) -> Vec3 {
    let long = 0.5 * TILES as f64 * TILE + RIM;
    if along_z {
        Vec3::new(0.5 * RIM, RIM_HALF, long)
    } else {
        Vec3::new(long, RIM_HALF, 0.5 * RIM)
    }
}

/// Centre of a tile's top face.
fn tile_centre(i: usize, k: usize) -> Vec3 {
    let at = |n: usize| (n as f64 + 0.5 - 0.5 * TILES as f64) * TILE;
    Vec3::new(at(i), TOP, at(k))
}

/// One net contact force sensor per tile, then one per rim bar.
fn wire(world: &RigidWorld, parts: &[ColliderHandle]) -> Result<(SensorRig, Vec<SensorId>)> {
    let model = world.scene.model();
    let mut rig = SensorRig::new(model, 1)?;
    let mut sensors = Vec::new();
    for &part in parts {
        let shape = world.scene.collider_index(part).ok_or("pad collider")?;
        sensors.push(rig.add(
            model,
            SensorKind::ContactForce {
                sensing: ContactMatch::Shape(shape),
                counterpart: ContactMatch::Any,
            },
        )?);
    }
    Ok((rig, sensors))
}

impl TouchPad {
    fn release(&mut self, drop: &Drop) -> Result<()> {
        let (geometry, inertia) = match drop.item {
            Item::Ball(radius) => (
                ColliderGeometry::Ball { radius },
                rigid::ball_inertia(drop.mass, radius),
            ),
            Item::Crate(x, y, z) => {
                let half_extents = Vec3::new(x, y, z);
                (
                    ColliderGeometry::Cuboid { half_extents },
                    rigid::box_inertia(drop.mass, half_extents),
                )
            }
            Item::Log(radius, half_height) => {
                let across =
                    drop.mass * (3.0 * radius * radius + 4.0 * half_height * half_height) / 12.0;
                (
                    ColliderGeometry::Cylinder {
                        half_height,
                        radius,
                    },
                    Vec3::new(across, 0.5 * drop.mass * radius * radius, across),
                )
            }
        };
        let pose = drop.pose();
        let body = rigid::body(&mut self.world, pose, drop.mass, inertia)?;
        rigid::collider(&mut self.world, body, geometry, 0.6, 0.25)?;
        let velocity = SpatialVector::new(Vec3::from_array(drop.velocity), Vec3::ZERO);
        self.world.scene.set_body_velocity(body, velocity)?;
        self.dropped.push(Dropped {
            body,
            mass: drop.mass,
            released: self.time,
        });
        (self.rig, self.sensors) = wire(&self.world, &self.parts)?;
        Ok(())
    }

    /// Weight of everything released so far (N).
    fn weight(&self) -> f64 {
        self.dropped.iter().map(|d| d.mass * G).sum()
    }

    /// Vertical impulse the pad must have given: weight impulse plus momentum gained.
    fn expected_impulse(&self) -> f64 {
        self.dropped
            .iter()
            .map(|d| {
                let v = self
                    .world
                    .scene
                    .body_velocity(d.body)
                    .map_or(f64::NAN, |v| v.linear.y);
                d.mass * (v + G * (self.time - d.released))
            })
            .sum()
    }

    fn sheet(&self) -> Panel {
        let ink = Color32::from_rgb(196, 206, 222);
        let mut sheet = Sheet::default();
        let cell = 40;
        let (left, top) = (178, 30);
        for k in 0..TILES {
            for i in 0..TILES {
                let n = k * TILES + i;
                let (x, y) = (left + i * cell, top + k * cell);
                sheet.fill(
                    Area(x + 1, y + 1, cell - 2, cell - 2),
                    force_colour(self.glow[n]),
                );
                if self.press[n] >= 1.0 {
                    let text = format!("{:.0}", self.press[n]);
                    let inset = if text.len() > 2 { 5 } else { 11 };
                    let bright = self.glow[n] > 0.0 && force_colour(self.glow[n]).g() > 150;
                    let digits = if bright {
                        Color32::BLACK
                    } else {
                        Color32::WHITE
                    };
                    sheet.text(x + inset, y + 10, text, digits);
                }
            }
        }
        sheet.text(left, 4, "force on each tile, from above (N)", ink);
        let area = Area(62, 660, 836, 250);
        let axes = Axes {
            x: (0.0, SPEC.seconds),
            y: (0.0, 900.0),
            x_ticks: &[0.0, 3.0, 6.0, 9.0, 12.0, 15.0],
            y_ticks: &[0.0, 200.0, 400.0, 600.0, 800.0],
        };
        let map = sheet.axes(area, &axes);
        let weight = self.history.iter().map(|h| (h.0, h.2));
        sheet.curve(area, &map, weight, 6.0, Color32::from_rgb(92, 104, 124));
        let force = self.history.iter().map(|h| (h.0, h.1));
        sheet.curve(area, &map, force, 2.0, palette::AMBER);
        sheet.text(
            62,
            630,
            "all tiles together (N) over time (s)",
            palette::AMBER,
        );
        sheet.text(
            440,
            630,
            "weight let go so far",
            Color32::from_rgb(140, 152, 172),
        );
        sheet.into_panel(format!("{} touch sensors", TILES * TILES))
    }
}

/// Black through red to white on a square-root force scale.
fn force_colour(force: f64) -> Color32 {
    let t = (force / 45.0).clamp(0.0, 1.0).sqrt();
    let base = Color32::from_rgb(34, 44, 60);
    if t < 0.5 {
        palette::mix(base, Color32::from_rgb(226, 74, 60), 2.0 * t)
    } else {
        palette::mix(
            Color32::from_rgb(226, 74, 60),
            Color32::from_rgb(255, 214, 120),
            2.0 * t - 1.0,
        )
    }
}

impl Scene for TouchPad {
    fn step(&mut self, dt: f64) -> Result<()> {
        while let Some(drop) = DROPS.get(self.dropped.len())
            && drop.at <= self.time + 1e-9
        {
            self.release(drop)?;
        }
        let h = dt / SUBSTEPS as f64;
        let mut frame_impulse = 0.0;
        self.press.fill(0.0);
        for _ in 0..SUBSTEPS {
            self.world.step(h)?;
            self.time += h;
            self.readout.capture(&self.world, h)?;
            self.rig.evaluate(self.readout.frame(&self.world))?;
            let mut total = 0.0;
            let mut moment = Vec3::ZERO;
            for (n, &sensor) in self.sensors.iter().enumerate() {
                let r = self.rig.read(sensor);
                let press = -r[1];
                total += press;
                moment += Vec3::new(r[6], 0.0, r[8]) * press;
                if n < TILES * TILES && press > 1.0 {
                    let off = Vec3::new(r[6], TOP, r[8]) - tile_centre(n % TILES, n / TILES);
                    self.stray = self.stray.max(off.x.abs().max(off.z.abs()) - 0.5 * TILE);
                }
                if let Some(p) = self.press.get_mut(n) {
                    *p += press / SUBSTEPS as f64;
                }
            }
            frame_impulse += total * h;
            if self.time > QUIET && total > 0.0 {
                self.quiet.0 += total * h;
                self.quiet.1 += h;
                self.centre.0 += moment / total * h;
                let mass: f64 = self.dropped.iter().map(|d| d.mass).sum();
                for d in &self.dropped {
                    self.centre.1 += self.world.scene.body_world_com(d.body)? * (d.mass / mass * h);
                }
            }
        }
        self.impulse += frame_impulse;
        self.peak = self.peak.max(frame_impulse / dt);
        self.history
            .push((self.time, frame_impulse / dt, self.weight()));
        for (glow, press) in self.glow.iter_mut().zip(&self.press) {
            *glow = press.max(0.8 * *glow);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let half = Vec3::new(0.47 * TILE, 0.5 * TOP, 0.47 * TILE);
        for (n, &glow) in self.glow.iter().enumerate() {
            let at = tile_centre(n % TILES, n / TILES) - Vec3::Y * (0.5 * TOP);
            canvas.cuboid(Transform::from_translation(at), half, force_colour(glow));
            if glow > 1.0 {
                canvas.glow(12);
            }
        }
        for (x, z) in RIMS {
            let at = Transform::from_translation(rim_centre(x, z));
            canvas.cuboid(at, rim_half(x != 0.0), palette::GRAPHITE);
        }
        rigid::draw_colliders(&self.world, canvas, |body| {
            let i = self.dropped.iter().position(|d| d.body == body)?;
            Some(item_colour(i))
        });
        for i in 0..DROPS.len() {
            draw_cord(canvas, i, self.time, i >= self.dropped.len());
        }
        if let Some(&(_, force, weight)) = self.history.last() {
            canvas.text(format!("all tiles together  {force:5.0} N"));
            canvas.text(format!("weight let go       {weight:5.0} N"));
        }
        canvas.panel(self.sheet());
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(rigid::clearance(&self.world)?.min(1.0) - TOP),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let steady = self.quiet.0 / self.quiet.1.max(1e-9);
        let gap = (self.centre.0 - self.centre.1) / self.quiet.1.max(1e-9);
        let on_pad = self
            .dropped
            .iter()
            .filter(|d| {
                let limit = 0.5 * TILES as f64 * TILE;
                self.world
                    .scene
                    .body_pose(d.body)
                    .is_ok_and(|p| p.position.x.abs() < limit && p.position.z.abs() < limit)
            })
            .count();
        vec![
            Check::at_least(
                "objects still on the pad",
                on_pad as f64,
                DROPS.len() as f64,
                "",
            ),
            Check::at_most(
                "steady summed force off the weight",
                100.0 * (steady / self.weight() - 1.0).abs(),
                0.5,
                "%",
            ),
            Check::at_most(
                "impulse off weight x time + momentum",
                100.0 * self.impulse_error(),
                0.1,
                "%",
            ),
            Check::at_most(
                "centre of pressure off the centre of mass",
                1000.0 * Vec3::new(gap.x, 0.0, gap.z).length(),
                5.0,
                "mm",
            ),
            Check::at_most(
                "load centre past the edge of the tile that reports it",
                1000.0 * self.stray,
                1.0,
                "mm",
            ),
            Check::at_least(
                "peak summed force over the final weight",
                self.peak / self.weight(),
                1.0,
                "",
            ),
        ]
    }
}

impl TouchPad {
    fn impulse_error(&self) -> f64 {
        let expected = self.expected_impulse();
        if self.time == 0.0 {
            0.0
        } else {
            (self.impulse / expected - 1.0).abs()
        }
    }
}
