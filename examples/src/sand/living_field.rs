use crate::harness::buggy::{self, draw_lugged, lugged};
use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, draw_bed, draw_tray};
use molla_granular::ground::{
    GivenGround, GivenSurface, Grain, GroundLayer, LivingConfig, LivingGround, TileKey,
};
use molla_granular::{
    BodyId, ColliderShape, DrivenWheel, GranularConfig, GranularMaterial, MaterialId, Particle,
};
use std::collections::BTreeMap;

pub const SPEC: Spec = Spec {
    name: "living_field",
    about: "A wheel rolls over a bed of sand that is computed grain by grain only around the wheel and lies still everywhere else.",
    look_for: "the ground turns into moving grains (amber) just ahead of the wheel and comes to rest behind it with the rut in it (teal); then all of it takes the colour of the sand, and nothing shows where the grains begin.",
    view: View::Fixed(camera([0.5, 0.25, 2.2], 2.9, -0.95, 0.36)),
    seconds: 8.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const LENGTH: f32 = 9.6;
const WIDTH: f32 = 4.4;
const CELL: f32 = 0.025;
/// Grains from the surface to the bottom of the bed.
const DEEP: u32 = 32;
const BED: f32 = 0.4;
const START: f32 = 0.8;
const WHEEL: DrivenWheel = DrivenWheel {
    radius: buggy::RADIUS as f32,
    width: buggy::WIDTH as f32,
    load: 2500.0,
    forward_speed: 1.0,
    slip: 0.2,
    friction: 0.6,
};
const LUGS: (usize, f64) = (10, 0.045);
/// Largest heading off the bed's length (rad) and time of a whole swing (s).
const SWING: (f64, f64) = (0.32, 6.4);
/// Time from which the colours of the states fade, and until which (s).
const FADE: (f64, f64) = (4.6, 6.0);
/// Depth to which the grains of ground at rest are drawn (m).
const SKIN: f32 = 0.045;
/// Depth to which they are drawn where the wheel may have passed (m).
const RUT: f32 = 0.26;

/// Low light across the bed.
const LOW_SUN: Vec3 = Vec3::new(0.35, 0.36, -0.865);

const UNTOUCHED: u32 = 0;
const AWAKE: u32 = 1;
const RESTED: u32 = 2;
const STATES: [Color32; 3] = [LAYERS[0], palette::AMBER, palette::TEAL];

struct Field {
    ground: LivingGround,
    wheel: BodyId,
    time: f64,
    /// Turn of the wheel about its axle.
    turned: f64,
    reach: f64,
    deepest: f64,
    /// Grains near the surface of every tile at rest in the bed.
    still: BTreeMap<TileKey, Vec<Particle>>,
    /// Times and places of the wheel along x and z.
    path: Vec<(f64, [f32; 2])>,
    grains: Vec<Particle>,
    lowest: f32,
    most_awake: usize,
    tiles: usize,
    /// Grains that woke and rested, less those that the tiles hold.
    lost: i64,
}

fn build() -> Result<Box<dyn Scene>> {
    let engine = crate::harness::gpu::cached(molla_granular::engine()?)?;
    let margin = 4.0 * CELL;
    let mut cfg = GranularConfig::new(
        [-1.0, -margin, -1.0],
        [LENGTH + 1.0, BED + 2.5 * WHEEL.radius, WIDTH + 1.0],
    );
    cfg.cell_size = CELL;
    cfg.max_particles = 1 << 21;
    let ground = GivenGround {
        surface: GivenSurface::Flat(f64::from(BED)),
        layers: vec![GroundLayer {
            thickness: BED,
            material: MaterialId(0),
            tag: 0,
        }],
        spacing: 0.5 * CELL,
        columns: 16,
        grains: DEEP,
        seed: 1,
    };
    let mut living = LivingConfig::new(ground, CELL);
    living.wake_margin = 10.0 * CELL;
    let mut ground = LivingGround::new(&engine, cfg, living, &[GranularMaterial::dry_sand()])?;
    let gravity = ground.world().config().gravity[1];
    let sdf = ground.world_mut().add_sdf(lugged(LUGS.0, LUGS.1))?;
    let mut body = WHEEL.body([START, BED, 0.5 * WIDTH - 0.33], gravity);
    body.collider.shape = ColliderShape::Grid { sdf };
    let wheel = ground.world_mut().add_body(body)?;
    let side = ground.living().config().ground.side() as f32;
    let mut field = Field {
        ground,
        wheel,
        time: 0.0,
        turned: 0.0,
        reach: 0.0,
        deepest: 0.0,
        still: BTreeMap::new(),
        path: Vec::new(),
        grains: Vec::new(),
        lowest: BED,
        most_awake: 0,
        tiles: ((LENGTH / side).round() * (WIDTH / side).round()) as usize,
        lost: 0,
    };
    for z in 0..(WIDTH / side).round() as i32 {
        for x in 0..(LENGTH / side).round() as i32 {
            let key = TileKey { z, x };
            let skin = field.skin(key);
            field.still.insert(key, skin);
        }
    }
    field.gather()?;
    Ok(Box::new(field))
}

fn shown(g: &Grain, state: u32) -> Particle {
    Particle {
        position: g.position.to_array(),
        velocity: [0.0; 3],
        material: MaterialId(g.material),
        tag: state,
        id: g.id,
    }
}

/// Heading of the wheel off the length of the bed.
fn heading(time: f64) -> f64 {
    let (most, period) = SWING;
    most * (std::f64::consts::TAU * time / period).sin()
}

impl Field {
    fn pose(&self) -> Quat {
        Quat::from_rotation_y(-heading(self.time)) * Quat::from_rotation_z(-self.turned)
    }

    /// Points the wheel along its path for the next step.
    fn steer(&mut self, dt: f64) {
        let turn = Quat::from_rotation_y(-heading(self.time));
        let rate = (heading(self.time + dt) - heading(self.time)) / dt;
        let spin = f64::from(WHEEL.angular_speed());
        let along = turn * Vec3::X * f64::from(WHEEL.forward_speed);
        let omega = turn * Vec3::Z * -spin - Vec3::Y * rate;
        let pose = self.pose();
        if let Some(body) = self.ground.world_mut().body_mut(self.wheel) {
            let c = &mut body.collider;
            c.linear_velocity[0] = along.x as f32;
            c.linear_velocity[2] = along.z as f32;
            c.angular_velocity = [omega.x as f32, omega.y as f32, omega.z as f32];
            c.rotation = [pose.x as f32, pose.y as f32, pose.z as f32, pose.w as f32];
        }
        self.turned += spin * dt;
        self.time += dt;
    }

    /// Distance from the wheel to the nearest ground at rest.
    fn measure_reach(&self) -> f64 {
        let Some(body) = self.ground.world().body(self.wheel) else {
            return 0.0;
        };
        let living = self.ground.living();
        let side = living.config().ground.side();
        let [x, _, z] = body.collider.position.map(f64::from);
        let beside = |k: i32, v: f64, half: f64| {
            let low = f64::from(k) * side;
            (low - v - half).max(v - half - low - side).max(0.0)
        };
        let (long, wide) = (f64::from(WHEEL.radius), 0.5 * f64::from(WHEEL.width));
        self.still
            .keys()
            .filter(|k| !living.is_awake(**k))
            .map(|k| beside(k.x, x, long).hypot(beside(k.z, z, wide)))
            .fold(f64::INFINITY, f64::min)
    }

    /// Grains of a tile at rest that lie near its surface.
    fn skin(&self, key: TileKey) -> Vec<Particle> {
        let living = self.ground.living();
        let kept = living.store().get(key).is_some();
        let state = if kept { RESTED } else { UNTOUCHED };
        living
            .resting_grains(key, self.ground.world().materials())
            .iter()
            .filter(|g| g.position.y > BED - if kept { RUT } else { SKIN })
            .map(|g| shown(g, state))
            .collect()
    }

    fn gather(&mut self) -> Result<()> {
        let bed: Vec<TileKey> = self.still.keys().copied().collect();
        for key in bed {
            let awake = self.ground.living().is_awake(key);
            let drawn = !self.still[&key].is_empty();
            if awake && drawn {
                self.still.insert(key, Vec::new());
            } else if !awake && !drawn {
                let skin = self.skin(key);
                self.still.insert(key, skin);
            }
        }
        let moving = self.ground.world().read_grain_states()?;
        let living = self.ground.living();
        self.most_awake = self.most_awake.max(living.awake().count());
        let per_tile = living.config().ground.grains_per_tile();
        let held: usize = living.store().iter().map(|(_, t)| t.len()).sum();
        let tiles = living.store().iter().count() + living.awake().count();
        self.lost = (tiles * per_tile) as i64 - (held + moving.len()) as i64;
        self.lowest = moving.iter().map(|g| g.position.y).fold(BED, f32::min);
        let inside = |g: &&Grain| {
            let p = g.position;
            (0.0..LENGTH).contains(&p.x) && (0.0..WIDTH).contains(&p.z)
        };
        self.grains = moving
            .iter()
            .filter(inside)
            .map(|g| shown(g, AWAKE))
            .collect();
        self.grains.extend(self.still.values().flatten());
        Ok(())
    }

    /// Mean depth of the track below the old surface where the wheel was 0.7 m
    /// of its way ago; the top grains of fresh ground count as depth 0.
    fn track(&self) -> Option<f64> {
        let ago = 0.7 / f64::from(WHEEL.forward_speed);
        let at = self.path.iter().rev().find(|p| p.0 <= self.time - ago)?;
        let (cell, half) = (1.5 * CELL, 0.4 * WHEEL.width);
        let n = (half / cell).ceil() as i32;
        let mut tops = BTreeMap::new();
        for g in &self.grains {
            let [x, y, z] = g.position;
            let (dx, dz) = (x - at.1[0], z - at.1[1]);
            if dx.abs() < half && dz.abs() < half {
                let key = ((dx / cell).round() as i32, (dz / cell).round() as i32);
                let top = tops.entry(key).or_insert(f32::NEG_INFINITY);
                *top = top.max(y);
            }
        }
        let inner = |k: &&(i32, i32)| k.0.abs() < n && k.1.abs() < n;
        let tops: Vec<f32> = tops
            .iter()
            .filter(|(k, _)| inner(k))
            .map(|t| *t.1)
            .collect();
        if tops.is_empty() {
            return None;
        }
        let mean = tops.iter().sum::<f32>() / tops.len() as f32;
        Some(f64::from(BED - 0.25 * CELL - mean))
    }

    /// Depth of the lug tips below the old surface.
    fn sinkage(&self) -> f64 {
        let w = self.ground.world();
        match (w.body(self.wheel), w.body_load(self.wheel)) {
            (Some(b), Some(l)) => f64::from(WHEEL.report(b, &l, BED).sinkage),
            _ => f64::NAN,
        }
    }
}

impl Scene for Field {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.steer(dt);
        self.ground.step(dt as f32)?;
        if let Some(body) = self.ground.world().body(self.wheel) {
            let [x, _, z] = body.collider.position;
            self.path.push((self.time, [x, z]));
        }
        self.reach = self.measure_reach();
        self.deepest = self.deepest.max(self.sinkage());
        self.gather()
    }

    fn draw(&self, canvas: &mut Canvas) {
        let (x, z) = (f64::from(LENGTH), f64::from(WIDTH));
        let mut bed = *self.ground.world().config();
        bed.domain_min = [0.0; 3];
        bed.domain_max = [LENGTH, bed.domain_max[1], WIDTH];
        let fade = ((self.time - FADE.0) / (FADE.1 - FADE.0)).clamp(0.0, 1.0);
        let colors = STATES.map(|c| palette::mix(c, LAYERS[0], fade));
        canvas.sun = Some(LOW_SUN);
        canvas.ground(|canvas| {
            draw_tray(
                canvas,
                (0.0, x),
                (0.0, z),
                f64::from(BED),
                false,
                palette::VIOLET,
            );
            let view = GrainView {
                colors: &colors,
                hidden: &[[1, 0]],
                detail: 2,
                ..Default::default()
            };
            draw_bed(&bed, &self.grains, canvas, view);
        });
        if let Some(body) = self.ground.world().body(self.wheel) {
            let c = &body.collider;
            let p = Vec3::from(c.position.map(f64::from));
            draw_lugged(canvas, Transform::new(p, self.pose()), LUGS.0, LUGS.1);
            canvas.focus = Some(Vec3::new(p.x - 0.35, 0.25, p.z));
        }
        let awake = self.ground.living().awake().count();
        canvas.text(format!(
            "computed now {:4.1} % of the bed   awake up to {:.1} m from the wheel",
            100.0 * awake as f64 / self.tiles as f64,
            self.reach
        ));
        let tips = 1e3 * self.sinkage();
        let track = self
            .track()
            .map_or("  -".into(), |d| format!("{:3.0}", 1e3 * d));
        canvas.text(format!(
            "below the old surface:  lug tips {tips:3.0} mm   tread {:3.0} mm   track behind {track} mm",
            tips - 1e3 * LUGS.1
        ));
        canvas.text(if self.time < FADE.0 {
            "light: untouched   amber: moving grains   teal: at rest again"
        } else {
            "the same ground in its own colour"
        });
    }

    fn sample(&self) -> Result<Sample> {
        let finite = |g: &Particle| g.position.iter().all(|v| v.is_finite());
        Ok(Sample {
            finite: self.grains.iter().all(finite),
            energy: None,
            clearance: Some(f64::from(self.lowest)),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let counts = self.ground.living().counts();
        vec![
            Check::at_most("grains lost or gained", self.lost.abs() as f64, 0.0, ""),
            Check::at_most("loads on ground at rest", counts.missed as f64, 0.0, ""),
            Check::at_least(
                "tiles at rest with a new shape",
                counts.kept as f64,
                20.0,
                "",
            ),
            Check::at_most(
                "most ground computed at once",
                100.0 * self.most_awake as f64 / self.tiles as f64,
                25.0,
                "% of the bed",
            ),
            Check::at_least("deepest wheel", 1e3 * self.deepest, 50.0, "mm"),
        ]
    }
}
