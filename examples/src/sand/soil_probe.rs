use crate::harness::outdoor;
use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand};
use molla_granular::{
    BodyId, Collider, ColliderShape, DrivenWheel, GranularConfig, GranularMaterial, MaterialId,
    SdfGrid, SdfId, YieldSurface,
};

pub const SPEC: Spec = Spec {
    name: "soil_probe",
    about: "One tyre and one plough share cross the same firm soil.",
    look_for: "the wide tyre stays on top, the narrow share cuts in.",
    view: View::Fixed(camera([2.0, 0.55, 1.2], 6.4, 1.05, 0.42)),
    seconds: 7.0,
    limits: Limits {
        budget: 6000.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

const SWEEP: f32 = 0.9;
const LONG: f32 = 0.85;
const HIGH: f32 = 0.42;
fn wheel() -> DrivenWheel {
    DrivenWheel {
        radius: set("PROBE_RADIUS", 0.85),
        width: 0.45,
        load: 16e3,
        forward_speed: speed(),
        slip: set("PROBE_WHEELSPIN", 0.08),
        friction: set("PROBE_RUBBER", 0.6),
    }
}

fn bed() -> f32 {
    set("PROBE_BED", 0.5)
}

fn layer() -> f32 {
    bed() / COLOURS.len() as f32
}

fn depth() -> f32 {
    set("PROBE_DEPTH", 0.25)
}

fn share() -> f32 {
    set("PROBE_BLADE", 0.35)
}

/// Angle of the blade from the ground, rad.
fn rake() -> f32 {
    set("PROBE_RAKE", 45.0).to_radians()
}

/// Travel over which the blade goes down, m.
fn entry() -> f32 {
    set("PROBE_IN", 0.9)
}

fn length() -> f32 {
    set("PROBE_LENGTH", 4.2)
}

fn width() -> f32 {
    set("PROBE_WIDTH", 2.6)
}

fn speed() -> f32 {
    set("PROBE_SPEED", 1.4)
}

fn tyre_at() -> f32 {
    set("PROBE_TYRE_AT", 0.6)
}

fn share_at() -> f32 {
    set("PROBE_SHARE_AT", 1.4)
}

/// Seconds one crossing takes.
fn cross() -> f64 {
    f64::from((length() - 0.98) / speed())
}

/// Stretch of travel over which forces are averaged, m.
fn steady() -> [f32; 2] {
    [set("PROBE_FROM", 1.2), length() - 1.05]
}

const PALE: Color32 = LAYERS[0];
const BROWN: Color32 = LAYERS[1];
const COLOURS: [Color32; 5] = [BROWN, PALE, BROWN, BROWN, PALE];

/// Thickness of the mouldboard, m.
const PLATE: f32 = 0.12;

fn set(name: &str, usual: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(usual)
}

fn soil(cell: f32) -> GranularMaterial {
    let cohesion = 1e3 * set("PROBE_C", 12.0);
    let slip = set("PROBE_SLIP", 0.02);
    GranularMaterial {
        density: set("PROBE_RHO", 1700.0),
        youngs: 1e6 * set("PROBE_E", 15.0),
        cohesion,
        tensile_strength: 0.3 * cohesion,
        tear_strain: (slip > 0.0).then(|| slip / cell),
        tear_pressure: Some(1e3 * set("PROBE_TEAR", 48.4)).filter(|p| *p > 0.0),
        yield_surface: if set("PROBE_PYRAMID", 0.0) > 0.0 {
            YieldSurface::MohrCoulomb
        } else {
            YieldSurface::DruckerPrager
        },
        ..GranularMaterial::dry_sand()
    }
}

fn with(name: &str) -> bool {
    set(name, 1.0) > 0.0
}

/// Draught of a flat blade by the wedge of Reece with the crescents of McKyes and Ali, N: what
/// the weight, the cohesion and the speed of the soil ask for, and the weight of the `pile` that
/// lies on the wedge up to a distance ahead of the blade. In plane strain, `plane` puts in what
/// the cone holds along the slip surface.
fn wedge(m: &GranularMaterial, plane: bool, pile: impl Fn(f64) -> f64) -> [f64; 4] {
    let (mut c, mut phi) = (
        f64::from(m.cohesion),
        f64::from(m.friction_angle).to_radians(),
    );
    if plane {
        let full = 3.0 - phi.sin();
        c *= 6.0 * phi.cos() / (3f64.sqrt() * full);
        phi = (6.0 * phi.sin() / (3f64.sqrt() * full)).atan();
    }
    let g = f64::from(m.density) * 9.81;
    let (d, w, rake, steel) = (
        f64::from(depth()),
        f64::from(share()),
        f64::from(rake()),
        f64::from(set("PROBE_FRICTION", 0.4)).atan(),
    );
    let cot = |x: f64| 1.0 / x.tan();
    (150..1200)
        .map(|i| {
            let b = 1e-3 * f64::from(i);
            let (r, s) = (
                d * (cot(rake) + cot(b)),
                d * cot(b) * (1.0 + 2.0 * cot(rake) / cot(b)).sqrt(),
            );
            let weight = 0.5 * g * r * d * (w + 2.0 * s / 3.0);
            let held = c * d * (1.0 + cot(b) * cot(b + phi)) * (w + s);
            let v = f64::from(speed());
            let thrown = f64::from(m.density) * v * v * d * w * (b.tan() + cot(b + phi))
                / (1.0 + b.tan() * cot(rake));
            let grip = (rake + steel).cos() + (rake + steel).sin() * cot(b + phi);
            [weight, held, thrown, pile(r)].map(|p| p * (rake + steel).sin() / grip)
        })
        .filter(|p| p[0] > 0.0 && p[1] >= 0.0)
        .min_by(|a, b| (a[0] + a[1] + a[3]).total_cmp(&(b[0] + b[1] + b[3])))
        .unwrap_or_default()
}

/// Draught of one share by ASABE D497 for a soil factor, N.
fn asabe(factor: f64) -> f64 {
    let kmh = 3.6 * f64::from(speed());
    factor * (652.0 + 5.1 * kmh * kmh) * f64::from(share()) * 100.0 * f64::from(depth())
}

fn back(y: f32) -> f32 {
    y - 1.1 * y * y
}

fn wing(y: f32) -> f32 {
    share() + 0.5 * (y - 0.1).max(0.0)
}

fn share_distance(p: [f32; 3], board: bool) -> f32 {
    let [x, y, z] = p;
    if set("PROBE_FLAT", 0.0) > 0.0 {
        let face = x * rake().sin() + y * rake().cos();
        let plate = [face, -face - PLATE, -y, y - HIGH, -z, z - share()];
        return plate.into_iter().fold(f32::MIN, f32::max);
    }
    let steep = 1.0 - 2.2 * y.clamp(0.0, HIGH);
    let face = (x + SWEEP * z.max(0.0) + back(y.clamp(0.0, HIGH)))
        / (1.0 + SWEEP * SWEEP + steep * steep).sqrt();
    let slab = [-y, y - HIGH, -z, (z - wing(y)) / 1.118];
    let slab = slab.into_iter().fold(f32::MIN, f32::max);
    if board {
        return slab.max(face).max(-face - PLATE);
    }
    let long = set("PROBE_LONG", LONG);
    let body = slab.max(face + 0.5 * PLATE).max(-x - long);
    if set("PROBE_SLIM", 0.0) > 0.0 {
        body.max(z - PLATE)
    } else {
        body
    }
}

struct Probe {
    sand: Sand,
    wheel: BodyId,
    sdf: [SdfId; 2],
    home: Vec<[f32; 3]>,
    surface: f32,
    time: f64,
    log: Vec<[f64; 7]>,
    inside: usize,
    /// Volume one grain fills in the undisturbed soil, m^3.
    grain_room: f64,
    dense: Vec<(f64, [[f64; 3]; 9])>,
    rut: f64,
    ruts: Vec<[f64; 3]>,
    /// Sums for the tyre: steps, torque over radius, pull, load, grains touching it and those that
    /// slide on it.
    grip: [f64; 6],
}

fn build() -> Result<Box<dyn Scene>> {
    let cell = set("PROBE_CELL", 0.03);
    let mut cfg = GranularConfig::new([0.0; 3], [length(), 2.4, width()]);
    cfg.cell_size = cell;
    cfg.floor_friction = 0.6;
    cfg.wall_friction = set("PROBE_WALL", 0.5);
    cfg.max_particles =
        (length() * bed() * width() / cfg.particle_spacing().powi(3) * 1.05) as u32 + 4096;
    let mut sand = Sand::new(cfg, soil(cell))?;
    for (i, _) in COLOURS.iter().enumerate() {
        let low = i as f32 * layer();
        sand.world.spawn_box(
            [0.0, low, 0.0],
            [length(), low + layer(), width()],
            MaterialId(0),
            i as u32,
            [0.0; 3],
        )?;
    }
    for _ in 0..15 {
        sand.world.step(1.0 / 60.0)?;
    }
    sand.read()?;
    let mut top: Vec<f32> = sand.grains.iter().map(|g| g.position[1]).collect();
    let k = top.len() - top.len() / 100;
    let surface = *top.select_nth_unstable_by(k, f32::total_cmp).1 + 0.25 * cell;
    let grain_room = f64::from(length() * width() * surface) / sand.grains.len() as f64;
    let count = sand.grains.iter().map(|g| g.id).max().unwrap_or(0) as usize + 1;
    let mut home = vec![[0.0; 3]; count];
    for g in &sand.grains {
        home[g.id as usize] = g.position;
    }
    let mut tyre = wheel().body(
        [
            0.5,
            surface + if with("PROBE_TYRE") { 0.0 } else { 9.0 },
            tyre_at(),
        ],
        sand.world.config().gravity[1],
    );
    tyre.confined = false;
    let wheel = sand.world.add_body(tyre)?;
    let mut shape = |board| {
        sand.world.add_sdf(SdfGrid::from_fn(
            [-LONG - 0.09, -0.09, -0.09],
            [0.09, HIGH + 0.09, 0.62],
            0.015,
            |p| share_distance(p.to_array(), board),
        ))
    };
    let sdf = [shape(true)?, shape(false)?];
    println!(
        "grains {}, surface {surface:.3}, substep {:.2e}",
        sand.grains.len(),
        sand.world.stable_substep()
    );
    let probe = Probe {
        sand,
        wheel,
        sdf,
        home,
        surface,
        time: 0.0,
        log: Vec::new(),
        inside: 0,
        grain_room,
        dense: Vec::new(),
        rut: 0.0,
        ruts: Vec::new(),
        grip: [0.0; 6],
    };
    for (step, squeeze) in [
        (0.0, 1.0),
        (0.25, 1.0),
        (0.5, 1.0),
        (0.75, 1.0),
        (0.0, 0.95),
    ] {
        let at = [
            1.0 + step * cell,
            surface - depth() + step * cell,
            share_at() + step * cell,
        ];
        let parts = probe.densities(at, squeeze)?;
        println!(
            "still density, {step} cells aside, squeezed to {squeeze}: {}",
            words(&parts)
        );
    }
    Ok(Box::new(probe))
}

fn words(parts: &[[f64; 3]; 9]) -> String {
    parts
        .map(|[counted, strain, gain]| format!("{counted:.2}|{strain:.2}|{gain:.3}"))
        .join(" ")
}

impl Probe {
    fn done(&self) -> bool {
        self.time > cross() * f64::from(set("PROBE_PASSES", 1.0))
    }

    fn tip(&self) -> ([f32; 3], [f32; 3]) {
        let run = speed() * self.time.min(cross()) as f32;
        let u = (run / entry()).min(1.0);
        let down = (depth() + 0.06) * u * u * (3.0 - 2.0 * u);
        let rate = (depth() + 0.06) * 6.0 * u * (1.0 - u) / entry() * speed();
        let speed = if self.done() {
            [0.0; 3]
        } else {
            [speed(), -rate, 0.0]
        };
        ([0.3 + run, self.surface + 0.06 - down, share_at()], speed)
    }

    /// Rut or furrow over a stretch: how far the surface lies below the old one at its deepest
    /// strip, and the deepest soil that moved by more than 5 cm.
    fn trace(&self, x: [f32; 2], z: [f32; 2]) -> [f64; 2] {
        let bin = 0.05;
        let (nx, nz) = (
            ((x[1] - x[0]) / bin) as usize,
            ((z[1] - z[0]) / bin) as usize,
        );
        if nx * nz == 0 {
            return [0.0; 2];
        }
        let mut top = vec![0.0f32; nx * nz];
        let mut moved = 0.0f32;
        for g in &self.sand.grains {
            let p = g.position;
            let (i, k) = ((p[0] - x[0]) / bin, (p[2] - z[0]) / bin);
            if i >= 0.0 && k >= 0.0 && (i as usize) < nx && (k as usize) < nz {
                let cell = &mut top[k as usize * nx + i as usize];
                *cell = cell.max(p[1]);
            }
            let h = self.home[g.id as usize];
            if (x[0]..x[1]).contains(&h[0]) && (z[0]..z[1]).contains(&h[2]) {
                let far = (0..3).map(|a| (p[a] - h[a]).powi(2)).sum::<f32>().sqrt();
                if far > 0.05 {
                    moved = moved.max(self.surface - h[1]);
                }
            }
        }
        let lowest = top
            .chunks(nx)
            .map(|strip| strip.iter().sum::<f32>() / nx as f32)
            .fold(f32::MAX, f32::min);
        [f64::from(self.surface - lowest), f64::from(moved)]
    }

    /// Parts of the draught by [`wedge`] under the soil that lies above the old surface now.
    fn by_hand(&self, plane: bool) -> [f64; 4] {
        let cfg = self.sand.world.config();
        let weight = f64::from(cfg.particle_volume() * soil(cfg.cell_size).density) * 9.81;
        let (tip, _) = self.tip();
        let lean = rake().tan().recip();
        let mut rings = [0.0; 200];
        for g in &self.sand.grains {
            let p = g.position;
            if p[1] < self.surface || p[0] < tip[0] - (p[1] - tip[1]) * lean {
                continue;
            }
            let ahead = (p[0] - tip[0] + depth() * lean).max(0.0);
            let beside = (tip[2] - p[2]).max(p[2] - tip[2] - share()).max(0.0);
            if let Some(ring) = rings.get_mut((100.0 * ahead.hypot(beside)) as usize) {
                *ring += weight;
            }
        }
        wedge(&soil(cfg.cell_size), plane, |reach| {
            rings.iter().take((100.0 * reach) as usize).sum()
        })
    }

    /// Density over that of the undisturbed soil, the one by the strain of the grains, and the
    /// stored volume gain: in steps of 2 cm of distance ahead of a board at `tip`, and last in a
    /// box 0.5 m ahead. Positions are first squeezed along x towards the tip.
    fn densities(&self, tip: [f32; 3], squeeze: f32) -> Result<[[f64; 3]; 9]> {
        let part = |p: [f32; 3]| {
            if !(0.05..0.18).contains(&p[1]) || !(0.05..0.3).contains(&p[2]) {
                return None;
            }
            if (0.5..0.6).contains(&p[0]) {
                return Some(8);
            }
            let ahead = if set("PROBE_FLAT", 0.0) > 0.0 {
                p[0] * rake().sin() + p[1] * rake().cos()
            } else {
                p[0] + SWEEP * p[2].max(0.0) + back(p[1])
            };
            if ahead < 0.0 {
                return None;
            }
            let d = share_distance(p, true);
            (0.0..0.16).contains(&d).then_some((d / 0.02) as usize)
        };
        let mut found = [[0.0; 3]; 9];
        for (g, s) in self.sand.grains.iter().zip(self.sand.world.read_strain()?) {
            let mut p: [f32; 3] = std::array::from_fn(|a| g.position[a] - tip[a]);
            p[0] *= squeeze;
            if let Some(i) = part(p) {
                found[i][0] += 1.0;
                found[i][1] += f64::from((-s.gain).exp() / s.volume);
                found[i][2] += f64::from(s.gain);
            }
        }
        let mut room = [0usize; 9];
        for i in 0..320 {
            for j in 0..26 {
                for k in 0..50 {
                    let mid = |n: i32, from: f32| from + 0.005 * (n as f32 + 0.5);
                    if let Some(i) = part([mid(i, -0.9), mid(j, 0.05), mid(k, 0.05)]) {
                        room[i] += 1;
                    }
                }
            }
        }
        Ok(std::array::from_fn(|i| {
            let [n, strain, gain] = found[i];
            let space = 1.25e-7 * room[i].max(1) as f64;
            [
                n * self.grain_room / space,
                strain / n.max(1.0),
                gain / n.max(1.0),
            ]
        }))
    }

    /// Prints the draught over the travel, and how far the soil has sheared ahead of the share.
    fn report_band(&self) {
        let force: Vec<String> = self
            .log
            .iter()
            .step_by(3)
            .map(|l| format!("{:.2}:{:.1}", l[0] * f64::from(speed()), 1e-3 * l[1]))
            .collect();
        println!("draught in kN by travel in m: {}", force.join(" "));
        println!(
            "density: counted, by strain, stored gain; every 2 cm ahead of the board, last 0.5 m ahead"
        );
        for (time, parts) in &self.dense {
            println!(
                "  density at {:.2} m: {}",
                time * f64::from(speed()),
                words(parts)
            );
        }
        let Ok(strain) = self.sand.world.read_strain() else {
            return;
        };
        let strain: Vec<f32> = strain.iter().map(|s| s.plastic).collect();
        let m = soil(self.sand.world.config().cell_size);
        let tear = m.tear_strain.unwrap_or(f32::MAX);
        let (tip, _) = self.tip();
        let torn = strain.iter().filter(|q| **q > tear).count() as f32
            * self.sand.world.config().particle_spacing().powi(3);
        println!("broken soil {:.1} l, tear strain {tear:.3}", 1e3 * torn);
        for level in [0.05, 0.12, 0.19] {
            let mut bins = [(0.0f32, 0u32); 60];
            for (g, q) in self.sand.grains.iter().zip(&strain) {
                let p: [f32; 3] = std::array::from_fn(|a| g.position[a] - tip[a]);
                let near = (p[1] - level).abs() < 0.02 && (0.05..0.25).contains(&p[2]);
                let i = ((p[0] + 0.4) / 0.02).floor();
                if near && (0.0..60.0).contains(&i) {
                    let bin = &mut bins[i as usize];
                    *bin = (bin.0 + q, bin.1 + 1);
                }
            }
            let line: Vec<String> = bins
                .iter()
                .map(|(sum, n)| format!("{:.2}", sum / (*n).max(1) as f32))
                .collect();
            println!(
                "strain at {level} m from -0.4 m on, every 2 cm: {}",
                line.join(" ")
            );
        }
    }

    fn mean(&self, k: usize) -> f64 {
        let used: Vec<f64> = self
            .log
            .iter()
            .filter(|l| (steady()[0]..steady()[1]).contains(&(l[0] as f32 * speed())))
            .map(|l| l[k])
            .collect();
        used.iter().sum::<f64>() / used.len() as f64
    }
}

impl Scene for Probe {
    fn slowdown(&self) -> f64 {
        match f64::from(set("PROBE_SLOW", 0.0)) {
            slow if slow > 0.0 => slow,
            _ => 7.0 / (cross() + 0.02),
        }
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        let (tip, moves) = self.tip();
        let part = |i: usize, friction: f32| {
            let half = [0.025, 0.5 * HIGH, 0.5 * share()];
            let (shape, at) = if set("PROBE_BOX", 0.0) > 0.0 {
                let middle = [tip[0] - half[0], tip[1] + half[1], tip[2] + half[2]];
                (ColliderShape::Box { half_extents: half }, middle)
            } else {
                (ColliderShape::Grid { sdf: self.sdf[i] }, tip)
            };
            Collider::new(shape, at)
                .with_velocity(moves, [0.0; 3])
                .with_friction(friction)
        };
        let parts = [
            part(0, set("PROBE_FRICTION", 0.4)),
            part(1, set("PROBE_BODY_FRICTION", 0.4)),
        ];
        let count = match (with("PROBE_SHARE"), with("PROBE_BODY")) {
            (false, _) => 0,
            (true, false) => 1,
            _ => 2,
        };
        self.sand.world.set_colliders(&parts[..count])?;
        let (pass, next) = (
            (self.time / cross()) as usize,
            ((self.time + dt) / cross()) as usize,
        );
        if next > pass {
            let rut = self.trace([1.2, length() - 1.4], [tyre_at() - 0.3, tyre_at() + 0.3]);
            let sunk: Vec<f64> = self
                .log
                .iter()
                .filter(|l| (1.0..1.8).contains(&(l[0] - pass as f64 * cross())))
                .map(|l| l[2])
                .collect();
            self.ruts
                .push([rut[0], rut[1], sunk.iter().sum::<f64>() / sunk.len() as f64]);
            println!(
                "pass {}: rut {:.1} mm, soil moved to {:.1} mm, tyre sinks {:.1} mm",
                pass + 1,
                1e3 * rut[0],
                1e3 * rut[1],
                1e3 * self.ruts[pass][2]
            );
            if !self.done() && (next as f32) < set("PROBE_PASSES", 1.0) {
                let y = self.surface + wheel().radius + 0.01;
                let c = &mut self
                    .sand
                    .world
                    .body_mut(self.wheel)
                    .ok_or("wheel")?
                    .collider;
                c.position = [0.5, y, tyre_at()];
                c.linear_velocity = [speed(), 0.0, 0.0];
            }
        }
        if self.done() {
            let c = &mut self
                .sand
                .world
                .body_mut(self.wheel)
                .ok_or("wheel")?
                .collider;
            c.linear_velocity[0] = 0.0;
            c.angular_velocity = [0.0; 3];
        }
        if !with("PROBE_TYRE") {
            let c = &mut self
                .sand
                .world
                .body_mut(self.wheel)
                .ok_or("wheel")?
                .collider;
            (c.position[1], c.linear_velocity[1]) = (10.0, 0.0);
        }
        self.sand.step(dt)?;
        self.time += dt;
        let push: Vec<f64> = self
            .sand
            .world
            .read_wrenches()?
            .iter()
            .take(count)
            .map(|w| -f64::from(w.force[0]))
            .collect();
        let push = [
            push.first().copied().unwrap_or(0.0),
            push.get(1).copied().unwrap_or(0.0),
        ];
        let hand = [false, true].map(|plane| self.by_hand(plane).iter().sum::<f64>());
        let body = self.sand.world.body(self.wheel).ok_or("wheel")?;
        let load = self.sand.world.body_load(self.wheel).ok_or("wheel")?;
        let r = wheel().report(body, &load, self.surface);
        let way = self.time as f32 * speed();
        if with("PROBE_TYRE") && (0.9..length() - 1.3).contains(&way) {
            let c = &body.collider;
            let (radius, half) = (wheel().radius, 0.5 * wheel().width);
            let turn = c.angular_velocity[2];
            let creep = 0.5 * wheel().slip * speed();
            let mut touch = [0.0; 2];
            for g in &self.sand.grains {
                let p: [f32; 3] = std::array::from_fn(|a| g.position[a] - c.position[a]);
                let far = p[0].hypot(p[1]);
                if p[2].abs() > half - 0.05
                    || far > radius + 0.5 * self.sand.world.config().cell_size
                {
                    continue;
                }
                let rim = [
                    c.linear_velocity[0] - turn * p[1],
                    c.linear_velocity[1] + turn * p[0],
                ];
                let along = [-p[1] / far, p[0] / far];
                let slide =
                    (g.velocity[0] - rim[0]) * along[0] + (g.velocity[1] - rim[1]) * along[1];
                touch[0] += 1.0;
                touch[1] += f64::from(u8::from(slide.abs() > creep));
            }
            let thrust = f64::from(load.torque[2] / radius);
            let step = [
                1.0,
                thrust,
                f64::from(load.force[0]),
                f64::from(load.force[1]),
                touch[0],
                touch[1],
            ];
            for (sum, x) in self.grip.iter_mut().zip(step) {
                *sum += x;
            }
        }
        self.log.push([
            self.time,
            push[0] + push[1],
            f64::from(r.sinkage),
            f64::from(r.drawbar_pull),
            push[1],
            hand[0],
            hand[1],
        ]);
        let behind = (0.5 + speed() * self.time as f32 - 1.3).max(0.35);
        if with("PROBE_TYRE") && behind > 0.4 {
            self.rut =
                self.trace([behind, behind + 0.5], [tyre_at() - 0.3, tyre_at() + 0.3])[0].max(0.0);
        }
        if with("PROBE_SHARE") && self.log.len().is_multiple_of(6) {
            let parts = self.densities(self.tip().0, 1.0)?;
            self.dense.push((self.time, parts));
        }
        let (tip, _) = self.tip();
        let deep = -self.sand.world.config().cell_size;
        let hidden = |g: &&molla_granular::Particle| {
            let p = std::array::from_fn(|a| g.position[a] - tip[a]);
            share_distance(p, true).min(if with("PROBE_BODY") {
                share_distance(p, false)
            } else {
                1.0
            }) < deep
        };
        if with("PROBE_SHARE") {
            self.inside = self
                .inside
                .max(self.sand.grains.iter().filter(hidden).count());
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let (long, wide, high) = (f64::from(length()), f64::from(width()), f64::from(bed()));
        for (at, half) in [
            (
                [0.5 * long, -0.03, 0.5 * wide],
                [0.5 * long + 0.06, 0.03, 0.5 * wide],
            ),
            (
                [-0.03, 0.5 * high, 0.5 * wide],
                [0.03, 0.5 * high, 0.5 * wide],
            ),
            (
                [long + 0.03, 0.5 * high, 0.5 * wide],
                [0.03, 0.5 * high, 0.5 * wide],
            ),
            (
                [0.5 * long, 0.5 * high, -0.03],
                [0.5 * long + 0.06, 0.5 * high, 0.03],
            ),
        ] {
            canvas.cuboid(
                Transform::from_translation(Vec3::from(at)),
                Vec3::from(half),
                palette::SKY,
            );
        }
        self.sand.draw_grains(
            canvas,
            GrainView {
                colors: &COLOURS,
                hidden: &[[1, 0], [0, 0], [0, 1], [2, 0]],
                ..Default::default()
            },
        );
        if with("PROBE_TYRE")
            && let Some(body) = self.sand.world.body(self.wheel)
        {
            let c = &body.collider;
            let q = c.rotation.map(f64::from);
            let turn = molla_math::Quat::from_xyzw(q[0], q[1], q[2], q[3])
                * Quat::from_rotation_x(-std::f64::consts::FRAC_PI_2);
            let hub = Transform::new(Vec3::from(c.position.map(f64::from)), turn);
            outdoor::wheel(canvas, hub, 0.84, 0.45, palette::SKY);
            outdoor::lugs(canvas, hub, 0.83, 0.45, 24);
        }
        if !with("PROBE_SHARE") {
            return;
        }
        let (tip, _) = self.tip();
        let tip = Vec3::from(tip.map(f64::from));
        let (ny, nz) = (12usize, 8usize);
        let at = |j: usize, k: usize, rear: bool| {
            let y = HIGH * j as f32 / ny as f32;
            let z = wing(y) * k as f32 / nz as f32;
            let steep = 1.0 - 2.2 * y;
            let thick = PLATE * (1.0 + SWEEP * SWEEP + steep * steep).sqrt();
            let x = -SWEEP * z - back(y) - if rear { thick } else { 0.0 };
            tip + Vec3::new(x.into(), y.into(), z.into())
        };
        for j in 0..ny {
            for k in 0..nz {
                for rear in [false, true] {
                    let q = [
                        at(j, k, rear),
                        at(j, k + 1, rear),
                        at(j + 1, k + 1, rear),
                        at(j + 1, k, rear),
                    ];
                    canvas.quad(q, at(j, k, !rear), palette::CORAL);
                }
            }
            for k in [0, nz] {
                let q = [
                    at(j, k, false),
                    at(j + 1, k, false),
                    at(j + 1, k, true),
                    at(j, k, true),
                ];
                canvas.quad(q, at(j, nz / 2, false) - Vec3::X * 0.05, palette::CORAL);
            }
        }
        for k in 0..nz {
            for j in [0, ny] {
                let q = [
                    at(j, k, false),
                    at(j, k + 1, false),
                    at(j, k + 1, true),
                    at(j, k, true),
                ];
                canvas.quad(q, at(ny / 2, k, false) - Vec3::X * 0.05, palette::CORAL);
            }
        }
        if with("PROBE_BODY") {
            canvas.cuboid(
                Transform::from_translation(
                    tip + Vec3::new(
                        -0.52,
                        0.2,
                        if set("PROBE_SLIM", 0.0) > 0.0 {
                            0.06
                        } else {
                            0.175
                        },
                    ),
                ),
                Vec3::new(
                    0.32,
                    0.2,
                    if set("PROBE_SLIM", 0.0) > 0.0 {
                        0.06
                    } else {
                        0.175
                    },
                ),
                palette::CORAL,
            );
        }
        canvas.cuboid(
            Transform::from_translation(tip + Vec3::new(-0.6, 0.75, 0.06)),
            Vec3::new(0.06, 0.36, 0.04),
            palette::SKY,
        );
        if let Some(l) = self.log.last() {
            canvas.text(format!("rut of tyre  {:4.0} mm", 1e3 * self.rut));
            canvas.text(format!(
                "share runs   {:4.0} mm deep",
                1e3 * (self.surface as f64 - tip.y).max(0.0)
            ));
            canvas.text(format!("share needs  {:4.1} kN", 1e-3 * l[1]));
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sand.finite(),
            energy: None,
            clearance: self.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let g = self.grip;
        if g[0] > 0.0 {
            println!(
                "tyre: thrust {:.2} kN, resistance {:.2} kN, pull {:.2} kN, load {:.1} kN; {:.0} grains touch it, {:.0} % of them slide; friction {}",
                1e-3 * g[1].abs() / g[0],
                1e-3 * (g[1].abs() - g[2]) / g[0],
                1e-3 * g[2] / g[0],
                1e-3 * g[3] / g[0],
                g[4] / g[0],
                100.0 * g[5] / g[4],
                wheel().friction
            );
        }
        let rut = self.trace([1.2, length() - 1.4], [tyre_at() - 0.3, tyre_at() + 0.3]);
        let furrow = self.trace([1.2, length() - 1.4], [share_at() - 0.2, share_at() + 0.6]);
        let by_hand = self.by_hand(false);
        self.report_band();
        let any = |name: &str, v: f64, unit| Check::at_least(name.to_string(), v, -1e9, unit);
        vec![
            any("draught of the share", 1e-3 * self.mean(1), "kN"),
            any("by McKyes and Ali, weight", 1e-3 * by_hand[0], "kN"),
            any("by McKyes and Ali, cohesion", 1e-3 * by_hand[1], "kN"),
            any("by McKyes and Ali, speed", 1e-3 * by_hand[2], "kN"),
            any(
                "by McKyes and Ali, pile at the end",
                1e-3 * by_hand[3],
                "kN",
            ),
            any("by hand with its pile", 1e-3 * self.mean(5), "kN"),
            any("draught over it", self.mean(1) / self.mean(5), ""),
            any(
                "draught over it at the plane-strain strength of the cone",
                self.mean(1) / self.mean(6),
                "",
            ),
            any("by ASABE, coarse soil", 1e-3 * asabe(0.45), "kN"),
            any("by ASABE, medium soil", 1e-3 * asabe(0.7), "kN"),
            any(
                "of it on the body behind the board",
                1e-3 * self.mean(4),
                "kN",
            ),
            any("sinkage of the tyre", 1e3 * self.mean(2), "mm"),
            {
                let half = 0.5 * wheel().width - 0.03;
                let under = self.sand.grains.iter().filter(|g| {
                    let x = g.position[0] - (0.5 + speed() * self.time.min(cross()) as f32);
                    let gap = x * x / (2.0 * wheel().radius);
                    (g.position[2] - tyre_at()).abs() < half
                        && self.log.last().is_some_and(|l| {
                            g.position[1]
                                > self.surface - l[2] as f32 + gap
                                    - 0.6 * self.sand.world.config().cell_size
                        })
                });
                let (low, high) = under.fold((f32::MAX, f32::MIN), |(a, b), g| {
                    (a.min(g.position[0]), b.max(g.position[0]))
                });
                any(
                    "length of ground the tyre touches",
                    1e3 * f64::from(high - low),
                    "mm",
                )
            },
            any("pull of the tyre", 1e-3 * self.mean(3), "kN"),
            any("rut: surface below the old one", 1e3 * rut[0], "mm"),
            any("rut: deepest soil moved over 5 cm", 1e3 * rut[1], "mm"),
            any("furrow: surface below the old one", 1e3 * furrow[0], "mm"),
            any(
                "furrow: deepest soil moved over 5 cm",
                1e3 * furrow[1],
                "mm",
            ),
            {
                let (tip, _) = self.tip();
                let mut spots = std::collections::BTreeMap::new();
                for g in &self.sand.grains {
                    let p: [f32; 3] = std::array::from_fn(|a| g.position[a] - tip[a]);
                    let d = share_distance(p, true).min(if with("PROBE_BODY") {
                        share_distance(p, false)
                    } else {
                        1.0
                    });
                    if with("PROBE_SHARE") && d < -self.sand.world.config().cell_size {
                        *spots
                            .entry(p.map(|x| (10.0 * x).floor() as i32))
                            .or_insert(0) += 1;
                    }
                }
                println!("grains inside by decimetre of x, y, z: {spots:?}");
                any(
                    "grains inside at the end",
                    spots.values().sum::<i32>().into(),
                    "",
                )
            },
            any("most grains inside the share", self.inside as f64, ""),
        ]
    }
}
