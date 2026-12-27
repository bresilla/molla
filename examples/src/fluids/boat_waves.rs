use super::wave_tank::{piston_height, wavenumber};
use crate::harness::prelude::*;
use crate::harness::water::{self, Fluid, Look};
use molla_sim::runtime::{BodyDesc, BodyKind};
use molla_solvers::box_tank_walls;
use molla_solvers::coupling::SphRigid;
use molla_solvers::sph_scene::{BOUNDARY_INSET, SphRigidBody};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "boat_waves",
    about: "A 3.4 kg model hull floats free while a paddle sends 1 s waves at it.",
    look_for: "the hull first sits at the draft its weight asks for, then pitches and heaves once per wave, rolls back upright every time and drifts slowly down the tank.",
    view: View::Orbit {
        start: camera([1.3, 0.2, 0.4], 2.4, 0.24, 0.34),
        rate: -0.025,
    },
    seconds: 11.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const S: f32 = 0.02;
const TANK: [f32; 3] = [2.6, 0.6, 0.8];
const DEPTH: f64 = 0.28;
const LENGTH: f64 = 0.62;
const BEAM: f64 = 0.27;
const HEIGHT: f64 = 0.15;
const MASS: f64 = 3.4;
/// Height of the ballasted centre of mass over the keel (m).
const COM: f64 = 0.05;
const START: Vec3 = Vec3::new(1.05, 0.0, 0.4);
const YAW: f64 = 0.5;
const PERIOD: f64 = 1.0;
const STROKE: f64 = 0.055;
const PADDLE: f64 = 0.1;
/// The water rests this long before the paddle starts (s).
const CALM: f64 = 1.6;
const BEACH: f64 = 2.05;
const SUBSTEPS: usize = 24;
const LOOK: Look = Look {
    spacing: S as f64,
    min: Vec3::ZERO,
    max: Vec3::new(TANK[0] as f64, TANK[1] as f64, TANK[2] as f64),
    foam: [0.6, 1.6],
};

struct Boat {
    world: RigidWorld,
    fluid: Fluid,
    coupled: SphRigid,
    time: f64,
    /// Draft in the calm (m), and height of the hull over time in the waves.
    calm: Vec<f64>,
    heave: Vec<(f64, f64)>,
    tilt: f64,
    worst_tilt: f64,
    leaked: usize,
    /// Hull volume closed to water over the drawn hull's, below the hydrostatic draft.
    sealed: f64,
}

/// Half breadth of the hull at `x` from midships and `y` over the keel.
fn breadth(x: f64, y: f64) -> f64 {
    let along = (2.0 * x / LENGTH).abs().min(1.0);
    let up = (y / HEIGHT).clamp(0.0, 1.0);
    0.5 * BEAM * (1.0 - along.powf(2.6)) * up.powf(0.45)
}

/// Volume of the hull below `draft`.
fn displaced(draft: f64) -> f64 {
    let n = 200;
    let (dx, dy) = (LENGTH / f64::from(n), draft / f64::from(n));
    (0..n * n)
        .map(|k| {
            let x = (f64::from(k % n) + 0.5) * dx - 0.5 * LENGTH;
            2.0 * breadth(x, (f64::from(k / n) + 0.5) * dy) * dx * dy
        })
        .sum()
}

/// Draft at which the hull displaces its own mass of water.
fn hydrostatic_draft() -> f64 {
    let (mut lo, mut hi) = (0.0, HEIGHT);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if 1000.0 * displaced(mid) < MASS {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Hull boundary samples about its centre of mass: the closed skin of every cross section and
/// the deck, moved into the hull by the fluid inset along the section's normal.
fn hull_samples() -> Vec<Vec3> {
    let s = f64::from(S);
    let gap = BOUNDARY_INSET * s;
    let mut out: Vec<Vec3> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut push = |p: Vec3| {
        let key = (p / (0.5 * s)).round();
        if seen.insert((key.x as i64, key.y as i64, key.z as i64)) {
            out.push(p - Vec3::Y * COM);
        }
    };
    let long = (LENGTH / (0.5 * s)).ceil() as usize;
    for i in 0..=long {
        let x = (LENGTH - 2.0 * gap) * (i as f64 / long as f64 - 0.5);
        let skin = |j: usize| {
            let y = HEIGHT * (j as f64 / 400.0).powi(3);
            Vec3::new(x, y, breadth(x, y))
        };
        for j in 0..400 {
            let (a, b) = (skin(j), skin(j + 1));
            let along = (b - a).normalize();
            let p = (a + b) * 0.5 + Vec3::new(0.0, along.z, -along.y) * gap;
            let (y, z) = (p.y.min(HEIGHT - gap), p.z.max(0.0));
            push(Vec3::new(x, y, z));
            push(Vec3::new(x, y, -z));
        }
        let half = (breadth(x, HEIGHT) - gap).max(0.0);
        let across = (4.0 * half / s).ceil().max(1.0) as usize;
        for k in 0..=across {
            let z = half * (2.0 * k as f64 / across as f64 - 1.0);
            push(Vec3::new(x, HEIGHT - gap, z));
        }
        let keel = (breadth(x, gap) / (0.5 * s)).ceil() as usize;
        for k in 0..=keel {
            let z = (0.5 * s * k as f64).min((breadth(x, gap) - gap).max(0.0));
            push(Vec3::new(x, gap, z));
            push(Vec3::new(x, gap, -z));
        }
    }
    out
}

/// Volume of the hull below `draft` that water cannot reach past the boundary `samples` (given
/// about the centre of mass): on a 5 mm grid, particle centres keep one spacing from every
/// sample and flood in from outside, and the water reaches 0.4 spacings past its centres.
fn sealed(samples: &[Vec3], draft: f64) -> f64 {
    let (s, dx) = (f64::from(S), 0.005);
    let deep = ((draft + 0.06) / dx).ceil() * dx;
    let low = Vec3::new(-0.5 * LENGTH - 0.06, draft - deep, -0.5 * BEAM - 0.06);
    let high = Vec3::new(0.5 * LENGTH + 0.06, draft, 0.5 * BEAM + 0.06);
    let n = [high.x - low.x, high.y - low.y, high.z - low.z].map(|e| (e / dx).round() as usize);
    let at = |i: [usize; 3]| (i[2] * n[1] + i[1]) * n[0] + i[0];
    let centre = |i: [usize; 3]| low + Vec3::from_array(i.map(|k| (k as f64 + 0.5) * dx));
    let near = |p: Vec3, r: f64, mark: &mut dyn FnMut(usize)| {
        let q = (p - low).to_array();
        let span = |a: usize| {
            let from = ((q[a] - r) / dx).max(0.0) as usize;
            from..(((q[a] + r) / dx).max(0.0) as usize + 1).min(n[a])
        };
        for z in span(2) {
            for y in span(1) {
                for x in span(0) {
                    if (centre([x, y, z]) - p).length() <= r {
                        mark(at([x, y, z]));
                    }
                }
            }
        }
    };
    let mut blocked = vec![false; n[0] * n[1] * n[2]];
    for p in samples {
        near(*p + Vec3::Y * COM, s, &mut |i| blocked[i] = true);
    }
    let mut wet = vec![false; blocked.len()];
    let mut front = vec![[0usize; 3]];
    while let Some(i) = front.pop() {
        if std::mem::replace(&mut wet[at(i)], true) {
            continue;
        }
        for a in 0..3 {
            for k in [i[a].wrapping_sub(1), i[a] + 1] {
                let mut next = i;
                next[a] = k;
                if k < n[a] && !blocked[at(next)] && !wet[at(next)] {
                    front.push(next);
                }
            }
        }
    }
    let mut water = wet.clone();
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                if wet[at([x, y, z])] {
                    near(centre([x, y, z]), 0.4 * s, &mut |i| water[i] = true);
                }
            }
        }
    }
    let keel = (0..n[1])
        .find(|&y| centre([0, y, 0]).y > 0.0)
        .unwrap_or(n[1]);
    let dry = (0..n[2])
        .flat_map(|z| (keel..n[1]).map(move |y| (y, z)))
        .flat_map(|(y, z)| (0..n[0]).map(move |x| [x, y, z]))
        .filter(|i| !water[at(*i)])
        .count();
    dry as f64 * dx.powi(3)
}

fn paddle(t: f64) -> f64 {
    let t = (t - CALM).max(0.0);
    let ramp = (t / PERIOD).min(1.0);
    PADDLE + 0.5 * STROKE * ramp * ramp * (3.0 - 2.0 * ramp) * (TAU / PERIOD * t).sin()
}

fn beach(x: f64) -> f64 {
    0.42 * (x - BEACH) / (f64::from(TANK[0]) - BEACH)
}

fn build() -> Result<Box<dyn Scene>> {
    let s = f64::from(S);
    let [length, height, width] = TANK.map(f64::from);
    let mut world = RigidWorld::new()?;
    water::tank_colliders(&mut world, TANK, 0.2)?;
    let start = Transform::new(
        START + Vec3::Y * (DEPTH - hydrostatic_draft() + COM),
        Quat::from_rotation_y(YAW),
    );
    let half = Vec3::new(0.5 * LENGTH, 0.5 * HEIGHT, 0.5 * BEAM);
    let hull = rigid::body(
        &mut world,
        start,
        MASS,
        rigid::box_inertia(MASS, half) * 0.8,
    )?;
    let blade = world.scene.insert_body(BodyDesc {
        kind: BodyKind::Kinematic,
        params: molla_sim::BodyParams::new()
            .with_pose(Transform::from_translation(Vec3::X * PADDLE)),
        ..Default::default()
    })?;
    let coupled = SphRigid {
        bodies: vec![hull, blade],
    };
    let skin = hull_samples();
    let float = hydrostatic_draft();
    let sealed = sealed(&skin, float) / displaced(float);
    let bodies = vec![
        SphRigidBody::new(skin),
        SphRigidBody::new(water::sheet(
            Vec3::new(-BOUNDARY_INSET * s, 0.0, 0.0),
            Vec3::Y * height,
            Vec3::Z * width,
            s,
        )),
    ];
    let mut walls = box_tank_walls([0.0; 3], TANK, S);
    walls.extend(water::tank_lid(TANK, S));
    let slope = Vec3::new(length - BEACH, 0.42, 0.0);
    let sink = Vec3::new(-slope.y, slope.x, 0.0).normalize() * (BOUNDARY_INSET * s);
    walls.extend(water::narrow(&water::sheet(
        Vec3::X * BEACH - sink,
        slope,
        Vec3::Z * width,
        s,
    )));
    let still = water::lattice([PADDLE as f32, 0.0, 0.0], TANK, S, |p| {
        let q = start.inverse_transform_point(p) + Vec3::Y * COM;
        let in_hull = q.y > -0.4 * s
            && q.z.abs() < breadth(q.x, q.y + 0.4 * s) + 0.4 * s
            && q.x.abs() < 0.5 * LENGTH;
        p.y < DEPTH && p.y > beach(p.x) + 0.4 * s && !in_hull
    });
    let fluid = Fluid::new(S, [0.0; 3], TANK, still, &walls, bodies)?;
    Ok(Box::new(Boat {
        world,
        fluid,
        coupled,
        time: 0.0,
        calm: Vec::new(),
        heave: Vec::new(),
        tilt: 0.0,
        worst_tilt: 0.0,
        leaked: 0,
        sealed,
    }))
}

impl Boat {
    fn hull(&self) -> Transform {
        self.world
            .scene
            .body_pose(self.coupled.bodies[0])
            .unwrap_or(Transform::IDENTITY)
    }

    /// Period in 0.5..2 s at which the hull's heave is strongest.
    fn heave_period(&self) -> Option<f64> {
        let from = CALM + 3.0 * PERIOD;
        let used: Vec<_> = self.heave.iter().filter(|h| h.0 > from).collect();
        if used.len() < 45 {
            return None;
        }
        let n = used.len() as f64;
        let mean = used.iter().map(|h| h.1).sum::<f64>() / n;
        let power = |period: f64| {
            let (mut c, mut s) = (0.0, 0.0);
            for (i, (t, y)) in used.iter().copied().enumerate() {
                let window = 0.5 - 0.5 * (TAU * (i as f64 + 0.5) / n).cos();
                let (sin, cos) = (TAU / period * t).sin_cos();
                c += window * (y - mean) * cos;
                s += window * (y - mean) * sin;
            }
            c.hypot(s)
        };
        (100..=400)
            .map(|i| 1.0 / (f64::from(i) * 0.005))
            .max_by(|&a, &b| power(a).total_cmp(&power(b)))
    }

    fn draw_hull(&self, canvas: &mut Canvas) {
        let pose = self.hull();
        let (long, rows) = (48, 14);
        let at = |x: f64, y: f64, z: f64| pose.transform_point(Vec3::new(x, y - COM, z));
        let station = |i: usize| LENGTH * (i as f64 / long as f64 - 0.5);
        for (bottom, top, color) in [
            (0.0, 0.45, palette::ROSE),
            (0.45, 0.52, palette::IVORY),
            (0.52, 1.0, palette::VIOLET),
        ] {
            let mut points = Vec::new();
            let mut faces = Vec::new();
            for side in [-1.0, 1.0] {
                let base = points.len();
                for i in 0..=long {
                    for j in 0..=rows {
                        let u = f64::from(j) / f64::from(rows);
                        let y = HEIGHT * (bottom + (top - bottom) * u * u);
                        points.push(at(station(i), y, side * breadth(station(i), y)));
                    }
                }
                let stride = rows as usize + 1;
                for i in 0..long {
                    for j in 0..rows as usize {
                        let k = base + i * stride + j;
                        faces.push([k, k + 1, k + stride + 1]);
                        faces.push([k, k + stride + 1, k + stride]);
                    }
                }
            }
            canvas.surface(&points, &faces, color);
        }
        let deck: Vec<Vec3> = (0..=long)
            .flat_map(|i| {
                let b = breadth(station(i), HEIGHT);
                [at(station(i), HEIGHT, -b), at(station(i), HEIGHT, b)]
            })
            .collect();
        let faces: Vec<[usize; 3]> = (0..long)
            .flat_map(|i| [[2 * i, 2 * i + 1, 2 * i + 3], [2 * i, 2 * i + 3, 2 * i + 2]])
            .collect();
        let deck_color = palette::AMBER;
        canvas.surface(&deck, &faces, deck_color);
        let cabin = pose.compose(&Transform::from_translation(Vec3::new(
            0.03,
            HEIGHT + 0.03 - COM,
            0.0,
        )));
        canvas.cuboid(cabin, Vec3::new(0.085, 0.03, 0.055), palette::IVORY);
        let roof = pose.compose(&Transform::from_translation(Vec3::new(
            0.03,
            HEIGHT + 0.066 - COM,
            0.0,
        )));
        canvas.cuboid(roof, Vec3::new(0.095, 0.006, 0.065), palette::TEAL);
        canvas.cylinder(
            at(-0.09, HEIGHT, 0.0),
            at(-0.09, HEIGHT + 0.17, 0.0),
            0.005,
            palette::STEEL,
        );
    }
}

impl Scene for Boat {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        let blade = self.coupled.bodies[1];
        for _ in 0..SUBSTEPS {
            let v = (paddle(self.time + h) - paddle(self.time)) / h;
            let twist = SpatialVector::new(Vec3::X * v, Vec3::ZERO);
            self.world.scene.set_body_velocity(blade, twist)?;
            let Fluid { engine, sim, .. } = &mut self.fluid;
            self.coupled
                .step(&mut self.world, sim, engine, h as f32, 1)?;
            self.time += h;
            let x = Vec3::X * paddle(self.time);
            self.world
                .scene
                .set_body_pose(blade, Transform::from_translation(x))?;
        }
        self.fluid.read()?;
        let pose = self.hull();
        if self.time < CALM {
            if self.time > 0.5 * CALM {
                self.calm.push(DEPTH - (pose.position.y - COM));
            }
        } else {
            self.heave.push((self.time, pose.position.y));
        }
        self.tilt = (pose.rotation * Vec3::Y)
            .y
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        self.worst_tilt = self.worst_tilt.max(self.tilt);
        let outside = self.fluid.water.outside([0.0; 3], TANK, S);
        self.leaked = self.leaked.max(outside);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        water::draw_tank(canvas, TANK);
        let [length, height, width] = TANK.map(f64::from);
        canvas.cuboid(
            Transform::from_translation(Vec3::new(
                paddle(self.time) - 0.02,
                0.5 * height,
                0.5 * width,
            )),
            Vec3::new(0.018, 0.5 * height - 0.01, 0.5 * width - 0.004),
            palette::CORAL,
        );
        let deep = Vec3::Z * width;
        let (foot, top) = (Vec3::X * BEACH, Vec3::new(length, 0.42, 0.0));
        let corner = Vec3::X * length;
        let inside = Vec3::new(length - 0.1, 0.05, 0.5 * width);
        canvas.quad([foot, top, top + deep, foot + deep], inside, palette::LIME);
        canvas.sheet([foot + deep, corner + deep, top + deep], palette::LIME);
        canvas.quad(
            [corner, top, top + deep, corner + deep],
            inside,
            palette::LIME,
        );
        canvas.hero(|canvas| self.draw_hull(canvas));
        let water = &self.fluid.water;
        water::draw_water(canvas, &LOOK, &water.positions, &water.velocities);
        let k = wavenumber(TAU / PERIOD, DEPTH);
        canvas.text(format!("tilt of the hull   {:5.1} deg", self.tilt));
        canvas.text(format!(
            "paddle set for     {:5.0} mm waves, {:.2} m long",
            1e3 * piston_height(STROKE, k, DEPTH),
            TAU / k
        ));
        let heave = reading(self.heave_period(), 5, 2);
        canvas.text(format!("hull heaves every  {heave} s"));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.fluid.water.finite() && rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let draft = self.calm.iter().sum::<f64>() / self.calm.len() as f64;
        let period = self.heave_period().unwrap_or(f64::NAN);
        vec![
            Check::within(
                "hull volume closed to water off the drawn hull",
                100.0 * (self.sealed - 1.0),
                10.0,
                "%",
            ),
            Check::within(
                "calm draft off the hydrostatic draft",
                1e3 * (draft - hydrostatic_draft()),
                0.5e3 * f64::from(S),
                "mm",
            ),
            Check::within(
                "heave period off the wave period",
                100.0 * (period / PERIOD - 1.0),
                5.0,
                "%",
            ),
            Check::at_most("largest tilt", self.worst_tilt, 35.0, "deg"),
            Check::at_most("tilt at the end", self.tilt, 20.0, "deg"),
            Check::at_most("particles outside the tank", self.leaked as f64, 0.0, ""),
            self.fluid.check(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hull_skin_has_no_hole_a_particle_fits_through() {
        let s = f64::from(S);
        let samples = hull_samples();
        for i in 0..=60 {
            let x = 0.9 * LENGTH * (f64::from(i) / 60.0 - 0.5);
            for j in 0..=60 {
                let u = f64::from(j) / 60.0;
                let y = HEIGHT * u * u * u;
                for f in [-1.0f64, 0.0, 1.0] {
                    let on_skin = j == 0 || f.abs() == 1.0;
                    let p = Vec3::new(x, y, f * breadth(x, y)) - Vec3::Y * COM;
                    let near = samples
                        .iter()
                        .map(|q| (*q - p).length())
                        .fold(f64::INFINITY, f64::min);
                    assert!(!on_skin || near < 1.3 * s, "hole at {p:?}: {near}");
                }
            }
        }
    }

    #[test]
    fn a_hull_with_an_open_keel_does_not_seal_its_volume() {
        let draft = hydrostatic_draft();
        let whole = hull_samples();
        let open: Vec<Vec3> = whole.iter().copied().filter(|p| p.y + COM > 0.02).collect();
        let share = |samples: &[Vec3]| sealed(samples, draft) / displaced(draft);
        assert!((share(&whole) - 1.0).abs() < 0.1, "{}", share(&whole));
        assert!(share(&open) < 0.8, "{}", share(&open));
    }

    #[test]
    fn the_hull_displaces_its_weight_at_its_draft() {
        let draft = hydrostatic_draft();
        assert!((1000.0 * displaced(draft) - MASS).abs() < 1e-3);
        assert!(draft > 0.03 && draft < 0.6 * HEIGHT, "{draft}");
    }
}
