use crate::harness::outdoor::prism;
use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, LAYERS, Sand, about_z, seeds, surface_height};
use crate::harness::water::point;
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, SdfGrid};
use std::collections::HashMap;

pub const SPEC: Spec = Spec {
    name: "sand_excavator",
    about: "A driven digger bucket drags through sand, lifts its load and dumps it, seen cut open.",
    look_for: "the lip shears a wedge of bands into the bucket; once lifted, the load on the arm is exactly the weight of the sand inside, the pit is missing that same mass, and the dumped sand lands as a heap.",
    view: View::Orbit {
        start: camera([0.45, 0.68, 0.0], 2.35, 0.12, 0.14),
        rate: 0.022,
    },
    seconds: 14.0,
    limits: Limits::DEFAULT,
    gpu: true,
    build,
};

const CELL: f32 = 0.02;
const X: (f64, f64) = (-0.85, 1.55);
const HALF_BED: f64 = 0.44;
const BED: f64 = 0.42;
/// Height that parts the bed from the lifted sand (m).
const LIFTED: f64 = BED + 0.2;
/// Far end of the bed, out of the bucket's reach (m).
const FAR: f64 = 1.23;
const HALF_BUCKET: f64 = 0.25;
/// Thickness of the plates at the cutting edges and away from them (m).
const WALL: f64 = 0.036;
const STOUT: f64 = 0.066;
/// Distance from the mouth over which a side plate grows to `STOUT` (m).
const TAPER: f64 = 0.1;
/// Depth from the outer face of a plate counts this many times when it decides which way to push.
const LEAN: f64 = 4.0;
/// Sand that crosses the outline this close to an edge of the mouth went over it (m).
const RIM: f64 = 0.03;
/// Bucket profile from the top of its back plate to the lip, about the hinge pin.
const PROFILE: [[f64; 2]; 7] = [
    [-0.08, 0.02],
    [-0.19, -0.1],
    [-0.19, -0.24],
    [-0.1, -0.35],
    [0.05, -0.39],
    [0.15, -0.3945],
    [0.27, -0.4],
];
const LIP: Vec3 = Vec3::new(0.27, -0.4, 0.0);
/// Lip path: time (s), lip x and height above the bed (m), bucket pitch (deg).
const PATH: [[f64; 4]; 10] = [
    [0.0, -0.6, 0.06, -30.0],
    [1.2, -0.45, -0.13, -24.0],
    [3.4, 0.12, -0.17, -6.0],
    [4.8, 0.42, -0.08, 22.0],
    [6.0, 0.5, 0.3, 42.0],
    [7.0, 0.55, 0.45, 44.0],
    [8.0, 0.72, 0.45, 44.0],
    [9.4, 1.12, 0.38, 20.0],
    [10.8, 1.0, 0.24, -62.0],
    [14.5, 1.0, 0.42, -70.0],
];
/// Time span over which the lifted load is weighed (s).
const WEIGH: (f64, f64) = (7.0, 8.0);
/// Time span over which the lifted bucket is watched for sand coming through its plates (s).
const CARRY: (f64, f64) = (6.0, 9.4);
const BOOM_FOOT: Vec3 = Vec3::new(2.35, 0.55, -0.12);
const BOOM: f64 = 1.35;
const STICK: f64 = 0.95;

struct Excavator {
    sand: Sand,
    shape: ColliderShape,
    time: f64,
    grains: usize,
    surface: f64,
    /// Grains per cubic metre deep in the settled bed.
    number: f64,
    /// Surface height at the far end before digging (m).
    far: f64,
    /// Sinking of the far end between the start and the weighing (m).
    sunk: f64,
    draught: f64,
    /// Upward force on the bucket and weight of the sand in it while it is weighed (N).
    weighed: Vec<(f64, f64)>,
    /// Mass in the bucket and mass missing from the bed at the end of the weighing (kg).
    carried: Option<(f64, f64)>,
    /// Last place inside the bucket of every grain not yet seen outside it, bucket frame.
    held: HashMap<u32, Vec3>,
    /// Mass that came through the plates of the lifted bucket (kg, half bucket).
    leaked: f64,
}

/// Lip position and pitch at `t`: a monotone cubic through [`PATH`] with zero slope kept
/// between keys that turn back.
fn lip(t: f64) -> (Vec3, f64) {
    let n = PATH.len();
    let i = (1..n - 1).find(|&i| t < PATH[i][0]).unwrap_or(n - 1) - 1;
    let (a, b) = (PATH[i], PATH[i + 1]);
    let h = b[0] - a[0];
    let s = ((t - a[0]) / h).clamp(0.0, 1.0);
    let slope = |k: usize, c: usize| {
        if k == 0 || k == n - 1 {
            return 0.0;
        }
        let l = (PATH[k][c] - PATH[k - 1][c]) / (PATH[k][0] - PATH[k - 1][0]);
        let r = (PATH[k + 1][c] - PATH[k][c]) / (PATH[k + 1][0] - PATH[k][0]);
        if l * r <= 0.0 {
            0.0
        } else {
            2.0 * l * r / (l + r)
        }
    };
    let at = |c: usize| {
        let (s2, s3) = (s * s, s * s * s);
        (2.0 * s3 - 3.0 * s2 + 1.0) * a[c]
            + (s3 - 2.0 * s2 + s) * h * slope(i, c)
            + (3.0 * s2 - 2.0 * s3) * b[c]
            + (s3 - s2) * h * slope(i + 1, c)
    };
    (Vec3::new(at(1), at(2), 0.0), at(3).to_radians())
}

/// Distance in the plane from `p` to the segment `a b`.
fn segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
    let (px, py) = (p[0] - a[0], p[1] - a[1]);
    let t = ((px * ex + py * ey) / (ex * ex + ey * ey)).clamp(0.0, 1.0);
    (px - t * ex).hypot(py - t * ey)
}

/// True when `p` lies in the bucket's side outline.
fn inside(p: [f64; 2]) -> bool {
    let n = PROFILE.len();
    let mut odd = false;
    for i in 0..n {
        let (a, b) = (PROFILE[i], PROFILE[(i + 1) % n]);
        if (a[1] > p[1]) != (b[1] > p[1])
            && p[0] < a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
        {
            odd = !odd;
        }
    }
    odd
}

/// Nearest point of the bent plate in the side view: distance, signed height above its
/// middle towards the outside, thickness there, and whether it is one of the plate's ends.
fn plate(p: [f64; 2]) -> (f64, f64, f64, bool) {
    let last = PROFILE.len() - 2;
    let mut best = (f64::INFINITY, 0.0, WALL, false);
    for i in 0..=last {
        let (a, b) = (PROFILE[i], PROFILE[i + 1]);
        let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
        let (px, py) = (p[0] - a[0], p[1] - a[1]);
        let long = ex.hypot(ey);
        let t = (px * ex + py * ey) / (long * long);
        let end = (i == 0 && t < 0.0) || (i == last && t > 1.0);
        let t = t.clamp(0.0, 1.0);
        let d = (px - t * ex).hypot(py - t * ey);
        if d < best.0 {
            let out = (px * ey - py * ex).signum() * d;
            best = (d, out, thick(i) + t * (thick(i + 1) - thick(i)), end);
        }
    }
    best
}

/// Thickness of the bent plate at profile point `i`: `WALL` at both ends, `STOUT` between.
fn thick(i: usize) -> f64 {
    if i == 0 || i + 1 == PROFILE.len() {
        WALL
    } else {
        STOUT
    }
}

/// Thickness of a side plate at `p`, thin along the mouth.
fn side_thick(p: [f64; 2]) -> f64 {
    let mouth = segment(p, PROFILE[PROFILE.len() - 1], PROFILE[0]);
    WALL + (STOUT - WALL) * (mouth / TAPER).min(1.0)
}

/// Signed distance to the bucket: the bent plate and two side plates, thickened to the
/// outside. All but the outer fifth of a plate pushes back into the bucket.
fn bucket(p: Vec3) -> f64 {
    let lean = |out: f64| if out < 0.0 { LEAN * out } else { out };
    let q = [p.x, p.y];
    let z = p.z.abs();
    let (d, out, thickness, end) = plate(q);
    let shell = if end {
        d - 0.5 * WALL
    } else {
        (-out - 0.5 * WALL).max(lean(out + 0.5 * WALL - thickness))
    };
    let shell = shell.max(z - HALF_BUCKET);
    let mouth = segment(q, PROFILE[PROFILE.len() - 1], PROFILE[0]).min(d);
    let outline = if inside(q) { -mouth } else { mouth };
    let inner = HALF_BUCKET - WALL;
    let side = (outline - 0.5 * WALL)
        .max(inner - z)
        .max(lean(z - inner - side_thick(q)));
    shell.min(side)
}

/// Inner and outer corner of the bent plate at every profile point.
fn plate_faces() -> Vec<[[f64; 2]; 2]> {
    let n = PROFILE.len();
    let normal = |i: usize| {
        let (a, b) = (PROFILE[i], PROFILE[i + 1]);
        let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
        let l = ex.hypot(ey);
        [ey / l, -ex / l]
    };
    (0..n)
        .map(|i| {
            let (u, v) = (normal(i.max(1) - 1), normal(i.min(n - 2)));
            let s = 1.0 + u[0] * v[0] + u[1] * v[1];
            let m = [(u[0] + v[0]) / s, (u[1] + v[1]) / s];
            [-0.5 * WALL, thick(i) - 0.5 * WALL]
                .map(|h| [PROFILE[i][0] + h * m[0], PROFILE[i][1] + h * m[1]])
        })
        .collect()
}

/// Whether a grain that went from `a` inside the bucket to `b` outside it (bucket frame)
/// passed through a plate and not over the edges of the mouth.
fn through(a: Vec3, b: Vec3) -> bool {
    let n = PROFILE.len();
    let far = |p: [f64; 2]| {
        let to = |q: [f64; 2]| (p[0] - q[0]).hypot(p[1] - q[1]);
        to(PROFILE[0]).min(to(PROFILE[n - 1])) > RIM
    };
    let at = |t: f64| [a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)];
    let t = (HALF_BUCKET - a.z.abs()) / (b.z.abs() - a.z.abs());
    if b.z.abs() > HALF_BUCKET && inside(at(t)) {
        return segment(at(t), PROFILE[n - 1], PROFILE[0]) > RIM;
    }
    let cross = |u: [f64; 2], v: [f64; 2], w: [f64; 2]| {
        (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    };
    let (p, q) = (at(0.0), at(1.0));
    PROFILE.windows(2).any(|e| {
        let (s, r) = (cross(e[0], e[1], p), cross(e[0], e[1], q));
        let hit = s / (s - r);
        s * r < 0.0 && cross(p, q, e[0]) * cross(p, q, e[1]) < 0.0 && far(at(hit))
    })
}

fn build() -> Result<Box<dyn Scene>> {
    let mut cfg = GranularConfig::new([X.0 as f32, 0.0, -HALF_BED as f32], [X.1 as f32, 1.5, 0.0])
        .with_mirror(2, 1);
    cfg.cell_size = CELL;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.6;
    cfg.max_particles = 1 << 20;
    let spacing = cfg.particle_spacing();
    let mut sand = Sand::new(cfg, GranularMaterial::dry_sand())?;
    let sdf = sand.world.add_sdf(SdfGrid::from_fn(
        [-0.33, -0.51, -0.36],
        [0.38, 0.12, 0.1],
        0.01,
        |p| bucket(point(p.to_array())) as f32,
    ))?;
    let grains = seeds(
        [X.0 as f32, 0.0, -HALF_BED as f32],
        [X.1 as f32, BED as f32, 0.0],
        spacing,
        |p| Some((p.y / 0.06) as u32 % 2),
    );
    sand.world.spawn_particles(&grains)?;
    for _ in 0..60 {
        sand.world.step(1.0 / 60.0)?;
    }
    sand.read()?;
    let count = sand.grains.len();
    let deep = sand
        .grains
        .iter()
        .filter(|g| (0.1..0.3).contains(&g.position[1]));
    let number = deep.count() as f64 / ((X.1 - X.0) * HALF_BED * 0.2);
    let mut scene = Excavator {
        sand,
        shape: ColliderShape::Grid { sdf },
        time: 0.0,
        grains: count,
        surface: 0.0,
        number,
        far: 0.0,
        sunk: 0.0,
        draught: 0.0,
        weighed: Vec::new(),
        carried: None,
        held: HashMap::new(),
        leaked: 0.0,
    };
    scene.surface = scene.level(X);
    scene.far = scene.level((FAR, X.1));
    Ok(Box::new(scene))
}

impl Excavator {
    /// Hinge pin position and pitch of the bucket at `t`.
    fn pose(&self, t: f64) -> (Vec3, f64) {
        let (lip, pitch) = lip(t);
        let tip = Vec3::new(lip.x, self.surface + lip.y, 0.0);
        (tip - Quat::from_rotation_z(pitch) * LIP, pitch)
    }

    /// Mean height of the bed's surface over `x`, below the lifted sand.
    fn level(&self, x: (f64, f64)) -> f64 {
        let bed = self.sand.grains.iter().map(|g| point(g.position));
        let bed: Vec<_> = bed
            .filter(|p| p.y < LIFTED)
            .map(|p| [p.x, p.y, -p.z])
            .collect();
        surface_height(&bed, x, HALF_BED, 2.0 * f64::from(CELL), self.number)
    }

    /// Mass of the sand carried by the bucket: the grains above the bed (kg, half bucket).
    fn load(&self) -> f64 {
        let n = self
            .sand
            .grains
            .iter()
            .filter(|g| f64::from(g.position[1]) > LIFTED)
            .count();
        n as f64 * self.sand.grain_mass()
    }

    /// Follow the grains that leave the bucket, and count those that came through a plate
    /// while it is carried.
    fn watch(&mut self) {
        let (pin, pitch) = self.pose(self.time);
        let back = Quat::from_rotation_z(-pitch);
        let carried = (CARRY.0..CARRY.1).contains(&self.time);
        let mass = self.sand.grain_mass();
        for g in &self.sand.grains {
            let p = back * (point(g.position) - pin);
            let last = self.held.get(&g.id).copied();
            let near = p.length() < 0.6;
            if (!near && last.is_none()) || (near && bucket(p) <= 0.0) {
                continue;
            }
            if near && inside([p.x, p.y]) && p.z.abs() < HALF_BUCKET - WALL {
                self.held.insert(g.id, p);
            } else if let Some(from) = last {
                self.held.remove(&g.id);
                if carried && through(from, p) {
                    self.leaked += mass;
                }
            }
        }
    }

    fn draw_machine(&self, canvas: &mut Canvas) {
        let (pin, pitch) = self.pose(self.time);
        let turn = Quat::from_rotation_z(pitch);
        let shell = palette::CORAL;
        let at = |q: [f64; 2], z: f64| pin + turn * Vec3::new(q[0], q[1], z);
        let faces = plate_faces();
        let middle = Transform::new(pin - turn * Vec3::Z * (0.5 * HALF_BUCKET), turn);
        for pair in faces.windows(2) {
            prism(
                canvas,
                middle,
                &[pair[0][0], pair[1][0], pair[1][1], pair[0][1]],
                0.5 * HALF_BUCKET,
                shell,
            );
        }
        let n = PROFILE.len();
        let heart = [0.02, -0.2];
        let inner = HALF_BUCKET - WALL;
        let outer = |q: [f64; 2]| -inner - side_thick(q);
        let centre = at(heart, -HALF_BUCKET + 0.5 * WALL);
        for i in 0..n {
            let (a, b) = (PROFILE[i], PROFILE[(i + 1) % n]);
            let fan = [at(a, -inner), at(b, -inner), at(heart, -inner)];
            canvas.quad([fan[0], fan[1], fan[2], fan[2]], centre, shell);
            let fan = [at(a, outer(a)), at(b, outer(b)), at(heart, outer(heart))];
            canvas.quad([fan[0], fan[1], fan[2], fan[2]], centre, shell);
            canvas.quad(
                [
                    at(a, -inner),
                    at(b, -inner),
                    at(b, outer(b)),
                    at(a, outer(a)),
                ],
                centre,
                shell,
            );
        }
        let shoulder = Vec3::new(pin.x, pin.y, BOOM_FOOT.z);
        let reach = BOOM_FOOT - shoulder;
        let d = reach.length().min(BOOM + STICK - 1e-6);
        let along = (STICK * STICK - BOOM * BOOM + d * d) / (2.0 * d);
        let rise = (STICK * STICK - along * along).max(0.0).sqrt();
        let dir = reach.normalize();
        let elbow = shoulder + dir * along + Vec3::new(-dir.y, dir.x, 0.0) * rise;
        let limb = |canvas: &mut Canvas, a: Vec3, b: Vec3, half: f64| {
            let e = b - a;
            canvas.cuboid(
                Transform::new((a + b) * 0.5, Quat::from_rotation_z(e.y.atan2(e.x))),
                Vec3::new(0.5 * e.length() + 0.03, half, 0.05),
                palette::AMBER,
            );
        };
        limb(canvas, shoulder, elbow, 0.055);
        limb(canvas, elbow, BOOM_FOOT, 0.075);
        for joint in [shoulder, elbow, BOOM_FOOT] {
            canvas.cylinder(
                joint - Vec3::Z * 0.07,
                joint + Vec3::Z * 0.07,
                0.045,
                palette::GRAPHITE,
            );
        }
        canvas.cuboid(
            Transform::from_translation(Vec3::new(BOOM_FOOT.x + 0.25, 0.42, -0.35)),
            Vec3::new(0.42, 0.2, 0.36),
            palette::AMBER,
        );
        canvas.cuboid(
            Transform::from_translation(Vec3::new(BOOM_FOOT.x + 0.25, 0.11, -0.35)),
            Vec3::new(0.5, 0.11, 0.42),
            palette::GRAPHITE,
        );
    }
}

impl Scene for Excavator {
    fn step(&mut self, dt: f64) -> Result<()> {
        let (a, pitch) = self.pose(self.time);
        let (b, next) = self.pose(self.time + dt);
        let v = (b - a) / dt;
        let collider = Collider::new(self.shape, a.to_array().map(|x| x as f32))
            .with_rotation(about_z(pitch))
            .with_velocity(
                v.to_array().map(|x| x as f32),
                [0.0, 0.0, ((next - pitch) / dt) as f32],
            )
            .with_friction(0.35);
        self.sand.world.set_colliders(&[collider])?;
        self.sand.step(dt)?;
        self.time += dt;
        let wrench = self.sand.world.read_wrenches()?[0];
        self.draught = -2.0 * f64::from(wrench.force[0]);
        if self.time >= CARRY.0 - 0.5 {
            self.watch();
        }
        let load = self.load();
        if (WEIGH.0..WEIGH.1).contains(&self.time) {
            self.weighed
                .push((-f64::from(wrench.force[1]), 9.81 * load));
        }
        if self.carried.is_none() && self.time >= WEIGH.1 {
            let bulk = self.number * self.sand.grain_mass();
            self.sunk = self.far - self.level((FAR, X.1));
            let dug = self.surface - self.level(X) - self.sunk;
            self.carried = Some((load, bulk * dug * (X.1 - X.0) * HALF_BED));
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.draw_machine(canvas);
        let mid = 0.5 * (X.0 + X.1);
        let long = 0.5 * (X.1 - X.0);
        let pane = palette::mix(palette::STEEL, palette::SKY, 0.35);
        canvas.cuboid(
            Transform::from_translation(Vec3::new(mid, 0.25, -HALF_BED - 0.02)),
            Vec3::new(long + 0.04, 0.25, 0.018),
            pane,
        );
        for x in [X.0 - 0.02, X.1 + 0.02] {
            canvas.cuboid(
                Transform::from_translation(Vec3::new(x, 0.25, -0.5 * HALF_BED)),
                Vec3::new(0.018, 0.25, 0.5 * HALF_BED),
                pane,
            );
        }
        self.sand.draw_grains(
            canvas,
            GrainView {
                colors: &LAYERS,
                hidden: &[[0, 0], [0, 1], [1, 0], [2, 0]],
                ..Default::default()
            },
        );
        canvas.text(format!("draught      {:6.0} N", self.draught.round() + 0.0));
        canvas.text(format!("sand lifted  {:6.1} kg", 2.0 * self.load()));
        let (weighed, missing) = self.carried.map(|(a, b)| (2.0 * a, 2.0 * b)).unzip();
        canvas.text(format!("weighed      {} kg", reading(weighed, 6, 1)));
        canvas.text(format!("pit lacks    {} kg", reading(missing, 6, 1)));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: self.sand.finite(),
            energy: None,
            clearance: self.sand.lowest(),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let n = self.weighed.len() as f64;
        let force = self.weighed.iter().map(|w| w.0).sum::<f64>() / n;
        let weight = self.weighed.iter().map(|w| w.1).sum::<f64>() / n;
        let (load, missing) = self.carried.unwrap_or((f64::NAN, f64::NAN));
        vec![
            Check::within(
                "arm load off the weight of the lifted sand",
                100.0 * (force / weight - 1.0),
                5.0,
                "%",
            ),
            Check::within(
                "mass missing from the bed off the lifted mass",
                100.0 * (missing / load - 1.0),
                15.0,
                "%",
            ),
            Check::at_least("sand lifted", 2.0 * load, 40.0, "kg"),
            Check::at_most(
                "sand through the plates while carried of the lifted",
                100.0 * self.leaked / load,
                0.5,
                "%",
            ),
            Check::at_most(
                "grains lost",
                self.grains.abs_diff(self.sand.grains.len()) as f64,
                0.0,
                "",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lip_follows_its_keys_without_jumps() {
        for key in PATH {
            let (p, pitch) = lip(key[0]);
            assert!((p - Vec3::new(key[1], key[2], 0.0)).length() < 1e-9);
            assert!((pitch.to_degrees() - key[3]).abs() < 1e-9);
        }
        let speeds: Vec<Vec3> = (0..1400)
            .map(|i| (lip(f64::from(i + 1) * 0.01).0 - lip(f64::from(i) * 0.01).0) / 0.01)
            .collect();
        assert!(speeds.windows(2).all(|w| (w[1] - w[0]).length() < 0.05));
    }

    #[test]
    fn the_bucket_is_a_shell_with_an_open_mouth() {
        assert!(bucket(Vec3::new(0.0, -0.2, 0.0)) > 0.1);
        assert!(bucket(Vec3::new(-0.19, -0.17, 0.0)) < 0.0);
        assert!(bucket(Vec3::new(0.0, -0.2, HALF_BUCKET - 0.5 * WALL)) < 0.0);
        assert!(bucket(Vec3::new(0.3, 0.1, 0.0)) > 0.1);
    }

    #[test]
    fn a_plate_pushes_inward_until_its_outer_fifth() {
        let floor = |depth: f64| bucket(Vec3::new(0.0, -0.3767 + 0.5 * WALL - depth, 0.0));
        assert!(
            floor(0.3 * STOUT) < floor(0.15 * STOUT) && floor(0.7 * STOUT) < floor(0.3 * STOUT)
        );
        assert!(floor(0.95 * STOUT) > floor(0.8 * STOUT) && floor(1.2 * STOUT) > 0.0);
        let lip = |y: f64| bucket(Vec3::new(LIP.x, LIP.y + y, 0.0));
        assert!(lip(0.6 * WALL) > 0.0 && lip(-0.6 * WALL) > 0.0 && lip(0.0) < 0.0);
        let side = |z: f64| bucket(Vec3::new(-0.05, -0.2, -z));
        assert!(side(HALF_BUCKET - WALL + 0.7 * STOUT) < side(HALF_BUCKET - WALL + 0.3 * STOUT));
        assert!(side(HALF_BUCKET - WALL + 1.1 * STOUT) > 0.0);
    }

    #[test]
    fn only_sand_that_went_through_a_plate_counts_as_leaked() {
        let heart = Vec3::new(0.0, -0.3, 0.0);
        assert!(through(heart, Vec3::new(0.0, -0.45, 0.0)));
        assert!(through(heart, Vec3::new(-0.27, -0.2, 0.0)));
        assert!(through(
            Vec3::new(0.0, -0.3, -0.2),
            Vec3::new(0.0, -0.3, -0.3)
        ));
        assert!(!through(
            Vec3::new(0.2, -0.3, 0.0),
            Vec3::new(0.32, -0.36, 0.0)
        ));
        assert!(!through(heart, Vec3::new(0.3, 0.0, 0.0)));
        assert!(!through(
            Vec3::new(0.25, -0.37, 0.0),
            Vec3::new(0.262, -0.43, 0.0)
        ));
    }
}
