use crate::harness::prelude::*;
use crate::harness::sand::{GrainView, Sand, UMBER, about_z, seeds, surface_height};
use crate::harness::water::point;
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, SdfGrid};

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
const WALL: f64 = 0.036;
/// Bucket profile from the top of its back plate to the lip, about the hinge pin.
const PROFILE: [[f64; 2]; 6] = [
    [-0.08, 0.02],
    [-0.19, -0.1],
    [-0.19, -0.24],
    [-0.1, -0.35],
    [0.05, -0.39],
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

/// Signed distance to the bucket: the bent plate and two side plates.
fn bucket(p: Vec3) -> f64 {
    let q = [p.x, p.y];
    let n = PROFILE.len();
    let plate = (1..n)
        .map(|i| segment(q, PROFILE[i - 1], PROFILE[i]))
        .fold(f64::INFINITY, f64::min);
    let shell = (plate - 0.5 * WALL).max(p.z.abs() - HALF_BUCKET);
    let mouth = segment(q, PROFILE[n - 1], PROFILE[0]).min(plate);
    let outline = if inside(q) { -mouth } else { mouth };
    let side =
        (outline - 0.5 * WALL).max((p.z.abs() - HALF_BUCKET + 0.5 * WALL).abs() - 0.5 * WALL);
    shell.min(side)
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
        [-0.3, -0.5, -0.34],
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

    fn draw_machine(&self, canvas: &mut Canvas) {
        let (pin, pitch) = self.pose(self.time);
        let turn = Quat::from_rotation_z(pitch);
        let shell = palette::CORAL;
        let at = |q: [f64; 2], z: f64| pin + turn * Vec3::new(q[0], q[1], z);
        for pair in PROFILE.windows(2) {
            let (a, b) = (
                Vec3::new(pair[0][0], pair[0][1], 0.0),
                Vec3::new(pair[1][0], pair[1][1], 0.0),
            );
            let along = b - a;
            let pose = Transform::new(
                pin + turn * ((a + b) * 0.5 - Vec3::Z * (0.5 * HALF_BUCKET)),
                turn * Quat::from_rotation_z(along.y.atan2(along.x)),
            );
            canvas.cuboid(
                pose,
                Vec3::new(
                    0.5 * along.length() + 0.4 * WALL,
                    0.5 * WALL,
                    0.5 * HALF_BUCKET,
                ),
                shell,
            );
        }
        let centre = at([0.02, -0.2], -HALF_BUCKET + 0.5 * WALL);
        for z in [-HALF_BUCKET, -HALF_BUCKET + WALL] {
            for i in 0..PROFILE.len() {
                let (a, b) = (PROFILE[i], PROFILE[(i + 1) % PROFILE.len()]);
                canvas.quad(
                    [at(a, z), at(b, z), at([0.02, -0.2], z), at(a, z)],
                    centre,
                    shell,
                );
            }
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
                eye: SPEC.view.eye(self.time),
                colors: &[palette::SAND, UMBER],
                hidden: &[[0, 0], [0, 1], [1, 0], [2, 0]],
                solid: &[],
                mirror: false,
            },
        );
        canvas.text(format!("draught      {:6.0} N", self.draught.round() + 0.0));
        canvas.text(format!("sand lifted  {:6.1} kg", 2.0 * self.load()));
        if let Some((load, missing)) = self.carried {
            canvas.text(format!(
                "weighed      {:6.1} kg, missing from the bed {:.1} kg",
                2.0 * load,
                2.0 * missing
            ));
            canvas.text(format!(
                "bed settled  {:6.1} mm, taken off",
                1e3 * self.sunk
            ));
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
}
