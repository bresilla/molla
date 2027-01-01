//! Ten thousand robot arms on the GPU, each with goals and a clock of its own.

mod fleet;
mod plan;

use crate::harness::look::{UNIT_SPHERE, z_up};
use crate::harness::prelude::*;
use crate::render::draw::{Camera, Triangle};
use fleet::{DT, Fault, Fleet, SPACING, TIP};
use molla_compute::Engine;
use plan::{DOFS, SHOULDER};
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "arm_fleet",
    about: "Each arm reaches for its own targets and turns green when it gets there.",
    look_for: "close by, every arm moves smoothly to its own small ball, stops on it, turns green for a moment and leaves for the next one; then the camera draws back until the whole field is in view, all of it moving, with rings of green running outwards; no arm jumps, sags or stands still.",
    view: View::Fixed(camera([0.036, 0.045, 9.864], 0.756, 0.2, 0.32)),
    seconds: 18.0,
    limits: Limits {
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: true,
    build,
};

/// Columns and rows of the field.
const FIELD: [usize; 2] = [125, 80];
/// Drawn size of a metre: keeps the far side of the floor in front of the haze.
const SCALE: f64 = 0.18;
/// Start and length of the camera's way back (s).
const PULL: [f64; 2] = [5.0, 9.5];
/// First and last camera, in metres of the field.
const NEAR: Camera = camera([0.2, 0.25, 54.8], 4.2, 0.20, 0.32);
const FAR: Camera = camera([7.0, 0.0, 26.0], 150.0, 0.35, 0.62);
/// Distances from the eye over which the joint housings take on the colour of the arm (m).
const BLEND: [f64; 2] = [35.0, 85.0];
/// Distances from the eye at which an arm loses detail (m), and the sides of its tubes.
const DETAIL: [(f64, usize); 4] = [(9.0, 20), (25.0, 10), (90.0, 6), (f64::INFINITY, 4)];
const PAINT: [Color32; 5] = [
    palette::AMBER,
    palette::VIOLET,
    palette::CORAL,
    palette::SKY,
    palette::ROSE,
];
const GREEN: Color32 = Color32::from_rgb(52, 196, 92);

fn build() -> Result<Box<dyn Scene>> {
    let engine = crate::harness::gpu::cached(Engine::new_gpu()?)?;
    Ok(Box::new(Arms(Fleet::new(
        Some(engine),
        FIELD,
        DT,
        Fault::None,
    )?)))
}

struct Arms(Fleet);

/// Camera at `time`, in metres of the field: close to the front row, then back with the distance
/// growing by equal shares.
fn path(time: f64) -> Camera {
    let u = ((time - PULL[0]) / PULL[1]).clamp(0.0, 1.0);
    let s = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u);
    let distance = NEAR.distance * (FAR.distance / NEAR.distance).powf(s);
    let share = (distance - NEAR.distance) / (FAR.distance - NEAR.distance);
    Camera {
        yaw: NEAR.yaw + (FAR.yaw - NEAR.yaw) * time / SPEC.seconds,
        pitch: NEAR.pitch + (FAR.pitch - NEAR.pitch) * s,
        distance,
        target: NEAR.target.lerp(FAR.target, share),
    }
}

/// Number with its thousands set apart.
fn grouped(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Round tube from `a` to `b` with `sides` sides, closed at `b` when `cap`.
fn tube(
    canvas: &mut Canvas,
    a: Vec3,
    b: Vec3,
    r: [f64; 2],
    sides: usize,
    cap: bool,
    color: Color32,
) {
    let axis = (b - a).normalize_or(Vec3::Y);
    let u = axis.any_orthonormal_vector();
    let v = axis.cross(u);
    let ring = |k: usize| {
        let (sin, cos) = (TAU * k as f64 / sides as f64).sin_cos();
        u * cos + v * sin
    };
    for k in 0..sides {
        let (p, q) = (ring(k), ring(k + 1));
        let [ap, aq, bp, bq] = [a + p * r[0], a + q * r[0], b + p * r[1], b + q * r[1]];
        canvas.smooth([ap, bp, bq], [p, p, q], color);
        canvas.smooth([ap, bq, aq], [p, q, q], color);
        if cap {
            canvas.smooth([b, bp, bq], [axis; 3], color);
        }
    }
}

/// One arm in drawn coordinates `away` from the eye (m), with `sides` sided tubes: joint housings
/// down to six sides, fingers and the goal only close by.
fn arm(canvas: &mut Canvas, fleet: &Fleet, a: usize, sides: usize, away: f64) {
    let links = fleet.links(a);
    let Some(last) = links.get(DOFS - 1) else {
        return;
    };
    let at = |p: Vec3| z_up(p) * SCALE;
    let place = fleet.places[a];
    let body = palette::mix(
        PAINT[(a * 7 + a / 125 * 3) % PAINT.len()],
        GREEN,
        fleet.green[a],
    );
    let metal = palette::mix(palette::IVORY, GREEN, 0.35 * fleet.green[a]);
    let mat = palette::mix(palette::IVORY, body, 0.25 + 0.3 * fleet.green[a]);
    let [shoulder, elbow, wrist] = [1, 3, 5].map(|j| links[j].position);
    let tip = last.transform_point(TIP);
    let mut rod = |a: Vec3, b: Vec3, r: [f64; 2], cap: bool, color: Color32| {
        tube(
            canvas,
            at(a),
            at(b),
            r.map(|r| r * SCALE),
            sides,
            cap,
            color,
        );
    };
    rod(place, place + Vec3::Z * 0.012, [0.52, 0.51], true, mat);
    rod(place, place + Vec3::Z * 0.05, [0.19, 0.17], true, body);
    rod(
        place + Vec3::Z * 0.05,
        shoulder,
        [0.085, 0.07],
        sides >= 10,
        metal,
    );
    rod(shoulder, elbow, [0.055, 0.050], false, body);
    rod(elbow, wrist, [0.048, 0.040], false, body);
    let blend = (away - BLEND[0]) / (BLEND[1] - BLEND[0]);
    let joint = palette::mix(palette::GRAPHITE, body, blend);
    let housings = [(1, 0.074), (3, 0.062), (5, 0.050)];
    for (link, r) in housings.into_iter().filter(|_| sides >= 6) {
        let pose = links[link];
        let axis = pose.rotation * Vec3::Y * (1.05 * r);
        rod(pose.position, pose.position + axis, [r, r], true, joint);
        rod(pose.position, pose.position - axis, [r, r], true, joint);
    }
    if sides < 10 {
        rod(wrist, tip, [0.036, 0.024], false, metal);
        return;
    }
    let knuckle = wrist + (tip - wrist) * 0.6;
    rod(wrist, knuckle, [0.032, 0.036], true, metal);
    for side in [-1.0, 1.0] {
        let finger = last.rotation * Vec3::X * (0.024 * side);
        rod(
            knuckle + finger,
            tip + finger,
            [0.008, 0.006],
            true,
            palette::GRAPHITE,
        );
    }
    let goal = at(place + fleet.plan.goal[a]);
    let color = palette::mix(
        palette::mix(body, palette::GRAPHITE, 0.25),
        GREEN,
        fleet.green[a],
    );
    for &normals in UNIT_SPHERE.iter() {
        canvas.smooth(normals.map(|n| goal + n * (0.020 * SCALE)), normals, color);
    }
}

/// Sides of the tubes of an arm at `place` and its distance from the eye of `camera`, in metres
/// of the field; `None` outside the picture.
fn detail(camera: &Camera, place: Vec3) -> Option<(usize, f64)> {
    let (yaw, pitch) = (camera.yaw.sin_cos(), camera.pitch.sin_cos());
    let forward = Vec3::new(yaw.0 * pitch.1, pitch.0, yaw.1 * pitch.1);
    let right = Vec3::Y.cross(forward).normalize();
    let up = forward.cross(right);
    let from = z_up(place) + Vec3::Y * SHOULDER - camera.target;
    let depth = camera.distance - from.dot(forward);
    let near =
        from.dot(right).abs() < 0.72 * depth + 2.5 && from.dot(up).abs() < 0.41 * depth + 2.5;
    let away = (from - forward * camera.distance).length();
    (near && depth > -2.0)
        .then(|| DETAIL.iter().find(|(limit, _)| away < *limit))
        .flatten()
        .map(|(_, sides)| (*sides, away))
}

impl Scene for Arms {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.0.advance(dt)
    }

    fn draw(&self, canvas: &mut Canvas) {
        let fleet = &self.0;
        let view = path(fleet.time);
        let list: Vec<usize> = (0..fleet.count()).collect();
        let parts: Vec<Vec<Triangle>> = std::thread::scope(|scope| {
            let jobs: Vec<_> = list
                .chunks(list.len().div_ceil(4))
                .map(|chunk| {
                    scope.spawn(move || {
                        let mut part = Canvas::default();
                        for &a in chunk {
                            if let Some((sides, away)) = detail(&view, fleet.places[a]) {
                                arm(&mut part, fleet, a, sides, away);
                            }
                        }
                        part.triangles
                    })
                })
                .collect();
            jobs.into_iter().filter_map(|job| job.join().ok()).collect()
        });
        canvas.triangles.extend(parts.into_iter().flatten());
        canvas.camera = Some(Camera {
            distance: view.distance * SCALE,
            target: view.target * SCALE,
            ..view
        });
        canvas.tile = Some(SPACING * SCALE);
        canvas.text(format!("{} robot arms", grouped(fleet.count())));
        canvas.text(format!("{} joints", grouped(fleet.count() * DOFS)));
        canvas.reserve([format!("targets reached: {}", grouped(fleet.count()))]);
        canvas.text(format!("targets reached: {}", grouped(fleet.touched)));
    }

    fn sample(&self) -> Result<Sample> {
        self.0.sample()
    }

    fn checks(&self) -> Vec<Check> {
        self.0.checks()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: [usize; 2] = [10, 8];

    /// Names of the checks that fail after `seconds` with `fault`.
    fn failing(
        engine: Option<Engine>,
        field: [usize; 2],
        dt: f64,
        fault: Fault,
        seconds: f64,
    ) -> Vec<String> {
        let mut fleet = Fleet::new(engine, field, dt, fault).unwrap();
        for _ in 0..(seconds * 30.0) as usize {
            fleet.advance(1.0 / 30.0).unwrap();
        }
        let checks = fleet.checks();
        for check in &checks {
            eprintln!("{fault:?}: {}", check.line());
        }
        checks
            .iter()
            .filter(|c| !c.pass())
            .map(|c| c.name.clone())
            .collect()
    }

    /// Each fault and the start of the name of a check that must see it.
    const FAULTS: [(Fault, &str); 7] = [
        (Fault::Displaced, "farthest tip"),
        (Fault::NoGravityCompensation, "tip against"),
        (Fault::Copied, "arms in a state"),
        (Fault::WeakMotor, "largest motor torque"),
        (Fault::AtStop, "smallest room"),
        (Fault::HeavyLink, "joint angle against"),
        (Fault::Nudged, "numbers that change"),
    ];

    fn faults_seen(engine: impl Fn() -> Option<Engine>, field: [usize; 2]) {
        for (fault, name) in FAULTS {
            let red = failing(engine(), field, DT, fault, 5.0);
            assert!(
                red.iter().any(|r| r.starts_with(name)),
                "{fault:?}: {red:?}"
            );
        }
    }

    #[test]
    fn a_small_field_on_the_cpu_passes_and_every_fault_is_seen() {
        let red = failing(None, SMALL, DT, Fault::None, 5.0);
        assert!(red.is_empty(), "{red:?}");
        faults_seen(|| None, SMALL);
    }

    #[test]
    #[ignore = "needs a GPU adapter; run it under the GPU lock"]
    fn every_fault_is_seen_in_the_full_field() {
        let engine = || Some(crate::harness::gpu::cached(Engine::new_gpu().unwrap()).unwrap());
        faults_seen(engine, FIELD);
    }

    /// Every check of the full field at `rate` steps a second.
    fn full_field_passes(rate: f64) {
        let engine = crate::harness::gpu::cached(Engine::new_gpu().unwrap()).unwrap();
        let red = failing(Some(engine), FIELD, 1.0 / rate, Fault::None, 5.0);
        assert!(red.is_empty(), "{red:?}");
    }

    #[test]
    #[ignore = "needs a GPU adapter; run it under the GPU lock"]
    fn the_full_field_passes_at_120_steps_a_second() {
        full_field_passes(120.0);
    }

    #[test]
    fn a_small_field_passes_at_120_steps_a_second() {
        let red = failing(None, SMALL, 1.0 / 120.0, Fault::None, 5.0);
        assert!(red.is_empty(), "{red:?}");
    }

    /// Lower edge of the title box, as a share of half the picture height above its middle.
    const TITLE: f64 = 1.0 - 2.0 * 164.0 / 1080.0;

    /// Turn of the view within 30 degrees a second, and changes of its acceleration within one
    /// camera distance per second squared from frame to frame.
    #[test]
    fn the_camera_moves_smoothly_and_ends_on_the_whole_field() {
        let eye = |c: &Camera| {
            let (yaw, pitch) = (c.yaw.sin_cos(), c.pitch.sin_cos());
            c.target + Vec3::new(yaw.0 * pitch.1, pitch.0, yaw.1 * pitch.1) * c.distance
        };
        let dt = 1.0 / 30.0;
        let frames: Vec<Camera> = (0..=540).map(|k| path(f64::from(k) * dt)).collect();
        let (mut turn, mut jerk): (f64, f64) = (0.0, 0.0);
        for w in frames.windows(4) {
            let aim = |c: &Camera| (c.target - eye(c)).normalize();
            turn = turn.max(aim(&w[0]).angle_between(aim(&w[1])).to_degrees() / dt);
            for point in [eye, |c: &Camera| c.target] {
                let p: Vec<Vec3> = w.iter().map(point).collect();
                let change = p[3] - p[2] * 3.0 + p[1] * 3.0 - p[0];
                jerk = jerk.max(change.length() / (dt * dt) / w[0].distance);
            }
        }
        eprintln!("turn {turn:.2} deg/s, change of acceleration {jerk:.4} distances/s2 a frame");
        assert!(turn < 30.0 && jerk < 1.0, "turn {turn}, jerk {jerk}");

        let last = path(SPEC.seconds);
        let half = [FIELD[0], FIELD[1]].map(|n| 0.5 * (n - 1) as f64 * SPACING + 0.7);
        let forward = (eye(&last) - last.target).normalize();
        let right = Vec3::Y.cross(forward).normalize();
        for (x, z) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
            let p = Vec3::new(x * half[0], 0.0, z * half[1]) - eye(&last);
            let depth = -p.dot(forward);
            let seen = [
                p.dot(right) / depth / 0.711,
                p.dot(forward.cross(right)) / depth / 0.4,
            ];
            assert!(seen.iter().all(|v| v.abs() < 1.0), "corner at {seen:?}");
            assert!(seen[1] < TITLE, "corner behind the title at {seen:?}");
        }
    }
}
