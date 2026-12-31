use crate::harness::prelude::*;
use molla_sim::TriMesh;
use molla_sim::runtime::ColliderDesc;
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "marble_run",
    about: "Marbles roll through a loop and two banked turns. Behind, three start too low for their loop.",
    look_for: "fast marbles stay on the loop and ride the banks; slow ones drop off it at the angle rolling theory with limited friction gives.",
    view: View::Orbit {
        start: camera([-0.42, 0.57, 0.75], 5.7, -0.12, 0.42),
        rate: 0.02,
    },
    seconds: 12.0,
    limits: Limits {
        budget: 600.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const GRAVITY: f64 = 9.81;
const RADIUS: f64 = 0.045;
const MASS: f64 = 0.95;
const FRICTION: f64 = 0.7;
/// Normal of a groove wall across the track, and the length of the wall.
const WALL: Vec3 = Vec3::new(0.6, 0.8, 0.0);
const REACH: f64 = 0.105;
/// Kinetic energy of the rolling marble over m v^2 / 2: it turns about the line through its two
/// contacts, `RADIUS * WALL.y` from the centre.
const ROLL: f64 = 1.0 + 0.4 / (0.8 * 0.8);
const LOOP: f64 = 0.36;
/// Sideways shift of the track over one loop, so that it passes beside itself.
const SHIFT: f64 = 0.2;
/// Lowest release above the loop bottom that keeps a rolling marble on the loop.
const LIMIT: f64 = (2.0 + 0.5 * ROLL) * LOOP;
const RELEASE: f64 = 1.3 * LIMIT;
const BASE: f64 = 0.6;
const SLOPE: f64 = 35.0 * PI / 180.0;
const SAG: f64 = 0.8;
const TURN: f64 = 0.6;
const EASE: f64 = 0.35;
const FALL: f64 = 0.052;
const SPACING: f64 = 0.02 / FINE as f64;
/// Frames per 2 cm of track.
const FINE: usize = 48;
/// Turning between two rings of the mesh (rad).
const BEND: f64 = 1.1e-3;
const INTERVAL: f64 = 1.1;
const MARBLES: usize = 7;
const LOW: [f64; 3] = [2.45 * LOOP, 2.15 * LOOP, 1.85 * LOOP];
const LOW_INTERVAL: f64 = 3.6;
const FRONT: Vec3 = Vec3::new(-0.45, BASE, -0.35);
const REAR: Vec3 = Vec3::new(0.75, BASE, -1.0);
const SUBSTEPS: usize = 96;
/// Part of a flight after the last touch that is fitted by a parabola (s).
const FLIGHT: std::ops::RangeInclusive<f64> = 0.002..=0.04;

/// Marble centre on the track, direction of travel and the direction the groove opens to.
#[derive(Clone, Copy)]
struct Frame {
    p: Vec3,
    up: Vec3,
}

/// Straight slope, sag curve and vertical loop, with the loop bottom at `bottom`; returns the
/// frames and the index where the loop starts.
fn ramp_and_loop(bottom: Vec3, length: f64, shift: f64) -> (Vec<Frame>, usize) {
    let mut back = Vec::new();
    let sag = SAG * SLOPE;
    let count = ((length + sag) / SPACING) as usize;
    let mut p = Vec3::ZERO;
    for i in 0..=count {
        let s = i as f64 * SPACING;
        let pitch = (s / SAG).min(SLOPE);
        back.push(Frame {
            p: bottom + p,
            up: Vec3::new(pitch.sin(), pitch.cos(), 0.0),
        });
        let middle = ((s + 0.5 * SPACING) / SAG).min(SLOPE);
        p += Vec3::new(-middle.cos(), middle.sin(), 0.0) * SPACING;
    }
    back.reverse();
    let start = back.len() - 1;
    let n = (TAU * LOOP / SPACING) as usize;
    for i in 1..=n {
        let a = TAU * i as f64 / n as f64;
        let side = shift * (a - a.sin()) / TAU;
        back.push(Frame {
            p: bottom + Vec3::new(LOOP * a.sin(), LOOP * (1.0 - a.cos()), side),
            up: Vec3::new(-a.sin(), a.cos(), 0.0),
        });
    }
    (back, start)
}

/// Signed curvature of the run-out at arc length `s`, eased in and out of each turn.
fn curvature(s: f64) -> f64 {
    let turn = PI * TURN + EASE;
    let ramp = |s: f64| (s / EASE).min((turn - s) / EASE).clamp(0.0, 1.0) / TURN;
    ramp(s - 0.55) - ramp(s - 0.55 - turn - 1.7)
}

/// Descending run-out from `start`: two opposite banked half turns joined by straights.
fn run_out(start: Vec3) -> Vec<Frame> {
    let length = 0.55 + 2.0 * (PI * TURN + EASE) + 1.7 + 0.75;
    let mut frames = Vec::new();
    let (mut p, mut heading) = (start, 0.0f64);
    let top = BASE + RELEASE;
    for i in 1..=(length / SPACING) as usize {
        let s = i as f64 * SPACING;
        heading += curvature(s - 0.5 * SPACING) * SPACING;
        let easing = (s / 0.4).min(1.0);
        p += Vec3::new(heading.cos(), -FALL * easing, heading.sin()) * SPACING;
        let speed2 = 2.0 / ROLL * GRAVITY * (top - p.y);
        let inward = Vec3::new(-heading.sin(), 0.0, heading.cos()) * curvature(s) * speed2;
        frames.push(Frame {
            p,
            up: (Vec3::Y * GRAVITY + inward).normalize(),
        });
    }
    frames
}

/// Direction of travel at frame `i`.
fn travel(frames: &[Frame], i: usize) -> Vec3 {
    let (a, b) = (i.saturating_sub(1), (i + 1).min(frames.len() - 1));
    (frames[b].p - frames[a].p).normalize()
}

/// Lowest point of the groove at a frame.
fn apex(frame: Frame) -> Vec3 {
    frame.p - frame.up * (RADIUS / WALL.y)
}

/// Unit normals of the two groove walls at frame `i`, both leaning towards the marble.
fn walls(frames: &[Frame], i: usize) -> [Vec3; 2] {
    let t = travel(frames, i);
    let up = (frames[i].up - t * frames[i].up.dot(t)).normalize();
    let side = t.cross(up);
    [-1.0, 1.0].map(|s| side * (s * WALL.x) + up * WALL.y)
}

/// Frames that carry a ring of the mesh: one per `BEND` of turning, and at least one per 2 cm.
fn rings(frames: &[Frame]) -> Vec<usize> {
    let mut kept = vec![0];
    let mut last = (travel(frames, 0), frames[0].up);
    for (i, frame) in frames.iter().enumerate().skip(1) {
        let now = (travel(frames, i), frame.up);
        let bend = (now.0 - last.0).length().max((now.1 - last.1).length());
        let far = i - kept[kept.len() - 1] >= FINE;
        if bend >= BEND || far || i + 1 == frames.len() {
            kept.push(i);
            last = now;
        }
    }
    kept
}

/// Outer edge, lowest line and inner edge of the groove at frame `i`.
fn ring(frames: &[Frame], i: usize) -> [Vec3; 3] {
    let t = travel(frames, i);
    let [a, b] = walls(frames, i);
    let low = apex(frames[i]);
    [low - t.cross(b) * REACH, low, low + t.cross(a) * REACH]
}

fn groove(frames: &[Frame]) -> TriMesh {
    let mut mesh = TriMesh::new();
    let rings = rings(frames);
    for &i in &rings {
        mesh.vertices.extend(ring(frames, i));
    }
    for i in 0..rings.len() as u32 - 1 {
        for k in 0..2 {
            let (a, b) = (3 * i + k, 3 * (i + 1) + k);
            mesh.indices.push([a, a + 1, b]);
            mesh.indices.push([a + 1, b + 1, b]);
        }
    }
    mesh
}

struct Track {
    frames: Vec<Frame>,
    mesh: TriMesh,
    loop_start: usize,
}

struct Marble {
    body: BodyHandle,
    track: usize,
    release: f64,
    /// Nearest frame so far, and whether the marble left the track.
    at: usize,
    left: bool,
    top_speed: Option<f64>,
    /// Time and place about the loop centre since the last contact with the track.
    flight: Vec<(f64, f64, f64)>,
    fall_angle: Option<f64>,
    trayed: bool,
}

struct MarbleRun {
    world: RigidWorld,
    tracks: [Track; 2],
    marbles: Vec<Marble>,
    tray: (Vec3, Vec3),
    time: f64,
    released: [usize; 2],
    deepest: f64,
}

/// Collider on `body` with a stiff, well damped contact.
fn solid(world: &mut RigidWorld, body: BodyHandle, geometry: ColliderGeometry) -> Result<()> {
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(body);
    desc.friction = FRICTION;
    desc.contact_material.stiffness = 1.0e6;
    desc.contact_material.damping = 3.0e4;
    world.scene.insert_collider(desc)?;
    Ok(())
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, FRICTION)?;
    let rise = |h: f64| (h - SAG * (1.0 - SLOPE.cos())) / SLOPE.sin();
    let (mut frames, start) = ramp_and_loop(FRONT, rise(RELEASE) + 0.12, SHIFT);
    let last = frames[frames.len() - 1].p;
    frames.extend(run_out(last));
    let end = frames[frames.len() - 1].p;
    let front = Track {
        mesh: groove(&frames),
        loop_start: start,
        frames,
    };
    let (mut frames, start) = ramp_and_loop(REAR, rise(LOW[0]) + 0.12, SHIFT);
    let last = frames[frames.len() - 1].p;
    frames.extend((1..20 * FINE).map(|i| Frame {
        p: last + Vec3::X * (i as f64 * SPACING),
        up: Vec3::Y,
    }));
    let rear = Track {
        mesh: groove(&frames),
        loop_start: start,
        frames,
    };
    for track in [&front, &rear] {
        let body = rigid::fixed(&mut world, Transform::IDENTITY)?;
        let mesh = ColliderGeometry::TriMesh(track.mesh.clone());
        solid(&mut world, body, mesh)?;
    }
    let half = Vec3::new(0.3, 0.012, 0.24);
    let tray = (Vec3::new(end.x + 0.02 + half.x, half.y, end.z), half);
    for (pose, half) in tray_walls(tray) {
        let wall = rigid::fixed(&mut world, pose)?;
        let shape = ColliderGeometry::Cuboid { half_extents: half };
        solid(&mut world, wall, shape)?;
    }
    Ok(Box::new(MarbleRun {
        world,
        tracks: [front, rear],
        marbles: Vec::new(),
        tray,
        time: 0.0,
        released: [0; 2],
        deepest: f64::NEG_INFINITY,
    }))
}

/// Floor, two sides, far wall and front lip of the tray.
fn tray_walls((centre, half): (Vec3, Vec3)) -> [(Transform, Vec3); 5] {
    let wall = |offset: Vec3, half: Vec3| (Transform::from_translation(centre + offset), half);
    let height = 0.11;
    [
        wall(Vec3::ZERO, half),
        wall(
            Vec3::new(0.0, height, half.z),
            Vec3::new(half.x, height, 0.012),
        ),
        wall(
            Vec3::new(0.0, height, -half.z),
            Vec3::new(half.x, height, 0.012),
        ),
        wall(
            Vec3::new(half.x, height, 0.0),
            Vec3::new(0.012, height, half.z),
        ),
        wall(
            Vec3::new(-half.x, 0.02, 0.0),
            Vec3::new(0.012, 0.02, half.z),
        ),
    ]
}

/// Sideways over forward travel of a loop at `angle` that moves `shift` sideways per turn.
fn slant(angle: f64, shift: f64) -> f64 {
    shift / TAU * (1.0 - angle.cos()) / LOOP
}

/// Loop angle from the bottom at which a marble rolling from rest at `height` above the loop
/// bottom loses contact. It rolls while the friction `mu` of the two walls can turn it and slips
/// once the load gets too small. The loop moves `shift` sideways per turn: that share of the speed
/// does not press the marble onto the track.
fn leaving_angle(height: f64, mu: f64, shift: f64) -> f64 {
    let (dt, inertia) = (1.0e-5, ROLL - 1.0);
    let (mut angle, mut speed) = (0.0f64, (2.0 / ROLL * GRAVITY * height).sqrt());
    let mut rim = speed;
    while angle < PI && speed > 0.0 {
        let round = 1.0 / (1.0 + slant(angle, shift).powi(2));
        let load = speed * speed * round / LOOP + GRAVITY * angle.cos();
        if load <= 0.0 {
            break;
        }
        let pull = GRAVITY * angle.sin() * round.sqrt();
        let grip = mu * load / WALL.y;
        if rim - speed < 1.0e-6 && pull * inertia / ROLL <= grip {
            speed -= pull / ROLL * dt;
            rim = speed;
        } else {
            speed += (grip - pull) * dt;
            rim = (rim - grip / inertia * dt).max(speed);
        }
        angle += speed * round.sqrt() / LOOP * dt;
    }
    angle
}

/// Loop angle at which a marble left its loop, from its free flight `(time, x, y)` with `x` and `y`
/// from the loop centre. The flight is fitted by a parabola under gravity; the marble left where the
/// push of the track, `v^2 / R + g cos a` on that parabola, passes through zero. The last touch would
/// not do: the push ends so gently that the gap is 1 um after 4 ms, while the marble moves 1 deg.
fn parting_angle(flight: &[(f64, f64, f64)]) -> Option<f64> {
    let start = flight.first()?.0;
    let used: Vec<_> = flight
        .iter()
        .map(|&(t, x, y)| (t - start, x, y))
        .filter(|(t, ..)| FLIGHT.contains(t))
        .collect();
    if used.len() < 10 {
        return None;
    }
    let count = used.len() as f64;
    let line = |value: &dyn Fn(&(f64, f64, f64)) -> f64| {
        let time = used.iter().map(|p| p.0).sum::<f64>() / count;
        let mean = used.iter().map(value).sum::<f64>() / count;
        let spread: f64 = used.iter().map(|p| (p.0 - time).powi(2)).sum();
        let rate = used
            .iter()
            .map(|p| (p.0 - time) * (value(p) - mean))
            .sum::<f64>()
            / spread;
        (mean - rate * time, rate)
    };
    let (x, u) = line(&|p| p.1);
    let (y, v) = line(&|p| p.2 + 0.5 * GRAVITY * p.0 * p.0);
    let at = |t: f64| (x + u * t, y + v * t - 0.5 * GRAVITY * t * t);
    let push = |t: f64| {
        let (x, y) = at(t);
        (u * u + (v - GRAVITY * t).powi(2)) / LOOP - GRAVITY * y / x.hypot(y)
    };
    let (mut low, mut high) = (-FLIGHT.end(), *FLIGHT.end());
    if push(low) <= 0.0 || push(high) >= 0.0 {
        return None;
    }
    for _ in 0..50 {
        let middle = 0.5 * (low + high);
        if push(middle) > 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    let (x, y) = at(low);
    Some(x.atan2(-y).rem_euclid(TAU))
}

/// Speed at the top of the loop of a marble rolling from rest at `RELEASE`.
fn top_speed() -> f64 {
    (2.0 / ROLL * GRAVITY * (RELEASE - 2.0 * LOOP)).sqrt()
}

impl MarbleRun {
    /// Set a marble on `track` at `height` above the loop bottom.
    fn release(&mut self, track: usize, height: f64) -> Result<()> {
        let frames = &self.tracks[track].frames;
        let level = BASE + height;
        let at = frames
            .iter()
            .position(|f| f.p.y <= level)
            .ok_or("release above the track")?;
        let (a, b) = (frames[at.max(1) - 1].p, frames[at].p);
        let part = ((a.y - level) / (a.y - b.y)).clamp(0.0, 1.0);
        let body = rigid::body(
            &mut self.world,
            Transform::from_translation(a.lerp(b, part)),
            MASS,
            rigid::ball_inertia(MASS, RADIUS),
        )?;
        let ball = ColliderGeometry::Ball { radius: RADIUS };
        solid(&mut self.world, body, ball)?;
        self.marbles.push(Marble {
            body,
            track,
            release: height,
            at,
            left: false,
            top_speed: None,
            flight: Vec::new(),
            fall_angle: None,
            trayed: false,
        });
        self.released[track] += 1;
        Ok(())
    }

    fn position(&self, m: &Marble) -> Vec3 {
        self.world
            .scene
            .body_pose(m.body)
            .map_or(Vec3::NAN, |p| p.position)
    }

    /// Update the nearest frame of every marble, its sink into the groove and its loop record.
    fn follow(&mut self) -> Result<()> {
        let touching: Vec<BodyHandle> = self
            .world
            .contact_pairs()
            .iter()
            .filter(|pair| pair.points.iter().any(|c| c.normal_force > 0.0))
            .flat_map(|pair| pair.bodies.into_iter().flatten())
            .collect();
        for k in 0..self.marbles.len() {
            let p = self.position(&self.marbles[k]);
            let speed = self
                .world
                .scene
                .body_velocity(self.marbles[k].body)?
                .linear
                .length();
            let m = &mut self.marbles[k];
            let track = &self.tracks[m.track];
            if m.left {
                let (centre, half) = self.tray;
                let local = (p - centre).abs();
                m.trayed = local.x < half.x && local.z < half.z && p.y < 0.24;
                continue;
            }
            let window = m.at.saturating_sub(4)..(m.at + 24).min(track.frames.len());
            m.at = window
                .min_by(|&i, &j| {
                    let d = |i: usize| (track.frames[i].p - p).length_squared();
                    d(i).total_cmp(&d(j))
                })
                .unwrap_or(m.at);
            let frame = track.frames[m.at];
            let off = p - apex(frame);
            let [a, b] = walls(&track.frames, m.at).map(|n| off.dot(n) - RADIUS);
            let gap = a.min(b);
            if m.at + 1 == track.frames.len() {
                m.left = true;
                continue;
            }
            let centre = track.frames[track.loop_start].p + Vec3::Y * LOOP;
            let round = m.at > track.loop_start
                && m.at < track.loop_start + (TAU * LOOP / SPACING) as usize;
            let angle = (p.x - centre.x).atan2(centre.y - p.y);
            if touching.contains(&m.body) {
                m.flight.clear();
            }
            if round {
                let place = p - centre;
                m.flight.push((self.time, place.x, place.y));
            }
            if gap > 0.002 {
                m.left = true;
                if round {
                    m.fall_angle = parting_angle(&m.flight);
                }
                continue;
            }
            self.deepest = self.deepest.max(-gap);
            if round && m.top_speed.is_none() && angle < 0.0 {
                m.top_speed = Some(speed);
            }
        }
        Ok(())
    }
}

impl Scene for MarbleRun {
    fn step(&mut self, dt: f64) -> Result<()> {
        if self.released[0] < MARBLES && self.time >= self.released[0] as f64 * INTERVAL {
            self.release(0, RELEASE)?;
        }
        let low = self.released[1];
        if low < LOW.len() && self.time >= 0.5 + low as f64 * LOW_INTERVAL {
            self.release(1, LOW[low])?;
        }
        for _ in 0..SUBSTEPS {
            self.world.step(dt / SUBSTEPS as f64)?;
            self.time += dt / SUBSTEPS as f64;
            self.follow()?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let colours = [palette::TEAL, palette::VIOLET];
        for (track, colour) in self.tracks.iter().zip(colours) {
            let triangles: Vec<[usize; 3]> = track
                .mesh
                .indices
                .iter()
                .map(|t| t.map(|i| i as usize))
                .collect();
            canvas.surface(&track.mesh.vertices, &triangles, colour);
            for edge in [0, 2] {
                let rail: Vec<Vec3> = (0..track.frames.len())
                    .step_by(3 * FINE)
                    .map(|i| ring(&track.frames, i)[edge])
                    .collect();
                canvas.polyline(&rail, 0.006, palette::IVORY);
            }
            let round = track.loop_start..track.loop_start + (TAU * LOOP / SPACING) as usize;
            for i in (10 * FINE..track.frames.len()).step_by(34 * FINE) {
                if round.contains(&i) {
                    continue;
                }
                let f = track.frames[i];
                let under = apex(f) - f.up * 0.006;
                canvas.cylinder(under, under.with_y(0.0), 0.012, palette::GRAPHITE);
                canvas.cylinder(
                    under.with_y(0.0),
                    under.with_y(0.012),
                    0.05,
                    palette::GRAPHITE,
                );
            }
            let gate = track.frames[3 * FINE];
            canvas.cuboid(
                Transform::new(
                    gate.p + gate.up * 0.05,
                    Quat::from_rotation_arc(Vec3::Y, gate.up),
                ),
                Vec3::new(0.09, 0.09, 0.1),
                palette::ROSE,
            );
        }
        for (pose, half) in tray_walls(self.tray) {
            canvas.cuboid(pose, half, palette::AMBER);
        }
        for (k, m) in self.marbles.iter().enumerate() {
            let pose = self
                .world
                .scene
                .body_pose(m.body)
                .unwrap_or(Transform::IDENTITY);
            let colour = if m.track == 1 {
                palette::CORAL
            } else {
                [palette::AMBER, palette::LIME, palette::SKY, palette::ROSE][k % 4]
            };
            canvas.ball(pose.position, RADIUS, colour);
            for side in [-1.0, 1.0] {
                let spot = pose.transform_point(Vec3::X * side * RADIUS * 0.72);
                canvas.ball(spot, RADIUS * 0.4, palette::IVORY);
            }
        }
        canvas.text(format!(
            "released at {RELEASE:5.3} m   loop needs {LIMIT:5.3} m"
        ));
        let speed = self.marbles.iter().rev().find_map(|m| m.top_speed);
        canvas.text(format!(
            "at the top  {} m/s   closed form {:5.3}",
            reading(speed, 5, 3),
            top_speed(),
        ));
        let drop = |release: f64, angle: f64, theory: f64| {
            format!("from {release:5.3} m drops off at {angle:5.1} deg   theory {theory:5.1}")
        };
        canvas.reserve([drop(0.0, 0.0, 0.0)]);
        let fallen = self.marbles.iter().rev().find(|m| m.fall_angle.is_some());
        canvas.text(match fallen {
            Some(m) => drop(
                m.release,
                m.fall_angle.unwrap_or(f64::NAN).to_degrees(),
                leaving_angle(m.release, FRICTION, SHIFT).to_degrees(),
            ),
            None => "none has dropped off yet".to_string(),
        });
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: Some(if self.marbles.is_empty() {
                0.0
            } else {
                rigid::clearance(&self.world)?
            }),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let front = || self.marbles.iter().filter(|m| m.track == 0);
        let tops: Vec<f64> = front().filter_map(|m| m.top_speed).collect();
        let slowest = tops.iter().copied().fold(f64::INFINITY, f64::min);
        let speed_error = tops
            .iter()
            .map(|v| 100.0 * (v / top_speed() - 1.0).abs())
            .fold(0.0, f64::max);
        let falls: Vec<f64> = self
            .marbles
            .iter()
            .filter_map(|m| Some((m.fall_angle? - leaving_angle(m.release, FRICTION, SHIFT)).abs()))
            .collect();
        vec![
            Check::at_least(
                "marbles delivered to the tray",
                front().filter(|m| m.trayed).count() as f64,
                MARBLES as f64,
                "",
            ),
            Check::at_least(
                "slowest loop top over sqrt(g R)",
                slowest / (GRAVITY * LOOP).sqrt(),
                1.0,
                "",
            ),
            Check::at_most("loop top speed off rolling energy", speed_error, 3.0, "%"),
            Check::at_least("low marbles that fall off", falls.len() as f64, 3.0, ""),
            Check::at_most(
                "leaving angle off rolling theory",
                falls.iter().copied().fold(0.0, f64::max).to_degrees(),
                3.0,
                "deg",
            ),
            Check::at_most("deepest sink into the track", self.deepest * 1e3, 1.5, "mm"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Leaving angle from the solved slip equation of the book page, by bisection.
    fn solved(height: f64) -> f64 {
        let root = |f: &dyn Fn(f64) -> f64, mut low: f64, mut high: f64| {
            for _ in 0..60 {
                let middle = 0.5 * (low + high);
                if f(middle) > 0.0 {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            low
        };
        let c = 2.0 * FRICTION / WALL.y;
        let rolling = |a: f64| 2.0 / ROLL * (height / LOOP - 1.0 + a.cos());
        let spare = |a: f64| 0.5 * c * (rolling(a) + a.cos()) - (1.0 - 1.0 / ROLL) * a.sin();
        let slip = root(&spare, 0.5 * PI, PI);
        let forced = |a: f64| ((2.0 - c * c) * a.cos() + 3.0 * c * a.sin()) / (1.0 + c * c);
        let free = rolling(slip) - forced(slip);
        let load = |a: f64| forced(a) + free * (c * (a - slip)).exp() + a.cos();
        root(&load, slip, PI)
    }

    #[test]
    fn slipping_marble_leaves_where_the_solved_equation_says() {
        for height in LOW {
            assert!((leaving_angle(height, FRICTION, 0.0) - solved(height)).abs() < 1e-3);
        }
    }

    #[test]
    fn full_grip_leaves_where_the_energy_balance_says() {
        for height in [LOOP, 2.0 * LOOP, 0.95 * LIMIT] {
            let balance = (-(height / LOOP - 1.0) / (1.0 + 0.5 * ROLL)).acos();
            assert!((leaving_angle(height, 1.0e9, 0.0) - balance).abs() < 1e-3);
            assert!(leaving_angle(height, FRICTION, 0.0) < balance);
        }
    }

    /// With full grip the marble leaves where `v^2 / (1 + slant^2) / R + g cos a` is zero, with `v`
    /// from the energy alone.
    #[test]
    fn sideways_shift_leaves_where_the_energy_balance_says() {
        for height in LOW {
            let load = |a: f64| {
                let speed2 = 2.0 / ROLL * (height / LOOP - 1.0 + a.cos());
                speed2 / (1.0 + slant(a, SHIFT).powi(2)) + a.cos()
            };
            let (mut low, mut high) = (0.5 * PI, PI);
            for _ in 0..60 {
                let middle = 0.5 * (low + high);
                if load(middle) > 0.0 {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            let shifted = leaving_angle(height, 1.0e9, SHIFT);
            assert!((shifted - low).abs() < 1e-3);
            assert!(leaving_angle(height, 1.0e9, 0.0) - shifted > 3e-3);
        }
    }

    #[test]
    fn parting_angle_is_read_from_the_flight() {
        for degrees in [110.0f64, 125.0, 140.0] {
            let angle = degrees.to_radians();
            let speed = (-GRAVITY * LOOP * angle.cos()).sqrt();
            let flight: Vec<_> = (0..200)
                .map(|i| {
                    let t = i as f64 * 3.5e-4;
                    let x = LOOP * angle.sin() + speed * angle.cos() * t;
                    let y = -LOOP * angle.cos() + speed * angle.sin() * t;
                    (t + 7.0, x, y - 0.5 * GRAVITY * t * t)
                })
                .collect();
            for late in [0, 5, 20] {
                let read = parting_angle(&flight[late..]).unwrap().to_degrees();
                assert!((read - degrees).abs() < 1e-6, "{degrees} read {read}");
            }
            assert_eq!(parting_angle(&flight[..12]), None);
        }
    }

    #[test]
    fn groove_normals_face_the_marble() {
        let (frames, _) = ramp_and_loop(FRONT, 1.0, 0.2);
        let mesh = groove(&frames);
        let kept = rings(&frames);
        for (i, t) in mesh.indices.iter().enumerate() {
            let p = t.map(|k| mesh.vertices[k as usize]);
            let n = (p[1] - p[0]).cross(p[2] - p[0]);
            let centre = frames[kept[i / 4]].p;
            assert!(n.dot(centre - p[0]) > 0.0, "{i}");
        }
    }
}
