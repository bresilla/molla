//! Camera that follows a moving subject, and the meter of the camera path of a recording.

use super::Spec;
use super::checks::Check;
use super::look::Canvas;
use crate::render::draw::Camera;
use molla_math::Vec3;

/// Usual lag of the camera behind a sudden move of its subject (s of video).
const LAG: f64 = 0.5;
/// Time the camera takes to pass from one subject to the next (s of video).
const PASS: f64 = 0.8;
/// Time a film camera takes to pass from one view to the next (s of video).
const TAKE: f64 = 2.5;

/// Smooth step from 0 to 1 with no speed or acceleration at either end.
pub fn passing(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
}

/// Exact step of a critically damped point toward a goal held over `dt`.
fn damped(at: Vec3, velocity: Vec3, goal: Vec3, rate: f64, dt: f64) -> (Vec3, Vec3) {
    let decay = (-rate * dt).exp();
    let off = at - goal;
    let push = (velocity + off * rate) * dt;
    (
        goal + (off + push) * decay,
        (velocity - push * rate) * decay,
    )
}

/// Point that follows a target without steps in its acceleration and without trailing behind a
/// steady one.
pub struct Follow {
    /// Time to pass from one subject to the next (s).
    pass: f64,
    /// Position and velocity, once the first target is known.
    at: Option<Vec3>,
    velocity: Vec3,
    /// Smoothed velocity of the target, and its rate of change.
    drift: Vec3,
    drift_change: Vec3,
    frames: u64,
    goal: Vec3,
    subject: u32,
    /// Goal held from the previous subject and the time since the change (s).
    held: Option<(Vec3, f64)>,
}

impl Default for Follow {
    fn default() -> Self {
        Self {
            pass: PASS,
            at: None,
            velocity: Vec3::ZERO,
            drift: Vec3::ZERO,
            drift_change: Vec3::ZERO,
            frames: 0,
            goal: Vec3::ZERO,
            subject: 0,
            held: None,
        }
    }
}

impl Follow {
    /// All that the next step depends on, for [`Self::set`].
    fn numbers(&self) -> Vec<f64> {
        let (from, since) = self.held.unwrap_or((Vec3::ZERO, f64::NAN));
        let at = self.at.unwrap_or(Vec3::splat(f64::NAN));
        let points = [
            at,
            self.velocity,
            self.drift,
            self.drift_change,
            self.goal,
            from,
        ];
        let mut numbers: Vec<f64> = points.iter().flat_map(|p| p.to_array()).collect();
        numbers.extend([self.frames as f64, f64::from(self.subject), since]);
        numbers
    }

    fn set(&mut self, numbers: &[f64]) {
        let point = |k: usize| Vec3::new(numbers[3 * k], numbers[3 * k + 1], numbers[3 * k + 2]);
        self.at = Some(point(0)).filter(|p| p.is_finite());
        (self.velocity, self.drift, self.drift_change) = (point(1), point(2), point(3));
        self.goal = point(4);
        self.frames = numbers[18] as u64;
        self.subject = numbers[19] as u32;
        self.held = Some((point(5), numbers[20])).filter(|h| h.1.is_finite());
    }

    /// Next position after `dt`. A new `subject` number passes the aim over to it smoothly.
    pub fn step(&mut self, subject: u32, target: Vec3, lag: f64, dt: f64) -> Vec3 {
        let Some(at) = self.at else {
            (self.at, self.goal, self.subject) = (Some(target), target, subject);
            return target;
        };
        if dt <= 0.0 {
            return at;
        }
        if subject != self.subject {
            self.subject = subject;
            self.held = Some((self.goal, 0.0));
        }
        let mut goal = target;
        if let Some((from, since)) = &mut self.held {
            *since += dt;
            goal = from.lerp(target, passing(*since / self.pass));
        }
        let moved = (goal - self.goal) / dt;
        self.goal = goal;
        self.frames += 1;
        if self.frames == 1 {
            (self.velocity, self.drift, self.at) = (moved, moved, Some(goal));
            return goal;
        }
        let rate = 2.0 / lag;
        (self.drift, self.drift_change) = damped(self.drift, self.drift_change, moved, rate, dt);
        let (next, velocity) = damped(at, self.velocity, goal + self.drift * lag, rate, dt);
        (self.at, self.velocity) = (Some(next), velocity);
        next
    }
}

/// Camera of a scene over its simulated frames: the camera of the scene, looking at what it
/// points to.
#[derive(Default)]
pub struct Operator {
    follow: Follow,
    time: f64,
}

impl Operator {
    /// Camera at `time`, `zoom_out` times farther away than the scene asks for. Call it once for
    /// every simulated frame.
    pub fn camera(&mut self, spec: &Spec, canvas: &Canvas, time: f64, zoom_out: f64) -> Camera {
        let mut camera = canvas.camera.unwrap_or_else(|| spec.view.at(time));
        camera.distance *= zoom_out;
        let dt = time - self.time;
        self.time = time;
        if let Some(focus) = canvas.focus {
            camera.target = if canvas.locked {
                focus
            } else {
                self.follow.step(canvas.subject, focus, LAG, dt)
            };
        }
        camera
    }
}

/// Camera of a film that goes through numbered views, each with its own aim, angles and distance.
pub struct Film {
    aim: Follow,
    /// Yaw, pitch and the logarithm of the distance.
    view: Follow,
}

impl Default for Film {
    fn default() -> Self {
        let slow = || Follow {
            pass: TAKE,
            ..Follow::default()
        };
        Self {
            aim: slow(),
            view: slow(),
        }
    }
}

impl Film {
    /// How many numbers describe where the camera is on its way.
    pub const NUMBERS: usize = 42;

    pub fn numbers(&self) -> Vec<f64> {
        [self.aim.numbers(), self.view.numbers()].concat()
    }

    /// Go on from the numbers of another film camera.
    pub fn set(&mut self, numbers: &[f64]) {
        let (aim, view) = numbers.split_at(Self::NUMBERS / 2);
        self.aim.set(aim);
        self.view.set(view);
    }

    /// Camera after `dt`, on its way to `wanted`, the camera of the view `number`.
    pub fn step(&mut self, number: u32, wanted: Camera, dt: f64) -> Camera {
        let view = Vec3::new(wanted.yaw, wanted.pitch, wanted.distance.ln());
        let target = self.aim.step(number, wanted.target, LAG, dt);
        let view = self.view.step(number, view, LAG, dt);
        Camera {
            target,
            yaw: view.x,
            pitch: view.y,
            distance: view.z.exp(),
        }
    }
}

/// Largest change of acceleration from one frame to the next that still looks calm (1/s^2, in
/// camera distances), and the fastest calm turn (deg/s).
const STEP_LIMIT: f64 = 0.4;
const TURN_LIMIT: f64 = 20.0;

/// Camera path of a recording. Lengths count in camera distances, so one limit fits a small and
/// a large scene. A lens enlarges every motion as much as the picture.
pub struct CameraPath {
    dt: f64,
    frames: usize,
    /// The last four eye and aim points, latest first.
    eye: [Vec3; 4],
    aim: [Vec3; 4],
    /// The last four logarithms of the lens, latest first.
    lens: [f64; 4],
    heading: Vec3,
    /// Largest value and the time it was seen (s).
    eye_step: (f64, f64),
    aim_step: (f64, f64),
    lens_step: (f64, f64),
    turn: (f64, f64),
}

impl CameraPath {
    pub fn new(dt: f64) -> Self {
        Self {
            dt,
            frames: 0,
            eye: [Vec3::ZERO; 4],
            aim: [Vec3::ZERO; 4],
            lens: [0.0; 4],
            heading: Vec3::ZERO,
            eye_step: (0.0, 0.0),
            aim_step: (0.0, 0.0),
            lens_step: (0.0, 0.0),
            turn: (0.0, 0.0),
        }
    }

    pub fn add(&mut self, camera: &Camera) {
        self.add_zoomed(camera, 1.0);
    }

    /// Add the `camera` of the next picture, which a lens shows `zoom` times larger.
    pub fn add_zoomed(&mut self, camera: &Camera, zoom: f64) {
        let heading = Vec3::new(
            camera.yaw.sin() * camera.pitch.cos(),
            camera.pitch.sin(),
            camera.yaw.cos() * camera.pitch.cos(),
        );
        self.eye.rotate_right(1);
        self.aim.rotate_right(1);
        self.lens.rotate_right(1);
        self.lens[0] = zoom.ln();
        self.eye[0] = camera.target + heading * camera.distance;
        self.aim[0] = camera.target;
        let time = self.frames as f64 * self.dt;
        self.frames += 1;
        let keep = |best: &mut (f64, f64), value: f64| {
            if value > best.0 {
                *best = (value, time);
            }
        };
        if self.frames > 1 {
            let turn = self
                .heading
                .cross(heading)
                .length()
                .atan2(self.heading.dot(heading));
            keep(&mut self.turn, zoom * turn.to_degrees() / self.dt);
        }
        self.heading = heading;
        if self.frames > 3 {
            let step = |p: &[Vec3; 4]| {
                let change = p[0] - p[1] * 3.0 + p[2] * 3.0 - p[3];
                zoom * change.length() / (self.dt * self.dt * camera.distance)
            };
            let (eye, aim) = (step(&self.eye), step(&self.aim));
            keep(&mut self.eye_step, eye);
            keep(&mut self.aim_step, aim);
            let [a, b, c, d] = self.lens;
            let lens = (a - 3.0 * b + 3.0 * c - d).abs() / (self.dt * self.dt);
            keep(&mut self.lens_step, lens);
        }
    }

    /// One line of figures, followed by a warning for each one above its limit.
    pub fn report(&self) -> String {
        let (eye, aim, turn) = (self.eye_step, self.aim_step, self.turn);
        let mut text = format!(
            "camera path: change of acceleration per frame, in camera distances/s^2: eye {:.3} at {:.2} s, aim {:.3} at {:.2} s; turn {:.1} deg/s at {:.2} s",
            eye.0, eye.1, aim.0, aim.1, turn.0, turn.1
        );
        let lens = self.lens_step;
        if lens.0 > 0.0 {
            text += &format!("; lens {:.3} at {:.2} s", lens.0, lens.1);
        }
        for (name, (value, at), limit) in [
            ("the camera jerks", eye, STEP_LIMIT),
            ("the aim jerks", aim, STEP_LIMIT),
            ("the lens jerks", lens, STEP_LIMIT),
            ("the camera turns fast", turn, TURN_LIMIT),
        ] {
            if value > limit {
                text += &format!("\n  WARNING {name} at {at:.2} s: {value:.2}, limit {limit}");
            }
        }
        text
    }
}

/// Path of a scene's camera as a recording moves it, for the checks of the scene. It takes the camera of
/// every picture, the one before the first step too; the scene looks at the same subject throughout.
pub struct Filmed {
    follow: Follow,
    path: CameraPath,
    dt: f64,
}

impl Filmed {
    pub fn new(dt: f64) -> Self {
        Self {
            follow: Follow::default(),
            path: CameraPath::new(dt),
            dt,
        }
    }

    pub fn add(&mut self, mut camera: Camera) {
        camera.target = self.follow.step(0, camera.target, LAG, self.dt);
        self.path.add(&camera);
    }

    /// Largest change of acceleration per frame of the eye and of the aim, against its limit.
    pub fn check(&self) -> Check {
        let most = self.path.eye_step.0.max(self.path.aim_step.0);
        let name = "camera: change of acceleration per frame";
        Check::at_most(name, most, STEP_LIMIT, "")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn film_camera_goes_on_from_its_numbers() {
        let view = |k: f64| Camera {
            target: Vec3::new(k, 1.0, 0.5 * k),
            yaw: 0.2 * k,
            pitch: 0.1,
            distance: 5.0 + k,
        };
        let wanted = |i: u32| (i / 20, view(f64::from(i / 20)));
        let mut whole = Film::default();
        for i in 0..50 {
            let (number, camera) = wanted(i);
            whole.step(number, camera, 0.04);
        }
        let numbers = whole.numbers();
        assert_eq!(numbers.len(), Film::NUMBERS);
        let mut second = Film::default();
        second.set(&numbers);
        for i in 50..90 {
            let (number, camera) = wanted(i);
            let [a, b] = [&mut whole, &mut second].map(|f| f.step(number, camera, 0.04));
            assert_eq!((a.target, a.yaw, a.distance), (b.target, b.yaw, b.distance));
        }
    }

    const DT: f64 = 1.0 / 30.0;

    /// Path of a camera 2.6 m away whose aim point is `aim(frame)`.
    fn path(frames: usize, mut aim: impl FnMut(usize) -> Vec3) -> CameraPath {
        let mut path = CameraPath::new(DT);
        for i in 0..frames {
            path.add(&Camera {
                target: aim(i),
                distance: 2.6,
                yaw: 0.3,
                pitch: 0.1,
            });
        }
        path
    }

    /// Subject 0 rests on a limb; subject 1 falls from it in slow motion and lands.
    fn falling_piece(i: usize) -> (u32, Vec3) {
        let t = i as f64 * DT - 1.0;
        if t < 0.0 {
            return (0, Vec3::new(0.25, 1.95, 0.0));
        }
        let height = 1.75 - 0.5 * 9.0 * (t / 4.0).powi(2);
        (1, Vec3::new(0.13, height.max(0.55), 0.0))
    }

    #[test]
    fn a_new_subject_and_a_landing_leave_no_step() {
        let raw = path(200, |i| falling_piece(i).1);
        assert!(raw.aim_step.0 > 50.0 && raw.report().contains("WARNING"));
        let mut follow = Follow::default();
        let calm = path(200, |i| {
            let (subject, target) = falling_piece(i);
            follow.step(subject, target, LAG, DT)
        });
        assert!(calm.aim_step.0 < 0.4, "{}", calm.report());
        assert!(!calm.report().contains("WARNING"));
    }

    /// Every number of a camera.
    fn numbers(c: &Camera) -> [f64; 6] {
        let t = c.target;
        [c.yaw, c.pitch, c.distance, t.x, t.y, t.z]
    }

    #[test]
    fn a_lens_enlarges_the_turn_and_may_itself_jerk() {
        let report = |zoom: &dyn Fn(f64) -> f64| {
            let mut path = CameraPath::new(DT);
            for i in 0..90 {
                let time = f64::from(i) * DT;
                let camera = Camera {
                    yaw: (4.0 * time).to_radians(),
                    ..Camera::default()
                };
                path.add_zoomed(&camera, zoom(time));
            }
            path.report()
        };
        let calm = report(&|_| 1.0);
        assert!(!calm.contains("WARNING") && !calm.contains("lens"));
        assert!(!report(&|t| 1.0 + passing(t / 2.8)).contains("WARNING"));
        assert!(report(&|_| 8.0).contains("WARNING the camera turns fast"));
        let jump = report(&|t| if t < 1.0 { 1.0 } else { 1.2 });
        assert!(jump.contains("WARNING the lens jerks"), "{jump}");
    }

    #[test]
    fn a_scene_view_and_a_film_path_stay_exactly_as_given() {
        let spec = &crate::joints::pendulum::SPEC;
        let mut operator = Operator::default();
        let mut film = Operator::default();
        for i in 0..90 {
            let t = i as f64 * DT;
            let seen = operator.camera(spec, &Canvas::default(), t, 1.0);
            assert_eq!(numbers(&seen), numbers(&spec.view.at(t)));
            let given = Camera {
                target: Vec3::X * (t * 7.0).sin().signum(),
                distance: 2.0 + t,
                yaw: t,
                pitch: 0.2,
            };
            let canvas = Canvas {
                camera: Some(given),
                ..Default::default()
            };
            let seen = film.camera(spec, &canvas, t, 1.0);
            assert_eq!(numbers(&seen), numbers(&given));
        }
    }

    /// A car that drives off, reaches 13 m/s and brakes hard stays well inside the picture of a
    /// camera 12 m away, whose half width is 0.71 of that distance.
    #[test]
    fn a_fast_car_stays_in_the_picture() {
        let mut follow = Follow::default();
        let (mut x, mut v, mut far) = (0.0, 0.0_f64, 0.0_f64);
        for i in 0..450 {
            let t = i as f64 * DT;
            let push = if t < 5.0 {
                4.0
            } else if t < 9.0 {
                0.0
            } else {
                -9.0
            };
            v = (v + push * DT).clamp(0.0, 13.0);
            x += v * DT;
            far = far.max((follow.step(0, Vec3::X * x, LAG, DT).x - x).abs());
        }
        assert!(far < 0.25 * 12.0, "{far:.2} m from the centre");
    }

    #[test]
    fn a_steady_target_is_not_trailed() {
        let mut follow = Follow::default();
        let at = |i: usize| Vec3::X * (8.0 * i as f64 * DT);
        let last = (0..90).fold(Vec3::ZERO, |_, i| follow.step(0, at(i), LAG, DT));
        assert!(last.distance(at(89)) < 8.0 * DT);
    }

    #[test]
    fn a_film_camera_passes_calmly_and_arrives() {
        let wide = Camera {
            target: Vec3::ZERO,
            distance: 10.2,
            yaw: 0.4,
            pitch: 0.22,
        };
        let close = Camera {
            target: Vec3::X,
            distance: 2.75,
            yaw: 0.18,
            pitch: 0.16,
        };
        let (mut film, mut path) = (Film::default(), CameraPath::new(DT));
        let mut camera = film.step(0, wide, DT);
        for i in 0..240 {
            let (number, wanted) = if i < 60 { (0, wide) } else { (1, close) };
            camera = film.step(number, wanted, DT);
            path.add(&camera);
        }
        assert!(path.eye_step.0 < STEP_LIMIT, "{}", path.report());
        assert!(path.turn.0 < TURN_LIMIT, "{}", path.report());
        assert!((camera.distance - close.distance).abs() < 0.01);
        assert!(camera.target.distance(close.target) < 0.01);
    }

    #[test]
    fn a_target_that_stops_is_reached() {
        let mut follow = Follow::default();
        let at = |i: usize| Vec3::X * (2.0 * (i as f64 * DT).min(1.0));
        let last = (0..240).fold(Vec3::ZERO, |_, i| follow.step(0, at(i), LAG, DT));
        assert!(last.distance(Vec3::X * 2.0) < 1e-3);
    }

    #[test]
    fn the_meter_ignores_scale_and_sees_the_turn() {
        let orbit = |size: f64| {
            let mut path = CameraPath::new(DT);
            for i in 0..60 {
                path.add(&Camera {
                    target: Vec3::X * (size * 0.1 * i as f64 * DT),
                    distance: size,
                    yaw: 0.2 * i as f64 * DT,
                    pitch: 0.0,
                });
            }
            path
        };
        let (small, large) = (orbit(0.5), orbit(50.0));
        assert!((small.eye_step.0 - large.eye_step.0).abs() < 1e-6);
        assert!((small.turn.0 - 0.2_f64.to_degrees()).abs() < 1e-6);
    }
}
