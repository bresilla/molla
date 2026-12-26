//! Bones, joints and proportions of the hand, and the kinematics its controller uses.

use crate::harness::prelude::*;
use crate::robots::kit;

pub const FINGERS: usize = 5;
pub const NAMES: [&str; FINGERS] = ["index", "middle", "ring", "little", "thumb"];
pub const THUMB: usize = 4;
/// Skin radius of a finger, and thickness of the rubber over the bone (m).
pub const FLESH: f64 = 0.0085;
pub const RUBBER: f64 = 0.002;
/// Half sizes of the palm and its centre in the palm frame: X to the fingers, Y out of the back.
pub const PALM_HALF: Vec3 = Vec3::new(0.046, 0.012, 0.041);
pub const PALM_AT: Vec3 = Vec3::new(0.049, 0.0, 0.0);

const DEG: f64 = std::f64::consts::PI / 180.0;

/// One hinge and the bone that moves with it.
#[derive(Clone, Copy)]
pub struct Hinge {
    /// Hinge point and rest orientation of the bone in the parent bone's frame.
    pub at: Vec3,
    pub rest: Quat,
    /// Hinge axis in the bone's frame.
    pub axis: Vec3,
    pub range: [f64; 2],
    /// Bone length along its X axis; zero for a hinge that shares its point with the next one.
    pub length: f64,
    pub mass: f64,
    /// Largest motor torque (N m).
    pub torque: f64,
}

/// A chain of hinges from the palm to a fingertip.
#[derive(Clone)]
pub struct Finger {
    pub hinges: Vec<Hinge>,
    /// Centre of the round fingertip in the last bone's frame.
    pub tip: Vec3,
}

/// Frames, axes and fingertip of a finger at some joint angles, in the palm frame.
pub struct Pose {
    pub bones: Vec<Transform>,
    pub axes: Vec<Vec3>,
    pub tip: Vec3,
}

fn hinge(at: [f64; 3], axis: Vec3, range: [f64; 2], length: f64, mass: f64, torque: f64) -> Hinge {
    Hinge {
        at: Vec3::from_array(at) * 1e-3,
        rest: Quat::IDENTITY,
        axis,
        range: range.map(|a| a * DEG),
        length: length * 1e-3,
        mass,
        torque,
    }
}

/// Spread and three curling hinges of a finger that starts at `at` (mm).
fn finger(at: [f64; 3], bones: [f64; 3]) -> Finger {
    let [a, b, c] = bones;
    Finger {
        hinges: vec![
            hinge(at, Vec3::Y, [-28.0, 28.0], 0.0, 0.006, 0.9),
            hinge([0.0; 3], Vec3::NEG_Z, [-20.0, 90.0], a, 0.024, 0.9),
            hinge([a, 0.0, 0.0], Vec3::NEG_Z, [0.0, 105.0], b, 0.014, 0.6),
            hinge([b, 0.0, 0.0], Vec3::NEG_Z, [0.0, 75.0], c, 0.009, 0.35),
        ],
        tip: Vec3::X * c * 1e-3,
    }
}

/// Four fingers with four hinges each, a palm hinge under the little finger, and a thumb
/// with five: 22 in all.
pub fn hand() -> [Finger; FINGERS] {
    let index = finger([94.0, 0.0, -32.0], [46.0, 28.0, 17.0]);
    let middle = finger([98.0, 0.0, -10.5], [50.0, 31.0, 18.0]);
    let ring = finger([94.0, 0.0, 11.0], [47.0, 29.0, 17.5]);
    let mut little = finger([46.0, 0.0, 8.0], [40.0, 24.0, 16.0]);
    let cup = Vec3::new(1.0, 0.0, -0.35).normalize();
    little.hinges.insert(
        0,
        hinge([40.0, 0.0, 24.0], cup, [-5.0, 30.0], 0.0, 0.030, 1.2),
    );
    // Thumb: rest direction, and the way its pad faces
    let along = Vec3::new(0.447, -0.975, -0.268).normalize();
    let pad = Vec3::new(0.117, 0.818, 0.464);
    let up = -(pad - along * pad.dot(along)).normalize();
    let rest = Quat::from_mat3(&Mat3::from_cols(along, up, along.cross(up))).normalize();
    let mut root = hinge(
        [35.58, -8.23, -31.0],
        rest.inverse() * Vec3::X,
        [-50.0, 50.0],
        0.0,
        0.012,
        1.5,
    );
    root.rest = rest;
    let thumb = Finger {
        hinges: vec![
            root,
            hinge([0.0; 3], Vec3::Y, [-40.0, 40.0], 46.0, 0.034, 1.5),
            hinge([46.0, 0.0, 0.0], Vec3::Y, [-20.0, 20.0], 0.0, 0.006, 1.2),
            hinge([0.0; 3], Vec3::NEG_Z, [-15.0, 65.0], 34.0, 0.020, 1.2),
            hinge(
                [34.0, 0.0, 0.0],
                Vec3::NEG_Z,
                [-10.0, 80.0],
                20.0,
                0.012,
                0.6,
            ),
        ],
        tip: Vec3::X * 0.020,
    };
    [index, middle, ring, little, thumb]
}

/// Pull of the inverse kinematics on the pad facing its goal and on the tip pointing down,
/// and on the joints towards the middle of their ranges, against one metre of tip error.
const FACE: f64 = 14.0;
const POINT: f64 = 3.0;
const MIDDLE: f64 = 1.0;
const REACH: f64 = 3000.0;
const STOP: f64 = 100.0;

/// What a fingertip should do: where its centre goes, which way its pad faces, which way it points.
#[derive(Clone, Copy)]
pub struct Aim {
    pub tip: Vec3,
    pub face: Vec3,
    pub point: Vec3,
}

impl Finger {
    pub fn count(&self) -> usize {
        self.hinges.len()
    }

    pub fn pose(&self, q: &[f64]) -> Pose {
        let mut at = Transform::IDENTITY;
        let (mut bones, mut axes) = (Vec::new(), Vec::new());
        for (h, &angle) in self.hinges.iter().zip(q) {
            let rest = at.compose(&Transform::new(h.at, h.rest));
            axes.push(rest.rotation * h.axis);
            at = Transform::new(
                rest.position,
                (rest.rotation * Quat::from_axis_angle(h.axis, angle)).normalize(),
            );
            bones.push(at);
        }
        Pose {
            tip: at.transform_point(self.tip),
            bones,
            axes,
        }
    }

    /// Joint angles after `steps` damped least-squares steps from `q` towards `aim`.
    pub fn follow(&self, mut q: Vec<f64>, aim: &Aim, steps: usize) -> Vec<f64> {
        let n = self.count();
        for _ in 0..steps {
            let pose = self.pose(&q);
            let last = pose.bones[n - 1].rotation;
            let (face, point) = (last * Vec3::NEG_Y, last * Vec3::X);
            let errors = [
                (aim.tip - pose.tip) * REACH,
                (aim.face - face) * FACE,
                (aim.point - point) * POINT,
            ];
            let columns: Vec<[Vec3; 3]> = (0..n)
                .map(|k| {
                    let axis = pose.axes[k];
                    [
                        axis.cross(pose.tip - pose.bones[k].position) * REACH,
                        axis.cross(face) * FACE,
                        axis.cross(point) * POINT,
                    ]
                })
                .collect();
            let mut a = vec![0.0; n * n];
            let mut b = vec![0.0; n];
            for r in 0..n {
                b[r] = (0..3).map(|i| columns[r][i].dot(errors[i])).sum();
                for c in 0..n {
                    a[r * n + c] = (0..3).map(|i| columns[r][i].dot(columns[c][i])).sum();
                }
                let [lo, hi] = self.hinges[r].range;
                let half = 0.5 * (hi - lo);
                let off = (q[r] - 0.5 * (lo + hi)) / half;
                b[r] -= MIDDLE * MIDDLE * off / half;
                a[r * n + r] += MIDDLE * MIDDLE / (half * half);
                let over = off.abs() - 0.88;
                if over > 0.0 {
                    b[r] -= STOP * STOP * over * off.signum() / half;
                    a[r * n + r] += STOP * STOP / (half * half);
                }
                a[r * n + r] *= 1.02;
            }
            for (k, d) in kit::solve(a, b).into_iter().enumerate() {
                let [lo, hi] = self.hinges[k].range;
                q[k] = (q[k] + d.clamp(-0.2, 0.2)).clamp(lo, hi);
            }
        }
        q
    }
}

/// Smallest gap between the skins of two different fingers (m), and which two they are;
/// negative when they overlap.
pub fn finger_gap(poses: &[Pose]) -> (f64, [usize; 2]) {
    let bones = |p: &Pose| -> Vec<[Vec3; 2]> {
        let mut ends: Vec<Vec3> = p.bones.iter().map(|b| b.position).collect();
        ends.push(p.tip);
        let first = ends.len().saturating_sub(4);
        ends[first..]
            .windows(2)
            .filter(|w| w[0].distance(w[1]) > 1e-6)
            .map(|w| [w[0], w[1]])
            .collect()
    };
    let mut gap = (f64::INFINITY, [0; 2]);
    for i in 0..poses.len() {
        for j in 0..i {
            for a in bones(&poses[i]) {
                for b in bones(&poses[j]) {
                    let d = segment_distance(a, b) - 2.0 * FLESH;
                    if d < gap.0 {
                        gap = (d, [j, i]);
                    }
                }
            }
        }
    }
    gap
}

/// Distance between two line segments.
fn segment_distance([a, b]: [Vec3; 2], [c, d]: [Vec3; 2]) -> f64 {
    let (u, v, w) = (b - a, d - c, a - c);
    let (uu, uv, vv, uw, vw) = (u.dot(u), u.dot(v), v.dot(v), u.dot(w), v.dot(w));
    let det = uu * vv - uv * uv;
    let mut s = if det > 1e-14 {
        ((uv * vw - vv * uw) / det).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let t = ((uv * s + vw) / vv).clamp(0.0, 1.0);
    s = ((uv * t - uw) / uu).clamp(0.0, 1.0);
    (a + u * s).distance(c + v * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hand_has_22_hinges_and_reaches_what_it_aims_at() {
        let hand = hand();
        assert_eq!(hand.iter().map(Finger::count).sum::<usize>(), 22);
        for f in &hand {
            let q: Vec<f64> = f
                .hinges
                .iter()
                .map(|h| h.range[0] + 0.6 * (h.range[1] - h.range[0]))
                .collect();
            let goal = f.pose(&q);
            let last = goal.bones[f.count() - 1].rotation;
            let aim = Aim {
                tip: goal.tip,
                face: last * Vec3::NEG_Y,
                point: last * Vec3::X,
            };
            let start = f
                .hinges
                .iter()
                .map(|h| 0.5 * (h.range[0] + h.range[1]))
                .collect();
            let found = f.pose(&f.follow(start, &aim, 60));
            assert!(found.tip.distance(goal.tip) < 5e-4);
        }
    }

    #[test]
    fn segment_distances_of_crossing_and_parallel_bones() {
        let a = [Vec3::ZERO, Vec3::X];
        let crossing = [Vec3::new(0.5, 0.3, -1.0), Vec3::new(0.5, 0.3, 1.0)];
        assert!((segment_distance(a, crossing) - 0.3).abs() < 1e-12);
        let beyond = [Vec3::new(2.0, 0.0, 0.0), Vec3::new(3.0, 0.0, 0.0)];
        assert!((segment_distance(a, beyond) - 1.0).abs() < 1e-12);
    }
}
