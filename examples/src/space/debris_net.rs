use super::craft;
use crate::harness::prelude::*;
use crate::robots::kit;
use molla_solvers::cord_net::{CordContact, CordMaterial, CordNet, CordObstacle};
use std::f64::consts::FRAC_PI_2;

pub const SPEC: Spec = Spec {
    name: "debris_net",
    about: "A net with weights at its corners catches a tumbling old rocket stage and closes round it.",
    look_for: "the four weights spread the net, it folds round the stage, the red rim line is reeled in and the net turns along with its catch.",
    view: View::Orbit {
        start: camera([2.4, 4.2, 0.0], 11.2, 0.55, 0.16),
        rate: 0.0,
    },
    seconds: 26.0,
    limits: Limits {
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

const STEP: f64 = 1.0 / 1920.0;
const SUBSTEPS: usize = 12;
/// Net: meshes along a side, cords along the side of a mesh and side length.
const MESHES: usize = 12;
const SPLIT: usize = 3;
const SIDE: f64 = 3.6;
/// Share of the side that the folded net takes in its canister.
const FOLDED: f64 = 0.08;
const NODE: f64 = 0.012;
/// Braided cord of the net and of its rim. The damping is 0.106 of critical for a piece of cord,
/// the value used for net threads in arXiv:2605.29021.
const CORD: CordMaterial = CordMaterial {
    stiffness: 1500.0,
    damping: 0.032,
    density: 0.0015,
};
const RIM: CordMaterial = CordMaterial {
    stiffness: 3000.0,
    damping: 0.073,
    density: 0.004,
};
const WEIGHT: f64 = 0.35;
const WEIGHT_RADIUS: f64 = 0.055;
/// Length of the lines from the net's corners to the weights. After the catch the weights swing on
/// them like pendulums and die down with the damping of the cords.
const LEAD: f64 = 0.2;
/// Speed of the shot (m/s) and its angle to the axis.
const SHOT: f64 = 1.8;
const SPREAD: f64 = 27.0;
const FIRE: f64 = 1.0;
/// The craft that shoots, and the old stage: mass, radius and half length between its domes.
const CRAFT_MASS: f64 = 180.0;
const CRAFT: Vec3 = Vec3::new(0.5, 0.45, 0.45);
const STAGE_MASS: f64 = 260.0;
const RADIUS: f64 = 0.48;
const HALF: f64 = 0.62;
const LEVEL: f64 = 4.2;
const DISTANCE: f64 = 4.8;
const SPIN: Vec3 = Vec3::new(0.05, 0.10, 0.14);
/// Speed at which the winches in the weights shorten the rim, and the share they leave.
const REEL: f64 = 0.3;
const CLOSED: f64 = 0.06;
/// Pull at which a winch stalls (N).
const WINCH: f64 = 4.0;
/// Time at the end of the film over which the last checks average (s).
const AVERAGE: f64 = 4.0;
/// Way of the weights past the middle of the stage at which the winches start.
const PAST: f64 = 0.75;

struct DebrisNet {
    world: RigidWorld,
    craft: BodyHandle,
    stage: BodyHandle,
    net: CordNet,
    ropes: Vec<(Vec<usize>, bool)>,
    rim: Vec<usize>,
    weights: [usize; 4],
    share: f64,
    time: f64,
    fired: bool,
    closing: Option<f64>,
    /// Whether the winches have stalled on the closed rim.
    tight: bool,
    start: SpatialVector,
    leak: [f64; 2],
    widest: f64,
    strain: f64,
    /// Sums over the end of the film: speed and spin of the stage, those of one body with the
    /// net, and the net's own motion.
    late: [Vec3; 4],
    loose: f64,
    counted: f64,
}

/// Grid places of the nodes: every `SPLIT`-th line of a fine grid carries cords.
fn lattice() -> (usize, Vec<(usize, usize)>) {
    let n = MESHES * SPLIT;
    let nodes = (0..=n)
        .flat_map(|j| (0..=n).map(move |i| (i, j)))
        .filter(|(i, j)| i % SPLIT == 0 || j % SPLIT == 0)
        .collect();
    (n, nodes)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.scene.set_gravity(Vec3::ZERO)?;
    world.solver.substeps = 1;
    let craft = rigid::body(
        &mut world,
        Transform::from_translation(Vec3::new(-CRAFT.x - 0.35, LEVEL, 0.0)),
        CRAFT_MASS,
        rigid::box_inertia(CRAFT_MASS, CRAFT),
    )?;
    let length = 2.0 * (HALF + 0.6 * RADIUS);
    let across = STAGE_MASS * (0.5 * RADIUS * RADIUS + length * length / 12.0);
    let place = Transform::new(
        Vec3::new(DISTANCE, LEVEL, 0.0),
        Quat::from_rotation_y(0.7) * Quat::from_rotation_z(0.35),
    );
    let stage = rigid::body(
        &mut world,
        place,
        STAGE_MASS,
        Vec3::new(STAGE_MASS * 0.9 * RADIUS * RADIUS, across, across),
    )?;
    world
        .scene
        .set_body_velocity(stage, SpatialVector::new(Vec3::ZERO, SPIN))?;
    let mut net = CordNet::new(CordContact {
        stiffness: 1500.0,
        damping_ratio: 0.3,
        friction: 0.35,
        slip_speed: 1e-3,
    });
    net.obstacles.push(CordObstacle {
        body: stage,
        capsules: vec![
            (Vec3::NEG_X * HALF, Vec3::X * HALF, RADIUS),
            (Vec3::NEG_X * (HALF + 0.62), Vec3::NEG_X * HALF, 0.26),
        ],
    });
    let (n, nodes) = lattice();
    let cell = SIDE / n as f64;
    let mut ids = vec![usize::MAX; (n + 1) * (n + 1)];
    let spot = |i: usize, j: usize| {
        let off = |k: usize| FOLDED * (k as f64 * cell - 0.5 * SIDE);
        Vec3::new(-0.12, LEVEL + off(j), off(i))
    };
    for (i, j) in nodes {
        ids[j * (n + 1) + i] = net.add_node(spot(i, j), Vec3::ZERO, 0.0, NODE, false)?;
    }
    let mut ropes = Vec::new();
    let mut rim = Vec::new();
    for line in (0..=n).step_by(SPLIT) {
        for along in [true, false] {
            let rope: Vec<usize> = (0..=n)
                .map(|k| {
                    if along {
                        line * (n + 1) + k
                    } else {
                        k * (n + 1) + line
                    }
                })
                .map(|k| ids[k])
                .collect();
            let edge = line == 0 || line == n;
            for pair in rope.windows(2) {
                let cord = net.add_cord(pair[0], pair[1], cell, if edge { RIM } else { CORD })?;
                if edge {
                    rim.push(cord);
                }
            }
            ropes.push((rope, edge));
        }
    }
    let mut weights = [0; 4];
    for (k, (i, j)) in [(0, 0), (n, 0), (n, n), (0, n)].into_iter().enumerate() {
        let corner = spot(i, j);
        let out = Vec3::new(0.0, corner.y - LEVEL, corner.z).normalize();
        let at = corner + out * 0.12 + Vec3::X * 0.12;
        weights[k] = net.add_node(at, Vec3::ZERO, WEIGHT, WEIGHT_RADIUS, true)?;
        let tie = ids[j * (n + 1) + i];
        net.add_cord(tie, weights[k], LEAD, RIM)?;
        ropes.push((vec![tie, weights[k]], true));
    }
    let mut scene = DebrisNet {
        world,
        craft,
        stage,
        net,
        ropes,
        rim,
        weights,
        share: 1.0,
        time: 0.0,
        fired: false,
        closing: None,
        tight: false,
        start: SpatialVector::ZERO,
        leak: [0.0; 2],
        widest: 0.0,
        strain: 0.0,
        late: [Vec3::ZERO; 4],
        loose: 0.0,
        counted: 0.0,
    };
    scene.start = scene.momentum()?;
    Ok(Box::new(scene))
}

impl DebrisNet {
    /// Momentum of craft, stage and net together.
    fn momentum(&self) -> Result<SpatialVector> {
        let bodies = rigid::momentum(&self.world, &[self.craft, self.stage])?;
        let net = self.net.momentum();
        Ok(SpatialVector::new(
            bodies.linear + net.linear,
            bodies.angular + net.angular,
        ))
    }

    fn pose(&self, body: BodyHandle) -> Transform {
        self.world
            .scene
            .body_pose(body)
            .unwrap_or(Transform::from_translation(Vec3::NAN))
    }

    /// Springs in the craft throw the four weights; the craft takes the opposite impulses.
    fn fire(&mut self) -> Result<()> {
        self.fired = true;
        let angle = SPREAD.to_radians();
        for weight in self.weights {
            let at = self.net.points()[weight];
            let out = Vec3::new(0.0, at.y - LEVEL, at.z).normalize();
            let speed = (Vec3::X * angle.cos() + out * angle.sin()) * SHOT;
            let push = speed * self.net.masses()[weight];
            self.net.kick(weight, push)?;
            self.world
                .apply_body_impulse_at_point(self.craft, -push, at)?;
        }
        Ok(())
    }

    /// Mean pull in the rim (N).
    fn rim_pull(&self) -> f64 {
        let pulls = self.rim.iter().map(|&cord| self.net.pull(cord));
        pulls.sum::<f64>() / self.rim.len() as f64
    }

    /// Mean distance of the weights past the stage along the way of the shot.
    fn past(&self) -> f64 {
        let middle = self.pose(self.stage).position.x;
        let at = self.net.points();
        self.weights.iter().map(|w| at[*w].x - middle).sum::<f64>() / 4.0
    }

    /// Mean side of the square between the weights.
    fn width(&self) -> f64 {
        let at = self.net.points();
        let w = self.weights;
        (0..4)
            .map(|k| at[w[k]].distance(at[w[(k + 1) % 4]]))
            .sum::<f64>()
            / 4.0
    }

    /// Speed of the net's nodes against the turning stage, averaged over its mass (m/s).
    fn slip(&self) -> f64 {
        let nodes = self.net.points().iter().zip(self.net.velocities());
        let sum: f64 = nodes
            .zip(self.net.masses())
            .map(|((p, v), m)| {
                let body = self.world.scene.body_velocity_at_point(self.stage, *p);
                m * (*v - body.unwrap_or(Vec3::NAN)).length_squared()
            })
            .sum();
        (sum / self.net.mass()).sqrt()
    }

    /// Speed and spin that stage and net have when they move as one body, from their momentum.
    fn together(&self) -> Result<(Vec3, Vec3)> {
        let mass = STAGE_MASS + self.net.mass();
        let net = self.net.momentum();
        let stage = rigid::momentum(&self.world, &[self.stage])?;
        let push = stage.linear + net.linear;
        let body = self.pose(self.stage);
        let own = self.world.scene.body_mass_properties(self.stage)?.inertia;
        let turn = Mat3::from_quat(body.rotation);
        let nodes = || self.net.points().iter().zip(self.net.masses());
        let centre =
            (body.position * STAGE_MASS + nodes().map(|(p, m)| *p * *m).sum::<Vec3>()) / mass;
        let mut inertia = turn * own * turn.transpose();
        for (p, m) in nodes().chain([(&body.position, &STAGE_MASS)]) {
            let r = *p - centre;
            let outer = Mat3::from_cols(r * r.x, r * r.y, r * r.z);
            inertia += (Mat3::from_diagonal(Vec3::splat(r.length_squared())) - outer) * *m;
        }
        let spin = inertia.inverse() * (stage.angular + net.angular - centre.cross(push));
        let still = push / mass + spin.cross(body.position - centre);
        Ok((still, spin))
    }
}

impl Scene for DebrisNet {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / STEP).round() as usize {
            if !self.fired && self.time >= FIRE {
                self.fire()?;
            }
            if self.closing.is_none() && self.past() > PAST {
                self.closing = Some(self.time);
            }
            let stalled = self.closing.is_some() && self.rim_pull() >= WINCH;
            self.tight |= stalled;
            if self.closing.is_some() && self.share > CLOSED && !stalled {
                self.share = (self.share - REEL * STEP).max(CLOSED);
                let rest = self.share * SIDE / (MESHES * SPLIT) as f64;
                for &cord in &self.rim {
                    self.net.set_rest(cord, rest)?;
                }
            }
            if self.fired {
                self.net.step(&mut self.world, STEP, SUBSTEPS)?;
            }
            self.world.step(STEP)?;
            self.time += STEP;
        }
        let now = self.momentum()?;
        self.leak[0] = self.leak[0].max((now.linear - self.start.linear).length());
        self.leak[1] = self.leak[1].max((now.angular - self.start.angular).length());
        self.widest = self.widest.max(self.width());
        let at = self.net.points();
        for cord in self.net.cords() {
            let length = at[cord.nodes[0]].distance(at[cord.nodes[1]]);
            let stretch = (length - cord.rest).max(0.0) * MESHES as f64 * SPLIT as f64 / SIDE;
            self.strain = self.strain.max(stretch);
        }
        if self.time > SPEC.seconds - AVERAGE {
            let stage = self.world.scene.body_velocity(self.stage)?;
            let (push, spin) = self.together()?;
            for (sum, part) in self
                .late
                .iter_mut()
                .zip([stage.linear, stage.angular, push, spin])
            {
                *sum += part;
            }
            self.loose += self.slip();
            self.counted += 1.0;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let at = self.net.points();
        canvas.hero(|canvas| {
            draw_stage(canvas, self.pose(self.stage));
            for (rope, edge) in &self.ropes {
                let line: Vec<Vec3> = rope.iter().map(|&i| at[i]).collect();
                let (radius, color) = if *edge {
                    (0.014, palette::CORAL)
                } else {
                    (0.008, palette::AMBER)
                };
                canvas.rope(&line, radius, 1, 5, color);
            }
            for weight in self.weights {
                canvas.ball(at[weight], WEIGHT_RADIUS, palette::TEAL);
            }
        });
        draw_craft(canvas, self.pose(self.craft));
        let stage = self.pose(self.stage).position;
        let near = kit::blend((self.time - FIRE - 3.6) / 4.5).0;
        let mut view = SPEC.view.at(0.0);
        view.distance += (6.0 - view.distance) * near;
        view.target = view.target.lerp(stage, near);
        canvas.camera = Some(view);
        let push = |body: BodyHandle| {
            let v = self.world.scene.body_velocity(body);
            1e3 * v.map_or(f64::NAN, |v| v.linear.x)
        };
        canvas.text(if !self.fired {
            "net folded in its canister"
        } else if self.closing.is_none() {
            "four weights pull the net open"
        } else if !self.tight {
            "winches in the weights reel in the rim"
        } else {
            "closed: net and stage turn as one"
        });
        canvas.text(format!("net open to        {:6.1} m", self.width()));
        canvas.text(format!("craft pushed back  {:6.1} mm/s", -push(self.craft)));
        canvas.text(format!("stage pushed on    {:6.1} mm/s", push(self.stage)));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.net.points().iter().all(|p| p.is_finite()),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let shot = 4.0 * WEIGHT * SHOT;
        let [push, spin, whole, turn] = self.late;
        let off = |a: Vec3, b: Vec3| 100.0 * (a - b).length() / b.length();
        vec![
            Check::at_most(
                "momentum gained or lost over that of the shot",
                self.leak[0] / shot,
                1e-9,
                "",
            ),
            Check::at_most(
                "spin gained or lost over that of the start",
                self.leak[1] / self.start.angular.length(),
                1e-9,
                "",
            ),
            Check::at_least("widest opening of the net", self.widest, 0.8 * SIDE, "m"),
            Check::at_most("largest stretch of a cord", 100.0 * self.strain, 5.0, "%"),
            Check::at_most("rim left open", self.width(), 1.2, "m"),
            Check::at_most(
                "speed of the stage off that of one body with the net",
                off(push, whole),
                3.0,
                "%",
            ),
            Check::at_most(
                "spin of the stage off that of one body with the net",
                off(spin, turn),
                1.0,
                "%",
            ),
            Check::at_most(
                "motion left in the net over the speed of the shot",
                100.0 * self.loose / self.counted / SHOT,
                5.0,
                "%",
            ),
        ]
    }
}

/// Old rocket stage: a banded tank with domes, a nozzle and a bent strut stub.
fn draw_stage(canvas: &mut Canvas, pose: Transform) {
    let frame = Transform::new(pose.position, pose.rotation);
    let shell = |canvas: &mut Canvas, rings: &[kit::Ring], material: f32, color: Color32| {
        kit::loft(canvas, frame, rings, 2.0, material, color);
    };
    let tank: Vec<_> = (0..=8)
        .map(|k| (FRAC_PI_2 * f64::from(k) / 8.0).sin_cos())
        .map(|(s, c)| {
            kit::ring(
                -HALF - RADIUS * c,
                (RADIUS * s).max(0.01),
                (RADIUS * s).max(0.01),
            )
        })
        .chain((0..=8).map(|k| {
            let (s, c) = (FRAC_PI_2 * f64::from(k) / 8.0).sin_cos();
            kit::ring(
                HALF + RADIUS * s,
                (RADIUS * c).max(0.01),
                (RADIUS * c).max(0.01),
            )
        }))
        .collect();
    shell(canvas, &tank, kit::PAINT, palette::IVORY);
    for (x, half, color) in [
        (-0.48, 0.10, palette::GRAPHITE),
        (0.05, 0.05, palette::VIOLET),
        (0.38, 0.16, palette::VIOLET),
    ] {
        let r = RADIUS + 0.004;
        let band = [kit::ring(x - half, r, r), kit::ring(x + half, r, r)];
        shell(canvas, &band, kit::PAINT, color);
    }
    let nozzle = [
        kit::ring(-HALF - 0.88, 0.25, 0.25),
        kit::ring(-HALF - 0.70, 0.21, 0.21),
        kit::ring(-HALF - 0.52, 0.12, 0.12),
        kit::ring(-HALF - 0.40, 0.10, 0.10),
    ];
    shell(canvas, &nozzle, kit::METAL, craft::FOIL);
}

fn draw_craft(canvas: &mut Canvas, pose: Transform) {
    craft::bus(canvas, pose, CRAFT, palette::TEAL);
    let axis = pose.rotation * Vec3::X;
    let mouth = |x: f64| pose.transform_point(Vec3::X * (CRAFT.x + x));
    kit::hub(
        canvas,
        mouth(0.09),
        axis,
        0.09,
        0.37,
        kit::PAINT,
        palette::GRAPHITE,
    );
    kit::hub(
        canvas,
        mouth(0.17),
        axis,
        0.015,
        0.40,
        kit::METAL,
        kit::ALLOY,
    );
    for side in [-1.0, 1.0] {
        let wing = pose.compose(&Transform::new(
            Vec3::new(-0.1, 0.0, side * (CRAFT.z + 0.95)),
            Quat::from_rotation_x(-FRAC_PI_2) * Quat::from_rotation_z(FRAC_PI_2),
        ));
        craft::solar_panel(canvas, wing, Vec3::new(0.75, 0.36, 0.012), palette::TEAL);
        let root = pose.transform_point(Vec3::new(-0.1, 0.0, side * CRAFT.z));
        let tip = pose.transform_point(Vec3::new(-0.1, 0.0, side * (CRAFT.z + 0.22)));
        canvas.cylinder(root, tip, 0.025, palette::STEEL);
    }
}
