use crate::harness::prelude::*;
use molla_geometry::hydroelastic::{
    HydroelasticConfig, HydroelasticContact, SurfaceSample, compute_hydroelastic_contact,
    sample_sphere_surface,
};
use molla_geometry::{SdfGrid, bake_mesh_to_sdf};
use molla_sim::joint_control::{JointAxis, JointMotor};
use molla_sim::{JointTargetMode, TriMesh};
use std::cell::RefCell;
use std::f64::consts::TAU;

pub const SPEC: Spec = Spec {
    name: "soft_press",
    about: "Three rigid dies press into elastic pads. The charts show the pressure under each one.",
    look_for: "the patch grows from a dot, a line and a ring as the load steps up; bright means high pressure.",
    view: View::Orbit {
        start: camera([0.0, 0.86, 0.25], 3.55, -0.25, 0.55),
        rate: 0.045,
    },
    seconds: 13.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const PAD: Vec3 = Vec3::new(0.36, 0.1, 0.36);
const PAD_TOP: f64 = 0.75;
const PITCH: f64 = 0.92;
/// Pressure per metre of depth below the pad surface (Pa/m).
const MODULUS: f64 = 4.0e5;
const RAM_MASS: f64 = 20.0;
const RAM_DAMPING: f64 = 900.0;
/// Load steps (N), the time each one takes, and the share of it spent ramping.
const LOADS: [f64; 4] = [RAM_MASS * 9.81, 450.0, 750.0, 1100.0];
const HOLD: f64 = 3.0;
const RAMP: f64 = 1.0;
const START_GAP: f64 = 0.05;
const TILES: usize = 48;
/// Half width of the pressure chart in front of each pad.
const CHART: f64 = 0.28;
const SUBSTEPS: usize = 16;
/// Least depth at which the force is compared with the closed form (m).
const MEASURED: f64 = 0.01;

/// Shape of a die, all of them round where they meet the pad.
#[derive(Clone, Copy)]
enum Die {
    Ball { radius: f64 },
    Bar { radius: f64, half: f64 },
    Ring { radius: f64, tube: f64 },
}

impl Die {
    fn round(self) -> f64 {
        match self {
            Self::Ball { radius } | Self::Bar { radius, .. } => radius,
            Self::Ring { tube, .. } => tube,
        }
    }

    /// Force of a pad whose pressure is `MODULUS` times depth on the die at depth `d`: the
    /// integral of the pressure over the immersed surface.
    fn force(self, d: f64) -> f64 {
        let r = self.round();
        let line = |length: f64| {
            let edge = (1.0 - d / r).acos();
            2.0 * MODULUS * r * length * ((d - r) * edge + r * edge.sin())
        };
        match self {
            Self::Ball { radius } => 0.5 * TAU * radius * MODULUS * d * d,
            Self::Bar { half, .. } => line(2.0 * half),
            Self::Ring { radius, .. } => line(TAU * radius),
        }
    }

    /// Quadrature samples of the curved surface, relative to the die centre.
    fn samples(self) -> Vec<SurfaceSample> {
        let mut out = Vec::new();
        let mut push = |position: Vec3, normal: Vec3, area: f64| {
            out.push(SurfaceSample {
                position,
                normal,
                area,
            });
        };
        match self {
            Self::Ball { radius } => return sample_sphere_surface(radius, 9000),
            Self::Bar { radius, half } => {
                let (n, m) = (120, 48);
                for i in 0..n {
                    let a = TAU * (i as f64 + 0.5) / n as f64;
                    let normal = Vec3::new(a.cos(), a.sin(), 0.0);
                    for j in 0..m {
                        let z = half * (2.0 * (j as f64 + 0.5) / m as f64 - 1.0);
                        let area = TAU * radius / n as f64 * 2.0 * half / m as f64;
                        push(normal * radius + Vec3::Z * z, normal, area);
                    }
                }
            }
            Self::Ring { radius, tube } => {
                let (n, m) = (72, 96);
                for i in 0..n {
                    let a = TAU * (i as f64 + 0.5) / n as f64;
                    for j in 0..m {
                        let b = TAU * j as f64 / m as f64;
                        let out = Vec3::new(b.cos(), 0.0, b.sin());
                        let normal = out * a.cos() + Vec3::Y * a.sin();
                        let reach = radius + tube * a.cos();
                        let area = TAU * tube / n as f64 * TAU * reach / m as f64;
                        push(out * radius + normal * tube, normal, area);
                    }
                }
            }
        }
        out
    }

    /// Depth of the pad surface under the die at `(x, z)` when its lowest point is `d` deep.
    fn dent(self, x: f64, z: f64, d: f64) -> f64 {
        let away = match self {
            Self::Ball { .. } => x.hypot(z),
            Self::Bar { half, .. } if z.abs() > half => return 0.0,
            Self::Bar { .. } => x.abs(),
            Self::Ring { radius, .. } => (x.hypot(z) - radius).abs(),
        };
        let r = self.round();
        if away >= r {
            return 0.0;
        }
        (d - r + (r * r - away * away).sqrt()).max(0.0)
    }
}

struct Station {
    die: Die,
    ram: BodyHandle,
    joint: JointHandle,
    pad: Transform,
    samples: Vec<SurfaceSample>,
    patch: Vec<HydroelasticContact>,
    force: f64,
    law_error: f64,
    hold_error: f64,
    levels: usize,
}

struct SoftPress {
    world: RigidWorld,
    sdf: SdfGrid,
    stations: Vec<Station>,
    time: f64,
}

fn box_mesh(half: Vec3) -> TriMesh {
    let vertices = (0..8)
        .map(|i| {
            Vec3::new(
                if i & 1 == 0 { -half.x } else { half.x },
                if i & 2 == 0 { -half.y } else { half.y },
                if i & 4 == 0 { -half.z } else { half.z },
            )
        })
        .collect();
    let quads = [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ];
    let indices = quads
        .iter()
        .flat_map(|q| [[q[0], q[1], q[2]], [q[0], q[2], q[3]]])
        .collect();
    TriMesh { vertices, indices }
}

/// Load on every ram at time `t`: a ramp then a hold for each step.
fn load(t: f64) -> f64 {
    let step = ((t / HOLD) as usize).min(LOADS.len() - 1);
    if step == 0 {
        return LOADS[0];
    }
    let part = ((t - step as f64 * HOLD) / RAMP).clamp(0.0, 1.0);
    LOADS[step - 1] + (LOADS[step] - LOADS[step - 1]) * part
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 2;
    let dies = [
        Die::Ball { radius: 0.2 },
        Die::Bar {
            radius: 0.1,
            half: 0.22,
        },
        Die::Ring {
            radius: 0.16,
            tube: 0.055,
        },
    ];
    let mut stations = Vec::new();
    for (i, die) in dies.into_iter().enumerate() {
        let x = (i as f64 - 1.0) * PITCH;
        let at = Vec3::new(x, PAD_TOP + START_GAP + die.round(), 0.0);
        let ram = rigid::body(
            &mut world,
            Transform::from_translation(at),
            RAM_MASS,
            Vec3::splat(0.4),
        )?;
        let joint = rigid::joint(&mut world, None, ram, JointType::Prismatic, at, Vec3::Y)?;
        world.scene.set_joint_motor(
            joint,
            JointAxis::LinX,
            JointMotor {
                mode: JointTargetMode::Velocity,
                damping: RAM_DAMPING,
                ..Default::default()
            },
        )?;
        stations.push(Station {
            die,
            ram,
            joint,
            pad: Transform::from_translation(Vec3::new(x, PAD_TOP - PAD.y, 0.0)),
            samples: die.samples(),
            patch: Vec::new(),
            force: 0.0,
            law_error: 0.0,
            hold_error: 0.0,
            levels: 0,
        });
    }
    Ok(Box::new(SoftPress {
        world,
        sdf: bake_mesh_to_sdf(&box_mesh(PAD), 73, 0.03),
        stations,
        time: 0.0,
    }))
}

impl SoftPress {
    /// Depth of the lowest point of a die below its pad surface.
    fn depth(&self, s: &Station) -> f64 {
        let y = self
            .world
            .scene
            .body_pose(s.ram)
            .map_or(f64::NAN, |p| p.position.y);
        PAD_TOP + s.die.round() - y
    }

    fn step_once(&mut self, h: f64) -> Result<()> {
        let applied = load(self.time);
        for s in &self.stations {
            self.world
                .scene
                .set_joint_feedforward(s.joint, JointAxis::LinX, LOADS[0] - applied)?;
        }
        let config = HydroelasticConfig {
            hydroelastic_modulus: MODULUS,
            culling_distance: 0.0,
            ..HydroelasticConfig::default()
        };
        let depths: Vec<f64> = self.stations.iter().map(|s| self.depth(s)).collect();
        let (sdf, stations) = (&self.sdf, &self.stations);
        let patches = RefCell::new(Vec::new());
        self.world.step_with_forces(
            h,
            |_, _| false,
            |scene, state, _, wrenches| {
                let poses = state.body_q.host()?;
                for s in stations {
                    let i = scene
                        .body_index(s.ram)
                        .ok_or_else(|| molla_core::Error::Solver("missing ram".into()))?
                        .index();
                    let patch =
                        compute_hydroelastic_contact(sdf, &s.samples, s.pad, poses[i], &config);
                    let mut wrench = SpatialVector::ZERO;
                    for c in &patch.contacts {
                        let f = c.normal * c.normal_force();
                        wrench.linear += f;
                        wrench.angular += (c.point - poses[i].position).cross(f);
                    }
                    wrenches[i] = wrenches[i] + wrench;
                    patches.borrow_mut().push(patch);
                }
                Ok(())
            },
        )?;
        self.time += h;
        let level = |t: f64| ((t + 1e-6) / HOLD).floor();
        let settled = level(self.time) > level(self.time - h);
        for ((s, patch), depth) in self
            .stations
            .iter_mut()
            .zip(patches.into_inner())
            .zip(depths)
        {
            s.force = patch.net_force.y;
            s.patch = patch.contacts;
            if depth > MEASURED {
                let off = (s.force / s.die.force(depth) - 1.0).abs();
                s.law_error = s.law_error.max(off);
            }
            if settled {
                s.hold_error = s.hold_error.max((s.force / applied - 1.0).abs());
                s.levels += 1;
            }
        }
        Ok(())
    }

    /// Pad surface with its dent and a chart of it in front, coloured by the pressure samples that fall in each tile.
    fn draw_pad(&self, canvas: &mut Canvas, s: &Station) {
        let cell = 2.0 * PAD.x / TILES as f64;
        let tile = |v: f64| (((v + PAD.x) / cell) as usize).min(TILES - 1);
        let mut sums = vec![(0.0, 0usize); TILES * TILES];
        for c in &s.patch {
            let p = c.point - s.pad.position;
            let slot = &mut sums[tile(p.z) * TILES + tile(p.x)];
            *slot = (slot.0 + c.pressure, slot.1 + 1);
        }
        let depth = self.depth(s).max(0.0);
        let top = 0.075 * MODULUS;
        let ramp = [
            palette::mix(palette::SKY, palette::GRAPHITE, 0.45),
            palette::VIOLET,
            palette::CORAL,
            palette::AMBER,
            palette::IVORY,
        ];
        let corner = |i: usize, j: usize| {
            let (x, z) = (i as f64 * cell - PAD.x, j as f64 * cell - PAD.z);
            let y = PAD_TOP - s.die.dent(x, z, depth);
            Vec3::new(s.pad.position.x + x, y, z)
        };
        let chart = s.pad.position + Vec3::new(0.0, 0.5 * CHART - PAD.y + 0.02, 0.74);
        let down = Vec3::new(0.0, -0.5, 0.75f64.sqrt());
        let normal = Vec3::X.cross(-down);
        let across = |i: usize, j: usize| {
            let (u, v) = (i as f64 * cell - PAD.x, j as f64 * cell - PAD.z);
            chart + (Vec3::X * u + down * v) * (CHART / PAD.z) + normal * 0.012
        };
        canvas.cuboid(
            Transform::new(chart, Quat::from_rotation_arc(Vec3::Y, normal)),
            Vec3::new(CHART + 0.02, 0.01, CHART + 0.02),
            palette::IVORY,
        );
        for j in 0..TILES {
            for i in 0..TILES {
                let (sum, n) = sums[j * TILES + i];
                let color = if n == 0 {
                    ramp[0]
                } else {
                    let t = 1.0 + (sum / n as f64 / top).clamp(0.0, 1.0) * 2.999;
                    palette::mix(ramp[t as usize], ramp[t as usize + 1], t.fract())
                };
                let q = [
                    corner(i, j),
                    corner(i + 1, j),
                    corner(i + 1, j + 1),
                    corner(i, j + 1),
                ];
                canvas.quad(q, s.pad.position - Vec3::Y, color);
                let q = [
                    across(i, j),
                    across(i + 1, j),
                    across(i + 1, j + 1),
                    across(i, j + 1),
                ];
                canvas.quad(q, chart - normal, color);
            }
        }
        let lower = PAD.y - 0.0375;
        canvas.cuboid(
            Transform::from_translation(s.pad.position - Vec3::Y * (PAD.y - lower)),
            Vec3::new(PAD.x, lower, PAD.z),
            ramp[0],
        );
        for (x, z) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            let half = Vec3::new(
                if x == 0.0 { PAD.x } else { 0.002 },
                PAD.y,
                if z == 0.0 { PAD.z } else { 0.002 },
            );
            let at = s.pad.position + Vec3::new(x * PAD.x, 0.0, z * PAD.z);
            canvas.cuboid(Transform::from_translation(at), half, ramp[0]);
        }
    }
}

impl Scene for SoftPress {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..SUBSTEPS {
            self.step_once(dt / SUBSTEPS as f64)?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let table = PAD_TOP - 2.0 * PAD.y;
        canvas.cuboid(
            Transform::from_translation(Vec3::new(0.0, 0.5 * table, 0.28)),
            Vec3::new(1.5, 0.5 * table, 0.74),
            palette::IVORY,
        );
        let beam = 1.62;
        canvas.cuboid(
            Transform::from_translation(Vec3::new(0.0, beam, -0.3)),
            Vec3::new(1.5, 0.05, 0.07),
            palette::TEAL,
        );
        for x in [-1.42, 1.42] {
            canvas.cylinder(
                Vec3::new(x, table, -0.3),
                Vec3::new(x, beam, -0.3),
                0.035,
                palette::TEAL,
            );
        }
        for s in &self.stations {
            self.draw_pad(canvas, s);
            let pose = self
                .world
                .scene
                .body_pose(s.ram)
                .unwrap_or(Transform::IDENTITY);
            let p = pose.position;
            let shoulder = p + Vec3::Y * 0.02;
            match s.die {
                Die::Ball { radius } => canvas.ball(p, radius, palette::CORAL),
                Die::Bar { radius, half } => {
                    canvas.cylinder(
                        p - Vec3::Z * half,
                        p + Vec3::Z * half,
                        radius,
                        palette::AMBER,
                    );
                }
                Die::Ring { radius, tube } => {
                    let at = |i: usize| {
                        let a = TAU * i as f64 / 40.0;
                        p + Vec3::new(a.cos(), 0.0, a.sin()) * radius
                    };
                    for i in 0..40 {
                        canvas.capsule(at(i), at(i + 1), tube, palette::LIME);
                    }
                    for i in 0..3 {
                        let rim = at(i * 40 / 3) + Vec3::Y * 0.03;
                        canvas.capsule(rim, p + Vec3::Y * 0.26, 0.016, palette::GRAPHITE);
                    }
                }
            }
            let bracket = Vec3::new(p.x, beam, 0.0);
            canvas.cuboid(
                Transform::from_translation(Vec3::new(p.x, beam, -0.12)),
                Vec3::new(0.04, 0.045, 0.16),
                palette::TEAL,
            );
            canvas.cylinder(
                bracket - Vec3::Y * 0.22,
                bracket + Vec3::Y * 0.12,
                0.065,
                palette::GRAPHITE,
            );
            canvas.cylinder(shoulder, bracket, 0.03, palette::IVORY);
        }
        canvas.text(format!(
            "{:6.1} N load   force N   closed form   depth mm   patch cm2",
            load(self.time)
        ));
        for (s, name) in self.stations.iter().zip(["ball", "bar ", "ring"]) {
            let depth = self.depth(s).max(0.0);
            let area: f64 = s.patch.iter().map(|c| c.area).sum();
            canvas.text(format!(
                "{name}           {:7.1}   {:11.1}   {:8.2}   {:9.0}",
                s.force,
                s.die.force(depth),
                depth * 1e3,
                area * 1e4
            ));
        }
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let worst = |f: fn(&Station) -> f64| self.stations.iter().map(f).fold(0.0, f64::max);
        let levels = self.stations.iter().map(|s| s.levels).min().unwrap_or(0);
        vec![
            Check::at_least("load steps held", levels as f64, LOADS.len() as f64, ""),
            Check::at_most(
                "force off the closed form at depth",
                100.0 * worst(|s| s.law_error),
                5.0,
                "%",
            ),
            Check::at_most(
                "patch force off the held load",
                100.0 * worst(|s| s.hold_error),
                0.5,
                "%",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn die_samples_carry_the_whole_area() {
        let (radius, half, tube) = (0.1, 0.22, 0.05);
        let area = |die: Die| die.samples().iter().map(|s| s.area).sum::<f64>();
        let bar = TAU * radius * 2.0 * half;
        assert!((area(Die::Bar { radius, half }) / bar - 1.0).abs() < 1e-9);
        let ring = TAU * tube * TAU * radius;
        assert!((area(Die::Ring { radius, tube }) / ring - 1.0).abs() < 1e-9);
    }
}
