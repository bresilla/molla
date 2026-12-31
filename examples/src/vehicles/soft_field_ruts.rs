use crate::harness::prelude::*;
use crate::harness::tracked::{self, Tracked, TrackedSpec};
use molla_sim::runtime::{ColliderDesc, ColliderHandle};
use molla_solvers::soil::{SoilBelt, SoilFootprint, SoilForces};
use molla_solvers::tracked::TrackedInput;
use molla_vehicle::Gear;
use molla_vehicle::soil::BekkerSoil;

pub const SPEC: Spec = Spec {
    name: "soft_field_ruts",
    about: "A 12 tonne tracked tractor sinks into dry sand, then drives a curve and leaves two ruts.",
    look_for: "the 12 t tractor settles about 45 mm into dry sand, where Bekker pressure under its belts and end arcs carries its weight, and stays put with its sprockets free; then it drives off in first gear and curves left. Running on fresh sand only the front of each belt sinks, so the machine pitches nose-up and leaves two ruts as deep as the rear of the belt, about 52 mm.",
    view: View::Orbit {
        start: camera([0.0, 0.0, 0.0], 9.5, 2.3, 0.45),
        rate: 0.05,
    },
    seconds: 22.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

/// Height of the drawn sand bed over the studio floor (m).
const BED: f64 = 0.15;
const SUBSTEPS: usize = 4;
const LOWER: f64 = 3.0;
const SETTLED: f64 = 4.0;
const DRIVE: f64 = 4.5;
const TURN: [f64; 2] = [12.0, 17.0];
const THROTTLE: f64 = 0.6;
const STEER: f64 = 0.6;
const BELT_WIDTH: f64 = 0.45;
const IDLER: f64 = 0.3;
const SPACING: f64 = 0.05;
const ORIGIN: [f64; 2] = [-5.025, -9.0];
const COLUMNS: [usize; 2] = [360, 280];
const STRIDE: usize = 2;
const TILE: usize = 20;
const AHEAD: f64 = 2.0;

struct Ruts {
    world: RigidWorld,
    tractor: Tracked,
    soil: SoilForces,
    pads: [ColliderHandle; 2],
    /// Bekker standing sinkage, and front and rear sinkage of a running belt.
    reference: [f64; 3],
    time: f64,
    settled: f64,
    start: Vec3,
    lowest_up: f64,
}

/// Collider on `parent` that only the soil sees.
fn shape(
    world: &mut RigidWorld,
    parent: BodyHandle,
    geometry: ColliderGeometry,
    pose: Transform,
) -> Result<ColliderHandle> {
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(parent);
    desc.pose = pose;
    desc.memberships = 0;
    desc.filter = 0;
    Ok(world.scene.insert_collider(desc)?)
}

/// Vertical load of one belt and its moment about the belt centre, nose-down
/// positive, at centre sinkage `z` and trim `theta` (rear deeper): the flat run
/// presses to its depth and each end arc in `ends` (1 front, -1 rear) presses
/// fresh soil, by midpoint quadrature.
fn belt_load(soil: &BekkerSoil, length: f64, z: f64, theta: f64, ends: &[f64]) -> [f64; 2] {
    const STEPS: usize = 400;
    let p = |d: f64| {
        if d > 0.0 {
            soil.pressure(d, BELT_WIDTH)
        } else {
            0.0
        }
    };
    let mut sum = [0.0; 2];
    let dx = length / STEPS as f64;
    for k in 0..STEPS {
        let x = -0.5 * length + (k as f64 + 0.5) * dx;
        let f = p(z - theta * x) * dx;
        sum = [sum[0] + f, sum[1] + f * x];
    }
    for &end in ends {
        let edge = z - theta * end * 0.5 * length;
        let reach = (2.0 * IDLER * edge - edge * edge).max(0.0).sqrt();
        let du = reach / STEPS as f64;
        for k in 0..STEPS {
            let u = (k as f64 + 0.5) * du;
            let f = p(edge - IDLER + (IDLER * IDLER - u * u).sqrt()) * du;
            sum = [sum[0] + f, sum[1] + f * end * (0.5 * length + u)];
        }
    }
    sum.map(|s| BELT_WIDTH * s)
}

/// Centre sinkage at which a belt trimmed by `theta` carries `load`.
fn carrying(soil: &BekkerSoil, length: f64, load: f64, theta: f64, ends: &[f64]) -> f64 {
    let (mut lo, mut hi) = (0.0, IDLER);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if belt_load(soil, length, mid, theta, ends)[0] < load {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Bekker sinkage of a belt carrying `load` with its centre of pressure under
/// the belt centre: standing on both end arcs, and the front and rear sinkage
/// when running on fresh soil with only the front arc loaded.
pub(super) fn reference(soil: &BekkerSoil, length: f64, load: f64) -> [f64; 3] {
    let standing = carrying(soil, length, load, 0.0, &[1.0, -1.0]);
    let (mut lo, mut hi) = (0.0, 0.1);
    for _ in 0..60 {
        let theta = 0.5 * (lo + hi);
        let z = carrying(soil, length, load, theta, &[1.0]);
        if belt_load(soil, length, z, theta, &[1.0])[1] > 0.0 {
            lo = theta;
        } else {
            hi = theta;
        }
    }
    let theta = 0.5 * (lo + hi);
    let z = carrying(soil, length, load, theta, &[1.0]);
    [standing, z - 0.5 * theta * length, z + 0.5 * theta * length]
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(ruts()?))
}

fn ruts() -> Result<Ruts> {
    let mut world = RigidWorld::new()?;
    let spec = TrackedSpec {
        chassis_mass: 12_000.0,
        ..Default::default()
    };
    let tractor = tracked::build(&mut world, spec.clone(), Vec3::ZERO, Gear::Forward(1))?;
    let mut soil = SoilForces::flat(BekkerSoil::dry_sand(), ORIGIN, SPACING, COLUMNS, 0.0)?;
    let bottom = -(spec.roller_drop + spec.roller_radius);
    let mut pads = Vec::new();
    for (side, &sprocket) in [1.0, -1.0].iter().zip(&tractor.vehicle.sprockets) {
        let z = -side * 0.5 * spec.tread;
        let belt = SoilBelt {
            carrier: tractor.chassis,
            sprocket,
            local_axle: Vec3::Z,
            local_forward: Vec3::X,
            pitch_radius: spec.pitch_radius,
        };
        let pad = shape(
            &mut world,
            tractor.chassis,
            ColliderGeometry::Cuboid {
                half_extents: Vec3::new(0.5 * spec.length, 0.05, 0.5 * BELT_WIDTH),
            },
            Transform::from_translation(Vec3::new(0.0, bottom + 0.05, z)),
        )?;
        let mut colliders = vec![pad];
        for end in [1.0, -1.0] {
            colliders.push(shape(
                &mut world,
                tractor.chassis,
                ColliderGeometry::Cylinder {
                    half_height: 0.5 * BELT_WIDTH,
                    radius: IDLER,
                },
                Transform::new(
                    Vec3::new(end * 0.5 * spec.length, bottom + IDLER, z),
                    Quat::from_rotation_x(std::f64::consts::FRAC_PI_2),
                ),
            )?);
        }
        for collider in colliders {
            soil.insert(
                &world.scene,
                SoilFootprint {
                    collider,
                    width: Some(BELT_WIDTH),
                    belt: Some(belt),
                },
            )?;
        }
        pads.push(pad);
    }
    let start = tractor.pose(&world).position;
    let reference = reference(&soil.soil, spec.length, 0.5 * spec.weight());
    Ok(Ruts {
        world,
        tractor,
        soil,
        pads: [pads[0], pads[1]],
        reference,
        time: 0.0,
        settled: 0.0,
        start,
        lowest_up: 1.0,
    })
}

impl Ruts {
    fn input(&self) -> TrackedInput {
        if self.time < DRIVE {
            return TrackedInput::default();
        }
        let turning = (TURN[0]..TURN[1]).contains(&self.time);
        TrackedInput {
            throttle: THROTTLE,
            turn: if turning { STEER } else { 0.0 },
        }
    }

    fn sinkage(&self) -> [f64; 2] {
        self.pads
            .map(|p| self.soil.sample(p).map_or(0.0, |s| s.mean_sinkage))
    }

    /// Column nearest the world point `p`.
    fn column(&self, p: Vec3) -> (usize, usize) {
        let [nx, nz] = self.soil.size();
        let i = ((p.x - ORIGIN[0]) / SPACING)
            .round()
            .clamp(0.0, (nx - 1) as f64);
        let k = ((p.z - ORIGIN[1]) / SPACING)
            .round()
            .clamp(0.0, (nz - 1) as f64);
        (i as usize, k as usize)
    }

    /// Plastic rut under the left belt where the machine drove straight.
    fn driven_rut(&self) -> f64 {
        let s = &self.tractor.spec;
        let (i, k) = self.column(self.start + Vec3::new(AHEAD, 0.0, -0.5 * s.tread));
        self.soil.rut(i, k)
    }

    /// Plastic rut under the rear of a trimmed running belt.
    fn rut_reference(&self) -> f64 {
        let soil = self.soil.soil;
        let rear = self.reference[2];
        rear - soil.pressure(rear, BELT_WIDTH) / soil.elastic_stiffness
    }

    fn draw_field(&self, canvas: &mut Canvas) {
        let [nx, nz] = self.soil.size();
        let point = |i: usize, k: usize| {
            let [x, z] = self.soil.column_position(i, k);
            Vec3::new(x, self.soil.surface(i, k), z)
        };
        let shade = |depth: f64| {
            palette::mix(
                palette::SAND,
                palette::mix(palette::BRICK, palette::GRAPHITE, 0.6),
                depth / 0.06,
            )
        };
        for tk in (0..nz - 1).step_by(TILE) {
            for ti in (0..nx - 1).step_by(TILE) {
                let (i1, k1) = ((ti + TILE).min(nx - 1), (tk + TILE).min(nz - 1));
                let rutted = (ti..=i1).any(|i| (tk..=k1).any(|k| self.soil.surface(i, k) < -2e-4));
                if !rutted {
                    let q = [point(ti, tk), point(i1, tk), point(i1, k1), point(ti, k1)];
                    let centre = (q[0] + q[2]) * 0.5;
                    canvas.quad(q, centre - Vec3::Y, palette::SAND);
                    continue;
                }
                for k in (tk..k1).step_by(STRIDE) {
                    for i in (ti..i1).step_by(STRIDE) {
                        let (i2, k2) = ((i + STRIDE).min(i1), (k + STRIDE).min(k1));
                        let q = [point(i, k), point(i2, k), point(i2, k2), point(i, k2)];
                        let depth = -(q[0].y + q[1].y + q[2].y + q[3].y) / 4.0;
                        let colour = shade(depth);
                        canvas.sheet([q[0], q[1], q[2]], colour);
                        canvas.sheet([q[0], q[2], q[3]], colour);
                    }
                }
            }
        }
    }

    /// Lifts everything drawn so far onto a bed of sand in a steel tray on the floor.
    fn raise_on_bed(&self, canvas: &mut Canvas) {
        for t in &mut canvas.triangles {
            for p in &mut t.p {
                p.y += BED;
            }
        }
        let [nx, nz] = self.soil.size();
        let corner = |i: usize, k: usize| {
            let [x, z] = self.soil.column_position(i, k);
            Vec3::new(x, 0.0, z)
        };
        let ring = [(0, 0), (nx - 1, 0), (nx - 1, nz - 1), (0, nz - 1)].map(|(i, k)| corner(i, k));
        let inside = 0.5 * (ring[0] + ring[2]) + Vec3::Y * 0.5 * BED;
        let up = Vec3::Y * BED;
        canvas.ground(|canvas| {
            for i in 0..4 {
                let (a, b) = (ring[i], ring[(i + 1) % 4]);
                canvas.quad([a, b, b + up, a + up], inside, palette::STEEL);
            }
        });
    }
}

impl Scene for Ruts {
    fn step(&mut self, dt: f64) -> Result<()> {
        let h = dt / SUBSTEPS as f64;
        let chassis = self
            .world
            .scene
            .body_index(self.tractor.chassis)
            .ok_or("missing chassis")?
            .index();
        let weight = self.tractor.spec.weight();
        for _ in 0..SUBSTEPS {
            let input = self.input();
            self.tractor.vehicle.apply(&mut self.world, input, h)?;
            let (soil, vehicle) = (&mut self.soil, &mut self.tractor.vehicle);
            let mut time = self.time;
            self.world.step_with_forces(
                h,
                |_, _| false,
                |scene, state, sub, wrenches| {
                    soil.apply(scene, state, sub, wrenches)?;
                    time += sub;
                    let u = (time / LOWER).min(1.0);
                    wrenches[chassis].linear +=
                        Vec3::Y * (weight * (1.0 - u * u * (3.0 - 2.0 * u)));
                    vehicle.drive(state, sub, wrenches)
                },
            )?;
            self.time += h;
            if self.settled == 0.0 && self.time >= SETTLED {
                let [l, r] = self.sinkage();
                self.settled = 0.5 * (l + r);
            }
            let up = self.tractor.pose(&self.world).rotation * Vec3::Y;
            self.lowest_up = self.lowest_up.min(up.y);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let pose = self.tractor.pose(&self.world);
        canvas.focus = Some(pose.position.with_y(0.3 + BED));
        canvas.ground(|canvas| self.draw_field(canvas));
        canvas.hero(|canvas| self.tractor.draw(&self.world, canvas, palette::LIME));
        self.raise_on_bed(canvas);
        let [v, _, w] = self.tractor.planar(&self.world);
        let [l, r] = self.sinkage();
        let phase = if self.time < LOWER {
            "lowering onto the sand"
        } else if self.time < DRIVE {
            "standing"
        } else if (TURN[0]..TURN[1]).contains(&self.time) {
            "curving left, gear 1"
        } else {
            "driving, gear 1"
        };
        canvas.text(format!("t {:5.2} s   {phase}", self.time));
        canvas.text(format!(
            "speed {v:5.2} m/s  yaw {w:6.3} rad/s  belt sinkage L {:5.1} R {:5.1} mm",
            1e3 * l,
            1e3 * r
        ));
        canvas.text(format!(
            "standing {:5.1} mm (Bekker {:5.1})  rut {:5.1} mm (trimmed belt rear {:5.1})",
            1e3 * self.settled,
            1e3 * self.reference[0],
            1e3 * self.driven_rut(),
            1e3 * self.rut_reference()
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        let standing = self.settled / self.reference[0];
        let rut = self.driven_rut() / self.rut_reference();
        let travelled = (self.tractor.pose(&self.world).position - self.start)
            .with_y(0.0)
            .length();
        vec![
            Check::at_least("standing sinkage / Bekker belt", standing, 0.98, ""),
            Check::at_most("standing sinkage / Bekker belt (upper)", standing, 1.02, ""),
            Check::at_least("driven rut / trimmed belt rear rut", rut, 0.97, ""),
            Check::at_most("driven rut / trimmed belt rear rut (upper)", rut, 1.03, ""),
            Check::at_least("distance driven", travelled, 4.0, "m"),
            Check::at_least("lowest chassis up.y", self.lowest_up, 0.95, ""),
        ]
    }
}
