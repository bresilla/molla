//! A wheel on soil columns and a blade in grains that work on one field.

use molla_granular::cpu::CpuGranular;
use molla_granular::ground::{Disturber, Worked, WorkedConfig};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial};
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle, ColliderDesc, ColliderGeometry};
use molla_sim::{BodyParams, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::soil::{Reshape, SoilFootprint, SoilForces};
use molla_terrain::soil::BekkerSoil;
use molla_terrain::{Column, Field, Ground, Layer, Slope, Surface};

const WIDE: Real = 0.05;
const SIZE: [usize; 2] = [108, 12];
const CELL: f32 = 0.025;
const SPACING: f32 = 0.0125;
/// Time step of the grains, and how many of them a step of the wheel has (s).
const DT: f32 = 2.5e-4;
const LOOK: usize = 40;
const SPEED: Real = 0.5;
const RADIUS: Real = 0.25;
const MASS: Real = 200.0;
const LOAD: Real = 1500.0;
const BLADE: [f32; 3] = [2.5 * CELL, 0.15, 0.15];
const START: f32 = 0.5;
/// Way from the blade to the axle of the wheel before it (m).
const AHEAD: Real = 1.0;

fn field() -> Field {
    let layer = Layer {
        thickness: 0.6,
        density: 1600.0,
        loose_density: 1450.0,
        kind: 0,
    };
    let ground = Ground {
        surface: Surface::Flat(0.0),
        layers: vec![layer],
    };
    Field::new([0.5 * WIDE; 2], WIDE, SIZE, ground).unwrap()
}

/// A wheel that rolls along the middle of the field under a load.
struct Wheel {
    world: RigidWorld,
    soil: SoilForces,
    body: BodyHandle,
    time: Real,
}

impl Wheel {
    fn new(x: Real) -> Self {
        let mut world = RigidWorld::new().unwrap();
        world.scene.set_gravity(Vec3::ZERO).unwrap();
        let middle = 0.5 * SIZE[1] as Real * WIDE;
        let body = BodyDesc {
            params: BodyParams::new()
                .with_pose(Transform::from_translation(Vec3::new(x, RADIUS, middle))),
            additional_mass: Some(MassProperties {
                mass: MASS,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(MASS)),
            }),
            ..Default::default()
        };
        let body = world.scene.insert_body(body).unwrap();
        let mut desc = ColliderDesc::new(ColliderGeometry::Cylinder {
            half_height: 0.1,
            radius: RADIUS,
        });
        desc.parent = Some(body);
        desc.pose = Transform::new(
            Vec3::ZERO,
            Quat::from_rotation_x(std::f64::consts::FRAC_PI_2),
        );
        desc.memberships = 0;
        desc.filter = 0;
        let collider = world.scene.insert_collider(desc).unwrap();
        let mut soil = SoilForces::on(BekkerSoil::dry_sand(), field()).unwrap();
        soil.set_reshape(Reshape {
            pushed: 0.5,
            slope: Some(Slope {
                angle: 0.5,
                wall: 0.0,
            }),
            passes: Some(5.6),
        })
        .unwrap();
        let footprint = SoilFootprint {
            collider,
            width: Some(0.2),
            belt: None,
        };
        soil.insert(&world.scene, footprint).unwrap();
        Self {
            world,
            soil,
            body,
            time: 0.0,
        }
    }

    /// Rolls on without slip while the load comes on over the first tenth of a second.
    fn step(&mut self, dt: Real) -> molla_core::Result<()> {
        let index = self.world.scene.body_index(self.body).unwrap().index();
        let (soil, time) = (&mut self.soil, &mut self.time);
        self.world.step_with_forces(
            dt,
            |_, _| false,
            |scene, state, h, f| {
                soil.apply(scene, state, h, f)?;
                *time += h;
                let v = state.body_qd.host()?[index];
                let hold = |goal: Real, is: Real| (goal - is) * MASS / h;
                f[index].linear.x = hold(SPEED, v.linear.x);
                f[index].linear.y -= LOAD * (*time / 0.1).min(1.0);
                f[index].linear.z = hold(0.0, v.linear.z);
                f[index].angular = (Vec3::new(0.0, 0.0, -SPEED / RADIUS) - v.angular) * (MASS / h);
                Ok(())
            },
        )?;
        Ok(())
    }
}

fn grains() -> (Worked, CpuGranular) {
    let sand = GranularMaterial::dry_sand();
    let mut config = WorkedConfig::new(CELL, SPACING, -0.15);
    config.block = 4;
    config.margin = 0.1;
    config.walls = [true; 2];
    let size = SIZE.map(|n| (n as Real * WIDE) as f32);
    let mut solver =
        GranularConfig::new([0.0, -0.25, 0.0], [size[0], 0.4, size[1]]).with_grain_spacing(SPACING);
    solver.cell_size = CELL;
    solver.max_particles = 1_000_000;
    (
        Worked::new(&field(), config, &sand).unwrap(),
        CpuGranular::new(solver, sand),
    )
}

fn tool(blade: &Collider) -> [Disturber; 1] {
    [Disturber {
        min: std::array::from_fn(|a| blade.position[a] - BLADE[a]),
        max: std::array::from_fn(|a| blade.position[a] + BLADE[a]),
        velocity: blade.linear_velocity,
        load: 0.0,
        load_rate: 0.0,
    }]
}

#[test]
#[ignore = "minutes"]
fn wheel_and_blade_share_one_field() {
    let axle = Real::from(START) + AHEAD;
    let (mut wheel, mut alone) = (Wheel::new(axle), Wheel::new(axle));
    let (mut worked, mut sim) = grains();
    let total = worked.total(wheel.soil.field());
    let shape = ColliderShape::Box {
        half_extents: BLADE,
    };
    let mut blade = Collider::new(shape, [START, 0.17, 0.3]);
    let dt = LOOK as f32 * DT;
    let all: Vec<Column> = (0..(SIZE[0] * SIZE[1]) as u32).map(Column).collect();
    // Heights of the columns as the blade got them and as the wheel alone left them.
    let (mut met, mut left, mut ruts) = (0.0, 0.0, 0);
    let mut push = [0.0; 2];
    for look in 0..680 {
        wheel.step(f64::from(dt)).unwrap();
        alone.step(f64::from(dt)).unwrap();
        assert_eq!(worked.total(wheel.soil.field()), total, "wheel, {look}");
        let low = blade.position[1] <= BLADE[1] - 0.08;
        blade.linear_velocity = [SPEED as f32, if low { 0.0 } else { -0.8 }, 0.0];
        let tools = tool(&blade);
        let before = wheel.soil.field().clone();
        worked
            .wake(wheel.soil.field_mut(), &mut sim, &tools)
            .unwrap();
        for c in &all {
            let new = wheel.soil.field().is_dug(*c) && !before.is_dug(*c);
            let rut = alone.soil.field().footing(*c).plastic;
            if new && rut > 0.005 {
                met += before.surface(*c);
                left += alone.soil.field().surface(*c);
                ruts += 1;
            }
        }
        assert_eq!(worked.total(wheel.soil.field()), total, "waking, {look}");
        sim.colliders = vec![blade];
        for k in 0..LOOK {
            sim.substep(DT, k as f32 * DT);
            push[usize::from(look >= 340)] -= f64::from(sim.impulses[0].x);
        }
        for a in 0..3 {
            blade.position[a] += blade.linear_velocity[a] * dt;
        }
        worked
            .rest(wheel.soil.field_mut(), &mut sim, &tools, dt)
            .unwrap();
        assert_eq!(worked.total(wheel.soil.field()), total, "resting, {look}");
    }
    let counts = worked.counts();
    println!("{counts:?}, blade at {:?}", blade.position);
    let back = worked.awake().map(|k| f64::from(k.x) * worked.side());
    let back = f64::from(blade.position[0]) - back.fold(f64::INFINITY, f64::min);
    println!("grains up to {back:.2} m behind the blade");
    println!("{ruts} rut columns: {met:.5} m with the blade, {left:.5} m without");
    println!("push {:?} N", push.map(|p| p / 340.0 / f64::from(dt)));
    worked
        .rest_all(wheel.soil.field_mut(), &mut sim, true)
        .unwrap();
    assert_eq!(wheel.soil.field().total(), total);
    assert!(counts.woken > 20 && counts.packed > 4 && ruts > 40);
    assert!((met / left - 1.0).abs() < 0.01, "{met} {left}");
}

#[test]
fn a_wheel_on_grains_is_an_error() {
    let mut wheel = Wheel::new(0.8);
    wheel.step(0.01).unwrap();
    let (mut worked, mut sim) = grains();
    let shape = ColliderShape::Box {
        half_extents: BLADE,
    };
    let near = tool(&Collider::new(shape, [0.8, 0.1, 0.3]));
    worked
        .wake(wheel.soil.field_mut(), &mut sim, &near)
        .unwrap();
    let before = wheel.soil.field().save();
    let error = wheel.step(0.01).unwrap_err().to_string();
    assert!(error.contains("dug out"), "{error}");
    assert!(wheel.soil.field().save() == before);
}

#[test]
fn soil_stays_out_of_dug_columns() {
    let mut f = field();
    let [hole, high] = [[10, 8], [11, 8]].map(|[i, k]| f.column(i, k).unwrap());
    let n = f.units(hole) as u32 / 4;
    let dug = f.dig(hole, n, -0.15).unwrap();
    let left = f.units(hole);
    assert_eq!(f.push(high, 200_000, &[(hole, 1)]).unwrap(), 0);
    f.add(high, 400_000, 0).unwrap();
    let slope = Slope {
        angle: 0.5,
        wall: 0.0,
    };
    f.settle(&slope, &[], 200).unwrap();
    assert_eq!(f.units(hole), left);
    f.bury(&dug).unwrap();
    assert!(!f.is_dug(hole));
}
