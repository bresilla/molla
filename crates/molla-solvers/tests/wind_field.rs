//! Solvers in a wind that varies from place to place: each part feels the air where it is.

use molla_core::WorldId;
use molla_math::{Mat3, Quat, Real, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle};
use molla_sim::{BodyParams, ClothMaterial, Contacts, MassProperties, Model, ModelBuilder, State};
use molla_solvers::devices::{AIR_DENSITY, DragSpec, MotorLimits, PropellerSpec};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::vbd_air::Air;
use molla_solvers::{BarrierSolver, Solver, VbdSolver};
use molla_wind::{Gust, GustShape, Wind, WindSpec};

/// Eddies and a gust far larger than what stands in them; the gust reaches x = 40 m at 0.1 s.
fn wind() -> Wind {
    Wind::new(WindSpec {
        eddy_length: 60.0,
        gusts: vec![Gust {
            shape: GustShape::Pulse,
            wind: Vec3::X * 4.0,
            velocity: Vec3::X * 10.0,
            arrival: -3.9,
            length: 8.0,
            height: 20.0,
        }],
        ..WindSpec::new(Vec3::X * 6.0, Vec3::Y)
    })
    .unwrap()
}

/// A body too heavy to move.
fn heavy(world: &mut RigidWorld, position: Vec3) -> BodyHandle {
    world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::from_translation(position)),
            additional_mass: Some(MassProperties {
                mass: 1e12,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(Vec3::splat(1e12)),
            }),
            ..Default::default()
        })
        .unwrap()
}

#[test]
fn drag_and_rotors_feel_the_air_where_they_are() {
    const DT: Real = 1.0 / 120.0;
    let wind = wind();
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::ZERO).unwrap();
    world.devices.aero.set_wind(wind.clone()).unwrap();
    let arm = Vec3::new(3.0, 1.0, -2.0);
    let area = Vec3::new(0.5, 0.8, 0.3);
    let places = [Vec3::new(40.0, 3.0, 0.0), Vec3::new(-15.0, 8.0, 12.0)];
    let parts = places.map(|place| {
        let body = heavy(&mut world, place);
        let drag = DragSpec {
            body,
            frame: Transform::from_translation(arm),
            area,
            density: AIR_DENSITY,
        };
        let rotor = PropellerSpec {
            body,
            frame: Transform::new(-arm, Quat::IDENTITY),
            thrust: [1.0e-5, 2.0e-4],
            torque: [0.0, 0.0],
            limits: MotorLimits {
                max_velocity: 1200.0,
                ..Default::default()
            },
            max_torque: 1.0,
            air: None,
        };
        let drag = world.devices.aero.insert(&world.scene, drag).unwrap();
        let rotor = world
            .devices
            .propellers
            .insert(&world.scene, rotor)
            .unwrap();
        world.devices.propellers.set_speed(rotor, 1000.0).unwrap();
        (drag, rotor)
    });
    for step in 0..120 {
        world.step(DT).unwrap();
        let time = Real::from(step) * DT;
        for (place, (drag, rotor)) in places.iter().zip(parts) {
            let air = wind.at(*place + arm, time);
            let expected = 0.5 * AIR_DENSITY * area * air.abs() * air;
            let force = world.devices.aero.reading(drag).unwrap().force;
            assert!(
                (force - expected).length() < 1e-6 * expected.length(),
                "step {step}: drag {force} for {expected}"
            );
            let rotor = world.devices.propellers.reading(rotor).unwrap();
            let expected =
                (1.0e-5 * rotor.omega + 2.0e-4 * wind.at(*place - arm, time).x) * rotor.omega.abs();
            assert!(
                (rotor.thrust - expected).abs() < 1e-6 * expected.abs().max(1.0),
                "step {step}: thrust {} for {expected}",
                rotor.thrust
            );
        }
    }
}

const FLAP: Vec3 = Vec3::new(40.0, 3.0, 0.0);
const STEP: Real = 1.0 / 240.0;
const STEPS: usize = 120;

fn flap() -> Model {
    let mut builder = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(1.0e3 / 5.0e-4, 0.3, 5.0e-4, 0.3)
        .unwrap()
        .with_bending(1.0e-5);
    let grid = builder
        .add_cloth_sheet(
            FLAP,
            Vec3::Z * 0.2,
            Vec3::NEG_Y * 0.3,
            6,
            9,
            material,
            0.004,
            WorldId(0),
        )
        .unwrap();
    for i in 0..grid.nx {
        builder.pin_particle(grid.particle(i, 0));
    }
    builder.build().unwrap()
}

/// The air given to a flap: the field, or the same velocity everywhere, that of the field at a
/// place or at the middle of the flap, set anew before every step.
#[derive(Clone, Copy)]
enum Given {
    Field,
    At(Vec3),
    Middle,
}

fn air(given: Given, wind: &Wind, step: usize, q: &[Vec3]) -> Air {
    let time = step as Real * STEP;
    match given {
        Given::Field => Air {
            time,
            ..Air::new(wind.clone())
        },
        Given::At(place) => Air::new(wind.at(place, time)),
        Given::Middle => {
            let middle = q.iter().sum::<Vec3>() / q.len() as Real;
            Air::new(wind.at(middle, time))
        }
    }
}

/// Mean way of the particles over the run (m).
fn way(model: &Model, q: &[Vec3]) -> Vec3 {
    let start = model.initial_particle_q.host().unwrap();
    let sum: Vec3 = q.iter().zip(start).map(|(q, s)| *q - *s).sum();
    sum / q.len() as Real
}

fn swing<S: Solver>(solver: &mut S, given: Given, set: impl Fn(&mut S, Air)) -> Vec3 {
    let (model, wind) = (flap(), wind());
    let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    for step in 0..STEPS {
        // A field is set once: the solver keeps the time.
        if step == 0 || !matches!(given, Given::Field) {
            set(
                solver,
                air(given, &wind, step, a.particle_q.host().unwrap()),
            );
        }
        solver
            .step(&model, &a, &control, &contacts, STEP, &mut b)
            .unwrap();
        std::mem::swap(&mut a, &mut b);
    }
    way(&model, a.particle_q.host().unwrap())
}

/// The flap in the field moves as in the wind at its own middle, and not as in that at the origin.
fn compare(name: &str, run: impl Fn(Given) -> Vec3) {
    let field = run(Given::Field);
    let here = run(Given::Middle);
    let origin = run(Given::At(Vec3::Y * 3.0));
    let (near, far) = ((field - here).length(), (origin - here).length());
    println!(
        "{name}: way {field}, off by {near:.2e} m, by {far:.2e} m with the wind at the origin"
    );
    assert!(near < 0.02 * here.length(), "{name}: {field} for {here}");
    assert!(
        far > 0.1 * here.length(),
        "{name}: the case does not tell the places apart"
    );
}

#[test]
fn cloth_feels_the_air_where_it_is() {
    compare("cloth", |given| {
        let mut solver = VbdSolver::new_cpu().with_iterations(10);
        swing(&mut solver, given, |s, air| s.air = air)
    });
    compare("shell", |given| {
        swing(&mut BarrierSolver::new(), given, |s, air| s.air = air)
    });
}

#[test]
fn a_restored_cloth_goes_on_in_the_wind_of_its_time() {
    let model = flap();
    let contacts = Contacts::with_capacity(1);
    let solver = || {
        let mut solver = VbdSolver::new_cpu().with_iterations(10);
        solver.air = Air::new(wind());
        solver
    };
    let go_on = |solver: &mut VbdSolver, mut a: State| {
        let mut b = model.state().unwrap();
        for _ in 0..60 {
            solver
                .step(&model, &a, &model.control(), &contacts, STEP, &mut b)
                .unwrap();
            std::mem::swap(&mut a, &mut b);
        }
        a
    };
    let mut first = solver();
    let halfway = go_on(&mut first, model.state().unwrap());
    let saved = first.save(&model, &halfway).unwrap();
    let mut second = solver();
    let restored = second.restore(&model, &saved).unwrap();
    assert_eq!(second.air.time, first.air.time);
    let ends = [go_on(&mut first, halfway), go_on(&mut second, restored)];
    let [never_stopped, went_on] = ends.each_ref().map(|s| s.particle_q.host().unwrap());
    assert_eq!(never_stopped, went_on);
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a GPU"]
fn cloth_on_the_card_feels_the_air_where_it_is() {
    let engine = molla_compute::Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    compare("cloth on the card", |given| {
        let (mut model, wind) = (flap(), wind());
        model.upload_to_device(device, queue).unwrap();
        let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
        let mut control = model.control();
        let contacts = Contacts::with_capacity(1);
        a.upload_to_device(device, queue).unwrap();
        b.upload_to_device(device, queue).unwrap();
        control.upload_to_device(device, queue).unwrap();
        let mut solver = VbdSolver::new_gpu(&engine, &model)
            .unwrap()
            .with_iterations(10);
        for step in 0..STEPS {
            if step == 0 || !matches!(given, Given::Field) {
                a.particle_q.download(device, queue).unwrap();
                solver.air = air(given, &wind, step, a.particle_q.host().unwrap());
            }
            solver
                .step(&model, &a, &control, &contacts, STEP, &mut b)
                .unwrap();
            std::mem::swap(&mut a, &mut b);
        }
        a.particle_q.download(device, queue).unwrap();
        way(&model, a.particle_q.host().unwrap())
    });
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a GPU"]
fn leaves_sample_the_field_on_the_card_as_the_host_does() {
    use molla_solvers::attachments::{Anchor, Attachment, Config, GpuAttachments, Particle};
    const DT: Real = 1.0 / 60.0;
    let engine = molla_compute::Engine::new_gpu().unwrap();
    let wind = wind();
    let leaf = Attachment {
        mass: 1e-4,
        stiffness: 1e-4 * (std::f64::consts::TAU * 7.0).powi(2),
        damping: 5e-4,
        strength: 1.0,
        drag: 2e-4,
        radius: 0.002,
        petiole: None,
    };
    let places: Vec<Vec3> = (0..100)
        .map(|i| Vec3::new(0.7 * Real::from(i), 1.0 + 0.05 * Real::from(i), 3.0))
        .collect();
    let particles: Vec<_> = places.iter().map(|p| Particle::attached(*p)).collect();
    let anchors: Vec<_> = places
        .iter()
        .map(|p| Anchor {
            position: *p,
            velocity: Vec3::ZERO,
            valid: true,
        })
        .collect();
    let config = Config {
        dt: DT,
        ..Default::default()
    };
    let new = || GpuAttachments::new(&engine, vec![leaf; places.len()], &particles).unwrap();
    let (mut host, mut device) = (new(), new());
    for step in 0..60 {
        let time = Real::from(step) * DT;
        let air: Vec<_> = host
            .snapshot(&engine)
            .unwrap()
            .iter()
            .map(|p| wind.at(p.position, time))
            .collect();
        host.step_spatial(&engine, &anchors, config, &air).unwrap();
        device
            .step_wind(&engine, &anchors, config, (&wind, time), None)
            .unwrap();
    }
    let (host, device) = (
        host.snapshot(&engine).unwrap(),
        device.snapshot(&engine).unwrap(),
    );
    for (i, (h, d)) in host.iter().zip(&device).enumerate() {
        let bent = (h.position - places[i]).length();
        assert!(bent > 1e-4, "leaf {i} does not move");
        assert!(
            (h.position - d.position).length() < 1e-3 * bent + 1e-5,
            "leaf {i}: {} for {}",
            d.position,
            h.position
        );
    }
}
