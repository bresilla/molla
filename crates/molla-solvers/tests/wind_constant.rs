//! Every solver in a constant wind gives, bit for bit, what it gave when it kept a wind vector
//! of its own. The expected fingerprints were recorded with commit 75f2ac2d.

use molla_core::WorldId;
use molla_math::{Mat3, Quat, Real, SpatialVector, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, BodyHandle};
use molla_sim::{BodyParams, ClothMaterial, Contacts, MassProperties, Model, ModelBuilder};
use molla_solvers::devices::{
    AIR_DENSITY, AeroBodySpec, DragSpec, MotorLimits, PropellerSpec, WindField,
};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::vbd_air::Air;
use molla_solvers::{BarrierSolver, Solver, VbdSolver};

/// Fowler, Noll and Vo's hash of the bits.
fn fingerprint(values: impl IntoIterator<Item = Vec3>) -> u64 {
    let bytes = values
        .into_iter()
        .flat_map(|v| v.to_array())
        .flat_map(Real::to_le_bytes);
    bytes.fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn world(mass: Real, inertia: Vec3, position: Vec3) -> (RigidWorld, BodyHandle) {
    let mut world = RigidWorld::new().unwrap();
    world.scene.set_gravity(Vec3::NEG_Y * 9.81).unwrap();
    let turned = Quat::from_rotation_x(0.3) * Quat::from_rotation_z(0.2);
    let body = world
        .scene
        .insert_body(BodyDesc {
            params: BodyParams::new().with_pose(Transform::new(position, turned)),
            additional_mass: Some(MassProperties {
                mass,
                local_com: Vec3::ZERO,
                inertia: Mat3::from_diagonal(inertia),
            }),
            ..Default::default()
        })
        .unwrap();
    (world, body)
}

fn motion(world: &mut RigidWorld, body: BodyHandle, steps: usize) -> u64 {
    fingerprint((0..steps).flat_map(|_| {
        world.step(1.0 / 120.0).unwrap();
        let pose = world.scene.body_pose(body).unwrap();
        let velocity = world.scene.body_velocity(body).unwrap();
        [pose.position, velocity.linear, velocity.angular]
    }))
}

fn body_with_rotors(own: bool) -> u64 {
    let (mut world, body) = world(2.0, Vec3::new(0.02, 0.03, 0.04), Vec3::Y * 5.0);
    let drag = DragSpec {
        body,
        frame: Transform::from_translation(Vec3::new(0.1, 0.05, -0.02)),
        area: Vec3::new(0.05, 0.08, 0.03),
        density: AIR_DENSITY,
    };
    world.devices.aero.insert(&world.scene, drag).unwrap();
    for side in [-1.0, 1.0] {
        let spec = PropellerSpec {
            body,
            frame: Transform::new(
                Vec3::X * 0.2 * side,
                Quat::from_rotation_z(std::f64::consts::FRAC_PI_2),
            ),
            thrust: [1.0e-5, 2.0e-4],
            torque: [1.0e-7 * side, 1.0e-6],
            limits: MotorLimits {
                max_velocity: 1200.0,
                ..Default::default()
            },
            max_torque: 1.0,
            air: None,
        };
        let rotor = world.devices.propellers.insert(&world.scene, spec).unwrap();
        world.devices.propellers.set_speed(rotor, 1000.0).unwrap();
    }
    let wind = Vec3::new(4.3, -0.7, 2.9);
    world.devices.aero.set_wind(wind).unwrap();
    if own {
        let wind = Some(Vec3::new(-3.1, 0.2, 6.7));
        world.devices.aero.set_body_wind(body, wind).unwrap();
    }
    motion(&mut world, body, 120)
}

fn rocket() -> u64 {
    let (mut world, body) = world(120_000.0, Vec3::splat(2e7), Vec3::Y * 1000.0);
    world.devices.rockets.set_flat_ground(Some(0.0), 0.0);
    world.devices.rocket_aero.set_wind(WindField {
        gust_amplitude_mps: 2.5,
        ..WindField::boca_chica_moderate()
    });
    let fall = SpatialVector::new(Vec3::NEG_Y * 85.0, Vec3::ZERO);
    world.scene.set_body_velocity(body, fall).unwrap();
    let spec = AeroBodySpec {
        body,
        axis_local: Vec3::Y,
        diameter_m: 9.0,
        length_m: 50.0,
        cd_axial_nose: 0.32,
        cd_axial_tail: 0.95,
        cd_crossflow_subsonic: 1.2,
        cd_crossflow_supersonic: 1.5,
        cp_crossflow_local: 0.0,
        cp_axial_shift_m: -4.0,
        rot_damping_scale: 1.0,
        srp_drag_loss_gain: 0.9,
    };
    world
        .devices
        .rocket_aero
        .insert_body(&world.scene, spec)
        .unwrap();
    motion(&mut world, body, 120)
}

fn flap() -> Model {
    let mut builder = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(1.0e3 / 5.0e-4, 0.3, 5.0e-4, 0.1)
        .unwrap()
        .with_bending(1.0e-5);
    let grid = builder
        .add_cloth_sheet(
            Vec3::Y,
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

const WIND: Vec3 = Vec3::new(3.7, 0.4, -1.3);

fn cloth(solver: &mut impl Solver, steps: usize) -> u64 {
    let model = flap();
    let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    for _ in 0..steps {
        solver
            .step(&model, &a, &control, &contacts, 1.0 / 120.0, &mut b)
            .unwrap();
        std::mem::swap(&mut a, &mut b);
    }
    fingerprint(a.particle_q.host().unwrap().iter().copied())
}

#[test]
fn a_constant_wind_changes_no_bit() {
    let vbd = || {
        let solver = VbdSolver::new_cpu().with_iterations(10);
        cloth(&mut solver.with_substeps(4).with_air(Air::new(WIND)), 40)
    };
    let shell = || cloth(&mut BarrierSolver::new().with_air(Air::new(WIND)), 10);
    let found = [
        (
            "body and rotors",
            body_with_rotors(false),
            body_with_rotors(false),
        ),
        (
            "own wind of a body",
            body_with_rotors(true),
            body_with_rotors(true),
        ),
        ("rocket", rocket(), rocket()),
        ("cloth", vbd(), vbd()),
        ("shell", shell(), shell()),
    ];
    for (name, first, again) in found {
        println!("    0x{first:016x}, // {name}");
        assert_eq!(first, again, "{name} does not repeat");
    }
    assert_eq!(found.map(|f| f.1), EXPECTED);
}

const EXPECTED: [u64; 5] = [
    0xbe0d9809bae5fd53, // body and rotors
    0x766740b020e62146, // own wind of a body
    0x055a6543f12b5858, // rocket
    0x218eed286fcb3f43, // cloth
    0x9bc69f589be2bb9f, // shell
];

#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a GPU"]
fn a_constant_wind_changes_no_bit_on_the_card() {
    use molla_compute::Engine;
    let engine = Engine::new_gpu().unwrap();
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let run = || {
        let mut model = flap();
        model.upload_to_device(device, queue).unwrap();
        let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
        let mut control = model.control();
        let contacts = Contacts::with_capacity(1);
        a.upload_to_device(device, queue).unwrap();
        b.upload_to_device(device, queue).unwrap();
        control.upload_to_device(device, queue).unwrap();
        let mut solver = VbdSolver::new_gpu(&engine, &model)
            .unwrap()
            .with_iterations(10)
            .with_substeps(4)
            .with_air(Air::new(WIND));
        for _ in 0..40 {
            solver
                .step(&model, &a, &control, &contacts, 1.0 / 120.0, &mut b)
                .unwrap();
            std::mem::swap(&mut a, &mut b);
        }
        a.particle_q.download(device, queue).unwrap();
        fingerprint(a.particle_q.host().unwrap().iter().copied())
    };
    let (first, again) = (run(), run());
    println!("    0x{first:016x}, // cloth on the card");
    assert_eq!(first, again, "cloth on the card does not repeat");
    assert_eq!(first, ON_THE_CARD);
}

#[cfg(feature = "gpu")]
const ON_THE_CARD: u64 = 0xc5ef934f77e73501;
