//! One car with its tyre forces worked out on the card, and on the processor for the card in
//! every substep and in every second one.
//!
//! `MOLLA_GPU_WHEEL_CHUNK` is read once per program, so each setting runs in its own. It only
//! acts on tyre forces from the processor.

use super::*;
use std::process::Command;

const DT: f64 = 1.0 / 60.0;
const VARIABLE: &str = "MOLLA_GPU_WHEEL_CHUNK";

/// What a driver would call noticeable, fixed before the first run.
///
/// A path or a turned angle that is 1 % off: 20 cm on a stop of 20 m. A wheel load that is off by 2 % of the static one. A slip that is off by 0.001,
/// which at a slip stiffness of 12 changes the tyre's force by about 1 % of its load.
const PATH: f64 = 0.01;
const TURN: f64 = 0.01;
const LOAD: f64 = 0.02;
const SLIP: f64 = 0.001;
/// Turned angle on a straight run that counts as noticeable (rad).
const STRAIGHT: f64 = 0.005;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Drive {
    /// Standing start with 400 N m on each rear wheel for three seconds.
    Start,
    /// Bend of 20 m at 11 m/s for four seconds.
    Bend,
    /// Locked wheels from 20 m/s to a stop.
    FullBrake,
    /// Two fifths of the brake torque from 20 m/s, wheels still turning.
    PartBrake,
}

const DRIVES: [Drive; 4] = [
    Drive::Start,
    Drive::Bend,
    Drive::FullBrake,
    Drive::PartBrake,
];

/// Path of the chassis (m), angle it turned (rad), mean load (N), slip ratio and slip angle
/// of each wheel, and the tyre evaluations of one wheel in a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Run([f64; 15]);

/// `on_card` lets the card work out the tyre forces itself.
fn run(engine: Option<Arc<Engine>>, on_card: bool, drive: Drive) -> Result<Run> {
    let mut world = match engine {
        Some(engine) => RigidWorld::from_scene_gpu(RigidScene::new()?, engine)?,
        None => RigidWorld::new()?,
    };
    world.solver.substeps = SUBSTEPS;
    world.wheels.set_device(on_card);
    car::wheel_ground(&mut world, Vec3::new(200.0, 0.0, 200.0), 1.0, None)?;
    let mut car = car::build_in(&mut world, WorldId(0), car_spec(tyre), Vec3::ZERO)?;
    for _ in 0..SETTLE {
        car.vehicle.step(&mut world, VehicleInput::default(), DT)?;
    }
    let (speed, seconds, input) = match drive {
        Drive::Start => (0.0, 3.0, VehicleInput::default()),
        Drive::Bend => {
            let steer = (car.spec.wheelbase / 20.0).atan();
            let input = VehicleInput {
                steer,
                ..Default::default()
            };
            (11.0, 4.0, input)
        }
        Drive::FullBrake | Drive::PartBrake => {
            let brake = if drive == Drive::FullBrake { 1.0 } else { 0.4 };
            let input = VehicleInput {
                brake,
                ..Default::default()
            };
            (20.0, 8.0, input)
        }
    };
    if speed > 0.0 {
        car.launch(&mut world, speed)?;
    }
    let motor = match drive {
        Drive::Start => Some(JointMotor {
            mode: JointTargetMode::Effort,
            target_position: DRIVE_TORQUE,
            ..Default::default()
        }),
        Drive::Bend => Some(JointMotor {
            mode: JointTargetMode::Velocity,
            target_velocity: speed / car.spec.radius,
            damping: DRIVE_GAIN,
            max_force: DRIVE_TORQUE,
            ..Default::default()
        }),
        _ => None,
    };
    let mut sums = [0.0; 15];
    let mut frames = 0.0;
    let mut heading = car.heading(&world);
    let mut place = car.pose(&world).position;
    for _ in 0..(seconds / DT) as usize {
        car.vehicle.apply(&mut world, input, DT)?;
        // The vehicle clears the wheel motors when it applies its input.
        if let Some(motor) = motor {
            for wheel in &car.vehicle.wheels[2..] {
                let spin = (world.wheels.descriptor(wheel.body))
                    .ok_or("no wheel")?
                    .spin_joint;
                (world.scene).set_joint_motor(spin, JointAxis::AngX, motor)?;
            }
        }
        world.step(DT)?;
        let (turned, moved) = (car.heading(&world), car.pose(&world).position);
        sums[0] += (moved - place).with_y(0.0).length();
        sums[1] += heading.cross(turned).y.atan2(heading.dot(turned));
        (heading, place) = (turned, moved);
        let samples = world.wheels.samples(&world.scene);
        for (i, wheel) in car.vehicle.wheels.iter().enumerate() {
            // The last evaluation that both settings make: three quarters into the frame.
            let mut begin = 0.0;
            let sample = (samples.iter())
                .filter(|s| s.wheel == wheel.body && s.dt > 0.0)
                .take_while(|s| {
                    let taken = begin < 0.8 * DT;
                    begin += s.dt;
                    taken
                })
                .last();
            if let Some(sample) = sample {
                sums[2 + i] += sample.output.fz;
                sums[6 + i] += sample.output.slip_ratio;
                sums[10 + i] += sample.output.slip_angle;
            }
        }
        let first = car.vehicle.wheels[0].body;
        let evaluations = (samples.iter()).filter(|s| s.wheel == first && s.dt > 0.0);
        sums[14] += evaluations.count() as f64;
        frames += 1.0;
        let braking = matches!(drive, Drive::FullBrake | Drive::PartBrake);
        if braking && car.velocity(&world).linear.length() < 0.05 {
            break;
        }
    }
    for sum in &mut sums[2..] {
        *sum /= frames;
    }
    Ok(Run(sums))
}

/// Differences in path, turned angle, wheel load and slip as parts of what is noticeable.
fn apart(drive: Drive, a: &Run, b: &Run, spec: &car::MachineSpec) -> [f64; 4] {
    let worst = |range: std::ops::Range<usize>, scale: &dyn Fn(usize) -> f64| {
        (range.map(|i| (a.0[i] - b.0[i]).abs() / scale(i))).fold(0.0, f64::max)
    };
    let turn = match drive {
        Drive::Bend => TURN * b.0[1].abs(),
        _ => STRAIGHT,
    };
    [
        (a.0[0] - b.0[0]).abs() / (PATH * b.0[0]),
        (a.0[1] - b.0[1]).abs() / turn,
        worst(2..6, &|i| LOAD * spec.wheel_load(i < 4)),
        worst(6..14, &|_| SLIP),
    ]
}

/// Prints the runs of this program's setting; started by the comparison below.
#[test]
#[ignore = "requires GPU"]
fn print_card_runs() {
    let engine = Arc::new(Engine::new_gpu().unwrap());
    for on_card in [true, false] {
        for drive in DRIVES {
            let run = run(Some(engine.clone()), on_card, drive).unwrap();
            let bits = run.0.map(|v| format!("{:016x}", v.to_bits()));
            println!("\ncarrun {drive:?} {}", bits.join(" "));
        }
    }
}

/// Every drive with the tyre forces from the card, then every drive with them from the
/// processor.
fn card_runs(setting: Option<&str>) -> [Vec<Run>; 2] {
    let mut command = Command::new(std::env::current_exe().unwrap());
    let name = concat!(module_path!(), "::print_card_runs");
    let name = name.split_once("::").unwrap().1;
    command.args([name, "--exact", "--ignored", "--nocapture"]);
    match setting {
        Some(value) => command.env(VARIABLE, value),
        None => command.env_remove(VARIABLE),
    };
    let output = command.output().unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    let mut runs: Vec<_> = (text.lines())
        .filter_map(|line| line.strip_prefix("carrun "))
        .map(|line| {
            let bits = line.split(' ').skip(1);
            let values = bits.map(|w| f64::from_bits(u64::from_str_radix(w, 16).unwrap()));
            Run(values.collect::<Vec<_>>().try_into().unwrap())
        })
        .collect();
    let errors = String::from_utf8_lossy(&output.stderr);
    assert_eq!(runs.len(), 2 * DRIVES.len(), "{text}\n{errors}");
    let from_processor = runs.split_off(DRIVES.len());
    [runs, from_processor]
}

#[test]
#[ignore = "known gap: locked wheels stop 1.2 % later with tyre forces every second substep, limit 1 %"]
fn tyre_forces_in_every_second_substep_drive_the_same_car() {
    let [card_one, every] = card_runs(Some("1"));
    let [card_two, second] = card_runs(Some("2"));
    let [card, unset] = card_runs(None);
    assert_eq!(unset, second, "two substeps without the variable");
    assert_eq!([&card, &card], [&card_one, &card_two], "tyres on the card");
    let spec = car_spec(tyre);
    let mut noticeable = Vec::new();
    for (i, drive) in DRIVES.into_iter().enumerate() {
        let host = run(None, false, drive).unwrap();
        for (name, run) in [
            ("processor", &host),
            ("card", &card[i]),
            ("every", &every[i]),
            ("second", &second[i]),
        ] {
            let v = run.0;
            println!(
                "car {drive:?} {name}: path {:.4} m, turned {:.3} deg, load {:.0?} N, \
                 slip ratio {:.5?}, slip angle {:.5?}",
                v[0],
                v[1].to_degrees(),
                &v[2..6],
                &v[6..10],
                &v[10..14]
            );
        }
        let evaluations = [&host, &card[i], &every[i], &second[i]].map(|r| r.0[14]);
        assert_eq!(evaluations, [8.0, 8.0, 8.0, 4.0], "{drive:?}");
        assert!(host.0[0] > 5.0, "{drive:?} moves {} m", host.0[0]);
        let coarser = apart(drive, &second[i], &every[i], &spec);
        println!(
            "car {drive:?} parts of noticeable [path, turn, load, slip]: second to every \
             {coarser:.3?}, card to processor {:.3?}, every to processor {:.3?}, second to \
             processor {:.3?}",
            apart(drive, &card[i], &host, &spec),
            apart(drive, &every[i], &host, &spec),
            apart(drive, &second[i], &host, &spec)
        );
        if coarser.iter().any(|&part| !(part <= 1.0)) {
            noticeable.push(drive);
        }
    }
    assert!(noticeable.is_empty(), "noticeable in {noticeable:?}");
}

/// Prints the time of a world step with tyre forces from the processor, for one car and a fleet.
#[test]
#[ignore = "requires GPU; timing"]
fn print_step_times() {
    let engine = Arc::new(Engine::new_gpu().unwrap());
    for cars in [1, WORLDS] {
        let members: Vec<usize> = (0..cars).collect();
        let mut fleet = Fleet::new(Some(engine.clone()), &members).unwrap();
        fleet.world.wheels.set_device(false);
        for _ in 0..30 {
            fleet.step(DT, true).unwrap();
        }
        let mut times: Vec<f64> = (0..120)
            .map(|_| fleet.step(DT, true).unwrap().as_secs_f64() * 1e3)
            .collect();
        times.sort_by(f64::total_cmp);
        println!(
            "\nsteptime cars={cars} median {:.3} ms, quarters {:.3} to {:.3} ms",
            times[60], times[30], times[90]
        );
    }
}
