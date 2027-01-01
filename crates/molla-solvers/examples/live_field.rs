//! Time of a wheel and a blade on one field, part by part, per simulated second.
//!
//! Arguments: seconds, cell (m), columns per cell side as a whole number of grains across a
//! column, stiffness (Pa), looks per second.

use std::time::Instant;

use molla_granular::ground::{Disturber, Freeze, GrainHost, Worked, WorkedConfig};
use molla_granular::{Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld};
use molla_math::{Mat3, Quat, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, ColliderDesc, ColliderGeometry};
use molla_sim::{BodyParams, MassProperties};
use molla_solvers::rigid_world::RigidWorld;
use molla_solvers::soil::{Reshape, SoilFootprint, SoilForces};
use molla_terrain::soil::BekkerSoil;
use molla_terrain::{Field, Ground, Layer, Slope, Surface};

const SPEED: f64 = 1.0;
const DEPTH: f32 = 0.1;
const RADIUS: f64 = 0.36;
const MASS: f64 = 300.0;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<f64> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let arg = |i: usize, other: f64| args.get(i).copied().unwrap_or(other);
    let (seconds, cell) = (arg(0, 4.0), arg(1, 0.04));
    let (across, youngs, rate) = (arg(2, 3.0), arg(3, 3.5e5), arg(4, 60.0));
    // A column is two cells wide.
    let wide = 2.0 * cell;
    let spacing = wide / across;
    let block = 3usize;
    let size = [
        (arg(11, 10.0) / wide) as usize / block * block,
        (3.0 / wide) as usize / block * block,
    ];
    let layer = Layer {
        thickness: 0.5,
        density: 1600.0,
        loose_density: 1450.0,
        kind: 0,
    };
    let ground = Ground {
        surface: Surface::Flat(0.0),
        layers: vec![layer],
    };
    let field = Field::new([0.5 * wide; 2], wide, size, ground)?;
    let long = size.map(|n| (n as f64 * wide) as f32);
    let sand = GranularMaterial {
        youngs: youngs as f32,
        ..GranularMaterial::dry_sand()
    };
    let mut config = WorkedConfig::new(cell as f32, spacing as f32, -0.2);
    config.block = block;
    config.margin = 0.12;
    if arg(9, 0.0) > 0.0 {
        config.freeze = Some(Freeze {
            distance: arg(10, 0.5) as f32,
            speed: arg(9, 0.0) as f32,
        });
    }
    config.reach = arg(7, f64::INFINITY) as f32;
    let worked_tools = |x: f32, v: f32, z: f32| {
        let half = [2.5 * cell as f32, 0.2, 0.2];
        let shape = ColliderShape::Box { half_extents: half };
        let blade =
            Collider::new(shape, [x, half[1] - DEPTH, z]).with_velocity([v, 0.0, 0.0], [0.0; 3]);
        let tool = Disturber {
            min: std::array::from_fn(|a| blade.position[a] - half[a]),
            max: std::array::from_fn(|a| blade.position[a] + half[a]),
            velocity: blade.linear_velocity,
            load: 0.0,
            load_rate: 0.0,
        };
        (blade, [tool])
    };
    let mut worked = Worked::new(&field, config, &sand)?;
    let mut solver = GranularConfig::new([0.0, -0.3, 0.0], [long[0], 0.7, long[1]])
        .with_grain_spacing(spacing as f32);
    solver.cell_size = cell as f32;
    solver.max_particles = 1 << 19;
    solver.redo_steps = false;
    solver.block_capacity = arg(5, 2048.0) as u32;
    solver.max_substep = 4e-3;
    let engine = molla_granular::engine()?;
    let mut world = GranularWorld::new(&engine, solver, sand)?;
    println!(
        "substep {:.3} ms, {:.0} a second",
        1e3 * world.stable_substep(),
        1.0 / world.stable_substep()
    );

    let mut soil = SoilForces::on(BekkerSoil::dry_sand(), field)?;
    soil.set_reshape(Reshape {
        pushed: 0.5,
        slope: Some(Slope {
            angle: 0.55,
            wall: 0.0,
        }),
        passes: Some(5.6),
    })?;
    soil.set_slip_interval(arg(6, 1.0 / 30.0))?;
    let mut rigid = RigidWorld::new()?;
    rigid.scene.set_gravity(Vec3::ZERO)?;
    let middle = 0.5 * f64::from(long[1]);
    let inertia = Mat3::from_diagonal(Vec3::splat(20.0));
    let body = rigid.scene.insert_body(BodyDesc {
        params: BodyParams::new().with_pose(Transform::from_translation(Vec3::new(
            arg(8, 2.2),
            RADIUS,
            middle,
        ))),
        additional_mass: Some(MassProperties {
            mass: MASS,
            local_com: Vec3::ZERO,
            inertia,
        }),
        ..Default::default()
    })?;
    let mut desc = ColliderDesc::new(ColliderGeometry::Cylinder {
        half_height: 0.15,
        radius: RADIUS,
    });
    desc.parent = Some(body);
    desc.pose = Transform::new(
        Vec3::ZERO,
        Quat::from_rotation_x(std::f64::consts::FRAC_PI_2),
    );
    (desc.memberships, desc.filter) = (0, 0);
    let collider = rigid.scene.insert_collider(desc)?;
    soil.insert(
        &rigid.scene,
        SoilFootprint {
            collider,
            width: Some(0.3),
            belt: None,
        },
    )?;
    let index = rigid.scene.body_index(body).ok_or("no wheel")?.index();

    let total = worked.total(soil.field());
    let dt = 1.0 / rate;
    let frames = (seconds * rate) as usize;
    let names = [
        "rigid world",
        "wheel on field",
        "waking",
        "grains sent",
        "push read",
        "resting",
    ];
    let mut spent = [0.0; 6];
    let (mut push, mut most, mut steps, mut sum) = (0.0, 0, 0, 0);
    let (mut last, mut each) = (0.0, String::new());
    let start = Instant::now();
    for frame in 0..frames {
        let t = frame as f64 * dt;
        let mut lap = Instant::now();
        let mut on_field = 0.0;
        let mut tick = |lap: &mut Instant, n: usize| {
            spent[n] += lap.elapsed().as_secs_f64();
            *lap = Instant::now();
        };
        for _ in 0..(240.0 / rate).ceil() as usize {
            rigid.step_with_forces(
                dt / (240.0 / rate).ceil(),
                |_, _| false,
                |scene, state, h, f| {
                    let at = Instant::now();
                    soil.apply(scene, state, h, f).inspect_err(|_| {
                        println!(
                            "at {t:.3} s, {} grains, {:?}",
                            world.moving(),
                            worked.counts()
                        )
                    })?;
                    on_field += at.elapsed().as_secs_f64();
                    let v = state.body_qd.host()?[index];
                    f[index].linear.x = (SPEED - v.linear.x) * MASS / h;
                    f[index].linear.y -= 3200.0;
                    f[index].linear.z = -v.linear.z * MASS / h;
                    f[index].angular =
                        (Vec3::new(0.0, 0.0, -SPEED / RADIUS) - v.angular) * (20.0 / h);
                    Ok(())
                },
            )?;
        }
        tick(&mut lap, 0);
        let x = (1.0 + SPEED * t) as f32;
        let (blade, near) = worked_tools(x, SPEED as f32, middle as f32);
        worked.wake(soil.field_mut(), &mut world, &near)?;
        tick(&mut lap, 2);
        world.set_colliders(&[blade])?;
        steps += world.step(dt as f32)?;
        tick(&mut lap, 3);
        let force = world.read_wrenches()?[0].force[0];
        if 2 * frame >= frames {
            push -= f64::from(force);
        }
        tick(&mut lap, 4);
        let (_, near) = worked_tools(x + (SPEED * dt) as f32, SPEED as f32, middle as f32);
        worked.rest(soil.field_mut(), &mut world, &near, dt as f32)?;
        tick(&mut lap, 5);
        spent[0] -= on_field;
        spent[1] += on_field;
        if (frame + 1) % rate as usize == 0 {
            let now = start.elapsed().as_secs_f64();
            each += &format!(" {:.2}", now - last);
            last = now;
        }
        most = most.max(world.moving());
        sum += world.moving();
        if worked.total(soil.field()) != total {
            return Err("soil was lost".into());
        }
    }
    let all = start.elapsed().as_secs_f64();
    println!(
        "cell {cell} spacing {spacing:.4} E {youngs:.2e} rate {rate}: {:.0} grains on average, {most} most, {steps} steps, {:?}",
        sum as f64 / frames as f64,
        worked.counts()
    );
    for (name, s) in names.iter().zip(spent) {
        println!(
            "  {name:15} {:8.1} ms per simulated second",
            1e3 * s / seconds
        );
    }
    println!(
        "  {:15} {:8.1} ms, push {:.0} N",
        "all",
        1e3 * all / seconds,
        2.0 * push / frames as f64
    );
    println!("  second by second{each}");
    if let Ok(path) = std::env::var("SURFACE") {
        worked.rest_all(soil.field_mut(), &mut world, false)?;
        let field = soil.field();
        let heights: Vec<String> = (0..(size[0] * size[1]) as u32)
            .map(|c| format!("{:.6}", field.surface(molla_terrain::Column(c))))
            .collect();
        std::fs::write(path, heights.join("\n"))?;
        println!("  {} units lost", worked.total(field).abs_diff(total));
    }
    Ok(())
}
