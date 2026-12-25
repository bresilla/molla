use crate::harness::prelude::*;
use molla_sensors::echo::{EchoSurfaces, MaterialClass, Medium};
use molla_sensors::sonar::{ImagingSonar, ImagingSonarSpec, SideScan, SonarImage};
use molla_sensors::{CpuRaycaster, RigidRays};
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc};
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "sonar_survey",
    about: "Survey ROV over a sandy seabed with rocks, a pipe and a wreck: 900 kHz forward-looking imaging sonar and a 450 kHz side-scan pair on the echo core (Mackenzie sound speed, Francois-Garrison absorption, Lambert speckle).",
    look_for: "in the fan, bright returns on the faces turned to the sonar with dark acoustic shadows behind them, from the rocks, the pipe and at the end the wreck; the fan is dark nearer than the seabed, where only the water column lies; the side-scan waterfall scrolls the seabed past with the rocks bright on their near side and shadowed behind, and the pipe crossing at the end; its black middle band is the water column under the ROV.",
    view: View::Orbit {
        start: camera([10.0, 1.0, 0.0], 22.0, -0.7, 0.6),
        rate: 0.03,
    },
    seconds: 16.0,
    budget: BUDGET,
    build_budget: BUILD_BUDGET,
    gpu: false,
    build,
};

const HEIGHT: f64 = 3.0;
const SPEED: f64 = 1.0;
const PITCH: f64 = 0.35;
const FAN_W: usize = 320;
const FAN_H: usize = 220;
const WATERFALL: usize = 200;

struct SonarSurvey {
    world: RigidWorld,
    rov: BodyHandle,
    fls: ImagingSonar,
    sidescan: SideScan,
    caster: CpuRaycaster,
    surfaces: EchoSurfaces,
    image: Option<SonarImage>,
    colours: Vec<(BodyHandle, Color32)>,
    water_column: f64,
    seabed: f64,
}

fn fixed_shape(
    world: &mut RigidWorld,
    surfaces: &mut EchoSurfaces,
    pose: Transform,
    geometry: ColliderGeometry,
    class: MaterialClass,
    frequency: f64,
) -> Result<BodyHandle> {
    let body = rigid::fixed(world, pose)?;
    let mut desc = ColliderDesc::new(geometry);
    desc.parent = Some(body);
    let handle = world.scene.insert_collider(desc)?;
    let id = world
        .scene
        .collider_index(handle)
        .ok_or("missing collider")?
        .0;
    surfaces.set(id, class.material(Medium::SEA.wave(), frequency));
    Ok(body)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, 0.0)?;
    let fls_spec = ImagingSonarSpec {
        beams: 64,
        fov: [100f64.to_radians(), 20f64.to_radians()],
        rays_per_beam: [1, 64],
        bins: 200,
        max_range: 20.0,
        ..ImagingSonarSpec::forward_looking()
    };
    let side_spec = ImagingSonarSpec {
        rays_per_beam: [3, 200],
        bins: 256,
        max_range: 25.0,
        ..ImagingSonarSpec::side_scan()
    };
    let frequency = fls_spec.frequency;
    let mut surfaces = EchoSurfaces::of_class(MaterialClass::Sand, Medium::SEA.wave(), frequency);
    let mut colours = Vec::new();
    let rocks = [
        (6.0, 2.5, 0.6),
        (9.0, -3.0, 0.8),
        (13.0, 1.0, 0.5),
        (17.5, -1.5, 0.7),
        (22.0, 4.0, 0.9),
    ];
    for (x, z, r) in rocks {
        let rock = fixed_shape(
            &mut world,
            &mut surfaces,
            Transform::from_translation(Vec3::new(x, 0.3 * r, z)),
            ColliderGeometry::Ball { radius: r },
            MaterialClass::Rock,
            frequency,
        )?;
        colours.push((rock, palette::STEEL));
    }
    let pipe = fixed_shape(
        &mut world,
        &mut surfaces,
        Transform::new(
            Vec3::new(15.0, 0.3, 0.0),
            Quat::from_rotation_x(0.5 * PI) * Quat::from_rotation_z(0.0),
        ),
        ColliderGeometry::Cylinder {
            half_height: 12.0,
            radius: 0.35,
        },
        MaterialClass::Metal,
        frequency,
    )?;
    colours.push((pipe, palette::AMBER));
    let wreck = fixed_shape(
        &mut world,
        &mut surfaces,
        Transform::new(Vec3::new(26.0, 0.9, -4.0), Quat::from_rotation_y(0.6)),
        ColliderGeometry::Cuboid {
            half_extents: Vec3::new(3.0, 0.9, 1.0),
        },
        MaterialClass::Metal,
        frequency,
    )?;
    colours.push((wreck, palette::CORAL));
    let rov = world.scene.insert_body(BodyDesc {
        kind: BodyKind::Kinematic,
        params: molla_sim::BodyParams::new()
            .with_pose(Transform::from_translation(Vec3::new(0.0, HEIGHT, 0.0))),
        ..Default::default()
    })?;
    let mut desc = ColliderDesc::new(ColliderGeometry::Cuboid {
        half_extents: Vec3::new(0.6, 0.3, 0.4),
    });
    desc.parent = Some(rov);
    world.scene.insert_collider(desc)?;
    colours.push((rov, palette::TEAL));
    world
        .scene
        .set_body_velocity(rov, SpatialVector::new(Vec3::X * SPEED, Vec3::ZERO))?;
    Ok(Box::new(SonarSurvey {
        world,
        rov,
        fls: ImagingSonar::new(fls_spec, 31)?,
        sidescan: SideScan::new(side_spec, 0.35, 32)?,
        caster: CpuRaycaster::default(),
        surfaces,
        image: None,
        colours,
        water_column: f64::NEG_INFINITY,
        seabed: f64::INFINITY,
    }))
}

/// Sensor frame (boresight +X, left +Y, up +Z) of a Z-up vehicle mapped into the Y-up world.
fn y_up(rotation: Quat) -> Quat {
    rotation * Quat::from_rotation_x(-0.5 * PI)
}

impl SonarSurvey {
    fn rov_pose(&self) -> Transform {
        self.world
            .scene
            .body_pose(self.rov)
            .unwrap_or(Transform::IDENTITY)
    }

    /// Forward-looking sonar on the ROV nose, pitched down.
    fn fls_pose(&self) -> Transform {
        let rov = self.rov_pose();
        let nose = rov.transform_point(Vec3::new(0.65, 0.0, 0.0));
        Transform::new(nose, y_up(rov.rotation) * Quat::from_rotation_y(PITCH))
    }

    /// Upper-quartile level of the fan cells nearer than the seabed and of the seabed band.
    fn levels(&self, image: &SonarImage) -> (f64, f64) {
        let first_bottom = HEIGHT / (PITCH + 0.5 * self.fls.spec().fov[1]).sin();
        let quartile = |lo: f64, hi: f64| {
            let mut levels: Vec<f64> = (0..image.beams)
                .flat_map(|beam| (0..image.bins).map(move |bin| (beam, bin)))
                .filter(|&(_, bin)| (lo..hi).contains(&image.range(bin)))
                .map(|(beam, bin)| image.level_db(beam, bin))
                .collect();
            levels.sort_by(f64::total_cmp);
            levels[3 * levels.len() / 4]
        };
        (
            quartile(0.5, 0.85 * first_bottom),
            quartile(first_bottom + 1.0, first_bottom + 6.0),
        )
    }
}

/// Fan view of `image`: apex at the bottom centre, range up, colour over `range` dB.
fn fan(image: &SonarImage, lo: f64, hi: f64) -> Panel {
    let reach = image.range(image.bins - 1);
    let half = image.bearings[0].abs() + 0.5 * (image.bearings[0] - image.bearings[1]).abs();
    let width = 2.0 * reach * half.sin();
    let mut values = vec![f64::NAN; FAN_W * FAN_H];
    let beam_width = (image.bearings[0] - image.bearings[1]).abs();
    for py in 0..FAN_H {
        for px in 0..FAN_W {
            let x = (px as f64 + 0.5) / FAN_W as f64 * width - 0.5 * width;
            let y = (FAN_H as f64 - py as f64 - 0.5) / FAN_H as f64 * reach;
            let (r, bearing) = (x.hypot(y), (-x).atan2(y));
            if r < image.start || r > reach || bearing.abs() > half {
                continue;
            }
            let beam = (((image.bearings[0] - bearing) / beam_width).round() as usize)
                .min(image.beams - 1);
            let bin = (((r - image.start) / image.step).round() as usize).min(image.bins - 1);
            values[py * FAN_W + px] = image.level_db(beam, bin);
        }
    }
    Panel::scalar(
        "forward-looking sonar, 900 kHz, 20 m",
        FAN_W,
        FAN_H,
        &values,
        (lo, hi),
        copper,
    )
}

/// Black through copper to pale yellow.
fn copper(t: f64) -> Color32 {
    if t < 0.6 {
        palette::mix(Color32::BLACK, palette::BRICK, t / 0.6)
    } else {
        palette::mix(palette::BRICK, palette::IVORY, (t - 0.6) / 0.4)
    }
}

impl Scene for SonarSurvey {
    fn step(&mut self, dt: f64) -> Result<()> {
        self.world.step(dt)?;
        rigid::glide(&mut self.world, self.rov, dt)?;
        let mount = self.world.scene.body_index(self.rov).ok_or("missing rov")?;
        let fls_pose = self.fls_pose();
        let rov = self.rov_pose();
        let mut query = RigidRays {
            scene: &self.world.scene,
            caster: &mut self.caster,
        };
        let (image, _) = self.fls.ping(&mut query, fls_pose, mount, &self.surfaces)?;
        let vehicle = Transform::new(rov.position - Vec3::Y * 0.35, y_up(rov.rotation));
        self.sidescan
            .ping(&mut query, vehicle, mount, &self.surfaces)?;
        if self.sidescan.waterfall.len() > WATERFALL {
            self.sidescan.waterfall.remove(0);
        }
        let (water, seabed) = self.levels(&image);
        self.water_column = self.water_column.max(water);
        self.seabed = self.seabed.min(seabed);
        self.image = Some(image);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.cuboid(
            Transform::from_translation(Vec3::new(14.0, 0.0, 0.0)),
            Vec3::new(20.0, 0.01, 10.0),
            palette::SAND,
        );
        let colours = &self.colours;
        rigid::draw_colliders(&self.world, canvas, |body| {
            colours.iter().find(|c| c.0 == body).map(|c| c.1)
        });
        let pose = self.fls_pose();
        let spec = self.fls.spec();
        let edges: Vec<Vec3> = (0..=16)
            .map(|k| {
                let a = (k as f64 / 16.0 - 0.5) * spec.fov[0];
                pose.transform_point(Vec3::new(a.cos(), a.sin(), 0.0) * spec.max_range)
            })
            .collect();
        canvas.polyline(&edges, 0.03, palette::TEAL);
        canvas.polyline(&[pose.position, edges[0]], 0.02, palette::TEAL);
        canvas.polyline(&[pose.position, edges[16]], 0.02, palette::TEAL);
        if let Some(image) = &self.image {
            canvas.panel(fan(image, 60.0, 130.0));
        }
        let lines = &self.sidescan.waterfall;
        let bins = lines.first().map_or(0, |l| l.port.len());
        if bins > 0 {
            let mut values = vec![f64::NAN; 2 * bins * WATERFALL];
            for (row, line) in lines.iter().rev().enumerate() {
                for b in 0..bins {
                    values[row * 2 * bins + (bins - 1 - b)] = line.port[b];
                    values[row * 2 * bins + bins + b] = line.starboard[b];
                }
            }
            canvas.panel(Panel::scalar(
                "side-scan waterfall, port left, starboard right, newest top",
                2 * bins,
                WATERFALL,
                &values,
                (60.0, 130.0),
                copper,
            ));
        }
        canvas.text(format!(
            "sea {:.0} m/s (Mackenzie), absorption {:.0} dB/km at 900 kHz",
            Medium::SEA.speed(),
            1e3 * Medium::SEA.absorption(spec.frequency)
        ));
        canvas.text(format!(
            "water column {:.0} dB, seabed {:.0} dB",
            self.water_column, self.seabed
        ));
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![Check::at_least(
            "seabed over water column",
            self.seabed - self.water_column,
            20.0,
            "dB",
        )]
    }
}
