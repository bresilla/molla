use super::props::{sand_bed, survey_vehicle, wreck};
use super::solids::{Shape, Solid, nearest};
use crate::harness::prelude::*;
use crate::harness::tone;
use molla_sensors::echo::{EchoSurfaces, MaterialClass, Medium};
use molla_sensors::sonar::{ImagingSonar, ImagingSonarSpec, SideScan, SonarImage};
use molla_sensors::{CpuRaycaster, RigidRays};
use molla_sim::runtime::{BodyDesc, BodyKind, ColliderDesc};
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "sonar_survey",
    about: "An underwater robot maps a seabed with rocks, a pipe and a wreck, using sound.",
    look_for: "in the upper picture, bright echoes from the faces turned to the sonar with black shadows behind them, from the rocks, the pipe and at the end the wreck; close to the vehicle it is dark, because there is only water; the lower picture scrolls the seabed past, with the rocks bright on their near side and black behind, and the pipe crossing at the end; its black middle band is the water below the vehicle.",
    view: View::Orbit {
        start: camera([9.0, 0.5, 0.0], 30.0, -0.75, 0.6),
        rate: 0.01,
    },
    seconds: 16.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const HEIGHT: f64 = 3.0;
const SPEED: f64 = 1.0;
const PITCH: f64 = 0.35;
const FAN_W: usize = 400;
const FAN_H: usize = 220;
const WATERFALL: usize = 236;
/// Elevations traced per beam, and cells on each side of the ship's near side that are looked at.
const ROWS: usize = 160;
const AROUND: usize = 15;

/// Echo power and cell count summed over beams and pings.
#[derive(Clone, Copy, Default)]
struct Level(f64, usize);

impl Level {
    fn add(&mut self, power: f64) {
        self.0 += power;
        self.1 += 1;
    }

    fn db(&self) -> f64 {
        10.0 * (self.0 / self.1.max(1) as f64).max(1e-300).log10()
    }
}

/// Echoes around the ship: by cells from its near side, on the sand before it and in its shadow.
#[derive(Default)]
struct Outline {
    edge: [Level; 2 * AROUND + 1],
    sand: Level,
    shadow: Level,
}

impl Outline {
    /// Offset of the brightest cell from the ship's near side (cells) and its level (dB).
    fn brightest(&self) -> (i32, f64) {
        (0..self.edge.len())
            .map(|k| (k as i32 - AROUND as i32, self.edge[k].db()))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or_default()
    }
}

fn solid(pose: Transform, shape: Shape) -> Solid {
    Solid {
        body: None,
        shape_id: 0,
        pose,
        shape,
    }
}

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
    ship: Vec<Solid>,
    clutter: Vec<Solid>,
    outline: Outline,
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
    let mut clutter = Vec::new();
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
        colours.push((rock, palette::VIOLET));
        let pose = Transform::from_translation(Vec3::new(x, 0.3 * r, z));
        clutter.push(solid(pose, Shape::Ball(r)));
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
    let pose = Transform::new(Vec3::new(15.0, 0.3, 0.0), Quat::from_rotation_x(0.5 * PI));
    clutter.push(solid(pose, Shape::Cylinder(0.35, 12.0)));
    let ship = Transform::new(Vec3::new(26.0, 0.0, -4.0), Quat::from_rotation_y(0.6));
    let parts = wreck(ship).map(|(half, pose)| solid(pose, Shape::Box(half)));
    for (half_extents, pose) in wreck(ship) {
        let part = fixed_shape(
            &mut world,
            &mut surfaces,
            pose,
            ColliderGeometry::Cuboid { half_extents },
            MaterialClass::Metal,
            frequency,
        )?;
        colours.push((part, palette::CORAL));
    }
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
        ship: parts.to_vec(),
        clutter,
        outline: Outline::default(),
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

    /// Adds the cells of every beam that looks at the ship and at nothing else but sand, at the
    /// distances where closed-form rays put the ship and the sand its shadow leaves out.
    fn outline(&mut self, image: &SonarImage) {
        let pose = self.fls_pose();
        let spec = self.fls.spec();
        let first_bottom = HEIGHT / (PITCH + 0.5 * spec.fov[1]).sin();
        let hit = |solids: &[Solid], d: Vec3| {
            nearest(solids, pose.position, d).map_or(f64::INFINITY, |h| h.0)
        };
        for (beam, bearing) in image.bearings.iter().enumerate() {
            let (mut near, mut far, mut behind) = (f64::INFINITY, 0.0f64, f64::INFINITY);
            let mut clear = true;
            for row in 0..ROWS {
                let elevation = ((row as f64 + 0.5) / ROWS as f64 - 0.5) * spec.fov[1];
                let (se, ce) = elevation.sin_cos();
                let d = pose.rotation * Vec3::new(ce * bearing.cos(), ce * bearing.sin(), se);
                let sand = -pose.position.y / d.y;
                let ship = hit(&self.ship, d);
                clear &= hit(&self.clutter, d) > ship.min(sand);
                if ship < sand {
                    near = near.min(ship);
                    far = far.max(ship);
                } else if far > 0.0 {
                    behind = behind.min(sand);
                }
            }
            if !clear || far == 0.0 || near - 2.0 < first_bottom {
                continue;
            }
            let end = behind.min(image.range(image.bins - 1));
            let shade = (0.75 * far + 0.25 * end, 0.25 * far + 0.75 * end);
            for bin in 0..image.bins {
                let (range, power) = (image.range(bin), image.intensity(beam, bin));
                let cell = ((range - near) / image.step).round() as i64 + AROUND as i64;
                if let Some(level) = usize::try_from(cell)
                    .ok()
                    .and_then(|k| self.outline.edge.get_mut(k))
                {
                    level.add(power);
                }
                if (near - 2.0..near - 0.5).contains(&range) {
                    self.outline.sand.add(power);
                }
                if (shade.0..shade.1).contains(&range) {
                    self.outline.shadow.add(power);
                }
            }
        }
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

/// Panel of echo levels in decibels, black to pale copper, pale where the sonar does not look.
fn echoes(title: &str, width: usize, height: usize, values: &[f64], range: (f64, f64)) -> Panel {
    let mut panel = Panel::scalar(title, width, height, values, range, copper);
    for (pixel, value) in panel.pixels.iter_mut().zip(values) {
        if value.is_nan() {
            *pixel = tone::GROUND;
        }
    }
    panel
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
    echoes(
        "sonar looking ahead, 20 m: echoes bright, shadows black",
        FAN_W,
        FAN_H,
        &values,
        (lo, hi),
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
        self.outline(&image);
        self.image = Some(image);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.ground(|canvas| sand_bed(canvas, Vec3::X * 14.0, (20.0, 12.6), palette::SAND));
        let colours = &self.colours;
        rigid::draw_colliders(&self.world, canvas, |body| {
            colours.iter().find(|c| c.0 == body).map(|c| c.1)
        });
        survey_vehicle(canvas, self.rov_pose());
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
            canvas.panel(echoes(
                "sonar looking left and right, newest line on top",
                2 * bins,
                WATERFALL,
                &values,
                (60.0, 130.0),
            ));
        }
        canvas.text(format!("height over the seabed  {HEIGHT:.1} m"));
        canvas.text(format!(
            "sound travels at        {:.0} m/s",
            Medium::SEA.speed()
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
        let (offset, edge) = self.outline.brightest();
        let sand = self.outline.sand.db();
        vec![
            Check::at_least(
                "seabed over water column",
                self.seabed - self.water_column,
                20.0,
                "dB",
            ),
            Check::at_least(
                "cells looked at around the ship",
                self.outline.shadow.1 as f64,
                1e4,
                "",
            ),
            Check::at_most(
                "ship's brightest edge off its near side",
                f64::from(offset.abs()),
                2.0,
                "cells",
            ),
            Check::at_least("ship's edge over the sand", edge - sand, 3.0, "dB"),
            Check::at_most(
                "shadow behind the ship",
                self.outline.shadow.db() - sand,
                -12.0,
                "dB over sand",
            ),
        ]
    }
}
