use super::soft_field_ruts::reference;
use crate::harness::field::{FieldSkin, Soil, chance};
use crate::harness::prelude::*;
use crate::harness::sheet::{Area, Axes, Sheet};
use crate::harness::tracked::{self, Tracked, TrackedSpec};
use crate::render::draw::Camera;
use molla_sim::runtime::{ColliderDesc, ColliderHandle};
use molla_solvers::soil::{Reshape, SoilBelt, SoilFootprint, SoilForces};
use molla_solvers::tracked::TrackedInput;
use molla_terrain::{Field, Ground, Layer, Slope, Surface};
use molla_vehicle::Gear;
use molla_vehicle::soil::BekkerSoil;
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "field_two_passes",
    about: "A 9 tonne tracked tractor drives a loop over freshly tilled soil and then runs in its own ruts again.",
    look_for: "the belts sink into tilled soil and leave ruts with loose shoulders that stay for the whole film. The tractor turns at the end of the field, comes back beside its first lane, turns again and drives into its first ruts, which get deeper. The panel shows the same cut through both ruts after the first and the second pass.",
    view: View::Fixed(camera([0.0, BED, TURN], 9.0, 2.5, 0.42)),
    seconds: 36.0,
    limits: Limits {
        budget: 900.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

/// Simulated seconds in one second of the film.
const PACE: f64 = 3.0;
/// Height of the soil bed over the studio floor (m).
const BED: f64 = 0.3;
const SPACING: f64 = 0.05;
const ORIGIN: [f64; 2] = [-9.0, -10.0];
const COLUMNS: [usize; 2] = [960, 400];
const BELT_WIDTH: f64 = 0.45;
const IDLER: f64 = 0.3;
const LOWER: f64 = 2.0;
const DRIVE: f64 = 3.0;
const THROTTLE: f64 = 0.8;
/// Half the distance between the two lanes, and the ends of their straights (m).
const TURN: f64 = 3.5;
const STRAIGHT: [f64; 2] = [0.0, 22.0];
/// Way along the loop after which the tractor stops.
const COURSE: f64 = 2.0 * (22.0 + PI * TURN) + 18.0;
/// Place of the cut through the ruts of the first lane.
const POST: f64 = 9.0;
/// Way of the tractor's middle past the post at which a cut is taken.
const BEHIND: f64 = 4.0;
const CUT: f64 = 2.2;

/// Stretch of the first lane over which the depth of the ruts is averaged.
const MEASURED: [f64; 2] = [5.0, 15.0];
/// Film time (s), yaw, pitch, distance, and how far the view has gone from the tractor to the
/// middle of the field.
const SHOTS: [[f64; 5]; 8] = [
    [0.0, 2.5, 0.42, 9.0, 0.0],
    [7.0, 2.9, 0.4, 8.5, 0.0],
    [12.0, 3.5, 0.75, 14.0, 0.0],
    [19.0, 3.8, 0.5, 11.0, 0.0],
    [23.0, 4.0, 0.6, 12.0, 0.0],
    [25.5, 4.35, 0.3, 7.5, 0.0],
    [29.0, 4.3, 0.3, 7.5, 0.0],
    [34.5, 3.9, 0.62, 30.0, 1.0],
];
const SOIL: Soil = Soil {
    given: Color32::from_rgb(158, 104, 70),
    loose: Color32::from_rgb(222, 164, 104),
    pressed: Color32::from_rgb(88, 54, 44),
};

struct Passes {
    world: RigidWorld,
    tractor: Tracked,
    soil: SoilForces,
    pads: [ColliderHandle; 2],
    time: f64,
    /// Way along the loop.
    way: f64,
    given: u64,
    /// Heights of the cut before, after the first and after the second pass.
    cuts: Vec<Vec<f64>>,
    /// Mean depth of the middle of both ruts after each pass.
    depths: Vec<f64>,
    /// Mean height of the four shoulders after the first pass.
    shoulder: f64,
    /// Largest change of the cut between the two passes.
    drift: Option<f64>,
    lowest_up: f64,
    farthest_off: f64,
    skin: FieldSkin,
}

/// Soil tilled the day before: the first pass of a light tractor (37.5 kPa under the tyres)
/// leaves a rut of 77 mm (Tolon-Becerra et al. 2012).
fn tilled() -> BekkerSoil {
    BekkerSoil {
        k_c: 0.0,
        k_phi: 37.5e3 / 0.077_f64.powf(0.8),
        ..BekkerSoil::loam()
    }
}

/// Gentle waves of a field and the clods that the tiller has left on it.
fn surface() -> Surface {
    let spacing = 0.1;
    let size = [481, 201];
    let heights = (0..size[0] * size[1])
        .map(|c| {
            let (i, k) = (c % size[0], c / size[0]);
            let (x, z) = (spacing * i as f64, spacing * k as f64);
            let wave = 0.014 * (0.46 * x + 0.9).sin() * (0.62 * z).cos()
                + 0.009 * (1.22 * x - 0.88 * z).sin();
            let patch = 0.6 + 0.4 * (0.9 * x + (1.7 * z).sin()).sin() * (1.3 * z).cos();
            BED + wave + 0.026 * patch * chance(i as i64, k as i64).powi(2)
        })
        .collect();
    Surface::Coarse {
        origin: ORIGIN,
        spacing,
        size,
        heights,
    }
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

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    let spec = TrackedSpec {
        chassis_mass: 9000.0,
        ..Default::default()
    };
    let start = Vec3::new(STRAIGHT[0], BED + 0.03, TURN);
    let tractor = tracked::build(&mut world, spec.clone(), start, Gear::Forward(2))?;
    let ground = Ground {
        surface: surface(),
        layers: vec![Layer {
            thickness: 0.6,
            density: 1250.0,
            loose_density: 1000.0,
            kind: 0,
        }],
    };
    let mut soil = SoilForces::on(tilled(), Field::new(ORIGIN, SPACING, COLUMNS, ground)?)?;
    soil.set_reshape(Reshape {
        pushed: 0.6,
        slope: Some(Slope {
            angle: 30.0_f64.to_radians(),
            wall: 0.5,
        }),
        passes: Some(5.6),
    })?;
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
                    Quat::from_rotation_x(0.5 * PI),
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
    let mut scene = Passes {
        given: soil.field().total(),
        world,
        tractor,
        soil,
        pads: [pads[0], pads[1]],
        time: 0.0,
        way: 0.0,
        cuts: Vec::new(),
        depths: Vec::new(),
        shoulder: f64::NAN,
        drift: None,
        lowest_up: 1.0,
        farthest_off: 0.0,
        skin: FieldSkin::default(),
    };
    let cut = scene.cut();
    scene.cuts.push(cut);
    Ok(Box::new(scene))
}

/// Point of the loop after a way `s`: out along +x, left turn, back, left turn.
fn course(s: f64) -> Vec3 {
    let [a, b] = STRAIGHT;
    let (line, arc) = (b - a, PI * TURN);
    let s = s.rem_euclid(2.0 * (line + arc));
    let [x, z] = if s < line {
        [a + s, TURN]
    } else if s < line + arc {
        let t = (s - line) / TURN;
        [b + TURN * t.sin(), TURN * t.cos()]
    } else if s < 2.0 * line + arc {
        [b - (s - line - arc), -TURN]
    } else {
        let t = (s - 2.0 * line - arc) / TURN;
        [a - TURN * t.sin(), -TURN * t.cos()]
    };
    Vec3::new(x, 0.0, z)
}

/// Values of [`SHOTS`] at a film time, on monotone cubics (Fritsch and Carlson 1980): the camera
/// neither stops at a row nor swings past it. The distance changes by its share per second.
fn shot(t: f64) -> [f64; 5] {
    let last = SHOTS.len() - 1;
    let t = t.clamp(SHOTS[0][0], SHOTS[last][0]);
    let n = SHOTS[1..last].iter().filter(|s| s[0] <= t).count();
    let row = |n: usize| {
        let [time, yaw, pitch, distance, away] = SHOTS[n];
        [time, yaw, pitch, distance.ln(), away]
    };
    let mut out = std::array::from_fn(|q| {
        let rise = |n: usize| (row(n + 1)[q] - row(n)[q]) / (SHOTS[n + 1][0] - SHOTS[n][0]);
        let slope = |n: usize| {
            if n == 0 || n == last || rise(n - 1) * rise(n) <= 0.0 {
                0.0
            } else {
                2.0 / (1.0 / rise(n - 1) + 1.0 / rise(n))
            }
        };
        let (a, b) = (row(n), row(n + 1));
        let wide = b[0] - a[0];
        let u = (t - a[0]) / wide;
        let (v, w) = (u * u * (3.0 - 2.0 * u), u * (1.0 - u));
        a[q] + (b[q] - a[q]) * v + wide * w * (slope(n) * (1.0 - u) - slope(n + 1) * u)
    });
    out[3] = f64::exp(out[3]);
    out
}

impl Passes {
    fn input(&self) -> TrackedInput {
        if self.time < DRIVE || self.way > COURSE {
            return TrackedInput::default();
        }
        const AHEAD: f64 = 2.2;
        let pose = self.tractor.pose(&self.world);
        let aim = course(self.way + AHEAD) - pose.position;
        let left = aim.dot(pose.rotation * -Vec3::Z);
        let speed = self.tractor.planar(&self.world)[0].max(0.2);
        let bend = 2.0 * left / (AHEAD * AHEAD);
        let spec = &self.tractor.spec;
        TrackedInput {
            throttle: THROTTLE,
            turn: 1.5 * bend * speed * spec.tread / spec.pitch_radius,
        }
    }

    /// Follows the loop to the point nearest to the tractor.
    fn advance(&mut self) {
        let at = self.tractor.pose(&self.world).position.with_y(0.0);
        let off = |s: f64| (course(s) - at).length();
        while off(self.way + 0.02) < off(self.way) {
            self.way += 0.02;
        }
        self.farthest_off = self.farthest_off.max(off(self.way));
        let lap = 2.0 * (STRAIGHT[1] - STRAIGHT[0] + PI * TURN);
        let due = POST - STRAIGHT[0] + BEHIND + lap * (self.cuts.len() as f64 - 1.0);
        if self.cuts.len() < 3 && self.way > due {
            let cut = self.cut();
            self.cuts.push(cut);
        }
        let through = MEASURED[1] - STRAIGHT[0] + 2.0 + lap * self.depths.len() as f64;
        if self.depths.len() < 2 && self.way > through {
            self.depths.push(self.depth());
            if self.depths.len() == 1 {
                self.shoulder = self.shoulders();
            }
        }
        if self.drift.is_none() && self.way > lap + POST - STRAIGHT[0] - BEHIND {
            let now = self.cut();
            let change = now.iter().zip(&self.cuts[1]).map(|(a, b)| (a - b).abs());
            self.drift = Some(change.fold(0.0, f64::max));
        }
    }

    /// Depth of the firm soil in the middle of both ruts, averaged along the first lane.
    fn depth(&self) -> f64 {
        let field = self.soil.field();
        let half = 0.5 * self.tractor.spec.tread;
        let along = (MEASURED[0] / SPACING) as usize..(MEASURED[1] / SPACING) as usize;
        let depths: Vec<f64> = along
            .flat_map(|i| [-half, half].map(|z| (i as f64 * SPACING, TURN + z)))
            .filter_map(|(x, z)| field.nearest(x, z))
            .map(|c| field.given(c) - field.surface(c) + field.cover(c))
            .collect();
        depths.iter().sum::<f64>() / depths.len() as f64
    }

    /// Mean height of the shoulders on both sides of both ruts along the first lane.
    fn shoulders(&self) -> f64 {
        let field = self.soil.field();
        let half = 0.5 * self.tractor.spec.tread;
        let along = (MEASURED[0] / SPACING) as usize..(MEASURED[1] / SPACING) as usize;
        let count = 4 * along.len();
        let side = |x: f64, middle: f64, way: f64| {
            (0..14)
                .filter_map(|n| field.nearest(x, middle + way * n as f64 * SPACING))
                .map(|c| field.surface(c) - field.given(c))
                .fold(0.0, f64::max)
        };
        let sum: f64 = along
            .flat_map(|i| {
                let x = i as f64 * SPACING;
                [(-half, -1.0), (-half, 1.0), (half, -1.0), (half, 1.0)]
                    .map(|(z, way)| side(x, TURN + z, way))
            })
            .sum();
        sum / count as f64
    }

    /// Steepest slope of loose soil away from the tractor, degrees.
    fn steepest(&self) -> f64 {
        let field = self.soil.field();
        let at = self.tractor.pose(&self.world).position;
        let around = (-1..=1).flat_map(|di| (-1..=1).map(move |dk| (di, dk)));
        let mut worst = 0.0_f64;
        for tile in field.changed(0).1 {
            let [is, ks] = field.tile_columns(tile);
            for (i, k) in ks.flat_map(|k| is.clone().map(move |i| (i, k))) {
                let Some(c) = field.column(i, k).filter(|&c| field.cover(c) > 0.0) else {
                    continue;
                };
                let [x, z] = field.position(c);
                if (x - at.x).hypot(z - at.z) < 3.0 {
                    continue;
                }
                let firm = field.surface(c) - field.cover(c);
                for (di, dk) in around.clone().filter(|&d| d != (0, 0)) {
                    let (i, k) = (i.checked_add_signed(di), k.checked_add_signed(dk));
                    let Some(low) = i.zip(k).and_then(|(i, k)| field.column(i, k)) else {
                        continue;
                    };
                    let drop = field.surface(c) - field.surface(low).max(firm);
                    let away = SPACING * (di as f64).hypot(dk as f64);
                    worst = worst.max((drop / away).atan().to_degrees());
                }
            }
        }
        worst
    }

    fn camera(&self) -> Camera {
        let t = self.time / PACE;
        let [_, yaw, pitch, distance, away] = shot(t);
        let near = self.tractor.pose(&self.world).position.with_y(BED + 0.3);
        let middle = Vec3::new(0.5 * (STRAIGHT[0] + STRAIGHT[1]), BED, 0.0);
        Camera {
            yaw,
            pitch,
            distance,
            target: near.lerp(middle, away),
        }
    }

    /// Heights across the first lane at the post, from the ground as it was given.
    fn cut(&self) -> Vec<f64> {
        let n = (CUT / SPACING) as i64;
        let field = self.soil.field();
        (-n..=n)
            .filter_map(|j| field.nearest(POST, TURN + j as f64 * SPACING))
            .map(|c| field.surface(c) - field.given(c))
            .collect()
    }

    /// Greatest depth and height of a cut.
    fn rut(&self, cut: usize) -> Option<[f64; 2]> {
        let cut = self.cuts.get(cut)?.iter().copied();
        Some([
            -cut.clone().fold(f64::MAX, f64::min),
            cut.fold(f64::MIN, f64::max),
        ])
    }

    /// Steel edge around the bed of soil.
    fn draw_tray(&self, canvas: &mut Canvas) {
        let [nx, nz] = self.soil.field().size();
        let far = [nx, nz].map(|n| (n - 1) as f64 * SPACING);
        let middle = [ORIGIN[0] + 0.5 * far[0], ORIGIN[1] + 0.5 * far[1]];
        for side in [-1.0, 1.0] {
            let (hx, hz) = (0.5 * far[0], 0.5 * far[1]);
            canvas.cuboid(
                Transform::from_translation(Vec3::new(
                    middle[0],
                    0.5 * BED,
                    middle[1] + side * (hz + 0.06),
                )),
                Vec3::new(hx + 0.12, 0.5 * BED + 0.05, 0.06),
                palette::STEEL,
            );
            canvas.cuboid(
                Transform::from_translation(Vec3::new(
                    middle[0] + side * (hx + 0.06),
                    0.5 * BED,
                    middle[1],
                )),
                Vec3::new(0.06, 0.5 * BED + 0.05, hz),
                palette::STEEL,
            );
        }
    }

    /// The machine with an exhaust, weights in front and a hitch behind.
    fn draw_tractor(&self, canvas: &mut Canvas) {
        self.tractor.draw_bare(&self.world, canvas, palette::LIME);
        let pose = self.tractor.pose(&self.world);
        let at = |x, y, z| pose.compose(&Transform::from_translation(Vec3::new(x, y, z)));
        canvas.cuboid(
            at(1.55, 0.05, 0.0),
            Vec3::new(0.16, 0.22, 0.45),
            palette::CORAL,
        );
        canvas.cuboid(
            at(-1.6, -0.25, 0.0),
            Vec3::new(0.25, 0.05, 0.3),
            palette::STEEL,
        );
        for z in [-0.45, 0.45] {
            canvas.cuboid(
                at(1.42, 0.38, z),
                Vec3::new(0.02, 0.06, 0.12),
                palette::AMBER,
            );
        }
        let pipe = |y| pose.transform_point(Vec3::new(0.75, y, 0.42));
        canvas.cylinder(pipe(0.5), pipe(1.25), 0.05, palette::GRAPHITE);
    }

    fn panel(&self) -> Panel {
        let mut sheet = Sheet::default().with_letters(24.0);
        let area = Area(110, 130, 760, 560);
        let axes = Axes {
            x: (-CUT, CUT),
            y: (-160.0, 120.0),
            x_ticks: &[-2.0, -1.0, 0.0, 1.0, 2.0],
            y_ticks: &[-150.0, -100.0, -50.0, 0.0, 50.0, 100.0],
        };
        let map = sheet.axes(area, &axes);
        sheet.text(
            110,
            40,
            "Both ruts, mm above the old ground",
            palette::GRAPHITE,
        );
        sheet.text(400, 735, "across the lane, m", palette::GRAPHITE);
        let names = ["old ground", "first pass", "second pass"];
        let colours = [palette::STEEL, palette::CORAL, palette::TEAL];
        for (n, (cut, colour)) in self.cuts.iter().zip(colours).enumerate() {
            let points = cut
                .iter()
                .enumerate()
                .map(|(j, y)| (-CUT + j as f64 * SPACING, 1e3 * y));
            sheet.curve(area, &map, points, 4.0, colour);
            sheet.text(130, 790 + 42 * n, names[n], colour);
            if let Some([deep, high]) = self.rut(n).filter(|_| n > 0) {
                let words = format!("{:3.0} mm deep  {:3.0} mm high", 1e3 * deep, 1e3 * high);
                sheet.text(420, 790 + 42 * n, words, colour);
            }
        }
        sheet.into_panel("The soil remembers")
    }
}

impl Scene for Passes {
    fn step(&mut self, dt: f64) -> Result<()> {
        let steps = (PACE * dt * 60.0).ceil().max(1.0);
        let h = PACE * dt / steps;
        let chassis = self
            .world
            .scene
            .body_index(self.tractor.chassis)
            .ok_or("missing chassis")?
            .index();
        let weight = self.tractor.spec.weight();
        for _ in 0..steps as usize {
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
            self.advance();
            let up = self.tractor.pose(&self.world).rotation * Vec3::Y;
            self.lowest_up = self.lowest_up.min(up.y);
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        canvas.tile = Some(tile::VEHICLE);
        let view = self.camera();
        canvas.camera = Some(view);
        let field = self.soil.field();
        canvas.ground(|canvas| {
            self.skin.draw(field, canvas, view.target, SOIL);
            self.draw_tray(canvas);
        });
        canvas.hero(|canvas| self.draw_tractor(canvas));
        let sinkage = self
            .pads
            .map(|p| self.soil.sample(p).map_or(0.0, |s| 1e3 * s.mean_sinkage));
        canvas.side = Some(0.38);
        canvas.panel_with(|| self.panel());
        let speed = self.tractor.planar(&self.world)[0].max(0.0);
        canvas.text(format!("{speed:4.2} m/s   shown {PACE:.0} times faster"));
        canvas.text(format!(
            "belts {:3.0} and {:3.0} mm deep",
            sinkage[0], sinkage[1]
        ));
        let lost = self.given as i64 - field.total() as i64;
        canvas.text(format!(
            "soil lost {:.0} g",
            1e3 * lost as f64 * molla_terrain::UNIT_MASS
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

    /// The shoulders are compared with the same rut worked out on its cross-section alone, by a
    /// separate script: 0.67 of the depth for ruts of 90 to 120 mm.
    fn checks(&self) -> Vec<Check> {
        let depth = |n: usize| self.depths.get(n).copied().unwrap_or(f64::NAN);
        let shoulder = self.shoulder / depth(0);
        let drift = 1e3 * self.drift.unwrap_or(f64::NAN);
        let spec = &self.tractor.spec;
        let soil = self.soil.soil;
        let rear = reference(&soil, spec.length, 0.5 * spec.weight())[2];
        let rear = rear - soil.pressure(rear, BELT_WIDTH) / soil.elastic_stiffness;
        let lost = self.given.abs_diff(self.soil.field().total()) as f64;
        vec![
            Check::at_most("units of soil lost", lost, 0.0, ""),
            Check::at_least(
                "first rut / rear of a trimmed belt",
                depth(0) / rear,
                0.97,
                "",
            ),
            Check::at_most(
                "first rut / rear of a trimmed belt (upper)",
                depth(0) / rear,
                1.03,
                "",
            ),
            Check::at_most("change of the rut between the passes", drift, 0.1, "mm"),
            Check::at_most("steepest loose soil", self.steepest(), 30.5, "degrees"),
            Check::at_least("second rut / first", depth(1) / depth(0), 1.05, ""),
            Check::at_most("second rut / first (upper)", depth(1) / depth(0), 1.25, ""),
            Check::at_least("shoulder / rut after one pass", shoulder, 0.57, ""),
            Check::at_most("shoulder / rut (upper)", shoulder, 0.77, ""),
            Check::at_most(
                "memory of the field",
                self.soil.field().bytes() as f64 * 1e-6,
                60.0,
                "MB",
            ),
            Check::at_most("way off the course", self.farthest_off, 0.5, "m"),
            Check::at_least("lowest chassis up.y", self.lowest_up, 0.95, ""),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_camera_passes_every_row_and_never_jumps() {
        for row in SHOTS {
            for (a, b) in shot(row[0]).iter().zip(row) {
                assert!((a - b).abs() < 1e-9);
            }
        }
        let frames: Vec<[f64; 5]> = (0..1080).map(|n| shot(n as f64 / 30.0)).collect();
        for three in frames.windows(3) {
            let [a, b, c] = [0, 1, 2].map(|n| {
                let [_, yaw, pitch, distance, away] = three[n];
                [yaw, pitch, distance.ln(), away]
            });
            for (q, most) in [0.01, 0.01, 0.02, 0.02].into_iter().enumerate() {
                assert!((b[q] - a[q]).abs() < most);
                assert!((c[q] - 2.0 * b[q] + a[q]).abs() < 0.001);
            }
        }
    }
}
