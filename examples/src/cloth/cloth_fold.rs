use crate::harness::prelude::*;
use crate::render::draw::Camera;
use molla_core::{BodyId, WorldId};
use molla_sim::{
    ClothGrid, ClothMaterial, Contacts, Control, Model, ModelBuilder, SoftSurface, State,
    soft_crossings,
};
use molla_solvers::{Solver, VbdSolver};

pub const SPEC: Spec = Spec {
    name: "cloth_fold",
    about: "Two cotton ribbons lowered onto the floor fold into piles, one with self-collision and one without",
    look_for: "both ribbons buckle where they reach the floor and fold over; from 2 s the camera closes in from the side on the left pile, whose layers stay about a margin apart and never pass through each other, then on the right one, whose layers pass through each other: triangles an edge crosses turn lime and the HUD counts the crossings, and its pile stays lower; the HUD shows when each ribbon first crosses itself and how high the bottom half of each piles up. Each ribbon is 2 m by 25 cm on a 2.5 cm grid of 11 by 81 nodes, lowered by its top edge at 0.4 m/s at steps of 1/240 s. Cotton at 150 g/m2 with an 825 N/m membrane, Poisson 0.35 and bending 8.3e-6 N m: values taken from the ZOZO solver, which names Gan, Ly and Steven 1991; we could not find that paper ourselves. A strict 5% stretch cap is held inside the solve, and a drag of 0.3 per second stands for the air. VBD pairs the left ribbon with itself, vertex-triangle and edge-edge, wherever the two share no vertex, with a 1 cm margin; the right ribbon has self-collision off.",
    view: View::Orbit {
        start: camera([0.0, 0.25, 0.0], 2.6, 0.6, 0.45),
        rate: 0.05,
    },
    seconds: 12.0,
    limits: Limits {
        budget: 1200.0,
        ..Limits::DEFAULT
    },
    gpu: false,
    build,
};

/// Start and end of the move onto the left pile, then onto the right pile (s).
const SHOTS: [(f64, f64); 2] = [(1.6, 2.8), (6.4, 7.6)];
/// Distance, pitch and yaw off the ribbon's side of the close-ups.
const CLOSE: (f64, f64, f64) = (0.5, 0.3, 0.35);

const WIDTH: f64 = 0.25;
const LENGTH: f64 = 2.0;
const NODES: (u32, u32) = (11, 81);
const BOTTOM: f64 = 0.03;
const SPEED: f64 = 0.4;
const STOP: f64 = 0.2;
const MARGIN: f64 = 0.01;
const RADIUS: f64 = 0.004;
const OFFSET: f64 = 0.45;
const WAVE: (f64, f64) = (0.005, 0.3);
const DT: f64 = 1.0 / 240.0;
const AREAL_DENSITY: f64 = 0.15;
const THICKNESS: f64 = 4.0e-4;
const MEMBRANE: f64 = 825.0;
const BENDING: f64 = 8.3e-6;
const STRAIN_LIMIT: f64 = 0.05;
const AIR: f64 = 0.3;

/// One ribbon: its grid, its surface on its own with self-collision on, and what it did.
struct Ribbon {
    grid: ClothGrid,
    surface: SoftSurface,
    tris: Vec<[u32; 3]>,
    edges: Vec<[u32; 2]>,
    triangles: Vec<[usize; 3]>,
    edge_triangles: Vec<Vec<usize>>,
    crossings: Vec<(usize, usize)>,
    first_crossing: Option<f64>,
    crossing_frames: usize,
}

impl Ribbon {
    fn new(model: &Model, grid: ClothGrid) -> Result<Self> {
        let surface = model
            .soft_surfaces
            .iter()
            .find(|s| s.cloth_mesh_id == Some(grid.mesh))
            .ok_or("ribbon surface missing")?;
        let tri_span =
            surface.tri_offset as usize..(surface.tri_offset + surface.tri_count) as usize;
        let edge_span =
            surface.edge_offset as usize..(surface.edge_offset + surface.edge_count) as usize;
        let tris = model.soft_surface_tris[tri_span].to_vec();
        let edges = model.soft_surface_edges[edge_span].to_vec();
        let triangles = tris.iter().map(|t| t.map(|i| i as usize)).collect();
        let edge_triangles = edges
            .iter()
            .map(|e| {
                (0..tris.len())
                    .filter(|&t| tris[t].contains(&e[0]) && tris[t].contains(&e[1]))
                    .collect()
            })
            .collect();
        let mut surface = *surface;
        surface.tri_offset = 0;
        surface.edge_offset = 0;
        surface.self_collision = true;
        Ok(Self {
            grid,
            surface,
            tris,
            edges,
            triangles,
            edge_triangles,
            crossings: Vec::new(),
            first_crossing: None,
            crossing_frames: 0,
        })
    }

    /// Edges and triangles of the ribbon that cross at `q`.
    fn crossings(&self, q: &[Vec3]) -> Vec<(usize, usize)> {
        soft_crossings(
            q,
            std::slice::from_ref(&self.surface),
            &self.tris,
            &self.edges,
        )
    }

    /// Triangles crossed by an edge, and those either side of a crossing edge.
    fn tinted(&self) -> Vec<bool> {
        let mut tinted = vec![false; self.triangles.len()];
        for &(e, t) in &self.crossings {
            tinted[t] = true;
            for &side in &self.edge_triangles[e] {
                tinted[side] = true;
            }
        }
        tinted
    }

    /// Close-up of the bottom half from outside the ribbon's side, `side` -1 or 1 along x.
    fn close_up(&self, q: &[Vec3], side: f64) -> Camera {
        let bottom: Vec<Vec3> = (0..self.grid.ny / 2)
            .flat_map(|iy| (0..self.grid.nx).map(move |ix| (ix, iy)))
            .map(|(ix, iy)| q[self.grid.particle(ix, iy) as usize])
            .collect();
        let centre = bottom.iter().copied().sum::<Vec3>() / bottom.len() as f64;
        let (distance, pitch, yaw) = CLOSE;
        camera(
            [centre.x, 0.5 * self.pile(q), centre.z],
            distance,
            side * (std::f64::consts::FRAC_PI_2 - yaw),
            pitch,
        )
    }

    fn pins(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.grid.nx).map(|ix| self.grid.particle(ix, self.grid.ny - 1))
    }

    /// Highest particle of the bottom half of the ribbon.
    fn pile(&self, q: &[Vec3]) -> f64 {
        (0..self.grid.ny / 2)
            .flat_map(|iy| (0..self.grid.nx).map(move |ix| (ix, iy)))
            .map(|(ix, iy)| q[self.grid.particle(ix, iy) as usize].y)
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

struct ClothFold {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: VbdSolver,
    ribbons: [Ribbon; 2],
    time: f64,
}

/// Camera `a` moved toward `b` by the eased share of `(time - start) / (end - start)`.
fn blend(a: Camera, b: Camera, (start, end): (f64, f64), time: f64) -> Camera {
    let s = ((time - start) / (end - start)).clamp(0.0, 1.0);
    let s = s * s * (3.0 - 2.0 * s);
    let mix = |x: f64, y: f64| x + (y - x) * s;
    Camera {
        yaw: mix(a.yaw, b.yaw),
        pitch: mix(a.pitch, b.pitch),
        distance: mix(a.distance, b.distance),
        target: a.target + (b.target - a.target) * s,
    }
}

fn top(time: f64) -> (f64, f64) {
    let y = BOTTOM + LENGTH - SPEED * time;
    if y > STOP { (y, -SPEED) } else { (STOP, 0.0) }
}

fn build() -> Result<Box<dyn Scene>> {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(AIR);
    let material =
        ClothMaterial::neo_hookean(MEMBRANE / THICKNESS, 0.35, THICKNESS, AREAL_DENSITY)?
            .with_bending(BENDING)
            .with_max_stretch(STRAIN_LIMIT);
    let mut grids = Vec::new();
    for (x, self_collision) in [(-OFFSET, true), (OFFSET, false)] {
        let grid = b.add_cloth_sheet(
            Vec3::new(x - WIDTH / 2.0, BOTTOM, 0.0),
            Vec3::X * WIDTH,
            Vec3::Y * LENGTH,
            NODES.0,
            NODES.1,
            material,
            RADIUS,
            WorldId(0),
        )?;
        for ix in 0..grid.nx {
            b.pin_particle(grid.particle(ix, grid.ny - 1));
        }
        b.set_cloth_mesh_self_collision(grid.mesh.index(), self_collision);
        grids.push(grid);
    }
    let ground = b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)?;
    b.set_shape_material(ground, 0.6, 0.0)?;
    let model = b.build()?;
    let mut state = model.state()?;
    for p in state.particle_q.host_mut()? {
        p.z += WAVE.0 * (std::f64::consts::TAU * p.y / WAVE.1).sin();
    }
    let [left, right] = [grids[0], grids[1]];
    let ribbons = [Ribbon::new(&model, left)?, Ribbon::new(&model, right)?];
    Ok(Box::new(ClothFold {
        next: model.state()?,
        control: model.control(),
        contacts: Contacts::with_capacity(64),
        solver: VbdSolver::new_cpu()
            .with_iterations(10)
            .with_stretch_limit_sweeps(0)
            .with_contact_stiffness(1.0e3)
            .with_vt_contact_margin(MARGIN),
        state,
        model,
        ribbons,
        time: 0.0,
    }))
}

impl ClothFold {
    fn points(&self) -> Vec<Vec3> {
        self.state
            .particle_q
            .host()
            .map(<[Vec3]>::to_vec)
            .unwrap_or_default()
    }

    fn lower(&mut self) -> Result<()> {
        let (y, speed) = top(self.time);
        let pins: Vec<u32> = self.ribbons.iter().flat_map(Ribbon::pins).collect();
        let q = self.state.particle_q.host_mut()?;
        for &i in &pins {
            q[i as usize].y = y;
        }
        let qd = self.state.particle_qd.host_mut()?;
        for &i in &pins {
            qd[i as usize] = Vec3::Y * speed;
        }
        Ok(())
    }

    fn speed(&self) -> f64 {
        self.state.particle_qd.host().map_or(f64::NAN, |v| {
            v.iter().map(|v| v.length()).fold(0.0, f64::max)
        })
    }
}

impl Scene for ClothFold {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..(dt / DT).round() as usize {
            self.time += DT;
            self.lower()?;
            Solver::step(
                &mut self.solver,
                &self.model,
                &self.state,
                &self.control,
                &self.contacts,
                DT,
                &mut self.next,
            )?;
            std::mem::swap(&mut self.state, &mut self.next);
        }
        let q = self.points();
        for ribbon in &mut self.ribbons {
            ribbon.crossings = ribbon.crossings(&q);
            if !ribbon.crossings.is_empty() {
                ribbon.crossing_frames += 1;
                ribbon.first_crossing.get_or_insert(self.time);
            }
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let q = self.points();
        let colours = [palette::TEAL, palette::CORAL];
        let names = ["self-collision on ", "self-collision off"];
        for ((ribbon, colour), name) in self.ribbons.iter().zip(colours).zip(names) {
            let tinted = ribbon.tinted();
            for (tint, shade) in [(false, colour), (true, palette::LIME)] {
                let part: Vec<[usize; 3]> = ribbon
                    .triangles
                    .iter()
                    .zip(&tinted)
                    .filter(|(_, t)| **t == tint)
                    .map(|(t, _)| *t)
                    .collect();
                canvas.fabric(&q, &part, shade);
            }
            let ends = [0, ribbon.grid.nx - 1]
                .map(|ix| q[ribbon.grid.particle(ix, ribbon.grid.ny - 1) as usize]);
            canvas.cylinder(ends[0], ends[1], 0.012, palette::STEEL);
            let crossed = ribbon
                .first_crossing
                .map_or("never".to_string(), |t| format!("at {t:4.2} s"));
            let now = match ribbon.crossings.len() {
                0 => String::new(),
                n => format!("  >>> {n} EDGES THROUGH TRIANGLES NOW <<<"),
            };
            canvas.text(format!(
                "{name}: bottom half piles {:5.1} mm high, crosses itself {crossed}{now}",
                1e3 * ribbon.pile(&q)
            ));
        }
        canvas.text(format!(
            "top edge {:5.2} m, time {:5.2} s",
            top(self.time).0,
            self.time
        ));
        let [left, right] =
            [(0, -1.0), (1, 1.0)].map(|(r, side)| self.ribbons[r].close_up(&q, side));
        let wide = blend(SPEC.view.at(self.time), left, SHOTS[0], self.time);
        canvas.camera = Some(blend(wide, right, SHOTS[1], self.time));
    }

    fn sample(&self) -> Result<Sample> {
        let q = self.state.particle_q.host()?;
        Ok(Sample {
            finite: q.iter().all(|p| p.is_finite())
                && self.state.particle_qd.host()?.iter().all(|v| v.is_finite()),
            energy: None,
            clearance: Some(q.iter().map(|p| p.y).fold(f64::INFINITY, f64::min)),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let q = self.points();
        let [on, off] = &self.ribbons;
        vec![
            Check::at_most(
                "frames the self-colliding ribbon crosses itself",
                on.crossing_frames as f64,
                0.0,
                "",
            ),
            Check::at_least(
                "frames the other ribbon crosses itself",
                off.crossing_frames as f64,
                1.0,
                "",
            ),
            Check::at_least(
                "self-colliding pile over two margins",
                on.pile(&q) * 1e3,
                2.0 * MARGIN * 1e3,
                "mm",
            ),
            Check::at_least(
                "self-colliding pile over the other's, whose layers sink into each other",
                (on.pile(&q) - off.pile(&q)) * 1e3,
                0.0,
                "mm",
            ),
            Check::at_most("fastest particle at the end", self.speed(), 0.2, "m/s"),
        ]
    }
}
