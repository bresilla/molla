//! Single cloth meshes that meet themselves, an exact crossing scan, and a driver that steps
//! them on either backend.

use std::f64::consts::PI;

use molla_core::{BodyId, WorldId};
use molla_math::{Real, Transform, Vec3};
use molla_sim::{ClothMaterial, Contacts, Model, ModelBuilder, State, first_soft_crossing};
use molla_solvers::{Solver, VbdSolver};

/// Columns and rows of the ribbon, 5 cm apart.
pub const RIBBON_COLUMNS: u32 = 6;
pub const RIBBON_ROWS: u32 = 41;

/// A ribbon 2 m long and 25 cm wide, self-colliding outside `rings` edge rings, standing on its
/// end 1 cm above a floor plane with a 5 mm ripple of 30 cm wavelength across it, so that it
/// buckles and piles up in folds.
pub fn ribbon(rings: u32) -> (Model, impl FnOnce(&mut State)) {
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(5.0e4, 0.3, 5.0e-4, 0.25)
        .unwrap()
        .with_bending(2.0e-4);
    let grid = b
        .add_cloth_sheet(
            Vec3::new(-0.125, 0.01, 0.0),
            Vec3::X * 0.25,
            Vec3::Y * 2.0,
            RIBBON_COLUMNS,
            RIBBON_ROWS,
            material,
            0.004,
            WorldId(0),
        )
        .unwrap();
    b.set_cloth_mesh_self_collision(grid.mesh.index(), true);
    b.set_soft_self_contact_rings(rings);
    b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)
        .unwrap();
    let ripple = |s: &mut State| {
        for p in s.particle_q.host_mut().unwrap() {
            p.z += 0.005 * (2.0 * PI * p.y / 0.3).sin();
        }
    };
    (b.build().unwrap(), ripple)
}

/// Edge of the crease cells (m).
pub const CREASE_EDGE: Real = 0.1;
/// Contact margin of the crease (m): its facing primitives lie between one and two margins apart.
pub const CREASE_MARGIN: Real = 0.02;

/// A sheet folded along the edge `c0 c1` into two one-cell flaps 3 cm apart at their free rows,
/// at rest in that shape with no gravity. Particles are `c0 c1 p0 p1 q0 q1`; flap `p` has
/// triangles `c0 c1 p1` and `c0 p1 p0`, flap `q` their mirror images.
pub fn crease(rings: Option<u32>) -> Model {
    let (h, half) = (CREASE_EDGE, (0.03 / (2.0 * CREASE_EDGE)).asin());
    let (up, down) = (
        Vec3::new(0.0, half.cos(), half.sin()) * h,
        Vec3::new(0.0, half.cos(), -half.sin()) * h,
    );
    let along = Vec3::new(h, 0.0, 0.0);
    let vertices = [Vec3::ZERO, along, up, along + up, down, along + down];
    let triangles = [[0, 1, 3], [0, 3, 2], [0, 5, 1], [0, 4, 5]];
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let material = ClothMaterial::neo_hookean(1.0e5, 0.3, 1.0e-3, 0.2).unwrap();
    let mesh = b
        .add_cloth_mesh(&vertices, &triangles, material, 0.0, WorldId(0))
        .unwrap();
    b.set_cloth_mesh_self_collision(mesh.index(), true);
    if let Some(rings) = rings {
        b.set_soft_self_contact_rings(rings);
    }
    b.build().unwrap()
}

/// Grid spacing of the swinging sheet (m).
pub const SWING_EDGE: Real = 0.05;

/// A flat 0.4 m sheet of 9×9 vertices pinned along its top edge, tilted 30 degrees out of the
/// vertical about it, swinging under gravity. With `self_collision` on it may meet itself.
pub fn swinging_sheet(self_collision: bool, rings: u32) -> Model {
    let tilt: Real = PI as Real / 6.0;
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(2.0e5, 0.3, 5.0e-4, 0.2).unwrap();
    let grid = b
        .add_cloth_sheet(
            Vec3::new(-0.2, 1.0, 0.0),
            Vec3::new(0.4, 0.0, 0.0),
            Vec3::new(0.0, -tilt.cos(), tilt.sin()) * 0.4,
            9,
            9,
            material,
            0.0,
            WorldId(0),
        )
        .unwrap();
    for ix in 0..9 {
        b.pin_particle(grid.particle(ix, 0));
    }
    b.set_cloth_mesh_self_collision(grid.mesh.index(), self_collision);
    b.set_soft_self_contact_rings(rings);
    b.build().unwrap()
}

/// Rows of each half of the folded strip.
pub const HALF_ROWS: u32 = 13;
/// Columns of the folded strip.
pub const STRIP_COLUMNS: u32 = 7;
/// Grid spacing of the folded strip (m).
pub const STRIP_EDGE: Real = 0.05;
/// Segments of the hinge polygon joining the halves.
const HINGE: u32 = 4;

/// Height of the folded strip's upper half over its lower half (m).
pub fn strip_gap() -> Real {
    STRIP_EDGE / (PI as Real / (2.0 * Real::from(HINGE))).sin()
}

/// Positions of a strip of `STRIP_COLUMNS` columns and `2 * HALF_ROWS - 1 + HINGE` rows: the
/// lower half flat at y = 0 along -z from z = 0, the hinge rows on a half-circle polygon of edge
/// `STRIP_EDGE`, and the upper half flat at `strip_gap()` back along -z.
pub fn folded_strip_positions() -> Vec<Vec3> {
    let rows = 2 * HALF_ROWS - 1 + HINGE;
    let radius = 0.5 * strip_gap();
    let mut out = Vec::new();
    for row in 0..rows {
        let (y, z) = if row < HALF_ROWS {
            (0.0, -STRIP_EDGE * Real::from(HALF_ROWS - 1 - row))
        } else if row < HALF_ROWS + HINGE - 1 {
            let angle = PI as Real * Real::from(row + 1 - HALF_ROWS) / Real::from(HINGE);
            (radius - radius * angle.cos(), radius * angle.sin())
        } else {
            (
                strip_gap(),
                -STRIP_EDGE * Real::from(row + 1 - HALF_ROWS - HINGE),
            )
        };
        for column in 0..STRIP_COLUMNS {
            out.push(Vec3::new(
                STRIP_EDGE * (Real::from(column) - 0.5 * Real::from(STRIP_COLUMNS - 1)),
                y,
                z,
            ));
        }
    }
    out
}

/// Triangles of a grid of `STRIP_COLUMNS` columns and `rows` rows, every quad split alike.
fn grid_triangles(rows: u32) -> Vec<[u32; 3]> {
    let id = |c: u32, r: u32| r * STRIP_COLUMNS + c;
    let mut out = Vec::new();
    for r in 0..rows - 1 {
        for c in 0..STRIP_COLUMNS - 1 {
            out.push([id(c, r), id(c + 1, r), id(c + 1, r + 1)]);
            out.push([id(c, r), id(c + 1, r + 1), id(c, r + 1)]);
        }
    }
    out
}

/// Rows of the folded strip.
pub fn strip_rows() -> u32 {
    2 * HALF_ROWS - 1 + HINGE
}

/// The folded strip at rest flat: its lower half pinned at y = 0 and its upper half laid over it
/// at `strip_gap()`, falling under gravity onto it. With `bystander` a pinned cloth square lies
/// 5 m away, so the model has two soft surfaces.
pub fn landing_strip(self_collision: bool, bystander: bool) -> Model {
    let rows = strip_rows();
    let flat: Vec<Vec3> = (0..rows)
        .flat_map(|r| {
            (0..STRIP_COLUMNS).map(move |c| {
                Vec3::new(STRIP_EDGE * Real::from(c), 0.0, -STRIP_EDGE * Real::from(r))
            })
        })
        .collect();
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(1.0e5, 0.3, 2.0e-4, 0.2).unwrap();
    let mesh = b
        .add_cloth_mesh(&flat, &grid_triangles(rows), material, 0.0, WorldId(0))
        .unwrap();
    for i in 0..HALF_ROWS * STRIP_COLUMNS {
        b.pin_particle(i);
    }
    b.set_cloth_mesh_self_collision(mesh.index(), self_collision);
    if bystander {
        let corners = [0.0, 1.0].map(|z| [0.0, 1.0].map(|x| Vec3::new(5.0 + x, 0.0, z)));
        b.add_cloth_mesh(
            &corners.concat(),
            &[[0, 2, 1], [1, 2, 3]],
            material,
            0.0,
            WorldId(0),
        )
        .unwrap();
        let first = rows * STRIP_COLUMNS;
        for i in first..first + 4 {
            b.pin_particle(i);
        }
    }
    let mut model = b.build().unwrap();
    model.initial_particle_q.host_mut().unwrap()[..(rows * STRIP_COLUMNS) as usize]
        .copy_from_slice(&folded_strip_positions());
    model
}

/// How the two sheets of [`stacked_sheets`] are built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stack {
    /// One self-colliding cloth mesh.
    OneMesh,
    /// Two cloth meshes with the default flags, meeting each other but not themselves.
    TwoMeshes,
    /// Two self-colliding cloth meshes.
    TwoSelfColliding,
}

/// Two flat sheets of `STRIP_COLUMNS` × `HALF_ROWS` vertices, the lower pinned at y = 0 and the
/// upper free 13 cm above it, built as `stack` says. Returns the model and the upper sheet's
/// first particle.
pub fn stacked_sheets(stack: Stack) -> (Model, u32) {
    let sheet = |y: Real| -> Vec<Vec3> {
        (0..HALF_ROWS)
            .flat_map(|r| {
                (0..STRIP_COLUMNS).map(move |c| {
                    Vec3::new(STRIP_EDGE * Real::from(c), y, -STRIP_EDGE * Real::from(r))
                })
            })
            .collect()
    };
    let triangles = grid_triangles(HALF_ROWS);
    let count = HALF_ROWS * STRIP_COLUMNS;
    let mut b = ModelBuilder::new();
    let material = ClothMaterial::neo_hookean(1.0e5, 0.3, 2.0e-4, 0.2).unwrap();
    if stack == Stack::OneMesh {
        let mut vertices = sheet(0.0);
        vertices.extend(sheet(strip_gap()));
        let mut both = triangles.clone();
        both.extend(triangles.iter().map(|t| t.map(|i| i + count)));
        let mesh = b
            .add_cloth_mesh(&vertices, &both, material, 0.0, WorldId(0))
            .unwrap();
        b.set_cloth_mesh_self_collision(mesh.index(), true);
    } else {
        for y in [0.0, strip_gap()] {
            let mesh = b
                .add_cloth_mesh(&sheet(y), &triangles, material, 0.0, WorldId(0))
                .unwrap();
            if stack == Stack::TwoSelfColliding {
                b.set_cloth_mesh_self_collision(mesh.index(), true);
            }
        }
    }
    for i in 0..count {
        b.pin_particle(i);
    }
    (b.build().unwrap(), count)
}

/// The folded strip at rest in its folded shape with no gravity; `launch` gives its halves
/// equal and opposite speeds toward each other.
pub fn free_fold() -> Model {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let material = ClothMaterial::neo_hookean(1.0e5, 0.3, 2.0e-4, 0.2).unwrap();
    let mesh = b
        .add_cloth_mesh(
            &folded_strip_positions(),
            &grid_triangles(strip_rows()),
            material,
            0.0,
            WorldId(0),
        )
        .unwrap();
    b.set_cloth_mesh_self_collision(mesh.index(), true);
    b.build().unwrap()
}

/// Velocity `speed` cos(angle) in +y of each row of the free fold, the angle running from 0 on
/// the lower half to pi on the upper half around the hinge.
pub fn launch(state: &mut State, speed: Real) {
    let qd = state.particle_qd.host_mut().unwrap();
    for row in 0..strip_rows() {
        let turn = (Real::from(row) - Real::from(HALF_ROWS - 1)).clamp(0.0, Real::from(HINGE));
        let v = speed * (PI as Real * turn / Real::from(HINGE)).cos();
        for column in 0..STRIP_COLUMNS {
            qd[(row * STRIP_COLUMNS + column) as usize] = Vec3::new(0.0, v, 0.0);
        }
    }
}

/// First edge and triangle of `model` that cross at `q` and share no vertex, whatever the
/// surfaces' self-collision flags.
pub fn crossing(model: &Model, q: &[Vec3]) -> Option<(usize, usize)> {
    let mut surfaces = model.soft_surfaces.clone();
    for s in &mut surfaces {
        s.self_collision = true;
    }
    first_soft_crossing(
        q,
        &surfaces,
        &model.soft_surface_tris,
        &model.soft_surface_edges,
    )
}

/// Particles fewer than `rings` soft edges from each particle of `model`, itself included, by a
/// breadth-first walk over its soft edges.
pub fn rings_of(model: &Model, rings: u32) -> Vec<Vec<u32>> {
    let n = model.particle_count;
    let mut next = vec![Vec::new(); n];
    for e in &model.soft_surface_edges {
        next[e[0] as usize].push(e[1]);
        next[e[1] as usize].push(e[0]);
    }
    (0..n as u32)
        .map(|v| {
            let mut seen = vec![v];
            let mut frontier = vec![v];
            for _ in 1..rings {
                let mut grown = Vec::new();
                for &u in &frontier {
                    for &w in &next[u as usize] {
                        if !seen.contains(&w) {
                            seen.push(w);
                            grown.push(w);
                        }
                    }
                }
                frontier = grown;
            }
            seen
        })
        .collect()
}

/// First edge and triangle of `model`, by edge then triangle index, that cross at `q` and have
/// no two vertices fewer than `rings` edges apart.
pub fn crossing_outside_rings(model: &Model, q: &[Vec3], rings: u32) -> Option<(usize, usize)> {
    let ring = rings_of(model, rings);
    for (e, &[a, b]) in model.soft_surface_edges.iter().enumerate() {
        let (p0, p1) = (q[a as usize], q[b as usize]);
        for (t, tri) in model.soft_surface_tris.iter().enumerate() {
            let [c0, c1, c2] = tri.map(|c| q[c as usize]);
            let (d, e1, e2) = (p1 - p0, c1 - c0, c2 - c0);
            let h = d.cross(e2);
            let det = e1.dot(h);
            if det.abs() <= 1.0e-12 * d.length() * e1.length() * e2.length() {
                continue;
            }
            let s = p0 - c0;
            let (u, k) = (s.dot(h) / det, s.cross(e1));
            let (v, along) = (d.dot(k) / det, e2.dot(k) / det);
            let hit = (0.0..=1.0).contains(&u)
                && v >= 0.0
                && u + v <= 1.0
                && (0.0..=1.0).contains(&along);
            if hit
                && !tri
                    .iter()
                    .any(|&c| ring[a as usize].contains(&c) || ring[b as usize].contains(&c))
            {
                return Some((e, t));
            }
        }
    }
    None
}

/// Smallest distance between a vertex and a triangle, or between two edges, of `model` at `q`
/// that lie outside each other's `rings` edge rings.
pub fn closest_outside_rings(model: &Model, q: &[Vec3], rings: u32) -> Real {
    let ring = rings_of(model, rings);
    let near = |a: u32, b: u32| ring[a as usize].contains(&b);
    let mut best = Real::INFINITY;
    for v in 0..q.len() as u32 {
        for t in &model.soft_surface_tris {
            if t.iter().any(|&c| near(v, c)) {
                continue;
            }
            best = best.min(point_triangle(q[v as usize], t.map(|c| q[c as usize])));
        }
    }
    let edges = &model.soft_surface_edges;
    for (i, e) in edges.iter().enumerate() {
        for f in &edges[i + 1..] {
            if e.iter().any(|&a| f.iter().any(|&b| near(a, b))) {
                continue;
            }
            best = best.min(segment_segment(
                [q[e[0] as usize], q[e[1] as usize]],
                [q[f[0] as usize], q[f[1] as usize]],
            ));
        }
    }
    best
}

/// Distance from `p` to the triangle `[a, b, c]`, as the minimum over its interior projection
/// and its three edges.
fn point_triangle(p: Vec3, [a, b, c]: [Vec3; 3]) -> Real {
    let n = (b - a).cross(c - a);
    let area = n.length();
    let mut best = [(a, b), (b, c), (c, a)]
        .iter()
        .map(|&(s, e)| point_segment(p, s, e))
        .fold(Real::INFINITY, Real::min);
    if area > 0.0 {
        let n = n / area;
        let foot = p - n * n.dot(p - a);
        let inside = [(a, b), (b, c), (c, a)]
            .iter()
            .all(|&(s, e)| (e - s).cross(foot - s).dot(n) >= 0.0);
        if inside {
            best = best.min(n.dot(p - a).abs());
        }
    }
    best
}

fn point_segment(p: Vec3, a: Vec3, b: Vec3) -> Real {
    let d = b - a;
    let t = ((p - a).dot(d) / d.dot(d)).clamp(0.0, 1.0);
    (p - (a + d * t)).length()
}

/// Distance between two segments: the distance to the second is convex along the first, so a
/// ternary search over it converges.
fn segment_segment([a0, a1]: [Vec3; 2], [b0, b1]: [Vec3; 2]) -> Real {
    let at = |t: Real| point_segment(a0 + (a1 - a0) * t, b0, b1);
    let (mut lo, mut hi): (Real, Real) = (0.0, 1.0);
    for _ in 0..80 {
        let (m1, m2) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
        if at(m1) < at(m2) {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    at(0.0).min(at(1.0)).min(at(0.5 * (lo + hi)))
}

/// Steps `model` from its initial state, changed by `prepare`, `steps` times by `dt` with a VBD
/// solver set up by `configure`, on the GPU when `gpu` is set, and calls `visit` with the
/// solver, positions and velocities after each step.
#[allow(clippy::too_many_arguments)]
pub fn run(
    #[allow(unused_mut)] mut model: Model,
    prepare: impl FnOnce(&mut State),
    gpu: bool,
    configure: impl FnOnce(VbdSolver) -> VbdSolver,
    dt: Real,
    steps: usize,
    mut visit: impl FnMut(&VbdSolver, &[Vec3], &[Vec3]),
) {
    let (control, contacts) = (model.control(), Contacts::with_capacity(8));
    let mut a = model.state().unwrap();
    prepare(&mut a);
    let mut b = model.state().unwrap();
    if gpu {
        #[cfg(feature = "gpu")]
        {
            let engine = molla_compute::Engine::new_gpu().expect("GPU adapter");
            let device = engine.device().unwrap().clone();
            let queue = engine.queue().unwrap().clone();
            model.upload_to_device(&device, &queue).unwrap();
            a.upload_to_device(&device, &queue).unwrap();
            b.upload_to_device(&device, &queue).unwrap();
            let mut solver = configure(VbdSolver::new_gpu(&engine, &model).unwrap());
            for _ in 0..steps {
                Solver::step(&mut solver, &model, &a, &control, &contacts, dt, &mut b).unwrap();
                std::mem::swap(&mut a, &mut b);
                a.particle_q.download(&device, &queue).unwrap();
                a.particle_qd.download(&device, &queue).unwrap();
                visit(
                    &solver,
                    a.particle_q.host().unwrap(),
                    a.particle_qd.host().unwrap(),
                );
            }
            return;
        }
        #[cfg(not(feature = "gpu"))]
        panic!("the GPU backend needs the gpu feature");
    }
    let mut solver = configure(VbdSolver::new_cpu());
    for _ in 0..steps {
        Solver::step(&mut solver, &model, &a, &control, &contacts, dt, &mut b).unwrap();
        std::mem::swap(&mut a, &mut b);
        visit(
            &solver,
            a.particle_q.host().unwrap(),
            a.particle_qd.host().unwrap(),
        );
    }
}
