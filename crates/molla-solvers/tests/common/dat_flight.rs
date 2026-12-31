//! Silk scenes without gravity or air for the soft-contact truncation on the CPU: a flat sheet
//! launched as a rigid body, a sheet spinning in its own plane, a patch flying at a pinned sheet
//! and two patches flying at each other, with a driver that records every step.

use molla_core::WorldId;
use molla_math::{Real, Vec3};
use molla_sim::{ClothMaterial, Contacts, Model, ModelBuilder, first_soft_crossing};
use molla_solvers::{Solver, VbdSolver};

/// Time step of every scene, one substep each (s).
pub const STEP: Real = 1.0 / 240.0;
/// Soft-contact margin of every scene (m).
pub const MARGIN: Real = 0.006;
/// Side of the free sheets (m).
pub const SIDE: Real = 0.27;
/// Side of the flying patches (m).
pub const PATCH: Real = 0.1;
/// Gap a patch leaves to what it flies at after its last free step (m), between the margin and
/// the pair clearance of twice the margin.
pub const LAST_GAP: Real = 0.009;
/// Free steps before a patch ends [`LAST_GAP`] short of what it flies at.
pub const FREE_STEPS: usize = 4;

fn silk(areal_density: Real) -> ClothMaterial {
    ClothMaterial::neo_hookean(160.0 / 1.64e-4, 0.0, 1.64e-4, areal_density)
        .unwrap()
        .with_bending(4.11e-6)
}

/// A flat `n` by `n` sheet [`SIDE`] m across in the x-z plane, centred on the origin, meeting
/// itself when `own` is set.
pub fn sheet(n: u32, own: bool) -> Model {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let corner = Vec3::new(-SIDE / 2.0, 0.0, -SIDE / 2.0);
    let g = b
        .add_cloth_sheet(
            corner,
            Vec3::X * SIDE,
            Vec3::Z * SIDE,
            n,
            n,
            silk(0.05825),
            0.004,
            WorldId(0),
        )
        .unwrap();
    b.set_cloth_mesh_self_collision(g.mesh.index(), own);
    b.build().unwrap()
}

fn patch(b: &mut ModelBuilder, height: Real, areal_density: Real) {
    b.add_cloth_sheet(
        Vec3::new(0.06, height, 0.03),
        Vec3::X * PATCH,
        Vec3::Z * PATCH,
        2,
        2,
        silk(areal_density),
        0.004,
        WorldId(0),
    )
    .unwrap();
}

/// A pinned 9 by 9 sheet 2 m across at height 0 and, from particle 81 on, a free patch at
/// `height` above it.
pub fn patch_over_pinned_sheet(height: Real) -> Model {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    let g = b
        .add_cloth_sheet(
            Vec3::new(-1.0, 0.0, -1.0),
            Vec3::X * 2.0,
            Vec3::Z * 2.0,
            9,
            9,
            silk(0.05825),
            0.004,
            WorldId(0),
        )
        .unwrap();
    for iy in 0..9 {
        for ix in 0..9 {
            b.pin_particle(g.particle(ix, iy));
        }
    }
    patch(&mut b, height, 0.05825);
    b.build().unwrap()
}

/// A free patch at height 0, particles 0 to 3, under a free patch at `height`, particles 4 to
/// 7, `ratio` times lighter.
pub fn patches_apart(height: Real, ratio: Real) -> Model {
    let mut b = ModelBuilder::new();
    b.set_world_gravity(WorldId(0), Vec3::ZERO);
    patch(&mut b, 0.0, 0.05825 * ratio);
    patch(&mut b, height, 0.05825);
    b.build().unwrap()
}

/// Mass of every particle, zero for pinned ones.
pub fn masses(model: &Model) -> Vec<Real> {
    let w = model.particle_inv_mass.host().unwrap();
    w.iter()
        .map(|&w| if w > 0.0 { 1.0 / w } else { 0.0 })
        .collect()
}

/// Momentum of the particles `range` with masses `mass` at velocities `v`.
pub fn momentum(mass: &[Real], v: &[Vec3], range: std::ops::Range<usize>) -> Vec3 {
    range.map(|i| v[i] * mass[i]).sum()
}

/// Whether an edge of `model` crosses one of its triangles at `q`.
pub fn crossed(model: &Model, q: &[Vec3]) -> bool {
    first_soft_crossing(
        q,
        &model.soft_surfaces,
        &model.soft_surface_tris,
        &model.soft_surface_edges,
    )
    .is_some()
}

/// First parameter in 0 to 1 at which segments `a` and `b`, given at both ends of a straight
/// motion, meet.
fn edges_meet(a: [[Vec3; 2]; 2], b: [[Vec3; 2]; 2]) -> Option<Real> {
    const SAMPLES: usize = 1000;
    let at = |s: [[Vec3; 2]; 2], t: Real| {
        [
            s[0][0] + (s[1][0] - s[0][0]) * t,
            s[0][1] + (s[1][1] - s[0][1]) * t,
        ]
    };
    let volume = |t: Real| {
        let (a, b) = (at(a, t), at(b, t));
        (a[1] - a[0]).cross(b[1] - b[0]).dot(b[0] - a[0])
    };
    let touch = |t: Real| {
        let (a, b) = (at(a, t), at(b, t));
        let (u, v, r) = (a[1] - a[0], b[1] - b[0], b[0] - a[0]);
        let n = u.cross(v);
        let along = |w: Vec3| r.cross(w).dot(n) / n.length_squared();
        let inside = |s: Real| (-1.0e-9..=1.0 + 1.0e-9).contains(&s);
        let (s, w) = (along(v), along(u));
        inside(s) && inside(w) && (u * s - r - v * w).length() <= 1.0e-6
    };
    (0..SAMPLES).find_map(|k| {
        let (mut lo, mut hi) = (
            k as Real / SAMPLES as Real,
            (k + 1) as Real / SAMPLES as Real,
        );
        let sign = volume(lo);
        if sign == volume(hi) || sign * volume(hi) > 0.0 {
            return None;
        }
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if sign * volume(mid) <= 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        touch(hi).then_some(hi)
    })
}

/// The first node and triangle, or pair of edges, of different meshes, split at particle
/// `split`, that meet while every particle moves straight from `from` to `to`, as in a step with
/// one detection.
pub fn swept_crossing(model: &Model, split: u32, from: &[Vec3], to: &[Vec3]) -> Option<String> {
    let apart = |a: u32, b: u32| (a < split) != (b < split);
    let ends = |i: u32| (from[i as usize], to[i as usize]);
    for node in 0..from.len() as u32 {
        for tri in model.soft_surface_tris.iter().filter(|t| apart(node, t[0])) {
            let (v0, v1) = ends(node);
            let (t0, t1) = (tri.map(|i| ends(i).0), tri.map(|i| ends(i).1));
            if let Some(t) = molla_geometry::vt_ccd(v0, v1, t0, t1) {
                return Some(format!("node {node} meets triangle {tri:?} at {t}"));
            }
        }
    }
    let edges = &model.soft_surface_edges;
    for (i, a) in edges.iter().enumerate() {
        for b in edges[i + 1..].iter().filter(|b| apart(a[0], b[0])) {
            let path = |e: &[u32; 2]| [e.map(|i| ends(i).0), e.map(|i| ends(i).1)];
            if let Some(t) = edges_meet(path(a), path(b)) {
                return Some(format!("edge {a:?} meets edge {b:?} at {t}"));
            }
        }
    }
    None
}

/// Positions and velocities after one step.
pub type Frame = (Vec<Vec3>, Vec<Vec3>);

/// Steps `model` from rest positions `p` launched at `launch(p)` with `iterations` block-solve
/// passes; returns the launch frame and the frame after every step, and lets `visit` see the
/// solver after every step.
pub fn fly(
    model: &Model,
    launch: impl Fn(usize, Vec3) -> Vec3,
    iterations: usize,
    steps: usize,
    mut visit: impl FnMut(&mut VbdSolver),
) -> Vec<Frame> {
    let (mut s, mut t) = (model.state().unwrap(), model.state().unwrap());
    let rest = s.particle_q.host().unwrap().to_vec();
    for (i, (v, p)) in s
        .particle_qd
        .host_mut()
        .unwrap()
        .iter_mut()
        .zip(&rest)
        .enumerate()
    {
        *v = launch(i, *p);
    }
    let (control, contacts) = (model.control(), Contacts::with_capacity(1));
    let mut solver = VbdSolver::new_cpu()
        .with_iterations(iterations)
        .with_substeps(1)
        .with_contact_stiffness(1.0e3)
        .with_vt_contact_margin(MARGIN);
    let mut frames = vec![(rest, s.particle_qd.host().unwrap().to_vec())];
    for _ in 0..steps {
        Solver::step(&mut solver, model, &s, &control, &contacts, STEP, &mut t).unwrap();
        std::mem::swap(&mut s, &mut t);
        visit(&mut solver);
        let q = s.particle_q.host().unwrap().to_vec();
        frames.push((q, s.particle_qd.host().unwrap().to_vec()));
    }
    frames
}

/// Largest change of any particle's velocity over `steps` steps of an `n` by `n` sheet
/// launched along `dir` at `speed`, and the change of its momentum, both over the launch
/// value.
pub fn free_sheet(
    n: u32,
    dir: Vec3,
    speed: Real,
    steps: usize,
    visit: impl FnMut(&mut VbdSolver),
) -> (Real, Real) {
    let model = sheet(n, true);
    let mass = masses(&model);
    let launch = dir * speed;
    let frames = fly(&model, |_, _| launch, 8, steps, visit);
    let count = mass.len();
    let first = momentum(&mass, &frames[0].1, 0..count);
    let last = momentum(&mass, &frames[steps].1, 0..count);
    let worst = frames
        .iter()
        .flat_map(|(_, v)| v.iter().map(|v| (*v - launch).length()))
        .fold(0.0, Real::max);
    (worst / speed, (last - first).length() / first.length())
}

/// Share of its angular momentum about the vertical that a 13 by 13 sheet spinning in its own
/// plane with `rim` m/s at the middle of its edges keeps over 24 steps, meeting itself when
/// `own` is set.
pub fn spin(rim: Real, own: bool, visit: impl FnMut(&mut VbdSolver)) -> Real {
    let model = sheet(13, own);
    let mass = masses(&model);
    let rate = 2.0 * rim / SIDE;
    let frames = fly(&model, |_, p| Vec3::Y.cross(p) * rate, 32, 24, visit);
    let turn = |(q, v): &Frame| -> Real {
        q.iter()
            .zip(v)
            .zip(&mass)
            .map(|((q, v), m)| m * q.cross(*v).y)
            .sum()
    };
    turn(&frames[24]) / turn(&frames[0])
}
