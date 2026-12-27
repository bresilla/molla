//! A woven strip hangs from its top row with a weight on its bottom row, pulled along the warp,
//! along the weft and at 45° to both, in VBD and in the barrier solver. Every node comes to rest
//! where the woven law puts a strip under that pull with free sides, and the pull over the
//! strain is the warp stiffness, the weft stiffness, or `4 / (1/warp + 1/weft + 1/shear)`.

use glam::{DMat4, DVec4};
use molla_core::WorldId;
use molla_math::{GRAVITY, Mat3, Real, Vec3};
use molla_sim::{ClothMaterial, ClothThreads, Contacts, Model, ModelBuilder};
use molla_solvers::barrier_contact::BarrierParams;
use molla_solvers::{BarrierSolver, Solver, VbdSolver};

/// Stiffness along the warp, along the weft and in shear (N/m).
const WARP: Real = 2000.0;
const WEFT: Real = 800.0;
const SHEAR: Real = 30.0;
const THICKNESS: Real = 5.0e-4;
/// Mass per area of the strip, small beside the weight (kg/m²).
const DENSITY: Real = 1.0e-6;
const COLUMNS: u32 = 5;
const ROWS: u32 = 13;
const EDGE: Real = 0.025;
const WIDTH: Real = EDGE * (COLUMNS - 1) as Real;
/// Strain the pull aims at with the linear modulus of each direction.
const STRAIN: Real = 0.01;
const STEP: Real = 0.02;

/// Warp directions of the three pulls with the linear modulus each should show (N/m).
fn pulls() -> [(&'static str, Vec3, Real); 3] {
    [
        ("along the warp", Vec3::Y, WARP),
        ("along the weft", Vec3::X, WEFT),
        (
            "at 45 degrees",
            Vec3::new(1.0, 1.0, 0.0).normalize(),
            4.0 / (1.0 / WARP + 1.0 / WEFT + 1.0 / SHEAR),
        ),
    ]
}

/// The deformed warp `u` and weft `v` of a strip pulled along y by `pull` (N per metre of
/// rest width) with traction-free sides, by Newton on the woven law's force balance
/// `∂ψ/∂u = pull (a·y) y`, `∂ψ/∂v = pull (b·y) y` for rest warp `a` and weft `b`, from each
/// thread stretched by its share of the pull alone.
fn pulled(a: Vec3, b: Vec3, pull: Real) -> (Vec3, Vec3) {
    let outer = |p: Vec3, q: Vec3| Mat3::from_cols(p * q.x, p * q.y, p * q.z);
    let thread = |w: Vec3, k: Real| {
        let l = w.length();
        Mat3::IDENTITY * (k * (1.0 - 1.0 / l)) + outer(w, w) * (k / (l * l * l))
    };
    let (mut u, mut v) = (
        a + Vec3::Y * (pull * a.y / WARP),
        b + Vec3::Y * (pull * b.y / WEFT),
    );
    for _ in 0..50 {
        let c = u.dot(v);
        let ru = u * (WARP * (1.0 - 1.0 / u.length())) + v * (SHEAR * c) - Vec3::Y * (pull * a.y);
        let rv = v * (WEFT * (1.0 - 1.0 / v.length())) + u * (SHEAR * c) - Vec3::Y * (pull * b.y);
        if ru.length() + rv.length() < 1.0e-13 * WARP {
            break;
        }
        let uu = thread(u, WARP) + outer(v, v) * SHEAR;
        let vv = thread(v, WEFT) + outer(u, u) * SHEAR;
        let uv = (Mat3::IDENTITY * c + outer(v, u)) * SHEAR;
        let vu = (Mat3::IDENTITY * c + outer(u, v)) * SHEAR;
        let col = |top: Mat3, low: Mat3, j: usize| {
            let (p, q) = (top.col(j), low.col(j));
            DVec4::new(p.x, p.y, q.x, q.y)
        };
        let jacobian = DMat4::from_cols(
            col(uu, vu, 0),
            col(uu, vu, 1),
            col(uv, vv, 0),
            col(uv, vv, 1),
        );
        let step = jacobian.inverse() * -DVec4::new(ru.x, ru.y, rv.x, rv.y);
        u += Vec3::new(step.x, step.y, 0.0);
        v += Vec3::new(step.z, step.w, 0.0);
    }
    (u, v)
}

/// Rest positions of the strip, row by row from the top at y = 0, centred on x = 0.
fn rest() -> Vec<Vec3> {
    (0..ROWS)
        .flat_map(|r| {
            (0..COLUMNS).map(move |c| {
                Vec3::new(
                    EDGE * Real::from(c) - 0.5 * WIDTH,
                    -EDGE * Real::from(r),
                    0.0,
                )
            })
        })
        .collect()
}

/// The strip with its warp along `warp`, top row pinned at `top`, and bottom row carrying
/// `pull` per metre of width, shared by tributary width.
fn strip(warp: Vec3, pull: Real, top: impl Fn(Vec3) -> Vec3) -> Model {
    let rest = rest();
    let id = |c: u32, r: u32| r * COLUMNS + c;
    let mut triangles = Vec::new();
    for r in 0..ROWS - 1 {
        for c in 0..COLUMNS - 1 {
            triangles.push([id(c, r), id(c + 1, r), id(c + 1, r + 1)]);
            triangles.push([id(c, r), id(c + 1, r + 1), id(c, r + 1)]);
        }
    }
    let material = ClothMaterial::woven(WARP, WEFT, SHEAR, THICKNESS, DENSITY).unwrap();
    let mut b = ModelBuilder::new();
    b.add_cloth_mesh_with_threads(
        &rest,
        &triangles,
        material,
        ClothThreads::Warp(warp),
        0.0,
        WorldId(0),
    )
    .unwrap();
    for c in 0..COLUMNS {
        b.pin_particle(id(c, 0));
    }
    let mut model = b.build().unwrap();
    let share = pull * WIDTH / GRAVITY / Real::from(COLUMNS - 1);
    {
        let q = model.initial_particle_q.host_mut().unwrap();
        for c in 0..COLUMNS {
            q[id(c, 0) as usize] = top(rest[id(c, 0) as usize]);
        }
    }
    for c in 0..COLUMNS {
        let m = if c == 0 || c == COLUMNS - 1 {
            0.5 * share
        } else {
            share
        };
        let i = id(c, ROWS - 1) as usize;
        model.particle_mass.host_mut().unwrap()[i] = m;
        model.particle_inv_mass.host_mut().unwrap()[i] = 1.0 / m;
    }
    model
}

/// Steps `model` from its initial state `steps` times and returns the positions.
fn settle(model: &Model, solver: &mut impl Solver, steps: usize) -> Vec<Vec3> {
    let (control, contacts) = (model.control(), Contacts::with_capacity(0));
    let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
    for _ in 0..steps {
        solver
            .step(model, &a, &control, &contacts, STEP, &mut b)
            .unwrap();
        std::mem::swap(&mut a, &mut b);
    }
    a.particle_q.host().unwrap().to_vec()
}

/// Each pull in each solver: the largest distance of a node from the law's strip over the
/// bottom row's drop, and the modulus the drop shows.
fn check<S: Solver>(name: &str, solver: impl Fn() -> (S, usize), tolerance: Real) {
    for (pull_name, warp, modulus) in pulls() {
        let weft = Vec3::Z.cross(warp);
        let pull = STRAIN * modulus;
        let (u, v) = pulled(warp, weft, pull);
        let map = |p: Vec3| u * warp.dot(p) + v * weft.dot(p);
        let model = strip(warp, pull, map);
        let (mut s, steps) = solver();
        let q = settle(&model, &mut s, steps);
        let rest = rest();
        let length = EDGE * Real::from(ROWS - 1);
        let drop = -map(Vec3::new(0.0, -length, 0.0)).y - length;
        let worst = q
            .iter()
            .zip(&rest)
            .map(|(p, r)| (*p - map(*r)).length())
            .fold(0.0, Real::max);
        let bottom = q[((ROWS - 1) * COLUMNS) as usize..]
            .iter()
            .map(|p| p.y)
            .sum::<Real>()
            / Real::from(COLUMNS);
        let shown = pull / ((-bottom - length) / length);
        let law = pull * length / drop;
        eprintln!(
            "{name} {pull_name}: worst node {:.3e} of the drop {drop:.4e} m, modulus {shown:.3} \
             N/m, law {law:.3}, linear {modulus:.3}",
            worst / drop
        );
        assert!(
            worst <= tolerance * drop,
            "{name} {pull_name}: a node rests {worst} m from the woven law's strip"
        );
        assert!(
            (law / modulus - 1.0).abs() < 0.02,
            "{pull_name}: the woven law gives a modulus of {law} N/m, not {modulus}"
        );
    }
}

#[test]
fn vbd_strip_pulled_along_across_and_at_45_degrees_rests_as_the_law_says() {
    check(
        "VBD",
        || (VbdSolver::new_cpu().with_iterations(40), 1800),
        2.0e-4,
    );
}

#[test]
fn barrier_strip_pulled_along_across_and_at_45_degrees_rests_as_the_law_says() {
    check(
        "barrier",
        || {
            let params = BarrierParams {
                gravity: Vec3::new(0.0, -GRAVITY, 0.0),
                ..Default::default()
            };
            (BarrierSolver::new().with_params(params), 120)
        },
        2.0e-4,
    );
}
