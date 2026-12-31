//! A soft block on a pinned ramp of 25° with friction 1 on both, above tan 25° = 0.47.

use molla_core::WorldId;
use molla_math::{Real, Vec3};
use molla_sim::{Contacts, Model, ModelBuilder, TetMaterial};
use molla_solvers::{Solver, VbdSolver};

/// Particles of the ramp, which come first.
const RAMP: usize = 8;
const RAMP_TOP: Real = 1.10;
/// Nodes along each edge of the block, and their spacing.
const NODES: u32 = 3;
const SPACING: Real = 0.10;
pub const DT: Real = 1.0 / 240.0;
/// Starting gap 1 mm outside the contact margin of 20 mm.
pub const OUTSIDE: Real = 0.021;
/// Starting gap 15 mm inside the contact margin.
pub const INSIDE: Real = 0.005;

fn six_tets(c: [u32; 8]) -> [[u32; 4]; 6] {
    [
        [c[0], c[1], c[3], c[7]],
        [c[0], c[3], c[2], c[7]],
        [c[0], c[2], c[6], c[7]],
        [c[0], c[6], c[4], c[7]],
        [c[0], c[4], c[5], c[7]],
        [c[0], c[5], c[1], c[7]],
    ]
}

/// The block `gap` above the ramp, in axes turned with the ramp.
pub fn model(gap: Real) -> Model {
    let mut b = ModelBuilder::new();
    b.set_linear_damping(0.05);
    let tilt = 25.0_f64.to_radians();
    b.set_world_gravity(
        WorldId(0),
        Vec3::new(9.81 * tilt.sin(), -9.81 * tilt.cos(), 0.0),
    );
    let mut corners = Vec::with_capacity(RAMP);
    for z in [-0.30, 0.30] {
        for y in [1.0, RAMP_TOP] {
            for x in [-0.75, 0.75] {
                corners.push(b.add_particle(Vec3::new(x, y, z), 0.0, 0.02, WorldId(0)));
            }
        }
    }
    let ramp = b
        .add_tet_mesh(&six_tets(corners.try_into().unwrap()), 1.0e6, 0.3, None)
        .unwrap();
    b.set_tet_mesh_friction(ramp, 1.0);

    let origin = Vec3::new(-0.50, RAMP_TOP + gap, -SPACING);
    for k in 0..NODES {
        for j in 0..NODES {
            for i in 0..NODES {
                let at = origin + Vec3::new(i.into(), j.into(), k.into()) * SPACING;
                b.add_particle(at, 0.05, SPACING * 0.5, WorldId(0));
            }
        }
    }
    let node = |i: u32, j: u32, k: u32| RAMP as u32 + (k * NODES + j) * NODES + i;
    let mut tets = Vec::new();
    for k in 0..NODES - 1 {
        for j in 0..NODES - 1 {
            for i in 0..NODES - 1 {
                tets.extend(six_tets(std::array::from_fn(|c| {
                    let c = c as u32;
                    node(i + (c & 1), j + ((c >> 1) & 1), k + (c >> 2))
                })));
            }
        }
    }
    let materials = [TetMaterial::neo_hookean(1.0e6, 0.3).unwrap()];
    let block = b
        .add_tet_mesh_per_material(&tets, &materials, &vec![0; tets.len()], None)
        .unwrap();
    b.set_tet_mesh_friction(block, 1.0);
    b.build().unwrap()
}

pub fn configure(solver: VbdSolver, iterations: usize) -> VbdSolver {
    solver
        .with_iterations(iterations)
        .with_contact_stiffness(2.0e5)
        .with_vt_contact_margin(0.02)
}

/// Distance the block's centre moves along the ramp from 0.25 s to 1.25 s. `advance` takes the
/// given number of steps and returns the positions.
pub fn drift(mut advance: impl FnMut(usize) -> Vec<Vec3>) -> Real {
    let mut centre = |steps: usize| {
        let q = advance(steps);
        assert!(q.iter().all(|p| p.is_finite()), "position not finite");
        let block = &q[RAMP..];
        block.iter().sum::<Vec3>() / block.len() as Real
    };
    let (start, end) = (centre(60), centre(240));
    (end.x - start.x).hypot(end.z - start.z)
}

/// [`drift`] on the CPU of a block that starts `gap` above the ramp.
pub fn cpu_drift(gap: Real, iterations: usize) -> Real {
    let model = model(gap);
    let mut solver = configure(VbdSolver::new_cpu(), iterations);
    let (mut a, mut b) = (model.state().unwrap(), model.state().unwrap());
    let (control, contacts) = (model.control(), Contacts::with_capacity(8));
    drift(|steps| {
        for _ in 0..steps {
            Solver::step(&mut solver, &model, &a, &control, &contacts, DT, &mut b).unwrap();
            std::mem::swap(&mut a, &mut b);
        }
        a.particle_q.host().unwrap().to_vec()
    })
}
