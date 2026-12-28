//! Silk banner that lies in folds on the ground and hangs from the bar the motor hoists. The bar
//! moves its top edge; it carries the weight of the whole cloth from the start and does not feel
//! the pull of the cloth change. The folds lie in front of the bar, away from the pole.

use crate::harness::emblem::{self, Emblem};
use crate::harness::prelude::*;
use molla_core::{BodyId, WorldId};
use molla_core::{Pack, Unpack};
use molla_sim::{ClothGrid, ClothMaterial, Contacts, Control, Model, ModelBuilder, State};
use molla_sim::{SoftSurface, soft_crossings};
use molla_solvers::vbd_air::Air;
use molla_solvers::{Solver, VbdSolver};

/// Width and length, and nodes along them.
pub const SIZE: [f64; 2] = [1.0, 1.5];
const NODES: [u32; 2] = [21, 31];
/// Share of the width that the alien on the cloth takes.
const EMBLEM: f64 = 0.75;
/// Length of cloth in one fold, height of a layer over the one below, and of the lowest one.
const FOLD: f64 = 0.15;
const LAYER: f64 = 0.014;
const FLOOR: f64 = 0.012;
/// Silk: weight per area (kg/m²), bending stiffness (N m), membrane stiffness (N/m).
const DENSITY: f64 = 0.06;
const BENDING: f64 = 3.0e-6;
const MEMBRANE: f64 = 330.0;
const THICKNESS: f64 = 2.0e-4;
const MARGIN: f64 = 0.01;
/// Largest stretch of the cloth, and how far it may press into a shape (m).
const STRETCH: f64 = 0.05;
const GIVE: f64 = 0.002;

/// The cloth falls asleep once no node has been faster than this for a while (m/s, s), and wakes when
/// the bar has moved on (m).
const STILL: f64 = 0.003;
const WAIT: f64 = 0.3;
const WAKE: f64 = 1.0e-4;

pub const MASS: f64 = DENSITY * SIZE[0] * SIZE[1];

/// A solid part near the banner.
#[derive(Clone, Copy, Debug)]
pub enum Solid {
    Rod { ends: [Vec3; 2], radius: f64 },
    Block { pose: Transform, half: Vec3 },
}

impl Solid {
    /// Distance of `p` from the surface, negative inside (m).
    fn distance(&self, p: Vec3) -> f64 {
        match *self {
            Solid::Rod {
                ends: [a, b],
                radius,
            } => {
                let along = b - a;
                let part = (p - a).dot(along) / along.length_squared().max(1e-12);
                (p - a - along * part.clamp(0.0, 1.0)).length() - radius
            }
            Solid::Block { pose, half } => {
                let past = pose.inverse_transform_point(p).abs() - half;
                past.max(Vec3::ZERO).length() + past.max_element().min(0.0)
            }
        }
    }
}

/// Parts each edge of a triangle is split into where the distance to a solid is measured.
const SPLIT: usize = 6;

pub struct Banner {
    model: Model,
    state: State,
    next: State,
    control: Control,
    contacts: Contacts,
    solver: VbdSolver,
    grid: ClothGrid,
    surface: SoftSurface,
    triangles: Vec<[usize; 3]>,
    emblem: Emblem,
    /// Most edges that went through a triangle at one time.
    pub crossed: usize,
    /// Smallest distance to a solid part so far (m).
    pub clearance: f64,
    /// Number of that part in the list.
    pub nearest: usize,
    /// Time without a fast node (s), and the height of the bar then (m).
    still: f64,
    rest: f64,
}

/// Place across the folds and height of the cloth `along` its length from the bottom.
const fn folded(along: f64) -> [f64; 2] {
    let fold = along / FOLD;
    let part = fold % 2.0;
    let across = if part < 1.0 { part } else { 2.0 - part };
    [FOLD * across, FLOOR + LAYER * fold]
}

/// Height of the top edge while the banner lies folded (m).
pub const fn folded_height() -> f64 {
    folded(SIZE[1])[1]
}

impl Banner {
    /// Banner whose top edge is centred on `bar`; its cloth cannot pass the standing parts `solids`.
    pub fn new(bar: Vec3, solids: &[Solid]) -> Result<Self> {
        let mut b = ModelBuilder::new();
        let material = ClothMaterial::neo_hookean(MEMBRANE / THICKNESS, 0.35, THICKNESS, DENSITY)?
            .with_bending(BENDING)
            .with_max_stretch(STRETCH);
        let grid = b.add_cloth_sheet(
            Vec3::new(bar.x - 0.5 * SIZE[0], 0.0, 0.0),
            Vec3::X * SIZE[0],
            Vec3::Y * SIZE[1],
            NODES[0],
            NODES[1],
            material,
            0.004,
            WorldId(0),
        )?;
        for i in 0..grid.nx {
            b.pin_particle(grid.particle(i, grid.ny - 1));
        }
        b.set_cloth_mesh_self_collision(grid.mesh.index(), true);
        let ground = b.add_shape_plane(BodyId::NONE, Vec3::Y, Transform::IDENTITY)?;
        b.set_shape_material(ground, 0.4, 0.0)?;
        // Only nodes touch a shape: a rod is thicker for them by as much as a straight piece of
        // cloth between two nodes can come nearer than its ends.
        let cell = [0, 1].map(|k| SIZE[k] / f64::from(NODES[k] - 1));
        let half = 0.5 * (1.0 + STRETCH) * cell[0].hypot(cell[1]);
        for solid in solids {
            let shape = match *solid {
                Solid::Rod {
                    ends: [a, b_end],
                    radius,
                } => {
                    let along = b_end - a;
                    let turn = Quat::from_rotation_arc(Vec3::Y, along.normalize());
                    let pose = Transform::new(0.5 * (a + b_end), turn);
                    b.add_shape_capsule(
                        BodyId::NONE,
                        0.5 * along.length(),
                        radius.hypot(half) + GIVE,
                        pose,
                    )?
                }
                Solid::Block { pose, half } => b.add_shape_box(BodyId::NONE, half, pose)?,
            };
            b.set_shape_material(shape, 0.3, 0.0)?;
        }
        let model = b.build()?;
        let mut state = model.state()?;
        let rest = state.particle_q.host()?.to_vec();
        let [end, _] = folded(SIZE[1]);
        for p in state.particle_q.host_mut()? {
            let [across, up] = folded(p.y);
            *p = Vec3::new(p.x, up, bar.z + (end - across).abs());
        }
        let mesh = Some(grid.mesh);
        let surface = *model
            .soft_surfaces
            .iter()
            .find(|s| s.cloth_mesh_id == mesh)
            .ok_or("banner surface missing")?;
        let triangles: Vec<[usize; 3]> = model
            .soft_surface_tris
            .iter()
            .map(|t| t.map(|i| i as usize))
            .collect();
        Ok(Self {
            next: model.state()?,
            control: model.control(),
            contacts: Contacts::with_capacity(64),
            solver: VbdSolver::new_cpu()
                .with_iterations(10)
                .with_stretch_limit_sweeps(0)
                .with_contact_stiffness(1.0e3)
                .with_vt_contact_margin(MARGIN)
                .with_air(Air::new(Vec3::ZERO)),
            state,
            model,
            grid,
            surface,
            emblem: Emblem::new(&rest, &triangles, EMBLEM),
            triangles,
            crossed: 0,
            clearance: f64::INFINITY,
            nearest: 0,
            still: 0.0,
            rest: f64::NAN,
        })
    }

    /// Moves the top edge with the bar at the height `top` and the cloth on by `h`.
    pub fn step(&mut self, top: f64, speed: f64, h: f64) -> Result<()> {
        if self.asleep() && (top - self.rest).abs() < WAKE {
            return Ok(());
        }
        for i in 0..self.grid.nx {
            let pin = self.grid.particle(i, self.grid.ny - 1) as usize;
            self.state.particle_q.host_mut()?[pin].y = top;
            self.state.particle_qd.host_mut()?[pin] = Vec3::Y * speed;
        }
        Solver::step(
            &mut self.solver,
            &self.model,
            &self.state,
            &self.control,
            &self.contacts,
            h,
            &mut self.next,
        )?;
        std::mem::swap(&mut self.state, &mut self.next);
        if self.fastest() > STILL {
            self.still = 0.0;
        } else {
            self.still += h;
            self.rest = top;
        }
        if self.asleep() {
            self.state.particle_qd.host_mut()?.fill(Vec3::ZERO);
        }
        Ok(())
    }

    /// The cloth and all that the steps have changed, between two steps.
    pub fn save(&self) -> Result<Vec<u8>> {
        let mut pack = Pack::new();
        pack.bytes(&self.solver.save(&self.model, &self.state)?);
        pack.whole(self.crossed as u64);
        pack.whole(self.nearest as u64);
        pack.reals(&[self.clearance, self.still, self.rest]);
        Ok(pack.finish())
    }

    pub fn restore(&mut self, saved: &[u8]) -> Result<()> {
        let mut from = Unpack::new(saved);
        self.state = self.solver.restore(&self.model, from.bytes()?)?;
        self.crossed = from.whole()? as usize;
        self.nearest = from.whole()? as usize;
        [self.clearance, self.still, self.rest] = from.reals()?;
        Ok(from.end()?)
    }

    /// The cloth lies or hangs still and is not stepped.
    pub fn asleep(&self) -> bool {
        self.still > WAIT
    }

    /// Speed of the fastest node (m/s).
    pub fn fastest(&self) -> f64 {
        self.state.particle_qd.host().map_or(f64::NAN, |v| {
            v.iter().map(|v| v.length()).fold(0.0, f64::max)
        })
    }

    /// Counts the edges that go through a triangle now, and measures how near the cloth is to
    /// `solids`. Between two measured points the cloth can be nearer by at most the distance to the
    /// next one, which is taken off.
    pub fn look(&mut self, solids: &[Solid]) -> Result<()> {
        if self.asleep() {
            return Ok(());
        }
        let q = self.state.particle_q.host()?;
        let step = 1.0 / SPLIT as f64;
        for tri in &self.triangles {
            let [a, b, c] = tri.map(|i| q[i]);
            let longest = (b - a).length().max((c - b).length()).max((a - c).length());
            let apart = longest * step / 3.0_f64.sqrt();
            for i in 0..=SPLIT {
                for j in 0..=SPLIT - i {
                    let p = a + (b - a) * (i as f64 * step) + (c - a) * (j as f64 * step);
                    for (k, solid) in solids.iter().enumerate() {
                        let gap = solid.distance(p) - apart;
                        if gap < self.clearance {
                            (self.clearance, self.nearest) = (gap, k);
                        }
                    }
                }
            }
        }
        let crossings = soft_crossings(
            self.state.particle_q.host()?,
            std::slice::from_ref(&self.surface),
            &self.model.soft_surface_tris,
            &self.model.soft_surface_edges,
        );
        self.crossed = self.crossed.max(crossings.len());
        Ok(())
    }

    /// Height of the lowest node (m).
    pub fn lowest(&self) -> f64 {
        self.state.particle_q.host().map_or(f64::NAN, |q| {
            q.iter().map(|p| p.y).fold(f64::INFINITY, f64::min)
        })
    }

    pub fn finite(&self) -> bool {
        let q = self.state.particle_q.host();
        q.is_ok_and(|q| q.iter().all(|p| p.is_finite()))
    }

    pub fn draw(&self, canvas: &mut Canvas) {
        if let Ok(q) = self.state.particle_q.host() {
            canvas.fabric(q, &self.triangles, palette::CORAL);
            self.emblem.draw(canvas, q, &self.triangles, emblem::CREAM);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BAR: Vec3 = Vec3::new(2.0, folded_height(), 0.18);

    /// Lifts the banner at the speed of the motor, stops it at once and lets it swing.
    fn hoisted(standing: &[Solid], near: &[Solid]) -> Banner {
        let mut banner = Banner::new(BAR, standing).unwrap();
        let (h, speed) = (1.0 / 150.0, 0.47);
        for i in 0..1125 {
            let time = f64::from(i) * h;
            let moving = time > 0.3 && time < 4.5;
            let top = BAR.y + speed * (time - 0.3).clamp(0.0, 4.2);
            banner
                .step(top, if moving { speed } else { 0.0 }, h)
                .unwrap();
            banner.look(near).unwrap();
            if i % 75 == 0 {
                println!(
                    "t {time:.2} top {top:.3} lowest {:.4} crossed {} nearest {:.1} mm, fastest {:.1} mm/s asleep {}",
                    banner.lowest(),
                    banner.crossed,
                    1e3 * banner.clearance,
                    1e3 * banner.fastest(),
                    banner.asleep()
                );
            }
        }
        banner
    }

    fn pole(z: f64) -> Solid {
        Solid::Rod {
            ends: [Vec3::new(1.95, 0.0, z), Vec3::new(1.95, 2.65, z)],
            radius: 0.022,
        }
    }

    /// Lifted at the speed of the motor, the banner unfolds, leaves the ground, never goes through
    /// itself and never touches the pole behind it, also while it swings after the stop.
    #[test]
    fn the_banner_unfolds_and_stays_clear_of_the_pole() {
        let banner = hoisted(&[pole(0.0)], &[pole(0.0)]);
        let hanging = BAR.y + 4.2 * 0.47 - SIZE[1];
        assert!(banner.finite() && banner.crossed == 0, "{}", banner.crossed);
        assert!(
            (banner.lowest() - hanging).abs() < 0.05,
            "{}",
            banner.lowest()
        );
        assert!(banner.clearance > 0.01, "{}", banner.clearance);
    }

    /// The counter-test: a pole in the middle of the folds, 6 cm in front of the bar, goes through
    /// the cloth, and the distance shows it.
    #[test]
    fn a_pole_among_the_folds_is_noticed() {
        let banner = hoisted(&[], &[pole(BAR.z + 0.06)]);
        assert!(banner.clearance < -0.01, "{}", banner.clearance);
    }
}
