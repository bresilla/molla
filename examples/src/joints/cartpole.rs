use crate::harness::prelude::*;
use molla_solvers::Integrator;
use std::f64::consts::PI;

pub const SPEC: Spec = Spec {
    name: "cartpole",
    about: "A cart rolls without friction as the pole on it falls and swings; each pushes the other.",
    look_for: "the pole falls from near upright and swings while the cart shuttles against it; RK4 keeps the total horizontal momentum at zero and the energy constant, where the default semi-implicit Euler lets both drift.",
    view: View::Orbit {
        start: camera([0.0, 1.12, 0.0], 4.1, 0.18, 0.18),
        rate: 0.02,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const RAIL: Vec3 = Vec3::new(0.0, 1.15, 0.0);
const CART_MASS: f64 = 0.8;
const CART_HALF: Vec3 = Vec3::new(0.2, 0.08, 0.14);
const POLE_MASS: f64 = 1.2;
const POLE_LENGTH: f64 = 1.0;
const TILT: f64 = 12.0 * PI / 180.0;
const SUBSTEPS: usize = 8;

struct Cartpole {
    world: RigidWorld,
    cart: BodyHandle,
    pole: BodyHandle,
    momentum_drift: f64,
    cart_travel: [f64; 2],
    energy0: f64,
    energy_drift: f64,
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    world.solver.integrator = Integrator::Rk4;
    let cart = rigid::body(
        &mut world,
        Transform::from_translation(RAIL),
        CART_MASS,
        rigid::box_inertia(CART_MASS, CART_HALF),
    )?;
    let up = Vec3::new(-TILT.sin(), TILT.cos(), 0.0);
    let pole = rigid::body(
        &mut world,
        Transform::new(
            RAIL + up * (POLE_LENGTH * 0.5),
            Quat::from_rotation_arc(Vec3::Y, up),
        ),
        POLE_MASS,
        rigid::box_inertia(POLE_MASS, Vec3::new(0.02, POLE_LENGTH * 0.5, 0.02)),
    )?;
    rigid::joint(&mut world, None, cart, JointType::Prismatic, RAIL, Vec3::X)?;
    rigid::joint(
        &mut world,
        Some(cart),
        pole,
        JointType::Revolute,
        RAIL,
        Vec3::Z,
    )?;
    let energy0 = rigid::energy(&world, &[cart, pole])?;
    Ok(Box::new(Cartpole {
        world,
        cart,
        pole,
        momentum_drift: 0.0,
        cart_travel: [0.0; 2],
        energy0,
        energy_drift: 0.0,
    }))
}

impl Cartpole {
    fn momentum(&self) -> Result<f64> {
        let mut total = 0.0;
        for b in [self.cart, self.pole] {
            let mass = self.world.scene.body_mass_properties(b)?.mass;
            total += mass * self.world.scene.body_velocity(b)?.linear.x;
        }
        Ok(total)
    }

    fn momentum_scale() -> f64 {
        (CART_MASS + POLE_MASS) * (9.81 * POLE_LENGTH).sqrt()
    }

    fn energy_scale() -> f64 {
        POLE_MASS * 9.81 * POLE_LENGTH
    }

    fn pose(&self, b: BodyHandle) -> Transform {
        self.world.scene.body_pose(b).unwrap_or(Transform::IDENTITY)
    }
}

impl Scene for Cartpole {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..SUBSTEPS {
            self.world.step(dt / SUBSTEPS as f64)?;
            self.momentum_drift = self.momentum_drift.max(self.momentum()?.abs());
            let x = self.pose(self.cart).position.x;
            self.cart_travel = [self.cart_travel[0].min(x), self.cart_travel[1].max(x)];
            let energy = rigid::energy(&self.world, &[self.cart, self.pole])?;
            self.energy_drift = self.energy_drift.max((energy - self.energy0).abs());
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let rail = RAIL - Vec3::Y * (CART_HALF.y + 0.02);
        for z in [-0.09, 0.09] {
            canvas.cylinder(
                rail + Vec3::new(-1.6, 0.0, z),
                rail + Vec3::new(1.6, 0.0, z),
                0.018,
                palette::STEEL,
            );
        }
        for x in [-1.6, 1.6] {
            canvas.cuboid(
                Transform::from_translation(Vec3::new(x, rail.y * 0.5, 0.0)),
                Vec3::new(0.04, rail.y * 0.5, 0.16),
                palette::GRAPHITE,
            );
        }
        let cart = self.pose(self.cart);
        canvas.cuboid(cart, CART_HALF, palette::TEAL);
        for x in [-0.12, 0.12] {
            for z in [-1.0, 1.0] {
                let hub = cart.position + Vec3::new(x, -CART_HALF.y, z * 0.09);
                canvas.cylinder(
                    hub - Vec3::Z * 0.015,
                    hub + Vec3::Z * 0.015,
                    0.03,
                    palette::GRAPHITE,
                );
            }
        }
        let pole = self.pose(self.pole);
        let axis = pole.rotation * Vec3::Y * (POLE_LENGTH * 0.5);
        canvas.cylinder(
            pole.position - axis,
            pole.position + axis,
            0.025,
            palette::AMBER,
        );
        canvas.ball(pole.position + axis, 0.05, palette::CORAL);
        canvas.cylinder(
            RAIL.with_x(cart.position.x) - Vec3::Z * 0.17,
            RAIL.with_x(cart.position.x) + Vec3::Z * 0.17,
            0.03,
            palette::GRAPHITE,
        );
        let tilt = axis.x.atan2(axis.y).to_degrees();
        canvas.text(format!("pole from upright {tilt:7.1} deg"));
        canvas.text(format!("cart from middle  {:7.2} m", cart.position.x));
        canvas.text(format!(
            "sideways momentum {:7.3} kg m/s   (stays at zero)",
            (1e3 * self.momentum().unwrap_or(f64::NAN)).round() / 1e3 + 0.0
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total: rigid::energy(&self.world, &[self.cart, self.pole])?,
                scale: Self::energy_scale(),
            }),
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        vec![
            Check::at_most(
                "max |momentum x| / (m g L)^0.5 scale",
                100.0 * self.momentum_drift / Self::momentum_scale(),
                0.1,
                "%",
            ),
            Check::at_least(
                "cart travel",
                self.cart_travel[1] - self.cart_travel[0],
                0.2,
                "m",
            ),
            Check::at_most(
                "energy drift / pole m g L",
                100.0 * self.energy_drift / Self::energy_scale(),
                0.5,
                "%",
            ),
        ]
    }
}
