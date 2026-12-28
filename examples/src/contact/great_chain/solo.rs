//! One stage alone, with the push it gets from the stage before it, for tests and pictures.

use super::kit::{Kit, free_ball, free_box, hinge, slide, stuff};
use super::{cart, catapult, net, row1, silo, wrecker};
use crate::harness::prelude::*;
use crate::render::draw::Camera;
use molla_sim::runtime::BodyKind;

const H: f64 = 1.0 / 300.0;
const SLOW: f64 = 2.0;
/// When the silo's gate is pulled up (s), and how hard (N).
const OPENS: f64 = 0.8;
const PULL: f64 = 25.0;

pub struct Solo {
    world: RigidWorld,
    kit: Kit,
    label: &'static str,
    camera: Camera,
    spring: Option<catapult::Catapult>,
    net: Option<net::Net>,
    /// Silo whose gate is pulled up after a while, in place of the trough's lever.
    silo: Option<silo::Silo>,
    /// Bolt that drops, and when.
    bolt: Option<(BodyHandle, f64)>,
    time: f64,
}

/// Stage `number` on its own, if it is one of those that can be shown so.
pub fn build(number: usize) -> Result<Option<Box<dyn Scene>>> {
    let mut world = RigidWorld::new()?;
    world.solver.substeps = 4;
    rigid::ground(&mut world, 0.5)?;
    let mut kit = Kit::default();
    let (mut spring, mut bolt, mut sand, mut caught) = (None, None, None, None);
    let amber = stuff(0.5, palette::AMBER);
    let graphite = stuff(0.5, palette::GRAPHITE);
    let (label, camera) = match number {
        6..=8 => {
            let at = Vec3::new(0.0, 1.75, row1::DEPTH);
            let stage = wrecker::add(&mut kit, &mut world, at)?;
            let start = Transform::from_translation(stage.tip + Vec3::Y * 0.0405);
            let half = Vec3::new(0.03, 0.03, 0.05);
            let gate = free_box(&mut kit, &mut world, start, half, 1.5, graphite)?;
            slide(&mut world, gate, Vec3::Y, [0.0, 0.3])?;
            let above = wrecker::cup(at) + Vec3::Y * 0.32;
            free_ball(&mut kit, &mut world, above, 0.035, 0.12, amber)?;
            let look = |x: f64, y: f64, far: f64| camera([x, y, row1::DEPTH], far, 0.35, 0.14);
            match number {
                6 => ("6 of 28: ball lifts the gate", look(0.1, 1.95, 1.4)),
                7 if std::env::var_os("GREAT_CHAIN_FRONT").is_some() => {
                    let front = camera([0.75, 1.8, row1::DEPTH], 1.3, 1.15, 0.12);
                    ("7 of 28: wrecking ball hits a wall", front)
                }
                7 => ("7 of 28: wrecking ball hits a wall", look(0.65, 1.85, 1.5)),
                _ => ("8 of 28: bricks tip the trough", look(1.05, 1.6, 1.75)),
            }
        }
        9 | 10 => {
            let at = Vec3::X * 8.37;
            let lifter = Vec3::new(7.665, 1.074, -0.943);
            sand = Some(silo::Silo::add(&mut kit, &mut world, at, lifter)?);
            if number == 9 {
                let look = camera([8.3, 0.95, -0.55], 1.7, 0.75, 0.22);
                ("9 of 28: sand runs from the silo", look)
            } else {
                let look = camera([8.05, 0.78, -0.35], 2.3, 0.55, 0.16);
                ("10 of 28: sand tips a balance", look)
            }
        }
        23 | 24 => {
            let at = Vec3::new(4.3, 0.0, 1.0);
            let thrower = catapult::Catapult::add(&mut kit, &mut world, at, 1.0)?;
            if number == 24 {
                let at = at + Vec3::X * 1.9;
                let hub = at + Vec3::new(0.67, 0.30, 0.0);
                let pose = Transform::from_translation(hub + Vec3::Y * 0.06);
                let half = Vec3::new(0.007, 0.06, 0.012);
                let coral = stuff(0.2, palette::CORAL);
                let lever = free_box(&mut kit, &mut world, pose, half, 0.1, coral)?;
                hinge(&mut world, lever, hub, Some([0.0, 0.45]))?;
                let stand = rigid::fixed(&mut world, Transform::IDENTITY)?;
                let axle = [-0.03, 0.03].map(|z| hub + Vec3::Z * z);
                kit.show(stand, axle.to_vec(), 0.005, palette::STEEL);
                let post = vec![axle[0].with_y(0.0), axle[0]];
                kit.show(stand, post, 0.007, palette::STEEL);
                let tied = (lever, Vec3::Y * 0.06);
                let (ball, size) = (thrower.ball, catapult::BALL);
                caught = Some(net::Net::add(&mut kit, &mut world, at, ball, size, tied)?);
            }
            spring = Some(thrower);
            let half = Vec3::new(0.045, 0.05, 0.045);
            let pose = Transform::from_translation(at + Vec3::Y * 0.32);
            free_box(&mut kit, &mut world, pose, half, 6.0, graphite)?;
            if number == 23 {
                let look = camera([4.85, 0.33, 1.0], 1.1, 0.3, 0.12);
                ("23 of 28: spring throws a ball", look)
            } else {
                let look = camera([6.3, 0.52, 1.0], 1.5, -0.55, 0.14);
                ("24 of 28: net pulls a cord", look)
            }
        }
        27 => {
            let middle = Vec3::Z;
            cart::add(&mut kit, &mut world, middle)?;
            let at = Transform::from_translation(middle + Vec3::new(cart::BOLT, 0.40, 0.0));
            let half = Vec3::new(0.006, 0.02, 0.01);
            let lime = stuff(0.3, palette::LIME);
            let body = free_box(&mut kit, &mut world, at, half, 0.02, lime)?;
            world.scene.set_body_kind(body, BodyKind::Kinematic)?;
            bolt = Some((body, 0.4));
            let look = camera([9.9, 0.3, 1.0], 2.2, 0.25, 0.14);
            ("27 of 28: small car rolls down", look)
        }
        _ => return Ok(None),
    };
    Ok(Some(Box::new(Solo {
        world,
        kit,
        label,
        camera,
        spring,
        net: caught,
        silo: sand,
        bolt,
        time: 0.0,
    })))
}

impl Scene for Solo {
    fn slowdown(&self) -> f64 {
        SLOW
    }

    fn step(&mut self, dt: f64) -> Result<()> {
        let count = (dt / H).round().max(1.0) as usize;
        let h = dt / count as f64;
        for _ in 0..count {
            if let Some((bolt, _)) = self.bolt.take_if(|b| b.1 < self.time) {
                let mut pose = self.world.scene.body_pose(bolt)?;
                pose.position.y -= 0.016;
                self.world.scene.set_body_pose(bolt, pose)?;
            }
            if let Some(spring) = &mut self.spring {
                spring.load(&mut self.world)?;
            }
            if let Some(net) = &mut self.net {
                net.load(&mut self.world)?;
            }
            match &mut self.silo {
                Some(silo) => {
                    let pull = if self.time > OPENS { PULL } else { 0.0 };
                    silo.pull(&mut self.world, pull)?;
                    if silo.wants(&self.world) {
                        silo.step(&mut self.world, h, |world, h| Ok(world.step(h)?))?;
                    } else {
                        self.world.step(h)?;
                    }
                    silo.pull(&mut self.world, -pull)?;
                }
                None => match &mut self.net {
                    Some(net) if net.wants(&self.world) => {
                        net.step(&mut self.world, h, &mut |_, _| Ok(()))?
                    }
                    Some(net) => {
                        net.settle(&mut self.world, h)?;
                        self.world.step(h)?;
                        net.settled(&mut self.world)?;
                    }
                    None => self.world.step(h)?,
                },
            }
            if let Some(net) = &self.net {
                net.unload(&mut self.world)?;
            }
            if let Some(spring) = &self.spring {
                spring.unload(&mut self.world)?;
            }
            self.time += h;
        }
        if let Some(silo) = &mut self.silo {
            silo.read(&self.world)?;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        self.kit.draw(&self.world, canvas);
        if let Some(spring) = &self.spring {
            spring.draw(&self.world, canvas);
        }
        if let Some(net) = &self.net {
            net.draw(&self.world, canvas);
        }
        if let Some(silo) = &self.silo {
            silo.draw(canvas);
        }
        canvas.camera = Some(self.camera);
        canvas.text(self.label);
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world) && self.silo.as_ref().is_none_or(silo::Silo::finite),
            energy: None,
            clearance: None,
        })
    }

    fn checks(&self) -> Vec<Check> {
        Vec::new()
    }
}
