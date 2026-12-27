//! A granular world on ground of any extent.

use molla_compute::Engine;
use molla_core::Result;

use super::living::{Disturber, Living, LivingConfig};
use crate::config::GranularConfig;
use crate::material::GranularMaterial;
use crate::world::GranularWorld;

/// Ground that is grains near the colliders and bodies of its world and at
/// rest elsewhere.
///
/// Call [`wake`](Self::wake) before the world steps and [`rest`](Self::rest)
/// after it, or [`step`](Self::step) for all three. Colliders without an
/// extent, such as half-spaces, disturb nothing. Heights of ground at rest
/// know nothing of grains in the air above it.
pub struct LivingGround {
    living: Living,
    world: GranularWorld,
    /// Upward force of the medium on every disturber in the last two steps.
    loads: Vec<[f32; 2]>,
    started: f64,
}

impl LivingGround {
    /// `granular` gives the box that the grains may fill; its cell and spacing
    /// must be those of `living`. The first of `materials` is material 0.
    pub fn new(
        engine: &Engine,
        granular: GranularConfig,
        living: LivingConfig,
        materials: &[GranularMaterial],
    ) -> Result<Self> {
        let wrong = |what: &str| molla_core::Error::Build(format!("living ground: {what}"));
        let same = |a: f32, b: f32| (a - b).abs() < 1e-4 * b;
        if !same(living.cell, granular.cell_size)
            || !same(living.ground.spacing, granular.particle_spacing())
        {
            return Err(wrong(
                "cell and grain spacing differ from the granular world's",
            ));
        }
        let first = *materials.first().ok_or_else(|| wrong("no material"))?;
        let living = Living::new(living, materials)?;
        let mut world = GranularWorld::new(engine, granular, first)?;
        for m in &materials[1..] {
            world.add_material(*m)?;
        }
        Ok(Self {
            living,
            world,
            loads: Vec::new(),
            started: 0.0,
        })
    }

    pub fn world(&self) -> &GranularWorld {
        &self.world
    }

    pub fn world_mut(&mut self) -> &mut GranularWorld {
        &mut self.world
    }

    pub fn living(&self) -> &Living {
        &self.living
    }

    /// Boxes, velocities and loads of all colliders and bodies.
    fn disturbers(&self) -> Vec<Disturber> {
        let sdfs = self.world.sdfs();
        let shapes = self.world.colliders().iter();
        shapes
            .chain(self.world.bodies().iter().map(|b| &b.collider))
            .enumerate()
            .filter_map(|(i, c)| {
                let (min, max) = c.bounds(sdfs)?;
                let [last, before] = self.loads.get(i).copied().unwrap_or_default();
                let dt = (self.world.time() - self.started) as f32;
                let rate = if dt > 0.0 { (last - before) / dt } else { 0.0 };
                Some(Disturber {
                    min: min.to_array(),
                    max: max.to_array(),
                    velocity: c.linear_velocity,
                    load: last.max(0.0),
                    load_rate: rate,
                })
            })
            .collect()
    }

    /// Turns the ground near colliders and bodies into grains.
    pub fn wake(&mut self) -> Result<()> {
        let near = self.disturbers();
        self.living.wake(&mut self.world, &near)?;
        self.started = self.world.time();
        Ok(())
    }

    /// Puts quiet ground away.
    pub fn rest(&mut self) -> Result<()> {
        let dt = (self.world.time() - self.started) as f32;
        let mut forces: Vec<f32> = self
            .world
            .read_wrenches()?
            .iter()
            .map(|w| w.force[1])
            .collect();
        let bodies = (0..self.world.bodies().len()).map(crate::BodyId);
        forces.extend(
            bodies
                .filter_map(|b| self.world.body_load(b))
                .map(|w| w.force[1]),
        );
        self.loads.resize(forces.len(), [0.0; 2]);
        for (l, f) in self.loads.iter_mut().zip(forces) {
            *l = [f, l[0]];
        }
        let near = self.disturbers();
        self.living.rest(&mut self.world, &near, dt)
    }

    /// Wakes, advances by `dt` and puts to rest; returns the substeps taken.
    pub fn step(&mut self, dt: f32) -> Result<u32> {
        self.wake()?;
        let n = self.world.step(dt)?;
        self.rest()?;
        Ok(n)
    }
}
