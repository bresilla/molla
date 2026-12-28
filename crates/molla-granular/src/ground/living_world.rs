//! A granular world on ground of any extent.

use molla_compute::Engine;
use molla_core::Result;

use super::living::{Disturber, Living, LivingConfig};
use super::load::LoadTrend;
use super::outline::{Outline, Sweep};
use crate::config::GranularConfig;
use crate::material::GranularMaterial;
use crate::world::GranularWorld;

/// Ground that is grains near the colliders and bodies of its world and at
/// rest elsewhere.
///
/// Call [`wake`](Self::wake) before the world steps and [`rest`](Self::rest)
/// after it, or [`step`](Self::step) for all three. Between the two any number
/// of world steps may run: loads are averaged over all of them. Colliders without an
/// extent, such as half-spaces, disturb nothing. Heights of ground at rest
/// know nothing of grains in the air above it.
pub struct LivingGround {
    living: Living,
    world: GranularWorld,
    /// Upward force of the medium on every disturber.
    loads: Vec<LoadTrend>,
    /// Surface of every shape seen.
    outlines: Vec<Outline>,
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
        world.watch_pushes();
        Ok(Self {
            living,
            world,
            loads: Vec::new(),
            outlines: Vec::new(),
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

    /// Upward force of the medium on every collider, then every body, averaged
    /// over the steps between the last [`wake`](Self::wake) and [`rest`](Self::rest), N.
    pub fn loads(&self) -> impl Iterator<Item = f32> + '_ {
        self.loads.iter().map(|l| l.load)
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
                let trend = self.loads.get(i).copied().unwrap_or_default();
                Some(Disturber {
                    min: min.to_array(),
                    max: max.to_array(),
                    velocity: c.linear_velocity,
                    load: trend.load,
                    load_rate: trend.rise(self.living.config().look_ahead),
                })
            })
            .collect()
    }

    /// Way of the surface of every disturber over the next `time` seconds.
    fn sweeps(&mut self, time: f32) -> Vec<Sweep> {
        // TEMPORARY for the comparison
        if std::env::var_os("MOLLA_BOX_WAKE").is_some() {
            return Vec::new();
        }
        let sdfs = self.world.sdfs();
        let shapes = self.world.colliders().iter();
        let cell = self.living.config().cell;
        let mut out = Vec::new();
        for c in shapes.chain(self.world.bodies().iter().map(|b| &b.collider)) {
            let known = self.outlines.iter().position(|o| o.shape == c.shape);
            let i = known.unwrap_or(self.outlines.len());
            if known.is_none() {
                let Some(outline) = Outline::new(c.shape, sdfs, cell) else {
                    continue;
                };
                self.outlines.push(outline);
            }
            out.push(self.outlines[i].sweep(c, cell, time));
        }
        out
    }

    /// Turns the ground near colliders and bodies into grains.
    pub fn wake(&mut self) -> Result<()> {
        self.wake_for(self.living.config().look_ahead)
    }

    /// Turns into grains what colliders and bodies come close to within `time` seconds.
    fn wake_for(&mut self, time: f32) -> Result<()> {
        let near = self.disturbers();
        let sweeps = self.sweeps(time);
        self.living.wake_near(&mut self.world, &near, &sweeps)?;
        self.started = self.world.time();
        Ok(())
    }

    /// Puts quiet ground away.
    pub fn rest(&mut self) -> Result<()> {
        let dt = (self.world.time() - self.started) as f32;
        if let Some((forces, over)) = self.world.take_pushes() {
            self.loads.resize(forces.len(), LoadTrend::default());
            for (l, f) in self.loads.iter_mut().zip(forces) {
                l.add(f, over);
            }
        }
        let near = self.disturbers();
        let sweeps = self.sweeps(self.living.config().look_ahead);
        self.living.rest_away(&mut self.world, &near, &sweeps, dt)
    }

    /// Wakes, advances by `dt` and puts to rest; returns the substeps taken.
    pub fn step(&mut self, dt: f32) -> Result<u32> {
        self.wake_for(self.living.config().look_ahead.max(dt))?;
        let n = self.world.step(dt)?;
        self.rest()?;
        Ok(n)
    }
}
