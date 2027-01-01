//! Combustion engine: working chambers, an intake manifold, one exhaust pipe per
//! chamber and collectors behind them, each a volume of mixed gas, joined by
//! passages and stepped together over the shaft angle.

use crate::burn::{Diesel, DieselBurn, Spark, ignition_delay};
use crate::duct::{Duct, Edge, Waves};
use crate::flow::{Passage, orifice, wrap};
use crate::gas::{Contents, Gas, Thermo};
use crate::mechanism::Mechanism;
use crate::wall::{Exchange, Friction, Wall};
use molla_math::Real;
use std::f64::consts::{PI, TAU};

/// Rise of the motored pressure with falling volume in the Woschni gas speed.
const MOTORED: Real = 1.32;

/// Shaft speed over which friction fades in from rest, rad/s.
const BREAKAWAY: Real = 2.0;

/// Longest time step, s.
const LONGEST: Real = 4e-5;

/// How fuel gets into the chambers and burns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Charge {
    /// No fuel: the engine is driven or runs on the pressure of its supply.
    None,
    /// Fuel joins the intake air; a spark lights it.
    Spark(Spark),
    /// Fuel is sprayed into hot air.
    Diesel(Diesel),
}

/// Pressure and temperature of still air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ambient {
    pub pressure: Real,
    pub temperature: Real,
}

/// Throttle plate in front of the intake manifold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Throttle {
    /// Effective area of the open plate, m².
    pub area: Real,
    /// Opening in [0, 1] that the idle control adds at the idle speed, and how
    /// much more per relative loss of speed.
    pub idle: Real,
    pub gain: Real,
}

impl Throttle {
    /// Effective area at a pedal position and shaft speed.
    fn flow_area(&self, pedal: Real, idle: Real, speed: Real) -> Real {
        let kept = (self.idle + self.gain * (idle - speed) / idle).clamp(0.0, 3.0 * self.idle);
        let open = pedal.max(kept).clamp(0.0, 1.0);
        self.area * (1.0 - (0.5 * PI * open).cos())
    }
}

/// Volumes and openings before and behind the working chambers.
#[derive(Clone, Debug, PartialEq)]
pub struct Manifolds {
    pub intake: Real,
    /// `None` leaves the intake open.
    pub throttle: Option<Throttle>,
    /// Effective area of the open intake, m².
    pub inlet: Real,
    /// Length of the exhaust pipe of each chamber, m, and their effective area.
    pub pipes: Vec<Real>,
    pub pipe_area: Real,
    /// Collector that each pipe leads to.
    pub joins: Vec<usize>,
    pub collector: Real,
    /// Effective area of the tail pipe of each collector, m².
    pub outlet: Real,
    /// Waves in the exhaust pipes and in a tail pipe behind each collector; `None` takes every
    /// pipe as one volume.
    pub waves: Option<Waves>,
}

impl Manifolds {
    pub fn collectors(&self) -> usize {
        self.joins.iter().max().map_or(0, |j| j + 1)
    }
}

/// Combustion engine with any mechanism.
#[derive(Clone, Debug, PartialEq)]
pub struct CombustionEngine {
    pub mechanism: Mechanism,
    /// Largest over smallest chamber volume.
    pub compression: Real,
    pub intake: Passage,
    pub exhaust: Passage,
    pub gas: Gas,
    pub charge: Charge,
    pub manifolds: Manifolds,
    pub ambient: Ambient,
    pub wall: Wall,
    pub friction: Friction,
    /// Effective leak area of each seal between chambers or to the crankcase, m².
    pub leak: Real,
    /// Inertia of crankshaft and flywheel, kg·m².
    pub flywheel: Real,
    /// Idle speed and the speed where the fuel is cut, rad/s.
    pub idle: Real,
    pub redline: Real,
    /// Largest shaft angle of one internal step.
    pub resolution: Real,
}

/// Driver inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Controls {
    /// Throttle pedal, or speed lever of a diesel engine, in [0, 1].
    pub throttle: Real,
    /// Fuel and spark are on.
    pub running: bool,
}

impl Controls {
    pub fn throttle(throttle: Real) -> Self {
        Self {
            throttle,
            running: true,
        }
    }

    /// Fuel and spark off, throttle open.
    pub const MOTORED: Self = Self {
        throttle: 1.0,
        running: false,
    };
}

/// Mean torque on the shaft over a step and the inertia it accelerates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShaftStep {
    pub torque: Real,
    pub inertia: Real,
}

/// One volume of mixed gas.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Volume {
    pub size: Real,
    pub contents: Contents,
    pub thermo: Thermo,
}

impl Volume {
    pub(crate) fn filled(gas: &Gas, share: [Real; 3], ambient: &Ambient, size: Real) -> Self {
        let contents = Contents::fill(gas, share, ambient.pressure, size, ambient.temperature);
        let guess = Thermo {
            temperature: ambient.temperature,
            pressure: ambient.pressure,
            ..Default::default()
        };
        Self {
            size,
            contents,
            thermo: contents.state(gas, size, &guess),
        }
    }

    /// The volume after `rate` has acted for `h`, at its new `size`.
    fn after(&self, gas: &Gas, rate: &Contents, h: Real, size: Real) -> Self {
        let contents = self.contents.plus(rate, h);
        Self {
            size,
            contents,
            thermo: contents.state(gas, size, &self.thermo),
        }
    }

    pub fn pressure(&self) -> Real {
        self.thermo.pressure
    }

    pub fn temperature(&self) -> Real {
        self.thermo.temperature
    }
}

/// Flow from `a` to `b` through `area`, negative for flow back.
fn between(a: &Volume, b: &Volume, area: Real) -> Contents {
    if area <= 0.0 {
        return Contents::default();
    }
    let (from, to, sign) = if a.pressure() >= b.pressure() {
        (a, b, 1.0)
    } else {
        (b, a, -1.0)
    };
    let t = &from.thermo;
    let rate = orifice(area, t.pressure, t.temperature, t.r, t.gamma, to.pressure());
    from.contents.outflow(sign * rate, t.pressure, from.size)
}

/// Fuel of the running cycle of one chamber.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Fire {
    /// Waits for its spark or injection.
    armed: bool,
    /// Fuel to burn, or to inject and burn, and the part already burnt, kg.
    amount: Real,
    burnt: Real,
    /// Chamber angles where injection and burning start.
    injected: Option<Real>,
    lit: Option<Real>,
    duration: Real,
    /// Elapsed share of the ignition delay.
    waited: Real,
    shape: Option<DieselBurn>,
    /// Pressure and volume at ignition.
    start: [Real; 2],
}

/// Working chamber of a running engine.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Chamber {
    pub gas: Volume,
    /// Chamber angle, zero at the firing top dead centre.
    pub angle: Real,
    fire: Fire,
    trapped: Real,
    peak: Real,
    work: Real,
    /// Work and peak pressure of the last full cycle.
    pub last_work: Real,
    pub last_peak: Real,
}

impl Chamber {
    /// Fuel burns in this chamber.
    pub fn burning(&self) -> bool {
        self.fire.lit.is_some() && self.fire.burnt < 0.99 * self.fire.amount
    }

    /// Chamber angle where burning started in this cycle.
    pub fn lit(&self) -> Option<Real> {
        self.fire.lit
    }

    /// Fuel meant to burn in this cycle and the part burnt, kg.
    pub fn fuel(&self) -> [Real; 2] {
        [self.fire.amount, self.fire.burnt]
    }

    /// Fuel is being sprayed in.
    pub fn injecting(&self) -> bool {
        let end = |start: Real| start + self.fire.duration;
        self.fire
            .injected
            .is_some_and(|start| self.angle < end(start))
    }
}

/// Running totals since the start: energies in J, masses in kg.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tally {
    pub time: Real,
    /// Heating value of the fuel supplied.
    pub fuel: Real,
    /// Enthalpy of the air drawn in and of the gas blown out.
    pub intake: Real,
    pub exhaust: Real,
    /// Enthalpy of the gas lost past the seals to the crankcase.
    pub leak: Real,
    /// Heat into the walls of the chambers, and into those of exhaust pipes with waves.
    pub wall: Real,
    pub pipe_wall: Real,
    /// Work of the gas on the pistons or rotors.
    pub work: Real,
    pub friction: Real,
    pub fuel_mass: Real,
    pub intake_mass: Real,
    pub exhaust_mass: Real,
    pub leak_mass: Real,
}

impl std::ops::Sub for Tally {
    type Output = Self;

    fn sub(self, b: Self) -> Self {
        Self {
            time: self.time - b.time,
            fuel: self.fuel - b.fuel,
            intake: self.intake - b.intake,
            exhaust: self.exhaust - b.exhaust,
            leak: self.leak - b.leak,
            wall: self.wall - b.wall,
            pipe_wall: self.pipe_wall - b.pipe_wall,
            work: self.work - b.work,
            friction: self.friction - b.friction,
            fuel_mass: self.fuel_mass - b.fuel_mass,
            intake_mass: self.intake_mass - b.intake_mass,
            exhaust_mass: self.exhaust_mass - b.exhaust_mass,
            leak_mass: self.leak_mass - b.leak_mass,
        }
    }
}

/// Gas and shaft state of a running engine.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineState {
    /// Shaft angle since the start.
    pub angle: Real,
    pub chambers: Vec<Chamber>,
    pub intake: Volume,
    pub pipes: Vec<Volume>,
    pub collectors: Vec<Volume>,
    /// Mass flow out of each pipe into its collector, and out of each tail
    /// pipe, in the last internal step, kg/s.
    pub pipe_flow: Vec<Real>,
    pub tail_flow: Vec<Real>,
    /// Length of every internal step and the flow out of all tail pipes in it, kept when this is
    /// set, for a caller that wants to hear the exhaust.
    pub record: Option<Vec<[Real; 2]>>,
    /// Gas in the exhaust pipes and then in the tail pipes, if waves are resolved. The volumes in
    /// `pipes` then only repeat the mean state.
    pub ducts: Vec<Duct>,
    pub tally: Tally,
    /// The fuel is cut at the redline.
    pub cut: bool,
}

impl EngineState {
    /// Engine filled with still ambient air, or with mixture up to the chambers.
    pub fn resting(engine: &CombustionEngine) -> Self {
        Self::at(engine, 0.0)
    }

    /// [`Self::resting`] with the shaft at `angle`.
    pub fn at(engine: &CombustionEngine, angle: Real) -> Self {
        let (gas, ambient) = (&engine.gas, &engine.ambient);
        let air = [1.0, 0.0, 0.0];
        let fresh = match &engine.charge {
            Charge::Spark(s) => {
                let fuel = 1.0 / (1.0 + s.excess_air * gas.air_fuel);
                [1.0 - fuel, fuel, 0.0]
            }
            _ => air,
        };
        let m = &engine.manifolds;
        let cycle = engine.mechanism.cycle();
        let chambers = (0..engine.mechanism.chambers())
            .map(|i| {
                let size = engine.chamber_size(i, angle);
                let volume = Volume::filled(gas, fresh, ambient, size);
                Chamber {
                    gas: volume,
                    angle: wrap(angle - engine.mechanism.fires(i), cycle),
                    fire: Fire {
                        armed: true,
                        ..Default::default()
                    },
                    trapped: engine.mechanism.displacement() * ambient.temperature
                        / (ambient.pressure * size),
                    peak: ambient.pressure,
                    last_peak: ambient.pressure,
                    ..Default::default()
                }
            })
            .collect();
        let pipe = |l: &Real| Volume::filled(gas, air, ambient, l * m.pipe_area);
        let still = Volume::filled(gas, air, ambient, 1.0);
        let ducts = m.waves.iter().flat_map(|w| {
            let runners = m.pipes.iter().map(|l| (m.pipe_area, *l));
            let tails = std::iter::repeat_n((m.outlet, w.sounding(m.outlet)), m.collectors());
            runners
                .chain(tails)
                .map(|(area, l)| Duct::new(area, l, w.cell, &still))
        });
        Self {
            angle,
            chambers,
            intake: Volume::filled(gas, fresh, ambient, m.intake),
            pipes: m.pipes.iter().map(pipe).collect(),
            collectors: vec![Volume::filled(gas, air, ambient, m.collector); m.collectors()],
            pipe_flow: vec![0.0; m.pipes.len()],
            tail_flow: vec![0.0; m.collectors()],
            record: None,
            ducts: ducts.collect(),
            tally: Tally::default(),
            cut: false,
        }
    }

    fn volumes(&self) -> impl Iterator<Item = &Volume> {
        let chambers = self.chambers.iter().map(|c| &c.gas);
        chambers
            .chain([&self.intake])
            .chain(self.pipes.iter().filter(|_| self.ducts.is_empty()))
            .chain(&self.collectors)
    }

    /// Energy held by all gas in the engine, J.
    pub fn stored(&self) -> Real {
        let ducts = self.ducts.iter().map(|d| d.held().energy);
        self.volumes().map(|v| v.contents.energy).chain(ducts).sum()
    }

    /// Mass of all gas in the engine, kg.
    pub fn held(&self) -> Real {
        let ducts = self.ducts.iter().map(|d| d.held().total());
        self.volumes()
            .map(|v| v.contents.total())
            .chain(ducts)
            .sum()
    }
}

/// Fuel movements of one chamber in one internal step, kg.
#[derive(Clone, Copy, Debug, Default)]
struct Feed {
    injected: Real,
    burnt: Real,
}

/// Rates of change of all volumes and of the tally.
struct Rates {
    chambers: Vec<Contents>,
    walls: Vec<Real>,
    /// Heat into the pipe walls, W.
    pipe_wall: Real,
    intake: Contents,
    pipes: Vec<Contents>,
    collectors: Vec<Contents>,
    inlet: Contents,
    fuel: Real,
    leak: Contents,
    pipe_flow: Vec<Real>,
    tail_flow: Vec<Contents>,
}

/// Result of running at a fixed speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Operating {
    pub speed: Real,
    /// Mean torque at the shaft, N·m.
    pub torque: Real,
    /// Tally over the last cycle.
    pub cycle: Tally,
    /// Change of the energy held by the gas over that cycle, J.
    pub stored: Real,
    /// Mean peak pressure of the chambers, Pa.
    pub peak: Real,
}

impl Operating {
    pub fn power(&self) -> Real {
        self.torque * self.speed
    }

    /// Fuel per shaft work, g/kWh.
    pub fn consumption(&self) -> Real {
        self.cycle.fuel_mass / self.cycle.time / self.power() * 3.6e9
    }

    /// Shaft work over the heating value of the fuel.
    pub fn efficiency(&self) -> Real {
        self.power() * self.cycle.time / self.cycle.fuel
    }
}

impl CombustionEngine {
    pub fn validate(&self) -> Result<(), &'static str> {
        self.mechanism.validate()?;
        self.intake.validate()?;
        self.exhaust.validate()?;
        match &self.charge {
            Charge::None => {}
            Charge::Spark(s) => s.validate()?,
            Charge::Diesel(d) => d.validate()?,
        }
        let m = &self.manifolds;
        let n = self.mechanism.chambers();
        if m.pipes.len() != n || m.joins.len() != n {
            return Err("every chamber needs one exhaust pipe that joins a collector");
        }
        let positive = [
            self.compression - 1.0,
            self.ambient.pressure,
            self.ambient.temperature,
            self.wall.temperature,
            self.flywheel,
            self.idle,
            self.redline - self.idle,
            self.resolution,
            m.intake,
            m.inlet,
            m.pipe_area,
            m.collector,
            m.outlet,
        ];
        let waves = m.waves.iter().flat_map(|w| [w.cell, w.tail, w.temperature]);
        let mut sizes = positive
            .into_iter()
            .chain(m.pipes.iter().copied())
            .chain(waves);
        if sizes.any(|v| !(v.is_finite() && v > 0.0)) || self.leak < 0.0 {
            return Err("engine sizes, speeds and ambient air must be positive");
        }
        Ok(())
    }

    /// Displacement of all chambers, m³.
    pub fn displacement(&self) -> Real {
        self.mechanism.chambers() as Real * self.mechanism.displacement()
    }

    /// Smallest volume of a chamber, m³.
    pub fn clearance(&self) -> Real {
        self.mechanism.displacement() / (self.compression - 1.0)
    }

    fn chamber_size(&self, i: usize, angle: Real) -> Real {
        self.clearance() + self.mechanism.swept(i, angle)[0]
    }

    /// Brake mean effective pressure of a mean shaft torque, Pa.
    pub fn mean_pressure(&self, torque: Real) -> Real {
        torque * self.mechanism.cycle() / self.displacement()
    }

    /// Inertia at the shaft at a shaft angle.
    pub fn inertia(&self, angle: Real) -> Real {
        self.flywheel + self.mechanism.inertia(angle)
    }

    /// Friction torque at a shaft speed.
    pub fn drag(&self, state: &EngineState, speed: Real) -> Real {
        let [_, piston_speed] = self.mechanism.gas_motion(speed);
        let n = state.chambers.len() as Real;
        let peak = state.chambers.iter().map(|c| c.last_peak).sum::<Real>() / n;
        self.friction.pressure(peak, piston_speed) * self.displacement() / self.mechanism.cycle()
            * (speed / BREAKAWAY).min(1.0)
    }

    /// Runs the gas over `dt` with the shaft turning at `speed` and returns the
    /// mean torque of gas, moving masses and friction on the shaft.
    pub fn advance(
        &self,
        state: &mut EngineState,
        controls: Controls,
        speed: Real,
        dt: Real,
    ) -> ShaftStep {
        self.advance_with(state, controls, speed, dt, |_, _| {})
    }

    /// [`Self::advance`], calling `seen` with the state and its length after
    /// every internal step.
    pub fn advance_with(
        &self,
        state: &mut EngineState,
        controls: Controls,
        speed: Real,
        dt: Real,
        mut seen: impl FnMut(&EngineState, Real),
    ) -> ShaftStep {
        let speed = speed.max(0.0);
        let turn = speed * dt;
        let count = (turn / self.resolution).max(dt / LONGEST).ceil().max(1.0);
        let h = dt / count;
        let start = state.angle;
        let mut push = 0.0;
        let mut record = state.record.take();
        for _ in 0..count as usize {
            push += self.substep(state, controls, speed, h);
            seen(state, h);
            if let Some(record) = &mut record {
                record.push([h, state.tail_flow.iter().sum()]);
            }
        }
        state.record = record;
        let drag = self.drag(state, speed);
        state.tally.friction += drag * turn;
        let middle = self.inertia(start + 0.5 * turn);
        let torque = if turn > 0.0 {
            let change = self.mechanism.inertia(state.angle) - self.mechanism.inertia(start);
            (push - 0.5 * speed * speed * change) / turn
        } else {
            let chambers = state.chambers.iter().enumerate();
            chambers
                .map(|(i, c)| {
                    let over = c.gas.pressure() - self.ambient.pressure;
                    over * self.mechanism.swept(i, state.angle)[1]
                })
                .sum()
        };
        ShaftStep {
            torque: torque - drag,
            inertia: middle,
        }
    }

    /// The engine with internal steps of 1.5 degrees instead of 0.5, for live use: about a third
    /// of the cost at high speed.
    pub fn live(self) -> Self {
        Self {
            resolution: 1.5_f64.to_radians(),
            ..self
        }
    }

    /// The engine with waves in its exhaust pipes, which carry the pressure of one cylinder to the
    /// others and back, and give the exhaust its tone.
    pub fn with_waves(mut self, waves: Waves) -> Self {
        self.manifolds.waves = Some(waves);
        self
    }

    /// Runs engine and shaft together over `dt` for a caller that steps rarely, such as a game or
    /// a robot loop. The shaft turns on after every internal step under `load`, the torque taken
    /// from it at a given speed, with `inertia` added to that of the engine. Updates `speed` and
    /// returns the mean torque of the engine.
    pub fn drive(
        &self,
        state: &mut EngineState,
        controls: Controls,
        speed: &mut Real,
        load: impl Fn(Real) -> Real,
        inertia: Real,
        dt: Real,
    ) -> Real {
        let (mut left, mut impulse) = (dt, 0.0);
        while left > 1e-12 {
            let h = LONGEST
                .min(self.resolution / speed.abs().max(1e-9))
                .min(left);
            let step = self.advance(state, controls, *speed, h);
            let push = step.torque - load(*speed);
            *speed = (*speed + h * push / (step.inertia + inertia)).max(0.0);
            impulse += h * step.torque;
            left -= h;
        }
        impulse / dt
    }

    /// One internal step by the explicit midpoint rule; returns the work of the
    /// gas against the crankcase pressure.
    fn substep(&self, state: &mut EngineState, controls: Controls, speed: Real, h: Real) -> Real {
        let turn = speed * h;
        state.cut = speed > if state.cut { 0.98 } else { 1.0 } * self.redline;
        let running = controls.running && !state.cut;
        let n = state.chambers.len();
        let feeds: Vec<Feed> = (0..n)
            .map(|i| {
                self.feed(
                    &mut state.chambers[i],
                    controls.throttle,
                    running,
                    speed,
                    turn,
                )
            })
            .collect();
        self.flow(state, controls.throttle, running, speed, h, &feeds)
    }

    /// Moves all gas on by `h` with the given fuel movements.
    fn flow(
        &self,
        state: &mut EngineState,
        pedal: Real,
        running: bool,
        speed: Real,
        h: Real,
        feeds: &[Feed],
    ) -> Real {
        let (n, turn) = (state.chambers.len(), speed * h);
        let angle = state.angle;
        let slope = |i: usize, a: Real| self.mechanism.swept(i, a)[1] * speed;
        let sizes = |a: Real| (0..n).map(|i| self.chamber_size(i, a)).collect::<Vec<_>>();
        let mut ducts = std::mem::take(&mut state.ducts);
        let first = self.rates(state, &ducts, pedal, running, speed, angle, feeds, h);
        let mut half = state.clone();
        half.step(
            &self.gas,
            &first,
            0.5 * h,
            &sizes(angle + 0.5 * turn),
            |i, s| s.chambers[i].gas.pressure() * slope(i, angle),
        );
        let middle = angle + 0.5 * turn;
        let mut second = self.rates(&half, &ducts, pedal, running, speed, middle, feeds, h);
        let end = sizes(angle + turn);
        let mut push = 0.0;
        for i in 0..n {
            let grown = end[i] - state.chambers[i].gas.size;
            let p = half.chambers[i].gas.pressure();
            state.chambers[i].work += p * grown;
            state.tally.work += p * grown;
            push += (p - self.ambient.pressure) * grown;
        }
        let before: Vec<Real> = state.chambers.iter().map(|c| c.gas.size).collect();
        state.step(&self.gas, &second, h, &end, |i, _| {
            half.chambers[i].gas.pressure() * (end[i] - before[i]) / h
        });
        if let Some(waves) = &self.manifolds.waves {
            self.move_waves(state, waves, &mut ducts, &mut second, h);
        }
        state.ducts = ducts;
        state.angle += turn;
        state.count(&self.gas, &second, h);
        self.turn_chambers(state, turn);
        push
    }

    /// Moves the gas in the pipes on by `h`, fed by the valves at the given rates, and what
    /// goes through their other ends into and out of the collectors.
    fn move_waves(
        &self,
        state: &mut EngineState,
        waves: &Waves,
        ducts: &mut [Duct],
        rates: &mut Rates,
        h: Real,
    ) {
        let (gas, m) = (&self.gas, &self.manifolds);
        let still = Volume::filled(gas, [1.0, 0.0, 0.0], &self.ambient, 1.0);
        let mut gains = vec![Contents::default(); state.collectors.len()];
        let mut lost = 0.0;
        let (runners, tails) = ducts.split_at_mut(m.pipes.len());
        for (i, duct) in runners.iter_mut().enumerate() {
            let j = m.joins[i];
            let edges = [Edge::Flow(rates.pipes[i]), Edge::Open(&state.collectors[j])];
            let (came, heat) = duct.advance(gas, waves, edges, h);
            gains[j] = gains[j].plus(&came[1], -1.0 / h);
            rates.pipe_flow[i] = -came[1].total() / h;
            lost += heat;
            state.pipes[i] = duct.mixed(gas);
        }
        for (j, duct) in tails.iter_mut().enumerate() {
            let edges = [Edge::Open(&state.collectors[j]), Edge::Open(&still)];
            let (came, heat) = duct.advance(gas, waves, edges, h);
            gains[j] = gains[j].plus(&came[0], -1.0 / h);
            rates.tail_flow[j] = Contents::default().plus(&came[1], -1.0 / h);
            lost += heat;
        }
        for (v, gain) in state.collectors.iter_mut().zip(&gains) {
            *v = v.after(gas, gain, h, v.size);
        }
        rates.pipe_wall = lost / h;
    }

    /// Moves the chamber angles on and latches what later angles refer to.
    fn turn_chambers(&self, state: &mut EngineState, turn: Real) {
        let cycle = self.mechanism.cycle();
        for (i, c) in state.chambers.iter_mut().enumerate() {
            let was_open = self.intake.openness(c.angle, cycle) > 0.0;
            let next = wrap(state.angle - self.mechanism.fires(i), cycle);
            c.peak = c.peak.max(c.gas.pressure());
            if turn > 0.0 && next < c.angle {
                c.last_work = c.work;
                c.last_peak = c.peak;
                c.work = 0.0;
                c.peak = 0.0;
                c.fire = Fire {
                    armed: true,
                    ..Default::default()
                };
            }
            c.angle = next;
            if was_open && self.intake.openness(next, cycle) <= 0.0 {
                c.trapped = self.mechanism.displacement() * c.gas.temperature()
                    / (c.gas.pressure() * c.gas.size);
            }
        }
    }

    /// Fuel that a chamber gets and burns while it turns by `turn`.
    fn feed(
        &self,
        c: &mut Chamber,
        throttle: Real,
        running: bool,
        speed: Real,
        turn: Real,
    ) -> Feed {
        let (from, to) = (c.angle, c.angle + turn);
        let [air, fuel, burnt] = c.gas.contents.mass;
        let burnable = fuel.min(air / self.gas.air_fuel).max(0.0);
        let state = [c.gas.pressure(), c.gas.size];
        let fire = &mut c.fire;
        match &self.charge {
            Charge::None => Feed::default(),
            Charge::Spark(spark) => {
                let [start, duration] = spark.window(speed);
                if fire.armed && to > start && from < 0.25 * PI && turn > 0.0 {
                    fire.armed = false;
                    let rich = fuel * self.gas.air_fuel / air.max(1e-12);
                    let mixed = burnt < 0.5 * c.gas.contents.total();
                    if running
                        && mixed
                        && (self.gas.flammable[0]..=self.gas.flammable[1]).contains(&rich)
                    {
                        fire.amount = spark.completeness * burnable;
                        fire.lit = Some(start.max(from));
                        fire.duration = duration;
                        fire.start = state;
                    }
                }
                let Some(lit) = fire.lit else {
                    return Feed::default();
                };
                let share = spark.wiebe.burnt((to - lit) / fire.duration);
                let burnt = (share * fire.amount - fire.burnt).clamp(0.0, burnable);
                fire.burnt += burnt;
                Feed {
                    injected: 0.0,
                    burnt,
                }
            }
            Charge::Diesel(diesel) => {
                if fire.armed && to > diesel.injection && from < 0.25 * PI && turn > 0.0 {
                    fire.armed = false;
                    if running {
                        let amount = diesel.charge(&self.gas, self.idle, throttle, speed, air);
                        fire.amount = amount;
                        fire.duration = diesel.duration * amount / diesel.full;
                        fire.injected = (amount > 0.0).then_some(diesel.injection.max(from));
                        fire.start = state;
                    }
                }
                let Some(start) = fire.injected else {
                    return Feed::default();
                };
                let end = start + fire.duration;
                let sprayed = (to.min(end) - from.max(start)).max(0.0) / fire.duration;
                let injected = sprayed * fire.amount;
                if fire.lit.is_none() {
                    let [_, piston_speed] = self.mechanism.gas_motion(speed);
                    let t = c.gas.thermo.temperature;
                    let delay = ignition_delay(state[0], t, piston_speed, self.gas.cetane);
                    let share = (to - from.max(start)) / delay;
                    if fire.waited + share >= 1.0 {
                        let lit = from.max(start) + (1.0 - fire.waited) * delay;
                        let rich = fire.amount * self.gas.air_fuel / air.max(1e-12);
                        fire.lit = Some(lit);
                        fire.shape = Some(DieselBurn::new(rich, (lit - start) / speed, speed));
                        fire.start = state;
                    }
                    fire.waited += share;
                }
                let burnt = match (fire.lit, &fire.shape) {
                    (Some(lit), Some(shape)) => {
                        let share = diesel.completeness * shape.burnt(to - lit);
                        let ready = (fuel + injected).min(air / self.gas.air_fuel).max(0.0);
                        (share * fire.amount - fire.burnt).clamp(0.0, ready)
                    }
                    _ => 0.0,
                };
                fire.burnt += burnt;
                Feed { injected, burnt }
            }
        }
    }

    /// Heat flow from the gas of a chamber into its walls, W.
    fn wall_heat(&self, c: &Chamber, angle: Real, speed: Real, open: bool) -> Real {
        let [bore, piston_speed] = self.mechanism.gas_motion(speed);
        let v = &c.gas;
        let excess = match c.fire.lit {
            Some(_) if !open => {
                v.pressure() - c.fire.start[0] * (c.fire.start[1] / v.size).powf(MOTORED)
            }
            _ => 0.0,
        };
        let coefficient = self.wall.law.coefficient(&Exchange {
            pressure: v.pressure(),
            temperature: v.temperature(),
            volume: v.size,
            bore,
            piston_speed,
            open,
            trapped: c.trapped,
            excess: if angle > -PI { excess } else { 0.0 },
        });
        self.wall.scale
            * coefficient
            * self.mechanism.wall_area(v.size)
            * (v.temperature() - self.wall.temperature)
    }

    /// Flows and heat at one stage. The work of the chambers is left to the caller.
    fn rates(
        &self,
        s: &EngineState,
        ducts: &[Duct],
        pedal: Real,
        running: bool,
        speed: Real,
        angle: Real,
        feeds: &[Feed],
        h: Real,
    ) -> Rates {
        let (gas, m, cycle) = (&self.gas, &self.manifolds, self.mechanism.cycle());
        let still = Volume::filled(gas, [1.0, 0.0, 0.0], &self.ambient, 1.0);
        let n = s.chambers.len();
        let mut chambers = vec![Contents::default(); n];
        let mut walls = vec![0.0; n];
        let mut pipes = vec![Contents::default(); n];
        let mut collectors = vec![Contents::default(); s.collectors.len()];
        let throat = m.throttle.map_or(m.inlet, |t| {
            t.flow_area(pedal, self.idle, speed).min(m.inlet)
        });
        let inlet = between(&still, &s.intake, throat);
        let mut intake = inlet;
        let mut fuel = 0.0;
        if let Charge::Spark(spark) = &self.charge
            && running
        {
            fuel = inlet.total().max(0.0) / (gas.air_fuel * spark.excess_air);
            intake.mass[1] += fuel;
            intake.energy += fuel * gas.heating;
        }
        for (i, c) in s.chambers.iter().enumerate() {
            let local = wrap(angle - self.mechanism.fires(i), cycle);
            let areas = [&self.intake, &self.exhaust].map(|p| p.area(local, cycle));
            let into = between(&s.intake, &c.gas, areas[0]);
            let out = match ducts.get(i) {
                Some(duct) => duct.through(&c.gas, areas[1]),
                None => between(&c.gas, &s.pipes[i], areas[1]),
            };
            intake = intake.plus(&into, -1.0);
            chambers[i] = chambers[i].plus(&into, 1.0).plus(&out, -1.0);
            pipes[i] = pipes[i].plus(&out, 1.0);
            walls[i] = self.wall_heat(c, local, speed, areas[0] + areas[1] > 0.0);
            chambers[i].energy -= walls[i];
            let feed = &feeds[i];
            let (sprayed, burnt) = (feed.injected / h, feed.burnt / h);
            chambers[i].mass[0] -= gas.air_fuel * burnt;
            chambers[i].mass[1] += sprayed - burnt;
            chambers[i].mass[2] += (1.0 + gas.air_fuel) * burnt;
            chambers[i].energy += sprayed * gas.heating;
            fuel += sprayed;
        }
        let mut leak = Contents::default();
        if self.leak > 0.0 {
            for (a, b) in self.mechanism.seals() {
                let other = b.map_or(&still, |b| &s.chambers[b].gas);
                let lost = between(&s.chambers[a].gas, other, self.leak);
                chambers[a] = chambers[a].plus(&lost, -1.0);
                match b {
                    Some(b) => chambers[b] = chambers[b].plus(&lost, 1.0),
                    None => leak = leak.plus(&lost, 1.0),
                }
            }
        }
        let mut pipe_flow = vec![0.0; n];
        for i in (0..n).filter(|_| ducts.is_empty()) {
            let j = m.joins[i];
            let out = between(&s.pipes[i], &s.collectors[j], m.pipe_area);
            pipes[i] = pipes[i].plus(&out, -1.0);
            collectors[j] = collectors[j].plus(&out, 1.0);
            pipe_flow[i] = out.total();
        }
        let tail_flow: Vec<Contents> = s
            .collectors
            .iter()
            .zip(&mut collectors)
            .map(|(v, rate)| {
                if !ducts.is_empty() {
                    return Contents::default();
                }
                let out = between(v, &still, m.outlet);
                *rate = rate.plus(&out, -1.0);
                out
            })
            .collect();
        Rates {
            chambers,
            walls,
            pipe_wall: 0.0,
            intake,
            pipes,
            collectors,
            inlet,
            fuel,
            leak,
            pipe_flow,
            tail_flow,
        }
    }

    /// Runs at a fixed speed for `cycles` cycles and reports the last one.
    pub fn hold(&self, controls: Controls, speed: Real, cycles: usize) -> Operating {
        self.hold_from(&mut EngineState::resting(self), controls, speed, cycles)
    }

    /// [`Self::hold`] from a given state.
    pub fn hold_from(
        &self,
        state: &mut EngineState,
        controls: Controls,
        speed: Real,
        cycles: usize,
    ) -> Operating {
        const PARTS: usize = 72;
        let dt = self.mechanism.cycle() / (speed * PARTS as Real);
        for _ in 0..PARTS * cycles.saturating_sub(1) {
            self.advance(state, controls, speed, dt);
        }
        let (tally, stored) = (state.tally, state.stored());
        let mut torque = 0.0;
        for _ in 0..PARTS {
            torque += self.advance(state, controls, speed, dt).torque / PARTS as Real;
        }
        let n = state.chambers.len() as Real;
        Operating {
            speed,
            torque,
            cycle: state.tally - tally,
            stored: state.stored() - stored,
            peak: state.chambers.iter().map(|c| c.last_peak).sum::<Real>() / n,
        }
    }

    /// Shaft speed in rad/s from turns per minute.
    pub fn from_rpm(rpm: Real) -> Real {
        rpm * TAU / 60.0
    }
}

impl EngineState {
    /// Applies rates for `h` with the chambers at new `sizes`, where `power`
    /// gives the work rate of each chamber.
    fn step(
        &mut self,
        gas: &Gas,
        rates: &Rates,
        h: Real,
        sizes: &[Real],
        power: impl Fn(usize, &Self) -> Real,
    ) {
        for i in 0..self.chambers.len() {
            let mut rate = rates.chambers[i];
            rate.energy -= power(i, self);
            self.chambers[i].gas = self.chambers[i].gas.after(gas, &rate, h, sizes[i]);
        }
        self.intake = self.intake.after(gas, &rates.intake, h, self.intake.size);
        let pipes = self.pipes.iter_mut().zip(&rates.pipes);
        let collectors = self.collectors.iter_mut().zip(&rates.collectors);
        for (v, rate) in pipes.chain(collectors) {
            *v = v.after(gas, rate, h, v.size);
        }
    }

    /// Adds the flows of one step to the tally.
    fn count(&mut self, gas: &Gas, rates: &Rates, h: Real) {
        let t = &mut self.tally;
        t.time += h;
        t.fuel += h * rates.fuel * gas.heating;
        t.fuel_mass += h * rates.fuel;
        t.intake += h * rates.inlet.energy;
        t.intake_mass += h * rates.inlet.total();
        t.leak += h * rates.leak.energy;
        t.leak_mass += h * rates.leak.total();
        t.wall += h * rates.walls.iter().sum::<Real>();
        t.pipe_wall += h * rates.pipe_wall;
        for (flow, out) in self.tail_flow.iter_mut().zip(&rates.tail_flow) {
            t.exhaust += h * out.energy;
            t.exhaust_mass += h * out.total();
            *flow = out.total();
        }
        self.pipe_flow.copy_from_slice(&rates.pipe_flow);
    }
}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod tests;
