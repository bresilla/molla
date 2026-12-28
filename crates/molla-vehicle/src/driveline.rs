//! Driveline of a wheeled machine: engine, automatic clutch,
//! torque converter or hydrostatic transmission, gearbox, a tree of open,
//! locked or limited-slip differentials, a power take-off, threshold ABS and
//! Ackermann steering geometry.
//!
//! Speeds are in rad/s, torques in N·m and inertias in kg·m². Wheel speeds and
//! torques are signed positive in the forward rolling direction.

use crate::engine_model::{EngineModel, EngineRun};
use molla_math::Real;

/// Piecewise-linear curve over a nonnegative increasing abscissa: engine
/// torque against crank speed, or a converter characteristic against speed ratio.
#[derive(Clone, Debug, PartialEq)]
pub struct TorqueCurve {
    points: Vec<[Real; 2]>,
}

impl TorqueCurve {
    /// Builds a curve from `[speed, torque]` points with increasing speeds.
    pub fn new(points: Vec<[Real; 2]>) -> Result<Self, &'static str> {
        if points.is_empty() {
            return Err("torque curve needs at least one point");
        }
        if points.iter().flatten().any(|v| !v.is_finite()) {
            return Err("torque curve points must be finite");
        }
        if points.windows(2).any(|w| w[1][0] <= w[0][0]) || points[0][0] < 0.0 {
            return Err("torque curve speeds must be nonnegative and increasing");
        }
        Ok(Self { points })
    }

    /// Torque at `speed`, held at the end values outside the table.
    pub fn torque(&self, speed: Real) -> Real {
        let p = &self.points;
        let i = p.partition_point(|q| q[0] <= speed);
        if i == 0 {
            return p[0][1];
        }
        if i == p.len() {
            return p[p.len() - 1][1];
        }
        let [s0, t0] = p[i - 1];
        let [s1, t1] = p[i];
        t0 + (t1 - t0) * (speed - s0) / (s1 - s0)
    }

    pub fn peak(&self) -> Real {
        self.points.iter().map(|p| p[1]).fold(Real::MIN, Real::max)
    }
}

/// Combustion engine with an idle governor, a rev limiter and closed-throttle drag.
#[derive(Clone, Debug, PartialEq)]
pub struct Engine {
    pub curve: TorqueCurve,
    pub inertia: Real,
    pub idle: Real,
    pub redline: Real,
    /// Drag torque per crank speed at closed throttle, N·m·s/rad.
    pub drag: Real,
}

impl Engine {
    /// Crank torque at `speed` for a throttle in [0, 1]. Full-load torque falls
    /// linearly to zero over the last 5% of speed below the redline.
    pub fn torque(&self, speed: Real, throttle: Real) -> Real {
        let governor = ((self.idle - speed) / (0.1 * self.idle)).clamp(0.0, 1.0);
        let throttle = throttle.clamp(0.0, 1.0).max(governor);
        let droop = ((self.redline - speed) / (0.05 * self.redline)).clamp(0.0, 1.0);
        let fuel = droop * self.curve.torque(speed.max(0.0));
        throttle * fuel - (1.0 - throttle) * self.drag * speed.max(0.0)
    }

    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        let finite = [self.inertia, self.idle, self.redline, self.drag];
        if finite.iter().any(|v| !v.is_finite()) || self.inertia <= 0.0 || self.drag < 0.0 {
            return Err("engine inertia must be positive and drag nonnegative");
        }
        if self.idle <= 0.0 || self.redline <= self.idle {
            return Err("engine idle must be positive and below the redline");
        }
        Ok(())
    }
}

/// Friction clutch that engages with crank speed, as an automatic launch clutch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clutch {
    /// Torque per unit slip speed when fully engaged, N·m·s/rad.
    pub stiffness: Real,
    /// Largest torque the engaged clutch carries, N·m.
    pub capacity: Real,
    /// Crank speeds where engagement starts and where it is complete.
    pub engage: [Real; 2],
}

impl Clutch {
    /// Engagement in [0, 1] at a crank speed.
    pub fn engagement(&self, speed: Real) -> Real {
        let t = ((speed - self.engage[0]) / (self.engage[1] - self.engage[0])).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    fn validate(&self) -> Result<(), &'static str> {
        if !(self.stiffness > 0.0 && self.capacity > 0.0 && self.engage[0] < self.engage[1]) {
            return Err("clutch stiffness and capacity must be positive and engage increasing");
        }
        Ok(())
    }
}

/// Power take-off: a shaft geared to the crank ahead of the main coupling,
/// through a wet clutch whose engagement is commanded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pto {
    /// Crank speed over PTO shaft speed.
    pub ratio: Real,
    /// Share of the power that passes, in either direction.
    pub efficiency: Real,
    /// Crank-side clutch torque per unit slip speed when fully engaged, N·m·s/rad.
    pub stiffness: Real,
    /// Largest crank-side torque of the fully engaged clutch, N·m.
    pub capacity: Real,
}

impl Pto {
    /// Torque on the PTO shaft over the geared torque of its clutch, for a clutch `torque` while
    /// the shaft turns at `speed`: like [`Gearbox::passing`].
    pub fn passing(&self, torque: Real, speed: Real) -> Real {
        passing(self.efficiency, torque, self.ratio * speed)
    }

    fn validate(&self) -> Result<(), &'static str> {
        if !(self.ratio.is_finite() && self.ratio > 0.0) {
            return Err("PTO ratio must be positive");
        }
        if !(self.efficiency > 0.0 && self.efficiency <= 1.0) {
            return Err("PTO efficiency must be in (0, 1]");
        }
        if !(self.stiffness > 0.0 && self.capacity > 0.0) {
            return Err("PTO clutch stiffness and capacity must be positive");
        }
        Ok(())
    }
}

/// PTO shaft for one step with its commanded clutch engagement in [0, 1].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PtoDrive {
    pub engagement: Real,
    pub shaft: WheelShaft,
}

/// Hydrodynamic torque converter. The impeller takes `C(SR) w_I^2` from the
/// crank and the turbine gives `TR(SR)` times that to the gearbox, where the
/// speed ratio `SR` is turbine over impeller speed.
#[derive(Clone, Debug, PartialEq)]
pub struct TorqueConverter {
    /// Impeller torque over impeller speed squared, `1 / K^2` for a capacity
    /// factor `K`, against speed ratio; zero at the coupling point and negative
    /// beyond it, where the turbine overruns.
    pub impeller: TorqueCurve,
    /// Turbine over impeller torque against speed ratio.
    pub torque_ratio: TorqueCurve,
    /// Lock-up clutch in parallel with the fluid path, engaged by turbine speed.
    pub lockup: Option<Clutch>,
}

impl TorqueConverter {
    /// Impeller and turbine torque at impeller speed `impeller` and turbine speed
    /// `turbine`; speed ratios outside the tables read their end values.
    pub fn torques(&self, impeller: Real, turbine: Real) -> [Real; 2] {
        if impeller <= 0.0 {
            return [0.0, 0.0];
        }
        let ratio = turbine / impeller;
        let pump = self.impeller.torque(ratio) * impeller * impeller;
        [pump, self.torque_ratio.torque(ratio) * pump]
    }

    fn validate(&self) -> Result<(), &'static str> {
        if self.torque_ratio.points.iter().any(|p| p[1] < 0.0) {
            return Err("converter torque ratio must be nonnegative");
        }
        self.lockup.as_ref().map_or(Ok(()), Clutch::validate)
    }
}

/// Hydrostatic transmission: a variable pump on the crank feeds a fixed motor
/// on the gearbox input through a closed loop. Loop pressure `p` follows
/// `C dp/dt = n D_p w_e - D_m w_m - L p` for a pump stroke `n` in [-1, 1] and is
/// held within the relief pressure; the pump takes `n D_p p` from the crank and
/// the motor gives `D_m p` to the gearbox.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hydrostatic {
    /// Pump displacement at full stroke, m³/rad.
    pub pump: Real,
    /// Motor displacement, m³/rad.
    pub motor: Real,
    /// Leakage across the loop per unit pressure, m³/(s·Pa).
    pub leakage: Real,
    /// Loop volume over the effective bulk modulus, m³/Pa.
    pub compliance: Real,
    /// Relief pressure, Pa.
    pub relief: Real,
}

impl Hydrostatic {
    fn validate(&self) -> Result<(), &'static str> {
        let positive = [self.pump, self.motor, self.compliance, self.relief];
        if positive.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err("hydrostatic displacements, compliance and relief must be positive");
        }
        if !(self.leakage.is_finite() && self.leakage >= 0.0) {
            return Err("hydrostatic leakage must be nonnegative");
        }
        Ok(())
    }
}

/// One wet clutch for each gear. A change under load goes over without a break in torque: the
/// clutch of the old gear slips with part of its torque until the crank has reached the speed
/// of the new gear, then hands over to the clutch of that gear.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Powershift {
    pub clutch: Clutch,
    /// Share of its torque that the old clutch keeps while the crank changes speed.
    pub hold: Real,
    /// Time in which one clutch hands over to the other, s.
    pub swap: Real,
    /// Longest time that the crank has to reach the new speed, s.
    pub patience: Real,
}

/// Change of gear on its way.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Change {
    /// Ratio of the old gear.
    ratio: Real,
    /// Largest torque of its clutch until the hand-over, N·m.
    held: Real,
    waited: Real,
    /// How far the hand-over is, from 0 to 1.
    swapped: Real,
}

/// Coupling between the crank and the gearbox input.
#[derive(Clone, Debug, PartialEq)]
pub enum Coupling {
    Clutch(Clutch),
    Converter(TorqueConverter),
    Hydrostatic(Hydrostatic),
    Powershift(Powershift),
}

/// Selected gear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gear {
    Reverse,
    Neutral,
    /// Forward gear, starting at 1.
    Forward(usize),
}

/// Stepped gearbox with final drive and speed-based automatic shifting.
#[derive(Clone, Debug, PartialEq)]
pub struct Gearbox {
    /// Forward ratios, crank speed over output speed, decreasing.
    pub forward: Vec<Real>,
    pub reverse: Real,
    pub final_drive: Real,
    /// Share of the power that the gears pass on, in either direction. The loss fades out when
    /// their input turns slower than 2 rad/s, and gears that stand still lose nothing.
    pub efficiency: Real,
    /// Crank speeds that trigger an automatic up and down shift.
    pub shift_up: Real,
    pub shift_down: Real,
    /// Shortest time between automatic shifts, s.
    pub shift_time: Real,
}

/// Speed of the input of gears below which its losses fade, rad/s.
const CREEP: Real = 2.0;

/// Torque behind gears over the geared torque ahead of them, for a `torque` on their input that
/// turns at `speed`: the efficiency when power goes forward, its inverse when it comes back, and
/// 1 at standstill, with a smooth passage below [`CREEP`].
pub(crate) fn passing(efficiency: Real, torque: Real, speed: Real) -> Real {
    let way = (speed / CREEP).clamp(-1.0, 1.0);
    efficiency.powf(way * torque.signum())
}

impl Gearbox {
    /// Signed crank-to-differential ratio of a gear; zero in neutral.
    pub fn ratio(&self, gear: Gear) -> Real {
        match gear {
            Gear::Reverse => -self.reverse * self.final_drive,
            Gear::Neutral => 0.0,
            Gear::Forward(n) => self.forward[n - 1] * self.final_drive,
        }
    }

    /// Torque behind this gearbox over the geared torque ahead of it, for a `torque` on its input
    /// that turns at `speed`: the efficiency when power goes to the wheels, its inverse when the
    /// wheels drive the crank, and 1 at standstill.
    pub fn passing(&self, torque: Real, speed: Real) -> Real {
        passing(self.efficiency, torque, speed)
    }

    fn validate(&self) -> Result<(), &'static str> {
        let ratios = self
            .forward
            .iter()
            .chain([&self.reverse, &self.final_drive]);
        if self.forward.is_empty() || ratios.clone().any(|r| !r.is_finite() || *r <= 0.0) {
            return Err("gear ratios must be positive");
        }
        if !(self.efficiency > 0.0 && self.efficiency <= 1.0) {
            return Err("gearbox efficiency must be in (0, 1]");
        }
        if !(self.shift_down > 0.0 && self.shift_down < self.shift_up && self.shift_time >= 0.0) {
            return Err("shift speeds must satisfy 0 < down < up");
        }
        Ok(())
    }
}

/// Coupling between the two outputs of a differential.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Differential {
    Open,
    Locked,
    /// Moves up to `(preload + |T|·(bias − 1)/(bias + 1)) / 2` from the faster output to the slower.
    LimitedSlip {
        preload: Real,
        bias: Real,
    },
}

/// One output shaft of a differential.
#[derive(Clone, Debug, PartialEq)]
pub enum Output {
    /// Index into the wheel slice the driveline is stepped with.
    Wheel(usize),
    Diff(Box<DiffNode>),
    /// Behind a gear that turns it this many times for each turn of the carrier.
    Geared(Real, Box<DiffNode>),
}

/// A differential splitting its carrier torque between two outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct DiffNode {
    pub kind: Differential,
    /// Torque fraction sent to `a` before locking.
    pub share: Real,
    pub a: Output,
    pub b: Output,
}

/// Driven shaft the driveline reads, a wheel or the PTO, about its axle.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WheelShaft {
    pub speed: Real,
    pub inertia: Real,
    /// External torque on the shaft this step: the tyre on a wheel, the implement on the PTO.
    pub load: Real,
}

#[derive(Clone, Copy)]
struct Branch {
    speed: Real,
    inertia: Real,
    load: Real,
}

/// Crank speed, inertia and torque as one step of the coupling sees them.
#[derive(Clone, Copy)]
struct Crank {
    speed: Real,
    inertia: Real,
    torque: Real,
}

impl Output {
    fn branch(&self, wheels: &[WheelShaft]) -> Branch {
        match self {
            Output::Wheel(i) => {
                let w = wheels[*i];
                Branch {
                    speed: w.speed,
                    inertia: w.inertia,
                    load: w.load,
                }
            }
            Output::Diff(node) => node.branch(wheels),
            Output::Geared(faster, node) => {
                let b = node.branch(wheels);
                Branch {
                    speed: b.speed / faster,
                    inertia: b.inertia * faster * faster,
                    load: b.load * faster,
                }
            }
        }
    }

    fn distribute(&self, torque: Real, wheels: &[WheelShaft], dt: Real, out: &mut [Real]) {
        match self {
            Output::Wheel(i) => out[*i] += torque,
            Output::Diff(node) => node.distribute(torque, wheels, dt, out),
            Output::Geared(faster, node) => node.distribute(torque / faster, wheels, dt, out),
        }
    }

    fn wheels(&self, found: &mut Vec<usize>) {
        match self {
            Output::Wheel(i) => found.push(*i),
            Output::Diff(node) | Output::Geared(_, node) => node.wheels(found),
        }
    }
}

impl DiffNode {
    pub fn new(kind: Differential, a: Output, b: Output) -> Self {
        Self {
            kind,
            share: 0.5,
            a,
            b,
        }
    }

    /// Two wheels on one axle.
    pub fn axle(kind: Differential, left: usize, right: usize) -> Self {
        Self::new(kind, Output::Wheel(left), Output::Wheel(right))
    }

    /// Carrier speed, inertia and load seen through the two outputs.
    fn branch(&self, wheels: &[WheelShaft]) -> Branch {
        let (a, b, s) = (self.a.branch(wheels), self.b.branch(wheels), self.share);
        let speed = s * a.speed + (1.0 - s) * b.speed;
        let inertia = if self.kind == Differential::Locked {
            a.inertia + b.inertia
        } else {
            1.0 / (s * s / a.inertia + (1.0 - s) * (1.0 - s) / b.inertia)
        };
        let load = if self.kind == Differential::Locked {
            a.load + b.load
        } else {
            inertia * (s * a.load / a.inertia + (1.0 - s) * b.load / b.inertia)
        };
        Branch {
            speed,
            inertia,
            load,
        }
    }

    /// Torque on each output; locking aims both output speeds to meet after `dt`.
    fn split(&self, torque: Real, wheels: &[WheelShaft], dt: Real) -> [Real; 2] {
        let (ta, tb) = (self.share * torque, (1.0 - self.share) * torque);
        if self.kind == Differential::Open {
            return [ta, tb];
        }
        let (a, b) = (self.a.branch(wheels), self.b.branch(wheels));
        let gap =
            (b.speed - a.speed) + dt * ((tb + b.load) / b.inertia - (ta + a.load) / a.inertia);
        let lock = gap / (dt * (1.0 / a.inertia + 1.0 / b.inertia));
        let lock = match self.kind {
            Differential::LimitedSlip { preload, bias } => {
                let cap = 0.5 * (preload + torque.abs() * (bias - 1.0) / (bias + 1.0));
                lock.clamp(-cap, cap)
            }
            _ => lock,
        };
        [ta + lock, tb - lock]
    }

    /// Adds the torque of each wheel for `torque` on the carrier to `out`, over a step `dt`.
    ///
    /// For wheels without a driveline of their own. [`WheelShaft::load`] has to hold the torque of
    /// the ground in this step; from the step before, a locked pair stays together up to its change.
    pub fn distribute(&self, torque: Real, wheels: &[WheelShaft], dt: Real, out: &mut [Real]) {
        let [ta, tb] = self.split(torque, wheels, dt);
        self.a.distribute(ta, wheels, dt, out);
        self.b.distribute(tb, wheels, dt, out);
    }

    fn wheels(&self, found: &mut Vec<usize>) {
        self.a.wheels(found);
        self.b.wheels(found);
    }

    fn validate(&self, wheel_count: usize) -> Result<(), &'static str> {
        if !(self.share > 0.0 && self.share < 1.0) {
            return Err("differential share must be in (0, 1)");
        }
        if let Differential::LimitedSlip { preload, bias } = self.kind
            && !(preload >= 0.0 && preload.is_finite() && bias >= 1.0 && bias.is_finite())
        {
            return Err("limited-slip preload must be >= 0 and bias >= 1");
        }
        for output in [&self.a, &self.b] {
            if let Output::Geared(faster, _) = output
                && !(faster.is_finite() && *faster > 0.0)
            {
                return Err("the gear of a differential output must be positive");
            }
        }
        let mut found = Vec::new();
        self.wheels(&mut found);
        let mut sorted = found.clone();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.len() != found.len() || found.iter().any(|&i| i >= wheel_count) {
            return Err("differential wheels must be distinct and in range");
        }
        Ok(())
    }
}

/// Engine, clutch or torque converter, gearbox, differential tree and an
/// optional PTO.
#[derive(Clone, Debug, PartialEq)]
pub struct Driveline {
    pub engine: EngineModel,
    pub coupling: Coupling,
    pub gearbox: Gearbox,
    pub diff: DiffNode,
    pub pto: Option<Pto>,
}

/// Driveline state carried between steps.
#[derive(Clone, Debug, PartialEq)]
pub struct DrivelineState {
    pub engine_speed: Real,
    /// Mean crank torque of the engine over the last step, before its loads.
    pub engine_torque: Real,
    /// State of the engine beside its speed.
    pub engine: EngineRun,
    pub gear: Gear,
    pub automatic: bool,
    pub since_shift: Real,
    /// Torque the coupling took from the crank in the last step.
    pub clutch_torque: Real,
    /// Torque that went into the gears in the last step, times the ratio of its gear and before
    /// the gearbox loss: the clutch's, the turbine's with a lock-up clutch, or the hydrostatic
    /// motor's in the first place. A powershift changing gear has the clutch of the new gear in
    /// the first place and that of the old one in the second, which is zero otherwise.
    pub geared: [Real; 2],
    /// Torque the PTO clutch gave its shaft in the last step.
    pub pto_torque: Real,
    /// Hydrostatic pump stroke in [-1, 1], set by the driver.
    pub stroke: Real,
    /// Hydrostatic loop pressure, Pa.
    pub pressure: Real,
    /// Gear that the clutches of a powershift belong to, their mean torque over the last tenth
    /// of a second, and a change on its way.
    engaged: Gear,
    carried: Real,
    change: Option<Change>,
}

impl DrivelineState {
    pub fn idling(engine: &EngineModel, gear: Gear, automatic: bool) -> Self {
        Self {
            engine_speed: engine.idle(),
            engine_torque: 0.0,
            engine: engine.start(),
            gear,
            automatic,
            since_shift: 0.0,
            clutch_torque: 0.0,
            geared: [0.0; 2],
            pto_torque: 0.0,
            stroke: 0.0,
            pressure: 0.0,
            engaged: gear,
            carried: 0.0,
            change: None,
        }
    }
}

/// Coupling torque on the crank and behind the gears, the crank-side PTO clutch
/// torque and the hydrostatic loop pressure at the end of a step.
#[derive(Clone, Copy, Default)]
struct Loads {
    taken: Real,
    output: Real,
    geared: [Real; 2],
    pto: Real,
    pressure: Real,
}

impl Driveline {
    pub fn validate(&self, wheel_count: usize) -> Result<(), &'static str> {
        self.engine.validate()?;
        self.gearbox.validate()?;
        match &self.coupling {
            Coupling::Clutch(c) => c.validate()?,
            Coupling::Powershift(p) => {
                p.clutch.validate()?;
                let share = 0.0..=1.0;
                if !(share.contains(&p.hold) && p.swap > 0.0 && p.patience >= 0.0) {
                    return Err("powershift needs a share in 0..=1 and positive times");
                }
            }
            Coupling::Converter(c) => c.validate()?,
            Coupling::Hydrostatic(h) => h.validate()?,
        }
        if let Some(pto) = &self.pto {
            pto.validate()?;
        }
        self.diff.validate(wheel_count)
    }

    /// Advances the engine over `dt`, adds the drive torque of each wheel to
    /// `torques` and leaves the PTO shaft torque in `state.pto_torque`.
    ///
    /// The coupling torque comes from a backward-Euler step of the crank and the
    /// differential carrier coupled through it: exact for the clutch and the
    /// hydrostatic loop, linearised about the current speeds for the converter,
    /// with each clutch capped by its capacity and the loop by its relief. The
    /// PTO shaft is stepped with them, eliminated into the crank as the linear
    /// load of its clutch, or as its capacity once that clutch slips.
    pub fn step(
        &self,
        state: &mut DrivelineState,
        throttle: Real,
        wheels: &[WheelShaft],
        pto: Option<PtoDrive>,
        dt: Real,
        torques: &mut [Real],
    ) {
        let ratio = self.gearbox.ratio(state.gear);
        let carrier = self.diff.branch(wheels);
        let speed = state.engine_speed;
        let drive = self.engine.advance(&mut state.engine, speed, throttle, dt);
        state.engine_torque = drive.torque;
        let crank = Crank {
            speed,
            inertia: drive.inertia,
            torque: drive.torque,
        };
        self.begin_change(state);
        let pto = self.pto.zip(pto);
        let loads = self.crank_loads(state, crank, pto, ratio, carrier, dt);
        state.clutch_torque = loads.taken;
        state.geared = loads.geared;
        state.pressure = loads.pressure;
        state.pto_torque = pto.map_or(0.0, |(p, d)| {
            p.ratio * p.passing(loads.pto, d.shaft.speed) * loads.pto
        });
        state.engine_speed = (crank.speed
            + dt * (crank.torque - loads.taken - loads.pto) / crank.inertia)
            .max(self.engine.lowest());
        self.move_change(state, ratio * carrier.speed, dt);
        state.since_shift += dt;
        if state.automatic {
            self.shift(state, carrier.speed);
        }
        if state.gear != Gear::Neutral {
            self.diff.distribute(loads.output, wheels, dt, torques);
        }
    }

    fn begin_change(&self, state: &mut DrivelineState) {
        let Coupling::Powershift(p) = &self.coupling else {
            return;
        };
        let ratio = self.gearbox.ratio(state.engaged);
        if state.gear != state.engaged && ratio * self.gearbox.ratio(state.gear) > 0.0 {
            state.change = Some(Change {
                ratio,
                held: p.hold * state.carried.abs(),
                waited: 0.0,
                swapped: 0.0,
            });
        }
        state.engaged = state.gear;
    }

    /// Moves a change of gear on, with the crank speed `geared` that belongs to the new gear.
    fn move_change(&self, state: &mut DrivelineState, geared: Real, dt: Real) {
        let Coupling::Powershift(p) = &self.coupling else {
            return;
        };
        let Some(change) = &mut state.change else {
            state.carried += (state.clutch_torque - state.carried) * (dt / 0.1).min(1.0);
            return;
        };
        change.waited += dt;
        if change.swapped > 0.0 || state.engine_speed >= geared || change.waited > p.patience {
            change.swapped += dt / p.swap;
        }
        if change.swapped >= 1.0 {
            state.change = None;
        }
    }

    /// Torque of the new and of the old clutch of a powershift: each with what it takes from the
    /// crank and what its gear passes on to the wheels.
    fn overlap(
        &self,
        clutch: &Clutch,
        change: &Change,
        crank: Crank,
        ratio: Real,
        carrier: Branch,
        dt: Real,
    ) -> [[Real; 2]; 2] {
        let ratios = [ratio, change.ratio];
        let stiff = [clutch.stiffness * change.swapped, clutch.stiffness];
        let caps = [
            clutch.capacity * change.swapped,
            change.held * (1.0 - change.swapped),
        ];
        let free = crank.speed + dt * crank.torque / crank.inertia;
        let wheels = carrier.speed + dt * carrier.load / carrier.inertia;
        let passing =
            |i: usize, torque: Real| self.gearbox.passing(torque, ratios[i] * carrier.speed);
        let share = |i: usize, j: usize, eta: Real| {
            dt * (1.0 / crank.inertia + ratios[i] * ratios[j] * eta / carrier.inertia)
        };
        let mut torques = [0.0; 2];
        // Each clutch slows the crank and speeds up the wheels for the other.
        for _ in 0..40 {
            for i in 0..2 {
                let (j, other) = (1 - i, torques[1 - i]);
                let slip = free - ratios[i] * wheels - share(i, j, passing(j, other)) * other;
                let held = stiff[i] * slip / (1.0 + stiff[i] * share(i, i, passing(i, slip)));
                torques[i] = held.clamp(-caps[i], caps[i]);
            }
        }
        [0, 1].map(|i| [torques[i], ratios[i] * passing(i, torques[i]) * torques[i]])
    }

    /// Coupling and PTO loads on the crank at the end of the step.
    fn crank_loads(
        &self,
        state: &DrivelineState,
        crank: Crank,
        pto: Option<(Pto, PtoDrive)>,
        ratio: Real,
        carrier: Branch,
        dt: Real,
    ) -> Loads {
        let Some((pto, drive)) = pto else {
            return self.couple(state, crank, ratio, carrier, dt);
        };
        let engaged = drive.engagement.clamp(0.0, 1.0);
        let (shaft, r) = (drive.shaft, pto.ratio);
        let k = engaged * pto.stiffness;
        let free = shaft.speed + dt * shaft.load / shaft.inertia;
        let eta = pto.passing(crank.speed - r * free, shaft.speed);
        let gain = k * shaft.inertia / (shaft.inertia + dt * r * r * eta * k);
        let linear = Crank {
            inertia: crank.inertia + dt * gain,
            torque: crank.torque - gain * (crank.speed - r * free),
            ..crank
        };
        let loads = self.couple(state, linear, ratio, carrier, dt);
        let end = crank.speed + dt * (linear.torque - loads.taken) / linear.inertia;
        let geared = gain * (end - r * free);
        let cap = engaged * pto.capacity;
        if geared.abs() <= cap {
            return Loads {
                pto: geared,
                ..loads
            };
        }
        let held = cap.copysign(geared);
        let slipping = Crank {
            torque: crank.torque - held,
            ..crank
        };
        Loads {
            pto: held,
            ..self.couple(state, slipping, ratio, carrier, dt)
        }
    }

    /// Torque of the main coupling on the crank and behind the gears, and the loop
    /// pressure of a hydrostatic one.
    fn couple(
        &self,
        state: &DrivelineState,
        crank: Crank,
        ratio: Real,
        carrier: Branch,
        dt: Real,
    ) -> Loads {
        let [taken, input, pressure] = match &self.coupling {
            _ if state.gear == Gear::Neutral => [0.0; 3],
            Coupling::Clutch(clutch) | Coupling::Powershift(Powershift { clutch, .. }) => {
                if let Some(change) = state.change {
                    let [new, old] = self.overlap(clutch, &change, crank, ratio, carrier, dt);
                    return Loads {
                        taken: new[0] + old[0],
                        output: new[1] + old[1],
                        geared: [ratio * new[0], change.ratio * old[0]],
                        ..Default::default()
                    };
                }
                let engaged = clutch.engagement(crank.speed);
                let k = engaged * clutch.stiffness;
                let slip = crank.speed - ratio * carrier.speed
                    + dt * (crank.torque / crank.inertia - ratio * carrier.load / carrier.inertia);
                let eta = self.gearbox.passing(slip, ratio * carrier.speed);
                let compliance = 1.0 / crank.inertia + ratio * ratio * eta / carrier.inertia;
                let cap = engaged * clutch.capacity;
                let torque = (k * slip / (1.0 + k * dt * compliance)).clamp(-cap, cap);
                [torque, torque, 0.0]
            }
            Coupling::Converter(converter) => {
                let [taken, input] = self.converter(converter, crank, ratio, carrier, dt);
                [taken, input, 0.0]
            }
            Coupling::Hydrostatic(h) => {
                let pump = state.stroke.clamp(-1.0, 1.0) * h.pump;
                let motor = ratio * h.motor;
                let flow = pump * (crank.speed + dt * crank.torque / crank.inertia)
                    - motor * (carrier.speed + dt * carrier.load / carrier.inertia);
                let push = h.compliance * state.pressure + dt * flow;
                let eta = self.gearbox.passing(push, ratio * carrier.speed);
                let stiff = h.compliance
                    + dt * h.leakage
                    + dt * dt
                        * (pump * pump / crank.inertia + eta * motor * motor / carrier.inertia);
                let p = (push / stiff).clamp(-h.relief, h.relief);
                [pump * p, h.motor * p, p]
            }
        };
        Loads {
            taken,
            output: ratio * self.gearbox.passing(input, ratio * carrier.speed) * input,
            geared: [ratio * input, 0.0],
            pto: 0.0,
            pressure,
        }
    }

    /// Crank-side and gearbox-side torque of the converter and its lock-up clutch
    /// at the end of a backward-Euler step of the crank and the carrier.
    fn converter(
        &self,
        converter: &TorqueConverter,
        crank: Crank,
        ratio: Real,
        carrier: Branch,
        dt: Real,
    ) -> [Real; 2] {
        let (je, jc) = (crank.inertia, carrier.inertia);
        let (e, t) = (crank.speed, ratio * carrier.speed);
        let d = 1e-6 * (e.abs() + t.abs() + 1.0);
        let at = |de: Real, dt: Real| converter.torques(e + de, t + dt);
        let [p0, t0] = at(0.0, 0.0);
        let slope =
            |a: [Real; 2], b: [Real; 2]| [(a[0] - b[0]) / (2.0 * d), (a[1] - b[1]) / (2.0 * d)];
        let [pe, te] = slope(at(d, 0.0), at(-d, 0.0));
        let [pt, tt] = slope(at(0.0, d), at(0.0, -d));
        let slip = e - t;
        let solve = |k: Real, held: Real| {
            let eta = self.gearbox.passing(t0 + held + k * slip, t);
            let a11 = je + dt * (pe + k);
            let a12 = dt * ratio * (pt - k);
            let b1 = dt * (crank.torque - p0 - held - k * slip);
            let a21 = -dt * ratio * eta * (te + k);
            let a22 = jc - dt * ratio * ratio * eta * (tt - k);
            let b2 = dt * (ratio * eta * (t0 + held + k * slip) + carrier.load);
            let det = a11 * a22 - a12 * a21;
            let de = (b1 * a22 - a12 * b2) / det;
            let dc = (a11 * b2 - a21 * b1) / det;
            let lock = held + k * (slip + de - ratio * dc);
            let pump = p0 + pe * de + pt * ratio * dc;
            let turbine = t0 + te * de + tt * ratio * dc;
            ([pump + lock, turbine + lock], lock)
        };
        let Some(lockup) = &converter.lockup else {
            return solve(0.0, 0.0).0;
        };
        let engaged = lockup.engagement(t);
        let cap = engaged * lockup.capacity;
        let (torques, lock) = solve(engaged * lockup.stiffness, 0.0);
        if lock.abs() <= cap {
            return torques;
        }
        solve(0.0, cap.copysign(lock)).0
    }

    fn shift(&self, state: &mut DrivelineState, carrier_speed: Real) {
        let Gear::Forward(n) = state.gear else {
            return;
        };
        if state.since_shift < self.gearbox.shift_time {
            return;
        }
        let implied = self.gearbox.ratio(state.gear) * carrier_speed;
        let next = if implied > self.gearbox.shift_up && n < self.gearbox.forward.len() {
            n + 1
        } else if implied < self.gearbox.shift_down && n > 1 {
            n - 1
        } else {
            return;
        };
        state.gear = Gear::Forward(next);
        state.since_shift = 0.0;
    }
}

/// Threshold anti-lock braking: per-wheel brake pressure ramps down while the
/// wheel slips past `target_slip` and back up otherwise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Abs {
    pub target_slip: Real,
    /// Pressure fraction released and reapplied per second.
    pub release_rate: Real,
    pub apply_rate: Real,
    /// Ground speed below which the brakes are not modulated, m/s.
    pub min_speed: Real,
}

impl Default for Abs {
    fn default() -> Self {
        Self {
            target_slip: 0.12,
            release_rate: 12.0,
            apply_rate: 6.0,
            min_speed: 1.0,
        }
    }
}

impl Abs {
    /// Updates a wheel's pressure fraction from its slip ratio and returns it.
    pub fn modulate(&self, pressure: &mut Real, slip_ratio: Real, speed: Real, dt: Real) -> Real {
        *pressure = if speed.abs() < self.min_speed {
            1.0
        } else if slip_ratio < -self.target_slip {
            (*pressure - self.release_rate * dt).max(0.0)
        } else {
            (*pressure + self.apply_rate * dt).min(1.0)
        };
        *pressure
    }
}

/// Road-wheel angle that rolls a wheel about the turn centre of a bicycle
/// steer angle, for a wheel `along` ahead of the unsteered axle and `lateral`
/// toward the side positive steering turns to.
pub fn ackermann(steer: Real, wheelbase: Real, along: Real, lateral: Real) -> Real {
    let t = steer.tan();
    (along * t).atan2((wheelbase - lateral * t).max(0.0))
}

#[cfg(test)]
#[path = "driveline_tests.rs"]
mod tests;
