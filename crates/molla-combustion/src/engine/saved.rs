//! Saved states of engines, with every bit kept.

use super::{Chamber, CombustionEngine, EngineState, Fire, Tally, Volume};
use crate::burn::DieselBurn;
use crate::duct::Duct;
use crate::gas::{Contents, Thermo};
use molla_core::{Error, Pack, Result, Unpack};
use molla_math::Real;

fn put_volumes(pack: &mut Pack, volumes: &[Volume]) {
    pack.whole(volumes.len() as u64);
    for v in volumes {
        pack.reals(&[v.size]);
        pack.reals(&v.contents.numbers());
        pack.reals(&v.thermo.numbers());
    }
}

fn volumes(from: &mut Unpack) -> Result<Vec<Volume>> {
    let mut out = Vec::new();
    for _ in 0..from.count()? {
        let [size] = from.reals()?;
        out.push(Volume {
            size,
            contents: Contents::of_numbers(from.reals()?),
            thermo: Thermo::of_numbers(from.reals()?),
        });
    }
    Ok(out)
}

fn put_maybe<const N: usize>(pack: &mut Pack, value: Option<[Real; N]>) {
    pack.flag(value.is_some());
    if let Some(value) = value {
        pack.reals(&value);
    }
}

fn maybe<const N: usize>(from: &mut Unpack) -> Result<Option<[Real; N]>> {
    if from.flag()? {
        from.reals().map(Some)
    } else {
        Ok(None)
    }
}

fn put_list<const N: usize>(pack: &mut Pack, values: &[[Real; N]]) {
    pack.whole(values.len() as u64);
    for value in values {
        pack.reals(value);
    }
}

fn list<const N: usize>(from: &mut Unpack) -> Result<Vec<[Real; N]>> {
    let mut out = Vec::new();
    for _ in 0..from.count()? {
        out.push(from.reals()?);
    }
    Ok(out)
}

impl Fire {
    fn pack(&self, pack: &mut Pack) {
        pack.flag(self.armed);
        pack.reals(&[self.amount, self.burnt, self.duration, self.waited]);
        pack.reals(&self.start);
        put_maybe(pack, self.injected.map(|at| [at]));
        put_maybe(pack, self.lit.map(|at| [at]));
        put_maybe(pack, self.shape.map(|s| s.numbers()));
    }

    fn unpack(from: &mut Unpack) -> Result<Self> {
        let armed = from.flag()?;
        let [amount, burnt, duration, waited] = from.reals()?;
        let start = from.reals()?;
        Ok(Self {
            armed,
            amount,
            burnt,
            injected: maybe(from)?.map(|[at]| at),
            lit: maybe(from)?.map(|[at]| at),
            duration,
            waited,
            shape: maybe(from)?.map(DieselBurn::of_numbers),
            start,
        })
    }
}

impl Tally {
    fn numbers(&self) -> [Real; 13] {
        [
            self.time,
            self.fuel,
            self.intake,
            self.exhaust,
            self.leak,
            self.wall,
            self.pipe_wall,
            self.work,
            self.friction,
            self.fuel_mass,
            self.intake_mass,
            self.exhaust_mass,
            self.leak_mass,
        ]
    }

    fn of_numbers(numbers: [Real; 13]) -> Self {
        let [time, fuel, intake, exhaust, leak, wall, pipe_wall, ..] = numbers;
        let [
            ..,
            work,
            friction,
            fuel_mass,
            intake_mass,
            exhaust_mass,
            leak_mass,
        ] = numbers;
        Self {
            time,
            fuel,
            intake,
            exhaust,
            leak,
            wall,
            pipe_wall,
            work,
            friction,
            fuel_mass,
            intake_mass,
            exhaust_mass,
            leak_mass,
        }
    }
}

impl EngineState {
    #[must_use]
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        pack.flag(self.cut);
        pack.reals(&[self.angle]);
        pack.reals(&self.tally.numbers());
        put_volumes(&mut pack, &[self.intake]);
        for group in [&self.pipes, &self.collectors] {
            put_volumes(&mut pack, group);
        }
        let gases: Vec<Volume> = self.chambers.iter().map(|c| c.gas).collect();
        put_volumes(&mut pack, &gases);
        for c in &self.chambers {
            pack.reals(&[c.angle, c.trapped, c.peak, c.work, c.last_work, c.last_peak]);
            c.fire.pack(&mut pack);
        }
        for flows in [&self.pipe_flow, &self.tail_flow] {
            let flows: Vec<[Real; 1]> = flows.iter().map(|f| [*f]).collect();
            put_list(&mut pack, &flows);
        }
        pack.flag(self.record.is_some());
        put_list(&mut pack, self.record.as_deref().unwrap_or_default());
        pack.whole(self.ducts.len() as u64);
        self.ducts.iter().for_each(|d| d.pack(&mut pack));
        pack.finish()
    }

    /// Numbers of chambers, pipes, collectors and ducts.
    fn parts(&self) -> [usize; 4] {
        [
            self.chambers.len(),
            self.pipes.len(),
            self.collectors.len(),
            self.ducts.len(),
        ]
    }
}

impl CombustionEngine {
    /// The state that [`EngineState::save`] wrote for this engine. It refuses one with another
    /// number of chambers, pipes, collectors or ducts; it cannot see other differences.
    pub fn restore(&self, bytes: &[u8]) -> Result<EngineState> {
        let mut from = Unpack::new(bytes);
        let cut = from.flag()?;
        let [angle] = from.reals()?;
        let tally = Tally::of_numbers(from.reals()?);
        let intake = volumes(&mut from)?;
        let (pipes, collectors) = (volumes(&mut from)?, volumes(&mut from)?);
        let mut chambers = Vec::new();
        for gas in volumes(&mut from)? {
            let [angle, trapped, peak, work, last_work, last_peak] = from.reals()?;
            chambers.push(Chamber {
                gas,
                angle,
                fire: Fire::unpack(&mut from)?,
                trapped,
                peak,
                work,
                last_work,
                last_peak,
            });
        }
        let mut flows = || -> Result<Vec<Real>> {
            let flows: Vec<[Real; 1]> = list(&mut from)?;
            Ok(flows.into_iter().map(|[f]| f).collect())
        };
        let (pipe_flow, tail_flow) = (flows()?, flows()?);
        let kept = from.flag()?;
        let record = list(&mut from)?;
        let mut ducts = Vec::new();
        for _ in 0..from.count()? {
            ducts.push(Duct::unpack(&mut from)?);
        }
        from.end()?;
        let state = EngineState {
            angle,
            chambers,
            intake: intake.first().copied().unwrap_or_default(),
            pipes,
            collectors,
            pipe_flow,
            tail_flow,
            record: kept.then_some(record),
            ducts,
            tally,
            cut,
        };
        let (own, found) = (EngineState::resting(self).parts(), state.parts());
        if own != found {
            return Err(Error::Storage(format!(
                "saved state: chambers, pipes, collectors and ducts {found:?} for an engine of {own:?}"
            )));
        }
        Ok(state)
    }
}
