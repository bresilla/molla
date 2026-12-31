//! Saved states of batteries, drives, lines and machines, with every bit kept.
//!
//! `restore` belongs to the battery, drive, line or machine that the state came from. It refuses
//! a state with another number of cells or groups; it cannot see whether the cells or the motor
//! are of another kind.

use crate::battery::{Battery, BatteryState, BatteryTally, Limits};
use crate::cell::CellState;
use crate::drive::{DriveState, DriveTally, ElectricDrive};
use crate::line::{Line, LineState, LineTally};
use crate::machine::{Machine, MachineState};
use molla_core::{Error, Pack, Result, Unpack};

fn pack_tally(pack: &mut Pack, t: &DriveTally) {
    pack.reals(&[
        t.supplied, t.inverter, t.copper, t.iron, t.drag, t.driven, t.regained,
    ]);
}

fn unpack_tally(from: &mut Unpack) -> Result<DriveTally> {
    let [supplied, inverter, copper, iron, drag, driven, regained] = from.reals()?;
    Ok(DriveTally {
        supplied,
        inverter,
        copper,
        iron,
        drag,
        driven,
        regained,
    })
}

impl BatteryState {
    fn pack(&self, pack: &mut Pack) {
        pack.whole(self.cells.len() as u64);
        pack.whole(self.groups.len() as u64);
        for (cell, current) in self.cells.iter().zip(&self.currents) {
            let [fast, slow] = cell.lags;
            pack.reals(&[cell.charge, fast, slow, cell.temperature, *current]);
        }
        pack.reals(&self.groups);
        let t = &self.tally;
        pack.reals(&[self.coolant, t.chemical, t.given, t.taken, t.heat, t.cooled]);
    }

    #[must_use]
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        self.pack(&mut pack);
        pack.finish()
    }
}

impl Battery {
    fn unpack(&self, from: &mut Unpack) -> Result<BatteryState> {
        let found = [from.whole()?, from.whole()?];
        let own = [self.series * self.parallel, self.series];
        if found != own.map(|n| n as u64) {
            return Err(Error::Storage(format!(
                "saved state: {} cells in {} groups for a battery of {} in {}",
                found[0], found[1], own[0], own[1]
            )));
        }
        let mut cells = Vec::with_capacity(own[0]);
        let mut currents = Vec::with_capacity(own[0]);
        for _ in 0..own[0] {
            let [charge, fast, slow, temperature, current] = from.reals()?;
            cells.push(CellState {
                charge,
                lags: [fast, slow],
                temperature,
            });
            currents.push(current);
        }
        let mut groups = Vec::with_capacity(own[1]);
        for _ in 0..own[1] {
            let [voltage] = from.reals()?;
            groups.push(voltage);
        }
        let [coolant, chemical, given, taken, heat, cooled] = from.reals()?;
        Ok(BatteryState {
            cells,
            currents,
            groups,
            coolant,
            tally: BatteryTally {
                chemical,
                given,
                taken,
                heat,
                cooled,
            },
        })
    }

    /// The state that [`BatteryState::save`] wrote.
    pub fn restore(&self, bytes: &[u8]) -> Result<BatteryState> {
        let mut from = Unpack::new(bytes);
        let state = self.unpack(&mut from)?;
        from.end()?;
        Ok(state)
    }
}

impl DriveState {
    #[must_use]
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        self.battery.pack(&mut pack);
        pack.reals(&self.flux);
        pack.reals(&self.warmth);
        pack.reals(&[self.angle, self.link, self.torque]);
        pack.reals(&self.limits.current);
        pack.reals(&self.limits.power);
        pack_tally(&mut pack, &self.tally);
        pack.finish()
    }
}

impl ElectricDrive {
    /// The state that [`DriveState::save`] wrote.
    pub fn restore(&self, bytes: &[u8]) -> Result<DriveState> {
        let mut from = Unpack::new(bytes);
        let battery = self.battery.unpack(&mut from)?;
        let (flux, warmth) = (from.reals()?, from.reals()?);
        let [angle, link, torque] = from.reals()?;
        let limits = Limits {
            current: from.reals()?,
            power: from.reals()?,
        };
        let tally = unpack_tally(&mut from)?;
        from.end()?;
        Ok(DriveState {
            battery,
            flux,
            angle,
            warmth,
            link,
            torque,
            tally,
            limits,
        })
    }
}

impl LineState {
    #[must_use]
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        self.battery.pack(&mut pack);
        let t = &self.tally;
        pack.reals(&[t.sources, t.loads, t.battery, t.missing, t.refused]);
        pack.finish()
    }
}

impl Line {
    /// The state that [`LineState::save`] wrote.
    pub fn restore(&self, bytes: &[u8]) -> Result<LineState> {
        let mut from = Unpack::new(bytes);
        let state = self.battery.unpack(&mut from)?;
        let [sources, loads, battery, missing, refused] = from.reals()?;
        from.end()?;
        Ok(LineState {
            battery: state,
            tally: LineTally {
                sources,
                loads,
                battery,
                missing,
                refused,
            },
        })
    }
}

impl MachineState {
    #[must_use]
    pub fn save(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        pack.reals(&self.flux);
        pack.reals(&self.warmth);
        pack.reals(&[self.angle, self.coolant, self.torque]);
        pack_tally(&mut pack, &self.tally);
        pack.finish()
    }
}

impl Machine {
    /// The state that [`MachineState::save`] wrote.
    pub fn restore(&self, bytes: &[u8]) -> Result<MachineState> {
        let mut from = Unpack::new(bytes);
        let (flux, warmth) = (from.reals()?, from.reals()?);
        let [angle, coolant, torque] = from.reals()?;
        let tally = unpack_tally(&mut from)?;
        from.end()?;
        Ok(MachineState {
            flux,
            angle,
            warmth,
            coolant,
            torque,
            tally,
        })
    }
}
