//! The drive on disk: one file per picture. A run that broke off goes on from the last file, and a
//! finished one is only drawn.

use super::Drive;
use crate::harness::prelude::*;
use crate::render::video_capture::FPS;
use molla_core::{Pack, SavedState, Unpack};
use std::path::PathBuf;

/// Folder named by `ROVER_STATES`, and the picture the drive is at. With `ROVER_FROM` the scene
/// begins that many seconds into the drive.
#[derive(Default)]
pub struct States {
    folder: Option<PathBuf>,
    frame: usize,
}

impl States {
    pub fn from_env() -> Result<Self> {
        let folder = std::env::var_os("ROVER_STATES").map(PathBuf::from);
        if let Some(folder) = &folder {
            std::fs::create_dir_all(folder)?;
        }
        let from = std::env::var("ROVER_FROM").map_or(Ok(0.0), |v| v.parse::<f64>())?;
        let frame = (from * f64::from(FPS)).round() as usize;
        Ok(Self { folder, frame })
    }

    /// File of the next picture.
    fn next(&mut self) -> Option<PathBuf> {
        self.frame += 1;
        let name = format!("{:05}.state", self.frame);
        self.folder.as_ref().map(|f| f.join(name))
    }
}

impl Drive {
    /// Takes the picture at which the scene begins, if that is not the start of the drive.
    pub fn skip(&mut self) -> Result<()> {
        if self.states.frame == 0 {
            return Ok(());
        }
        self.states.frame -= 1;
        let file = self.states.next().ok_or("ROVER_FROM needs ROVER_STATES")?;
        self.take(&std::fs::read(file)?)
    }

    /// Every number that a step changes, apart from the world.
    fn numbers(&mut self) -> Vec<&mut f64> {
        let mut out = self.rover.numbers();
        let pilot = &mut self.pilot;
        out.extend([&mut pilot.clock, &mut pilot.lag, &mut pilot.most_lag]);
        out.extend([&mut self.time, &mut self.off_line, &mut self.off_spot]);
        out.extend([&mut self.gap, &mut self.tipped, &mut self.share]);
        out.extend(&mut self.edge);
        out.extend([&mut self.ledger.contact, &mut self.ledger.hinge]);
        out.push(&mut self.ledger.widest);
        out.extend(&mut self.ledger.slip);
        for tally in &mut self.tallies {
            out.extend([&mut tally.time, &mut tally.way, &mut tally.lean]);
            out.push(&mut tally.slid);
            out.extend(tally.travel.iter_mut().flatten());
            out.extend(&mut tally.stopped);
        }
        out.extend([&mut self.ledger.unsplit, &mut self.lifted]);
        out
    }

    pub fn to_bytes(&mut self) -> Result<Vec<u8>> {
        let mut pack = Pack::new();
        for value in self.numbers() {
            pack.reals(&[*value]);
        }
        let mut state = SavedState::new();
        state.put("drive", pack.finish());
        state.put("world", self.world.save()?);
        Ok(state.to_bytes())
    }

    pub fn take(&mut self, bytes: &[u8]) -> Result<()> {
        let state = SavedState::from_bytes(bytes)?;
        let mut numbers = Unpack::new(state.part("drive")?);
        for value in self.numbers() {
            [*value] = numbers.reals()?;
        }
        numbers.end()?;
        Ok(self.world.restore(state.part("world")?)?)
    }

    /// The next picture: from its file, or by `count` steps of `h`, which are then kept.
    pub fn picture(&mut self, count: usize, h: f64) -> Result<()> {
        let file = self.states.next();
        if let Some(file) = file.as_ref().filter(|f| f.exists()) {
            return self.take(&std::fs::read(file)?);
        }
        for _ in 0..count {
            self.advance(h)?;
        }
        self.ledger.watch(&self.world, &self.moving, &self.rover)?;
        if let Some(file) = file {
            let half = file.with_extension("half");
            std::fs::write(&half, self.to_bytes()?)?;
            std::fs::rename(half, file)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Drive, FRICTION, RATE};
    use super::States;
    use crate::vehicles::rover_course::way::Part;

    #[test]
    fn a_drive_goes_on_from_its_file_as_if_it_never_stopped() {
        let start = || {
            let mut drive = Drive::new(FRICTION, Part::Logs).unwrap();
            drive.states = States::default();
            drive
        };
        let (h, mut whole) = (1.0 / RATE, start());
        whole.picture(360, h).unwrap();
        let mut again = start();
        again.take(&whole.to_bytes().unwrap()).unwrap();
        for drive in [&mut whole, &mut again] {
            drive.picture(60, h).unwrap();
        }
        let same = whole.to_bytes().unwrap() == again.to_bytes().unwrap();
        assert!(
            same,
            "the drive that went on differs from the one that never stopped"
        );
    }
}
