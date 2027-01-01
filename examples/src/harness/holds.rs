//! A run in several holds of the graphics card: it stops after a given time, writes its state to a
//! file, and the next start of the program goes on from there.
//!
//! `MOLLA_STATE` names the file and `MOLLA_HOLD` the length of a hold in seconds. A file that is
//! there already is where the run goes on.

use super::{Result, Scene};
use molla_core::{Pack, SavedState, Unpack};
use std::path::PathBuf;
use std::time::Instant;

/// Name of the part that keeps the place in the film.
const PLACE: &str = "place in the film";

pub struct Holds {
    file: PathBuf,
    seconds: f64,
    begun: Instant,
}

impl Holds {
    pub fn new(file: PathBuf, seconds: f64) -> Self {
        Self {
            file,
            seconds,
            begun: Instant::now(),
        }
    }

    /// The hold that the environment asks for, if it does.
    pub fn asked() -> Result<Option<Self>> {
        let Some(file) = std::env::var_os("MOLLA_STATE") else {
            return Ok(None);
        };
        let seconds = std::env::var("MOLLA_HOLD")?.parse()?;
        Ok(Some(Self::new(file.into(), seconds)))
    }

    /// Bring `scene` to where the last hold ended. Returns the frames shown by then and the
    /// simulated time (s), both zero at the first start.
    pub fn resume(&self, scene: &mut dyn Scene) -> Result<(usize, f64)> {
        if !self.file.exists() {
            return Ok((0, 0.0));
        }
        let saved = SavedState::from_bytes(&std::fs::read(&self.file)?)?;
        let mut place = Unpack::new(saved.part(PLACE)?);
        let frames = usize::try_from(place.whole()?)?;
        let [simulated] = place.reals()?;
        place.end()?;
        scene.restore(&saved)?;
        Ok((frames, simulated))
    }

    pub fn over(&self) -> bool {
        self.begun.elapsed().as_secs_f64() >= self.seconds
    }

    /// Write the state after `frames` frames. The file is whole or the old one stays.
    pub fn save(&self, scene: &dyn Scene, frames: usize, simulated: f64) -> Result<()> {
        let mut saved = scene.save()?;
        let mut place = Pack::new();
        place.whole(frames as u64);
        place.reals(&[simulated]);
        saved.put(PLACE, place.finish());
        let new = self.file.with_extension("new");
        std::fs::write(&new, saved.to_bytes())?;
        std::fs::rename(new, &self.file)?;
        Ok(())
    }
}
