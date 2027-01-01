//! Saved states of the big tree scenes, so that a long film can be made in several runs.
use crate::harness::Result;
use crate::harness::follow::Film;
use molla_math::Vec3;
use std::path::{Path, PathBuf};

/// Time between two saved states (s).
const EVERY: f64 = 0.5;

/// With `TREE_SAVE=folder` a scene writes its state every half second of its own time. With
/// `TREE_RESUME=folder/12.0.tree` and `record --at 12` it goes on from one of them.
#[derive(Default)]
pub struct Saves {
    folder: Option<PathBuf>,
    resumed: Option<Saved>,
}

/// What the next step of a scene has to do.
pub enum Next {
    Compute,
    /// The saved state is later than this step.
    Skip,
    Restore(Saved),
}

impl Saves {
    pub fn from_env() -> Result<Self> {
        let resumed = std::env::var_os("TREE_RESUME").map(|path| Saved::load(Path::new(&path)));
        Ok(Self {
            folder: std::env::var_os("TREE_SAVE").map(PathBuf::from),
            resumed: resumed.transpose()?,
        })
    }

    pub fn resuming(&self) -> bool {
        self.resumed.is_some()
    }

    /// For a step that ends at the time `end`.
    pub fn next(&mut self, end: f64) -> Next {
        match self.resumed.take() {
            None => Next::Compute,
            Some(saved) if end >= saved.time() - 1e-6 => Next::Restore(saved),
            later => {
                self.resumed = later;
                Next::Skip
            }
        }
    }

    /// Where to write the state after a step from `start` to `end`, if it is time to.
    pub fn due(&self, start: f64, end: f64) -> Option<PathBuf> {
        let count = |t: f64| ((t + 1e-6) / EVERY).floor();
        let folder = self.folder.as_ref().filter(|_| !self.resuming())?;
        (count(end) > count(start)).then(|| folder.join(format!("{end:.1}.tree")))
    }
}

/// Numbers and bytes written one after the other and read back in the same order.
#[derive(Default)]
pub struct Saved {
    numbers: Vec<f64>,
    next: usize,
    pub strands: Vec<u8>,
}

impl Saved {
    pub fn put(&mut self, x: f64) {
        self.numbers.push(x);
    }

    pub fn put_all(&mut self, v: &[Vec3]) {
        self.numbers.extend(v.iter().flat_map(|v| v.to_array()));
    }

    pub fn take(&mut self) -> f64 {
        self.next += 1;
        self.numbers[self.next - 1]
    }

    /// Whether there is anything left to take.
    pub fn more(&self) -> bool {
        self.next < self.numbers.len()
    }

    pub fn put_maybe(&mut self, x: Option<f64>) {
        self.put(x.unwrap_or(f64::NAN));
    }

    pub fn take_maybe(&mut self) -> Option<f64> {
        Some(self.take()).filter(|x| !x.is_nan())
    }

    /// Write down where the camera of a film is, the time of its last step and the time now.
    pub fn put_film(&mut self, film: &(Film, f64), clock: f64) {
        film.0.numbers().into_iter().for_each(|x| self.put(x));
        self.put(film.1);
        self.put(clock);
    }

    /// Read back what [`Self::put_film`] wrote; the time now, which is `clock` for a state
    /// without a camera.
    pub fn take_film(&mut self, film: &mut (Film, f64), clock: f64) -> f64 {
        if self.numbers.len() < self.next + Film::NUMBERS + 2 {
            return clock;
        }
        let numbers: Vec<f64> = (0..Film::NUMBERS).map(|_| self.take()).collect();
        film.0.set(&numbers);
        film.1 = self.take();
        self.take()
    }

    pub fn take_vec(&mut self) -> Vec3 {
        Vec3::from_array([0; 3].map(|_| self.take()))
    }

    /// The first number, which is the time of the state (s).
    pub fn time(&self) -> f64 {
        self.numbers[0]
    }

    pub fn store(&self, path: &Path) -> Result<()> {
        let mut bytes = (self.numbers.len() as u64).to_le_bytes().to_vec();
        bytes.extend(self.numbers.iter().flat_map(|x| x.to_le_bytes()));
        bytes.extend(&self.strands);
        let part = path.with_extension("part");
        std::fs::write(&part, bytes)?;
        Ok(std::fs::rename(part, path)?)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let words = |b: &[u8]| -> Vec<[u8; 8]> {
            b.chunks_exact(8).map(|w| w.try_into().unwrap()).collect()
        };
        let count = words(&bytes[..8]).first().map(|w| u64::from_le_bytes(*w));
        let end = 8 + 8 * count.unwrap_or(0) as usize;
        if count.unwrap_or(0) == 0 || bytes.len() < end {
            return Err("not a saved tree".into());
        }
        Ok(Self {
            numbers: words(&bytes[8..end])
                .into_iter()
                .map(f64::from_le_bytes)
                .collect(),
            next: 0,
            strands: bytes[end..].to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_of_a_film_comes_back_from_a_state() {
        let view = |x: f64| crate::harness::camera([x, 1.0, 0.0], 5.0 + x, 0.2 * x, 0.1);
        let mut film = (Film::default(), 0.0);
        for i in 0..30 {
            film.0.step(i / 10, view(f64::from(i / 10)), 0.04);
            film.1 += 0.04;
        }
        let mut saved = Saved::default();
        saved.put_film(&film, 1.24);
        let mut other = (Film::default(), 0.0);
        assert_eq!(saved.take_film(&mut other, 7.0), 1.24);
        assert_eq!((other.1, other.0.numbers()), (film.1, film.0.numbers()));
        // Without a camera in the state the film and its time stay as they are.
        assert_eq!(Saved::default().take_film(&mut other, 7.0), 7.0);
        assert_eq!(other.0.numbers(), film.0.numbers());
    }

    #[test]
    fn states_are_due_twice_a_second_and_skipped_up_to_their_time() {
        let mut saves = Saves {
            folder: Some("trees".into()),
            resumed: None,
        };
        let mut due = Vec::new();
        for k in 0..60 {
            due.extend(saves.due(f64::from(k) / 30.0, f64::from(k + 1) / 30.0));
        }
        let names = ["0.5", "1.0", "1.5", "2.0"].map(|n| PathBuf::from(format!("trees/{n}.tree")));
        assert_eq!(due, names);
        assert!(matches!(saves.next(1.0), Next::Compute));
        let mut saved = Saved::default();
        saved.put(1.0);
        saves.resumed = Some(saved);
        assert!(matches!(saves.next(0.97), Next::Skip));
        assert!(matches!(saves.next(1.0), Next::Restore(_)));
        assert!(matches!(saves.next(1.03), Next::Compute));
    }

    #[test]
    fn saved_numbers_come_back_in_order() {
        let mut saved = Saved {
            strands: vec![1, 2, 3],
            ..Default::default()
        };
        saved.put(4.0);
        saved.put_all(&[Vec3::new(0.1, f64::NAN, -3.0)]);
        let path = std::env::temp_dir().join(format!("molla-{}.tree", std::process::id()));
        saved.store(&path).unwrap();
        let back = Saved::load(&path);
        std::fs::remove_file(&path).unwrap();
        let mut back = back.unwrap();
        assert_eq!((back.time(), back.take()), (4.0, 4.0));
        let v = back.take_vec();
        assert!(v.x == 0.1 && v.y.is_nan() && v.z == -3.0);
        assert_eq!(back.strands, [1, 2, 3]);
    }
}
