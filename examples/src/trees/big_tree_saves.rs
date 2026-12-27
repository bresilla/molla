//! Saved states of the big tree scenes, so that a long film can be made in several runs.
use crate::harness::Result;
use molla_math::Vec3;
use std::path::{Path, PathBuf};

/// Folder that gets a state after every simulated second: `TREE_SAVE=folder`.
pub fn folder() -> Option<PathBuf> {
    std::env::var_os("TREE_SAVE").map(PathBuf::from)
}

/// State from which the scene goes on: `TREE_RESUME=folder/12.tree` with `record --at 12`.
pub fn resumed() -> Result<Option<Saved>> {
    std::env::var_os("TREE_RESUME")
        .map(|path| Saved::load(Path::new(&path)))
        .transpose()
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

    fn load(path: &Path) -> Result<Self> {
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
