//! Saved states: each solver packs what its steps change, and one file holds the parts of a scene.

use crate::{Error, Result};
use std::collections::BTreeMap;

const MAGIC: [u8; 8] = *b"MOLLASAV";
/// Layout of what all solvers pack, to be raised whenever one of them changes it.
const VERSION: u32 = 2;

fn broken(what: &str) -> Error {
    Error::Storage(format!("saved state: {what}"))
}

/// Writes numbers one after the other, every bit kept.
#[derive(Clone, Debug, Default)]
pub struct Pack(Vec<u8>);

impl Pack {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn whole(&mut self, value: u64) {
        self.0.extend(value.to_le_bytes());
    }

    pub fn flag(&mut self, value: bool) {
        self.0.push(u8::from(value));
    }

    pub fn reals(&mut self, values: &[f64]) {
        for value in values {
            self.0.extend(value.to_bits().to_le_bytes());
        }
    }

    /// Bytes with their length in front.
    pub fn bytes(&mut self, bytes: &[u8]) {
        self.whole(bytes.len() as u64);
        self.0.extend(bytes);
    }

    #[must_use]
    pub fn finish(self) -> Vec<u8> {
        self.0
    }
}

/// Reads what a [`Pack`] wrote, in the same order.
#[derive(Debug)]
pub struct Unpack<'a>(&'a [u8]);

impl<'a> Unpack<'a> {
    #[must_use]
    pub fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        if count > self.0.len() {
            return Err(broken("ends too early"));
        }
        let (head, rest) = self.0.split_at(count);
        self.0 = rest;
        Ok(head)
    }

    fn eight(&mut self) -> Result<[u8; 8]> {
        let mut out = [0; 8];
        out.copy_from_slice(self.take(8)?);
        Ok(out)
    }

    pub fn whole(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.eight()?))
    }

    /// A count of things that take at least one byte each.
    pub fn count(&mut self) -> Result<usize> {
        let count = usize::try_from(self.whole()?).map_err(|_| broken("count too large"))?;
        if count > self.0.len() {
            return Err(broken("count too large"));
        }
        Ok(count)
    }

    pub fn flag(&mut self) -> Result<bool> {
        match self.take(1)?[0] {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(broken("bad flag")),
        }
    }

    pub fn reals<const N: usize>(&mut self) -> Result<[f64; N]> {
        let mut out = [0.0; N];
        for value in &mut out {
            *value = f64::from_bits(u64::from_le_bytes(self.eight()?));
        }
        Ok(out)
    }

    pub fn bytes(&mut self) -> Result<&'a [u8]> {
        let count = self.count()?;
        self.take(count)
    }

    /// Fails when something is left over.
    pub fn end(self) -> Result<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(broken("longer than expected"))
        }
    }
}

/// The states of all parts of a scene by name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SavedState {
    parts: BTreeMap<String, Vec<u8>>,
}

/// FNV-1a over the bytes, to notice a damaged file.
fn sum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

impl SavedState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn put(&mut self, name: &str, bytes: Vec<u8>) {
        self.parts.insert(name.into(), bytes);
    }

    pub fn part(&self, name: &str) -> Result<&[u8]> {
        self.parts
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| broken(&format!("no part named {name}")))
    }

    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut pack = Pack::new();
        pack.whole(self.parts.len() as u64);
        for (name, bytes) in &self.parts {
            pack.bytes(name.as_bytes());
            pack.bytes(bytes);
        }
        let body = pack.finish();
        let mut out = MAGIC.to_vec();
        out.extend(VERSION.to_le_bytes());
        out.extend(sum(&body).to_le_bytes());
        out.extend(body);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut head = Unpack::new(bytes);
        if head.take(8)? != MAGIC {
            return Err(broken("not a saved state"));
        }
        let mut version = [0; 4];
        version.copy_from_slice(head.take(4)?);
        let version = u32::from_le_bytes(version);
        if version != VERSION {
            return Err(broken(&format!(
                "written in layout {version} by another version of molla, this one reads layout {VERSION}"
            )));
        }
        if head.whole()? != sum(head.0) {
            return Err(broken("damaged"));
        }
        let mut parts = BTreeMap::new();
        for _ in 0..head.whole()? {
            let name = std::str::from_utf8(head.bytes()?).map_err(|_| broken("bad name"))?;
            parts.insert(name.to_string(), head.bytes()?.to_vec());
        }
        head.end()?;
        Ok(Self { parts })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_come_back_bit_for_bit() {
        let values = [0.1, -0.0, f64::MIN_POSITIVE, 1.0e300];
        let mut pack = Pack::new();
        pack.reals(&values);
        pack.whole(u64::MAX);
        pack.flag(true);
        pack.bytes(b"sand");
        let bytes = pack.finish();
        let mut unpack = Unpack::new(&bytes);
        let back: [f64; 4] = unpack.reals().unwrap();
        assert_eq!(back.map(f64::to_bits), values.map(f64::to_bits));
        assert_eq!(unpack.whole().unwrap(), u64::MAX);
        assert!(unpack.flag().unwrap());
        assert_eq!(unpack.bytes().unwrap(), b"sand");
        unpack.end().unwrap();
    }

    #[test]
    fn a_file_of_another_version_is_refused_by_name() {
        let mut bytes = SavedState::new().to_bytes();
        bytes[8..12].copy_from_slice(&1_u32.to_le_bytes());
        let told = SavedState::from_bytes(&bytes).unwrap_err().to_string();
        assert!(told.contains("layout 1 by another version"), "{told}");
    }

    #[test]
    fn a_file_comes_back_and_a_damaged_or_cut_one_is_refused() {
        let mut saved = SavedState::new();
        saved.put("bodies", vec![1, 2, 3]);
        saved.put("water", Vec::new());
        let bytes = saved.to_bytes();
        assert_eq!(SavedState::from_bytes(&bytes).unwrap(), saved);
        assert!(saved.part("sand").is_err());
        for at in 0..bytes.len() {
            let mut bad = bytes.clone();
            bad[at] ^= 1;
            assert!(SavedState::from_bytes(&bad).is_err(), "byte {at}");
            assert!(SavedState::from_bytes(&bytes[..at]).is_err(), "cut at {at}");
        }
    }
}
