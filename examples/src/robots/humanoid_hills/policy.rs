//! The trained part of a humanoid: senses in, joint targets out, and its file format.

use super::net::{Net, Trace};
use super::task::{ACTIONS, SENSES};
use molla_core::{Error, Result};

/// Mean and spread of every sense, gathered while training.
#[derive(Clone, Debug)]
pub struct Scale {
    pub mean: Vec<f32>,
    pub square: Vec<f32>,
    pub count: f64,
}

impl Scale {
    pub fn plain(n: usize) -> Self {
        Self {
            mean: vec![0.0; n],
            square: vec![1.0; n],
            count: 1.0,
        }
    }

    /// Senses with mean 0 and spread 1.
    pub fn apply(&self, x: &mut [f32]) {
        for x in x.chunks_exact_mut(self.mean.len()) {
            for ((x, m), s) in x.iter_mut().zip(&self.mean).zip(&self.square) {
                *x = ((*x - m) / (s + 1.0e-4).sqrt()).clamp(-8.0, 8.0);
            }
        }
    }

    /// Take in `count` samples of the given mean and variance.
    pub fn add(&mut self, mean: &[f64], variance: &[f64], count: f64) {
        let total = self.count + count;
        for k in 0..self.mean.len() {
            let (m, s) = (f64::from(self.mean[k]), f64::from(self.square[k]));
            let away = mean[k] - m;
            self.mean[k] = (m + away * count / total) as f32;
            let sum =
                s * self.count + variance[k] * count + away * away * self.count * count / total;
            self.square[k] = (sum / total) as f32;
        }
        self.count = total.min(4.0e7);
    }
}

#[derive(Clone, Debug)]
pub struct Policy {
    pub net: Net,
    pub scale: Scale,
}

impl Policy {
    /// Joint targets for the raw senses of a batch.
    pub fn decide<'a>(&self, senses: &mut [f32], trace: &'a mut Trace) -> &'a [f32] {
        self.scale.apply(senses);
        self.net.run(senses, trace)
    }

    /// The policy in 16-bit numbers: per block of numbers its largest size, then shares of it.
    pub fn pack(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let sizes = &self.net.sizes;
        out.extend((sizes.len() as u32).to_le_bytes());
        sizes
            .iter()
            .for_each(|&s| out.extend((s as u32).to_le_bytes()));
        for v in self.scale.mean.iter().chain(&self.scale.square) {
            out.extend(v.to_le_bytes());
        }
        for block in self.net.weights.chunks(64) {
            let most = block.iter().fold(1.0e-12_f32, |m, w| m.max(w.abs()));
            out.extend(most.to_le_bytes());
            for w in block {
                out.extend(((w / most * 32767.0).round() as i16).to_le_bytes());
            }
        }
        out
    }

    pub fn unpack(bytes: &[u8]) -> Result<Self> {
        let broken = || Error::Build("broken policy file".into());
        let mut rest = bytes;
        let mut take = |n: usize| -> Result<&[u8]> {
            let (head, tail) = rest.split_at_checked(n).ok_or_else(broken)?;
            rest = tail;
            Ok(head)
        };
        let word = |b: &[u8]| [b[0], b[1], b[2], b[3]];
        let layers = u32::from_le_bytes(word(take(4)?)) as usize;
        if !(2..8).contains(&layers) {
            return Err(broken());
        }
        let sizes: Vec<usize> = take(4 * layers)?
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(word(b)) as usize)
            .collect();
        if sizes[0] != SENSES || sizes[layers - 1] != ACTIONS || sizes.iter().any(|&s| s > 4096) {
            return Err(broken());
        }
        let mut floats = |n: usize| -> Result<Vec<f32>> {
            let bytes = take(4 * n)?.chunks_exact(4);
            Ok(bytes.map(|b| f32::from_le_bytes(word(b))).collect())
        };
        let (mean, square) = (floats(SENSES)?, floats(SENSES)?);
        let count = Net::count(&sizes);
        let mut weights = Vec::with_capacity(count);
        while weights.len() < count {
            let n = (count - weights.len()).min(64);
            let most = f32::from_le_bytes(word(take(4)?));
            let shares = take(2 * n)?.chunks_exact(2);
            weights.extend(
                shares.map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32767.0 * most),
            );
        }
        Ok(Self {
            net: Net { sizes, weights },
            scale: Scale {
                mean,
                square,
                count: 1.0,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::net::Random;
    use super::*;

    #[test]
    fn a_packed_policy_decides_the_same() {
        let mut random = Random(9);
        let mut scale = Scale::plain(SENSES);
        scale.mean.iter_mut().for_each(|m| *m = random.normal());
        let net = Net::new(&[SENSES, 40, ACTIONS], 1.0, &mut random);
        let policy = Policy { net, scale };
        let copy = Policy::unpack(&policy.pack()).unwrap();
        let senses: Vec<f32> = (0..SENSES).map(|_| random.normal()).collect();
        let (mut s, mut t) = (Trace::default(), Trace::default());
        let a = policy.decide(&mut senses.clone(), &mut s).to_vec();
        let b = copy.decide(&mut senses.clone(), &mut t);
        assert!(
            a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-2),
            "{a:?} {b:?}"
        );
        assert!(Policy::unpack(&policy.pack()[..500]).is_err());
    }

    #[test]
    fn running_mean_and_spread_match_those_of_all_samples() {
        let mut scale = Scale::plain(1);
        scale.count = 0.0;
        scale.add(&[1.0], &[0.0], 1.0);
        scale.add(&[4.0], &[1.0], 2.0);
        assert!((scale.mean[0] - 3.0).abs() < 1e-6);
        assert!((scale.square[0] - 8.0 / 3.0).abs() < 1e-5);
    }
}
