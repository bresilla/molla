//! Short memory of radar sweeps for the pictures.

use molla_math::Vec3;

/// Sweeps a mark takes to grow to full size, and to vanish without a new echo.
const SWEEPS: u32 = 5;
/// Sweeps out of the last [`SWEEPS`] in which a thing counts as seen.
const ENOUGH: u32 = 3;
/// Farthest a mark moves from one sweep to the next (m).
const NEAR: f64 = 0.8;

/// Whether something was found in most of the last sweeps.
#[derive(Clone, Copy, Default)]
pub struct Recent(u32);

impl Recent {
    pub fn push(&mut self, found: bool) {
        self.0 = (self.0 << 1 | u32::from(found)) & ((1 << SWEEPS) - 1);
    }

    pub fn held(self) -> bool {
        self.0.count_ones() >= ENOUGH
    }
}

/// A radar point as drawn: the newest position and speed, and how many sweeps back it up.
pub struct Mark {
    pub at: Vec3,
    pub speed: f64,
    level: u32,
    fresh: bool,
}

impl Mark {
    /// Share of the full size, 0 to 1.
    pub fn size(&self) -> f64 {
        f64::from(self.level) / f64::from(SWEEPS)
    }
}

#[derive(Default)]
pub struct Marks(Vec<Mark>);

impl Marks {
    /// Take in the points of one sweep, each as position and radial speed.
    pub fn sweep(&mut self, points: impl Iterator<Item = (Vec3, f64)>) {
        for mark in &mut self.0 {
            mark.fresh = false;
        }
        for (at, speed) in points {
            let near = self
                .0
                .iter_mut()
                .filter(|m| !m.fresh && m.at.distance(at) < NEAR)
                .min_by(|a, b| a.at.distance(at).total_cmp(&b.at.distance(at)));
            if let Some(mark) = near {
                (mark.at, mark.speed, mark.fresh) = (at, speed, true);
            } else {
                self.0.push(Mark {
                    at,
                    speed,
                    level: 0,
                    fresh: true,
                });
            }
        }
        for mark in &mut self.0 {
            mark.level = if mark.fresh {
                (mark.level + 1).min(SWEEPS)
            } else {
                mark.level - 1
            };
        }
        self.0.retain(|m| m.level > 0);
    }

    pub fn iter(&self) -> impl Iterator<Item = &Mark> {
        self.0.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_of_five_sweeps_count_as_seen() {
        let mut recent = Recent::default();
        let mut held = Vec::new();
        for found in [true, true, false, true, false, false, true, false] {
            recent.push(found);
            held.push(recent.held());
        }
        assert_eq!(held, [false, false, false, true, true, false, false, false]);
    }

    #[test]
    fn a_mark_grows_follows_its_echo_and_fades() {
        let mut marks = Marks::default();
        let sizes = |marks: &Marks| marks.iter().map(Mark::size).collect::<Vec<_>>();
        for i in 0..7 {
            let at = Vec3::X * (0.2 * f64::from(i));
            marks.sweep([(at, 1.0), (at + Vec3::Z * 5.0, 0.0)].into_iter());
            let size = f64::from((i + 1).min(5)) / 5.0;
            assert_eq!(sizes(&marks), [size; 2]);
        }
        assert!((marks.iter().next().unwrap().at.x - 1.2).abs() < 1e-12);
        for left in (0..5).rev() {
            marks.sweep([(Vec3::X * 1.2, 1.0)].into_iter());
            assert_eq!(sizes(&marks).len(), 1 + usize::from(left > 0));
        }
        assert_eq!(sizes(&marks), [1.0]);
    }
}
