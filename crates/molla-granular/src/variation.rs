//! Natural variation of a soil from place to place.
//!
//! Two standard deviates per grain, fixed when it is created: the first scales cohesion and
//! tensile strength, the second friction angle and density together, since a denser packing also
//! holds better. Each is the sum of a smooth random field and a share of the grain's own. The own
//! share alone would average out over the grains of a cell; the field is what makes one side of a
//! wheel meet other ground than the other.

/// Soil properties that scatter around those of their material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Variation {
    /// Coefficient of variation of cohesion and tensile strength, lognormal.
    pub cohesion: f32,
    /// Coefficient of variation of the friction angle.
    pub friction: f32,
    /// Coefficient of variation of the density.
    pub density: f32,
    /// Scale of fluctuation `d` of the field, m: places `r` apart correlate by `exp(-pi r^2 / d^2)`.
    pub length: f32,
    /// Share of the variance that is each grain's own.
    pub grain_share: f32,
    pub seed: u32,
}

/// Deviates are cut at this many standard deviations.
pub const LIMIT: f32 = 3.0;
/// Code of a deviate of zero, and codes per standard deviation.
const MIDDLE: f32 = 128.0;
const STEPS: f32 = 127.0 / LIMIT;
/// Side of the squares of a metre that count as one place for a grain's own share, m.
const SAME_PLACE: f64 = 1e-4;
/// Nodes of the field that reach a place, along each axis.
const REACH: i64 = 6;

/// Two random numbers in `[-sqrt 3, sqrt 3)`, of variance one, from whole numbers and a seed.
fn noise(cell: [i64; 3], seed: u64) -> [f64; 2] {
    let mut h = seed ^ 0x9e37_79b9_7f4a_7c15;
    for c in cell {
        h = (h ^ c as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 30)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
    }
    let one = |bits: u64| (bits as f64 / 2f64.powi(32) * 2.0 - 1.0) * 3f64.sqrt();
    [one(h >> 32), one(h & 0xffff_ffff)]
}

impl Variation {
    /// Scatter of natural ground, within what Phoon and Kulhawy (1999) collect: 6 to 56 % for the
    /// undrained strength of clay, 5 to 11 % for the friction angle of sand, 3 to 20 % for the unit
    /// weight. The length is chosen, so that ground differs within a pit of a few metres: they find
    /// 0.1 to 2 m down a cone sounding, but tens of metres along the ground.
    pub fn natural(seed: u32) -> Self {
        Self {
            cohesion: 0.25,
            friction: 0.09,
            density: 0.03,
            length: 0.2,
            grain_share: 0.2,
            seed,
        }
    }

    /// The smooth field at `place` (m): two independent standard deviates.
    pub fn field(&self, place: [f64; 3]) -> [f64; 2] {
        // Noise on nodes one width of a Gaussian weight apart.
        let width = f64::from(self.length) / (2.0 * std::f64::consts::PI.sqrt());
        let at = place.map(|p| p / width);
        let first = at.map(|p| p.floor() as i64 - REACH / 2 + 1);
        let weights: [[f64; REACH as usize]; 3] = std::array::from_fn(|a| {
            std::array::from_fn(|i| (-0.5 * (at[a] - (first[a] + i as i64) as f64).powi(2)).exp())
        });
        let mut sum = [0.0; 2];
        for (k, wz) in weights[2].iter().enumerate() {
            for (j, wy) in weights[1].iter().enumerate() {
                for (i, wx) in weights[0].iter().enumerate() {
                    let node = [i, j, k];
                    let node = std::array::from_fn(|a| first[a] + node[a] as i64);
                    let n = noise(node, u64::from(self.seed));
                    let w = wx * wy * wz;
                    sum[0] += w * n[0];
                    sum[1] += w * n[1];
                }
            }
        }
        let squares = |w: &[f64; REACH as usize]| w.iter().map(|x| x * x).sum::<f64>();
        let scale = weights.iter().map(squares).product::<f64>().sqrt();
        sum.map(|s| s / scale)
    }

    /// What a grain created at `place` (m, in the world) carries. `grain` tells it from its
    /// neighbours by whole numbers. Never zero, which stands for a grain without variation.
    pub fn code(&self, place: [f64; 3], grain: [i64; 3]) -> u16 {
        let own = noise(grain, u64::from(self.seed) | 1 << 32);
        let share = f64::from(self.grain_share);
        let field = self.field(place);
        let [a, b] = std::array::from_fn(|i| {
            let z = (1.0 - share).sqrt() * field[i] + share.sqrt() * own[i];
            let z = (z as f32).clamp(-LIMIT, LIMIT);
            (MIDDLE + z * STEPS).round() as u16
        });
        a + (b << 8)
    }

    /// [`Variation::code`] of a grain known only by its place.
    pub fn code_at(&self, place: [f64; 3]) -> u16 {
        self.code(place, place.map(|p| (p / SAME_PLACE).round() as i64))
    }

    /// Codes of many places, worked out side by side.
    pub fn codes_at(&self, places: &[[f64; 3]]) -> Vec<u16> {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
        let share = places.len().div_ceil(threads).max(4096);
        std::thread::scope(|scope| {
            let parts: Vec<_> = places
                .chunks(share)
                .map(|p| scope.spawn(|| p.iter().map(|&p| self.code_at(p)).collect::<Vec<_>>()))
                .collect();
            let parts = parts
                .into_iter()
                .map(|p| p.join().expect("no panic in a hash"));
            parts.flatten().collect()
        })
    }

    /// Standard deviation of the logarithm of cohesion.
    pub(crate) fn log_spread(&self) -> f32 {
        (self.cohesion * self.cohesion).ln_1p().sqrt()
    }

    pub(crate) fn valid(&self) -> bool {
        let spread = [self.cohesion, self.friction, self.density];
        spread.iter().all(|s| (0.0..=1.0).contains(s))
            && self.friction * LIMIT < 1.0
            && self.density * LIMIT < 1.0
            && (0.0..=1.0).contains(&self.grain_share)
            && self.length.is_finite()
            && self.length > 0.0
    }
}

/// The two standard deviates in `code`, zero for a grain without variation.
pub fn deviates(code: u16) -> [f32; 2] {
    if code == 0 {
        return [0.0; 2];
    }
    [code & 0xff, code >> 8].map(|b| (f32::from(b) - MIDDLE) / STEPS)
}

/// Many grains drawn far apart, and what their properties say of the variation they follow.
#[cfg(test)]
pub(crate) mod drawn {
    use super::Variation;
    use crate::material::GranularMaterial;

    const SIDE: usize = 40;
    pub const COUNT: usize = SIDE * SIDE * SIDE;
    /// Distances between the two grains of a pair, in scales of fluctuation.
    const APART: [f64; 3] = [0.25, 0.5, 1.0];
    /// Standard errors that a property may be off. Each follows from the number of grains.
    const ERRORS: f64 = 4.0;

    pub fn material(variation: Variation) -> GranularMaterial {
        GranularMaterial {
            cohesion: 5000.0,
            tensile_strength: 5000.0,
            variation: Some(variation),
            ..GranularMaterial::dry_sand()
        }
    }

    /// Places 2.5 scales of fluctuation apart, where grains know nothing of each other; then the
    /// partners of all of them at each of the distances.
    pub fn places(v: &Variation) -> Vec<[f64; 3]> {
        let d = f64::from(v.length);
        let first: Vec<[f64; 3]> = (0..COUNT)
            .map(|i| {
                [i % SIDE, i / SIDE % SIDE, i / SIDE / SIDE]
                    .map(|k| 2.5 * d * (k as f64 - 0.5 * SIDE as f64))
            })
            .collect();
        let mut all = first.clone();
        for apart in APART {
            all.extend(first.iter().enumerate().map(|(i, p)| {
                let mut q = *p;
                q[i % 3] += apart * d;
                q
            }));
        }
        all
    }

    /// Properties not as `v` sets them, for the shares of the material's strength, friction angle
    /// and density that the grains at [`places`] have.
    pub fn wrong(v: &Variation, shares: &[[f32; 3]]) -> Vec<String> {
        assert_eq!(shares.len(), COUNT * (1 + APART.len()));
        let n = COUNT as f64;
        let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
        let spread = |x: &[f64]| {
            let m = mean(x);
            (x.iter().map(|a| (a - m).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
        };
        let mut wrong = Vec::new();
        let mut look = |what: String, got: f64, set: f64, error: f64| {
            let off = (got - set) / error;
            println!("{what}: {got:.5} for {set:.5}, {off:.1} standard errors off");
            if off.abs() > ERRORS {
                wrong.push(what);
            }
        };
        let columns: [Vec<f64>; 3] =
            std::array::from_fn(|k| shares.iter().map(|s| f64::from(s[k])).collect());
        for (k, (name, set)) in [
            ("strength", v.cohesion),
            ("friction", v.friction),
            ("density", v.density),
        ]
        .into_iter()
        .enumerate()
        {
            let set = f64::from(set);
            // Fourth moment over the square of the second, of a lognormal and of a normal number.
            let w = 1.0 + set * set;
            let peak = match k {
                0 => w.powi(4) + 2.0 * w.powi(3) + 3.0 * w * w - 3.0,
                _ => 3.0,
            };
            let x = &columns[k][..COUNT];
            look(format!("{name}, mean"), mean(x), 1.0, set / n.sqrt());
            let error = set * ((peak - 1.0) / (4.0 * n)).sqrt();
            look(format!("{name}, scatter"), spread(x), set, error);
        }
        let logs: Vec<f64> = columns[0].iter().map(|s| s.ln()).collect();
        let correlation = |a: &[f64], b: &[f64]| {
            let (ma, mb) = (mean(a), mean(b));
            let both: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
            both / n / spread(a) / spread(b)
        };
        for (name, x) in [("strength", &logs), ("friction", &columns[1])] {
            for (i, r) in APART.into_iter().enumerate() {
                let set = (1.0 - f64::from(v.grain_share)) * (-std::f64::consts::PI * r * r).exp();
                let got = correlation(&x[..COUNT], &x[COUNT * (i + 1)..][..COUNT]);
                let error = (1.0 - set * set) / n.sqrt();
                look(format!("{name}, likeness {r} apart"), got, set, error);
            }
        }
        let got = correlation(&logs[..COUNT], &columns[1][..COUNT]);
        look("strength with friction".into(), got, 0.0, 1.0 / n.sqrt());
        wrong
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::GranularMaterial;

    fn mean(x: &[f64]) -> f64 {
        x.iter().sum::<f64>() / x.len() as f64
    }

    /// Mean, standard deviation.
    fn spread(x: &[f64]) -> (f64, f64) {
        let m = mean(x);
        (
            m,
            mean(&x.iter().map(|v| (v - m).powi(2)).collect::<Vec<_>>()).sqrt(),
        )
    }

    /// Places on a cubic lattice of `n` per side, `step` apart.
    fn block(n: usize, step: f64, from: [f64; 3]) -> Vec<[f64; 3]> {
        let at = |i: usize| [i % n, i / n % n, i / n / n];
        (0..n * n * n)
            .map(|i| std::array::from_fn(|a| from[a] + (at(i)[a] as f64 + 0.5) * step))
            .collect()
    }

    /// Shares of their material that grains drawn from `v` have.
    fn drawn_from(v: Variation) -> Vec<[f32; 3]> {
        let m = drawn::material(v);
        let share = |c| {
            let g = m.varied(c);
            assert_eq!(g.cohesion, g.tensile_strength);
            [
                g.cohesion / m.cohesion,
                g.friction_angle / m.friction_angle,
                g.density / m.density,
            ]
        };
        let codes = v.codes_at(&drawn::places(&Variation::natural(1)));
        codes.into_iter().map(share).collect()
    }

    /// Mean, scatter and scale of fluctuation of 64 000 grains are those set.
    #[test]
    fn drawn_grains_follow_the_variation_set() {
        let v = Variation::natural(1);
        assert_eq!(drawn::wrong(&v, &drawn_from(v)), [""; 0]);
    }

    /// Grains with twice the scatter, with another mean or with patches of another size are found.
    #[test]
    fn a_variation_other_than_set_is_found() {
        let v = Variation::natural(1);
        for (what, other) in [
            (
                "strength, scatter",
                Variation {
                    cohesion: 2.0 * v.cohesion,
                    ..v
                },
            ),
            (
                "friction, scatter",
                Variation {
                    friction: 2.0 * v.friction,
                    ..v
                },
            ),
            (
                "density, scatter",
                Variation {
                    density: 2.0 * v.density,
                    ..v
                },
            ),
            (
                "friction, likeness 0.5 apart",
                Variation {
                    length: 2.0 * v.length,
                    ..v
                },
            ),
        ] {
            let wrong = drawn::wrong(&v, &drawn_from(other));
            assert!(wrong.iter().any(|w| w == what), "{what}: {wrong:?}");
        }
        for (k, what) in ["strength, mean", "friction, mean", "density, mean"]
            .into_iter()
            .enumerate()
        {
            let mut shares = drawn_from(v);
            shares.iter_mut().for_each(|s| s[k] *= 1.03);
            let wrong = drawn::wrong(&v, &shares);
            assert!(wrong.iter().any(|w| w == what), "{what}: {wrong:?}");
        }
    }

    /// The field falls to `exp(-pi / 4)` over half a scale of fluctuation and to `exp(-pi)` over one.
    #[test]
    fn neighbours_correlate_over_the_scale_of_fluctuation() {
        let v = Variation {
            length: 0.5,
            ..Variation::natural(3)
        };
        let places = block(60, 0.25, [0.0; 3]);
        let here: Vec<[f64; 2]> = places.iter().map(|&p| v.field(p)).collect();
        for part in [0.25, 0.5, 1.0] {
            for axis in 0..3 {
                let there = places.iter().map(|&p| {
                    let mut q = p;
                    q[axis] += part * 0.5;
                    v.field(q)
                });
                let there: Vec<[f64; 2]> = there.collect();
                let want = (-std::f64::consts::PI * part * part).exp();
                for i in 0..2 {
                    let along: Vec<f64> =
                        here.iter().zip(&there).map(|(a, b)| a[i] * b[i]).collect();
                    let got = mean(&along);
                    println!("{part} of the scale along {axis}: {got:.3} of {want:.3}");
                    assert!((got - want).abs() < 0.03, "{got} for {want}");
                }
            }
        }
        let both: Vec<f64> = here.iter().map(|z| z[0] * z[1]).collect();
        assert!(mean(&both).abs() < 0.03, "the two fields hang together");
    }

    /// Cohesion averaged over cubes of 10 cm, as a lug meets it: the own share of the grains is
    /// gone there, the field is not.
    #[test]
    fn only_the_field_outlives_averaging() {
        let scatter = |grain_share: f32| {
            let v = Variation {
                grain_share,
                ..Variation::natural(5)
            };
            let cubes: Vec<f64> = (0..400)
                .map(|i| {
                    let from = [f64::from(i % 20), 0.0, f64::from(i / 20)];
                    let codes = v.codes_at(&block(5, 0.02, from));
                    mean(
                        &codes
                            .iter()
                            .map(|&c| f64::from(deviates(c)[0]))
                            .collect::<Vec<_>>(),
                    )
                })
                .collect();
            spread(&cubes).1
        };
        let (own, field) = (scatter(1.0), scatter(0.0));
        println!("scatter of 10 cm cubes of 125 grains: own share {own:.3}, field {field:.3}");
        assert!((own - 1.0 / 125f64.sqrt()).abs() < 0.02);
        assert!(field > 0.7);
    }

    #[test]
    fn a_place_always_gives_the_same_code() {
        let v = Variation::natural(9);
        let p = [451.2, -0.3, 77.0];
        assert_eq!(v.code_at(p), v.code_at(p.map(|x| x + 1e-6)));
        assert_eq!(
            v.codes_at(&[p, [0.0; 3]]),
            [v.code_at(p), v.code_at([0.0; 3])]
        );
        assert_ne!(v.code_at(p), Variation::natural(10).code_at(p));
        let codes = v.codes_at(&block(20, 0.1, [0.0; 3]));
        assert!(codes.iter().all(|&c| c & 0xff > 0 && c >> 8 > 0));
    }

    #[test]
    fn no_code_and_no_spread_leave_the_material_alone() {
        let plain = GranularMaterial::damp_sand();
        assert_eq!(plain.varied(12345), plain);
        let varied = GranularMaterial {
            variation: Some(Variation::natural(1)),
            ..plain
        };
        assert_eq!(varied.varied(0), varied);
        let middle = 128 + (128 << 8);
        assert_eq!(varied.varied(middle).friction_angle, plain.friction_angle);
        let mut bad = varied;
        bad.variation = Some(Variation {
            density: 0.4,
            ..Variation::natural(1)
        });
        assert!(bad.validate().is_err());
    }
}
