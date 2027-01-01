//! Values that pass through rows of given ones without a stop and without a swing past them.

/// Values at time `t` of `rows`, whose first entry is their time, on monotone cubics (Fritsch
/// and Carlson 1980). Before the first and after the last row they stand still.
pub fn glide<const N: usize>(rows: &[[f64; N]], t: f64) -> [f64; N] {
    let last = rows.len() - 1;
    let t = t.clamp(rows[0][0], rows[last][0]);
    let n = rows[1..last].iter().filter(|r| r[0] <= t).count();
    std::array::from_fn(|q| {
        let rise = |n: usize| (rows[n + 1][q] - rows[n][q]) / (rows[n + 1][0] - rows[n][0]);
        let slope = |n: usize| {
            if n == 0 || n == last || rise(n - 1) * rise(n) <= 0.0 {
                0.0
            } else {
                2.0 / (1.0 / rise(n - 1) + 1.0 / rise(n))
            }
        };
        let (a, b) = (rows[n], rows[n + 1]);
        let wide = b[0] - a[0];
        let u = (t - a[0]) / wide;
        let (v, w) = (u * u * (3.0 - 2.0 * u), u * (1.0 - u));
        a[q] + (b[q] - a[q]) * v + wide * w * (slope(n) * (1.0 - u) - slope(n + 1) * u)
    })
}
