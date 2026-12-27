//! A small multilayer network in single precision with batched gradients, and the Adam rule.

/// Layer widths from input to output.
#[derive(Clone, Debug, PartialEq)]
pub struct Net {
    pub sizes: Vec<usize>,
    /// Layer after layer: weights row by row per input, then the biases.
    pub weights: Vec<f32>,
}

/// Values of every layer for a batch, kept for the backward pass.
#[derive(Default)]
pub struct Trace {
    layers: Vec<Vec<f32>>,
    slope: Vec<f32>,
    next: Vec<f32>,
}

/// `a * b + c`, fused where the caller was compiled for it.
#[inline(always)]
fn madd<const FUSED: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FUSED { a.mul_add(b, c) } else { a * b + c }
}

/// Exponential of a non-positive number to about 1e-4.
#[inline(always)]
fn decay<const FUSED: bool>(x: f32) -> f32 {
    let t = x.max(-20.0) * std::f32::consts::LOG2_E;
    let whole = t.floor();
    let f = t - whole;
    let p = madd::<FUSED>(f, 0.013_52, 0.052_0);
    let p = madd::<FUSED>(p, f, 0.241_4);
    let p = madd::<FUSED>(p, f, 0.693_08);
    let p = madd::<FUSED>(p, f, 1.0);
    f32::from_bits(((whole + 127.0) as i32 as u32) << 23) * p
}

/// `out += x w` for `n` samples of `x`; `w` holds one row of `width` per input.
#[inline(always)]
fn multiply<const F: bool>(x: &[f32], w: &[f32], width: usize, out: &mut [f32]) {
    let inputs = w.len() / width;
    for (x, out) in x.chunks_exact(inputs).zip(out.chunks_exact_mut(width)) {
        let rows = w.chunks_exact(4 * width);
        let tail = rows.remainder();
        for (x, w) in x.chunks_exact(4).zip(rows) {
            let (a, rest) = w.split_at(width);
            let (b, rest) = rest.split_at(width);
            let (c, d) = rest.split_at(width);
            for k in 0..width {
                let s = madd::<F>(x[0], a[k], out[k]);
                let s = madd::<F>(x[1], b[k], s);
                let s = madd::<F>(x[2], c[k], s);
                out[k] = madd::<F>(x[3], d[k], s);
            }
        }
        for (x, w) in x[inputs / 4 * 4..].iter().zip(tail.chunks_exact(width)) {
            for k in 0..width {
                out[k] = madd::<F>(*x, w[k], out[k]);
            }
        }
    }
}

/// `grad += x' d` over a batch.
#[inline(always)]
fn outer<const F: bool>(x: &[f32], d: &[f32], inputs: usize, width: usize, grad: &mut [f32]) {
    let whole = x.len() / inputs / 4 * 4;
    for (x, d) in x.chunks_exact(4 * inputs).zip(d.chunks_exact(4 * width)) {
        let (a, rest) = d.split_at(width);
        let (b, rest) = rest.split_at(width);
        let (c, e) = rest.split_at(width);
        for (i, g) in grad.chunks_exact_mut(width).enumerate() {
            let x = [x[i], x[inputs + i], x[2 * inputs + i], x[3 * inputs + i]];
            for k in 0..width {
                let s = madd::<F>(x[0], a[k], g[k]);
                let s = madd::<F>(x[1], b[k], s);
                let s = madd::<F>(x[2], c[k], s);
                g[k] = madd::<F>(x[3], e[k], s);
            }
        }
    }
    let left = x[whole * inputs..].chunks_exact(inputs);
    for (x, d) in left.zip(d[whole * width..].chunks_exact(width)) {
        for (x, g) in x.iter().zip(grad.chunks_exact_mut(width)) {
            for k in 0..width {
                g[k] = madd::<F>(*x, d[k], g[k]);
            }
        }
    }
}

/// `out = d w'` over a batch.
#[inline(always)]
fn back<const F: bool>(d: &[f32], w: &[f32], width: usize, out: &mut [f32]) {
    const LANES: usize = 8;
    let inputs = w.len() / width;
    for (d, out) in d.chunks_exact(width).zip(out.chunks_exact_mut(inputs)) {
        for (w, out) in w.chunks_exact(width).zip(out) {
            let mut sum = [0.0; LANES];
            for (d, w) in d.chunks_exact(LANES).zip(w.chunks_exact(LANES)) {
                for k in 0..LANES {
                    sum[k] = madd::<F>(d[k], w[k], sum[k]);
                }
            }
            let mut total: f32 = sum.iter().sum();
            for k in width / LANES * LANES..width {
                total += d[k] * w[k];
            }
            *out = total;
        }
    }
}

#[inline(always)]
fn forward<const F: bool>(net: &Net, trace: &mut Trace) {
    let mut at = 0;
    let last = net.sizes.len() - 2;
    for l in 0..=last {
        let (inputs, width) = (net.sizes[l], net.sizes[l + 1]);
        let (w, rest) = net.weights[at..].split_at(inputs * width);
        let bias = &rest[..width];
        at += (inputs + 1) * width;
        let (before, after) = trace.layers.split_at_mut(l + 1);
        let (x, y) = (&before[l], &mut after[0]);
        y.clear();
        for _ in 0..x.len() / inputs {
            y.extend_from_slice(bias);
        }
        multiply::<F>(x, w, width, y);
        if l < last {
            for v in y.iter_mut() {
                let low = decay::<F>(v.min(0.0)) - 1.0;
                *v = if *v > 0.0 { *v } else { low };
            }
        }
    }
}

#[inline(always)]
fn backward<const F: bool>(net: &Net, trace: &mut Trace, seed: &[f32], grad: &mut [f32]) {
    let mut at = net.weights.len();
    let layers = net.sizes.len() - 1;
    trace.slope.clear();
    trace.slope.extend_from_slice(seed);
    for l in (0..layers).rev() {
        let (inputs, width) = (net.sizes[l], net.sizes[l + 1]);
        if l + 1 < layers {
            for (s, y) in trace.slope.iter_mut().zip(&trace.layers[l + 1]) {
                *s *= if *y > 0.0 { 1.0 } else { *y + 1.0 };
            }
        }
        at -= (inputs + 1) * width;
        let (g, rest) = grad[at..].split_at_mut(inputs * width);
        outer::<F>(&trace.layers[l], &trace.slope, inputs, width, g);
        for d in trace.slope.chunks_exact(width) {
            for (g, d) in rest[..width].iter_mut().zip(d) {
                *g += d;
            }
        }
        if l > 0 {
            trace.next.resize(trace.slope.len() / width * inputs, 0.0);
            back::<F>(
                &trace.slope,
                &net.weights[at..at + inputs * width],
                width,
                &mut trace.next,
            );
            std::mem::swap(&mut trace.slope, &mut trace.next);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn forward_wide(net: &Net, trace: &mut Trace) {
    forward::<true>(net, trace);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn backward_wide(net: &Net, trace: &mut Trace, seed: &[f32], grad: &mut [f32]) {
    backward::<true>(net, trace, seed, grad);
}

#[cfg(target_arch = "x86_64")]
fn wide() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

impl Net {
    pub fn count(sizes: &[usize]) -> usize {
        sizes.windows(2).map(|s| (s[0] + 1) * s[1]).sum()
    }

    /// Random weights of spread `1 / sqrt(inputs)`, those of the last layer times `last`.
    pub fn new(sizes: &[usize], last: f32, random: &mut Random) -> Self {
        let mut weights = Vec::with_capacity(Self::count(sizes));
        for (l, s) in sizes.windows(2).enumerate() {
            let gain = if l + 2 == sizes.len() { last } else { 1.2 };
            let spread = gain / (s[0] as f32).sqrt();
            weights.extend((0..s[0] * s[1]).map(|_| spread * random.normal()));
            weights.extend((0..s[1]).map(|_| 0.0));
        }
        Self {
            sizes: sizes.to_vec(),
            weights,
        }
    }

    /// Outputs for the samples in `x`, one after the other. Hidden layers are ELU units.
    pub fn run<'a>(&self, x: &[f32], trace: &'a mut Trace) -> &'a [f32] {
        trace.layers.resize_with(self.sizes.len(), Vec::new);
        trace.layers[0].clear();
        trace.layers[0].extend_from_slice(x);
        #[cfg(target_arch = "x86_64")]
        if wide() {
            // SAFETY: the processor has both features.
            unsafe { forward_wide(self, trace) };
            return &trace.layers[self.sizes.len() - 1];
        }
        forward::<false>(self, trace);
        &trace.layers[self.sizes.len() - 1]
    }

    /// Add to `grad` the gradient of `sum(seed * output)` of the batch in `trace`.
    pub fn pull(&self, trace: &mut Trace, seed: &[f32], grad: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if wide() {
            // SAFETY: the processor has both features.
            unsafe { backward_wide(self, trace, seed, grad) };
            return;
        }
        backward::<false>(self, trace, seed, grad);
    }
}

/// First and second moments of the Adam rule.
#[derive(Clone, Default)]
pub struct Adam {
    pub mean: Vec<f32>,
    pub square: Vec<f32>,
    pub steps: u32,
}

impl Adam {
    pub fn new(n: usize) -> Self {
        Self {
            mean: vec![0.0; n],
            square: vec![0.0; n],
            steps: 0,
        }
    }

    pub fn step(&mut self, weights: &mut [f32], grad: &[f32], rate: f32) {
        const BETA: [f32; 2] = [0.9, 0.999];
        self.steps += 1;
        let fade = BETA.map(|b| 1.0 - b.powi(self.steps as i32));
        let rate = rate * fade[1].sqrt() / fade[0];
        for i in 0..weights.len() {
            self.mean[i] = BETA[0] * self.mean[i] + (1.0 - BETA[0]) * grad[i];
            self.square[i] = BETA[1] * self.square[i] + (1.0 - BETA[1]) * grad[i] * grad[i];
            weights[i] -= rate * self.mean[i] / (self.square[i].sqrt() + 1.0e-8);
        }
    }
}

/// Counter-based random numbers.
#[derive(Clone, Copy, Debug)]
pub struct Random(pub u64);

impl Random {
    pub fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Even over 0..1.
    pub fn unit(&mut self) -> f64 {
        (self.bits() >> 11) as f64 / (1_u64 << 53) as f64
    }

    pub fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }

    pub fn below(&mut self, n: usize) -> usize {
        ((self.unit() * n as f64) as usize).min(n - 1)
    }

    pub fn normal(&mut self) -> f32 {
        let radius = (-2.0 * (1.0 - self.unit()).ln()).sqrt();
        (radius * (std::f64::consts::TAU * self.unit()).cos()) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_gradient_matches_central_differences() {
        let mut random = Random(5);
        let mut net = Net::new(&[11, 13, 9, 3], 1.0, &mut random);
        let n = 7;
        let x: Vec<f32> = (0..11 * n).map(|_| random.normal()).collect();
        let seed: Vec<f32> = (0..3 * n).map(|_| random.normal()).collect();
        let mut trace = Trace::default();
        net.run(&x, &mut trace);
        let mut grad = vec![0.0; net.weights.len()];
        net.pull(&mut trace, &seed, &mut grad);
        let mut value = |net: &Net| -> f64 {
            let out = net.run(&x, &mut trace);
            out.iter().zip(&seed).map(|(a, b)| f64::from(a * b)).sum()
        };
        for i in (0..grad.len()).step_by(5) {
            let kept = net.weights[i];
            net.weights[i] = kept + 5e-3;
            let high = value(&net);
            net.weights[i] = kept - 5e-3;
            let numeric = (high - value(&net)) / 1e-2;
            net.weights[i] = kept;
            let error = (numeric - f64::from(grad[i])).abs();
            assert!(
                error < 2e-2 * (1.0 + numeric.abs()),
                "{i}: {numeric} {}",
                grad[i]
            );
        }
    }

    #[test]
    fn plain_and_wide_paths_agree() {
        let mut random = Random(6);
        let net = Net::new(&[10, 21, 4], 1.0, &mut random);
        let x: Vec<f32> = (0..50).map(|_| random.normal()).collect();
        let mut a = Trace::default();
        let wide = net.run(&x, &mut a).to_vec();
        forward::<false>(&net, &mut a);
        for (p, q) in wide.iter().zip(&a.layers[2]) {
            assert!((p - q).abs() < 1e-5);
        }
    }
}
