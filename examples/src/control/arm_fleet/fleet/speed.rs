//! Speed of the physics alone.

use super::*;
use std::time::Instant;

const FRAME: f64 = 1.0 / 30.0;
/// Frames of the measurement, and the frames before them left out.
const MEASURED: usize = 60;
const WARM_UP: usize = 10;

/// Median of `values`.
pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

impl Fleet {
    /// Wall times (s) of the field alone in each video frame of the first seconds of its own
    /// motion: the physics until the GPU is done, the part before its last submission, the new
    /// goals, and the read-back. The physics is the upload of the targets, the compensation and
    /// the solver steps; a read-back of a field of one arm tells when they are done. `before`
    /// runs ahead of each frame.
    pub fn frames(&mut self, mut before: impl FnMut()) -> Result<Vec<[f64; 4]>> {
        let engine = self.engine.as_ref().ok_or("needs a GPU engine")?;
        let steps = (FRAME / self.dt).round() as usize;
        let mut plan = self.plan.clone();
        let mut orders = vec![(self.q.clone(), self.qd.clone()); steps];
        let mut times = Vec::new();
        for frame in 0..WARM_UP + MEASURED {
            let start = (frame * steps) as f64 * self.dt;
            let clock = Instant::now();
            let due = plan.due(start + steps as f64 * self.dt);
            plan.renew(&due, &mut self.ik)?;
            let planned = clock.elapsed();
            for (k, (q, qd)) in orders.iter_mut().enumerate() {
                Self::commands(&plan, start + k as f64 * self.dt, q, qd);
            }
            before();
            self.solos[0].read(Some(engine))?;
            let clock = Instant::now();
            for (q, qd) in &orders {
                self.field.command(Some(engine), q, qd)?;
                self.field.step(self.dt)?;
            }
            let submitted = clock.elapsed();
            self.solos[0].read(Some(engine))?;
            let done = clock.elapsed();
            let clock = Instant::now();
            self.field.read(Some(engine))?;
            let read = clock.elapsed();
            times.push([done, submitted, planned, read].map(|t| t.as_secs_f64()));
        }
        Ok(times.split_off(WARM_UP))
    }
}

#[test]
#[ignore = "measures time on the GPU; run it under the GPU lock"]
fn the_full_field_against_real_time() {
    let engine = crate::harness::gpu::cached(Engine::new_gpu().unwrap()).unwrap();
    let mut fleet = Fleet::new(Some(engine), [125, 80], DT, Fault::None).unwrap();
    let times = fleet.frames(|| ()).unwrap();
    let [done, submitted, plan, read] =
        std::array::from_fn(|k| median(times.iter().map(|t| t[k]).collect()));
    eprintln!(
        "{} arms: {:.2} ms of physics a frame ({:.2} ms to submit), {:.2} times real time; goals {:.2} ms, read-back {:.2} ms",
        fleet.count(),
        1e3 * done,
        1e3 * submitted,
        FRAME / done,
        1e3 * plan,
        1e3 * read,
    );
}
