//! Light ribbons that hang in the air of the grid and show it. They do not push it back.

use super::strip;
use crate::harness::prelude::*;
use molla_core::{Pack, Unpack};
use molla_solvers::airflow::AirState;

const PIECES: usize = 12;
/// Speed at which a ribbon falls in still air, m/s.
const FALL: f64 = 1.2;
const GRAVITY: f64 = 9.81;

pub struct Ribbon {
    points: [Vec3; PIECES + 1],
    before: [Vec3; PIECES + 1],
    piece: f64,
    colour: Color32,
}

impl Ribbon {
    pub fn new(anchor: Vec3, length: f64, colour: Color32) -> Self {
        let piece = length / PIECES as f64;
        let points = std::array::from_fn(|i| anchor - Vec3::Y * piece * i as f64);
        Self {
            points,
            before: points,
            piece,
            colour,
        }
    }

    pub fn step(&mut self, anchor: Vec3, air: &AirState, h: f64) -> Result<()> {
        for (point, before) in self.points.iter_mut().zip(&mut self.before) {
            let speed = (*point - *before) / h;
            let wind = air.velocity_at(*point)?;
            // Drag with the square of the speed, solved for the end of the step.
            let pace = GRAVITY * (wind - speed).length().max(0.1 * FALL) / (FALL * FALL);
            let next = (speed + h * (pace * wind - Vec3::Y * GRAVITY)) / (1.0 + h * pace);
            *before = *point;
            *point += next * h;
        }
        for _ in 0..12 {
            self.points[0] = anchor;
            for i in 0..PIECES {
                let line = self.points[i + 1] - self.points[i];
                let long = line.length().max(1e-9);
                let shift = line * ((long - self.piece) / long);
                if i == 0 {
                    self.points[1] -= shift;
                } else {
                    self.points[i] += shift * 0.5;
                    self.points[i + 1] -= shift * 0.5;
                }
            }
        }
        Ok(())
    }

    pub fn save(&self, pack: &mut Pack) {
        for point in self.points.iter().chain(&self.before) {
            pack.reals(&point.to_array());
        }
    }

    pub fn restore(&mut self, from: &mut Unpack) -> Result<()> {
        for point in self.points.iter_mut().chain(&mut self.before) {
            *point = Vec3::from_array(from.reals()?);
        }
        Ok(())
    }

    /// Angle of the whole ribbon from hanging straight down, rad.
    #[cfg(test)]
    pub fn lift(&self) -> f64 {
        let line = self.points[PIECES] - self.points[0];
        line.x.hypot(line.z).atan2(-line.y)
    }

    pub fn draw(&self, canvas: &mut Canvas) {
        const HALF: f64 = 0.012;
        let points: Vec<Vec3> = (self.points.iter())
            .flat_map(|p| [*p - Vec3::Z * HALF, *p + Vec3::Z * HALF])
            .collect();
        canvas.surface(&points, &strip(points.len()), self.colour);
    }
}
