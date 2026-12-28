//! Energy balance of the drive: what the motors put in, and where it went.

use crate::harness::ground_work::SmallSteps;
use crate::harness::prelude::*;
use crate::vehicles::rover::machine::Rover;

#[derive(Default)]
pub struct Ledger {
    start: f64,
    /// Energy lost by sliding and pressing at the contacts, and in the hinge of the see-saw (J).
    pub contact: f64,
    pub hinge: f64,
    /// Largest energy unaccounted for at the end of any picture so far (J).
    pub widest: f64,
    /// Sliding speed of each tread over what it touched in the last step, mean by load (m/s).
    pub slip: [f64; 4],
    /// Steps whose contacts could not be told apart by small step.
    pub unsplit: f64,
}

/// Energy in the motion, the height and the springs of `bodies` and `rover`.
fn stored(world: &RigidWorld, bodies: &[BodyHandle], rover: &Rover) -> Result<f64> {
    let springs: f64 = rover.readings.iter().map(|r| r.stored).sum();
    Ok(rigid::energy(world, bodies)? + springs)
}

impl Ledger {
    pub fn begin(world: &RigidWorld, bodies: &[BodyHandle], rover: &Rover) -> Result<Self> {
        Ok(Self {
            start: stored(world, bodies, rover)?,
            ..Default::default()
        })
    }

    /// Steps `world` by `h` and adds the work of the contact forces of `bodies` in it.
    pub fn step(
        &mut self,
        world: &mut RigidWorld,
        bodies: &[BodyHandle],
        rover: &Rover,
        h: f64,
    ) -> Result<()> {
        let steps = SmallSteps::take(world, bodies, h)?;
        let mut sums = [[0.0; 2]; 4];
        self.unsplit += f64::from(u8::from(!steps.splits(world)));
        for touch in steps.touches(world) {
            self.contact += touch.loss();
            let wheel = (0..4).find(|k| touch.bodies.contains(&Some(rover.wheel(*k))));
            if let Some(k) = wheel {
                let contact = &touch.contact;
                let across = touch.slip - contact.normal * touch.slip.dot(contact.normal);
                sums[k][0] += contact.normal_impulse * across.length();
                sums[k][1] += contact.normal_impulse;
            }
        }
        self.slip = sums.map(|[sum, load]| if load > 0.0 { sum / load } else { 0.0 });
        Ok(())
    }

    pub fn watch(
        &mut self,
        world: &RigidWorld,
        bodies: &[BodyHandle],
        rover: &Rover,
    ) -> Result<()> {
        self.widest = self.widest.max(self.stray(world, bodies, rover)?.abs());
        Ok(())
    }

    /// Energy (J) that is missing (positive) or came from nowhere (negative).
    pub fn stray(&self, world: &RigidWorld, bodies: &[BodyHandle], rover: &Rover) -> Result<f64> {
        let work: f64 = rover.work.iter().sum();
        let lost: f64 = rover.readings.iter().map(|r| r.lost).sum();
        let gained = stored(world, bodies, rover)? - self.start;
        Ok(work - gained - lost - self.contact - self.hinge)
    }
}
