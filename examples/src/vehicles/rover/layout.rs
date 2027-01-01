//! Main measures of the rover.

use crate::harness::steering::Castor;

/// Half the wheelbase, half the distance between the steering axes, how far a wheel stands
/// outside its axis, and the wheel.
pub struct Layout {
    pub reach: f64,
    pub side: f64,
    pub offset: f64,
    pub radius: f64,
    pub width: f64,
}

pub const LAYOUT: Layout = Layout {
    reach: 0.45,
    side: 0.30,
    offset: 0.12,
    radius: 0.20,
    width: 0.10,
};

impl Layout {
    pub const fn castor(&self, front: bool, right: bool) -> Castor {
        let side = if right { 1.0 } else { -1.0 };
        Castor {
            pivot: [
                if front { self.reach } else { -self.reach },
                side * self.side,
            ],
            offset: side * self.offset,
            reach: 1.66,
        }
    }
}
