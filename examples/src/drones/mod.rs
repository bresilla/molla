//! Drones: rotor thrust and drag, flight control and the orchard downwash.

pub mod drone_flight;
pub mod drone_orchard;
pub mod drone_payload;
pub mod drone_swarm;
pub mod quadrotor;
pub mod robot_bird;

use crate::catalog::Entry;

pub const EXAMPLES: &[Entry] = &[
    Entry::Scene(&quadrotor::SPEC),
    Entry::Scene(&drone_flight::SPEC),
    Entry::Scene(&drone_payload::SPEC),
    Entry::Scene(&drone_swarm::SPEC),
    Entry::Scene(&robot_bird::SPEC),
    Entry::App(&drone_orchard::APP),
    Entry::App(&drone_orchard::AG_SPRAY),
];
