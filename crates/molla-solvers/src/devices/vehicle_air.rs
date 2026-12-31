//! Loads of the air on a road vehicle from coefficients measured over the yaw angle of the flow.
//!
//! The front and the rear half take the air at their own axle, so a gust that comes from the
//! side of the road or from ahead reaches the front first and turns the vehicle.

use std::collections::BTreeMap;

use molla_core::{Error, Result};
use molla_math::{Real, SpatialVector, Transform, Vec3};
use molla_sim::State;
use molla_sim::runtime::{BodyHandle, BodyKind, RigidScene};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VehicleAirId(pub u64);

/// Coefficients at one yaw angle, over dynamic pressure and frontal area; moments also over the
/// wheelbase, about the middle of the wheelbase and the track on the ground.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct YawRow {
    /// Angle between the air speed and the vehicle's axis (rad), from zero up.
    pub yaw: Real,
    pub drag: Real,
    pub side: Real,
    /// Lift at the front and the rear axle.
    pub lift: [Real; 2],
    /// Way of the side force ahead of the middle, over the wheelbase.
    pub centre: Real,
    pub roll: Real,
}

const fn row(yaw: Real, [drag, front, rear, side, centre, roll]: [Real; 6]) -> YawRow {
    YawRow {
        yaw: yaw * std::f64::consts::PI / 180.0,
        drag,
        side,
        lift: [front, rear],
        centre: centre / 100.0,
        roll,
    }
}

/// A tall five door off-road car with smooth wheel covers and a closed grill at full scale:
/// Docton, The simulation of transient cross winds on passenger vehicles, Durham 1996, table
/// 9.2. The roll moments are read from the picture of figure 9.6. Zero yaw is set to zero side
/// force.
pub const DOCTON_1996: [YawRow; 8] = [
    row(0.0, [0.379, -0.003, 0.029, 0.0, 0.0, 0.0]),
    row(5.0, [0.407, 0.015, 0.042, 0.247, 3.9, 0.065]),
    row(10.0, [0.441, 0.069, 0.082, 0.501, 8.3, 0.125]),
    row(15.0, [0.459, 0.125, 0.110, 0.749, 9.3, 0.20]),
    row(20.0, [0.463, 0.197, 0.143, 0.986, 10.0, 0.265]),
    row(25.0, [0.480, 0.298, 0.155, 1.224, 8.9, 0.33]),
    row(30.0, [0.499, 0.326, 0.108, 1.486, 7.6, 0.40]),
    row(35.0, [0.473, 0.340, 0.089, 1.639, 7.0, 0.44]),
];

/// Air around a vehicle on `body`.
#[derive(Clone, Debug, PartialEq)]
pub struct VehicleAirSpec {
    pub body: BodyHandle,
    /// Middle of the wheelbase and the track on the ground, in the body frame: +X forward, +Y
    /// left, +Z up.
    pub frame: Transform,
    /// Frontal area (m²) and wheelbase (m).
    pub area: Real,
    pub wheelbase: Real,
    /// Height over the ground at which the wind is taken (m).
    pub height: Real,
    /// Air density (kg/m³).
    pub density: Real,
    /// Measured rows with the yaw angle growing from zero. Past the last one its values hold.
    pub rows: Vec<YawRow>,
}

/// Loads averaged over the last step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VehicleAirReading {
    /// Velocity through the air at the front and the rear axle, vehicle frame (m/s).
    pub airspeed: [Vec3; 2],
    /// Force and moment about the middle on the ground, vehicle frame (N, N·m).
    pub force: Vec3,
    pub moment: Vec3,
    /// Whether the flow came from further aside than the measurements reach.
    pub beyond: bool,
}

/// Vehicles in the air of a rigid world.
#[derive(Clone, Default)]
pub struct VehicleAirs {
    next: u64,
    vehicles: BTreeMap<VehicleAirId, (VehicleAirSpec, VehicleAirReading)>,
}

/// Coefficients at `yaw` ≥ 0, linear between the rows.
fn coefficients(rows: &[YawRow], yaw: Real) -> YawRow {
    let above = rows.partition_point(|r| r.yaw <= yaw);
    let (Some(high), Some(low)) = (rows.get(above), rows.get(above.wrapping_sub(1))) else {
        return *rows.last().expect("rows are checked");
    };
    let part = (yaw - low.yaw) / (high.yaw - low.yaw);
    let mix = |a: Real, b: Real| a + (b - a) * part;
    YawRow {
        yaw,
        drag: mix(low.drag, high.drag),
        side: mix(low.side, high.side),
        lift: [
            mix(low.lift[0], high.lift[0]),
            mix(low.lift[1], high.lift[1]),
        ],
        centre: mix(low.centre, high.centre),
        roll: mix(low.roll, high.roll),
    }
}

impl VehicleAirSpec {
    fn check(&self) -> Result<()> {
        let sizes = [self.area, self.wheelbase, self.density];
        let rows = &self.rows;
        let finite = |r: &YawRow| {
            [
                r.yaw, r.drag, r.side, r.lift[0], r.lift[1], r.centre, r.roll,
            ]
            .iter()
            .all(|v| v.is_finite())
        };
        if sizes.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || !self.height.is_finite()
            || !self.frame.position.is_finite()
            || !self.frame.rotation.is_finite()
        {
            return Err(Error::Build("vehicle air sizes must be positive".into()));
        }
        if rows.first().is_none_or(|r| r.yaw != 0.0)
            || !rows.iter().all(finite)
            || rows.windows(2).any(|w| w[1].yaw <= w[0].yaw)
        {
            return Err(Error::Build(
                "vehicle air rows must start at zero yaw and grow".into(),
            ));
        }
        Ok(())
    }

    /// Force and moment in the vehicle frame from the air speeds at the two axles.
    fn loads(&self, airspeed: [Vec3; 2]) -> VehicleAirReading {
        let mut out = VehicleAirReading {
            airspeed,
            ..VehicleAirReading::default()
        };
        let last = self.rows[self.rows.len() - 1].yaw;
        for (axle, (air, ahead)) in airspeed.into_iter().zip([1.0, -1.0]).enumerate() {
            let yaw = air.y.abs().atan2(air.x.abs());
            out.beyond |= yaw > last;
            let c = coefficients(&self.rows, yaw);
            let load = 0.5 * self.density * self.area * (air.x * air.x + air.y * air.y);
            let aside = -air.y.signum() * load;
            let force = Vec3::new(
                -air.x.signum() * load * 0.5 * c.drag,
                aside * c.side * (0.5 + ahead * c.centre),
                load * c.lift[axle],
            );
            let place = Vec3::X * (0.5 * ahead * self.wheelbase);
            out.force += force;
            out.moment += place.cross(force) - Vec3::X * (aside * 0.5 * c.roll * self.wheelbase);
        }
        out
    }
}

impl VehicleAirs {
    pub fn insert(&mut self, scene: &RigidScene, spec: VehicleAirSpec) -> Result<VehicleAirId> {
        if scene.body(spec.body).is_none() {
            return Err(Error::Build("vehicle air body is missing".into()));
        }
        spec.check()?;
        self.next += 1;
        let id = VehicleAirId(self.next);
        self.vehicles
            .insert(id, (spec, VehicleAirReading::default()));
        Ok(id)
    }

    pub fn remove(&mut self, id: VehicleAirId) -> bool {
        self.vehicles.remove(&id).is_some()
    }

    pub fn reading(&self, id: VehicleAirId) -> Option<VehicleAirReading> {
        self.vehicles.get(&id).map(|v| v.1)
    }

    pub fn active(&self) -> bool {
        !self.vehicles.is_empty()
    }

    pub(crate) fn before_step(&mut self) {
        for (_, reading) in self.vehicles.values_mut() {
            *reading = VehicleAirReading::default();
        }
    }

    /// Adds the loads of every vehicle; `wind` gives the air at a point of a body.
    pub(crate) fn apply(
        &mut self,
        scene: &RigidScene,
        state: &State,
        wrenches: &mut [SpatialVector],
        weight: Real,
        wind: &dyn Fn(BodyHandle, Vec3) -> Vec3,
    ) -> Result<()> {
        if self.vehicles.is_empty() {
            return Ok(());
        }
        let poses = state.body_q.host()?;
        let velocities = state.body_qd.host()?;
        let centers = scene.model().body_com.host()?;
        for (spec, reading) in self.vehicles.values_mut() {
            let (Some(body), Some(desc)) = (scene.body_index(spec.body), scene.body(spec.body))
            else {
                continue;
            };
            if !desc.enabled || desc.kind != BodyKind::Dynamic {
                continue;
            }
            let i = body.index();
            let frame = poses[i].compose(&spec.frame);
            let com = poses[i].transform_point(centers[i]);
            let airspeed = [0.5, -0.5].map(|part| {
                let place = Vec3::new(part * spec.wheelbase, 0.0, spec.height);
                let point = frame.transform_point(place);
                let velocity = velocities[i].linear + velocities[i].angular.cross(point - com);
                frame.rotation.conjugate() * (velocity - wind(spec.body, point))
            });
            let load = spec.loads(airspeed);
            let force = frame.rotation * load.force;
            wrenches[i].linear += force;
            wrenches[i].angular +=
                (frame.position - com).cross(force) + frame.rotation * load.moment;
            for (sum, air) in reading.airspeed.iter_mut().zip(load.airspeed) {
                *sum += air * weight;
            }
            reading.force += load.force * weight;
            reading.moment += load.moment * weight;
            reading.beyond |= load.beyond;
        }
        Ok(())
    }
}
