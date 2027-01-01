//! Spacecraft navigation sensor presets and their fusion filter.
//!
//! - 6-DOF IMU ([`ImuSpec`]): gyroscope angle random walk, rate random walk,
//!   turn-on bias and quantization; accelerometer specific force (zero in
//!   orbital free fall), velocity random walk and bias walk; lever arm.
//! - Star tracker ([`StarTrackerSpec`]): anisotropic cross-boresight and roll
//!   attitude noise, sun exclusion and slew-rate blinding.
//! - Rendezvous LiDAR ([`LidarSpec`]): range, bearing, range rate and
//!   close-range relative pose with range-dependent noise and FOV/range dropout.
//! - [`NavigationFilter`]: fuses the three into attitude, gyro bias and relative pose.
//!
//! Every sensor samples, adds noise and delays its output through
//! [`crate::noise::Channel`]; the physics side supplies field accelerations,
//! the sun direction and structural bending through [`SpaceInputs`].

use std::collections::BTreeMap;

use molla_core::{Error, Result};
use molla_math::{Quat, Real, Transform, Vec3};
use molla_sim::runtime::{BodyHandle, RigidScene};

use crate::noise::{Channel, Noise, SensorRng, Timing};
use crate::rig::specific_force;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ImuId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StarTrackerId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LidarId(pub u64);

/// 6-DOF spacecraft IMU specification (gyroscope + accelerometer).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImuSpec {
    pub body: BodyHandle,
    /// Mounting pose in body frame (`position` adds lever-arm kinematics).
    pub mount_frame: Transform,
    /// Output sample rate (Hz); `0.0` samples every physics step.
    pub sample_rate_hz: Real,
    /// Measurement transport latency (s).
    pub latency_s: Real,
    /// Initial gyroscope bias in sensor frame (rad/s).
    pub gyro_bias_init: Vec3,
    /// Gyroscope angle random walk density (rad / sqrt(s)).
    pub gyro_arw: Real,
    /// Gyroscope rate random walk density (rad / s^(3/2)).
    pub gyro_rrw: Real,
    /// Gyroscope quantization step (rad/s); `0.0` disables it.
    pub gyro_quantization: Real,
    /// Initial accelerometer bias in sensor frame (m/s^2).
    pub accel_bias_init: Vec3,
    /// Accelerometer velocity random walk density (m / s^(3/2)).
    pub accel_vrw: Real,
    /// Accelerometer bias random walk density (m / s^(5/2)).
    pub accel_rrw: Real,
    pub seed: u64,
}

impl ImuSpec {
    /// Tactical-grade fiber-optic IMU (LN-200S class).
    pub fn tactical_fog(body: BodyHandle, seed: u64) -> Self {
        Self {
            body,
            mount_frame: Transform::IDENTITY,
            sample_rate_hz: 100.0,
            latency_s: 0.005,
            gyro_bias_init: Vec3::new(4.8e-5, -3.5e-5, 2.9e-5),
            gyro_arw: 3.5e-5,
            gyro_rrw: 5.0e-7,
            gyro_quantization: 1.0e-6,
            accel_bias_init: Vec3::new(8.0e-4, -6.0e-4, 5.0e-4),
            accel_vrw: 2.5e-4,
            accel_rrw: 5.0e-6,
            seed,
        }
    }

    /// Space-grade MEMS IMU with higher noise and bias.
    pub fn space_mems(body: BodyHandle, seed: u64) -> Self {
        Self {
            body,
            mount_frame: Transform::IDENTITY,
            sample_rate_hz: 100.0,
            latency_s: 0.010,
            gyro_bias_init: Vec3::new(3.0e-4, -2.5e-4, 1.8e-4),
            gyro_arw: 2.0e-4,
            gyro_rrw: 4.0e-6,
            gyro_quantization: 5.0e-6,
            accel_bias_init: Vec3::new(3.0e-3, -2.0e-3, 2.5e-3),
            accel_vrw: 1.5e-3,
            accel_rrw: 3.0e-5,
            seed,
        }
    }

    fn timing(&self) -> Timing {
        Timing {
            period: if self.sample_rate_hz > 0.0 {
                1.0 / self.sample_rate_hz
            } else {
                0.0
            },
            phase: 0.0,
            delay: self.latency_s,
        }
    }

    /// Gyroscope channel noise.
    pub fn gyro_noise(&self) -> Noise {
        Noise {
            density: self.gyro_arw,
            bias: self.gyro_bias_init.to_array().to_vec(),
            bias_walk: self.gyro_rrw,
            quantization: self.gyro_quantization,
            ..Noise::default()
        }
    }

    /// Accelerometer channel noise.
    pub fn accel_noise(&self) -> Noise {
        Noise {
            density: self.accel_vrw,
            bias: self.accel_bias_init.to_array().to_vec(),
            bias_walk: self.accel_rrw,
            ..Noise::default()
        }
    }
}

/// Latest delivered IMU measurement, in the sensor mount frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImuReading {
    /// Measured angular velocity (rad/s).
    pub angular_velocity: Vec3,
    /// Measured specific force (m/s^2).
    pub specific_force: Vec3,
    /// Current gyroscope bias (rad/s).
    pub true_gyro_bias: Vec3,
    /// Current accelerometer bias (m/s^2).
    pub true_accel_bias: Vec3,
    /// Sample time of the delivered measurement (s).
    pub timestamp_s: Real,
    /// A new measurement arrived this step.
    pub fresh: bool,
}

/// Star tracker specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarTrackerSpec {
    pub body: BodyHandle,
    /// Mounting pose in body frame; boresight is the mount's +X.
    pub mount_frame: Transform,
    pub sample_rate_hz: Real,
    pub latency_s: Real,
    /// Cross-boresight attitude noise (rad, 1 sigma).
    pub cross_axis_noise_rad: Real,
    /// Roll noise about the boresight (rad, 1 sigma).
    pub boresight_noise_rad: Real,
    /// Sun exclusion half-angle (rad).
    pub sun_exclusion_rad: Real,
    /// Body rate above which tracking is lost (rad/s).
    pub max_slew_rate_rad_s: Real,
    pub seed: u64,
}

impl StarTrackerSpec {
    /// Low Earth orbit flight star tracker (Sodern Hydra, Ball CT-2020 class).
    pub fn leo_flight(body: BodyHandle, mount_frame: Transform, seed: u64) -> Self {
        Self {
            body,
            mount_frame,
            sample_rate_hz: 5.0,
            latency_s: 0.08,
            cross_axis_noise_rad: 5.0_f64.to_radians() / 3600.0,
            boresight_noise_rad: 35.0_f64.to_radians() / 3600.0,
            sun_exclusion_rad: 30.0_f64.to_radians(),
            max_slew_rate_rad_s: 0.25,
            seed,
        }
    }
}

/// Latest delivered star tracker measurement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarTrackerReading {
    /// Measured body orientation in world.
    pub orientation: Quat,
    pub valid: bool,
    pub sun_blinded: bool,
    pub rate_blinded: bool,
    pub timestamp_s: Real,
    pub fresh: bool,
}

impl Default for StarTrackerReading {
    fn default() -> Self {
        Self {
            orientation: Quat::IDENTITY,
            valid: false,
            sun_blinded: false,
            rate_blinded: false,
            timestamp_s: 0.0,
            fresh: false,
        }
    }
}

/// Rendezvous LiDAR specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LidarSpec {
    /// Host body carrying the sensor.
    pub body: BodyHandle,
    /// Tracked target body.
    pub target_body: BodyHandle,
    /// Mounting pose in host body frame; boresight is the mount's +X.
    pub mount_frame: Transform,
    /// Tracked point on the target, target body frame.
    pub target_point_local: Vec3,
    pub sample_rate_hz: Real,
    pub latency_s: Real,
    pub min_range_m: Real,
    pub max_range_m: Real,
    pub fov_half_angle_rad: Real,
    /// Constant range noise (m, 1 sigma).
    pub range_noise_m: Real,
    /// Range noise per metre of range.
    pub range_noise_scale: Real,
    /// Azimuth and elevation noise (rad, 1 sigma).
    pub bearing_noise_rad: Real,
    pub range_rate_noise_mps: Real,
    /// Relative attitude noise (rad, 1 sigma).
    pub pose_att_noise_rad: Real,
    pub seed: u64,
}

impl LidarSpec {
    /// Rendezvous proximity LiDAR (DragonEye, TriDAR class).
    pub fn rendezvous_proximity(
        body: BodyHandle,
        target_body: BodyHandle,
        mount_frame: Transform,
        target_point_local: Vec3,
        seed: u64,
    ) -> Self {
        Self {
            body,
            target_body,
            mount_frame,
            target_point_local,
            sample_rate_hz: 10.0,
            latency_s: 0.04,
            min_range_m: 0.05,
            max_range_m: 150.0,
            fov_half_angle_rad: 55.0_f64.to_radians(),
            range_noise_m: 0.004,
            range_noise_scale: 4.0e-4,
            bearing_noise_rad: 0.0008,
            range_rate_noise_mps: 0.006,
            pose_att_noise_rad: 0.0035,
            seed,
        }
    }
}

/// Latest delivered LiDAR measurement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LidarReading {
    pub range_m: Real,
    /// Azimuth about the mount's +Z from +X (rad).
    pub azimuth_rad: Real,
    /// Elevation above the mount's XY plane (rad).
    pub elevation_rad: Real,
    pub range_rate_mps: Real,
    /// Target point in the mount frame (m).
    pub relative_position_sensor: Vec3,
    /// Target orientation relative to the host.
    pub relative_orientation: Quat,
    pub valid: bool,
    pub timestamp_s: Real,
    pub fresh: bool,
}

impl Default for LidarReading {
    fn default() -> Self {
        Self {
            range_m: 0.0,
            azimuth_rad: 0.0,
            elevation_rad: 0.0,
            range_rate_mps: 0.0,
            relative_position_sensor: Vec3::ZERO,
            relative_orientation: Quat::IDENTITY,
            valid: false,
            timestamp_s: 0.0,
            fresh: false,
        }
    }
}

/// What the physics side tells the space sensors each step.
pub struct SpaceInputs<'a> {
    /// Gravitational acceleration of other fields on a body (orbital), which no accelerometer feels.
    pub field_acceleration: &'a dyn Fn(BodyHandle) -> Vec3,
    /// Unit direction towards the sun in world axes.
    pub sun_direction: Option<Vec3>,
    /// Structural bending at a body: angular rate and acceleration in body axes.
    pub flex: &'a dyn Fn(BodyHandle) -> Option<(Vec3, Vec3)>,
}

fn vec3(v: &[Real]) -> Vec3 {
    Vec3::new(v[0], v[1], v[2])
}

fn quat(v: &[Real]) -> Quat {
    Quat::from_xyzw(v[0], v[1], v[2], v[3])
}

fn small_rotation(rotation_vector: Vec3) -> Quat {
    let angle = rotation_vector.length();
    if angle > 1e-14 {
        Quat::from_axis_angle(rotation_vector / angle, angle)
    } else {
        Quat::IDENTITY
    }
}

#[derive(Clone)]
struct ImuState {
    spec: ImuSpec,
    gyro: Channel,
    accel: Channel,
    prev_velocity: Option<(Vec3, Vec3)>,
}

#[derive(Clone)]
struct StarTrackerState {
    spec: StarTrackerSpec,
    rng: SensorRng,
    channel: Channel,
    held: Quat,
}

#[derive(Clone)]
struct LidarState {
    spec: LidarSpec,
    rng: SensorRng,
    channel: Channel,
    held: LidarReading,
}

fn delayed(spec_rate: Real, latency: Real) -> Timing {
    Timing {
        period: 1.0 / spec_rate,
        phase: 0.0,
        delay: latency,
    }
}

/// Spacecraft sensor suite on a rigid scene.
#[derive(Clone, Default)]
pub struct SpaceSensors {
    next_id: u64,
    time_s: Real,
    imus: BTreeMap<ImuId, ImuState>,
    star_trackers: BTreeMap<StarTrackerId, StarTrackerState>,
    lidars: BTreeMap<LidarId, LidarState>,
}

impl SpaceSensors {
    pub fn is_empty(&self) -> bool {
        self.imus.is_empty() && self.star_trackers.is_empty() && self.lidars.is_empty()
    }

    pub fn sim_time_s(&self) -> Real {
        self.time_s
    }

    pub fn insert_imu(&mut self, scene: &RigidScene, spec: ImuSpec) -> Result<ImuId> {
        if scene.body(spec.body).is_none() {
            return Err(Error::Build("IMU body is missing".into()));
        }
        if !spec.sample_rate_hz.is_finite() || spec.sample_rate_hz < 0.0 {
            return Err(Error::Build("invalid IMU specification".into()));
        }
        let invalid = |_| Error::Build("invalid IMU specification".into());
        let gyro = Channel::new(
            3,
            spec.gyro_noise(),
            spec.timing(),
            None,
            SensorRng::stream(spec.seed, 0),
        )
        .map_err(invalid)?;
        let accel = Channel::new(
            3,
            spec.accel_noise(),
            spec.timing(),
            None,
            SensorRng::stream(spec.seed, 1),
        )
        .map_err(invalid)?;
        self.next_id += 1;
        let id = ImuId(self.next_id);
        let prev_velocity = scene
            .body_velocity(spec.body)
            .ok()
            .map(|v| (v.linear, v.angular));
        self.imus.insert(
            id,
            ImuState {
                spec,
                gyro,
                accel,
                prev_velocity,
            },
        );
        Ok(id)
    }

    pub fn insert_star_tracker(
        &mut self,
        scene: &RigidScene,
        spec: StarTrackerSpec,
    ) -> Result<StarTrackerId> {
        if scene.body(spec.body).is_none() {
            return Err(Error::Build("star tracker body is missing".into()));
        }
        let finite_nonneg = |v: Real| v.is_finite() && v >= 0.0;
        let valid = spec.sample_rate_hz.is_finite()
            && spec.sample_rate_hz > 0.0
            && finite_nonneg(spec.latency_s)
            && finite_nonneg(spec.cross_axis_noise_rad)
            && finite_nonneg(spec.boresight_noise_rad)
            && finite_nonneg(spec.sun_exclusion_rad)
            && finite_nonneg(spec.max_slew_rate_rad_s);
        if !valid {
            return Err(Error::Build("invalid star tracker specification".into()));
        }
        let channel = Channel::new(
            7,
            Noise::default(),
            delayed(spec.sample_rate_hz, spec.latency_s),
            None,
            SensorRng::new(spec.seed),
        )?;
        self.next_id += 1;
        let id = StarTrackerId(self.next_id);
        let held = scene
            .body_pose(spec.body)
            .map(|p| p.rotation)
            .unwrap_or(Quat::IDENTITY);
        self.star_trackers.insert(
            id,
            StarTrackerState {
                spec,
                rng: SensorRng::new(spec.seed),
                channel,
                held,
            },
        );
        Ok(id)
    }

    pub fn insert_lidar(&mut self, scene: &RigidScene, spec: LidarSpec) -> Result<LidarId> {
        if scene.body(spec.body).is_none() || scene.body(spec.target_body).is_none() {
            return Err(Error::Build("LiDAR host or target body is missing".into()));
        }
        let finite_nonneg = |v: Real| v.is_finite() && v >= 0.0;
        let valid = spec.sample_rate_hz.is_finite()
            && spec.sample_rate_hz > 0.0
            && finite_nonneg(spec.latency_s)
            && finite_nonneg(spec.min_range_m)
            && spec.max_range_m.is_finite()
            && spec.max_range_m > spec.min_range_m
            && spec.fov_half_angle_rad.is_finite()
            && spec.fov_half_angle_rad > 0.0
            && finite_nonneg(spec.range_noise_m)
            && finite_nonneg(spec.range_noise_scale)
            && finite_nonneg(spec.bearing_noise_rad)
            && finite_nonneg(spec.range_rate_noise_mps)
            && finite_nonneg(spec.pose_att_noise_rad);
        if !valid {
            return Err(Error::Build("invalid LiDAR specification".into()));
        }
        let channel = Channel::new(
            12,
            Noise::default(),
            delayed(spec.sample_rate_hz, spec.latency_s),
            None,
            SensorRng::new(spec.seed),
        )?;
        self.next_id += 1;
        let id = LidarId(self.next_id);
        self.lidars.insert(
            id,
            LidarState {
                spec,
                rng: SensorRng::new(spec.seed),
                channel,
                held: LidarReading::default(),
            },
        );
        Ok(id)
    }

    pub fn imu_reading(&self, id: ImuId) -> Option<ImuReading> {
        self.imus.get(&id).map(|s| ImuReading {
            angular_velocity: vec3(s.gyro.output()),
            specific_force: vec3(s.accel.output()),
            true_gyro_bias: vec3(s.gyro.bias()),
            true_accel_bias: vec3(s.accel.bias()),
            timestamp_s: s.gyro.output_time(),
            fresh: s.gyro.fresh(),
        })
    }

    pub fn star_tracker_reading(&self, id: StarTrackerId) -> Option<StarTrackerReading> {
        self.star_trackers.get(&id).map(|s| {
            if !s.channel.available() {
                return StarTrackerReading {
                    orientation: s.held,
                    valid: true,
                    ..StarTrackerReading::default()
                };
            }
            let v = s.channel.output();
            StarTrackerReading {
                orientation: quat(&v[..4]),
                valid: v[4] > 0.5,
                sun_blinded: v[5] > 0.5,
                rate_blinded: v[6] > 0.5,
                timestamp_s: s.channel.output_time(),
                fresh: s.channel.fresh(),
            }
        })
    }

    pub fn lidar_reading(&self, id: LidarId) -> Option<LidarReading> {
        self.lidars.get(&id).map(|s| {
            if !s.channel.available() {
                return LidarReading::default();
            }
            let v = s.channel.output();
            LidarReading {
                range_m: v[0],
                azimuth_rad: v[1],
                elevation_rad: v[2],
                range_rate_mps: v[3],
                relative_position_sensor: vec3(&v[4..7]),
                relative_orientation: quat(&v[7..11]),
                valid: v[11] > 0.5,
                timestamp_s: s.channel.output_time(),
                fresh: s.channel.fresh(),
            }
        })
    }

    /// Advance every sensor by one physics step of `dt` seconds.
    pub fn sample(&mut self, scene: &RigidScene, inputs: &SpaceInputs<'_>, dt: Real) -> Result<()> {
        if self.is_empty() || !(dt > 0.0) {
            return Ok(());
        }
        self.time_s += dt;
        let now = self.time_s;

        for imu in self.imus.values_mut() {
            let (Ok(pose), Ok(vel), Ok(mass), Ok(gravity)) = (
                scene.body_pose(imu.spec.body),
                scene.body_velocity(imu.spec.body),
                scene.body_mass_properties(imu.spec.body),
                scene.body_gravity(imu.spec.body),
            ) else {
                continue;
            };
            let (acc, alpha) = imu
                .prev_velocity
                .map_or((Vec3::ZERO, Vec3::ZERO), |(v0, w0)| {
                    ((vel.linear - v0) / dt, (vel.angular - w0) / dt)
                });
            imu.prev_velocity = Some((vel.linear, vel.angular));
            let sensor = pose.compose(&imu.spec.mount_frame);
            let lever = sensor.position - pose.transform_point(mass.local_com);
            let felt = specific_force(
                acc,
                alpha,
                vel.angular,
                lever,
                gravity + (inputs.field_acceleration)(imu.spec.body),
            );
            let to_sensor = sensor.rotation.conjugate();
            let to_mount = imu.spec.mount_frame.rotation.conjugate();
            let (flex_rate, flex_acc) = (inputs.flex)(imu.spec.body)
                .map_or((Vec3::ZERO, Vec3::ZERO), |(w, a)| {
                    (to_mount * w, to_mount * a)
                });
            let omega = to_sensor * vel.angular + flex_rate;
            let force = to_sensor * felt + flex_acc;
            imu.gyro.advance(now, &omega.to_array());
            imu.accel.advance(now, &force.to_array());
        }

        for st in self.star_trackers.values_mut() {
            let (Ok(pose), Ok(vel)) = (
                scene.body_pose(st.spec.body),
                scene.body_velocity(st.spec.body),
            ) else {
                continue;
            };
            let mut truth = [0.0; 7];
            if st.channel.due(now) {
                let sensor = pose.compose(&st.spec.mount_frame);
                let boresight = (sensor.rotation * Vec3::X).normalize();
                let sun_blinded = st.spec.sun_exclusion_rad > 0.0
                    && inputs.sun_direction.is_some_and(|sun| {
                        boresight.dot(sun).clamp(-1.0, 1.0).acos() < st.spec.sun_exclusion_rad
                    });
                let rate_blinded = st.spec.max_slew_rate_rad_s > 0.0
                    && vel.angular.length() > st.spec.max_slew_rate_rad_s;
                let valid = !sun_blinded && !rate_blinded;
                if valid {
                    let error = Vec3::new(
                        st.rng.normal() * st.spec.boresight_noise_rad,
                        st.rng.normal() * st.spec.cross_axis_noise_rad,
                        st.rng.normal() * st.spec.cross_axis_noise_rad,
                    );
                    let measured = (sensor.rotation * small_rotation(error)).normalize();
                    st.held = (measured * st.spec.mount_frame.rotation.conjugate()).normalize();
                }
                truth[..4].copy_from_slice(&st.held.to_array());
                truth[4] = Real::from(u8::from(valid));
                truth[5] = Real::from(u8::from(sun_blinded));
                truth[6] = Real::from(u8::from(rate_blinded));
            }
            st.channel.advance(now, &truth);
        }

        for lidar in self.lidars.values_mut() {
            let s = lidar.spec;
            let (
                Ok(host),
                Ok(host_vel),
                Ok(host_mass),
                Ok(target),
                Ok(target_vel),
                Ok(target_mass),
            ) = (
                scene.body_pose(s.body),
                scene.body_velocity(s.body),
                scene.body_mass_properties(s.body),
                scene.body_pose(s.target_body),
                scene.body_velocity(s.target_body),
                scene.body_mass_properties(s.target_body),
            )
            else {
                continue;
            };
            let mut truth = [0.0; 12];
            if lidar.channel.due(now) {
                let sensor = host.compose(&s.mount_frame);
                let point = target.transform_point(s.target_point_local);
                let rel_world = point - sensor.position;
                let range = rel_world.length();
                let rel = sensor.rotation.conjugate() * rel_world;
                let off_boresight = if range > 1e-9 {
                    (rel.x / range).clamp(-1.0, 1.0).acos()
                } else {
                    0.0
                };
                let valid = range >= s.min_range_m
                    && range <= s.max_range_m
                    && off_boresight <= s.fov_half_angle_rad;
                if valid {
                    let rng = &mut lidar.rng;
                    let host_com = host.transform_point(host_mass.local_com);
                    let target_com = target.transform_point(target_mass.local_com);
                    let v_sensor =
                        host_vel.linear + host_vel.angular.cross(sensor.position - host_com);
                    let v_target = target_vel.linear + target_vel.angular.cross(point - target_com);
                    let range_rate = (v_target - v_sensor).dot(rel_world / range);
                    let azimuth = rel.y.atan2(rel.x);
                    let elevation = rel.z.atan2((rel.x * rel.x + rel.y * rel.y).sqrt());
                    let sigma = s.range_noise_m + s.range_noise_scale * range;
                    let range_m = (range + rng.normal() * sigma).max(0.01);
                    let azimuth_rad = azimuth + rng.normal() * s.bearing_noise_rad;
                    let elevation_rad = elevation + rng.normal() * s.bearing_noise_rad;
                    let range_rate_mps = range_rate + rng.normal() * s.range_rate_noise_mps;
                    let attitude_error = rng.normal_vec3() * s.pose_att_noise_rad;
                    let relative = (host.rotation.conjugate() * target.rotation).normalize();
                    let cos_el = elevation_rad.cos();
                    lidar.held = LidarReading {
                        range_m,
                        azimuth_rad,
                        elevation_rad,
                        range_rate_mps,
                        relative_position_sensor: Vec3::new(
                            range_m * cos_el * azimuth_rad.cos(),
                            range_m * cos_el * azimuth_rad.sin(),
                            range_m * elevation_rad.sin(),
                        ),
                        relative_orientation: (relative * small_rotation(attitude_error))
                            .normalize(),
                        valid: true,
                        ..LidarReading::default()
                    };
                } else {
                    lidar.held.valid = false;
                }
                let h = lidar.held;
                truth[0] = h.range_m;
                truth[1] = h.azimuth_rad;
                truth[2] = h.elevation_rad;
                truth[3] = h.range_rate_mps;
                truth[4..7].copy_from_slice(&h.relative_position_sensor.to_array());
                truth[7..11].copy_from_slice(&h.relative_orientation.to_array());
                truth[11] = Real::from(u8::from(h.valid));
            }
            lidar.channel.advance(now, &truth);
        }
        Ok(())
    }
}

/// Complementary attitude, gyro-bias and relative-pose filter fusing
/// noisy, delayed IMU, star tracker and LiDAR readings.
#[derive(Clone, Copy, Debug)]
pub struct NavigationFilter {
    /// Estimated host orientation in world.
    pub orientation: Quat,
    /// Bias-corrected host angular velocity, body axes.
    pub omega_body: Vec3,
    /// Estimated gyroscope bias, body axes (rad/s).
    pub gyro_bias_est: Vec3,
    /// Estimated target-port position, host body axes (m).
    pub rel_target_pos_body: Vec3,
    /// Estimated target-port velocity, host body axes (m/s).
    pub rel_target_vel_body: Vec3,
    /// Estimated relative target orientation.
    pub rel_target_rot: Quat,
    /// Attitude correction gain on star tracker updates (1/s).
    pub kp_att: Real,
    /// Gyro-bias integral gain on star tracker updates (1/s^2).
    pub ki_bias: Real,
    /// Position innovation gain on LiDAR updates.
    pub alpha_pos: Real,
    /// Velocity innovation gain on LiDAR updates.
    pub beta_vel: Real,
    /// Relative attitude blending gain on LiDAR updates.
    pub alpha_rel_att: Real,
    /// Initialized from a valid LiDAR measurement.
    pub lidar_locked: bool,
    lidar_samples: u32,
    elapsed_s: Real,
    last_st_t: Real,
    last_lidar_t: Real,
}

impl NavigationFilter {
    pub fn new(initial_orientation: Quat) -> Self {
        Self {
            orientation: initial_orientation.normalize(),
            omega_body: Vec3::ZERO,
            gyro_bias_est: Vec3::ZERO,
            rel_target_pos_body: Vec3::ZERO,
            rel_target_vel_body: Vec3::ZERO,
            rel_target_rot: Quat::IDENTITY,
            kp_att: 2.8,
            ki_bias: 1.4,
            alpha_pos: 0.55,
            beta_vel: 0.22,
            alpha_rel_att: 0.50,
            lidar_locked: false,
            lidar_samples: 0,
            elapsed_s: 0.0,
            last_st_t: -1.0,
            last_lidar_t: -1.0,
        }
    }

    /// Propagate attitude with the gyro and fuse fresh valid star tracker and LiDAR samples.
    pub fn update(
        &mut self,
        dt: Real,
        imu: &ImuReading,
        star_tracker: Option<&StarTrackerReading>,
        lidar: Option<&LidarReading>,
        lidar_mount: Transform,
    ) {
        if !(dt > 0.0) {
            return;
        }
        self.elapsed_s += dt;
        let omega = imu.angular_velocity - self.gyro_bias_est;
        self.omega_body = omega;
        self.orientation = (self.orientation * small_rotation(omega * dt)).normalize();

        if let Some(st) = star_tracker
            && st.fresh
            && st.valid
        {
            let dt_st = if self.last_st_t >= 0.0 {
                (st.timestamp_s - self.last_st_t).clamp(0.02, 0.5)
            } else {
                0.1
            };
            self.last_st_t = st.timestamp_s;
            let latency = (self.elapsed_s - st.timestamp_s).clamp(0.0, 0.25);
            let st_now = (st.orientation * small_rotation(self.omega_body * latency)).normalize();
            let mut q_err = (self.orientation.conjugate() * st_now).normalize();
            if q_err.w < 0.0 {
                q_err = -q_err;
            }
            let v = Vec3::new(q_err.x, q_err.y, q_err.z);
            let s = v.length();
            let err_body = if s > 1e-12 {
                v * (2.0 * s.atan2(q_err.w) / s)
            } else {
                v * 2.0
            };
            let correction = err_body * (self.kp_att * dt_st).clamp(0.0, 0.85);
            self.orientation = (self.orientation * small_rotation(correction)).normalize();
            self.gyro_bias_est -= err_body * (self.ki_bias * dt_st);
            self.omega_body = imu.angular_velocity - self.gyro_bias_est;
        }

        if self.lidar_locked {
            self.rel_target_pos_body +=
                (self.rel_target_vel_body - self.omega_body.cross(self.rel_target_pos_body)) * dt;
        }

        if let Some(ld) = lidar
            && ld.fresh
        {
            if !ld.valid {
                self.lidar_locked = false;
                self.lidar_samples = 0;
            } else {
                let measured = lidar_mount.transform_point(ld.relative_position_sensor);
                if !self.lidar_locked {
                    self.rel_target_pos_body = measured;
                    self.rel_target_vel_body = Vec3::ZERO;
                    self.rel_target_rot = ld.relative_orientation;
                    self.lidar_locked = true;
                    self.lidar_samples = 1;
                    self.last_lidar_t = ld.timestamp_s;
                } else {
                    let dt_ld = (ld.timestamp_s - self.last_lidar_t).max(0.02);
                    self.last_lidar_t = ld.timestamp_s;
                    if self.lidar_samples == 1 {
                        let rate = (measured - self.rel_target_pos_body) / dt_ld;
                        self.rel_target_vel_body = rate + self.omega_body.cross(measured);
                        self.rel_target_pos_body = measured;
                    } else {
                        let residual = measured - self.rel_target_pos_body;
                        self.rel_target_pos_body += residual * self.alpha_pos;
                        self.rel_target_vel_body += residual * (self.beta_vel / dt_ld);
                    }
                    self.lidar_samples = self.lidar_samples.saturating_add(1);
                    let mut target = ld.relative_orientation;
                    if self.rel_target_rot.dot(target) < 0.0 {
                        target = -target;
                    }
                    self.rel_target_rot = self
                        .rel_target_rot
                        .slerp(target, self.alpha_rel_att)
                        .normalize();
                }
            }
        }
    }
}
