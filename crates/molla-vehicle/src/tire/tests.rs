use super::*;
use crate::terrain::FlatTerrain;

#[path = "mfeval_reference.rs"]
mod reference;

fn compare_with_mfeval(model: &MagicFormula, rows: &[[f64; 10]]) {
    let mut worst = 0.0_f64;
    for row in rows {
        let [fz, kappa, alpha, gamma, vx, p, fx, fy, mz, my] = *row;
        let f = model.forces(&TireSlip {
            kappa,
            alpha,
            gamma,
            fz,
            vx,
            friction: 1.0,
            pressure: Some(p),
        });
        for (got, want, scale) in [
            (f.fx, fx, fz),
            (f.fy, fy, fz),
            (f.mz, mz, fz * 0.05),
            (f.my, my, fz * 0.01),
        ] {
            let error = (got - want).abs() / scale;
            worst = worst.max(error);
            assert!(
                error < 1.0e-9,
                "row {row:?}: got {got}, MFeval {want} (relative error {error:e})"
            );
        }
    }
    assert!(worst.is_finite());
}

#[test]
fn magic_formula_matches_mfeval_on_the_pacejka_book_tyre() {
    compare_with_mfeval(
        &MagicFormula::new(MfCoefficients::car_205_60r15()),
        reference::CAR,
    );
}

#[test]
fn magic_formula_matches_mfeval_on_the_tno_mf61_tyre() {
    compare_with_mfeval(
        &MagicFormula::new(MfCoefficients::suv_255_55r20()),
        reference::SUV,
    );
}

#[test]
fn pacejka_book_tyre_has_its_published_stiffness_and_peaks() {
    let tyre = MagicFormula::new(MfCoefficients::car_205_60r15());
    let at = |kappa, alpha| {
        tyre.forces(&TireSlip {
            kappa,
            alpha,
            ..TireSlip::rolling(4000.0, 16.7)
        })
    };
    let h = 1.0e-6;
    let kx = (at(h, 0.0).fx - at(-h, 0.0).fx) / (2.0 * h);
    let ky = (at(0.0, h).fy - at(0.0, -h).fy) / (2.0 * h);
    assert!((kx - 16.0 * 4000.0).abs() < 1.0, "Kx {kx}");
    let book_ky = -15.0 * 4000.0 * (2.0 * 0.5_f64.atan()).sin();
    assert!((ky - book_ky).abs() < 1.0, "Ky {ky} vs {book_ky}");
    let peak_x = (1..200)
        .map(|i| at(i as f64 * 0.005, 0.0).fx)
        .fold(0.0, f64::max);
    let peak_y = (1..200)
        .map(|i| -at(0.0, i as f64 * 0.002).fy)
        .fold(0.0, f64::max);
    assert!((peak_x - 4000.0).abs() < 2.0, "Fx peak {peak_x}");
    assert!((peak_y - 4000.0).abs() < 2.0, "Fy peak {peak_y}");
    let c = tyre.compliance(&TireSlip::rolling(4000.0, 16.7));
    assert!((c.slip_stiffness[0] - kx).abs() < 1.0);
    assert!((c.relaxation_length[0] - kx / 4.0e5).abs() < 1.0e-6);
}

/// Bristles traversing a parabolic-pressure patch, integrated numerically.
fn numeric_brush(t: &BrushTire, s: &TireSlip) -> TireForces {
    let fz = s.fz;
    let a = t.half_length_at(fz);
    let mu = t.mu_at(fz, s.friction);
    let rolling = 1.0 + s.kappa;
    let (sx, sy) = (s.kappa / rolling, -s.alpha.tan() / rolling);
    let along = sx.hypot(sy);
    let n = 40_000;
    let dx = 2.0 * a / n as f64;
    let (mut fx, mut fy, mut mz) = (0.0, 0.0, 0.0);
    let mut sliding = false;
    for i in 0..n {
        let x = a - (i as f64 + 0.5) * dx;
        let q = 0.75 * fz / a * (1.0 - x * x / (a * a));
        let stuck = [t.cpx * sx * (a - x), t.cpy * sy * (a - x)];
        let size = stuck[0].hypot(stuck[1]);
        sliding |= size > mu * q;
        let f = if sliding && size > 0.0 {
            [sx * mu * q / along, sy * mu * q / along]
        } else {
            stuck
        };
        fx += f[0] * dx;
        fy += f[1] * dx;
        mz += x * f[1] * dx;
    }
    TireForces {
        fx,
        fy,
        mz,
        my: 0.0,
    }
}

#[test]
fn brush_closed_form_matches_numeric_bristle_integration() {
    let tyre = BrushTire {
        mu_load: -0.1,
        ..BrushTire::from_slip_stiffness(0.3, 4000.0, 0.07, 14.0, 9.0, 0.95)
    };
    for fz in [1500.0, 4000.0, 7000.0] {
        for (kappa, alpha) in [
            (0.002, 0.0),
            (0.03, 0.0),
            (-0.08, 0.0),
            (0.0, 0.004),
            (0.0, -0.05),
            (0.0, 0.15),
            (0.02, 0.03),
            (-0.05, 0.08),
            (0.3, -0.2),
        ] {
            let slip = TireSlip {
                kappa,
                alpha,
                ..TireSlip::rolling(fz, 15.0)
            };
            let exact = tyre.forces(&slip);
            let numeric = numeric_brush(&tyre, &slip);
            let scale = fz * tyre.mu_at(fz, 1.0);
            let a = tyre.half_length_at(fz);
            for (got, want, unit) in [
                (exact.fx, numeric.fx, scale),
                (exact.fy, numeric.fy, scale),
                (exact.mz, numeric.mz, scale * a),
            ] {
                assert!(
                    (got - want).abs() < 2.0e-4 * unit,
                    "fz {fz} kappa {kappa} alpha {alpha}: closed {got} numeric {want}"
                );
            }
        }
    }
}

#[test]
fn brush_has_textbook_small_slip_and_sliding_limits() {
    let tyre = BrushTire::from_slip_stiffness(0.3, 4000.0, 0.07, 14.0, 9.0, 0.9);
    let small = tyre.forces(&TireSlip {
        kappa: 1.0e-7,
        alpha: 1.0e-7,
        ..TireSlip::rolling(4000.0, 10.0)
    });
    assert!((small.fx / 1.0e-7 - 14.0 * 4000.0).abs() < 0.1);
    assert!((-small.fy / 1.0e-7 - 9.0 * 4000.0).abs() < 0.1);
    assert!((small.mz + 0.07 / 3.0 * small.fy).abs() < 1.0e-6 * small.fy.abs().max(1.0));
    let sliding = tyre.forces(&TireSlip {
        kappa: 0.9,
        alpha: 0.6,
        ..TireSlip::rolling(4000.0, 10.0)
    });
    assert!((sliding.fx.hypot(sliding.fy) - 0.9 * 4000.0).abs() < 1.0e-6);
    assert!((sliding.fy / sliding.fx + 0.6f64.tan() / 0.9).abs() < 1.0e-12);
    assert_eq!(sliding.mz, 0.0);
    let locked = tyre.forces(&TireSlip {
        kappa: -1.0,
        alpha: 0.1,
        ..TireSlip::rolling(4000.0, 10.0)
    });
    assert!((locked.fx.hypot(locked.fy) - 0.9 * 4000.0).abs() < 1.0e-6);
    assert!((locked.fy / locked.fx - 0.1f64.tan()).abs() < 1.0e-12);
}

#[test]
fn relaxed_slip_reaches_the_steady_value_over_one_relaxation_length() {
    let mut state = TireTransient::default();
    let (sigma, vx, kappa): (f64, f64, f64) = (0.4, 10.0, 0.05);
    let dt = 1.0e-5;
    let travelled = (sigma / vx / dt).round() as usize;
    for _ in 0..travelled {
        state.advance([-kappa * vx, 0.0], vx, [sigma, sigma], dt);
    }
    let expected = kappa * (1.0 - (-1.0_f64).exp());
    assert!(
        (state.kappa - expected).abs() < 1.0e-4,
        "{} vs {expected}",
        state.kappa
    );
    let mut parked = TireTransient::default();
    for _ in 0..1000 {
        parked.advance([0.01, -0.02], 0.0, [sigma, 0.5], 1.0e-3);
    }
    assert!((parked.kappa + 0.01 / sigma).abs() < 1.0e-12);
    assert!((parked.tan_alpha + 0.02 / 0.5).abs() < 1.0e-12);
}

#[test]
fn a_wheel_past_the_slip_limit_slides_along_its_slip_velocity() {
    let tyre = BrushTire::from_slip_stiffness(0.3, 3000.0, 0.03, 10.0, 8.0, 1.0);
    let ground = FlatTerrain::new(0.0, 1.0);
    let hub = Vec3::new(0.0, 0.3 - 3000.0 / 2.0e5, 0.0);
    let rolling = 0.3 - 3000.0 / 2.0e5 / 3.0;
    let vx = 2.0;
    for (kappa, tan_alpha, held) in [(6.0, 0.3, [2.0, 0.1]), (0.5, 6.0, [0.25, 3.0])] {
        let mut state = TireTransient::default();
        let mut out = TireOutput::default();
        for _ in 0..4000 {
            let wheel = contact(
                hub,
                Vec3::new(vx, 0.0, tan_alpha * vx),
                (1.0 + kappa) * vx / rolling,
            );
            out = wheel_ground_wrench(&wheel, &ground, &tyre, Some((&mut state, 1.0e-3)));
        }
        let force = out.force.z.abs().atan2(out.force.x).to_degrees();
        let slide = tan_alpha.atan2(kappa).to_degrees();
        assert!(
            (force - slide).abs() < 0.5,
            "slip ({kappa}, {tan_alpha}): force at {force} deg, slip velocity at {slide} deg"
        );
        let state = [state.kappa, state.tan_alpha.abs()];
        assert!(
            (state[0] - held[0]).abs() < 1.0e-9 && (state[1] - held[1]).abs() < 1.0e-9,
            "slip ({kappa}, {tan_alpha}) held at {state:?}"
        );
    }
}

fn contact(hub: Vec3, velocity: Vec3, spin: f64) -> WheelContact {
    WheelContact {
        hub,
        hub_velocity: velocity,
        heading: Vec3::X,
        axle: -Vec3::Z,
        spin,
        radius: 0.3,
        normal_stiffness: 2.0e5,
        normal_damping: 0.0,
        contact_mass: 0.0,
    }
}

#[test]
fn wheel_wrench_uses_local_friction_and_ground_relative_velocity() {
    struct MovingPatch;
    impl Terrain for MovingPatch {
        fn height(&self, _: f64, _: f64) -> f64 {
            0.0
        }
        fn normal(&self, _: f64, _: f64) -> [f64; 3] {
            [0.0, 1.0, 0.0]
        }
        fn friction(&self) -> f64 {
            1.0
        }
        fn friction_at(&self, _: f64, _: f64) -> f64 {
            0.2
        }
        fn surface_velocity(&self, _: f64, _: f64) -> [f64; 3] {
            [2.0, 0.0, 0.0]
        }
    }
    let tyre = BrushTire::from_slip_stiffness(0.3, 4000.0, 0.07, 14.0, 9.0, 1.0);
    let wheel = contact(Vec3::new(0.0, 0.28, 0.0), Vec3::new(2.0, 0.0, 0.0), 0.0);
    let still = wheel_ground_wrench(&wheel, &MovingPatch, &tyre, None);
    assert_eq!(still.slip_ratio, 0.0);
    assert!(still.force.x.abs() < 1.0e-9);
    let spinning = wheel_ground_wrench(
        &WheelContact {
            spin: 200.0,
            ..wheel
        },
        &MovingPatch,
        &tyre,
        None,
    );
    assert!((spinning.force.x - 0.2 * spinning.fz).abs() < 1.0e-6);
}

#[test]
fn wheel_penetration_is_normal_distance_on_a_slope() {
    struct Slope;
    impl Terrain for Slope {
        fn height(&self, x: f64, _: f64) -> f64 {
            -0.75 * x
        }
        fn normal(&self, _: f64, _: f64) -> [f64; 3] {
            [0.6, 0.8, 0.0]
        }
        fn friction(&self) -> f64 {
            0.0
        }
    }
    let tyre = BrushTire::from_slip_stiffness(0.5, 4000.0, 0.07, 14.0, 9.0, 1.0);
    let wheel = WheelContact {
        heading: Vec3::Z,
        axle: Vec3::new(0.8, -0.6, 0.0),
        radius: 0.5,
        normal_stiffness: 1.0e5,
        ..contact(Vec3::new(0.0, 0.49 / 0.8, 0.0), Vec3::ZERO, 0.0)
    };
    let output = wheel_ground_wrench(&wheel, &Slope, &tyre, None);
    assert!((output.fz - 1000.0).abs() < 1.0e-8);
    assert!((output.force - Vec3::new(600.0, 800.0, 0.0)).length() < 1.0e-8);
    assert!(output.camber.abs() < 1.0e-12);
}

#[test]
fn camber_thrust_points_where_the_wheel_top_leans() {
    let tyre = MagicFormula::new(MfCoefficients::car_205_60r15());
    let ground = FlatTerrain::new(0.0, 1.0);
    let lean = 0.08_f64;
    let left = Vec3::new(0.0, lean.sin(), -lean.cos());
    let wheel = WheelContact {
        axle: left,
        ..contact(
            Vec3::new(0.0, 0.29, 0.0),
            Vec3::new(15.0, 0.0, 0.0),
            15.0 / 0.2967,
        )
    };
    let output = wheel_ground_wrench(&wheel, &ground, &tyre, None);
    assert!((output.camber - lean).abs() < 1.0e-12);
    let lateral = output.force.dot(Vec3::Y.cross(Vec3::X));
    assert!(
        lateral < -100.0,
        "top leans right, thrust {lateral} must point right"
    );
}

#[test]
fn driving_backwards_mirrors_driving_forwards() {
    let tyre = MagicFormula::new(MfCoefficients::car_205_60r15());
    let ground = FlatTerrain::new(0.0, 1.0);
    let hub = Vec3::new(0.0, 0.29, 0.0);
    let ahead = wheel_ground_wrench(
        &contact(hub, Vec3::new(5.0, 0.0, 0.4), 18.0),
        &ground,
        &tyre,
        None,
    );
    let back = wheel_ground_wrench(
        &contact(hub, Vec3::new(-5.0, 0.0, 0.4), -18.0),
        &ground,
        &tyre,
        None,
    );
    assert!(ahead.force.x > 100.0 && back.force.x < -100.0);
    assert!((ahead.force.x + back.force.x).abs() < 1.0e-9);
    assert!(ahead.force.z < -100.0 && (ahead.force.z - back.force.z).abs() < 1.0e-9);
    assert!(ahead.aligning_moment.abs() > 1.0);
    assert!((ahead.aligning_moment + back.aligning_moment).abs() < 1.0e-9);
    assert!(ahead.rolling_moment < 0.0 && back.rolling_moment > 0.0);
}

#[test]
fn free_rolling_is_slip_free_at_the_effective_rolling_radius() {
    let tyre = BrushTire::from_slip_stiffness(0.3, 4000.0, 0.07, 14.0, 9.0, 1.0);
    let ground = FlatTerrain::new(0.0, 1.0);
    let deflection = 0.015;
    let speed = 12.0;
    let spin = speed / (0.3 - deflection / 3.0);
    let hub = Vec3::new(0.0, 0.3 - deflection, 0.0);
    let output = wheel_ground_wrench(
        &contact(hub, Vec3::new(speed, 0.0, 0.0), spin),
        &ground,
        &tyre,
        None,
    );
    assert!(
        output.slip_ratio.abs() < 1.0e-12,
        "slip {}",
        output.slip_ratio
    );
}

#[test]
fn rolling_moment_opposes_spin_and_fades_at_standstill() {
    let tyre = MagicFormula::new(MfCoefficients::car_205_60r15());
    let at = |vx: f64| tyre.forces(&TireSlip::rolling(4000.0, vx)).my;
    let qsy = |v: f64| 0.01 + 0.0004 * v / 16.7 + 4.0e-5 * (v / 16.7).powi(4);
    assert!((at(10.0) + 0.3135 * 4000.0 * qsy(10.0)).abs() < 1.0e-9);
    assert!(at(0.5) > at(10.0) && at(0.5) < 0.0);
    assert_eq!(at(0.0), 0.0);
}

#[test]
fn parked_wheel_on_a_slope_holds_without_creeping() {
    let tyre = MagicFormula::new(MfCoefficients::car_205_60r15());
    let ground = FlatTerrain::new(0.0, 1.0);
    for (mass, slope_force, dt, steps) in
        [(300.0, 900.0, 1.0e-3, 4000), (12.0, 400.0, 1.0 / 60.0, 600)]
    {
        let mut x = 0.0;
        let mut v = 0.0;
        let mut state = TireTransient::default();
        let mut half = 0.0;
        for step in 0..steps {
            let wheel = WheelContact {
                contact_mass: mass,
                ..contact(
                    Vec3::new(x, 0.3 - 3000.0 / 2.0e5, 0.0),
                    Vec3::new(v, 0.0, 0.0),
                    0.0,
                )
            };
            let out = wheel_ground_wrench(&wheel, &ground, &tyre, Some((&mut state, dt)));
            v += (out.force.x + slope_force) / mass * dt;
            x += v * dt;
            if step == steps / 2 {
                half = x;
            }
        }
        assert!(v.abs() < 1.0e-6, "dt {dt}: still moving at {v} m/s");
        assert!((x - half).abs() < 1.0e-6, "dt {dt}: crept {} m", x - half);
        assert!(x.abs() < 0.05, "dt {dt}: deflected {x} m");
    }
}

#[test]
fn held_slip_force_is_continuous_across_zero_speed() {
    let ground = FlatTerrain::new(0.0, 1.0);
    let (fz, dt, creep) = (3000.0, 1.0e-3, 1.0e-12);
    let brush = BrushTire::from_slip_stiffness(0.3, fz, 0.07, 10.0, 8.0, 1.0);
    let mf = MagicFormula::new(MfCoefficients::car_205_60r15());
    for tyre in [&brush as &dyn TireModel, &mf] {
        let read = |v: f64| {
            let mut state = TireTransient {
                kappa: -0.0188,
                tan_alpha: 0.01,
            };
            let wheel = contact(Vec3::new(0.0, 0.3 - fz / 2.0e5, 0.0), Vec3::X * v, 0.0);
            wheel_ground_wrench(&wheel, &ground, tyre, Some((&mut state, dt)))
        };
        let [ahead, back] = [read(creep), read(-creep)];
        let c = tyre.compliance(&TireSlip::rolling(fz, 0.0));
        let state = c.slip_stiffness[0] * 2.0 * dt * creep / c.relaxation_length[0];
        let bound = state + 8.0 * f64::EPSILON * ahead.force.length();
        let gap = (ahead.force - back.force).length();
        assert!(ahead.force.x.abs() > 100.0, "held force {}", ahead.force.x);
        assert!(
            gap <= bound,
            "force steps by {gap} N across v = 0, bound {bound}"
        );
        let turn = (ahead.aligning_moment - back.aligning_moment).abs();
        let lever = state * 0.3 + 8.0 * f64::EPSILON * ahead.aligning_moment.abs();
        assert!(
            turn <= lever,
            "aligning moment steps by {turn} N m, bound {lever}"
        );
    }
}

#[test]
fn a_shaken_locked_wheel_does_not_ratchet_downhill() {
    let tyre = MagicFormula::new(MfCoefficients::car_205_60r15());
    let ground = FlatTerrain::new(0.0, 1.0);
    let (mass, slope_force, dt) = (300.0, 900.0, 1.0e-3);
    let (mut x, mut v) = (0.0, 0.0);
    let mut state = TireTransient::default();
    let mut samples = Vec::new();
    for step in 0..10_000 {
        let t = step as f64 * dt;
        let wheel = WheelContact {
            contact_mass: mass,
            ..contact(
                Vec3::new(x, 0.3 - 3000.0 / 2.0e5, 0.0),
                Vec3::new(v, 0.0, 0.0),
                0.0,
            )
        };
        let out = wheel_ground_wrench(&wheel, &ground, &tyre, Some((&mut state, dt)));
        let shake = 600.0 * (2.0 * PI * 5.0 * t).sin();
        v += (out.force.x + slope_force + shake) / mass * dt;
        x += v * dt;
        if step % 1000 == 999 {
            samples.push(x);
        }
    }
    let drift = samples[9] - samples[4];
    assert!(drift.abs() < 1.0e-5, "ratcheted {drift} m in 5 s");
}

#[test]
fn skidding_wheel_spins_up_to_steady_rolling() {
    let terrain = FlatTerrain::new(0.0, 0.9);
    let tyre = BrushTire::from_slip_stiffness(0.3, 800.0, 0.05, 10.0, 8.0, 1.0);
    let (radius, mass) = (0.3, 80.0);
    let inertia = 0.5 * mass * radius * radius;
    let mut pos = Vec3::new(0.0, radius - mass * 9.81 / 2.0e5, 0.0);
    let mut vel = Vec3::new(3.0, 0.0, 0.0);
    let mut spin = 0.0;
    let mut state = TireTransient::default();
    let dt = 1.0e-3;
    let mut last = TireOutput::default();
    for _ in 0..4000 {
        let wheel = WheelContact {
            contact_mass: mass / 3.0,
            ..contact(pos, vel, spin)
        };
        last = wheel_ground_wrench(&wheel, &terrain, &tyre, Some((&mut state, dt)));
        vel += (last.force / mass - Vec3::Y * 9.81) * dt;
        let torque = last.torque_about(pos);
        spin += torque.dot(-Vec3::Z) / inertia * dt;
        pos += vel * dt;
    }
    assert!(last.in_contact);
    assert!(
        last.slip_ratio.abs() < 0.01,
        "slip ratio {}",
        last.slip_ratio
    );
    assert!(spin > 0.0 && (spin * (radius - (radius - pos.y) / 3.0) - vel.x).abs() < 0.05);
}
