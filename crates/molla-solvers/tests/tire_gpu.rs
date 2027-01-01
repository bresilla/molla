//! GPU tyre kernel against the CPU brush and Magic Formula models.
//! Needs an adapter: `make test-vehicles-gpu RUN_WITH=`.

#![cfg(feature = "gpu")]

use molla_compute::Engine;
use molla_math::Real;
use molla_solvers::tire_gpu::{GpuSlip, TireForceKernel, TireTable};
use molla_vehicle::{BrushTire, MagicFormula, MfCoefficients, TireModel, TireParams, TireSlip};

struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> Real {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as Real / (1u64 << 53) as Real
    }

    fn range(&mut self, lo: Real, hi: Real) -> Real {
        lo + (hi - lo) * self.unit()
    }
}

fn models() -> Vec<Box<dyn TireModel>> {
    let mut brush = BrushTire::from_slip_stiffness(0.31, 4000.0, 0.09, 12.0, 9.0, 1.0);
    brush.mu_load = -0.1;
    brush.rolling_resistance = 0.012;
    let lug = BrushTire::from_slip_stiffness(0.75, 20000.0, 0.12, 10.0, 8.0, 0.8);
    vec![
        Box::new(MagicFormula::new(MfCoefficients::car_205_60r15())),
        Box::new(MagicFormula::new(MfCoefficients::suv_255_55r20())),
        Box::new(brush),
        Box::new(MagicFormula::new(
            MfCoefficients::car_205_60r15().scaled(0.75, 20000.0),
        )),
        Box::new(lug),
    ]
}

fn reference_load(model: &dyn TireModel) -> Real {
    match model.params() {
        Some(TireParams::Brush(b)) => b.fz0,
        Some(TireParams::MagicFormula(c)) => c.fnomin,
        None => unreachable!("built-in models only"),
    }
}

/// Random operating points over driving ranges, plus standstill, unloaded and reversed-spin cases.
fn operating_points(fz0: Real, rng: &mut Lcg) -> Vec<TireSlip> {
    let mut points: Vec<TireSlip> = (0..2000)
        .map(|i| TireSlip {
            kappa: rng.range(-1.2, 1.2),
            alpha: rng.range(-0.45, 0.45),
            gamma: rng.range(-0.1, 0.1),
            fz: rng.range(0.0, 2.2 * fz0),
            vx: if i % 7 == 0 {
                rng.range(-0.3, 0.3)
            } else {
                rng.range(-30.0, 30.0)
            },
            friction: rng.range(0.2, 1.2),
            pressure: (i % 2 == 0).then(|| rng.range(1.8e5, 2.6e5)),
        })
        .collect();
    let base = TireSlip::rolling(fz0, 15.0);
    for (kappa, alpha, fz, vx) in [
        (0.0, 0.0, fz0, 15.0),
        (0.1, 0.05, 0.0, 15.0),
        (0.1, 0.05, fz0, 0.0),
        (-1.0, 0.1, fz0, 10.0),
        (-1.5, 0.0, fz0, 10.0),
        (0.0, 0.0, fz0, -15.0),
        (0.05, -0.2, 3.0 * fz0, 20.0),
    ] {
        points.push(TireSlip {
            kappa,
            alpha,
            fz,
            vx,
            ..base
        });
    }
    points
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_tyre_forces_match_the_cpu_models() {
    let engine = Engine::new_gpu().expect("GPU adapter");
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let models = models();
    let params: Vec<TireParams> = models.iter().map(|m| m.params().unwrap()).collect();
    let table = TireTable::new(device, queue, &params).unwrap();
    let kernel = TireForceKernel::new(device);
    let mut rng = Lcg(0x5eed_7172);
    let mut wheels = Vec::new();
    for (i, model) in models.iter().enumerate() {
        for slip in operating_points(reference_load(model.as_ref()), &mut rng) {
            wheels.push((i, slip));
        }
    }
    let gpu_slips: Vec<GpuSlip> = wheels
        .iter()
        .map(|(i, s)| GpuSlip::new(*i as u32, s))
        .collect();
    let evals = kernel
        .evaluate_blocking(device, queue, &table, &gpu_slips)
        .unwrap();
    assert_eq!(evals.len(), wheels.len());

    let mut worst = [0.0 as Real; 4];
    for ((i, slip), eval) in wheels.iter().zip(&evals) {
        let model = models[*i].as_ref();
        let rounded = TireSlip {
            kappa: f64::from(slip.kappa as f32),
            alpha: f64::from(slip.alpha as f32),
            gamma: f64::from(slip.gamma as f32),
            fz: f64::from(slip.fz as f32),
            vx: f64::from(slip.vx as f32),
            friction: f64::from(slip.friction as f32),
            pressure: slip.pressure.map(|p| f64::from(p as f32)),
        };
        let cpu = model.forces(&rounded);
        let cpu_c = model.compliance(&rounded);
        let gpu = eval.forces();
        let gpu_c = eval.compliance();
        let fz0 = reference_load(model);
        let force_scale = slip.fz.max(0.05 * fz0);
        let moment_scale = 0.75 * force_scale;
        let errors = [
            (cpu.fx - gpu.fx).abs().max((cpu.fy - gpu.fy).abs()) / force_scale,
            (cpu.mz - gpu.mz).abs().max((cpu.my - gpu.my).abs()) / moment_scale,
            (0..2)
                .map(|k| {
                    let s = cpu_c.slip_stiffness[k];
                    let l = cpu_c.relaxation_length[k];
                    ((s - gpu_c.slip_stiffness[k]).abs() / s.abs().max(10.0 * force_scale))
                        .max((l - gpu_c.relaxation_length[k]).abs() / l.abs().max(1.0e-3))
                })
                .fold(0.0, Real::max),
            (cpu_c.grip - gpu_c.grip).abs() / force_scale,
        ];
        for ((w, e), tolerance) in worst.iter_mut().zip(errors).zip([1e-4, 1e-4, 5e-4, 1e-4]) {
            assert!(
                e < tolerance,
                "model {i} at {slip:?}: cpu {cpu:?} {cpu_c:?} gpu {gpu:?} {gpu_c:?}"
            );
            *w = w.max(e);
        }
    }
    println!("worst relative error: forces, moments, compliance, grip = {worst:?}");
}

#[test]
#[ignore = "needs a GPU adapter"]
fn gpu_tyre_kernel_rejects_wheels_outside_the_table() {
    let engine = Engine::new_gpu().expect("GPU adapter");
    let (device, queue) = (engine.device().unwrap(), engine.queue().unwrap());
    let params = [models()[1].params().unwrap()];
    let table = TireTable::new(device, queue, &params).unwrap();
    let kernel = TireForceKernel::new(device);
    let slip = GpuSlip::new(1, &TireSlip::rolling(4000.0, 10.0));
    assert!(
        kernel
            .evaluate_blocking(device, queue, &table, &[slip])
            .is_err()
    );
    assert!(TireTable::new(device, queue, &[]).is_err());
}
