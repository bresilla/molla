//! Flow through a slot against the node span that stays free in it.
use molla_granular::{
    Collider, ColliderShape, GranularConfig, GranularMaterial, GranularWorld, MaterialId,
};

const HALF_WIDTH: f32 = 0.16;
const PLATE: f32 = 0.6;
const FILL: f32 = 0.8;
const SAMPLE: f32 = 0.025;
const WINDOW: (f32, f32) = (0.2, 0.7);

/// One slot: width, cell, shift of the walls and so of the nodes in cells, friction and
/// thickness of the plate.
#[derive(Clone, Copy)]
struct Slot(f32, f32, f32, f32, f32);

/// Free nodes across the slot and the span between the outermost two, m.
fn free_span(s: Slot) -> (usize, f32) {
    let Slot(d, cell, shift, ..) = s;
    let xs: Vec<f32> = (0..1000)
        .map(|k| -HALF_WIDTH + (shift + k as f32) * cell)
        .filter(|x| x.abs() < 0.5 * d)
        .collect();
    (xs.len(), xs.last().unwrap() - xs[0])
}

/// Mass flow over `rho sqrt(g)` per m depth, and its spread over four parts of the window.
fn flow(engine: &molla_compute::Engine, s: Slot) -> (f32, f32) {
    let Slot(d, cell, shift, friction, thick) = s;
    let depth = 4.0 * cell;
    let off = shift * cell;
    let floor = PLATE + thick;
    let top = floor + FILL + 0.02;
    let mut cfg = GranularConfig::new([off - HALF_WIDTH, 0.0, 0.0], [off + HALF_WIDTH, top, depth]);
    cfg.cell_size = cell;
    cfg.wall_friction = 0.0;
    cfg.floor_friction = 0.5;
    cfg.max_particles = 1 << 21;
    let material = GranularMaterial::dry_sand();
    let mut world = GranularWorld::new(engine, cfg, material).unwrap();
    world
        .spawn_box(
            [off - HALF_WIDTH, floor, 0.0],
            [off + HALF_WIDTH, floor + FILL, depth],
            MaterialId(0),
            0,
            [0.0; 3],
        )
        .unwrap();
    let half = 0.5 * (HALF_WIDTH - 0.5 * d) + 0.02;
    let plate = |side: f32| {
        Collider::new(
            ColliderShape::Box {
                half_extents: [half, 0.5 * thick, depth],
            },
            [side * (0.5 * d + half), PLATE + 0.5 * thick, 0.5 * depth],
        )
        .with_friction(friction)
    };
    world.set_colliders(&[plate(-1.0), plate(1.0)]).unwrap();
    let mut out = Vec::new();
    for k in 1..=(WINDOW.1 / SAMPLE).round() as usize {
        world.step(SAMPLE).unwrap();
        if k as f32 * SAMPLE >= WINDOW.0 - 1e-4 {
            let positions = world.read_positions().unwrap();
            let n = positions
                .iter()
                .filter(|p| p[1] < PLATE - 2.0 * cell)
                .count();
            out.push(n as f32);
        }
    }
    let unit = cfg.particle_volume() / depth / 9.81f32.sqrt() / SAMPLE;
    let per = (out.len() - 1) / 4;
    let parts: Vec<f32> = (0..4)
        .map(|k| (out[(k + 1) * per] - out[k * per]) / per as f32 * unit)
        .collect();
    let mean = (out[out.len() - 1] - out[0]) / (out.len() - 1) as f32 * unit;
    let sd = (parts.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 3.0).sqrt();
    (mean, sd)
}

fn table(slots: &[Slot]) {
    let engine = molla_granular::engine().expect("granular GPU tests need a GPU adapter");
    for &s in slots {
        let (w, sd) = flow(&engine, s);
        let (n, span) = free_span(s);
        println!(
            "D {:.2} mm, cell {:.2} mm, shift {:.2}, friction {}, plate {:.0} mm: {n} free nodes, \
             flow / D^1.5 = {:.3} +- {:.3}, / span^1.5 = {:.3}",
            s.0 * 1e3,
            s.1 * 1e3,
            s.2,
            s.3,
            s.4 * 1e3,
            w / s.0.powf(1.5),
            sd / s.0.powf(1.5),
            w / span.powf(1.5)
        );
    }
}

#[test]
#[ignore = "GPU diagnostic"]
fn same_slot_shifted_nodes() {
    let p = |d: f32, shift: f32| Slot(d, 0.003, shift, 0.5, 0.012);
    table(&[
        p(0.0465, 0.083),
        p(0.0465, 0.583),
        p(0.0615, 0.083),
        p(0.0615, 0.583),
        p(0.0315, 0.083),
        p(0.0315, 0.583),
    ]);
}

#[test]
#[ignore = "GPU diagnostic"]
fn narrow_slot_causes() {
    table(&[
        Slot(0.03, 0.003, 0.0, 0.5, 0.012),
        Slot(0.03, 0.003, 0.0, 0.0, 0.012),
        Slot(0.03, 0.003, 0.0, 0.5, 0.024),
        Slot(0.03, 0.002, 0.0, 0.5, 0.012),
        Slot(0.06, 0.006, 0.0, 0.5, 0.024),
    ]);
}

#[test]
#[ignore = "GPU diagnostic"]
fn narrow_slot_fine() {
    table(&[Slot(0.03, 0.0015, 0.0, 0.5, 0.012)]);
}
