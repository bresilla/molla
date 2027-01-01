//! A heavy body on a stiff bundle: contacts solved together with the joints carry it like a beam.

use molla_math::{Mat3, Quat, Transform, Vec3};
use molla_solvers::coupling::box_cell;
use molla_solvers::strands::{
    Bond, BondMaterial, BundleDesc, CoupledConfig, Fiber, Losses, ProxyCollider, ProxyShape,
    RigidCoupling, RigidProxy, StepConfig, StrandModel, bond_rows, step_coupled,
    step_coupled_exact,
};

const G: f64 = 9.81;
const RADIUS: f64 = 0.0075;
const SPAN: f64 = 0.5;
const YOUNG: f64 = 1.0e10;

/// Seven strands lying along X with their underside at y = 0.
fn beam(segments: usize, strength: f64) -> StrandModel {
    let middle = Vec3::Y * (1.5 * 3.0_f64.sqrt() * RADIUS);
    BundleDesc {
        start: middle - Vec3::X * 0.29,
        end: middle + Vec3::X * 0.29,
        strand_radius: RADIUS,
        rings: 1,
        segments,
        density: 500.0,
        young_modulus: YOUNG,
        shear_modulus: 6.0e8,
        tensile_strength: strength,
        shear_strength: 0.2 * strength,
        interface_ratio: 1.0,
        damage_rate: 0.0,
        damping: 40.0,
        pin_start: false,
    }
    .build()
    .unwrap()
    .model
}

fn block(at: Vec3, half: Vec3) -> (Transform, ProxyCollider) {
    let collider = ProxyCollider {
        shape: ProxyShape::Polytope(box_cell(half).unwrap()),
        local: Transform::IDENTITY,
        friction: 0.6,
    };
    (Transform::from_translation(at), collider)
}

fn weight(mass: f64, at: Vec3, half: Vec3) -> RigidProxy {
    let (pose, collider) = block(at, half);
    let square = half * half;
    let inertia = Vec3::new(
        square.y + square.z,
        square.x + square.z,
        square.x + square.y,
    ) * (mass / 3.0);
    RigidProxy {
        inverse_mass: 1.0 / mass,
        inverse_inertia: Mat3::from_diagonal(Vec3::ONE / inertia),
        ..RigidProxy::kinematic(pose, Vec3::ZERO, Vec3::ZERO, vec![collider])
    }
}

/// Free motion of a block whose centre of mass is its origin, under `pull` over `dt`.
fn go_on(body: &mut RigidProxy, pull: Vec3, dt: f64) {
    body.linear_velocity += pull * dt;
    body.pose.position += body.linear_velocity * dt;
    let turn = Quat::from_scaled_axis(body.angular_velocity * dt);
    body.pose.rotation = (turn * body.pose.rotation).normalize();
}

fn config(dt: f64, gravity: f64) -> StepConfig {
    StepConfig {
        dt,
        gravity: Vec3::NEG_Y * gravity,
        air_damping: 0.0,
        ground_height: None,
        coupled: Some(CoupledConfig {
            nonlinear_iterations: 3,
            ..CoupledConfig::default()
        }),
        ..StepConfig::default()
    }
}

/// Mean way down of a block of `mass` set down gently on the beam, and mean load on it, over the second half
/// of a quarter second.
fn stand(mass: f64, segments: usize, friction: f64, exact: bool) -> [f64; 2] {
    // A swing of 100 kg on the beam takes 0.1 s; the last of it must not break pine of 40 MPa.
    let mut wood = beam(segments, 1.0e9);
    let top = 3.0 * 3.0_f64.sqrt() * RADIUS;
    let half = Vec3::new(0.045, 0.05, 0.045);
    let start = Vec3::Y * (top + half.y);
    let mut bodies = vec![weight(mass, start, half)];
    for side in [-1.0, 1.0] {
        let size = Vec3::new(0.03, 0.02, 0.05);
        let (pose, collider) = block(Vec3::new(side * (0.5 * SPAN + size.x), -size.y, 0.0), size);
        bodies.push(RigidProxy::kinematic(
            pose,
            Vec3::ZERO,
            Vec3::ZERO,
            vec![collider],
        ));
    }
    for body in &mut bodies {
        for collider in &mut body.colliders {
            collider.friction = friction;
        }
    }
    let mut coupling = RigidCoupling {
        bodies,
        pins: Vec::new(),
        contact_margin: 0.004,
    };
    let dt = 1.0 / 1200.0;
    let (mut down, mut load) = (0.0, 0.0);
    for step in 0..300 {
        let body = &mut coupling.bodies[0];
        // All at once, the weight would swing up and down by its whole way.
        let part = (f64::from(step) / 150.0).min(1.0);
        let pull = G * part * part * (3.0 - 2.0 * part);
        go_on(body, Vec3::NEG_Y * pull, dt);
        let advance = if exact {
            step_coupled_exact
        } else {
            step_coupled
        };
        let report = advance(&mut wood, config(dt, pull), &mut coupling).unwrap();
        if step >= 150 {
            down += (start.y - coupling.bodies[0].pose.position.y) / 150.0;
            load += report.bodies[0].linear_impulse.y / dt / 150.0;
        }
    }
    [down, load]
}

#[test]
fn a_beam_carries_a_heavy_block_as_by_hand() {
    // Two loads at the block's edges on a simple beam, bending and shear.
    let r2 = RADIUS * RADIUS;
    let area = 7.0 * 1.5 * 3.0_f64.sqrt() * r2;
    let second = (7.0 * 5.0 * 3.0_f64.sqrt() / 16.0 + 9.0 * 1.5 * 3.0_f64.sqrt()) * r2 * r2;
    let (each, arm) = (0.5 * G, 0.5 * SPAN - 0.045);
    let hand = each * arm * arm * (3.0 * SPAN - 4.0 * arm) / (6.0 * YOUNG * second)
        + each * arm / (6.0e8 * 0.9 * area);
    // The underside stretches and slides outward on its supports; their friction holds it back and bends
    // the beam the other way with the same moment all along.
    let half_height = 1.5 * 3.0_f64.sqrt() * RADIUS;
    let lifts = 0.5 * G * half_height * arm * (SPAN - arm) / (2.0 * YOUNG * second);
    for (mass, segments, friction) in [
        (9.0, 10, 0.0),
        (9.0, 20, 0.0),
        (9.0, 20, 0.6),
        // Without friction nothing keeps such a weight from sliding down the bent beam sideways.
        (100.0, 20, 0.6),
    ] {
        let hand = (hand - friction * lifts) * mass;
        let [down, carried] = stand(mass, segments, friction, true);
        let [turns, _] = stand(mass, segments, friction, false);
        println!(
            "{mass} kg on {segments} cells, friction {friction}: {:.3} mm down, by hand {:.3} mm, taking turns {:.3} mm; carries {carried:.2} N of {:.2} N",
            1e3 * down,
            1e3 * hand,
            1e3 * turns,
            mass * G
        );
        assert!((carried - mass * G).abs() < 0.03 * mass * G);
        // Cells longer than two strand widths bend too stiffly, so only the finer beam has to match.
        let near = if segments < 20 { 0.2 } else { 0.05 };
        assert!((down - hand).abs() < near * hand);
        assert!(turns > 2.0 * down);
    }
}

#[test]
fn a_hit_keeps_the_momentum_of_block_and_beam() {
    let mut wood = beam(10, 4.0e7);
    let half = Vec3::new(0.045, 0.05, 0.045);
    let top = 3.0 * 3.0_f64.sqrt() * RADIUS;
    let mut body = weight(6.0, Vec3::new(0.05, top + half.y + 0.002, 0.0), half);
    body.linear_velocity = Vec3::NEG_Y * 4.2;
    let mut coupling = RigidCoupling {
        bodies: vec![body],
        pins: Vec::new(),
        contact_margin: 0.004,
    };
    let dt = 1.0 / 9600.0;
    let total = |wood: &StrandModel, body: &RigidProxy| {
        let fibers = wood.fibers().iter();
        fibers.fold(body.linear_velocity / body.inverse_mass, |sum, f| {
            sum + f.motion.linear_velocity * f.mass.mass
        })
    };
    let before = total(&wood, &coupling.bodies[0]);
    let mut moved: f64 = 0.0;
    for _ in 0..60 {
        let body = &mut coupling.bodies[0];
        go_on(body, Vec3::ZERO, dt);
        let report = step_coupled_exact(&mut wood, config(dt, 0.0), &mut coupling).unwrap();
        moved = moved.max(report.bodies[0].linear_impulse.length());
        let now = total(&wood, &coupling.bodies[0]);
        assert!(
            now.distance(before) < 1e-8 * before.length(),
            "{now} from {before}"
        );
    }
    assert!(moved > 0.0, "the block never touched the beam");
}

/// What a hit takes from the motion is found again in the bent joints, their damping, the contacts and the
/// time step, each summed for itself.
#[test]
fn a_hit_accounts_for_its_energy() {
    let half = Vec3::new(0.045, 0.05, 0.045);
    let top = 3.0 * 3.0_f64.sqrt() * RADIUS;
    let moving = |wood: &StrandModel, body: &RigidProxy| {
        let turned = body.pose.rotation.conjugate() * body.angular_velocity;
        let spin = turned.dot(body.inverse_inertia.inverse() * turned);
        let whole = body.linear_velocity.length_squared() / body.inverse_mass + spin;
        let fibers = wood.fibers().iter();
        0.5 * fibers.fold(whole, |sum, f| {
            let turned = f.motion.pose.rotation.conjugate() * f.motion.angular_velocity;
            sum + f.motion.linear_velocity.length_squared() * f.mass.mass
                + turned.dot(f.mass.inertia * turned)
        })
    };
    let mut wood = beam(10, 1.0e9);
    let mut body = weight(6.0, Vec3::new(0.05, top + half.y + 0.002, 0.0), half);
    body.linear_velocity = Vec3::new(0.5, -4.2, 0.0);
    let mut coupling = RigidCoupling {
        bodies: vec![body],
        pins: Vec::new(),
        contact_margin: 0.004,
    };
    let dt = 1.0 / 9600.0;
    let before = moving(&wood, &coupling.bodies[0]);
    let (mut damping, mut contact, mut stepping, mut bent) = (0.0, 0.0, 0.0, 0.0);
    for _ in 0..60 {
        go_on(&mut coupling.bodies[0], Vec3::ZERO, dt);
        let report = step_coupled_exact(&mut wood, config(dt, 0.0), &mut coupling).unwrap();
        damping += report.step.losses.damping;
        contact += report.step.losses.contact;
        stepping += report.step.losses.stepping;
        bent = report.step.elastic_energy;
    }
    let lost = before - moving(&wood, &coupling.bodies[0]);
    println!(
        "lost {lost:.4} J: bent {bent:.4}, damping {damping:.4}, contact {contact:.4}, time step {stepping:.4}"
    );
    assert!(lost > 1.0);
    assert!((bent + damping + contact + stepping - lost).abs() < 0.02 * lost);
}

/// A beam with a block of 6 kg on it, on two supports or on a flat `plate`, while gravity leans by
/// `lean`: how far the block and the middle of the beam are from their start after `seconds`.
fn slope(lean: Vec3, plate: bool, seconds: f64) -> [Vec3; 2] {
    let mut wood = beam(10, 4.0e7);
    let half = Vec3::new(0.045, 0.02, 0.045);
    let start = Vec3::Y * (3.0 * 3.0_f64.sqrt() * RADIUS + half.y);
    let mut bodies = vec![weight(6.0, start, half)];
    let supports = if plate {
        vec![(0.0, Vec3::new(1.0, 0.02, 0.2))]
    } else {
        [-0.28, 0.28]
            .map(|x| (x, Vec3::new(0.03, 0.02, 0.2)))
            .to_vec()
    };
    for (x, size) in supports {
        let (pose, collider) = block(Vec3::new(x, -size.y, 0.0), size);
        bodies.push(RigidProxy::kinematic(
            pose,
            Vec3::ZERO,
            Vec3::ZERO,
            vec![collider],
        ));
    }
    let mut coupling = RigidCoupling {
        bodies,
        pins: Vec::new(),
        contact_margin: 0.004,
    };
    let dt = 1.0 / 600.0;
    let pull = (Vec3::NEG_Y + lean).normalize() * G;
    for _ in 0..(seconds / dt) as usize {
        let body = &mut coupling.bodies[0];
        go_on(body, pull, dt);
        let config = StepConfig {
            gravity: pull,
            ..config(dt, 0.0)
        };
        step_coupled_exact(&mut wood, config, &mut coupling).unwrap();
    }
    let fibers = wood.fibers();
    let middle = |f: &dyn Fn(usize) -> Vec3| (0..fibers.len()).map(f).sum::<Vec3>();
    let moved =
        middle(&|i| fibers[i].center() - fibers[i].rest.transform_point(fibers[i].mass.local_com))
            / fibers.len() as f64;
    [coupling.bodies[0].pose.position - start, moved]
}

/// Block and beam stand on the underside of one strand, 7.5 mm wide: with their weight 59 mm above it
/// they stand for a second while gravity leans by 2 degrees across the beam, and tip over beyond 3.6.
#[test]
fn a_heavy_block_does_not_creep_off_the_beam() {
    let [block, beam] = slope(Vec3::Z * 2.0_f64.to_radians().tan(), false, 1.0);
    println!(
        "across: block {:.3} mm, beam {:.3} mm",
        1e3 * block.z,
        1e3 * beam.z
    );
    assert!(block.z.abs() < 5e-4 && beam.z.abs() < 5e-4);
    let [block, _] = slope(Vec3::Z * 5.0_f64.to_radians().tan(), false, 1.0);
    println!("across at 5 degrees: block {:.1} mm", 1e3 * block.z);
    assert!(block.z > 0.02, "it stands beyond its edge");
}

/// Along the beam, friction of 0.6 holds on 20 degrees, and on 40 both slide as Coulomb's law says.
#[test]
fn a_steep_slope_overcomes_the_friction() {
    let [block, beam] = slope(Vec3::X * 20.0_f64.to_radians().tan(), true, 0.4);
    println!(
        "20 degrees: block {:.3} mm, beam {:.3} mm",
        1e3 * block.x,
        1e3 * beam.x
    );
    assert!(block.x.abs() < 5e-4 && beam.x.abs() < 5e-4);
    let angle = 40.0_f64.to_radians();
    let [block, beam] = slope(Vec3::X * angle.tan(), true, 0.4);
    let hand = 0.5 * G * (angle.sin() - 0.6 * angle.cos()) * 0.4 * 0.4;
    println!(
        "40 degrees: block {:.4} m, beam {:.4} m, by hand {hand:.4} m",
        block.x, beam.x
    );
    assert!((beam.x - hand).abs() < 0.05 * hand && (block.x - hand).abs() < 0.05 * hand);
}

/// Energy of motion of fibers and bodies, and of their weight in `gravity` (J).
fn energy(wood: &StrandModel, bodies: &[RigidProxy], gravity: f64) -> f64 {
    let mut sum = 0.0;
    for f in wood.fibers().iter().filter(|f| f.pin.is_none()) {
        let turned = f.motion.pose.rotation.conjugate() * f.motion.angular_velocity;
        let v = f.motion.linear_velocity.length_squared() * f.mass.mass;
        sum += 0.5 * (v + turned.dot(f.mass.inertia * turned));
        sum += f.mass.mass * gravity * f.center().y;
    }
    for b in bodies.iter().filter(|b| b.inverse_mass > 0.0) {
        let turned = b.pose.rotation.conjugate() * b.angular_velocity;
        let spin = turned.dot(b.inverse_inertia.inverse() * turned);
        sum += 0.5 * (b.linear_velocity.length_squared() / b.inverse_mass + spin);
        sum += gravity * b.pose.position.y / b.inverse_mass;
    }
    sum
}

#[derive(Debug, Default)]
struct Account {
    lost: f64,
    torn: f64,
    bent: f64,
    losses: Losses,
    /// Largest gap that opened in one step (J), and the largest difference between the force a joint was solved
    /// with and the one its stretch gives, over its limit.
    worst: f64,
    slack: f64,
    /// Largest load that a joint still holds after a step, over its limit.
    held: f64,
    /// How deep two pieces were inside each other at most (m).
    overlap: f64,
    broken: usize,
}

impl Account {
    fn sum(&self) -> f64 {
        let l = self.losses;
        self.torn + self.bent + l.damping + l.contact + l.stepping + l.pieces + l.late
    }
}

/// Goes on for `steps` and books where the energy goes. Prints every step in which a joint tears or the books
/// are off, as long as there are not too many.
fn book(
    name: &str,
    wood: &mut StrandModel,
    coupling: &mut RigidCoupling,
    config: StepConfig,
    steps: usize,
) -> Account {
    let mut books = Account::default();
    let before = energy(wood, &coupling.bodies, -config.gravity.y);
    let (mut gap, mut lines) = (0.0, 0);
    for step in 1..=steps {
        for body in coupling.bodies.iter_mut().filter(|b| b.inverse_mass > 0.0) {
            go_on(body, config.gravity, config.dt);
        }
        let old = wood.clone();
        let report = step_coupled_exact(wood, config, coupling).unwrap();
        books.overlap = books.overlap.max(report.step.overlap);
        let more = report.step.losses;
        books.torn += report.step.fracture_energy;
        books.bent = report.step.elastic_energy;
        books.broken += report.step.broken_bonds.len();
        books.losses.damping += more.damping;
        books.losses.contact += more.contact;
        books.losses.stepping += more.stepping;
        books.losses.pieces += more.pieces;
        books.losses.late += more.late;
        let mut slack = 0.0_f64;
        for (id, force, _) in &report.step.bond_loads {
            let bond = old.bonds().iter().find(|b| b.id == *id).unwrap();
            let [a, b] = bond.fibers.map(|id| wood.fiber(id).unwrap());
            let rows = bond_rows(bond, a, b);
            let held = Vec3::new(
                rows[0].value / rows[0].compliance,
                rows[1].value / rows[1].compliance,
                rows[2].value / rows[2].compliance,
            );
            slack = slack.max(((*force + held) / bond.material.force_limit).length());
        }
        for bond in wood.bonds().iter().filter(|b| b.intact()) {
            let [a, b] = bond.fibers.map(|id| wood.fiber(id).unwrap());
            let rows = bond_rows(bond, a, b).map(|r| r.value / r.compliance);
            let force = Vec3::new(rows[0], rows[1], rows[2]) / bond.material.force_limit;
            let torque = Vec3::new(rows[3], rows[4], rows[5]) / bond.material.torque_limit;
            books.held = books.held.max(force.length()).max(torque.length());
        }
        books.lost = before - energy(wood, &coupling.bodies, -config.gravity.y);
        let now = books.sum() - books.lost;
        let jump = now - gap;
        gap = now;
        books.worst = books.worst.max(jump.abs());
        books.slack = books.slack.max(slack);
        if (jump.abs() > 0.02 || report.step.fracture_energy > 0.0) && lines < 40 {
            lines += 1;
            println!(
                "BOOK {name} step {step}: off by {jump:+.5} J more, torn {:.4}, late {:.4}, time step {:.4}, pieces {:.4}, bent {:.4}, slack {slack:.2e}, broken {}",
                report.step.fracture_energy,
                more.late,
                more.stepping,
                more.pieces,
                books.bent,
                books.broken
            );
        }
    }
    let l = books.losses;
    println!(
        "BOOKS {name}, {:.0} steps a second: lost {:.4} J; torn {:.4}, late {:.4}, bent {:.4}, damping {:.4}, contact {:.4}, time step {:.4}, pieces {:.4}; sum {:.4}, {:+.3} %; worst step {:.5} J, slack {:.2e}, held {:.6} of the limit, pieces {:.3} mm deep, {} joints broken",
        1.0 / config.dt,
        books.lost,
        books.torn,
        l.late,
        books.bent,
        l.damping,
        l.contact,
        l.stepping,
        l.pieces,
        books.sum(),
        100.0 * (books.sum() / books.lost - 1.0),
        books.worst,
        books.slack,
        books.held,
        1e3 * books.overlap,
        books.broken
    );
    books
}

/// A row of loose blocks of 1 kg, joined end to end; the last flies off at 5 m/s. Every joint takes
/// 2 J to tear, half a joule of it before it begins.
fn pulled(joints: usize) -> StrandModel {
    let half = Vec3::splat(0.05);
    let mut fibers: Vec<_> = (0..=joints)
        .map(|k| {
            let at = Transform::from_translation(Vec3::X * (0.12 * k as f64) + Vec3::Y);
            Fiber::new(k as u64, box_cell(half).unwrap(), 1000.0, at).unwrap()
        })
        .collect();
    let material = BondMaterial {
        translation: Vec3::splat(1.0e-6),
        rotation: Vec3::splat(1.0e-4),
        force_limit: Vec3::splat(1000.0),
        torque_limit: Vec3::splat(100.0),
        damage_rate: 0.0,
        damping: 0.0,
    };
    let bonds = (0..joints)
        .map(|k| {
            let ends = [Vec3::X * 0.049, Vec3::X * -0.049];
            Bond::new(k as u64, [&fibers[k], &fibers[k + 1]], ends, material)
                .unwrap()
                .with_fracture_energy(2.0)
                .unwrap()
        })
        .collect();
    fibers[joints].motion.linear_velocity = Vec3::X * 5.0;
    StrandModel::new(fibers, bonds).unwrap()
}

/// One joint, then two in a row, torn by a block that flies off: each takes what tearing it takes, and the account
/// closes.
#[test]
fn a_torn_joint_accounts_for_its_energy() {
    for joints in [1, 2] {
        for rate in [9600.0, 76800.0] {
            let mut wood = pulled(joints);
            let far = weight(1.0, Vec3::Y * 50.0, Vec3::splat(0.05));
            let mut coupling = RigidCoupling {
                bodies: vec![far],
                pins: Vec::new(),
                contact_margin: 0.004,
            };
            let steps = (0.01 * rate) as usize;
            let name = format!("{joints} joints");
            let config = config(1.0 / rate, 0.0);
            let books = book(&name, &mut wood, &mut coupling, config, steps);
            assert!(books.broken > 0);
            assert!(
                (books.sum() - books.lost).abs() < 0.02 * books.lost,
                "{books:?}"
            );
            if books.broken == joints {
                let whole = 2.0 * joints as f64;
                assert!((books.torn - whole).abs() < 0.01 * whole);
            }
        }
    }
}

/// A block falls on a beam of ten cells on two supports and breaks it, with and without contacts between the
/// strands.
#[test]
#[ignore = "takes long: prints where the account of a breaking beam opens"]
fn a_broken_beam_accounts_for_its_energy() {
    let half = Vec3::new(0.045, 0.05, 0.045);
    let top = 3.0 * 3.0_f64.sqrt() * RADIUS;
    for pieces in [false, true] {
        let middle = Vec3::Y * (1.5 * 3.0_f64.sqrt() * RADIUS);
        let mut wood = BundleDesc {
            start: middle - Vec3::X * 0.29,
            end: middle + Vec3::X * 0.29,
            strand_radius: RADIUS,
            rings: 1,
            segments: 10,
            density: 500.0,
            young_modulus: YOUNG,
            shear_modulus: 6.0e8,
            tensile_strength: 4.0e7,
            shear_strength: 8.0e6,
            interface_ratio: 1.0,
            damage_rate: 0.0,
            damping: 2.0,
            pin_start: false,
        }
        .build_tough(18.4e3, 1.42e3)
        .unwrap()
        .model;
        let mut body = weight(6.0, Vec3::Y * (top + half.y + 0.001), half);
        body.linear_velocity = Vec3::NEG_Y * 4.2;
        let mut bodies = vec![body];
        for side in [-1.0, 1.0] {
            let size = Vec3::new(0.03, 0.02, 0.05);
            let at = Vec3::new(side * (0.5 * SPAN + size.x), -size.y, 0.0);
            let (pose, collider) = block(at, size);
            let body = RigidProxy::kinematic(pose, Vec3::ZERO, Vec3::ZERO, vec![collider]);
            bodies.push(body);
        }
        let mut coupling = RigidCoupling {
            bodies,
            pins: Vec::new(),
            contact_margin: 0.004,
        };
        let mut config = config(1.0 / 19200.0, G);
        config.coupled = Some(CoupledConfig {
            nonlinear_iterations: 16,
            ..CoupledConfig::default()
        });
        config.contact_margin = pieces.then_some(0.002);
        let name = if pieces { "beam, pieces touch" } else { "beam" };
        let books = book(name, &mut wood, &mut coupling, config, 700);
        assert!(books.broken > 0);
        assert!(
            (books.sum() - books.lost).abs() < 0.02 * books.lost,
            "{books:?}"
        );
        assert!(books.losses.pieces > -0.02 * books.lost, "{books:?}");
        assert!(books.held < 1.0 + 1e-6, "{books:?}");
    }
}

/// Loose blocks that fly into each other, alone and against a stiff joint, never have more energy than before.
#[test]
fn a_push_between_pieces_gives_no_energy() {
    for joints in [0, 1] {
        for rate in [2400.0, 9600.0] {
            let mut wood = pulled(joints + 1);
            let (mut fibers, mut bonds) = (wood.fibers().to_vec(), wood.bonds().to_vec());
            bonds.truncate(joints);
            // The last block is loose and flies back into the others.
            fibers[joints + 1].motion.linear_velocity = Vec3::new(-2.0, 0.3, 0.1);
            for bond in &mut bonds {
                bond.material.force_limit = Vec3::splat(1.0e6);
                bond.material.torque_limit = Vec3::splat(1.0e6);
                bond.fracture_energy = None;
            }
            wood = StrandModel::new(fibers, bonds).unwrap();
            let mut coupling = RigidCoupling {
                bodies: vec![weight(1.0, Vec3::Y * 50.0, Vec3::splat(0.05))],
                pins: Vec::new(),
                contact_margin: 0.004,
            };
            let mut config = config(1.0 / rate, 0.0);
            config.contact_margin = Some(0.002);
            let start = energy(&wood, &[], 0.0);
            let mut before = start;
            for step in 0..(0.05 * rate) as usize {
                let report = step_coupled_exact(&mut wood, config, &mut coupling).unwrap();
                let now = energy(&wood, &[], 0.0) + report.step.elastic_energy;
                assert!(
                    now <= before + 1e-9 * start,
                    "step {step}: {now} J after {before} J"
                );
                before = now;
            }
            println!("{joints} joints, {rate} steps a second: {before:.4} J left of {start:.4} J");
            assert!(before < 0.9 * start, "they never touched");
        }
    }
}
