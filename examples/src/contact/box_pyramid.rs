use crate::harness::prelude::*;

pub const SPEC: Spec = Spec {
    name: "box_pyramid",
    about: "A pyramid of 55 loose boxes stands still, held up only by contact and friction.",
    look_for: "nothing should move: the stack stays put, no jitter, no creep, no sinking, \
               and the bottom row keeps the squeeze its load puts on the ground.",
    view: View::Orbit {
        start: camera([0.0, 1.45, 0.0], 6.6, 0.42, 0.20),
        rate: 0.03,
    },
    seconds: 10.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const HALF: f64 = 0.15;
const PITCH: f64 = 0.31;
const ROWS: usize = 10;
const DENSITY: f64 = 500.0;
const SUBSTEPS: usize = 8;
const FRICTION: f64 = 0.6;

struct Pyramid {
    world: RigidWorld,
    rows: usize,
    boxes: Vec<BodyHandle>,
    start: Vec<Vec3>,
    squeeze: f64,
    top_drift: f64,
    max_drift: f64,
    least_squeeze: f64,
    most_squeeze: f64,
}

/// Horizontal centre of box `i` in `row` of a pyramid of `rows` rows.
fn centre(rows: usize, row: usize, i: usize) -> f64 {
    (i as f64 - (rows - row - 1) as f64 * 0.5) * PITCH
}

/// Contact lines under box `i` of `row`: their x and the box below, none for the ground.
/// Each line holds two contact points, one at either z face.
fn supports(rows: usize, row: usize, i: usize) -> Vec<(f64, Option<(usize, usize)>)> {
    let x = centre(rows, row, i);
    if row == 0 {
        return vec![(x - HALF, None), (x + HALF, None)];
    }
    let mut lines = Vec::new();
    for j in [i, i + 1] {
        let under = centre(rows, row - 1, j);
        let (lo, hi) = ((x - HALF).max(under - HALF), (x + HALF).min(under + HALF));
        lines.extend([(lo, Some((row - 1, j))), (hi, Some((row - 1, j)))]);
    }
    lines
}

/// Per-point contact stiffness of the scene's own materials: box on box, then box on ground.
fn stiffness(world: &RigidWorld, boxes: &[BodyHandle]) -> Result<(f64, f64)> {
    let (mut on_box, mut on_ground) = (None, None);
    for (_, desc) in world.scene.colliders() {
        let slot = if desc.parent.is_some_and(|b| boxes.contains(&b)) {
            &mut on_box
        } else {
            &mut on_ground
        };
        *slot = Some(desc.contact_material);
    }
    let on_box = on_box.ok_or("the pyramid has no boxes")?;
    let on_ground = on_ground.ok_or("the pyramid has no ground")?;
    Ok((
        on_box.averaged(on_box).stiffness,
        on_box.averaged(on_ground).stiffness,
    ))
}

/// Settled height change and tilt of every box, by row from the ground, for `rows` rows of
/// boxes of `weight` on contact points of stiffness `on_box` between boxes and `on_ground`
/// on the ground: each box balances its weight and moment on the points above and below it
/// that stay compressed, the others carrying nothing.
fn static_sag(rows: usize, weight: f64, on_box: f64, on_ground: f64) -> Vec<Vec<(f64, f64)>> {
    let mut lines: Vec<Vec<Vec<_>>> = (0..rows).map(|row| vec![Vec::new(); rows - row]).collect();
    for row in 0..rows {
        for i in 0..rows - row {
            for (x, under) in supports(rows, row, i) {
                let stiff = 2.0 * under.map_or(on_ground, |_| on_box);
                lines[row][i].push((x, under, 1.0, stiff));
                if let Some((r, j)) = under {
                    lines[r][j].push((x, Some((row, i)), -1.0, stiff));
                }
            }
        }
    }
    let mut pose: Vec<Vec<(f64, f64)>> =
        (0..rows).map(|row| vec![(0.0, 0.0); rows - row]).collect();
    for _ in 0..100_000 {
        let mut change: f64 = 0.0;
        for row in 0..rows {
            for i in 0..rows - row {
                let own = centre(rows, row, i);
                let (y, tilt) = pose[row][i];
                let balance = |resting: bool| {
                    let (mut a, mut b, mut c, mut f, mut m) = (0.0, 0.0, 0.0, -weight, 0.0);
                    for &(x, other, side, stiff) in &lines[row][i] {
                        let d = x - own;
                        let s = other.map_or(0.0, |(r, j)| {
                            pose[r][j].0 + pose[r][j].1 * (x - centre(rows, r, j))
                        });
                        let pressed = side * (s - y - tilt * d) >= 0.0;
                        if !(pressed || resting && side > 0.0) {
                            continue;
                        }
                        a += stiff;
                        b += stiff * d;
                        c += stiff * d * d;
                        f += stiff * s;
                        m += stiff * d * s;
                    }
                    let det = a * c - b * b;
                    (det > 1e-9 * a * c).then(|| ((f * c - b * m) / det, (a * m - b * f) / det))
                };
                let Some(next) = balance(false).or_else(|| balance(true)) else {
                    continue;
                };
                change = change.max((next.0 - pose[row][i].0).abs());
                pose[row][i] = next;
            }
        }
        if change <= 1e-12 * weight / on_box.min(on_ground) {
            break;
        }
    }
    pose
}

/// A pyramid of `rows` rows, every box at its static sag and tilt when `at_rest`, or just
/// touching the box below with no squeeze otherwise.
fn stack(rows: usize, at_rest: bool, friction: f64) -> Result<Pyramid> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, friction)?;
    let mass = DENSITY * (2.0 * HALF).powi(3);
    let half = Vec3::splat(HALF);
    let mut boxes = Vec::new();
    let mut touching = Vec::new();
    for row in 0..rows {
        for i in 0..rows - row {
            let at = Vec3::new(centre(rows, row, i), HALF + row as f64 * 2.0 * HALF, 0.0);
            let b = rigid::body(
                &mut world,
                Transform::from_translation(at),
                mass,
                rigid::box_inertia(mass, half),
            )?;
            rigid::collider(
                &mut world,
                b,
                ColliderGeometry::Cuboid { half_extents: half },
                friction,
                0.0,
            )?;
            boxes.push(b);
            touching.push(at);
        }
    }
    let weight = mass * world.scene.gravity().length();
    let (on_box, on_ground) = stiffness(&world, &boxes)?;
    let mut start = touching.clone();
    if at_rest {
        let sag = static_sag(rows, weight, on_box, on_ground);
        let poses = sag.iter().flatten().zip(&touching);
        for ((&b, at), (&(lift, tilt), &touch)) in boxes.iter().zip(&mut start).zip(poses) {
            *at = touch + Vec3::Y * lift;
            world
                .scene
                .set_body_pose(b, Transform::new(*at, Quat::from_rotation_z(tilt)))?;
        }
    }
    let squeeze = boxes.len() as f64 * weight / (4.0 * rows as f64 * on_ground);
    Ok(Pyramid {
        world,
        rows,
        boxes,
        start,
        squeeze,
        top_drift: 0.0,
        max_drift: 0.0,
        least_squeeze: f64::INFINITY,
        most_squeeze: 0.0,
    })
}

fn build() -> Result<Box<dyn Scene>> {
    Ok(Box::new(stack(ROWS, true, FRICTION)?))
}

impl Pyramid {
    fn drift(&self, i: usize) -> f64 {
        self.world
            .scene
            .body_pose(self.boxes[i])
            .map_or(f64::NAN, |p| (p.position - self.start[i]).length())
    }

    /// Mean depth of the bottom row's centres under their just-touching height.
    fn bottom_squeeze(&self) -> f64 {
        let sunk: f64 = self.boxes[..self.rows]
            .iter()
            .map(|&b| {
                self.world
                    .scene
                    .body_pose(b)
                    .map_or(f64::NAN, |p| HALF - p.position.y)
            })
            .sum();
        sunk / self.rows as f64
    }
}

impl Scene for Pyramid {
    fn step(&mut self, dt: f64) -> Result<()> {
        for _ in 0..SUBSTEPS {
            self.world.step(dt / SUBSTEPS as f64)?;
        }
        let top = self.boxes.len() - 1;
        self.top_drift = self.top_drift.max(self.drift(top));
        for i in 0..self.boxes.len() {
            self.max_drift = self.max_drift.max(self.drift(i));
        }
        let squeeze = self.bottom_squeeze();
        self.least_squeeze = self.least_squeeze.min(squeeze);
        self.most_squeeze = self.most_squeeze.max(squeeze);
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        let order: Vec<usize> = (0..self.rows)
            .flat_map(|row| std::iter::repeat_n(row, self.rows - row))
            .collect();
        rigid::draw_colliders(&self.world, canvas, |b| {
            let found = self.boxes.iter().position(|&x| x == b)?;
            let shade = order[found] as f64 / (self.rows - 1) as f64;
            Some(palette::mix(palette::SAND, palette::CORAL, shade))
        });
        let top = self.boxes.len() - 1;
        canvas.text(format!("top box drift  {:8.3} mm", self.drift(top) * 1e3));
        canvas.text(format!("max box drift  {:8.3} mm", self.max_drift * 1e3));
        canvas.text(format!(
            "bottom squeeze {:8.3} mm  ({} W / {} k = {:.3} mm)",
            self.bottom_squeeze() * 1e3,
            self.boxes.len(),
            4 * self.rows,
            self.squeeze * 1e3
        ));
        canvas.text(format!("boxes          {:8}", self.boxes.len()));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total: rigid::energy(&self.world, &self.boxes)?,
                scale: self.boxes.len() as f64 * DENSITY * (2.0 * HALF).powi(3) * 9.81 * 2.0 * HALF,
            }),
            clearance: Some(rigid::clearance(&self.world)?),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let tenth = 0.1 * self.squeeze * 1e3;
        vec![
            Check::at_most("top box drift", self.top_drift * 1e3, tenth, "mm"),
            Check::at_most("largest box drift", self.max_drift * 1e3, tenth, "mm"),
            Check::at_least(
                "least bottom row squeeze",
                self.least_squeeze * 1e3,
                self.squeeze * 1e3 - tenth,
                "mm",
            ),
            Check::at_most(
                "most bottom row squeeze",
                self.most_squeeze * 1e3,
                self.squeeze * 1e3 + tenth,
                "mm",
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Weight of one box (N) and distinct contact stiffnesses (N/m) on boxes and the ground.
    const WEIGHT: f64 = 13.5 * 9.81;
    const ON_BOX: f64 = 1.0e5;
    const ON_GROUND: f64 = 3.0e5;

    /// Every contact line as (box above, x, box below or ground, compression).
    type Line = ((usize, usize), f64, Option<(usize, usize)>, f64);

    fn compressions(pose: &[Vec<(f64, f64)>]) -> Vec<Line> {
        let surface =
            |r: usize, j: usize, x: f64| pose[r][j].0 + pose[r][j].1 * (x - centre(ROWS, r, j));
        let mut out = Vec::new();
        for row in 0..ROWS {
            for i in 0..ROWS - row {
                for (x, under) in supports(ROWS, row, i) {
                    let below = under.map_or(0.0, |(r, j)| surface(r, j, x));
                    out.push(((row, i), x, under, below - surface(row, i, x)));
                }
            }
        }
        out
    }

    /// Force of a contact line of two points.
    fn force(under: Option<(usize, usize)>, squeeze: f64) -> f64 {
        2.0 * under.map_or(ON_GROUND, |_| ON_BOX) * squeeze.max(0.0)
    }

    #[test]
    fn static_sag_puts_the_whole_weight_on_the_ground() {
        let pose = static_sag(ROWS, WEIGHT, ON_BOX, ON_GROUND);
        let ground: f64 = compressions(&pose)
            .iter()
            .filter(|(_, _, under, _)| under.is_none())
            .map(|&(_, _, under, squeeze)| force(under, squeeze))
            .sum();
        assert!((ground - 55.0 * WEIGHT).abs() < 1e-9 * WEIGHT, "{ground}");
        let sunk = -pose[0].iter().map(|p| p.0).sum::<f64>() / ROWS as f64;
        let expected = 55.0 * WEIGHT / (40.0 * ON_GROUND);
        assert!(
            (sunk - expected).abs() < 1e-9 * expected,
            "{sunk} {expected}"
        );
    }

    #[test]
    fn static_sag_balances_every_box_on_its_compressed_points() {
        let pose = static_sag(ROWS, WEIGHT, ON_BOX, ON_GROUND);
        let lines = compressions(&pose);
        for row in 0..ROWS {
            for i in 0..ROWS - row {
                let (mut total, mut moment) = (-WEIGHT, 0.0);
                for &(above, x, under, squeeze) in &lines {
                    let sign = if above == (row, i) {
                        1.0
                    } else if under == Some((row, i)) {
                        -1.0
                    } else {
                        continue;
                    };
                    total += sign * force(under, squeeze);
                    moment += sign * force(under, squeeze) * (x - centre(ROWS, row, i));
                }
                assert!(
                    total.abs() < 1e-9 * WEIGHT && moment.abs() < 1e-9 * WEIGHT,
                    "{row} {i}: {total} {moment}"
                );
            }
        }
    }

    #[test]
    fn static_sag_is_mirror_symmetric_and_deepest_at_the_top() {
        let pose = static_sag(ROWS, WEIGHT, ON_BOX, ON_GROUND);
        for row in &pose {
            for (a, b) in row.iter().zip(row.iter().rev()) {
                assert!(
                    (a.0 - b.0).abs() < 1e-9 && (a.1 + b.1).abs() < 1e-9,
                    "{row:?}"
                );
            }
        }
        let top = pose[ROWS - 1][0].0;
        let mut rest = pose[..ROWS - 1].iter().flatten();
        assert!(rest.all(|p| p.0 > top), "{pose:?}");
        assert!(pose[0].iter().all(|p| p.0 < 0.0), "{pose:?}");
    }

    /// A stack dropped from just touching comes to rest on the modelled
    /// squeeze of its bottom row without gaining energy. Friction locks the
    /// boxes wherever they stop, so only the squeeze is fixed, not the poses.
    #[test]
    fn a_dropped_stack_rests_on_the_modelled_squeeze_without_gaining_energy() {
        let mut dropped = stack(3, false, FRICTION).unwrap();
        let rest = stack(3, true, FRICTION).unwrap();
        let start = dropped.sample().unwrap().energy.unwrap();
        let mut highest = start.total;
        let mut late = Vec::new();
        for frame in 1..=60 {
            dropped.step(1.0 / 30.0).unwrap();
            highest = highest.max(dropped.sample().unwrap().energy.unwrap().total);
            if frame == 45 {
                late = dropped
                    .boxes
                    .iter()
                    .map(|&b| dropped.world.scene.body_pose(b).unwrap().position)
                    .collect();
            }
        }
        assert!(
            highest <= start.total + 1e-9 * start.scale,
            "{highest} {start:?}"
        );
        let squeeze = dropped.bottom_squeeze();
        assert!(
            (squeeze - rest.squeeze).abs() <= 1e-3 * rest.squeeze,
            "{squeeze} {}",
            rest.squeeze
        );
        let still = 1e-2 * rest.squeeze;
        for (&b, then) in dropped.boxes.iter().zip(&late) {
            let now = dropped.world.scene.body_pose(b).unwrap().position;
            assert!((now - *then).length() <= still, "{now:?} {then:?} {still}");
        }
    }
}
