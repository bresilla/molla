use crate::harness::prelude::*;
use molla_geometry::decomposition::{DecompositionOptions, convex_decomposition};
use molla_geometry::hull::convex_hull;
use molla_geometry::mass_properties::collider_mass_properties;
use molla_sim::runtime::{BodyDesc, ColliderDesc};
use molla_sim::{BodyParams, ColliderMass, TriMesh};
use std::f64::consts::{PI, TAU};

pub const SPEC: Spec = Spec {
    name: "convex_pile",
    about: "Stars, horseshoes, rings, crosses and hooks, split into convex pieces and poured into a bin.",
    look_for: "pieces catch in each other's hollows and come to rest; no two solids overlap.",
    view: View::Orbit {
        start: camera([-0.05, 0.24, 0.03], 2.3, 0.4, 0.62),
        rate: 0.035,
    },
    seconds: 9.0,
    limits: Limits::DEFAULT,
    gpu: false,
    build,
};

const COUNT: usize = 20;
const DENSITY: f64 = 500.0;
const THICK: f64 = 0.035;
const BIN: Vec3 = Vec3::new(0.52, 0.22, 0.4);
const WALL: f64 = 0.03;
const FRICTION: f64 = 0.4;
/// Height of the pour and the time between two solids.
const POUR: f64 = 1.3;
const INTERVAL: f64 = 0.24;
const SUBSTEPS: usize = 4;

/// Solid prism of a strip given by its paired left and right outline points; `closed` joins
/// the last pair to the first.
fn strip(pairs: &[(f64, f64, f64, f64)], closed: bool) -> TriMesh {
    let mut mesh = TriMesh::new();
    for &(ax, ay, bx, by) in pairs {
        for z in [-THICK, THICK] {
            mesh.vertices.push(Vec3::new(ax, ay, z));
            mesh.vertices.push(Vec3::new(bx, by, z));
        }
    }
    let n = pairs.len() as u32;
    let mut quad = |q: [u32; 4]| {
        mesh.indices.push([q[0], q[1], q[2]]);
        mesh.indices.push([q[0], q[2], q[3]]);
    };
    for i in 0..if closed { n } else { n - 1 } {
        let (p, q) = (4 * i, 4 * ((i + 1) % n));
        quad([p, q, q + 1, p + 1]);
        quad([p + 2, p + 3, q + 3, q + 2]);
        quad([p, p + 2, q + 2, q]);
        quad([p + 1, q + 1, q + 3, p + 3]);
    }
    if !closed {
        let e = 4 * (n - 1);
        quad([0, 1, 3, 2]);
        quad([e, e + 2, e + 3, e + 1]);
    }
    orient(mesh)
}

/// Solid prism of a polygon that is star-shaped about its origin.
fn fan(outline: &[(f64, f64)]) -> TriMesh {
    let mut mesh = TriMesh::new();
    let n = outline.len() as u32;
    for z in [-THICK, THICK] {
        mesh.vertices.push(Vec3::Z * z);
        mesh.vertices
            .extend(outline.iter().map(|&(x, y)| Vec3::new(x, y, z)));
    }
    for i in 0..n {
        let (a, b) = (1 + i, 1 + (i + 1) % n);
        let (c, d) = (a + n + 1, b + n + 1);
        mesh.indices.push([0, b, a]);
        mesh.indices.push([n + 1, c, d]);
        mesh.indices.push([a, b, d]);
        mesh.indices.push([a, d, c]);
    }
    orient(mesh)
}

/// Same mesh wound so that its signed volume is positive.
fn orient(mut mesh: TriMesh) -> TriMesh {
    let volume: f64 = mesh
        .indices
        .iter()
        .map(|t| {
            let p = t.map(|i| mesh.vertices[i as usize]);
            p[0].dot(p[1].cross(p[2]))
        })
        .sum();
    if volume < 0.0 {
        for t in &mut mesh.indices {
            t.swap(1, 2);
        }
    }
    mesh
}

/// Arc strip from angle `a` to `b` between two radii.
fn arc(inner: f64, outer: f64, a: f64, b: f64, n: usize, closed: bool) -> TriMesh {
    let pairs: Vec<_> = (0..n)
        .map(|i| {
            let t = a + (b - a) * i as f64 / if closed { n } else { n - 1 } as f64;
            let (s, c) = t.sin_cos();
            (inner * c, inner * s, outer * c, outer * s)
        })
        .collect();
    strip(&pairs, closed)
}

fn shapes() -> [(TriMesh, Color32); 5] {
    let star: Vec<_> = (0..10)
        .map(|i| {
            let r = if i % 2 == 0 { 0.125 } else { 0.052 };
            let (s, c) = (PI * i as f64 / 5.0).sin_cos();
            (r * c, r * s)
        })
        .collect();
    let (w, l) = (0.03, 0.115);
    let cross = [
        (w, w),
        (w, l),
        (-w, l),
        (-w, w),
        (-l, w),
        (-l, -w),
        (-w, -w),
        (-w, -l),
        (w, -l),
        (w, -w),
        (l, -w),
        (l, w),
    ];
    let hook = [
        (-0.10, 0.10, -0.05, 0.10),
        (-0.10, -0.10, -0.05, -0.05),
        (0.10, -0.10, 0.05, -0.05),
        (0.10, 0.0, 0.05, 0.0),
    ];
    [
        (fan(&star), palette::AMBER),
        (
            arc(0.065, 0.115, -0.75 * PI, 0.75 * PI, 7, false),
            palette::TEAL,
        ),
        (arc(0.062, 0.105, 0.0, TAU, 8, true), palette::VIOLET),
        (fan(&cross), palette::CORAL),
        (strip(&hook, false), palette::LIME),
    ]
}

/// One decomposed shape: its surface, its convex pieces and the outward planes of each piece.
struct Shape {
    mesh: TriMesh,
    color: Color32,
    planes: Vec<Vec<(Vec3, f64)>>,
    radius: f64,
    /// Volume of the pieces over the volume of the surface, minus one.
    excess: f64,
}

/// Convex pieces of a solid and its mass properties.
type Part = (ColliderGeometry, molla_sim::MassProperties);

struct ConvexPile {
    world: RigidWorld,
    shapes: Vec<Shape>,
    bodies: Vec<(BodyHandle, usize)>,
    frame: usize,
    parts: Vec<Part>,
    /// Energy of the solids still to be poured (J).
    waiting: f64,
    time: f64,
    overlap: f64,
    settled_overlap: f64,
    /// Energy the solids lose falling into the bin (J).
    scale: f64,
}

/// Repeatable value in 0..1 from an index.
fn spread(i: usize, salt: f64) -> f64 {
    (((i as f64 + 1.0) * 12.9898 + salt * 78.233).sin() * 43_758.545_3).rem_euclid(1.0)
}

fn bin_walls() -> [(Transform, Vec3); 5] {
    let at = |x: f64, y: f64, z: f64| Transform::from_translation(Vec3::new(x, y, z));
    let (h, w) = (BIN.y, WALL);
    [
        (at(0.0, w, 0.0), Vec3::new(BIN.x, w, BIN.z)),
        (at(BIN.x + w, h, 0.0), Vec3::new(w, h, BIN.z + 2.0 * w)),
        (at(-BIN.x - w, h, 0.0), Vec3::new(w, h, BIN.z + 2.0 * w)),
        (at(0.0, h, BIN.z + w), Vec3::new(BIN.x, h, w)),
        (at(0.0, h, -BIN.z - w), Vec3::new(BIN.x, h, w)),
    ]
}

/// Drop solid `i` in at the height of the pour, one of six places in turn.
fn pour(world: &mut RigidWorld, parts: &[Part], i: usize) -> Result<BodyHandle> {
    let cell = i * 5 % 6;
    let at = Vec3::new(
        (cell % 3) as f64 * 0.31 - 0.31 + 0.05 * (spread(i, 1.0) - 0.5),
        POUR,
        (cell / 3) as f64 * 0.34 - 0.17 + 0.05 * (spread(i, 2.0) - 0.5),
    );
    let turn =
        Quat::from_rotation_y(TAU * spread(i, 3.0)) * Quat::from_rotation_x(PI * spread(i, 4.0));
    let (geometry, mass) = &parts[i % parts.len()];
    let body = world.scene.insert_body(BodyDesc {
        params: BodyParams::new().with_pose(Transform::new(at, turn)),
        additional_mass: Some(*mass),
        ..Default::default()
    })?;
    rigid::collider(world, body, geometry.clone(), FRICTION, 0.0)?;
    Ok(body)
}

fn build() -> Result<Box<dyn Scene>> {
    let mut world = RigidWorld::new()?;
    rigid::ground(&mut world, FRICTION)?;
    for (pose, half) in bin_walls() {
        let wall = rigid::fixed(&mut world, pose)?;
        let shape = ColliderGeometry::Cuboid { half_extents: half };
        rigid::collider(&mut world, wall, shape, FRICTION, 0.0)?;
    }
    let options = DecompositionOptions {
        resolution: 64,
        concavity: 0.01,
        max_parts: 16,
    };
    let mut shapes_out = Vec::new();
    let mut parts = Vec::new();
    for (mesh, color) in shapes() {
        let geometry = convex_decomposition(&mesh.vertices, &mesh.indices, options)?;
        let weigh = |geometry: ColliderGeometry| {
            let mut desc = ColliderDesc::new(geometry);
            desc.mass = ColliderMass::Density(DENSITY);
            collider_mass_properties(&desc)
        };
        let mass = weigh(ColliderGeometry::TriMesh(mesh.clone()))?;
        let mut planes = Vec::new();
        let mut volume = 0.0;
        if let ColliderGeometry::ConvexParts(pieces) = &geometry {
            for piece in pieces {
                volume += weigh(ColliderGeometry::ConvexHull(piece.clone()))?.mass;
                let hull = convex_hull(piece);
                let face = |f: &[u32; 3]| {
                    let p = f.map(|i| hull.vertices[i as usize]);
                    let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
                    (n, n.dot(p[0]))
                };
                planes.push(hull.faces.iter().map(face).collect());
            }
        }
        shapes_out.push(Shape {
            radius: mesh.vertices.iter().map(|v| v.length()).fold(0.0, f64::max),
            mesh,
            color,
            planes,
            excess: volume / mass.mass - 1.0,
        });
        parts.push((geometry, mass));
    }
    let scale = (0..COUNT)
        .map(|i| parts[i % parts.len()].1.mass * 9.81 * POUR)
        .sum();
    world.set_sleep_settings(Some(molla_solvers::rigid_world::SleepSettings {
        linear_speed: 0.01,
        angular_speed: 0.05,
        quiet_time: 0.4,
    }))?;
    Ok(Box::new(ConvexPile {
        world,
        shapes: shapes_out,
        bodies: Vec::new(),
        parts,
        waiting: scale,
        time: 0.0,
        frame: 0,
        overlap: 0.0,
        settled_overlap: 0.0,
        scale,
    }))
}

impl ConvexPile {
    fn pose(&self, i: usize) -> Transform {
        self.world
            .scene
            .body_pose(self.bodies[i].0)
            .unwrap_or(Transform::IDENTITY)
    }

    /// Deepest point of any solid inside a convex piece of another, over the vertices and edge
    /// midpoints of every surface.
    fn deepest_overlap(&self) -> f64 {
        let mut deepest = 0.0f64;
        for a in 0..self.bodies.len() {
            let (pose_a, shape_a) = (self.pose(a), &self.shapes[self.bodies[a].1]);
            for b in 0..self.bodies.len() {
                let (pose_b, shape_b) = (self.pose(b), &self.shapes[self.bodies[b].1]);
                let reach = shape_a.radius + shape_b.radius;
                if a == b || (pose_a.position - pose_b.position).length() > reach {
                    continue;
                }
                let local = pose_b.inverse().compose(&pose_a);
                let v = &shape_a.mesh.vertices;
                let mut probe = |p: Vec3| {
                    let p = local.transform_point(p);
                    for piece in &shape_b.planes {
                        let out = piece
                            .iter()
                            .map(|(n, d)| n.dot(p) - d)
                            .fold(f64::NEG_INFINITY, f64::max);
                        deepest = deepest.max(-out);
                    }
                };
                for t in &shape_a.mesh.indices {
                    let p = t.map(|i| v[i as usize]);
                    probe(p[0]);
                    probe((p[0] + p[1]) * 0.5);
                }
            }
        }
        deepest
    }

    fn fastest(&self) -> f64 {
        self.bodies
            .iter()
            .map(|&(b, _)| {
                self.world
                    .scene
                    .body_velocity(b)
                    .map_or(f64::NAN, |v| v.linear.length())
            })
            .fold(0.0, f64::max)
    }

    fn inside(&self) -> usize {
        (0..self.bodies.len())
            .filter(|&i| {
                let p = self.pose(i).position;
                p.x.abs() < BIN.x && p.z.abs() < BIN.z && p.y > 0.0
            })
            .count()
    }

    fn pieces(&self) -> usize {
        self.bodies
            .iter()
            .map(|&(_, k)| self.shapes[k].planes.len())
            .sum()
    }
}

impl Scene for ConvexPile {
    fn step(&mut self, dt: f64) -> Result<()> {
        let i = self.bodies.len();
        if i < COUNT && self.time >= i as f64 * INTERVAL {
            let body = pour(&mut self.world, &self.parts, i)?;
            self.bodies.push((body, i % self.shapes.len()));
            self.waiting -= rigid::energy(&self.world, &[body])?;
        }
        self.time += dt;
        for _ in 0..SUBSTEPS {
            self.world.step(dt / SUBSTEPS as f64)?;
        }
        self.frame += 1;
        if self.frame.is_multiple_of(3) {
            let now = self.deepest_overlap();
            self.overlap = self.overlap.max(now);
            self.settled_overlap = now;
        }
        Ok(())
    }

    fn draw(&self, canvas: &mut Canvas) {
        for (i, (pose, half)) in bin_walls().into_iter().enumerate() {
            if i != 3 {
                canvas.cuboid(pose, half, palette::SKY);
            }
        }
        let front = BIN.z + WALL;
        for y in [0.012, 2.0 * BIN.y - 0.012] {
            canvas.cylinder(
                Vec3::new(-BIN.x - WALL, y, front),
                Vec3::new(BIN.x + WALL, y, front),
                0.012,
                palette::STEEL,
            );
        }
        for (i, &(_, kind)) in self.bodies.iter().enumerate() {
            let (pose, shape) = (self.pose(i), &self.shapes[kind]);
            let color = palette::mix(shape.color, palette::IVORY, 0.25 * spread(i, 5.0));
            for t in &shape.mesh.indices {
                let p = t.map(|k| pose.transform_point(shape.mesh.vertices[k as usize]));
                let normal = (p[1] - p[0]).cross(p[2] - p[0]);
                canvas.triangles.push(crate::render::draw::Triangle {
                    p,
                    color,
                    material: 0.0,
                    surface: Some(crate::render::draw::Surface {
                        normals: [normal.normalize_or(Vec3::Y); 3],
                        uv: [[0.0; 2]; 3],
                    }),
                });
            }
        }
        canvas.text(format!(
            "{:2} solids of {:3} convex pieces",
            self.bodies.len(),
            self.pieces()
        ));
        canvas.text(format!("fastest solid    {:7.3} m/s", self.fastest()));
        canvas.text(format!(
            "deepest overlap  {:7.3} mm",
            self.settled_overlap * 1e3
        ));
    }

    fn rows(&self) -> Option<RowTotals> {
        Some(self.world.row_totals())
    }

    fn sample(&self) -> Result<Sample> {
        let mut low = POUR;
        for (i, &(_, kind)) in self.bodies.iter().enumerate() {
            let pose = self.pose(i);
            for &v in &self.shapes[kind].mesh.vertices {
                low = low.min(pose.transform_point(v).y - 2.0 * WALL);
            }
        }
        let bodies: Vec<_> = self.bodies.iter().map(|b| b.0).collect();
        Ok(Sample {
            finite: rigid::finite(&self.world),
            energy: Some(Energy {
                total: rigid::energy(&self.world, &bodies)? + self.waiting,
                scale: self.scale,
            }),
            clearance: Some(low),
        })
    }

    fn checks(&self) -> Vec<Check> {
        let excess = self
            .shapes
            .iter()
            .map(|s| s.excess.abs())
            .fold(0.0, f64::max);
        let fewest = self
            .shapes
            .iter()
            .map(|s| s.planes.len())
            .min()
            .unwrap_or(0);
        vec![
            Check::at_least("fewest convex pieces per solid", fewest as f64, 2.0, ""),
            Check::at_most("pieces' volume off the solid's", 100.0 * excess, 5.0, "%"),
            Check::at_least("solids in the bin", self.inside() as f64, COUNT as f64, ""),
            Check::at_most("deepest overlap in flight", self.overlap * 1e3, 5.0, "mm"),
            Check::at_most("overlap at the end", self.settled_overlap * 1e3, 1.0, "mm"),
            Check::at_most("fastest solid at the end", self.fastest(), 0.02, "m/s"),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_surfaces_are_closed() {
        for (mesh, _) in shapes() {
            let mut edges = std::collections::BTreeMap::new();
            for t in &mesh.indices {
                for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    *edges.entry((a, b)).or_insert(0) += 1;
                }
            }
            assert!(
                edges
                    .iter()
                    .all(|(&(a, b), &n)| { n == 1 && edges.get(&(b, a)) == Some(&1) })
            );
        }
    }
}
