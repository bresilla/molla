use super::draw::{Surface, Triangle};
use crate::harness::look::palette;
use eframe::egui::Color32;
use molla_math::{Quat, Transform, Vec3};
use molla_solvers::airflow::Quadrotor;
use std::f64::consts::{PI, TAU};

const CANOPY: Color32 = palette::IVORY;
const MOTOR: Color32 = palette::GRAPHITE;
const BLADE: Color32 = Color32::from_rgb(84, 92, 106);
const TIP: Color32 = palette::AMBER;
const LENS: Color32 = Color32::from_rgb(20, 22, 28);

/// Unit position of rotor `i` in the body frame (Z up): rotors sit at (+-1, +-1).
fn hub(i: usize) -> Vec3 {
    Vec3::new(
        if i < 2 { -1.0 } else { 1.0 },
        if i.is_multiple_of(2) { -1.0 } else { 1.0 },
        0.0,
    )
}

/// Triangles in a body frame, mapped to the world by `pose`.
struct Body {
    pose: Transform,
    out: Vec<Triangle>,
}

impl Body {
    /// One smooth triangle wound to face away from `inside`.
    fn face(&mut self, mut p: [Vec3; 3], mut n: [Vec3; 3], inside: Vec3, color: Color32) {
        if (p[1] - p[0]).cross(p[2] - p[0]).dot(p[0] - inside) < 0.0 {
            p.swap(1, 2);
            n.swap(1, 2);
        }
        self.out.push(Triangle {
            p: p.map(|v| self.pose.transform_point(v)),
            color,
            material: 0.0,
            surface: Some(Surface {
                normals: n.map(|v| self.pose.rotation * v),
                uv: [[0.0; 2]; 3],
            }),
        });
    }

    fn ellipsoid(&mut self, centre: Vec3, radii: Vec3, color: Color32) {
        let (rings, segments) = (10, 20);
        let point = |r: usize, s: usize| {
            let (lat, lon) = (
                PI * r as f64 / rings as f64,
                TAU * s as f64 / segments as f64,
            );
            let unit = Vec3::new(lat.sin() * lon.cos(), lat.sin() * lon.sin(), lat.cos());
            (centre + unit * radii, (unit / radii).normalize())
        };
        for r in 0..rings {
            for s in 0..segments {
                let [a, b, c, d] = [
                    point(r, s),
                    point(r + 1, s),
                    point(r + 1, s + 1),
                    point(r, s + 1),
                ];
                self.face([a.0, b.0, c.0], [a.1, b.1, c.1], centre, color);
                self.face([a.0, c.0, d.0], [a.1, c.1, d.1], centre, color);
            }
        }
    }

    fn cylinder(&mut self, a: Vec3, b: Vec3, radius: f64, color: Color32) {
        let axis = (b - a).normalize();
        let helper = if axis.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let u = axis.cross(helper).normalize();
        let v = axis.cross(u);
        let centre = (a + b) * 0.5;
        let segments = 14;
        let ring = |j: usize| {
            let t = TAU * j as f64 / segments as f64;
            u * t.cos() + v * t.sin()
        };
        for j in 0..segments {
            let (p, q) = (ring(j), ring(j + 1));
            let (pa, pb, qa, qb) = (
                a + p * radius,
                b + p * radius,
                a + q * radius,
                b + q * radius,
            );
            self.face([pa, pb, qb], [p, p, q], centre, color);
            self.face([pa, qb, qa], [p, q, q], centre, color);
            self.face([a, pa, qa], [-axis; 3], centre, color);
            self.face([b, pb, qb], [axis; 3], centre, color);
        }
    }

    /// Flat two-sided ring about the vertical axis through `centre`.
    fn band(&mut self, centre: Vec3, (inner, outer): (f64, f64), color: Color32) {
        let segments = 28;
        let ring = |j: usize| {
            let t = TAU * j as f64 / segments as f64;
            Vec3::new(t.cos(), t.sin(), 0.0)
        };
        for j in 0..segments {
            let (p, q) = (ring(j), ring(j + 1));
            let quad = [p * inner, p * outer, q * outer, q * inner].map(|v| centre + v);
            for normal in [Vec3::Z, -Vec3::Z] {
                let inside = centre - normal;
                self.face([quad[0], quad[1], quad[2]], [normal; 3], inside, color);
                self.face([quad[0], quad[2], quad[3]], [normal; 3], inside, color);
            }
        }
    }

    /// Rotor in flight: see-through rings about `top` in place of its blades.
    fn spinning(&mut self, top: Vec3, rotor: f64, shell: Color32) {
        let light = palette::mix(shell, palette::IVORY, 0.3);
        for ((inner, outer), color) in [
            ((0.3, 0.5), light),
            ((0.6, 0.78), light),
            ((0.88, 1.0), shell),
        ] {
            self.band(top, (inner * rotor, outer * rotor), color);
        }
    }

    /// Flat two-sided blade from `root` to `tip` radius about `centre`, along `direction`.
    fn blade(&mut self, centre: Vec3, direction: Vec3, (root, tip): (f64, f64), chord: f64) {
        let side = Vec3::Z.cross(direction);
        let steps = 6;
        for k in 0..steps {
            let [s0, s1] = [k, k + 1].map(|i| root + (tip - root) * i as f64 / steps as f64);
            let width = |s: f64| chord * (1.0 - 0.45 * (s - root) / (tip - root));
            let corner = |s: f64, w: f64| centre + direction * s + side * w;
            let quad = [
                corner(s0, -0.5 * width(s0)),
                corner(s1, -0.5 * width(s1)),
                corner(s1, 0.5 * width(s1)),
                corner(s0, 0.5 * width(s0)),
            ];
            let color = if k == steps - 1 { TIP } else { BLADE };
            for normal in [Vec3::Z, -Vec3::Z] {
                let inside = centre - normal;
                self.face([quad[0], quad[1], quad[2]], [normal; 3], inside, color);
                self.face([quad[0], quad[2], quad[3]], [normal; 3], inside, color);
            }
        }
    }
}

/// Procedural quadrotor at the drone's pose: shell and front arms in `shell`, light rear arms and
/// canopy, motors, skids, camera and two-blade rotors turned to each propeller's phase.
pub fn mesh(drone: &Quadrotor, shell: Color32) -> Vec<Triangle> {
    let phases = drone
        .propellers
        .map(|id| drone.world.devices.propellers.reading(id).unwrap().phase);
    airframe(
        drone.pose().unwrap(),
        drone.config.arm,
        drone.config.rotor_radius,
        Some(phases),
        shell,
    )
}

/// The same quadrotor in flight, its rotors drawn as see-through rings.
pub fn flying(drone: &Quadrotor, shell: Color32) -> Vec<Triangle> {
    airframe(
        drone.pose().unwrap(),
        drone.config.arm,
        drone.config.rotor_radius,
        None,
        shell,
    )
}

/// The same quadrotor at any pose and size, its blades turned to `phases` or in flight.
fn airframe(
    pose: Transform,
    arm: f64,
    rotor: f64,
    phases: Option<[f64; 4]>,
    shell: Color32,
) -> Vec<Triangle> {
    let mut body = Body {
        pose,
        out: Vec::new(),
    };
    let at = |x: f64, y: f64, z: f64| Vec3::new(x, y, z) * arm;
    body.ellipsoid(Vec3::ZERO, at(0.46, 0.27, 0.14), shell);
    body.ellipsoid(at(-0.04, 0.0, 0.09), at(0.30, 0.18, 0.07), CANOPY);
    body.ellipsoid(at(0.44, 0.0, -0.07), Vec3::splat(0.06 * arm), LENS);
    for side in [-1.0, 1.0] {
        body.cylinder(
            at(-0.38, 0.2 * side, -0.26),
            at(0.38, 0.2 * side, -0.26),
            0.02 * arm,
            MOTOR,
        );
        for x in [-0.22, 0.22] {
            body.cylinder(
                at(x, 0.12 * side, -0.08),
                at(x, 0.2 * side, -0.26),
                0.018 * arm,
                MOTOR,
            );
        }
    }
    for i in 0..4 {
        let centre = hub(i) * arm;
        let root = Vec3::new(0.28 * hub(i).x, 0.14 * hub(i).y, 0.0) * arm;
        let paint = if hub(i).x > 0.0 { shell } else { CANOPY };
        body.cylinder(root, centre, 0.045 * arm, paint);
        body.cylinder(
            centre - at(0.0, 0.0, 0.07),
            centre + at(0.0, 0.0, 0.06),
            0.085 * arm,
            MOTOR,
        );
        let top = centre + at(0.0, 0.0, 0.075);
        let Some(phases) = phases else {
            body.spinning(top, rotor, shell);
            continue;
        };
        let spin = Quat::from_rotation_z(phases[i]);
        for blade in [Vec3::X, -Vec3::X] {
            body.blade(top, spin * blade, (0.06 * rotor, rotor), 0.11 * rotor);
        }
    }
    body.out
}

/// Quadrotor drawn to be seen from afar: a thick body, and rotor disks as see-through rings.
pub fn beacon(pose: Transform, arm: f64, rotor: f64, shell: Color32) -> Vec<Triangle> {
    let mut body = Body {
        pose,
        out: Vec::new(),
    };
    let at = |x: f64, y: f64, z: f64| Vec3::new(x, y, z) * arm;
    body.ellipsoid(Vec3::ZERO, at(0.62, 0.5, 0.32), shell);
    body.ellipsoid(at(0.0, 0.0, 0.2), at(0.34, 0.27, 0.18), CANOPY);
    for hub in (0..4).map(hub) {
        let centre = hub * arm;
        let top = centre + at(0.0, 0.0, 0.12);
        body.cylinder(centre * 0.3, centre, 0.085 * arm, shell);
        body.cylinder(centre - at(0.0, 0.0, 0.08), top, 0.12 * arm, MOTOR);
        body.spinning(top, rotor, shell);
    }
    body.out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_drone_is_finite_unit_normal_and_sized_by_its_config() {
        let drone = Quadrotor::new(Vec3::Y * 3.0, Default::default()).unwrap();
        let pose = drone.pose().unwrap();
        let triangles = mesh(&drone, palette::CORAL);
        assert!(triangles.len() > 1000);
        let reach = drone.config.arm * std::f64::consts::SQRT_2 + drone.config.rotor_radius;
        let local: Vec<_> = triangles
            .iter()
            .flat_map(|t| t.p)
            .map(|p| pose.inverse_transform_point(p))
            .collect();
        assert!(local.iter().all(|p| p.is_finite()));
        let radial = local.iter().map(|p| p.x.hypot(p.y)).fold(0.0, f64::max);
        assert!(radial <= reach * 1.001, "{radial} vs {reach}");
        let (arm, rotor) = (drone.config.arm, drone.config.rotor_radius);
        let tip = triangles
            .iter()
            .filter(|t| t.color == TIP)
            .flat_map(|t| t.p)
            .map(|p| {
                let p = pose.inverse_transform_point(p);
                (0..4)
                    .map(|i| (p - hub(i) * arm).truncate().length())
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0.0, f64::max);
        assert!(tip >= rotor && tip < 1.001 * rotor, "{tip} vs {rotor}");
        assert!(local.iter().all(|p| p.z.abs() < 0.4 * drone.config.arm));
        assert!(triangles.iter().all(|t| {
            let n = t.surface.unwrap().normals;
            n.iter()
                .all(|n| n.is_finite() && (n.length() - 1.0).abs() < 1e-9)
        }));
        let normal = |t: &Triangle| (t.p[1] - t.p[0]).cross(t.p[2] - t.p[0]);
        let outward = triangles
            .iter()
            .filter(|t| normal(t).length() > 1e-12)
            .filter(|t| normal(t).dot(t.surface.unwrap().normals[0]) > 0.0)
            .count();
        assert!(outward * 10 > triangles.len() * 9);
    }

    #[test]
    fn a_flying_drone_shows_rings_in_place_of_its_blades() {
        let drone = Quadrotor::new(Vec3::Y * 3.0, Default::default()).unwrap();
        let (still, flying) = (mesh(&drone, palette::CORAL), flying(&drone, palette::CORAL));
        let blades = |t: &&Triangle| t.color == TIP || t.color == BLADE;
        assert!(still.iter().any(|t| blades(&t)));
        assert!(!flying.iter().any(|t| blades(&t)));
        let pose = drone.pose().unwrap();
        let reach = drone.config.arm * std::f64::consts::SQRT_2 + drone.config.rotor_radius;
        let radial = flying
            .iter()
            .flat_map(|t| t.p)
            .map(|p| pose.inverse_transform_point(p).truncate().length())
            .fold(0.0, f64::max);
        assert!(
            radial > 0.99 * reach && radial < 1.001 * reach,
            "{radial} vs {reach}"
        );
    }

    #[test]
    fn rotor_blades_follow_the_propeller_phase() {
        let mut drone = Quadrotor::new(Vec3::Y * 3.0, Default::default()).unwrap();
        let tips = |drone: &Quadrotor| -> Vec<Vec3> {
            mesh(drone, palette::CORAL)
                .iter()
                .filter(|t| t.color == TIP)
                .flat_map(|t| t.p)
                .collect()
        };
        let before = tips(&drone);
        for _ in 0..30 {
            drone.hold(Vec3::Y * 3.0, 1.0).unwrap();
            drone.step(1.0 / 240.0, Vec3::ZERO).unwrap();
        }
        let after = tips(&drone);
        assert_eq!(before.len(), after.len());
        assert!(
            before
                .iter()
                .zip(&after)
                .any(|(a, b)| a.distance(*b) > 1e-3)
        );
    }
}
