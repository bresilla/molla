//! Cone, ellipsoid, plane, triangle and SDF colliders through the rigid
//! scene: mass properties, contacts and rays against analytic values.

use std::f64::consts::PI;

use molla_geometry::{
    CollisionPipeline, mass_properties::collider_mass_properties, raycast_cpu::cast_ray,
};
use molla_math::{Mat3, Transform, Vec3};
use molla_sim::runtime::{BodyDesc, ColliderDesc, ColliderGeometry, RigidScene};
use molla_sim::{ColliderMass, Contacts, SdfShape};

fn close(a: f64, b: f64, tolerance: f64, what: &str) {
    assert!((a - b).abs() <= tolerance, "{what}: {a} != {b}");
}

fn vector_close(a: Vec3, b: Vec3, tolerance: f64, what: &str) {
    assert!(a.distance(b) <= tolerance, "{what}: {a:?} != {b:?}");
}

fn diagonal(m: Mat3) -> Vec3 {
    Vec3::new(m.x_axis.x, m.y_axis.y, m.z_axis.z)
}

fn unit_mass(geometry: ColliderGeometry) -> molla_sim::MassProperties {
    let mut desc = ColliderDesc::new(geometry);
    desc.mass = ColliderMass::Density(1.0);
    collider_mass_properties(&desc).unwrap()
}

fn torus() -> SdfShape {
    SdfShape::Torus {
        major: 1.0,
        minor: 0.25,
    }
}

#[test]
fn new_kinds_have_analytic_mass_properties() {
    let (hh, r) = (0.5, 0.4);
    let cone = unit_mass(ColliderGeometry::Cone {
        half_height: hh,
        radius: r,
    });
    let h = 2.0 * hh;
    let m = PI * r * r * h / 3.0;
    close(cone.mass, m, 1e-12, "cone mass");
    vector_close(
        cone.local_com,
        Vec3::new(0.0, -hh / 2.0, 0.0),
        1e-12,
        "cone com",
    );
    let across = m * (3.0 * r * r / 20.0 + 3.0 * h * h / 80.0);
    vector_close(
        diagonal(cone.inertia),
        Vec3::new(across, 0.3 * m * r * r, across),
        1e-12,
        "cone inertia",
    );

    let axes = Vec3::new(1.0, 0.5, 2.0);
    let ellipsoid = unit_mass(ColliderGeometry::Ellipsoid { half_axes: axes });
    let m = 4.0 / 3.0 * PI * axes.x * axes.y * axes.z;
    close(ellipsoid.mass, m, 1e-12, "ellipsoid mass");
    vector_close(
        diagonal(ellipsoid.inertia),
        Vec3::new(4.25, 5.0, 1.25) * (m / 5.0),
        1e-12,
        "ellipsoid inertia",
    );

    let ring = unit_mass(ColliderGeometry::Sdf(torus()));
    let m = 2.0 * PI * PI * 0.25 * 0.25;
    close(ring.mass, m, 1e-12, "torus mass");
    let across = m * (0.5 + 0.625 * 0.0625);
    vector_close(
        diagonal(ring.inertia),
        Vec3::new(across, m * (1.0 + 0.75 * 0.0625), across),
        1e-12,
        "torus inertia",
    );
    let ball = unit_mass(ColliderGeometry::Sdf(SdfShape::Sphere { r: 0.5 }));
    close(ball.mass, 4.0 / 3.0 * PI * 0.125, 1e-12, "sdf sphere mass");

    let (major, minor, pitch, turns) = (1.0, 0.2, 0.5, 4.0);
    let thread = unit_mass(ColliderGeometry::Sdf(SdfShape::HelicalThread {
        major,
        minor,
        pitch,
        half_height: pitch * turns * 0.5,
    }));
    let volume = turns * 2.0 * PI * PI * major * minor * minor;
    close(thread.mass, volume, 0.02 * volume, "thread volume");

    for flat in [
        ColliderGeometry::Plane { normal: Vec3::Y },
        ColliderGeometry::Triangle {
            v0: Vec3::ZERO,
            v1: Vec3::Z,
            v2: Vec3::X,
        },
    ] {
        assert_eq!(unit_mass(flat).mass, 0.0);
    }
}

#[test]
fn degenerate_new_kinds_are_rejected() {
    let bad = [
        ColliderGeometry::Cone {
            half_height: f64::INFINITY,
            radius: 1.0,
        },
        ColliderGeometry::Ellipsoid {
            half_axes: Vec3::new(1.0, 0.0, 1.0),
        },
        ColliderGeometry::Plane { normal: Vec3::ZERO },
        ColliderGeometry::Triangle {
            v0: Vec3::ZERO,
            v1: Vec3::X,
            v2: Vec3::X * 2.0,
        },
        ColliderGeometry::Sdf(SdfShape::Torus {
            major: 0.2,
            minor: 0.5,
        }),
        ColliderGeometry::Sdf(SdfShape::Sphere { r: f64::NAN }),
    ];
    for geometry in bad {
        let mut scene = RigidScene::new().unwrap();
        let revision = scene.revision();
        assert!(
            scene
                .insert_collider(ColliderDesc::new(geometry.clone()))
                .is_err(),
            "{geometry:?}"
        );
        assert_eq!(scene.revision(), revision);
        assert!(collider_mass_properties(&ColliderDesc::new(geometry)).is_err());
    }
}

/// A ball of radius 0.5 whose centre sits at `center` over one fixed collider.
fn ball_contacts(geometry: ColliderGeometry, center: Vec3) -> Vec<(f64, Vec3)> {
    body_contacts(
        geometry,
        ColliderGeometry::Ball { radius: 0.5 },
        Transform::from_translation(center),
    )
}

/// Depths and normals between a fixed collider and a body collider at `pose`.
fn body_contacts(
    fixed: ColliderGeometry,
    moving: ColliderGeometry,
    pose: Transform,
) -> Vec<(f64, Vec3)> {
    let mut scene = RigidScene::new().unwrap();
    scene.insert_collider(ColliderDesc::new(fixed)).unwrap();
    let mut body = BodyDesc::default();
    body.params.pose = pose;
    let body = scene.insert_body(body).unwrap();
    let mut collider = ColliderDesc::new(moving);
    collider.parent = Some(body);
    scene.insert_collider(collider).unwrap();
    let mut contacts = Contacts::with_capacity(0);
    CollisionPipeline::new()
        .collide(scene.model(), scene.state(), &mut contacts)
        .unwrap();
    let n = contacts.count as usize;
    let depth = contacts.depth.host().unwrap()[..n].to_vec();
    let normal = contacts.normal.host().unwrap()[..n].to_vec();
    depth.into_iter().zip(normal).collect()
}

#[test]
fn new_kinds_collide_inside_the_rigid_scene() {
    let cases = [
        (
            "cone apex",
            ColliderGeometry::Cone {
                half_height: 0.5,
                radius: 0.5,
            },
            Vec3::Y * 0.9,
            Vec3::Y,
        ),
        (
            "ellipsoid",
            ColliderGeometry::Ellipsoid {
                half_axes: Vec3::new(1.0, 0.5, 2.0),
            },
            Vec3::Y * 0.9,
            Vec3::Y,
        ),
        (
            "plane",
            ColliderGeometry::Plane { normal: Vec3::Y },
            Vec3::Y * 0.4,
            Vec3::Y,
        ),
        (
            "triangle",
            ColliderGeometry::Triangle {
                v0: Vec3::new(-2.0, 0.0, -2.0),
                v1: Vec3::new(0.0, 0.0, 2.0),
                v2: Vec3::new(2.0, 0.0, -2.0),
            },
            Vec3::Y * 0.4,
            Vec3::Y,
        ),
        (
            "torus tube",
            ColliderGeometry::Sdf(torus()),
            Vec3::new(1.0, 0.65, 0.0),
            Vec3::Y,
        ),
    ];
    for (name, geometry, center, normal) in cases {
        let contacts = ball_contacts(geometry.clone(), center);
        assert!(!contacts.is_empty(), "{name}: no contact");
        let (depth, n) = contacts
            .iter()
            .copied()
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        close(depth, 0.1, 1e-6, name);
        vector_close(n, normal, 1e-6, name);
        assert!(
            ball_contacts(geometry, center + Vec3::Y * 0.2).is_empty(),
            "{name}: contact after lifting the ball clear"
        );
    }
}

/// A capsule lying along X over the torus ring, off its centre line: the
/// deepest points sit where the ring passes under the capsule axis, between
/// the axis samples.
#[test]
fn a_capsule_over_a_torus_finds_the_deepest_point_between_samples() {
    let capsule = ColliderGeometry::Capsule {
        half_height: 1.5,
        radius: 0.5,
    };
    let pose = Transform::new(
        Vec3::new(0.0, 0.65, 0.3),
        molla_math::Quat::from_rotation_z(std::f64::consts::FRAC_PI_2),
    );
    let contacts = body_contacts(ColliderGeometry::Sdf(torus()), capsule, pose);
    let (depth, normal) = contacts
        .iter()
        .copied()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .expect("capsule touches the torus");
    close(depth, 0.1, 1e-6, "deepest capsule contact");
    vector_close(normal, Vec3::Y, 1e-6, "deepest capsule normal");
}

fn hit(geometry: ColliderGeometry, origin: Vec3, direction: Vec3) -> Option<(f64, Vec3)> {
    let mut scene = RigidScene::new().unwrap();
    scene.insert_collider(ColliderDesc::new(geometry)).unwrap();
    cast_ray(&scene, origin, direction, 10.0)
        .unwrap()
        .map(|h| (h.distance, h.normal))
}

#[test]
fn rays_hit_new_kinds_at_their_analytic_surfaces() {
    let cone = ColliderGeometry::Cone {
        half_height: 0.5,
        radius: 0.5,
    };
    let ellipsoid = ColliderGeometry::Ellipsoid {
        half_axes: Vec3::new(1.0, 0.5, 2.0),
    };
    let plane = ColliderGeometry::Plane { normal: Vec3::Y };
    let triangle = ColliderGeometry::Triangle {
        v0: Vec3::new(-1.0, 0.0, -1.0),
        v1: Vec3::new(0.0, 0.0, 1.0),
        v2: Vec3::new(1.0, 0.0, -1.0),
    };
    let ring = ColliderGeometry::Sdf(torus());
    let diagonal = Vec3::new(1.0, -1.0, 0.0).normalize();
    let cases = [
        (
            "cone side",
            cone.clone(),
            -Vec3::X * 3.0,
            Vec3::X,
            2.75,
            Vec3::new(-1.0, 0.5, 0.0).normalize(),
        ),
        (
            "cone base",
            cone.clone(),
            -Vec3::Y * 3.0,
            Vec3::Y,
            2.5,
            -Vec3::Y,
        ),
        (
            "cone top",
            cone,
            Vec3::new(0.1, 3.0, 0.0),
            -Vec3::Y,
            2.7,
            Vec3::new(1.0, 0.5, 0.0).normalize(),
        ),
        (
            "ellipsoid",
            ellipsoid,
            Vec3::new(-3.0, 0.3, 0.0),
            Vec3::X,
            2.2,
            Vec3::new(-0.8, 1.2, 0.0).normalize(),
        ),
        (
            "plane",
            plane.clone(),
            Vec3::Y * 2.0,
            diagonal,
            2.0 * 2f64.sqrt(),
            Vec3::Y,
        ),
        (
            "triangle top",
            triangle.clone(),
            Vec3::Y * 2.0,
            -Vec3::Y,
            2.0,
            Vec3::Y,
        ),
        (
            "triangle bottom",
            triangle.clone(),
            -Vec3::Y * 2.0,
            Vec3::Y,
            2.0,
            -Vec3::Y,
        ),
        (
            "torus side",
            ring.clone(),
            -Vec3::X * 3.0,
            Vec3::X,
            1.75,
            -Vec3::X,
        ),
        (
            "torus top",
            ring.clone(),
            Vec3::new(1.0, 3.0, 0.0),
            -Vec3::Y,
            2.75,
            Vec3::Y,
        ),
    ];
    for (name, geometry, origin, direction, distance, normal) in cases {
        let (t, n) = hit(geometry, origin, direction).unwrap_or_else(|| panic!("{name}: miss"));
        close(t, distance, 1e-8, name);
        vector_close(n, normal, 1e-6, name);
    }
    assert!(
        hit(ring.clone(), Vec3::Y * 3.0, -Vec3::Y).is_none(),
        "ray through the torus hole"
    );
    assert!(
        hit(plane.clone(), Vec3::Y, Vec3::X).is_none(),
        "ray along the plane"
    );
    assert_eq!(
        hit(plane, -Vec3::Y, Vec3::X).unwrap().0,
        0.0,
        "origin under the plane"
    );
    assert!(
        hit(triangle, Vec3::new(2.0, 1.0, 0.0), -Vec3::Y).is_none(),
        "ray beside the triangle"
    );
    assert_eq!(
        hit(ring, Vec3::X, Vec3::Y).unwrap().0,
        0.0,
        "origin inside the tube"
    );
}
