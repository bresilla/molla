// Camera ray generation: one thread per pixel x camera, writing `ray_origin` and
// `ray_direction` of size `camera_count * height * width`, camera-major, row-major pixels.
// Output linear index = `c * (width * height) + y * width + x`.
//
// Projection: intrinsics `fx, fy, cx, cy` in pixels with lens model 0 pinhole,
// 1 Brown-Conrady (k1, k2, p1, p2, k3), 2 Kannala-Brandt fisheye (k1, k2, k3, k4) or
// 3 orthographic, with `fx, fy` in pixels per metre and rays along -Z from the plane z = 0.
// Thin-lens depth of field when `lens_radius > 0`, aiming every aperture sample at the
// point on the focal plane `focal_distance` along the optical axis.
//
// Camera-local frame: +X right, +Y up, looking down -Z; image rows run downwards.
// Camera pose position w carries the camera world plus one into every ray origin w.
//
// Moving cameras: row `y` of a sample exposes at `time + y * line_time` (s), when the camera
// sits at its pose moved by its linear velocity and turned by its world angular velocity
// about the camera origin; velocities are two vec4 entries per camera in `camera_motion`.

struct Transform {
    position: vec4<f32>,
    rotation: vec4<f32>,
};

struct Uniforms {
    width:           u32,
    height:          u32,
    camera_count:    u32,
    lens:            u32,

    intrinsics:      vec4<f32>,
    coeffs_a:        vec4<f32>,
    coeffs_b:        vec4<f32>,

    near:            f32,
    lens_radius:     f32,
    focal_distance:  f32,
    line_time:       f32,

    aperture_offset: vec2<f32>,
    time:            f32,
    moving:          u32,
};

@group(0) @binding(0) var<storage, read>       camera_pose:   array<Transform>;
@group(0) @binding(1) var<storage, read_write> ray_origin:    array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ray_direction: array<vec4<f32>>;
@group(0) @binding(3) var<uniform>             uniforms:      Uniforms;
@group(0) @binding(4) var<storage, read>       camera_motion: array<vec4<f32>>;

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qv = q.xyz;
    let t = 2.0 * cross(qv, v);
    return v + q.w * t + cross(qv, t);
}

// Rotation of `v` by the rotation vector `w` (Rodrigues).
fn turn(w: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let angle = length(w);
    if (angle == 0.0) { return v; }
    let k = w / angle;
    let c = cos(angle);
    return v * c + cross(k, v) * sin(angle) + k * dot(k, v) * (1.0 - c);
}

// Unit camera-local direction seen at image point `pixel`.
fn unproject(pixel: vec2<f32>) -> vec3<f32> {
    let k = uniforms.intrinsics;
    let d = (pixel - k.zw) / k.xy;
    var image = vec3<f32>(d, 1.0);
    if (uniforms.lens == 1u) {
        let c = uniforms.coeffs_a;
        let k3 = uniforms.coeffs_b.x;
        var p = d;
        for (var i = 0u; i < 20u; i += 1u) {
            let r2 = dot(p, p);
            let radial = 1.0 + r2 * (c.x + r2 * (c.y + r2 * k3));
            let dx = 2.0 * c.z * p.x * p.y + c.w * (r2 + 2.0 * p.x * p.x);
            let dy = c.z * (r2 + 2.0 * p.y * p.y) + 2.0 * c.w * p.x * p.y;
            p = (d - vec2<f32>(dx, dy)) / radial;
        }
        image = vec3<f32>(p, 1.0);
    } else if (uniforms.lens == 2u) {
        let c = uniforms.coeffs_a;
        let theta_d = length(d);
        var theta = theta_d;
        for (var i = 0u; i < 10u; i += 1u) {
            let t2 = theta * theta;
            let f = theta * (1.0 + t2 * (c.x + t2 * (c.y + t2 * (c.z + t2 * c.w)))) - theta_d;
            let df = 1.0 + t2 * (3.0 * c.x + t2 * (5.0 * c.y + t2 * (7.0 * c.z + t2 * 9.0 * c.w)));
            theta -= f / df;
        }
        image = vec3<f32>(0.0, 0.0, 1.0);
        if (theta_d > 0.0) {
            image = vec3<f32>(d * (sin(theta) / theta_d), cos(theta));
        }
    }
    let n = normalize(image);
    return vec3<f32>(n.x, -n.y, -n.z);
}

@compute @workgroup_size(8, 8, 1)
fn generate_rays(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;
    let cam = gid.z;
    if (px >= uniforms.width || py >= uniforms.height || cam >= uniforms.camera_count) {
        return;
    }

    let pose = camera_pose[cam];
    var position = pose.position.xyz;
    var spin = vec3<f32>(0.0);
    if (uniforms.moving != 0u) {
        let t = uniforms.time + f32(py) * uniforms.line_time;
        position += camera_motion[2u * cam].xyz * t;
        spin = camera_motion[2u * cam + 1u].xyz * t;
    }
    let pixels_per_cam = uniforms.width * uniforms.height;
    let idx = cam * pixels_per_cam + py * uniforms.width + px;
    let pixel = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);

    if (uniforms.lens == 3u) {
        // Orthographic: parallel rays from the image plane through the camera origin.
        let k = uniforms.intrinsics;
        let d = (pixel - k.zw) / k.xy;
        let offset = turn(spin, quat_rotate(pose.rotation, vec3<f32>(d.x, -d.y, 0.0)));
        ray_origin[idx]    = vec4<f32>(position + offset, pose.position.w);
        ray_direction[idx] = vec4<f32>(turn(spin, quat_rotate(pose.rotation, vec3<f32>(0.0, 0.0, -1.0))), 0.0);
        return;
    }

    let dir_local = unproject(pixel);
    if (uniforms.lens_radius > 0.0 && uniforms.focal_distance > 0.0) {
        // Thin lens: aperture-offset origin aimed at the focal-plane point of the pinhole ray.
        let t_focal = uniforms.focal_distance / max(-dir_local.z, 1.0e-6);
        let focal_point_local = dir_local * t_focal;
        let lens_offset_local = vec3<f32>(
            uniforms.aperture_offset.x * uniforms.lens_radius,
            uniforms.aperture_offset.y * uniforms.lens_radius,
            0.0,
        );
        let jittered_dir_local = normalize(focal_point_local - lens_offset_local);
        let jittered_dir_world = turn(spin, quat_rotate(pose.rotation, jittered_dir_local));
        let lens_offset_world = turn(spin, quat_rotate(pose.rotation, lens_offset_local));
        ray_origin[idx]    = vec4<f32>(position + lens_offset_world, pose.position.w);
        ray_direction[idx] = vec4<f32>(jittered_dir_world, 0.0);
    } else {
        ray_origin[idx]    = vec4<f32>(position, pose.position.w);
        ray_direction[idx] = vec4<f32>(turn(spin, quat_rotate(pose.rotation, dir_local)), 0.0);
    }
}
