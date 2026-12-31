struct Camera {
    eye: vec4<f32>, right: vec4<f32>, up: vec4<f32>, forward: vec4<f32>, projection: vec4<f32>,
    light: vec4<f32>, occluded: f32, shadow_depth: f32, distance: f32, sun: vec4<f32>, viewport: vec4<f32>,
}
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var depths: texture_depth_2d;
@group(0) @binding(2) var noisy: texture_2d<f32>;

@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i&1u)*4.0-1.0,f32(i>>1u)*4.0-1.0,0.0,1.0);
}
fn clamped(at: vec2<i32>) -> vec2<i32> {
    return clamp(at,vec2<i32>(0),vec2<i32>(textureDimensions(depths))-1);
}
// Camera-space point of a depth texel: x right, y up, z towards the scene.
fn point(at: vec2<i32>) -> vec3<f32> {
    let q = clamped(at);
    let depth = 5.0/(100.0-99.95*textureLoad(depths,q,0));
    let uv = (vec2<f32>(q)+0.5)/vec2<f32>(textureDimensions(depths));
    return vec3<f32>((uv.x*2.0-1.0)/camera.projection.x,(1.0-uv.y*2.0)/camera.projection.z,1.0)*depth;
}
fn dither(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189*fract(dot(pixel,vec2<f32>(0.06711056,0.00583715))));
}
const SLICES: i32 = 3;
const STEPS: i32 = 5;
// Horizon-based ambient visibility with the cosine-weighted arc integral of Jimenez et al. 2016.
@fragment fn occlude(@builtin(position) position: vec4<f32>) -> @location(0) vec2<f32> {
    let at = vec2<i32>(position.xy);
    let p = point(at);
    if textureLoad(depths,at,0) >= 1.0 { return vec2<f32>(1.0,p.z); }
    let l = p-point(at-vec2<i32>(1,0)); let r = point(at+vec2<i32>(1,0))-p;
    let t = p-point(at-vec2<i32>(0,1)); let b = point(at+vec2<i32>(0,1))-p;
    let last = vec2<i32>(textureDimensions(depths))-1;
    let dx = select(r,l,at.x == last.x || (at.x > 0 && abs(l.z) < abs(r.z)));
    let dy = select(b,t,at.y == last.y || (at.y > 0 && abs(t.z) < abs(b.z)));
    var n = normalize(cross(dx,dy));
    let view = -normalize(p);
    if dot(n,view) < 0.0 { n = -n; }
    let height = f32(textureDimensions(depths).y);
    let radius = 0.11*camera.distance;
    let reach = clamp(radius*0.5*camera.projection.z*height/p.z,6.0,0.16*height);
    let turn = dither(position.xy); let shift = dither(position.yx+vec2<f32>(37.0,17.0));
    var visibility = 0.0;
    for (var s = 0; s < SLICES; s++) {
        let phi = 3.14159265*(f32(s)+turn)/f32(SLICES);
        let direction = vec2<f32>(cos(phi),sin(phi));
        let along = vec3<f32>(direction.x,-direction.y,0.0);
        let tangent = along-view*dot(along,view);
        let axis = normalize(cross(along,view));
        let flat_normal = n-axis*dot(n,axis);
        let weight = length(flat_normal);
        let tilt = sign(dot(tangent,flat_normal))*acos(clamp(dot(flat_normal,view)/max(weight,1e-4),-1.0,1.0));
        var horizon = vec2<f32>(cos(tilt+1.5707963),cos(tilt-1.5707963));
        for (var k = 0; k < STEPS; k++) {
            let u = (f32(k)+shift)/f32(STEPS);
            let offset = direction*max(u*u*reach,f32(k)+1.0);
            for (var side = 0; side < 2; side++) {
                let hit = point(at+vec2<i32>(round(select(-offset,offset,side == 0))));
                let delta = hit-p; let span = length(delta);
                let falloff = clamp(1.0-span*span/(radius*radius),0.0,1.0);
                let low = cos(tilt+select(-1.5707963,1.5707963,side == 0));
                let c = mix(low,dot(delta,view)/max(span,1e-6),falloff);
                if side == 0 { horizon.x = max(horizon.x,c); } else { horizon.y = max(horizon.y,c); }
            }
        }
        let h1 = -acos(clamp(horizon.y,-1.0,1.0)); let h2 = acos(clamp(horizon.x,-1.0,1.0));
        let arc = (cos(tilt)+2.0*h1*sin(tilt)-cos(2.0*h1-tilt)+cos(tilt)+2.0*h2*sin(tilt)-cos(2.0*h2-tilt))*0.25;
        visibility += weight*arc;
    }
    return vec2<f32>(clamp(visibility/f32(SLICES),0.03,1.0),p.z);
}
// Depth-aware 5x5 average of the noisy visibility.
@fragment fn smooth_over(@builtin(position) position: vec4<f32>) -> @location(0) vec2<f32> {
    let at = vec2<i32>(position.xy);
    let last = vec2<i32>(textureDimensions(noisy))-1;
    let centre = textureLoad(noisy,at,0).rg;
    let gx = abs(textureLoad(noisy,min(at+vec2<i32>(1,0),last),0).g-textureLoad(noisy,max(at-vec2<i32>(1,0),vec2<i32>(0)),0).g);
    let gy = abs(textureLoad(noisy,min(at+vec2<i32>(0,1),last),0).g-textureLoad(noisy,max(at-vec2<i32>(0,1),vec2<i32>(0)),0).g);
    let tolerance = 0.004*centre.g+min(gx+gy,0.05*centre.g);
    var sum = 0.0; var total = 0.0;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let q = textureLoad(noisy,clamp(at+vec2<i32>(x,y),vec2<i32>(0),last),0).rg;
            let w = max(1.0-abs(q.g-centre.g)/tolerance*0.5,0.0);
            sum += w*q.r; total += w;
        }
    }
    return vec2<f32>(sum/max(total,1e-5),centre.g);
}
