struct Camera {
    eye: vec4<f32>, right: vec4<f32>, up: vec4<f32>, forward: vec4<f32>, projection: vec4<f32>,
    // Shadow map centre (xyz) and half width (w), in metres.
    light: vec4<f32>,
    // Stage kind, half depth of the shadow map (m), camera distance (m), occlusion on or off.
    stage: vec4<f32>,
    // Direction towards the key light.
    sun: vec4<f32>,
    // Viewport origin and size in framebuffer pixels.
    viewport: vec4<f32>,
    // Tile size (m) and the drawn position of the world origin the tiles are fixed to.
    tiles: vec4<f32>,
}
const SPACE: f32 = 1.0;
@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var shadows: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var albedo: texture_2d_array<f32>;
@group(0) @binding(4) var material_sampler: sampler;
@group(0) @binding(5) var leaf_albedo: texture_2d_array<f32>;
@group(0) @binding(6) var leaf_normals: texture_2d_array<f32>;
@group(0) @binding(7) var bark_albedo: texture_2d_array<f32>;
@group(0) @binding(8) var bark_normals: texture_2d_array<f32>;
@group(0) @binding(9) var leaf_sampler: sampler;
@group(0) @binding(10) var bark_sampler: sampler;
@group(0) @binding(11) var occlusion: texture_2d<f32>;
struct Vertex { @location(0) position: vec3<f32>, @location(1) normal: vec3<f32>, @location(2) color: vec4<f32>, @location(3) uv: vec2<f32> }
struct Surface { @builtin(position) position: vec4<f32>, @location(0) world: vec3<f32>, @location(1) normal: vec3<f32>, @location(2) color: vec4<f32>, @location(4) uv: vec2<f32>, @location(5) @interpolate(flat) material: f32 }
fn light_axes() -> mat3x3<f32> {
    let right = normalize(cross(vec3<f32>(0.0,1.0,0.0),camera.sun.xyz));
    return mat3x3<f32>(right,cross(camera.sun.xyz,right),camera.sun.xyz);
}
fn light_position(p: vec3<f32>) -> vec3<f32> {
    let q = (p-camera.light.xyz)*light_axes();
    return vec3<f32>(q.xy/camera.light.w,0.5-0.5*q.z/camera.stage.y);
}
@vertex fn shadow_vertex(v: Vertex) -> @builtin(position) vec4<f32> { return vec4<f32>(light_position(v.position),1.0); }
fn clip_position(world: vec3<f32>) -> vec4<f32> {
    let delta = world-camera.eye.xyz; let depth = -dot(delta,camera.forward.xyz);
    return vec4<f32>(dot(delta,camera.right.xyz)*camera.projection.x,dot(delta,camera.up.xyz)*2.5,
        (100.0*depth-5.0)/99.95,depth);
}
@vertex fn depth_vertex(v: Vertex) -> @builtin(position) vec4<f32> { return clip_position(v.position); }
fn project(world: vec3<f32>, normal: vec3<f32>, color: vec4<f32>, uv: vec2<f32>) -> Surface {
    var out: Surface;
    out.position = clip_position(world);
    out.world = world; out.normal = normal; out.color = color;
    out.uv = uv; out.material = color.a;
    return out;
}
@vertex fn vertex(v: Vertex) -> Surface { return project(v.position,v.normal,v.color,v.uv); }
// Canonical leaf vertex: blade fraction t, lateral offset x (blade lengths), face ±1,
// kind 0 blade / 1–3 petiole corners. Instances carry one leaf's pose and look.
struct LeafVertex { @location(0) shape: vec4<f32> }
struct LeafInstance {
    @location(1) center_length: vec4<f32>,
    @location(2) direction_code: vec4<f32>,
    @location(3) normal_flags: vec4<f32>,
    @location(4) anchor_bulge: vec4<f32>,
    @location(5) tint_span: vec4<f32>,
}
const LEAF_MIRROR: u32 = 1u;
const LEAF_DROOP: u32 = 2u;
const LEAF_CAMBER: u32 = 4u;
const LEAF_PLATE: u32 = 8u;
const LEAF_PETIOLE: u32 = 16u;
// World position and unit normal (towards the instance normal) of a canonical leaf vertex.
fn leaf_geometry(v: LeafVertex, i: LeafInstance) -> array<vec3<f32>,2> {
    let d = i.direction_code.xyz; let n = i.normal_flags.xyz; let s = normalize(cross(d,n));
    let length = i.center_length.w; let center = i.center_length.xyz;
    let flags = u32(i.normal_flags.w+0.5);
    let t = v.shape.x; let x = v.shape.y; let kind = u32(v.shape.w+0.5);
    let base = center-d*(0.5*length);
    if kind > 0u {
        var corner = base;
        if (flags & LEAF_PETIOLE) != 0u && kind < 3u {
            corner = i.anchor_bulge.xyz+s*select(0.0007,-0.0007,kind == 1u);
        }
        return array<vec3<f32>,2>(corner,n*v.shape.z);
    }
    var world: vec3<f32>; var along: vec3<f32>; var across: vec3<f32>;
    if (flags & LEAF_PLATE) != 0u {
        let width = i.tint_span.w; let bulge = i.anchor_bulge.w;
        let u = t-0.5; let z = x*length/width;
        world = center+d*(u*length)+s*(x*length)+n*(bulge*(4.0*u*u+4.0*z*z-0.5));
        along = d*length+n*(8.0*bulge*u);
        across = s*length+n*(8.0*bulge*z*length/width);
    } else {
        let droop = (flags & LEAF_DROOP) != 0u; let camber = (flags & LEAF_CAMBER) != 0u;
        let height = select(0.0,0.48*x*x,camber)-select(0.0,0.12*t*t,droop);
        world = base+d*(t*length)+s*(x*length)+n*(height*length);
        along = d*length-n*(select(0.0,0.24*t,droop)*length);
        across = s*length+n*(select(0.0,0.96*x,camber)*length);
    }
    var normal = normalize(cross(across,along));
    if dot(normal,n) < 0.0 { normal = -normal; }
    return array<vec3<f32>,2>(world,normal*v.shape.z);
}
@vertex fn leaf_vertex(v: LeafVertex, i: LeafInstance) -> Surface {
    let geometry = leaf_geometry(v,i);
    let kind = u32(v.shape.w+0.5);
    let flags = u32(i.normal_flags.w+0.5);
    var color = vec4<f32>(113.0/255.0,127.0/255.0,48.0/255.0,6.0);
    var uv = vec2<f32>(0.0);
    if kind == 0u {
        let lateral = select(v.shape.y,-v.shape.y,(flags & LEAF_MIRROR) != 0u);
        uv = vec2<f32>(0.5+0.5*lateral/0.33,1.0-v.shape.x);
        color = vec4<f32>(i.tint_span.xyz,select(5.0,4.0,v.shape.z > 0.0)+i.direction_code.w);
    }
    return project(geometry[0],geometry[1],color,uv);
}
@vertex fn leaf_shadow_vertex(v: LeafVertex, i: LeafInstance) -> @builtin(position) vec4<f32> {
    return vec4<f32>(light_position(leaf_geometry(v,i)[0]),1.0);
}
fn dither(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189*fract(dot(floor(pixel),vec2<f32>(0.06711056,0.00583715))));
}
fn vogel(i: u32, count: f32, angle: f32) -> vec2<f32> {
    let a = f32(i)*2.3999632+angle;
    return sqrt((f32(i)+0.5)/count)*vec2<f32>(cos(a),sin(a));
}
// Share of the key light reaching a surface point: a blocker search sets the width of the filter,
// so shadows are sharp at contact and soften with the height of the caster.
fn shadow_visibility(world: vec3<f32>, normal: vec3<f32>, pixel: vec2<f32>) -> f32 {
    let size = f32(textureDimensions(shadows).x);
    let extent = camera.light.w; let depth = 2.0*camera.stage.y;
    let texel = 2.0*extent/size;
    let n = normal*light_axes();
    let facing = max(n.z,0.12);
    let p = light_position(world+normal*(1.6*texel*(1.0-0.6*facing)));
    let uv = p.xy*vec2<f32>(0.5,-0.5)+vec2<f32>(0.5);
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) { return 1.0; }
    let slope = clamp(n.xy/facing,vec2<f32>(-3.0),vec2<f32>(3.0));
    let bias = 0.7*texel/depth;
    let angle = 6.2831853*dither(pixel);
    let source = select(0.048,0.022,camera.stage.x > 0.5);
    let reach = max(source*min(camera.stage.y,0.9*extent),2.0*texel);
    var blockers = 0.0; var height = 0.0;
    for (var i = 0u; i < 20u; i++) {
        let o = vogel(i,20.0,angle)*sqrt((f32(i)+0.5)/20.0)*reach;
        let at = vec2<i32>((uv+o*vec2<f32>(0.5,-0.5)/extent)*size);
        let plane = min(p.z+dot(slope,o)/depth-bias-0.4*length(o)/depth,0.99999);
        let z = textureLoad(shadows,clamp(at,vec2<i32>(0),vec2<i32>(i32(size)-1)),0);
        if z < plane { blockers += 1.0; height += (p.z-z)*depth; }
    }
    if blockers < 0.5 { return 1.0; }
    let radius = clamp(source*height/blockers,1.2*texel,reach);
    var visibility = 0.0;
    for (var i = 0u; i < 20u; i++) {
        let o = vogel(i,20.0,angle)*radius;
        let plane = min(p.z+dot(slope,o)/depth-bias-0.12*length(o)/depth,0.99999);
        visibility += textureSampleCompareLevel(shadows,shadow_sampler,uv+o*vec2<f32>(0.5,-0.5)/extent,plane);
    }
    return visibility/20.0;
}
// Occlusion of the ambient light, from the four nearest texels that lie at this depth.
fn ambient_visibility(pixel: vec2<f32>, depth: f32) -> f32 {
    if camera.stage.w < 0.5 { return 1.0; }
    let size = vec2<f32>(textureDimensions(occlusion));
    let at = (pixel-camera.viewport.xy)/camera.viewport.zw*size-0.5;
    let base = floor(at); let f = at-base;
    var sum = 0.0; var total = 0.0;
    for (var i = 0; i < 4; i++) {
        let corner = vec2<f32>(f32(i&1),f32(i>>1));
        let texel = textureLoad(occlusion,vec2<i32>(clamp(base+corner,vec2<f32>(0.0),size-1.0)),0);
        let near = max(1.0-abs(texel.g-depth)/(0.03*depth),0.0);
        let share = mix(1.0-f,f,corner);
        let w = share.x*share.y*near;
        sum += w*texel.r; total += w;
    }
    return mix(1.0,sum/max(total,1e-5),clamp(total*4.0,0.0,1.0));
}
fn hash(p: vec3<f32>) -> f32 { return fract(sin(dot(p,vec3<f32>(127.1,311.7,74.7)))*43758.5453); }
fn value_noise(p: vec3<f32>) -> f32 {
    let i = floor(p); let f = fract(p); let u = f*f*(3.0-2.0*f);
    let e = vec2<f32>(1.0,0.0);
    let near = mix(mix(hash(i),hash(i+e.xyy),u.x),mix(hash(i+e.yxy),hash(i+e.xxy),u.x),u.y);
    let far = mix(mix(hash(i+e.yyx),hash(i+e.xyx),u.x),mix(hash(i+e.yxx),hash(i+e.xxx),u.x),u.y);
    return mix(near,far,u.z);
}
fn perturb(n: vec3<f32>,dpx: vec3<f32>,dpy: vec3<f32>,duvx: vec2<f32>,duvy: vec2<f32>,map: vec3<f32>) -> vec3<f32> {
    let px = cross(n,dpx); let py = cross(dpy,n);
    let t = py*duvx.x+px*duvy.x; let b = py*duvx.y+px*duvy.y;
    let scale = inverseSqrt(max(max(dot(t,t),dot(b,b)),1e-24));
    return normalize(t*(scale*map.x)-b*(scale*map.y)+n*map.z);
}
fn bark_layer(uv: vec2<f32>,duvx: vec2<f32>,duvy: vec2<f32>,layer: i32) -> array<vec4<f32>,2> {
    let stretch = vec2<f32>(1.0,select(1.0,2.0,layer == 2));
    let albedo = textureSampleGrad(bark_albedo,bark_sampler,uv*stretch,layer,duvx*stretch,duvy*stretch);
    let relief = textureSampleGrad(bark_normals,bark_sampler,uv*stretch,layer,duvx*stretch,duvy*stretch);
    let warm = select(vec3<f32>(1.0),vec3<f32>(1.85,0.95,0.75),layer == 2);
    return array<vec4<f32>,2>(vec4<f32>(albedo.rgb*warm,albedo.a),relief);
}
fn linear(srgb: vec3<f32>) -> vec3<f32> { return pow(srgb/255.0,vec3<f32>(2.2)); }
// Khronos PBR Neutral tone curve: display colours stay put up to 0.8, highlights compress.
fn tone(input: vec3<f32>) -> vec3<f32> {
    let start = 0.76;
    let low = min(input.r,min(input.g,input.b));
    let c = input-select(0.04,low-6.25*low*low,low < 0.08);
    let peak = max(c.r,max(c.g,c.b));
    if peak < start { return c; }
    let d = 1.0-start;
    let lowered = 1.0-d*d/(peak+d-start);
    let g = 1.0-1.0/(0.15*(peak-lowered)+1.0);
    return mix(c*lowered/peak,vec3<f32>(lowered),g);
}
// Background seen along a ray: a pale studio sweep.
fn backdrop(ray: vec3<f32>) -> vec3<f32> {
    let rise = smoothstep(0.0,0.55,ray.y);
    return mix(linear(vec3<f32>(214.0,214.0,212.0)),linear(vec3<f32>(150.0,161.0,176.0)),rise);
}
// Light arriving from a direction for reflections, blurred by roughness: the backdrop, the floor,
// an overhead panel and a side strip.
fn surroundings(ray: vec3<f32>, rough: f32) -> vec3<f32> {
    let floor_light = vec3<f32>(0.40,0.39,0.375);
    let soft = 0.08+0.6*rough;
    let above = backdrop(normalize(vec3<f32>(ray.x,max(ray.y,0.0),ray.z)));
    let base = mix(floor_light,above,smoothstep(-soft,soft,ray.y));
    let panel = smoothstep(0.80-0.5*soft,0.80+0.5*soft,ray.y);
    let strip = smoothstep(0.86-0.7*soft,0.86+0.3*soft,dot(ray,normalize(vec3<f32>(-0.55*camera.sun.x-0.75*camera.sun.z,0.35,0.75*camera.sun.x-0.55*camera.sun.z))));
    return base+(vec3<f32>(0.7)*panel+vec3<f32>(0.9,0.95,1.0)*strip)*(1.0-0.6*rough);
}
// Split-sum scale and bias of the specular reflectance (Karis 2014 fit).
fn reflectance(f0: vec3<f32>, rough: f32, facing: f32) -> vec3<f32> {
    let r = rough*vec4<f32>(-1.0,-0.0275,-0.572,0.022)+vec4<f32>(1.0,0.0425,1.04,-0.04);
    let a = min(r.x*r.x,exp2(-9.28*facing))*r.x+r.y;
    let ab = vec2<f32>(-1.04,1.04)*a+r.zw;
    return f0*ab.x+vec3<f32>(ab.y);
}
// Specular response to the key light: GGX distribution with the Schlick-Smith visibility.
fn highlight(n: vec3<f32>, view: vec3<f32>, f0: vec3<f32>, rough: f32) -> vec3<f32> {
    let h = normalize(camera.sun.xyz+view);
    let nl = max(dot(n,camera.sun.xyz),0.0); let nv = max(dot(n,view),1e-3);
    let nh = max(dot(n,h),0.0); let vh = max(dot(view,h),0.0);
    let a = rough*rough; let a2 = a*a;
    let d = nh*nh*(a2-1.0)+1.0;
    let k = 0.5*a;
    let visible = 0.25/((nl*(1.0-k)+k)*(nv*(1.0-k)+k));
    return (f0+(1.0-f0)*pow(1.0-vh,5.0))*(a2/(d*d)*visible*nl);
}
// Integral from 0 to `x` of joints `width` wide centred on the tile borders, in tiles.
fn joint_sum(x: vec2<f32>, width: f32) -> vec2<f32> {
    let f = fract(x); let h = vec2<f32>(0.5*width);
    return floor(x)*width+min(f,h)+max(f-1.0+h,vec2<f32>(0.0));
}
// Integral from 0 to `x` of grime that falls off over `reach` from the tile borders, in tiles.
fn grime_sum(x: vec2<f32>, reach: f32) -> vec2<f32> {
    let f = fract(x); let far = exp(-1.0/reach);
    return reach*(floor(x)*2.0*(1.0-far)+1.0-exp(-f/reach)+exp((f-1.0)/reach)-far);
}
// Tone of a tile: a slight spread, and one tile in six clearly greyer.
fn tile_tone(id: vec2<f32>) -> f32 {
    let h = hash(vec3<f32>(id,1.0));
    return 0.10*(h-0.5)-0.15*f32(h > 0.83);
}
struct Tiles { color: vec3<f32>, rough: f32 }
// Worn industrial tiles painted `paint`: `p` in tiles with derivatives `px`, `py`. Joints and
// grime are box filtered over the pixel, finer marks fade out before they reach pixel size. Marks
// repeat after 64 tiles, across a joint.
fn tiles(p: vec2<f32>, px: vec2<f32>, py: vec2<f32>, paint: vec3<f32>) -> Tiles {
    let w = max(abs(px)+abs(py),vec2<f32>(1e-4)); let size = max(w.x,w.y);
    let home = floor(p); let id = home-64.0*floor(home/64.0); let at = id+p-home;
    let a = p-home-0.5*w; let b = p-home+0.5*w;
    let joints = clamp((joint_sum(b,0.007)-joint_sum(a,0.007))/w,vec2<f32>(0.0),vec2<f32>(1.0));
    let joint = joints.x+joints.y-joints.x*joints.y;
    let rim = clamp((grime_sum(b,0.035)-grime_sum(a,0.035))/w,vec2<f32>(0.0),vec2<f32>(1.0));
    let wide = clamp((grime_sum(b,0.13)-grime_sum(a,0.13))/w,vec2<f32>(0.0),vec2<f32>(1.0));
    // Tone of each tile, blended over the tiles a pixel straddles.
    let low = fract((id+floor(a)+64.0)/64.0)*64.0; let high = fract((id+floor(b)+64.0)/64.0)*64.0;
    let share = clamp((b-floor(b))/w,vec2<f32>(0.0),vec2<f32>(1.0));
    let tone = mix(
        mix(tile_tone(low),tile_tone(vec2<f32>(high.x,low.y)),share.x),
        mix(tile_tone(vec2<f32>(low.x,high.y)),tile_tone(high),share.x),share.y);
    let calm = 1.0-smoothstep(0.4,1.2,size);
    let patches = mix(0.5,value_noise(vec3<f32>(at*2.3,2.5)),1.0-smoothstep(0.15,0.45,size));
    let smudge = mix(0.5,0.62*value_noise(vec3<f32>(at*8.0,5.5))+0.38*value_noise(vec3<f32>(at*27.0,6.5)),
        1.0-smoothstep(0.02,0.09,size));
    let grain = (value_noise(vec3<f32>(at*70.0,7.5))-0.5)*(1.0-smoothstep(0.005,0.014,size));
    let turn = 6.2831853*hash(vec3<f32>(id,4.0));
    let along = vec2<f32>(cos(turn),sin(turn));
    let streak = value_noise(vec3<f32>(dot(at,along)*2.0,dot(at,vec2<f32>(-along.y,along.x))*34.0,9.5));
    let scuff = smoothstep(0.76,0.92,streak)*smoothstep(0.55,0.75,patches)*(1.0-smoothstep(0.01,0.03,size));
    // One corner of a few tiles is broken off.
    let pick = hash(vec3<f32>(id,2.0));
    let q = abs(p-home-vec2<f32>(f32(pick < 0.06),f32(pick < 0.03 || pick > 0.09)));
    let cut = 0.03+0.07*hash(vec3<f32>(id,3.0))+0.07*(smudge-0.5)+0.03*grain;
    let edge = max(0.8*size,0.002);
    let chip = f32(pick < 0.12)*smoothstep(-edge,edge,cut-q.x-q.y)*(1.0-smoothstep(0.03,0.10,size));
    let wear = smoothstep(0.15,0.80,0.55*patches+0.45*smudge);
    let edges = max(rim.x,rim.y); let bands = max(wide.x,wide.y);
    let corner = wide.x*wide.y;
    let grime = clamp((0.15+0.75*wear)*(0.50*edges+0.22*bands)+(0.35+0.60*wear)*corner+0.10*wear*wear,0.0,0.85);
    var color = linear(vec3<f32>(232.0,231.0,227.0))*(1.0+mix(-0.026,tone,calm)+0.10*(patches-0.5)+0.09*grain)*paint;
    color = mix(color,linear(vec3<f32>(144.0,141.0,135.0))*mix(vec3<f32>(1.0),paint,0.6),grime+0.20*scuff);
    color = mix(color,linear(vec3<f32>(120.0,117.0,112.0))*(0.7+0.6*smudge),0.9*chip);
    color = mix(color,linear(vec3<f32>(128.0,126.0,122.0)),0.9*joint);
    return Tiles(color,0.5+0.3*max(grime,max(chip,joint)));
}
struct Backdrop { @builtin(position) position: vec4<f32>, @location(0) ndc: vec2<f32> }
@vertex fn backdrop_vertex(@builtin(vertex_index) i: u32) -> Backdrop {
    let ndc = vec2<f32>(f32(i&1u)*4.0-1.0,f32(i>>1u)*4.0-1.0);
    return Backdrop(vec4<f32>(ndc,1.0,1.0),ndc);
}
@fragment fn backdrop_fragment(v: Backdrop) -> @location(0) vec4<f32> {
    let ray = normalize(camera.right.xyz*(v.ndc.x/camera.projection.x)+camera.up.xyz*(v.ndc.y/2.5)-camera.forward.xyz);
    let noise = (dither(v.position.xy)-0.5)/255.0;
    return vec4<f32>(pow(backdrop(ray),vec3<f32>(1.0/2.2))+noise,1.0);
}
@fragment fn fragment(v: Surface) -> @location(0) vec4<f32> {
    let n0 = normalize(v.normal); var n = n0;
    let view = normalize(camera.eye.xyz-v.world); let halfway = normalize(camera.sun.xyz+view);
    let space = camera.stage.x == SPACE;
    var color = pow(v.color.rgb,vec3<f32>(2.2));
    let material = v.material;
    var rough = 0.42; var metal = 0.0;
    let duvx = dpdx(v.uv); let duvy = dpdy(v.uv);
    let dpx = dpdx(v.world); let dpy = dpdy(v.world);
    let texel = textureSample(albedo, material_sampler, v.uv, clamp(i32(material - 8.0), 0, 1));
    if material >= 8.0 && material < 10.0 {
        if texel.a < 0.05 { discard; }
        color = texel.rgb;
    }
    let ring_phase = length(v.world.yz-vec2<f32>(1.85,0.0))*650.0;
    let rings = sin(ring_phase)*(1.0-smoothstep(1.0,3.141593,fwidth(ring_phase)));
    var gloss = 0.12;
    if material > 0.5 && material < 1.5 {
        let thin = clamp((material-1.0)/0.45,0.0,1.0);
        let blend = clamp(thin*2.0+(value_noise(v.world*vec3<f32>(9.0,3.0,9.0))-0.5)*0.8,0.0,2.0);
        let low = min(i32(blend),1); let f = smoothstep(0.15,0.85,blend-f32(low));
        let a = bark_layer(v.uv,duvx,duvy,low); let b = bark_layer(v.uv,duvx,duvy,low+1);
        let detail = mix(a[1].xyz,b[1].xyz,f)*2.0-1.0;
        color = mix(a[0].rgb,b[0].rgb,f)*(2.0*v.color.rgb)*mix(0.72,1.0,smoothstep(0.55,0.95,detail.z));
        n = perturb(n0,dpx,dpy,duvx,duvy,detail);
        gloss = 0.03;
    }
    if material >= 4.0 && material < 6.0 {
        let code = u32(round(fract(material)*4096.0));
        let layer = i32(code%64u); let palette = i32(code/64u);
        let leaf = textureSampleGrad(leaf_albedo,leaf_sampler,v.uv,layer,duvx,duvy);
        if leaf.a < 0.5 { discard; }
        let last = f32(textureNumLevels(leaf_albedo)-1u);
        let own = textureSampleLevel(leaf_albedo,leaf_sampler,vec2<f32>(0.5),layer,last).rgb;
        let other = textureSampleLevel(leaf_albedo,leaf_sampler,vec2<f32>(0.5),palette,last).rgb;
        let transfer = mix(vec3<f32>(1.0),clamp(other/max(own,vec3<f32>(0.001)),vec3<f32>(0.6),vec3<f32>(1.6)),0.6);
        color = leaf.rgb*transfer*(2.0*v.color.rgb)*vec3<f32>(0.50,0.74,0.52);
        if material >= 5.0 {
            let grey = dot(color,vec3<f32>(0.30,0.59,0.11));
            color = mix(color,vec3<f32>(grey)*vec3<f32>(0.92,1.04,0.86),0.35)*1.45;
        }
        let detail = textureSampleGrad(leaf_normals,leaf_sampler,v.uv,layer,duvx,duvy).xyz*2.0-1.0;
        n = perturb(n0,dpx,dpy,duvx,duvy,vec3<f32>(detail.xy*0.6,detail.z));
    }
    if material > 1.5 && material < 2.5 {
        color *= 0.94+0.06*rings;
    }
    let ground = material > 17.5 && material < 18.5;
    if ground {
        // Tiles lie flat on level ground and slopes, and upright on steep faces.
        let at = v.world-camera.tiles.yzw;
        var lay = array<vec2<f32>,3>(at.xz,dpx.xz,dpy.xz);
        if abs(n0.y) < 0.6 {
            if abs(n0.x) > abs(n0.z) { lay = array<vec2<f32>,3>(at.zy,dpx.zy,dpy.zy); }
            else { lay = array<vec2<f32>,3>(at.xy,dpx.xy,dpy.xy); }
        }
        let size = camera.tiles.x;
        let worn = tiles(lay[0]/size,lay[1]/size,lay[2]/size,color);
        color = worn.color; rough = worn.rough;
    }
    if material >= 9.99 && material < 11.4 { rough = 0.34; }
    if material >= 11.5 && material < 12.5 { rough = 0.30; metal = 0.85; }
    if material > 14.5 && material < 15.5 { rough = 0.28; metal = 0.9; }
    let shadow = shadow_visibility(v.world,n0,v.position.xy);
    if space && material > 14.5 && material < 15.5 {
        // Body-locked crinkled gold Kapton MLI thermal foil (UV space -> zero sliding!).
        let p_foil = vec3<f32>(v.uv * 16.0, 0.37);
        let p_fine = vec3<f32>(v.uv * 38.0, 4.19);
        let gu = (value_noise(p_foil + vec3<f32>(0.22, 0.0, 0.0)) - value_noise(p_foil - vec3<f32>(0.22, 0.0, 0.0)))
               + 0.45 * (value_noise(p_fine + vec3<f32>(0.22, 0.0, 0.0)) - value_noise(p_fine - vec3<f32>(0.22, 0.0, 0.0)));
        let gv = (value_noise(p_foil + vec3<f32>(0.0, 0.22, 0.0)) - value_noise(p_foil - vec3<f32>(0.0, 0.22, 0.0)))
               + 0.45 * (value_noise(p_fine + vec3<f32>(0.0, 0.22, 0.0)) - value_noise(p_fine - vec3<f32>(0.0, 0.22, 0.0)));
        n = perturb(n0, dpx, dpy, duvx, duvy, normalize(vec3<f32>(gu * 2.1, gv * 2.1, 1.0)));
    }
    if space && material > 10.5 && material < 11.5 {
        // Body-locked aerospace Whipple-shield hull panel seams on white MLI.
        let seam = smoothstep(0.015, 0.045, abs(fract(v.uv.x * 1.35) - 0.5))
                 * smoothstep(0.015, 0.045, abs(fract(v.uv.y * 1.35) - 0.5));
        color *= mix(0.89, 1.0, seam);
    }
    if space && material > 12.5 && material < 13.5 {
        // Body-locked photovoltaic solar cell wafer grid & subtle cell tint variation.
        let gu = smoothstep(0.03, 0.075, abs(fract(v.uv.x * 9.0) - 0.5));
        let gv = smoothstep(0.03, 0.075, abs(fract(v.uv.y * 9.0) - 0.5));
        let cell_var = 0.90 + 0.20 * hash(vec3<f32>(floor(v.uv * 9.0), 1.0));
        color = mix(vec3<f32>(0.38, 0.44, 0.54), color * cell_var, gu * gv);
    }
    let diffuse = max(dot(n,camera.sun.xyz),0.0)*shadow;
    let facing = max(dot(n,view),0.0);
    if space {
        let rim = pow(1.0-max(dot(n,view),0.0),3.0)*max(dot(n,normalize(vec3<f32>(0.5,0.3,-1.0))),0.0);
        let specular = pow(max(dot(n,halfway),0.0),select(36.0,110.0,material < 0.5))*shadow;
        let earthshine = vec3<f32>(0.07,0.16,0.30)*max(-n.y,0.0) + vec3<f32>(0.028,0.036,0.055);
        let studio_ambient = vec3<f32>(0.28,0.33,0.42)*(0.65+0.35*max(n.y,0.0));
        let sun_color = select(vec3<f32>(1.5,1.35,1.12), vec3<f32>(2.35,2.28,2.16), space);
        let lighting = select(studio_ambient, earthshine, space) + sun_color*diffuse;
        var result = color*lighting+vec3<f32>(gloss)*specular+vec3<f32>(0.13,0.18,0.24)*rim;
        if material > 12.5 && material < 13.5 {
            let facing = max(dot(n,view),0.0);
            let fresnel = 0.04+0.96*pow(1.0-facing,5.0);
            let glint = pow(max(dot(n,halfway),0.0),240.0)*shadow;
            let sky = select(vec3<f32>(0.42,0.50,0.60)*(0.6+0.4*max(n.y,0.0)), vec3<f32>(0.16,0.36,0.68)*(0.25+0.75*max(-n.y,0.0)), space);
            result = color*lighting*(0.35+0.25*facing)+vec3<f32>(3.4)*glint+sky*fresnel;
        }
        if (material >= 10.0 && material < 12.5) || (material > 14.5 && material < 15.5) {
            let metal = material >= 11.5;
            let foil = material > 14.5;
            let sheen = pow(max(dot(n,halfway),0.0),select(24.0,select(95.0,140.0,foil),metal))*shadow;
            let reflectance = select(vec3<f32>(0.018),mix(vec3<f32>(0.10),color,select(0.55,0.85,foil)),metal);
            result = color*lighting+reflectance*sheen+vec3<f32>(0.035,0.045,0.055)*rim;
        }
        if material >= 13.8 && material < 14.5 {
            // Emissive RCS plume / glowing docking beacon with soft edge falloff.
            result = color*(1.2+2.4*pow(max(abs(dot(n,view)),0.05),0.75));
        }
        return vec4<f32>(pow(result/(vec3<f32>(1.0)+result),vec3<f32>(1.0/2.2)),1.0);
    }
    if material >= 13.8 && material < 14.5 {
        // Rays, sparks and lamps show their own colour, a little brighter where they face the camera.
        return vec4<f32>(pow(color*(0.82+0.30*facing),vec3<f32>(1.0/2.2)),1.0);
    }
    let depth = -dot(v.world-camera.eye.xyz,camera.forward.xyz);
    let open = ambient_visibility(v.position.xy,depth);
    // Diffuse light: warm key, cool light from above, warm bounce from below.
    let key = vec3<f32>(0.85,0.815,0.76);
    let above = vec3<f32>(0.41,0.43,0.455);
    let below = vec3<f32>(0.27,0.25,0.23);
    let ambient = mix(below,above,0.5+0.5*n.y);
    let bounce = open/(1.0-min(color,vec3<f32>(0.9))*(1.0-open));
    var lit = ambient*bounce+key*diffuse*mix(1.0,open,0.35);
    if material > 3.5 && material < 7.5 {
        lit += vec3<f32>(1.0,1.06,0.62)*max(dot(-n,camera.sun.xyz),0.0)*0.42*mix(0.4,1.0,shadow);
        rough = 0.55;
    }
    let f0 = mix(vec3<f32>(0.04),color,metal);
    let mirrored = surroundings(reflect(-view,n),rough)*reflectance(f0,rough,facing);
    let specular = key*highlight(n,view,f0,rough)*shadow;
    let sheen = select(1.0,clamp(gloss/0.12,0.0,1.0),metal == 0.0);
    var result = color*(1.0-metal)*lit+(mirrored*bounce+specular)*sheen;
    if material > 12.5 && material < 13.5 {
        // Glass and photovoltaic cells: dark body under a clear coat.
        result = color*lit*0.6+surroundings(reflect(-view,n),0.05)*(0.04+0.96*pow(1.0-facing,5.0))
            +key*highlight(n,view,vec3<f32>(0.04),0.10)*shadow;
    }
    if material > 16.5 && material < 17.5 {
        // Water: tinted body light, Fresnel sky reflection and a sharp sun glint.
        let fresnel = 0.02+0.98*pow(1.0-facing,5.0);
        result = mix(color*lit,surroundings(reflect(-view,n),0.06),fresnel)
            +key*highlight(n,view,vec3<f32>(0.02),0.09)*shadow;
    }
    // Distance haze towards the backdrop; the floor has dissolved into it before its edge.
    let away = distance(camera.eye.xyz,v.world);
    let beyond = max(away/max(camera.stage.z,1.0)-1.4,0.0);
    let thin = 1.0-exp(-0.05*beyond*beyond);
    let haze = max(select(0.45*thin,thin,ground),smoothstep(60.0,92.0,away)*f32(ground));
    let mapped = mix(tone(result),backdrop(-view),haze);
    return vec4<f32>(pow(max(mapped,vec3<f32>(0.0)),vec3<f32>(1.0/2.2))+(dither(v.position.xy)-0.5)/255.0,1.0);
}
