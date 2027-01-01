// Rigid proxies inside the strand step: fiber pins and fiber-collider contacts.
// Bodies hold their centre of mass, rotation, velocities, inverse mass (center.w),
// body-frame inverse inertia rows, local centre of mass, start state and impulse.
// Colliders: position.w friction, info (kind, body, vertex offset, vertex count),
// shape Ball (radius), Capsule (half height, radius, sphere count) or HalfSpace (normal).
// Geometry words: per-fiber face/edge table, faces as (count, normal bits, vertices),
// edges as vertex pairs, and collider vertices as three f32 bits each.
struct RigidBody {
    center: vec4<f32>, rotation: vec4<f32>, velocity: vec4<f32>, omega: vec4<f32>,
    inverse0: vec4<f32>, inverse1: vec4<f32>, inverse2: vec4<f32>, local_com: vec4<f32>,
    start_center: vec4<f32>, start_rotation: vec4<f32>,
    linear_impulse: vec4<f32>, angular_impulse: vec4<f32>,
}
struct RigidCollider { position: vec4<f32>, rotation: vec4<f32>, shape: vec4<f32>, info: vec4<u32>, topology: vec4<u32> }
// info: fiber, body, row count; fiber_anchor.w: translation compliance.
struct RigidPin {
    info: vec4<u32>, fiber_anchor: vec4<f32>, body_anchor: vec4<f32>, rest_rotation: vec4<f32>,
    rotation_compliance: vec4<f32>, lambda0: vec4<f32>, lambda1: vec4<f32>, force: vec4<f32>, torque: vec4<f32>,
}
// info: fiber, body; normal.w: friction; fiber_anchor.w: multiplier.
struct RigidContact { info: vec4<u32>, normal: vec4<f32>, fiber_anchor: vec4<f32>, body_anchor: vec4<f32> }
// counts: bodies, colliders, pins, contact capacity; pairs: pairs, detection stride; margin.x.
struct RigidParams { counts: vec4<u32>, pairs: vec4<u32>, margin: vec4<f32> }
struct RigidManifold { normal: vec4<f32>, a: array<vec3<f32>,4>, b: array<vec3<f32>,4> }
@group(1) @binding(0) var<storage, read_write> rigid_bodies: array<RigidBody>;
@group(1) @binding(1) var<storage, read> rigid_colliders: array<RigidCollider>;
@group(1) @binding(2) var<storage, read> rigid_geometry: array<u32>;
@group(1) @binding(3) var<storage, read_write> rigid_pins: array<RigidPin>;
@group(1) @binding(4) var<storage, read_write> rigid_contacts: array<RigidContact>;
@group(1) @binding(5) var<storage, read_write> rigid_offsets: array<u32>;
@group(1) @binding(6) var<uniform> rigid: RigidParams;
const RIGID_BALL: u32 = 0u;
const RIGID_CAPSULE: u32 = 1u;
const RIGID_POLYTOPE: u32 = 2u;
const RIGID_HALF_SPACE: u32 = 3u;
const RIGID_FAULT: u32 = 64u;
const RIGID_NONE: u32 = 0xffffffffu;
var<private> rc_fiber: u32;
var<private> rc_collider: u32;
var<private> rc_rotation: array<vec4<f32>,2>;
var<private> rc_offset: array<vec3<f32>,2>;
var<workgroup> rigid_sums: array<u32,256>;

fn body_inverse(b: RigidBody,v: vec3<f32>) -> vec3<f32> {
    return rot(b.rotation,mat3x3<f32>(b.inverse0.xyz,b.inverse1.xyz,b.inverse2.xyz)*rot(conj(b.rotation),v));
}
fn body_shift(b: ptr<function,RigidBody>,linear: vec3<f32>,angular: vec3<f32>,lambda: f32) {
    let turn = body_inverse(*b,angular)*lambda;
    (*b).center = vec4<f32>((*b).center.xyz+linear*((*b).center.w*lambda),(*b).center.w);
    (*b).rotation = normalize(mul(exponential(turn),(*b).rotation));
}
fn body_kick(b: ptr<function,RigidBody>,linear: vec3<f32>,angular: vec3<f32>,impulse: f32) {
    (*b).velocity += vec4<f32>(linear*((*b).center.w*impulse),0.0);
    (*b).omega += vec4<f32>(body_inverse(*b,angular)*impulse,0.0);
    (*b).linear_impulse += vec4<f32>(linear*impulse,0.0);
    (*b).angular_impulse += vec4<f32>(angular*impulse,0.0);
}
fn fiber_kick(m: Motion,f: Fiber,linear: vec3<f32>,angular: vec3<f32>,impulse: f32) -> Motion {
    if f.com_mass.w == 0.0 { return m; }
    var result = m;
    result.velocity += vec4<f32>(linear*(f.com_mass.w*impulse),0.0);
    result.omega += vec4<f32>(inverse_apply(f,m.rotation,angular)*impulse,0.0);
    return result;
}
fn rigid_weight(r: Row,m: Motion,f: Fiber,b: RigidBody) -> f32 {
    return f.com_mass.w*dot(r.la,r.la)+b.center.w*dot(r.lb,r.lb)
        +dot(r.aa,inverse_apply(f,m.rotation,r.aa))+dot(r.ab,body_inverse(b,r.ab));
}
fn pin_row(p: RigidPin,m: Motion,f: Fiber,b: RigidBody,k: u32) -> Row {
    let ra = rot(m.rotation,p.fiber_anchor.xyz-f.com_mass.xyz);
    let rb = rot(b.rotation,p.body_anchor.xyz-b.local_com.xyz);
    let delta = b.center.xyz+rb-m.center.xyz-ra;
    var axis = vec3<f32>(0.0); axis[k%3u] = 1.0;
    if k < 3u {
        let n = rot(m.rotation,axis);
        return Row(rot(conj(m.rotation),delta)[k],p.fiber_anchor.w,-n,n,cross(n,delta)-cross(ra,n),cross(rb,n));
    }
    let r = logarithm(mul(mul(conj(m.rotation),b.rotation),conj(p.rest_rotation)));
    let t2 = dot(r,r); var term = 1.0/12.0+t2/720.0+t2*t2/30240.0;
    if t2 >= 1e-6 { let half = 0.5*sqrt(t2); term = (1.0-half/tan(half))/t2; }
    let n = rot(m.rotation,axis+0.5*cross(r,axis)+term*cross(r,cross(r,axis)));
    return Row(r[k-3u],p.rotation_compliance[k-3u],vec3<f32>(0.0),vec3<f32>(0.0),-n,n);
}
fn rigid_contact_row(c: RigidContact,n: vec3<f32>,m: Motion,f: Fiber,b: RigidBody) -> Row {
    let ra = rot(m.rotation,c.fiber_anchor.xyz-f.com_mass.xyz);
    let rb = rot(b.rotation,c.body_anchor.xyz-b.local_com.xyz);
    return Row(dot(b.center.xyz+rb-m.center.xyz-ra,n),0.0,-n,n,-cross(ra,n),cross(rb,n));
}
fn pin_lambda(p: RigidPin,k: u32) -> f32 { if k < 3u { return p.lambda0[k]; } return p.lambda1[k-3u]; }

fn geometry3(offset: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(vec3<u32>(rigid_geometry[offset],rigid_geometry[offset+1u],rigid_geometry[offset+2u]));
}
fn rc_count(side: u32) -> u32 {
    if side == 0u { return fibers[rc_fiber].vertices.y; }
    return rigid_colliders[rc_collider].info.w;
}
fn rc_local(side: u32,v: u32) -> vec3<f32> {
    if side == 0u { return vertices[fibers[rc_fiber].vertices.x+v].xyz; }
    return geometry3(rigid_colliders[rc_collider].info.z+3u*v);
}
fn rc_vertex(side: u32,v: u32) -> vec3<f32> { return rc_offset[side]+rot(rc_rotation[side],rc_local(side,v)); }
fn rc_topology(side: u32) -> vec4<u32> {
    if side == 0u {
        let o = 4u*rc_fiber;
        return vec4<u32>(rigid_geometry[o],rigid_geometry[o+1u],rigid_geometry[o+2u],rigid_geometry[o+3u]);
    }
    return rigid_colliders[rc_collider].topology;
}
fn rc_face_normal(side: u32,face: u32) -> vec3<f32> { return rot(rc_rotation[side],geometry3(face+1u)); }
fn rc_interval(side: u32,n: vec3<f32>) -> vec2<f32> {
    var bounds = vec2<f32>(3.402823e38,-3.402823e38);
    for (var v = 0u; v < rc_count(side); v++) {
        let d = dot(rc_vertex(side,v),n); bounds = vec2<f32>(min(bounds.x,d),max(bounds.y,d));
    }
    return bounds;
}
fn rc_support_segment(side: u32,n: vec3<f32>,tolerance: f32) -> mat2x3<f32> {
    let extreme = rc_interval(side,n).y;
    var segment: mat2x3<f32>; var length = -1.0;
    for (var j = 0u; j < rc_count(side); j++) {
        let a = rc_vertex(side,j); if extreme-dot(a,n) > tolerance { continue; }
        for (var k = j; k < rc_count(side); k++) {
            let b = rc_vertex(side,k); if extreme-dot(b,n) > tolerance { continue; }
            let distance = dot(a-b,a-b);
            if distance > length { length = distance; segment = mat2x3<f32>(a,b); }
        }
    }
    return segment;
}

// Clipped four-point manifold of the fiber cell (side 0) against the collider cell
// (side 1), relative to the fiber pose origin, with the normal from fiber to collider.
fn rc_manifold(margin: f32) -> RigidManifold {
    var result: RigidManifold;
    for (var axis = 0u; axis < 3u; axis++) {
        var n = vec3<f32>(0.0); n[axis] = 1.0;
        let a = rc_interval(0u,n); let b = rc_interval(1u,n);
        if b.x-a.y > margin || a.x-b.y > margin { return result; }
    }
    var scale = 0.0;
    for (var side = 0u; side < 2u; side++) {
        for (var v = 0u; v < rc_count(side); v++) { scale = max(scale,length(rc_vertex(side,v))); }
    }
    let tolerance = 1e-6*scale;
    var best = -3.402823e38; var normal = vec3<f32>(0.0); var reference = RIGID_NONE; var reference_side = 0u;
    for (var side = 0u; side < 2u; side++) {
        let t = rc_topology(side); var face = t.x;
        for (var j = 0u; j < t.y; j++) {
            let n = rc_face_normal(side,face); let p = rc_vertex(side,rigid_geometry[face+4u]);
            let separation = rc_interval(1u-side,n).x-dot(p,n);
            if separation > margin { return result; }
            if separation > best+tolerance {
                best = separation; normal = n*select(1.0,-1.0,side == 1u); reference = face; reference_side = side;
            }
            face += 4u+rigid_geometry[face];
        }
    }
    let ta = rc_topology(0u); let tb = rc_topology(1u);
    for (var ea = 0u; ea < ta.w; ea++) {
        let va = ta.z+2u*ea;
        let u = normalize(rc_vertex(0u,rigid_geometry[va+1u])-rc_vertex(0u,rigid_geometry[va]));
        for (var eb = 0u; eb < tb.w; eb++) {
            let vb = tb.z+2u*eb;
            let v = normalize(rc_vertex(1u,rigid_geometry[vb+1u])-rc_vertex(1u,rigid_geometry[vb]));
            let axis = cross(u,v); if dot(axis,axis) < 1e-12 { continue; }
            var n = normalize(axis); let a = rc_interval(0u,n); let b = rc_interval(1u,n);
            var separation = b.x-a.y; if a.x-b.y > separation { separation = a.x-b.y; n = -n; }
            if separation > margin { return result; }
            if separation > best+tolerance { best = separation; normal = n; reference = RIGID_NONE; }
        }
    }
    if !finite4(vec4<f32>(normal,best)) { atomicOr(&status[0],RIGID_FAULT); return result; }
    result.normal = vec4<f32>(normal,0.0);
    if reference == RIGID_NONE {
        let points = contact_segment_witnesses(rc_support_segment(0u,normal,tolerance),rc_support_segment(1u,-normal,tolerance));
        result.a[0] = points[0]; result.b[0] = points[1]; result.normal.w = 1.0; return result;
    }
    let ri = reference_side; let ii = 1u-ri;
    let n = normal*select(1.0,-1.0,ri == 1u);
    let ti = rc_topology(ii); var incident = ti.x; var least = 3.402823e38; var face = ti.x;
    for (var j = 0u; j < ti.y; j++) {
        let d = dot(rc_face_normal(ii,face),n);
        if d < least { least = d; incident = face; }
        face += 4u+rigid_geometry[face];
    }
    var polygon: ContactPolygon;
    for (var j = 0u; j < rigid_geometry[incident]; j++) { contact_push(&polygon,rc_vertex(ii,rigid_geometry[incident+4u+j])); }
    let count = rigid_geometry[reference]; let root = rc_vertex(ri,rigid_geometry[reference+4u]);
    for (var j = 0u; j < count; j++) {
        let a = rc_vertex(ri,rigid_geometry[reference+4u+j]);
        let b = rc_vertex(ri,rigid_geometry[reference+4u+(j+1u)%count]);
        polygon = contact_clip(polygon,a,cross(b-a,n));
    }
    var candidates: ContactPolygon; var midpoints: array<vec3<f32>,64>; var depths: array<f32,64>;
    for (var j = 0u; j < polygon.count; j++) {
        let p = polygon.points[j]; let distance = dot(p-root,n);
        if distance <= margin {
            let k = candidates.count; contact_push(&candidates,p); depths[k] = -distance; midpoints[k] = p-n*(0.5*distance);
        }
    }
    var chosen: array<u32,4>;
    for (var k = 0u; k < min(candidates.count,4u); k++) {
        var pick = RIGID_NONE; var spread = -1.0; var depth = -3.402823e38;
        for (var j = 0u; j < candidates.count; j++) {
            var used = false; var distance = 3.402823e38;
            for (var l = 0u; l < k; l++) {
                used = used || chosen[l] == j; distance = min(distance,length(midpoints[j]-midpoints[chosen[l]]));
            }
            if used { continue; }
            if pick == RIGID_NONE || (k == 0u && depths[j] > depth+tolerance)
                || (k > 0u && (distance > spread+tolerance || (abs(distance-spread) <= tolerance && depths[j] > depth+tolerance))) {
                pick = j; spread = distance; depth = depths[j];
            }
        }
        chosen[k] = pick; let p = candidates.points[pick]; let q = p+depths[pick]*n;
        result.a[k] = select(q,p,ri == 1u); result.b[k] = select(p,q,ri == 1u); result.normal.w += 1.0;
    }
    return result;
}

// Closest point to `p` on the fiber face at `face`, all in the fiber pose frame.
fn rc_closest_on_face(p: vec3<f32>,face: u32,n: vec3<f32>) -> vec3<f32> {
    let f = fibers[rc_fiber]; let count = rigid_geometry[face];
    let q = p-n*dot(n,p-vertices[f.vertices.x+rigid_geometry[face+4u]].xyz);
    var inside = true;
    for (var i = 0u; i < count; i++) {
        let a = vertices[f.vertices.x+rigid_geometry[face+4u+i]].xyz;
        let b = vertices[f.vertices.x+rigid_geometry[face+4u+(i+1u)%count]].xyz;
        if dot(cross(b-a,q-a),n) < 0.0 { inside = false; }
    }
    if inside { return q; }
    var best = q; var nearest = 3.402823e38;
    for (var i = 0u; i < count; i++) {
        let a = vertices[f.vertices.x+rigid_geometry[face+4u+i]].xyz;
        let b = vertices[f.vertices.x+rigid_geometry[face+4u+(i+1u)%count]].xyz;
        let t = clamp(dot(p-a,b-a)/dot(b-a,b-a),0.0,1.0); let x = a+(b-a)*t;
        if dot(x-p,x-p) < nearest { nearest = dot(x-p,x-p); best = x; }
    }
    return best;
}

// Fiber cell against a sphere: normal from the cell to the sphere and the world
// witnesses on both, in a one-point manifold when the gap is within `margin`.
fn rc_sphere(center: vec3<f32>,radius: f32,margin: f32,position: vec3<f32>,q: vec4<f32>) -> RigidManifold {
    var result: RigidManifold;
    let c = rot(conj(q),center-position); let t = rc_topology(0u); let f = fibers[rc_fiber];
    var deepest = -3.402823e38; var deepest_normal = vec3<f32>(0.0,1.0,0.0);
    var nearest = -1.0; var witness = vec3<f32>(0.0); var face = t.x;
    for (var j = 0u; j < t.y; j++) {
        let n = geometry3(face+1u); let d = dot(n,c-vertices[f.vertices.x+rigid_geometry[face+4u]].xyz);
        if d > deepest { deepest = d; deepest_normal = n; }
        if d > 0.0 {
            let p = rc_closest_on_face(c,face,n); let distance = length(p-c);
            if nearest < 0.0 || distance < nearest { nearest = distance; witness = p; }
        }
        face += 4u+rigid_geometry[face];
    }
    var distance = deepest; var normal = deepest_normal; var point = c-deepest_normal*deepest;
    if nearest > 1e-12 { distance = nearest; normal = (c-witness)/nearest; point = witness; }
    if distance-radius > margin { return result; }
    let world = rot(q,normal);
    result.normal = vec4<f32>(world,1.0); result.a[0] = position+rot(q,point); result.b[0] = center-world*radius;
    return result;
}

fn rigid_push(index: u32,write: bool,fiber: u32,body: u32,normal: vec3<f32>,a: vec3<f32>,b: vec3<f32>,friction: f32) {
    if !write { return; }
    if index >= rigid.counts.w { atomicOr(&status[0],RIGID_FAULT); return; }
    let m = motions[fiber]; let f = fibers[fiber]; let body_state = rigid_bodies[body];
    let fiber_position = m.center.xyz-rot(m.rotation,f.com_mass.xyz);
    let body_position = body_state.center.xyz-rot(body_state.rotation,body_state.local_com.xyz);
    rigid_contacts[index] = RigidContact(vec4<u32>(fiber,body,0u,0u),vec4<f32>(normal,friction),
        vec4<f32>(rot(conj(m.rotation),a-fiber_position),0.0),vec4<f32>(rot(conj(body_state.rotation),b-body_position),0.0));
}

// Contacts of one fiber-collider pair at the predicted fiber pose; writes them from
// `base` when `write` is set and returns their count.
fn rigid_pair(pair: u32,base: u32,write: bool) -> u32 {
    let fi = pair/rigid.counts.y; let ci = pair%rigid.counts.y;
    let f = fibers[fi]; let m = motions[fi]; let c = rigid_colliders[ci]; let bi = c.info.y; let b = rigid_bodies[bi];
    let fq = m.rotation; let fpos = m.center.xyz-rot(fq,f.com_mass.xyz);
    let bpos = b.center.xyz-rot(b.rotation,b.local_com.xyz);
    let cq = mul(b.rotation,c.rotation); let cpos = bpos+rot(b.rotation,c.position.xyz);
    let margin = rigid.margin.x; let friction = c.position.w;
    var flo = vec3<f32>(3.402823e38); var fhi = vec3<f32>(-3.402823e38);
    for (var v = 0u; v < f.vertices.y; v++) {
        let p = fpos+rot(fq,vertices[f.vertices.x+v].xyz); flo = min(flo,p); fhi = max(fhi,p);
    }
    let kind = c.info.x;
    var clo = vec3<f32>(-3.402823e38); var chi = vec3<f32>(3.402823e38);
    if kind == RIGID_BALL { clo = cpos-vec3<f32>(c.shape.x); chi = cpos+vec3<f32>(c.shape.x); }
    if kind == RIGID_CAPSULE {
        let axis = rot(cq,vec3<f32>(0.0,c.shape.x,0.0));
        clo = min(cpos-axis,cpos+axis)-vec3<f32>(c.shape.y); chi = max(cpos-axis,cpos+axis)+vec3<f32>(c.shape.y);
    }
    if kind == RIGID_POLYTOPE {
        clo = vec3<f32>(3.402823e38); chi = vec3<f32>(-3.402823e38);
        for (var v = 0u; v < c.info.w; v++) {
            let p = cpos+rot(cq,geometry3(c.info.z+3u*v)); clo = min(clo,p); chi = max(chi,p);
        }
    }
    let gap = max(clo-fhi,flo-chi);
    if max(gap.x,max(gap.y,gap.z)) > margin { return 0u; }
    rc_fiber = fi; rc_collider = ci;
    var count = 0u;
    if kind == RIGID_POLYTOPE {
        rc_rotation[0] = fq; rc_rotation[1] = cq; rc_offset[0] = vec3<f32>(0.0); rc_offset[1] = cpos-fpos;
        let manifold = rc_manifold(margin);
        for (var k = 0u; k < u32(manifold.normal.w); k++) {
            rigid_push(base+count,write,fi,bi,manifold.normal.xyz,fpos+manifold.a[k],fpos+manifold.b[k],friction); count++;
        }
    }
    if kind == RIGID_BALL {
        let manifold = rc_sphere(cpos,c.shape.x,margin,fpos,fq);
        if manifold.normal.w > 0.0 { rigid_push(base+count,write,fi,bi,manifold.normal.xyz,manifold.a[0],manifold.b[0],friction); count++; }
    }
    if kind == RIGID_CAPSULE {
        let spheres = u32(c.shape.z);
        for (var k = 0u; k < spheres; k++) {
            let t = f32(k)/f32(spheres-1u)*2.0-1.0;
            let center = cpos+rot(cq,vec3<f32>(0.0,t*c.shape.x,0.0));
            let manifold = rc_sphere(center,c.shape.y,margin,fpos,fq);
            if manifold.normal.w > 0.0 { rigid_push(base+count,write,fi,bi,manifold.normal.xyz,manifold.a[0],manifold.b[0],friction); count++; }
        }
    }
    if kind == RIGID_HALF_SPACE {
        let n = rot(cq,c.shape.xyz);
        for (var v = 0u; v < f.vertices.y; v++) {
            let a = fpos+rot(fq,vertices[f.vertices.x+v].xyz); let height = dot(n,a-cpos);
            if height <= margin { rigid_push(base+count,write,fi,bi,-n,a,a-n*height,friction); count++; }
        }
    }
    return count;
}

@compute @workgroup_size(64)
fn rigid_count(@builtin(global_invocation_id) id: vec3<u32>) {
    if atomicLoad(&status[0]) != 0u { return; }
    for (var pair = id.x; pair < rigid.pairs.x; pair += rigid.pairs.y) { rigid_offsets[pair] = rigid_pair(pair,0u,false); }
}
@compute @workgroup_size(256)
fn rigid_scan(@builtin(local_invocation_id) id: vec3<u32>) {
    let pairs = rigid.pairs.x; let chunk = (pairs+255u)/256u;
    let first = min(id.x*chunk,pairs); let last = min(first+chunk,pairs);
    var count = 0u;
    for (var pair = first; pair < last; pair++) { count += rigid_offsets[pair]; }
    rigid_sums[id.x] = count;
    workgroupBarrier();
    for (var stride = 1u; stride < 256u; stride *= 2u) {
        var value = rigid_sums[id.x];
        if id.x >= stride { value += rigid_sums[id.x-stride]; }
        workgroupBarrier();
        rigid_sums[id.x] = value;
        workgroupBarrier();
    }
    var slot = rigid_sums[id.x]-count;
    for (var pair = first; pair < last; pair++) { let n = rigid_offsets[pair]; rigid_offsets[pair] = slot; slot += n; }
    if id.x == 255u {
        rigid_offsets[pairs] = rigid_sums[255];
        if rigid_sums[255] > rigid.counts.w { atomicOr(&status[0],RIGID_FAULT); }
    }
}
@compute @workgroup_size(64)
fn rigid_detect(@builtin(global_invocation_id) id: vec3<u32>) {
    if atomicLoad(&status[0]) != 0u { return; }
    for (var pair = id.x; pair < rigid.pairs.x; pair += rigid.pairs.y) { rigid_pair(pair,rigid_offsets[pair],true); }
}

// One Gauss-Seidel sweep over the pins, then over the contacts, in list order.
@compute @workgroup_size(1)
fn rigid_project() {
    if atomicLoad(&status[0]) != 0u { return; }
    let dt = params.step.x;
    for (var p = 0u; p < rigid.counts.z; p++) {
        var pin = rigid_pins[p]; let fi = pin.info.x; let bi = pin.info.y; let f = fibers[fi];
        var m = motions[fi]; var b = rigid_bodies[bi];
        for (var axis = 0u; axis < pin.info.z; axis++) {
            let r = pin_row(pin,m,f,b,axis); let w = rigid_weight(r,m,f,b); if w == 0.0 { continue; }
            let alpha = r.compliance/(dt*dt);
            let dl = (-r.value-alpha*pin_lambda(pin,axis))/(w+alpha);
            if !finite4(vec4<f32>(dl,0.0,0.0,0.0)) { atomicOr(&status[0],RIGID_FAULT); return; }
            if axis < 3u { pin.lambda0[axis] += dl; } else { pin.lambda1[axis-3u] += dl; }
            m = correction(m,f,r.la,r.aa,dl); body_shift(&b,r.lb,r.ab,dl);
            b.linear_impulse += vec4<f32>(r.lb*(dl/dt),0.0); b.angular_impulse += vec4<f32>(r.ab*(dl/dt),0.0);
        }
        motions[fi] = m; rigid_bodies[bi] = b; rigid_pins[p] = pin;
    }
    let total = min(rigid_offsets[rigid.pairs.x],rigid.counts.w);
    for (var k = 0u; k < total; k++) {
        var c = rigid_contacts[k]; let fi = c.info.x; let bi = c.info.y; let f = fibers[fi];
        var m = motions[fi]; var b = rigid_bodies[bi];
        let r = rigid_contact_row(c,c.normal.xyz,m,f,b); let w = rigid_weight(r,m,f,b); if w == 0.0 { continue; }
        var dl = max(c.fiber_anchor.w-r.value/w,0.0)-c.fiber_anchor.w;
        let angle = max(length(inverse_apply(f,m.rotation,r.aa)),length(body_inverse(b,r.ab)))*abs(dl);
        if angle > 0.2 { dl *= 0.2/angle; }
        if !finite4(vec4<f32>(dl,0.0,0.0,0.0)) { atomicOr(&status[0],RIGID_FAULT); return; }
        c.fiber_anchor.w += dl;
        m = correction(m,f,r.la,r.aa,dl); body_shift(&b,r.lb,r.ab,dl);
        b.linear_impulse += vec4<f32>(r.lb*(dl/dt),0.0); b.angular_impulse += vec4<f32>(r.ab*(dl/dt),0.0);
        motions[fi] = m; rigid_bodies[bi] = b; rigid_contacts[k] = c;
    }
}
@compute @workgroup_size(64)
fn rigid_finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x; if i >= rigid.counts.x || atomicLoad(&status[0]) != 0u { return; }
    var b = rigid_bodies[i]; let dt = params.step.x;
    b.velocity += vec4<f32>((b.center.xyz-b.start_center.xyz)/dt,0.0);
    b.omega += vec4<f32>(logarithm(mul(b.rotation,conj(b.start_rotation)))/dt,0.0);
    rigid_bodies[i] = b;
}
// Inelastic normal and Coulomb friction impulses of the active contacts, in list order.
@compute @workgroup_size(1)
fn rigid_velocities() {
    if atomicLoad(&status[0]) != 0u { return; }
    let dt = params.step.x; let total = min(rigid_offsets[rigid.pairs.x],rigid.counts.w);
    for (var k = 0u; k < total; k++) {
        let c = rigid_contacts[k]; if c.fiber_anchor.w == 0.0 { continue; }
        let fi = c.info.x; let bi = c.info.y; let f = fibers[fi]; var m = motions[fi]; var b = rigid_bodies[bi];
        let n = c.normal.xyz;
        let ra = rot(m.rotation,c.fiber_anchor.xyz-f.com_mass.xyz);
        let rb = rot(b.rotation,c.body_anchor.xyz-b.local_com.xyz);
        let normal_row = rigid_contact_row(c,n,m,f,b); let w = rigid_weight(normal_row,m,f,b); if w == 0.0 { continue; }
        let relative = b.velocity.xyz+cross(b.omega.xyz,rb)-m.velocity.xyz-cross(m.omega.xyz,ra);
        let normal_impulse = -dot(relative,n)/w;
        m = fiber_kick(m,f,normal_row.la,normal_row.aa,normal_impulse); body_kick(&b,normal_row.lb,normal_row.ab,normal_impulse);
        let velocity = b.velocity.xyz+cross(b.omega.xyz,rb)-m.velocity.xyz-cross(m.omega.xyz,ra);
        let tangent = velocity-n*dot(velocity,n); let speed = length(tangent);
        if speed > 0.0 && c.normal.w != 0.0 {
            let t = tangent/speed;
            let row = Row(0.0,0.0,-t,t,-cross(ra,t),cross(rb,t)); let wt = rigid_weight(row,m,f,b);
            if wt != 0.0 {
                let impulse = -min(speed/wt,c.normal.w*max(c.fiber_anchor.w/dt+normal_impulse,0.0));
                m = fiber_kick(m,f,row.la,row.aa,impulse); body_kick(&b,row.lb,row.ab,impulse);
            }
        }
        motions[fi] = m; rigid_bodies[bi] = b;
    }
}
// Mean load of each pin over the step, acting on its body.
@compute @workgroup_size(64)
fn rigid_report(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = id.x; if p >= rigid.counts.z || atomicLoad(&status[0]) != 0u { return; }
    var pin = rigid_pins[p]; let fi = pin.info.x; let f = fibers[fi]; let m = motions[fi]; let b = rigid_bodies[pin.info.y];
    let dt2 = params.step.x*params.step.x; var force = vec3<f32>(0.0); var torque = vec3<f32>(0.0);
    for (var axis = 0u; axis < pin.info.z; axis++) {
        let r = pin_row(pin,m,f,b,axis); let lambda = pin_lambda(pin,axis);
        force += r.lb*(lambda/dt2); torque += r.ab*(lambda/dt2);
    }
    pin.force = vec4<f32>(force,0.0); pin.torque = vec4<f32>(torque,0.0); rigid_pins[p] = pin;
}
