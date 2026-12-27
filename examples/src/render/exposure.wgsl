struct Frame {
    // Pictures added before, weight of the last video frame, number of sharp areas.
    count: f32,
    weight: f32,
    areas: f32,
    unused: f32,
    sharp: array<vec4<f32>,16>,
}
@group(0) @binding(0) var<uniform> frame: Frame;
// The new picture, or the light of the last video frame.
@group(0) @binding(1) var picture: texture_2d<f32>;
@group(0) @binding(2) var light: texture_2d<f32>;

@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i&1u)*4.0-1.0,f32(i>>1u)*4.0-1.0,0.0,1.0);
}
fn linear(v: vec3<f32>) -> vec3<f32> {
    return select(pow((v+0.055)/1.055,vec3<f32>(2.4)),v/12.92,v<=vec3<f32>(0.04045));
}
fn encoded(l: vec3<f32>) -> vec3<f32> {
    return select(1.055*pow(l,vec3<f32>(1.0/2.4))-0.055,l*12.92,l<=vec3<f32>(0.0031308));
}
// Light of all pictures so far.
@fragment fn add(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(position.xy);
    let fresh = linear(textureLoad(picture,at,0).rgb);
    let before = textureLoad(light,at,0).rgb;
    return vec4<f32>(select(before,vec3<f32>(0.0),frame.count<0.5)+fresh,1.0);
}
struct Developed {
    @location(0) shown: vec4<f32>,
    @location(1) kept: vec4<f32>,
}
// Mean light of the video frame, with the last one showing through outside the sharp areas.
@fragment fn develop(@builtin(position) position: vec4<f32>) -> Developed {
    let at = vec2<i32>(position.xy);
    let fresh = textureLoad(light,at,0).rgb/frame.count;
    var weight = frame.weight;
    for (var i = 0; i < i32(frame.areas); i++) {
        let area = frame.sharp[i];
        if (all(position.xy>=area.xy) && all(position.xy<area.zw)) {
            weight = 0.0;
        }
    }
    let shown = (fresh+weight*textureLoad(picture,at,0).rgb)/(1.0+weight);
    return Developed(vec4<f32>(encoded(shown),1.0),vec4<f32>(fresh,1.0));
}
