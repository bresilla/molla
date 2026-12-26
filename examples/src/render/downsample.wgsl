@group(0) @binding(0) var frame: texture_2d<f32>;
@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i&1u)*4.0-1.0,f32(i>>1u)*4.0-1.0,0.0,1.0);
}
// Separable four-tap filter over the 2x2 block of a pixel and its border, averaged in linear light.
@fragment fn fragment(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(frame));
    let base = vec2<i32>(position.xy)*2-1;
    let weights = array<f32,4>(0.06,0.44,0.44,0.06);
    var sum = vec3<f32>(0.0);
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let texel = textureLoad(frame,clamp(base+vec2<i32>(x,y),vec2<i32>(0),size-1),0).rgb;
            sum += weights[x]*weights[y]*pow(texel,vec3<f32>(2.2));
        }
    }
    return vec4<f32>(pow(sum,vec3<f32>(1.0/2.2)),1.0);
}
