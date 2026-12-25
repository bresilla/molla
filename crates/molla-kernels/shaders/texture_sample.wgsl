// Texel (x, y) of the texture at `first`, wrapped or clamped like texture::Texture::texel.
fn texel(first: u32, size: vec2<i32>, clamped: bool, x: i32, y: i32) -> vec3<f32> {
    var at = vec2<i32>((x + size.x) % size.x, (y + size.y) % size.y);
    if clamped { at = clamp(vec2<i32>(x, y), vec2<i32>(0), size - 1); }
    return shape_color[first + u32(at.y * size.x + at.x)].xyz;
}

// Texture sample of shape record `record` at hit UV `uv`; see texture::Texture::sample.
fn sample_texture(record: u32, uv: vec2<f32>) -> vec3<f32> {
    let transform = shape_color[record];
    let info = bitcast<vec4<u32>>(shape_color[record + 1u]);
    let st_raw = uv * transform.xy + transform.zw;
    let size = vec2<i32>(i32(info.y), i32(info.z));
    let sizef = vec2<f32>(size);
    let clamped = (info.w & 2u) != 0u;
    var st = st_raw - floor(st_raw);
    if clamped { st = clamp(st_raw, vec2<f32>(0.0), vec2<f32>(1.0)); }
    if (info.w & 1u) == 0u {
        let cell = min(floor(st * sizef), sizef - 1.0);
        return texel(info.x, size, clamped, i32(cell.x), i32(cell.y));
    }
    let f = st * sizef - 0.5;
    let f0 = floor(f);
    let a = f - f0;
    let x = i32(f0.x);
    let y = i32(f0.y);
    let top = texel(info.x, size, clamped, x, y) * (1.0 - a.x) + texel(info.x, size, clamped, x + 1, y) * a.x;
    let bottom = texel(info.x, size, clamped, x, y + 1) * (1.0 - a.x) + texel(info.x, size, clamped, x + 1, y + 1) * a.x;
    return top * (1.0 - a.y) + bottom * a.y;
}

