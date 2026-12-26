// The f32 `value` behind a sign mask taken from `key`, a run-time word below 2^31.
// The mask is zero at run time but unknown to the compiler, so no algebraic rewrite
// reaches across the rounding.
fn opaque_round(key: u32, value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ (key & 0x80000000u));
}
