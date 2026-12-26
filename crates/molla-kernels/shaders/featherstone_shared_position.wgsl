fn position_round(child: u32, value: f32) -> f32 {
    atomicStore(&position_rounding_scratch[position_rounding_lane], bitcast<u32>(value));
    return bitcast<f32>(atomicAdd(&position_rounding_scratch[position_rounding_lane], 0u));
}
