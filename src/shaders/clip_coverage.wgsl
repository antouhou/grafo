override uses_clip_mask: bool = false;

@group(0) @binding(4) var<storage, read> clip_mask: array<u32>;

fn resolve_clip_coverage(position: vec2<f32>, target_origin: vec2<f32>) -> f32 {
    if !uses_clip_mask { return 1.0; }
    let pixel = vec2<i32>(floor(position + target_origin));
    let minimum = vec2<i32>(bitcast<i32>(clip_mask[0]), bitcast<i32>(clip_mask[1]));
    let maximum = vec2<i32>(bitcast<i32>(clip_mask[2]), bitcast<i32>(clip_mask[3]));
    if any(pixel < minimum) || any(pixel >= maximum) { discard; }
    let origin = vec2<i32>(bitcast<i32>(clip_mask[4]), bitcast<i32>(clip_mask[5]));
    let offset = vec2<u32>(pixel - origin);
    let cell = clip_mask[8u + (offset.y / 8u) * clip_mask[6] + offset.x / 8u];
    if cell == 0u { discard; }
    if cell == 1u { return 1.0; }
    let value = bitcast<f32>(clip_mask[clip_mask[7] + (cell - 2u) * 64u + (offset.y % 8u) * 8u + offset.x % 8u]);
    if value == 0.0 { discard; }
    return value;
}
