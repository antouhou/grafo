override uses_clip_mask: bool = false;

// An array needs to be inside a struct to be aligned. Aligning is needed so the shader can work on ANGLE/WebGL
struct ClipMaskArray {
    @align(16) values: array<u32>,
};

@group(0) @binding(4) var<storage, read> clip_mask: ClipMaskArray;

fn resolve_clip_coverage(position: vec2<f32>, target_origin: vec2<f32>) -> f32 {
    if !uses_clip_mask { return 1.0; }
    let pixel = vec2<i32>(floor(position + target_origin));
    let minimum = vec2<i32>(bitcast<i32>(clip_mask.values[0]), bitcast<i32>(clip_mask.values[1]));
    let maximum = vec2<i32>(bitcast<i32>(clip_mask.values[2]), bitcast<i32>(clip_mask.values[3]));
    if any(pixel < minimum) || any(pixel >= maximum) { discard; }
    let origin = vec2<i32>(bitcast<i32>(clip_mask.values[4]), bitcast<i32>(clip_mask.values[5]));
    let offset = vec2<u32>(pixel - origin);
    let cell = clip_mask.values[8u + (offset.y / 8u) * clip_mask.values[6] + offset.x / 8u];
    if cell == 0u { discard; }
    if cell == 1u { return 1.0; }
    let value = bitcast<f32>(clip_mask.values[clip_mask.values[7] + (cell - 2u) * 64u + (offset.y % 8u) * 8u + offset.x % 8u]);
    if value == 0.0 { discard; }
    return value;
}
