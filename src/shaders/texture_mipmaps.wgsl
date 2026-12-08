@group(0) @binding(0) var source_texture: texture_2d<f32>;

@vertex
fn vertex_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[vertex_index], 0.0, 1.0);
}

@fragment
fn fragment_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let source_size = textureDimensions(source_texture);
    let destination_size = max(source_size / vec2<u32>(2u), vec2<u32>(1u));
    let scale = vec2<f32>(source_size) / vec2<f32>(destination_size);
    let pixel = floor(position.xy);
    let minimum = pixel * scale;
    let maximum = min((pixel + vec2<f32>(1.0)) * scale, vec2<f32>(source_size));
    let first = vec2<i32>(floor(minimum));
    let end = vec2<i32>(ceil(maximum));
    var color = vec4<f32>(0.0);
    for (var y = first.y; y < end.y; y += 1) {
        for (var x = first.x; x < end.x; x += 1) {
            let texel_minimum = vec2<f32>(f32(x), f32(y));
            let overlap = max(
                min(texel_minimum + vec2<f32>(1.0), maximum) - max(texel_minimum, minimum),
                vec2<f32>(0.0),
            );
            color += textureLoad(source_texture, vec2<i32>(x, y), 0) * overlap.x * overlap.y;
        }
    }
    let area = maximum - minimum;
    return color / (area.x * area.y);
}
