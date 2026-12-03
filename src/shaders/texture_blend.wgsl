override blend_mode: u32 = 0u;

struct LocalVertexInput {
    @location(0) position: vec2<f32>,
    @location(2) texture_coordinates: vec2<f32>,
    @location(3) transform_column0: vec4<f32>,
    @location(4) transform_column1: vec4<f32>,
    @location(5) transform_column2: vec4<f32>,
    @location(6) transform_column3: vec4<f32>,
    @location(10) source_uv_transform: vec4<f32>,
};

struct VertexOutput {
    @invariant @builtin(position) position: vec4<f32>,
    @location(0) raw_uv: vec2<f32>,
    @location(1) @interpolate(flat) source_uv_transform: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(1) @binding(0) var source_texture: texture_2d<f32>;
@group(1) @binding(1) var source_sampler: sampler;

@vertex
fn vs_local(input: LocalVertexInput) -> VertexOutput {
    let transform = mat4x4<f32>(
        input.transform_column0,
        input.transform_column1,
        input.transform_column2,
        input.transform_column3,
    );
    var output: VertexOutput;
    output.position = compute_vertex_position(input.position, transform, uniforms).clip_position;
    output.raw_uv = input.texture_coordinates;
    output.source_uv_transform = input.source_uv_transform;
    return output;
}

@vertex
fn vs_target(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let uv = vec2<f32>(f32((vertex_index << 1u) & 2u), f32(vertex_index & 2u));
    var output: VertexOutput;
    output.position = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    output.raw_uv = vec2<f32>(uv.x, 1.0 - uv.y);
    output.source_uv_transform = vec4<f32>(1.0, 1.0, 0.0, 0.0);
    return output;
}

fn sample_source(input: VertexOutput) -> vec4<f32> {
    let raw_uv = clamp(input.raw_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let source_uv = raw_uv * input.source_uv_transform.xy + input.source_uv_transform.zw;
    if any(source_uv < vec2<f32>(0.0)) || any(source_uv > vec2<f32>(1.0)) {
        return vec4<f32>(0.0);
    }
    return textureSampleLevel(source_texture, source_sampler, source_uv, 0.0);
}

fn luminosity(color: vec3<f32>) -> f32 {
    return dot(color, vec3<f32>(0.3, 0.59, 0.11));
}

fn saturation(color: vec3<f32>) -> f32 {
    return max(max(color.r, color.g), color.b) - min(min(color.r, color.g), color.b);
}

fn set_luminosity(color: vec3<f32>, brightness: f32, overlap_alpha: f32) -> vec3<f32> {
    let shifted_color = color + vec3<f32>(brightness - luminosity(color));
    let minimum = min(min(shifted_color.r, shifted_color.g), shifted_color.b);
    let maximum = max(max(shifted_color.r, shifted_color.g), shifted_color.b);
    let has_chroma = maximum > minimum;
    let adjusts_minimum = (minimum < 0.0) & (brightness != minimum) & has_chroma;
    let minimum_denominator = select(1.0, brightness - minimum, adjusts_minimum);
    let lower_adjusted = vec3<f32>(brightness)
        + (shifted_color - vec3<f32>(brightness)) * (brightness / minimum_denominator);
    let clipped_lower = select(shifted_color, lower_adjusted, adjusts_minimum);
    let adjusts_maximum = (maximum > overlap_alpha) & (maximum != brightness) & has_chroma;
    let maximum_denominator = select(1.0, maximum - brightness, adjusts_maximum);
    let upper_adjusted = vec3<f32>(brightness)
        + (clipped_lower - vec3<f32>(brightness))
            * ((overlap_alpha - brightness) / maximum_denominator);
    let clipped = select(clipped_lower, upper_adjusted, adjusts_maximum);
    return select(vec3<f32>(brightness), clipped, has_chroma);
}

fn set_saturation(color: vec3<f32>, amount: f32) -> vec3<f32> {
    let minimum = min(min(color.r, color.g), color.b);
    let maximum = max(max(color.r, color.g), color.b);
    let difference = maximum - minimum;
    let denominator = select(1.0, difference, difference > 0.0);
    return ((color - vec3<f32>(minimum)) / denominator) * amount;
}

fn color_dodge_overlap(destination: vec4<f32>, source: vec4<f32>) -> vec3<f32> {
    let denominator = vec3<f32>(source.a) - source.rgb;
    let has_zero_denominator = denominator == vec3<f32>(0.0);
    let safe_denominator = select(denominator, vec3<f32>(1.0), has_zero_denominator);
    let divided = destination.rgb * source.a / safe_denominator;
    let overlap = select(
        min(vec3<f32>(destination.a), divided),
        vec3<f32>(destination.a),
        has_zero_denominator,
    );
    return select(source.a * overlap, vec3<f32>(0.0), destination.rgb == vec3<f32>(0.0));
}

fn color_burn_overlap(destination: vec4<f32>, source: vec4<f32>) -> vec3<f32> {
    let has_zero_source = source.rgb == vec3<f32>(0.0);
    let denominator = select(source.rgb, vec3<f32>(1.0), has_zero_source);
    let divided = (vec3<f32>(destination.a) - destination.rgb) * source.a / denominator;
    let overlap = select(
        vec3<f32>(destination.a) - min(vec3<f32>(destination.a), divided),
        vec3<f32>(0.0),
        has_zero_source,
    );
    return source.a * select(
        overlap,
        vec3<f32>(destination.a),
        destination.rgb == vec3<f32>(destination.a),
    );
}

fn hard_light_overlap(destination: vec4<f32>, source: vec4<f32>) -> vec3<f32> {
    return select(
        2.0 * destination.rgb * source.rgb,
        vec3<f32>(source.a * destination.a)
            - 2.0 * (vec3<f32>(destination.a) - destination.rgb) * (vec3<f32>(source.a) - source.rgb),
        2.0 * source.rgb > vec3<f32>(source.a),
    );
}

fn soft_light_overlap(destination: vec4<f32>, source: vec4<f32>) -> vec3<f32> {
    let destination_alpha = select(destination.a, 1.0, destination.a == 0.0);
    let destination_squared = destination.rgb * destination.rgb;
    let source_difference = 2.0 * source.rgb - vec3<f32>(source.a);
    let dark_overlap = 2.0 * source.rgb * destination.rgb
        - source_difference * destination_squared / destination_alpha;
    let polynomial_overlap = destination.rgb * (6.0 * source.rgb - vec3<f32>(2.0 * source.a))
        - source_difference * destination_squared
            * (vec3<f32>(12.0 * destination.a) - 16.0 * destination.rgb)
            / (destination_alpha * destination_alpha);
    // The square root is unused for negative destination channels.
    let square_root = sqrt(max(destination.a * destination.rgb, vec3<f32>(0.0)));
    let light_overlap = 2.0 * destination.rgb * (vec3<f32>(source.a) - source.rgb)
        + source_difference * square_root;
    let brighter_overlap = select(
        polynomial_overlap,
        light_overlap,
        4.0 * destination.rgb > vec3<f32>(destination.a),
    );
    return select(dark_overlap, brighter_overlap, 2.0 * source.rgb > vec3<f32>(source.a));
}

fn blend_overlap(destination: vec4<f32>, source: vec4<f32>) -> vec3<f32> {
    switch blend_mode {
        case 14u: {
            return hard_light_overlap(source, destination);
        }
        case 15u: {
            return min(destination.rgb * source.a, source.rgb * destination.a);
        }
        case 16u: {
            return max(destination.rgb * source.a, source.rgb * destination.a);
        }
        case 17u: {
            return color_dodge_overlap(destination, source);
        }
        case 18u: {
            return color_burn_overlap(destination, source);
        }
        case 19u: {
            return hard_light_overlap(destination, source);
        }
        case 20u: {
            return soft_light_overlap(destination, source);
        }
        case 21u: {
            return abs(destination.rgb * source.a - source.rgb * destination.a);
        }
        case 23u: {
            return destination.rgb * source.rgb;
        }
        case 24u: {
            let source_overlap = source.rgb * destination.a;
            let destination_overlap = destination.rgb * source.a;
            return set_luminosity(
                set_saturation(source_overlap, saturation(destination_overlap)),
                luminosity(destination_overlap),
                source.a * destination.a,
            );
        }
        case 25u: {
            let source_overlap = source.rgb * destination.a;
            let destination_overlap = destination.rgb * source.a;
            return set_luminosity(
                set_saturation(destination_overlap, saturation(source_overlap)),
                luminosity(destination_overlap),
                source.a * destination.a,
            );
        }
        case 26u: {
            return set_luminosity(
                source.rgb * destination.a,
                luminosity(destination.rgb * source.a),
                source.a * destination.a,
            );
        }
        case 27u: {
            return set_luminosity(
                destination.rgb * source.a,
                luminosity(source.rgb * destination.a),
                source.a * destination.a,
            );
        }
        default: {
            return source.rgb * destination.a;
        }
    }
}

@fragment
fn fs_source(input: VertexOutput) -> @location(0) vec4<f32> {
    return sample_source(input) * resolve_clip_coverage(input.position.xy, uniforms.target_origin);
}

@fragment
fn fs_blend(input: VertexOutput, @builtin(sample_index) sample: u32) -> @location(0) vec4<f32> {
    let source = sample_source(input);
    if source.a == 0.0 {
        return vec4<f32>(0.0);
    }
    let destination = textureLoad(destination_texture, vec2<i32>(input.position.xy), i32(sample));
    // The attachment supplies the destination contribution.
    return vec4<f32>(
        (1.0 - destination.a) * source.rgb + blend_overlap(destination, source),
        source.a,
    ) * resolve_clip_coverage(input.position.xy, uniforms.target_origin);
}

fn porter_duff_result(source: vec4<f32>, destination: vec4<f32>) -> vec4<f32> {
    switch blend_mode {
        case 0u: { return vec4<f32>(0.0); }
        case 1u: { return source; }
        case 5u: { return source * destination.a; }
        case 6u: { return destination * source.a; }
        case 7u: { return source * (1.0 - destination.a); }
        case 10u: { return destination * source.a + source * (1.0 - destination.a); }
        case 12u: { return min(source + destination, vec4<f32>(1.0)); }
        default: { return destination; }
    }
}

@fragment
fn fs_covered_blend(input: VertexOutput, @builtin(sample_index) sample: u32) -> @location(0) vec4<f32> {
    let source = sample_source(input);
    let destination = textureLoad(destination_texture, vec2<i32>(input.position.xy), i32(sample));
    let coverage = resolve_clip_coverage(input.position.xy, uniforms.target_origin);
    return mix(destination, porter_duff_result(source, destination), coverage);
}
