struct CoverageInstanceInput {
    @location(1) color: vec4<f32>,
    @location(7) paint_col0: vec3<f32>,
    @location(8) paint_col1: vec3<f32>,
    @location(12) paint_col2: vec3<f32>,
    @location(9) texture_cubic_coefficients: vec4<f32>,
    @location(10) texture_uv_transform_layer0: vec4<f32>,
    @location(11) texture_uv_transform_layer1: vec4<f32>,
    @location(13) coverage_translation: vec2<f32>,
};

struct CoverageCoordinates {
    model_position: vec3<f32>,
    texture_position: vec3<f32>,
};

fn coverage_coordinates(vertex: CoverageGeometryVertex) -> CoverageCoordinates {
    let mapping = coverage_projections[vertex.projection_index];
    let delta = vertex.position - vec2<f32>(mapping.screen_origin_x, mapping.screen_origin_y);
    let model = mapping.model_origin + mapping.model_dx * delta.x + mapping.model_dy * delta.y;
    var output: CoverageCoordinates;
    output.model_position = model;
    output.texture_position = vec3<f32>((model.xy - mapping.local_origin * model.z) / mapping.local_size, model.z);
    return output;
}

fn coverage_clip_position(position: vec2<f32>) -> vec4<f32> {
    let size = uniforms.canvas_size * uniforms.scale_factor;
    let target_position = position - uniforms.target_origin;
    return vec4<f32>(2.0 * target_position.x / size.x - 1.0, 1.0 - 2.0 * target_position.y / size.y, 0.0, 1.0);
}

fn coverage_vertex(input: CoverageInstanceInput, vertex: CoverageGeometryVertex, coordinates: CoverageCoordinates) -> VertexOutput {
    var output: VertexOutput;
    output.position = coverage_clip_position(vertex.position + input.coverage_translation);
    output.color = input.color;
    let texture_position = coordinates.texture_position;
    output.layer0_uv_transform = input.texture_uv_transform_layer0;
    output.layer1_uv_transform = input.texture_uv_transform_layer1;
    output.texture_cubic_coefficients = input.texture_cubic_coefficients;
    output.shape_tex_coords = texture_position;
    output.coverage_start = vertex.coverage_start;
    output.coverage_origin = input.coverage_translation + vec2<f32>(vertex.tile_origin) - uniforms.target_origin;
    return output;
}

@vertex
fn vs_coverage_gradient(input: CoverageInstanceInput, @builtin(vertex_index) vertex_index: u32) -> GradientVertexOutput {
    let vertex = coverage_geometry_vertex(vertex_index);
    let coordinates = coverage_coordinates(vertex);
    let base = coverage_vertex(input, vertex, coordinates);
    var output: GradientVertexOutput;
    output.position = base.position;
    output.color = base.color;
    output.layer0_uv_transform = base.layer0_uv_transform;
    output.layer1_uv_transform = base.layer1_uv_transform;
    output.texture_cubic_coefficients = base.texture_cubic_coefficients;
    output.paint_position = mat3x3<f32>(input.paint_col0, input.paint_col1, input.paint_col2) * coordinates.model_position;
    output.screen_pos = (vertex.position + input.coverage_translation) / uniforms.scale_factor;
    output.shape_tex_coords = base.shape_tex_coords;
    output.coverage_start = base.coverage_start;
    output.coverage_origin = base.coverage_origin;
    return output;
}

@vertex
fn vs_coverage(input: CoverageInstanceInput, @builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let vertex = coverage_geometry_vertex(vertex_index);
    return coverage_vertex(input, vertex, coverage_coordinates(vertex));
}
