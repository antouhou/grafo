/// Gaussian blur radius and sigma in input texture pixels.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BlurParams {
    pub radius: f32,
    pub sigma: f32,
}

impl BlurParams {
    pub fn new(radius: f32) -> Self {
        Self {
            radius,
            sigma: radius / 3.0,
        }
    }
}

/// All passes share one uniform buffer, so radius and sigma must match `BlurParams`.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DropShadowParams {
    pub radius: f32,
    pub sigma: f32,
    /// Shadow displacement in input texture pixels.
    pub offset: [f32; 2],
    /// Premultiplied RGBA.
    pub color: [f32; 4],
}

/// Horizontal Gaussian blur pass with direction `(1,0)`
pub const HORIZONTAL_BLUR_WGSL: &str = concat!(
    "const DIRECTION: vec2<f32> = vec2<f32>(1.0, 0.0);\n",
    include_str!("gaussian_blur.wgsl"),
);

/// Vertical Gaussian blur pass with direction `(0,1)`
pub const VERTICAL_BLUR_WGSL: &str = concat!(
    "const DIRECTION: vec2<f32> = vec2<f32>(0.0, 1.0);\n",
    include_str!("gaussian_blur.wgsl"),
);

/// Offsets and colors the alpha mask produced by the blur passes.
pub const SHADOW_TINT_WGSL: &str = r#"
struct DropShadowParams {
    radius: f32,
    sigma: f32,
    offset: vec2<f32>,
    color: vec4<f32>,
}
@group(1) @binding(0) var<uniform> params: DropShadowParams;

@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let dimensions = vec2<f32>(textureDimensions(mask));
    let coverage = textureSample(mask, s_input, uv - params.offset / dimensions).a;
    return params.color * coverage;
}
"#;

/// Single-pass no-op effect used to validate backdrop capture placement without blur math.
pub const PASSTHROUGH_WGSL: &str = r#"
@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return textureSample(image, s_input, uv);
}
"#;

/// Colors composited content magenta while retaining its alpha.
pub const CONTENT_ALPHA_WGSL: &str = r#"
@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let alpha = textureSample(image, s_input, uv).a;
    return vec4<f32>(alpha, 0.0, alpha, alpha);
}
"#;

/// Reads the left capture margin at a distance independent of the physical scale.
pub const LEFT_CAPTURE_MARGIN_WGSL: &str = r#"
@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return textureSample(image, s_input, uv - vec2<f32>(0.25, 0.0));
}
"#;

/// Warps the backdrop with sharp waves that a later capture can blur.
pub const WAVE_DISTORTION_WGSL: &str = r#"
@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let dimensions = vec2<f32>(textureDimensions(backdrop));
    let position = uv * dimensions;
    let displacement = vec2<f32>(
        4.0 * sin(position.y * 0.45),
        2.0 * sin(position.x * 0.35),
    );
    return textureSample(backdrop, s_input, uv + displacement / dimensions);
}
"#;

/// Samples padded capture edges and makes transparent offscreen pixels visible as black.
pub const PADDED_BACKDROP_SAMPLING_WGSL: &str = r#"
@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let width = f32(textureDimensions(backdrop).x);
    let offset = select(7.0, -7.0, uv.x < 0.25) / width;
    let sampled = textureSample(backdrop, s_input, uv + vec2<f32>(offset, 0.0));
    return vec4<f32>(sampled.rgb, 1.0);
}
"#;

/// Opaque blue eight-pixel drop used by cached shape mask effect regression tiles.
pub const SHAPE_DROP_WGSL: &str = r#"
@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let dimensions = vec2<f32>(textureDimensions(mask));
    let coverage = textureSample(mask, s_input, uv - vec2<f32>(8.0) / dimensions).a;
    return vec4<f32>(0.0, 0.0, coverage, coverage);
}
"#;

/// Makes a captured texture distinguishable from the unchanged scene behind it.
pub const ROTATE_COLOR_CHANNELS_WGSL: &str = r#"
@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let color = textureSample(image, s_input, uv);
    return vec4<f32>(color.b, color.r, color.g, color.a);
}
"#;
pub const CONSTANT_GRAY_WGSL: &str = r#"
@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(0.4, 0.4, 0.4, 1.0);
}
"#;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DissolveParams {
    pub progress: f32,
    pub glow_offset: f32,
    pub glow_width: f32,
    pub core_width: f32,
}

/// The map stores the progress at which each texel changes images.
pub const DISSOLVE_MAP_WGSL: &str = r#"
struct DissolveParams {
    progress: f32,
    glow_offset: f32,
    glow_width: f32,
    core_width: f32,
}
@group(1) @binding(0) var<uniform> params: DissolveParams;

@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let position = vec2<i32>(uv * vec2<f32>(textureDimensions(thresholds)));
    let distance = params.progress - textureLoad(thresholds, position, 0).r;
    let reveal = step(0.0, distance);
    let glow = 1.0 - smoothstep(params.glow_width / 3.0, params.glow_width, abs(distance + params.glow_offset));
    let core = 1.0 - smoothstep(params.core_width / 3.0, params.core_width, abs(distance));
    return vec4<f32>(reveal, glow, core, 1.0);
}
"#;

pub const DISSOLVE_WGSL: &str = r#"
@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let day = textureSample(original, s_input, uv);
    let night = textureSample(destination, s_input, uv);
    let edge = textureSample(transition, s_input, uv);
    let flame = mix(vec3<f32>(1.0, 0.21, 0.01), vec3<f32>(1.0, 0.94, 0.62), edge.b);
    let color = mix(day.rgb, night.rgb * day.a, edge.r);
    return vec4<f32>(mix(color, flame * day.a, edge.g), day.a);
}
"#;

/// Red and green store signed horizontal and vertical offsets around 0.5.
pub const REFRACTION_WGSL: &str = r#"
@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let offset = textureSample(displacement, s_input, uv).rg - 0.5;
    let glass = textureSample(backdrop, s_input, uv + offset * 0.4);
    let position = uv * 2.0 - 1.0;
    let radius = length(position);
    let rim = smoothstep(0.87, 0.91, radius);
    let highlight = smoothstep(0.93, 0.97, radius);
    let glint = (1.0 - smoothstep(0.016, 0.046, abs(radius - 0.83)))
        * step(max(position.x, position.y), -0.2);
    let color = mix(glass.rgb, vec3<f32>(0.007, 0.007, 0.03), rim);
    return vec4<f32>(mix(color, vec3<f32>(1.0, 0.95, 0.82), highlight + glint), 1.0);
}
"#;

/// Convolve the padded mask with the aperture at its native texel size.
pub const BOKEH_WGSL: &str = r#"
@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(aperture));
    let texel = 1.0 / vec2<f32>(textureDimensions(mask));
    var light = vec4<f32>(0.0);
    for (var y = 0; y < size.y; y++) {
        for (var x = 0; x < size.x; x++) {
            let position = vec2<i32>(x, y);
            let offset = vec2<f32>(position - size / 2) * texel;
            let coverage = textureSampleLevel(mask, s_input, uv - offset, 0.0).a;
            if (coverage > 0.0) {
                light += coverage * textureLoad(aperture, position, 0);
            }
        }
    }
    // Each light in the source covers four pixels.
    return light * 0.25;
}
"#;
