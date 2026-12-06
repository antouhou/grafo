@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0)
    );
    return vec4<f32>(positions[index], 0.0, 1.0);
}

@fragment
fn fs_clear() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}

@group(0) @binding(0) var retained_image: texture_2d<f32>;

struct SurfacePresentationUniforms {
    hdr_headroom: f32,
    linear_output_scale: f32,
    _padding: vec2<f32>,
}

@group(1) @binding(0) var<uniform> presentation: SurfacePresentationUniforms;

override linear_output: bool = false;
override needs_linear_output_scale: bool = false;
override has_compression: bool = false;
override use_reinhard_compression: bool = false;
override clamp_to_sdr: bool = true;
override attachment_is_srgb: bool = false;
override straight_alpha: bool = false;
override premultiplied_alpha: bool = false;
override output_is_display_p3: bool = false;
override output_is_pq: bool = false;
override output_is_hlg: bool = false;
override reference_white_nits: f32 = 203.0;

// Linear sRGB to destination primaries, in column order.
const SRGB_TO_DISPLAY_P3 = mat3x3<f32>(
    vec3<f32>(0.8224621, 0.0331942, 0.0170826),
    vec3<f32>(0.1775380, 0.9668058, 0.0723974),
    vec3<f32>(0.0000000, 0.0000000, 0.9105199),
);

const SRGB_TO_BT2020 = mat3x3<f32>(
    vec3<f32>(0.627402, 0.069095, 0.016394),
    vec3<f32>(0.329292, 0.919544, 0.088028),
    vec3<f32>(0.043306, 0.011360, 0.895578),
);

fn surface_primaries(linear_srgb: vec3<f32>) -> vec3<f32> {
    if output_is_display_p3 {
        return SRGB_TO_DISPLAY_P3 * linear_srgb;
    }
    if output_is_pq || output_is_hlg {
        return SRGB_TO_BT2020 * linear_srgb;
    }
    return linear_srgb;
}

fn linear_to_pq(linear_bt2020: vec3<f32>) -> vec3<f32> {
    let normalized = clamp(
        linear_bt2020 * (reference_white_nits / 10000.0),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    let powered = pow(normalized, vec3<f32>(2610.0 / 16384.0));
    let numerator = 3424.0 / 4096.0 + (2413.0 / 128.0) * powered;
    let denominator = 1.0 + (2392.0 / 128.0) * powered;
    return pow(numerator / denominator, vec3<f32>(2523.0 / 32.0));
}

fn linear_to_hlg(linear_bt2020: vec3<f32>) -> vec3<f32> {
    let display_rgb = max(
        linear_bt2020 * (reference_white_nits / 1000.0),
        vec3<f32>(0.0),
    );
    let luminance = dot(display_rgb, vec3<f32>(0.2627, 0.6780, 0.0593));
    // A finite gain leaves black unchanged without a per-pixel branch.
    let inverse_ootf_gain = pow(max(luminance, 1e-20), 1.0 / 1.2 - 1.0);
    let scene_rgb = clamp(
        display_rgb * inverse_ootf_gain,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    let low = sqrt(3.0 * scene_rgb);
    let high = 0.17883277 * log(max(
        12.0 * scene_rgb - 0.28466892,
        vec3<f32>(0.000001),
    )) + 0.55991073;
    return select(high, low, scene_rgb <= vec3<f32>(1.0 / 12.0));
}

fn linear_to_srgb(linear: vec3<f32>) -> vec3<f32> {
    let magnitude = abs(linear);
    return select(
        sign(linear) * (1.055 * pow(magnitude, vec3<f32>(1.0 / 2.4)) - 0.055),
        12.92 * linear,
        magnitude <= vec3<f32>(0.0031308)
    );
}

fn srgb_to_linear(encoded: vec3<f32>) -> vec3<f32> {
    let magnitude = abs(encoded);
    return select(
        sign(encoded) * pow((magnitude + 0.055) / 1.055, vec3<f32>(2.4)),
        encoded / 12.92,
        magnitude <= vec3<f32>(0.04045)
    );
}

fn compress_surface_rgb(color: vec3<f32>) -> vec3<f32> {
    let normalized = color / presentation.hdr_headroom;
    if use_reinhard_compression {
        return presentation.hdr_headroom * reinhard_compression(normalized);
    }
    return presentation.hdr_headroom * khronos_pbr_neutral_compression(normalized);
}

fn surface_color(color: vec4<f32>) -> vec4<f32> {
    var rgb = color.rgb;
    let should_compress = has_compression && presentation.hdr_headroom > 0.0;
    let premultiply_encoded = premultiplied_alpha && !linear_output && color.a < 1.0;
    let unpremultiply = color.a < 1.0
        && (straight_alpha || premultiply_encoded || (should_compress && premultiplied_alpha));
    if unpremultiply {
        if color.a == 0.0 {
            return vec4<f32>(0.0);
        }
        rgb /= color.a;
    }
    if should_compress {
        rgb = compress_surface_rgb(rgb);
        if linear_output && premultiplied_alpha {
            rgb *= color.a;
        }
    }
    rgb = surface_primaries(rgb);
    if needs_linear_output_scale {
        rgb = rgb * presentation.linear_output_scale;
    }
    if linear_output {
        return vec4<f32>(rgb, color.a);
    }
    if clamp_to_sdr {
        rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if attachment_is_srgb && !premultiply_encoded && !output_is_pq && !output_is_hlg {
        return vec4<f32>(rgb, color.a);
    }
    var encoded: vec3<f32>;
    if output_is_pq {
        encoded = linear_to_pq(rgb);
    } else if output_is_hlg {
        encoded = linear_to_hlg(rgb);
    } else {
        encoded = linear_to_srgb(rgb);
    }
    if premultiply_encoded {
        encoded *= color.a;
    }
    if attachment_is_srgb {
        // Cancel the attachment's sRGB encoding on write.
        return vec4<f32>(srgb_to_linear(encoded), color.a);
    }
    return vec4<f32>(encoded, color.a);
}

@fragment
fn fs_present(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    return surface_color(textureLoad(retained_image, vec2<i32>(position.xy), 0));
}

@fragment
fn fs_dirty_region_overlay(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    // Premultiplied red at 25% opacity.
    let scene = textureLoad(retained_image, vec2<i32>(position.xy), 0);
    return surface_color(vec4<f32>(0.25, 0.0, 0.0, 0.25) + 0.75 * scene);
}
