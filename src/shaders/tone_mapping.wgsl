fn reinhard_compression(color: vec3<f32>) -> vec3<f32> {
    return color / (vec3<f32>(1.0) + color);
}

// Khronos PBR Neutral: https://github.com/KhronosGroup/ToneMapping
fn khronos_pbr_neutral_compression(color: vec3<f32>) -> vec3<f32> {
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;
    let minimum_component = min(color.r, min(color.g, color.b));
    let offset = select(
        0.04,
        minimum_component - 6.25 * minimum_component * minimum_component,
        minimum_component < 0.08,
    );
    let adjusted = color - vec3<f32>(offset);
    let peak = max(adjusted.r, max(adjusted.g, adjusted.b));
    if peak < start_compression {
        return adjusted;
    }
    let shoulder_width = 1.0 - start_compression;
    let compressed_peak = 1.0 - shoulder_width * shoulder_width
        / (peak + shoulder_width - start_compression);
    let compressed = adjusted * (compressed_peak / peak);
    let desaturation_amount = 1.0 - 1.0 / (desaturation * (peak - compressed_peak) + 1.0);
    return mix(compressed, vec3<f32>(compressed_peak), desaturation_amount);
}

