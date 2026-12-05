use super::BackendCreationError;
use crate::render_backend::render_target::{
    ReferenceWhite, SurfaceColorSpace, SurfaceFormat, SurfaceFormatConfig, TextureFormat,
    DEFAULT_REFERENCE_WHITE_NITS,
};
use wgpu::{
    DisplayHdrInfo, SurfaceCapabilities, SurfaceColorSpace as WgpuSurfaceColorSpace,
    TextureFormat as WgpuTextureFormat,
};

const PREFERRED_SDR_TEXTURE_FORMATS: [TextureFormat; 6] = [
    TextureFormat::Bgra8UnormSrgb,
    TextureFormat::Rgba8UnormSrgb,
    TextureFormat::Bgra8Unorm,
    TextureFormat::Rgba8Unorm,
    TextureFormat::Rgb10a2Unorm,
    TextureFormat::Rgba16Float,
];
const PREFERRED_HDR_TEXTURE_FORMATS: [TextureFormat; 6] = [
    TextureFormat::Rgba16Float,
    TextureFormat::Rgb10a2Unorm,
    TextureFormat::Bgra8UnormSrgb,
    TextureFormat::Rgba8UnormSrgb,
    TextureFormat::Bgra8Unorm,
    TextureFormat::Rgba8Unorm,
];
const PREFERRED_SDR_COLOR_SPACES: [SurfaceColorSpace; 2] =
    [SurfaceColorSpace::Srgb, SurfaceColorSpace::DisplayP3];
const PREFERRED_HDR_COLOR_SPACES: [SurfaceColorSpace; 5] = [
    SurfaceColorSpace::ExtendedSrgbLinear,
    SurfaceColorSpace::ExtendedSrgb,
    SurfaceColorSpace::ExtendedDisplayP3,
    SurfaceColorSpace::Bt2100Pq(ReferenceWhite::Auto),
    SurfaceColorSpace::Bt2100Hlg(ReferenceWhite::Auto),
];

fn display_sdr_white_nits(display_hdr_info: &DisplayHdrInfo) -> f32 {
    display_hdr_info
        .luminance
        .and_then(|luminance| luminance.sdr_white_nits)
        .filter(|white| white.is_finite() && *white > 0.0)
        .unwrap_or(DEFAULT_REFERENCE_WHITE_NITS)
}

pub(super) fn resolve_reference_white(
    mut color_space: SurfaceColorSpace,
    display_hdr_info: &DisplayHdrInfo,
) -> SurfaceColorSpace {
    if let SurfaceColorSpace::Bt2100Pq(reference_white @ ReferenceWhite::Auto)
    | SurfaceColorSpace::Bt2100Hlg(reference_white @ ReferenceWhite::Auto) = &mut color_space
    {
        *reference_white =
            ReferenceWhite::ExactReferenceNits(display_sdr_white_nits(display_hdr_info));
    }
    color_space
}

pub(super) fn automatic_hdr_headroom(
    color_space: SurfaceColorSpace,
    display_hdr_info: &DisplayHdrInfo,
) -> Option<f32> {
    let headroom = display_hdr_info.tone_map_headroom()?;
    let headroom = match color_space {
        SurfaceColorSpace::Bt2100Pq(ReferenceWhite::ExactReferenceNits(reference_white_nits))
        | SurfaceColorSpace::Bt2100Hlg(ReferenceWhite::ExactReferenceNits(reference_white_nits)) => {
            (f64::from(headroom) * f64::from(display_sdr_white_nits(display_hdr_info))
                / f64::from(reference_white_nits)) as f32
        }
        _ => headroom,
    };
    (headroom.is_finite() && headroom > 0.0).then_some(headroom)
}

pub(super) fn render_format_for_surface(format: SurfaceFormat) -> WgpuTextureFormat {
    // P3 colors can lie outside the linear sRGB range of a UNORM intermediate.
    if format.color_space == SurfaceColorSpace::DisplayP3
        || WgpuSurfaceColorSpace::from(format.color_space).is_hdr()
    {
        return WgpuTextureFormat::Rgba16Float;
    }
    match format.texture_format {
        TextureFormat::Bgra8Unorm | TextureFormat::Bgra8UnormSrgb => {
            WgpuTextureFormat::Bgra8UnormSrgb
        }
        TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb => {
            WgpuTextureFormat::Rgba8UnormSrgb
        }
        TextureFormat::Rgb10a2Unorm | TextureFormat::Rgba16Float => WgpuTextureFormat::Rgba16Float,
    }
}

impl From<TextureFormat> for WgpuTextureFormat {
    fn from(format: TextureFormat) -> Self {
        match format {
            TextureFormat::Bgra8Unorm => Self::Bgra8Unorm,
            TextureFormat::Bgra8UnormSrgb => Self::Bgra8UnormSrgb,
            TextureFormat::Rgba8Unorm => Self::Rgba8Unorm,
            TextureFormat::Rgba8UnormSrgb => Self::Rgba8UnormSrgb,
            TextureFormat::Rgb10a2Unorm => Self::Rgb10a2Unorm,
            TextureFormat::Rgba16Float => Self::Rgba16Float,
        }
    }
}

impl From<SurfaceColorSpace> for WgpuSurfaceColorSpace {
    fn from(color_space: SurfaceColorSpace) -> Self {
        match color_space {
            SurfaceColorSpace::Srgb => Self::Srgb,
            SurfaceColorSpace::DisplayP3 => Self::DisplayP3,
            SurfaceColorSpace::ExtendedSrgbLinear => Self::ExtendedSrgbLinear,
            SurfaceColorSpace::ExtendedSrgb => Self::ExtendedSrgb,
            SurfaceColorSpace::ExtendedDisplayP3 => Self::ExtendedDisplayP3,
            SurfaceColorSpace::Bt2100Pq(_) => Self::Bt2100Pq,
            SurfaceColorSpace::Bt2100Hlg(_) => Self::Bt2100Hlg,
        }
    }
}

fn is_format_available(capabilities: &SurfaceCapabilities, format: SurfaceFormat) -> bool {
    WgpuSurfaceColorSpace::from(format.color_space)
        .to_color_spaces()
        .is_some_and(|color_space| {
            capabilities
                .color_spaces(format.texture_format.into())
                .contains(color_space)
        })
}

fn preferred_format(
    capabilities: &SurfaceCapabilities,
    color_spaces: &[SurfaceColorSpace],
    texture_formats: &[TextureFormat],
) -> Option<SurfaceFormat> {
    color_spaces
        .iter()
        .copied()
        .flat_map(|color_space| {
            texture_formats
                .iter()
                .copied()
                .map(move |texture_format| SurfaceFormat {
                    texture_format,
                    color_space,
                })
        })
        .find(|&format| is_format_available(capabilities, format))
}

pub(super) fn select_surface_format(
    capabilities: &SurfaceCapabilities,
    format_config: SurfaceFormatConfig,
) -> Result<SurfaceFormat, BackendCreationError> {
    match format_config {
        SurfaceFormatConfig::Exact(format) => {
            if let SurfaceColorSpace::Bt2100Pq(ReferenceWhite::ExactReferenceNits(
                reference_white_nits,
            ))
            | SurfaceColorSpace::Bt2100Hlg(ReferenceWhite::ExactReferenceNits(
                reference_white_nits,
            )) = format.color_space
            {
                if !reference_white_nits.is_finite() || reference_white_nits <= 0.0 {
                    return Err(BackendCreationError::InvalidReferenceWhiteNits(
                        reference_white_nits,
                    ));
                }
            }
            return is_format_available(capabilities, format)
                .then_some(format)
                .ok_or(BackendCreationError::SurfaceFormatUnavailable(format));
        }
        SurfaceFormatConfig::AutoSdr => None,
        SurfaceFormatConfig::AutoHdr => preferred_format(
            capabilities,
            &PREFERRED_HDR_COLOR_SPACES,
            &PREFERRED_HDR_TEXTURE_FORMATS,
        ),
    }
    .or_else(|| {
        preferred_format(
            capabilities,
            &PREFERRED_SDR_COLOR_SPACES,
            &PREFERRED_SDR_TEXTURE_FORMATS,
        )
    })
    .ok_or(BackendCreationError::UnsupportedSurface)
}

#[cfg(test)]
mod tests;
