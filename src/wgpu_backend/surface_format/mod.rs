use super::BackendCreationError;
use crate::render_backend::render_target::{
    HdrHeadroomConfig, ReferenceWhiteConfig, SurfaceColorSpace, SurfaceColorSpaceConfig,
    SurfaceFormat, SurfaceFormatConfig, SurfaceTextureFormat, DEFAULT_REFERENCE_WHITE_NITS,
};
use wgpu::{
    Backend, DisplayHdrInfo, SurfaceCapabilities, SurfaceColorSpace as WgpuSurfaceColorSpace,
    TextureFormat,
};

const PREFERRED_SDR_TEXTURE_FORMATS: [SurfaceTextureFormat; 6] = [
    SurfaceTextureFormat::Bgra8UnormSrgb,
    SurfaceTextureFormat::Rgba8UnormSrgb,
    SurfaceTextureFormat::Bgra8Unorm,
    SurfaceTextureFormat::Rgba8Unorm,
    SurfaceTextureFormat::Rgb10a2Unorm,
    SurfaceTextureFormat::Rgba16Float,
];
const PREFERRED_HDR_TEXTURE_FORMATS: [SurfaceTextureFormat; 6] = [
    SurfaceTextureFormat::Rgba16Float,
    SurfaceTextureFormat::Rgb10a2Unorm,
    SurfaceTextureFormat::Bgra8UnormSrgb,
    SurfaceTextureFormat::Rgba8UnormSrgb,
    SurfaceTextureFormat::Bgra8Unorm,
    SurfaceTextureFormat::Rgba8Unorm,
];
const PREFERRED_SDR_COLOR_SPACES: [SurfaceColorSpaceConfig; 2] = [
    SurfaceColorSpaceConfig::Srgb,
    SurfaceColorSpaceConfig::DisplayP3,
];
const PREFERRED_HDR_COLOR_SPACES: [SurfaceColorSpaceConfig; 5] = [
    SurfaceColorSpaceConfig::ExtendedSrgbLinear,
    SurfaceColorSpaceConfig::ExtendedSrgb,
    SurfaceColorSpaceConfig::ExtendedDisplayP3,
    SurfaceColorSpaceConfig::Bt2100Pq(ReferenceWhiteConfig::Auto),
    SurfaceColorSpaceConfig::Bt2100Hlg(ReferenceWhiteConfig::Auto),
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum SurfaceOutputLuminance {
    SdrRelative,
    /// scRGB reference white is 80 nits before transfer encoding.
    Scrgb,
    Unknown,
}

impl SurfaceOutputLuminance {
    pub fn for_backend(backend: Backend) -> Self {
        match backend {
            Backend::Metal | Backend::BrowserWebGpu => Self::SdrRelative,
            _ if cfg!(any(target_os = "windows", target_os = "android")) => Self::Scrgb,
            _ => Self::Unknown,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct SurfaceFormatSettings {
    pub texture_format: SurfaceTextureFormat,
    pub color_space: SurfaceColorSpaceConfig,
}

impl SurfaceFormatSettings {
    pub fn needs_display_info(self, hdr_headroom_config: HdrHeadroomConfig) -> bool {
        hdr_headroom_config == HdrHeadroomConfig::Auto
            || matches!(
                self.color_space,
                SurfaceColorSpaceConfig::ExtendedSrgbLinear
                    | SurfaceColorSpaceConfig::ExtendedSrgb
                    | SurfaceColorSpaceConfig::Bt2100Pq(ReferenceWhiteConfig::Auto)
                    | SurfaceColorSpaceConfig::Bt2100Hlg(ReferenceWhiteConfig::Auto)
            )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct SurfaceDisplaySettings {
    pub format: SurfaceFormat,
    pub hdr_headroom: Option<f32>,
    pub linear_output_scale: f32,
}

impl SurfaceDisplaySettings {
    pub(super) fn needs_linear_output_scale(self) -> bool {
        matches!(
            self.format.color_space,
            SurfaceColorSpace::ExtendedSrgbLinear | SurfaceColorSpace::ExtendedSrgb
        ) && self.linear_output_scale != 1.0
    }

    /// Whether the presentation pipeline configuration differs; uniform values can update in place.
    pub(super) fn requires_pipeline_rebuild(&self, other: &Self) -> bool {
        self.format != other.format
            || self.needs_linear_output_scale() != other.needs_linear_output_scale()
    }
}

fn display_sdr_white_nits(display_hdr_info: &DisplayHdrInfo) -> f32 {
    display_hdr_info
        .luminance
        .and_then(|luminance| luminance.sdr_white_nits)
        .filter(|white| white.is_finite() && *white > 0.0)
        .unwrap_or(DEFAULT_REFERENCE_WHITE_NITS)
}

pub(super) fn resolve_reference_white(
    config: ReferenceWhiteConfig,
    display_hdr_info: &DisplayHdrInfo,
) -> f32 {
    match config {
        ReferenceWhiteConfig::Auto => display_sdr_white_nits(display_hdr_info),
        ReferenceWhiteConfig::ExactNits(nits) => nits,
    }
}

pub(super) fn resolve_surface_color_space(
    config: SurfaceColorSpaceConfig,
    display_hdr_info: &DisplayHdrInfo,
) -> SurfaceColorSpace {
    match config {
        SurfaceColorSpaceConfig::Srgb => SurfaceColorSpace::Srgb,
        SurfaceColorSpaceConfig::DisplayP3 => SurfaceColorSpace::DisplayP3,
        SurfaceColorSpaceConfig::ExtendedSrgbLinear => SurfaceColorSpace::ExtendedSrgbLinear,
        SurfaceColorSpaceConfig::ExtendedSrgb => SurfaceColorSpace::ExtendedSrgb,
        SurfaceColorSpaceConfig::ExtendedDisplayP3 => SurfaceColorSpace::ExtendedDisplayP3,
        SurfaceColorSpaceConfig::Bt2100Pq(reference_white) => SurfaceColorSpace::Bt2100Pq {
            reference_white_nits: resolve_reference_white(reference_white, display_hdr_info),
        },
        SurfaceColorSpaceConfig::Bt2100Hlg(reference_white) => SurfaceColorSpace::Bt2100Hlg {
            reference_white_nits: resolve_reference_white(reference_white, display_hdr_info),
        },
    }
}

pub(super) fn automatic_hdr_headroom(
    color_space: SurfaceColorSpace,
    display_hdr_info: &DisplayHdrInfo,
) -> Option<f32> {
    let headroom = display_hdr_info.tone_map_headroom()?;
    let headroom = match color_space {
        SurfaceColorSpace::Bt2100Pq {
            reference_white_nits,
        }
        | SurfaceColorSpace::Bt2100Hlg {
            reference_white_nits,
        } => {
            (f64::from(headroom) * f64::from(display_sdr_white_nits(display_hdr_info))
                / f64::from(reference_white_nits)) as f32
        }
        _ => headroom,
    };
    (headroom.is_finite() && headroom > 0.0).then_some(headroom)
}

pub(super) fn resolve_surface_display_settings(
    format_settings: SurfaceFormatSettings,
    hdr_headroom_config: HdrHeadroomConfig,
    display_hdr_info: &DisplayHdrInfo,
    output_luminance: SurfaceOutputLuminance,
) -> SurfaceDisplaySettings {
    let color_space = resolve_surface_color_space(format_settings.color_space, display_hdr_info);
    let hdr_headroom = match hdr_headroom_config {
        HdrHeadroomConfig::None => None,
        HdrHeadroomConfig::Auto => automatic_hdr_headroom(color_space, display_hdr_info),
        HdrHeadroomConfig::Explicit {
            targeted_hdr_headroom,
        } => (targeted_hdr_headroom.is_finite() && targeted_hdr_headroom > 0.0)
            .then_some(targeted_hdr_headroom),
    };
    SurfaceDisplaySettings {
        format: SurfaceFormat {
            texture_format: format_settings.texture_format,
            color_space,
        },
        hdr_headroom,
        linear_output_scale: if matches!(
            color_space,
            SurfaceColorSpace::ExtendedSrgbLinear | SurfaceColorSpace::ExtendedSrgb
        ) && output_luminance == SurfaceOutputLuminance::Scrgb
            && display_hdr_info
                .coarse
                .and_then(|range| range.high_dynamic_range)
                != Some(false)
        {
            display_sdr_white_nits(display_hdr_info) / 80.0
        } else {
            1.0
        },
    }
}

pub(super) fn render_format_for_surface(format: SurfaceFormat) -> TextureFormat {
    // P3 colors can lie outside the linear sRGB range of a UNORM intermediate.
    if format.color_space == SurfaceColorSpace::DisplayP3
        || WgpuSurfaceColorSpace::from(format.color_space).is_hdr()
    {
        return TextureFormat::Rgba16Float;
    }
    match format.texture_format {
        SurfaceTextureFormat::Bgra8Unorm | SurfaceTextureFormat::Bgra8UnormSrgb => {
            TextureFormat::Bgra8UnormSrgb
        }
        SurfaceTextureFormat::Rgba8Unorm | SurfaceTextureFormat::Rgba8UnormSrgb => {
            TextureFormat::Rgba8UnormSrgb
        }
        SurfaceTextureFormat::Rgb10a2Unorm | SurfaceTextureFormat::Rgba16Float => {
            TextureFormat::Rgba16Float
        }
    }
}

impl From<SurfaceTextureFormat> for TextureFormat {
    fn from(format: SurfaceTextureFormat) -> Self {
        match format {
            SurfaceTextureFormat::Bgra8Unorm => Self::Bgra8Unorm,
            SurfaceTextureFormat::Bgra8UnormSrgb => Self::Bgra8UnormSrgb,
            SurfaceTextureFormat::Rgba8Unorm => Self::Rgba8Unorm,
            SurfaceTextureFormat::Rgba8UnormSrgb => Self::Rgba8UnormSrgb,
            SurfaceTextureFormat::Rgb10a2Unorm => Self::Rgb10a2Unorm,
            SurfaceTextureFormat::Rgba16Float => Self::Rgba16Float,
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
            SurfaceColorSpace::Bt2100Pq { .. } => Self::Bt2100Pq,
            SurfaceColorSpace::Bt2100Hlg { .. } => Self::Bt2100Hlg,
        }
    }
}

impl From<SurfaceColorSpaceConfig> for WgpuSurfaceColorSpace {
    fn from(config: SurfaceColorSpaceConfig) -> Self {
        match config {
            SurfaceColorSpaceConfig::Srgb => Self::Srgb,
            SurfaceColorSpaceConfig::DisplayP3 => Self::DisplayP3,
            SurfaceColorSpaceConfig::ExtendedSrgbLinear => Self::ExtendedSrgbLinear,
            SurfaceColorSpaceConfig::ExtendedSrgb => Self::ExtendedSrgb,
            SurfaceColorSpaceConfig::ExtendedDisplayP3 => Self::ExtendedDisplayP3,
            SurfaceColorSpaceConfig::Bt2100Pq(_) => Self::Bt2100Pq,
            SurfaceColorSpaceConfig::Bt2100Hlg(_) => Self::Bt2100Hlg,
        }
    }
}

fn is_format_available(
    capabilities: &SurfaceCapabilities,
    format_settings: SurfaceFormatSettings,
) -> bool {
    WgpuSurfaceColorSpace::from(format_settings.color_space)
        .to_color_spaces()
        .is_some_and(|color_space| {
            capabilities
                .color_spaces(format_settings.texture_format.into())
                .contains(color_space)
        })
}

fn preferred_format(
    capabilities: &SurfaceCapabilities,
    color_spaces: &[SurfaceColorSpaceConfig],
    texture_formats: &[SurfaceTextureFormat],
) -> Option<SurfaceFormatSettings> {
    color_spaces
        .iter()
        .copied()
        .flat_map(|color_space| {
            texture_formats
                .iter()
                .copied()
                .map(move |texture_format| SurfaceFormatSettings {
                    texture_format,
                    color_space,
                })
        })
        .find(|&format_settings| is_format_available(capabilities, format_settings))
}

pub(super) fn surface_format_settings(
    capabilities: &SurfaceCapabilities,
    format_config: SurfaceFormatConfig,
) -> Result<SurfaceFormatSettings, BackendCreationError> {
    match format_config {
        SurfaceFormatConfig::Exact {
            texture_format,
            color_space,
        } => {
            if let SurfaceColorSpaceConfig::Bt2100Pq(ReferenceWhiteConfig::ExactNits(
                reference_white_nits,
            ))
            | SurfaceColorSpaceConfig::Bt2100Hlg(ReferenceWhiteConfig::ExactNits(
                reference_white_nits,
            )) = color_space
            {
                if !reference_white_nits.is_finite() || reference_white_nits <= 0.0 {
                    return Err(BackendCreationError::InvalidReferenceWhiteNits(
                        reference_white_nits,
                    ));
                }
            }
            let format_settings = SurfaceFormatSettings {
                texture_format,
                color_space,
            };
            return is_format_available(capabilities, format_settings)
                .then_some(format_settings)
                .ok_or(BackendCreationError::SurfaceFormatUnavailable(
                    format_config,
                ));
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
