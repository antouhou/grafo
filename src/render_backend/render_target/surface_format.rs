//! Surface texture formats and presentation color spaces.

/// ITU-R BT.2408's nominal HDR reference white for graphics is 203 nits. Use that
/// convention when the display cannot supply absolute SDR-white luminance:
/// macOS EDR reports relative headroom, and wgpu's Android query reports no absolute white.
/// Windows normally supplies the user's SDR white through a system query.
/// See [ITU-R BT.2408](https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-BT.2408-8-2024-PDF-E.pdf).
pub(crate) const DEFAULT_REFERENCE_WHITE_NITS: f32 = 203.0;

/// Channel storage and encoding for a surface texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SurfaceTextureFormat {
    /// Normalized 8-bit channels in blue, green, red, alpha order.
    Bgra8Unorm,
    /// Normalized 8-bit BGRA channels with sRGB-encoded RGB and linear alpha.
    Bgra8UnormSrgb,
    /// Normalized 8-bit channels in red, green, blue, alpha order.
    Rgba8Unorm,
    /// Normalized 8-bit RGBA channels with sRGB-encoded RGB and linear alpha.
    Rgba8UnormSrgb,
    /// Normalized 10-bit RGB channels and a normalized 2-bit alpha channel.
    Rgb10a2Unorm,
    /// 16-bit floating-point channels in red, green, blue, alpha order.
    Rgba16Float,
}

/// Reference-white selection for BT.2100 PQ and HLG surface output.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub enum ReferenceWhiteConfig {
    /// Query the display's SDR white when the surface is created or its format changes.
    /// Falls back to ITU-R BT.2408's nominal HDR graphics white of 203 nits when
    /// the display does not report it, including macOS EDR and the current Android query.
    /// Call `Surface::refresh_display_info` to query again after a display change.
    #[default]
    Auto,
    /// Use this reference-white luminance in nits. Must be finite and positive.
    ExactNits(f32),
}

/// Requested presentation color space and reference-white selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SurfaceColorSpaceConfig {
    /// Standard dynamic range with sRGB primaries and sRGB encoding.
    Srgb,
    /// Standard dynamic range with Display P3 primaries and sRGB encoding.
    DisplayP3,
    /// Extended dynamic range with sRGB primaries and linear encoding, also called scRGB.
    /// Matches SDR white on Windows HDR output, using 203 nits if it is unavailable.
    /// Metal output uses the system's relative SDR white. Android uses the 203-nit fallback.
    ExtendedSrgbLinear,
    /// Extended dynamic range with sRGB primaries and extended sRGB encoding.
    /// Uses the same reference-white conversion as linear scRGB, before encoding.
    ExtendedSrgb,
    /// Extended dynamic range with Display P3 primaries and extended sRGB encoding.
    ExtendedDisplayP3,
    /// High dynamic range with BT.2020 primaries and perceptual quantization encoding.
    Bt2100Pq(ReferenceWhiteConfig),
    /// High dynamic range with BT.2020 primaries and hybrid log-gamma encoding.
    /// Uses a 1000-nit nominal peak and system gamma 1.2.
    Bt2100Hlg(ReferenceWhiteConfig),
}

/// How the presentation system interprets a surface texture's RGB values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SurfaceColorSpace {
    /// Standard dynamic range with sRGB primaries and sRGB encoding.
    Srgb,
    /// Standard dynamic range with Display P3 primaries and sRGB encoding.
    DisplayP3,
    /// Extended dynamic range with sRGB primaries and linear encoding, also called scRGB.
    ExtendedSrgbLinear,
    /// Extended dynamic range with sRGB primaries and extended sRGB encoding.
    ExtendedSrgb,
    /// Extended dynamic range with Display P3 primaries and extended sRGB encoding.
    ExtendedDisplayP3,
    /// High dynamic range with BT.2020 primaries and perceptual quantization encoding.
    Bt2100Pq { reference_white_nits: f32 },
    /// High dynamic range with BT.2020 primaries and hybrid log-gamma encoding.
    /// Uses a 1000-nit nominal peak and system gamma 1.2.
    Bt2100Hlg { reference_white_nits: f32 },
}

/// A selected surface texture format and resolved presentation color space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceFormat {
    pub texture_format: SurfaceTextureFormat,
    pub color_space: SurfaceColorSpace,
}

/// How to choose a surface's texture format and presentation color space.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub enum SurfaceFormatConfig {
    /// Choose a standard dynamic range format. Prefers sRGB over Display P3.
    #[default]
    AutoSdr,
    /// Choose a high dynamic range format. Falls back to [`Self::AutoSdr`] if none is available.
    /// PQ and HLG use automatic reference white.
    AutoHdr,
    /// Use the specified texture format and color space.
    /// Returns an error if the pair is unavailable for the surface.
    Exact {
        texture_format: SurfaceTextureFormat,
        color_space: SurfaceColorSpaceConfig,
    },
}
