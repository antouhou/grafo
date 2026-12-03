//! Surface texture formats and presentation color spaces.

/// Channel storage and encoding for a surface texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureFormat {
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
    Bt2100Pq {
        /// Luminance of linear RGB white in nits. Must be finite and positive.
        reference_white_nits: f32,
    },
    /// High dynamic range with BT.2020 primaries and hybrid log-gamma encoding.
    /// Uses a 1000-nit nominal peak and system gamma 1.2.
    Bt2100Hlg {
        /// Luminance of linear RGB white in nits. Must be finite and positive.
        reference_white_nits: f32,
    },
}

/// A concrete surface texture format and presentation color space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceFormat {
    pub texture_format: TextureFormat,
    pub color_space: SurfaceColorSpace,
}

/// How to choose a surface's texture format and presentation color space.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub enum SurfaceFormatConfig {
    /// Choose a standard dynamic range format. Prefers sRGB over Display P3.
    #[default]
    AutoSdr,
    /// Choose a high dynamic range format. Falls back to [`Self::AutoSdr`] if none is available.
    /// PQ and HLG use 203-nit reference white.
    AutoHdr,
    /// Use the specified texture format and color space.
    /// Returns an error if the pair is unavailable for the surface.
    Exact(SurfaceFormat),
}
