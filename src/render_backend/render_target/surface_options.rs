use super::surface_format::SurfaceFormatConfig;

/// A built-in compression curve for the final displayed image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionCurve {
    /// Reinhard compression applied independently to each linear RGB channel.
    Reinhard,
    /// Khronos PBR Neutral tone mapping, including its offset and highlight desaturation.
    KhronosPbrNeutral,
}

/// Target HDR headroom and optional final-image compression.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneMappingConfig {
    /// Target HDR headroom as a linear multiplier of reference white: `peak / white`.
    /// `1.0` means reference white, `2.0` means twice white, and `4.0` means four times white.
    /// Automatic targets use the display's current SDR white; explicit targets use the caller's
    /// chosen reference white.
    pub targeted_hdr_headroom: f32,
    /// Optional automatic tone map for the whole surface. Set to `None` if you don't want to
    /// automatically tone map the whole final image. You can manually tone map individual subtrees
    /// using [`crate::Scene::set_subtree_effect`].
    pub surface_auto_compression: Option<CompressionCurve>,
}

impl ToneMappingConfig {
    pub fn with_targeted_hdr_headroom(mut self, targeted_hdr_headroom: f32) -> Self {
        self.targeted_hdr_headroom = targeted_hdr_headroom;
        self
    }

    /// Optional automatic tone map for the whole surface. Set to `None` if you don't want to
    /// automatically tone map the whole final image. You can manually tone map individual subtrees
    /// using [`crate::Scene::set_subtree_effect`].
    pub fn with_automatic_compression(mut self, compression: Option<CompressionCurve>) -> Self {
        self.surface_auto_compression = compression;
        self
    }
}

/// How to select the tone mapping target for a surface.
/// Independent of the surface's texture format and color space selection.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub enum ToneMapping {
    /// Skip highlight compression while retaining color conversion and encoding.
    #[default]
    None,
    /// Use the display's available HDR headroom.
    Auto,
    /// Use the supplied target headroom independently of display brightness information.
    Explicit(ToneMappingConfig),
}

/// Presentation settings for a surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceOptions {
    /// Synchronize presentation with the display refresh. Defaults to `true`.
    pub vsync: bool,
    /// Request compositor transparency for a native window configured to support it.
    /// Defaults to `false`.
    pub transparent: bool,
    /// Texture format and presentation color space selection. Defaults to automatic SDR.
    pub format_config: SurfaceFormatConfig,
    /// Highlight compression policy. Defaults to [`ToneMapping::None`].
    pub tone_mapping: ToneMapping,
}

impl Default for SurfaceOptions {
    fn default() -> Self {
        Self {
            vsync: true,
            transparent: false,
            format_config: SurfaceFormatConfig::default(),
            tone_mapping: ToneMapping::default(),
        }
    }
}

impl SurfaceOptions {
    pub fn with_vsync(mut self, vsync: bool) -> Self {
        self.vsync = vsync;
        self
    }

    pub fn with_transparent(mut self, transparent: bool) -> Self {
        self.transparent = transparent;
        self
    }

    pub fn with_format_config(mut self, format_config: SurfaceFormatConfig) -> Self {
        self.format_config = format_config;
        self
    }

    pub fn with_tone_mapping(mut self, tone_mapping: ToneMapping) -> Self {
        self.tone_mapping = tone_mapping;
        self
    }
}
