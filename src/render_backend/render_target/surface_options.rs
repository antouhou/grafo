use super::surface_format::SurfaceFormatConfig;

/// Settings for compressing highlights in linear light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneMappingConfig {
    /// Output brightness limit as a multiple of the surface's reference white.
    /// `1.0` is reference white. Must be finite and positive.
    pub target_headroom: f32,
    /// Start of highlight compression as a fraction of `target_headroom`.
    /// Must be finite and in `[0.0, 1.0)`.
    pub knee_start: f32,
}

impl Default for ToneMappingConfig {
    fn default() -> Self {
        Self {
            target_headroom: 1.0,
            knee_start: 0.75,
        }
    }
}

impl ToneMappingConfig {
    pub fn with_target_headroom(mut self, target_headroom: f32) -> Self {
        self.target_headroom = target_headroom;
        self
    }

    pub fn with_knee_start(mut self, knee_start: f32) -> Self {
        self.knee_start = knee_start;
        self
    }
}

/// How to select highlight compression settings for a surface.
/// Independent of the surface's texture format and color space selection.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub enum ToneMapping {
    /// Skip highlight compression while retaining color conversion and encoding.
    #[default]
    None,
    /// Use the display's available headroom with the default compression knee.
    /// Unknown headroom uses a target of `1.0` relative to reference white.
    Auto,
    /// Use the supplied settings independently of display brightness information.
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
