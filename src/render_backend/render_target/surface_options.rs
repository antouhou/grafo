use super::surface_format::SurfaceFormatConfig;

/// A built-in compression curve for the final displayed image.
/// The curves require nonnegative linear sRGB input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionCurve {
    /// Reinhard compression applied independently to each linear RGB channel.
    Reinhard,
    /// Khronos PBR Neutral tone mapping, including its offset and highlight desaturation.
    KhronosPbrNeutral,
}

/// How to configure the target HDR headroom for a surface.
/// Independent of the surface's texture format and color space selection.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub enum HdrHeadroomConfig {
    /// Do not select a target headroom. If the surface auto compression is set while this is set to
    /// `None`, auto compression will be ignored and the colors will be passed to the output as is.
    #[default]
    None,
    /// Use the display's available HDR headroom relative to the output's reference white. If
    /// the operating system/display do not report the headroom and the surface auto compression has
    /// been enabled, compression will be ignored and the colors will be passed to the output as is.
    Auto,
    /// Use the supplied target headroom independently of display brightness information.
    Explicit {
        /// Target headroom as a linear multiplier of reference white. Must be finite and positive.
        targeted_hdr_headroom: f32,
    },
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
    /// Target HDR headroom configuration. Defaults to [`HdrHeadroomConfig::None`].
    pub hdr_headroom_config: HdrHeadroomConfig,
    /// Optional automatic tone map for the whole surface. Defaults to `None`.
    /// You can manually tone map individual subtrees using [`crate::Scene::set_subtree_effect`].
    /// Applies to HDR surface output when the selected target headroom is available.
    /// The target headroom sets the curve's output limit; retained scene pixels are unchanged.
    /// Requires nonnegative linear sRGB input.
    pub surface_auto_compression: Option<CompressionCurve>,
}

impl Default for SurfaceOptions {
    fn default() -> Self {
        Self {
            vsync: true,
            transparent: false,
            format_config: SurfaceFormatConfig::default(),
            hdr_headroom_config: HdrHeadroomConfig::default(),
            surface_auto_compression: None,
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

    pub fn with_hdr_headroom_config(mut self, hdr_headroom_config: HdrHeadroomConfig) -> Self {
        self.hdr_headroom_config = hdr_headroom_config;
        self
    }

    /// Sets the optional tone map for the whole HDR surface.
    /// Requires nonnegative linear sRGB input and an automatic or explicit headroom target.
    pub fn with_automatic_compression(mut self, compression: Option<CompressionCurve>) -> Self {
        self.surface_auto_compression = compression;
        self
    }
}
