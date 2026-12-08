/// Cubic reconstruction filter for texture samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CubicFilter {
    /// Mitchell-Netravali filter with B = 1/3 and C = 1/3.
    Mitchell,
    /// Catmull-Rom filter with B = 0 and C = 1/2.
    CatmullRom,
}

/// Filtering method for texture samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureSampling {
    /// Selects the nearest texel at the original resolution.
    Nearest,
    /// Interpolates neighboring texels at the original resolution.
    #[default]
    Linear,
    /// Interpolates texels within and between mip levels.
    Trilinear,
    /// Filters the projected texture footprint with bounded anisotropy.
    Anisotropic {
        /// Maximum anisotropy ratio.
        max_anisotropy: u16,
    },
    /// Reconstructs samples using the selected cubic filter.
    Cubic(CubicFilter),
}
