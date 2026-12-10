use thiserror::Error;

/// Invalid texture sampling parameters.
#[derive(Debug, Error)]
pub enum TextureSamplingError {
    #[error("cubic coefficients B and C must be finite and between 0 and 1")]
    InvalidCubicCoefficients,
    #[error("maximum anisotropy must be between 1 and 16")]
    InvalidMaxAnisotropy,
}

/// Cubic reconstruction filter for texture samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CubicResampler {
    /// B coefficient, expected to be finite and between 0 and 1.
    pub b: f32,
    /// C coefficient, expected to be finite and between 0 and 1.
    pub c: f32,
}

impl CubicResampler {
    /// Mitchell-Netravali filter with B = 1/3 and C = 1/3.
    pub const fn mitchell() -> Self {
        Self {
            b: 1.0 / 3.0,
            c: 1.0 / 3.0,
        }
    }

    /// Catmull-Rom filter with B = 0 and C = 1/2.
    pub const fn catmull_rom() -> Self {
        Self { b: 0.0, c: 0.5 }
    }
}

/// Selects how texture samples use mip levels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureMipmapMode {
    /// Samples only the original, full-resolution image.
    #[default]
    None,
    /// Selects the mip level closest to the required resolution.
    Nearest,
    /// Blends between the two closest mip levels.
    Linear,
}

/// Filtering method for texture samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TextureSampling {
    /// Selects the nearest texel within each selected mip level.
    Nearest {
        /// Selects and filters between mip levels independently of texel filtering.
        mipmap: TextureMipmapMode,
    },
    /// Interpolates neighboring texels within each selected mip level.
    Linear {
        /// Linear mip filtering combines with this mode to give trilinear sampling.
        mipmap: TextureMipmapMode,
    },
    /// Reconstructs samples using the selected cubic filter.
    Cubic(CubicResampler),
    /// Filters the projected texture footprint with bounded anisotropy.
    Anisotropic {
        /// Maximum anisotropy ratio, must be between 1 and 16, inclusive.
        max_anisotropy: u16,
    },
}

impl Default for TextureSampling {
    /// Uses linear texel filtering at the original resolution.
    fn default() -> Self {
        Self::Linear {
            mipmap: TextureMipmapMode::None,
        }
    }
}
