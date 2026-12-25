use super::IntermediateTextureId;
use crate::core::{PhysicalRect, TextureId, TextureSampling};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ShapeTextureSource {
    #[default]
    None,
    Managed(TextureId),
    Intermediate(IntermediateTextureId),
}

impl ShapeTextureSource {
    pub fn is_present(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn managed_texture_id(&self) -> Option<TextureId> {
        match self {
            Self::Managed(texture_id) => Some(*texture_id),
            Self::None | Self::Intermediate(_) => None,
        }
    }
}

/// Coordinates used to sample a shape material's texture.
#[derive(Clone, Copy, Debug, Default)]
pub enum TextureSamplingCoordinates {
    #[default]
    ShapeUv,
    /// Full-resolution physical bounds, independent of the texture's resolution.
    TargetPixels(PhysicalRect),
}

#[derive(Clone, Copy, Debug)]
pub struct ShapeTextureLayer {
    pub source: ShapeTextureSource,
    pub sampling_coordinates: TextureSamplingCoordinates,
    pub sampling: TextureSampling,
}

/// Value parameters and texture IDs for one draw. Material resources stay in execution.
#[derive(Clone, Copy, Debug)]
pub struct ShapeDrawMaterial {
    pub has_gradient_fill: bool,
    pub texture_sources: [ShapeTextureSource; 2],
    /// Background and foreground sampling, in the same order as `texture_sources`.
    pub texture_sampling: [TextureSampling; 2],
    pub under_fill_texture: Option<ShapeTextureLayer>,
}
