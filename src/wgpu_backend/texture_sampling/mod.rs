use crate::commands::{ShapeDrawMaterial, ShapeTextureSource};
use crate::core::{TextureMipmapMode, TextureSampling};
use std::sync::OnceLock;
use wgpu::{AddressMode, Device, FilterMode, MipmapFilterMode, Sampler, SamplerDescriptor};

pub(crate) fn cubic_coefficients(sampling: TextureSampling) -> [f32; 2] {
    match sampling {
        TextureSampling::Cubic(resampler) => [resampler.b, resampler.c],
        _ => [0.0; 2],
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TextureSamplingMode {
    Hardware,
    Cubic,
}

impl From<TextureSampling> for TextureSamplingMode {
    fn from(sampling: TextureSampling) -> Self {
        match sampling {
            TextureSampling::Cubic(_) => Self::Cubic,
            TextureSampling::Nearest { .. }
            | TextureSampling::Linear { .. }
            | TextureSampling::Anisotropic { .. } => Self::Hardware,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ShapeTextureSamplingModes {
    pub background: Option<TextureSamplingMode>,
    pub foreground: Option<TextureSamplingMode>,
}

impl From<ShapeDrawMaterial> for ShapeTextureSamplingModes {
    fn from(material: ShapeDrawMaterial) -> Self {
        // Background and foreground intermediates use the fixed composite sampler.
        let [background, foreground] = [0, 1].map(|layer| match material.texture_sources[layer] {
            ShapeTextureSource::None => None,
            ShapeTextureSource::Managed(_) => Some(material.texture_sampling[layer].into()),
            ShapeTextureSource::Intermediate(_) => Some(TextureSamplingMode::Hardware),
        });
        Self {
            background,
            foreground,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TextureSamplerKey {
    Nearest { mipmap: TextureMipmapMode },
    Linear { mipmap: TextureMipmapMode },
    Anisotropic { max_anisotropy: u16 },
}

impl From<TextureSampling> for TextureSamplerKey {
    fn from(sampling: TextureSampling) -> Self {
        match sampling {
            TextureSampling::Nearest { mipmap } => Self::Nearest { mipmap },
            TextureSampling::Linear { mipmap } => Self::Linear { mipmap },
            TextureSampling::Cubic(_) => Self::Nearest {
                mipmap: TextureMipmapMode::None,
            },
            TextureSampling::Anisotropic { max_anisotropy: 1 } => Self::Linear {
                mipmap: TextureMipmapMode::Linear,
            },
            TextureSampling::Anisotropic { max_anisotropy } => Self::Anisotropic { max_anisotropy },
        }
    }
}

impl Default for TextureSamplerKey {
    fn default() -> Self {
        Self::Linear {
            mipmap: TextureMipmapMode::None,
        }
    }
}

impl TextureSamplerKey {
    pub(crate) fn descriptor(self) -> SamplerDescriptor<'static> {
        let (filter, mipmap, anisotropy_clamp) = match self {
            Self::Nearest { mipmap } => (FilterMode::Nearest, mipmap, 1),
            Self::Linear { mipmap } => (FilterMode::Linear, mipmap, 1),
            Self::Anisotropic { max_anisotropy } => (
                FilterMode::Linear,
                TextureMipmapMode::Linear,
                max_anisotropy,
            ),
        };
        SamplerDescriptor {
            label: Some("shape_texture_sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: filter,
            min_filter: filter,
            mipmap_filter: match mipmap {
                TextureMipmapMode::None | TextureMipmapMode::Nearest => MipmapFilterMode::Nearest,
                TextureMipmapMode::Linear => MipmapFilterMode::Linear,
            },
            lod_min_clamp: 0.0,
            lod_max_clamp: if mipmap == TextureMipmapMode::None {
                0.0
            } else {
                32.0
            },
            anisotropy_clamp,
            ..Default::default()
        }
    }
}

#[derive(Default)]
struct MipmapSamplers {
    none: OnceLock<Sampler>,
    nearest: OnceLock<Sampler>,
    linear: OnceLock<Sampler>,
}

impl MipmapSamplers {
    fn slot(&self, mode: TextureMipmapMode) -> &OnceLock<Sampler> {
        match mode {
            TextureMipmapMode::None => &self.none,
            TextureMipmapMode::Nearest => &self.nearest,
            TextureMipmapMode::Linear => &self.linear,
        }
    }
}

#[derive(Default)]
pub(crate) struct TextureSamplers {
    nearest: MipmapSamplers,
    linear: MipmapSamplers,
    anisotropic: [OnceLock<Sampler>; 16],
}

impl TextureSamplers {
    fn slot(&self, key: TextureSamplerKey) -> &OnceLock<Sampler> {
        match key {
            TextureSamplerKey::Nearest { mipmap } => self.nearest.slot(mipmap),
            TextureSamplerKey::Linear { mipmap } => self.linear.slot(mipmap),
            TextureSamplerKey::Anisotropic { max_anisotropy } => {
                &self.anisotropic[usize::from(max_anisotropy - 1)]
            }
        }
    }

    pub(crate) fn get(&self, device: &Device, key: TextureSamplerKey) -> &Sampler {
        self.slot(key)
            .get_or_init(|| device.create_sampler(&key.descriptor()))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ShapeTextureBinding {
    pub source: ShapeTextureSource,
    pub sampler: TextureSamplerKey,
}

impl ShapeTextureBinding {
    pub(crate) fn new(source: ShapeTextureSource, sampling: TextureSampling) -> Self {
        Self {
            source,
            sampler: match source {
                ShapeTextureSource::Managed(_) => sampling.into(),
                ShapeTextureSource::None | ShapeTextureSource::Intermediate(_) => {
                    TextureSamplerKey::default()
                }
            },
        }
    }
}

pub(crate) fn shape_texture_bindings(material: ShapeDrawMaterial) -> [ShapeTextureBinding; 2] {
    [0, 1].map(|layer| {
        ShapeTextureBinding::new(
            material.texture_sources[layer],
            material.texture_sampling[layer],
        )
    })
}

#[cfg(test)]
mod tests;
