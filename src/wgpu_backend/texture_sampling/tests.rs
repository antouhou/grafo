use super::{ShapeTextureBinding, TextureSamplerKey, TextureSamplers};
use crate::commands::ShapeTextureSource;
use crate::core::{TextureMipmapMode, TextureSampling};
use std::{collections::HashSet, ptr};
use wgpu::{FilterMode, MipmapFilterMode};

#[test]
fn hardware_sampling_has_distinct_cache_slots_and_matching_descriptors() {
    let samplers = TextureSamplers::default();
    let mut slots = HashSet::new();
    for mipmap in [
        TextureMipmapMode::None,
        TextureMipmapMode::Nearest,
        TextureMipmapMode::Linear,
    ] {
        for (sampling, filter) in [
            (TextureSampling::Nearest { mipmap }, FilterMode::Nearest),
            (TextureSampling::Linear { mipmap }, FilterMode::Linear),
        ] {
            let key = TextureSamplerKey::from(sampling);
            let descriptor = key.descriptor();
            assert!(slots.insert(ptr::from_ref(samplers.slot(key))));
            assert_eq!(descriptor.min_filter, filter);
            assert_eq!(descriptor.mag_filter, filter);
            assert_eq!(
                descriptor.mipmap_filter,
                if mipmap == TextureMipmapMode::Linear {
                    MipmapFilterMode::Linear
                } else {
                    MipmapFilterMode::Nearest
                }
            );
            assert_eq!(descriptor.lod_min_clamp, 0.0);
            assert_eq!(
                descriptor.lod_max_clamp,
                if mipmap == TextureMipmapMode::None {
                    0.0
                } else {
                    32.0
                }
            );
            assert_eq!(descriptor.anisotropy_clamp, 1);
        }
    }
    for max_anisotropy in 2..=16 {
        let key = TextureSamplerKey::from(TextureSampling::Anisotropic { max_anisotropy });
        let descriptor = key.descriptor();
        assert!(slots.insert(ptr::from_ref(samplers.slot(key))));
        assert_eq!(descriptor.min_filter, FilterMode::Linear);
        assert_eq!(descriptor.mag_filter, FilterMode::Linear);
        assert_eq!(descriptor.mipmap_filter, MipmapFilterMode::Linear);
        assert_eq!(descriptor.anisotropy_clamp, max_anisotropy);
        assert_eq!(descriptor.lod_max_clamp, 32.0);
    }
    assert_eq!(
        TextureSamplerKey::from(TextureSampling::Anisotropic { max_anisotropy: 1 }),
        TextureSamplerKey::Linear {
            mipmap: TextureMipmapMode::Linear
        },
    );
}

#[test]
fn texture_binding_includes_sampler_and_ignores_unused_sampling() {
    let source = ShapeTextureSource::Managed(42);
    let linear = ShapeTextureBinding::new(source, TextureSampling::default());
    let nearest = ShapeTextureBinding::new(
        source,
        TextureSampling::Nearest {
            mipmap: TextureMipmapMode::None,
        },
    );
    assert_ne!(linear, nearest);
    assert_eq!(
        ShapeTextureBinding::new(
            ShapeTextureSource::None,
            TextureSampling::Anisotropic { max_anisotropy: 16 }
        ),
        ShapeTextureBinding::default(),
    );
}
