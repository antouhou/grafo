use super::{extend_disjoint_bounds, LeafBatch};
use crate::commands::{
    DrawClip, ShapeDraw, ShapeDrawId, ShapeDrawMaterial, ShapeTextureLayer, ShapeTextureSource,
    TextureSamplingCoordinates,
};
use crate::core::{
    CubicResampler, TextureId, TextureMipmapMode, TextureSampling, UnsignedPhysicalRect,
};
use crate::wgpu_backend::execution::shapes::ShapeBufferLocation;
use crate::wgpu_backend::texture_sampling::TextureSamplerKey;
use crate::wgpu_backend::vertex::GeometryBufferRange;

fn draw() -> ShapeDraw {
    ShapeDraw {
        id: ShapeDrawId(1),
        material: ShapeDrawMaterial {
            has_gradient_fill: false,
            texture_sources: [
                ShapeTextureSource::Managed(TextureId(1)),
                ShapeTextureSource::None,
            ],
            texture_sampling: [TextureSampling::default(); 2],
            under_fill_texture: None,
        },
    }
}

fn location(instance_index: usize) -> ShapeBufferLocation {
    ShapeBufferLocation {
        geometry_range: GeometryBufferRange {
            index_start: 3,
            index_count: 6,
            vertex_start: 4,
            vertex_count: 4,
        },
        instance_index,
    }
}

fn clip() -> DrawClip {
    DrawClip {
        scissor: UnsignedPhysicalRect::new((2, 3).into(), (20, 30).into()),
        stencil_reference: 2,
    }
}

fn batch(instance_index: usize) -> LeafBatch {
    LeafBatch::new(draw(), clip(), location(instance_index)).unwrap()
}

#[test]
fn matching_samplers_preserve_consecutive_instance_batching() {
    let sampling_modes = [
        TextureSampling::Nearest {
            mipmap: TextureMipmapMode::None,
        },
        TextureSampling::Nearest {
            mipmap: TextureMipmapMode::Nearest,
        },
        TextureSampling::Nearest {
            mipmap: TextureMipmapMode::Linear,
        },
        TextureSampling::Linear {
            mipmap: TextureMipmapMode::None,
        },
        TextureSampling::Linear {
            mipmap: TextureMipmapMode::Nearest,
        },
        TextureSampling::Linear {
            mipmap: TextureMipmapMode::Linear,
        },
        TextureSampling::Anisotropic { max_anisotropy: 8 },
    ];
    for background in sampling_modes {
        for foreground in sampling_modes {
            let mut first = draw();
            first.material.texture_sources[1] = ShapeTextureSource::Managed(TextureId(2));
            first.material.texture_sampling = [background, foreground];
            let mut pending = LeafBatch::new(first, clip(), location(7)).unwrap();
            for instance_index in 8..12 {
                assert!(pending
                    .try_append(&LeafBatch::new(first, clip(), location(instance_index)).unwrap()));
            }
            assert_eq!(pending.first_instance_index, 7);
            assert_eq!(pending.instance_count, 5);
            assert_eq!(pending.geometry_range, location(7).geometry_range);
            assert_eq!(pending.clip, clip());
        }
    }
}

#[test]
fn unused_sampling_and_equivalent_samplers_do_not_split_batches() {
    let mut first = draw();
    first.material.texture_sampling[0] = TextureSampling::Linear {
        mipmap: TextureMipmapMode::Linear,
    };
    let mut next = first;
    next.material.texture_sampling = [
        TextureSampling::Anisotropic { max_anisotropy: 1 },
        TextureSampling::Nearest {
            mipmap: TextureMipmapMode::Nearest,
        },
    ];
    let mut pending = LeafBatch::new(first, clip(), location(7)).unwrap();
    assert!(pending.try_append(&LeafBatch::new(next, clip(), location(8)).unwrap()));

    let mut first = draw();
    first.material.texture_sampling[0] = TextureSampling::Cubic(CubicResampler::mitchell());
    let mut pending = LeafBatch::new(first, clip(), location(7)).unwrap();
    for (instance_index, resampler) in [
        (8, CubicResampler::mitchell()),
        (9, CubicResampler::catmull_rom()),
    ] {
        let mut next = first;
        next.material.texture_sampling[0] = TextureSampling::Cubic(resampler);
        assert!(
            pending.try_append(&LeafBatch::new(next, clip(), location(instance_index)).unwrap())
        );
    }
}

#[test]
fn cubic_and_hardware_sampling_require_different_batches() {
    for layer in 0..2 {
        for hardware in [
            TextureSampling::default(),
            TextureSampling::Nearest {
                mipmap: TextureMipmapMode::None,
            },
        ] {
            let mut first = draw();
            first.material.texture_sources[1] = ShapeTextureSource::Managed(TextureId(2));
            first.material.texture_sampling[layer] = hardware;
            let mut next = first;
            next.material.texture_sampling[layer] =
                TextureSampling::Cubic(CubicResampler::mitchell());
            let mut pending = LeafBatch::new(first, clip(), location(7)).unwrap();
            assert!(!pending.try_append(&LeafBatch::new(next, clip(), location(8)).unwrap()));
            assert_eq!(pending.instance_count, 1);
            assert!(pending.try_append(&LeafBatch::new(first, clip(), location(8)).unwrap()));
        }
    }
}

#[test]
fn incompatible_draws_leave_the_pending_batch_unchanged() {
    let mut different_geometry = batch(8);
    different_geometry.geometry_range.index_start += 6;
    let mut different_background = batch(8);
    different_background.texture_bindings[0].source = ShapeTextureSource::Managed(TextureId(2));
    let mut different_foreground = batch(8);
    different_foreground.texture_bindings[1].source = ShapeTextureSource::Managed(TextureId(3));
    let mut different_scissor = batch(8);
    different_scissor.clip.scissor = UnsignedPhysicalRect::new((4, 5).into(), (20, 30).into());
    let mut different_stencil = batch(8);
    different_stencil.clip.stencil_reference += 1;

    for next in [
        different_geometry,
        different_background,
        different_foreground,
        different_scissor,
        different_stencil,
        batch(7),
        batch(9),
    ] {
        let mut pending = batch(7);
        assert!(!pending.try_append(&next));
        assert_eq!(pending.first_instance_index, 7);
        assert_eq!(pending.instance_count, 1);
        assert!(pending.try_append(&batch(8)));
    }
}

#[test]
fn changing_either_layer_sampler_splits_a_batch() {
    let mut first = draw();
    first.material.texture_sources[1] = ShapeTextureSource::Managed(TextureId(2));
    for layer in 0..2 {
        for sampling in [
            TextureSampling::Nearest {
                mipmap: TextureMipmapMode::None,
            },
            TextureSampling::Linear {
                mipmap: TextureMipmapMode::Nearest,
            },
            TextureSampling::Linear {
                mipmap: TextureMipmapMode::Linear,
            },
            TextureSampling::Anisotropic { max_anisotropy: 8 },
        ] {
            let mut next = first;
            next.material.texture_sampling[layer] = sampling;
            let mut pending = LeafBatch::new(first, clip(), location(7)).unwrap();
            assert!(!pending.try_append(&LeafBatch::new(next, clip(), location(8)).unwrap()));
            assert_eq!(pending.instance_count, 1);
            assert_eq!(
                pending.texture_bindings[layer].sampler,
                TextureSamplerKey::default()
            );
            assert!(pending.try_append(&LeafBatch::new(first, clip(), location(8)).unwrap()));
        }
    }
}

#[test]
fn gradient_and_under_fill_materials_require_individual_draws() {
    let mut gradient = draw();
    gradient.material.has_gradient_fill = true;
    let mut under_fill = draw();
    under_fill.material.under_fill_texture = Some(ShapeTextureLayer {
        source: ShapeTextureSource::Managed(TextureId(4)),
        sampling_coordinates: TextureSamplingCoordinates::ShapeUv,
        sampling: TextureSampling::default(),
    });
    for draw in [gradient, under_fill] {
        assert!(LeafBatch::new(draw, clip(), location(7)).is_none());
    }
}

#[test]
fn coverage_batches_reject_overlap_with_any_prior_instance() {
    let mut bounds = UnsignedPhysicalRect::new((4, 4).into(), (20, 20).into());
    assert!(extend_disjoint_bounds(
        &mut bounds,
        UnsignedPhysicalRect::new((24, 4).into(), (40, 20).into())
    ));
    let previous = bounds;
    assert!(!extend_disjoint_bounds(
        &mut bounds,
        UnsignedPhysicalRect::new((12, 4).into(), (28, 20).into())
    ));
    assert_eq!(bounds, previous);
    assert!(extend_disjoint_bounds(
        &mut bounds,
        UnsignedPhysicalRect::new((4, 24).into(), (20, 40).into())
    ));
}
