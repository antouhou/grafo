use super::{
    CachedShapeMask, IntermediateTexture, IntermediateTextureResources, ShapeMaskCacheKey,
    ShapeMaskEffectCacheKey,
};
use crate::commands::IntermediateTextureId;
use crate::core::cache::CachedTessellation;
use crate::core::vertex::CustomVertex;
use crate::core::Shape;
use crate::render_backend::MaskEffectOutputCacheKey;
use lyon::tessellation::VertexBuffers;
use std::sync::Arc;
use wgpu::{Device, DeviceDescriptor, TextureFormat};

fn tessellation() -> Arc<CachedTessellation> {
    Arc::new(CachedTessellation {
        source: Arc::new(Shape::rect([(0.0, 0.0), (10.0, 10.0)])),
        is_rect: false,
        boundary_edges: Vec::new(),
        rounded_rect_boundary: None,
        vertex_buffers: Arc::new(VertexBuffers::<CustomVertex, u32>::new()),
        local_bounds: [(0.0, 0.0), (10.0, 10.0)],
        texture_mapping_size: [10.0, 10.0],
    })
}

fn cache_key(
    tessellation: Arc<CachedTessellation>,
    parameters_hash: u64,
) -> ShapeMaskEffectCacheKey {
    ShapeMaskEffectCacheKey {
        mask_key: ShapeMaskCacheKey {
            tessellation,
            local_raster_origin: [-1, -1],
            raster_size: [12, 12],
            scale_factor_bits: 1.0f64.to_bits(),
            downsample_bits: 1.0f32.to_bits(),
            texture_format: TextureFormat::Bgra8UnormSrgb,
        },
        effect_key: MaskEffectOutputCacheKey {
            effect_id: 7,
            texture_ids_hash: 3,
        },
        parameters_hash,
    }
}

fn cache_result(
    resources: &mut IntermediateTextureResources,
    device: &Device,
    key: &ShapeMaskEffectCacheKey,
) -> IntermediateTextureId {
    let output = IntermediateTexture {
        texture: resources
            .pool
            .acquire_color_only(device, 12, 12, key.mask_key.texture_format, 1),
        bind_group: None,
    };
    resources.insert_cached(key.clone(), output)
}

#[test]
fn cache_key_uses_tessellation_identity_and_effect_argument_hashes() {
    let shared_tessellation = tessellation();
    let first_key = cache_key(Arc::clone(&shared_tessellation), 1);
    let equal_key = cache_key(Arc::clone(&shared_tessellation), 1);
    let different_params = cache_key(Arc::clone(&shared_tessellation), 2);
    let mut different_texture_ids = first_key.clone();
    different_texture_ids.effect_key.texture_ids_hash = 4;
    let different_tessellation = cache_key(tessellation(), 1);

    assert!(first_key == equal_key);
    assert!(first_key != different_params);
    assert!(first_key != different_texture_ids);
    assert!(first_key != different_tessellation);
}

#[test]
fn cache_key_differs_when_only_downsample_changes() {
    let shared_tessellation = tessellation();
    let full_resolution_key = cache_key(Arc::clone(&shared_tessellation), 1);
    let mut downsampled_key = full_resolution_key.clone();
    downsampled_key.mask_key.downsample_bits = 0.5f32.to_bits();

    assert!(full_resolution_key != downsampled_key);
}

#[test]
fn texture_updates_evict_only_dependent_results_across_frames() {
    let (device, _) = Device::noop(&DeviceDescriptor::default());
    let mut resources = IntermediateTextureResources::new();
    let geometry = tessellation();
    let previous = cache_key(Arc::clone(&geometry), 1);
    let current = cache_key(tessellation(), 2);
    let mut other_inputs = previous.clone();
    other_inputs.effect_key.texture_ids_hash = 4;
    let mut other_effect = previous.clone();
    other_effect.effect_key.effect_id = 8;
    let mask =
        resources
            .pool
            .acquire_color_only(&device, 12, 12, previous.mask_key.texture_format, 1);
    resources
        .shape_masks
        .insert(previous.mask_key.clone(), CachedShapeMask { texture: mask });
    let previous_output = cache_result(&mut resources, &device, &previous);
    let other_inputs_output = cache_result(&mut resources, &device, &other_inputs);
    assert_eq!(resources.collect_unused_shape_mask_effects(), (0, 0));
    let current_output = cache_result(&mut resources, &device, &current);
    let other_effect_output = cache_result(&mut resources, &device, &other_effect);

    resources.invalidate_mask_results(&[previous.effect_key]);
    assert!(!resources.sampled_textures.contains_key(&previous_output));
    assert!(!resources.sampled_textures.contains_key(&current_output));
    assert!(resources.work_textures.is_empty());
    assert_eq!(resources.shape_mask_effect_results.get(&previous), None);
    assert_eq!(resources.shape_mask_effect_results.get(&current), None);
    assert_eq!(
        resources.shape_mask_effect_results.get(&other_inputs),
        Some(other_inputs_output)
    );
    assert!(resources.shape_masks.get_mut(&previous.mask_key).is_some());

    resources.invalidate_shape_mask_effect(7);
    assert_eq!(resources.shape_mask_effect_results.get(&other_inputs), None);
    assert_eq!(
        resources.shape_mask_effect_results.get(&other_effect),
        Some(other_effect_output)
    );
}

fn finish_mask_frame(resources: &mut IntermediateTextureResources, output: IntermediateTextureId) {
    resources.insert_cached_output(IntermediateTextureId::Planned(0), output);
    resources.finish_plan();
    assert_eq!(resources.collect_unused_shape_mask_effects(), (0, 0));
    resources.recycle_submitted();
}

#[test]
fn mask_redraws_reuse_the_output_and_its_bucket_across_cache_hits() {
    let (device, _) = Device::noop(&DeviceDescriptor::default());
    let mut resources = IntermediateTextureResources::new();
    let key = cache_key(tessellation(), 1);
    let format = key.mask_key.texture_format;
    let output = cache_result(&mut resources, &device, &key);
    let spare = resources
        .pool
        .acquire_color_only(&device, 24, 24, format, 1);
    let spare_id = spare.texture_id;
    resources.work_textures.push(spare);
    finish_mask_frame(&mut resources, output);

    for _ in 0..2 {
        resources.invalidate_mask_results(&[key.effect_key]);
        let redrawn = cache_result(&mut resources, &device, &key);
        assert_eq!(redrawn, output);
        let spare = resources
            .pool
            .acquire_color_only(&device, 24, 24, format, 1);
        assert_eq!(spare.texture_id, spare_id);
        finish_mask_frame(&mut resources, redrawn);
        assert_eq!(resources.pool.bucket_count(), 1);

        let cached = resources.shape_mask_effect_results.get(&key).unwrap();
        assert_eq!(cached, output);
        resources.work_textures.push(spare);
        finish_mask_frame(&mut resources, cached);
        assert_eq!(resources.pool.bucket_count(), 2);
    }

    resources.invalidate_mask_results(&[key.effect_key]);
    resources.recycle_submitted();
    assert_eq!(resources.pool.bucket_count(), 0);
}
