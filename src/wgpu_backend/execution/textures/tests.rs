use super::{ShapeMaskCacheKey, ShapeMaskEffectCacheKey};
use crate::core::cache::CachedTessellation;
use crate::core::vertex::CustomVertex;
use lyon::tessellation::VertexBuffers;
use std::sync::Arc;
use wgpu::TextureFormat;

fn tessellation() -> Arc<CachedTessellation> {
    Arc::new(CachedTessellation {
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
        effect_id: 7,
        parameters_hash,
        texture_ids_hash: 3,
    }
}

#[test]
fn cache_key_uses_tessellation_identity_and_effect_argument_hashes() {
    let shared_tessellation = tessellation();
    let first_key = cache_key(Arc::clone(&shared_tessellation), 1);
    let equal_key = cache_key(Arc::clone(&shared_tessellation), 1);
    let different_params = cache_key(Arc::clone(&shared_tessellation), 2);
    let mut different_texture_ids = first_key.clone();
    different_texture_ids.texture_ids_hash = 4;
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
