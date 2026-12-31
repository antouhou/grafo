use super::{CoverageUploads, SHARED_BUFFER_BYTES};
use crate::core::{BorderRadii, Shape, TransformInstance, Viewport};
use crate::scene_state::{SceneState, SceneStateContext};
use crate::wgpu_backend::execution::shapes::coverage::{
    CoverageBuilder, CoverageCache, CoverageGeometry,
};
use std::sync::Arc;

fn sloped_stripes_with_solid_span(stripe_count: u32, height: f32) -> Shape {
    let mut shape = Shape::builder();
    // Sloped stripes keep generating distinct samples across the upload.
    let offset = height * 0.125;
    for stripe in 0..stripe_count {
        let left = stripe as f32 * 8.0 + 0.25;
        shape = shape
            .begin((left, 0.25))
            .line_to((left + 0.5, 0.25))
            .line_to((left + 0.5 + offset, height))
            .line_to((left + offset, height))
            .close();
    }
    let left = stripe_count as f32 * 8.0 + 8.25 + offset;
    shape
        .begin((left, 0.25))
        .line_to((left + 24.0, 0.25))
        .line_to((left + 24.0, height))
        .line_to((left, height))
        .close()
        .build()
}

#[test]
fn pan_before_render_rasterizes_only_surviving_placements() {
    let viewport = Viewport {
        physical_size: (256, 128),
        scale_factor: 2.0,
    };
    let mut scene = SceneState::new(SceneStateContext::default(), viewport);
    let shape = scene
        .tessellate(&Shape::rect([(1.0, 1.0), (5.0, 5.0)]), None)
        .unwrap();
    let mut cache = CoverageCache::new();
    let prepare = |cache: &mut CoverageCache, x| {
        cache.prepare(
            &shape.fill_tessellation.base_lod_tessellation,
            Some(TransformInstance::translation(x, 0.0)),
            viewport,
        )
    };
    let retained = prepare(&mut cache, 0.0);
    let mut moving = prepare(&mut cache, 1.0);
    for step in 1..=32 {
        let next = prepare(&mut cache, step as f32 / 128.0);
        cache.release_draw(moving);
        moving = next;
    }
    cache.seal_pending(viewport);
    let storage = &moving.allocation.raster().storage;
    assert!(Arc::ptr_eq(storage, &retained.allocation.raster().storage));
    assert_eq!(storage.geometry.get().unwrap().projections.len(), 2);
    assert!(moving.allocation.raster().range.tile_count > 0);
}

#[test]
fn discarded_draws_release_only_unreferenced_pending_uploads() {
    let viewport = Viewport {
        physical_size: (32, 16),
        scale_factor: 1.0,
    };
    let mut scene = SceneState::new(SceneStateContext::default(), viewport);
    let shape = scene
        .tessellate(&Shape::rect([(1.0, 1.0), (5.0, 5.0)]), None)
        .unwrap();
    let mut cache = CoverageCache::new();
    let prepare = |cache: &mut CoverageCache, x| {
        cache.prepare(
            &shape.fill_tessellation.base_lod_tessellation,
            Some(TransformInstance::translation(x, 0.0)),
            viewport,
        )
    };
    let first = prepare(&mut cache, 0.0);
    cache.seal_pending(viewport);
    let first_upload = Arc::downgrade(&first.allocation.raster().storage);
    let second = prepare(&mut cache, 0.25);
    let shared = prepare(&mut cache, 0.5);
    cache.seal_pending(viewport);
    assert!(Arc::ptr_eq(
        &second.allocation.raster().storage,
        &shared.allocation.raster().storage
    ));

    cache.release_draw(first);
    cache.release_draw(second);
    cache.discard_unused();
    assert!(first_upload.upgrade().is_none());
    assert!(shared.allocation.raster().storage.geometry.get().is_some());
}

#[test]
fn retained_small_path_does_not_keep_oversized_upload_alive() {
    let viewport = Viewport {
        physical_size: (1024, 2048),
        scale_factor: 1.0,
    };
    let mut scene = SceneState::new(SceneStateContext::default(), viewport);
    let small = scene
        .tessellate(
            &Shape::rounded_rect([(0.375, 0.625), (12.875, 12.25)], BorderRadii::new(3.0)),
            None,
        )
        .unwrap();
    let large = scene
        .tessellate(&sloped_stripes_with_solid_span(64, 2047.75), None)
        .unwrap();
    let mut builder = CoverageBuilder::default();
    for transform in [None, Some(TransformInstance::translation(4096.0, 0.0))] {
        let mut uploads = CoverageUploads::default();
        let retained = uploads.prepare(
            &mut builder,
            &small.fill_tessellation.base_lod_tessellation,
            transform,
            viewport,
        );
        let temporary = uploads.prepare(
            &mut builder,
            &large.fill_tessellation.base_lod_tessellation,
            None,
            viewport,
        );
        assert!(!Arc::ptr_eq(&retained.storage, &temporary.storage));
        assert!(uploads.pending[0].geometry.byte_len() < SHARED_BUFFER_BYTES);
        assert!(uploads.pending[1].geometry.byte_len() > 4 * 1024 * 1024);
        let following = uploads.prepare(
            &mut builder,
            &small.fill_tessellation.base_lod_tessellation,
            None,
            viewport,
        );
        assert!(!Arc::ptr_eq(&following.storage, &temporary.storage));
        let temporary_storage = Arc::downgrade(&temporary.storage);
        uploads.clear();
        drop(temporary);
        assert!(temporary_storage.upgrade().is_none());
        assert_eq!(Arc::strong_count(&retained.storage), 1);
    }
}

#[test]
fn incoming_path_size_limits_groups_and_preserves_coverage_offsets() {
    let viewport = Viewport {
        physical_size: (512, 128),
        scale_factor: 1.0,
    };
    let mut scene = SceneState::new(SceneStateContext::default(), viewport);
    let small = scene
        .tessellate(
            &Shape::rounded_rect([(0.375, 0.625), (12.875, 12.25)], BorderRadii::new(3.0)),
            None,
        )
        .unwrap();
    let medium = scene
        .tessellate(&sloped_stripes_with_solid_span(32, 127.75), None)
        .unwrap();
    let mut builder = CoverageBuilder::default();
    let mut expected = CoverageGeometry::default();
    let medium_coverage_draw = builder.build(
        &medium.fill_tessellation.base_lod_tessellation,
        None,
        1.0,
        viewport.physical_size,
        &mut expected,
    );
    assert!(expected.byte_len() < SHARED_BUFFER_BYTES);
    assert!(expected.byte_len() * 2 > SHARED_BUFFER_BYTES);
    assert!(medium_coverage_draw.range.solid_tile_count > 0);
    let mut uploads = CoverageUploads::default();
    let first_small = uploads.prepare(
        &mut builder,
        &small.fill_tessellation.base_lod_tessellation,
        None,
        viewport,
    );
    let first_medium = uploads.prepare(
        &mut builder,
        &medium.fill_tessellation.base_lod_tessellation,
        None,
        viewport,
    );
    let second_medium = uploads.prepare(
        &mut builder,
        &medium.fill_tessellation.base_lod_tessellation,
        None,
        viewport,
    );
    let second_small = uploads.prepare(
        &mut builder,
        &small.fill_tessellation.base_lod_tessellation,
        None,
        viewport,
    );
    assert!(Arc::ptr_eq(&first_small.storage, &first_medium.storage));
    assert!(!Arc::ptr_eq(&first_medium.storage, &second_medium.storage));
    assert!(Arc::ptr_eq(&second_medium.storage, &second_small.storage));
    assert!(uploads
        .pending
        .iter()
        .all(|pending| pending.geometry.byte_len() <= SHARED_BUFFER_BYTES));
    assert_eq!(second_medium.range.tile_start, 0);
    assert_eq!(
        second_medium.range.tile_count,
        medium_coverage_draw.range.tile_count
    );
    assert_eq!(
        second_medium.range.solid_tile_count,
        medium_coverage_draw.range.solid_tile_count
    );
    let actual = &uploads.pending[1].geometry;
    assert_eq!(
        &actual.coverage[..expected.coverage.len()],
        expected.coverage
    );
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(&actual.projections[..1]),
        bytemuck::cast_slice::<_, u8>(&expected.projections),
    );
    for (actual_tile, expected_tile) in actual.tiles.iter().zip(&expected.tiles) {
        assert_eq!(actual_tile.min, expected_tile.min);
        assert_eq!(actual_tile.max, expected_tile.max);
        assert_eq!(actual_tile.projection_index, expected_tile.projection_index);
        assert_eq!(actual_tile.coverage_start, expected_tile.coverage_start);
    }
}
