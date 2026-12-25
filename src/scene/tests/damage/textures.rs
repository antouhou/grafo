use super::super::{load_fixture_effects, Scene, TestBackend, TestSurface, TestTextureManager};
use crate::core::vertex::InstanceTransform;
use crate::core::{
    BackdropCaptureArea, BackdropEffectConfig, ContentEffectConfig, Shape, ShapeDrawOptions,
    ShapeMaskEffectConfig, ShapeTextureFitMode, UnsignedPhysicalRect,
};
use crate::render_backend::render_target::Surface;
use crate::render_backend::texture_manager::{
    AlphaMode, TextureManager, TextureMipmaps, TexturePixels,
};
use crate::render_backend::MaskEffectOutputCacheKey;
use crate::scene_state::SceneStateContext;

const WHITE_PIXEL: TexturePixels<'static> =
    TexturePixels::rgba8_srgb(&[255; 4], (1, 1), AlphaMode::Opaque);
const TRANSPARENT_PIXEL: TexturePixels<'static> =
    TexturePixels::rgba8_srgb(&[0; 4], (1, 1), AlphaMode::PremultipliedInLinearSpace);

fn scene(texture_manager: TestTextureManager) -> (Scene<TestBackend>, Surface<TestSurface>) {
    let size = (128, 96);
    let context = SceneStateContext::new(texture_manager.updates.clone());
    let mut scene = Scene::from_parts(
        TestBackend {
            texture_manager,
            size: Some(size),
            ..TestBackend::default()
        },
        context,
    );
    load_fixture_effects(&mut scene);
    for (bounds, options) in [
        (
            [(8.0, 8.0), (16.0, 16.0)],
            ShapeDrawOptions::new().background_texture_id(11),
        ),
        (
            [(40.0, 16.0), (48.0, 24.0)],
            ShapeDrawOptions::new().foreground_texture_id(11),
        ),
        (
            [(100.0, 64.0), (108.0, 72.0)],
            ShapeDrawOptions::new().background_texture_id(12),
        ),
    ] {
        scene
            .add_shape(Shape::rect(bounds), None, None, options)
            .unwrap();
    }
    let surface = Surface::from_resource(TestSurface::default(), size, true);
    (scene, surface)
}

fn rect(min: (u32, u32), max: (u32, u32)) -> Option<UnsignedPhysicalRect> {
    Some(UnsignedPhysicalRect::new(min.into(), max.into()))
}

#[test]
fn texture_mutations_damage_current_users_and_survive_failed_rendering() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface) = scene(manager.clone());
    manager
        .allocate_texture_with_data(11, (1, 1), TextureMipmaps::None, &[255; 4])
        .unwrap();
    manager
        .allocate_texture(12, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();

    manager
        .allocate_texture_with_data(11, (1, 1), TextureMipmaps::None, &[0; 4])
        .unwrap();
    manager
        .allocate_texture_with_data(11, (1, 1), TextureMipmaps::None, &[255; 4])
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (48, 24)));
    assert!(manager
        .allocate_texture(12, (1, 0), TextureMipmaps::None)
        .is_err());
    assert!(manager
        .allocate_texture_with_data(11, (1, 1), TextureMipmaps::None, &[0; 3])
        .is_err());
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);

    manager
        .load_data_into_texture(11, (0, 0), TRANSPARENT_PIXEL)
        .unwrap();
    manager
        .load_data_into_texture(12, (0, 0), TRANSPARENT_PIXEL)
        .unwrap();
    scene.backend.should_fail = true;
    assert!(scene.render(&mut surface).is_err());
    assert_eq!(scene.dirty_bounds, rect((8, 8), (108, 72)));
    scene.backend.should_fail = false;
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (108, 72)));

    manager.remove_texture(11);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (48, 24)));
    assert!(manager
        .load_data_into_texture(11, (0, 0), TRANSPARENT_PIXEL)
        .is_err());
    manager.remove_texture(11);
    manager
        .allocate_texture(99, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);

    manager
        .allocate_texture(11, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (48, 24)));
    manager.clear();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (108, 72)));
    manager.clear();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
}

fn attach_mask(
    scene: &mut Scene<TestBackend>,
    node_id: usize,
    texture_ids: &[u64],
) -> MaskEffectOutputCacheKey {
    scene
        .set_shape_mask_effect(
            node_id,
            7,
            &[1, 2, 3, 4],
            texture_ids,
            ShapeMaskEffectConfig::default(),
        )
        .unwrap();
    MaskEffectOutputCacheKey {
        effect_id: 7,
        texture_ids_hash: scene
            .state
            .shape_mask_effect(node_id)
            .unwrap()
            .textures
            .hash,
    }
}

#[test]
fn texture_updates_invalidate_matching_mask_inputs_in_one_batch() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface) = scene(manager.clone());
    scene.backend.texture_input_counts = &[(7, 3)];
    let first = attach_mask(&mut scene, 1, &[42, 9, 42]);
    let second = attach_mask(&mut scene, 2, &[9, 42, 42]);
    attach_mask(&mut scene, 3, &[99; 3]);
    let offscreen = scene
        .add_shape(
            Shape::rect([(160.0, 8.0), (176.0, 24.0)]),
            None,
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    let offscreen_mask = attach_mask(&mut scene, offscreen, &[42; 3]);
    scene.render(&mut surface).unwrap();
    assert_ne!(first, second);

    for id in [42, 11, 42, 9] {
        manager
            .allocate_texture(id, (1, 1), TextureMipmaps::None)
            .unwrap();
    }
    scene.backend.should_fail = true;
    assert!(scene.render(&mut surface).is_err());
    let mut expected = [first, second, offscreen_mask];
    expected.sort_unstable();
    assert_eq!(scene.backend.mask_invalidation_calls, 1);
    assert_eq!(scene.backend.invalidated_mask_result_keys, expected);
    assert_eq!(scene.backend.refreshed_uvs.len(), 2);

    scene.backend.invalidated_mask_result_keys.clear();
    scene.backend.should_fail = false;
    scene.backend.texture_upload_during_render = Some(42);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.mask_invalidation_calls, 1);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.mask_invalidation_calls, 2);
    assert_eq!(scene.backend.invalidated_mask_result_keys, expected);
    assert_eq!(scene.backend.root_scissor, rect((7, 7), (49, 25)));
    assert_eq!(surface.resource().shape_masks, 2);
}

#[test]
fn texture_updates_invalidate_skipped_masks_without_redrawing() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface) = scene(manager.clone());
    scene.backend.texture_input_counts = &[(7, 1)];
    let empty = scene
        .add_shape(
            Shape::builder().build(),
            None,
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    for (node_id, texture_id, outset) in [(1, 42, 128.0), (empty, 43, 8.0)] {
        scene
            .set_shape_mask_effect(
                node_id,
                7,
                &[1, 2, 3, 4],
                &[texture_id],
                ShapeMaskEffectConfig::new().outset(outset),
            )
            .unwrap();
        scene.render(&mut surface).unwrap();
        assert_eq!(surface.resource().shape_masks, 0);
        let mask = scene.state.shape_mask_effect(node_id).unwrap();
        let key = mask.texture_cache_key().unwrap();

        manager
            .allocate_texture(texture_id, (1, 1), TextureMipmaps::None)
            .unwrap();
        scene.render(&mut surface).unwrap();
        assert_eq!(scene.backend.invalidated_mask_result_keys, [key]);
        assert_eq!(scene.backend.root_scissor, None);
        scene.backend.invalidated_mask_result_keys.clear();
    }
}

#[test]
fn detached_mask_inputs_are_evicted_only_after_the_last_user_leaves() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface) = scene(manager.clone());
    scene.backend.texture_input_counts = &[(7, 1)];
    let shared = attach_mask(&mut scene, 1, &[42]);
    attach_mask(&mut scene, 2, &[42]);
    scene.render(&mut surface).unwrap();

    scene.remove_shape_mask_effect(1);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.mask_invalidation_calls, 0);

    let replacement = attach_mask(&mut scene, 2, &[9]);
    manager
        .allocate_texture(9, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    let mut expected = [shared, replacement];
    expected.sort_unstable();
    assert_eq!(scene.backend.invalidated_mask_result_keys, expected);

    scene.backend.invalidated_mask_result_keys.clear();
    manager
        .allocate_texture(42, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.mask_invalidation_calls, 1);
    assert_eq!(scene.backend.root_scissor, None);
    scene.clear();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.invalidated_mask_result_keys, [replacement]);
}

#[test]
fn shared_paint_and_effect_inputs_refresh_the_shape_once() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface) = scene(manager.clone());
    scene.backend.texture_input_counts = &[(7, 3), (8, 3), (9, 3)];
    let node = scene
        .add_shape(
            Shape::rect([(64.0, 24.0), (80.0, 40.0)]),
            None,
            None,
            ShapeDrawOptions::new()
                .background_texture_id(42)
                .foreground_texture_id(43),
        )
        .unwrap();
    let inputs = &[42, 43, 42];
    let mask = attach_mask(&mut scene, node, inputs);
    let parameters = &[1, 2, 3, 4];
    let content = ContentEffectConfig::new().outset(2.0);
    scene
        .set_subtree_effect(node, 8, parameters, inputs, content)
        .unwrap();
    scene
        .set_backdrop_effect(node, 9, parameters, inputs, BackdropEffectConfig::new())
        .unwrap();
    scene.render(&mut surface).unwrap();

    for &id in inputs {
        manager
            .allocate_texture(id, (1, 1), TextureMipmaps::None)
            .unwrap();
    }
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.refreshed_uvs, [node]);
    assert_eq!(scene.backend.invalidated_mask_result_keys, [mask]);
    assert_eq!(scene.backend.root_scissor, rect((61, 21), (83, 43)));
    assert_eq!(surface.resource().shape_masks, 1);
    assert_eq!(surface.resource().effects, [7, 9, 8]);
}

#[test]
fn shared_texture_updates_are_consumed_independently_by_scenes() {
    let manager = TestTextureManager::default();
    manager
        .allocate_texture(11, (1, 1), TextureMipmaps::None)
        .unwrap();
    let (mut first, mut first_surface) = scene(manager.clone());
    let (mut second, mut second_surface) = scene(manager.clone());
    second.remove_subtrees([1], |_| {});
    first.render(&mut first_surface).unwrap();
    second.render(&mut second_surface).unwrap();

    manager
        .load_data_into_texture(11, (0, 0), WHITE_PIXEL)
        .unwrap();
    first.render(&mut first_surface).unwrap();
    assert_eq!(first.backend.root_scissor, rect((8, 8), (48, 24)));
    first.render(&mut first_surface).unwrap();
    assert_eq!(first.backend.root_scissor, None);

    manager
        .load_data_into_texture(11, (0, 0), TRANSPARENT_PIXEL)
        .unwrap();
    drop(first);
    let (mut replacement, mut replacement_surface) = scene(manager.clone());
    replacement.render(&mut replacement_surface).unwrap();
    assert!(replacement.backend.refreshed_uvs.is_empty());
    second.render(&mut second_surface).unwrap();
    assert_eq!(second.backend.root_scissor, rect((40, 16), (48, 24)));
    assert_eq!(second.backend.refreshed_uvs, [2]);
    second.render(&mut second_surface).unwrap();
    assert_eq!(second.backend.root_scissor, None);

    manager
        .load_data_into_texture(11, (0, 0), WHITE_PIXEL)
        .unwrap();
    replacement.render(&mut replacement_surface).unwrap();
    assert_eq!(replacement.backend.root_scissor, rect((8, 8), (48, 24)));
    second.render(&mut second_surface).unwrap();
    assert_eq!(second.backend.root_scissor, rect((40, 16), (48, 24)));
}

#[test]
fn shared_effect_texture_updates_damage_each_output_and_survive_a_failed_render() {
    let manager = TestTextureManager::default();
    manager
        .allocate_texture(42, (1, 1), TextureMipmaps::None)
        .unwrap();
    let (mut content, mut content_surface) = scene(manager.clone());
    let (mut mask, mut mask_surface) = scene(manager.clone());
    content.backend.texture_input_counts = &[(7, 1)];
    mask.backend.texture_input_counts = &[(7, 1)];
    content
        .set_subtree_effect(
            2,
            7,
            &[1, 2, 3, 4],
            &[42],
            ContentEffectConfig::new().outsets(2.0, 3.0, 4.0, 5.0),
        )
        .unwrap();
    mask.set_shape_mask_effect(
        3,
        7,
        &[1, 2, 3, 4],
        &[42],
        ShapeMaskEffectConfig::new()
            .outsets(2.0, 3.0, 4.0, 5.0)
            .downsample(0.5),
    )
    .unwrap();
    content.render(&mut content_surface).unwrap();
    mask.render(&mut mask_surface).unwrap();

    manager
        .load_data_into_texture(42, (0, 0), WHITE_PIXEL)
        .unwrap();
    content.backend.should_fail = true;
    assert!(content.render(&mut content_surface).is_err());
    content.backend.should_fail = false;
    content.render(&mut content_surface).unwrap();
    assert_eq!(content.backend.root_scissor, rect((38, 13), (52, 29)));
    assert_eq!(content_surface.resource().effects, [7]);
    content.render(&mut content_surface).unwrap();
    assert_eq!(content.backend.root_scissor, None);

    mask.render(&mut mask_surface).unwrap();
    let padded_mask = rect((97, 60), (113, 78));
    assert_eq!(mask.backend.root_scissor, padded_mask);
    assert_eq!(mask_surface.resource().shape_masks, 1);
    manager.remove_texture(42);
    mask.render(&mut mask_surface).unwrap();
    assert_eq!(mask.backend.root_scissor, padded_mask);
    manager
        .allocate_texture(42, (1, 1), TextureMipmaps::None)
        .unwrap();
    mask.render(&mut mask_surface).unwrap();
    assert_eq!(mask.backend.root_scissor, padded_mask);
    mask.render(&mut mask_surface).unwrap();
    assert_eq!(mask.backend.root_scissor, None);
    assert!(mask.backend.refreshed_uvs.is_empty());
    assert!(content.backend.refreshed_uvs.is_empty());
}

#[test]
fn texture_damage_is_expanded_through_chained_backdrop_captures() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface) = scene(manager.clone());
    scene.backend.texture_input_counts = &[(7, 1)];
    for (output, input, texture_id) in [
        ([(48.0, 8.0), (56.0, 16.0)], [(0.0, 0.0), (24.0, 24.0)], 42),
        ([(80.0, 8.0), (88.0, 16.0)], [(48.0, 0.0), (64.0, 32.0)], 43),
    ] {
        let node = scene
            .add_shape(Shape::rect(output), None, None, ShapeDrawOptions::new())
            .unwrap();
        scene
            .set_backdrop_effect(
                node,
                7,
                &[1, 2, 3, 4],
                &[texture_id],
                BackdropEffectConfig::new().capture_area(BackdropCaptureArea::ScreenRect(input)),
            )
            .unwrap();
    }
    scene.render(&mut surface).unwrap();
    manager
        .allocate_texture_with_data(11, (1, 1), TextureMipmaps::None, &[255; 4])
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((0, 0), (88, 32)));
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);

    manager
        .allocate_texture(42, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((0, 0), (88, 32)));
    assert_eq!(surface.resource().effects, [7, 7]);
}

#[test]
fn texture_damage_uses_current_associations_after_node_slot_reuse() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface) = scene(manager.clone());
    scene.render(&mut surface).unwrap();
    scene.remove_subtrees([1, 2], |_| {});
    let reused = scene
        .add_shape(
            Shape::rect([(80.0, 80.0), (88.0, 88.0)]),
            None,
            None,
            ShapeDrawOptions::new().background_texture_id(12),
        )
        .unwrap();
    assert!([1, 2].contains(&reused));
    scene.render(&mut surface).unwrap();

    manager
        .allocate_texture(11, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
    manager
        .allocate_texture(12, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((80, 64), (108, 88)));
}

#[test]
fn updates_during_rendering_remain_pending_for_the_next_render() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface) = scene(manager.clone());
    manager
        .allocate_texture(11, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    scene.backend.texture_upload_during_render = Some(11);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (48, 24)));
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
}

#[test]
fn scale_changes_refresh_only_original_size_shapes_once_per_shape() {
    let (mut scene, _) = scene(TestTextureManager::default());
    let shape = scene
        .add_shape(
            Shape::rect([(0.0, 0.0), (32.0, 32.0)]),
            None,
            None,
            ShapeDrawOptions::new()
                .background_texture_id(11)
                .foreground_texture_id(12)
                .texture_fit_mode(ShapeTextureFitMode::OriginalSize),
        )
        .unwrap();

    scene.change_scale_factor(2.0).unwrap();
    assert_eq!(scene.backend.refreshed_uvs, [shape]);
    scene.change_scale_factor(2.0).unwrap();
    scene.resize((96, 96));
    assert_eq!(scene.backend.refreshed_uvs, [shape]);
}

#[test]
fn texture_damage_respects_transforms_scale_and_viewport_clipping() {
    let manager = TestTextureManager::default();
    let size = (64, 48);
    let mut scene = Scene::from_parts(
        TestBackend {
            texture_manager: manager.clone(),
            size: Some(size),
            ..TestBackend::default()
        },
        SceneStateContext::new(manager.updates.clone()),
    );
    scene.change_scale_factor(2.0).unwrap();
    scene
        .add_shape(
            Shape::rect([(0.0, 0.0), (16.0, 8.0)]),
            None,
            None,
            ShapeDrawOptions::new()
                .background_texture_id(11)
                .transform(InstanceTransform::translation(24.0, 8.0)),
        )
        .unwrap();
    let mut surface = Surface::from_resource(TestSurface::default(), size, true);
    scene.render(&mut surface).unwrap();
    manager
        .allocate_texture(11, (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((48, 16), (64, 32)));
}
