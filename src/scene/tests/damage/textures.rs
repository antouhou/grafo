use super::super::{load_fixture_effects, Scene, TestBackend, TestSurface, TestTextureManager};
use crate::core::vertex::InstanceTransform;
use crate::core::{
    BackdropCaptureArea, BackdropEffectConfig, EffectArguments, EffectId, NodeId, Shape,
    ShapeDrawOptions, ShapeMaskEffectConfig, ShapeTextureFitMode, SubtreeEffectConfig, TextureId,
    UnsignedPhysicalRect,
};
use crate::render_backend::render_target::Surface;
use crate::render_backend::texture_manager::{
    AlphaMode, TextureManager, TextureMipmaps, TexturePixels, TextureStorageFormat,
};
use crate::render_backend::MaskEffectOutputCacheKey;
use crate::scene_state::SceneStateContext;

const WHITE_PIXEL: TexturePixels<'static> =
    TexturePixels::rgba8_srgb(&[255; 4], (1, 1), AlphaMode::Opaque);
const TRANSPARENT_PIXEL: TexturePixels<'static> =
    TexturePixels::rgba8_srgb(&[0; 4], (1, 1), AlphaMode::PremultipliedInLinearSpace);

fn scene(
    texture_manager: TestTextureManager,
) -> (Scene<TestBackend>, Surface<TestSurface>, [NodeId; 3]) {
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
    let nodes = [
        (
            [(8.0, 8.0), (16.0, 16.0)],
            ShapeDrawOptions::new().background_texture_id(TextureId(11)),
        ),
        (
            [(40.0, 16.0), (48.0, 24.0)],
            ShapeDrawOptions::new().foreground_texture_id(TextureId(11)),
        ),
        (
            [(100.0, 64.0), (108.0, 72.0)],
            ShapeDrawOptions::new().background_texture_id(TextureId(12)),
        ),
    ]
    .map(|(bounds, options)| {
        scene
            .add_shape(Shape::rect(bounds), None, None, options)
            .unwrap()
    });
    let surface = Surface::from_resource(TestSurface::default(), size, true);
    (scene, surface, nodes)
}

fn rect(min: (u32, u32), max: (u32, u32)) -> Option<UnsignedPhysicalRect> {
    Some(UnsignedPhysicalRect::new(min.into(), max.into()))
}

#[test]
fn texture_mutations_damage_current_users_and_survive_failed_rendering() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface, _) = scene(manager.clone());
    manager
        .allocate_texture_with_pixels(
            TextureId(11),
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::None,
            WHITE_PIXEL,
        )
        .unwrap();
    manager
        .allocate_texture(TextureId(12), (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();

    manager
        .allocate_texture_with_pixels(
            TextureId(11),
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::None,
            TRANSPARENT_PIXEL,
        )
        .unwrap();
    manager
        .allocate_texture_with_pixels(
            TextureId(11),
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::None,
            WHITE_PIXEL,
        )
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (48, 24)));
    assert!(manager
        .allocate_texture(TextureId(12), (1, 0), TextureMipmaps::None)
        .is_err());
    assert!(manager
        .allocate_texture_with_pixels(
            TextureId(11),
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::None,
            TexturePixels::rgba8_srgb(&[0; 3], (1, 1), AlphaMode::PremultipliedInLinearSpace),
        )
        .is_err());
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);

    manager
        .load_data_into_texture(TextureId(11), (0, 0), TRANSPARENT_PIXEL)
        .unwrap();
    manager
        .load_data_into_texture(TextureId(12), (0, 0), TRANSPARENT_PIXEL)
        .unwrap();
    scene.backend.should_fail = true;
    assert!(scene.render(&mut surface).is_err());
    assert_eq!(scene.dirty_bounds, rect((8, 8), (108, 72)));
    scene.backend.should_fail = false;
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (108, 72)));

    manager.remove_texture(TextureId(11));
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (48, 24)));
    assert!(manager
        .load_data_into_texture(TextureId(11), (0, 0), TRANSPARENT_PIXEL)
        .is_err());
    manager.remove_texture(TextureId(11));
    manager
        .allocate_texture(TextureId(99), (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);

    manager
        .allocate_texture(TextureId(11), (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (48, 24)));
    manager.remove_texture(TextureId(11));
    manager.remove_texture(TextureId(12));
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (108, 72)));
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
}

fn attach_mask(
    scene: &mut Scene<TestBackend>,
    node_id: NodeId,
    texture_ids: &[TextureId],
) -> MaskEffectOutputCacheKey {
    scene
        .set_shape_mask_effect(
            node_id,
            EffectArguments::new(EffectId(7))
                .params(&[1, 2, 3, 4])
                .textures(texture_ids),
            ShapeMaskEffectConfig::default(),
        )
        .unwrap();
    MaskEffectOutputCacheKey {
        effect_id: EffectId(7),
        texture_ids_hash: scene
            .state
            .shape_mask_effect(node_id.0)
            .unwrap()
            .textures
            .hash,
    }
}

#[test]
fn texture_updates_invalidate_matching_mask_inputs_in_one_batch() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface, nodes) = scene(manager.clone());
    scene.backend.texture_input_counts = &[(EffectId(7), 3)];
    let first = attach_mask(
        &mut scene,
        nodes[0],
        &[TextureId(42), TextureId(9), TextureId(42)],
    );
    let second = attach_mask(
        &mut scene,
        nodes[1],
        &[TextureId(9), TextureId(42), TextureId(42)],
    );
    attach_mask(&mut scene, nodes[2], &[TextureId(99); 3]);
    let offscreen = scene
        .add_shape(
            Shape::rect([(160.0, 8.0), (176.0, 24.0)]),
            None,
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    let offscreen_mask = attach_mask(&mut scene, offscreen, &[TextureId(42); 3]);
    scene.render(&mut surface).unwrap();
    assert_ne!(first, second);

    for id in [TextureId(42), TextureId(11), TextureId(42), TextureId(9)] {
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
    scene.backend.texture_upload_during_render = Some(TextureId(42));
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
    let (mut scene, mut surface, nodes) = scene(manager.clone());
    scene.backend.texture_input_counts = &[(EffectId(7), 1)];
    let empty = scene
        .add_shape(
            Shape::builder().build(),
            None,
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    for (node_id, texture_id, outset) in [
        (nodes[0], TextureId(42), 128.0),
        (empty, TextureId(43), 8.0),
    ] {
        scene
            .set_shape_mask_effect(
                node_id,
                EffectArguments::new(EffectId(7))
                    .params(&[1, 2, 3, 4])
                    .textures(&[texture_id]),
                ShapeMaskEffectConfig::new().outset(outset),
            )
            .unwrap();
        scene.render(&mut surface).unwrap();
        assert_eq!(surface.resource().shape_masks, 0);
        let mask = scene.state.shape_mask_effect(node_id.0).unwrap();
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
    let (mut scene, mut surface, nodes) = scene(manager.clone());
    scene.backend.texture_input_counts = &[(EffectId(7), 1)];
    let shared = attach_mask(&mut scene, nodes[0], &[TextureId(42)]);
    attach_mask(&mut scene, nodes[1], &[TextureId(42)]);
    scene.render(&mut surface).unwrap();

    scene.remove_shape_mask_effect(nodes[0]);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.mask_invalidation_calls, 0);

    let replacement = attach_mask(&mut scene, nodes[1], &[TextureId(9)]);
    manager
        .allocate_texture(TextureId(9), (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    let mut expected = [shared, replacement];
    expected.sort_unstable();
    assert_eq!(scene.backend.invalidated_mask_result_keys, expected);

    scene.backend.invalidated_mask_result_keys.clear();
    manager
        .allocate_texture(TextureId(42), (1, 1), TextureMipmaps::None)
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
    let (mut scene, mut surface, _) = scene(manager.clone());
    scene.backend.texture_input_counts = &[(EffectId(7), 3), (EffectId(8), 3), (EffectId(9), 3)];
    let node = scene
        .add_shape(
            Shape::rect([(64.0, 24.0), (80.0, 40.0)]),
            None,
            None,
            ShapeDrawOptions::new()
                .background_texture_id(TextureId(42))
                .foreground_texture_id(TextureId(43)),
        )
        .unwrap();
    let inputs = &[TextureId(42), TextureId(43), TextureId(42)];
    let mask = attach_mask(&mut scene, node, inputs);
    let parameters = &[1, 2, 3, 4];
    let subtree = SubtreeEffectConfig::new().outset(2.0);
    scene
        .set_subtree_effect(
            node,
            EffectArguments::new(EffectId(8))
                .params(parameters)
                .textures(inputs),
            subtree,
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            node,
            EffectArguments::new(EffectId(9))
                .params(parameters)
                .textures(inputs),
            BackdropEffectConfig::new(),
        )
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
    assert_eq!(
        surface.resource().effects,
        [EffectId(7), EffectId(9), EffectId(8)]
    );
}

#[test]
fn shared_texture_updates_are_consumed_independently_by_scenes() {
    let manager = TestTextureManager::default();
    manager
        .allocate_texture(TextureId(11), (1, 1), TextureMipmaps::None)
        .unwrap();
    let (mut first, mut first_surface, _) = scene(manager.clone());
    let (mut second, mut second_surface, nodes) = scene(manager.clone());
    second.remove_subtrees([nodes[0]], |_| {});
    first.render(&mut first_surface).unwrap();
    second.render(&mut second_surface).unwrap();

    manager
        .load_data_into_texture(TextureId(11), (0, 0), WHITE_PIXEL)
        .unwrap();
    first.render(&mut first_surface).unwrap();
    assert_eq!(first.backend.root_scissor, rect((8, 8), (48, 24)));
    first.render(&mut first_surface).unwrap();
    assert_eq!(first.backend.root_scissor, None);

    manager
        .load_data_into_texture(TextureId(11), (0, 0), TRANSPARENT_PIXEL)
        .unwrap();
    drop(first);
    let (mut replacement, mut replacement_surface, _) = scene(manager.clone());
    replacement.render(&mut replacement_surface).unwrap();
    assert!(replacement.backend.refreshed_uvs.is_empty());
    second.render(&mut second_surface).unwrap();
    assert_eq!(second.backend.root_scissor, rect((40, 16), (48, 24)));
    assert_eq!(second.backend.refreshed_uvs, [nodes[1]]);
    second.render(&mut second_surface).unwrap();
    assert_eq!(second.backend.root_scissor, None);

    manager
        .load_data_into_texture(TextureId(11), (0, 0), WHITE_PIXEL)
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
        .allocate_texture(TextureId(42), (1, 1), TextureMipmaps::None)
        .unwrap();
    let (mut subtree, mut subtree_surface, subtree_nodes) = scene(manager.clone());
    let (mut mask, mut mask_surface, mask_nodes) = scene(manager.clone());
    subtree.backend.texture_input_counts = &[(EffectId(7), 1)];
    mask.backend.texture_input_counts = &[(EffectId(7), 1)];
    subtree
        .set_subtree_effect(
            subtree_nodes[1],
            EffectArguments::new(EffectId(7))
                .params(&[1, 2, 3, 4])
                .textures(&[TextureId(42)]),
            SubtreeEffectConfig::new().outsets(2.0, 3.0, 4.0, 5.0),
        )
        .unwrap();
    mask.set_shape_mask_effect(
        mask_nodes[2],
        EffectArguments::new(EffectId(7))
            .params(&[1, 2, 3, 4])
            .textures(&[TextureId(42)]),
        ShapeMaskEffectConfig::new()
            .outsets(2.0, 3.0, 4.0, 5.0)
            .downsample(0.5),
    )
    .unwrap();
    subtree.render(&mut subtree_surface).unwrap();
    mask.render(&mut mask_surface).unwrap();

    manager
        .load_data_into_texture(TextureId(42), (0, 0), WHITE_PIXEL)
        .unwrap();
    subtree.backend.should_fail = true;
    assert!(subtree.render(&mut subtree_surface).is_err());
    subtree.backend.should_fail = false;
    subtree.render(&mut subtree_surface).unwrap();
    assert_eq!(subtree.backend.root_scissor, rect((38, 13), (52, 29)));
    assert_eq!(subtree_surface.resource().effects, [EffectId(7)]);
    subtree.render(&mut subtree_surface).unwrap();
    assert_eq!(subtree.backend.root_scissor, None);

    mask.render(&mut mask_surface).unwrap();
    let padded_mask = rect((97, 60), (113, 78));
    assert_eq!(mask.backend.root_scissor, padded_mask);
    assert_eq!(mask_surface.resource().shape_masks, 1);
    manager.remove_texture(TextureId(42));
    mask.render(&mut mask_surface).unwrap();
    assert_eq!(mask.backend.root_scissor, padded_mask);
    manager
        .allocate_texture(TextureId(42), (1, 1), TextureMipmaps::None)
        .unwrap();
    mask.render(&mut mask_surface).unwrap();
    assert_eq!(mask.backend.root_scissor, padded_mask);
    mask.render(&mut mask_surface).unwrap();
    assert_eq!(mask.backend.root_scissor, None);
    assert!(mask.backend.refreshed_uvs.is_empty());
    assert!(subtree.backend.refreshed_uvs.is_empty());
}

#[test]
fn texture_damage_is_expanded_through_chained_backdrop_captures() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface, _) = scene(manager.clone());
    scene.backend.texture_input_counts = &[(EffectId(7), 1)];
    for (output, input, texture_id) in [
        (
            [(48.0, 8.0), (56.0, 16.0)],
            [(0.0, 0.0), (24.0, 24.0)],
            TextureId(42),
        ),
        (
            [(80.0, 8.0), (88.0, 16.0)],
            [(48.0, 0.0), (64.0, 32.0)],
            TextureId(43),
        ),
    ] {
        let node = scene
            .add_shape(Shape::rect(output), None, None, ShapeDrawOptions::new())
            .unwrap();
        scene
            .set_backdrop_effect(
                node,
                EffectArguments::new(EffectId(7))
                    .params(&[1, 2, 3, 4])
                    .textures(&[texture_id]),
                BackdropEffectConfig::new().capture_area(BackdropCaptureArea::ScreenRect(input)),
            )
            .unwrap();
    }
    scene.render(&mut surface).unwrap();
    manager
        .allocate_texture_with_pixels(
            TextureId(11),
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::None,
            WHITE_PIXEL,
        )
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((0, 0), (88, 32)));
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);

    manager
        .allocate_texture(TextureId(42), (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((0, 0), (88, 32)));
    assert_eq!(surface.resource().effects, [EffectId(7), EffectId(7)]);
}

#[test]
fn texture_damage_uses_current_associations_after_node_slot_reuse() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface, nodes) = scene(manager.clone());
    scene.render(&mut surface).unwrap();
    scene.remove_subtrees([nodes[0], nodes[1]], |_| {});
    let reused = scene
        .add_shape(
            Shape::rect([(80.0, 80.0), (88.0, 88.0)]),
            None,
            None,
            ShapeDrawOptions::new().background_texture_id(TextureId(12)),
        )
        .unwrap();
    assert!(nodes[..2].contains(&reused));
    scene.render(&mut surface).unwrap();

    manager
        .allocate_texture(TextureId(11), (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
    manager
        .allocate_texture(TextureId(12), (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((80, 64), (108, 88)));
}

#[test]
fn updates_during_rendering_remain_pending_for_the_next_render() {
    let manager = TestTextureManager::default();
    let (mut scene, mut surface, _) = scene(manager.clone());
    manager
        .allocate_texture(TextureId(11), (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    scene.backend.texture_upload_during_render = Some(TextureId(11));
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (48, 24)));
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
}

#[test]
fn scale_changes_refresh_only_original_size_shapes_once_per_shape() {
    let (mut scene, _, _) = scene(TestTextureManager::default());
    let shape = scene
        .add_shape(
            Shape::rect([(0.0, 0.0), (32.0, 32.0)]),
            None,
            None,
            ShapeDrawOptions::new()
                .background_texture_id(TextureId(11))
                .foreground_texture_id(TextureId(12))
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
                .background_texture_id(TextureId(11))
                .transform(InstanceTransform::translation(24.0, 8.0)),
        )
        .unwrap();
    let mut surface = Surface::from_resource(TestSurface::default(), size, true);
    scene.render(&mut surface).unwrap();
    manager
        .allocate_texture(TextureId(11), (1, 1), TextureMipmaps::None)
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((48, 16), (64, 32)));
}
