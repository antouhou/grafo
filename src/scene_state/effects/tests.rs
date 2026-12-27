use crate::core::effect::{
    BackdropCaptureArea, BackdropEffectConfig, ShapeMaskEffectConfig, SubtreeEffectConfig,
};
use crate::core::{EffectId, Shape, ShapeDrawOptions, TextureId, Viewport};
use crate::scene_state::effects::{self, backdrops};
use crate::scene_state::types::{CachedShapeDrawData, DrawTreeNode};
use crate::scene_state::{SceneState, SceneStateContext};

fn scene() -> SceneState {
    SceneState::new(
        SceneStateContext::default(),
        Viewport {
            physical_size: (64, 64),
            scale_factor: 1.0,
        },
    )
}

fn add_shape(scene: &mut SceneState, parent: Option<usize>) -> usize {
    let shape = scene
        .tessellate(&Shape::rect([(0.0, 0.0), (32.0, 32.0)]), None)
        .unwrap();
    let node = DrawTreeNode::CachedShape(CachedShapeDrawData::new(shape, ShapeDrawOptions::new()));
    scene.insert_node(node, parent, 4096)
}

fn attach_textured_effects(
    scene: &mut SceneState,
    node_id: usize,
    effect_id: EffectId,
    texture_ids: &[TextureId],
) {
    let params = &[1, 2, 3, 4];
    scene
        .set_subtree_effect(
            node_id,
            effect_id,
            params,
            texture_ids,
            Default::default(),
            false,
            4096,
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            node_id,
            effect_id,
            params,
            texture_ids,
            Default::default(),
            4096,
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            node_id,
            effect_id,
            params,
            texture_ids,
            Default::default(),
            4096,
        )
        .unwrap();
}

fn assert_texture_ids(scene: &SceneState, node_id: usize, texture_ids: &[TextureId]) {
    let subtree = scene.content_captures[&node_id].effect.unwrap();
    let backdrop = scene.backdrop_effects[&node_id].effect;
    let mask = scene.shape_mask_effects[&node_id];
    for (textures, parameters) in [
        (subtree.textures, subtree.parameters),
        (backdrop.textures, backdrop.parameters),
        (mask.textures, mask.parameters),
    ] {
        assert_eq!(scene.effect_texture_ids_storage.get(textures), texture_ids);
        assert_eq!(
            scene.effect_parameters_storage.get(parameters).bytes,
            [1, 2, 3, 4]
        );
    }
}

fn assert_no_effects(scene: &SceneState, node_id: usize) {
    assert!(!scene.content_captures.contains_key(&node_id));
    assert!(!scene.backdrop_effects.contains_key(&node_id));
    assert!(!scene.shape_mask_effects.contains_key(&node_id));
}

#[test]
fn surviving_attachments_keep_their_inputs_after_removal_and_compaction() {
    let mut scene = scene();
    let without_subtree = add_shape(&mut scene, None);
    let without_backdrop = add_shape(&mut scene, None);
    let without_mask = add_shape(&mut scene, None);
    let survivor = add_shape(&mut scene, None);
    let textures = [TextureId(11), TextureId(22), TextureId(11)];
    let surviving_textures = [TextureId(u64::MAX), TextureId(3)];
    let nodes = [without_subtree, without_backdrop, without_mask];
    for node in nodes {
        attach_textured_effects(&mut scene, node, EffectId(7), &textures);
    }
    attach_textured_effects(&mut scene, survivor, EffectId(8), &surviving_textures);

    assert!(scene.remove_subtree_effect(without_subtree, 4096));
    assert!(scene.remove_backdrop_effect(without_backdrop));
    scene.remove_shape_mask_effect(without_mask, 4096);
    scene.compact_effect_storage();

    assert!(!scene.content_captures.contains_key(&without_subtree));
    assert!(!scene.backdrop_effects.contains_key(&without_backdrop));
    assert!(!scene.shape_mask_effects.contains_key(&without_mask));
    for handle in [
        scene.backdrop_effects[&without_subtree].effect.textures,
        scene.shape_mask_effects[&without_subtree].textures,
        scene.content_captures[&without_backdrop]
            .effect
            .unwrap()
            .textures,
        scene.shape_mask_effects[&without_backdrop].textures,
        scene.content_captures[&without_mask]
            .effect
            .unwrap()
            .textures,
        scene.backdrop_effects[&without_mask].effect.textures,
    ] {
        assert_eq!(scene.effect_texture_ids_storage.get(handle), textures);
    }
    assert_texture_ids(&scene, survivor, &surviving_textures);

    scene.remove_effect_attachments(EffectId(7), 4096, |_| {});
    scene.compact_effect_storage();
    for node in nodes {
        assert_no_effects(&scene, node);
    }
    assert_texture_ids(&scene, survivor, &surviving_textures);

    scene.effect_parameters_storage.request_compaction();
    scene.compact_effect_storage();
    assert!(!scene.effect_parameters_storage.needs_compaction());
    assert_texture_ids(&scene, survivor, &surviving_textures);
    scene.effect_texture_ids_storage.request_compaction();
    scene.compact_effect_storage();
    assert!(!scene.effect_texture_ids_storage.needs_compaction());
    assert_texture_ids(&scene, survivor, &surviving_textures);
}

#[test]
fn changing_parameter_length_only_compacts_abandoned_bytes() {
    let mut scene = scene();
    let shape = add_shape(&mut scene, None);
    let config = SubtreeEffectConfig::default();
    for (effect_id, parameters, needs_compaction) in [
        (EffectId(1), &[][..], false),
        (EffectId(2), &[1; 4], false),
        (EffectId(3), &[2; 8], true),
        (EffectId(1), &[], true),
    ] {
        scene
            .set_subtree_effect(
                shape,
                effect_id,
                parameters,
                &[TextureId(11), TextureId(12)],
                config,
                false,
                4096,
            )
            .unwrap();
        assert_eq!(
            scene.effect_parameters_storage.needs_compaction(),
            needs_compaction
        );
        assert!(!scene.effect_texture_ids_storage.needs_compaction());
        scene.compact_effect_storage();
        let effect = scene.content_captures[&shape].effect.unwrap();
        assert_eq!(
            scene.effect_parameters_storage.get(effect.parameters).bytes,
            parameters
        );
        assert_eq!(
            scene.effect_texture_ids_storage.get(effect.textures),
            [TextureId(11), TextureId(12)]
        );
    }
}

#[test]
fn removing_effects_only_compacts_discarded_arguments() {
    let mut scene = scene();
    let root = add_shape(&mut scene, None);
    let survivor = add_shape(&mut scene, Some(root));
    attach_textured_effects(
        &mut scene,
        survivor,
        EffectId(1),
        &[TextureId(11), TextureId(12)],
    );
    let shape = add_shape(&mut scene, Some(root));
    let textured = add_shape(&mut scene, Some(root));
    let config = SubtreeEffectConfig::default();
    scene
        .set_subtree_effect(shape, EffectId(2), &[1; 4], &[], config, false, 4096)
        .unwrap();
    scene
        .set_subtree_effect(
            textured,
            EffectId(3),
            &[],
            &[TextureId(13)],
            config,
            false,
            4096,
        )
        .unwrap();

    assert!(scene.remove_subtree_effect(shape, 4096));
    assert!(scene.effect_parameters_storage.needs_compaction());
    assert!(!scene.effect_texture_ids_storage.needs_compaction());
    scene.compact_effect_storage();

    scene
        .set_backdrop_effect(
            textured,
            EffectId(2),
            &[2; 4],
            &[],
            BackdropEffectConfig::default(),
            4096,
        )
        .unwrap();
    scene.remove_effect_attachments(EffectId(2), 4096, |_| {});
    assert!(scene.effect_parameters_storage.needs_compaction());
    assert!(!scene.effect_texture_ids_storage.needs_compaction());
    scene.compact_effect_storage();

    assert!(scene.remove_subtree_effect(textured, 4096));
    assert!(!scene.effect_parameters_storage.needs_compaction());
    assert!(scene.effect_texture_ids_storage.needs_compaction());
    scene.compact_effect_storage();
    assert_texture_ids(&scene, survivor, &[TextureId(11), TextureId(12)]);

    scene.remove_subtrees_with([textured], |_, _, _, _| {});
    assert!(!scene.effect_parameters_storage.needs_compaction());
    assert!(!scene.effect_texture_ids_storage.needs_compaction());
}

#[test]
fn replacement_removal_and_cache_clearing_preserve_live_texture_ids() {
    let mut scene = scene();
    let root = add_shape(&mut scene, None);
    let replaced = add_shape(&mut scene, Some(root));
    let survivor = add_shape(&mut scene, Some(root));
    attach_textured_effects(
        &mut scene,
        replaced,
        EffectId(7),
        &[TextureId(90), TextureId(91), TextureId(92)],
    );
    attach_textured_effects(
        &mut scene,
        survivor,
        EffectId(8),
        &[TextureId(3), TextureId(3), TextureId(7)],
    );
    scene.compact_effect_storage();

    attach_textured_effects(
        &mut scene,
        replaced,
        EffectId(9),
        &[TextureId(42), TextureId(11)],
    );
    assert!(!scene.effect_parameters_storage.needs_compaction());
    assert!(scene.effect_texture_ids_storage.needs_compaction());
    scene.compact_effect_storage();
    assert_texture_ids(&scene, replaced, &[TextureId(42), TextureId(11)]);
    assert_texture_ids(
        &scene,
        survivor,
        &[TextureId(3), TextureId(3), TextureId(7)],
    );

    let clip = SceneState::prepare_clipping_rect([(0.0, 0.0), (16.0, 16.0)], None, true).unwrap();
    scene.replace_node(replaced, clip, None, 4096);
    scene.compact_effect_storage();
    assert_no_effects(&scene, replaced);
    assert_texture_ids(
        &scene,
        survivor,
        &[TextureId(3), TextureId(3), TextureId(7)],
    );

    scene.remove_subtrees_with([survivor], |_, _, _, _| {});
    scene.compact_effect_storage();
    assert_no_effects(&scene, survivor);
    let reused = add_shape(&mut scene, Some(root));
    assert_eq!(reused, survivor);
    assert_no_effects(&scene, reused);
    attach_textured_effects(
        &mut scene,
        reused,
        EffectId(10),
        &[TextureId(6), TextureId(5)],
    );
    attach_textured_effects(&mut scene, reused, EffectId(11), &[TextureId(4)]);
    scene.clear_caches();
    assert_texture_ids(&scene, reused, &[TextureId(4)]);

    scene.remove_subtrees_with([root], |_, _, _, _| {});
    let root = add_shape(&mut scene, None);
    attach_textured_effects(&mut scene, root, EffectId(12), &[TextureId(u64::MAX)]);
    scene.compact_effect_storage();
    assert_texture_ids(&scene, root, &[TextureId(u64::MAX)]);
}

#[test]
fn validate_backdrop_config_rejects_non_positive_downsample() {
    let result = backdrops::validate_backdrop_config(&BackdropEffectConfig::new().downsample(0.0));
    assert!(result.is_err());
}

#[test]
fn validate_backdrop_config_rejects_negative_padding() {
    let result = backdrops::validate_backdrop_config(&BackdropEffectConfig::new().padding(-1.0));
    assert!(result.is_err());
}

#[test]
fn validate_backdrop_config_rejects_inverted_screen_rect() {
    let result = backdrops::validate_backdrop_config(
        &BackdropEffectConfig::new()
            .capture_area(BackdropCaptureArea::ScreenRect([(10.0, 10.0), (5.0, 15.0)])),
    );
    assert!(result.is_err());
}

#[test]
fn validate_backdrop_config_rejects_non_finite_screen_rect() {
    let result = backdrops::validate_backdrop_config(&BackdropEffectConfig::new().capture_area(
        BackdropCaptureArea::ScreenRect([(0.0, 0.0), (f32::INFINITY, 15.0)]),
    ));
    assert!(result.is_err());
}

#[test]
fn validate_shape_mask_effect_config_rejects_negative_or_non_finite_outsets() {
    assert!(
        effects::validate_shape_mask_effect_config(&ShapeMaskEffectConfig::new().outset(-1.0))
            .is_err()
    );
    assert!(
        effects::validate_shape_mask_effect_config(&ShapeMaskEffectConfig::new().outsets(
            0.0,
            f32::INFINITY,
            0.0,
            0.0
        ))
        .is_err()
    );
}

#[test]
fn validate_shape_mask_effect_config_rejects_out_of_range_downsample() {
    for downsample in [0.0, -0.5, f32::NAN, 1.5] {
        assert!(effects::validate_shape_mask_effect_config(
            &ShapeMaskEffectConfig::new().downsample(downsample)
        )
        .is_err());
    }
    for downsample in [1.0, 0.5, f32::EPSILON] {
        assert!(effects::validate_shape_mask_effect_config(
            &ShapeMaskEffectConfig::new().downsample(downsample)
        )
        .is_ok());
    }
}
