use crate::core::effect::{
    BackdropCaptureArea, BackdropEffectConfig, ContentEffectConfig, ShapeMaskEffectConfig,
};
use crate::core::{Shape, ShapeDrawOptions, Viewport};
use crate::scene_state::effects::{self, backdrops, EffectAttachmentKind, EffectConfig};
use crate::scene_state::types::{CachedShapeDrawData, DrawTreeNode, GroupDrawData};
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

fn effect_configs() -> [EffectConfig; 3] {
    [
        EffectConfig::Content(ContentEffectConfig::default()),
        EffectConfig::Backdrop(BackdropEffectConfig::default()),
        EffectConfig::ShapeMask(ShapeMaskEffectConfig::default()),
    ]
}

fn add_node(scene: &mut SceneState, parent: Option<usize>, is_group: bool) -> usize {
    let node = if is_group {
        DrawTreeNode::Group(GroupDrawData::default())
    } else {
        let shape = scene
            .tessellate(&Shape::rect([(0.0, 0.0), (32.0, 32.0)]), None)
            .unwrap();
        DrawTreeNode::CachedShape(CachedShapeDrawData::new(shape, ShapeDrawOptions::new()))
    };
    scene.insert_node(node, parent, 4096)
}

fn attach_textured_effects(
    scene: &mut SceneState,
    node_id: usize,
    effect_id: u64,
    texture_ids: &[u64],
) {
    for config in effect_configs() {
        if matches!(scene.draw_tree.get(node_id), Some(DrawTreeNode::Group(_))) {
            scene.set_group_effect(node_id, effect_id, &[1, 2, 3, 4], texture_ids, config);
        } else {
            match config {
                EffectConfig::Content(config) => scene
                    .set_subtree_effect(
                        node_id,
                        effect_id,
                        &[1, 2, 3, 4],
                        texture_ids,
                        config,
                        4096,
                    )
                    .unwrap(),
                EffectConfig::Backdrop(config) => scene
                    .set_backdrop_effect(
                        node_id,
                        effect_id,
                        &[1, 2, 3, 4],
                        texture_ids,
                        config,
                        4096,
                    )
                    .unwrap(),
                EffectConfig::ShapeMask(config) => scene
                    .set_shape_mask_effect(
                        node_id,
                        effect_id,
                        &[1, 2, 3, 4],
                        texture_ids,
                        config,
                        4096,
                    )
                    .unwrap(),
            }
        }
    }
}

fn assert_texture_ids(scene: &SceneState, node_id: usize, texture_ids: &[u64]) {
    let attachments = scene.node_effects(node_id);
    assert_eq!(attachments.iter().count(), 3);
    for attachment in attachments.iter() {
        assert_eq!(
            scene
                .effect_texture_ids_storage
                .get(attachment.instance.textures),
            texture_ids
        );
        assert_eq!(
            scene
                .effect_parameters_storage
                .get(attachment.instance.parameters)
                .bytes,
            [1, 2, 3, 4]
        );
    }
}

#[test]
fn attachment_removal_compacts_texture_ids_and_preserves_other_attachments() {
    for is_group in [false, true] {
        for config in effect_configs() {
            let mut scene = scene();
            let root = add_node(&mut scene, None, true);
            let removed = add_node(&mut scene, Some(root), is_group);
            let survivor = add_node(&mut scene, Some(root), is_group);
            attach_textured_effects(&mut scene, removed, 7, &[11, 22, 11]);
            attach_textured_effects(&mut scene, survivor, 8, &[u64::MAX, 3]);
            scene.compact_effect_storage();

            if is_group {
                assert!(scene.remove_group_effect(removed, config.kind()));
            } else {
                match config.kind() {
                    EffectAttachmentKind::Content => {
                        assert!(scene.remove_subtree_effect(removed, 4096))
                    }
                    EffectAttachmentKind::Backdrop => {
                        assert!(scene.remove_backdrop_effect(removed))
                    }
                    EffectAttachmentKind::ShapeMask => {
                        scene.remove_shape_mask_effect(removed, 4096)
                    }
                }
            }
            scene.compact_effect_storage();
            let remaining = scene.node_effects(removed);
            assert!(remaining.get(config.kind()).is_none());
            assert_eq!(remaining.iter().count(), 2);
            for attachment in remaining.iter() {
                assert_eq!(
                    scene
                        .effect_texture_ids_storage
                        .get(attachment.instance.textures),
                    [11, 22, 11]
                );
            }
            assert_texture_ids(&scene, survivor, &[u64::MAX, 3]);
            assert_eq!(scene.effect_texture_ids_storage.slices.values.len(), 12);

            scene.remove_effect_attachments(7, 4096, |_| {});
            scene.compact_effect_storage();
            assert!(scene.node_effects(removed).iter().next().is_none());
            assert_texture_ids(&scene, survivor, &[u64::MAX, 3]);
            assert_eq!(scene.effect_texture_ids_storage.slices.values.len(), 6);
            scene.compact_effect_storage();
            assert_texture_ids(&scene, survivor, &[u64::MAX, 3]);

            scene.effect_parameters_storage.request_compaction();
            scene.compact_effect_storage();
            assert!(!scene.effect_parameters_storage.needs_compaction());
            assert_texture_ids(&scene, survivor, &[u64::MAX, 3]);
            scene.effect_texture_ids_storage.request_compaction();
            scene.compact_effect_storage();
            assert!(!scene.effect_texture_ids_storage.needs_compaction());
            assert_texture_ids(&scene, survivor, &[u64::MAX, 3]);
        }
    }
}

#[test]
fn changing_parameter_length_only_compacts_abandoned_bytes() {
    let mut scene = scene();
    let shape = add_node(&mut scene, None, false);
    let config = ContentEffectConfig::default();
    for (effect_id, parameters, needs_compaction) in [
        (1, &[][..], false),
        (2, &[1; 4], false),
        (3, &[2; 8], true),
        (1, &[], true),
    ] {
        scene
            .set_subtree_effect(shape, effect_id, parameters, &[11, 12], config, 4096)
            .unwrap();
        assert_eq!(
            scene.effect_parameters_storage.needs_compaction(),
            needs_compaction
        );
        assert!(!scene.effect_texture_ids_storage.needs_compaction());
        scene.compact_effect_storage();
        assert_eq!(scene.effect_parameters_storage.slices.values, parameters);
        assert_eq!(scene.effect_texture_ids_storage.slices.values, [11, 12]);
    }
}

#[test]
fn removing_effects_only_compacts_discarded_arguments() {
    let mut scene = scene();
    let root = add_node(&mut scene, None, true);
    let survivor = add_node(&mut scene, Some(root), false);
    attach_textured_effects(&mut scene, survivor, 1, &[11, 12]);
    let shape = add_node(&mut scene, Some(root), false);
    let group = add_node(&mut scene, Some(root), true);
    let config = ContentEffectConfig::default();
    scene
        .set_subtree_effect(shape, 2, &[1; 4], &[], config, 4096)
        .unwrap();
    scene.set_group_effect(group, 3, &[], &[13], EffectConfig::Content(config));

    assert!(scene.remove_subtree_effect(shape, 4096));
    assert!(scene.effect_parameters_storage.needs_compaction());
    assert!(!scene.effect_texture_ids_storage.needs_compaction());
    scene.compact_effect_storage();

    scene.set_group_effect(
        group,
        2,
        &[2; 4],
        &[],
        EffectConfig::Backdrop(BackdropEffectConfig::default()),
    );
    scene.remove_effect_attachments(2, 4096, |_| {});
    assert!(scene.effect_parameters_storage.needs_compaction());
    assert!(!scene.effect_texture_ids_storage.needs_compaction());
    scene.compact_effect_storage();

    assert!(scene.remove_group_effect(group, EffectAttachmentKind::Content));
    assert!(!scene.effect_parameters_storage.needs_compaction());
    assert!(scene.effect_texture_ids_storage.needs_compaction());
    scene.compact_effect_storage();
    assert_texture_ids(&scene, survivor, &[11, 12]);

    scene.remove_subtrees_with([group], |_, _, _, _| {});
    assert!(!scene.effect_parameters_storage.needs_compaction());
    assert!(!scene.effect_texture_ids_storage.needs_compaction());
}

#[test]
fn replacing_a_group_keeps_retained_arguments_in_place() {
    let mut scene = scene();
    let node = add_node(&mut scene, None, false);
    attach_textured_effects(&mut scene, node, 1, &[11, 12]);
    for _ in 0..2 {
        let replacement = GroupDrawData {
            effects: scene.node_effects(node),
            ..Default::default()
        };
        scene.replace_node(node, DrawTreeNode::Group(replacement), None, 4096);
        assert!(!scene.effect_parameters_storage.needs_compaction());
        assert!(!scene.effect_texture_ids_storage.needs_compaction());
        assert_texture_ids(&scene, node, &[11, 12]);
    }
}

#[test]
fn replacement_removal_and_cache_clearing_preserve_live_texture_ranges() {
    for is_group in [false, true] {
        let mut scene = scene();
        let root = add_node(&mut scene, None, true);
        let replaced = add_node(&mut scene, Some(root), is_group);
        let survivor = add_node(&mut scene, Some(root), is_group);
        attach_textured_effects(&mut scene, replaced, 7, &[90, 91, 92]);
        attach_textured_effects(&mut scene, survivor, 8, &[3, 3, 7]);
        scene.compact_effect_storage();

        attach_textured_effects(&mut scene, replaced, 9, &[42, 11]);
        assert!(!scene.effect_parameters_storage.needs_compaction());
        assert!(scene.effect_texture_ids_storage.needs_compaction());
        scene.compact_effect_storage();
        assert_texture_ids(&scene, replaced, &[42, 11]);
        assert_texture_ids(&scene, survivor, &[3, 3, 7]);
        assert_eq!(scene.effect_texture_ids_storage.slices.values.len(), 15);

        let clip =
            SceneState::prepare_clipping_rect([(0.0, 0.0), (16.0, 16.0)], None, true).unwrap();
        scene.replace_node(replaced, clip, None, 4096);
        scene.compact_effect_storage();
        assert!(scene.node_effects(replaced).iter().next().is_none());
        assert_texture_ids(&scene, survivor, &[3, 3, 7]);
        assert_eq!(scene.effect_texture_ids_storage.slices.values.len(), 9);

        scene.remove_subtrees_with([survivor], |_, _, _, _| {});
        scene.compact_effect_storage();
        assert!(scene.effect_texture_ids_storage.slices.values.is_empty());
        let reused = add_node(&mut scene, Some(root), is_group);
        assert_eq!(reused, survivor);
        attach_textured_effects(&mut scene, reused, 10, &[6, 5]);
        attach_textured_effects(&mut scene, reused, 11, &[4]);
        scene.clear_caches();
        assert_texture_ids(&scene, reused, &[4]);
        assert_eq!(scene.effect_texture_ids_storage.slices.values, [4, 4, 4]);

        let capacity = scene.effect_texture_ids_storage.slices.values.capacity();
        scene.remove_subtrees_with([root], |_, _, _, _| {});
        assert!(scene.effect_texture_ids_storage.slices.values.is_empty());
        assert_eq!(
            scene.effect_texture_ids_storage.slices.values.capacity(),
            capacity
        );
        let root = add_node(&mut scene, None, is_group);
        attach_textured_effects(&mut scene, root, 12, &[u64::MAX]);
        scene.compact_effect_storage();
        assert_texture_ids(&scene, root, &[u64::MAX]);
        assert_eq!(scene.effect_texture_ids_storage.slices.values.len(), 3);
    }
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
