use super::{scene, surface};
use crate::commands::{RenderOperation, Target};
use crate::core::{
    BackdropEffectConfig, Color, EffectId, GeometryId, NodeId, Shape, ShapeDrawOptions, ShapeKey,
    ShapeMaskEffectConfig, SubtreeEffectConfig, TextureId, UnsignedPhysicalRect,
};
use crate::scene::EffectError;
use crate::scene_state::effects::EffectConfig;
use crate::scene_state::types::DrawTreeNode;
use crate::scene_state::SceneError;

#[test]
fn group_effect_updates_reuse_argument_ranges_for_the_group_and_its_members() {
    for config in [
        EffectConfig::Subtree(SubtreeEffectConfig::default()),
        EffectConfig::Backdrop(BackdropEffectConfig::default()),
        EffectConfig::ShapeMask(ShapeMaskEffectConfig::default()),
    ] {
        let mut scene = scene();
        scene.backend.texture_input_counts = &[(EffectId(7), 2)];
        let group = scene.add_group(None, Default::default()).unwrap();
        let member = scene
            .add_shape(
                Shape::rect([(2.0, 2.0), (8.0, 8.0)]),
                Some(group),
                None,
                ShapeDrawOptions::new().color(Color::WHITE),
            )
            .unwrap();
        let kind = config.kind();
        scene
            .set_effect(
                group,
                EffectId(7),
                &[1, 2, 3, 4],
                &[TextureId(11), TextureId(12)],
                config,
            )
            .unwrap();
        scene.render(&mut surface()).unwrap();
        let original =
            [group, member].map(|id| scene.state.node_effects(id.0).get(kind).unwrap().instance);

        scene
            .set_effect(
                group,
                EffectId(7),
                &[2; 4],
                &[TextureId(11), TextureId(12)],
                config,
            )
            .unwrap();
        assert!(!scene.state.effect_texture_ids_storage.needs_compaction());
        assert!(!scene.state.effect_parameters_storage.needs_compaction());
        for (id, previous) in [group, member].into_iter().zip(original) {
            let effect = scene.state.node_effects(id.0).get(kind).unwrap();
            assert_eq!(scene.effect_parameters(&effect), [2; 4]);
            assert_eq!(effect.instance.parameters.range, previous.parameters.range);
            assert_ne!(effect.instance.parameters.hash, previous.parameters.hash);
            assert_eq!(effect.instance.textures, previous.textures);
        }

        scene
            .set_effect(
                group,
                EffectId(7),
                &[2; 4],
                &[TextureId(12), TextureId(13)],
                config,
            )
            .unwrap();
        assert!(!scene.state.effect_parameters_storage.needs_compaction());
        assert!(!scene.state.effect_texture_ids_storage.needs_compaction());
        for (id, previous) in [group, member].into_iter().zip(original) {
            let effect = scene.state.node_effects(id.0).get(kind).unwrap();
            assert_eq!(
                scene.effect_texture_ids(&effect),
                [TextureId(12), TextureId(13)]
            );
            assert_eq!(effect.instance.textures.range, previous.textures.range);
            assert_ne!(effect.instance.textures.hash, previous.textures.hash);
            assert_eq!(effect.instance.parameters.range, previous.parameters.range);
        }
        scene
            .state
            .assert_effect_texture_users(TextureId(11), kind, &[]);
        scene
            .state
            .assert_effect_texture_users(TextureId(13), kind, &[member.0]);
    }
}

#[test]
fn group_effect_changes_preserve_member_overrides() {
    for config in [
        EffectConfig::Subtree(SubtreeEffectConfig::default()),
        EffectConfig::Backdrop(BackdropEffectConfig::default()),
        EffectConfig::ShapeMask(ShapeMaskEffectConfig::default()),
    ] {
        for should_update_group in [false, true] {
            let mut scene = scene();
            scene.backend.texture_input_counts =
                &[(EffectId(8), 3), (EffectId(9), 2), (EffectId(10), 3)];
            let ancestor = scene.add_group(None, Default::default()).unwrap();
            let group = scene.add_group(Some(ancestor), Default::default()).unwrap();
            let geometry = Shape::rect([(2.0, 2.0), (8.0, 8.0)]);
            let options = ShapeDrawOptions::new().color(Color::WHITE);
            let explicit = scene
                .add_shape(&geometry, Some(group), None, options.clone())
                .unwrap();
            scene
                .set_effect(
                    ancestor,
                    EffectId(8),
                    &[1, 2, 3, 4],
                    &[TextureId(8), TextureId(80), TextureId(8)],
                    config,
                )
                .unwrap();
            scene
                .set_effect(
                    group,
                    EffectId(9),
                    &[1, 2, 3, 4],
                    &[TextureId(9), TextureId(90)],
                    config,
                )
                .unwrap();
            scene
                .set_effect(
                    explicit,
                    EffectId(9),
                    &[1, 2, 3, 4],
                    &[TextureId(17), TextureId(17)],
                    config,
                )
                .unwrap();
            let nested = scene.add_group(Some(group), Default::default()).unwrap();
            let inherited = scene
                .add_shape(&geometry, Some(nested), None, options)
                .unwrap();
            let mut surface = surface();
            scene.render(&mut surface).unwrap();
            let effect = scene
                .state
                .node_effects(inherited.0)
                .get(config.kind())
                .unwrap();
            assert_eq!(
                scene.effect_texture_ids(&effect),
                [TextureId(9), TextureId(90)]
            );
            let kind = config.kind();
            scene
                .state
                .assert_effect_texture_users(TextureId(9), kind, &[inherited.0]);
            scene
                .state
                .assert_effect_texture_users(TextureId(17), kind, &[explicit.0]);
            scene
                .state
                .assert_effect_texture_users(TextureId(8), kind, &[]);

            if should_update_group {
                scene
                    .set_effect(
                        group,
                        EffectId(10),
                        &[1, 2, 3, 4],
                        &[TextureId(41), TextureId(7), TextureId(41)],
                        config,
                    )
                    .unwrap();
                let effect = scene
                    .state
                    .node_effects(inherited.0)
                    .get(config.kind())
                    .unwrap();
                assert_eq!(effect.instance.effect_id, EffectId(10));
                assert_eq!(effect.source_group_id, Some(group.0));
                for node_id in [group, inherited] {
                    let effect = scene
                        .state
                        .node_effects(node_id.0)
                        .get(config.kind())
                        .unwrap();
                    assert_eq!(
                        scene.effect_texture_ids(&effect),
                        [TextureId(41), TextureId(7), TextureId(41)]
                    );
                }
                let effect = scene
                    .state
                    .node_effects(explicit.0)
                    .get(config.kind())
                    .unwrap();
                assert_eq!(effect.instance.effect_id, EffectId(9));
                assert_eq!(effect.source_group_id, None);
                assert_eq!(
                    scene.effect_texture_ids(&effect),
                    [TextureId(17), TextureId(17)]
                );
                scene
                    .state
                    .assert_effect_texture_users(TextureId(9), kind, &[]);
                scene
                    .state
                    .assert_effect_texture_users(TextureId(41), kind, &[inherited.0]);
                scene.render(&mut surface).unwrap();
            }

            for (removed_group, expected_inherited) in [
                (group, Some((EffectId(8), Some(ancestor)))),
                (ancestor, None),
            ] {
                match config {
                    EffectConfig::Subtree(_) => scene.remove_subtree_effect(removed_group),
                    EffectConfig::Backdrop(_) => scene.remove_backdrop_effect(removed_group),
                    EffectConfig::ShapeMask(_) => scene.remove_shape_mask_effect(removed_group),
                }
                let effect = scene
                    .state
                    .node_effects(explicit.0)
                    .get(config.kind())
                    .unwrap();
                assert_eq!(effect.instance.effect_id, EffectId(9));
                assert_eq!(effect.source_group_id, None);
                assert_eq!(
                    scene.effect_texture_ids(&effect),
                    [TextureId(17), TextureId(17)]
                );
                let inherited_effect = scene.state.node_effects(inherited.0).get(config.kind());
                assert_eq!(
                    inherited_effect.map(|effect| (
                        effect.instance.effect_id,
                        effect.source_group_id.map(NodeId)
                    )),
                    expected_inherited
                );
                if let Some(effect) = inherited_effect {
                    assert_eq!(
                        scene.effect_texture_ids(&effect),
                        [TextureId(8), TextureId(80), TextureId(8)]
                    );
                    scene
                        .state
                        .assert_effect_texture_users(TextureId(8), kind, &[inherited.0]);
                } else {
                    scene
                        .state
                        .assert_effect_texture_users(TextureId(8), kind, &[]);
                }
                scene
                    .state
                    .assert_effect_texture_users(TextureId(9), kind, &[]);
                scene
                    .state
                    .assert_effect_texture_users(TextureId(41), kind, &[]);
                scene
                    .state
                    .assert_effect_texture_users(TextureId(17), kind, &[explicit.0]);
                scene.render(&mut surface).unwrap();
            }

            scene
                .set_effect(group, EffectId(11), &[1, 2, 3, 4], &[], config)
                .unwrap();
            let effect = scene
                .state
                .node_effects(inherited.0)
                .get(config.kind())
                .unwrap();
            assert_eq!(effect.instance.effect_id, EffectId(11));
            assert_eq!(effect.source_group_id, Some(group.0));
            assert!(scene.effect_texture_ids(&effect).is_empty());
            let effect = scene
                .state
                .node_effects(explicit.0)
                .get(config.kind())
                .unwrap();
            assert_eq!(effect.instance.effect_id, EffectId(9));
            assert_eq!(effect.source_group_id, None);
            scene.render(&mut surface).unwrap();
        }
    }
}

#[test]
fn group_replacement_removes_inherited_effects_and_preserves_overrides() {
    for config in [
        EffectConfig::Subtree(SubtreeEffectConfig::default()),
        EffectConfig::Backdrop(BackdropEffectConfig::default()),
        EffectConfig::ShapeMask(ShapeMaskEffectConfig::default()),
    ] {
        for use_cached_shape in [false, true] {
            let mut scene = scene();
            scene.backend.texture_input_counts = &[(EffectId(8), 3), (EffectId(9), 1)];
            let ancestor = scene.add_group(None, Default::default()).unwrap();
            let group = scene.add_group(Some(ancestor), Default::default()).unwrap();
            let geometry = Shape::rect([(2.0, 2.0), (8.0, 8.0)]);
            let options = ShapeDrawOptions::new().color(Color::WHITE);
            let first = scene
                .add_shape(&geometry, Some(group), None, options.clone())
                .unwrap();
            let effect_owner = if use_cached_shape { ancestor } else { group };
            scene
                .set_effect(
                    effect_owner,
                    EffectId(8),
                    &[1, 2, 3, 4],
                    &[TextureId(8), TextureId(18), TextureId(8)],
                    config,
                )
                .unwrap();
            let nested = scene.add_group(Some(group), Default::default()).unwrap();
            let inherited = scene
                .add_shape(&geometry, Some(nested), None, options.clone())
                .unwrap();
            let explicit = scene
                .add_shape(&geometry, Some(group), None, options.clone())
                .unwrap();
            scene
                .set_effect(
                    explicit,
                    EffectId(8),
                    &[1, 2, 3, 4],
                    &[TextureId(18), TextureId(81), TextureId(18)],
                    config,
                )
                .unwrap();
            let overridden_group = scene.add_group(Some(group), Default::default()).unwrap();
            scene
                .set_effect(
                    overridden_group,
                    EffectId(9),
                    &[1, 2, 3, 4],
                    &[TextureId(9)],
                    config,
                )
                .unwrap();
            let overridden = scene
                .add_shape(&geometry, Some(overridden_group), None, options.clone())
                .unwrap();
            let mut surface = surface();
            scene.render(&mut surface).unwrap();
            scene
                .replace_with_shape(first, &geometry, None, options.clone())
                .unwrap();
            scene
                .replace_with_shape(explicit, &geometry, None, options.clone())
                .unwrap();

            let replacement = Shape::rect([(0.0, 0.0), (16.0, 16.0)]);
            let previous_dirty = scene.dirty_bounds;
            scene.backend.registration_failure = Some(group);
            assert!(scene
                .replace_with_shape(group, &replacement, None, options.clone())
                .is_err());
            assert!(scene
                .state
                .node_effects(first.0)
                .get(config.kind())
                .is_some());
            assert_eq!(scene.dirty_bounds, previous_dirty);
            scene.backend.registration_failure = None;
            if use_cached_shape {
                scene
                    .load_shape(replacement, ShapeKey(50), Some(GeometryId(50)))
                    .unwrap();
                scene
                    .replace_with_cached_shape(group, ShapeKey(50), options)
                    .unwrap();
            } else {
                scene
                    .replace_with_shape(group, replacement, None, options)
                    .unwrap();
            }

            for member in [first, inherited] {
                assert!(
                    scene
                        .state
                        .node_effects(member.0)
                        .get(config.kind())
                        .is_none(),
                    "inherited {config:?} remains on {member}"
                );
            }
            for (node_id, effect_id, texture_ids) in [
                (
                    group,
                    EffectId(8),
                    &[TextureId(8), TextureId(18), TextureId(8)][..],
                ),
                (
                    explicit,
                    EffectId(8),
                    &[TextureId(18), TextureId(81), TextureId(18)][..],
                ),
                (overridden, EffectId(9), &[TextureId(9)][..]),
            ] {
                let effect = scene
                    .state
                    .node_effects(node_id.0)
                    .get(config.kind())
                    .unwrap();
                assert_eq!(effect.instance.effect_id, effect_id);
                assert_eq!(scene.effect_texture_ids(&effect), texture_ids);
            }
            scene.render(&mut surface).unwrap();
            if matches!(config, EffectConfig::Subtree(_)) {
                assert_eq!(
                    surface
                        .resource()
                        .effects
                        .iter()
                        .filter(|&&id| id == EffectId(8))
                        .count(),
                    2
                );
                assert_eq!(
                    surface
                        .resource()
                        .effects
                        .iter()
                        .filter(|&&id| id == EffectId(9))
                        .count(),
                    1
                );
            }
        }
    }
}

#[test]
fn nested_groups_draw_in_order_and_removal_cleans_up_only_their_descendants() {
    let mut scene = scene();
    let root = scene.add_group(None, Default::default()).unwrap();
    let group = scene.add_group(Some(root), Default::default()).unwrap();
    let nested = scene.add_group(Some(group), Default::default()).unwrap();
    let empty = scene.add_group(Some(nested), Default::default()).unwrap();
    let mut shapes = Vec::new();
    for (parent, position) in [(group, 4.0), (nested, 16.0), (root, 24.0)] {
        shapes.push(
            scene
                .add_shape(
                    Shape::rect([(position, position), (position + 4.0, position + 4.0)]),
                    Some(parent),
                    None,
                    ShapeDrawOptions::new().color(Color::WHITE),
                )
                .unwrap(),
        );
    }
    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    assert_eq!(surface.resource().draws, [shapes[1], shapes[0], shapes[2]]);
    assert_eq!(scene.backend.registered_shapes, shapes);
    assert!(scene
        .planner
        .plan(
            &scene.state,
            4096,
            Some(UnsignedPhysicalRect::from_size(
                scene.state.viewport().physical_size.into()
            ))
        )
        .all(|command| matches!(
            command.operation,
            RenderOperation::BeginTarget(Target::Surface)
                | RenderOperation::DrawShape(_)
                | RenderOperation::EndTarget
        )));

    let mut removed = Vec::new();
    scene.remove_subtrees([nested, group, group], |id| removed.push(id));
    removed.sort_unstable();
    assert_eq!(removed, [group, nested, empty, shapes[0], shapes[1]]);
    assert_eq!(scene.backend.registered_shapes, [shapes[2]]);
    scene.render(&mut surface).unwrap();
    assert!(surface.resource().draws.is_empty());
    assert_eq!(
        scene.backend.root_scissor,
        Some(UnsignedPhysicalRect::new((4, 4).into(), (20, 20).into()))
    );

    scene
        .replace_with_shape(
            root,
            Shape::rect([(8.0, 8.0), (16.0, 16.0)]),
            None,
            ShapeDrawOptions::new().color(Color::BLACK),
        )
        .unwrap();
    assert_eq!(scene.state.draw_tree.children(root.0), &[shapes[2].0]);
    scene.render(&mut surface).unwrap();
    assert_eq!(
        scene.backend.root_scissor,
        Some(UnsignedPhysicalRect::new((8, 8).into(), (28, 28).into()))
    );
    scene.clear();
    scene.render(&mut surface).unwrap();
    assert!(surface.resource().draws.is_empty());
    assert!(scene.backend.registered_shapes.is_empty());
}

#[test]
fn groups_validate_parents_and_effect_configs_without_changing_the_scene() {
    let mut scene = scene();
    let group = scene.add_group(None, Default::default()).unwrap();
    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    assert!(matches!(
        scene.add_group(Some(NodeId(usize::MAX)), Default::default()),
        Err(SceneError::InvalidNodeId(NodeId(usize::MAX)))
    ));
    for result in [
        scene.set_subtree_effect(
            group,
            EffectId(1),
            &[1, 2, 3, 4],
            &[],
            SubtreeEffectConfig::default().downsample(0.0),
        ),
        scene.set_backdrop_effect(
            group,
            EffectId(1),
            &[1, 2, 3, 4],
            &[],
            BackdropEffectConfig::default().downsample(0.0),
        ),
        scene.set_shape_mask_effect(
            group,
            EffectId(1),
            &[1, 2, 3, 4],
            &[],
            ShapeMaskEffectConfig::default().downsample(0.0),
        ),
    ] {
        assert!(matches!(
            result,
            Err(EffectError::Scene(SceneError::InvalidParams(_)))
        ));
    }
    assert!(scene.state.draw_tree.children(group.0).is_empty());
    assert!(scene.state.node_effects(group.0).iter().next().is_none());
    assert!(scene.state.content_captures.is_empty());
    assert!(scene.state.backdrop_effects.is_empty());
    assert!(scene.state.shape_mask_effects.is_empty());
    assert!(scene.dirty_bounds.is_none());
    assert!(scene.backend.registered_shapes.is_empty());
}

#[test]
fn rejected_effect_arguments_preserve_the_group_and_inherited_attachment() {
    for (config, replacement) in [
        (
            EffectConfig::Subtree(SubtreeEffectConfig::default()),
            EffectConfig::Subtree(SubtreeEffectConfig::new().downsample(0.5)),
        ),
        (
            EffectConfig::Backdrop(BackdropEffectConfig::default()),
            EffectConfig::Backdrop(BackdropEffectConfig::new().downsample(0.5)),
        ),
        (
            EffectConfig::ShapeMask(ShapeMaskEffectConfig::default()),
            EffectConfig::ShapeMask(ShapeMaskEffectConfig::new().downsample(0.5)),
        ),
    ] {
        let mut scene = scene();
        scene.backend.texture_input_counts = &[(EffectId(7), 2)];
        let group = scene.add_group(None, Default::default()).unwrap();
        scene
            .set_effect(
                group,
                EffectId(7),
                &[1, 2, 3, 4],
                &[TextureId(11), TextureId(12)],
                config,
            )
            .unwrap();
        let member = scene
            .add_shape(
                Shape::rect([(2.0, 2.0), (8.0, 8.0)]),
                Some(group),
                None,
                ShapeDrawOptions::new().color(Color::WHITE),
            )
            .unwrap();
        let mut surface = surface();
        scene.render(&mut surface).unwrap();
        for node in [group, member] {
            assert!(matches!(
                scene.set_effect(
                    node,
                    EffectId(8),
                    &[5, 6, 7, 8],
                    &[TextureId(99), TextureId(100)],
                    replacement
                ),
                Err(EffectError::Backend(_))
            ));
            assert!(matches!(
                scene.set_effect(
                    node,
                    EffectId(7),
                    &[5, 6, 7, 8],
                    &[TextureId(99)],
                    replacement
                ),
                Err(EffectError::Backend(_))
            ));
            assert!(matches!(
                scene.set_effect(
                    node,
                    EffectId(7),
                    &[],
                    &[TextureId(99), TextureId(100)],
                    replacement
                ),
                Err(EffectError::Backend(_))
            ));
        }
        for node in [group, member] {
            let effect = scene.state.node_effects(node.0).get(config.kind()).unwrap();
            assert_eq!(effect.instance.effect_id, EffectId(7));
            assert_eq!(scene.effect_parameters(&effect), [1, 2, 3, 4]);
            assert_eq!(
                scene.effect_texture_ids(&effect),
                [TextureId(11), TextureId(12)]
            );
            let downsample = match effect.config {
                EffectConfig::Subtree(config) => config.downsample,
                EffectConfig::Backdrop(config) => config.downsample,
                EffectConfig::ShapeMask(config) => config.downsample,
            };
            assert_eq!(downsample, 1.0);
        }
        assert!(scene.dirty_bounds.is_none());
        scene.render(&mut surface).unwrap();
        assert!(scene.backend.root_scissor.is_none());
    }
}

#[test]
fn group_effects_apply_to_existing_and_new_members() {
    let mut scene = scene();
    let root = scene.add_group(None, Default::default()).unwrap();
    let group = scene.add_group(Some(root), Default::default()).unwrap();
    let first = scene
        .add_shape(
            Shape::rect([(2.0, 2.0), (8.0, 8.0)]),
            Some(group),
            None,
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            group,
            EffectId(8),
            &[1, 2, 3, 4],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            group,
            EffectId(7),
            &[1, 2, 3, 4],
            &[],
            ShapeMaskEffectConfig::default(),
        )
        .unwrap();
    let nested = scene.add_group(Some(group), Default::default()).unwrap();
    let second = scene
        .add_shape(
            Shape::rect([(12.0, 12.0), (18.0, 18.0)]),
            Some(nested),
            None,
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    for id in [first, second] {
        assert!(scene.state.content_captures.contains_key(&id.0));
        assert!(scene.state.shape_mask_effects.contains_key(&id.0));
    }
    assert_eq!(surface.resource().shape_masks, 2);
    scene.remove_shape_mask_effect(group);
    scene.unload_effect(EffectId(8));
    scene.render(&mut surface).unwrap();
    assert!(surface.resource().effects.is_empty());
    assert!(scene.state.shape_mask_effects.is_empty());
    assert!(scene.state.content_captures.is_empty());
    assert!(scene.state.node_effects(group.0).iter().next().is_none());
}

#[test]
fn group_effects_survive_replacement_and_nested_overrides() {
    let mut scene = scene();
    let root = scene.add_group(None, Default::default()).unwrap();
    let nested = scene.add_group(Some(root), Default::default()).unwrap();
    scene
        .set_subtree_effect(
            root,
            EffectId(8),
            &[1, 2, 3, 4],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            nested,
            EffectId(9),
            &[1, 2, 3, 4],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    let shape = scene
        .add_shape(
            Shape::rect([(2.0, 2.0), (8.0, 8.0)]),
            Some(nested),
            None,
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    scene
        .set_subtree_effect(
            root,
            EffectId(10),
            &[1, 2, 3, 4],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    assert_eq!(
        scene.state.content_captures[&shape.0]
            .effect
            .unwrap()
            .effect_id,
        EffectId(9)
    );
    scene.remove_subtree_effect(nested);
    assert_eq!(
        scene.state.content_captures[&shape.0]
            .effect
            .unwrap()
            .effect_id,
        EffectId(10)
    );
    scene.render(&mut surface).unwrap();
    scene
        .set_subtree_effect(
            nested,
            EffectId(9),
            &[1, 2, 3, 4],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    scene.unload_effect(EffectId(9));
    assert_eq!(
        scene.state.content_captures[&shape.0]
            .effect
            .unwrap()
            .effect_id,
        EffectId(10)
    );
    let replacement = scene.add_group(Some(root), Default::default()).unwrap();
    scene
        .replace_with_shape(
            replacement,
            Shape::rect([(12.0, 12.0), (18.0, 18.0)]),
            None,
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    assert_eq!(
        scene.state.content_captures[&replacement.0]
            .effect
            .unwrap()
            .effect_id,
        EffectId(10)
    );
    scene
        .replace_with_shape(
            root,
            Shape::rect([(0.0, 0.0), (32.0, 32.0)]),
            None,
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    assert_eq!(
        scene.state.content_captures[&root.0]
            .effect
            .unwrap()
            .effect_id,
        EffectId(10)
    );
    scene.render(&mut surface).unwrap();
    scene.unload_effect(EffectId(10));
    scene.render(&mut surface).unwrap();
    assert!(surface.resource().effects.is_empty());
}

#[test]
fn inherited_mask_failure_preserves_the_group_and_existing_shapes() {
    let mut scene = scene();
    let group = scene.add_group(None, Default::default()).unwrap();
    scene
        .set_shape_mask_effect(
            group,
            EffectId(7),
            &[1, 2, 3, 4],
            &[],
            ShapeMaskEffectConfig::default(),
        )
        .unwrap();
    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    let options = ShapeDrawOptions::new();
    assert!(scene
        .add_shape(
            Shape::rect([(0.0, 0.0), (f32::MAX, f32::MAX)]),
            Some(group),
            None,
            options.clone(),
        )
        .is_err());
    assert!(scene.state.draw_tree.children(group.0).is_empty());
    assert!(scene.dirty_bounds.is_none());
    assert!(scene.backend.registered_shapes.is_empty());
    assert!(scene
        .replace_with_shape(
            group,
            Shape::rect([(0.0, 0.0), (f32::MAX, f32::MAX)]),
            None,
            options,
        )
        .is_err());
    assert!(matches!(
        scene.state.draw_tree.get(group.0),
        Some(DrawTreeNode::Group(_))
    ));
}
