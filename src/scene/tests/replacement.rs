use super::{
    path_with_nan_positions, queue_shape, scene, surface, DrawCommandError, Scene, TestBackend,
    TestBackendError,
};
use crate::core::vertex::InstanceTransform;
use crate::core::{
    BackdropCaptureArea, BackdropEffectConfig, EffectId, EffectInput, EffectInputSource,
    EffectPass, GeometryId, LineJoin, NodeId, Shape, ShapeDrawOptions, ShapeKey,
    ShapeMaskEffectConfig, StrokeGeometryError, StrokeGeometryOptions, SubtreeEffectConfig,
    TextureId, UnsignedPhysicalRect,
};
use crate::scene_state::effects::EffectConfig;
use crate::scene_state::types::DrawTreeNode;
use crate::scene_state::SceneError;
use lyon::tessellation::{TessellationError, UnsupportedParamater};
use std::sync::Arc;

const BACKDROP_EFFECT_ID: EffectId = EffectId(9);

fn shape(scene: &mut Scene<TestBackend>, bounds: [(f32, f32); 2], parent: NodeId) -> NodeId {
    scene
        .add_shape(
            Shape::rect(bounds),
            Some(parent),
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap()
}

fn clip(scene: &mut Scene<TestBackend>, node_id: NodeId, clips_children: bool) {
    scene
        .replace_with_clipping_rect(
            node_id,
            [(10.0, 10.0), (18.0, 18.0)],
            None::<InstanceTransform>,
            clips_children,
        )
        .unwrap();
}

fn rect(min: (u32, u32), max: (u32, u32)) -> Option<UnsignedPhysicalRect> {
    Some(UnsignedPhysicalRect::new(min.into(), max.into()))
}

#[test]
fn tessellation_error_preserves_the_loaded_shape_and_queued_draw() {
    let invalid_shape = Shape::path(path_with_nan_positions());
    let mut scene = scene();
    let bounds = [(0.0, 0.0), (12.0, 10.0)];
    let cache_key = ShapeKey(1);
    let options = ShapeDrawOptions::new();
    scene
        .load_shape(Shape::rect(bounds), cache_key, None)
        .unwrap();
    let expected_error =
        TessellationError::UnsupportedParamater(UnsupportedParamater::PositionIsNaN);
    assert!(matches!(
        scene.load_shape(&invalid_shape, cache_key, None),
        Err(SceneError::Tessellation(error)) if error == expected_error
    ));
    let node = scene
        .add_cached_shape(cache_key, None, options.clone())
        .unwrap();
    assert!(matches!(
        scene.add_shape(&invalid_shape, None, None, options.clone()),
        Err(DrawCommandError::Scene(SceneError::Tessellation(error))) if error == expected_error
    ));

    let result = scene.replace_with_shape(node, &invalid_shape, None, options);

    assert!(matches!(
        result,
        Err(DrawCommandError::Scene(SceneError::Tessellation(error))) if error == expected_error
    ));
    assert_eq!(
        scene
            .state
            .shape(node.0)
            .unwrap()
            .cached_shape
            .fill_local_bounds(),
        bounds
    );
    assert_eq!(scene.backend.registered_shapes, [node]);
}

#[test]
fn invalid_stroke_preserves_both_loaded_meshes() {
    let mut scene = scene();
    let rectangle = Shape::rect([(0.0, 0.0), (12.0, 10.0)]);
    let stroked = rectangle
        .clone()
        .with_stroke(StrokeGeometryOptions::new(2.0));
    scene
        .load_shape(&stroked, ShapeKey(1), Some(GeometryId(1)))
        .unwrap();
    let original = scene.state.loaded_shape(ShapeKey(1)).unwrap();

    for (width, line_join, miter_limit) in [
        (2.0, LineJoin::Miter, 0.5),
        (2.0, LineJoin::Bevel, 0.5),
        (2.0, LineJoin::Round, 0.5),
        (0.0, LineJoin::Miter, 0.5),
        (0.0, LineJoin::Miter, f32::NAN),
    ] {
        let invalid_stroke = rectangle.clone().with_stroke(
            StrokeGeometryOptions::new(width)
                .line_join(line_join)
                .miter_limit(miter_limit),
        );
        let result = scene.load_shape(invalid_stroke, ShapeKey(1), Some(GeometryId(2)));
        assert!(
            matches!(
                result,
                Err(SceneError::InvalidStrokeGeometry(
                    StrokeGeometryError::InvalidMiterLimit
                ))
            ),
            "unexpected result {result:?} for width {width}, {line_join:?} join, and miter limit {miter_limit}"
        );
    }
    let overflowing = Shape::builder()
        .begin((0.0, 0.0))
        .line_to((20.0, 0.0))
        .line_to((20.0, 20.0))
        .close()
        .build()
        .with_stroke(StrokeGeometryOptions::new(f32::MAX));
    let excessively_wide_round = stroked
        .clone()
        .with_stroke(StrokeGeometryOptions::new(10_000_000.0).line_join(LineJoin::Round));
    let excessively_long =
        Shape::rect([(0.0, 0.0), (1e20, 1e20)]).with_stroke(StrokeGeometryOptions::new(1e19));
    for shape in [overflowing, excessively_wide_round, excessively_long] {
        assert!(matches!(
            scene.load_shape(shape, ShapeKey(1), Some(GeometryId(2))),
            Err(SceneError::InvalidStrokeGeometry(
                StrokeGeometryError::UnrepresentableMesh
            ))
        ));
    }

    let node = scene
        .add_cached_shape(ShapeKey(1), None, ShapeDrawOptions::new())
        .unwrap();
    let queued = &scene.state.shape(node.0).unwrap().cached_shape;
    assert!(Arc::ptr_eq(
        &queued.fill_tessellation,
        &original.fill_tessellation
    ));
    assert!(Arc::ptr_eq(
        queued.stroke_tessellation.as_ref().unwrap(),
        original.stroke_tessellation.as_ref().unwrap()
    ));
    assert!(scene
        .state
        .tessellate(&stroked, Some(GeometryId(2)))
        .unwrap()
        .stroke_tessellation
        .is_some());
}

#[test]
fn shape_to_clip_replacement_restores_inheritance_and_preserves_overrides() {
    for config in [
        EffectConfig::Subtree(SubtreeEffectConfig::default()),
        EffectConfig::Backdrop(BackdropEffectConfig::default()),
        EffectConfig::ShapeMask(ShapeMaskEffectConfig::default()),
    ] {
        for has_own_effect in [false, true] {
            let mut scene = scene();
            let ancestor = scene.add_group(None, Default::default()).unwrap();
            scene
                .set_effect(ancestor, EffectId(8), &[1, 2, 3, 4], &[], config)
                .unwrap();
            let bounds = [(2.0, 2.0), (14.0, 14.0)];
            let parent = shape(&mut scene, bounds, ancestor);
            if has_own_effect {
                scene
                    .set_effect(parent, EffectId(9), &[1, 2, 3, 4], &[], config)
                    .unwrap();
            }
            let member = shape(&mut scene, bounds, parent);
            let descendant = shape(&mut scene, bounds, member);
            let nested = scene.add_group(Some(parent), Default::default()).unwrap();
            let nested_clip = scene
                .add_clipping_rect(bounds, Some(nested), None::<InstanceTransform>, false)
                .unwrap();
            let nested_member = shape(&mut scene, bounds, nested_clip);
            let explicit_member = shape(&mut scene, bounds, parent);
            scene
                .set_effect(explicit_member, EffectId(11), &[1, 2, 3, 4], &[], config)
                .unwrap();
            let overriding_group = scene.add_group(Some(parent), Default::default()).unwrap();
            scene
                .set_effect(overriding_group, EffectId(10), &[1, 2, 3, 4], &[], config)
                .unwrap();
            let overridden_member = shape(&mut scene, bounds, overriding_group);
            let mut surface = surface();
            scene.render(&mut surface).unwrap();

            clip(&mut scene, parent, false);
            let new_member = shape(&mut scene, bounds, nested_clip);
            let inherited_members = [member, nested_member, new_member];
            for &node_id in &inherited_members {
                let effect = scene.state.node_effects(node_id.0).get(config.kind());
                assert_eq!(
                    effect.map(|effect| (
                        effect.instance.effect_id,
                        effect.source_group_id.map(NodeId)
                    )),
                    Some((EffectId(8), Some(ancestor))),
                    "{config:?}, node {node_id}, own effect: {has_own_effect}"
                );
            }
            scene.render(&mut surface).unwrap();
            scene
                .set_effect(ancestor, EffectId(12), &[1, 2, 3, 4], &[], config)
                .unwrap();
            scene.render(&mut surface).unwrap();
            for (node_id, expected) in inherited_members
                .into_iter()
                .map(|node_id| (node_id, Some((EffectId(12), Some(ancestor)))))
                .chain([
                    (descendant, None),
                    (explicit_member, Some((EffectId(11), None))),
                    (
                        overridden_member,
                        Some((EffectId(10), Some(overriding_group))),
                    ),
                ])
            {
                let effect = scene.state.node_effects(node_id.0).get(config.kind());
                assert_eq!(
                    effect.map(|effect| (
                        effect.instance.effect_id,
                        effect.source_group_id.map(NodeId)
                    )),
                    expected,
                    "{config:?}, node {node_id}, own effect: {has_own_effect}"
                );
            }
        }
    }
}

#[test]
fn shape_to_clip_replacement_rejects_invalid_inherited_masks_before_mutation() {
    let mut scene = scene();
    let ancestor = scene.add_group(None, Default::default()).unwrap();
    scene
        .set_shape_mask_effect(
            ancestor,
            EffectId(7),
            &[1, 2, 3, 4],
            &[],
            ShapeMaskEffectConfig::default(),
        )
        .unwrap();
    let parent = shape(&mut scene, [(2.0, 2.0), (14.0, 14.0)], ancestor);
    let child = shape(&mut scene, [(0.0, 0.0), (f32::MAX, f32::MAX)], parent);
    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    let registered_shapes = scene.backend.registered_shapes.clone();

    let result = scene.replace_with_clipping_rect(
        parent,
        [(2.0, 2.0), (14.0, 14.0)],
        None::<InstanceTransform>,
        true,
    );

    assert!(matches!(
        result,
        Err(DrawCommandError::Scene(SceneError::InvalidShapeMaskEffectBounds(id))) if id == child
    ));
    assert!(matches!(
        scene.state.draw_tree.get(parent.0),
        Some(DrawTreeNode::CachedShape(_))
    ));
    assert_eq!(scene.state.draw_tree.children(parent.0), &[child.0]);
    assert_eq!(scene.backend.registered_shapes, registered_shapes);
    for (node, source) in [(ancestor, None), (parent, Some(ancestor))] {
        let mask = scene.state.node_effects(node.0).shape_mask.unwrap();
        assert_eq!(mask.instance.effect_id, EffectId(7));
        assert_eq!(mask.source_group_id.map(NodeId), source);
        assert_eq!(scene.effect_parameters(&mask), [1, 2, 3, 4]);
    }
    assert!(!scene.state.shape_mask_effects.contains_key(&child.0));
    assert!(!scene.state.has_text_glyphs());
    assert!(scene.dirty_bounds.is_none());
}

#[test]
fn group_to_clip_replacement_rejects_invalid_inherited_masks_before_mutation() {
    let mut scene = scene();
    scene.backend.texture_input_counts = &[(EffectId(7), 1), (EffectId(8), 3), (EffectId(10), 3)];
    let ancestor = scene.add_group(None, Default::default()).unwrap();
    let group = scene.add_group(Some(ancestor), Default::default()).unwrap();
    let attachments: [(EffectId, &[TextureId], EffectConfig); 3] = [
        (
            EffectId(8),
            &[TextureId(81), TextureId(82), TextureId(81)],
            EffectConfig::Subtree(SubtreeEffectConfig::default()),
        ),
        (
            EffectId(9),
            &[],
            EffectConfig::Backdrop(BackdropEffectConfig::default()),
        ),
        (
            EffectId(7),
            &[TextureId(71)],
            EffectConfig::ShapeMask(ShapeMaskEffectConfig::default()),
        ),
    ];
    for (effect_id, texture_ids, config) in attachments {
        scene
            .set_effect(group, effect_id, &[1, 2, 3, 4], texture_ids, config)
            .unwrap();
    }
    let member = shape(&mut scene, [(11.0, 11.0), (12.0, 12.0)], group);
    scene
        .set_shape_mask_effect(
            ancestor,
            EffectId(10),
            &[10; 4],
            &[TextureId(10); 3],
            ShapeMaskEffectConfig::new().outset(f32::MAX),
        )
        .unwrap();
    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    let registered_shapes = scene.backend.registered_shapes.clone();

    let result = scene.replace_with_clipping_rect(
        group,
        [(10.0, 10.0), (18.0, 18.0)],
        None::<InstanceTransform>,
        true,
    );

    assert!(
        matches!(
            &result,
            Err(DrawCommandError::Scene(SceneError::InvalidShapeMaskEffectBounds(id))) if *id == member
        ),
        "{result:?}"
    );
    assert!(matches!(
        scene.state.draw_tree.get(group.0),
        Some(DrawTreeNode::Group(_))
    ));
    assert_eq!(scene.state.draw_tree.children(group.0), &[member.0]);
    assert_eq!(scene.backend.registered_shapes, registered_shapes);
    assert!(scene.dirty_bounds.is_none());
    let mask = scene.state.node_effects(ancestor.0).shape_mask.unwrap();
    assert_eq!(mask.instance.effect_id, EffectId(10));
    assert_eq!(scene.effect_parameters(&mask), [10; 4]);
    assert_eq!(scene.effect_texture_ids(&mask), [TextureId(10); 3]);
    for (effect_id, texture_ids, config) in attachments {
        for (node_id, source_group_id) in [(group, None), (member, Some(group))] {
            let effect = scene
                .state
                .node_effects(node_id.0)
                .get(config.kind())
                .unwrap();
            assert_eq!(effect.instance.effect_id, effect_id);
            assert_eq!(effect.source_group_id.map(NodeId), source_group_id);
            assert_eq!(scene.effect_parameters(&effect), [1, 2, 3, 4]);
            assert_eq!(scene.effect_texture_ids(&effect), texture_ids);
        }
    }

    scene
        .set_shape_mask_effect(
            ancestor,
            EffectId(10),
            &[1, 2, 3, 4],
            &[TextureId(10), TextureId(11), TextureId(10)],
            ShapeMaskEffectConfig::default(),
        )
        .unwrap();
    clip(&mut scene, group, true);
    let effect = scene.state.node_effects(member.0).shape_mask.unwrap();
    assert_eq!(effect.instance.effect_id, EffectId(10));
    assert_eq!(effect.source_group_id, Some(ancestor.0));
    assert_eq!(
        scene.effect_texture_ids(&effect),
        [TextureId(10), TextureId(11), TextureId(10)]
    );
    scene.render(&mut surface).unwrap();
    assert_eq!(surface.resource().effects, [EffectId(10)]);
}

#[test]
fn replacing_a_group_with_a_clip_restores_member_effects() {
    for config in [
        EffectConfig::Subtree(SubtreeEffectConfig::default()),
        EffectConfig::Backdrop(BackdropEffectConfig::default()),
        EffectConfig::ShapeMask(ShapeMaskEffectConfig::default()),
    ] {
        for has_parent_effect in [false, true] {
            let mut scene = scene();
            scene.backend.texture_input_counts = &[
                (EffectId(8), 3),
                (EffectId(9), 2),
                (EffectId(10), 2),
                (EffectId(11), 3),
            ];
            let parent = scene.add_group(None, Default::default()).unwrap();
            if has_parent_effect {
                scene
                    .set_effect(
                        parent,
                        EffectId(8),
                        &[1, 2, 3, 4],
                        &[TextureId(8), TextureId(80), TextureId(8)],
                        config,
                    )
                    .unwrap();
            }
            let group = scene.add_group(Some(parent), Default::default()).unwrap();
            scene
                .set_effect(
                    group,
                    EffectId(9),
                    &[1, 2, 3, 4],
                    &[TextureId(9), TextureId(9)],
                    config,
                )
                .unwrap();
            let bounds = [(11.0, 11.0), (12.0, 12.0)];
            let member = shape(&mut scene, bounds, group);
            let nested = scene.add_group(Some(group), Default::default()).unwrap();
            let nested_clip = scene
                .add_clipping_rect(bounds, Some(nested), None::<InstanceTransform>, false)
                .unwrap();
            let nested_member = shape(&mut scene, bounds, nested_clip);
            let explicit_member = shape(&mut scene, bounds, group);
            scene
                .set_effect(
                    explicit_member,
                    EffectId(9),
                    &[1, 2, 3, 4],
                    &[TextureId(19), TextureId(91)],
                    config,
                )
                .unwrap();
            let overriding_group = scene.add_group(Some(group), Default::default()).unwrap();
            scene
                .set_effect(
                    overriding_group,
                    EffectId(10),
                    &[1, 2, 3, 4],
                    &[TextureId(10), TextureId(20)],
                    config,
                )
                .unwrap();
            let overridden_member = shape(&mut scene, bounds, overriding_group);
            let mut surface = surface();
            scene.render(&mut surface).unwrap();

            assert!(matches!(
                scene.replace_with_clipping_rect(
                    group,
                    bounds,
                    Some(InstanceTransform::rotation_z_deg(45.0)),
                    true,
                ),
                Err(DrawCommandError::Scene(
                    SceneError::UnsupportedClipRectTransform
                ))
            ));
            assert_eq!(
                scene
                    .state
                    .node_effects(member.0)
                    .get(config.kind())
                    .unwrap()
                    .instance
                    .effect_id,
                EffectId(9)
            );
            assert!(scene.dirty_bounds.is_none());

            let kind = config.kind();
            scene.state.assert_effect_texture_users(
                TextureId(9),
                kind,
                &[member.0, nested_member.0],
            );
            clip(&mut scene, group, true);
            scene
                .state
                .assert_effect_texture_users(TextureId(9), kind, &[]);
            let new_member = shape(&mut scene, bounds, group);
            let inherited_effect = has_parent_effect.then_some((EffectId(8), Some(parent)));
            for (node_id, expected, texture_ids) in [
                (
                    member,
                    inherited_effect,
                    &[TextureId(8), TextureId(80), TextureId(8)][..],
                ),
                (
                    nested_member,
                    inherited_effect,
                    &[TextureId(8), TextureId(80), TextureId(8)][..],
                ),
                (
                    new_member,
                    inherited_effect,
                    &[TextureId(8), TextureId(80), TextureId(8)][..],
                ),
                (
                    explicit_member,
                    Some((EffectId(9), None)),
                    &[TextureId(19), TextureId(91)][..],
                ),
                (
                    overridden_member,
                    Some((EffectId(10), Some(overriding_group))),
                    &[TextureId(10), TextureId(20)][..],
                ),
            ] {
                let effect = scene.state.node_effects(node_id.0).get(config.kind());
                assert_eq!(
                    effect.map(|effect| (
                        effect.instance.effect_id,
                        effect.source_group_id.map(NodeId)
                    )),
                    expected,
                    "{config:?}, node {node_id}, parent effect: {has_parent_effect}"
                );
                if let Some(effect) = effect {
                    assert_eq!(scene.effect_texture_ids(&effect), texture_ids);
                }
            }
            scene.render(&mut surface).unwrap();

            scene
                .set_effect(
                    parent,
                    EffectId(11),
                    &[1, 2, 3, 4],
                    &[TextureId(11), TextureId(31), TextureId(11)],
                    config,
                )
                .unwrap();
            scene.render(&mut surface).unwrap();
            let mut effect_ids = surface.resource().effects.clone();
            effect_ids.sort_unstable();
            assert_eq!(
                effect_ids,
                [
                    EffectId(9),
                    EffectId(10),
                    EffectId(11),
                    EffectId(11),
                    EffectId(11)
                ]
            );
            scene.unload_effect(EffectId(9));
            scene.render(&mut surface).unwrap();
            let mut effect_ids = surface.resource().effects.clone();
            effect_ids.sort_unstable();
            assert_eq!(
                effect_ids,
                [
                    EffectId(10),
                    EffectId(11),
                    EffectId(11),
                    EffectId(11),
                    EffectId(11)
                ]
            );
            let effect = scene
                .state
                .node_effects(explicit_member.0)
                .get(config.kind())
                .unwrap();
            assert_eq!(effect.source_group_id, Some(parent.0));
            assert_eq!(
                scene.effect_texture_ids(&effect),
                [TextureId(11), TextureId(31), TextureId(11)]
            );
            scene
                .state
                .assert_effect_texture_users(TextureId(19), kind, &[]);
            scene.state.assert_effect_texture_users(
                TextureId(11),
                kind,
                &[member.0, nested_member.0, new_member.0, explicit_member.0],
            );
        }
    }
}

#[test]
fn replacements_preserve_topology_and_refresh_or_remove_only_the_nodes_effects() {
    let mut scene = scene();
    let root = queue_shape(&mut scene, false);
    let parent = queue_shape(&mut scene, true);
    let first = shape(&mut scene, [(0.0, 0.0), (4.0, 4.0)], parent);
    let second = shape(&mut scene, [(4.0, 4.0), (8.0, 8.0)], parent);
    let sibling = queue_shape(&mut scene, false);
    scene
        .set_subtree_effect(
            first,
            EffectId(8),
            &[1, 2, 3, 4],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    scene
        .load_effect(
            BACKDROP_EFFECT_ID,
            &[EffectPass {
                source: "backdrop",
                inputs: &[EffectInput {
                    name: "image",
                    source: EffectInputSource::Backdrop,
                }],
            }],
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            parent,
            BACKDROP_EFFECT_ID,
            &[1, 2, 3, 4],
            &[],
            BackdropEffectConfig::default(),
        )
        .unwrap();
    let old_effect = *scene.state.shape_mask_effect(parent.0).unwrap();
    let old_capture = scene.state.backdrop_effects[&parent.0].capture_bounds;
    let replacement = Shape::rect([(4.0, 5.0), (12.0, 13.0)]);
    scene
        .replace_with_shape(parent, &replacement, None, ShapeDrawOptions::new())
        .unwrap();
    scene
        .replace_with_cached_shape(first, ShapeKey(1), ShapeDrawOptions::new())
        .unwrap();
    scene
        .replace_with_cached_shape(first, ShapeKey(1), ShapeDrawOptions::new())
        .unwrap();
    assert_eq!(
        scene.state.draw_tree.children(0),
        &[root.0, parent.0, sibling.0]
    );
    assert_eq!(
        scene.state.draw_tree.children(parent.0),
        &[first.0, second.0]
    );
    assert_eq!(
        scene.state.draw_tree.parent_index_unchecked(first.0),
        Some(parent.0)
    );
    let effect = scene.state.shape_mask_effect(parent.0).unwrap();
    assert_ne!(effect.bounds, old_effect.bounds);
    assert_eq!(effect.parameters.hash, old_effect.parameters.hash);
    assert_ne!(
        scene.state.backdrop_effects[&parent.0].capture_bounds,
        old_capture
    );
    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    assert_eq!(surface.resource().shape_masks, 1);
    assert!(surface.resource().effects.contains(&EffectId(8)));

    clip(&mut scene, parent, true);
    assert!(!scene.backend.registered_shapes.contains(&parent));
    assert!(!scene.state.shape_mask_effects.contains_key(&parent.0));
    assert!(!scene.state.backdrop_effects.contains_key(&parent.0));
    assert!(!scene.state.content_captures.contains_key(&parent.0));
    assert!(scene.state.content_captures.contains_key(&first.0));
    scene
        .replace_with_cached_shape(parent, ShapeKey(1), ShapeDrawOptions::new())
        .unwrap();
    assert_eq!(
        scene.state.draw_tree.children(parent.0),
        &[first.0, second.0]
    );
    scene.render(&mut surface).unwrap();
    assert_eq!(surface.resource().shape_masks, 0);
    assert!(surface.resource().effects.contains(&EffectId(8)));
    let effect = scene.state.node_effects(first.0).subtree.unwrap();
    assert_eq!(scene.effect_parameters(&effect), [1, 2, 3, 4]);
}

#[test]
fn replacement_errors_preserve_the_failing_node_and_prior_replacements() {
    let mut scene = scene();
    queue_shape(&mut scene, false);
    let first = queue_shape(&mut scene, false);
    let second = queue_shape(&mut scene, true);
    let last = queue_shape(&mut scene, false);
    scene
        .load_shape(
            Shape::rect([(2.0, 3.0), (6.0, 7.0)]),
            ShapeKey(2),
            Some(GeometryId(2)),
        )
        .unwrap();
    let old_effect = *scene.state.shape_mask_effect(second.0).unwrap();
    scene.backend.registration_failure = Some(second);
    scene
        .replace_with_cached_shape(first, ShapeKey(2), ShapeDrawOptions::new())
        .unwrap();
    assert!(matches!(
        scene.replace_with_cached_shape(second, ShapeKey(2), ShapeDrawOptions::new()),
        Err(DrawCommandError::Backend(TestBackendError))
    ));
    for (node_id, expected) in [
        (first, Some(GeometryId(2))),
        (second, Some(GeometryId(1))),
        (last, Some(GeometryId(1))),
    ] {
        assert_eq!(
            scene
                .state
                .shape(node_id.0)
                .unwrap()
                .cached_shape
                .geometry_id,
            expected
        );
    }
    let dirty = scene.dirty_bounds;
    for (node_id, cache_key) in [(NodeId(usize::MAX), ShapeKey(1)), (first, ShapeKey(999))] {
        assert!(scene
            .replace_with_cached_shape(node_id, cache_key, ShapeDrawOptions::new())
            .is_err());
        assert_eq!(scene.dirty_bounds, dirty);
    }
    assert!(matches!(
        scene.replace_with_shape(second, Shape::rect([(0.0, 0.0), (f32::MAX, f32::MAX)]), None, ShapeDrawOptions::new()),
        Err(DrawCommandError::Scene(SceneError::InvalidShapeMaskEffectBounds(id))) if id == second
    ));
    assert_eq!(
        scene.state.shape_mask_effect(second.0).unwrap().bounds,
        old_effect.bounds
    );
    assert_eq!(scene.dirty_bounds, dirty);
    scene.backend.registration_failure = None;
    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    assert_eq!(surface.resource().shape_masks, 1);
    assert_eq!(scene.backend.registered_shapes.len(), 4);
}

#[test]
fn clip_damage_is_bounded_and_deferred_before_backdrop_expansion_and_planning() {
    let mut scene = scene();
    let mut surface = surface();
    let root = scene
        .add_clipping_rect(
            [(0.0, 0.0), (32.0, 32.0)],
            None,
            None::<InstanceTransform>,
            false,
        )
        .unwrap();
    let parent = scene
        .add_clipping_rect(
            [(8.0, 8.0), (16.0, 16.0)],
            Some(root),
            None::<InstanceTransform>,
            true,
        )
        .unwrap();
    shape(&mut scene, [(20.0, 20.0), (24.0, 24.0)], parent);
    shape(&mut scene, [(28.0, 28.0), (30.0, 30.0)], root);
    scene.render(&mut surface).unwrap();
    clip(&mut scene, parent, true);
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((8, 8), (18, 18)));

    scene
        .load_effect(
            EffectId(7),
            &[EffectPass {
                source: "backdrop",
                inputs: &[EffectInput {
                    name: "image",
                    source: EffectInputSource::Backdrop,
                }],
            }],
        )
        .unwrap();
    let backdrop = shape(&mut scene, [(2.0, 20.0), (4.0, 24.0)], root);
    scene
        .set_backdrop_effect(
            backdrop,
            EffectId(7),
            &[1, 2, 3, 4],
            &[],
            BackdropEffectConfig::new().capture_area(BackdropCaptureArea::ScreenRect([
                (20.0, 20.0),
                (24.0, 24.0),
            ])),
        )
        .unwrap();
    scene.render(&mut surface).unwrap();
    for clips_children in [false, true, false] {
        clip(&mut scene, parent, clips_children);
    }
    assert_eq!(scene.dirty_bounds, rect((10, 10), (18, 18)));
    scene.backend.should_fail = true;
    assert!(scene.render(&mut surface).is_err());
    scene.backend.should_fail = false;
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, rect((2, 10), (24, 24)));
    scene.render(&mut surface).unwrap();
    assert_eq!(scene.backend.root_scissor, None);
}
