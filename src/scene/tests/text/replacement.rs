use super::{glyph_ids, options, scene, surface, Glyphs, Scene, TestBackend};
use crate::commands::RenderOperation;
use crate::core::{
    BackdropEffectConfig, Bundle, BundleDrawOptions, BundleKey, Color, DrawMode, EffectId, NodeId,
    Shape, ShapeDrawOptions, ShapeKey, ShapeMaskEffectConfig, StrokeGeometryOptions,
    SubtreeEffectConfig, TextureId, TransformInstance, UnsignedPhysicalRect,
};
use crate::scene::tests::path_with_nan_positions;
use crate::scene::DrawCommandError;
use crate::scene_state::effects::EffectConfig;
use crate::scene_state::types::DrawTreeNode;
use crate::scene_state::SceneError;
use std::sync::Arc;

#[derive(Clone, Copy)]
enum ReplacedNodeKind {
    Shape,
    ClipRect,
    Group,
}

#[test]
fn empty_text_replaces_an_enclosing_bundle_group_without_removing_it() {
    let mut scene = scene();
    let mut bundle = Bundle::new_with_bounds((4.0, 4.0));
    bundle
        .add_shape(
            Shape::rect([(0.0, 0.0), (4.0, 4.0)]),
            bundle.root(),
            None,
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    scene.load_bundle(bundle, BundleKey(1)).unwrap();
    let bundle_root = scene
        .add_cached_bundle(BundleKey(1), None, BundleDrawOptions::new())
        .unwrap();
    let group = NodeId(scene.state.bundle_group(bundle_root.0).unwrap());
    assert_eq!(
        scene
            .replace_with_text(group, Glyphs::new(&[]), options())
            .unwrap(),
        group
    );
    assert!(matches!(
        scene.state.draw_tree.get(group.0),
        Some(DrawTreeNode::Group(_))
    ));
    assert!(scene.state.draw_tree.children(group.0).is_empty());
    assert!(scene.backend.registered_shapes.is_empty());
}

#[test]
fn stroke_to_text_replacement_commits_glyphs_or_preserves_the_stroke() {
    for should_fail in [false, true] {
        let mut scene = scene();
        let stroke = scene
            .add_shape(
                Shape::rect([(2.0, 2.0), (20.0, 20.0)])
                    .with_stroke(StrokeGeometryOptions::new(4.0)),
                None,
                None,
                ShapeDrawOptions::new()
                    .draw_mode(DrawMode::Stroke)
                    .color(Color::BLACK),
            )
            .unwrap();
        scene
            .set_subtree_effect(
                stroke,
                EffectId(8),
                &[1, 2, 3, 4],
                &[],
                SubtreeEffectConfig::default(),
            )
            .unwrap();
        let mut surface = surface();
        scene.render(&mut surface).unwrap();
        let bounds = scene
            .state
            .draw_tree
            .get(stroke.0)
            .unwrap()
            .logical_screen_bounds();
        let effect_bounds = scene.state.content_captures[&stroke.0]
            .output_bounds
            .unwrap();
        if should_fail {
            scene.backend.registration_failure = Some(NodeId(scene.state.next_node_id() + 1));
        }

        let result = scene.replace_with_text(stroke, Glyphs::new(&[10, 11]), options());

        if should_fail {
            assert!(matches!(result, Err(DrawCommandError::Backend(_))));
            assert_eq!(
                scene.state.shape(stroke.0).unwrap().draw_mode,
                DrawMode::Stroke
            );
            assert!(scene.state.draw_tree.children(stroke.0).is_empty());
            assert_eq!(scene.backend.registered_shapes, [stroke]);
            assert_eq!(
                scene
                    .state
                    .draw_tree
                    .get(stroke.0)
                    .unwrap()
                    .logical_screen_bounds(),
                bounds
            );
            assert_eq!(
                scene.state.content_captures[&stroke.0]
                    .output_bounds
                    .unwrap(),
                effect_bounds,
            );
            assert!(scene.dirty_bounds.is_none());
        } else {
            assert_eq!(result.unwrap(), stroke);
            assert!(matches!(
                scene.state.draw_tree.get(stroke.0),
                Some(DrawTreeNode::Group(_))
            ));
            let glyphs = glyph_ids(&scene, stroke);
            assert_eq!(glyphs.len(), 2);
            scene.render(&mut surface).unwrap();
            assert_eq!(surface.resource().draws, glyphs);
            assert!(!scene.backend.registered_shapes.contains(&stroke));
            assert!(scene.state.node_effects(stroke.0).iter().next().is_none());
            assert!(!scene.state.content_captures.contains_key(&stroke.0));
            assert!(surface.resource().effects.is_empty());
        }
    }
}

#[test]
fn text_to_stroke_replacement_discards_only_generated_children_after_registration() {
    for is_cached in [false, true] {
        let mut scene = scene();
        let mut target = surface();
        let shape =
            Shape::rect([(4.0, 4.0), (28.0, 28.0)]).with_stroke(StrokeGeometryOptions::new(4.0));
        scene.load_shape(&shape, ShapeKey(1), None).unwrap();
        let text = scene
            .add_text(Glyphs::new(&[10, 11]), None, ShapeDrawOptions::new())
            .unwrap();
        scene
            .set_subtree_effect(
                text,
                EffectId(8),
                &[1, 2, 3, 4],
                &[],
                SubtreeEffectConfig::default(),
            )
            .unwrap();
        let glyphs = scene.state.draw_tree.children(text.0).to_vec();
        assert_eq!(glyphs.len(), 2);
        let glyph_geometry: Vec<_> = glyphs
            .iter()
            .map(|&id| {
                Arc::downgrade(
                    &scene
                        .state
                        .shape(id)
                        .unwrap()
                        .cached_shape
                        .fill_tessellation,
                )
            })
            .collect();
        let caller_child = scene.add_group(Some(text), Default::default()).unwrap();
        let previous_children = scene.state.draw_tree.children(text.0).to_vec();
        scene.render(&mut target).unwrap();
        let replace = |scene: &mut Scene<TestBackend>| {
            if is_cached {
                scene.replace_with_cached_shape(
                    text,
                    ShapeKey(1),
                    options().draw_mode(DrawMode::Stroke),
                )
            } else {
                scene.replace_with_shape(text, &shape, None, options().draw_mode(DrawMode::Stroke))
            }
        };

        assert!(matches!(
            replace(&mut scene),
            Err(DrawCommandError::Scene(SceneError::StrokeDrawMustBeLeaf(id))) if id == text
        ));
        assert_eq!(scene.state.draw_tree.children(text.0), previous_children);
        assert!(scene
            .backend
            .registered_shapes
            .iter()
            .map(|id| id.0)
            .eq(glyphs.iter().copied()));
        assert!(scene.dirty_bounds.is_none());

        scene.remove_subtrees([caller_child], |_| {});
        scene.render(&mut target).unwrap();
        scene.backend.registration_failure = Some(text);
        let result = replace(&mut scene);
        assert!(
            matches!(result, Err(DrawCommandError::Backend(_))),
            "{result:?}"
        );
        assert_eq!(scene.state.draw_tree.children(text.0), glyphs);
        assert!(scene
            .backend
            .registered_shapes
            .iter()
            .map(|id| id.0)
            .eq(glyphs.iter().copied()));
        assert!(glyphs.iter().all(|&id| scene.state.is_text_glyph(id)));
        assert!(scene.dirty_bounds.is_none());
        assert_eq!(
            scene
                .state
                .node_effects(text.0)
                .subtree
                .unwrap()
                .instance
                .effect_id,
            EffectId(8)
        );

        scene.backend.registration_failure = None;
        assert_eq!(replace(&mut scene).unwrap(), text);
        assert_eq!(
            scene.state.shape(text.0).unwrap().draw_mode,
            DrawMode::Stroke
        );
        assert!(scene.state.draw_tree.children(text.0).is_empty());
        assert!(glyphs.iter().all(|&id| !scene.state.is_text_glyph(id)));
        assert_eq!(scene.backend.registered_shapes, [text]);
        scene.render(&mut target).unwrap();
        assert_eq!(target.resource().draws, [text]);
        assert_eq!(target.resource().effects, [EffectId(8)]);
        scene.render(&mut target).unwrap();
        assert!(glyph_geometry
            .iter()
            .all(|geometry| geometry.upgrade().is_none()));
    }
}

#[test]
fn missing_stroke_geometry_on_outline_glyphs_preserves_previous_text() {
    let mut scene = scene();
    let text = scene.add_text(Glyphs::new(&[10]), None, options()).unwrap();
    let previous = glyph_ids(&scene, text);
    let result = scene.replace_with_text(
        text,
        Glyphs::new(&[11]),
        options().draw_mode(DrawMode::Stroke),
    );
    assert!(matches!(
        result,
        Err(DrawCommandError::Scene(SceneError::MissingStrokeGeometry))
    ));
    assert_eq!(glyph_ids(&scene, text), previous);
}

#[test]
fn glyph_tessellation_error_preserves_the_previous_text() {
    let mut scene = scene();
    let text = scene.add_text(Glyphs::new(&[10]), None, options()).unwrap();
    let previous_glyphs = glyph_ids(&scene, text);
    scene.render(&mut surface()).unwrap();
    let mut replacement = Glyphs::new(&[11, 12]);
    replacement.outline_override = Some((12, path_with_nan_positions().iter().collect()));

    let result = scene.replace_with_text(text, &mut replacement, options());

    assert!(matches!(
        result,
        Err(DrawCommandError::Scene(SceneError::Tessellation(_)))
    ));
    assert_eq!(replacement.extractions, [11, 12]);
    assert_eq!(glyph_ids(&scene, text), previous_glyphs);
    assert_eq!(scene.backend.registered_shapes, previous_glyphs);
    assert!(scene.dirty_bounds.is_none());
}

#[test]
fn clip_replacement_validates_only_surviving_text_glyphs() {
    for should_preserve_glyphs in [false, true] {
        let mut scene = scene();
        let ancestor = scene.add_group(None, Default::default()).unwrap();
        let node = if should_preserve_glyphs {
            scene.add_group(Some(ancestor), Default::default()).unwrap()
        } else {
            scene
                .add_text(Glyphs::new(&[10, 11]), Some(ancestor), options())
                .unwrap()
        };
        scene
            .set_shape_mask_effect(
                node,
                EffectId(7),
                &[1, 2, 3, 4],
                &[],
                ShapeMaskEffectConfig::default(),
            )
            .unwrap();
        let text = if should_preserve_glyphs {
            scene
                .add_text(Glyphs::new(&[10, 11]), Some(node), options())
                .unwrap()
        } else {
            node
        };
        let glyphs = glyph_ids(&scene, text);
        scene
            .set_shape_mask_effect(
                ancestor,
                EffectId(8),
                &[1, 2, 3, 4],
                &[],
                ShapeMaskEffectConfig::new().outset(f32::MAX),
            )
            .unwrap();
        let mut surface = surface();
        scene.render(&mut surface).unwrap();

        let result = scene.replace_with_clipping_rect(
            node,
            [(0.0, 0.0), (24.0, 24.0)],
            None::<TransformInstance>,
            true,
        );

        if should_preserve_glyphs {
            assert!(
                matches!(
                    &result,
                    Err(DrawCommandError::Scene(SceneError::InvalidShapeMaskEffectBounds(id))) if *id == glyphs[0]
                ),
                "{result:?}"
            );
            assert!(matches!(
                scene.state.draw_tree.get(node.0),
                Some(DrawTreeNode::Group(_))
            ));
            assert_eq!(glyph_ids(&scene, text), glyphs);
            for glyph_id in glyphs {
                assert_eq!(
                    scene.state.shape_mask_effects[&glyph_id.0].effect_id,
                    EffectId(7)
                );
            }
            assert!(scene.dirty_bounds.is_none());
        } else {
            assert_eq!(result.unwrap(), node);
            assert!(matches!(
                scene.state.draw_tree.get(node.0),
                Some(DrawTreeNode::ClipRect(_))
            ));
            assert!(scene.state.draw_tree.children(node.0).is_empty());
            assert!(!scene.state.has_text_glyphs());
            assert!(scene.backend.registered_shapes.is_empty());
        }
        scene.render(&mut surface).unwrap();
        assert_eq!(surface.resource().shape_masks, 0);
        let damage = Some(UnsignedPhysicalRect::from_size(
            scene.state.viewport().physical_size.into(),
        ));
        let planned_masks = scene
            .planner
            .plan(&scene.state, 4096, damage)
            .filter(|command| matches!(command.operation, RenderOperation::DrawShapeMask(_)))
            .count();
        assert_eq!(planned_masks, if should_preserve_glyphs { 2 } else { 0 });
    }
}

#[test]
fn text_replacement_removes_previous_subtrees_and_their_effects() {
    for config in [
        EffectConfig::Subtree(SubtreeEffectConfig::default()),
        EffectConfig::Backdrop(BackdropEffectConfig::default()),
        EffectConfig::ShapeMask(ShapeMaskEffectConfig::default()),
    ] {
        for kind in [
            ReplacedNodeKind::Shape,
            ReplacedNodeKind::ClipRect,
            ReplacedNodeKind::Group,
        ] {
            let mut scene = scene();
            scene.backend.texture_input_counts = &[
                (EffectId(8), 3),
                (EffectId(9), 2),
                (EffectId(10), 2),
                (EffectId(11), 1),
                (EffectId(12), 3),
            ];
            let ancestor = scene.add_group(None, Default::default()).unwrap();
            scene
                .set_effect(
                    ancestor,
                    EffectId(8),
                    &[1, 2, 3, 4],
                    &[TextureId(8), TextureId(80), TextureId(8)],
                    config,
                )
                .unwrap();
            let bounds = [(0.0, 0.0), (24.0, 24.0)];
            let node = match kind {
                ReplacedNodeKind::Shape => scene
                    .add_shape(Shape::rect(bounds), Some(ancestor), None, options())
                    .unwrap(),
                ReplacedNodeKind::ClipRect => scene
                    .add_clipping_rect(bounds, Some(ancestor), None::<TransformInstance>, true)
                    .unwrap(),
                ReplacedNodeKind::Group => {
                    scene.add_group(Some(ancestor), Default::default()).unwrap()
                }
            };
            let has_own_effect = !matches!(kind, ReplacedNodeKind::ClipRect);
            if has_own_effect {
                scene
                    .set_effect(
                        node,
                        EffectId(9),
                        &[1, 2, 3, 4],
                        &[TextureId(9), TextureId(90)],
                        config,
                    )
                    .unwrap();
            }
            let group = scene.add_group(Some(node), Default::default()).unwrap();
            scene
                .set_effect(
                    group,
                    EffectId(10),
                    &[1, 2, 3, 4],
                    &[TextureId(10), TextureId(20)],
                    config,
                )
                .unwrap();
            let child = scene
                .add_shape(Shape::rect(bounds), Some(group), None, options())
                .unwrap();
            scene
                .set_effect(child, EffectId(11), &[1, 2, 3, 4], &[TextureId(11)], config)
                .unwrap();
            let nested_text = scene
                .add_text(Glyphs::new(&[10]), Some(group), options())
                .unwrap();
            let mut removed_ids = vec![group, child, nested_text];
            removed_ids.extend(glyph_ids(&scene, nested_text));
            let previous_children = scene.state.draw_tree.children(node.0).to_vec();
            let registered_shapes = scene.backend.registered_shapes.clone();
            let mut surface = surface();
            scene.render(&mut surface).unwrap();

            scene.backend.registration_failure = Some(NodeId(scene.state.next_node_id() + 1));
            assert!(scene
                .replace_with_text(node, Glyphs::new(&[20, 21]), options())
                .is_err());
            assert_eq!(scene.state.draw_tree.children(node.0), previous_children);
            assert_eq!(scene.backend.registered_shapes, registered_shapes);
            assert!(removed_ids
                .iter()
                .all(|&id| scene.state.draw_tree.get(id.0).is_some()));
            if has_own_effect {
                let effect = scene.state.node_effects(node.0).get(config.kind()).unwrap();
                assert_eq!(effect.instance.effect_id, EffectId(9));
                assert_eq!(
                    scene.effect_texture_ids(&effect),
                    [TextureId(9), TextureId(90)]
                );
            }
            assert!(scene.dirty_bounds.is_none());
            scene.backend.registration_failure = None;
            assert_eq!(
                scene
                    .replace_with_text(node, Glyphs::new(&[20, 21]), options())
                    .unwrap(),
                node
            );

            let glyphs = glyph_ids(&scene, node);
            assert_eq!(
                scene.state.draw_tree.parent_index_unchecked(node.0),
                Some(ancestor.0)
            );
            assert!(scene
                .state
                .draw_tree
                .children(node.0)
                .iter()
                .copied()
                .map(NodeId)
                .eq(glyphs.iter().copied()));
            assert_eq!(glyphs.len(), 2);
            for id in removed_ids {
                assert!(scene.state.draw_tree.get(id.0).is_none());
                assert!(!scene.backend.registered_shapes.contains(&id));
                assert!(!scene.state.is_text_glyph(id.0));
                assert!(!scene.state.content_captures.contains_key(&id.0));
                assert!(!scene.state.backdrop_effects.contains_key(&id.0));
                assert!(!scene.state.shape_mask_effects.contains_key(&id.0));
            }
            assert!(scene
                .state
                .node_effects(node.0)
                .get(config.kind())
                .is_none());
            for &id in &glyphs {
                let effect = scene.state.node_effects(id.0).get(config.kind()).unwrap();
                assert_eq!(
                    (effect.instance.effect_id, effect.source_group_id),
                    (EffectId(8), Some(ancestor.0))
                );
                assert_eq!(
                    scene.effect_texture_ids(&effect),
                    [TextureId(8), TextureId(80), TextureId(8)]
                );
            }
            scene.render(&mut surface).unwrap();
            assert_eq!(surface.resource().draws, glyphs);
            scene
                .set_effect(
                    node,
                    EffectId(12),
                    &[1, 2, 3, 4],
                    &[TextureId(12), TextureId(21), TextureId(12)],
                    config,
                )
                .unwrap();
            scene.render(&mut surface).unwrap();
            assert_eq!(surface.resource().effects, [EffectId(12), EffectId(12)]);

            scene.backend.registration_failure = Some(NodeId(scene.state.next_node_id()));
            assert!(scene
                .replace_with_text(node, Glyphs::new(&[22]), options())
                .is_err());
            assert_eq!(glyph_ids(&scene, node), glyphs);
            for &id in &glyphs {
                let effect = scene.state.node_effects(id.0).get(config.kind()).unwrap();
                assert_eq!(
                    scene.effect_texture_ids(&effect),
                    [TextureId(12), TextureId(21), TextureId(12)]
                );
            }
            assert!(scene.dirty_bounds.is_none());
            scene.backend.registration_failure = None;
            scene
                .replace_with_text(node, Glyphs::new(&[22]), options())
                .unwrap();
            assert!(glyphs
                .iter()
                .all(|&id| scene.state.draw_tree.get(id.0).is_none()));
            scene.render(&mut surface).unwrap();
            assert_eq!(surface.resource().effects, [EffectId(8)]);
            assert!(scene
                .state
                .node_effects(node.0)
                .get(config.kind())
                .is_none());
            let glyph = glyph_ids(&scene, node)[0];
            let effect = scene
                .state
                .node_effects(glyph.0)
                .get(config.kind())
                .unwrap();
            assert_eq!(
                scene.effect_texture_ids(&effect),
                [TextureId(8), TextureId(80), TextureId(8)]
            );
            scene
                .replace_with_text(node, Glyphs::new(&[]), options())
                .unwrap();
            assert!(scene.state.draw_tree.children(node.0).is_empty());
            assert!(scene.backend.registered_shapes.is_empty());
            assert!(!scene.state.has_text_glyphs());
            scene.render(&mut surface).unwrap();
            assert!(surface.resource().draws.is_empty());
            assert!(surface.resource().effects.is_empty());
        }
    }
}

#[test]
fn discarded_children_do_not_restrict_text_effect_bounds() {
    for is_text_empty in [false, true] {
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
        let node = scene
            .add_shape(
                Shape::rect([(0.0, 0.0), (16.0, 16.0)]),
                Some(ancestor),
                None,
                options(),
            )
            .unwrap();
        let child = scene
            .add_shape(
                Shape::rect([(0.0, 0.0), (f32::MAX, f32::MAX)]),
                Some(node),
                None,
                options(),
            )
            .unwrap();
        let keys: &[u64] = if is_text_empty { &[] } else { &[10] };

        scene
            .replace_with_text(node, Glyphs::new(keys), options())
            .unwrap();

        assert!(scene.state.draw_tree.get(child.0).is_none());
        let glyphs = glyph_ids(&scene, node);
        assert!(scene
            .state
            .draw_tree
            .children(node.0)
            .iter()
            .copied()
            .map(NodeId)
            .eq(glyphs.iter().copied()));
        assert_eq!(glyphs.len(), keys.len());
        for id in glyphs {
            assert_eq!(scene.state.shape_mask_effects[&id.0].effect_id, EffectId(7));
        }
        let mut surface = surface();
        scene.render(&mut surface).unwrap();
        assert_eq!(surface.resource().effects, vec![EffectId(7); keys.len()]);
    }
}
