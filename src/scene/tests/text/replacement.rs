use super::{glyph_ids, options, scene, surface, Glyphs, Scene, TestBackend};
use crate::core::{
    Bundle, BundleDrawOptions, BundleKey, ClipRectOptions, Color, DrawMode, EffectArguments,
    EffectId, GeometryKey, NodeId, Shape, ShapeDrawOptions, StrokeGeometryOptions,
    SubtreeEffectConfig,
};
use crate::scene::tests::path_with_nan_positions;
use crate::scene::DrawCommandError;
use crate::scene_state::types::DrawTreeNode;
use crate::scene_state::{SceneError, SceneStateContext};
use std::sync::Arc;

#[test]
fn text_and_bundle_roots_reject_all_public_insertions() {
    let mut scene = scene();
    let bounds = [(0.0, 0.0), (4.0, 4.0)];
    let shape = Shape::rect(bounds);
    let mut bundle = Bundle::new((4.0, 4.0));
    bundle
        .add_shape(shape.clone(), bundle.root(), None, ShapeDrawOptions::new())
        .unwrap();
    scene.load_bundle(bundle, BundleKey(1)).unwrap();
    scene.load_geometry(&shape, GeometryKey(1)).unwrap();
    let root = scene
        .add_cached_bundle(BundleKey(1), None, options())
        .unwrap();
    let empty_text = scene
        .add_text(Glyphs::new(&[]), None, Default::default())
        .unwrap();
    let text = scene.add_text(Glyphs::new(&[10]), None, options()).unwrap();
    scene.render(&mut surface()).unwrap();
    let registered = scene.backend.registered_shapes.clone();
    let next_id = scene.state.next_node_id();
    for id in [root, empty_text, text] {
        let parent = Some(id);
        let mut source = Glyphs::new(&[10]);
        for result in [
            scene.add_shape(GeometryKey(1), parent, ShapeDrawOptions::new()),
            scene.add_clipping_rect(bounds, parent, ClipRectOptions::new()),
            scene.add_text(&mut source, parent, options()),
            scene.add_cached_bundle(BundleKey(1), parent, options()),
        ] {
            assert!(
                matches!(result, Err(DrawCommandError::Scene(SceneError::UnsupportedNodeOperation(node, _))) if node == id),
                "{result:?}"
            );
        }
        assert_eq!(source.cursor, 0);
        assert_eq!(scene.state.next_node_id(), next_id);
        assert_eq!(scene.backend.registered_shapes, registered);
        assert!(scene.dirty_bounds.is_none());
    }
}

#[test]
fn empty_text_replaces_a_bundle_and_preserves_its_root() {
    let mut scene = scene();
    let mut bundle = Bundle::new((4.0, 4.0));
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
    scene
        .replace_with_text(bundle_root, Glyphs::new(&[]), options())
        .unwrap();
    assert!(matches!(
        scene.state.draw_tree.get(bundle_root.0),
        Some(DrawTreeNode::CachedShape(_))
    ));
    assert!(scene.state.draw_tree.children(bundle_root.0).is_empty());
    assert_eq!(scene.backend.registered_shapes, [bundle_root]);
}

#[test]
fn stroke_to_text_replacement_commits_glyphs_or_preserves_the_stroke() {
    for should_fail in [false, true] {
        let mut scene = scene();
        let stroke = scene
            .add_test_shape(
                Shape::rect([(2.0, 2.0), (20.0, 20.0)])
                    .with_stroke(StrokeGeometryOptions::new(4.0)),
                None,
                ShapeDrawOptions::new()
                    .draw_mode(DrawMode::Stroke)
                    .color(Color::BLACK),
            )
            .unwrap();
        scene
            .set_subtree_effect(
                stroke,
                EffectArguments::new(EffectId(8)).params(&[1, 2, 3, 4]),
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
            assert!(scene.get_node(stroke).unwrap().shape().is_some());
            assert!(scene.get_node(stroke).unwrap().text().is_none());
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
            result.unwrap();
            assert!(matches!(
                scene.state.draw_tree.get(stroke.0),
                Some(DrawTreeNode::CachedShape(_))
            ));
            let glyphs = glyph_ids(&scene, stroke);
            assert_eq!(glyphs.len(), 2);
            assert!(scene.get_node(stroke).unwrap().bundle().is_none());
            assert!(scene.get_node(stroke).unwrap().text().is_some());
            scene.render(&mut surface).unwrap();
            assert_eq!(surface.resource().draws, glyphs);
            assert!(scene.backend.registered_shapes.contains(&stroke));
            assert!(!scene.state.content_captures.contains_key(&stroke.0));
            assert!(surface.resource().effects.is_empty());
        }
    }
}

#[test]
fn text_to_stroke_replacement_discards_glyphs_after_registration() {
    for is_cached in [false, true] {
        let mut scene = scene();
        let mut target = surface();
        let shape =
            Shape::rect([(4.0, 4.0), (28.0, 28.0)]).with_stroke(StrokeGeometryOptions::new(4.0));
        scene.load_geometry(&shape, GeometryKey(1)).unwrap();
        let text = scene
            .add_text(Glyphs::new(&[10, 11]), None, options())
            .unwrap();
        scene
            .set_subtree_effect(
                text,
                EffectArguments::new(EffectId(8)).params(&[1, 2, 3, 4]),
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
        scene.render(&mut target).unwrap();
        let replace = |scene: &mut Scene<TestBackend>| {
            if is_cached {
                scene.replace_with_shape(
                    text,
                    GeometryKey(1),
                    ShapeDrawOptions::new()
                        .color(Color::BLACK)
                        .draw_mode(DrawMode::Stroke),
                )
            } else {
                scene.replace_test_shape(
                    text,
                    &shape,
                    ShapeDrawOptions::new()
                        .color(Color::BLACK)
                        .draw_mode(DrawMode::Stroke),
                )
            }
        };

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
            .filter(|id| **id != text)
            .map(|id| id.0)
            .eq(glyphs.iter().copied()));
        assert!(glyphs.iter().all(|&id| scene.state.is_text_glyph(id)));
        assert!(scene.dirty_bounds.is_none());
        assert_eq!(
            scene.state.content_captures[&text.0]
                .effect
                .unwrap()
                .effect_id,
            EffectId(8)
        );

        scene.backend.registration_failure = None;
        replace(&mut scene).unwrap();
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
    assert_eq!(scene.backend.registered_shapes, [text, previous_glyphs[0]]);
    assert!(scene.dirty_bounds.is_none());
}

#[test]
fn text_queued_after_a_shared_clip_grows_includes_newly_visible_glyphs() {
    let context = SceneStateContext::default();
    let mut loader = Scene::from_parts(TestBackend::default(), context.clone());
    let mut scene = Scene::from_parts(TestBackend::default(), context);
    let panel = GeometryKey(1);
    loader
        .load_geometry(Shape::rect([(0.0, 0.0), (8.0, 8.0)]), panel)
        .unwrap();
    let outer = scene
        .add_clipping_rect([(0.0, 0.0), (24.0, 24.0)], None, ClipRectOptions::new())
        .unwrap();
    let parent = scene
        .add_shape(panel, Some(outer), ShapeDrawOptions::new())
        .unwrap();
    let mut original = Glyphs::new(&[10]);
    let text = scene
        .add_text(&mut original, Some(parent), options())
        .unwrap();
    assert_eq!(original.visible_bounds.unwrap().max.x, 9.0);

    loader
        .load_geometry(Shape::rect([(0.0, 0.0), (20.0, 20.0)]), panel)
        .unwrap();
    let mut replacement = Glyphs::new(&[10, 11]);
    scene
        .replace_with_text(text, &mut replacement, options())
        .unwrap();
    assert_eq!(replacement.visible_bounds.unwrap().max.x, 25.0);
    scene.render(&mut surface()).unwrap();
    let mut added = Glyphs::new(&[10]);
    scene.add_text(&mut added, Some(parent), options()).unwrap();
    assert_eq!(added.visible_bounds.unwrap().max.x, 21.0);
}
