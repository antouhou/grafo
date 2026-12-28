use super::{
    path_with_nan_positions, queue_shape, scene, surface, DrawCommandError, Scene, TestBackend,
    TestBackendError,
};
use crate::core::vertex::InstanceTransform;
use crate::core::{
    BackdropCaptureArea, BackdropEffectConfig, EffectArguments, EffectId, EffectInput,
    EffectInputSource, EffectPass, GeometryId, LineJoin, NodeId, Shape, ShapeDrawOptions, ShapeKey,
    StrokeGeometryError, StrokeGeometryOptions, SubtreeEffectConfig, UnsignedPhysicalRect,
};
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
            EffectArguments::new(EffectId(8)).params(&[1, 2, 3, 4]),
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
            EffectArguments::new(BACKDROP_EFFECT_ID).params(&[1, 2, 3, 4]),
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
    let effect = scene.state.content_captures[&first.0].effect.unwrap();
    assert_eq!(
        scene
            .state
            .effect_parameters_storage
            .get(effect.parameters)
            .bytes,
        [1, 2, 3, 4]
    );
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
            EffectArguments::new(EffectId(7)).params(&[1, 2, 3, 4]),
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
