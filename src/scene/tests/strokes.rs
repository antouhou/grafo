use super::{attach_effects, scene, surface, DrawCommandError};
use crate::commands::{RenderOperation, ShapeDrawId};
use crate::core::{
    Bundle, BundleKey, Color, DrawMode, EffectId, Fill, GeometryId, GlyphContent, PaintOptions,
    PositionedGlyph, Shape, ShapeDrawOptions, ShapeKey, StrokeGeometryOptions, TextSource,
    TransformInstance,
};
use crate::scene_state::SceneError;
use std::sync::Arc;

struct EmptyText;

impl TextSource for EmptyText {
    type GlyphKey = u64;

    fn next_glyph(&mut self) -> Option<PositionedGlyph<u64>> {
        None
    }

    fn glyph_content(&mut self, _: &u64) -> Option<GlyphContent<'_>> {
        None
    }
}

fn stroke_options() -> ShapeDrawOptions {
    ShapeDrawOptions::new()
        .draw_mode(DrawMode::Stroke)
        .color(Color::BLACK)
}

#[test]
fn replacing_paint_preserves_stroke_geometry() {
    let mut scene = scene();
    let shape =
        Shape::rect([(4.0, 4.0), (28.0, 28.0)]).with_stroke(StrokeGeometryOptions::new(4.0));
    let options = stroke_options().paint(PaintOptions::new().color(Color::WHITE));
    let stroke = scene.add_shape(shape, None, None, options).unwrap();
    let instance = scene.state.shape(stroke.0).unwrap();

    assert_eq!(instance.local_bounds(), [(2.0, 2.0), (30.0, 30.0)]);
    assert!(matches!(instance.fill, Some(Fill::Solid(color)) if color == Color::WHITE));
}

#[test]
fn cached_fill_and_stroke_draws_share_meshes_and_keep_effects_independent() {
    let mut scene = scene();
    scene
        .load_shape(
            Shape::rect([(4.0, 4.0), (28.0, 28.0)]).with_stroke(StrokeGeometryOptions::new(4.0)),
            ShapeKey(1),
            Some(GeometryId(1)),
        )
        .unwrap();
    let fill = scene
        .add_cached_shape(
            ShapeKey(1),
            None,
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    let stroke = scene
        .add_cached_shape(ShapeKey(1), None, stroke_options())
        .unwrap();
    let fill_instance = scene.state.shape(fill.0).unwrap();
    let stroke_instance = scene.state.shape(stroke.0).unwrap();
    assert_eq!(fill_instance.draw_mode, DrawMode::Fill);
    assert_eq!(stroke_instance.local_bounds(), [(2.0, 2.0), (30.0, 30.0)]);
    assert!(Arc::ptr_eq(
        &fill_instance.cached_shape.fill_tessellation,
        &stroke_instance.cached_shape.fill_tessellation,
    ));
    assert!(Arc::ptr_eq(
        stroke_instance.tessellation().unwrap(),
        &fill_instance
            .cached_shape
            .stroke_tessellation
            .as_ref()
            .unwrap()
            .base_lod_tessellation,
    ));
    attach_effects(&mut scene, stroke);
    assert_eq!(
        scene
            .state
            .shape_mask_effect(stroke.0)
            .unwrap()
            .bounds
            .local_bounds,
        [(1.0, 1.0), (31.0, 31.0)],
    );
    assert!(!scene.state.content_captures.contains_key(&fill.0));
    assert!(!scene.state.backdrop_effects.contains_key(&fill.0));
    assert!(!scene.state.shape_mask_effects.contains_key(&fill.0));

    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    assert_eq!(surface.resource().draws, [fill, stroke]);
    assert_eq!(surface.resource().shape_masks, 1);
    for effect in [EffectId(7), EffectId(8), EffectId(9)] {
        assert!(surface.resource().effects.contains(&effect));
    }
}

#[test]
fn open_strokes_are_scheduled_when_only_their_width_intersects_damage() {
    let mut scene = scene();
    let stroke = scene
        .add_shape(
            Shape::builder()
                .begin((-2.0, 4.0))
                .line_to((-2.0, 28.0))
                .end()
                .build()
                .with_stroke(StrokeGeometryOptions::new(8.0)),
            None,
            None,
            stroke_options(),
        )
        .unwrap();
    assert!(scene
        .state
        .shape(stroke.0)
        .unwrap()
        .cached_shape
        .fill_vertex_buffers()
        .indices
        .is_empty());
    let commands: Vec<_> = scene
        .planner
        .plan(&scene.state, 4096, scene.dirty_bounds)
        .collect();
    assert!(commands.iter().any(|command| {
        matches!(command.operation, RenderOperation::DrawShape(draw) if draw.id == ShapeDrawId(stroke.0))
    }));
}

#[test]
fn stroke_parents_are_rejected_by_every_insertion_api() {
    let mut scene = scene();
    let shape =
        Shape::rect([(4.0, 4.0), (28.0, 28.0)]).with_stroke(StrokeGeometryOptions::new(4.0));
    scene.load_shape(&shape, ShapeKey(1), None).unwrap();
    let stroke = scene
        .add_cached_shape(ShapeKey(1), None, stroke_options())
        .unwrap();
    let next_id = scene.state.next_node_id();
    let dirty = scene.dirty_bounds;
    let parent = Some(stroke);
    for result in [
        scene.add_shape(&shape, parent, None, ShapeDrawOptions::new()),
        scene.add_cached_shape(ShapeKey(1), parent, ShapeDrawOptions::new()),
        scene.add_clipping_rect(
            [(0.0, 0.0), (16.0, 16.0)],
            parent,
            None::<TransformInstance>,
            true,
        ),
        scene.add_text(EmptyText, parent, Default::default()),
        scene.add_cached_bundle(BundleKey(1), parent, Default::default()),
    ] {
        assert!(
            matches!(result, Err(DrawCommandError::Scene(SceneError::StrokeDrawMustBeLeaf(id))) if id == stroke)
        );
    }
    assert_eq!(scene.state.next_node_id(), next_id);
    assert_eq!(scene.backend.registered_shapes, [stroke]);
    assert!(scene.state.draw_tree.children(stroke.0).is_empty());
    assert_eq!(scene.dirty_bounds, dirty);
}

#[test]
fn stroke_replacement_preserves_non_leaf_nodes_on_rejection() {
    for is_clip in [false, true] {
        for is_cached in [false, true] {
            let mut scene = scene();
            let shape = Shape::rect([(4.0, 4.0), (28.0, 28.0)])
                .with_stroke(StrokeGeometryOptions::new(4.0));
            scene.load_shape(&shape, ShapeKey(1), None).unwrap();
            let parent = if is_clip {
                scene
                    .add_clipping_rect(
                        [(0.0, 0.0), (32.0, 32.0)],
                        None,
                        None::<TransformInstance>,
                        true,
                    )
                    .unwrap()
            } else {
                scene
                    .add_cached_shape(ShapeKey(1), None, ShapeDrawOptions::new())
                    .unwrap()
            };
            let child = scene
                .add_cached_shape(ShapeKey(1), Some(parent), ShapeDrawOptions::new())
                .unwrap();
            let registered = scene.backend.registered_shapes.clone();
            let dirty = scene.dirty_bounds;
            scene.backend.should_fail = true;
            let result = if is_cached {
                scene.replace_with_cached_shape(parent, ShapeKey(1), stroke_options())
            } else {
                scene.replace_with_shape(parent, &shape, None, stroke_options())
            };
            assert!(
                matches!(result, Err(DrawCommandError::Scene(SceneError::StrokeDrawMustBeLeaf(id))) if id == parent)
            );
            assert!(!scene
                .state
                .draw_tree
                .get(parent.0)
                .unwrap()
                .is_stroke_draw());
            assert_eq!(scene.state.draw_tree.children(parent.0), &[child.0]);
            assert_eq!(scene.backend.registered_shapes, registered);
            assert_eq!(scene.dirty_bounds, dirty);
        }
    }
}

#[test]
fn missing_stroke_geometry_rejects_insertion_and_preserves_the_replaced_shape() {
    let mut scene = scene();
    let shape = Shape::rect([(4.0, 4.0), (28.0, 28.0)]);
    let key = ShapeKey(1);
    scene.load_shape(&shape, key, None).unwrap();
    let fill = scene
        .add_cached_shape(key, None, ShapeDrawOptions::new().color(Color::WHITE))
        .unwrap();
    scene.render(&mut surface()).unwrap();
    let next_id = scene.state.next_node_id();
    scene.backend.should_fail = true;

    for error in [
        scene
            .add_shape(&shape, None, None, stroke_options())
            .unwrap_err(),
        scene
            .add_cached_shape(key, None, stroke_options())
            .unwrap_err(),
        scene
            .replace_with_shape(fill, &shape, None, stroke_options())
            .unwrap_err(),
        scene
            .replace_with_cached_shape(fill, key, stroke_options())
            .unwrap_err(),
    ] {
        assert!(
            matches!(
                error,
                DrawCommandError::Scene(SceneError::MissingStrokeGeometry)
            ),
            "{error:?}"
        );
    }
    assert_eq!(scene.state.next_node_id(), next_id);
    assert_eq!(
        scene.state.shape(fill.0).unwrap().draw_mode(),
        DrawMode::Fill
    );
    assert_eq!(scene.backend.registered_shapes, [fill]);
    assert!(scene.dirty_bounds.is_none());
}

#[test]
fn zero_width_and_empty_strokes_do_not_schedule_fill_draws() {
    for shape in [
        Shape::rect([(4.0, 4.0), (28.0, 28.0)]).with_stroke(StrokeGeometryOptions::new(0.0)),
        Shape::builder()
            .build()
            .with_stroke(StrokeGeometryOptions::new(1.0)),
    ] {
        let mut scene = scene();
        scene.load_shape(&shape, ShapeKey(1), None).unwrap();
        scene
            .add_cached_shape(ShapeKey(1), None, stroke_options())
            .unwrap();
        scene
            .add_shape(shape, None, None, stroke_options())
            .unwrap();
        let mut surface = surface();
        scene.render(&mut surface).unwrap();
        assert!(surface.resource().draws.is_empty());
    }
}

#[test]
fn top_level_draws_after_a_stroke_remain_independent_and_in_order() {
    let mut scene = scene();
    let shape =
        Shape::rect([(4.0, 4.0), (28.0, 28.0)]).with_stroke(StrokeGeometryOptions::new(4.0));
    scene.load_shape(&shape, ShapeKey(1), None).unwrap();
    let stroke = scene
        .add_cached_shape(ShapeKey(1), None, stroke_options())
        .unwrap();
    let fill = scene
        .add_shape(
            &shape,
            None,
            None,
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    let cached = scene
        .add_cached_shape(ShapeKey(1), None, stroke_options())
        .unwrap();
    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    assert_eq!(surface.resource().draws, [stroke, fill, cached]);

    let mut removed = Vec::new();
    scene.remove_subtrees([stroke], |id| removed.push(id));
    assert_eq!(removed, [stroke]);
    scene.render(&mut surface).unwrap();
    assert_eq!(surface.resource().draws, [fill, cached]);
}

#[test]
fn a_top_level_clip_only_affects_explicit_children() {
    let mut scene = scene();
    let clip = scene
        .add_clipping_rect(
            [(0.0, 0.0), (4.0, 4.0)],
            None,
            None::<TransformInstance>,
            true,
        )
        .unwrap();
    let shape = Shape::rect([(2.0, 2.0), (20.0, 20.0)]);
    let options = ShapeDrawOptions::new().color(Color::WHITE);
    let child = scene
        .add_shape(&shape, Some(clip), None, options.clone())
        .unwrap();
    let text = scene.add_text(EmptyText, None, Default::default()).unwrap();
    scene
        .load_bundle(Bundle::new((4.0, 4.0)), BundleKey(1))
        .unwrap();
    let bundle = scene
        .add_cached_bundle(BundleKey(1), None, Default::default())
        .unwrap();
    let sibling = scene.add_shape(&shape, None, None, options).unwrap();
    assert_eq!(
        scene.state.draw_tree.children(0),
        [clip.0, text.0, bundle.0, sibling.0]
    );
    let draws: Vec<_> = scene
        .planner
        .plan(&scene.state, 4096, scene.dirty_bounds)
        .filter_map(|command| match command.operation {
            RenderOperation::DrawShape(draw) if draw.id.0 == child.0 || draw.id.0 == sibling.0 => {
                Some((draw.id.0, command.clip.scissor.max.x))
            }
            _ => None,
        })
        .collect();
    assert_eq!(draws, [(child.0, 4), (sibling.0, 32)]);

    scene.remove_subtrees([clip], |_| {});
    assert_eq!(
        scene.state.draw_tree.children(0),
        [text.0, bundle.0, sibling.0]
    );
}
