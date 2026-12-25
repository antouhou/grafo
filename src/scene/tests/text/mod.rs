use super::{queue_shape, scene, surface, Scene, TestBackend};
use crate::commands::RenderOperation;
use crate::core::UnsignedPhysicalRect;
use crate::core::{
    BackdropEffectConfig, Color, EffectId, GlyphContent, MathRect, NodeId, PositionedGlyph, Shape,
    ShapeDrawOptions, ShapeKey, ShapeMaskEffectConfig, SubtreeEffectConfig, TextSource,
    TransformInstance,
};
use crate::scene::draw_commands::{DrawCommand, NodeTarget};
use crate::scene_state::effects::EffectConfig;
use crate::scene_state::types::DrawTreeNode;
use crate::scene_state::SceneStateContext;
use lyon::path::{Path, PathEvent};
use std::sync::Arc;

mod bitmap;
mod cache;
mod colr;
mod paint;
mod replacement;

struct Glyphs {
    glyphs: Vec<PositionedGlyph<u64>>,
    events: Vec<PathEvent>,
    outline_override: Option<(u64, Vec<PathEvent>)>,
    cursor: usize,
    extractions: Vec<u64>,
    visible_bounds: Option<MathRect>,
}

impl Glyphs {
    fn new(keys: &[u64]) -> Self {
        let mut path_builder = Path::builder();
        path_builder.begin((0.0, 0.0).into());
        path_builder.line_to((4.0, 0.0).into());
        path_builder.line_to((4.0, 6.0).into());
        path_builder.line_to((0.0, 6.0).into());
        path_builder.close();
        let path = path_builder.build();
        Self {
            glyphs: keys
                .iter()
                .enumerate()
                .map(|(index, &key)| PositionedGlyph {
                    key,
                    position: (index as f32 * 6.0, 2.0),
                })
                .collect(),
            events: path.iter().collect(),
            outline_override: None,
            cursor: 0,
            extractions: Vec::new(),
            visible_bounds: None,
        }
    }
}

impl TextSource for Glyphs {
    type GlyphKey = u64;

    fn set_visible_bounds(&mut self, bounds: Option<MathRect>) {
        self.visible_bounds = bounds;
    }

    fn next_glyph(&mut self) -> Option<PositionedGlyph<u64>> {
        let glyph = self.glyphs.get(self.cursor).copied()?;
        self.cursor += 1;
        Some(glyph)
    }

    fn glyph_content(&mut self, key: &u64) -> Option<GlyphContent<'_>> {
        self.extractions.push(*key);
        let events = match &self.outline_override {
            Some((override_key, events)) if key == override_key => events,
            _ => &self.events,
        };
        (*key != 0).then_some(GlyphContent::Outline(events))
    }
}

fn options() -> ShapeDrawOptions {
    ShapeDrawOptions::new().color(Color::BLACK)
}

fn glyph_ids(scene: &Scene<TestBackend>, group: NodeId) -> Vec<NodeId> {
    scene
        .state
        .draw_tree
        .children(group.0)
        .iter()
        .copied()
        .filter(|&id| scene.state.is_text_glyph(id))
        .map(NodeId)
        .collect()
}

fn planned_effect_ids(scene: &mut Scene<TestBackend>) -> Vec<EffectId> {
    let damage = Some(UnsignedPhysicalRect::from_size(
        scene.state.viewport().physical_size.into(),
    ));
    scene
        .planner
        .plan(&scene.state, 4096, damage)
        .filter_map(|command| match command.operation {
            RenderOperation::ApplyEffect(effect) => Some(effect.effect_id),
            _ => None,
        })
        .collect()
}

#[test]
fn combined_text_effects_draw_each_glyph_once() {
    let glyph_counts = [16, 32, 64, 128];
    let mut command_counts = Vec::new();
    let mut draw_counts = Vec::new();
    for glyph_count in glyph_counts {
        let mut scene = scene();
        scene.resize((4096, 32));
        let keys = vec![10; glyph_count];
        let text = scene.add_text(Glyphs::new(&keys), None, options()).unwrap();
        scene
            .set_subtree_effect(
                text,
                EffectId(8),
                &[1, 2, 3, 4],
                &[],
                SubtreeEffectConfig::default(),
            )
            .unwrap();
        scene
            .set_backdrop_effect(
                text,
                EffectId(9),
                &[1, 2, 3, 4],
                &[],
                BackdropEffectConfig::default(),
            )
            .unwrap();
        let commands: Vec<_> = scene
            .planner
            .plan(
                &scene.state,
                4096,
                Some(UnsignedPhysicalRect::from_size(
                    scene.state.viewport().physical_size.into(),
                )),
            )
            .collect();
        command_counts.push(commands.len());
        draw_counts.push(
            commands
                .iter()
                .filter(|command| matches!(command.operation, RenderOperation::DrawShape(_)))
                .count(),
        );
    }
    assert_eq!(draw_counts, glyph_counts, "commands {command_counts:?}");
    assert!(
        command_counts
            .windows(2)
            .all(|counts| counts[1] <= counts[0] * 2 + 2),
        "commands {command_counts:?}"
    );
}

#[test]
fn text_replacement_removes_explicit_effects_and_inherits_ancestor_effects() {
    for config in [
        EffectConfig::Subtree(SubtreeEffectConfig::default()),
        EffectConfig::Backdrop(BackdropEffectConfig::default()),
        EffectConfig::ShapeMask(ShapeMaskEffectConfig::default()),
    ] {
        for (has_explicit_effect, is_initially_empty) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let mut scene = scene();
            let parent = scene.add_group(None, Default::default()).unwrap();
            scene
                .set_effect(parent, EffectId(8), &[1, 2, 3, 4], &[], config)
                .unwrap();
            let child = scene
                .add_shape(
                    Shape::rect([(0.0, 0.0), (16.0, 16.0)]),
                    Some(parent),
                    None,
                    options(),
                )
                .unwrap();
            if has_explicit_effect {
                scene
                    .set_effect(child, EffectId(9), &[1, 2, 3, 4], &[], config)
                    .unwrap();
            }
            let glyph_keys: &[u64] = if is_initially_empty { &[] } else { &[10, 11] };
            scene
                .replace_with_text(child, Glyphs::new(glyph_keys), options())
                .unwrap();
            let mut surface = surface();
            scene.render(&mut surface).unwrap();

            scene
                .set_effect(parent, EffectId(10), &[1, 2, 3, 4], &[], config)
                .unwrap();
            if is_initially_empty {
                scene
                    .replace_with_text(child, Glyphs::new(&[10, 11]), options())
                    .unwrap();
            }
            scene.render(&mut surface).unwrap();
            assert_eq!(
                surface.resource().effects,
                [EffectId(10); 2],
                "{config:?}, explicit effect: {has_explicit_effect}, initially empty: {is_initially_empty}"
            );
            assert_eq!(planned_effect_ids(&mut scene), [EffectId(10); 2]);

            scene
                .replace_with_text(child, Glyphs::new(&[10, 11]), options())
                .unwrap();
            scene.render(&mut surface).unwrap();
            assert_eq!(surface.resource().effects, [EffectId(10); 2]);
            match config {
                EffectConfig::Subtree(_) => scene.remove_subtree_effect(parent),
                EffectConfig::Backdrop(_) => scene.remove_backdrop_effect(parent),
                EffectConfig::ShapeMask(_) => scene.remove_shape_mask_effect(parent),
            }
            scene.render(&mut surface).unwrap();
            assert!(surface.resource().effects.is_empty());
            assert!(planned_effect_ids(&mut scene).is_empty());
        }
    }
}

#[test]
fn zoom_reveals_glyph_curves_flattened_away_at_base_tolerance() {
    let mut scene = scene();
    let mut path = Path::builder();
    path.begin((0.0, 0.0).into());
    path.cubic_bezier_to((0.02, 0.04).into(), (0.04, 0.04).into(), (0.0, 0.0).into());
    path.close();
    let mut glyphs = Glyphs::new(&[10]);
    glyphs.events = path.build().iter().collect();
    let text = scene
        .add_text(
            &mut glyphs,
            None,
            options().transform(TransformInstance::scale(256.0, 256.0)),
        )
        .unwrap();
    let ids = glyph_ids(&scene, text);
    assert_eq!(ids.len(), 1);
    let glyph = scene.state.shape(ids[0].0).unwrap();
    assert!(!glyph.vertex_buffers().unwrap().indices.is_empty());
}

#[test]
fn glyph_geometry_is_reused_across_positions_replacements_clears_and_scenes() {
    let context = SceneStateContext::default();
    let mut scene = Scene::from_parts(TestBackend::default(), context.clone());
    let mut source = Glyphs::new(&[10, 10, 11, 0, 0]);
    let transform =
        TransformInstance::scale(2.0, 3.0).then(&TransformInstance::translation(1.0, 4.0));
    let text = scene
        .add_text(&mut source, None, options().transform(transform))
        .unwrap();
    assert!(matches!(
        scene.state.draw_tree.get(text.0),
        Some(DrawTreeNode::Group(_))
    ));
    assert_eq!(source.extractions, [10, 11, 0, 0]);
    let glyphs = glyph_ids(&scene, text);
    assert_eq!(glyphs.len(), 3);
    let first = &scene.state.shape(glyphs[0].0).unwrap().cached_shape;
    let geometry = Arc::clone(&first.fill_tessellation);
    let geometry_id = first.geometry_id.unwrap();
    let second = scene.state.shape(glyphs[1].0).unwrap();
    assert_eq!(second.cached_shape.geometry_id, Some(geometry_id));
    assert!(Arc::ptr_eq(
        &geometry,
        &second.cached_shape.fill_tessellation
    ));
    assert_eq!(second.transform.unwrap().col3, [13.0, 10.0, 0.0, 1.0]);
    assert_ne!(
        scene
            .state
            .shape(glyphs[2].0)
            .unwrap()
            .cached_shape
            .geometry_id,
        Some(geometry_id)
    );
    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    scene.render(&mut surface).unwrap();
    scene.render(&mut surface).unwrap();
    let mut replacement = Glyphs::new(&[10, 11, 10]);
    scene
        .replace_with_text(text, &mut replacement, options())
        .unwrap();
    assert!(replacement.extractions.is_empty());
    assert!(Arc::ptr_eq(
        &geometry,
        &scene
            .state
            .shape(glyph_ids(&scene, text)[0].0)
            .unwrap()
            .cached_shape
            .fill_tessellation
    ));
    scene.clear();
    let mut reused = Glyphs::new(&[10]);
    scene.add_text(&mut reused, None, options()).unwrap();
    assert!(reused.extractions.is_empty());
    let mut shared = Scene::from_parts(TestBackend::default(), context);
    let mut reused = Glyphs::new(&[10]);
    let text = shared.add_text(&mut reused, None, options()).unwrap();
    assert!(reused.extractions.is_empty());
    assert!(Arc::ptr_eq(
        &geometry,
        &shared
            .state
            .shape(glyph_ids(&shared, text)[0].0)
            .unwrap()
            .cached_shape
            .fill_tessellation
    ));
}

#[test]
fn ordinary_replacement_removes_only_text_owned_glyphs() {
    let shape = Shape::rect([(0.0, 0.0), (24.0, 24.0)]);
    let mut scene = scene();
    scene.load_shape(&shape, ShapeKey(1), None).unwrap();
    for command in [
        DrawCommand::Shape {
            shape: &shape,
            geometry_id: None,
            options: options().clips_children(false),
        },
        DrawCommand::CachedShape {
            shape: scene.state.loaded_shape(ShapeKey(1)).unwrap(),
            options: options().clips_children(false),
        },
        DrawCommand::ClippingRect {
            rect_bounds: [(0.0, 0.0), (24.0, 24.0)],
            transform: None,
            clips_children: false,
        },
    ] {
        scene.clear();
        let root = scene.add_group(None, Default::default()).unwrap();
        let text = scene
            .add_text(Glyphs::new(&[10, 11]), Some(root), options())
            .unwrap();
        let glyphs = glyph_ids(&scene, text);
        let child = scene
            .add_shape(&shape, Some(text), None, options())
            .unwrap();
        let nested_text = scene
            .add_text(Glyphs::new(&[12]), Some(text), options())
            .unwrap();
        let nested_glyphs = glyph_ids(&scene, nested_text);
        scene
            .set_subtree_effect(
                text,
                EffectId(8),
                &[1, 2, 3, 4],
                &[],
                SubtreeEffectConfig::default(),
            )
            .unwrap();
        scene
            .set_shape_mask_effect(
                text,
                EffectId(7),
                &[1, 2, 3, 4],
                &[],
                ShapeMaskEffectConfig::default(),
            )
            .unwrap();
        scene
            .set_backdrop_effect(
                text,
                EffectId(9),
                &[1, 2, 3, 4],
                &[],
                BackdropEffectConfig::default(),
            )
            .unwrap();
        let mut surface = surface();
        scene.render(&mut surface).unwrap();

        assert_eq!(
            scene
                .queue_draw_command(NodeTarget::Replace { node_id: text }, command)
                .unwrap(),
            text
        );

        assert_eq!(scene.state.draw_tree.children(root.0), &[text.0]);
        assert_eq!(
            scene.state.draw_tree.children(text.0),
            &[child.0, nested_text.0]
        );
        assert_eq!(glyph_ids(&scene, nested_text), nested_glyphs);
        for &glyph in &glyphs {
            assert!(scene.state.draw_tree.get(glyph.0).is_none());
            assert!(!scene.state.is_text_glyph(glyph.0));
            assert!(!scene.state.content_captures.contains_key(&glyph.0));
            assert!(!scene.state.shape_mask_effects.contains_key(&glyph.0));
            assert!(!scene.state.backdrop_effects.contains_key(&glyph.0));
            assert!(!scene.backend.registered_shapes.contains(&glyph));
        }
        scene.render(&mut surface).unwrap();
        assert!(surface.resource().draws.contains(&child));
        assert!(nested_glyphs
            .iter()
            .all(|id| surface.resource().draws.contains(id)));
        assert!(glyphs
            .iter()
            .all(|id| !surface.resource().draws.contains(id)));
    }
}

#[test]
fn failed_shape_replacement_preserves_text_glyphs_and_other_children() {
    let mut scene = scene();
    let text = scene
        .add_text(Glyphs::new(&[10, 11]), None, options())
        .unwrap();
    let shape = Shape::rect([(0.0, 0.0), (24.0, 24.0)]);
    let child = scene
        .add_shape(&shape, Some(text), None, options())
        .unwrap();
    let glyphs = glyph_ids(&scene, text);
    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    let registered_shapes = scene.backend.registered_shapes.clone();
    scene.backend.registration_failure = Some(text);

    assert!(scene
        .replace_with_shape(text, shape, None, options())
        .is_err());

    assert!(matches!(
        scene.state.draw_tree.get(text.0),
        Some(DrawTreeNode::Group(_))
    ));
    assert_eq!(glyph_ids(&scene, text), glyphs);
    assert_eq!(
        scene.state.draw_tree.children(text.0).last(),
        Some(&child.0)
    );
    assert_eq!(scene.backend.registered_shapes, registered_shapes);
    assert!(scene.dirty_bounds.is_none());
}

#[test]
fn ancestor_text_effects_apply_to_each_glyph_and_survive_empty_replacements() {
    let mut scene = scene();
    let parent = scene.add_group(None, Default::default()).unwrap();
    let text = scene
        .add_text(Glyphs::new(&[]), Some(parent), options())
        .unwrap();
    scene
        .set_subtree_effect(
            parent,
            EffectId(8),
            &[1, 2, 3, 4],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            parent,
            EffectId(7),
            &[1, 2, 3, 4],
            &[],
            ShapeMaskEffectConfig::default(),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            parent,
            EffectId(9),
            &[1, 2, 3, 4],
            &[],
            BackdropEffectConfig::default(),
        )
        .unwrap();
    let mut surface = surface();
    scene.render(&mut surface).unwrap();
    scene
        .replace_with_text(text, Glyphs::new(&[10, 10]), options())
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert_eq!(surface.resource().shape_masks, 2);
    for effect in [EffectId(7), EffectId(8), EffectId(9)] {
        assert_eq!(
            surface
                .resource()
                .effects
                .iter()
                .filter(|&&id| id == effect)
                .count(),
            2
        );
    }
    let glyphs = glyph_ids(&scene, text);
    scene
        .set_subtree_effect(
            parent,
            EffectId(8),
            &[1, 2, 3, 4],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            parent,
            EffectId(9),
            &[1, 2, 3, 4],
            &[],
            BackdropEffectConfig::default(),
        )
        .unwrap();
    scene.remove_subtree_effect(parent);
    scene.remove_backdrop_effect(parent);
    scene.remove_shape_mask_effect(parent);
    for id in glyphs {
        assert!(!scene.state.content_captures.contains_key(&id.0));
        assert!(!scene.state.backdrop_effects.contains_key(&id.0));
        assert!(!scene.state.shape_mask_effects.contains_key(&id.0));
    }
    scene
        .set_shape_mask_effect(
            parent,
            EffectId(7),
            &[1, 2, 3, 4],
            &[],
            ShapeMaskEffectConfig::default(),
        )
        .unwrap();
    scene.unload_effect(EffectId(7));
    scene
        .replace_with_text(text, Glyphs::new(&[10]), options())
        .unwrap();
    scene.render(&mut surface).unwrap();
    assert!(surface.resource().effects.is_empty());
}

#[test]
fn failed_text_insertion_removes_partial_glyphs_and_the_group() {
    let mut scene = scene();
    let root = queue_shape(&mut scene, false);
    scene.backend.registration_failure = Some(NodeId(scene.state.next_node_id() + 2));
    assert!(scene
        .add_text(Glyphs::new(&[10, 11]), Some(root), options())
        .is_err());
    assert_eq!(scene.backend.registered_shapes, [root]);
    assert!(scene.state.draw_tree.children(root.0).is_empty());
}
