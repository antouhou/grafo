use super::{attach_effects, queue_shape, scene, surface, Scene, TestBackend};
use crate::core::{
    BackdropEffectConfig, BundleDrawOptions, Color, EffectArguments, EffectId, GlyphContent,
    MathRect, NodeId, PositionedGlyph, SubtreeEffectConfig, TextSource, TransformInstance,
};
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
    bounds: Option<MathRect>,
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
            bounds: None,
            visible_bounds: None,
        }
    }
}

impl TextSource for Glyphs {
    type GlyphKey = u64;

    fn bounds(&self) -> Option<MathRect> {
        self.bounds
    }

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

fn options() -> BundleDrawOptions {
    BundleDrawOptions::new().default_color(Color::BLACK)
}

fn glyph_ids(scene: &Scene<TestBackend>, root: NodeId) -> Vec<NodeId> {
    scene
        .state
        .draw_tree
        .children(root.0)
        .iter()
        .copied()
        .filter(|&id| scene.state.is_text_glyph(id))
        .map(NodeId)
        .collect()
}

#[test]
fn combined_text_effects_draw_each_glyph_once() {
    for glyph_count in [16, 32, 64, 128] {
        let mut scene = scene();
        scene.resize((4096, 32));
        let keys = vec![10; glyph_count];
        let mut source = Glyphs::new(&keys);
        let bounds = MathRect::new((-2.0, 1.0).into(), (800.0, 12.0).into());
        source.bounds = Some(bounds);
        let text = scene
            .add_text(source, None, options().clips_children(true))
            .unwrap();
        let root = scene.state.draw_tree.get_unchecked(text.0);
        assert_eq!(root.logical_screen_bounds(), bounds);
        assert!(root.has_child_clip());
        scene
            .set_subtree_effect(
                text,
                EffectArguments::new(EffectId(8)).params(&[1, 2, 3, 4]),
                SubtreeEffectConfig::default(),
            )
            .unwrap();
        scene
            .set_backdrop_effect(
                text,
                EffectArguments::new(EffectId(9)).params(&[1, 2, 3, 4]),
                BackdropEffectConfig::default(),
            )
            .unwrap();
        let glyphs = glyph_ids(&scene, text);
        assert_eq!(glyphs.len(), glyph_count);
        let mut target = surface();
        target.resize((4096, 32));
        scene.render(&mut target).unwrap();
        let mut effects = target.resource().effects.clone();
        effects.sort_by_key(|id| id.0);
        assert_eq!(effects, [EffectId(8), EffectId(9)]);
        let draws: Vec<_> = target
            .resource()
            .draws
            .iter()
            .copied()
            .filter(|&id| id != text)
            .collect();
        assert_eq!(draws, glyphs);
    }
}

#[test]
fn text_replacement_commits_new_glyphs_and_removes_root_effects_together() {
    let mut scene = scene();
    let mut source = Glyphs::new(&[10, 11]);
    source.bounds = Some(MathRect::new((0.0, 0.0).into(), (12.0, 10.0).into()));
    let text = scene.add_text(source, None, options()).unwrap();
    attach_effects(&mut scene, text);
    let previous = glyph_ids(&scene, text);
    let mut target = surface();
    scene.render(&mut target).unwrap();
    assert_eq!(target.resource().shape_masks, 1);
    assert_eq!(target.resource().effects.len(), 3);

    scene.backend.registration_failure = Some(text);
    assert!(scene
        .replace_with_text(text, Glyphs::new(&[12]), options())
        .is_err());
    assert_eq!(glyph_ids(&scene, text), previous);
    assert!(scene.state.content_captures[&text.0].effect.is_some());
    assert!(scene.state.backdrop_effects.contains_key(&text.0));
    assert!(scene.state.shape_mask_effects.contains_key(&text.0));
    assert!(scene.dirty_bounds.is_none());

    scene.backend.registration_failure = None;
    scene
        .replace_with_text(text, Glyphs::new(&[12]), options())
        .unwrap();
    assert!(previous
        .iter()
        .all(|id| !scene.backend.registered_shapes.contains(id)));
    assert!(scene.state.content_captures.is_empty());
    assert!(scene.state.backdrop_effects.is_empty());
    assert!(scene.state.shape_mask_effects.is_empty());
    scene.render(&mut target).unwrap();
    assert!(target.resource().effects.is_empty());
    assert_eq!(target.resource().draws, glyph_ids(&scene, text));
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
        Some(DrawTreeNode::CachedShape(_))
    ));
    assert!(scene
        .state
        .draw_tree
        .get_unchecked(text.0)
        .logical_screen_bounds()
        .is_empty());
    assert_eq!(
        scene.state.shape(text.0).unwrap().local_bounds(),
        [(0.0, 0.0); 2]
    );
    assert!(source
        .visible_bounds
        .is_some_and(|bounds| !bounds.is_empty()));
    assert_eq!(source.extractions, [10, 11, 0, 0]);
    let glyphs = glyph_ids(&scene, text);
    assert_eq!(glyphs.len(), 3);
    assert_eq!(scene.state.glyph_position(glyphs[0].0), (0.0, 2.0));
    assert_eq!(scene.state.glyph_position(glyphs[1].0), (6.0, 2.0));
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
fn failed_text_insertion_removes_partial_glyphs_and_the_root() {
    let mut scene = scene();
    let root = queue_shape(&mut scene, false);
    scene.backend.registration_failure = Some(NodeId(scene.state.next_node_id() + 2));
    assert!(scene
        .add_text(Glyphs::new(&[10, 11]), Some(root), options())
        .is_err());
    assert_eq!(scene.backend.registered_shapes, [root]);
    assert!(scene.state.draw_tree.children(root.0).is_empty());
}

#[test]
fn text_handle_preserves_effects_across_placement_and_source_edits() {
    let mut scene = scene();
    let mut source = Glyphs::new(&[10, 11]);
    source.bounds = Some(MathRect::new((0.0, 0.0).into(), (12.0, 10.0).into()));
    let text = scene.add_text(source, None, options()).unwrap();
    attach_effects(&mut scene, text);
    let mut target = surface();
    scene.render(&mut target).unwrap();
    let glyphs = glyph_ids(&scene, text);
    let registrations = scene.backend.registrations;
    let mut handle = scene.get_node(text).unwrap().text().unwrap();
    handle.options().compositing.transform = Some(TransformInstance::translation(3.0, 1.0));
    handle.apply().unwrap();
    assert_eq!(scene.backend.registrations, registrations);
    assert_eq!(glyph_ids(&scene, text), glyphs);
    assert_eq!(
        scene
            .state
            .shape_draw(glyphs[1].0)
            .logical_screen_bounds
            .min,
        (9.0, 3.0).into()
    );
    let mut replacement = Glyphs::new(&[12]);
    replacement.bounds = Some(MathRect::new((0.0, 0.0).into(), (6.0, 8.0).into()));
    let mut handle = scene.get_node(text).unwrap().text().unwrap();
    handle.options().default_fill = Some(Color::WHITE.into());
    handle.update_source_and_apply(&mut replacement).unwrap();
    assert!(replacement.visible_bounds.is_some());
    scene.render(&mut target).unwrap();
    let updated = glyph_ids(&scene, text);
    assert_eq!(updated.len(), 1);
    assert_eq!(
        scene.state.shape(text.0).unwrap().local_bounds()[1],
        (6.0, 8.0)
    );
    assert_eq!(
        scene
            .state
            .draw_tree
            .get_unchecked(updated[0].0)
            .solid_fill_color(),
        Some(Color::WHITE)
    );
    assert_eq!(target.resource().shape_masks, 1);
    assert_eq!(target.resource().effects.len(), 3);
}
