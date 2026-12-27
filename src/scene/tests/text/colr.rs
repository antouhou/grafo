use super::paint::{assert_fill, assert_paint_position, gradient, instance};
use super::{glyph_ids, options, scene, surface, Glyphs};
use crate::core::colr::{Glyph, Paint, PaintCommand};
use crate::core::{
    BundleDrawOptions, Color, Fill, GlyphContent, GradientUnits, NodeId, PositionedGlyph, Shape,
    TextSource, TransformInstance,
};
use crate::scene::tests::TestBackend;
use crate::scene::{DrawCommandError, Scene};
use crate::scene_state::types::DrawTreeNode;
use crate::scene_state::{SceneError, SceneStateContext};
use lyon::path::{FillRule, Path};
use std::sync::{Arc, Weak};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum GlyphKey {
    Outline,
    Colr(u8),
}

struct MixedGlyphs {
    outlines: Glyphs,
    keys: Vec<GlyphKey>,
    commands: Vec<PaintCommand>,
    cursor: usize,
    extractions: Vec<GlyphKey>,
}

impl MixedGlyphs {
    fn new(keys: &[GlyphKey]) -> Self {
        let outlines = Glyphs::new(&[]);
        let commands = vec![
            PaintCommand::PushClip {
                path_events: 0..outlines.events.len(),
                fill_rule: FillRule::NonZero,
            },
            PaintCommand::Fill(Paint::TextFill { opacity: 1.0 }),
            PaintCommand::Fill(Paint::Intrinsic(Color::rgb(255, 0, 0).into())),
            PaintCommand::PopClip,
        ];
        Self {
            outlines,
            keys: keys.to_vec(),
            commands,
            cursor: 0,
            extractions: Vec::new(),
        }
    }
}

impl TextSource for MixedGlyphs {
    type GlyphKey = GlyphKey;

    fn next_glyph(&mut self) -> Option<PositionedGlyph<GlyphKey>> {
        let key = *self.keys.get(self.cursor)?;
        let position = (self.cursor as f32 * 6.0, 2.0);
        self.cursor += 1;
        Some(PositionedGlyph { key, position })
    }

    fn glyph_content(&mut self, key: &GlyphKey) -> Option<GlyphContent<'_>> {
        self.extractions.push(*key);
        Some(match key {
            GlyphKey::Outline => GlyphContent::Outline(&self.outlines.events),
            GlyphKey::Colr(_) => GlyphContent::Colr(Glyph {
                path_events: &self.outlines.events,
                commands: &self.commands,
            }),
        })
    }
}

fn shape_ids(scene: &Scene<TestBackend>, root: NodeId) -> Vec<NodeId> {
    let mut pending = vec![root.0];
    let mut shapes = Vec::new();
    while let Some(node_id) = pending.pop() {
        let children = scene.state.draw_tree.children(node_id);
        let is_bundle_root =
            (node_id == root.0 || scene.state.is_text_glyph(node_id)) && !children.is_empty();
        if !is_bundle_root
            && matches!(
                scene.state.draw_tree.get(node_id),
                Some(DrawTreeNode::CachedShape(_))
            )
        {
            shapes.push(NodeId(node_id));
        }
        pending.extend(children.iter().rev());
    }
    shapes
}

#[test]
fn mixed_text_places_colr_glyphs_in_order_and_reuses_their_content() {
    let mut scene = scene();
    let mut source = MixedGlyphs::new(&[GlyphKey::Colr(1), GlyphKey::Outline, GlyphKey::Colr(1)]);
    let fill = gradient(GradientUnits::Local);
    let transform =
        TransformInstance::scale(1.25, 0.75).then(&TransformInstance::translation(4.0, 6.0));
    let text = scene
        .add_text(
            &mut source,
            None,
            BundleDrawOptions::new()
                .default_fill(fill.clone())
                .transform(transform),
        )
        .unwrap();
    let glyphs = glyph_ids(&scene, text);
    assert_eq!(glyphs.len(), 3);
    assert_eq!(source.extractions, [GlyphKey::Colr(1), GlyphKey::Outline]);
    scene.render(&mut surface()).unwrap();
    let first = shape_ids(&scene, glyphs[0]);
    let last = shape_ids(&scene, glyphs[2]);
    assert_eq!(first.len(), 2);
    assert_eq!(last.len(), 2);
    for (index, &glyph_id) in glyphs.iter().enumerate() {
        let shapes = shape_ids(&scene, glyph_id);
        let foreground = instance(&scene, shapes[0]);
        assert_fill(foreground, &fill);
        assert_paint_position(foreground, (1.0, 1.0), (index as f32 * 6.0 + 1.0, 3.0));
        let expected = TransformInstance::translation(index as f32 * 6.0, 2.0).then(&transform);
        let actual = foreground.transform.unwrap();
        assert_eq!(
            [actual.col0, actual.col1, actual.col2, actual.col3],
            [expected.col0, expected.col1, expected.col2, expected.col3]
        );
        if shapes.len() == 2 {
            assert_fill(
                instance(&scene, shapes[1]),
                &Fill::Solid(Color::rgb(255, 0, 0)),
            );
        }
    }
    for (first, last) in first.into_iter().zip(last) {
        assert!(Arc::ptr_eq(
            &instance(&scene, first).cached_shape.fill_tessellation,
            &instance(&scene, last).cached_shape.fill_tessellation,
        ));
    }
}

#[test]
fn colr_cache_is_shared_across_paints_and_released_after_the_last_placement() {
    let context = SceneStateContext::default();
    let mut first = Scene::from_parts(TestBackend::default(), context.clone());
    let mut second = Scene::from_parts(TestBackend::default(), context);
    let text = first
        .add_text(
            MixedGlyphs::new(&[GlyphKey::Colr(1), GlyphKey::Colr(1)]),
            None,
            BundleDrawOptions::new().default_color(Color::BLACK),
        )
        .unwrap();
    let first_shape = shape_ids(&first, text)[0];
    let retained = Arc::downgrade(&instance(&first, first_shape).cached_shape.fill_tessellation);
    let mut source = MixedGlyphs::new(&[GlyphKey::Colr(1)]);
    let shared = second
        .add_text(
            &mut source,
            None,
            BundleDrawOptions::new().default_color(Color::WHITE),
        )
        .unwrap();
    assert!(source.extractions.is_empty());
    let shared_shape = shape_ids(&second, shared)[0];
    assert!(Arc::ptr_eq(
        &retained.upgrade().unwrap(),
        &instance(&second, shared_shape)
            .cached_shape
            .fill_tessellation,
    ));
    let mut target = surface();
    first.render(&mut target).unwrap();
    second.render(&mut target).unwrap();
    assert_fill(instance(&first, first_shape), &Color::BLACK.into());
    assert_fill(instance(&second, shared_shape), &Color::WHITE.into());
    first.remove_subtrees([glyph_ids(&first, text)[0]], |_| {});
    second.clear();
    second.render(&mut target).unwrap();
    second.render(&mut target).unwrap();
    assert!(retained.upgrade().is_some());

    let mut source = MixedGlyphs::new(&[GlyphKey::Colr(1)]);
    second.add_text(&mut source, None, options()).unwrap();
    assert!(source.extractions.is_empty());
    drop(first);
    second.clear();
    second.render(&mut target).unwrap();
    second.render(&mut target).unwrap();
    assert!(retained.upgrade().is_none());
    let mut source = MixedGlyphs::new(&[GlyphKey::Colr(1)]);
    second.add_text(&mut source, None, options()).unwrap();
    assert_eq!(source.extractions, [GlyphKey::Colr(1)]);
}

#[test]
fn conversion_failure_preserves_text_and_releases_partial_replacement() {
    let mut scene = scene();
    let text = scene
        .add_text(MixedGlyphs::new(&[GlyphKey::Colr(1)]), None, options())
        .unwrap();
    let original = glyph_ids(&scene, text);
    let registrations = scene.backend.registered_shapes.clone();
    let mut target = surface();
    scene.render(&mut target).unwrap();
    let mut source = MixedGlyphs::new(&[GlyphKey::Outline, GlyphKey::Colr(2)]);
    source.commands.pop();
    assert!(matches!(
        scene.replace_with_text(text, &mut source, options()),
        Err(DrawCommandError::Scene(SceneError::ColrConversion(_)))
    ));
    assert_eq!(glyph_ids(&scene, text), original);
    assert_eq!(scene.backend.registered_shapes, registrations);
    assert!(scene.dirty_bounds.is_none());
    scene.render(&mut target).unwrap();

    let mut source = MixedGlyphs::new(&[GlyphKey::Outline, GlyphKey::Colr(2)]);
    scene
        .replace_with_text(text, &mut source, options())
        .unwrap();
    assert_eq!(source.extractions, [GlyphKey::Outline, GlyphKey::Colr(2)]);
    assert_eq!(glyph_ids(&scene, text).len(), 2);
}

#[test]
fn failed_bundle_expansion_rolls_back_and_releases_glyph_reservations() {
    let mut failure_count = 0;
    for failed_node_offset in 0..8 {
        let mut scene = scene();
        let text = scene.add_text(Glyphs::new(&[10]), None, options()).unwrap();
        let original = glyph_ids(&scene, text);
        let registrations = scene.backend.registered_shapes.clone();
        let mut target = surface();
        scene.render(&mut target).unwrap();
        scene.backend.registration_failure =
            Some(NodeId(scene.state.next_node_id() + failed_node_offset));
        let result = scene.replace_with_text(
            text,
            MixedGlyphs::new(&[GlyphKey::Colr(1), GlyphKey::Colr(2)]),
            options(),
        );
        if let Err(error) = result {
            failure_count += 1;
            assert!(matches!(error, DrawCommandError::Backend(_)));
            assert_eq!(glyph_ids(&scene, text), original);
            assert_eq!(scene.backend.registered_shapes, registrations);
            assert!(scene.dirty_bounds.is_none());
        }
        scene.backend.registration_failure = None;
        scene
            .replace_with_text(
                text,
                MixedGlyphs::new(&[GlyphKey::Colr(1), GlyphKey::Colr(2)]),
                options(),
            )
            .unwrap();
        let discarded: Vec<_> = shape_ids(&scene, text)
            .into_iter()
            .map(|id| Arc::downgrade(&instance(&scene, id).cached_shape.fill_tessellation))
            .collect();
        scene.clear();
        scene.render(&mut target).unwrap();
        scene.render(&mut target).unwrap();
        assert!(discarded.iter().all(|shape| shape.upgrade().is_none()));
    }
    assert_eq!(failure_count, 6);
}

#[test]
fn clearing_caches_releases_nested_colr_lods_and_preserves_selected_geometry() {
    let context = SceneStateContext::default();
    let mut scene = Scene::from_parts(TestBackend::default(), context.clone());
    let mut source = MixedGlyphs::new(&[GlyphKey::Colr(1)]);
    let mut path = Path::builder();
    path.begin((1.0, 1.0).into());
    path.line_to((3.0, 1.0).into());
    path.line_to((2.0, 5.0).into());
    path.close();
    let nested_start = source.outlines.events.len();
    source.outlines.events.extend(path.build().iter());
    source.commands.insert(
        2,
        PaintCommand::PushClip {
            path_events: nested_start..source.outlines.events.len(),
            fill_rule: FillRule::NonZero,
        },
    );
    source.commands.insert(4, PaintCommand::PopClip);
    let text = scene
        .add_text(
            &mut source,
            None,
            options().transform(TransformInstance::scale(16.0, 16.0)),
        )
        .unwrap();
    let previous_meshes: Vec<_> = shape_ids(&scene, text)
        .into_iter()
        .map(|id| Arc::downgrade(instance(&scene, id).tessellation().unwrap()))
        .collect();
    assert_eq!(previous_meshes.len(), 2);
    assert!(!Weak::ptr_eq(&previous_meshes[0], &previous_meshes[1]));
    source.cursor = 0;
    source.extractions.clear();
    scene
        .replace_with_text(
            text,
            &mut source,
            options().transform(TransformInstance::scale(4.0, 4.0)),
        )
        .unwrap();
    let selected_meshes: Vec<_> = shape_ids(&scene, text)
        .into_iter()
        .map(|id| Arc::clone(instance(&scene, id).tessellation().unwrap()))
        .collect();
    assert!(previous_meshes.iter().all(|mesh| mesh.upgrade().is_some()));
    context.clear_caches();
    assert!(previous_meshes.iter().all(|mesh| mesh.upgrade().is_none()));
    for (id, mesh) in shape_ids(&scene, text).into_iter().zip(selected_meshes) {
        assert!(Arc::ptr_eq(
            instance(&scene, id).tessellation().unwrap(),
            &mesh
        ));
    }
    source.cursor = 0;
    scene
        .replace_with_text(text, &mut source, options())
        .unwrap();
    assert!(source.extractions.is_empty());
    scene
        .replace_with_shape(
            text,
            Shape::rect([(0.0, 0.0), (4.0, 4.0)]),
            None,
            Default::default(),
        )
        .unwrap();
    context.clear_caches();
    source.cursor = 0;
    scene.add_text(&mut source, None, options()).unwrap();
    assert_eq!(source.extractions, [GlyphKey::Colr(1)]);
}
