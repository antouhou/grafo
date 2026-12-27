use super::paint::{assert_fill, instance};
use super::{glyph_ids, options, scene, surface, Glyphs};
use crate::core::{
    BlendMode, Color, DrawMode, Fill, GeometryId, GlyphBitmap, GlyphBitmapFormat, GlyphContent,
    MathRect, NodeId, PositionedGlyph, Shape, ShapeTextureFitMode, TextSource, TextureId,
    TransformInstance,
};
use crate::render_backend::texture_manager::{
    AlphaMode, RgbEncoding, TextureManager, TextureMipmaps, TextureStorageFormat,
    TextureUploadFormat,
};
use crate::scene::tests::TestBackend;
use crate::scene::DrawCommandError;
use crate::scene::{Scene, SceneContext};
use crate::scene_state::text::{GlyphHandle, GlyphLoadError};
use crate::scene_state::{SceneError, SceneStateContext};
use lyon::tessellation::{GeometryBuilderError, TessellationError};

struct BitmapGlyphs {
    glyphs: Glyphs,
    pixels: Vec<u8>,
    format: GlyphBitmapFormat,
    bounds: [(f32, f32); 2],
}

impl BitmapGlyphs {
    fn new(keys: &[u64]) -> Self {
        Self {
            glyphs: Glyphs::new(keys),
            pixels: vec![255; 8],
            format: GlyphBitmapFormat::Rgba8,
            bounds: [(-3.0, -9.0), (13.0, -1.0)],
        }
    }
}

impl TextSource for BitmapGlyphs {
    type GlyphKey = u64;

    fn bounds(&self) -> Option<MathRect> {
        Some(MathRect::new((-4.0, -8.0).into(), (24.0, 4.0).into()))
    }

    fn next_glyph(&mut self) -> Option<PositionedGlyph<u64>> {
        self.glyphs.next_glyph()
    }

    fn glyph_content(&mut self, key: &u64) -> Option<GlyphContent<'_>> {
        self.glyphs.extractions.push(*key);
        Some(GlyphContent::Bitmap(GlyphBitmap {
            pixels: &self.pixels,
            format: self.format,
            pixel_size: (2, 1),
            bounds: self.bounds,
        }))
    }
}

#[test]
fn bitmap_draws_preserve_intrinsic_paint_and_retain_their_textures() {
    for format in [GlyphBitmapFormat::Rgba8, GlyphBitmapFormat::Bgra8] {
        let mut scene = scene();
        let mut target = surface();
        let mut source = BitmapGlyphs::new(&[71, 71]);
        source.format = format;
        let transform =
            TransformInstance::scale(2.0, 1.5).then(&TransformInstance::translation(8.0, 14.0));
        let text = scene
            .add_text(
                &mut source,
                None,
                options()
                    .default_color(Color::rgb(255, 0, 255))
                    .blend_mode(BlendMode::Multiply)
                    .transform(transform),
            )
            .unwrap();
        let glyphs = glyph_ids(&scene, text);
        assert_eq!(glyphs.len(), 2);
        assert_eq!(source.glyphs.extractions, [71]);
        assert!(scene.state.content_captures.contains_key(&text.0));
        assert!(glyphs
            .iter()
            .all(|id| !scene.state.content_captures.contains_key(&id.0)));
        let texture_id = scene
            .texture_manager()
            .last_upload
            .lock()
            .unwrap()
            .take()
            .unwrap()
            .texture_id;
        scene.render(&mut target).unwrap();
        assert_eq!(target.resource().draws, [text, glyphs[0], glyphs[1]]);
        assert!(scene.texture_manager().is_texture_loaded(texture_id));
        for (index, &id) in glyphs.iter().enumerate() {
            let shape = instance(&scene, id);
            assert_fill(shape, &Fill::Solid(Color::TRANSPARENT));
            assert_eq!(shape.draw_mode(), DrawMode::Fill);
            assert_eq!(shape.textures[0].texture_id, Some(texture_id));
            assert_eq!(shape.textures[0].fit_mode, ShapeTextureFitMode::Stretch);
            assert_eq!(shape.textures[1].texture_id, None);
            assert_eq!(
                shape.transform.unwrap().col3,
                [8.0 + index as f32 * 12.0, 17.0, 0.0, 1.0]
            );
        }

        scene
            .replace_with_text(text, BitmapGlyphs::new(&[72]), options())
            .unwrap();
        let replacement_texture = scene
            .texture_manager()
            .last_upload
            .lock()
            .unwrap()
            .take()
            .unwrap()
            .texture_id;
        scene.render(&mut target).unwrap();
        assert!(!scene.texture_manager().is_texture_loaded(texture_id));
        assert!(scene
            .texture_manager()
            .is_texture_loaded(replacement_texture));
        assert_eq!(target.resource().draws.len(), 1);
        scene.remove_subtrees([text], |_| {});
        scene.render(&mut target).unwrap();
        assert!(target.resource().draws.is_empty());
        assert!(!scene
            .texture_manager()
            .is_texture_loaded(replacement_texture));
    }
}

#[test]
fn failed_bitmap_draw_registration_releases_partial_glyphs() {
    for failed_glyph in 0..2 {
        let mut scene = scene();
        let parent = scene.add_group(None, Default::default()).unwrap();
        scene.backend.registration_failure =
            Some(NodeId(scene.state.next_node_id() + 1 + failed_glyph));
        assert!(scene
            .add_text(BitmapGlyphs::new(&[71, 72]), Some(parent), options())
            .is_err());
        scene.backend.registration_failure = None;
        scene.render(&mut surface()).unwrap();
        assert!(scene.texture_manager().textures.lock().unwrap().is_empty());

        let mut source = BitmapGlyphs::new(&[71, 72]);
        let text = scene
            .add_text(&mut source, Some(parent), options())
            .unwrap();
        assert_eq!(source.glyphs.extractions, [71, 72]);
        assert_eq!(glyph_ids(&scene, text).len(), 2);
    }
}

#[test]
fn text_loading_caches_bitmap_glyphs_and_uploads_only_once() {
    let mut scene = scene();
    let mut source = BitmapGlyphs::new(&[71, 71]);
    scene.add_text(&mut source, None, options()).unwrap();
    assert_eq!(source.glyphs.extractions, [71]);
    let upload = scene.texture_manager().last_upload.lock().unwrap().take();
    let upload = upload.expect("bitmap glyph should upload its pixels");
    assert_eq!(upload.bytes, source.pixels);
    assert!(scene.texture_manager().is_texture_loaded(upload.texture_id));

    let mut source = BitmapGlyphs::new(&[71]);
    scene.add_text(&mut source, None, options()).unwrap();
    assert!(source.glyphs.extractions.is_empty());
    assert!(scene
        .texture_manager()
        .last_upload
        .lock()
        .unwrap()
        .is_none());
}

#[test]
fn unused_bitmap_textures_are_released_at_frame_end() {
    let mut scene = scene();
    let mut source = BitmapGlyphs::new(&[71]);
    scene.add_text(&mut source, None, options()).unwrap();
    let upload = scene
        .texture_manager()
        .last_upload
        .lock()
        .unwrap()
        .take()
        .unwrap();
    scene
        .texture_manager()
        .allocate_texture(TextureId(404), (1, 1), TextureMipmaps::None)
        .unwrap();
    assert!(scene.texture_manager().is_texture_loaded(upload.texture_id));

    scene.clear();
    scene.render(&mut surface()).unwrap();

    assert!(!scene.texture_manager().is_texture_loaded(upload.texture_id));
    assert!(scene.texture_manager().is_texture_loaded(TextureId(404)));
}

#[test]
fn dropping_the_last_scene_releases_unused_bitmap_textures() {
    let mut scene = scene();
    let mut source = BitmapGlyphs::new(&[71]);
    scene.add_text(&mut source, None, options()).unwrap();
    let texture_manager = scene.backend.texture_manager.clone();
    let upload = texture_manager.last_upload.lock().unwrap().take().unwrap();
    texture_manager
        .allocate_texture(TextureId(404), (1, 1), TextureMipmaps::None)
        .unwrap();

    drop(scene);

    assert!(!texture_manager.is_texture_loaded(upload.texture_id));
    assert!(texture_manager.is_texture_loaded(TextureId(404)));
}

#[test]
fn dropping_an_unrelated_scene_preserves_bitmap_glyphs_for_reinsertion() {
    let context = SceneStateContext::default();
    let mut active = Scene::from_parts(TestBackend::default(), context.clone());
    let idle = Scene::from_parts(
        TestBackend {
            texture_manager: active.backend.texture_manager.clone(),
            ..Default::default()
        },
        context,
    );
    let mut source = BitmapGlyphs::new(&[71]);
    active.add_text(&mut source, None, options()).unwrap();
    active.texture_manager().last_upload.lock().unwrap().take();
    active.clear();

    drop(idle);

    let mut source = BitmapGlyphs::new(&[71]);
    active.add_text(&mut source, None, options()).unwrap();
    assert!(source.glyphs.extractions.is_empty());
    assert!(active
        .texture_manager()
        .last_upload
        .lock()
        .unwrap()
        .is_none());
}

#[test]
fn failed_bitmap_uploads_leave_the_glyph_available_for_retry() {
    let mut scene = scene();
    let mut source = BitmapGlyphs::new(&[71]);
    source.pixels.clear();
    assert!(matches!(
        scene.add_text(&mut source, None, options()),
        Err(DrawCommandError::Backend(_))
    ));
    assert_eq!(source.glyphs.extractions, [71]);
    assert!(scene
        .texture_manager()
        .last_upload
        .lock()
        .unwrap()
        .is_none());

    let mut source = BitmapGlyphs::new(&[71]);
    scene.add_text(&mut source, None, options()).unwrap();
    assert_eq!(source.glyphs.extractions, [71]);
    assert!(scene
        .texture_manager()
        .last_upload
        .lock()
        .unwrap()
        .is_some());
}

#[test]
fn bitmap_glyph_cache_is_shared_and_keeps_referenced_entries() {
    let context = SceneStateContext::default();
    let mut first_scene = Scene::from_parts(TestBackend::default(), context.clone());
    let texture_manager = first_scene.backend.texture_manager.clone();
    let shared_context = SceneContext {
        backend: texture_manager.clone(),
        state: context.clone(),
    };
    let mut second_scene = Scene::from_parts(
        TestBackend {
            texture_manager: texture_manager.clone(),
            ..Default::default()
        },
        context.clone(),
    );
    let mut first_source = BitmapGlyphs::new(&[]);
    let first = first_scene
        .state
        .load_glyph(&mut first_source, &71, &texture_manager)
        .unwrap()
        .unwrap();
    assert_eq!(first_source.glyphs.extractions, [71]);
    let upload = texture_manager.last_upload.lock().unwrap().take().unwrap();
    assert_eq!(upload.texture_id, TextureId(first.cache_key));
    texture_manager
        .allocate_texture(TextureId(404), (1, 1), TextureMipmaps::None)
        .unwrap();

    let mut second_source = BitmapGlyphs::new(&[]);
    let second = second_scene
        .state
        .load_glyph(&mut second_source, &71, &texture_manager)
        .unwrap()
        .unwrap();
    assert_eq!(second.cache_key, first.cache_key);
    assert!(second_source.glyphs.extractions.is_empty());
    assert!(texture_manager.last_upload.lock().unwrap().is_none());

    first_scene.state.release_glyph(first.cache_key);
    drop(first);
    drop(first_scene);
    shared_context.clear_caches();
    assert!(texture_manager.is_texture_loaded(TextureId(second.cache_key)));
    let retained = second_scene
        .state
        .load_glyph(&mut second_source, &71, &texture_manager)
        .unwrap()
        .unwrap();
    assert!(second_source.glyphs.extractions.is_empty());

    second_scene.state.release_glyph(second.cache_key);
    second_scene.state.release_glyph(retained.cache_key);
    shared_context.clear_caches();
    assert!(!texture_manager.is_texture_loaded(TextureId(second.cache_key)));
    assert!(texture_manager.is_texture_loaded(TextureId(404)));
    let reloaded = second_scene
        .state
        .load_glyph(&mut second_source, &71, &texture_manager)
        .unwrap()
        .unwrap();
    assert_eq!(second_source.glyphs.extractions, [71]);
    assert!(texture_manager.last_upload.lock().unwrap().is_some());
    second_scene.state.release_glyph(reloaded.cache_key);
}

#[test]
fn bitmap_loading_uploads_native_pixels_and_preserves_logical_geometry() {
    let mut scene = scene();
    let mut pixels = [0, 0, 128, 128, 255, 0, 0, 255];
    let bounds = [(-3.0, -9.0), (13.0, -1.0)];
    for (glyph_key, format, pixel_format, alpha) in [
        (
            71,
            GlyphBitmapFormat::Rgba8,
            TextureUploadFormat::Rgba8,
            AlphaMode::PremultipliedInLinearSpace,
        ),
        (
            72,
            GlyphBitmapFormat::Bgra8,
            TextureUploadFormat::Bgra8,
            AlphaMode::PremultipliedInEncodedSpace,
        ),
    ] {
        scene
            .state
            .tessellate(
                &Shape::rect([(0.0, 0.0), (1.0, 1.0)]),
                Some(GeometryId(glyph_key)),
            )
            .unwrap();
        let handle = scene
            .state
            .load_bitmap_glyph(
                GlyphBitmap {
                    pixels: &pixels,
                    format,
                    pixel_size: (2, 1),
                    bounds,
                },
                glyph_key,
                &scene.backend.texture_manager,
            )
            .unwrap()
            .unwrap();
        assert_eq!(handle.cache_key, glyph_key);
        let texture_id = TextureId(glyph_key);
        let GlyphHandle::Bitmap(handle) = handle.handle else {
            panic!("expected a cached bitmap glyph");
        };
        assert_eq!(handle.texture_id, texture_id);
        assert_eq!(handle.shape.geometry_id, None);
        assert_eq!(handle.shape.fill_local_bounds(), bounds);
        assert_eq!(handle.shape.fill_texture_mapping_size(), [16.0, 8.0]);
        assert!(scene.texture_manager().is_texture_loaded(texture_id));
        let upload = scene.texture_manager().last_upload.lock().unwrap();
        let upload = upload.as_ref().unwrap();
        assert_eq!(upload.texture_id, texture_id);
        assert_eq!(upload.storage_format, TextureStorageFormat::Rgba8Srgb);
        assert_eq!(upload.mipmaps, TextureMipmaps::None);
        assert_eq!(upload.layout.size, (2, 1));
        assert_eq!(upload.layout.bytes_per_row, 8);
        assert_eq!(upload.layout.format, pixel_format);
        assert_eq!(upload.layout.encoding, RgbEncoding::Srgb);
        assert_eq!(upload.layout.alpha, alpha);
        assert_eq!(upload.bytes, pixels);
    }
    pixels.fill(0);
    let upload = scene.texture_manager().last_upload.lock().unwrap();
    assert_eq!(
        upload.as_ref().unwrap().bytes,
        [0, 0, 128, 128, 255, 0, 0, 255]
    );
}

#[test]
fn bitmap_loading_returns_no_handle_on_failure_or_for_alpha_only_pixels() {
    let mut scene = scene();
    let pixels = [255; 8];
    let bitmap = GlyphBitmap {
        pixels: &pixels,
        format: GlyphBitmapFormat::Rgba8,
        pixel_size: (2, 1),
        bounds: [(0.0, 0.0), (8.0, 4.0)],
    };
    scene.backend.texture_manager.failed_upload = Some(TextureId(71));
    assert!(matches!(
        scene
            .state
            .load_bitmap_glyph(bitmap, 71, &scene.backend.texture_manager),
        Err(GlyphLoadError::Backend(_))
    ));
    assert!(!scene.texture_manager().is_texture_loaded(TextureId(71)));
    for format in [GlyphBitmapFormat::Alpha8, GlyphBitmapFormat::Rgba8] {
        let result = scene.state.load_bitmap_glyph(
            GlyphBitmap {
                pixels: &[],
                format,
                pixel_size: (2, 1),
                bounds: [(0.0, 0.0), (8.0, 4.0)],
            },
            72,
            &scene.backend.texture_manager,
        );
        if format == GlyphBitmapFormat::Alpha8 {
            assert!(result.unwrap().is_none());
        } else {
            assert!(matches!(result, Err(GlyphLoadError::Backend(_))));
        }
        assert!(!scene.texture_manager().is_texture_loaded(TextureId(72)));
    }
    assert!(matches!(
        scene.state.load_bitmap_glyph(
            GlyphBitmap {
                pixels: &pixels,
                format: GlyphBitmapFormat::Bgra8,
                pixel_size: (2, 1),
                bounds: [(f32::NAN, 0.0), (8.0, 4.0)],
            },
            73,
            &scene.backend.texture_manager,
        ),
        Err(GlyphLoadError::Scene(SceneError::Tessellation(
            TessellationError::GeometryBuilder(GeometryBuilderError::InvalidVertex)
        )))
    ));
    assert!(!scene.texture_manager().is_texture_loaded(TextureId(73)));
    assert!(scene
        .texture_manager()
        .last_upload
        .lock()
        .unwrap()
        .is_none());
}
