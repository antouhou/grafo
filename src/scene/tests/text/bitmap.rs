use super::scene;
use crate::core::{GlyphBitmap, GlyphBitmapFormat, Shape};
use crate::render_backend::texture_manager::{
    AlphaMode, RgbEncoding, TextureManager, TextureMipmaps, TexturePixelFormat,
    TextureStorageFormat,
};
use crate::scene::DrawCommandError;
use crate::scene_state::SceneError;
use lyon::tessellation::{GeometryBuilderError, TessellationError};

#[test]
fn bitmap_loading_uploads_native_pixels_and_preserves_logical_geometry() {
    let mut scene = scene();
    let mut pixels = [0, 0, 128, 128, 255, 0, 0, 255];
    let bounds = [(-3.0, -9.0), (13.0, -1.0)];
    for (texture_id, format, pixel_format, alpha) in [
        (
            71,
            GlyphBitmapFormat::Rgba8,
            TexturePixelFormat::Rgba8,
            AlphaMode::PremultipliedInLinearSpace,
        ),
        (
            72,
            GlyphBitmapFormat::Bgra8,
            TexturePixelFormat::Bgra8,
            AlphaMode::PremultipliedInEncodedSpace,
        ),
    ] {
        scene
            .state
            .tessellate(&Shape::rect([(0.0, 0.0), (1.0, 1.0)]), Some(texture_id))
            .unwrap();
        let handle = scene
            .load_bitmap_glyph(
                GlyphBitmap {
                    pixels: &pixels,
                    format,
                    pixel_size: (2, 1),
                    bounds,
                },
                texture_id,
            )
            .unwrap()
            .unwrap();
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
    scene.backend.texture_manager.failed_upload = Some(71);
    assert!(matches!(
        scene.load_bitmap_glyph(bitmap, 71),
        Err(DrawCommandError::Backend(_))
    ));
    assert!(!scene.texture_manager().is_texture_loaded(71));
    for format in [GlyphBitmapFormat::Alpha8, GlyphBitmapFormat::Rgba8] {
        let result = scene.load_bitmap_glyph(
            GlyphBitmap {
                pixels: &[],
                format,
                pixel_size: (2, 1),
                bounds: [(0.0, 0.0), (8.0, 4.0)],
            },
            72,
        );
        if format == GlyphBitmapFormat::Alpha8 {
            assert!(result.unwrap().is_none());
        } else {
            assert!(matches!(result, Err(DrawCommandError::Backend(_))));
        }
        assert!(!scene.texture_manager().is_texture_loaded(72));
    }
    assert!(matches!(
        scene.load_bitmap_glyph(
            GlyphBitmap {
                pixels: &pixels,
                format: GlyphBitmapFormat::Bgra8,
                pixel_size: (2, 1),
                bounds: [(f32::NAN, 0.0), (8.0, 4.0)],
            },
            73,
        ),
        Err(DrawCommandError::Scene(SceneError::Tessellation(
            TessellationError::GeometryBuilder(GeometryBuilderError::InvalidVertex)
        )))
    ));
    assert!(!scene.texture_manager().is_texture_loaded(73));
    assert!(scene
        .texture_manager()
        .last_upload
        .lock()
        .unwrap()
        .is_none());
}
