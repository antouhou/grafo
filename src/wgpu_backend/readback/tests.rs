use super::{copy_readback_rows, validate_readback_size, ReadbackError};
use crate::render_backend::render_target::{PixmapFormat, PixmapLayout, PixmapMut};
use wgpu::{Limits, TextureFormat};

#[test]
fn byte_readback_limit_includes_gpu_row_padding() {
    let limits = Limits {
        max_texture_dimension_2d: 16_384,
        ..Limits::default()
    };
    for format in [PixmapFormat::Bgra8, PixmapFormat::Rgba8] {
        let at_limit = PixmapLayout::tightly_packed((8192, 8192), format).unwrap();
        validate_readback_size(at_limit, &limits).unwrap();

        let layout = PixmapLayout::tightly_packed((8193, 8129), format).unwrap();
        assert!((layout.byte_len() as u64) < limits.max_buffer_size);
        assert!(matches!(
            validate_readback_size(layout, &limits),
            Err(ReadbackError::BufferSizeLimit {
                required: 268_452_096,
                maximum: 268_435_456,
            })
        ));
    }
}

#[test]
fn only_argb_readback_requires_the_padded_buffer_to_fit_a_storage_binding() {
    let limits = Limits {
        max_buffer_size: 1024,
        max_storage_buffer_binding_size: 768,
        ..Limits::default()
    };
    let at_limit = PixmapLayout::tightly_packed((64, 3), PixmapFormat::Argb32).unwrap();
    validate_readback_size(at_limit, &limits).unwrap();

    let size = (65, 2);
    let bytes = PixmapLayout::tightly_packed(size, PixmapFormat::Bgra8).unwrap();
    validate_readback_size(bytes, &limits).unwrap();
    let words = PixmapLayout::tightly_packed(size, PixmapFormat::Argb32).unwrap();
    assert!(matches!(
        validate_readback_size(words, &limits),
        Err(ReadbackError::BufferSizeLimit {
            required: 1024,
            maximum: 768,
        })
    ));
}

#[test]
fn readback_converts_formats_and_preserves_destination_padding() {
    for source_format in [TextureFormat::Bgra8UnormSrgb, TextureFormat::Rgba8UnormSrgb] {
        let pixel = if source_format == TextureFormat::Bgra8UnormSrgb {
            [30, 20, 10, 40]
        } else {
            [10, 20, 30, 40]
        };
        let mut source = vec![71; 24];
        source[..4].copy_from_slice(&pixel);
        source[12..16].copy_from_slice(&pixel);
        for format in [
            PixmapFormat::Bgra8,
            PixmapFormat::Rgba8,
            PixmapFormat::Argb32,
        ] {
            let layout = PixmapLayout::new((1, 2), format, 8).unwrap();
            let mut destination = [99; 20];
            let mut surface = PixmapMut::new(&mut destination, layout).unwrap();
            copy_readback_rows(&source, 12, source_format, &mut surface).unwrap();
            let expected = match format {
                PixmapFormat::Bgra8 => [30, 20, 10, 40],
                PixmapFormat::Rgba8 => [10, 20, 30, 40],
                PixmapFormat::Argb32 => 0x280a141e_u32.to_ne_bytes(),
            };
            assert_eq!(destination[..4], expected);
            assert_eq!(destination[8..12], expected);
            assert_eq!(destination[4..8], [99; 4]);
            assert_eq!(destination[12..], [99; 8]);
        }
    }
}

#[test]
fn readback_handles_tight_rows_and_native_argb_words() {
    let source = [153, 102, 51, 255, 0, 0, 0, 0];
    let mut destination = [0_u32; 3];
    let mut surface = PixmapMut::argb32(&mut destination, (2, 1)).unwrap();
    copy_readback_rows(&source, 8, TextureFormat::Bgra8UnormSrgb, &mut surface).unwrap();
    assert_eq!(destination, [0xff336699, 0, 0]);
}

#[test]
fn linear_readback_is_encoded_as_srgb_without_changing_alpha() {
    let mut destination = [0; 4];
    let layout = PixmapLayout::tightly_packed((1, 1), PixmapFormat::Rgba8).unwrap();
    let mut surface = PixmapMut::new(&mut destination, layout).unwrap();
    copy_readback_rows(
        &[0, 128, 255, 64],
        4,
        TextureFormat::Rgba8Unorm,
        &mut surface,
    )
    .unwrap();
    assert_eq!(destination, [0, 188, 255, 64]);
}

#[test]
fn unsupported_source_format_leaves_output_unchanged() {
    let mut destination = [99; 4];
    let mut surface = PixmapMut::bgra8(&mut destination, (1, 1)).unwrap();
    assert!(copy_readback_rows(&[0; 8], 8, TextureFormat::Rgba16Float, &mut surface).is_err());
    assert_eq!(destination, [99; 4]);
}
