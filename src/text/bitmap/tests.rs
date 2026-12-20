use super::from_glyph;
use crate::core::GlyphBitmapFormat;
use png::{ColorType, Encoder};
use skrifa::bitmap::{BitmapData, BitmapGlyph, MaskData, Origin};

fn glyph(data: BitmapData<'_>) -> BitmapGlyph<'_> {
    BitmapGlyph {
        data,
        bearing_x: 0.0,
        bearing_y: 0.0,
        inner_bearing_x: -1.0,
        inner_bearing_y: 3.0,
        ppem_x: 16.0,
        ppem_y: 16.0,
        advance: None,
        width: 2,
        height: 1,
        placement_origin: Origin::TopLeft,
    }
}

#[test]
fn native_pixels_keep_their_format_and_scale_only_the_logical_bounds() {
    let bgra = [0, 0, 128, 128, 0, 0, 255, 255];
    for (data, format, expected) in [
        (
            BitmapData::Mask(MaskData {
                bpp: 2,
                is_packed: false,
                data: &[0x60],
            }),
            GlyphBitmapFormat::Alpha8,
            &[85, 170][..],
        ),
        (BitmapData::Bgra(&bgra), GlyphBitmapFormat::Bgra8, &bgra[..]),
    ] {
        let mut pixels = Vec::new();
        let bitmap = from_glyph(&glyph(data), 32.0, 1000, &mut pixels).unwrap();
        assert_eq!(bitmap.pixels, expected);
        assert_eq!(bitmap.format, format);
        assert_eq!(bitmap.pixel_size, (2, 1));
        assert_eq!(bitmap.bounds, [(-2.0, -6.0), (2.0, -4.0)]);
    }
}

#[test]
fn png_color_and_grayscale_decode_to_linear_premultiplied_rgba() {
    for (source, color_type, expected) in [
        (
            &[255, 0, 0, 128, 0, 255, 0, 255][..],
            ColorType::Rgba,
            [188, 0, 0, 128, 0, 255, 0, 255],
        ),
        (
            &[255, 128, 128, 255][..],
            ColorType::GrayscaleAlpha,
            [188, 188, 188, 128, 128, 128, 128, 255],
        ),
    ] {
        let mut encoded = Vec::new();
        let mut encoder = Encoder::new(&mut encoded, 2, 1);
        encoder.set_color(color_type);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(source).unwrap();
        writer.finish().unwrap();
        let mut pixels = Vec::new();
        let bitmap =
            from_glyph(&glyph(BitmapData::Png(&encoded)), 16.0, 1000, &mut pixels).unwrap();
        assert_eq!(bitmap.format, GlyphBitmapFormat::Rgba8);
        assert_eq!(bitmap.pixels, expected);
    }
}

#[test]
fn oversized_bitmaps_are_rejected_before_allocating_pixels() {
    let mut glyph = glyph(BitmapData::Png(&[]));
    glyph.width = 32768;
    glyph.height = 32768;
    let mut pixels = Vec::new();
    assert!(from_glyph(&glyph, 16.0, 1000, &mut pixels).is_none());
    assert_eq!(pixels.capacity(), 0);
}
