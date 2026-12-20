use super::colr::font_face;
use crate::core::{color, GlyphBitmap, GlyphBitmapFormat};
use cosmic_text::{CacheKey, Font};
use png::{ColorType, Decoder, Transformations};
use skrifa::{
    bitmap::{BitmapData, BitmapFormat, BitmapGlyph, BitmapStrikes, Origin},
    instance::Size,
    GlyphId,
};
use std::io::Cursor;

const MAXIMUM_BITMAP_BYTES: usize = 64 * 1024 * 1024;

fn decode_png(data: &[u8], size: (u32, u32), pixels: &mut [u8]) -> Option<()> {
    let mut decoder = Decoder::new(Cursor::new(data));
    decoder.set_transformations(Transformations::ALPHA | Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    if (reader.info().width, reader.info().height) != size {
        return None;
    }
    let frame = reader.next_frame(pixels).ok()?;
    if (frame.width, frame.height) != size {
        return None;
    }
    match frame.color_type {
        ColorType::Rgba => {}
        ColorType::GrayscaleAlpha => {
            for index in (0..pixels.len() / 4).rev() {
                let gray = pixels[index * 2];
                let alpha = pixels[index * 2 + 1];
                pixels[index * 4..index * 4 + 4].copy_from_slice(&[gray, gray, gray, alpha]);
            }
        }
        _ => return None,
    }
    color::premultiply_rgba8_srgb_inplace(pixels);
    Some(())
}

fn from_glyph<'a>(
    glyph: &BitmapGlyph<'_>,
    font_size: f32,
    units_per_em: u16,
    pixels: &'a mut Vec<u8>,
) -> Option<GlyphBitmap<'a>> {
    if glyph.width == 0
        || glyph.height == 0
        || glyph.ppem_x <= 0.0
        || glyph.ppem_y <= 0.0
        || units_per_em == 0
    {
        return None;
    }
    let channels = if matches!(glyph.data, BitmapData::Mask(_)) {
        1
    } else {
        4
    };
    let byte_len = (glyph.width as usize)
        .checked_mul(glyph.height as usize)?
        .checked_mul(channels)?;
    if byte_len > MAXIMUM_BITMAP_BYTES {
        return None;
    }
    let scale_x = font_size / glyph.ppem_x;
    let scale_y = font_size / glyph.ppem_y;
    let font_scale = font_size / f32::from(units_per_em);
    let width = glyph.width as f32 * scale_x;
    let height = glyph.height as f32 * scale_y;
    let left = glyph.bearing_x * font_scale + glyph.inner_bearing_x * scale_x;
    let top = -(glyph.bearing_y * font_scale + glyph.inner_bearing_y * scale_y)
        - if glyph.placement_origin == Origin::BottomLeft {
            height
        } else {
            0.0
        };
    let bounds = [(left, top), (left + width, top + height)];
    if !bounds.iter().all(|&(x, y)| x.is_finite() && y.is_finite()) {
        return None;
    }
    pixels.resize(byte_len, 0);
    let format = match &glyph.data {
        BitmapData::Mask(mask) => {
            mask.decode_to_slice(glyph.width, glyph.height, pixels)
                .ok()?;
            GlyphBitmapFormat::Alpha8
        }
        BitmapData::Bgra(bytes) => {
            pixels.copy_from_slice(bytes.get(..byte_len)?);
            GlyphBitmapFormat::Bgra8
        }
        BitmapData::Png(bytes) => {
            decode_png(bytes, (glyph.width, glyph.height), pixels)?;
            GlyphBitmapFormat::Rgba8
        }
    };
    Some(GlyphBitmap {
        pixels,
        format,
        pixel_size: (glyph.width, glyph.height),
        bounds,
    })
}

pub(super) fn extract<'a>(
    font: &Font,
    key: &CacheKey,
    pixels: &'a mut Vec<u8>,
) -> Option<GlyphBitmap<'a>> {
    let font_size = f32::from_bits(key.font_size_bits);
    if !font_size.is_finite() || font_size <= 0.0 {
        return None;
    }
    let face = font_face(font)?;
    let glyph = [BitmapFormat::Sbix, BitmapFormat::Cbdt, BitmapFormat::Ebdt]
        .into_iter()
        .find_map(|format| {
            BitmapStrikes::with_format(&face, format)?
                .glyph_for_size(Size::new(font_size), GlyphId::new(u32::from(key.glyph_id)))
        })?;
    from_glyph(&glyph, font_size, font.metrics().units_per_em, pixels)
}

#[cfg(test)]
mod tests;
