use super::{font_face, paint, ColrGlyph, ColrPainter};
use crate::core::gradient::types::{GradientGeometry, GradientRamp};
use crate::core::{
    colr::{Paint, PaintCommand},
    BlendMode, Color, Fill, GlyphContent, TextSource, TransformInstance, Viewport,
};
use crate::scene::tests::TestTextureManager;
use crate::scene_state::{text::GlyphHandle, SceneState};
use crate::{CosmicGlyphExtractor, CosmicText};
use cosmic_text::{
    fontdb::Database, fontdb::Weight, Attrs, Buffer, CacheKey, CacheKeyFlags, Family, Font,
    FontSystem, Metrics, Shaping,
};
use lyon::algorithms::aabb;
use skrifa::{
    color::{
        Brush, Color as PaletteColor, ColorPainter, ColorStop, CompositeMode, Extend, Transform,
    },
    raw::{
        tables::colr::Paint as FontPaint,
        types::{BoundingBox, Point},
        TableProvider,
    },
    FontRef, MetadataProvider,
};
use std::sync::Arc;
use swash::scale::{outline::Outline, ScaleContext};

const FONT_DATA: &[u8] =
    include_bytes!("../../../grafo-test-scenes/assets/BungeeSpice-Regular.ttf");
const MONOCHROME_FONT_DATA: &[u8] = include_bytes!("../../../examples/ui_bench/assets/Inter.ttf");

fn font() -> Font {
    font_from_data(FONT_DATA)
}

fn font_from_data(data: &[u8]) -> Font {
    let mut database = Database::new();
    database.load_font_data(data.to_vec());
    let id = database.faces().next().unwrap().id;
    Font::new(&database, id, Weight::NORMAL).unwrap()
}

fn key(font: &Font, character: char, size: f32) -> CacheKey {
    let glyph_id = font_face(font)
        .unwrap()
        .charmap()
        .map(character)
        .unwrap()
        .to_u32();
    CacheKey::new(
        font.id(),
        glyph_id.try_into().unwrap(),
        size,
        (0.0, 0.0),
        Weight::NORMAL,
        CacheKeyFlags::DISABLE_HINTING,
    )
    .0
}

#[test]
fn extracts_real_colrv1_glyphs_and_loads_their_bundles() {
    let font = font();
    let mut extractor = CosmicGlyphExtractor::default();
    for character in "GRAFO".chars() {
        let key = key(&font, character, 36.0);
        let Some(GlyphContent::Colr(glyph)) = extractor.glyph_content(&font, &key) else {
            panic!("expected COLRv1 content for {character}");
        };
        assert!(!glyph.path_events.is_empty());
        assert!(glyph.commands.iter().any(|command| matches!(
            command,
            PaintCommand::Fill(Paint::Intrinsic(Fill::Gradient(_)))
        )));
        glyph.to_bundle().unwrap();
    }
}

#[test]
fn glyph_size_and_italic_apply_to_the_complete_paint_graph() {
    let font = font();
    let mut extractor = CosmicGlyphExtractor::default();
    let mut first_key = key(&font, 'A', 20.0);
    let Some(GlyphContent::Colr(glyph)) = extractor.glyph_content(&font, &first_key) else {
        panic!("expected COLR content");
    };
    let first_events = glyph.path_events.to_vec();
    let PaintCommand::PushTransform(first_transform) = glyph.commands[0] else {
        panic!("expected glyph size transform");
    };
    first_key.font_size_bits = 40.0_f32.to_bits();
    first_key.flags |= CacheKeyFlags::FAKE_ITALIC;
    let Some(GlyphContent::Colr(glyph)) = extractor.glyph_content(&font, &first_key) else {
        panic!("expected COLR content");
    };
    assert_eq!(glyph.path_events, first_events);
    let PaintCommand::PushTransform(second_transform) = glyph.commands[0] else {
        panic!("expected glyph size transform");
    };
    assert_eq!(second_transform.col0[0], first_transform.col0[0] * 2.0);
    assert_eq!(second_transform.col1[1], first_transform.col1[1] * 2.0);
    assert!(second_transform.col1[0] < 0.0);
    assert!(aabb::bounding_box(glyph.path_events.iter().copied()).min.y < 0.0);
    glyph.to_bundle().unwrap();
}

#[test]
fn monochrome_fallback_does_not_reuse_previous_color_commands() {
    let font = font();
    let mut extractor = CosmicGlyphExtractor::default();
    let letter = key(&font, 'A', 24.0);
    let Some(GlyphContent::Colr(first)) = extractor.glyph_content(&font, &letter) else {
        panic!("expected COLR content");
    };
    let events = first.path_events.to_vec();
    let command_count = first.commands.len();
    let monochrome = font_from_data(MONOCHROME_FONT_DATA);
    let monochrome_key = key(&monochrome, 'O', 24.0);
    assert!(matches!(
        extractor.glyph_content(&monochrome, &monochrome_key),
        Some(GlyphContent::Outline(_))
    ));
    let Some(GlyphContent::Colr(last)) = extractor.glyph_content(&font, &letter) else {
        panic!("expected COLR content");
    };
    assert_eq!(last.path_events, events);
    assert_eq!(last.commands.len(), command_count);
}

#[test]
fn extracts_foreground_references_with_the_other_color_layers() {
    let font_data = FONT_DATA;
    let face = FontRef::new(font_data).unwrap();
    let colr = face.colr().unwrap();
    let layer_count = colr.layer_list().unwrap().unwrap().num_layers();
    let paint_offset = (0..layer_count as usize)
        .find_map(|index| {
            let (FontPaint::Glyph(glyph), _) = colr.v1_layer(index).unwrap() else {
                return None;
            };
            let paint = glyph.paint().unwrap();
            matches!(paint, FontPaint::LinearGradient(_)).then(|| {
                paint.offset_data().as_bytes().as_ptr() as usize - font_data.as_ptr() as usize
            })
        })
        .unwrap();
    let mut data = font_data.to_vec();
    // Replace one shared fill with PaintSolid, foreground index, and alpha 0.5.
    data[paint_offset..paint_offset + 5].copy_from_slice(&[2, 0xff, 0xff, 0x20, 0]);
    let font = font_from_data(&data);
    let mut extractor = CosmicGlyphExtractor::default();
    let Some(GlyphContent::Colr(glyph)) = extractor.glyph_content(&font, &key(&font, 'G', 28.0))
    else {
        panic!("expected the complete color glyph");
    };
    assert!(glyph.commands.iter().any(|command| matches!(command,
        PaintCommand::Fill(Paint::TextFill { opacity }) if *opacity == 0.5
    )));
    assert!(glyph.commands.iter().any(|command| matches!(
        command,
        PaintCommand::Fill(Paint::Intrinsic(Fill::Gradient(_)))
    )));
    glyph.to_bundle().unwrap();
}

#[test]
fn cosmic_text_loads_color_glyphs_and_reuses_the_existing_cache() {
    let mut database = Database::new();
    database.load_font_data(FONT_DATA.to_vec());
    let mut fonts = FontSystem::new_with_locale_and_db("en-US".into(), database);
    let mut buffer = Buffer::new(&mut fonts, Metrics::new(28.0, 32.0));
    buffer.set_text(
        "GG",
        &Attrs::new().family(Family::Name("Bungee Spice")),
        Shaping::Advanced,
        None,
    );
    buffer.shape_until_scroll(&mut fonts, false);
    let mut source = CosmicText::new(&buffer, &mut fonts, None);
    let mut state = SceneState::new(
        Default::default(),
        Viewport {
            physical_size: (128, 128),
            scale_factor: 1.0,
        },
    );
    let first = source.next_glyph().unwrap();
    let texture_manager = TestTextureManager::default();
    let first = state
        .load_glyph(&mut source, &first.key, &texture_manager)
        .unwrap()
        .unwrap();
    let second = source.next_glyph().unwrap();
    let second = state
        .load_glyph(&mut source, &second.key, &texture_manager)
        .unwrap()
        .unwrap();
    let (GlyphHandle::Colr(first_bundle), GlyphHandle::Colr(second_bundle)) =
        (&first.handle, &second.handle)
    else {
        panic!("expected cached COLR bundles");
    };
    assert_eq!(first.cache_key, second.cache_key);
    assert!(Arc::ptr_eq(first_bundle, second_bundle));
    state.release_glyph(first.cache_key);
    state.release_glyph(second.cache_key);
    assert!(source.next_glyph().is_none());
}

fn collection() -> Vec<u8> {
    let mut data = b"ttcf\0\x01\0\0\0\0\0\x02\0\0\0\x14\0\0\0\0".to_vec();
    for (index, font) in [MONOCHROME_FONT_DATA, FONT_DATA].into_iter().enumerate() {
        let start = data.len();
        data[12 + index * 4..16 + index * 4].copy_from_slice(&(start as u32).to_be_bytes());
        data.extend_from_slice(font);
        let table_count = usize::from(u16::from_be_bytes(font[4..6].try_into().unwrap()));
        for table in 0..table_count {
            let offset_position = start + 12 + table * 16 + 8;
            let offset = u32::from_be_bytes(
                data[offset_position..offset_position + 4]
                    .try_into()
                    .unwrap(),
            );
            data[offset_position..offset_position + 4]
                .copy_from_slice(&(offset + start as u32).to_be_bytes());
        }
        data.resize(data.len().next_multiple_of(4), 0);
    }
    data
}

#[test]
fn collection_extraction_uses_the_resolved_face() {
    let mut database = Database::new();
    database.load_font_data(collection());
    let id = database.faces().find(|face| face.index == 1).unwrap().id;
    let font = Font::new(&database, id, Weight::NORMAL).unwrap();
    assert_eq!(font_face(&font).unwrap().ttc_index(), Some(1));
    let mut extractor = CosmicGlyphExtractor::default();
    let Some(GlyphContent::Colr(glyph)) = extractor.glyph_content(&font, &key(&font, 'G', 32.0))
    else {
        panic!("expected COLR content from the second collection face");
    };
    glyph.to_bundle().unwrap();
}

#[test]
fn descending_concentric_radial_brush_preserves_the_color_line() {
    let palette = [
        PaletteColor {
            red: 255,
            green: 0,
            blue: 0,
            alpha: 255,
        },
        PaletteColor {
            red: 0,
            green: 0,
            blue: 255,
            alpha: 128,
        },
    ];
    let color_stops = [
        ColorStop {
            offset: 0.0,
            palette_index: 0,
            alpha: 1.0,
        },
        ColorStop {
            offset: 1.0,
            palette_index: 1,
            alpha: 1.0,
        },
    ];
    let Some(Paint::Intrinsic(Fill::Gradient(gradient))) = paint::convert(
        Brush::RadialGradient {
            c0: Point::new(20.0, 30.0),
            r0: 100.0,
            c1: Point::new(20.0, 30.0),
            r1: 0.0,
            color_stops: &color_stops,
            extend: Extend::Pad,
        },
        &palette,
    ) else {
        panic!("expected an intrinsic radial gradient");
    };
    let GradientGeometry::Radial { center, radius } = gradient.data().geometry else {
        panic!("expected radial geometry");
    };
    assert_eq!(center, [20.0, -30.0]);
    assert_eq!(radius, [100.0, 100.0]);
    let GradientRamp::Pending(source) = &gradient.data().ramp else {
        panic!("expected a gradient ramp");
    };
    let ramp = source.bake();
    assert_eq!(
        ramp.as_slice().first(),
        Some(&Color::rgba(0, 0, 255, 128).to_linear_premultiplied_rgba())
    );
    assert_eq!(
        ramp.as_slice().last(),
        Some(&Color::rgb(255, 0, 0).to_linear_premultiplied_rgba())
    );
}

#[test]
fn concentric_radial_brush_keeps_stops_before_radius_zero() {
    let palette = [
        PaletteColor {
            red: 255,
            green: 0,
            blue: 0,
            alpha: 255,
        },
        PaletteColor {
            red: 0,
            green: 0,
            blue: 255,
            alpha: 255,
        },
    ];
    let color_stops = [
        ColorStop {
            offset: 0.0,
            palette_index: 0,
            alpha: 1.0,
        },
        ColorStop {
            offset: 1.0,
            palette_index: 1,
            alpha: 1.0,
        },
    ];
    let Some(Paint::Intrinsic(Fill::Gradient(gradient))) = paint::convert(
        Brush::RadialGradient {
            c0: Point::new(0.0, 0.0),
            r0: -50.0,
            c1: Point::new(0.0, 0.0),
            r1: 100.0,
            color_stops: &color_stops,
            extend: Extend::Pad,
        },
        &palette,
    ) else {
        panic!("expected an intrinsic radial gradient");
    };
    assert_eq!(gradient.data().period_start, -0.5);
    assert_eq!(gradient.data().period_len, 1.5);
    let GradientRamp::Pending(source) = &gradient.data().ramp else {
        panic!("expected a gradient ramp");
    };
    let ramp = source.bake();
    let expected_center =
        Color::from_srgb_f32(2.0 / 3.0, 0.0, 1.0 / 3.0).to_linear_premultiplied_rgba();
    for (actual, expected) in ramp.as_slice()[341].into_iter().zip(expected_center) {
        assert!((actual - expected).abs() < 0.00001);
    }
    let Some(Paint::Intrinsic(Fill::Gradient(gradient))) = paint::convert(
        Brush::RadialGradient {
            c0: Point::new(0.0, 0.0),
            r0: -100.0,
            c1: Point::new(0.0, 0.0),
            r1: -50.0,
            color_stops: &color_stops,
            extend: Extend::Repeat,
        },
        &palette,
    ) else {
        panic!("expected a repeating gradient with signed stop positions");
    };
    assert_eq!(gradient.data().period_start, -1.0);
    assert_eq!(gradient.data().period_len, 0.5);
}

#[test]
fn paint_graph_preserves_foreground_transforms_layers_and_rounded_clips() {
    let font = font();
    let mut context = ScaleContext::new();
    let mut outline = Outline::new();
    let mut glyph = ColrGlyph::default();
    let palette = [PaletteColor {
        red: 255,
        green: 0,
        blue: 0,
        alpha: 255,
    }];
    {
        let mut painter = ColrPainter {
            glyph: &mut glyph,
            scaler: context.builder(font.as_swash()).build(),
            outline: &mut outline,
            palette: &palette,
            has_failed: false,
        };
        painter.push_transform(Transform {
            xx: 1.0,
            yx: 0.5,
            xy: 0.25,
            yy: 1.0,
            dx: 4.0,
            dy: 6.0,
        });
        painter.push_layer(CompositeMode::Multiply);
        painter.push_clip_box(BoundingBox {
            x_min: -0.25,
            y_min: -0.75,
            x_max: 2.25,
            y_max: 3.5,
        });
        for (c1, radius) in [(Point::new(0.0, 0.0), 10.0), (Point::new(20.0, 30.0), 0.0)] {
            painter.fill(Brush::RadialGradient {
                c0: Point::new(0.0, 0.0),
                r0: radius,
                c1,
                r1: radius,
                color_stops: &[
                    ColorStop {
                        offset: 0.0,
                        palette_index: 0xffff,
                        alpha: 1.0,
                    },
                    ColorStop {
                        offset: 1.0,
                        palette_index: 0xffff,
                        alpha: 1.0,
                    },
                ],
                extend: Extend::Pad,
            });
        }
        painter.fill(Brush::LinearGradient {
            p0: Point::new(0.0, 0.0),
            p1: Point::new(8.0, 2.0),
            color_stops: &[
                ColorStop {
                    offset: 0.0,
                    palette_index: 0xffff,
                    alpha: 0.5,
                },
                ColorStop {
                    offset: 1.0,
                    palette_index: 0xffff,
                    alpha: 0.5,
                },
            ],
            extend: Extend::Pad,
        });
        painter.push_layer(CompositeMode::Unknown);
        painter.fill(Brush::LinearGradient {
            p0: Point::new(0.0, 0.0),
            p1: Point::new(8.0, 2.0),
            color_stops: &[
                ColorStop {
                    offset: 0.0,
                    palette_index: 0,
                    alpha: 1.0,
                },
                ColorStop {
                    offset: 1.0,
                    palette_index: 0,
                    alpha: 0.5,
                },
            ],
            extend: Extend::Unknown,
        });
        painter.pop_layer();
        painter.pop_clip();
        painter.pop_layer();
        painter.pop_transform();
        assert!(!painter.has_failed);
    }
    let bounds = aabb::bounding_box(glyph.events.iter().copied());
    assert_eq!(bounds.min, (-1.0, -4.0).into());
    assert_eq!(bounds.max, (3.0, 1.0).into());
    assert_eq!(glyph.commands.len(), 10);
    assert!(matches!(
        glyph.commands.as_slice(),
        [
            PaintCommand::PushTransform(_),
            PaintCommand::PushLayer(BlendMode::Multiply),
            PaintCommand::PushClip { .. },
            PaintCommand::Fill(Paint::TextFill { opacity: 0.5 }),
            PaintCommand::PushLayer(BlendMode::Clear),
            PaintCommand::Fill(Paint::Intrinsic(Fill::Gradient(_))),
            PaintCommand::PopLayer,
            PaintCommand::PopClip,
            PaintCommand::PopLayer,
            PaintCommand::PopTransform
        ]
    ));
    let PaintCommand::PushTransform(transform) = glyph.commands[0] else {
        panic!("expected the font transform");
    };
    assert_eq!(
        transform.as_cols(),
        TransformInstance::affine_2d(1.0, -0.5, -0.25, 1.0, 4.0, -6.0).as_cols()
    );
    glyph.borrow().to_bundle().unwrap();
}
