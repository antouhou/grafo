#![cfg(feature = "cosmic-text")]

use grafo::core::colr::{Paint, PaintCommand};
use grafo::cosmic_text::{
    fontdb::{Database, Weight},
    CacheKey, CacheKeyFlags, Font,
};
use grafo::gradient::types::GradientRamp;
use grafo::{CosmicGlyphExtractor, Fill, GlyphContent, TransformInstance};
use skrifa::{
    raw::{tables::colr::Paint as FontPaint, TableProvider},
    FontRef, MetadataProvider,
};

const FONT_DATA: &[u8] = include_bytes!("../grafo-test-scenes/assets/BungeeSpice-Regular.ttf");

#[derive(Clone, Copy)]
enum ColorGraph {
    SiblingFills,
    SingularBrush,
    SingularClip,
    UnboundedFill,
    DegenerateSweep,
    NonconcentricRadial,
    MixedForegroundGradient,
}

fn gradient(data: &mut Vec<u8>) {
    data.extend_from_slice(&[
        4, 0, 0, 16, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 0, 0x40, 0, 0x40, 0, 0,
        1, 0x40, 0,
    ]);
}

fn table_position(data: &[u8], tag: &[u8; 4]) -> usize {
    let count = usize::from(u16::from_be_bytes(data[4..6].try_into().unwrap()));
    12 + data[12..12 + count * 16]
        .as_chunks::<16>()
        .0
        .iter()
        .position(|record| &record[..4] == tag)
        .unwrap()
        * 16
}

fn read_u32(data: &[u8], position: usize) -> u32 {
    u32::from_be_bytes(data[position..position + 4].try_into().unwrap())
}

fn checksum(data: &[u8]) -> u32 {
    data.chunks(4).fold(0_u32, |sum, bytes| {
        let mut word = [0; 4];
        word[..bytes.len()].copy_from_slice(bytes);
        sum.wrapping_add(u32::from_be_bytes(word))
    })
}

fn font(graph: ColorGraph) -> Font {
    let face = FontRef::new(FONT_DATA).unwrap();
    let base = face.charmap().map('G').unwrap();
    let colr = face.colr().unwrap();
    let (FontPaint::ColrLayers(layers), _) = colr.v1_base_glyph(base).unwrap() else {
        panic!("expected the fixture's layer list");
    };
    let (FontPaint::Glyph(outline), _) =
        colr.v1_layer(layers.first_layer_index() as usize).unwrap()
    else {
        panic!("expected the fixture's glyph layer");
    };
    let mut table = vec![0; 34];
    table[..2].copy_from_slice(&1_u16.to_be_bytes());
    table[14..18].copy_from_slice(&34_u32.to_be_bytes());
    table.extend_from_slice(&1_u32.to_be_bytes());
    table.extend_from_slice(&(base.to_u32() as u16).to_be_bytes());
    table.extend_from_slice(&10_u32.to_be_bytes());
    if matches!(graph, ColorGraph::UnboundedFill) {
        table.extend_from_slice(&[2, 0, 0, 0x40, 0]);
    } else {
        if matches!(graph, ColorGraph::SingularClip) {
            table.extend_from_slice(&[16, 0, 0, 8, 0, 0, 0x40, 0]);
        }
        table.extend_from_slice(&[10, 0, 0, 6]);
        table.extend_from_slice(&outline.glyph_id().to_u16().to_be_bytes());
        match graph {
            ColorGraph::SiblingFills
            | ColorGraph::NonconcentricRadial
            | ColorGraph::MixedForegroundGradient => {
                table[18..22].copy_from_slice(&56_u32.to_be_bytes());
                table.extend_from_slice(&[1, 2, 0, 0, 0, 0]);
                table.extend_from_slice(&[0, 0, 0, 2, 0, 0, 0, 12, 0, 0, 0, 25]);
                table.extend_from_slice(&[14, 0, 0, 8, 0, 100, 0, 0]);
                table.extend_from_slice(&[2, 0, 0, 0x40, 0]);
            }
            ColorGraph::SingularBrush => table.extend_from_slice(&[16, 0, 0, 8, 0, 0, 0x40, 0]),
            ColorGraph::SingularClip | ColorGraph::DegenerateSweep => {}
            ColorGraph::UnboundedFill => unreachable!(),
        }
        if matches!(graph, ColorGraph::NonconcentricRadial) {
            table.extend_from_slice(&[6, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0, 100, 0, 0, 2, 0]);
            table.extend_from_slice(&[0, 0, 2, 0, 0, 0, 0, 0x40, 0, 0x40, 0, 0, 1, 0x40, 0]);
        } else if matches!(graph, ColorGraph::DegenerateSweep) {
            table.extend_from_slice(&[8, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0]);
            table.extend_from_slice(&[0, 0, 2, 0, 0, 0, 0, 0x40, 0, 0x40, 0, 0, 1, 0x40, 0]);
        } else {
            gradient(&mut table);
            if matches!(graph, ColorGraph::MixedForegroundGradient) {
                let index = table.len() - 4;
                table[index..index + 2].copy_from_slice(&[0xff, 0xff]);
            }
        }
    }
    let mut data = FONT_DATA.to_vec();
    data.resize(data.len().next_multiple_of(4), 0);
    let offset = data.len() as u32;
    data.extend_from_slice(&table);
    let record = table_position(&data, b"COLR");
    data[record + 4..record + 8].copy_from_slice(&checksum(&table).to_be_bytes());
    data[record + 8..record + 12].copy_from_slice(&offset.to_be_bytes());
    data[record + 12..record + 16].copy_from_slice(&(table.len() as u32).to_be_bytes());
    let head = read_u32(&data, table_position(&data, b"head") + 8) as usize;
    data[head + 8..head + 12].fill(0);
    let adjustment = 0xB1B0AFBA_u32.wrapping_sub(checksum(&data));
    data[head + 8..head + 12].copy_from_slice(&adjustment.to_be_bytes());
    let mut database = Database::new();
    database.load_font_data(data);
    let id = database.faces().next().unwrap().id;
    Font::new(&database, id, Weight::NORMAL).unwrap()
}

fn key(font: &Font) -> CacheKey {
    let glyph = FontRef::new(font.data())
        .unwrap()
        .charmap()
        .map('G')
        .unwrap()
        .to_u32();
    CacheKey::new(
        font.id(),
        glyph as u16,
        f32::from(font.metrics().units_per_em),
        (0.0, 0.0),
        Weight::NORMAL,
        CacheKeyFlags::DISABLE_HINTING,
    )
    .0
}

#[test]
fn nested_font_layers_restore_the_brush_transform_between_siblings() {
    let font = font(ColorGraph::SiblingFills);
    let mut extractor = CosmicGlyphExtractor::default();
    let Some(GlyphContent::Colr(glyph)) = extractor.glyph_content(&font, &key(&font)) else {
        panic!("expected the complete color glyph");
    };
    let mut transform = TransformInstance::identity();
    let mut parents = Vec::new();
    let mut fills = 0;
    for command in glyph.commands {
        match command {
            PaintCommand::PushTransform(local) => {
                parents.push(transform);
                transform = local.then(&transform);
            }
            PaintCommand::PopTransform => transform = parents.pop().unwrap(),
            PaintCommand::Fill(Paint::Intrinsic(Fill::Gradient(_))) => {
                assert_eq!(transform.col3[0], 0.0);
                fills += 1;
            }
            PaintCommand::Fill(_) => fills += 1,
            _ => {}
        }
    }
    assert_eq!(fills, 2);
    glyph.to_bundle().unwrap();
}

#[test]
fn singular_brush_falls_back_while_a_singular_clip_stays_empty() {
    let mut extractor = CosmicGlyphExtractor::default();
    let brush = font(ColorGraph::SingularBrush);
    let Some(GlyphContent::Outline(events)) = extractor.glyph_content(&brush, &key(&brush)) else {
        panic!("expected the ordinary outline fallback");
    };
    assert!(!events.is_empty());
    let clip = font(ColorGraph::SingularClip);
    let Some(GlyphContent::Colr(glyph)) = extractor.glyph_content(&clip, &key(&clip)) else {
        panic!("expected an empty color glyph");
    };
    glyph.to_bundle().unwrap();
}

#[test]
fn unbounded_color_graph_uses_the_outline_fallback() {
    let font = font(ColorGraph::UnboundedFill);
    let mut extractor = CosmicGlyphExtractor::default();
    let Some(GlyphContent::Outline(events)) = extractor.glyph_content(&font, &key(&font)) else {
        panic!("expected the ordinary outline fallback");
    };
    assert!(!events.is_empty());
}

#[test]
fn equal_angle_padded_sweep_preserves_its_color_transition() {
    let font = font(ColorGraph::DegenerateSweep);
    let mut extractor = CosmicGlyphExtractor::default();
    let Some(GlyphContent::Colr(glyph)) = extractor.glyph_content(&font, &key(&font)) else {
        panic!("expected the padded sweep glyph");
    };
    let gradient = glyph
        .commands
        .iter()
        .find_map(|command| match command {
            PaintCommand::Fill(Paint::Intrinsic(Fill::Gradient(gradient))) => Some(gradient),
            _ => None,
        })
        .unwrap();
    assert_eq!(gradient.data().period_start, 0.0);
    assert_eq!(gradient.data().period_len, 1.0);
    let GradientRamp::Pending(source) = &gradient.data().ramp else {
        panic!("expected a two-color sweep");
    };
    let ramp = source.bake();
    let colors = ramp.as_slice();
    assert_ne!(colors.first(), colors.last());
    for (actual, expected) in [(colors[128], colors[0]), (colors[896], colors[1023])] {
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 0.000001);
        }
    }
    glyph.to_bundle().unwrap();
}

#[test]
fn approximate_paints_preserve_the_color_glyph_and_its_other_layers() {
    let mut extractor = CosmicGlyphExtractor::default();
    for graph in [
        ColorGraph::NonconcentricRadial,
        ColorGraph::MixedForegroundGradient,
    ] {
        let font = font(graph);
        let Some(GlyphContent::Colr(glyph)) = extractor.glyph_content(&font, &key(&font)) else {
            panic!("expected best-effort color extraction");
        };
        assert_eq!(
            glyph
                .commands
                .iter()
                .filter(|command| matches!(command, PaintCommand::Fill(_)))
                .count(),
            2
        );
        assert!(glyph.commands.iter().any(|command| matches!(
            command,
            PaintCommand::Fill(Paint::Intrinsic(Fill::Gradient(_)))
        )));
        glyph.to_bundle().unwrap();
    }
}
