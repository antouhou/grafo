// I know I'm against very large files, but this particular one is fine. Easier to track all
//  visual regression tiles that way
use crate::caption_font;
use crate::expectations::PixelExpectation;
use crate::shaders::{
    BlurParams, DissolveParams, DropShadowParams, BOKEH_WGSL, CONSTANT_GRAY_WGSL,
    CONTENT_ALPHA_WGSL, DISSOLVE_MAP_WGSL, DISSOLVE_WGSL, HORIZONTAL_BLUR_WGSL,
    LEFT_CAPTURE_MARGIN_WGSL, PADDED_BACKDROP_SAMPLING_WGSL, PASSTHROUGH_WGSL, REFRACTION_WGSL,
    ROTATE_COLOR_CHANNELS_WGSL, SHADOW_TINT_WGSL, SHAPE_DROP_WGSL, VERTICAL_BLUR_WGSL,
    WAVE_DISTORTION_WGSL,
};
use futures::executor::block_on;
use futures::stream;
use futures::StreamExt;
use grafo::core::colr::{Glyph, Paint, PaintCommand};
use grafo::cosmic_text::{fontdb::Database, Attrs, Buffer, Family, FontSystem, Metrics, Shaping};
use grafo::lyon::math::Box2D;
use grafo::lyon::path::{FillRule, Path, PathEvent, Winding};
use grafo::{
    AlphaMode, BackdropCaptureArea, BackdropEffectConfig, BlendMode, BorderRadii, Bundle,
    BundleDrawOptions, BundleKey, Color, ColorInterpolation, ConicGradientDesc, CosmicText,
    DrawMode, EffectId, EffectInput, EffectInputSource, EffectPass, Fill, GeometryId, GlyphBitmap,
    GlyphBitmapFormat, GlyphContent, Gradient, GradientCommonDesc, GradientStop,
    GradientStopOffset, GradientStopPositions, GradientUnits, HueInterpolationMethod, LineCap,
    LinearGradientDesc, LinearGradientLine, NodeId, PositionedGlyph, RadialGradientDesc,
    RadialGradientSize, RgbEncoding, Scene, Shape, ShapeDrawOptions, ShapeKey,
    ShapeMaskEffectConfig, ShapeTextureFitMode, ShapeTextureOptions, SpreadMode,
    StrokeGeometryOptions, SubtreeEffectConfig, TextSource, TextureId, TextureManager,
    TextureMipmapMode, TextureMipmaps, TexturePixels, TextureSampling, TextureStorageFormat,
    TextureStreamError, TextureUploadFormat, TextureUploadLayout, TransformInstance,
};
use std::convert::Infallible;
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::io;
use std::slice;

// Grid layout

const TILE_SIZE: u32 = 80;
const COLUMNS: u32 = 10;
const ROWS: u32 = 14;

pub const CANVAS_WIDTH: u32 = TILE_SIZE * COLUMNS;
pub const CANVAS_HEIGHT: u32 = TILE_SIZE * ROWS;

const SUBTREE_BLUR_EFFECT_ID: EffectId = EffectId(1);
const SUBTREE_PASSTHROUGH_EFFECT_ID: EffectId = EffectId(2);
const SHAPE_DROP_EFFECT_ID: EffectId = EffectId(3);
const DROP_SHADOW_EFFECT_ID: EffectId = EffectId(4);
const SUBTREE_COLOR_CHANNEL_EFFECT_ID: EffectId = EffectId(5);
const BACKDROP_WAVE_DISTORTION_EFFECT_ID: EffectId = EffectId(6);
const BACKDROP_BLUR_EFFECT_ID: EffectId = EffectId(7);
const BACKDROP_COLOR_CHANNEL_EFFECT_ID: EffectId = EffectId(8);
const BACKDROP_PASSTHROUGH_EFFECT_ID: EffectId = EffectId(9);
const MASK_PASSTHROUGH_EFFECT_ID: EffectId = EffectId(10);
const SUBTREE_WAVE_DISTORTION_EFFECT_ID: EffectId = EffectId(11);
const SUBTREE_ALPHA_EFFECT_ID: EffectId = EffectId(12);
const DISSOLVE_EFFECT_ID: EffectId = EffectId(121);
const REFRACTION_EFFECT_ID: EffectId = EffectId(124);
const BOKEH_EFFECT_ID: EffectId = EffectId(127);
const CHECKERBOARD_TEXTURE_ID: TextureId = TextureId(100);
const SOLID_GREEN_TEXTURE_ID: TextureId = TextureId(101);
const BANDED_20X20_TEXTURE_ID: TextureId = TextureId(102);
const SOLID_RED_TEXTURE_ID: TextureId = TextureId(103);
const TRANSLUCENT_CHECKERBOARD_TEXTURE_ID: TextureId = TextureId(104);
const TRANSLUCENT_RED_TEXTURE_ID: TextureId = TextureId(105);
const HALF_GREEN_TEXTURE_ID: TextureId = TextureId(106);
const MOUNTAIN_TEXTURE_ID: TextureId = TextureId(121_000);
pub const CITY_TEXTURE_ID: TextureId = TextureId(121_001);
const BURN_MAP_ID: TextureId = TextureId(122_000);
const PIXEL_WIPE_MAP_ID: TextureId = TextureId(123_000);
const RIBBONS_TEXTURE_ID: TextureId = TextureId(124_000);
pub const FISHEYE_MAP_ID: TextureId = TextureId(125_000);
const FLUTED_MAP_ID: TextureId = TextureId(126_000);
pub const HEART_APERTURE_ID: TextureId = TextureId(128_000);
const STAR_APERTURE_ID: TextureId = TextureId(129_000);

/// Returns the top-left pixel of the tile. Tile numbers start at one.
pub fn tile_origin(tile_number: u32) -> (f32, f32) {
    let index = tile_number - 1;
    let column = index % COLUMNS;
    let row = index / COLUMNS;
    ((column * TILE_SIZE) as f32, (row * TILE_SIZE) as f32)
}

struct RepeatedOutline<'a> {
    bounds: Box2D,
    key: &'static str,
    events: &'a [PathEvent],
    positions: slice::Iter<'a, (f32, f32)>,
}

struct BitmapGlyphs<'a> {
    key: &'static str,
    format: GlyphBitmapFormat,
    pixels: &'a [u8],
    positions: slice::Iter<'a, (f32, f32)>,
}

impl TextSource for BitmapGlyphs<'_> {
    type GlyphKey = &'static str;

    fn bounds(&self) -> Option<Box2D> {
        Some(Box2D::new((0.0, 0.0).into(), (44.0, 20.0).into()))
    }

    fn next_glyph(&mut self) -> Option<PositionedGlyph<Self::GlyphKey>> {
        Some(PositionedGlyph {
            key: self.key,
            position: *self.positions.next()?,
        })
    }

    fn glyph_content(&mut self, _: &Self::GlyphKey) -> Option<GlyphContent<'_>> {
        Some(GlyphContent::Bitmap(GlyphBitmap {
            pixels: self.pixels,
            format: self.format,
            pixel_size: (2, 2),
            bounds: [(-2.0, -18.0), (18.0, 2.0)],
        }))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum VectorGlyphKind {
    Outline,
    Colr,
}

struct VectorGlyphs<'a> {
    bounds: Box2D,
    key: &'static str,
    events: &'a [PathEvent],
    commands: &'a [PaintCommand],
    glyphs: slice::Iter<'a, PositionedGlyph<VectorGlyphKind>>,
}

impl TextSource for VectorGlyphs<'_> {
    type GlyphKey = (&'static str, VectorGlyphKind);

    fn bounds(&self) -> Option<Box2D> {
        Some(self.bounds)
    }

    fn next_glyph(&mut self) -> Option<PositionedGlyph<Self::GlyphKey>> {
        let glyph = self.glyphs.next()?;
        Some(PositionedGlyph {
            key: (self.key, glyph.key),
            position: glyph.position,
        })
    }

    fn glyph_content(&mut self, key: &Self::GlyphKey) -> Option<GlyphContent<'_>> {
        Some(match key.1 {
            VectorGlyphKind::Outline => GlyphContent::Outline(self.events),
            VectorGlyphKind::Colr => GlyphContent::Colr(Glyph {
                path_events: self.events,
                commands: self.commands,
            }),
        })
    }
}

impl TextSource for RepeatedOutline<'_> {
    type GlyphKey = &'static str;

    fn bounds(&self) -> Option<Box2D> {
        Some(self.bounds)
    }

    fn next_glyph(&mut self) -> Option<PositionedGlyph<Self::GlyphKey>> {
        Some(PositionedGlyph {
            key: self.key,
            position: *self.positions.next()?,
        })
    }

    fn glyph_content(&mut self, _: &Self::GlyphKey) -> Option<GlyphContent<'_>> {
        Some(GlyphContent::Outline(self.events))
    }
}

fn tile_91_cached_glyphs(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(91);
    let mut path = Path::builder();
    path.add_rectangle(
        &Box2D::new((0.0, 0.0).into(), (12.0, 16.0).into()),
        Winding::Positive,
    );
    path.add_rectangle(
        &Box2D::new((4.0, 4.0).into(), (8.0, 12.0).into()),
        Winding::Negative,
    );
    let events: Vec<_> = path.build().iter().collect();
    let transform = TransformInstance::translation(origin_x, origin_y);
    let parent = scene
        .add_clipping_rect([(6.0, 6.0), (65.0, 71.0)], None, Some(transform), true)
        .unwrap();
    let first_positions = [(10.0, 10.0), (30.0, 10.0), (58.0, 10.0)];
    let text = scene
        .add_shape(
            Shape::rect([(6.0, 6.0), (65.0, 35.0)]),
            Some(parent),
            None,
            ShapeDrawOptions::new().transform(transform),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect([(48.0, 8.0), (54.0, 14.0)]),
            Some(text),
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(255, 0, 0))
                .transform(transform),
        )
        .unwrap();
    scene
        .replace_with_text(
            text,
            RepeatedOutline {
                key: "visual-regression-ring",
                events: &events,
                bounds: Box2D::new((6.0, 6.0).into(), (70.0, 35.0).into()),
                positions: first_positions.iter(),
            },
            BundleDrawOptions::new()
                .default_color(Color::rgb(255, 0, 0))
                .transform(transform),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            text,
            DROP_SHADOW_EFFECT_ID,
            bytemuck::bytes_of(&DropShadowParams {
                radius: 4.0,
                sigma: 1.5,
                offset: [2.0, 3.0],
                color: [0.0, 0.0, 0.0, 0.6],
            }),
            &[],
            ShapeMaskEffectConfig::new().outset(8.0),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            text,
            SUBTREE_COLOR_CHANNEL_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::new(),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect([(6.0, 42.0), (65.0, 71.0)]),
            Some(parent),
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(255, 0, 0))
                .transform(transform),
        )
        .unwrap();
    let second_positions = [(10.0, 46.0), (30.0, 46.0), (58.0, 46.0)];
    let container = scene
        .add_shape(
            Shape::rect([(6.0, 42.0), (65.0, 71.0)]),
            Some(parent),
            None,
            ShapeDrawOptions::new().transform(transform),
        )
        .unwrap();
    let text = scene
        .add_text(
            RepeatedOutline {
                key: "visual-regression-ring",
                events: &events,
                bounds: Box2D::new((6.0, 42.0).into(), (70.0, 71.0).into()),
                positions: second_positions.iter(),
            },
            Some(container),
            BundleDrawOptions::new().transform(transform),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            text,
            BACKDROP_COLOR_CHANNEL_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::default(),
        )
        .unwrap();
    scene
        .replace_with_clipping_rect(
            container,
            [(6.0, 42.0), (65.0, 71.0)],
            Some(transform),
            true,
        )
        .unwrap();
    [
        (12, 12, [0, 255, 0], "t91_first_glyph_subtree_effect"),
        (32, 12, [0, 255, 0], "t91_repeated_glyph_subtree_effect"),
        (
            50,
            12,
            [170, 170, 170],
            "t91_text_replacement_removes_child",
        ),
        (16, 18, [170, 170, 170], "t91_rectangle_shadow_in_counter"),
        (
            27,
            24,
            [170, 170, 170],
            "t91_rectangle_shadow_between_glyphs",
        ),
        (12, 48, [0, 255, 0], "t91_first_glyph_backdrop"),
        (32, 48, [0, 255, 0], "t91_repeated_glyph_backdrop"),
        (16, 54, [0, 255, 0], "t91_backdrop_covers_counter"),
        (63, 48, [0, 255, 0], "t91_glyph_inside_clip"),
        (68, 48, [255, 255, 255], "t91_glyph_outside_clip"),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
    })
    .collect()
}

/// Captures sample overflowing content before the final crop; nested filters keep canvas gradients.
fn tile_90_bounded_effect_targets(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(90);
    let options =
        ShapeDrawOptions::new().transform(TransformInstance::translation(origin_x, origin_y));
    scene
        .load_effect(
            EffectId(90_001),
            &[EffectPass {
                source: LEFT_CAPTURE_MARGIN_WGSL,
                inputs: &[EffectInput {
                    name: "image",
                    source: EffectInputSource::Backdrop,
                }],
            }],
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect([(4.0, 4.0), (76.0, 36.0)]),
            None,
            None,
            options.clone().color(Color::BLACK),
        )
        .unwrap();
    let group = scene
        .add_shape(
            Shape::rect([(32.0, 8.0), (64.0, 32.0)]),
            None,
            None,
            options.clone().clips_children(false),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect([(20.0, 8.0), (32.0, 32.0)]),
            Some(group),
            None,
            options.clone().color(Color::rgb(255, 0, 0)),
        )
        .unwrap();
    let panel = scene
        .add_shape(
            Shape::rect([(32.0, 8.0), (64.0, 32.0)]),
            Some(group),
            None,
            options.clone(),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            panel,
            EffectId(90_001),
            &[],
            &[],
            BackdropEffectConfig::new().padding(8.0),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            panel,
            SUBTREE_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::new(),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            group,
            SUBTREE_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::new().outset(4.0).downsample(0.5),
        )
        .unwrap();

    let parent = scene
        .add_shape(
            Shape::rounded_rect([(4.0, 42.0), (76.0, 76.0)], BorderRadii::new(6.0)),
            None,
            None,
            options.clone().color(Color::rgb(30, 180, 60)),
        )
        .unwrap();
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common_canvas((255, 0, 0), (0, 0, 255), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [origin_x + 12.0, origin_y],
            end: [origin_x + 68.0, origin_y],
        },
    })
    .unwrap();
    let inner = scene
        .add_shape(
            Shape::rounded_rect([(12.0, 48.0), (68.0, 70.0)], BorderRadii::new(4.0)),
            Some(parent),
            None,
            options.fill(Fill::Gradient(gradient)),
        )
        .unwrap();
    for node in [parent, inner] {
        scene
            .set_subtree_effect(
                node,
                SUBTREE_PASSTHROUGH_EFFECT_ID,
                &[],
                &[],
                SubtreeEffectConfig::new().outset(2.0).downsample(0.5),
            )
            .unwrap();
    }
    [
        (
            34,
            20,
            [255, 0, 0],
            2,
            "t90_nested_capture_reads_overflow_before_crop",
        ),
        (25, 20, [0, 0, 0], 2, "t90_final_content_crops_overflow"),
        (46, 20, [0, 0, 0], 2, "t90_capture_keeps_base_origin"),
        (
            16,
            60,
            [234, 0, 21],
            8,
            "t90_nested_downsample_canvas_gradient_left",
        ),
        (
            63,
            60,
            [21, 0, 234],
            8,
            "t90_nested_downsample_canvas_gradient_right",
        ),
        (
            8,
            60,
            [30, 180, 60],
            2,
            "t90_parent_resumes_after_nested_target",
        ),
        (40, 40, [255; 3], 2, "t90_content_padding_stays_transparent"),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], tolerance, label)| {
        PixelExpectation::opaque_approx(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            tolerance,
            label,
        )
    })
    .collect()
}

fn tile_87_rectangle_pixel_coverage(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(87);
    for (bounds, color) in [
        ([(6.0, 8.0), (7.0, 9.0)], Color::rgb(255, 0, 0)),
        ([(15.25, 8.0), (15.75, 34.0)], Color::rgb(0, 255, 0)),
        ([(5.0, 40.125), (34.0, 40.375)], Color::rgb(255, 0, 0)),
        ([(45.25, 12.25), (45.75, 12.75)], Color::rgb(0, 0, 255)),
        ([(45.25, 30.75), (70.75, 60.25)], Color::BLACK),
    ] {
        scene
            .add_shape(
                Shape::rect(bounds),
                None,
                None,
                ShapeDrawOptions::new()
                    .color(color)
                    .transform(TransformInstance::translation(origin_x, origin_y)),
            )
            .unwrap();
    }
    scene
        .add_shape(
            Shape::rect([(0.0, 0.0), (0.5, 20.0)]),
            None,
            None,
            ShapeDrawOptions::new()
                .color(Color::BLACK)
                .transform(TransformInstance::affine_2d(
                    -1.0,
                    0.0,
                    0.0,
                    1.0,
                    origin_x + 25.75,
                    origin_y + 8.0,
                )),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect([(999_980.0, 60.0), (1_000_000.0, 68.0)]),
            None,
            None,
            ShapeDrawOptions::new()
                .color(Color::BLACK)
                .transform(TransformInstance::affine_2d(
                    1.1,
                    0.0,
                    0.0,
                    1.0,
                    origin_x - 1_099_970.0,
                    origin_y,
                )),
        )
        .unwrap();
    [
        (6, 8, [255, 0, 0], "t87_aligned_pixel"),
        (5, 8, [255; 3], "t87_no_outer_coverage"),
        (15, 16, [188, 255, 188], "t87_half_pixel_strip"),
        (16, 16, [255; 3], "t87_strip_neighbor"),
        (25, 16, [188; 3], "t87_reflected_strip"),
        (15, 40, [255, 225, 225], "t87_quarter_pixel_row"),
        (45, 12, [225, 225, 255], "t87_subpixel_corner"),
        (45, 40, [137; 3], "t87_fractional_side"),
        (55, 60, [225; 3], "t87_fractional_bottom"),
        (45, 30, [233; 3], "t87_fractional_corner"),
        (55, 40, [0; 3], "t87_solid_interior"),
        (30, 64, [252; 3], "t87_large_translation_edge"),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
        .with_tolerance(2)
    })
    .collect()
}

fn tile_88_rectangle_coverage_materials(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(88);
    let options =
        ShapeDrawOptions::new().transform(TransformInstance::translation(origin_x, origin_y));
    for (bounds, material) in [
        (
            [(5.75, 5.0), (6.0, 30.0)],
            options
                .clone()
                .background_texture_id(SOLID_GREEN_TEXTURE_ID),
        ),
        (
            [(15.75, 5.0), (16.0, 30.0)],
            options.clone().foreground_texture_id(SOLID_RED_TEXTURE_ID),
        ),
        (
            [(25.75, 5.0), (44.0, 30.0)],
            options.clone().background_texture(
                ShapeTextureOptions::new(SOLID_GREEN_TEXTURE_ID)
                    .fit_mode(ShapeTextureFitMode::Contain),
            ),
        ),
        (
            [(60.75, 5.0), (61.0, 30.0)],
            options.clone().background_texture(
                ShapeTextureOptions::new(SOLID_GREEN_TEXTURE_ID)
                    .fit_mode(ShapeTextureFitMode::Cover),
            ),
        ),
        (
            [(70.75, 16.0), (71.0, 17.0)],
            options.clone().background_texture(
                ShapeTextureOptions::new(SOLID_GREEN_TEXTURE_ID)
                    .fit_mode(ShapeTextureFitMode::OriginalSize),
            ),
        ),
        (
            [(50.75, 5.0), (51.0, 30.0)],
            options
                .clone()
                .background_texture_id(SOLID_GREEN_TEXTURE_ID)
                .foreground_texture_id(TRANSLUCENT_RED_TEXTURE_ID),
        ),
    ] {
        scene
            .add_shape(Shape::rect(bounds), None, None, material)
            .unwrap();
    }
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common_canvas((255, 0, 0), (0, 0, 255), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [origin_x + 5.75, origin_y],
            end: [origin_x + 35.75, origin_y],
        },
    })
    .unwrap();
    scene
        .add_shape(
            Shape::rect([(5.75, 40.0), (35.75, 60.0)]),
            None,
            None,
            options.fill(Fill::Gradient(gradient)),
        )
        .unwrap();
    let mut perspective = TransformInstance::identity();
    perspective.col0[3] = 0.015;
    let transform = perspective
        .then(&TransformInstance::rotation_z_deg(20.0))
        .then(&TransformInstance::translation(
            origin_x + 48.0,
            origin_y + 47.0,
        ));
    scene
        .add_shape(
            Shape::rect([(0.0, 0.0), (22.0, 14.0)]),
            None,
            None,
            ShapeDrawOptions::new()
                .background_texture_id(CHECKERBOARD_TEXTURE_ID)
                .transform(transform),
        )
        .unwrap();
    [
        (5, 16, [225, 255, 225], "t88_background_edge"),
        (15, 16, [255, 225, 225], "t88_foreground_edge"),
        (25, 16, [225, 255, 225], "t88_contain_edge"),
        (30, 6, [255; 3], "t88_contain_letterbox"),
        (50, 16, [240, 240, 225], "t88_layered_edge"),
        (60, 16, [225, 255, 225], "t88_cover_edge"),
        (70, 16, [225, 255, 225], "t88_original_size_edge"),
        (5, 48, [255, 225, 225], "t88_gradient_edge"),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
        .with_tolerance(2)
    })
    .collect()
}

fn tile_89_rectangle_coverage_effects(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(89);
    let options =
        ShapeDrawOptions::new().transform(TransformInstance::translation(origin_x, origin_y));
    let background = scene
        .add_shape(
            Shape::rect([(0.0, 0.0), (80.0, 80.0)]),
            None,
            None,
            options.clone().color(Color::BLACK),
        )
        .unwrap();
    for (left, has_subtree_effect) in [(5.75, false), (15.75, true)] {
        let node = scene
            .add_shape(
                Shape::rect([(left, 5.0), (left + 0.25, 30.0)]),
                Some(background),
                None,
                options.clone(),
            )
            .unwrap();
        scene
            .set_shape_mask_effect(
                node,
                MASK_PASSTHROUGH_EFFECT_ID,
                &[],
                &[],
                ShapeMaskEffectConfig::default(),
            )
            .unwrap();
        if has_subtree_effect {
            scene
                .set_subtree_effect(
                    node,
                    SUBTREE_PASSTHROUGH_EFFECT_ID,
                    &[],
                    &[],
                    SubtreeEffectConfig::default(),
                )
                .unwrap();
        }
    }
    scene
        .add_shape(
            Shape::rect([(40.0, 5.0), (75.0, 30.0)]),
            Some(background),
            None,
            options.clone().color(Color::rgb(255, 0, 0)),
        )
        .unwrap();
    let panel = scene
        .add_shape(
            Shape::rect([(45.75, 5.0), (60.25, 30.0)]),
            Some(background),
            None,
            options.clone(),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            panel,
            BACKDROP_COLOR_CHANNEL_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::default(),
        )
        .unwrap();
    let clip = scene
        .add_shape(
            Shape::rounded_rect([(5.0, 40.0), (70.0, 72.0)], BorderRadii::new(8.0)),
            Some(background),
            None,
            options.clone(),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect([(15.75, 30.0), (16.0, 78.0)]),
            Some(clip),
            None,
            options
                .clone()
                .background_texture_id(SOLID_GREEN_TEXTURE_ID),
        )
        .unwrap();
    let mask = scene
        .add_shape(
            Shape::rect([(35.75, 45.25), (60.25, 65.75)]),
            Some(clip),
            None,
            options,
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            mask,
            MASK_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            ShapeMaskEffectConfig::new().downsample(0.5),
        )
        .unwrap();
    [
        (5, 16, [137; 3], "t89_rectangle_mask_edge"),
        (15, 16, [137; 3], "t89_mask_in_subtree_effect"),
        (45, 16, [225, 137, 0], "t89_backdrop_edge"),
        (50, 16, [0, 255, 0], "t89_backdrop_interior"),
        (15, 50, [0, 137, 0], "t89_texture_in_stencil"),
        (15, 38, [0; 3], "t89_stencil_clips_strip"),
        (45, 55, [255; 3], "t89_downsampled_rectangle_mask"),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
        .with_tolerance(2)
    })
    .collect()
}

fn tile_84_mixed_command_replacement(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(84);
    let options =
        ShapeDrawOptions::new().transform(TransformInstance::translation(origin_x, origin_y));
    let initial = Shape::rect([(5.0, 5.0), (30.0, 30.0)]);
    let parent = scene
        .add_shape(&initial, None, None, options.clone())
        .unwrap();
    let child = scene
        .add_shape(&initial, Some(parent), None, options.clone())
        .unwrap();
    let lower = scene
        .add_shape(&initial, None, None, options.clone())
        .unwrap();
    scene
        .load_shape(
            Shape::rect([(5.0, 5.0), (55.0, 30.0)]),
            ShapeKey(84_001),
            Some(GeometryId(84_002)),
        )
        .unwrap();
    let replacement = Shape::rounded_rect([(10.0, 45.0), (70.0, 70.0)], BorderRadii::new(4.0));
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common_canvas((220, 30, 30), (30, 30, 220), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [origin_x + 10.0, origin_y + 55.0],
            end: [origin_x + 70.0, origin_y + 55.0],
        },
    })
    .unwrap();
    scene
        .replace_with_clipping_rect(
            parent,
            [(10.0, 5.0), (50.0, 35.0)],
            options.compositing.transform,
            true,
        )
        .unwrap();
    scene
        .replace_with_cached_shape(
            child,
            ShapeKey(84_001),
            options
                .clone()
                .background_texture_id(SOLID_GREEN_TEXTURE_ID),
        )
        .unwrap();
    scene
        .replace_with_shape(
            lower,
            &replacement,
            None,
            options.fill(Fill::Gradient(gradient)),
        )
        .unwrap();
    [
        (8, 15, [255, 255, 255], 5, "t84_clip_left_edge"),
        (20, 15, [0, 255, 0], 5, "t84_child_texture"),
        (53, 15, [255, 255, 255], 5, "t84_clip_right_edge"),
        (15, 55, [200, 30, 50], 45, "t84_gradient_red"),
        (65, 55, [50, 30, 200], 45, "t84_gradient_blue"),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], tolerance, label)| {
        PixelExpectation::opaque_approx(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            tolerance,
            label,
        )
    })
    .collect()
}

fn tile_85_replacement_preserves_effects_and_children(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(85);
    let options =
        ShapeDrawOptions::new().transform(TransformInstance::translation(origin_x, origin_y));
    scene
        .add_shape(
            Shape::rect([(5.0, 5.0), (75.0, 70.0)]),
            None,
            None,
            options.clone().color(Color::rgb(50, 180, 80)),
        )
        .unwrap();
    let parent = scene
        .add_shape(
            Shape::rect([(10.0, 10.0), (30.0, 30.0)]),
            None,
            None,
            options.clone(),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect([(35.0, 30.0), (45.0, 40.0)]),
            Some(parent),
            None,
            options.clone().color(Color::rgb(220, 30, 30)),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            parent,
            SHAPE_DROP_EFFECT_ID,
            &[],
            &[],
            ShapeMaskEffectConfig::new().outset(6.0),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            parent,
            BACKDROP_COLOR_CHANNEL_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::default(),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            parent,
            SUBTREE_COLOR_CHANNEL_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    scene
        .replace_with_shape(
            parent,
            Shape::rounded_rect([(30.0, 25.0), (50.0, 45.0)], BorderRadii::new(3.0)),
            None,
            options,
        )
        .unwrap();
    [
        (15, 15, [50, 180, 80], "t85_old_geometry_removed"),
        (33, 35, [180, 80, 50], "t85_backdrop_preserved"),
        (46, 43, [0, 255, 0], "t85_geometry_effect"),
        (53, 35, [255, 0, 0], "t85_effect_bounds"),
        (38, 35, [30, 220, 30], "t85_child_preserved"),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
    })
    .collect()
}

fn tile_86_negative_w_shapes_and_effects(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(86);
    let parent = scene
        .add_clipping_rect(
            [(5.0, 5.0), (70.0, 70.0)],
            None,
            Some(TransformInstance::translation(origin_x, origin_y)),
            true,
        )
        .unwrap();
    let mut transform = TransformInstance::translation(origin_x, origin_y);
    transform.col3[3] = -1.0;
    scene
        .add_shape(
            Shape::rect([(0.0, 10.0), (35.0, 35.0)]),
            Some(parent),
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(220, 30, 30))
                .transform(transform),
        )
        .unwrap();
    let effect_shape = scene
        .add_shape(
            Shape::rect([(45.0, 10.0), (65.0, 30.0)]),
            Some(parent),
            None,
            ShapeDrawOptions::new().transform(transform),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            effect_shape,
            SHAPE_DROP_EFFECT_ID,
            &[],
            &[],
            ShapeMaskEffectConfig::new().outset(12.0),
        )
        .unwrap();
    [
        (3, 22, [255, 255, 255], "t86_negative_w_shape_respects_clip"),
        (
            22,
            22,
            [220, 30, 30],
            "t86_negative_w_shape_projects_forward",
        ),
        (40, 22, [255, 255, 255], "t86_gap_between_shape_and_effect"),
        (
            62,
            26,
            [0, 0, 255],
            "t86_negative_w_shape_mask_effect_projects_forward",
        ),
        (
            74,
            26,
            [255, 255, 255],
            "t86_negative_w_shape_mask_effect_respects_clip",
        ),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
    })
    .collect()
}

/// Each row checks a backdrop's color, child clip, and following sibling.
fn tile_74_backdrop_stencil_ordering(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(74);
    let outer_id = scene
        .add_shape(
            Shape::rounded_rect(
                [
                    (origin_x + 5.0, origin_y + 5.0),
                    (origin_x + 75.0, origin_y + 75.0),
                ],
                BorderRadii::new(8.0),
            ),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(185, 185, 220)),
        )
        .unwrap();
    let clip_id = scene
        .add_clipping_rect(
            [
                (origin_x + 10.0, origin_y + 10.0),
                (origin_x + 70.0, origin_y + 70.0),
            ],
            Some(outer_id),
            None::<TransformInstance>,
            true,
        )
        .unwrap();
    let mut expectations = Vec::new();

    for (row, is_leaf, clips_children) in [(0, true, true), (1, false, true), (2, false, false)] {
        let panel_top = origin_y + 12.0 + row as f32 * 20.0;
        let panel_id = scene
            .add_shape(
                Shape::rounded_rect(
                    [
                        (origin_x + 25.0, panel_top),
                        (origin_x + 55.0, panel_top + 16.0),
                    ],
                    BorderRadii::new(4.0),
                ),
                Some(clip_id),
                None,
                ShapeDrawOptions::new()
                    .color(Color::rgb(50, 180, 50))
                    .clips_children(clips_children),
            )
            .unwrap();
        scene
            .set_backdrop_effect(
                panel_id,
                BACKDROP_PASSTHROUGH_EFFECT_ID,
                &[],
                &[],
                BackdropEffectConfig::default(),
            )
            .unwrap();
        scene
            .add_shape(
                Shape::rect([
                    (origin_x, panel_top + 5.0),
                    (origin_x + 80.0, panel_top + 9.0),
                ]),
                Some(if is_leaf { clip_id } else { panel_id }),
                None,
                ShapeDrawOptions::new().color(Color::rgb(230, 70, 70)),
            )
            .unwrap();
        scene
            .add_shape(
                Shape::rect([
                    (origin_x, panel_top + 11.0),
                    (origin_x + 80.0, panel_top + 14.0),
                ]),
                Some(clip_id),
                None,
                ShapeDrawOptions::new().color(Color::rgb(230, 200, 50)),
            )
            .unwrap();

        let outside_panel_color = if !is_leaf && clips_children {
            [185, 185, 220]
        } else {
            [230, 70, 70]
        };
        for (x, y, color, label) in [
            (40, 2, [50, 180, 50], "t74_backdrop_color_after_increment"),
            (40, 6, [230, 70, 70], "t74_child_or_sibling_inside_backdrop"),
            (
                15,
                6,
                outside_panel_color,
                "t74_child_or_sibling_outside_backdrop",
            ),
            (8, 6, [185, 185, 220], "t74_inherited_scissor_clips_child"),
            (2, 6, [255, 255, 255], "t74_inherited_stencil_clips_child"),
            (
                40,
                12,
                [230, 200, 50],
                "t74_sibling_after_backdrop_decrement",
            ),
            (15, 12, [230, 200, 50], "t74_sibling_outside_backdrop"),
            (8, 12, [185, 185, 220], "t74_sibling_keeps_inherited_clip"),
        ] {
            expectations.push(PixelExpectation::opaque(
                origin_x as u32 + x,
                panel_top as u32 + y,
                color[0],
                color[1],
                color[2],
                label,
            ));
        }
    }

    scene
        .add_shape(
            Shape::rect([
                (origin_x, origin_y + 71.0),
                (origin_x + 80.0, origin_y + 74.0),
            ]),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 120, 40)),
        )
        .unwrap();
    for x in [2, 40] {
        expectations.push(PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + 72,
            220,
            120,
            40,
            "t74_sibling_after_outer_clip_restoration",
        ));
    }
    expectations
}

/// Red stays inside yellow; blue escapes green but stays inside purple.
/// Orange inherits the outer clip after both subtrees; the dark circle crosses it.
fn tile_70_stencil_restoration_across_empty_and_overflow_parents(
    scene: &mut Scene,
) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(70);
    let outer_id = scene
        .add_shape(
            Shape::rounded_rect(
                [
                    (origin_x + 5.0, origin_y + 5.0),
                    (origin_x + 75.0, origin_y + 75.0),
                ],
                BorderRadii::new(8.0),
            ),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(180, 180, 220)),
        )
        .unwrap();

    // Empty geometry leaves the inherited stencil unchanged for its descendants.
    let empty_parent_id = scene
        .add_shape(
            Shape::builder().build(),
            Some(outer_id),
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    let nested_clip_id = scene
        .add_shape(
            Shape::rounded_rect(
                [
                    (origin_x + 12.0, origin_y + 12.0),
                    (origin_x + 50.0, origin_y + 39.0),
                ],
                BorderRadii::new(6.0),
            ),
            Some(empty_parent_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(245, 215, 120)),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rounded_rect(
                [
                    (origin_x + 27.0, origin_y + 11.0),
                    (origin_x + 59.0, origin_y + 43.0),
                ],
                BorderRadii::new(16.0),
            ),
            Some(nested_clip_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 60, 60)),
        )
        .unwrap();

    let overflow_parent_id = scene
        .add_shape(
            Shape::rounded_rect(
                [
                    (origin_x + 12.0, origin_y + 43.0),
                    (origin_x + 38.0, origin_y + 66.0),
                ],
                BorderRadii::new(4.0),
            ),
            Some(outer_id),
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(100, 200, 120))
                .clips_children(false),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::builder()
                .begin((origin_x + 20.0, origin_y + 42.0))
                .line_to((origin_x + 43.0, origin_y + 57.0))
                .line_to((origin_x + 20.0, origin_y + 72.0))
                .line_to((origin_x - 5.0, origin_y + 57.0))
                .close()
                .build(),
            Some(overflow_parent_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(70, 80, 220)),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rounded_rect(
                [
                    (origin_x + 60.0, origin_y + 38.0),
                    (origin_x + 82.0, origin_y + 60.0),
                ],
                BorderRadii::new(11.0),
            ),
            Some(outer_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(230, 140, 40)),
        )
        .unwrap();
    // This sibling crosses the outer clip, which must have been decremented.
    scene
        .add_shape(
            Shape::rounded_rect(
                [
                    (origin_x + 58.0, origin_y + 65.0),
                    (origin_x + 72.0, origin_y + 79.0),
                ],
                BorderRadii::new(7.0),
            ),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(70, 70, 70)),
        )
        .unwrap();

    [
        (
            18,
            24,
            245,
            215,
            120,
            "t70_visible_nested_clip_below_empty_parent",
        ),
        (40, 26, 220, 60, 60, "t70_red_disc_inside_nested_clip"),
        (54, 26, 180, 180, 220, "t70_nested_clip_cuts_red_disc"),
        (35, 45, 100, 200, 120, "t70_visible_non_clipping_parent"),
        (22, 57, 70, 80, 220, "t70_blue_diamond_inside_green_parent"),
        (8, 56, 70, 80, 220, "t70_blue_diamond_escapes_green_parent"),
        (2, 56, 255, 255, 255, "t70_outer_clip_cuts_blue_diamond"),
        (
            71,
            49,
            230,
            140,
            40,
            "t70_orange_sibling_after_nested_parents",
        ),
        (77, 49, 255, 255, 255, "t70_orange_sibling_remains_clipped"),
        (
            65,
            70,
            70,
            70,
            70,
            "t70_dark_sibling_inside_restored_outer_clip",
        ),
        (
            65,
            77,
            70,
            70,
            70,
            "t70_dark_sibling_outside_restored_outer_clip",
        ),
    ]
    .into_iter()
    .map(|(x, y, red, green, blue, label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
    })
    .collect()
}

fn tile_68_gradient_transition_hints(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(68);
    for (top, bottom, hint) in [(8.0, 36.0, 0.25), (44.0, 72.0, 0.75)] {
        let gradient = Gradient::linear(LinearGradientDesc::new(
            LinearGradientLine {
                start: [origin_x + 8.5, origin_y],
                end: [origin_x + 72.5, origin_y],
            },
            [
                GradientStop::at_position(
                    GradientStopOffset::linear_radial_normalized(0.0),
                    Color::BLACK,
                )
                .with_hint_to_next_segment(GradientStopOffset::linear_radial_normalized(hint)),
                GradientStop::at_position(
                    GradientStopOffset::linear_radial_normalized(1.0),
                    Color::WHITE,
                ),
            ],
        ))
        .unwrap();
        scene
            .add_shape(
                Shape::rect([
                    (origin_x + 8.0, origin_y + top),
                    (origin_x + 72.0, origin_y + bottom),
                ]),
                None,
                None,
                ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
            )
            .unwrap();
    }

    // 255 * P^log_H(0.5), with P measured at the pixel center.
    [
        (12, 20, 64, "t68_quarter_hint_before"),
        (48, 20, 202, "t68_quarter_hint_after"),
        (40, 56, 48, "t68_three_quarter_hint_before"),
        (64, 56, 185, "t68_three_quarter_hint_after"),
    ]
    .into_iter()
    .map(|(x, y, channel, label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            channel,
            channel,
            channel,
            label,
        )
        .with_tolerance(2)
    })
    .collect()
}

fn tile_69_gradient_automatic_stop_after_decreasing_stop(
    scene: &mut Scene,
) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(69);
    let gradient = Gradient::linear(LinearGradientDesc::new(
        LinearGradientLine {
            start: [origin_x + 8.5, origin_y],
            end: [origin_x + 72.5, origin_y],
        },
        [
            GradientStop::at_position(
                GradientStopOffset::linear_radial_normalized(0.5),
                Color::BLACK,
            ),
            GradientStop::at_position(
                GradientStopOffset::linear_radial_normalized(0.25),
                Color::rgb(255, 0, 0),
            ),
            GradientStop::auto(Color::rgb(0, 255, 0)),
            GradientStop::at_position(
                GradientStopOffset::linear_radial_normalized(1.0),
                Color::rgb(0, 0, 255),
            ),
        ],
    ))
    .unwrap();
    scene
        .add_shape(
            Shape::rect([
                (origin_x + 8.0, origin_y + 8.0),
                (origin_x + 72.0, origin_y + 72.0),
            ]),
            None,
            None,
            ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
        )
        .unwrap();

    // Corrected stop positions are 0.5, 0.5, 0.75, 1.0.
    vec![
        PixelExpectation::opaque(
            origin_x as u32 + 48,
            origin_y as u32 + 40,
            128,
            128,
            0,
            "t69_red_to_automatic_green",
        )
        .with_tolerance(2),
        PixelExpectation::opaque(
            origin_x as u32 + 60,
            origin_y as u32 + 40,
            0,
            191,
            64,
            "t69_automatic_green_to_blue",
        )
        .with_tolerance(2),
    ]
}

// Shared resource setup

fn load_shared_resources(scene: &mut Scene) {
    for (effect_id, input_source) in [
        (
            BACKDROP_WAVE_DISTORTION_EFFECT_ID,
            EffectInputSource::Backdrop,
        ),
        (
            SUBTREE_WAVE_DISTORTION_EFFECT_ID,
            EffectInputSource::Content,
        ),
    ] {
        scene
            .load_effect(
                effect_id,
                &[EffectPass {
                    source: WAVE_DISTORTION_WGSL,
                    inputs: &[EffectInput {
                        name: "backdrop",
                        source: input_source,
                    }],
                }],
            )
            .expect("Failed to compile wave distortion effect");
    }
    for (effect_id, input_source) in [
        (SUBTREE_COLOR_CHANNEL_EFFECT_ID, EffectInputSource::Content),
        (
            BACKDROP_COLOR_CHANNEL_EFFECT_ID,
            EffectInputSource::Backdrop,
        ),
    ] {
        scene
            .load_effect(
                effect_id,
                &[EffectPass {
                    source: ROTATE_COLOR_CHANNELS_WGSL,
                    inputs: &[EffectInput {
                        name: "image",
                        source: input_source,
                    }],
                }],
            )
            .unwrap();
    }
    let manager = scene.texture_manager();
    // Repeat a fragmented row to upload 2 MiB before the first render.
    let red_row = [[0u8, 0, 255, 128]; 1024];
    let red_bytes: &[u8] = bytemuck::cast_slice(&red_row);
    let red_chunks = (0..512).flat_map(|_| red_bytes.chunks(257).map(Ok::<_, Infallible>));
    let red_layout = TextureUploadLayout {
        size: (1024, 512),
        bytes_per_row: red_bytes.len(),
        format: TextureUploadFormat::Bgra8,
        encoding: RgbEncoding::Srgb,
        alpha: AlphaMode::Straight,
    };
    block_on(manager.allocate_texture_with_stream(
        TRANSLUCENT_RED_TEXTURE_ID,
        TextureStorageFormat::Rgba8Srgb,
        TextureMipmaps::Generate,
        red_layout,
        stream::iter(red_chunks),
    ))
    .unwrap();
    // A failed replacement after a full batch must leave the visible red texture intact.
    let blue_row = [[255u8, 0, 0, 255]; 1024];
    let blue_bytes: &[u8] = bytemuck::cast_slice(&blue_row);
    let blue_chunks = (0..257).flat_map(|_| blue_bytes.chunks(257).map(Ok::<_, io::Error>));
    let interrupted_blue = stream::iter(blue_chunks).chain(stream::once(async {
        Err::<&[u8], _>(io::Error::other("interrupted texture replacement"))
    }));
    block_on(manager.allocate_texture_with_stream(
        TRANSLUCENT_RED_TEXTURE_ID,
        TextureStorageFormat::Rgba8Srgb,
        TextureMipmaps::Generate,
        red_layout,
        interrupted_blue,
    ))
    .unwrap_or_else(|error| match error {
        TextureStreamError::Source(_) => {}
        TextureStreamError::Backend(error) => panic!("Unexpected texture upload failure: {error}"),
    });
    manager
        .allocate_texture_with_format(
            HALF_GREEN_TEXTURE_ID,
            (4, 1),
            TextureStorageFormat::Rgba16Float,
            TextureMipmaps::Generate,
        )
        .unwrap();
    let green = [[0.0_f32, 1.0, 0.0, 128.0 / 255.0]; 2];
    let green_bytes: &[u8] = bytemuck::cast_slice(&green);
    let green_layout = TextureUploadLayout {
        size: (2, 1),
        bytes_per_row: 32,
        format: TextureUploadFormat::Rgba32Float,
        encoding: RgbEncoding::LinearSrgb,
        alpha: AlphaMode::Straight,
    };
    let green_source = stream::once(async { Ok::<_, Infallible>(&green_bytes[..3]) }).chain(
        stream::iter(green_bytes[3..].chunks(3).map(Ok::<_, Infallible>)),
    );
    block_on(manager.stream_data_into_texture(
        HALF_GREEN_TEXTURE_ID,
        (2, 0),
        green_layout,
        green_source,
    ))
    .unwrap();
    let magenta = [1.0_f32, 0.0, 1.0, 1.0];
    let magenta_bytes: &[u8] = bytemuck::cast_slice(&magenta);
    let interrupted_magenta = stream::iter([
        Ok(magenta_bytes),
        Err(io::Error::other("interrupted texture update")),
    ]);
    block_on(manager.stream_data_into_texture(
        HALF_GREEN_TEXTURE_ID,
        (2, 0),
        green_layout,
        interrupted_magenta,
    ))
    .unwrap_or_else(|error| match error {
        TextureStreamError::Source(_) => {}
        TextureStreamError::Backend(error) => panic!("Unexpected texture upload failure: {error}"),
    });

    for (effect_id, input_source) in [
        (SUBTREE_BLUR_EFFECT_ID, EffectInputSource::Content),
        (BACKDROP_BLUR_EFFECT_ID, EffectInputSource::Backdrop),
    ] {
        scene
            .load_effect(
                effect_id,
                &[
                    EffectPass {
                        source: HORIZONTAL_BLUR_WGSL,
                        inputs: &[EffectInput {
                            name: "image",
                            source: input_source,
                        }],
                    },
                    EffectPass {
                        source: VERTICAL_BLUR_WGSL,
                        inputs: &[EffectInput {
                            name: "image",
                            source: EffectInputSource::PassOutput(0),
                        }],
                    },
                ],
            )
            .expect("Failed to compile blur effect");
    }
    for (effect_id, input_source, source) in [
        (
            SUBTREE_PASSTHROUGH_EFFECT_ID,
            EffectInputSource::Content,
            PASSTHROUGH_WGSL,
        ),
        (
            BACKDROP_PASSTHROUGH_EFFECT_ID,
            EffectInputSource::Backdrop,
            PASSTHROUGH_WGSL,
        ),
        (
            MASK_PASSTHROUGH_EFFECT_ID,
            EffectInputSource::Mask,
            PASSTHROUGH_WGSL,
        ),
        (
            SUBTREE_ALPHA_EFFECT_ID,
            EffectInputSource::Content,
            CONTENT_ALPHA_WGSL,
        ),
    ] {
        scene
            .load_effect(
                effect_id,
                &[EffectPass {
                    source,
                    inputs: &[EffectInput {
                        name: "image",
                        source: input_source,
                    }],
                }],
            )
            .expect("Failed to compile passthrough effect");
    }
    scene
        .load_effect(
            SHAPE_DROP_EFFECT_ID,
            &[EffectPass {
                source: SHAPE_DROP_WGSL,
                inputs: &[EffectInput {
                    name: "mask",
                    source: EffectInputSource::Mask,
                }],
            }],
        )
        .expect("Failed to compile cached shape mask effect");
    scene
        .load_effect(
            DROP_SHADOW_EFFECT_ID,
            &[
                EffectPass {
                    source: HORIZONTAL_BLUR_WGSL,
                    inputs: &[EffectInput {
                        name: "image",
                        source: EffectInputSource::Mask,
                    }],
                },
                EffectPass {
                    source: VERTICAL_BLUR_WGSL,
                    inputs: &[EffectInput {
                        name: "image",
                        source: EffectInputSource::PassOutput(0),
                    }],
                },
                EffectPass {
                    source: SHADOW_TINT_WGSL,
                    inputs: &[EffectInput {
                        name: "mask",
                        source: EffectInputSource::PassOutput(1),
                    }],
                },
            ],
        )
        .expect("Failed to compile visual drop shadow effect");

    // A 4x4 RGBA checkerboard of alternating white and black pixels.
    let mut checkerboard = [0u8; 4 * 4 * 4];
    for row in 0..4u32 {
        for col in 0..4u32 {
            let is_white = (row + col) % 2 == 0;
            let offset = ((row * 4 + col) * 4) as usize;
            let value = if is_white { 255 } else { 0 };
            checkerboard[offset] = value;
            checkerboard[offset + 1] = value;
            checkerboard[offset + 2] = value;
            checkerboard[offset + 3] = 255;
        }
    }
    scene
        .texture_manager()
        .allocate_texture_with_pixels(
            CHECKERBOARD_TEXTURE_ID,
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::Generate,
            TexturePixels::rgba8_srgb(&checkerboard, (4, 4), AlphaMode::Opaque),
        )
        .unwrap();
    for pixel in checkerboard.as_chunks_mut::<4>().0 {
        pixel[3] = 128;
    }
    scene
        .texture_manager()
        .allocate_texture_with_pixels(
            TRANSLUCENT_CHECKERBOARD_TEXTURE_ID,
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::Generate,
            TexturePixels::rgba8_srgb(&checkerboard, (4, 4), AlphaMode::Straight),
        )
        .unwrap();
    scene
        .texture_manager()
        .allocate_texture_with_pixels(
            SOLID_GREEN_TEXTURE_ID,
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::Generate,
            TexturePixels::rgba8_srgb(&[0, 255, 0, 255], (1, 1), AlphaMode::Opaque),
        )
        .unwrap();
    scene
        .texture_manager()
        .allocate_texture_with_pixels(
            SOLID_RED_TEXTURE_ID,
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::Generate,
            TexturePixels::rgba8_srgb(&[255, 0, 0, 255], (1, 1), AlphaMode::Opaque),
        )
        .unwrap();

    let mut padded_rows = [[[255u8, 0, 0, 255]; 19]; 18];
    for (y, row) in padded_rows.iter_mut().enumerate() {
        let color = if y < 3 {
            [0, 0, 255, 255]
        } else {
            [0, 255, 0, 255]
        };
        row[..18].fill(color);
    }
    scene
        .texture_manager()
        .allocate_texture(BANDED_20X20_TEXTURE_ID, (20, 20), TextureMipmaps::Generate)
        .unwrap();
    scene
        .texture_manager()
        .load_data_into_texture(
            BANDED_20X20_TEXTURE_ID,
            (1, 1),
            TextureUploadLayout {
                bytes_per_row: 19 * 4,
                ..TextureUploadLayout::rgba8_srgb((18, 18), AlphaMode::PremultipliedInLinearSpace)
            }
            .pixels(bytemuck::cast_slice(&padded_rows)),
        )
        .unwrap();
}

// Basic shapes

fn tile_01_rect_solid(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(1);
    let shape = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)]);
    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 50, 50)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(ox as u32 + 40, oy as u32 + 40, 220, 50, 50, "t01_interior"),
        PixelExpectation::opaque(
            ox as u32 + 5,
            oy as u32 + 5,
            255,
            255,
            255,
            "t01_outside_is_canvas_bg",
        ),
    ]
}

fn tile_02_rounded_rect_solid(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(2);
    let shape = Shape::rounded_rect(
        [(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)],
        BorderRadii::new(15.0),
    );
    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 180, 50)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(ox as u32 + 40, oy as u32 + 40, 50, 180, 50, "t02_interior"),
        // The rounded corner leaves this pixel outside the shape, showing the canvas.
        PixelExpectation::opaque(
            ox as u32 + 11,
            oy as u32 + 11,
            255,
            255,
            255,
            "t02_corner_is_bg",
        ),
    ]
}

fn tile_03_path_triangle(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(3);
    let shape = Shape::builder()
        .begin((ox + 40.0, oy + 10.0))
        .line_to((ox + 70.0, oy + 70.0))
        .line_to((ox + 10.0, oy + 70.0))
        .close()
        .build();
    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 50, 220)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(ox as u32 + 40, oy as u32 + 50, 50, 50, 220, "t03_interior"),
        PixelExpectation::opaque(
            ox as u32 + 15,
            oy as u32 + 15,
            255,
            255,
            255,
            "t03_outside_is_bg",
        ),
    ]
}

fn tile_04_path_bezier(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(4);
    let shape = Shape::builder()
        .begin((ox + 10.0, oy + 40.0))
        .cubic_bezier_to(
            (ox + 25.0, oy + 5.0),
            (ox + 55.0, oy + 5.0),
            (ox + 70.0, oy + 40.0),
        )
        .cubic_bezier_to(
            (ox + 55.0, oy + 75.0),
            (ox + 25.0, oy + 75.0),
            (ox + 10.0, oy + 40.0),
        )
        .close()
        .build();
    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 200, 50)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(ox as u32 + 40, oy as u32 + 40, 220, 200, 50, "t04_interior"),
        PixelExpectation::opaque(
            ox as u32 + 5,
            oy as u32 + 5,
            255,
            255,
            255,
            "t04_outside_is_bg",
        ),
    ]
}

// Hierarchy and scissor clipping

fn tile_05_rect_parent_child_inside(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(5);
    let parent = Shape::rect([(ox + 5.0, oy + 5.0), (ox + 75.0, oy + 75.0)]);
    let parent_id = scene
        .add_shape(
            parent,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(180, 180, 220)),
        )
        .unwrap();

    let child = Shape::rect([(ox + 20.0, oy + 20.0), (ox + 60.0, oy + 60.0)]);
    scene
        .add_shape(
            child,
            Some(parent_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 100, 50)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 40,
            220,
            100,
            50,
            "t05_child_center",
        ),
        PixelExpectation::opaque(
            ox as u32 + 10,
            oy as u32 + 10,
            180,
            180,
            220,
            "t05_parent_visible",
        ),
    ]
}

fn tile_06_rect_parent_child_overflow(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(6);
    let parent = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 55.0, oy + 70.0)]);
    let parent_id = scene
        .add_shape(
            parent,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(150, 200, 150)),
        )
        .unwrap();

    // Child extends past parent's right edge
    let child = Shape::rect([(ox + 30.0, oy + 20.0), (ox + 75.0, oy + 60.0)]);
    scene
        .add_shape(
            child,
            Some(parent_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 50, 200)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 40,
            50,
            50,
            200,
            "t06_child_visible",
        ),
        // Inside the parent, left of the child.
        PixelExpectation::opaque(
            ox as u32 + 15,
            oy as u32 + 40,
            150,
            200,
            150,
            "t06_parent_visible",
        ),
        // The parent clips the child here, exposing the canvas.
        PixelExpectation::opaque(
            ox as u32 + 60,
            oy as u32 + 40,
            255,
            255,
            255,
            "t06_clipped_shows_bg",
        ),
    ]
}

fn tile_07_rect_parent_multi_children(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(7);
    let parent = Shape::rect([(ox + 5.0, oy + 5.0), (ox + 75.0, oy + 75.0)]);
    let parent_id = scene
        .add_shape(
            parent,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(200, 200, 200)),
        )
        .unwrap();

    let child_colors = [
        Color::rgb(220, 50, 50),
        Color::rgb(50, 180, 50),
        Color::rgb(50, 50, 220),
    ];
    let child_y_offsets: [(f32, f32); 3] = [(10.0, 25.0), (30.0, 45.0), (50.0, 65.0)];

    for (idx, &(y_start, y_end)) in child_y_offsets.iter().enumerate() {
        let child = Shape::rect([(ox + 15.0, oy + y_start), (ox + 65.0, oy + y_end)]);
        scene
            .add_shape(
                child,
                Some(parent_id),
                None,
                ShapeDrawOptions::new().color(child_colors[idx]),
            )
            .unwrap();
    }

    vec![
        PixelExpectation::opaque(ox as u32 + 40, oy as u32 + 17, 220, 50, 50, "t07_child_red"),
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 37,
            50,
            180,
            50,
            "t07_child_green",
        ),
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 57,
            50,
            50,
            220,
            "t07_child_blue",
        ),
    ]
}

fn tile_08_rect_nested_3_levels(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(8);
    let level0 = Shape::rect([(ox + 5.0, oy + 5.0), (ox + 75.0, oy + 75.0)]);
    let id0 = scene
        .add_shape(
            level0,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(200, 180, 180)),
        )
        .unwrap();

    let level1 = Shape::rect([(ox + 15.0, oy + 15.0), (ox + 65.0, oy + 65.0)]);
    let id1 = scene
        .add_shape(
            level1,
            Some(id0),
            None,
            ShapeDrawOptions::new().color(Color::rgb(180, 200, 180)),
        )
        .unwrap();

    let level2 = Shape::rect([(ox + 25.0, oy + 25.0), (ox + 55.0, oy + 55.0)]);
    scene
        .add_shape(
            level2,
            Some(id1),
            None,
            ShapeDrawOptions::new().color(Color::rgb(100, 100, 220)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 40,
            100,
            100,
            220,
            "t08_innermost",
        ),
        PixelExpectation::opaque(ox as u32 + 20, oy as u32 + 20, 180, 200, 180, "t08_middle"),
        PixelExpectation::opaque(ox as u32 + 10, oy as u32 + 10, 200, 180, 180, "t08_outer"),
    ]
}

fn tile_09_rect_siblings_overlap(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(9);
    let parent = Shape::rect([(ox + 5.0, oy + 5.0), (ox + 75.0, oy + 75.0)]);
    let parent_id = scene
        .add_shape(
            parent,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(200, 200, 200)),
        )
        .unwrap();

    // Draw this child before its overlapping sibling.
    let child1 = Shape::rect([(ox + 15.0, oy + 20.0), (ox + 50.0, oy + 55.0)]);
    scene
        .add_shape(
            child1,
            Some(parent_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 50, 50)),
        )
        .unwrap();

    // This child covers the first in their overlap.
    let child2 = Shape::rect([(ox + 30.0, oy + 30.0), (ox + 65.0, oy + 65.0)]);
    scene
        .add_shape(
            child2,
            Some(parent_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 50, 220)),
        )
        .unwrap();

    vec![
        // The second child covers the first in the overlap.
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 40,
            50,
            50,
            220,
            "t09_overlap_top",
        ),
        // Only the first child covers this pixel, near the antialiased overlap edge.
        PixelExpectation::new(
            ox as u32 + 20,
            oy as u32 + 25,
            220,
            50,
            50,
            255,
            "t09_first_only",
        )
        .with_tolerance(35),
    ]
}

// Stencil clipping

fn tile_10_rounded_rect_clip(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(10);
    let parent = Shape::rounded_rect(
        [(ox + 5.0, oy + 5.0), (ox + 75.0, oy + 75.0)],
        BorderRadii::new(20.0),
    );
    let parent_id = scene
        .add_shape(
            parent,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(200, 200, 230)),
        )
        .unwrap();

    // Child is smaller than parent, leaving a visible parent ring
    let child = Shape::rect([(ox + 15.0, oy + 15.0), (ox + 65.0, oy + 65.0)]);
    scene
        .add_shape(
            child,
            Some(parent_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 100, 50)),
        )
        .unwrap();

    vec![
        // Child interior
        PixelExpectation::opaque(ox as u32 + 40, oy as u32 + 40, 220, 100, 50, "t10_child"),
        // Parent ring visible between child edge and rounded border
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 8,
            200,
            200,
            230,
            "t10_parent_ring",
        ),
        // The canvas shows outside the rounded clip.
        PixelExpectation::opaque(
            ox as u32 + 7,
            oy as u32 + 7,
            255,
            255,
            255,
            "t10_corner_shows_bg",
        ),
    ]
}

fn tile_11_path_parent_clip(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(11);
    // Triangle parent
    let parent = Shape::builder()
        .begin((ox + 40.0, oy + 5.0))
        .line_to((ox + 75.0, oy + 70.0))
        .line_to((ox + 5.0, oy + 70.0))
        .close()
        .build();
    let parent_id = scene
        .add_shape(
            parent,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(180, 180, 220)),
        )
        .unwrap();

    // Child rect offset to the right so left part of triangle shows parent color
    let child = Shape::rect([(ox + 35.0, oy + 15.0), (ox + 75.0, oy + 75.0)]);
    scene
        .add_shape(
            child,
            Some(parent_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 150, 50)),
        )
        .unwrap();

    vec![
        // The orange child remains visible inside the triangle.
        PixelExpectation::opaque(
            ox as u32 + 55,
            oy as u32 + 55,
            220,
            150,
            50,
            "t11_child_in_tri",
        ),
        // The child leaves this part of the blue parent uncovered.
        PixelExpectation::opaque(
            ox as u32 + 25,
            oy as u32 + 55,
            180,
            180,
            220,
            "t11_parent_in_tri",
        ),
        // The canvas shows outside the triangle.
        PixelExpectation::opaque(
            ox as u32 + 10,
            oy as u32 + 10,
            255,
            255,
            255,
            "t11_outside_is_bg",
        ),
    ]
}

fn tile_12_stencil_nested_3_levels(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(12);

    // L0 uses stencil clipping in the upper-left quadrant.
    let level0 = Shape::rounded_rect(
        [(ox + 5.0, oy + 5.0), (ox + 60.0, oy + 60.0)],
        BorderRadii::new(10.0),
    );
    let id0 = scene
        .add_shape(
            level0,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(200, 180, 200)),
        )
        .unwrap(); // lavender

    // L1 extends past the right and bottom of L0.
    // Visible (L0 & L1) ~ (20,20) -> (60,60).
    let level1 = Shape::rounded_rect(
        [(ox + 20.0, oy + 20.0), (ox + 75.0, oy + 75.0)],
        BorderRadii::new(8.0),
    );
    let id1 = scene
        .add_shape(
            level1,
            Some(id0),
            None,
            ShapeDrawOptions::new().color(Color::rgb(100, 200, 100)),
        )
        .unwrap(); // green

    // L2 extends left of L1 and below L0.
    // Visible (L0 & L1 & L2) ~ (20,35) -> (50,60).
    let level2 = Shape::rounded_rect(
        [(ox + 10.0, oy + 35.0), (ox + 50.0, oy + 75.0)],
        BorderRadii::new(8.0),
    );
    scene
        .add_shape(
            level2,
            Some(id1),
            None,
            ShapeDrawOptions::new().color(Color::rgb(100, 100, 220)),
        )
        .unwrap(); // blue

    vec![
        // L2 is blue inside all three clips.
        PixelExpectation::opaque(
            ox as u32 + 35,
            oy as u32 + 47,
            100,
            100,
            220,
            "t12_l2_visible",
        ),
        // L0 is visible above and left of L1 and L2.
        PixelExpectation::opaque(ox as u32 + 15, oy as u32 + 15, 200, 180, 200, "t12_l0_only"),
        // Above y=35, L1 is visible inside L0 and outside L2.
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 28,
            100,
            200,
            100,
            "t12_l1_visible",
        ),
        // L1 extends past L0 at x=60, so the canvas shows at (65,40).
        PixelExpectation::opaque(
            ox as u32 + 65,
            oy as u32 + 40,
            255,
            255,
            255,
            "t12_l0_clips_l1",
        ),
        // L1 clips L2 left of x=20, exposing L0 at (15,50).
        PixelExpectation::opaque(
            ox as u32 + 15,
            oy as u32 + 50,
            200,
            180,
            200,
            "t12_l1_clips_l2",
        ),
        // L0 clips both descendants below y=60, exposing the canvas at (30,70).
        PixelExpectation::opaque(
            ox as u32 + 30,
            oy as u32 + 70,
            255,
            255,
            255,
            "t12_l0_clips_chain",
        ),
    ]
}

fn tile_13_rotated_rect_clip(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(13);
    // Parent rect defined centered at origin, then rotated+translated
    let parent = Shape::rect([(-20.0, -20.0), (20.0, 20.0)]);
    let rotation = TransformInstance::rotation_z_deg(45.0);
    let translation = TransformInstance::translation(ox + 40.0, oy + 40.0);
    let parent_id = scene
        .add_shape(
            parent,
            None,
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(200, 200, 180))
                .transform(rotation.then(&translation)),
        )
        .unwrap();

    // The smaller child leaves a visible ring of the parent.
    let child = Shape::rect([(-12.0, -12.0), (12.0, 12.0)]);
    scene
        .add_shape(
            child,
            Some(parent_id),
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(220, 80, 80))
                .transform(rotation.then(&translation)),
        )
        .unwrap();

    vec![
        // The child covers the center of the rotated diamond.
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 40,
            220,
            80,
            80,
            "t13_child_center",
        ),
        // The parent remains visible between its edge and the child edge.
        // Parent diamond tip is at ~(40, 40+/-28), child diamond tip at ~(40, 40+/-17)
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 17,
            200,
            200,
            180,
            "t13_parent_ring",
        ),
        // The canvas shows outside the diamond.
        PixelExpectation::opaque(
            ox as u32 + 10,
            oy as u32 + 10,
            255,
            255,
            255,
            "t13_outside_is_bg",
        ),
    ]
}

// Mixed scissor and stencil clipping

fn tile_14_scissor_then_stencil(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(14);

    // L0 is a scissor-clipped rectangle in the upper-left quadrant.
    let level0 = Shape::rect([(ox + 5.0, oy + 5.0), (ox + 60.0, oy + 60.0)]);
    let id0 = scene
        .add_shape(
            level0,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(200, 200, 200)),
        )
        .unwrap(); // gray

    // L1 uses stencil clipping and extends past the right and bottom of L0.
    // Visible (L0 & L1) ~ (20,20) -> (60,60).
    let level1 = Shape::rounded_rect(
        [(ox + 20.0, oy + 20.0), (ox + 75.0, oy + 75.0)],
        BorderRadii::new(10.0),
    );
    let id1 = scene
        .add_shape(
            level1,
            Some(id0),
            None,
            ShapeDrawOptions::new().color(Color::rgb(180, 220, 180)),
        )
        .unwrap(); // green

    // The leaf extends left of L1 and below L0.
    // Visible (L0 & L1 & leaf) ~ (20,35) -> (50,60).
    let leaf = Shape::rect([(ox + 10.0, oy + 35.0), (ox + 50.0, oy + 75.0)]);
    scene
        .add_shape(
            leaf,
            Some(id1),
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 50, 200)),
        )
        .unwrap(); // blue

    vec![
        // The leaf is blue inside all three clips.
        PixelExpectation::opaque(
            ox as u32 + 35,
            oy as u32 + 47,
            50,
            50,
            200,
            "t14_leaf_visible",
        ),
        // Above y=35, L1 is visible inside L0 and outside the leaf.
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 28,
            180,
            220,
            180,
            "t14_l1_visible",
        ),
        // L0 is visible above and left of L1 and the leaf.
        PixelExpectation::opaque(ox as u32 + 15, oy as u32 + 15, 200, 200, 200, "t14_l0_only"),
        // L1 extends past L0 at x=60, so the canvas shows at (65,40).
        PixelExpectation::opaque(
            ox as u32 + 65,
            oy as u32 + 40,
            255,
            255,
            255,
            "t14_l0_clips_l1",
        ),
        // L1 clips the leaf left of x=20, exposing L0 at (15,50).
        PixelExpectation::opaque(
            ox as u32 + 15,
            oy as u32 + 50,
            200,
            200,
            200,
            "t14_l1_clips_leaf",
        ),
        // L0 clips the leaf below y=60, exposing the canvas at (30,65).
        PixelExpectation::opaque(
            ox as u32 + 30,
            oy as u32 + 65,
            255,
            255,
            255,
            "t14_l0_clips_chain",
        ),
    ]
}

fn tile_15_stencil_then_scissor(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(15);

    // L0 is a stencil-clipped rounded rectangle in the upper-left quadrant.
    let level0 = Shape::rounded_rect(
        [(ox + 5.0, oy + 5.0), (ox + 60.0, oy + 60.0)],
        BorderRadii::new(12.0),
    );
    let id0 = scene
        .add_shape(
            level0,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 200, 200)),
        )
        .unwrap(); // pink

    // L1 uses scissor clipping and extends past the right and bottom of L0.
    // Visible (L0 & L1) ~ (20,20) -> (60,60).
    let level1 = Shape::rect([(ox + 20.0, oy + 20.0), (ox + 75.0, oy + 75.0)]);
    let id1 = scene
        .add_shape(
            level1,
            Some(id0),
            None,
            ShapeDrawOptions::new().color(Color::rgb(200, 220, 200)),
        )
        .unwrap(); // green

    // The leaf extends left of L1 and below L0.
    // Visible (L0 & L1 & leaf) ~ (20,35) -> (50,60).
    let leaf = Shape::rect([(ox + 10.0, oy + 35.0), (ox + 50.0, oy + 75.0)]);
    scene
        .add_shape(
            leaf,
            Some(id1),
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 200, 50)),
        )
        .unwrap(); // bright green

    vec![
        // The leaf is green inside all three clips.
        PixelExpectation::opaque(
            ox as u32 + 35,
            oy as u32 + 47,
            50,
            200,
            50,
            "t15_leaf_visible",
        ),
        // Above y=35, L1 is visible inside L0 and outside the leaf.
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 28,
            200,
            220,
            200,
            "t15_l1_visible",
        ),
        // L0 is visible above and left of L1 and the leaf.
        PixelExpectation::opaque(ox as u32 + 15, oy as u32 + 15, 220, 200, 200, "t15_l0_only"),
        // L1 extends past L0 at x=60, so the canvas shows at (65,40).
        PixelExpectation::opaque(
            ox as u32 + 65,
            oy as u32 + 40,
            255,
            255,
            255,
            "t15_l0_clips_l1",
        ),
        // L1 clips the leaf left of x=20, exposing L0 at (15,50).
        PixelExpectation::opaque(
            ox as u32 + 15,
            oy as u32 + 50,
            220,
            200,
            200,
            "t15_l1_clips_leaf",
        ),
        // The canvas shows inside L0's bounding box but outside its rounded corner.
        // TL corner center (17,17) r=12, dist((7,7),(17,17)) ~ 14.1 > 12.
        PixelExpectation::opaque(
            ox as u32 + 7,
            oy as u32 + 7,
            255,
            255,
            255,
            "t15_l0_corner_clips",
        ),
    ]
}

fn tile_16_deep_mixed_5_levels(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(16);

    // L0 is a tall scissor-clipped rectangle on the left.
    let l0 = Shape::rect([(ox + 5.0, oy + 5.0), (ox + 55.0, oy + 75.0)]);
    let id0 = scene
        .add_shape(
            l0,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 220, 220)),
        )
        .unwrap(); // light gray

    // L1 uses scissor clipping and extends right of L0.
    // Visible (L0 & L1) = (20,5) -> (55,55).
    let l1 = Shape::rect([(ox + 20.0, oy + 5.0), (ox + 75.0, oy + 55.0)]);
    let id1 = scene
        .add_shape(
            l1,
            Some(id0),
            None,
            ShapeDrawOptions::new().color(Color::rgb(200, 200, 220)),
        )
        .unwrap(); // blue-gray

    // L2 uses stencil clipping and extends below L1.
    // Visible (L0 & L1 & L2) ~ (20,20) -> (50,55).
    let l2 = Shape::rounded_rect(
        [(ox + 15.0, oy + 20.0), (ox + 50.0, oy + 70.0)],
        BorderRadii::new(10.0),
    );
    let id2 = scene
        .add_shape(
            l2,
            Some(id1),
            None,
            ShapeDrawOptions::new().color(Color::rgb(180, 220, 180)),
        )
        .unwrap(); // green

    // L3 uses scissor clipping and extends right of and above L2.
    // Visible (L0 & L1 & L2 & L3) ~ (25,20) -> (50,50).
    let l3 = Shape::rect([(ox + 25.0, oy + 10.0), (ox + 70.0, oy + 50.0)]);
    let id3 = scene
        .add_shape(
            l3,
            Some(id2),
            None,
            ShapeDrawOptions::new().color(Color::rgb(200, 180, 220)),
        )
        .unwrap(); // purple

    // L4 extends left of and below L3.
    // Visible (all 5) ~ (25,30) -> (45,50).
    let l4 = Shape::rect([(ox + 10.0, oy + 30.0), (ox + 45.0, oy + 65.0)]);
    scene
        .add_shape(
            l4,
            Some(id3),
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 50, 200)),
        )
        .unwrap(); // blue

    vec![
        // L4 is blue inside all five clips.
        PixelExpectation::opaque(ox as u32 + 35, oy as u32 + 40, 50, 50, 200, "t16_leaf"),
        // At x=47, L3 is visible inside all ancestor clips and beyond L4's right edge at x=45.
        PixelExpectation::opaque(
            ox as u32 + 47,
            oy as u32 + 35,
            200,
            180,
            220,
            "t16_l3_visible",
        ),
        // L3 clips L4 left of x=25, exposing L2 at (22,40).
        PixelExpectation::opaque(
            ox as u32 + 22,
            oy as u32 + 40,
            180,
            220,
            180,
            "t16_l3_clips_l4",
        ),
        // L2 clips L3 above y=20, exposing L1 at (35,12).
        PixelExpectation::opaque(
            ox as u32 + 35,
            oy as u32 + 12,
            200,
            200,
            220,
            "t16_l2_clips_l3",
        ),
        // L1 clips L2 left of x=20, exposing L0 at (17,40).
        PixelExpectation::opaque(
            ox as u32 + 17,
            oy as u32 + 40,
            220,
            220,
            220,
            "t16_l1_clips_l2",
        ),
        // L0 clips L1 right of x=55, exposing the canvas at (60,30).
        PixelExpectation::opaque(
            ox as u32 + 60,
            oy as u32 + 30,
            255,
            255,
            255,
            "t16_l0_clips_l1",
        ),
    ]
}

// Transforms

fn tile_17_translated_rect(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(17);
    // Rect defined at origin, translated to bottom-right of tile
    let shape = Shape::rect([(0.0, 0.0), (40.0, 25.0)]);
    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(220, 150, 50))
                .transform(TransformInstance::translation(ox + 30.0, oy + 45.0)),
        )
        .unwrap();

    vec![
        // Inside the translated rectangle at the bottom right.
        PixelExpectation::opaque(
            ox as u32 + 50,
            oy as u32 + 57,
            220,
            150,
            50,
            "t17_translated",
        ),
        // Translation leaves the original position empty.
        PixelExpectation::opaque(
            ox as u32 + 10,
            oy as u32 + 10,
            255,
            255,
            255,
            "t17_origin_is_bg",
        ),
        // The rectangle has moved away from the tile's top-left corner.
        PixelExpectation::opaque(
            ox as u32 + 15,
            oy as u32 + 40,
            255,
            255,
            255,
            "t17_above_rect",
        ),
    ]
}

fn tile_18_scaled_rect(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(18);
    // 60x60 rect, scaled to 0.5x horizontally and 1.0x vertically around tile center.
    // The resulting 30x60 rectangle stays centered in the tile.
    let shape = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)]);
    let to_origin = TransformInstance::translation(-(ox + 40.0), -(oy + 40.0));
    let scale = TransformInstance::scale(0.5, 1.0);
    let back = TransformInstance::translation(ox + 40.0, oy + 40.0);
    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(150, 50, 200))
                .transform(to_origin.then(&scale.then(&back))),
        )
        .unwrap();

    vec![
        // Scaling preserves the center.
        PixelExpectation::opaque(ox as u32 + 40, oy as u32 + 40, 150, 50, 200, "t18_center"),
        // Scaling moves the left edge past x=15, exposing the canvas.
        PixelExpectation::opaque(
            ox as u32 + 15,
            oy as u32 + 40,
            255,
            255,
            255,
            "t18_left_scaled_away",
        ),
        // Scaling moves the right edge inside x=65, exposing the canvas.
        PixelExpectation::opaque(
            ox as u32 + 65,
            oy as u32 + 40,
            255,
            255,
            255,
            "t18_right_scaled_away",
        ),
        // The height stays unchanged, so y=15 remains colored.
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 15,
            150,
            50,
            200,
            "t18_vert_intact",
        ),
    ]
}

fn tile_19_rotated_rect_leaf(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(19);
    let shape = Shape::rect([(-15.0, -15.0), (15.0, 15.0)]);
    let rotation = TransformInstance::rotation_z_deg(45.0);
    let translation = TransformInstance::translation(ox + 40.0, oy + 40.0);
    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(220, 100, 100))
                .transform(rotation.then(&translation)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(ox as u32 + 40, oy as u32 + 40, 220, 100, 100, "t19_center"),
        PixelExpectation::opaque(
            ox as u32 + 22,
            oy as u32 + 22,
            255,
            255,
            255,
            "t19_corner_is_bg",
        ),
    ]
}

fn tile_20_transform_parent_child(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(20);
    // Parent translated
    let parent = Shape::rect([(0.0, 0.0), (50.0, 50.0)]);
    let parent_id = scene
        .add_shape(
            parent,
            None,
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(180, 180, 220))
                .transform(TransformInstance::translation(ox + 15.0, oy + 15.0)),
        )
        .unwrap();

    // The transform maps the child bounds from local (10,10)-(40,40) to tile (25,25)-(55,55).
    let child = Shape::rect([(10.0, 10.0), (40.0, 40.0)]);
    scene
        .add_shape(
            child,
            Some(parent_id),
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(50, 200, 50))
                .transform(TransformInstance::translation(ox + 15.0, oy + 15.0)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(ox as u32 + 40, oy as u32 + 40, 50, 200, 50, "t20_child"),
        PixelExpectation::opaque(ox as u32 + 20, oy as u32 + 20, 180, 180, 220, "t20_parent"),
    ]
}

// Colors and alpha

fn tile_21_alpha_overlap(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(21);
    // Opaque blue background
    let bg = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 50.0, oy + 60.0)]);
    scene
        .add_shape(
            bg,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 50, 220)),
        )
        .unwrap();

    // Semi-transparent red on top
    let fg = Shape::rect([(ox + 25.0, oy + 20.0), (ox + 65.0, oy + 55.0)]);
    scene
        .add_shape(
            fg,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgba(220, 50, 50, 128)),
        )
        .unwrap();

    vec![
        // Blue region only
        PixelExpectation::opaque(ox as u32 + 15, oy as u32 + 15, 50, 50, 220, "t21_blue_only"),
        // Blend in linear RGB with alpha 128/255, then encode the result as sRGB.
        PixelExpectation::new(
            ox as u32 + 35,
            oy as u32 + 35,
            165,
            50,
            164,
            255,
            "t21_red_over_blue",
        ),
        // The same red over the white canvas.
        PixelExpectation::new(
            ox as u32 + 55,
            oy as u32 + 40,
            238,
            190,
            190,
            255,
            "t21_red_over_white",
        ),
    ]
}

fn tile_22_no_color_default(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(22);
    // Colored background so we can verify that an unset color stays transparent.
    let bg = Shape::rect([(ox + 5.0, oy + 5.0), (ox + 75.0, oy + 75.0)]);
    scene
        .add_shape(
            bg,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(100, 100, 200)),
        )
        .unwrap();

    let shape = Shape::rect([(ox + 20.0, oy + 20.0), (ox + 60.0, oy + 60.0)]);
    // An unset fill is transparent.
    scene
        .add_shape(shape, None, None, ShapeDrawOptions::new())
        .unwrap();

    vec![
        // The background shows through the transparent shape.
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 40,
            100,
            100,
            200,
            "t22_default_transparent",
        ),
        // Background visible around the shape
        PixelExpectation::opaque(
            ox as u32 + 10,
            oy as u32 + 10,
            100,
            100,
            200,
            "t22_bg_visible",
        ),
    ]
}

fn tile_23_fully_transparent(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(23);
    let shape = Shape::rect([(ox + 15.0, oy + 15.0), (ox + 65.0, oy + 65.0)]);
    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new().color(Color::TRANSPARENT),
        )
        .unwrap();

    // The transparent shape leaves the white canvas visible.
    vec![PixelExpectation::opaque(
        ox as u32 + 40,
        oy as u32 + 40,
        255,
        255,
        255,
        "t23_transparent_shows_bg",
    )]
}

// Textures

fn tile_24_textured_rect(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(24);
    let shape = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)]);
    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new()
                .background_texture_id(CHECKERBOARD_TEXTURE_ID)
                .color(Color::WHITE),
        )
        .unwrap();

    vec![
        // Adjacent texel centers avoid interpolation between black and white.
        PixelExpectation::opaque(
            ox as u32 + 17,
            oy as u32 + 17,
            255,
            255,
            255,
            "t24_white_texel",
        ),
        PixelExpectation::opaque(ox as u32 + 32, oy as u32 + 17, 0, 0, 0, "t24_black_texel"),
        // The canvas shows outside the textured rectangle.
        PixelExpectation::opaque(
            ox as u32 + 5,
            oy as u32 + 5,
            255,
            255,
            255,
            "t24_outside_is_bg",
        ),
    ]
}

fn tile_25_textured_with_color(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(25);
    let shape = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)]);
    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new()
                .background_texture_id(TRANSLUCENT_CHECKERBOARD_TEXTURE_ID)
                .color(Color::rgb(255, 100, 100)),
        )
        .unwrap();

    vec![
        // Sample texel centers. In linear RGB, texture * alpha + fill * (1 - alpha)
        // gives these sRGB colors for white and black texels at alpha 128/255.
        PixelExpectation::opaque(
            ox as u32 + 17,
            oy as u32 + 17,
            255,
            198,
            198,
            "t25_translucent_white_over_fill",
        ),
        PixelExpectation::opaque(
            ox as u32 + 32,
            oy as u32 + 17,
            187,
            71,
            71,
            "t25_translucent_black_over_fill",
        ),
        // Outside the textured rect
        PixelExpectation::opaque(
            ox as u32 + 5,
            oy as u32 + 5,
            255,
            255,
            255,
            "t25_outside_is_bg",
        ),
    ]
}

fn tile_26_textured_parent_child(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(26);
    let parent = Shape::rect([(ox + 5.0, oy + 5.0), (ox + 75.0, oy + 75.0)]);
    let parent_id = scene
        .add_shape(
            parent,
            None,
            None,
            ShapeDrawOptions::new()
                .background_texture_id(CHECKERBOARD_TEXTURE_ID)
                .color(Color::WHITE),
        )
        .unwrap();

    let child = Shape::rect([(ox + 25.0, oy + 25.0), (ox + 55.0, oy + 55.0)]);
    scene
        .add_shape(
            child,
            Some(parent_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 50, 50)),
        )
        .unwrap();

    vec![
        // Child interior on top of textured parent
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 40,
            220,
            50,
            50,
            "t26_child_over_texture",
        ),
        // The corner texels stay unmixed under linear sampling and outside the child.
        PixelExpectation::opaque(
            ox as u32 + 10,
            oy as u32 + 10,
            255,
            255,
            255,
            "t26_parent_white_texel",
        ),
        PixelExpectation::opaque(
            ox as u32 + 70,
            oy as u32 + 10,
            0,
            0,
            0,
            "t26_parent_black_texel",
        ),
    ]
}

// Subtree effects

fn tile_27_group_blur_leaf(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(27);

    // Only the shape is blurred; the background stripe must stay sharp.
    let bg_stripe = Shape::rect([(ox + 5.0, oy + 30.0), (ox + 75.0, oy + 50.0)]);
    scene
        .add_shape(
            bg_stripe,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 180, 50)),
        )
        .unwrap(); // green stripe

    // The blurred shape is translucent, so the stripe shows through.
    let shape = Shape::rect([(ox + 15.0, oy + 10.0), (ox + 65.0, oy + 70.0)]);
    let id = scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgba(220, 50, 50, 200)),
        )
        .unwrap(); // semi-transparent red

    let blur_params = BlurParams::new(8.0);
    scene
        .set_subtree_effect(
            id,
            SUBTREE_BLUR_EFFECT_ID,
            bytemuck::bytes_of(&blur_params),
            &[],
            SubtreeEffectConfig::new().outset(blur_params.radius),
        )
        .expect("Failed to set subtree effect");

    vec![
        // The translucent red blur composites over the green stripe.
        PixelExpectation::new(
            ox as u32 + 40,
            oy as u32 + 40,
            180,
            40,
            40,
            200,
            "t27_blurred_center",
        )
        .with_tolerance(60),
        // The uncovered stripe stays sharp and green.
        PixelExpectation::opaque(
            ox as u32 + 10,
            oy as u32 + 40,
            50,
            180,
            50,
            "t27_bg_stripe_sharp",
        )
        .with_tolerance(20),
    ]
}

fn tile_28_group_blur_with_children(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(28);

    // Only the group is blurred; the background stripe must stay sharp.
    let bg_stripe = Shape::rect([(ox + 5.0, oy + 30.0), (ox + 75.0, oy + 50.0)]);
    scene
        .add_shape(
            bg_stripe,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 180, 50)),
        )
        .unwrap(); // yellow stripe

    // The subtree effect blurs the parent and child together.
    let parent = Shape::rect([(ox + 10.0, oy + 5.0), (ox + 70.0, oy + 75.0)]);
    let parent_id = scene
        .add_shape(
            parent,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgba(200, 200, 200, 200)),
        )
        .unwrap(); // semi-transparent gray

    let child = Shape::rect([(ox + 20.0, oy + 20.0), (ox + 60.0, oy + 60.0)]);
    scene
        .add_shape(
            child,
            Some(parent_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 50, 220)),
        )
        .unwrap();

    let blur_params = BlurParams::new(6.0);
    scene
        .set_subtree_effect(
            parent_id,
            SUBTREE_BLUR_EFFECT_ID,
            bytemuck::bytes_of(&blur_params),
            &[],
            SubtreeEffectConfig::new().outset(blur_params.radius),
        )
        .expect("Failed to set subtree effect");

    vec![
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 40,
            50,
            50,
            220,
            "t28_group_blur_center",
        ),
        // Each blur pass must mix the blue child with the parent at its edge.
        PixelExpectation::opaque(
            ox as u32 + 20,
            oy as u32 + 40,
            140,
            134,
            205,
            "t28_group_blur_child_left_edge",
        ),
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 20,
            146,
            146,
            217,
            "t28_group_blur_child_top_edge",
        ),
        // The parent's blur reaches the stripe outside the original bounds.
        PixelExpectation::opaque(
            ox as u32 + 8,
            oy as u32 + 40,
            217,
            184,
            100,
            "t28_group_blur_outer_edge",
        ),
    ]
}

// Backdrop effects

fn tile_29_backdrop_blur_leaf(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(29);
    // Red background
    let bg = Shape::rect([(ox + 5.0, oy + 5.0), (ox + 75.0, oy + 75.0)]);
    scene
        .add_shape(
            bg,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 50, 50)),
        )
        .unwrap();

    // Sharp-edged stripe that partially overlaps the backdrop panel.
    // The panel blurs the covered part of the stripe. The uncovered part stays sharp.
    let stripe = Shape::rect([(ox + 10.0, oy + 32.0), (ox + 70.0, oy + 48.0)]);
    scene
        .add_shape(
            stripe,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 50, 220)),
        )
        .unwrap(); // blue stripe

    // A backdrop blur panel with no children.
    let panel = Shape::rect([(ox + 20.0, oy + 15.0), (ox + 60.0, oy + 65.0)]);
    let panel_id = scene
        .add_shape(
            panel,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgba(255, 255, 255, 80)),
        )
        .unwrap();

    let blur_params = BlurParams::new(10.0);
    scene
        .set_backdrop_effect(
            panel_id,
            BACKDROP_BLUR_EFFECT_ID,
            bytemuck::bytes_of(&blur_params),
            &[],
            BackdropEffectConfig::default(),
        )
        .expect("Failed to set backdrop effect");

    vec![
        // The white fill overlays the blurred red background and blue stripe.
        PixelExpectation::new(
            ox as u32 + 40,
            oy as u32 + 40,
            158,
            157,
            231,
            255,
            "t29_backdrop_interior",
        )
        .with_tolerance(20),
        // Blue stripe outside panel stays sharp and fully blue
        PixelExpectation::opaque(
            ox as u32 + 12,
            oy as u32 + 40,
            50,
            50,
            220,
            "t29_stripe_sharp_outside",
        ),
        // Red background outside panel and stripe
        PixelExpectation::opaque(ox as u32 + 10, oy as u32 + 10, 220, 50, 50, "t29_bg_intact"),
    ]
}

fn tile_30_backdrop_blur_nonleaf(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(30);
    // Green background
    let bg = Shape::rect([(ox + 5.0, oy + 5.0), (ox + 75.0, oy + 75.0)]);
    scene
        .add_shape(
            bg,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 180, 50)),
        )
        .unwrap();

    // Sharp-edged stripe partially behind the backdrop panel
    let stripe = Shape::rect([(ox + 8.0, oy + 30.0), (ox + 72.0, oy + 50.0)]);
    scene
        .add_shape(
            stripe,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 50, 50)),
        )
        .unwrap(); // red stripe

    // Backdrop panel with a child
    let panel = Shape::rect([(ox + 15.0, oy + 10.0), (ox + 65.0, oy + 70.0)]);
    let panel_id = scene
        .add_shape(
            panel,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgba(255, 255, 255, 80)),
        )
        .unwrap();

    let child = Shape::rect([(ox + 25.0, oy + 50.0), (ox + 55.0, oy + 65.0)]);
    scene
        .add_shape(
            child,
            Some(panel_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 50, 220)),
        )
        .unwrap();

    let blur_params = BlurParams::new(8.0);
    scene
        .set_backdrop_effect(
            panel_id,
            BACKDROP_BLUR_EFFECT_ID,
            bytemuck::bytes_of(&blur_params),
            &[],
            BackdropEffectConfig::default(),
        )
        .expect("Failed to set backdrop effect");

    vec![
        // At the stripe edge, 42.5% of the blur kernel samples the other side.
        // Composite the white panel in linear color, then encode sRGB.
        PixelExpectation::opaque_approx(
            ox as u32 + 40,
            oy as u32 + 29,
            193,
            188,
            157,
            5,
            "t30_blur_above_stripe_edge",
        ),
        PixelExpectation::opaque_approx(
            ox as u32 + 40,
            oy as u32 + 30,
            204,
            181,
            157,
            5,
            "t30_blur_inside_stripe_edge",
        ),
        // Child visible on top of blurred background
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 57,
            50,
            50,
            220,
            "t30_child_visible",
        ),
        // Red stripe outside panel stays sharp
        PixelExpectation::opaque(
            ox as u32 + 10,
            oy as u32 + 40,
            220,
            50,
            50,
            "t30_stripe_sharp_outside",
        ),
        // Green background intact outside panel and stripe
        PixelExpectation::opaque(ox as u32 + 10, oy as u32 + 10, 50, 180, 50, "t30_bg_intact"),
    ]
}

fn tile_31_backdrop_under_scissor(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(31);
    // Yellow background
    let bg = Shape::rect([(ox + 5.0, oy + 5.0), (ox + 75.0, oy + 75.0)]);
    let bg_id = scene
        .add_shape(
            bg,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 180, 50)),
        )
        .unwrap();

    // The panel should blur only the covered part of the blue stripe.
    let stripe = Shape::rect([(ox + 8.0, oy + 32.0), (ox + 72.0, oy + 48.0)]);
    scene
        .add_shape(
            stripe,
            Some(bg_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 50, 200)),
        )
        .unwrap(); // blue stripe

    // Draw the scissor-clipping parent after its sibling stripe.
    let clip_parent = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 60.0, oy + 70.0)]);
    let clip_id = scene
        .add_shape(
            clip_parent,
            Some(bg_id),
            None,
            ShapeDrawOptions::new().color(Color::rgba(0, 0, 0, 0)),
        )
        .unwrap(); // Transparent fill leaves only the clip.

    // Backdrop panel inside scissor-clipped parent
    let panel = Shape::rect([(ox + 15.0, oy + 15.0), (ox + 55.0, oy + 65.0)]);
    let panel_id = scene
        .add_shape(
            panel,
            Some(clip_id),
            None,
            ShapeDrawOptions::new().color(Color::rgba(255, 255, 255, 80)),
        )
        .unwrap();

    let blur_params = BlurParams::new(6.0);
    scene
        .set_backdrop_effect(
            panel_id,
            BACKDROP_BLUR_EFFECT_ID,
            bytemuck::bytes_of(&blur_params),
            &[],
            BackdropEffectConfig::default(),
        )
        .expect("Failed to set backdrop effect");

    vec![
        // The white fill overlays the blurred yellow background and blue stripe.
        PixelExpectation::new(
            ox as u32 + 35,
            oy as u32 + 40,
            157,
            157,
            219,
            255,
            "t31_backdrop_in_scissor",
        )
        .with_tolerance(20),
        // Blue stripe outside panel stays sharp
        PixelExpectation::opaque(
            ox as u32 + 65,
            oy as u32 + 40,
            50,
            50,
            200,
            "t31_stripe_sharp_outside",
        ),
        // Yellow background outside panel and stripe
        PixelExpectation::opaque(
            ox as u32 + 65,
            oy as u32 + 15,
            220,
            180,
            50,
            "t31_bg_intact",
        ),
    ]
}

// Edge cases

fn tile_32_tiny_1px_shape(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(32);
    let shape = Shape::rect([(ox + 40.0, oy + 40.0), (ox + 41.0, oy + 41.0)]);
    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(255, 0, 255)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 40,
            255,
            0,
            255,
            "t32_tiny_pixel",
        ),
        PixelExpectation::opaque(
            ox as u32 + 39,
            oy as u32 + 40,
            255,
            255,
            255,
            "t32_left_neighbor",
        ),
        PixelExpectation::opaque(
            ox as u32 + 41,
            oy as u32 + 40,
            255,
            255,
            255,
            "t32_right_neighbor",
        ),
    ]
}

fn tile_33_shape_at_canvas_edge(scene: &mut Scene) -> Vec<PixelExpectation> {
    // Reserve the bottom-right grid slot for a shape crossing both canvas edges.
    let origin_x = (CANVAS_WIDTH - TILE_SIZE) as f32;
    let origin_y = (CANVAS_HEIGHT - TILE_SIZE) as f32;
    let shape = Shape::rect([
        (origin_x + 50.0, origin_y + 50.0),
        (origin_x + 120.0, origin_y + 120.0),
    ]);
    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(180, 50, 180)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            CANVAS_WIDTH - 1,
            CANVAS_HEIGHT - 15,
            180,
            50,
            180,
            "t33_right_edge",
        ),
        PixelExpectation::opaque(
            CANVAS_WIDTH - 15,
            CANVAS_HEIGHT - 1,
            180,
            50,
            180,
            "t33_bottom_edge",
        ),
        PixelExpectation::opaque(
            CANVAS_WIDTH - 1,
            CANVAS_HEIGHT - 1,
            180,
            50,
            180,
            "t33_bottom_right_corner",
        ),
        PixelExpectation::opaque(
            CANVAS_WIDTH - 40,
            CANVAS_HEIGHT - 15,
            255,
            255,
            255,
            "t33_left_of_shape",
        ),
        PixelExpectation::opaque(
            CANVAS_WIDTH - 15,
            CANVAS_HEIGHT - 40,
            255,
            255,
            255,
            "t33_above_shape",
        ),
    ]
}

fn tile_34_cached_shape(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(34);
    let shape = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)]);

    let cache_key = ShapeKey(9999);
    scene.load_shape(shape, cache_key, None).unwrap();
    scene
        .add_cached_shape(
            cache_key,
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 180, 220)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 40,
            50,
            180,
            220,
            "t34_cached_interior",
        ),
        // The canvas shows outside the cached shape.
        PixelExpectation::opaque(
            ox as u32 + 5,
            oy as u32 + 5,
            255,
            255,
            255,
            "t34_outside_is_bg",
        ),
    ]
}

fn tile_35_trivial_transform_transparent_leaf(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(35);

    let bg = Shape::rect([(ox + 5.0, oy + 5.0), (ox + 75.0, oy + 75.0)]);
    scene
        .add_shape(
            bg,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(40, 90, 200)),
        )
        .unwrap();

    let leaf = Shape::rect([(0.0, 0.0), (20.0, 20.0)]);
    scene
        .add_shape(
            leaf,
            None,
            None,
            ShapeDrawOptions::new().transform(TransformInstance::affine_2d(
                2.0,
                0.0,
                0.0,
                2.0,
                ox + 20.0,
                oy + 20.0,
            )),
        )
        .unwrap();

    vec![PixelExpectation::opaque(
        ox as u32 + 40,
        oy as u32 + 40,
        40,
        90,
        200,
        "t35_transparent_leaf_shows_bg",
    )]
}

fn tile_36_trivial_transform_transparent_parent(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(36);

    let parent = Shape::rect([(0.0, 0.0), (20.0, 20.0)]);
    let parent_id = scene
        .add_shape(
            parent,
            None,
            None,
            ShapeDrawOptions::new().transform(TransformInstance::affine_2d(
                2.0,
                0.0,
                0.0,
                2.0,
                ox + 20.0,
                oy + 20.0,
            )),
        )
        .unwrap();

    let child = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 40.0)]);
    scene
        .add_shape(
            child,
            Some(parent_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(30, 110, 220)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            ox as u32 + 30,
            oy as u32 + 30,
            30,
            110,
            220,
            "t36_child_inside_clip",
        ),
        PixelExpectation::opaque(
            ox as u32 + 65,
            oy as u32 + 30,
            255,
            255,
            255,
            "t36_child_outside_clip",
        ),
    ]
}

fn tile_37_textured_transparent_rects(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(37);

    let explicit_alpha_zero = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 30.0, oy + 30.0)]);
    scene
        .add_shape(
            explicit_alpha_zero,
            None,
            None,
            ShapeDrawOptions::new()
                .color(Color::rgba(255, 0, 0, 0))
                .background_texture_id(SOLID_GREEN_TEXTURE_ID),
        )
        .unwrap();

    let none_color = Shape::rect([(ox + 40.0, oy + 10.0), (ox + 60.0, oy + 30.0)]);
    scene
        .add_shape(
            none_color,
            None,
            None,
            ShapeDrawOptions::new().background_texture_id(SOLID_GREEN_TEXTURE_ID),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            ox as u32 + 20,
            oy as u32 + 20,
            0,
            255,
            0,
            "t37_explicit_alpha_zero_texture",
        ),
        PixelExpectation::opaque(
            ox as u32 + 50,
            oy as u32 + 20,
            0,
            255,
            0,
            "t37_none_color_texture",
        ),
    ]
}

fn tile_38_sheared_transparent_parent(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(38);

    let parent = Shape::rect([(0.0, 0.0), (20.0, 20.0)]);
    let parent_id = scene
        .add_shape(
            parent,
            None,
            None,
            ShapeDrawOptions::new().transform(TransformInstance::affine_2d(
                1.0,
                0.0,
                0.5,
                1.0,
                ox + 20.0,
                oy + 20.0,
            )),
        )
        .unwrap();

    let child = Shape::rect([(ox + 15.0, oy + 15.0), (ox + 55.0, oy + 45.0)]);
    scene
        .add_shape(
            child,
            Some(parent_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(20, 120, 230)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            ox as u32 + 35,
            oy as u32 + 30,
            20,
            120,
            230,
            "t38_inside_sheared_clip",
        ),
        PixelExpectation::opaque(
            ox as u32 + 22,
            oy as u32 + 38,
            255,
            255,
            255,
            "t38_outside_sheared_clip",
        ),
    ]
}

// Gradient fills

fn two_stop_common(c1: (u8, u8, u8), c2: (u8, u8, u8), spread: SpreadMode) -> GradientCommonDesc {
    two_stop_common_with_units(c1, c2, spread, GradientUnits::Local)
}

fn two_stop_common_canvas(
    c1: (u8, u8, u8),
    c2: (u8, u8, u8),
    spread: SpreadMode,
) -> GradientCommonDesc {
    two_stop_common_with_units(c1, c2, spread, GradientUnits::Canvas)
}

fn two_stop_common_with_units(
    c1: (u8, u8, u8),
    c2: (u8, u8, u8),
    spread: SpreadMode,
    units: GradientUnits,
) -> GradientCommonDesc {
    GradientCommonDesc::new([
        GradientStop::at_position(
            GradientStopOffset::linear_radial_normalized(0.0),
            Color::rgb(c1.0, c1.1, c1.2),
        ),
        GradientStop::at_position(
            GradientStopOffset::linear_radial_normalized(1.0),
            Color::rgb(c2.0, c2.1, c2.2),
        ),
    ])
    .with_units(units)
    .with_spread(spread)
    .with_interpolation(ColorInterpolation::Srgb)
}

fn tile_39_linear_gradient(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(39);
    let shape = Shape::rect([(0.0, 0.0), (60.0, 60.0)]);
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common_canvas((220, 30, 30), (30, 30, 220), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [ox + 10.0, oy + 40.0],
            end: [ox + 70.0, oy + 40.0],
        },
    })
    .expect("valid gradient");

    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new()
                .transform(TransformInstance::translation(ox + 10.0, oy + 10.0))
                .fill(Fill::Gradient(gradient)),
        )
        .unwrap();

    vec![
        // Canvas units are evaluated in screen space, so the transformed shape still
        // follows the tile-space line rather than restarting in local space.
        PixelExpectation::opaque_approx(
            ox as u32 + 15,
            oy as u32 + 40,
            200,
            30,
            50,
            45,
            "t39_left_red",
        ),
        // Right edge should be bluish
        PixelExpectation::opaque_approx(
            ox as u32 + 65,
            oy as u32 + 40,
            50,
            30,
            200,
            45,
            "t39_right_blue",
        ),
    ]
}

fn tile_40_radial_gradient(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(40);
    let shape = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)]);
    let gradient = Gradient::radial(RadialGradientDesc {
        common: two_stop_common((240, 240, 30), (30, 180, 30), SpreadMode::Pad),
        center: [ox + 40.0, oy + 40.0],
        size: RadialGradientSize::ExplicitCircleRadius(30.0),
    })
    .expect("valid gradient");

    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
        )
        .unwrap();

    vec![
        // Center should be yellowish
        PixelExpectation::opaque_approx(
            ox as u32 + 40,
            oy as u32 + 40,
            240,
            240,
            30,
            20,
            "t40_center_yellow",
        ),
        // Sample the green end of the gradient, about 28px from the center.
        PixelExpectation::opaque_approx(
            ox as u32 + 65,
            oy as u32 + 40,
            30,
            180,
            30,
            50,
            "t40_edge_green",
        ),
    ]
}

fn tile_41_conic_gradient(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(41);
    let shape = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)]);
    let tau = std::f32::consts::TAU;
    let gradient = Gradient::conic(ConicGradientDesc {
        common: GradientCommonDesc {
            units: GradientUnits::Local,
            spread: SpreadMode::Pad,
            interpolation: ColorInterpolation::Srgb,
            stops: vec![
                GradientStop {
                    positions: GradientStopPositions::Single(GradientStopOffset::ConicRadians(0.0)),
                    color: Color::from_srgba_f32(1.0, 0.0, 0.0, 1.0),
                    hint_to_next_segment: None,
                },
                GradientStop {
                    positions: GradientStopPositions::Single(GradientStopOffset::ConicRadians(
                        tau / 3.0,
                    )),
                    color: Color::from_srgba_f32(0.0, 1.0, 0.0, 1.0),
                    hint_to_next_segment: None,
                },
                GradientStop {
                    positions: GradientStopPositions::Single(GradientStopOffset::ConicRadians(
                        2.0 * tau / 3.0,
                    )),
                    color: Color::from_srgba_f32(0.0, 0.0, 1.0, 1.0),
                    hint_to_next_segment: None,
                },
                GradientStop {
                    positions: GradientStopPositions::Single(GradientStopOffset::ConicRadians(tau)),
                    color: Color::from_srgba_f32(1.0, 0.0, 0.0, 1.0),
                    hint_to_next_segment: None,
                },
            ]
            .into(),
        },
        center: [ox + 40.0, oy + 40.0],
        start_angle_radians: 0.0,
    })
    .expect("valid gradient");

    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
        )
        .unwrap();

    vec![
        // At 0 degrees, right of center, sample the red end of the gradient.
        PixelExpectation::opaque_approx(
            ox as u32 + 65,
            oy as u32 + 40,
            230,
            0,
            25,
            60,
            "t41_right_red",
        ),
    ]
}

fn tile_42_repeating_linear_gradient(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(42);
    let shape = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)]);
    let gradient = Gradient::linear(LinearGradientDesc {
        common: GradientCommonDesc {
            units: GradientUnits::Local,
            spread: SpreadMode::Repeat,
            interpolation: ColorInterpolation::Srgb,
            stops: vec![
                GradientStop {
                    positions: GradientStopPositions::Single(
                        GradientStopOffset::LinearRadialNormalized(0.0),
                    ),
                    color: Color::from_srgba_f32(0.9, 0.1, 0.1, 1.0),
                    hint_to_next_segment: None,
                },
                GradientStop {
                    positions: GradientStopPositions::Single(
                        GradientStopOffset::LinearRadialNormalized(0.5),
                    ),
                    color: Color::from_srgba_f32(0.1, 0.1, 0.9, 1.0),
                    hint_to_next_segment: None,
                },
                GradientStop {
                    positions: GradientStopPositions::Single(
                        GradientStopOffset::LinearRadialNormalized(1.0),
                    ),
                    color: Color::from_srgba_f32(0.9, 0.1, 0.1, 1.0),
                    hint_to_next_segment: None,
                },
            ]
            .into(),
        },
        // Short axis so it repeats ~3 times across the 60px rect.
        line: LinearGradientLine {
            start: [ox + 10.0, oy + 40.0],
            end: [ox + 30.0, oy + 40.0],
        },
    })
    .expect("valid gradient");

    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
        )
        .unwrap();

    vec![
        // At 10px, sample the midpoint of the first 20px period.
        PixelExpectation::opaque_approx(
            ox as u32 + 20,
            oy as u32 + 40,
            25,
            25,
            200,
            70,
            "t42_repeat_mid_blue",
        ),
        // Midpoint of a later repeated period should still be bluish.
        PixelExpectation::opaque_approx(
            ox as u32 + 60,
            oy as u32 + 40,
            25,
            25,
            200,
            70,
            "t42_repeat_far_blue",
        ),
    ]
}

fn tile_43_gradient_hard_stops(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(43);
    let shape = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)]);
    let gradient = Gradient::linear(LinearGradientDesc {
        common: GradientCommonDesc {
            units: GradientUnits::Local,
            spread: SpreadMode::Pad,
            interpolation: ColorInterpolation::Srgb,
            stops: vec![
                GradientStop {
                    positions: GradientStopPositions::Single(
                        GradientStopOffset::LinearRadialNormalized(0.0),
                    ),
                    color: Color::from_srgba_f32(0.86, 0.2, 0.2, 1.0),
                    hint_to_next_segment: None,
                },
                GradientStop {
                    positions: GradientStopPositions::Single(
                        GradientStopOffset::LinearRadialNormalized(0.5),
                    ),
                    color: Color::from_srgba_f32(0.86, 0.2, 0.2, 1.0),
                    hint_to_next_segment: None,
                },
                GradientStop {
                    positions: GradientStopPositions::Single(
                        GradientStopOffset::LinearRadialNormalized(0.5),
                    ),
                    color: Color::from_srgba_f32(0.12, 0.12, 0.86, 1.0),
                    hint_to_next_segment: None,
                },
                GradientStop {
                    positions: GradientStopPositions::Single(
                        GradientStopOffset::LinearRadialNormalized(1.0),
                    ),
                    color: Color::from_srgba_f32(0.12, 0.12, 0.86, 1.0),
                    hint_to_next_segment: None,
                },
            ]
            .into(),
        },
        line: LinearGradientLine {
            start: [ox + 10.0, oy + 40.0],
            end: [ox + 70.0, oy + 40.0],
        },
    })
    .expect("valid gradient");

    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
        )
        .unwrap();

    vec![
        // Just left of the 50% boundary should still be red.
        PixelExpectation::opaque_approx(
            ox as u32 + 39,
            oy as u32 + 40,
            200,
            50,
            60,
            45,
            "t43_left_of_hard_stop_red",
        ),
        // Just right of the 50% boundary should flip immediately to blue.
        PixelExpectation::opaque_approx(
            ox as u32 + 41,
            oy as u32 + 40,
            30,
            30,
            200,
            45,
            "t43_right_of_hard_stop_blue",
        ),
    ]
}

fn tile_44_gradient_clipped(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(44);

    // Rounded parent creates the clip mask.
    let parent = Shape::rounded_rect(
        [(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)],
        BorderRadii::new(15.0),
    );
    // Child rect filled with a gradient, clipped by rounded parent.
    let child = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)]);

    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common((30, 220, 30), (220, 30, 220), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [ox + 10.0, oy + 10.0],
            end: [ox + 70.0, oy + 70.0],
        },
    })
    .expect("valid gradient");

    let parent_id = scene
        .add_shape(parent, None, None, ShapeDrawOptions::new())
        .unwrap();
    scene
        .add_shape(
            child,
            Some(parent_id),
            None,
            ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
        )
        .unwrap();

    vec![
        // For tile-local pixels, t = (x + y + 1 - 20) / 120 at the pixel center.
        // Interpolate sRGB bytes and allow a tolerance of 2 for GPU rounding.
        PixelExpectation::opaque_approx(
            ox as u32 + 25,
            oy as u32 + 25,
            79,
            171,
            79,
            2,
            "t44_gradient_start",
        ),
        PixelExpectation::opaque_approx(
            ox as u32 + 40,
            oy as u32 + 40,
            127,
            123,
            127,
            2,
            "t44_center_gradient_mix",
        ),
        PixelExpectation::opaque_approx(
            ox as u32 + 55,
            oy as u32 + 55,
            174,
            76,
            174,
            2,
            "t44_gradient_end",
        ),
        // The white canvas shows outside the rounded clip.
        PixelExpectation::opaque(
            ox as u32 + 11,
            oy as u32 + 11,
            255,
            255,
            255,
            "t44_outside_rounded_clip",
        ),
    ]
}

fn tile_45_gradient_group_blur(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(45);

    // Only the shape is blurred; the background stripe must stay sharp.
    let bg_stripe = Shape::rect([(ox + 5.0, oy + 30.0), (ox + 75.0, oy + 50.0)]);
    scene
        .add_shape(
            bg_stripe,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 180, 50)),
        )
        .unwrap(); // green stripe

    // Gradient-filled shape with group blur
    let shape = Shape::rect([(ox + 15.0, oy + 10.0), (ox + 65.0, oy + 70.0)]);
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common((220, 50, 50), (50, 50, 220), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [ox + 15.0, oy + 10.0],
            end: [ox + 65.0, oy + 70.0],
        },
    })
    .expect("valid gradient");

    let id = scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
        )
        .unwrap();

    let blur_params = BlurParams::new(8.0);
    scene
        .set_subtree_effect(
            id,
            SUBTREE_BLUR_EFFECT_ID,
            bytemuck::bytes_of(&blur_params),
            &[],
            SubtreeEffectConfig::new().outset(blur_params.radius),
        )
        .expect("Failed to set subtree effect");

    vec![
        // Pixels outside the left and top edges require both blur passes to spread coverage.
        PixelExpectation::opaque(
            ox as u32 + 14,
            oy as u32 + 40,
            118,
            143,
            78,
            "t45_horizontal_blur_spread",
        ),
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 9,
            227,
            202,
            206,
            "t45_vertical_blur_spread",
        ),
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 40,
            134,
            50,
            137,
            "t45_blurred_gradient_center",
        ),
        // This stripe pixel is beyond the eight-pixel blur radius.
        PixelExpectation::opaque(
            ox as u32 + 5,
            oy as u32 + 40,
            50,
            180,
            50,
            "t45_bg_stripe_sharp",
        ),
    ]
}

fn tile_46_gradient_backdrop_blur(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(46);

    // Red background
    let bg = Shape::rect([(ox + 5.0, oy + 5.0), (ox + 75.0, oy + 75.0)]);
    scene
        .add_shape(
            bg,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 50, 50)),
        )
        .unwrap();

    // Gradient stripe that partially overlaps the backdrop panel.
    // The panel blurs the covered part of the stripe. The uncovered part stays sharp.
    let stripe = Shape::rect([(ox + 10.0, oy + 32.0), (ox + 70.0, oy + 48.0)]);
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common((50, 50, 220), (50, 220, 50), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [ox + 10.0, oy + 32.0],
            end: [ox + 70.0, oy + 48.0],
        },
    })
    .expect("valid gradient");

    scene
        .add_shape(
            stripe,
            None,
            None,
            ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
        )
        .unwrap();

    // A backdrop blur panel with no children.
    let panel = Shape::rect([(ox + 20.0, oy + 15.0), (ox + 60.0, oy + 65.0)]);
    let panel_id = scene
        .add_shape(
            panel,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgba(255, 255, 255, 80)),
        )
        .unwrap();

    let blur_params = BlurParams::new(10.0);
    scene
        .set_backdrop_effect(
            panel_id,
            BACKDROP_BLUR_EFFECT_ID,
            bytemuck::bytes_of(&blur_params),
            &[],
            BackdropEffectConfig::default(),
        )
        .expect("Failed to set backdrop effect");

    vec![
        // The white fill overlays the blurred red background and gradient stripe.
        PixelExpectation::new(
            ox as u32 + 40,
            oy as u32 + 40,
            158,
            185,
            183,
            255,
            "t46_backdrop_interior",
        )
        .with_tolerance(25),
        // The uncovered left side of the gradient stays sharp and blue.
        PixelExpectation::opaque(
            ox as u32 + 12,
            oy as u32 + 40,
            50,
            60,
            210,
            "t46_gradient_stripe_outside",
        )
        .with_tolerance(30),
        // Red background outside panel and stripe
        PixelExpectation::opaque(ox as u32 + 10, oy as u32 + 10, 220, 50, 50, "t46_bg_intact"),
    ]
}

// Gradient regression tiles

/// Stencil increment must draw the parent gradient before its child.
fn tile_47_gradient_nonleaf_stencil(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(47);

    // Rounded corners require stencil clipping for this gradient parent.
    let parent = Shape::rounded_rect(
        [(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)],
        BorderRadii::new(12.0),
    );
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common((220, 30, 30), (30, 30, 220), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [ox + 10.0, oy + 40.0],
            end: [ox + 70.0, oy + 40.0],
        },
    })
    .expect("valid gradient");

    let parent_id = scene
        .add_shape(
            parent,
            None,
            None,
            ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
        )
        .unwrap();

    // Small opaque child in the center.
    let child = Shape::rect([(ox + 30.0, oy + 30.0), (ox + 50.0, oy + 50.0)]);
    scene
        .add_shape(
            child,
            Some(parent_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(255, 255, 0)),
        )
        .unwrap(); // yellow

    vec![
        // Sample the exposed red side of the parent gradient.
        PixelExpectation::opaque_approx(
            ox as u32 + 15,
            oy as u32 + 40,
            200,
            30,
            50,
            60,
            "t47_parent_gradient_left_red",
        ),
        // Sample the exposed blue side of the parent gradient.
        PixelExpectation::opaque_approx(
            ox as u32 + 65,
            oy as u32 + 40,
            50,
            30,
            200,
            60,
            "t47_parent_gradient_right_blue",
        ),
        // The yellow child covers the parent gradient at its center.
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 40,
            255,
            255,
            0,
            "t47_child_yellow",
        ),
    ]
}

/// A solid draw following a gradient must not inherit the gradient binding.
fn tile_48_gradient_state_leak(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(48);

    // Draw the gradient rectangle on the left first.
    let grad_shape = Shape::rect([(ox + 5.0, oy + 10.0), (ox + 37.0, oy + 70.0)]);
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common((220, 30, 30), (30, 220, 30), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [ox + 5.0, oy + 10.0],
            end: [ox + 37.0, oy + 70.0],
        },
    })
    .expect("valid gradient");

    scene
        .add_shape(
            grad_shape,
            None,
            None,
            ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
        )
        .unwrap();

    // Draw the cyan rectangle on the right immediately after the gradient.
    let solid_shape = Shape::rect([(ox + 43.0, oy + 10.0), (ox + 75.0, oy + 70.0)]);
    scene
        .add_shape(
            solid_shape,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(0, 220, 220)),
        )
        .unwrap(); // cyan

    vec![
        // For tile-local pixels, t = (32*(x + 0.5 - 5) + 60*(y + 0.5 - 10)) / 4624.
        // Interpolate sRGB bytes and allow a tolerance of 2 for GPU rounding.
        PixelExpectation::opaque_approx(
            ox as u32 + 13,
            oy as u32 + 25,
            171,
            79,
            30,
            2,
            "t48_gradient_start",
        ),
        PixelExpectation::opaque_approx(
            ox as u32 + 21,
            oy as u32 + 40,
            123,
            127,
            30,
            2,
            "t48_gradient_center",
        ),
        PixelExpectation::opaque_approx(
            ox as u32 + 29,
            oy as u32 + 55,
            76,
            174,
            30,
            2,
            "t48_gradient_end",
        ),
        // The cyan rectangle must not inherit the preceding shape's gradient.
        PixelExpectation::opaque(
            ox as u32 + 59,
            oy as u32 + 40,
            0,
            220,
            220,
            "t48_solid_cyan",
        ),
    ]
}

/// Four quadrant colors expose unit mismatches between CPU angles and shader ramp lookups.
fn tile_49_conic_quadrant_colors(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(49);
    let cx = ox + 40.0;
    let cy = oy + 40.0;

    let shape = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)]);

    let gradient = Gradient::conic(ConicGradientDesc {
        common: GradientCommonDesc {
            units: GradientUnits::Local,
            spread: SpreadMode::Pad,
            interpolation: ColorInterpolation::Srgb,
            stops: vec![
                GradientStop {
                    positions: GradientStopPositions::Single(GradientStopOffset::ConicRadians(0.0)),
                    color: Color::from_srgba_f32(1.0, 0.0, 0.0, 1.0),
                    hint_to_next_segment: None,
                },
                GradientStop {
                    positions: GradientStopPositions::Single(GradientStopOffset::ConicRadians(
                        FRAC_PI_2,
                    )),
                    color: Color::from_srgba_f32(0.0, 1.0, 0.0, 1.0),
                    hint_to_next_segment: None,
                },
                GradientStop {
                    positions: GradientStopPositions::Single(GradientStopOffset::ConicRadians(PI)),
                    color: Color::from_srgba_f32(0.0, 0.0, 1.0, 1.0),
                    hint_to_next_segment: None,
                },
                GradientStop {
                    positions: GradientStopPositions::Single(GradientStopOffset::ConicRadians(
                        3.0 * FRAC_PI_2,
                    )),
                    color: Color::from_srgba_f32(1.0, 1.0, 0.0, 1.0),
                    hint_to_next_segment: None,
                },
                GradientStop {
                    positions: GradientStopPositions::Single(GradientStopOffset::ConicRadians(TAU)),
                    color: Color::from_srgba_f32(1.0, 0.0, 0.0, 1.0),
                    hint_to_next_segment: None,
                },
            ]
            .into(),
        },
        center: [cx, cy],
        start_angle_radians: 0.0,
    })
    .expect("valid gradient");

    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
        )
        .unwrap();

    vec![
        // At 90 degrees, below the center, the gradient is green.
        PixelExpectation::opaque_approx(
            ox as u32 + 40,
            oy as u32 + 65,
            0,
            255,
            0,
            40,
            "t49_bottom_green_90deg",
        ),
        // At 180 degrees, left of the center, the gradient is blue.
        PixelExpectation::opaque_approx(
            ox as u32 + 15,
            oy as u32 + 40,
            0,
            0,
            255,
            40,
            "t49_left_blue_180deg",
        ),
        // At 270 degrees, above the center, the gradient is yellow.
        PixelExpectation::opaque_approx(
            ox as u32 + 40,
            oy as u32 + 15,
            255,
            255,
            0,
            40,
            "t49_top_yellow_270deg",
        ),
    ]
}

/// Visible overflow skips the parent clip but still respects the ancestor clip.
fn tile_50_overflow_visible_delegates_to_ancestor(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(50);

    let outer = Shape::rounded_rect(
        [(ox + 5.0, oy + 5.0), (ox + 75.0, oy + 75.0)],
        BorderRadii::new(12.0),
    );
    let outer_id = scene
        .add_shape(
            outer,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(180, 180, 220)),
        )
        .unwrap();

    let middle = Shape::rounded_rect(
        [(ox + 25.0, oy + 25.0), (ox + 55.0, oy + 55.0)],
        BorderRadii::new(6.0),
    );
    let middle_id = scene
        .add_shape(
            middle,
            Some(outer_id),
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(100, 200, 120))
                .clips_children(false),
        )
        .unwrap();

    let child = Shape::rect([(ox + 0.0, oy + 35.0), (ox + 80.0, oy + 50.0)]);
    scene
        .add_shape(
            child,
            Some(middle_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 60, 60)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            ox as u32 + 15,
            oy as u32 + 42,
            220,
            60,
            60,
            "t50_child_visible_outside_middle",
        ),
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 42,
            220,
            60,
            60,
            "t50_child_over_middle",
        ),
        PixelExpectation::opaque(
            ox as u32 + 2,
            oy as u32 + 42,
            255,
            255,
            255,
            "t50_outer_still_clips_child",
        ),
    ]
}

/// A non-clipping rectangle must preserve the ancestor clip for its descendants.
fn tile_51_clip_rect_overflow_visible_container(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(51);

    let outer = Shape::rounded_rect(
        [(ox + 5.0, oy + 5.0), (ox + 75.0, oy + 75.0)],
        BorderRadii::new(12.0),
    );
    let outer_id = scene
        .add_shape(
            outer,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(180, 180, 220)),
        )
        .unwrap();

    let container_id = scene
        .add_clipping_rect(
            [(ox + 25.0, oy + 25.0), (ox + 55.0, oy + 55.0)],
            Some(outer_id),
            None::<TransformInstance>,
            false,
        )
        .unwrap();

    let child = Shape::rect([(ox + 0.0, oy + 35.0), (ox + 80.0, oy + 50.0)]);
    scene
        .add_shape(
            child,
            Some(container_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(70, 80, 220)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            ox as u32 + 15,
            oy as u32 + 42,
            70,
            80,
            220,
            "t51_child_visible_outside_clip_rect",
        ),
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 42,
            70,
            80,
            220,
            "t51_child_inside_clip_rect",
        ),
        PixelExpectation::opaque(
            ox as u32 + 2,
            oy as u32 + 42,
            255,
            255,
            255,
            "t51_outer_still_clips_child",
        ),
    ]
}

/// Visible overflow clips the backdrop to its node and descendants to the ancestor.
fn tile_52_backdrop_overflow_visible_children(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(52);

    let outer = Shape::rounded_rect(
        [(ox + 5.0, oy + 5.0), (ox + 75.0, oy + 75.0)],
        BorderRadii::new(12.0),
    );
    let outer_id = scene
        .add_shape(
            outer,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(185, 185, 220)),
        )
        .unwrap();

    let backdrop_panel = Shape::rounded_rect(
        [(ox + 25.0, oy + 25.0), (ox + 55.0, oy + 55.0)],
        BorderRadii::new(6.0),
    );
    let panel_id = scene
        .add_shape(
            backdrop_panel,
            Some(outer_id),
            None,
            ShapeDrawOptions::new()
                .color(Color::rgba(255, 255, 255, 80))
                .clips_children(false),
        )
        .unwrap();

    let blur_params = BlurParams::new(5.0);
    scene
        .set_backdrop_effect(
            panel_id,
            BACKDROP_BLUR_EFFECT_ID,
            bytemuck::bytes_of(&blur_params),
            &[],
            BackdropEffectConfig::default(),
        )
        .expect("Failed to set backdrop effect");

    let child = Shape::rect([(ox + 0.0, oy + 35.0), (ox + 80.0, oy + 50.0)]);
    scene
        .add_shape(
            child,
            Some(panel_id),
            None,
            ShapeDrawOptions::new().color(Color::rgb(230, 70, 70)),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            ox as u32 + 15,
            oy as u32 + 42,
            230,
            70,
            70,
            "t52_child_visible_outside_backdrop",
        ),
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 42,
            230,
            70,
            70,
            "t52_child_inside_backdrop",
        ),
        PixelExpectation::opaque_approx(
            ox as u32 + 40,
            oy as u32 + 30,
            207,
            207,
            231,
            25,
            "t52_panel_pass_inside_outside_child",
        ),
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 22,
            185,
            185,
            220,
            "t52_outside_panel_shows_outer",
        ),
        PixelExpectation::opaque(
            ox as u32 + 2,
            oy as u32 + 42,
            255,
            255,
            255,
            "t52_outer_still_clips_child",
        ),
    ]
}

fn tile_53_texture_original_size(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(53);
    let shape = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)]);
    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new()
                .background_texture(ShapeTextureOptions::new(SOLID_RED_TEXTURE_ID))
                .foreground_texture(
                    ShapeTextureOptions::new(BANDED_20X20_TEXTURE_ID)
                        .fit_mode(ShapeTextureFitMode::OriginalSize),
                )
                .color(Color::WHITE),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            ox as u32 + 19,
            oy as u32 + 20,
            0,
            255,
            0,
            "t53_original_size_texture_visible",
        ),
        PixelExpectation::opaque(
            ox as u32 + 18,
            oy as u32 + 13,
            0,
            0,
            255,
            "t53_offset_upload_blue_band",
        ),
        PixelExpectation::opaque(
            ox as u32 + 45,
            oy as u32 + 20,
            255,
            0,
            0,
            "t53_foreground_original_size_does_not_stretch",
        ),
    ]
}

fn tile_54_texture_original_size_scaled(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(54);
    let shape = Shape::rect([(0.0, 0.0), (20.0, 20.0)]);
    scene
        .add_shape(
            shape,
            None,
            None,
            ShapeDrawOptions::new()
                .background_texture(
                    ShapeTextureOptions::new(BANDED_20X20_TEXTURE_ID)
                        .fit_mode(ShapeTextureFitMode::OriginalSize),
                )
                .color(Color::WHITE)
                .transform(TransformInstance::affine_2d(
                    2.0,
                    0.0,
                    0.0,
                    2.0,
                    ox + 10.0,
                    oy + 10.0,
                )),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            ox as u32 + 30,
            oy as u32 + 30,
            0,
            255,
            0,
            "t54_scaled_original_size_texture_scales_with_shape_center",
        ),
        PixelExpectation::opaque(
            ox as u32 + 45,
            oy as u32 + 20,
            0,
            255,
            0,
            "t54_scaled_original_size_texture_scales_with_shape_edge",
        ),
        PixelExpectation::opaque(
            ox as u32 + 55,
            oy as u32 + 20,
            255,
            255,
            255,
            "t54_scaled_original_size_texture_clipped_outside_scaled_shape",
        ),
    ]
}

fn tile_55_backdrop_capture_screen_rect(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(55);

    let red_source = Shape::rect([(ox + 5.0, oy + 10.0), (ox + 35.0, oy + 40.0)]);
    scene
        .add_shape(
            red_source,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 50, 50)),
        )
        .unwrap();

    let blue_behind_panel = Shape::rect([(ox + 45.0, oy + 20.0), (ox + 75.0, oy + 50.0)]);
    scene
        .add_shape(
            blue_behind_panel,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 50, 220)),
        )
        .unwrap();

    let panel = Shape::rect([(ox + 45.0, oy + 20.0), (ox + 75.0, oy + 50.0)]);
    let panel_id = scene
        .add_shape(panel, None, None, ShapeDrawOptions::new())
        .unwrap();

    scene
        .set_backdrop_effect(
            panel_id,
            BACKDROP_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::new()
                .capture_area(BackdropCaptureArea::ScreenRect([
                    (ox + 5.0, oy + 10.0),
                    (ox + 35.0, oy + 40.0),
                ]))
                .downsample(1.0),
        )
        .expect("Failed to set backdrop screen-rect effect");

    vec![
        PixelExpectation::opaque(
            ox as u32 + 60,
            oy as u32 + 35,
            220,
            50,
            50,
            "t55_panel_uses_captured_rect",
        ),
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 35,
            255,
            255,
            255,
            "t55_outside_panel_stays_canvas_bg",
        ),
        PixelExpectation::opaque(
            ox as u32 + 20,
            oy as u32 + 25,
            220,
            50,
            50,
            "t55_source_rect_stays_red",
        ),
    ]
}

fn tile_56_backdrop_capture_downsampled(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(56);

    let green_source = Shape::rect([(ox + 5.0, oy + 10.0), (ox + 45.0, oy + 50.0)]);
    scene
        .add_shape(
            green_source,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 180, 50)),
        )
        .unwrap();

    let red_behind_panel = Shape::rect([(ox + 50.0, oy + 15.0), (ox + 75.0, oy + 55.0)]);
    scene
        .add_shape(
            red_behind_panel,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 50, 50)),
        )
        .unwrap();

    let panel = Shape::rect([(ox + 50.0, oy + 15.0), (ox + 75.0, oy + 55.0)]);
    let panel_id = scene
        .add_shape(panel, None, None, ShapeDrawOptions::new())
        .unwrap();

    scene
        .set_backdrop_effect(
            panel_id,
            BACKDROP_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::new()
                .capture_area(BackdropCaptureArea::ScreenRect([
                    (ox + 5.0, oy + 10.0),
                    (ox + 45.0, oy + 50.0),
                ]))
                .downsample(0.5),
        )
        .expect("Failed to set downsampled backdrop effect");

    vec![
        PixelExpectation::opaque(
            ox as u32 + 62,
            oy as u32 + 35,
            50,
            180,
            50,
            "t56_downsampled_panel_stays_green",
        ),
        PixelExpectation::opaque(
            ox as u32 + 47,
            oy as u32 + 35,
            255,
            255,
            255,
            "t56_gap_between_source_and_panel_is_canvas_bg",
        ),
        PixelExpectation::opaque(
            ox as u32 + 20,
            oy as u32 + 25,
            50,
            180,
            50,
            "t56_source_rect_stays_green",
        ),
    ]
}

fn tile_57_gradient_backdrop_oversized_capture_falls_back(
    scene: &mut Scene,
) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(57);

    let panel = Shape::rect([(ox + 10.0, oy + 10.0), (ox + 70.0, oy + 70.0)]);
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common((220, 30, 30), (30, 30, 220), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [ox + 10.0, oy + 40.0],
            end: [ox + 70.0, oy + 40.0],
        },
    })
    .expect("valid gradient");

    let panel_id = scene
        .add_shape(
            panel,
            None,
            None,
            ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
        )
        .unwrap();

    scene
        .set_backdrop_effect(
            panel_id,
            BACKDROP_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::new().capture_area(BackdropCaptureArea::ScreenRect([
                (0.0, 0.0),
                (20_000.0, 20_000.0),
            ])),
        )
        .expect("Failed to set oversized gradient backdrop effect");

    vec![
        PixelExpectation::opaque_approx(
            ox as u32 + 20,
            oy as u32 + 40,
            190,
            30,
            60,
            60,
            "t57_left_side_remains_gradient_red",
        ),
        PixelExpectation::opaque_approx(
            ox as u32 + 60,
            oy as u32 + 40,
            60,
            30,
            190,
            60,
            "t57_right_side_remains_gradient_blue",
        ),
        PixelExpectation::opaque(
            ox as u32 + 5,
            oy as u32 + 5,
            255,
            255,
            255,
            "t57_outside_panel_stays_canvas_bg",
        ),
    ]
}

fn tile_58_backdrop_budgeted_capture_falls_back(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(58);

    let red_source = Shape::rect([(ox + 5.0, oy + 10.0), (ox + 75.0, oy + 45.0)]);
    scene
        .add_shape(
            red_source,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 50, 50)),
        )
        .unwrap();

    let blue_behind_panel = Shape::rect([(ox + 45.0, oy + 20.0), (ox + 75.0, oy + 50.0)]);
    scene
        .add_shape(
            blue_behind_panel,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 50, 220)),
        )
        .unwrap();

    let panel = Shape::rect([(ox + 45.0, oy + 20.0), (ox + 75.0, oy + 50.0)]);
    let panel_id = scene
        .add_shape(panel, None, None, ShapeDrawOptions::new())
        .unwrap();

    scene
        .set_backdrop_effect(
            panel_id,
            BACKDROP_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::new().capture_area(BackdropCaptureArea::ScreenRect([
                (ox + 5.0, oy + 10.0),
                (ox + 1_505.0, oy + 1_510.0),
            ])),
        )
        .expect("Failed to set budgeted backdrop effect");

    vec![
        PixelExpectation::opaque(
            ox as u32 + 60,
            oy as u32 + 35,
            50,
            50,
            220,
            "t58_panel_stays_underlying_blue_when_capture_budget_skips",
        ),
        PixelExpectation::opaque(
            ox as u32 + 20,
            oy as u32 + 25,
            220,
            50,
            50,
            "t58_source_rect_stays_red",
        ),
        PixelExpectation::opaque(
            ox as u32 + 40,
            oy as u32 + 60,
            255,
            255,
            255,
            "t58_outside_panel_stays_canvas_bg",
        ),
    ]
}

fn tile_59_backdrop_node_bounds_offscreen_preserves_size(
    scene: &mut Scene,
) -> Vec<PixelExpectation> {
    let (ox, oy) = tile_origin(59);

    let red_band = Shape::rect([(ox + 60.0, oy + 15.0), (ox + 70.0, oy + 55.0)]);
    scene
        .add_shape(
            red_band,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 50, 50)),
        )
        .unwrap();

    let green_band = Shape::rect([(ox + 70.0, oy + 15.0), (ox + 80.0, oy + 55.0)]);
    scene
        .add_shape(
            green_band,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 180, 50)),
        )
        .unwrap();

    let blue_offscreen_band = Shape::rect([(ox + 80.0, oy + 15.0), (ox + 170.0, oy + 55.0)]);
    scene
        .add_shape(
            blue_offscreen_band,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 50, 220)),
        )
        .unwrap();

    let yellow_offscreen_band = Shape::rect([(ox + 170.0, oy + 15.0), (ox + 190.0, oy + 55.0)]);
    scene
        .add_shape(
            yellow_offscreen_band,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 200, 50)),
        )
        .unwrap();

    let panel = Shape::rect([(ox + 60.0, oy + 15.0), (ox + 190.0, oy + 55.0)]);
    let panel_id = scene
        .add_shape(panel, None, None, ShapeDrawOptions::new())
        .unwrap();

    scene
        .set_backdrop_effect(
            panel_id,
            BACKDROP_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::default(),
        )
        .expect("Failed to set offscreen node-bounds backdrop effect");

    vec![
        PixelExpectation::opaque(
            ox as u32 + 65,
            oy as u32 + 35,
            220,
            50,
            50,
            "t59_visible_left_half_stays_red",
        ),
        PixelExpectation::opaque(
            ox as u32 + 75,
            oy as u32 + 35,
            50,
            180,
            50,
            "t59_visible_right_half_stays_green",
        ),
        PixelExpectation::opaque(
            ox as u32 + 85,
            oy as u32 + 35,
            50,
            50,
            220,
            "t59_preserves_size_middle_is_blue",
        ),
        PixelExpectation::opaque(
            ox as u32 + 55,
            oy as u32 + 35,
            255,
            255,
            255,
            "t59_outside_panel_stays_canvas_bg",
        ),
    ]
}

/// The cached effect must draw beyond the source bounds and behind its fill.
fn tile_60_cached_shape_mask_effect_rect(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(60);
    let shape = Shape::rect([
        (origin_x + 20.0, origin_y + 20.0),
        (origin_x + 50.0, origin_y + 50.0),
    ]);
    let shape_id = scene
        .add_shape(
            shape,
            None,
            Some(GeometryId(60_060)),
            ShapeDrawOptions::new().color(Color::rgb(220, 50, 50)),
        )
        .unwrap();
    let transparent_child = Shape::rect([
        (origin_x + 30.0, origin_y + 30.0),
        (origin_x + 40.0, origin_y + 40.0),
    ]);
    scene
        .add_shape(
            transparent_child,
            Some(shape_id),
            None,
            ShapeDrawOptions::new().color(Color::TRANSPARENT),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            shape_id,
            SHAPE_DROP_EFFECT_ID,
            &[],
            &[],
            ShapeMaskEffectConfig::new().outset(12.0),
        )
        .expect("Failed to attach rectangular cached shape mask effect");

    vec![
        PixelExpectation::opaque(
            origin_x as u32 + 35,
            origin_y as u32 + 35,
            220,
            50,
            50,
            "t60_source_draws_over_effect",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 55,
            origin_y as u32 + 35,
            0,
            0,
            255,
            "t60_effect_extends_outside_source",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 15,
            origin_y as u32 + 5,
            255,
            255,
            255,
            "t60_padding_stays_transparent",
        ),
    ]
}

fn tile_61_cached_shape_mask_effect_path_clipped(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(61);
    let clip_parent = Shape::rounded_rect(
        [
            (origin_x + 10.0, origin_y + 8.0),
            (origin_x + 60.0, origin_y + 60.0),
        ],
        BorderRadii::new(8.0),
    );
    let clip_parent_id = scene
        .add_shape(clip_parent, None, None, ShapeDrawOptions::new())
        .unwrap();

    let path = Shape::builder()
        .begin((origin_x + 20.0, origin_y + 15.0))
        .line_to((origin_x + 50.0, origin_y + 15.0))
        .line_to((origin_x + 35.0, origin_y + 45.0))
        .close()
        .build();
    let path_id = scene
        .add_shape(
            path,
            Some(clip_parent_id),
            Some(GeometryId(61_061)),
            ShapeDrawOptions::new().color(Color::rgb(50, 180, 50)),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            path_id,
            SHAPE_DROP_EFFECT_ID,
            &[],
            &[],
            ShapeMaskEffectConfig::new().outset(12.0),
        )
        .expect("Failed to attach path cached shape mask effect");

    vec![
        PixelExpectation::opaque(
            origin_x as u32 + 35,
            origin_y as u32 + 25,
            50,
            180,
            50,
            "t61_path_draws_over_effect",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 53,
            origin_y as u32 + 28,
            0,
            0,
            255,
            "t61_path_effect_outside_geometry",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 65,
            origin_y as u32 + 28,
            255,
            255,
            255,
            "t61_ancestor_clips_effect",
        ),
    ]
}

/// Group preprocessing must include the node's shape mask effect exactly once.
fn tile_62_cached_shape_mask_effect_inside_subtree_effect(
    scene: &mut Scene,
) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(62);
    let shape = Shape::rect([
        (origin_x + 20.0, origin_y + 20.0),
        (origin_x + 50.0, origin_y + 50.0),
    ]);
    let shape_id = scene
        .add_shape(
            shape,
            None,
            Some(GeometryId(62_062)),
            ShapeDrawOptions::new().color(Color::rgb(220, 50, 50)),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            shape_id,
            SHAPE_DROP_EFFECT_ID,
            &[],
            &[],
            ShapeMaskEffectConfig::new().outset(12.0),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            shape_id,
            SUBTREE_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            origin_x as u32 + 35,
            origin_y as u32 + 35,
            220,
            50,
            50,
            "t62_group_keeps_source_over_effect",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 55,
            origin_y as u32 + 35,
            0,
            0,
            255,
            "t62_group_contains_shape_mask_effect_once",
        ),
    ]
}

/// Backdrop capture must include the target node's shape mask effect.
fn tile_63_cached_shape_mask_effect_with_backdrop(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(63);
    let backdrop_source = Shape::rect([
        (origin_x + 5.0, origin_y + 5.0),
        (origin_x + 75.0, origin_y + 70.0),
    ]);
    scene
        .add_shape(
            backdrop_source,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 200, 50)),
        )
        .unwrap();

    let panel = Shape::rect([
        (origin_x + 20.0, origin_y + 20.0),
        (origin_x + 50.0, origin_y + 50.0),
    ]);
    let panel_id = scene
        .add_shape(
            panel,
            None,
            Some(GeometryId(63_063)),
            ShapeDrawOptions::new(),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            panel_id,
            SHAPE_DROP_EFFECT_ID,
            &[],
            &[],
            ShapeMaskEffectConfig::new().outset(12.0),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            panel_id,
            BACKDROP_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::default(),
        )
        .unwrap();

    vec![
        PixelExpectation::opaque(
            origin_x as u32 + 35,
            origin_y as u32 + 35,
            0,
            0,
            255,
            "t63_backdrop_includes_shape_mask_effect",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 55,
            origin_y as u32 + 35,
            0,
            0,
            255,
            "t63_shape_mask_effect_draws_behind_backdrop_node",
        ),
    ]
}

fn tile_64_drop_shadow_with_backdrop_blur(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(64);
    let backing_shape = Shape::rect([
        (origin_x + 6.0, origin_y + 6.0),
        (origin_x + 72.0, origin_y + 42.0),
    ]);
    scene
        .add_shape(
            backing_shape,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(245, 190, 70)),
        )
        .unwrap();

    let card = Shape::rounded_rect(
        [
            (origin_x + 18.0, origin_y + 14.0),
            (origin_x + 56.0, origin_y + 52.0),
        ],
        BorderRadii::new(8.0),
    );
    let card_id = scene
        .add_shape(
            card,
            None,
            Some(GeometryId(64_064)),
            ShapeDrawOptions::new().color(Color::rgba(75, 125, 235, 150)),
        )
        .unwrap();
    let shadow_params = DropShadowParams {
        radius: 5.0,
        sigma: 2.0,
        offset: [7.0, 8.0],
        color: [0.0, 0.0, 0.0, 0.65],
    };
    scene
        .set_shape_mask_effect(
            card_id,
            DROP_SHADOW_EFFECT_ID,
            bytemuck::bytes_of(&shadow_params),
            &[],
            ShapeMaskEffectConfig::new().outsets(8.0, 8.0, 20.0, 22.0),
        )
        .expect("Failed to attach visual drop shadow effect");
    let backdrop_blur_params = BlurParams::new(5.0);
    scene
        .set_backdrop_effect(
            card_id,
            BACKDROP_BLUR_EFFECT_ID,
            bytemuck::bytes_of(&backdrop_blur_params),
            &[],
            BackdropEffectConfig::default(),
        )
        .expect("Failed to attach backdrop blur to shadowed card");

    vec![
        PixelExpectation::opaque(
            origin_x as u32 + 10,
            origin_y as u32 + 20,
            245,
            190,
            70,
            "t64_backing_shape_is_visible",
        ),
        PixelExpectation::opaque_approx(
            origin_x as u32 + 62,
            origin_y as u32 + 35,
            191,
            148,
            53,
            8,
            "t64_backing_shape_visible_through_shadow",
        ),
        PixelExpectation::opaque_approx(
            origin_x as u32 + 35,
            origin_y as u32 + 30,
            115,
            122,
            187,
            12,
            "t64_translucent_card_tints_blurred_backdrop",
        ),
        PixelExpectation::opaque_approx(
            origin_x as u32 + 35,
            origin_y as u32 + 41,
            117,
            129,
            195,
            12,
            "t64_backdrop_edge_blurs_inside_card",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 10,
            origin_y as u32 + 41,
            245,
            190,
            70,
            "t64_backdrop_edge_stays_sharp_outside_card",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 10,
            origin_y as u32 + 44,
            255,
            255,
            255,
            "t64_below_backdrop_edge_stays_white_outside_card",
        ),
        PixelExpectation::opaque_approx(
            origin_x as u32 + 62,
            origin_y as u32 + 57,
            234,
            234,
            234,
            10,
            "t64_shadow_has_soft_diagonal_falloff",
        ),
        PixelExpectation::opaque_approx(
            origin_x as u32 + 42,
            origin_y as u32 + 57,
            170,
            170,
            170,
            10,
            "t64_shadow_body_visible_below_card",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 75,
            origin_y as u32 + 10,
            255,
            255,
            255,
            "t64_shadow_outsets_remain_transparent",
        ),
    ]
}

/// A grouped backdrop must capture the shape mask effect already drawn in its subtree.
fn tile_65_grouped_shape_mask_effect_in_backdrop(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(65);
    let backing_shape = Shape::rect([
        (origin_x + 5.0, origin_y + 5.0),
        (origin_x + 75.0, origin_y + 70.0),
    ]);
    scene
        .add_shape(
            backing_shape,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 200, 50)),
        )
        .unwrap();

    let group_root = Shape::rect([
        (origin_x + 8.0, origin_y + 8.0),
        (origin_x + 72.0, origin_y + 65.0),
    ]);
    let group_root_id = scene
        .add_shape(group_root, None, None, ShapeDrawOptions::new())
        .unwrap();

    let panel = Shape::rect([
        (origin_x + 20.0, origin_y + 20.0),
        (origin_x + 50.0, origin_y + 50.0),
    ]);
    let panel_id = scene
        .add_shape(
            panel,
            Some(group_root_id),
            Some(GeometryId(65_065)),
            ShapeDrawOptions::new(),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            panel_id,
            SHAPE_DROP_EFFECT_ID,
            &[],
            &[],
            ShapeMaskEffectConfig::new().outset(12.0),
        )
        .expect("Failed to attach grouped cached shape mask effect");
    scene
        .set_backdrop_effect(
            panel_id,
            BACKDROP_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::default(),
        )
        .expect("Failed to attach grouped backdrop effect");
    scene
        .set_subtree_effect(
            group_root_id,
            SUBTREE_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::default(),
        )
        .expect("Failed to attach enclosing subtree effect");

    vec![
        PixelExpectation::opaque(
            origin_x as u32 + 35,
            origin_y as u32 + 35,
            0,
            0,
            255,
            "t65_grouped_backdrop_includes_shape_mask_effect",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 55,
            origin_y as u32 + 35,
            0,
            0,
            255,
            "t65_grouped_shape_mask_effect_draws_outside_panel",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 10,
            origin_y as u32 + 10,
            220,
            200,
            50,
            "t65_scene_behind_group_remains_visible",
        ),
    ]
}

/// Shape, backdrop, and subtree effects on one node must preserve painter order.
fn tile_66_same_node_shape_backdrop_and_subtree_effects(
    scene: &mut Scene,
) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(66);
    let backing_shape = Shape::rect([
        (origin_x + 5.0, origin_y + 5.0),
        (origin_x + 75.0, origin_y + 70.0),
    ]);
    scene
        .add_shape(
            backing_shape,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(50, 180, 80)),
        )
        .unwrap();

    let panel = Shape::rect([
        (origin_x + 20.0, origin_y + 20.0),
        (origin_x + 50.0, origin_y + 50.0),
    ]);
    let panel_id = scene
        .add_shape(
            panel,
            None,
            Some(GeometryId(66_066)),
            ShapeDrawOptions::new(),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            panel_id,
            SHAPE_DROP_EFFECT_ID,
            &[],
            &[],
            ShapeMaskEffectConfig::new().outset(12.0),
        )
        .expect("Failed to attach same-node cached shape mask effect");
    scene
        .set_backdrop_effect(
            panel_id,
            BACKDROP_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::default(),
        )
        .expect("Failed to attach same-node backdrop effect");
    scene
        .set_subtree_effect(
            panel_id,
            SUBTREE_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::default(),
        )
        .expect("Failed to attach same-node subtree effect");

    vec![
        PixelExpectation::opaque(
            origin_x as u32 + 35,
            origin_y as u32 + 35,
            0,
            0,
            255,
            "t66_grouped_backdrop_includes_same_node_shape_mask_effect",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 55,
            origin_y as u32 + 35,
            0,
            0,
            255,
            "t66_group_result_contains_shape_mask_effect_outside_panel",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 10,
            origin_y as u32 + 10,
            50,
            180,
            80,
            "t66_scene_behind_group_remains_unprocessed",
        ),
    ]
}

/// Halving the mask resolution, shader sigma, and offset must preserve the shadow size.
/// Bilinear upscaling slightly softens its edges.
fn tile_67_downsampled_drop_shadow_with_backdrop_blur(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(67);
    let backing_shape = Shape::rect([
        (origin_x + 6.0, origin_y + 6.0),
        (origin_x + 72.0, origin_y + 42.0),
    ]);
    scene
        .add_shape(
            backing_shape,
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(245, 190, 70)),
        )
        .unwrap();

    let card = Shape::rounded_rect(
        [
            (origin_x + 18.0, origin_y + 14.0),
            (origin_x + 56.0, origin_y + 52.0),
        ],
        BorderRadii::new(8.0),
    );
    let card_id = scene
        .add_shape(
            card,
            None,
            Some(GeometryId(67_067)),
            ShapeDrawOptions::new().color(Color::rgba(75, 125, 235, 150)),
        )
        .unwrap();
    let shadow_params = DropShadowParams {
        radius: 5.0,
        sigma: 1.0,
        offset: [3.5, 4.0],
        color: [0.0, 0.0, 0.0, 0.65],
    };
    scene
        .set_shape_mask_effect(
            card_id,
            DROP_SHADOW_EFFECT_ID,
            bytemuck::bytes_of(&shadow_params),
            &[],
            ShapeMaskEffectConfig::new()
                .outsets(8.0, 8.0, 20.0, 22.0)
                .downsample(0.5),
        )
        .expect("Failed to attach downsampled drop shadow effect");
    let backdrop_blur_params = BlurParams::new(5.0);
    scene
        .set_backdrop_effect(
            card_id,
            BACKDROP_BLUR_EFFECT_ID,
            bytemuck::bytes_of(&backdrop_blur_params),
            &[],
            BackdropEffectConfig::default(),
        )
        .expect("Failed to attach backdrop blur to downsampled shadow card");

    vec![
        PixelExpectation::opaque(
            origin_x as u32 + 10,
            origin_y as u32 + 20,
            245,
            190,
            70,
            "t67_backing_shape_is_visible",
        ),
        PixelExpectation::opaque_approx(
            origin_x as u32 + 62,
            origin_y as u32 + 35,
            191,
            148,
            53,
            12,
            "t67_backing_shape_visible_through_shadow",
        ),
        PixelExpectation::opaque_approx(
            origin_x as u32 + 35,
            origin_y as u32 + 30,
            115,
            122,
            187,
            12,
            "t67_translucent_card_tints_blurred_backdrop",
        ),
        PixelExpectation::opaque_approx(
            origin_x as u32 + 35,
            origin_y as u32 + 41,
            117,
            129,
            195,
            12,
            "t67_backdrop_edge_blurs_inside_card",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 10,
            origin_y as u32 + 41,
            245,
            190,
            70,
            "t67_backdrop_edge_stays_sharp_outside_card",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 10,
            origin_y as u32 + 44,
            255,
            255,
            255,
            "t67_below_backdrop_edge_stays_white_outside_card",
        ),
        PixelExpectation::opaque_approx(
            origin_x as u32 + 62,
            origin_y as u32 + 57,
            234,
            234,
            234,
            12,
            "t67_shadow_has_soft_diagonal_falloff",
        ),
        PixelExpectation::opaque_approx(
            origin_x as u32 + 42,
            origin_y as u32 + 57,
            170,
            170,
            170,
            12,
            "t67_shadow_body_visible_below_card",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 75,
            origin_y as u32 + 10,
            255,
            255,
            255,
            "t67_shadow_outsets_remain_transparent",
        ),
    ]
}

/// Shared geometry crosses solid, texture, and gradient pipeline boundaries.
fn tile_71_shared_geometry_material_batches(scene: &mut Scene) -> Vec<PixelExpectation> {
    // Leave the left viewport edge for the padded backdrop capture.
    let (origin_x, origin_y) = tile_origin(73);
    let shape_key = ShapeKey(71_001);
    scene
        .load_shape(
            Shape::rect([(0.0, 0.0), (18.0, 18.0)]),
            shape_key,
            Some(GeometryId(71_001)),
        )
        .unwrap();
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common((255, 0, 0), (0, 0, 255), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [0.0, 0.0],
            end: [18.0, 0.0],
        },
    })
    .expect("valid material batch gradient");
    let options = [
        ShapeDrawOptions::new().color(Color::rgb(255, 0, 0)),
        ShapeDrawOptions::new().color(Color::rgb(0, 0, 255)),
        ShapeDrawOptions::new().color(Color::rgb(255, 255, 0)),
        ShapeDrawOptions::new().background_texture_id(SOLID_GREEN_TEXTURE_ID),
        ShapeDrawOptions::new().background_texture_id(SOLID_GREEN_TEXTURE_ID),
        ShapeDrawOptions::new().foreground_texture_id(SOLID_GREEN_TEXTURE_ID),
        ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
        ShapeDrawOptions::new().color(Color::rgb(255, 0, 255)),
        ShapeDrawOptions::new().color(Color::rgb(0, 255, 255)),
    ];
    for (index, options) in options.into_iter().enumerate() {
        let x = origin_x + 8.0 + (index % 3) as f32 * 23.0;
        let y = origin_y + 8.0 + (index / 3) as f32 * 23.0;
        scene
            .add_cached_shape(
                shape_key,
                None,
                options.transform(TransformInstance::translation(x, y)),
            )
            .expect("queue material batch shape");
    }

    [
        (12, 16, [255, 0, 0], "t71_batched_red"),
        (35, 16, [0, 0, 255], "t71_batched_blue"),
        (58, 16, [255, 255, 0], "t71_batched_yellow"),
        (12, 39, [0, 255, 0], "t71_batched_background_texture_first"),
        (35, 39, [0, 255, 0], "t71_batched_background_texture_second"),
        (58, 39, [0, 255, 0], "t71_foreground_texture"),
        (12, 62, [191, 0, 64], "t71_gradient_left"),
        (21, 62, [64, 0, 191], "t71_gradient_right"),
        (35, 62, [255, 0, 255], "t71_batched_magenta_after_gradient"),
        (58, 62, [0, 255, 255], "t71_batched_cyan_after_gradient"),
        (29, 39, [255, 255, 255], "t71_between_instances"),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
    })
    .collect()
}

/// The outer tint must include each nested group and cached shape texture exactly once.
fn tile_72_nested_group_textures(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(72);
    let tint_effect_id = EffectId(72_001);
    let nested_effect_id = EffectId(72_002);
    scene
        .load_effect(
            tint_effect_id,
            &[EffectPass {
                source: SHADOW_TINT_WGSL,
                inputs: &[EffectInput {
                    name: "mask",
                    source: EffectInputSource::Content,
                }],
            }],
        )
        .unwrap();
    scene
        .load_effect(
            nested_effect_id,
            &[
                EffectPass {
                    source: PASSTHROUGH_WGSL,
                    inputs: &[EffectInput {
                        name: "image",
                        source: EffectInputSource::Content,
                    }],
                },
                EffectPass {
                    source: PASSTHROUGH_WGSL,
                    inputs: &[EffectInput {
                        name: "image",
                        source: EffectInputSource::PassOutput(0),
                    }],
                },
            ],
        )
        .unwrap();

    let outer = scene
        .add_shape(
            Shape::rect([
                (origin_x + 4.0, origin_y + 4.0),
                (origin_x + 76.0, origin_y + 76.0),
            ]),
            None,
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    let nested = scene
        .add_shape(
            Shape::rect([
                (origin_x + 8.0, origin_y + 8.0),
                (origin_x + 64.0, origin_y + 64.0),
            ]),
            Some(outer),
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    let shape = scene
        .add_shape(
            Shape::rect([
                (origin_x + 16.0, origin_y + 16.0),
                (origin_x + 44.0, origin_y + 44.0),
            ]),
            Some(nested),
            Some(GeometryId(72_003)),
            ShapeDrawOptions::new().background_texture_id(SOLID_GREEN_TEXTURE_ID),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            shape,
            SHAPE_DROP_EFFECT_ID,
            &[],
            &[],
            ShapeMaskEffectConfig::new().outset(12.0),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            shape,
            BACKDROP_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::default(),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            nested,
            nested_effect_id,
            &[],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    let tint = DropShadowParams {
        radius: 0.0,
        sigma: 1.0,
        offset: [0.0, 0.0],
        color: [0.5, 0.0, 0.0, 0.5],
    };
    scene
        .set_subtree_effect(
            outer,
            tint_effect_id,
            bytemuck::bytes_of(&tint),
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();

    [
        (
            30,
            30,
            [255, 187, 187],
            "t72_tinted_source_texture_inside_nested_group",
        ),
        (
            48,
            32,
            [255, 187, 187],
            "t72_tinted_cached_shape_texture_outside_source",
        ),
        (12, 12, [255, 255, 255], "t72_transparent_group_area"),
        (60, 32, [255, 255, 255], "t72_outside_cached_shape_texture"),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque_approx(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            2,
            label,
        )
    })
    .collect()
}

/// Both materials sample a padded, downsampled capture of the scene and transparent group prefix.
fn tile_73_padded_layered_backdrops(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(71);
    let effect_id = EffectId(73_001);
    scene
        .load_effect(
            effect_id,
            &[EffectPass {
                source: PADDED_BACKDROP_SAMPLING_WGSL,
                inputs: &[EffectInput {
                    name: "backdrop",
                    source: EffectInputSource::Backdrop,
                }],
            }],
        )
        .unwrap();
    let group_bounds = [
        (origin_x, origin_y + 4.0),
        (origin_x + 76.0, origin_y + 76.0),
    ];
    scene
        .add_shape(
            Shape::rect(group_bounds),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(255, 0, 0)),
        )
        .unwrap();
    let group = scene
        .add_shape(
            Shape::rect(group_bounds),
            None,
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            group,
            SUBTREE_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect([
                (origin_x + 44.0, origin_y + 4.0),
                (origin_x + 60.0, origin_y + 76.0),
            ]),
            Some(group),
            None,
            ShapeDrawOptions::new().color(Color::rgba(0, 255, 0, 128)),
        )
        .unwrap();

    let gradient = Gradient::linear(LinearGradientDesc {
        common: GradientCommonDesc::new([
            GradientStop::at_position(
                GradientStopOffset::linear_radial_normalized(0.0),
                Color::rgba(0, 0, 0, 128),
            ),
            GradientStop::at_position(
                GradientStopOffset::linear_radial_normalized(1.0),
                Color::rgba(0, 0, 0, 128),
            ),
        ]),
        line: LinearGradientLine {
            start: [origin_x + 4.0, origin_y + 50.0],
            end: [origin_x + 44.0, origin_y + 50.0],
        },
    })
    .unwrap();
    for (top, options) in [
        (10.0, ShapeDrawOptions::new()),
        (50.0, ShapeDrawOptions::new().fill(Fill::Gradient(gradient))),
    ] {
        let panel = scene
            .add_shape(
                Shape::rect([
                    (origin_x + 4.0, origin_y + top),
                    (origin_x + 44.0, origin_y + top + 20.0),
                ]),
                Some(group),
                None,
                options,
            )
            .unwrap();
        scene
            .set_backdrop_effect(
                panel,
                effect_id,
                &[],
                &[],
                BackdropEffectConfig::new().padding(8.0).downsample(0.5),
            )
            .unwrap();
    }

    [
        (6, 20, [0, 0, 0], "t73_solid_offscreen_padding_is_clear"),
        (12, 20, [255, 0, 0], "t73_solid_captures_base_scene"),
        (36, 20, [187, 188, 0], "t73_solid_captures_layer_in_padding"),
        (6, 60, [0, 0, 0], "t73_gradient_offscreen_padding_is_clear"),
        (12, 60, [187, 0, 0], "t73_gradient_tints_base_scene"),
        (36, 60, [137, 137, 0], "t73_gradient_tints_layer_in_padding"),
        (50, 40, [187, 188, 0], "t73_foreground_remains_translucent"),
        (70, 40, [255, 0, 0], "t73_outside_panels_keeps_base_scene"),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque_approx(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            2,
            label,
        )
    })
    .collect()
}

/// Solid and gradient fills combine with both user textures above the filtered layer.
fn tile_75_under_fill_with_user_textures(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(75);
    scene
        .add_shape(
            Shape::rect([
                (origin_x + 4.0, origin_y + 4.0),
                (origin_x + 76.0, origin_y + 76.0),
            ]),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(0, 255, 0)),
        )
        .unwrap();
    let mut expectations = Vec::new();
    for (row, capture_is_rejected) in [(0, false), (1, true)] {
        for (column, uses_gradient) in [(0, false), (1, true)] {
            let left = origin_x + 8.0 + column as f32 * 36.0;
            let top = origin_y + 8.0 + row as f32 * 36.0;
            let fill = if uses_gradient {
                Fill::Gradient(
                    Gradient::linear(LinearGradientDesc {
                        common: GradientCommonDesc::new([
                            GradientStop::at_position(
                                GradientStopOffset::linear_radial_normalized(0.0),
                                Color::rgba(0, 0, 0, 128),
                            ),
                            GradientStop::at_position(
                                GradientStopOffset::linear_radial_normalized(0.5),
                                Color::rgba(0, 0, 0, 128),
                            ),
                            GradientStop::at_position(
                                GradientStopOffset::linear_radial_normalized(0.5),
                                Color::rgba(255, 255, 255, 128),
                            ),
                            GradientStop::at_position(
                                GradientStopOffset::linear_radial_normalized(1.0),
                                Color::rgba(255, 255, 255, 128),
                            ),
                        ]),
                        line: LinearGradientLine {
                            start: [left, top],
                            end: [left + 28.0, top],
                        },
                    })
                    .unwrap(),
                )
            } else {
                Fill::Solid(Color::rgba(255, 255, 255, 128))
            };
            let panel = scene
                .add_shape(
                    Shape::rounded_rect(
                        [(left, top), (left + 28.0, top + 28.0)],
                        BorderRadii::new(4.0),
                    ),
                    None,
                    None,
                    ShapeDrawOptions::new()
                        .fill(fill)
                        .background_texture_id(TRANSLUCENT_RED_TEXTURE_ID)
                        .foreground_texture_id(HALF_GREEN_TEXTURE_ID),
                )
                .unwrap();
            let config = if capture_is_rejected {
                BackdropEffectConfig::new().capture_area(BackdropCaptureArea::ScreenRect([
                    (0.0, 0.0),
                    (20_000.0, 20_000.0),
                ]))
            } else {
                BackdropEffectConfig::new().padding(4.0).downsample(0.5)
            };
            scene
                .set_backdrop_effect(panel, BACKDROP_COLOR_CHANNEL_EFFECT_ID, &[], &[], config)
                .unwrap();
            let left_color = match (capture_is_rejected, uses_gradient) {
                (false, false) => [225, 137, 187],
                (false, true) => [188, 0, 136],
                (true, false) => [225, 187, 137],
                (true, true) => [188, 136, 0],
            };
            let right_color = if capture_is_rejected {
                [165, 225, 99]
            } else {
                [165, 207, 136]
            };
            for (x, [red, green, blue]) in [(7, left_color), (21, right_color)] {
                expectations.push(PixelExpectation::opaque_approx(
                    left as u32 + x,
                    top as u32 + 14,
                    red,
                    green,
                    blue,
                    2,
                    "t75_under_fill_fill_and_user_texture_order",
                ));
            }
        }
    }
    expectations
}

/// The generated layer follows screen coordinates inside a rotated shape and a group.
fn tile_76_rotated_under_fill_sampling(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(76);
    let bounds = [
        (origin_x + 5.0, origin_y + 5.0),
        (origin_x + 75.0, origin_y + 75.0),
    ];
    scene
        .add_shape(
            Shape::rect(bounds),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(255, 0, 0)),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect([(origin_x + 40.0, origin_y + 5.0), bounds[1]]),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(0, 0, 255)),
        )
        .unwrap();
    let group = scene
        .add_shape(Shape::rect(bounds), None, None, ShapeDrawOptions::new())
        .unwrap();
    scene
        .set_subtree_effect(
            group,
            SUBTREE_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    let rotation = TransformInstance::rotation_z_deg(45.0);
    let translation = TransformInstance::translation(origin_x + 40.0, origin_y + 40.0);
    let panel = scene
        .add_shape(
            Shape::rect([(-20.0, -20.0), (20.0, 20.0)]),
            Some(group),
            None,
            ShapeDrawOptions::new().transform(rotation.then(&translation)),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            panel,
            BACKDROP_COLOR_CHANNEL_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::new().padding(6.0).downsample(0.5),
        )
        .unwrap();
    [
        (28, 40, [0, 255, 0], "t76_left_capture"),
        (36, 56, [0, 255, 0], "t76_screen_sampling_below_center"),
        (44, 24, [255, 0, 0], "t76_screen_sampling_above_center"),
        (52, 40, [255, 0, 0], "t76_right_capture"),
        (12, 12, [255, 0, 0], "t76_outside_rotated_shape_left"),
        (68, 12, [0, 0, 255], "t76_outside_rotated_shape_right"),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
    })
    .collect()
}

/// Sharp checks remain visible around the frosted panels.
fn add_backdrop_checkerboard(scene: &mut Scene, origin: (f32, f32)) {
    let (origin_x, origin_y) = origin;
    for row in 0..7 {
        for column in 0..7 {
            let left = origin_x + 5.0 + column as f32 * 10.0;
            let top = origin_y + 5.0 + row as f32 * 10.0;
            let color = if (row + column) % 2 == 0 {
                Color::rgb(40, 90, 170)
            } else {
                Color::rgb(245, 190, 70)
            };
            scene
                .add_shape(
                    Shape::rect([(left, top), (left + 10.0, top + 10.0)]),
                    None,
                    None,
                    ShapeDrawOptions::new().color(color),
                )
                .unwrap();
        }
    }
}

/// The red foreground panel blurs the pale panel's sharp distortion in their overlap.
fn tile_consecutive_captures_under_inherited_clips(
    scene: &mut Scene,
    tile_number: u32,
    has_subtree_effect: bool,
) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(tile_number);
    add_backdrop_checkerboard(scene, (origin_x, origin_y));
    let container = scene
        .add_shape(
            Shape::rect([(origin_x, origin_y), (origin_x + 80.0, origin_y + 80.0)]),
            None,
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    if has_subtree_effect {
        scene
            .set_subtree_effect(
                container,
                SUBTREE_PASSTHROUGH_EFFECT_ID,
                &[],
                &[],
                SubtreeEffectConfig::default(),
            )
            .unwrap();
    }
    let stencil_parent = scene
        .add_shape(
            Shape::rounded_rect(
                [
                    (origin_x + 5.0, origin_y + 5.0),
                    (origin_x + 75.0, origin_y + 75.0),
                ],
                BorderRadii::new(35.0),
            ),
            Some(container),
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    let outer_scissor = scene
        .add_clipping_rect(
            [
                (origin_x + 10.0, origin_y + 10.0),
                (origin_x + 70.0, origin_y + 70.0),
            ],
            Some(stencil_parent),
            None::<TransformInstance>,
            true,
        )
        .unwrap();
    let inner_scissor = scene
        .add_clipping_rect(
            [
                (origin_x + 16.0, origin_y + 10.0),
                (origin_x + 64.0, origin_y + 60.0),
            ],
            Some(outer_scissor),
            None::<TransformInstance>,
            true,
        )
        .unwrap();

    // Shared geometry and consecutive instances leave a batch pending before capture.
    for left in [20.0, 52.0] {
        scene
            .add_shape(
                Shape::rect([(0.0, 0.0), (8.0, 8.0)]),
                Some(inner_scissor),
                Some(GeometryId(7_701)),
                ShapeDrawOptions::new()
                    .color(Color::rgb(20, 35, 55))
                    .transform(TransformInstance::translation(
                        origin_x + left,
                        origin_y + 32.0,
                    )),
            )
            .unwrap();
    }
    let blur_parameters = BlurParams::new(6.0);
    for (left, top, bottom, tint, effect_id) in [
        (
            10.0,
            8.0,
            42.0,
            Color::rgba(255, 255, 255, 40),
            BACKDROP_WAVE_DISTORTION_EFFECT_ID,
        ),
        (
            32.0,
            24.0,
            52.0,
            Color::rgba(255, 80, 90, 85),
            BACKDROP_BLUR_EFFECT_ID,
        ),
    ] {
        let panel = scene
            .add_shape(
                Shape::rounded_rect(
                    [
                        (origin_x + left, origin_y + top),
                        (origin_x + left + 38.0, origin_y + bottom),
                    ],
                    BorderRadii::new(5.0),
                ),
                Some(inner_scissor),
                None,
                ShapeDrawOptions::new().color(tint),
            )
            .unwrap();
        let parameters = if effect_id == BACKDROP_BLUR_EFFECT_ID {
            bytemuck::bytes_of(&blur_parameters)
        } else {
            &[]
        };
        scene
            .set_backdrop_effect(
                panel,
                effect_id,
                parameters,
                &[],
                BackdropEffectConfig::new().padding(6.0),
            )
            .unwrap();
    }

    for (parent, top, color) in [
        (inner_scissor, 52.0, Color::rgb(30, 45, 65)),
        (outer_scissor, 56.0, Color::rgb(210, 220, 235)),
        (container, 72.0, Color::rgb(30, 45, 65)),
    ] {
        scene
            .add_shape(
                Shape::rect([
                    (origin_x, origin_y + top),
                    (origin_x + 80.0, origin_y + top + 4.0),
                ]),
                Some(parent),
                None,
                ShapeDrawOptions::new().color(color),
            )
            .unwrap();
    }

    [
        (
            24,
            20,
            [247, 202, 126],
            "consecutive_captures_back_panel_distorts_checks",
        ),
        (
            34,
            20,
            [116, 135, 187],
            "consecutive_captures_back_panel_keeps_warped_edges_sharp",
        ),
        (
            37,
            35,
            [232, 160, 131],
            "consecutive_captures_foreground_blurs_previous_distortion",
        ),
        (
            56,
            44,
            [205, 128, 123],
            "consecutive_captures_second_panel_blurs_checks",
        ),
        (
            24,
            36,
            [112, 115, 120],
            "consecutive_captures_distort_first_batched_square",
        ),
        (
            56,
            36,
            [162, 65, 78],
            "consecutive_captures_blur_second_batched_square",
        ),
        (
            12,
            32,
            [40, 90, 170],
            "consecutive_captures_inherit_left_scissor",
        ),
        (
            68,
            32,
            [40, 90, 170],
            "consecutive_captures_inherit_right_scissor",
        ),
        (
            16,
            10,
            [245, 190, 70],
            "consecutive_captures_inherit_stencil",
        ),
        (
            40,
            12,
            [247, 202, 126],
            "consecutive_captures_distort_inside_stencil",
        ),
        (
            62,
            20,
            [40, 90, 170],
            "consecutive_captures_keep_blue_check_sharp",
        ),
        (
            62,
            10,
            [245, 190, 70],
            "consecutive_captures_keep_gold_check_sharp",
        ),
        (
            20,
            54,
            [30, 45, 65],
            "consecutive_captures_resume_ordinary_draws",
        ),
        (
            12,
            53,
            [40, 90, 170],
            "consecutive_captures_restore_inner_scissor",
        ),
        (
            12,
            58,
            [210, 220, 235],
            "consecutive_captures_pop_inner_scissor",
        ),
        (
            68,
            58,
            [210, 220, 235],
            "consecutive_captures_restore_outer_scissor",
        ),
        (2, 74, [30, 45, 65], "consecutive_captures_pop_all_clips"),
        (
            40,
            74,
            [30, 45, 65],
            "consecutive_captures_decrement_stencil",
        ),
        (
            2,
            40,
            [255, 255, 255],
            "consecutive_captures_preserve_outside",
        ),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
    })
    .collect()
}

/// A backdrop on the group root captures before any ordinary segment initializes its target.
fn tile_79_capture_before_first_group_draw(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(79);
    add_backdrop_checkerboard(scene, (origin_x, origin_y));
    let group = scene
        .add_shape(
            Shape::rect([
                (origin_x + 10.0, origin_y + 10.0),
                (origin_x + 70.0, origin_y + 70.0),
            ]),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgba(255, 255, 255, 40)),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            group,
            SUBTREE_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            group,
            BACKDROP_WAVE_DISTORTION_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::new().padding(6.0),
        )
        .unwrap();
    let child = scene
        .add_shape(
            Shape::rect([
                (origin_x + 40.0, origin_y),
                (origin_x + 80.0, origin_y + 60.0),
            ]),
            Some(group),
            None,
            ShapeDrawOptions::new().color(Color::rgba(255, 80, 90, 85)),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            child,
            BACKDROP_BLUR_EFFECT_ID,
            bytemuck::bytes_of(&BlurParams::new(6.0)),
            &[],
            BackdropEffectConfig::new().padding(6.0),
        )
        .unwrap();

    [
        (
            24,
            32,
            [120, 137, 186],
            "t79_first_capture_distorts_checks_on_cleared_target",
        ),
        (
            57,
            42,
            [229, 158, 134],
            "t79_child_blurs_previously_distorted_checks",
        ),
        (
            72,
            32,
            [40, 90, 170],
            "t79_child_preserves_sharp_checks_outside_parent",
        ),
        (
            56,
            62,
            [116, 135, 187],
            "t79_target_load_preserves_parent_distortion",
        ),
        (
            8,
            32,
            [40, 90, 170],
            "t79_preserve_sharp_blue_check_behind_group",
        ),
        (
            8,
            22,
            [245, 190, 70],
            "t79_preserve_sharp_gold_check_behind_group",
        ),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
    })
    .collect()
}

/// Group composites and following draws share the resolved scissor and stencil clips.
fn tile_80_group_composite_under_mixed_clips(scene: &mut Scene) -> Vec<PixelExpectation> {
    // The canvas-edge test occupies the last slot, leaving slot 33 available.
    let (origin_x, origin_y) = tile_origin(33);
    let bounds = |left, top, right, bottom| {
        [
            (origin_x + left, origin_y + top),
            (origin_x + right, origin_y + bottom),
        ]
    };
    let outer = scene
        .add_shape(
            Shape::rounded_rect(bounds(4.0, 4.0, 76.0, 70.0), BorderRadii::new(8.0)),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(180, 180, 220)),
        )
        .unwrap();
    let scissor = scene
        .add_clipping_rect(
            bounds(12.0, 8.0, 65.0, 64.0),
            Some(outer),
            None::<TransformInstance>,
            true,
        )
        .unwrap();
    let group = scene
        .add_shape(
            Shape::rect(bounds(6.0, 8.0, 72.0, 64.0)),
            Some(scissor),
            None,
            ShapeDrawOptions::new().clips_children(false),
        )
        .unwrap();
    let overflow = scene
        .add_shape(
            Shape::rect(bounds(20.0, 15.0, 38.0, 35.0)),
            Some(group),
            Some(GeometryId(80_001)),
            ShapeDrawOptions::new()
                .color(Color::rgb(0, 200, 0))
                .clips_children(false),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            overflow,
            SHAPE_DROP_EFFECT_ID,
            &[],
            &[],
            ShapeMaskEffectConfig::new().outset(12.0),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect(bounds(6.0, 20.0, 72.0, 42.0)),
            Some(overflow),
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 0, 0)),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            group,
            SUBTREE_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    let empty_backdrop = scene
        .add_shape(
            Shape::builder().build(),
            Some(scissor),
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            empty_backdrop,
            BACKDROP_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::default(),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect(bounds(55.0, 44.0, 74.0, 58.0)),
            Some(empty_backdrop),
            None,
            ShapeDrawOptions::new().background_texture_id(SOLID_GREEN_TEXTURE_ID),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect(bounds(8.0, 58.0, 72.0, 68.0)),
            Some(outer),
            None,
            ShapeDrawOptions::new().color(Color::rgb(230, 200, 50)),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect(bounds(5.0, 70.0, 75.0, 78.0)),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(70, 70, 70)),
        )
        .unwrap();

    [
        (10, 30, [180, 180, 220], "t80_scissor_clips_composite_left"),
        (14, 30, [220, 0, 0], "t80_group_overflows_empty_parent"),
        (62, 30, [220, 0, 0], "t80_group_overflows_visible_parent"),
        (68, 30, [180, 180, 220], "t80_scissor_clips_composite_right"),
        (28, 17, [0, 200, 0], "t80_visible_parent_in_composite"),
        (42, 17, [180, 180, 220], "t80_transparent_composite_area"),
        (60, 50, [0, 255, 0], "t80_texture_under_empty_backdrop"),
        (68, 50, [180, 180, 220], "t80_sibling_keeps_scissor"),
        (10, 62, [230, 200, 50], "t80_scissor_restored_left"),
        (68, 62, [230, 200, 50], "t80_scissor_restored_right"),
        (10, 74, [70, 70, 70], "t80_stencil_restored_after_composite"),
        (
            2,
            30,
            [255, 255, 255],
            "t80_ancestor_stencil_clips_composite",
        ),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
    })
    .collect()
}

/// Warped and frosted panels capture shared shadows at distinct local placements.
fn tile_81_shared_shape_mask_effect_composites(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(81);
    add_backdrop_checkerboard(scene, (origin_x, origin_y));
    scene
        .load_shape(
            Shape::rounded_rect([(0.0, 0.0), (42.0, 36.0)], BorderRadii::new(4.0)),
            ShapeKey(81_001),
            Some(GeometryId(81_002)),
        )
        .unwrap();
    let outer = scene
        .add_shape(
            Shape::rounded_rect(
                [
                    (origin_x + 4.0, origin_y + 4.0),
                    (origin_x + 76.0, origin_y + 76.0),
                ],
                BorderRadii::new(6.0),
            ),
            None,
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    let clip = scene
        .add_clipping_rect(
            [
                (origin_x + 8.0, origin_y + 8.0),
                (origin_x + 68.0, origin_y + 68.0),
            ],
            Some(outer),
            None::<TransformInstance>,
            true,
        )
        .unwrap();
    let group = scene
        .add_shape(
            Shape::rect([
                (origin_x + 8.0, origin_y + 8.0),
                (origin_x + 68.0, origin_y + 68.0),
            ]),
            Some(clip),
            None,
            ShapeDrawOptions::new().clips_children(false),
        )
        .unwrap();
    let shadow_parameters = DropShadowParams {
        radius: 3.0,
        sigma: 1.0,
        offset: [6.0, 6.0],
        color: [0.02, 0.005, 0.30, 0.35],
    };
    let blur_parameters = BlurParams::new(4.0);
    // Both panels reuse one mask and shadow result despite different fills and backdrops.
    for (x, y, tint, backdrop_effect_id) in [
        (
            10.0,
            10.0,
            Color::rgba(210, 255, 255, 45),
            BACKDROP_WAVE_DISTORTION_EFFECT_ID,
        ),
        (
            26.0,
            26.0,
            Color::rgba(255, 80, 90, 64),
            BACKDROP_BLUR_EFFECT_ID,
        ),
    ] {
        let card = scene
            .add_cached_shape(
                ShapeKey(81_001),
                Some(group),
                ShapeDrawOptions::new()
                    .color(tint)
                    .transform(TransformInstance::translation(origin_x + x, origin_y + y))
                    .clips_children(false),
            )
            .unwrap();
        scene
            .set_shape_mask_effect(
                card,
                DROP_SHADOW_EFFECT_ID,
                bytemuck::bytes_of(&shadow_parameters),
                &[],
                ShapeMaskEffectConfig::new().outset(12.0),
            )
            .unwrap();
        let backdrop_parameters = if backdrop_effect_id == BACKDROP_BLUR_EFFECT_ID {
            bytemuck::bytes_of(&blur_parameters)
        } else {
            &[]
        };
        scene
            .set_backdrop_effect(
                card,
                backdrop_effect_id,
                backdrop_parameters,
                &[],
                BackdropEffectConfig::new().padding(6.0),
            )
            .unwrap();
    }
    scene
        .set_subtree_effect(
            group,
            SUBTREE_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect([
                (origin_x, origin_y + 70.0),
                (origin_x + 80.0, origin_y + 74.0),
            ]),
            Some(outer),
            None,
            ShapeDrawOptions::new().background_texture_id(SOLID_GREEN_TEXTURE_ID),
        )
        .unwrap();
    [
        (16, 14, [101, 140, 189], "t81_wave_panel_tints_blue_checks"),
        (20, 14, [239, 203, 131], "t81_wave_panel_tints_gold_checks"),
        (34, 20, [105, 133, 209], "t81_wave_captures_own_shadow"),
        (24, 20, [206, 180, 180], "t81_wave_warps_shadowed_checks"),
        (54, 22, [205, 157, 158], "t81_first_shadow_local_placement"),
        (20, 49, [205, 157, 158], "t81_first_shadow_below_panel"),
        (
            36,
            41,
            [191, 131, 185],
            "t81_overlap_blurs_warped_gold_into_blue_check",
        ),
        (
            46,
            41,
            [168, 113, 194],
            "t81_overlap_blurs_warped_blue_into_gold_check",
        ),
        (56, 44, [170, 97, 181], "t81_blur_captures_own_shadow"),
        (60, 52, [217, 141, 146], "t81_blur_panel_tints_checks"),
        (
            60,
            65,
            [205, 157, 158],
            "t81_shared_shadow_below_second_panel",
        ),
        (
            20,
            56,
            [40, 90, 170],
            "t81_outside_panels_keeps_checks_sharp",
        ),
        (70, 60, [245, 190, 70], "t81_scissor_clips_second_shadow"),
        (
            18,
            72,
            [0, 255, 0],
            "t81_textured_sibling_restores_geometry",
        ),
        (72, 72, [0, 255, 0], "t81_textured_sibling_pops_scissor"),
        (2, 72, [255, 255, 255], "t81_stencil_clips_textured_sibling"),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
    })
    .collect()
}

/// The frosted panel captures both the earlier wavy card and its own coral stripe.
fn tile_82_group_dependencies_in_layered_backdrops(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(82);
    let bounds = |left, top, right, bottom| {
        [
            (origin_x + left, origin_y + top),
            (origin_x + right, origin_y + bottom),
        ]
    };
    add_backdrop_checkerboard(scene, (origin_x, origin_y));
    let outer_group = scene
        .add_shape(
            Shape::rect(bounds(4.0, 4.0, 76.0, 76.0)),
            None,
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();

    // Warping the group bends its stripes and rounded outline together.
    let wavy_card = scene
        .add_shape(
            Shape::rounded_rect(bounds(10.0, 10.0, 56.0, 58.0), BorderRadii::new(5.0)),
            Some(outer_group),
            None,
            ShapeDrawOptions::new().color(Color::rgb(200, 240, 230)),
        )
        .unwrap();
    for left in [16.0, 28.0, 40.0, 52.0] {
        scene
            .add_shape(
                Shape::rect(bounds(left, 10.0, left + 5.0, 58.0)),
                Some(wavy_card),
                None,
                ShapeDrawOptions::new().color(Color::rgb(25, 65, 100)),
            )
            .unwrap();
    }
    scene
        .set_subtree_effect(
            wavy_card,
            SUBTREE_WAVE_DISTORTION_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::new().outsets(4.0, 2.0, 4.0, 2.0),
        )
        .unwrap();

    let frosted_group = scene
        .add_shape(
            Shape::rect(bounds(24.0, 24.0, 76.0, 76.0)),
            Some(outer_group),
            None,
            ShapeDrawOptions::new().clips_children(false),
        )
        .unwrap();
    // This stripe must enter the layered capture before the panel covers it.
    scene
        .add_shape(
            Shape::rect(bounds(30.0, 48.0, 70.0, 52.0)),
            Some(frosted_group),
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 35, 80)),
        )
        .unwrap();
    let frosted_panel = scene
        .add_shape(
            Shape::rounded_rect(bounds(28.0, 28.0, 72.0, 72.0), BorderRadii::new(6.0)),
            Some(frosted_group),
            None,
            ShapeDrawOptions::new().color(Color::rgba(255, 120, 150, 75)),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            frosted_panel,
            BACKDROP_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::new().padding(4.0).downsample(0.5),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            frosted_group,
            SUBTREE_BLUR_EFFECT_ID,
            bytemuck::bytes_of(&BlurParams::new(4.0)),
            &[],
            SubtreeEffectConfig::new().outset(4.0),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            outer_group,
            SUBTREE_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();

    [
        (
            18,
            18,
            [200, 240, 230],
            "t82_wave_moves_mint_over_original_stripe",
        ),
        (
            22,
            18,
            [25, 65, 100],
            "t82_wave_moves_navy_into_original_gap",
        ),
        (
            36,
            40,
            [191, 173, 177],
            "t82_frost_blurs_completed_wavy_group",
        ),
        (
            42,
            36,
            [182, 157, 165],
            "t82_frost_blends_adjacent_warped_stripes",
        ),
        (
            46,
            50,
            [225, 109, 129],
            "t82_layered_capture_keeps_coral_stripe",
        ),
        (
            64,
            62,
            [199, 138, 142],
            "t82_frost_blurs_checkerboard_outside_card",
        ),
        (
            70,
            20,
            [245, 190, 70],
            "t82_uncovered_gold_check_stays_sharp",
        ),
        (8, 68, [40, 90, 170], "t82_uncovered_blue_check_stays_sharp"),
        (77, 40, [255, 255, 255], "t82_outside_group_keeps_canvas"),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
    })
    .collect()
}

/// Also render tile 83 alone so its groups open during the main tree walk.
pub fn build_nested_targets_scene(scene: &mut Scene) -> Vec<PixelExpectation> {
    scene
        .add_shape(
            Shape::rect([(0.0, 0.0), (CANVAS_WIDTH as f32, CANVAS_HEIGHT as f32)]),
            None,
            None,
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    scene
        .load_effect(
            SUBTREE_PASSTHROUGH_EFFECT_ID,
            &[EffectPass {
                source: PASSTHROUGH_WGSL,
                inputs: &[EffectInput {
                    name: "image",
                    source: EffectInputSource::Content,
                }],
            }],
        )
        .unwrap();
    scene
        .load_effect(
            SUBTREE_WAVE_DISTORTION_EFFECT_ID,
            &[EffectPass {
                source: WAVE_DISTORTION_WGSL,
                inputs: &[EffectInput {
                    name: "backdrop",
                    source: EffectInputSource::Content,
                }],
            }],
        )
        .unwrap();
    scene
        .load_effect(
            SUBTREE_BLUR_EFFECT_ID,
            &[
                EffectPass {
                    source: HORIZONTAL_BLUR_WGSL,
                    inputs: &[EffectInput {
                        name: "image",
                        source: EffectInputSource::Content,
                    }],
                },
                EffectPass {
                    source: VERTICAL_BLUR_WGSL,
                    inputs: &[EffectInput {
                        name: "image",
                        source: EffectInputSource::PassOutput(0),
                    }],
                },
            ],
        )
        .unwrap();
    tile_83_nested_target_restoration(scene)
}

/// Tile 90 can be rendered at different physical scales without the other grid tiles.
pub fn build_bounded_targets_scene(scene: &mut Scene) -> Vec<PixelExpectation> {
    scene
        .add_shape(
            Shape::rect([(0.0, 0.0), (CANVAS_WIDTH as f32, CANVAS_HEIGHT as f32)]),
            None,
            None,
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    load_shared_resources(scene);
    tile_90_bounded_effect_targets(scene)
}

/// A wavy striped panel contains a blurred badge; sharp stripes resume after its targets close.
fn tile_83_nested_target_restoration(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(83);
    let bounds = |left, top, right, bottom| {
        [
            (origin_x + left, origin_y + top),
            (origin_x + right, origin_y + bottom),
        ]
    };
    add_backdrop_checkerboard(scene, (origin_x, origin_y));
    let parent = scene
        .add_shape(
            Shape::rounded_rect(bounds(5.0, 5.0, 75.0, 63.0), BorderRadii::new(10.0)),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(25, 65, 100)),
        )
        .unwrap();
    let scissor = scene
        .add_clipping_rect(
            bounds(8.0, 8.0, 72.0, 61.0),
            Some(parent),
            None::<TransformInstance>,
            true,
        )
        .unwrap();
    let outer = scene
        .add_shape(
            Shape::rounded_rect(bounds(0.0, 0.0, 80.0, 63.0), BorderRadii::new(8.0)),
            Some(scissor),
            None,
            ShapeDrawOptions::new().color(Color::rgb(200, 240, 230)),
        )
        .unwrap();
    for left in [12.0, 24.0, 36.0, 48.0, 60.0] {
        scene
            .add_shape(
                Shape::rect(bounds(left, 0.0, left + 4.0, 63.0)),
                Some(outer),
                None,
                ShapeDrawOptions::new().color(Color::rgb(100, 175, 165)),
            )
            .unwrap();
    }
    let middle = scene
        .add_shape(
            Shape::rounded_rect(bounds(18.0, 12.0, 64.0, 48.0), BorderRadii::new(6.0)),
            Some(outer),
            None,
            ShapeDrawOptions::new().color(Color::rgb(240, 135, 95)),
        )
        .unwrap();
    for left in [22.0, 32.0, 42.0, 52.0, 62.0] {
        scene
            .add_shape(
                Shape::rect(bounds(left, 12.0, left + 4.0, 48.0)),
                Some(middle),
                None,
                ShapeDrawOptions::new().color(Color::rgb(90, 40, 80)),
            )
            .unwrap();
    }
    let inner = scene
        .add_shape(
            Shape::rounded_rect(bounds(28.0, 18.0, 54.0, 34.0), BorderRadii::new(5.0)),
            Some(middle),
            None,
            ShapeDrawOptions::new().color(Color::rgb(250, 220, 150)),
        )
        .unwrap();
    for left in [32.0, 40.0, 48.0] {
        scene
            .add_shape(
                Shape::rect(bounds(left, 18.0, left + 4.0, 34.0)),
                Some(inner),
                None,
                ShapeDrawOptions::new().color(Color::rgb(35, 95, 150)),
            )
            .unwrap();
    }
    scene
        .add_shape(
            Shape::rect(bounds(0.0, 39.0, 80.0, 43.0)),
            Some(middle),
            None,
            ShapeDrawOptions::new().color(Color::rgb(200, 240, 230)),
        )
        .unwrap();
    let empty = scene
        .add_shape(
            Shape::rect(bounds(0.0, 0.0, 1.0, 1.0)),
            Some(outer),
            None,
            ShapeDrawOptions::new(),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect(bounds(0.0, 52.0, 80.0, 58.0)),
            Some(outer),
            None,
            ShapeDrawOptions::new().color(Color::rgb(220, 190, 30)),
        )
        .unwrap();
    for left in [8.0, 20.0, 32.0, 44.0, 56.0, 68.0] {
        scene
            .add_shape(
                Shape::rect(bounds(left, 52.0, left + 6.0, 58.0)),
                Some(outer),
                None,
                ShapeDrawOptions::new().color(Color::rgb(240, 135, 95)),
            )
            .unwrap();
    }
    scene
        .set_subtree_effect(
            middle,
            SUBTREE_WAVE_DISTORTION_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::new().outsets(4.0, 2.0, 4.0, 2.0),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            inner,
            SUBTREE_BLUR_EFFECT_ID,
            bytemuck::bytes_of(&BlurParams::new(4.0)),
            &[],
            SubtreeEffectConfig::new().outset(4.0),
        )
        .unwrap();
    for group in [outer, empty] {
        scene
            .set_subtree_effect(
                group,
                SUBTREE_PASSTHROUGH_EFFECT_ID,
                &[],
                &[],
                SubtreeEffectConfig::default(),
            )
            .unwrap();
    }
    // This sibling still uses the parent's stencil after the outer group closes.
    scene
        .add_shape(
            Shape::rect(bounds(0.0, 59.0, 80.0, 61.0)),
            Some(parent),
            None,
            ShapeDrawOptions::new().color(Color::rgb(25, 65, 100)),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect(bounds(2.0, 69.0, 78.0, 75.0)),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(40, 90, 170)),
        )
        .unwrap();
    for left in [8.0, 24.0, 40.0, 56.0, 72.0] {
        scene
            .add_shape(
                Shape::rect(bounds(left, 69.0, left + 4.0, 75.0)),
                None,
                None,
                ShapeDrawOptions::new().color(Color::rgb(245, 190, 70)),
            )
            .unwrap();
    }
    [
        (
            14,
            25,
            [100, 175, 165],
            "t83_sharp_parent_stripe_survives_nested_targets",
        ),
        (
            10,
            25,
            [200, 240, 230],
            "t83_sharp_parent_gap_survives_nested_targets",
        ),
        (
            24,
            14,
            [240, 135, 95],
            "t83_wave_moves_coral_into_plum_stripe",
        ),
        (
            40,
            25,
            [139, 142, 150],
            "t83_wave_samples_blurred_inner_stripes",
        ),
        (
            40,
            40,
            [200, 240, 230],
            "t83_middle_draw_after_inner_target",
        ),
        (16, 40, [200, 240, 230], "t83_middle_stencil_is_restored"),
        (40, 55, [220, 190, 30], "t83_gold_stripe_after_empty_target"),
        (
            22,
            55,
            [240, 135, 95],
            "t83_coral_stripe_after_empty_target",
        ),
        (40, 60, [25, 65, 100], "t83_parent_draw_after_outer_target"),
        (
            6,
            40,
            [25, 65, 100],
            "t83_inherited_scissor_clips_composite",
        ),
        (
            3,
            60,
            [255, 255, 255],
            "t83_inherited_stencil_clips_following_draw",
        ),
        (
            3,
            70,
            [40, 90, 170],
            "t83_surface_clip_restored_after_parent",
        ),
        (10, 70, [245, 190, 70], "t83_surface_pattern_after_parent"),
        (
            18,
            66,
            [245, 190, 70],
            "t83_uncovered_gold_check_stays_sharp",
        ),
        (8, 66, [40, 90, 170], "t83_uncovered_blue_check_stays_sharp"),
        (
            78,
            40,
            [255, 255, 255],
            "t83_surface_color_survives_targets",
        ),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
    })
    .collect()
}

fn add_tile_caption(scene: &mut Scene, caption: &str, position: (f32, f32)) {
    let left = (position.0 - caption_font::width(caption) * 0.5).floor();
    scene
        .add_shape(
            caption_font::shape(caption),
            None,
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(40, 50, 65))
                .transform(TransformInstance::translation(left, position.1)),
        )
        .unwrap();
}

fn tile_92_stroke_fill_and_outline(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(92);
    add_tile_caption(scene, "FILL+STROKE", (origin_x + 40.0, origin_y + 4.0));
    let heart = Shape::builder()
        .begin((40.0, 32.0))
        .cubic_bezier_to((52.0, 10.0), (79.0, 27.0), (64.0, 44.0))
        .line_to((40.0, 68.0))
        .line_to((16.0, 44.0))
        .cubic_bezier_to((1.0, 27.0), (28.0, 10.0), (40.0, 32.0))
        .close()
        .build()
        .with_stroke(StrokeGeometryOptions::new(4.0));
    scene
        .load_shape(heart, ShapeKey(92_000), Some(GeometryId(92_000)))
        .unwrap();
    let options =
        ShapeDrawOptions::new().transform(TransformInstance::translation(origin_x, origin_y));
    scene
        .add_cached_shape(
            ShapeKey(92_000),
            None,
            options.clone().color(Color::rgb(240, 105, 120)),
        )
        .unwrap();
    scene
        .add_cached_shape(
            ShapeKey(92_000),
            None,
            options
                .draw_mode(DrawMode::Stroke)
                .color(Color::rgb(40, 50, 65)),
        )
        .unwrap();
    [
        (40, 45, (240, 105, 120), "t92_heart_fill"),
        (40, 66, (40, 50, 65), "t92_heart_outline"),
        (6, 50, (255, 255, 255), "t92_outside_heart"),
    ]
    .into_iter()
    .map(|(x, y, (r, g, b), label)| {
        PixelExpectation::opaque(origin_x as u32 + x, origin_y as u32 + y, r, g, b, label)
    })
    .collect()
}

fn tile_93_stroke_paints(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(93);
    add_tile_caption(scene, "GRADIENT", (origin_x + 40.0, origin_y + 4.0));
    add_tile_caption(scene, "TEXTURE", (origin_x + 40.0, origin_y + 43.0));
    let wave = Shape::builder()
        .begin((10.0, 27.0))
        .cubic_bezier_to((22.0, 10.0), (25.0, 44.0), (40.0, 27.0))
        .cubic_bezier_to((53.0, 10.0), (57.0, 44.0), (70.0, 27.0))
        .end()
        .build()
        .with_stroke(StrokeGeometryOptions::new(8.0).line_cap(LineCap::Round));
    scene
        .load_shape(wave, ShapeKey(93_000), Some(GeometryId(93_000)))
        .unwrap();
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common((240, 80, 70), (40, 100, 230), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [10.0, 0.0],
            end: [70.0, 0.0],
        },
    })
    .unwrap();
    let options = ShapeDrawOptions::new()
        .draw_mode(DrawMode::Stroke)
        .transform(TransformInstance::translation(origin_x, origin_y));
    let mut stripes = [0u8; 64 * 16 * 4];
    for row in 0..16 {
        for column in 0..64 {
            let value = if ((column + row) / 8) % 2 == 0 {
                255
            } else {
                0
            };
            let offset = (row * 64 + column) * 4;
            stripes[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    scene
        .texture_manager()
        .allocate_texture_with_pixels(
            TextureId(93_000),
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::None,
            TexturePixels::rgba8_srgb(&stripes, (64, 16), AlphaMode::PremultipliedInLinearSpace),
        )
        .unwrap();
    scene
        .add_cached_shape(
            ShapeKey(93_000),
            None,
            options.clone().fill(Fill::Gradient(gradient)),
        )
        .unwrap();
    scene
        .add_cached_shape(
            ShapeKey(93_000),
            None,
            options
                .transform(TransformInstance::translation(origin_x, origin_y + 36.0))
                .background_texture_id(TextureId(93_000))
                .foreground_texture_id(TRANSLUCENT_RED_TEXTURE_ID),
        )
        .unwrap();
    [
        (10, 27, (238, 80, 71), 6, "t93_gradient_warm_end"),
        (70, 27, (40, 100, 230), 6, "t93_gradient_cool_end"),
        (10, 65, (188, 0, 0), 5, "t93_dark_texture_stripe"),
        (70, 65, (255, 187, 187), 5, "t93_light_texture_stripe"),
        (40, 50, (255, 255, 255), 5, "t93_gap_between_paints"),
    ]
    .into_iter()
    .map(|(x, y, (r, g, b), tolerance, label)| {
        PixelExpectation::opaque_approx(
            origin_x as u32 + x,
            origin_y as u32 + y,
            r,
            g,
            b,
            tolerance,
            label,
        )
    })
    .collect()
}

fn tile_94_stroke_caps(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(94);
    add_tile_caption(scene, "CAPS", (origin_x + 40.0, origin_y + 4.0));
    let options =
        ShapeDrawOptions::new().transform(TransformInstance::translation(origin_x, origin_y));
    for x in [43.0, 65.0] {
        for y in (17..74).step_by(6) {
            scene
                .add_shape(
                    Shape::rect([(x, y as f32), (x + 1.0, y as f32 + 3.0)]),
                    None,
                    None,
                    options.clone().color(Color::rgb(185, 195, 205)),
                )
                .unwrap();
        }
    }
    for (y, label, cap) in [
        (25.0, "BUTT", LineCap::Butt),
        (45.0, "ROUND", LineCap::Round),
        (65.0, "SQUARE", LineCap::Square),
    ] {
        add_tile_caption(scene, label, (origin_x + 19.0, origin_y + y - 3.0));
        scene
            .add_shape(
                Shape::builder()
                    .begin((43.0, y))
                    .line_to((65.0, y))
                    .end()
                    .build()
                    .with_stroke(StrokeGeometryOptions::new(8.0).line_cap(cap)),
                None,
                None,
                options
                    .clone()
                    .draw_mode(DrawMode::Stroke)
                    .color(Color::rgb(45, 110, 210)),
            )
            .unwrap();
    }
    [
        (40, 25, (255, 255, 255), "t94_butt_stops_at_guide"),
        (45, 25, (45, 110, 210), "t94_butt_body"),
        (40, 45, (45, 110, 210), "t94_round_extends_past_guide"),
        (39, 41, (255, 255, 255), "t94_round_cap_outer_corner"),
        (39, 61, (45, 110, 210), "t94_square_corner"),
    ]
    .into_iter()
    .map(|(x, y, (r, g, b), label)| {
        PixelExpectation::opaque(origin_x as u32 + x, origin_y as u32 + y, r, g, b, label)
    })
    .collect()
}

fn tile_95_stroke_shadow_and_blur(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(95);
    add_tile_caption(scene, "EFFECTS", (origin_x + 40.0, origin_y + 4.0));
    add_tile_caption(scene, "SHADOW", (origin_x + 20.0, origin_y + 64.0));
    add_tile_caption(scene, "BLUR", (origin_x + 60.0, origin_y + 64.0));
    let ring = Shape::rounded_rect([(8.0, 25.0), (32.0, 49.0)], BorderRadii::new(12.0))
        .with_stroke(StrokeGeometryOptions::new(4.0));
    let options = ShapeDrawOptions::new()
        .draw_mode(DrawMode::Stroke)
        .color(Color::rgb(45, 110, 210))
        .transform(TransformInstance::translation(origin_x, origin_y));
    let shadow = scene.add_shape(&ring, None, None, options.clone()).unwrap();
    scene
        .set_shape_mask_effect(
            shadow,
            DROP_SHADOW_EFFECT_ID,
            bytemuck::bytes_of(&DropShadowParams {
                radius: 2.0,
                sigma: 1.0,
                offset: [3.0, 4.0],
                color: [0.0, 0.0, 0.0, 0.75],
            }),
            &[],
            ShapeMaskEffectConfig::new().outset(8.0),
        )
        .unwrap();
    let blur = scene
        .add_shape(
            &ring,
            None,
            None,
            options.transform(TransformInstance::translation(origin_x + 40.0, origin_y)),
        )
        .unwrap();
    let blur_params = BlurParams::new(2.0);
    scene
        .set_subtree_effect(
            blur,
            SUBTREE_BLUR_EFFECT_ID,
            bytemuck::bytes_of(&blur_params),
            &[],
            SubtreeEffectConfig::new().outset(blur_params.radius),
        )
        .unwrap();
    [
        (8, 37, (45, 110, 210), 5, "t95_crisp_shadow_source"),
        (20, 37, (255, 255, 255), 5, "t95_shadow_ring_hole"),
        (32, 51, (217, 217, 217), 10, "t95_offset_shadow"),
        (46, 37, (140, 162, 223), 10, "t95_blurred_outer_edge"),
        (60, 37, (255, 255, 255), 5, "t95_blurred_ring_hole"),
    ]
    .into_iter()
    .map(|(x, y, (r, g, b), tolerance, label)| {
        PixelExpectation::opaque_approx(
            origin_x as u32 + x,
            origin_y as u32 + y,
            r,
            g,
            b,
            tolerance,
            label,
        )
    })
    .collect()
}

fn tile_96_stroke_backdrop(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(96);
    add_tile_caption(scene, "BACKDROP", (origin_x + 40.0, origin_y + 4.0));
    let mut checkerboard = [0u8; 16 * 16 * 4];
    for row in 0..16 {
        for column in 0..16 {
            let color = if (row + column) % 2 == 0 {
                [255, 255, 255, 255]
            } else {
                [30, 50, 80, 255]
            };
            let offset = (row * 16 + column) * 4;
            checkerboard[offset..offset + 4].copy_from_slice(&color);
        }
    }
    scene
        .texture_manager()
        .allocate_texture_with_pixels(
            TextureId(96_000),
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::None,
            TexturePixels::rgba8_srgb(&checkerboard, (16, 16), AlphaMode::Opaque),
        )
        .unwrap();
    let options =
        ShapeDrawOptions::new().transform(TransformInstance::translation(origin_x, origin_y));
    scene
        .add_shape(
            Shape::rect([(8.0, 20.0), (72.0, 76.0)]),
            None,
            None,
            options.clone().background_texture_id(TextureId(96_000)),
        )
        .unwrap();
    let ring = scene
        .add_shape(
            Shape::rounded_rect([(18.0, 26.0), (62.0, 70.0)], BorderRadii::new(22.0))
                .with_stroke(StrokeGeometryOptions::new(12.0)),
            None,
            None,
            options.clone().draw_mode(DrawMode::Stroke),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            ring,
            BACKDROP_BLUR_EFFECT_ID,
            bytemuck::bytes_of(&BlurParams::new(4.0)),
            &[],
            BackdropEffectConfig::new().padding(4.0),
        )
        .unwrap();
    for (bounds, radius) in [
        ([(12.0, 20.0), (68.0, 76.0)], 28.0),
        ([(24.0, 32.0), (56.0, 64.0)], 16.0),
    ] {
        scene
            .add_shape(
                Shape::rounded_rect(bounds, BorderRadii::new(radius))
                    .with_stroke(StrokeGeometryOptions::new(1.0)),
                None,
                None,
                options
                    .clone()
                    .draw_mode(DrawMode::Stroke)
                    .color(Color::rgb(40, 50, 65)),
            )
            .unwrap();
    }
    [
        (42, 49, (235, 236, 240), 20, "t96_sharp_checker_inside_ring"),
        (18, 46, (185, 188, 193), 15, "t96_blurred_checker_in_stroke"),
        (4, 48, (255, 255, 255), 5, "t96_outside_checker"),
    ]
    .into_iter()
    .map(|(x, y, (r, g, b), tolerance, label)| {
        PixelExpectation::opaque_approx(
            origin_x as u32 + x,
            origin_y as u32 + y,
            r,
            g,
            b,
            tolerance,
            label,
        )
    })
    .collect()
}

fn tile_97_stroke_clipping(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(97);
    add_tile_caption(scene, "CLIP", (origin_x + 40.0, origin_y + 4.0));
    let wave = Shape::builder()
        .begin((2.0, 26.0))
        .cubic_bezier_to((7.0, 3.0), (15.0, 36.0), (20.0, 24.0))
        .cubic_bezier_to((25.0, 12.0), (31.0, 38.0), (38.0, 20.0))
        .end()
        .build()
        .with_stroke(StrokeGeometryOptions::new(3.0).line_cap(LineCap::Round));
    scene
        .load_shape(wave, ShapeKey(97_000), Some(GeometryId(97_000)))
        .unwrap();
    let transform = TransformInstance::translation(origin_x, origin_y);
    let stroke_options = ShapeDrawOptions::new()
        .draw_mode(DrawMode::Stroke)
        .transform(TransformInstance::scale(2.0, 2.0).then(&transform));
    scene
        .add_cached_shape(
            ShapeKey(97_000),
            None,
            stroke_options.clone().color(Color::rgb(195, 205, 215)),
        )
        .unwrap();
    let circle = Shape::rounded_rect([(16.0, 24.0), (64.0, 72.0)], BorderRadii::new(24.0))
        .with_stroke(StrokeGeometryOptions::new(1.0));
    let clip = scene
        .add_shape(
            &circle,
            None,
            None,
            ShapeDrawOptions::new()
                .transform(transform)
                .color(Color::rgb(235, 243, 252)),
        )
        .unwrap();
    scene
        .add_cached_shape(
            ShapeKey(97_000),
            Some(clip),
            stroke_options.color(Color::rgb(245, 140, 40)),
        )
        .unwrap();
    scene
        .add_shape(
            &circle,
            None,
            None,
            ShapeDrawOptions::new()
                .draw_mode(DrawMode::Stroke)
                .transform(transform)
                .color(Color::rgb(40, 50, 65)),
        )
        .unwrap();
    [
        (40, 48, (245, 140, 40), "t97_stroke_inside_clip"),
        (4, 52, (195, 205, 215), "t97_faint_unclipped_reference"),
        (40, 65, (235, 243, 252), "t97_circular_aperture"),
        (4, 20, (255, 255, 255), "t97_outside_clip"),
    ]
    .into_iter()
    .map(|(x, y, (r, g, b), label)| {
        PixelExpectation::opaque(origin_x as u32 + x, origin_y as u32 + y, r, g, b, label)
    })
    .collect()
}

fn tile_98_extended_polar_gradients(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(98);
    scene
        .add_shape(
            Shape::rect([
                (origin_x + 6.0, origin_y + 6.0),
                (origin_x + 74.0, origin_y + 78.0),
            ]),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(32, 32, 32)),
        )
        .unwrap();
    let singular = Color::from_srgb_f32(1.5, 0.5, 0.5);
    let near_singular = Color::from_srgb_f32(1.5, 0.500001, 0.500001);
    let green = Color::rgb(0, 255, 0);
    let hsl = ColorInterpolation::Hsl {
        hue: HueInterpolationMethod::Shorter,
    };
    for (top, bottom, start_color, end_color, interpolation) in [
        (8.0, 22.0, singular, singular, hsl),
        (26.0, 40.0, near_singular, green, hsl),
        (44.0, 58.0, green, near_singular, hsl),
        (
            60.0,
            68.0,
            Color::from_srgb_f32(0.25, 0.25, 1e15),
            Color::from_srgb_f32(0.25, 0.25, 2e15),
            ColorInterpolation::Hwb {
                hue: HueInterpolationMethod::Shorter,
            },
        ),
        (
            70.0,
            76.0,
            Color::from_srgb_f32(0.0, 0.0, 1e-8),
            Color::rgb(255, 0, 0),
            ColorInterpolation::Hwb {
                hue: HueInterpolationMethod::Shorter,
            },
        ),
    ] {
        let gradient = Gradient::linear(LinearGradientDesc {
            line: LinearGradientLine {
                start: [origin_x + 24.5, origin_y],
                end: [origin_x + 56.5, origin_y],
            },
            common: GradientCommonDesc::new([
                GradientStop::auto(start_color),
                GradientStop::auto(end_color),
            ])
            .with_units(GradientUnits::Canvas)
            .with_spread(SpreadMode::Pad)
            .with_interpolation(interpolation),
        })
        .unwrap();
        scene
            .add_shape(
                Shape::rect([
                    (origin_x + 10.0, origin_y + top),
                    (origin_x + 70.0, origin_y + bottom),
                ]),
                None,
                None,
                ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
            )
            .unwrap();
    }
    [
        (12, 15, [255, 128, 128], "t98_identical_hsl_start_pad"),
        (40, 15, [255, 255, 255], "t98_identical_hsl_midpoint"),
        (68, 15, [255, 128, 128], "t98_identical_hsl_end_pad"),
        (12, 34, [255, 128, 128], "t98_near_singular_hsl_start_pad"),
        (40, 34, [159, 223, 159], "t98_near_singular_hsl_to_green"),
        (68, 34, [0, 255, 0], "t98_hsl_green_end_pad"),
        (12, 52, [0, 255, 0], "t98_hsl_green_start_pad"),
        (40, 52, [159, 223, 159], "t98_hsl_green_to_near_singular"),
        (68, 52, [255, 128, 128], "t98_near_singular_hsl_end_pad"),
        (12, 64, [64, 64, 255], "t98_hwb_hdr_blue_start_pad"),
        (26, 64, [64, 64, 255], "t98_hwb_hdr_blue_near_start"),
        (40, 64, [64, 64, 255], "t98_hwb_hdr_blue_midpoint"),
        (55, 64, [64, 64, 255], "t98_hwb_hdr_blue_near_end"),
        (68, 64, [64, 64, 255], "t98_hwb_hdr_blue_end_pad"),
        (12, 72, [0, 0, 0], "t98_hwb_almost_black_start_pad"),
        (40, 72, [128, 0, 0], "t98_hwb_almost_black_to_red"),
        (68, 72, [255, 0, 0], "t98_hwb_red_end_pad"),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
        .with_tolerance(2)
    })
    .collect()
}

fn tile_99_gradient_stop_normalization(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(99);
    let warm = Color::rgb(224, 64, 64);
    let cool = Color::rgb(64, 64, 224);
    let neutral = Color::rgb(64, 64, 64);
    let offset = GradientStopOffset::linear_radial_normalized;
    let cases = [
        (
            4.0,
            14.0,
            40.0,
            GradientCommonDesc::new([
                GradientStop::at_position(offset(0.0), warm),
                GradientStop::at_position(offset(0.0), neutral),
                GradientStop::at_position(offset(1.0), neutral),
                GradientStop::at_position(offset(1.0), cool),
            ])
            .with_spread(SpreadMode::Repeat)
            .with_interpolation(ColorInterpolation::SrgbLinear),
        ),
        (
            16.0,
            26.0,
            40.0,
            GradientCommonDesc::new([
                GradientStop::at_position(offset(0.0), warm).with_hint_to_next_segment(offset(0.0)),
                GradientStop::at_position(offset(1.0), neutral),
            ])
            .with_spread(SpreadMode::Repeat)
            .with_interpolation(ColorInterpolation::SrgbLinear),
        ),
        (
            28.0,
            38.0,
            40.0,
            GradientCommonDesc::new([GradientStop::between_positions(
                offset(0.25),
                offset(0.75),
                warm,
            )])
            .with_interpolation(ColorInterpolation::Hsl {
                hue: HueInterpolationMethod::Longer,
            }),
        ),
        (
            40.0,
            50.0,
            40.0,
            GradientCommonDesc::new([
                GradientStop::at_position(offset(0.25), warm),
                GradientStop::at_position(offset(0.2500005), cool),
            ])
            .with_interpolation(ColorInterpolation::SrgbLinear),
        ),
        (
            52.0,
            62.0,
            40.0,
            GradientCommonDesc::new([
                GradientStop::at_position(offset(0.0), warm).with_hint_to_next_segment(offset(0.0)),
                GradientStop::at_position(offset(1.0), cool),
            ])
            .with_interpolation(ColorInterpolation::SrgbLinear),
        ),
        (
            64.0,
            74.0,
            0.0,
            GradientCommonDesc::new([
                GradientStop::at_position(offset(0.0), Color::BLACK),
                GradientStop::at_position(offset(1.0), Color::WHITE),
                GradientStop::at_position(offset(1.0), warm),
            ])
            .with_spread(SpreadMode::Repeat)
            .with_interpolation(ColorInterpolation::SrgbLinear),
        ),
    ];
    for (top, bottom, line_width, common) in cases {
        let gradient = Gradient::linear(LinearGradientDesc {
            line: LinearGradientLine {
                start: [origin_x + 20.5, origin_y],
                end: [origin_x + 20.5 + line_width, origin_y],
            },
            common: common.with_units(GradientUnits::Canvas),
        })
        .unwrap();
        scene
            .add_shape(
                Shape::rect([
                    (origin_x + 10.0, origin_y + top),
                    (origin_x + 70.0, origin_y + bottom),
                ]),
                None,
                None,
                ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
            )
            .unwrap();
    }
    [
        (20, 9, [64, 64, 64], "t99_repeat_first_seam"),
        (40, 9, [64, 64, 64], "t99_repeat_interior"),
        (60, 9, [64, 64, 64], "t99_repeat_last_seam"),
        (20, 21, [64, 64, 64], "t99_repeat_hint_first_seam"),
        (40, 21, [64, 64, 64], "t99_repeat_hint_interior"),
        (60, 21, [64, 64, 64], "t99_repeat_hint_last_seam"),
        (16, 33, [224, 64, 64], "t99_double_position_start_pad"),
        (40, 33, [64, 224, 224], "t99_double_position_longer_hue"),
        (64, 33, [224, 64, 64], "t99_double_position_end_pad"),
        (16, 45, [224, 64, 64], "t99_short_span_start_pad"),
        (50, 45, [64, 64, 224], "t99_short_span_end_pad"),
        (12, 57, [224, 64, 64], "t99_endpoint_hint_start_pad"),
        (40, 57, [64, 64, 224], "t99_endpoint_hint_interior"),
        (68, 57, [64, 64, 224], "t99_endpoint_hint_end_pad"),
        (16, 69, [128, 128, 128], "t99_degenerate_repeat_start"),
        (40, 69, [128, 128, 128], "t99_degenerate_repeat_middle"),
        (64, 69, [128, 128, 128], "t99_degenerate_repeat_end"),
    ]
    .into_iter()
    .map(|(x, y, [red, green, blue], label)| {
        PixelExpectation::opaque(
            origin_x as u32 + x,
            origin_y as u32 + y,
            red,
            green,
            blue,
            label,
        )
        .with_tolerance(2)
    })
    .collect()
}

/// Solid/gradient pairs share premultiplication across plain, textured, and under-fill draws.
fn tile_80_color_preparation(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(80);
    let transparent_texture_id = TextureId(100_001);
    scene
        .texture_manager()
        .allocate_texture_with_pixels(
            transparent_texture_id,
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::None,
            TexturePixels::rgba8_srgb(&[0; 4], (1, 1), AlphaMode::PremultipliedInLinearSpace),
        )
        .unwrap();
    scene
        .add_shape(
            Shape::rect([
                (origin_x + 6.0, origin_y + 6.0),
                (origin_x + 74.0, origin_y + 76.0),
            ]),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(32, 32, 32)),
        )
        .unwrap();
    let mut expectations = Vec::new();
    // Straight linear RGB overflows f32, while CSS premultiplication gives about 0.555.
    let color = Color::from_srgba_f32(1e17, 1e17, 1e17, 1e-41);
    for row in 0..3 {
        for column in 0..2 {
            let left = origin_x + 10.0 + column as f32 * 32.0;
            let top = origin_y + 8.0 + row as f32 * 14.0;
            let fill = if column == 0 {
                Fill::Solid(color)
            } else {
                Fill::Gradient(
                    Gradient::linear(LinearGradientDesc::new(
                        LinearGradientLine {
                            start: [left, top],
                            end: [left + 28.0, top],
                        },
                        [GradientStop::auto(color)],
                    ))
                    .unwrap(),
                )
            };
            let mut options = ShapeDrawOptions::new().fill(fill);
            if row > 0 {
                options = options
                    .background_texture_id(transparent_texture_id)
                    .foreground_texture_id(transparent_texture_id);
            }
            let panel = scene
                .add_shape(
                    Shape::rect([(left, top), (left + 28.0, top + 12.0)]),
                    None,
                    None,
                    options,
                )
                .unwrap();
            if row == 2 {
                scene
                    .set_backdrop_effect(
                        panel,
                        BACKDROP_PASSTHROUGH_EFFECT_ID,
                        &[],
                        &[],
                        BackdropEffectConfig::new(),
                    )
                    .unwrap();
            }
            expectations.push(PixelExpectation::opaque_approx(
                left as u32 + 14,
                top as u32 + 6,
                199,
                199,
                199,
                2,
                "t80_hdr_solid_gradient_premultiplication",
            ));
        }
    }
    // CSS uses equal stop spacing at zero period and interval weights for positive periods.
    for (top, middle, end, gray) in [
        (52.0, f32::from_bits(1), f32::from_bits(3), 64),
        (64.0, f32::from_bits(1 << 17), f32::from_bits(1 << 19), 96),
    ] {
        let gradient = Gradient::conic(
            ConicGradientDesc::new(
                [origin_x + 40.0, origin_y + top + 5.0],
                0.0,
                [
                    (0.0, Color::BLACK),
                    (middle, Color::BLACK),
                    (end, Color::WHITE),
                ]
                .map(|(position, color)| {
                    GradientStop::at_position(GradientStopOffset::conic_radians(position), color)
                }),
            )
            .with_spread(SpreadMode::Repeat),
        )
        .unwrap();
        scene
            .add_shape(
                Shape::rect([
                    (origin_x + 10.0, origin_y + top),
                    (origin_x + 70.0, origin_y + top + 10.0),
                ]),
                None,
                None,
                ShapeDrawOptions::new().fill(Fill::Gradient(gradient)),
            )
            .unwrap();
        for x in [20, 40, 60] {
            expectations.push(PixelExpectation::opaque_approx(
                origin_x as u32 + x,
                origin_y as u32 + top as u32 + 5,
                gray,
                gray,
                gray,
                2,
                "t80_degenerate_conic_css_average",
            ));
        }
    }
    expectations
}

fn add_clip_outline(scene: &mut Scene, bounds: [(f32, f32); 2], radius: f32) {
    let outline_bounds = [
        (bounds[0].0 - 2.0, bounds[0].1 - 2.0),
        (bounds[1].0 + 2.0, bounds[1].1 + 2.0),
    ];
    let outline = Shape::rounded_rect(
        outline_bounds,
        BorderRadii::new(if radius > 0.0 { radius + 2.0 } else { 0.0 }),
    )
    .with_stroke(StrokeGeometryOptions::new(2.0));
    scene
        .add_shape(
            outline,
            None,
            None,
            ShapeDrawOptions::new()
                .draw_mode(DrawMode::Stroke)
                .color(Color::rgb(30, 110, 210)),
        )
        .unwrap();
}

fn clipped_gray_tile(
    scene: &mut Scene,
    tile_number: u32,
    uses_backdrop: bool,
) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(tile_number);
    let (title, label) = if uses_backdrop {
        scene
            .load_effect(
                EffectId(90_011),
                &[EffectPass {
                    source: CONSTANT_GRAY_WGSL,
                    inputs: &[EffectInput {
                        name: "image",
                        source: EffectInputSource::Backdrop,
                    }],
                }],
            )
            .unwrap();
        ("FILTER CLIP", "t101_backdrop_clip_edge")
    } else {
        scene
            .texture_manager()
            .allocate_texture_with_pixels(
                TextureId(90_011),
                TextureStorageFormat::Rgba8Srgb,
                TextureMipmaps::None,
                TexturePixels::rgba8_srgb(&[170, 170, 170, 255], (1, 1), AlphaMode::Opaque),
            )
            .unwrap();
        ("TEXTURE CLIP", "t102_texture_clip_edge")
    };
    add_tile_caption(scene, title, (origin_x + 40.0, origin_y + 4.0));
    add_tile_caption(scene, "NO SPILL", (origin_x + 40.0, origin_y + 70.0));
    let bounds = [
        (origin_x + 12.5, origin_y + 20.0),
        (origin_x + 67.5, origin_y + 64.0),
    ];
    let clip = scene
        .add_shape(
            Shape::rounded_rect(bounds, BorderRadii::new(12.0)),
            None,
            None,
            ShapeDrawOptions::new().color(Color::BLACK),
        )
        .unwrap();
    let paint = if uses_backdrop {
        ShapeDrawOptions::new()
    } else {
        ShapeDrawOptions::new().background_texture_id(TextureId(90_011))
    };
    let child = scene
        .add_shape(
            Shape::rect([
                (origin_x + 8.0, origin_y + 30.0),
                (origin_x + 72.0, origin_y + 54.0),
            ]),
            Some(clip),
            None,
            paint,
        )
        .unwrap();
    if uses_backdrop {
        scene
            .set_backdrop_effect(
                child,
                EffectId(90_011),
                &[],
                &[],
                BackdropEffectConfig::default(),
            )
            .unwrap();
    }
    add_clip_outline(scene, bounds, 12.0);
    vec![
        PixelExpectation::opaque(
            origin_x as u32 + 12,
            origin_y as u32 + 36,
            179,
            179,
            179,
            label,
        )
        .with_tolerance(2),
        PixelExpectation::opaque(
            origin_x as u32 + 40,
            origin_y as u32 + 40,
            170,
            170,
            170,
            label,
        )
        .with_tolerance(2),
        PixelExpectation::opaque(
            origin_x as u32 + 8,
            origin_y as u32 + 36,
            255,
            255,
            255,
            label,
        ),
    ]
}

fn add_blend_layer_over_checkerboard(scene: &mut Scene, origin_x: f32, origin_y: f32) -> NodeId {
    for row in 0..7 {
        for column in 0..8 {
            let gray = if (row + column) % 2 == 0 { 230 } else { 100 };
            let left = origin_x + 8.0 + column as f32 * 8.0;
            let top = origin_y + 16.0 + row as f32 * 8.0;
            scene
                .add_shape(
                    Shape::rect([(left, top), (left + 8.0, (top + 8.0).min(origin_y + 68.0))]),
                    None,
                    None,
                    ShapeDrawOptions::new().color(Color::rgb(gray, gray, gray)),
                )
                .unwrap();
        }
    }
    let layer = scene
        .add_shape(
            Shape::rect([
                (origin_x + 8.0, origin_y + 16.0),
                (origin_x + 72.0, origin_y + 68.0),
            ]),
            None,
            None,
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();
    // Composite the cleared or translucent image over a visible checkerboard.
    scene
        .load_effect(
            EffectId(90_012),
            &[EffectPass {
                source: PASSTHROUGH_WGSL,
                inputs: &[EffectInput {
                    name: "image",
                    source: EffectInputSource::Content,
                }],
            }],
        )
        .unwrap();
    scene
        .set_subtree_effect(
            layer,
            EffectId(90_012),
            &[],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    layer
}

fn clipped_blend_tile(
    scene: &mut Scene,
    tile_number: u32,
    mode: BlendMode,
) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(tile_number);
    let (title, caption, edge, center, label) = match mode {
        BlendMode::Source => (
            "REPLACE BAND",
            "SEE CHECKER",
            [218, 178, 178],
            [198, 71, 71],
            "t103_source_partial_clip",
        ),
        BlendMode::Clear => (
            "ERASE BAND",
            "SEE CHECKER",
            [210, 210, 210],
            [100, 100, 100],
            "t104_clear_partial_clip",
        ),
        BlendMode::Plus => (
            "ADD BAND",
            "WHITE INSIDE",
            [241, 241, 241],
            [255, 255, 255],
            "t105_plus_saturates_before_clip",
        ),
        _ => unreachable!("these tiles cover Source, Clear, and Plus"),
    };
    add_tile_caption(scene, title, (origin_x + 40.0, origin_y + 4.0));
    add_tile_caption(scene, caption, (origin_x + 40.0, origin_y + 70.0));
    let bounds = [
        (origin_x + 12.5, origin_y + 20.0),
        (origin_x + 67.5, origin_y + 64.0),
    ];
    let source_bounds = [
        (origin_x + 8.0, origin_y + 30.0),
        (origin_x + 72.0, origin_y + 54.0),
    ];
    let clip = if mode == BlendMode::Plus {
        scene
            .add_shape(
                Shape::rect([
                    (origin_x + 8.0, origin_y + 16.0),
                    (origin_x + 72.0, origin_y + 68.0),
                ]),
                None,
                None,
                ShapeDrawOptions::new().color(Color::rgb(225, 225, 225)),
            )
            .unwrap();
        scene
            .add_clipping_rect(bounds, None, Some(TransformInstance::identity()), true)
            .unwrap()
    } else {
        let layer = add_blend_layer_over_checkerboard(scene, origin_x, origin_y);
        scene
            .add_shape(
                Shape::rounded_rect(bounds, BorderRadii::new(12.0)),
                Some(layer),
                None,
                ShapeDrawOptions::new().color(Color::BLACK),
            )
            .unwrap()
    };
    let source = if mode == BlendMode::Plus {
        Color::rgb(225, 225, 225)
    } else {
        Color::rgba(255, 0, 0, 128)
    };
    scene
        .add_shape(
            Shape::rect(source_bounds),
            Some(clip),
            None,
            ShapeDrawOptions::new().color(source).blend_mode(mode),
        )
        .unwrap();
    add_clip_outline(
        scene,
        bounds,
        if mode == BlendMode::Plus { 0.0 } else { 12.0 },
    );
    let [red, green, blue] = edge;
    let [center_red, center_green, center_blue] = center;
    vec![
        PixelExpectation::opaque(
            origin_x as u32 + 12,
            origin_y as u32 + 36,
            red,
            green,
            blue,
            label,
        )
        .with_tolerance(2),
        PixelExpectation::opaque(
            origin_x as u32 + 40,
            origin_y as u32 + 40,
            center_red,
            center_green,
            center_blue,
            label,
        )
        .with_tolerance(2),
    ]
}

fn msaa_clip_tile(
    scene: &mut Scene,
    tile_number: u32,
    has_blended_child: bool,
) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(tile_number);
    let title = if has_blended_child {
        "AFTER MASK"
    } else {
        "BEFORE MASK"
    };
    add_tile_caption(scene, title, (origin_x + 40.0, origin_y + 4.0));
    add_tile_caption(scene, "SAME OUTLINE", (origin_x + 40.0, origin_y + 70.0));
    let outline_transform =
        TransformInstance::affine_2d(0.75, 0.0, 0.0, 0.75, origin_x + 12.25, origin_y + 18.25);
    let mut transform = outline_transform;
    transform.col0[3] = -0.03125;
    let bounds = [
        (origin_x + 24.5, origin_y + 18.0),
        (origin_x + 64.0, origin_y + 66.0),
    ];
    let triangle = Shape::builder()
        .begin((0.0, 0.0))
        .line_to((64.0, 0.0))
        .line_to((0.0, 64.0))
        .close()
        .build()
        .with_stroke(StrokeGeometryOptions::new(1.0));
    scene
        .add_shape(
            &triangle,
            None,
            None,
            ShapeDrawOptions::new()
                .draw_mode(DrawMode::Stroke)
                .color(Color::rgb(170, 180, 195))
                .transform(outline_transform),
        )
        .unwrap();
    let clip = scene
        .add_clipping_rect(bounds, None, Some(TransformInstance::identity()), true)
        .unwrap();
    let parent = scene
        .add_shape(
            triangle,
            Some(clip),
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(255, 0, 0))
                .transform(transform),
        )
        .unwrap();
    if has_blended_child {
        scene
            .add_shape(
                Shape::rect([
                    (origin_x + 10.0, origin_y + 18.0),
                    (origin_x + 64.0, origin_y + 69.0),
                ]),
                Some(parent),
                None,
                ShapeDrawOptions::new()
                    .color(Color::WHITE)
                    .blend_mode(BlendMode::DestinationIn),
            )
            .unwrap();
    }
    add_clip_outline(scene, bounds, 0.0);
    vec![
        PixelExpectation::opaque(
            origin_x as u32 + 32,
            origin_y as u32 + 38,
            255,
            0,
            0,
            "msaa_clip_triangle_interior",
        ),
        PixelExpectation::opaque(
            origin_x as u32 + 62,
            origin_y as u32 + 64,
            255,
            255,
            255,
            "msaa_clip_triangle_exterior",
        ),
    ]
}

fn tile_101_clipped_backdrop(scene: &mut Scene) -> Vec<PixelExpectation> {
    clipped_gray_tile(scene, 101, true)
}

fn tile_102_clipped_texture(scene: &mut Scene) -> Vec<PixelExpectation> {
    clipped_gray_tile(scene, 102, false)
}

fn tile_103_clipped_source(scene: &mut Scene) -> Vec<PixelExpectation> {
    clipped_blend_tile(scene, 103, BlendMode::Source)
}

fn tile_104_clipped_clear(scene: &mut Scene) -> Vec<PixelExpectation> {
    clipped_blend_tile(scene, 104, BlendMode::Clear)
}

fn tile_105_clipped_plus(scene: &mut Scene) -> Vec<PixelExpectation> {
    clipped_blend_tile(scene, 105, BlendMode::Plus)
}

fn tile_106_msaa_reference(scene: &mut Scene) -> Vec<PixelExpectation> {
    msaa_clip_tile(scene, 106, false)
}

fn tile_107_msaa_destination_in(scene: &mut Scene) -> Vec<PixelExpectation> {
    msaa_clip_tile(scene, 107, true)
}

fn tile_115_texture_filters(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(115);
    add_tile_caption(scene, "TEX FILTERS", (origin_x + 40.0, origin_y + 4.0));
    scene
        .load_shape(
            Shape::rect([(0.0, 0.0), (30.0, 26.0)]),
            ShapeKey(115_000),
            Some(GeometryId(115_000)),
        )
        .unwrap();
    let mut expectations = Vec::new();
    for row in 0..2 {
        for column in 0..2 {
            let sampling = if column == 0 {
                TextureSampling::Nearest {
                    mipmap: TextureMipmapMode::None,
                }
            } else {
                TextureSampling::Linear {
                    mipmap: TextureMipmapMode::None,
                }
            };
            let x = origin_x + 6.0 + column as f32 * 38.0;
            let y = origin_y + 14.0 + row as f32 * 30.0;
            let options = ShapeDrawOptions::new()
                .color(Color::rgb(0, 0, 255))
                .transform(TransformInstance::translation(x, y));
            let options = if row == 0 {
                options.background_texture(
                    ShapeTextureOptions::new(CHECKERBOARD_TEXTURE_ID).sampling(sampling),
                )
            } else {
                options.foreground_texture(
                    ShapeTextureOptions::new(TRANSLUCENT_CHECKERBOARD_TEXTURE_ID)
                        .sampling(sampling),
                )
            };
            scene
                .add_cached_shape(ShapeKey(115_000), None, options)
                .unwrap();
            let white_weight = if column == 0 { 1.0 } else { 0.746_153_83 };
            let color = if row == 0 {
                Color::from_linear_rgba(white_weight, white_weight, white_weight, 1.0)
            } else {
                let foreground = white_weight * (128.0 / 255.0);
                Color::from_linear_rgba(foreground, foreground, foreground + 127.0 / 255.0, 1.0)
            };
            let [red, green, blue, alpha] = color.to_rgba8();
            expectations.push(
                PixelExpectation::new(
                    x as u32 + 4,
                    y as u32 + 4,
                    red,
                    green,
                    blue,
                    alpha,
                    "t115_texel_filter",
                )
                .with_tolerance(3),
            );
        }
    }
    expectations
}

fn mipmap_sampling_tile(
    scene: &mut Scene,
    tile_number: u32,
    mipmaps: TextureMipmaps,
) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(tile_number);
    let caption = if mipmaps == TextureMipmaps::Generate {
        "MIP FILTERS"
    } else {
        "ONE LEVEL"
    };
    add_tile_caption(scene, caption, (origin_x + 40.0, origin_y + 4.0));
    let tile_key = u64::from(tile_number) * 1_000;
    let texture_id = TextureId(tile_key);
    let shape_key = ShapeKey(tile_key);
    let mut pixels = [0_u8; 64 * 64 * 4];
    for (index, pixel) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let value = if index % 16 < 4 { 255 } else { 0 };
        *pixel = [value, value, value, 255];
    }
    scene
        .texture_manager()
        .allocate_texture_with_pixels(
            texture_id,
            TextureStorageFormat::Rgba8Srgb,
            mipmaps,
            TexturePixels::rgba8_srgb(&pixels, (64, 64), AlphaMode::PremultipliedInLinearSpace),
        )
        .unwrap();
    scene
        .load_shape(
            Shape::rect([(0.0, 0.0), (30.0, 11.0)]),
            shape_key,
            Some(GeometryId(tile_key)),
        )
        .unwrap();
    let mut expectations = Vec::new();
    for (row, mipmap) in [
        TextureMipmapMode::None,
        TextureMipmapMode::Nearest,
        TextureMipmapMode::Linear,
    ]
    .into_iter()
    .enumerate()
    {
        for column in 0..2 {
            let sampling = if column == 0 {
                TextureSampling::Nearest { mipmap }
            } else {
                TextureSampling::Linear { mipmap }
            };
            let x = origin_x + 6.0 + column as f32 * 38.0;
            let y = origin_y + 14.0 + row as f32 * 20.0;
            scene
                .add_cached_shape(
                    shape_key,
                    None,
                    ShapeDrawOptions::new()
                        .transform(TransformInstance::translation(x, y))
                        .background_texture(
                            ShapeTextureOptions::new(texture_id).sampling(sampling),
                        ),
                )
                .unwrap();
            let value = match (mipmaps, mipmap) {
                (TextureMipmaps::Generate, TextureMipmapMode::Nearest) => 188,
                (TextureMipmaps::Generate, TextureMipmapMode::Linear) => 222,
                _ => 255,
            };
            expectations.push(PixelExpectation::opaque_approx(
                x as u32,
                y as u32 + 5,
                value,
                value,
                value,
                4,
                "hardware_mip_selection",
            ));
        }
    }

    // Repeat single-pixel images so the final mip is visible as a continuous strip.
    let smallest_texture_id = TextureId(tile_key + 1);
    let smallest_shape_key = ShapeKey(tile_key + 1);
    for (index, pixel) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let value = if index % 64 < 32 { 255 } else { 0 };
        *pixel = [value, value, value, 255];
    }
    scene
        .texture_manager()
        .allocate_texture_with_pixels(
            smallest_texture_id,
            TextureStorageFormat::Rgba8Srgb,
            mipmaps,
            TexturePixels::rgba8_srgb(&pixels, (64, 64), AlphaMode::PremultipliedInLinearSpace),
        )
        .unwrap();
    scene
        .load_shape(
            Shape::rect([(0.0, 0.0), (1.0, 1.0)]),
            smallest_shape_key,
            Some(GeometryId(tile_key + 1)),
        )
        .unwrap();
    for row in 0..4 {
        for column in 0..64 {
            scene
                .add_cached_shape(
                    smallest_shape_key,
                    None,
                    ShapeDrawOptions::new()
                        .transform(TransformInstance::translation(
                            origin_x + 8.0 + column as f32,
                            origin_y + 70.0 + row as f32,
                        ))
                        .background_texture(
                            ShapeTextureOptions::new(smallest_texture_id).sampling(
                                TextureSampling::Nearest {
                                    mipmap: TextureMipmapMode::Nearest,
                                },
                            ),
                        ),
                )
                .unwrap();
        }
    }
    let value = if mipmaps == TextureMipmaps::Generate {
        188
    } else {
        0
    };
    expectations.push(PixelExpectation::opaque_approx(
        origin_x as u32 + 8,
        origin_y as u32 + 70,
        value,
        value,
        value,
        4,
        "single_pixel_image_selects_final_mip",
    ));
    expectations
}

fn tile_117_anisotropic_sampling(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(117);
    add_tile_caption(scene, "ANISOTROPY", (origin_x + 40.0, origin_y + 4.0));
    let mut pixels = vec![0_u8; 256 * 256 * 4];
    for (index, pixel) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let value = if (index % 256 / 8) % 2 == 0 { 255 } else { 0 };
        *pixel = [value, value, value, 255];
    }
    scene
        .texture_manager()
        .allocate_texture_with_pixels(
            TextureId(117_000),
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::Generate,
            TexturePixels::rgba8_srgb(&pixels, (256, 256), AlphaMode::PremultipliedInLinearSpace),
        )
        .unwrap();
    for (row, max_anisotropy) in [1, 8, 16].into_iter().enumerate() {
        let mut perspective = TransformInstance::identity();
        perspective.col0[3] = 0.004;
        scene
            .add_shape(
                Shape::rect([(0.0, 0.0), (80.0, 14.0)]),
                None,
                Some(GeometryId(117_000)),
                ShapeDrawOptions::new()
                    .transform(perspective.then(&TransformInstance::translation(
                        origin_x + 9.0,
                        origin_y + 15.0 + row as f32 * 21.0,
                    )))
                    .background_texture(
                        ShapeTextureOptions::new(TextureId(117_000))
                            .sampling(TextureSampling::Anisotropic { max_anisotropy }),
                    ),
            )
            .unwrap();
    }
    Vec::new()
}

fn tile_119_clipped_sampling(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(119);
    add_tile_caption(scene, "MIXED CLIP", (origin_x + 40.0, origin_y + 4.0));
    let parent = scene
        .add_shape(
            Shape::rounded_rect(
                [
                    (origin_x + 7.25, origin_y + 14.25),
                    (origin_x + 72.25, origin_y + 72.25),
                ],
                BorderRadii::new(10.0),
            ),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(0, 80, 180)),
        )
        .unwrap();
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common((255, 200, 0), (0, 160, 220), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [0.0, 0.0],
            end: [64.0, 0.0],
        },
    })
    .unwrap();
    let mut perspective = TransformInstance::identity();
    perspective.col0[3] = 0.005;
    let child = scene
        .add_shape(
            Shape::rect([(0.0, 0.0), (80.0, 64.0)]),
            Some(parent),
            None,
            ShapeDrawOptions::new()
                .fill(Fill::Gradient(gradient))
                .transform(
                    perspective
                        .then(&TransformInstance::rotation_z_deg(-8.0))
                        .then(&TransformInstance::translation(
                            origin_x + 2.0,
                            origin_y + 22.0,
                        )),
                )
                .background_texture(
                    ShapeTextureOptions::new(TRANSLUCENT_CHECKERBOARD_TEXTURE_ID)
                        .fit_mode(ShapeTextureFitMode::Cover)
                        .sampling(TextureSampling::Nearest {
                            mipmap: TextureMipmapMode::None,
                        }),
                )
                .foreground_texture(
                    ShapeTextureOptions::new(HALF_GREEN_TEXTURE_ID)
                        .fit_mode(ShapeTextureFitMode::Contain)
                        .sampling(TextureSampling::Linear {
                            mipmap: TextureMipmapMode::Linear,
                        }),
                ),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            child,
            BACKDROP_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::default(),
        )
        .unwrap();
    vec![PixelExpectation::opaque(
        origin_x as u32 + 4,
        origin_y as u32 + 40,
        255,
        255,
        255,
        "t119_clipped_sampling_outside",
    )]
}

fn tile_100_hdr_sampling(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (origin_x, origin_y) = tile_origin(100);
    add_tile_caption(scene, "HDR FILTERS", (origin_x + 40.0, origin_y + 4.0));
    let mut pixels = vec![[0.0_f32; 4]; 64 * 64];
    for (index, pixel) in pixels.iter_mut().enumerate() {
        *pixel = if index % 2 == 0 {
            [2.0, 0.0, 0.0, 0.25]
        } else {
            [0.0, 0.0, 2.0, 0.25]
        };
    }
    scene
        .texture_manager()
        .allocate_texture_with_pixels(
            TextureId(100_000),
            TextureStorageFormat::Rgba16Float,
            TextureMipmaps::Generate,
            TextureUploadLayout {
                format: TextureUploadFormat::Rgba32Float,
                encoding: RgbEncoding::LinearSrgb,
                alpha: AlphaMode::Straight,
                size: (64, 64),
                bytes_per_row: 64 * 16,
            }
            .pixels(bytemuck::cast_slice(&pixels)),
        )
        .unwrap();
    let mut expectations = Vec::new();
    for (row, sampling) in [
        TextureSampling::Nearest {
            mipmap: TextureMipmapMode::None,
        },
        TextureSampling::Linear {
            mipmap: TextureMipmapMode::Linear,
        },
    ]
    .into_iter()
    .enumerate()
    {
        let y = origin_y + 16.0 + row as f32 * 30.0;
        scene
            .add_shape(
                Shape::rect([(origin_x + 8.0, y), (origin_x + 72.0, y + 20.0)]),
                None,
                None,
                ShapeDrawOptions::new()
                    .color(Color::from_linear_rgba(0.0, 0.25, 0.0, 1.0))
                    .background_texture(
                        ShapeTextureOptions::new(TextureId(100_000)).sampling(sampling),
                    ),
            )
            .unwrap();
        let [red, green, blue, alpha] = if row == 0 {
            Color::from_linear_rgba(0.5, 0.1875, 0.0, 1.0)
        } else {
            Color::from_linear_rgba(0.25, 0.1875, 0.25, 1.0)
        }
        .to_rgba8();
        expectations.push(
            PixelExpectation::new(
                origin_x as u32 + 12,
                y as u32 + 10,
                red,
                green,
                blue,
                alpha,
                "t100_hdr_sampling",
            )
            .with_tolerance(3),
        );
    }
    expectations
}

fn hdr_blend_tiles(scene: &mut Scene) -> Vec<PixelExpectation> {
    let mut expectations = Vec::new();
    // Partial alpha keeps straight HDR colors representable in the SDR grid.
    for (index, (mode, caption, destination, source, linear_result, alpha)) in [
        (
            BlendMode::ColorDodge,
            "HDR DODGE",
            (0.5, 0.5),
            (2.0, 0.25),
            0.375,
            0.625,
        ),
        (
            BlendMode::ColorBurn,
            "HDR BURN",
            (2.0, 0.25),
            (0.5, 0.5),
            0.8125,
            0.625,
        ),
        (
            BlendMode::SoftLight,
            "HDR SOFT",
            (4.0, 0.125),
            (0.5, 0.5),
            0.71875,
            0.5625,
        ),
        (
            BlendMode::Hue,
            "HDR HUE",
            (4.0, 0.125),
            (0.5, 0.5),
            0.71875,
            0.5625,
        ),
        (
            BlendMode::Saturation,
            "HDR SAT",
            (4.0, 0.125),
            (0.5, 0.5),
            0.71875,
            0.5625,
        ),
        (
            BlendMode::Color,
            "HDR COLOR",
            (4.0, 0.125),
            (0.5, 0.5),
            0.71875,
            0.5625,
        ),
        (
            BlendMode::Luminosity,
            "HDR LUM",
            (0.5, 0.5),
            (4.0, 0.125),
            0.71875,
            0.5625,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let (origin_x, origin_y) = tile_origin(108 + index as u32);
        add_tile_caption(scene, caption, (origin_x + 40.0, origin_y + 4.0));
        add_tile_caption(scene, "BLEND", (origin_x + 21.0, origin_y + 16.0));
        add_tile_caption(scene, "REF", (origin_x + 59.0, origin_y + 16.0));
        let bounds = [
            (origin_x + 6.0, origin_y + 28.0),
            (origin_x + 36.0, origin_y + 72.0),
        ];
        for (fill, blend_mode) in [
            (
                Color::from_linear_rgba(destination.0, destination.0, destination.0, destination.1),
                BlendMode::Source,
            ),
            (
                Color::from_linear_rgba(source.0, source.0, source.0, source.1),
                mode,
            ),
        ] {
            scene
                .add_shape(
                    Shape::rect(bounds),
                    None,
                    None,
                    ShapeDrawOptions::new().color(fill).blend_mode(blend_mode),
                )
                .unwrap();
        }
        let straight_result = linear_result / alpha;
        scene
            .add_shape(
                Shape::rect([
                    (origin_x + 44.0, origin_y + 28.0),
                    (origin_x + 74.0, origin_y + 72.0),
                ]),
                None,
                None,
                ShapeDrawOptions::new()
                    .color(Color::from_linear_rgba(
                        straight_result,
                        straight_result,
                        straight_result,
                        alpha,
                    ))
                    .blend_mode(BlendMode::Source),
            )
            .unwrap();
        let [red, green, blue, alpha] =
            Color::from_linear_rgba(linear_result, linear_result, linear_result, alpha).to_rgba8();
        for x in [origin_x as u32 + 21, origin_x as u32 + 59] {
            expectations.push(
                PixelExpectation::new(x, origin_y as u32 + 50, red, green, blue, alpha, caption)
                    .with_tolerance(3),
            );
        }
    }
    expectations
}

fn load_tile_texture(scene: &Scene, texture_id: TextureId, png: &[u8]) {
    let image = image::load_from_memory(png).unwrap().into_rgba8();
    scene
        .texture_manager()
        .allocate_texture_with_pixels(
            texture_id,
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::None,
            TexturePixels::rgba8_srgb(&image, image.dimensions(), AlphaMode::Straight),
        )
        .unwrap();
}

fn dissolve_tiles(scene: &mut Scene, panel: &Shape) {
    load_tile_texture(
        scene,
        MOUNTAIN_TEXTURE_ID,
        include_bytes!("../assets/mountains.png"),
    );
    load_tile_texture(scene, CITY_TEXTURE_ID, include_bytes!("../assets/city.png"));
    load_tile_texture(scene, BURN_MAP_ID, include_bytes!("../assets/burn.png"));
    load_tile_texture(
        scene,
        PIXEL_WIPE_MAP_ID,
        include_bytes!("../assets/pixel-wipe.png"),
    );
    scene
        .load_effect(
            DISSOLVE_EFFECT_ID,
            &[
                EffectPass {
                    source: DISSOLVE_MAP_WGSL,
                    inputs: &[EffectInput {
                        name: "thresholds",
                        source: EffectInputSource::Texture(1),
                    }],
                },
                EffectPass {
                    source: DISSOLVE_WGSL,
                    inputs: &[
                        EffectInput {
                            name: "original",
                            source: EffectInputSource::Content,
                        },
                        EffectInput {
                            name: "transition",
                            source: EffectInputSource::PassOutput(0),
                        },
                        EffectInput {
                            name: "destination",
                            source: EffectInputSource::Texture(0),
                        },
                    ],
                },
            ],
        )
        .unwrap();
    for (tile, caption, map) in [
        (121, "CONTENT", None),
        (122, "BURN", Some(BURN_MAP_ID)),
        (123, "PIXEL WIPE", Some(PIXEL_WIPE_MAP_ID)),
    ] {
        let (x, y) = tile_origin(tile);
        add_tile_caption(scene, caption, (x + 40.0, y + 4.0));
        let node = scene
            .add_shape(
                panel,
                None,
                None,
                ShapeDrawOptions::new()
                    .transform(TransformInstance::translation(x, y))
                    .background_texture_id(MOUNTAIN_TEXTURE_ID),
            )
            .unwrap();
        if let Some(map) = map {
            scene
                .set_subtree_effect(
                    node,
                    DISSOLVE_EFFECT_ID,
                    bytemuck::bytes_of(&DissolveParams {
                        progress: 0.5,
                        glow_offset: 0.01,
                        glow_width: 0.044,
                        core_width: 0.018,
                    }),
                    &[CITY_TEXTURE_ID, map],
                    SubtreeEffectConfig::new(),
                )
                .unwrap();
        }
    }
}

fn refraction_tiles(scene: &mut Scene, panel: &Shape) {
    load_tile_texture(
        scene,
        RIBBONS_TEXTURE_ID,
        include_bytes!("../assets/ribbons.png"),
    );
    load_tile_texture(
        scene,
        FISHEYE_MAP_ID,
        include_bytes!("../assets/fisheye.png"),
    );
    load_tile_texture(scene, FLUTED_MAP_ID, include_bytes!("../assets/fluted.png"));
    scene
        .load_effect(
            REFRACTION_EFFECT_ID,
            &[EffectPass {
                source: REFRACTION_WGSL,
                inputs: &[
                    EffectInput {
                        name: "backdrop",
                        source: EffectInputSource::Backdrop,
                    },
                    EffectInput {
                        name: "displacement",
                        source: EffectInputSource::Texture(0),
                    },
                ],
            }],
        )
        .unwrap();
    let lens = Shape::rounded_rect([(15.0, 20.0), (65.0, 70.0)], BorderRadii::new(25.0));
    for (tile, caption, map) in [
        (124, "BACKDROP", None),
        (125, "FISHEYE", Some(FISHEYE_MAP_ID)),
        (126, "FLUTED", Some(FLUTED_MAP_ID)),
    ] {
        let (x, y) = tile_origin(tile);
        add_tile_caption(scene, caption, (x + 40.0, y + 4.0));
        let options = ShapeDrawOptions::new().transform(TransformInstance::translation(x, y));
        scene
            .add_shape(
                panel,
                None,
                None,
                options.clone().background_texture_id(RIBBONS_TEXTURE_ID),
            )
            .unwrap();
        if let Some(map) = map {
            let node = scene.add_shape(&lens, None, None, options).unwrap();
            scene
                .set_backdrop_effect(
                    node,
                    REFRACTION_EFFECT_ID,
                    &[],
                    &[map],
                    BackdropEffectConfig::new(),
                )
                .unwrap();
        }
    }
}

fn bokeh_tiles(scene: &mut Scene, panel: &Shape) {
    load_tile_texture(
        scene,
        HEART_APERTURE_ID,
        include_bytes!("../assets/heart.png"),
    );
    load_tile_texture(
        scene,
        STAR_APERTURE_ID,
        include_bytes!("../assets/star.png"),
    );
    scene
        .load_effect(
            BOKEH_EFFECT_ID,
            &[EffectPass {
                source: BOKEH_WGSL,
                inputs: &[
                    EffectInput {
                        name: "mask",
                        source: EffectInputSource::Mask,
                    },
                    EffectInput {
                        name: "aperture",
                        source: EffectInputSource::Texture(0),
                    },
                ],
            }],
        )
        .unwrap();

    let mut lights = Path::builder();
    for (x, y) in [
        (17.0, 32.0),
        (39.0, 26.0),
        (60.0, 30.0),
        (30.0, 46.0),
        (51.0, 47.0),
        (18.0, 63.0),
        (41.0, 63.0),
        (62.0, 62.0),
    ] {
        lights.add_rectangle(
            &Box2D::new((x - 1.0, y - 1.0).into(), (x + 1.0, y + 1.0).into()),
            Winding::Positive,
        );
    }
    scene
        .load_shape(
            Shape::path(lights.build()),
            ShapeKey(127_000),
            Some(GeometryId(127_000)),
        )
        .unwrap();
    for (tile, caption, aperture) in [
        (127, "MASK", None),
        (128, "HEART BOKEH", Some(HEART_APERTURE_ID)),
        (129, "STAR BOKEH", Some(STAR_APERTURE_ID)),
    ] {
        let (x, y) = tile_origin(tile);
        add_tile_caption(scene, caption, (x + 40.0, y + 4.0));
        let options = ShapeDrawOptions::new().transform(TransformInstance::translation(x, y));
        scene
            .add_shape(
                panel,
                None,
                None,
                options.clone().color(Color::rgb(12, 16, 42)),
            )
            .unwrap();
        let node = scene
            .add_cached_shape(ShapeKey(127_000), None, options.color(Color::WHITE))
            .unwrap();
        if let Some(aperture) = aperture {
            scene
                .set_shape_mask_effect(
                    node,
                    BOKEH_EFFECT_ID,
                    &[],
                    &[aperture],
                    ShapeMaskEffectConfig::new().outset(11.0),
                )
                .unwrap();
        }
    }
}

fn texture_effect_tiles(scene: &mut Scene) -> Vec<PixelExpectation> {
    let panel = Shape::rounded_rect([(6.0, 15.0), (74.0, 75.0)], BorderRadii::new(4.0));
    dissolve_tiles(scene, &panel);
    refraction_tiles(scene, &panel);
    bokeh_tiles(scene, &panel);

    [
        (121, 12, 18, (239, 57, 73), "t121_sunset"),
        (121, 51, 37, (255, 247, 185), "t121_sun"),
        (122, 12, 18, (25, 25, 100), "t122_city"),
        (122, 40, 44, (255, 248, 206), "t122_burning_edge"),
        (122, 51, 37, (255, 247, 185), "t122_sun"),
        (123, 12, 18, (25, 25, 100), "t123_city"),
        (123, 40, 44, (168, 28, 75), "t123_mountain"),
        (123, 51, 37, (42, 120, 219), "t123_pixel_in_sun"),
        (124, 27, 42, (255, 178, 34), "t124_gold_ribbon"),
        (124, 51, 46, (22, 32, 67), "t124_navy_ribbon"),
        (125, 27, 42, (255, 80, 73), "t125_magnified_red"),
        (125, 51, 46, (137, 25, 78), "t125_magnified_plum"),
        (125, 9, 42, (56, 73, 195), "t125_outside_lens"),
        (126, 27, 42, (255, 249, 207), "t126_fluted_cream"),
        (126, 51, 46, (56, 73, 195), "t126_fluted_blue"),
        (126, 9, 42, (56, 73, 195), "t126_outside_lens"),
        (127, 17, 32, (255, 255, 255), "t127_light"),
        (127, 20, 32, (12, 16, 42), "t127_no_bloom"),
        (128, 17, 32, (255, 255, 255), "t128_light"),
        (128, 20, 32, (236, 35, 96), "t128_pink_heart"),
        (128, 43, 19, (229, 84, 96), "t128_heart_in_outset"),
        (129, 17, 32, (255, 255, 255), "t129_light"),
        (129, 20, 32, (107, 213, 253), "t129_blue_star"),
        (129, 43, 19, (12, 16, 42), "t129_between_rays"),
    ]
    .into_iter()
    .map(|(tile, x, y, (red, green, blue), label)| {
        let (left, top) = tile_origin(tile);
        PixelExpectation::opaque(left as u32 + x, top as u32 + y, red, green, blue, label)
    })
    .collect()
}

fn tile_120_zoomed_curve(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (x, y) = tile_origin(120);
    add_tile_caption(scene, "ZOOM 128X", (x + 40.0, y + 4.0));
    let curve = Shape::builder()
        .begin((0.0, 0.0))
        .quadratic_bezier_to((0.25, -0.75), (0.5, 0.0))
        .end()
        .build()
        .with_stroke(StrokeGeometryOptions::new(4.0 / 128.0));
    scene.load_shape(curve, ShapeKey(120_000), None).unwrap();
    let transform = TransformInstance::scale(128.0, 128.0)
        .then(&TransformInstance::translation(x + 8.0, y + 68.0));
    for (mode, color) in [
        (DrawMode::Fill, Color::rgb(240, 105, 120)),
        (DrawMode::Stroke, Color::rgb(40, 50, 65)),
    ] {
        scene
            .add_cached_shape(
                ShapeKey(120_000),
                None,
                ShapeDrawOptions::new()
                    .draw_mode(mode)
                    .color(color)
                    .transform(transform),
            )
            .unwrap();
    }
    [
        (24, 31, (40, 50, 65), "t120_curved_stroke"),
        (24, 36, (240, 105, 120), "t120_curved_fill"),
        (24, 26, (255, 255, 255), "t120_outside_curve"),
    ]
    .into_iter()
    .map(|(dx, dy, (r, g, b), label)| {
        PixelExpectation::opaque(x as u32 + dx, y as u32 + dy, r, g, b, label)
    })
    .collect()
}

fn tile_130_bundles(scene: &mut Scene) -> Vec<PixelExpectation> {
    // Tile 33 uses the lower-right corner to test both canvas edges.
    let (x, y) = tile_origin(130);
    add_tile_caption(scene, "BUNDLES", (x + 40.0, y + 4.0));
    let mut lines = Bundle::new_with_bounds((17.0, 8.0));
    let clip = lines.root();
    for (width, top) in [(22.0, 0.0), (11.0, 6.0)] {
        lines
            .add_shape(
                Shape::rect([(0.0, top), (width, top + 2.0)]),
                clip,
                None,
                ShapeDrawOptions::new().blend_mode(BlendMode::Screen),
            )
            .unwrap();
    }
    let mut card = Bundle::new_with_bounds((28.0, 16.0));
    let face = card
        .add_shape(
            Shape::rounded_rect([(0.0, 0.0), (28.0, 16.0)], BorderRadii::new(3.0)),
            card.root(),
            Some(GeometryId(130_003)),
            ShapeDrawOptions::new(),
        )
        .unwrap();
    let lines_placement = card
        .add_bundle(
            lines,
            face,
            BundleDrawOptions::new()
                .clips_children(true)
                .default_color(Color::WHITE)
                .transform(TransformInstance::translation(5.0, 4.0)),
        )
        .unwrap();
    scene.load_bundle(&card, BundleKey(130_000)).unwrap();
    let mut card_with_green_lines = card.clone();
    card_with_green_lines
        .set_color(lines_placement, Color::rgb(0, 255, 0))
        .unwrap();
    scene
        .load_bundle(card_with_green_lines, BundleKey(130_001))
        .unwrap();
    scene
        .add_shape(
            Shape::rect([(x + 44.0, y + 17.0), (x + 72.0, y + 33.0)]),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(0, 255, 255)),
        )
        .unwrap();
    for (key, left, color, blend_mode) in [
        (
            BundleKey(130_000),
            8.0,
            Color::rgb(24, 141, 120),
            BlendMode::SourceOver,
        ),
        (
            BundleKey(130_001),
            44.0,
            Color::rgb(255, 0, 255),
            BlendMode::Multiply,
        ),
    ] {
        scene
            .add_cached_bundle(
                key,
                None,
                BundleDrawOptions::new()
                    .default_color(color)
                    .blend_mode(blend_mode)
                    .transform(TransformInstance::translation(x + left, y + 17.0)),
            )
            .unwrap();
    }
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common((40, 85, 195), (145, 60, 165), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [6.0, 0.0],
            end: [22.0, 0.0],
        },
    })
    .unwrap();
    let enlarged = scene
        .add_cached_bundle(
            BundleKey(130_000),
            None,
            BundleDrawOptions::new()
                .default_fill(gradient.into())
                .transform(
                    TransformInstance::scale(1.25, 1.5)
                        .then(&TransformInstance::translation(x + 4.0, y + 44.0)),
                ),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            enlarged,
            SUBTREE_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    let mut silhouette = Bundle::new_with_bounds((28.0, 20.0));
    for (bounds, color) in [
        ([(4.0, 0.0), (12.0, 12.0)], Color::rgb(255, 0, 0)),
        ([(16.0, 4.0), (24.0, 16.0)], Color::rgb(0, 0, 255)),
    ] {
        silhouette
            .add_shape(
                Shape::rect(bounds),
                silhouette.root(),
                None,
                ShapeDrawOptions::new().color(color),
            )
            .unwrap();
    }
    scene.load_bundle(silhouette, BundleKey(130_002)).unwrap();
    let silhouette = scene
        .add_cached_bundle(
            BundleKey(130_002),
            None,
            BundleDrawOptions::new().transform(TransformInstance::translation(x + 44.0, y + 48.0)),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            silhouette,
            SUBTREE_ALPHA_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::default(),
        )
        .unwrap();
    [
        (11, 25, (24, 141, 120), "t130_first_fill"),
        (47, 25, (0, 0, 255), "t130_instance_multiply"),
        (56, 22, (0, 255, 255), "t130_nested_screen_then_multiply"),
        (8, 56, (40, 85, 195), "t130_gradient_start"),
        (34, 51, (145, 60, 165), "t130_clipped_line"),
        (28, 51, (255, 255, 255), "t130_scaled_line"),
        (34, 56, (145, 60, 165), "t130_gradient_end"),
        (50, 54, (255, 0, 255), "t130_first_subroot_alpha"),
        (62, 56, (255, 0, 255), "t130_second_subroot_alpha"),
        (46, 54, (255, 255, 255), "t130_leading_transparency"),
        (58, 54, (255, 255, 255), "t130_transparent_gap"),
    ]
    .into_iter()
    .map(|(dx, dy, (r, g, b), label)| {
        PixelExpectation::opaque(x as u32 + dx, y as u32 + dy, r, g, b, label)
    })
    .collect()
}

fn tile_131_colr_bundles(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (x, y) = tile_origin(131);
    add_tile_caption(scene, "COLR", (x + 40.0, y + 4.0));
    let mut path = Path::builder();
    path.add_rectangle(
        &Box2D::new((0.0, 0.0).into(), (24.0, 20.0).into()),
        Winding::Positive,
    );
    let mut events: Vec<_> = path.build().iter().collect();
    let rectangle = 0..events.len();
    let mut path = Path::builder();
    path.begin((12.0, -4.0).into());
    path.line_to((28.0, 8.0).into());
    path.line_to((12.0, 24.0).into());
    path.line_to((-4.0, 8.0).into());
    path.close();
    let start = events.len();
    events.extend(path.build().iter());
    let diamond = start..events.len();
    let mut path = Path::builder();
    for (minimum, maximum) in [(0.0, 20.0), (6.0, 14.0)] {
        path.add_rectangle(
            &Box2D::new((minimum, minimum).into(), (maximum, maximum).into()),
            Winding::Positive,
        );
    }
    let start = events.len();
    events.extend(path.build().iter());
    let ring = start..events.len();
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common((0, 255, 0), (0, 0, 255), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [0.0, 0.0],
            end: [12.0, 0.0],
        },
    })
    .unwrap();
    let commands = [
        PaintCommand::PushLayer(BlendMode::Multiply),
        PaintCommand::PushClip {
            path_events: rectangle,
            fill_rule: FillRule::NonZero,
        },
        PaintCommand::Fill(Paint::Intrinsic(Color::rgb(255, 0, 0).into())),
        PaintCommand::PushClip {
            path_events: diamond,
            fill_rule: FillRule::NonZero,
        },
        PaintCommand::PushTransform(TransformInstance::translation(6.0, 0.0)),
        PaintCommand::Fill(Paint::Intrinsic(gradient.into())),
        PaintCommand::PopTransform,
        PaintCommand::PopClip,
        PaintCommand::PopClip,
        PaintCommand::PopLayer,
        PaintCommand::PushTransform(TransformInstance::translation(0.0, 26.0)),
        PaintCommand::PushClip {
            path_events: ring,
            fill_rule: FillRule::EvenOdd,
        },
        PaintCommand::Fill(Paint::TextFill { opacity: 1.0 }),
        PaintCommand::PopClip,
        PaintCommand::PopTransform,
    ];
    scene
        .add_shape(
            Shape::rect([(x + 44.0, y + 17.0), (x + 68.0, y + 37.0)]),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(0, 255, 255)),
        )
        .unwrap();
    for (left, color) in [
        (8.0, Color::rgb(0, 255, 0)),
        (44.0, Color::rgb(255, 0, 255)),
    ] {
        let glyphs = [PositionedGlyph {
            key: VectorGlyphKind::Colr,
            position: (0.0, 0.0),
        }];
        scene
            .add_text(
                VectorGlyphs {
                    key: "colr-clipped-rings",
                    events: &events,
                    commands: &commands,
                    bounds: Box2D::new((0.0, 0.0).into(), (40.0, 60.0).into()),
                    glyphs: glyphs.iter(),
                },
                None,
                BundleDrawOptions::new()
                    .default_color(color)
                    .transform(TransformInstance::translation(x + left, y + 17.0)),
            )
            .unwrap();
    }
    [
        (6, 25, (255, 255, 255), "t131_left_clip_intersection"),
        (34, 25, (255, 255, 255), "t131_right_clip_intersection"),
        (10, 35, (255, 0, 0), "t131_outer_clip_fill"),
        (12, 25, (0, 255, 0), "t131_gradient_before_start"),
        (28, 25, (0, 0, 255), "t131_gradient_after_end"),
        (46, 35, (0, 0, 0), "t131_layer_multiply"),
        (64, 25, (0, 0, 255), "t131_nested_gradient_multiply"),
        (11, 46, (0, 255, 0), "t131_first_foreground"),
        (47, 46, (255, 0, 255), "t131_second_foreground"),
        (18, 53, (255, 255, 255), "t131_even_odd_hole"),
    ]
    .into_iter()
    .map(|(dx, dy, (r, g, b), label)| {
        PixelExpectation::opaque(x as u32 + dx, y as u32 + dy, r, g, b, label)
    })
    .collect()
}

fn tile_132_colr_composites(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (x, y) = tile_origin(132);
    add_tile_caption(scene, "COLR BLEND", (x + 40.0, y + 4.0));
    let mut events = Vec::new();
    let mut ranges = Vec::new();
    for points in [
        vec![(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)],
        vec![(0.0, 0.0), (8.0, 0.0), (8.0, 20.0), (0.0, 20.0)],
        vec![(10.0, 0.0), (20.0, 10.0), (10.0, 20.0), (0.0, 10.0)],
        vec![(0.0, 0.0), (20.0, 0.0), (0.0, 20.0)],
        vec![(0.0, 0.0), (8.0, 8.0), (0.0, 0.0)],
    ] {
        let start = events.len();
        let mut path = Path::builder();
        path.begin(points[0].into());
        for point in &points[1..] {
            path.line_to((*point).into());
        }
        path.close();
        events.extend(path.build().iter());
        ranges.push(start..events.len());
    }
    let start = events.len();
    let mut path = Path::builder();
    path.begin((0.0, 0.0).into());
    path.quadratic_bezier_to((5.0, 8.0).into(), (10.0, 0.0).into());
    path.close();
    events.extend(path.build().iter());
    ranges.push(start..events.len());
    let clip = |index: usize| PaintCommand::PushClip {
        path_events: ranges[index].clone(),
        fill_rule: FillRule::NonZero,
    };
    let fill = |color: Color| PaintCommand::Fill(Paint::Intrinsic(color.into()));
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common((255, 0, 0), (0, 0, 255), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [0.0, 0.0],
            end: [4.0, 0.0],
        },
    })
    .unwrap();
    let cases = [
        (
            5.0,
            17.0,
            vec![
                clip(2),
                fill(Color::rgb(255, 0, 0)),
                PaintCommand::PushLayer(BlendMode::Clear),
                fill(Color::WHITE),
                PaintCommand::PopLayer,
                PaintCommand::PopClip,
            ],
        ),
        (
            29.0,
            17.0,
            vec![
                PaintCommand::PushLayer(BlendMode::SourceOver),
                clip(0),
                fill(Color::rgb(255, 0, 0)),
                PaintCommand::PopClip,
                PaintCommand::PushLayer(BlendMode::DestinationIn),
                clip(1),
                fill(Color::WHITE),
                PaintCommand::PopClip,
                PaintCommand::PopLayer,
                PaintCommand::PopLayer,
            ],
        ),
        (
            53.0,
            17.0,
            vec![
                clip(3),
                fill(Color::rgb(0, 0, 255)),
                fill(Color::rgb(0, 255, 0)),
                PaintCommand::PopClip,
                PaintCommand::PushLayer(BlendMode::DestinationIn),
                fill(Color::WHITE),
                PaintCommand::PopLayer,
            ],
        ),
        (
            5.0,
            45.0,
            vec![
                clip(0),
                fill(Color::rgb(0, 255, 0)),
                PaintCommand::PushClip {
                    path_events: 0..0,
                    fill_rule: FillRule::NonZero,
                },
                clip(0),
                fill(Color::rgb(255, 0, 0)),
                PaintCommand::PopClip,
                PaintCommand::PopClip,
                PaintCommand::PopClip,
            ],
        ),
        (
            29.0,
            45.0,
            vec![
                PaintCommand::PushLayer(BlendMode::Multiply),
                clip(1),
                fill(Color::rgb(255, 0, 0)),
                PaintCommand::PopClip,
                PaintCommand::PushTransform(TransformInstance::translation(12.0, 0.0)),
                clip(1),
                fill(Color::rgb(0, 0, 255)),
                PaintCommand::PopClip,
                PaintCommand::PopTransform,
                PaintCommand::PopLayer,
            ],
        ),
        (
            53.0,
            45.0,
            vec![
                clip(0),
                fill(Color::rgb(255, 0, 0)),
                PaintCommand::PopClip,
                PaintCommand::PushLayer(BlendMode::DestinationIn),
                PaintCommand::PopLayer,
            ],
        ),
        (
            5.0,
            69.0,
            vec![
                PaintCommand::PushLayer(BlendMode::Clear),
                clip(5),
                fill(Color::WHITE),
                PaintCommand::PopClip,
                PaintCommand::PushTransform(TransformInstance::scale(0.1, 0.1)),
                clip(0),
                fill(Color::WHITE),
                PaintCommand::PopClip,
                PaintCommand::PopTransform,
                PaintCommand::PopLayer,
            ],
        ),
        (
            29.0,
            69.0,
            vec![
                PaintCommand::PushLayer(BlendMode::Clear),
                PaintCommand::PushClip {
                    path_events: 0..0,
                    fill_rule: FillRule::NonZero,
                },
                fill(Color::WHITE),
                PaintCommand::PopClip,
                clip(0),
                PaintCommand::PopClip,
                PaintCommand::PopLayer,
            ],
        ),
        (
            53.0,
            69.0,
            vec![
                clip(4),
                clip(0),
                fill(Color::rgb(255, 0, 0)),
                PaintCommand::PopClip,
                PaintCommand::PopClip,
            ],
        ),
        (
            65.0,
            69.0,
            vec![
                PaintCommand::PushTransform(TransformInstance::translation(2.0, 0.0)),
                PaintCommand::Fill(Paint::Intrinsic(gradient.into())),
                PaintCommand::PopTransform,
                PaintCommand::PushLayer(BlendMode::DestinationIn),
                PaintCommand::PushTransform(TransformInstance::scale(0.25, 0.25)),
                clip(0),
                fill(Color::WHITE),
                PaintCommand::PopClip,
                PaintCommand::PopTransform,
                PaintCommand::PopLayer,
            ],
        ),
        (
            17.0,
            69.0,
            vec![
                PaintCommand::PushTransform(TransformInstance::scale(0.4, 0.4)),
                clip(0),
                fill(Color::rgb(255, 0, 0)),
                PaintCommand::PopClip,
                PaintCommand::PopTransform,
                PaintCommand::PushLayer(BlendMode::DestinationOut),
                fill(Color::WHITE),
                PaintCommand::PushTransform(TransformInstance::scale(0.4, 0.4)),
                clip(1),
                fill(Color::WHITE),
                PaintCommand::PopClip,
                PaintCommand::PopTransform,
                PaintCommand::PopLayer,
            ],
        ),
    ];
    for (left, top, color) in [
        (5.0, 17.0, Color::rgb(0, 0, 255)),
        (29.0, 45.0, Color::rgb(0, 255, 255)),
    ] {
        scene
            .add_shape(
                Shape::rect([(x + left, y + top), (x + left + 20.0, y + top + 20.0)]),
                None,
                None,
                ShapeDrawOptions::new().color(color),
            )
            .unwrap();
    }
    for left in [5.0, 29.0, 53.0] {
        scene
            .add_shape(
                Shape::rect([(x + left, y + 69.0), (x + left + 20.0, y + 78.0)]),
                None,
                None,
                ShapeDrawOptions::new().color(Color::rgb(0, 0, 255)),
            )
            .unwrap();
    }
    for (index, (left, top, commands)) in cases.into_iter().enumerate() {
        let bundle = Glyph {
            path_events: &events,
            commands: &commands,
        }
        .to_bundle()
        .unwrap();
        let key = BundleKey(132_000 + index as u64);
        scene.load_bundle(bundle, key).unwrap();
        scene
            .add_cached_bundle(
                key,
                None,
                BundleDrawOptions::new()
                    .transform(TransformInstance::translation(x + left, y + top)),
            )
            .unwrap();
    }
    vec![
        PixelExpectation::opaque(
            x as u32 + 7,
            y as u32 + 19,
            0,
            0,
            255,
            "t132_clear_stays_in_diamond",
        ),
        PixelExpectation::transparent(x as u32 + 15, y as u32 + 27, "t132_clear_inside_diamond"),
        PixelExpectation::opaque(
            x as u32 + 32,
            y as u32 + 27,
            255,
            0,
            0,
            "t132_destination_in_source",
        ),
        PixelExpectation::transparent(
            x as u32 + 44,
            y as u32 + 27,
            "t132_destination_in_full_clip_extent",
        ),
        PixelExpectation::opaque(
            x as u32 + 55,
            y as u32 + 19,
            0,
            255,
            0,
            "t132_ordered_fills_and_masks",
        ),
        PixelExpectation::transparent(
            x as u32 + 69,
            y as u32 + 33,
            "t132_unclipped_mask_clears_outside_triangle",
        ),
        PixelExpectation::opaque(
            x as u32 + 15,
            y as u32 + 55,
            0,
            255,
            0,
            "t132_empty_clip_suppresses_paint",
        ),
        PixelExpectation::opaque(
            x as u32 + 32,
            y as u32 + 55,
            0,
            0,
            0,
            "t132_multiple_roots_multiply",
        ),
        PixelExpectation::opaque(
            x as u32 + 39,
            y as u32 + 55,
            0,
            255,
            255,
            "t132_multiple_roots_gap",
        ),
        PixelExpectation::opaque(
            x as u32 + 44,
            y as u32 + 55,
            0,
            0,
            255,
            "t132_transformed_second_root",
        ),
        PixelExpectation::transparent(
            x as u32 + 63,
            y as u32 + 55,
            "t132_empty_mask_clears_backdrop",
        ),
        PixelExpectation::opaque(
            x as u32 + 10,
            y as u32 + 75,
            0,
            0,
            255,
            "t132_tight_curve_layer_bounds",
        ),
        PixelExpectation::transparent(
            x as u32 + 24,
            y as u32 + 73,
            "t132_unbounded_mask_keeps_enclosing_extent",
        ),
        PixelExpectation::opaque(
            x as u32 + 29,
            y as u32 + 69,
            0,
            0,
            255,
            "t132_empty_layer_has_no_extent",
        ),
        PixelExpectation::opaque(
            x as u32 + 58,
            y as u32 + 74,
            0,
            0,
            255,
            "t132_collinear_clip_is_empty",
        ),
        PixelExpectation::opaque(
            x as u32 + 66,
            y as u32 + 71,
            255,
            0,
            0,
            "t132_unclipped_backdrop_gradient_transform",
        ),
    ]
}

fn tile_133_colr_text(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (x, y) = tile_origin(133);
    add_tile_caption(scene, "COLR TEXT", (x + 40.0, y + 4.0));
    let mut path = Path::builder();
    path.add_rectangle(
        &Box2D::new((0.0, 0.0).into(), (10.0, 12.0).into()),
        Winding::Positive,
    );
    let mut events: Vec<_> = path.build().iter().collect();
    let outer = 0..events.len();
    let mut path = Path::builder();
    path.add_rectangle(
        &Box2D::new((-4.0, 8.0).into(), (14.0, 16.0).into()),
        Winding::Positive,
    );
    let inner_start = events.len();
    events.extend(path.build().iter());
    let commands = [
        PaintCommand::PushClip {
            path_events: outer,
            fill_rule: FillRule::NonZero,
        },
        PaintCommand::Fill(Paint::TextFill { opacity: 1.0 }),
        PaintCommand::PushClip {
            path_events: inner_start..events.len(),
            fill_rule: FillRule::NonZero,
        },
        PaintCommand::Fill(Paint::Intrinsic(Color::rgb(0, 255, 0).into())),
        PaintCommand::PopClip,
        PaintCommand::PopClip,
    ];
    let gradient = Gradient::linear(LinearGradientDesc {
        common: two_stop_common((255, 0, 0), (0, 0, 255), SpreadMode::Pad),
        line: LinearGradientLine {
            start: [20.0, 0.0],
            end: [40.0, 0.0],
        },
    })
    .unwrap();
    let parent = scene
        .add_clipping_rect(
            [(x + 8.0, y + 12.0), (x + 64.0, y + 70.0)],
            None,
            None::<TransformInstance>,
            true,
        )
        .unwrap();
    let first_glyphs = [
        PositionedGlyph {
            key: VectorGlyphKind::Colr,
            position: (10.0, 16.0),
        },
        PositionedGlyph {
            key: VectorGlyphKind::Outline,
            position: (30.0, 16.0),
        },
        PositionedGlyph {
            key: VectorGlyphKind::Colr,
            position: (50.0, 16.0),
        },
    ];
    scene
        .add_text(
            VectorGlyphs {
                key: "mixed-colr-text",
                events: &events,
                commands: &commands,
                bounds: Box2D::new((0.0, 0.0).into(), (80.0, 32.0).into()),
                glyphs: first_glyphs.iter(),
            },
            Some(parent),
            BundleDrawOptions::new()
                .default_fill(gradient.into())
                .transform(TransformInstance::translation(x, y)),
        )
        .unwrap();
    let second_glyphs = [
        PositionedGlyph {
            key: VectorGlyphKind::Colr,
            position: (0.0, 0.0),
        },
        PositionedGlyph {
            key: VectorGlyphKind::Outline,
            position: (16.0, 0.0),
        },
        PositionedGlyph {
            key: VectorGlyphKind::Colr,
            position: (32.0, 0.0),
        },
    ];
    let text = scene
        .add_text(
            VectorGlyphs {
                key: "mixed-colr-text",
                events: &events,
                commands: &commands,
                bounds: Box2D::new((0.0, 0.0).into(), (48.0, 20.0).into()),
                glyphs: second_glyphs.iter(),
            },
            Some(parent),
            BundleDrawOptions::new()
                .default_color(Color::rgb(255, 0, 255))
                .transform(
                    TransformInstance::scale(1.5, 1.0)
                        .then(&TransformInstance::translation(x + 6.0, y + 50.0)),
                ),
        )
        .unwrap();
    scene
        .set_shape_mask_effect(
            text,
            MASK_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            ShapeMaskEffectConfig::new(),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            text,
            SUBTREE_COLOR_CHANNEL_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::new(),
        )
        .unwrap();
    [
        (12, 20, (255, 0, 0), "t133_run_gradient_first_colr"),
        (58, 20, (0, 0, 255), "t133_run_gradient_last_colr"),
        (42, 28, (0, 0, 255), "t133_run_gradient_outline"),
        (12, 26, (0, 255, 0), "t133_intrinsic_fill"),
        (8, 26, (255, 255, 255), "t133_nested_clip_left"),
        (61, 26, (255, 255, 255), "t133_nested_clip_right"),
        (12, 53, (255, 255, 0), "t133_repaint_scaled_colr"),
        (60, 53, (255, 255, 0), "t133_repaint_last_colr"),
        (12, 60, (0, 0, 255), "t133_intrinsic_fill_with_effects"),
        (7, 53, (255, 255, 255), "t133_parent_clip"),
        (66, 53, (255, 255, 255), "t133_parent_clip_right"),
    ]
    .into_iter()
    .map(|(dx, dy, (r, g, b), label)| {
        PixelExpectation::opaque(x as u32 + dx, y as u32 + dy, r, g, b, label)
    })
    .collect()
}

fn tile_134_cosmic_colr_text(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (x, y) = tile_origin(134);
    add_tile_caption(scene, "COSMIC COLR", (x + 40.0, y + 4.0));
    let mut database = Database::new();
    database.load_font_data(include_bytes!("../assets/BungeeSpice-Regular.ttf").to_vec());
    let mut fonts = FontSystem::new_with_locale_and_db("en-US".into(), database);
    let mut buffer = Buffer::new(&mut fonts, Metrics::new(28.0, 32.0));
    buffer.set_text(
        "GO",
        &Attrs::new().family(Family::Name("Bungee Spice")),
        Shaping::Advanced,
        None,
    );
    buffer.shape_until_scroll(&mut fonts, false);
    scene
        .add_text(
            CosmicText::new(&buffer, &mut fonts, None),
            None,
            BundleDrawOptions::new()
                .default_color(Color::rgb(0, 0, 255))
                .transform(TransformInstance::translation(x + 8.0, y + 12.0)),
        )
        .unwrap();
    let parent = scene
        .add_clipping_rect(
            [(x + 8.0, y + 46.0), (x + 40.0, y + 73.0)],
            None,
            None::<TransformInstance>,
            true,
        )
        .unwrap();
    scene
        .add_text(
            CosmicText::new(&buffer, &mut fonts, None),
            Some(parent),
            BundleDrawOptions::new()
                .default_color(Color::rgb(0, 255, 0))
                .transform(
                    TransformInstance::rotation_z_deg(-8.0)
                        .then(&TransformInstance::translation(x + 10.0, y + 45.0)),
                ),
        )
        .unwrap();
    [
        (10, 24, (230, 120, 0), "t134_colrv1_gradient_top"),
        (24, 32, (213, 53, 0), "t134_colrv1_gradient_bottom"),
        (20, 24, (255, 255, 255), "t134_colrv1_counter"),
        (20, 56, (235, 141, 0), "t134_colrv1_rotated_gradient"),
        (24, 68, (211, 47, 0), "t134_colrv1_rotated_lower_gradient"),
        (44, 60, (255, 255, 255), "t134_colrv1_parent_clip"),
    ]
    .into_iter()
    .map(|(dx, dy, (red, green, blue), label)| {
        PixelExpectation::opaque(x as u32 + dx, y as u32 + dy, red, green, blue, label)
    })
    .collect()
}

fn tile_135_bitmap_text(scene: &mut Scene) -> Vec<PixelExpectation> {
    let (x, y) = tile_origin(135);
    add_tile_caption(scene, "BITMAP TEXT", (x + 40.0, y + 4.0));
    let positions = [(2.0, 18.0), (26.0, 18.0)];
    let rgba = [255, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 188, 128];
    let bgra = [0, 0, 255, 255, 0, 0, 0, 0, 0, 255, 0, 255, 128, 0, 0, 128];
    let options = BundleDrawOptions::new().default_color(Color::rgb(255, 0, 255));
    scene
        .add_shape(
            Shape::rect([(x + 8.0, y + 16.0), (x + 52.0, y + 36.0)]),
            None,
            None,
            ShapeDrawOptions::new().color(Color::rgb(128, 192, 224)),
        )
        .unwrap();
    scene
        .add_text(
            BitmapGlyphs {
                key: "t135-rgba",
                format: GlyphBitmapFormat::Rgba8,
                pixels: &rgba,
                positions: positions.iter(),
            },
            None,
            options
                .clone()
                .blend_mode(BlendMode::Multiply)
                .transform(TransformInstance::translation(x + 8.0, y + 16.0)),
        )
        .unwrap();
    let parent = scene
        .add_clipping_rect(
            [(x + 8.0, y + 42.0), (x + 46.0, y + 74.0)],
            None,
            None::<TransformInstance>,
            true,
        )
        .unwrap();
    let text = scene
        .add_text(
            BitmapGlyphs {
                key: "t135-bgra",
                format: GlyphBitmapFormat::Bgra8,
                pixels: &bgra,
                positions: positions.iter(),
            },
            Some(parent),
            options.blend_mode(BlendMode::Multiply).transform(
                TransformInstance::scale(1.0, 1.1)
                    .then(&TransformInstance::rotation_z_deg(-8.0))
                    .then(&TransformInstance::translation(x + 12.0, y + 44.0)),
            ),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            text,
            SUBTREE_COLOR_CHANNEL_EFFECT_ID,
            &[],
            &[],
            SubtreeEffectConfig::new(),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            text,
            BACKDROP_PASSTHROUGH_EFFECT_ID,
            &[],
            &[],
            BackdropEffectConfig::default(),
        )
        .unwrap();
    [
        (11, 19, (128, 0, 0), "t135_rgba_multiply_red"),
        (24, 19, (128, 192, 224), "t135_rgba_transparent"),
        (11, 32, (0, 192, 0), "t135_rgba_multiply_green"),
        (24, 32, (92, 140, 224), "t135_rgba_half_alpha"),
        (35, 19, (128, 0, 0), "t135_rgba_repeated_glyph"),
        (15, 48, (0, 255, 0), "t135_bgra_rotated_effect"),
        (28, 50, (255, 255, 255), "t135_bgra_transparent"),
        (13, 62, (0, 0, 255), "t135_bgra_scaled_effect"),
        (26, 64, (255, 187, 187), "t135_bgra_half_alpha_effect"),
        (39, 52, (0, 255, 0), "t135_bgra_repeated_glyph"),
        (50, 68, (255, 255, 255), "t135_bgra_parent_clip"),
    ]
    .into_iter()
    .map(|(dx, dy, (red, green, blue), label)| {
        PixelExpectation::opaque(x as u32 + dx, y as u32 + dy, red, green, blue, label)
    })
    .collect()
}

/// Queues the tile grid and returns its expected pixel colors.
/// The headless regression test and visual_test_grid example share this scene.
pub fn build_main_scene(scene: &mut Scene) -> Vec<PixelExpectation> {
    let mut expectations: Vec<PixelExpectation> = Vec::new();

    let canvas_root = Shape::rect([(0.0, 0.0), (CANVAS_WIDTH as f32, CANVAS_HEIGHT as f32)]);
    scene
        .add_shape(
            canvas_root,
            None,
            None,
            ShapeDrawOptions::new().color(Color::WHITE),
        )
        .unwrap();

    load_shared_resources(scene);

    expectations.extend(tile_01_rect_solid(scene));
    expectations.extend(tile_02_rounded_rect_solid(scene));
    expectations.extend(tile_03_path_triangle(scene));
    expectations.extend(tile_04_path_bezier(scene));
    expectations.extend(tile_05_rect_parent_child_inside(scene));
    expectations.extend(tile_06_rect_parent_child_overflow(scene));
    expectations.extend(tile_07_rect_parent_multi_children(scene));
    expectations.extend(tile_08_rect_nested_3_levels(scene));
    expectations.extend(tile_09_rect_siblings_overlap(scene));
    expectations.extend(tile_10_rounded_rect_clip(scene));
    expectations.extend(tile_11_path_parent_clip(scene));
    expectations.extend(tile_12_stencil_nested_3_levels(scene));
    expectations.extend(tile_13_rotated_rect_clip(scene));
    expectations.extend(tile_14_scissor_then_stencil(scene));
    expectations.extend(tile_15_stencil_then_scissor(scene));
    expectations.extend(tile_16_deep_mixed_5_levels(scene));
    expectations.extend(tile_17_translated_rect(scene));
    expectations.extend(tile_18_scaled_rect(scene));
    expectations.extend(tile_19_rotated_rect_leaf(scene));
    expectations.extend(tile_20_transform_parent_child(scene));
    expectations.extend(tile_21_alpha_overlap(scene));
    expectations.extend(tile_22_no_color_default(scene));
    expectations.extend(tile_23_fully_transparent(scene));
    expectations.extend(tile_24_textured_rect(scene));
    expectations.extend(tile_25_textured_with_color(scene));
    expectations.extend(tile_26_textured_parent_child(scene));
    expectations.extend(tile_27_group_blur_leaf(scene));
    expectations.extend(tile_28_group_blur_with_children(scene));
    expectations.extend(tile_29_backdrop_blur_leaf(scene));
    expectations.extend(tile_30_backdrop_blur_nonleaf(scene));
    expectations.extend(tile_31_backdrop_under_scissor(scene));
    expectations.extend(tile_32_tiny_1px_shape(scene));
    expectations.extend(tile_33_shape_at_canvas_edge(scene));
    expectations.extend(tile_34_cached_shape(scene));
    expectations.extend(tile_35_trivial_transform_transparent_leaf(scene));
    expectations.extend(tile_36_trivial_transform_transparent_parent(scene));
    expectations.extend(tile_37_textured_transparent_rects(scene));
    expectations.extend(tile_38_sheared_transparent_parent(scene));

    // Gradient tiles
    expectations.extend(tile_39_linear_gradient(scene));
    expectations.extend(tile_40_radial_gradient(scene));
    expectations.extend(tile_41_conic_gradient(scene));
    expectations.extend(tile_42_repeating_linear_gradient(scene));
    expectations.extend(tile_43_gradient_hard_stops(scene));
    expectations.extend(tile_44_gradient_clipped(scene));
    expectations.extend(tile_45_gradient_group_blur(scene));
    expectations.extend(tile_46_gradient_backdrop_blur(scene));

    // Gradient regression tiles
    expectations.extend(tile_47_gradient_nonleaf_stencil(scene));
    expectations.extend(tile_48_gradient_state_leak(scene));
    expectations.extend(tile_49_conic_quadrant_colors(scene));
    expectations.extend(tile_50_overflow_visible_delegates_to_ancestor(scene));
    expectations.extend(tile_51_clip_rect_overflow_visible_container(scene));
    expectations.extend(tile_52_backdrop_overflow_visible_children(scene));
    expectations.extend(tile_53_texture_original_size(scene));
    expectations.extend(tile_54_texture_original_size_scaled(scene));
    expectations.extend(tile_55_backdrop_capture_screen_rect(scene));
    expectations.extend(tile_56_backdrop_capture_downsampled(scene));
    expectations.extend(tile_57_gradient_backdrop_oversized_capture_falls_back(
        scene,
    ));
    expectations.extend(tile_58_backdrop_budgeted_capture_falls_back(scene));
    expectations.extend(tile_59_backdrop_node_bounds_offscreen_preserves_size(scene));
    expectations.extend(tile_60_cached_shape_mask_effect_rect(scene));
    expectations.extend(tile_61_cached_shape_mask_effect_path_clipped(scene));
    expectations.extend(tile_62_cached_shape_mask_effect_inside_subtree_effect(
        scene,
    ));
    expectations.extend(tile_63_cached_shape_mask_effect_with_backdrop(scene));
    expectations.extend(tile_64_drop_shadow_with_backdrop_blur(scene));
    expectations.extend(tile_65_grouped_shape_mask_effect_in_backdrop(scene));
    expectations.extend(tile_66_same_node_shape_backdrop_and_subtree_effects(scene));
    expectations.extend(tile_67_downsampled_drop_shadow_with_backdrop_blur(scene));
    expectations.extend(tile_68_gradient_transition_hints(scene));
    expectations.extend(tile_69_gradient_automatic_stop_after_decreasing_stop(scene));
    expectations.extend(tile_70_stencil_restoration_across_empty_and_overflow_parents(scene));

    expectations.extend(tile_71_shared_geometry_material_batches(scene));
    expectations.extend(tile_72_nested_group_textures(scene));
    expectations.extend(tile_73_padded_layered_backdrops(scene));
    expectations.extend(tile_74_backdrop_stencil_ordering(scene));
    expectations.extend(tile_75_under_fill_with_user_textures(scene));
    expectations.extend(tile_76_rotated_under_fill_sampling(scene));
    expectations.extend(tile_consecutive_captures_under_inherited_clips(
        scene, 77, false,
    ));
    expectations.extend(tile_consecutive_captures_under_inherited_clips(
        scene, 78, true,
    ));
    expectations.extend(tile_79_capture_before_first_group_draw(scene));
    expectations.extend(tile_80_group_composite_under_mixed_clips(scene));
    expectations.extend(tile_81_shared_shape_mask_effect_composites(scene));
    expectations.extend(tile_82_group_dependencies_in_layered_backdrops(scene));
    expectations.extend(tile_83_nested_target_restoration(scene));
    expectations.extend(tile_84_mixed_command_replacement(scene));
    expectations.extend(tile_85_replacement_preserves_effects_and_children(scene));
    expectations.extend(tile_86_negative_w_shapes_and_effects(scene));
    expectations.extend(tile_87_rectangle_pixel_coverage(scene));
    expectations.extend(tile_88_rectangle_coverage_materials(scene));
    expectations.extend(tile_89_rectangle_coverage_effects(scene));
    expectations.extend(tile_90_bounded_effect_targets(scene));
    expectations.extend(tile_91_cached_glyphs(scene));
    expectations.extend(tile_92_stroke_fill_and_outline(scene));
    expectations.extend(tile_93_stroke_paints(scene));
    expectations.extend(tile_94_stroke_caps(scene));
    expectations.extend(tile_95_stroke_shadow_and_blur(scene));
    expectations.extend(tile_96_stroke_backdrop(scene));
    expectations.extend(tile_97_stroke_clipping(scene));
    expectations.extend(tile_98_extended_polar_gradients(scene));
    expectations.extend(tile_99_gradient_stop_normalization(scene));
    expectations.extend(tile_80_color_preparation(scene));
    expectations.extend(tile_101_clipped_backdrop(scene));
    expectations.extend(tile_102_clipped_texture(scene));
    expectations.extend(tile_103_clipped_source(scene));
    expectations.extend(tile_104_clipped_clear(scene));
    expectations.extend(tile_105_clipped_plus(scene));
    expectations.extend(tile_106_msaa_reference(scene));
    expectations.extend(tile_107_msaa_destination_in(scene));
    expectations.extend(hdr_blend_tiles(scene));
    expectations.extend(tile_115_texture_filters(scene));
    expectations.extend(mipmap_sampling_tile(scene, 116, TextureMipmaps::Generate));
    expectations.extend(tile_117_anisotropic_sampling(scene));
    expectations.extend(mipmap_sampling_tile(scene, 118, TextureMipmaps::None));
    expectations.extend(tile_119_clipped_sampling(scene));
    expectations.extend(tile_100_hdr_sampling(scene));
    expectations.extend(texture_effect_tiles(scene));
    expectations.extend(tile_120_zoomed_curve(scene));
    expectations.extend(tile_130_bundles(scene));
    expectations.extend(tile_131_colr_bundles(scene));
    expectations.extend(tile_132_colr_composites(scene));
    expectations.extend(tile_133_colr_text(scene));
    expectations.extend(tile_134_cosmic_colr_text(scene));
    expectations.extend(tile_135_bitmap_text(scene));

    expectations
}
