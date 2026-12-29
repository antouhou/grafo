use crate::caption_font;
use crate::expectations::PixelExpectation;
use crate::shaders::{PASSTHROUGH_WGSL, SHAPE_DROP_WGSL};
use crate::FixtureScene;
use grafo::{
    AlphaMode, BackdropEffectConfig, BlendMode, BorderRadii, ClipRectOptions, Color,
    EffectArguments, EffectId, EffectInput, EffectInputSource, EffectPass, GeometryKey, NodeId,
    Scene, Shape, ShapeDrawOptions, ShapeMaskEffectConfig, SubtreeEffectConfig, TextureId,
    TextureManager, TextureMipmaps, TexturePixels, TextureStorageFormat, TransformInstance,
};
use reference::{EXPECTED, MODES, SAMPLES};

mod reference;

pub const BLEND_CANVAS_WIDTH: u32 = 728;
pub const BLEND_CANVAS_HEIGHT: u32 = 600;

const SUBTREE_PASSTHROUGH_EFFECT: EffectId = EffectId(98_001);
const MASK_EFFECT: EffectId = EffectId(98_002);
const BACKDROP_PASSTHROUGH_EFFECT: EffectId = EffectId(98_004);
const FOREGROUND_TEXTURE: TextureId = TextureId(98_003);
const RETAINED_SOURCE_BOUNDS: [(f32, f32); 2] = [(616.0, 428.0), (664.0, 468.0)];
const RETAINED_DESTINATION_BOUNDS: [(f32, f32); 2] = [(612.0, 408.0), (724.0, 492.0)];

pub struct BlendModesScene {
    pub expectations: Vec<PixelExpectation>,
    source_node: NodeId,
    destination_node: NodeId,
}

impl BlendModesScene {
    pub fn replace_source(&self, scene: &mut Scene, fill: Color, mode: BlendMode) {
        scene
            .replace_with_shape(
                self.source_node,
                GeometryKey(1),
                ShapeDrawOptions::new().color(fill).blend_mode(mode),
            )
            .unwrap();
    }

    pub fn replace_destination(&self, scene: &mut Scene, fill: Color) {
        scene
            .replace_with_shape(
                self.destination_node,
                GeometryKey(2),
                ShapeDrawOptions::new().color(fill),
            )
            .unwrap();
    }
}

fn color([red, green, blue, alpha]: [u8; 4]) -> Color {
    Color::rgba(red, green, blue, alpha)
}

fn add_rectangle(
    scene: &mut FixtureScene,
    parent: Option<NodeId>,
    bounds: [(f32, f32); 2],
    fill: Color,
    mode: BlendMode,
) -> NodeId {
    scene
        .add_test_shape(
            Shape::rect(bounds),
            parent,
            ShapeDrawOptions::new().color(fill).blend_mode(mode),
        )
        .unwrap()
}

fn add_caption(scene: &mut FixtureScene, text: &str, x: f32, y: f32) {
    scene
        .add_test_shape(
            caption_font::shape(text),
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(180, 180, 180))
                .clips_children(false)
                .transform(TransformInstance::translation(x, y)),
        )
        .unwrap();
}

fn add_blend_mode_grid(scene: &mut FixtureScene, expectations: &mut Vec<PixelExpectation>) {
    for (mode_index, (mode, name)) in MODES.into_iter().enumerate() {
        let origin_x = (mode_index % 7) as f32 * 104.0;
        let origin_y = (mode_index / 7) as f32 * 96.0;
        add_caption(scene, name, origin_x + 4.0, origin_y + 4.0);
        for (sample_index, (source, destination)) in SAMPLES.into_iter().enumerate() {
            let x = origin_x + 4.0 + (sample_index % 3) as f32 * 32.0;
            let y = origin_y + 16.0 + (sample_index / 3) as f32 * 24.0;
            let bounds = [(x, y), (x + 28.0, y + 20.0)];
            add_rectangle(
                scene,
                None,
                bounds,
                color(destination),
                BlendMode::SourceOver,
            );
            let source = add_rectangle(scene, None, bounds, color(source), mode);
            if sample_index == 1 {
                scene
                    .set_subtree_effect(
                        source,
                        EffectArguments::new(SUBTREE_PASSTHROUGH_EFFECT),
                        SubtreeEffectConfig::new().downsample(0.5),
                    )
                    .unwrap();
            }
            let [red, green, blue, alpha] = EXPECTED[mode_index][sample_index];
            expectations.push(
                PixelExpectation::new(x as u32 + 14, y as u32 + 10, red, green, blue, alpha, name)
                    .with_tolerance(3),
            );
        }
    }
}

fn add_capture_rectangle_tile(scene: &mut FixtureScene) -> Vec<PixelExpectation> {
    add_caption(scene, "CAPTURE RECTANGLE", 4.0, 392.0);
    add_rectangle(
        scene,
        None,
        [(4.0, 408.0), (140.0, 492.0)],
        Color::rgb(0, 0, 255),
        BlendMode::SourceOver,
    );
    for (mode, top) in [(BlendMode::Source, 416.0), (BlendMode::Clear, 456.0)] {
        let source = scene
            .add_test_shape(
                Shape::rounded_rect([(12.0, top), (132.0, top + 28.0)], BorderRadii::new(12.0)),
                None,
                ShapeDrawOptions::new()
                    .color(Color::TRANSPARENT)
                    .blend_mode(mode),
            )
            .unwrap();
        for left in [24.0, 96.0] {
            add_rectangle(
                scene,
                Some(source),
                [(left, top + 6.0), (left + 24.0, top + 22.0)],
                Color::rgb(0, 255, 0),
                BlendMode::SourceOver,
            );
        }
    }
    vec![
        PixelExpectation::opaque(6, 440, 0, 0, 255, "source_outside_capture"),
        PixelExpectation::opaque(36, 430, 0, 255, 0, "source_child"),
        PixelExpectation::transparent(72, 430, "source_transparent_hole"),
        PixelExpectation::transparent(13, 417, "source_rounded_corner"),
        PixelExpectation::transparent(36, 470, "clear_opaque_child"),
        PixelExpectation::transparent(72, 470, "clear_transparent_hole"),
        PixelExpectation::transparent(13, 457, "clear_rounded_corner"),
    ]
}

fn add_padded_source_tile(scene: &mut FixtureScene) -> Vec<PixelExpectation> {
    add_caption(scene, "PADDED SOURCE", 148.0, 392.0);
    add_rectangle(
        scene,
        None,
        [(148.0, 408.0), (284.0, 492.0)],
        Color::rgb(255, 0, 0),
        BlendMode::SourceOver,
    );
    let source = scene
        .add_test_shape(
            Shape::rounded_rect([(172.0, 424.0), (260.0, 464.0)], BorderRadii::new(12.0)),
            None,
            ShapeDrawOptions::new()
                .color(Color::rgb(0, 0, 255))
                .blend_mode(BlendMode::Source),
        )
        .unwrap();
    scene
        .set_subtree_effect(
            source,
            EffectArguments::new(SUBTREE_PASSTHROUGH_EFFECT),
            SubtreeEffectConfig::new().outset(8.0).downsample(0.5),
        )
        .unwrap();
    vec![
        PixelExpectation::opaque(154, 444, 255, 0, 0, "source_outside_padding"),
        PixelExpectation::opaque(212, 444, 0, 0, 255, "source_effect_center"),
        PixelExpectation::transparent(166, 444, "source_effect_padding"),
        PixelExpectation::transparent(172, 424, "source_effect_rounded_corner"),
        PixelExpectation::transparent(212, 470, "source_effect_bottom_padding"),
    ]
}

fn add_nested_targets_tile(scene: &mut FixtureScene) -> Vec<PixelExpectation> {
    add_caption(scene, "NESTED TARGET", 296.0, 392.0);
    let outer = scene
        .add_test_shape(
            Shape::rounded_rect([(296.0, 408.0), (472.0, 492.0)], BorderRadii::new(12.0)),
            None,
            ShapeDrawOptions::new().color(color(SAMPLES[0].1)),
        )
        .unwrap();
    let clip = scene
        .add_clipping_rect(
            [(308.0, 416.0), (460.0, 480.0)],
            Some(outer),
            ClipRectOptions::new(),
        )
        .unwrap();
    let inner = add_rectangle(
        scene,
        Some(clip),
        [(288.0, 432.0), (480.0, 464.0)],
        color(SAMPLES[7].0),
        BlendMode::Multiply,
    );
    scene
        .add_test_shape(
            Shape::rect([(324.0, 436.0), (352.0, 460.0)]),
            Some(inner),
            ShapeDrawOptions::new().foreground_texture_id(FOREGROUND_TEXTURE),
        )
        .unwrap();
    for (node, config) in [
        (outer, SubtreeEffectConfig::new().downsample(0.5)),
        (
            inner,
            SubtreeEffectConfig::new().outset(6.0).downsample(0.5),
        ),
    ] {
        scene
            .set_subtree_effect(
                node,
                EffectArguments::new(SUBTREE_PASSTHROUGH_EFFECT),
                config,
            )
            .unwrap();
    }
    vec![
        PixelExpectation::opaque(380, 448, 44, 93, 179, "nested_blend_immediate_destination"),
        PixelExpectation::opaque(338, 448, 0, 137, 0, "nested_blend_textured_source"),
        PixelExpectation::opaque(302, 448, 48, 137, 224, "nested_blend_scissor_left"),
        PixelExpectation::opaque(466, 448, 48, 137, 224, "nested_blend_scissor_right"),
        PixelExpectation::opaque(380, 420, 48, 137, 224, "nested_blend_target_restored"),
        PixelExpectation::transparent(296, 408, "nested_blend_parent_stencil"),
    ]
}

fn add_masked_backdrop_tile(scene: &mut FixtureScene) -> Vec<PixelExpectation> {
    add_caption(scene, "MASK BACKDROP", 488.0, 392.0);
    add_rectangle(
        scene,
        None,
        [(488.0, 408.0), (600.0, 492.0)],
        Color::WHITE,
        BlendMode::SourceOver,
    );
    let source = add_rectangle(
        scene,
        None,
        [(512.0, 424.0), (552.0, 464.0)],
        Color::TRANSPARENT,
        BlendMode::Difference,
    );
    scene
        .set_shape_mask_effect(
            source,
            EffectArguments::new(MASK_EFFECT),
            ShapeMaskEffectConfig::new().outset(12.0),
        )
        .unwrap();
    scene
        .set_backdrop_effect(
            source,
            EffectArguments::new(BACKDROP_PASSTHROUGH_EFFECT),
            BackdropEffectConfig::default(),
        )
        .unwrap();
    vec![
        PixelExpectation::opaque(536, 448, 255, 255, 0, "blend_shape_mask_with_backdrop"),
        PixelExpectation::opaque(556, 448, 255, 255, 0, "blend_shape_mask_outset"),
        PixelExpectation::opaque(592, 448, 255, 255, 255, "blend_outside_mask_bounds"),
    ]
}

fn add_foreground_binding_tile(
    scene: &mut FixtureScene,
) -> (Vec<PixelExpectation>, NodeId, NodeId) {
    add_caption(scene, "BINDINGS", 612.0, 392.0);
    let destination = add_rectangle(
        scene,
        None,
        RETAINED_DESTINATION_BOUNDS,
        color(SAMPLES[0].1),
        BlendMode::SourceOver,
    );
    let add_foreground_rectangle = |scene: &mut FixtureScene, bounds| {
        scene
            .add_test_shape(
                Shape::rect(bounds),
                None,
                ShapeDrawOptions::new().foreground_texture_id(FOREGROUND_TEXTURE),
            )
            .unwrap();
    };
    add_foreground_rectangle(scene, [(616.0, 412.0), (640.0, 420.0)]);
    let source = add_rectangle(
        scene,
        None,
        RETAINED_SOURCE_BOUNDS,
        color(SAMPLES[0].0),
        BlendMode::Overlay,
    );
    add_foreground_rectangle(scene, [(680.0, 428.0), (720.0, 468.0)]);
    (
        vec![
            PixelExpectation::opaque(628, 416, 0, 255, 0, "foreground_before_blend"),
            PixelExpectation::opaque(640, 448, 59, 50, 213, "sampled_blend_before_foreground"),
            PixelExpectation::opaque(700, 448, 0, 255, 0, "foreground_binding_after_blend"),
        ],
        source,
        destination,
    )
}

fn add_sampled_destination_tiles(scene: &mut FixtureScene) -> Vec<PixelExpectation> {
    let mut expectations = Vec::new();
    for (index, (caption, blend)) in [
        ("MSAA REFERENCE", None),
        ("MULTIPLY WHITE", Some((BlendMode::Multiply, Color::WHITE))),
        (
            "DIFFERENCE BLACK",
            Some((BlendMode::Difference, Color::BLACK)),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let origin_x = index as f32 * 144.0;
        add_caption(scene, caption, origin_x + 4.0, 508.0);
        let mut transform =
            TransformInstance::affine_2d(0.75, 0.0, 0.0, 0.75, origin_x + 12.25, 528.25);
        transform.col0[3] = -0.03125;
        let triangle = Shape::builder()
            .begin((0.0, 0.0))
            .line_to((64.0, 0.0))
            .line_to((0.0, 64.0))
            .close()
            .build();
        let parent = scene
            .add_test_shape(
                triangle,
                None,
                ShapeDrawOptions::new()
                    .color(Color::rgb(255, 0, 0))
                    .transform(transform),
            )
            .unwrap();
        if let Some((mode, fill)) = blend {
            add_rectangle(
                scene,
                Some(parent),
                [(origin_x + 4.0, 520.0), (origin_x + 76.0, 592.0)],
                fill,
                mode,
            );
        }
        expectations.extend([
            PixelExpectation::opaque(
                origin_x as u32 + 28,
                544,
                255,
                0,
                0,
                "sampled_destination_interior",
            ),
            PixelExpectation::transparent(
                origin_x as u32 + 64,
                580,
                "sampled_destination_exterior",
            ),
        ]);
    }
    expectations
}

pub fn build_blend_modes_scene(scene: &mut Scene) -> BlendModesScene {
    scene
        .load_geometry(Shape::rect(RETAINED_SOURCE_BOUNDS), GeometryKey(1))
        .unwrap();
    scene
        .load_geometry(Shape::rect(RETAINED_DESTINATION_BOUNDS), GeometryKey(2))
        .unwrap();
    let scene = &mut FixtureScene::new(scene);
    for (effect_id, input_source) in [
        (SUBTREE_PASSTHROUGH_EFFECT, EffectInputSource::Content),
        (BACKDROP_PASSTHROUGH_EFFECT, EffectInputSource::Backdrop),
    ] {
        scene
            .load_effect(
                effect_id,
                &[EffectPass {
                    source: PASSTHROUGH_WGSL,
                    inputs: &[EffectInput {
                        name: "image",
                        source: input_source,
                    }],
                }],
            )
            .unwrap();
    }
    scene
        .load_effect(
            MASK_EFFECT,
            &[EffectPass {
                source: SHAPE_DROP_WGSL,
                inputs: &[EffectInput {
                    name: "mask",
                    source: EffectInputSource::Mask,
                }],
            }],
        )
        .unwrap();
    scene
        .texture_manager()
        .allocate_texture_with_pixels(
            FOREGROUND_TEXTURE,
            TextureStorageFormat::Rgba8Srgb,
            TextureMipmaps::None,
            TexturePixels::rgba8_srgb(&[0, 255, 0, 255], (1, 1), AlphaMode::Opaque),
        )
        .unwrap();
    let mut expectations = Vec::new();
    add_blend_mode_grid(scene, &mut expectations);
    expectations.extend(add_capture_rectangle_tile(scene));
    expectations.extend(add_padded_source_tile(scene));
    expectations.extend(add_nested_targets_tile(scene));
    expectations.extend(add_masked_backdrop_tile(scene));
    let (foreground_expectations, source_node, destination_node) =
        add_foreground_binding_tile(scene);
    expectations.extend(foreground_expectations);
    expectations.extend(add_sampled_destination_tiles(scene));
    BlendModesScene {
        expectations,
        source_node,
        destination_node,
    }
}
