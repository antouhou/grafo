//! Draws cards with different shadow radii, colors, and offsets.
//! Each card supplies a geometry ID so Grafo can reuse its coverage mask and
//! rendered shadow while the geometry and effect parameters stay unchanged.

use futures::executor::block_on;
use grafo::{
    BorderRadii, Color, EffectArguments, EffectId, EffectInput, EffectInputSource, EffectPass,
    GeometryId, Msaa, NodeId, Scene, Shape, ShapeDrawOptions, ShapeMaskEffectConfig,
    SurfaceOptions,
};
use grafo::{SceneContext, Surface};
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

mod window_rendering;

const BOX_SHADOW_EFFECT: EffectId = EffectId(1);

/// Parameters for the coverage-mask shadow shader.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct BoxShadowParams {
    shadow_color: [f32; 4],
    offset: [f32; 2],
    sigma: f32,
    _padding: f32,
}

struct CardSpec {
    geometry_id: GeometryId,
    position: (f32, f32),
    size: (f32, f32),
    corner_radius: f32,
    shadow_sigma: f32,
    shadow_offset: [f32; 2],
    shadow_rgba: [f32; 4],
    card_color: Color,
}

/// Creates a card with a box shadow effect attached directly to it.
///
/// The scene rasterizes the card's coverage into a local texture. Two shader
/// passes blur that mask and color the shadow, which is composited behind the card.
/// The configured outsets leave room for the blur and offset beyond the card bounds.
///
/// Returns the card's node ID. Use it as the parent ID when adding children.
fn draw_card(scene: &mut Scene, card_spec: CardSpec) -> NodeId {
    let (x, y) = card_spec.position;
    let (width, height) = card_spec.size;
    let card_shape = Shape::rounded_rect(
        [(x, y), (x + width, y + height)],
        BorderRadii::new(card_spec.corner_radius),
    );
    let card = scene
        .add_shape(
            card_shape,
            None,
            Some(card_spec.geometry_id),
            ShapeDrawOptions::new().color(card_spec.card_color),
        )
        .unwrap();

    // The shader samples in physical texels, so convert sigma and offset from logical
    // pixels to physical pixels using the current DPI scale factor. The outsets stay in
    // logical units. The scene converts them to physical pixels.
    let scale_factor = scene.scale_factor() as f32;
    let [red, green, blue, alpha] = card_spec.shadow_rgba;
    let params = BoxShadowParams {
        shadow_color: [red * alpha, green * alpha, blue * alpha, alpha],
        offset: [
            card_spec.shadow_offset[0] * scale_factor,
            card_spec.shadow_offset[1] * scale_factor,
        ],
        sigma: card_spec.shadow_sigma * scale_factor,
        _padding: 0.0,
    };
    let blur_outset = card_spec.shadow_sigma * 3.0;

    scene
        .set_shape_mask_effect(
            card,
            EffectArguments::new(BOX_SHADOW_EFFECT).params(bytemuck::bytes_of(&params)),
            ShapeMaskEffectConfig::new().outsets(
                blur_outset + (-card_spec.shadow_offset[0]).max(0.0),
                blur_outset + (-card_spec.shadow_offset[1]).max(0.0),
                blur_outset + card_spec.shadow_offset[0].max(0.0),
                blur_outset + card_spec.shadow_offset[1].max(0.0),
            ),
        )
        .expect("Failed to set box shadow effect");

    card
}

/// The shader works for any tessellated shape.
///
/// Pass 1 blurs the coverage mask horizontally. Pass 2 blurs it vertically and applies
/// the shadow color. Separating the axes preserves the Gaussian result and reduces
/// sampling cost from O(radius^2) to O(radius) per pass.
const BOX_SHADOW_HORIZONTAL_WGSL: &str = r#"
struct Params {
    shadow_color: vec4<f32>,
    offset: vec2<f32>,
    sigma: f32,
    _padding: f32,
}
@group(1) @binding(0) var<uniform> params: Params;

@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let texture_size = vec2<f32>(textureDimensions(mask));
    let sigma = max(params.sigma, 0.0001);
    let radius = min(i32(ceil(sigma * 3.0)), 48);
    let source_uv = uv - params.offset / texture_size;
    var coverage = 0.0;
    var total_weight = 0.0;
    for (var x = -radius; x <= radius; x++) {
        let weight = exp(-f32(x * x) / (2.0 * sigma * sigma));
        let sample_uv = source_uv + vec2<f32>(f32(x), 0.0) / texture_size;
        coverage += textureSample(mask, s_input, sample_uv).a * weight;
        total_weight += weight;
    }
    // Pass only the horizontally blurred coverage forward; the color is applied in pass 2.
    return vec4<f32>(0.0, 0.0, 0.0, coverage / max(total_weight, 0.0001));
}
"#;

const BOX_SHADOW_VERTICAL_WGSL: &str = r#"
struct Params {
    shadow_color: vec4<f32>,
    offset: vec2<f32>,
    sigma: f32,
    _padding: f32,
}
@group(1) @binding(0) var<uniform> params: Params;

@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let texture_size = vec2<f32>(textureDimensions(mask));
    let sigma = max(params.sigma, 0.0001);
    let radius = min(i32(ceil(sigma * 3.0)), 48);
    var coverage = 0.0;
    var total_weight = 0.0;
    for (var y = -radius; y <= radius; y++) {
        let weight = exp(-f32(y * y) / (2.0 * sigma * sigma));
        let sample_uv = uv + vec2<f32>(0.0, f32(y)) / texture_size;
        coverage += textureSample(mask, s_input, sample_uv).a * weight;
        total_weight += weight;
    }
    return params.shadow_color * (coverage / max(total_weight, 0.0001));
}
"#;

#[derive(Default)]
struct App {
    window: Option<Arc<Window>>,
    scene: Option<Scene>,
    surface: Option<Surface>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_title("Grafo box shadows"))
                .unwrap(),
        );

        let window_size = window.inner_size();
        let scale_factor = window.scale_factor();
        let physical_size = (window_size.width, window_size.height);

        let (context, surface) = block_on(SceneContext::try_new_with_surface(
            event_loop.owned_display_handle(),
            window.clone(),
            physical_size,
            SurfaceOptions::default(),
        ))
        .expect("create window rendering context and surface");
        let mut scene = Scene::try_new(context, physical_size, scale_factor, Msaa::Disabled)
            .expect("create scene");

        scene
            .load_effect(
                BOX_SHADOW_EFFECT,
                &[
                    EffectPass {
                        source: BOX_SHADOW_HORIZONTAL_WGSL,
                        inputs: &[EffectInput {
                            name: "mask",
                            source: EffectInputSource::Mask,
                        }],
                    },
                    EffectPass {
                        source: BOX_SHADOW_VERTICAL_WGSL,
                        inputs: &[EffectInput {
                            name: "mask",
                            source: EffectInputSource::PassOutput(0),
                        }],
                    },
                ],
            )
            .expect("Failed to compile box shadow effect");

        self.window = Some(window);
        self.scene = Some(scene);
        self.surface = Some(surface);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = &self.window else { return };
        let Some(scene) = &mut self.scene else {
            return;
        };
        let Some(surface) = &mut self.surface else {
            return;
        };

        if window_id != window.id() {
            return;
        }

        match event {
            WindowEvent::Occluded(false) => window.request_redraw(),
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(physical_size) => {
                let new_size = (physical_size.width, physical_size.height);
                surface.resize(new_size);
                window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                scene.clear();
                let (pw, ph) = surface.size();
                let pw = pw as f32;
                let ph = ph as f32;

                // Scene background
                let scene_bg = Shape::rect([(0.0, 0.0), (pw, ph)]);
                scene
                    .add_shape(
                        scene_bg,
                        None,
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(235, 235, 240)),
                    )
                    .unwrap();

                // Large blur radius.
                draw_card(
                    scene,
                    CardSpec {
                        geometry_id: GeometryId(1),
                        position: (80.0, 60.0),
                        size: (280.0, 180.0),
                        corner_radius: 16.0,
                        shadow_sigma: 12.0,
                        shadow_offset: [0.0, 4.0],
                        shadow_rgba: [0.0, 0.0, 0.0, 0.35],
                        card_color: Color::WHITE,
                    },
                );

                // Small blur radius and high opacity.
                draw_card(
                    scene,
                    CardSpec {
                        geometry_id: GeometryId(2),
                        position: (420.0, 60.0),
                        size: (280.0, 180.0),
                        corner_radius: 8.0,
                        shadow_sigma: 4.0,
                        shadow_offset: [0.0, 2.0],
                        shadow_rgba: [0.0, 0.0, 0.0, 0.6],
                        card_color: Color::WHITE,
                    },
                );

                // Offset colored shadow.
                draw_card(
                    scene,
                    CardSpec {
                        geometry_id: GeometryId(3),
                        position: (80.0, 320.0),
                        size: (280.0, 180.0),
                        corner_radius: 20.0,
                        shadow_sigma: 16.0,
                        shadow_offset: [8.0, 8.0],
                        shadow_rgba: [0.2, 0.0, 0.5, 0.4],
                        card_color: Color::rgb(240, 245, 255),
                    },
                );

                // Small offset and low opacity.
                draw_card(
                    scene,
                    CardSpec {
                        geometry_id: GeometryId(4),
                        position: (420.0, 320.0),
                        size: (280.0, 180.0),
                        corner_radius: 12.0,
                        shadow_sigma: 8.0,
                        shadow_offset: [0.0, 6.0],
                        shadow_rgba: [0.0, 0.0, 0.0, 0.2],
                        card_color: Color::rgb(255, 250, 240),
                    },
                );

                window_rendering::render(scene, surface, window, event_loop);
            }
            _ => {}
        }
    }
}

pub fn main() {
    env_logger::init();
    let event_loop = EventLoop::new().expect("To create the event loop");

    let mut app = App::default();
    let _ = event_loop.run_app(&mut app);
}
