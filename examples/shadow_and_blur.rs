//! Combines a box shadow on a transparent parent with backdrop blur on its child.
//! The child covers the same area and blurs the colored rectangles behind it.

use futures::executor::block_on;
use grafo::{
    BackdropEffectConfig, BorderRadii, Color, EffectArguments, EffectId, EffectInput,
    EffectInputSource, EffectPass, GeometryKey, Msaa, Scene, SceneContext, Shape, ShapeDrawOptions,
    SubtreeEffectConfig, Surface, SurfaceOptions, TransformInstance,
};
use grafo_test_scenes::shaders::{BlurParams, HORIZONTAL_BLUR_WGSL, VERTICAL_BLUR_WGSL};
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

mod window_rendering;

const BOX_SHADOW_EFFECT: EffectId = EffectId(1);
const BLUR_EFFECT: EffectId = EffectId(2);
const PANEL: GeometryKey = GeometryKey(6);
const PANEL_BOUNDS: [(f32, f32); 2] = [(150.0, 120.0), (650.0, 480.0)];
const PANEL_RADIUS: f32 = 20.0;

// Box shadow params & shader
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct BoxShadowParams {
    box_min: [f32; 2],
    box_max: [f32; 2],
    shadow_color: [f32; 4],
    offset: [f32; 2],
    sigma: f32,
    corner_radius: f32,
}

const BOX_SHADOW_WGSL: &str = r#"
struct Params {
    box_min: vec2<f32>,
    box_max: vec2<f32>,
    shadow_color: vec4<f32>,
    offset: vec2<f32>,
    sigma: f32,
    corner_radius: f32,
}
@group(1) @binding(0) var<uniform> params: Params;

fn erf_approx(x: f32) -> f32 {
    let s = sign(x);
    let a = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
        - 0.284496736) * t + 0.254829592) * t;
    return s * (1.0 - poly * exp(-a * a));
}

fn gauss_integral(lo: f32, hi: f32, sigma: f32) -> f32 {
    let s = sigma * 1.4142135;
    return 0.5 * (erf_approx(hi / s) - erf_approx(lo / s));
}

fn sd_rounded_box(p: vec2<f32>, half: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - half + vec2<f32>(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0))) - r;
}

@fragment
fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let original = textureSample(mask, s_input, uv);
    let pixel_pos = uv * vec2<f32>(textureDimensions(mask));
    let center = (params.box_min + params.box_max) * 0.5 + params.offset;
    let half = (params.box_max - params.box_min) * 0.5;
    let sigma = max(params.sigma, 0.0001);
    let p = pixel_pos - center;

    let rect_shadow = gauss_integral(-half.x - p.x, half.x - p.x, sigma)
                    * gauss_integral(-half.y - p.y, half.y - p.y, sigma);

    let d = sd_rounded_box(p, half, params.corner_radius);
    let corner_factor = 0.5 * (1.0 + erf_approx(-d / (sigma * 1.4142135)));

    let blend = smoothstep(0.0, 2.0, sigma);
    let shadow_alpha = mix(corner_factor, rect_shadow, blend);
    let shadow = params.shadow_color * shadow_alpha;

    return original + shadow * (1.0 - original.a);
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
                .create_window(
                    Window::default_attributes().with_title("Grafo box shadow and backdrop blur"),
                )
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
            .load_geometry(Shape::rect([(0.0, 0.0), (1.0, 1.0)]), GeometryKey(1))
            .unwrap();

        scene
            .load_effect(
                BOX_SHADOW_EFFECT,
                &[EffectPass {
                    source: BOX_SHADOW_WGSL,
                    inputs: &[EffectInput {
                        name: "mask",
                        source: EffectInputSource::Content,
                    }],
                }],
            )
            .expect("Failed to compile box shadow effect");
        scene
            .load_effect(
                BLUR_EFFECT,
                &[
                    EffectPass {
                        source: HORIZONTAL_BLUR_WGSL,
                        inputs: &[EffectInput {
                            name: "image",
                            source: EffectInputSource::Backdrop,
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

        self.window = Some(window);
        scene
            .load_geometry(Shape::rect([(40.0, 60.0), (300.0, 280.0)]), GeometryKey(2))
            .unwrap();
        scene
            .load_geometry(
                Shape::rect([(200.0, 150.0), (500.0, 400.0)]),
                GeometryKey(3),
            )
            .unwrap();
        scene
            .load_geometry(Shape::rect([(400.0, 80.0), (700.0, 320.0)]), GeometryKey(4))
            .unwrap();
        scene
            .load_geometry(
                Shape::rect([(100.0, 380.0), (650.0, 550.0)]),
                GeometryKey(5),
            )
            .unwrap();

        scene
            .load_geometry(
                Shape::rounded_rect(PANEL_BOUNDS, BorderRadii::new(PANEL_RADIUS)),
                PANEL,
            )
            .unwrap();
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
                let bg_id = scene
                    .add_shape(
                        GeometryKey(1),
                        None,
                        ShapeDrawOptions::new()
                            .color(Color::rgb(235, 235, 240))
                            .transform(TransformInstance::scale(pw, ph)),
                    )
                    .unwrap();

                // Background colors for the blur
                scene
                    .add_shape(
                        GeometryKey(2),
                        Some(bg_id),
                        ShapeDrawOptions::new().color(Color::rgb(220, 50, 50)),
                    )
                    .unwrap();

                scene
                    .add_shape(
                        GeometryKey(3),
                        Some(bg_id),
                        ShapeDrawOptions::new().color(Color::rgb(50, 160, 50)),
                    )
                    .unwrap();

                scene
                    .add_shape(
                        GeometryKey(4),
                        Some(bg_id),
                        ShapeDrawOptions::new().color(Color::rgb(50, 80, 220)),
                    )
                    .unwrap();

                scene
                    .add_shape(
                        GeometryKey(5),
                        Some(bg_id),
                        ShapeDrawOptions::new().color(Color::rgb(200, 180, 50)),
                    )
                    .unwrap();

                // Parent panel with a box shadow subtree effect
                let panel = scene
                    .add_shape(
                        PANEL,
                        None,
                        ShapeDrawOptions::new().color(Color::TRANSPARENT),
                    )
                    .unwrap();

                let [(panel_x, panel_y), (right, bottom)] = PANEL_BOUNDS;
                let shadow_padding = 54.0;
                let scale_factor = window.scale_factor() as f32;
                let shadow_box_minimum = [
                    panel_x * scale_factor - ((panel_x - shadow_padding) * scale_factor).floor(),
                    panel_y * scale_factor - ((panel_y - shadow_padding) * scale_factor).floor(),
                ];
                let shadow_params = BoxShadowParams {
                    box_min: shadow_box_minimum,
                    box_max: [
                        shadow_box_minimum[0] + (right - panel_x) * scale_factor,
                        shadow_box_minimum[1] + (bottom - panel_y) * scale_factor,
                    ],
                    shadow_color: [0.0, 0.0, 0.0, 0.4],
                    offset: [0.0, 6.0 * scale_factor],
                    sigma: 16.0 * scale_factor,
                    corner_radius: PANEL_RADIUS * scale_factor,
                };
                scene
                    .set_subtree_effect(
                        panel,
                        EffectArguments::new(BOX_SHADOW_EFFECT)
                            .params(bytemuck::bytes_of(&shadow_params)),
                        SubtreeEffectConfig::new().outset(shadow_padding),
                    )
                    .expect("Failed to set box shadow effect");

                // This child matches the parent's size. Its translucent fill reveals
                // the blurred shapes behind it.
                let glass = scene
                    .add_shape(
                        PANEL,
                        Some(panel),
                        ShapeDrawOptions::new().color(Color::rgba(255, 255, 255, 60)),
                    )
                    .unwrap();

                let blur_params = BlurParams::new(14.0);
                scene
                    .set_backdrop_effect(
                        glass,
                        EffectArguments::new(BLUR_EFFECT).params(bytemuck::bytes_of(&blur_params)),
                        BackdropEffectConfig::default().padding(blur_params.radius),
                    )
                    .expect("Failed to set backdrop blur effect");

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
