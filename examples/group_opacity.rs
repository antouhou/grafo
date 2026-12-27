//! Applies 50% and 80% opacity to two groups of shapes.
//! Each group composites its parent and children into one translucent layer.

use futures::executor::block_on;
use grafo::{
    Color, EffectId, EffectInput, EffectInputSource, EffectPass, Msaa, Scene, SceneContext, Shape,
    ShapeDrawOptions, SubtreeEffectConfig, Surface, SurfaceOptions,
};
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

mod window_rendering;

const OPACITY_EFFECT: EffectId = EffectId(1);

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
                .create_window(Window::default_attributes().with_title("Grafo group opacity"))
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

        let opacity_wgsl = r#"
            struct Params {
                opacity: f32,
            }
            @group(1) @binding(0) var<uniform> params: Params;

            @fragment
            fn effect_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
                let color = textureSample(image, s_input, uv);
                return color * params.opacity;
            }
        "#;

        scene
            .load_effect(
                OPACITY_EFFECT,
                &[EffectPass {
                    source: opacity_wgsl,
                    inputs: &[EffectInput {
                        name: "image",
                        source: EffectInputSource::Content,
                    }],
                }],
            )
            .expect("Failed to compile opacity effect");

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
                // Background without an effect
                let bg = Shape::rect([(50.0, 50.0), (750.0, 550.0)]);
                let _bg_id = scene
                    .add_shape(
                        bg,
                        None,
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(200, 200, 220)),
                    )
                    .unwrap();

                let group1_bg = Shape::rect([(100.0, 100.0), (400.0, 350.0)]);
                let group1 = scene
                    .add_shape(
                        group1_bg,
                        None,
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(255, 100, 100)),
                    )
                    .unwrap();

                // The overlap gets the group's opacity once, after the children are composited.
                let child1 = Shape::rect([(120.0, 120.0), (300.0, 250.0)]);
                scene
                    .add_shape(
                        child1,
                        Some(group1),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(50, 100, 255)),
                    )
                    .unwrap();

                let child2 = Shape::rect([(200.0, 180.0), (380.0, 320.0)]);
                scene
                    .add_shape(
                        child2,
                        Some(group1),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(50, 200, 50)),
                    )
                    .unwrap();

                let opacity: f32 = 0.5;
                scene
                    .set_subtree_effect(
                        group1,
                        OPACITY_EFFECT,
                        bytemuck::bytes_of(&opacity),
                        &[],
                        SubtreeEffectConfig::default(),
                    )
                    .expect("Failed to set effect");

                let group2_bg = Shape::rect([(350.0, 100.0), (700.0, 350.0)]);
                let group2 = scene
                    .add_shape(
                        group2_bg,
                        None,
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(255, 200, 50)),
                    )
                    .unwrap();

                let child3 = Shape::rect([(370.0, 130.0), (680.0, 320.0)]);
                scene
                    .add_shape(
                        child3,
                        Some(group2),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(128, 0, 200)),
                    )
                    .unwrap();

                let opacity2: f32 = 0.8;
                scene
                    .set_subtree_effect(
                        group2,
                        OPACITY_EFFECT,
                        bytemuck::bytes_of(&opacity2),
                        &[],
                        SubtreeEffectConfig::default(),
                    )
                    .expect("Failed to set effect");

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
