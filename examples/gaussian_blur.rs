//! Blurs a group of overlapping rectangles with two Gaussian passes.
//! Both passes use the same radius and sample in input texture pixels.

use futures::executor::block_on;
use grafo::{
    Color, EffectId, EffectInput, EffectInputSource, EffectPass, Msaa, Scene, SceneContext, Shape,
    ShapeDrawOptions, SubtreeEffectConfig, Surface, SurfaceOptions,
};
use grafo_test_scenes::shaders::{BlurParams, HORIZONTAL_BLUR_WGSL, VERTICAL_BLUR_WGSL};
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

mod window_rendering;

const BLUR_EFFECT: EffectId = EffectId(1);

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
                .create_window(Window::default_attributes().with_title("Grafo Gaussian blur"))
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
                BLUR_EFFECT,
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
            .expect("Failed to compile blur effect");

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
                let bg = Shape::rect([(30.0, 30.0), (770.0, 570.0)]);
                let bg_id = scene
                    .add_shape(
                        bg,
                        None,
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(240, 240, 245)),
                    )
                    .unwrap();

                let marker = Shape::rect([(310.0, 200.0), (750.0, 230.0)]);
                scene
                    .add_shape(
                        marker,
                        Some(bg_id),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(200, 200, 255)),
                    )
                    .unwrap();

                let group_bg = Shape::rect([(80.0, 80.0), (500.0, 400.0)]);
                let group = scene
                    .add_shape(
                        group_bg,
                        None,
                        None,
                        ShapeDrawOptions::new().color(Color::rgba(255, 100, 100, 100)),
                    )
                    .unwrap();

                let child1 = Shape::rect([(100.0, 100.0), (300.0, 280.0)]);
                scene
                    .add_shape(
                        child1,
                        Some(group),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(50, 120, 255)),
                    )
                    .unwrap();

                let child2 = Shape::rect([(200.0, 180.0), (450.0, 360.0)]);
                scene
                    .add_shape(
                        child2,
                        Some(group),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(50, 220, 80)),
                    )
                    .unwrap();

                let blur_params = BlurParams::new(8.0);
                scene
                    .set_subtree_effect(
                        group,
                        BLUR_EFFECT,
                        bytemuck::bytes_of(&blur_params),
                        &[],
                        SubtreeEffectConfig::new().outset(blur_params.radius),
                    )
                    .expect("Failed to set blur effect");

                // Sharp group for comparison
                let sharp_bg = Shape::rect([(80.0, 420.0), (500.0, 560.0)]);
                let sharp = scene
                    .add_shape(
                        sharp_bg,
                        None,
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(255, 100, 100)),
                    )
                    .unwrap();

                let sc1 = Shape::rect([(100.0, 430.0), (300.0, 550.0)]);
                scene
                    .add_shape(
                        sc1,
                        Some(sharp),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(50, 120, 255)),
                    )
                    .unwrap();

                let sc2 = Shape::rect([(200.0, 440.0), (450.0, 550.0)]);
                scene
                    .add_shape(
                        sc2,
                        Some(sharp),
                        None,
                        ShapeDrawOptions::new().color(Color::rgb(50, 220, 80)),
                    )
                    .unwrap();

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
